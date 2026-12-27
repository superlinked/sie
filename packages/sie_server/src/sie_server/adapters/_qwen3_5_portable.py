"""The kernels of ``_qwen3_5_kernels`` and the packed attention in plain PyTorch, for a device without CUDA.

Same arguments and results as the Triton kernels, in bf16 only. Sequences are packed and run longest first.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

# Tokens of one closed-form step of the delta rule; a longer sequence carries its state from step to step.
CHUNK = 64


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def add_norm(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float, quant: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rmsnorm(x + residual) * weight, x + residual)``."""
    _ = quant
    total = x if residual is None else (x.float() + residual.float()).to(torch.bfloat16)
    return _rms_norm(total, weight, eps).to(torch.bfloat16), total


def silu_mul(gate_up: torch.Tensor, quant: bool) -> torch.Tensor:
    """``silu(gate) * up`` for ``gate_up = [gate | up]``."""
    _ = quant
    gate_half, up = gate_up.float().chunk(2, -1)
    return (F.silu(gate_half) * up).to(torch.bfloat16)


def gated_norm(
    o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, heads: int, quant: bool
) -> torch.Tensor:
    """``rmsnorm(o per head) * weight * silu(z)``."""
    _ = quant
    normed = _rms_norm(o.unflatten(-1, (heads, -1)), weight, eps).flatten(-2)
    return (normed * F.silu(z.float())).to(torch.bfloat16)


def _columns(
    src: torch.Tensor, col: int, head_stride: int, heads: int, dim: int, index: torch.Tensor | None
) -> torch.Tensor:
    """``[rows, heads, dim]`` floats, head ``h`` starting at column ``col + h * head_stride``."""
    src = src if index is None else src[index]
    return src[:, col : col + heads * head_stride].unflatten(-1, (heads, head_stride))[..., :dim].float()


def norm_rope(
    src: torch.Tensor,
    col: int,
    head_stride: int,
    heads: int,
    dim: int,
    rotary: int,
    pos: torch.Tensor,
    weight: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
    index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-head RMSNorm then rotary embedding on the first ``rotary`` dims, read from columns of ``src``."""
    x = _rms_norm(_columns(src, col, head_stride, heads, dim, index), weight, eps)
    angle = (pos if index is None else pos[index]).float()[:, None, None] * inv_freq
    cos, sin = angle.cos(), angle.sin()
    a, b, rest = x.split([rotary // 2, rotary // 2, dim - rotary], -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1).to(torch.bfloat16)


def gate(
    x: torch.Tensor,
    src: torch.Tensor,
    col: int,
    head_stride: int,
    heads: int,
    dim: int,
    index: torch.Tensor | None,
    quant: bool,
) -> torch.Tensor:
    """``x * sigmoid(gate)`` with the gate read per head from columns of ``src``."""
    _ = quant
    return (x.float() * torch.sigmoid(_columns(src, col, head_stride, heads, dim, index)).flatten(1)).to(torch.bfloat16)


class _Window:
    """Tokens ``start`` to ``start + width`` of each sequence as a ``[sequences, width]`` index into the packed batch.

    Places after a sequence's end repeat its last token. Every use is causal, so they change no real token, and
    ``join`` leaves them out. They must not read another sequence, whose NaN a causal mask would not stop.
    """

    def __init__(self, starts: np.ndarray, lengths: np.ndarray, start: int, width: int, device: torch.device) -> None:
        columns = start + np.arange(width)
        index = starts[:, None] + columns
        real = np.flatnonzero(columns < lengths[:, None])
        self.index = torch.from_numpy(np.minimum(index, (starts + lengths - 1)[:, None])).to(device)
        self.real, self.tokens = real, index.ravel()[real]

    def take(self, x: torch.Tensor) -> torch.Tensor:
        """``[sequences, heads, width, ...]`` of packed ``x`` ``[tokens, heads, ...]``."""
        return x[self.index].transpose(1, 2)

    @staticmethod
    def join(parts: Sequence[tuple[_Window, torch.Tensor]]) -> torch.Tensor:
        """Packed bf16 ``[tokens, heads, dim]`` from windows that together hold every token once."""
        places, offset = [], 0
        for window, x in parts:
            places.append(offset + window.real)
            offset += x.shape[0] * x.shape[2]
        order = np.argsort(np.concatenate([window.tokens for window, _ in parts]))
        flat = torch.cat([x.transpose(1, 2).flatten(0, 1).to(torch.bfloat16) for _, x in parts])
        return flat[torch.from_numpy(np.concatenate(places)[order]).to(flat.device)]


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    """``flash_attn_varlen_func`` for causal sequences, or for one query per sequence that reads all its keys."""
    _ = cu_q, max_q, max_k
    if not causal:
        raise ValueError("Packed attention is causal")
    bounds = cu_k.cpu().numpy().astype(np.int64)
    starts, lengths = bounds[:-1], np.diff(bounds)
    single = q.shape[0] == len(lengths)
    groups = q.shape[1] // k.shape[1]
    parts, answers = [], []
    first = 0
    while first < len(lengths):
        # Sequences of similar length share one padded call.
        size = int(np.count_nonzero(lengths[first:] * 2 > lengths[first]))
        rows = slice(first, first + size)
        window = _Window(starts[rows], lengths[rows], 0, int(lengths[first]), q.device)
        keys, values = (window.take(x).float().repeat_interleave(groups, 1) for x in (k, v))
        if single:
            real = np.arange(lengths[first]) < lengths[rows][:, None]
            mask = torch.from_numpy(real).to(q.device)[:, None, None]
            query = q[rows].float()[:, :, None]
            found = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask, scale=softmax_scale)
            answers.append(found[:, :, 0].to(q.dtype))
        else:
            query = window.take(q).float()
            found = F.scaled_dot_product_attention(query, keys, values, is_causal=True, scale=softmax_scale)
            parts.append((window, found))
        first += size
    return torch.cat(answers) if single else _Window.join(parts)


def _unit_lower_inverse(system: torch.Tensor) -> torch.Tensor:
    """Inverse of the identity plus the strict lower triangle of ``system``, by doubling the inverted blocks."""
    size = system.shape[-1]
    index = torch.arange(size, device=system.device)
    row, column = index[:, None], index
    inverse = torch.eye(size, dtype=system.dtype, device=system.device).expand_as(system)
    block = 1
    while block < size:
        same = row // (2 * block) == column // (2 * block)
        corner = same & (row // block % 2 == 1) & (column // block % 2 == 0)
        inverse = inverse - inverse @ (system * corner) @ inverse
        block *= 2
    return inverse


def gdn_grouped(
    proj: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu: torch.Tensor,
    lengths: Sequence[int],
    heads: tuple[int, int, int, int],
    prefix: torch.Tensor | None = None,
    **tuning: Any,
) -> torch.Tensor:
    """Causal convolution, gating and delta rule of a Gated DeltaNet block over sequences sorted longest first."""
    _ = cu, tuning
    if prefix is not None:
        raise ValueError("The portable delta rule runs every sequence from its first token")
    h, hv, k, v = heads
    device = proj.device
    sizes = np.asarray(lengths, dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    position = torch.from_numpy(np.arange(sizes.sum()) - np.repeat(starts, sizes)).to(device)
    mixed_width = 2 * h * k + hv * v
    x, taps = proj[:, :mixed_width].float(), conv_w.float()
    mixed = x * taps[:, -1]
    for back in range(1, taps.shape[1]):
        mixed += x.roll(back, 0).masked_fill((position < back)[:, None], 0.0) * taps[:, -1 - back]
    if conv_b is not None:
        mixed += conv_b.float()
    query, key, value = F.silu(mixed).split([h * k, h * k, hv * v], -1)
    query, key = (
        (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(hv // h, 1)
        for x in (query.unflatten(-1, (h, k)), key.unflatten(-1, (h, k)))
    )
    query = query * k**-0.5
    gates = proj[:, mixed_width + hv * v :].float()
    beta = torch.sigmoid(gates[:, :hv])
    decay = -F.softplus(gates[:, hv : 2 * hv] + dt_bias) * a_log.exp()
    scaled_key, scaled_value = key * beta[..., None], value.unflatten(-1, (hv, v)) * beta[..., None]

    parts = []
    state: torch.Tensor | None = None
    for start in range(0, int(sizes[0]), CHUNK):
        active = int(np.count_nonzero(sizes > start))
        window = _Window(starts[:active], sizes[:active], start, min(CHUNK, int(sizes[0]) - start), device)
        q, plain, kb, new = (window.take(x) for x in (query, key, scaled_key, scaled_value))
        # Log decay from the step's first token through each token, and between each pair of tokens.
        through = window.take(decay).cumsum(-1)
        between = (through[..., None] - through[..., None, :]).exp().tril()
        if state is not None:
            before = through.exp()[..., None]
            new = new - (kb * before) @ state
        new = _unit_lower_inverse((kb @ plain.mT) * between) @ new
        read = ((q @ plain.mT) * between) @ new
        if state is not None:
            read = read + (q * before) @ state
        parts.append((window, read))
        longer = int(np.count_nonzero(sizes > start + CHUNK))
        if longer:
            last = through[:longer, :, -1:]
            written = (plain[:longer] * (last - through[:longer]).exp()[..., None]).mT @ new[:longer]
            state = written if state is None else state[:longer] * last.exp()[..., None] + written
    return _Window.join(parts).flatten(1)
