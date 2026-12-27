"""Packed Qwen3.5 forward for label-token decisions, built for many short inputs.

A batch runs as one packed sequence with no padding rows. Per layer:

* projections fused per block (``in_proj_qkv|z|b|a``, ``q|k|v``, ``gate|up``), in bf16 or FP8 (per-channel
  weight scales, dynamic per-token activation scales, ``_fp8_triton``);
* Gated DeltaNet in closed form per length group of short sequences and as a recurrence above them
  (``_qwen3_5_kernels``), with its causal conv;
* causal FlashAttention over the packed sequences;
* fused RMSNorms with the residual add.

Only the label rows of the LM head are kept: the readout is the final hidden state of each input's last token
times those rows. A model without label rows keeps the whole head, and ``Engine.hidden_states`` returns the final
hidden state of every token for a readout of the caller's own. Leading tokens that every input shares (the prompt
template's) run once, and every row starts from their state.

``PackedGraphs`` records one CUDA graph per token bucket. A bucket has fixed buffers: real inputs first, then short
filler sequences up to the bucket size, then empty slots, so every kernel's grid is fixed and no step reads
lengths on the host.

With LoRA slots (``Model.enable_lora``), every projection also adds ``x @ A[slot].T @ B[slot].T`` per row (in FP8 by
``_lora_triton``), so rows of different adapters share one forward. In FP8 a row's result does not depend on the
other rows of its batch; in bf16 the shape of the batch moves it slightly.

A device without CUDA runs the same eager forward in bf16 with the plain PyTorch kernels of ``_qwen3_5_portable``.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sie_server.adapters._cuda_graphs import RECORDING_LOCK

FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
# Adapter options that change the base model or scale updates in ways a slot does not reproduce.
_UNSUPPORTED_LORA = (
    "modules_to_save",
    "layer_replication",
    "trainable_token_indices",
    "use_dora",
    "use_rslora",
    "rank_pattern",
    "alpha_pattern",
)
FILLER = 16
GROUPS = (16, 32)
_CONV_BLOCK = 64
_READ_BYTES = 64 * 2**20


def _staged(tensor: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """A host tensor ready for a copy to ``device``: pinned for CUDA. Only a pinned tensor may be copied without
    waiting; elsewhere the copy could read its memory after it was freed.
    """
    return tensor.pin_memory() if torch.device(device).type == "cuda" else tensor


def group_of(length: int) -> int:
    """Delta-rule length group of a sequence: how many ``GROUPS`` windows it exceeds."""
    return sum(length > window for window in GROUPS)


_GDN = (("in_proj", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")), ("out_proj", ("out_proj",)))
_ATT = (("qkv", ("q_proj", "k_proj", "v_proj")), ("o_proj", ("o_proj",)))
_MLP = (("gate_up", ("gate_proj", "up_proj")), ("down", ("down_proj",)))


def text_config(directory: Path) -> dict[str, Any]:
    config = json.loads((directory / "config.json").read_text())
    return config.get("text_config", config)


def backbone_name(key: str) -> str | None:
    """The text backbone's name for checkpoint tensor ``key``: under ``model.language_model.`` in a multimodal
    checkpoint, under ``model.`` in a causal LM; ``None`` for any other tensor, such as the vision tower's.
    """
    for prefix in ("model.language_model.", "model."):
        name = key[len(prefix) :]
        if key.startswith(prefix) and name.startswith(("embed_tokens.", "layers.", "norm.")):
            return name
    return None


def to_device(tensor: torch.Tensor, device: str) -> torch.Tensor:
    """A checkpoint tensor in bf16 on ``device``, read from disk in parts of about ``_READ_BYTES``.

    ``tensor`` is a file mapping, so a device copy straight from it waits for the disk inside the CUDA call, and CUDA
    calls of other threads, such as the GPU health probe's, can wait with it. Each part is read into host memory first.
    """
    rows = max(1, _READ_BYTES * len(tensor) // tensor.nbytes)
    out = torch.empty(tensor.shape, dtype=torch.bfloat16, device=device)
    for part, source in zip(out.split(rows), tensor.split(rows), strict=True):
        part.copy_(source.clone())
    return out


def _cpu_multiplies_bf16() -> bool:
    """Whether this CPU has bf16 products; without them float32 products of widened weights are several times faster."""
    return torch.cpu._is_avx512_bf16_supported() or torch.cpu._is_amx_tile_supported()


class Linear:
    """``x @ W.T`` in bf16, or FP8 with per-channel weight and per-token activation scales."""

    def __init__(self, weight: torch.Tensor, mode: str) -> None:
        self.mode = mode
        self.out_features, self.in_features = weight.shape
        self.lora_a: torch.Tensor | None = None
        self.lora_b: torch.Tensor | None = None
        if mode == "bf16":
            self.weight = weight
            self.widen = weight.device.type == "cpu" and not _cpu_multiplies_bf16()
            return
        if mode == "fp8_triton" and weight.shape[1] % 128:
            raise ValueError(f"FP8 Triton projections need an input width divisible by 128, not {weight.shape[1]}")
        scale = weight.abs().amax(-1).float().clamp_min(1e-12) / _FP8_MAX
        self.qweight = (weight.float() / scale[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(FP8)
        self.scale = scale
        if mode != "fp8_triton":
            raise ValueError(f"Unknown linear mode {mode!r}")

    def __call__(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.mode == "bf16":
            if isinstance(x, tuple):
                raise TypeError("bf16 projections take bf16 activations")
            if self.widen:
                out = F.linear(x.float(), self.weight.float()).to(torch.bfloat16)
            else:
                out = F.linear(x, self.weight)
            if rows is None or self.lora_a is None or self.lora_b is None:
                return out
            # Every slot's A runs on every row, and only the row's own slot is kept, so the shapes stay fixed. In
            # float32, because a CPU multiplies small bf16 matrices slowly.
            slots, rank, width = self.lora_a.shape
            other = rows[:, None] != torch.arange(slots, device=rows.device)
            h = (x.float() @ self.lora_a.view(-1, width).float().T).view(-1, slots, rank)
            # Not a product with the mask: a product that overflowed is inf, and inf * 0 is NaN.
            h = h.masked_fill(other[..., None], 0.0)
            b = self.lora_b.float().transpose(0, 1).flatten(1)
            return (out + h.flatten(1) @ b.T).to(torch.bfloat16)
        from sie_server.adapters import _fp8_triton

        xq, xs = x if isinstance(x, tuple) else _fp8_triton.quant_rows(x)
        if rows is not None and self.lora_a is not None and self.lora_b is not None:
            from sie_server.adapters import _lora_triton

            h = _lora_triton.shrink((xq, xs), self.lora_a, rows)
            return _lora_triton.matmul_lora(xq, xs, self.qweight, self.scale, h, self.lora_b, rows)
        return _fp8_triton.matmul(xq, xs, self.qweight, self.scale)


class Model:
    """Language-model weights of a Qwen3.5 checkpoint, projections fused per block, label rows of the LM head.

    With ``label_ids`` None, ``head`` is the whole LM head in bf16. Each layer goes to the device and is quantized
    before the next one is read, so an FP8 load needs little more device memory than the FP8 model.
    """

    def __init__(self, directory: Path, label_ids: Sequence[int] | None, device: str, linear: str) -> None:
        from safetensors import safe_open

        cfg = text_config(directory)
        self.linear = linear
        self.types = cfg["layer_types"][: cfg["num_hidden_layers"]]
        self.eps = cfg["rms_norm_eps"]
        self.hk, self.hv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        self.dk, self.dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        theta = rope.get("rope_theta", cfg.get("rope_theta"))
        factor = rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))
        self.rotary = int(self.hd * factor)
        self.inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.rotary, 2, device=device, dtype=torch.float32) / self.rotary)
        )
        # File mappings; ``take`` copies one to the device when its layer is built.
        weights: dict[str, torch.Tensor] = {}
        head = None

        def take(name: str) -> torch.Tensor:
            return to_device(weights.pop(name), device)

        for file in sorted(directory.glob("*.safetensors")):
            with safe_open(str(file), "pt") as handle:
                for key in handle.keys():  # noqa: SIM118 - safe_open handles are not mappings
                    name = backbone_name(key)
                    if name is not None:
                        if name in weights:
                            raise ValueError(f"The checkpoint holds the backbone tensor {name} twice")
                        weights[name] = handle.get_tensor(key)
                    elif key == "lm_head.weight":
                        weight = handle.get_tensor(key)
                        head = to_device(weight, device) if label_ids is None else weight[list(label_ids)]
        self.embed = take("embed_tokens.weight")
        if head is None:
            head = self.embed if label_ids is None else self.embed[list(label_ids)]
        self.head = head if label_ids is None else head.to(device, torch.float32).contiguous()
        self.final_norm = 1.0 + take("norm.weight").float()
        self.layers: list[dict[str, Any]] = []
        for index, kind in enumerate(self.types):
            p = f"layers.{index}."
            layer: dict[str, Any] = {
                "in_norm": 1.0 + take(p + "input_layernorm.weight").float(),
                "post_norm": 1.0 + take(p + "post_attention_layernorm.weight").float(),
            }
            block = "linear_attn." if kind == "linear_attention" else "self_attn."
            groups = [
                (name, [block + m for m in members]) for name, members in (_GDN if block == "linear_attn." else _ATT)
            ]
            groups += [(name, ["mlp." + m for m in members]) for name, members in _MLP]
            for name, members in groups:
                mats = [take(p + m + ".weight") for m in members]
                layer[name + "_sizes"] = [m.shape[0] for m in mats]
                layer[name + "_keys"] = list(members)
                layer[name] = Linear(torch.cat(mats, 0), linear)
                del mats
            if kind == "linear_attention":
                layer["conv"] = take(p + "linear_attn.conv1d.weight").squeeze(1).contiguous()
                layer["conv_bias"] = (
                    take(p + "linear_attn.conv1d.bias") if p + "linear_attn.conv1d.bias" in weights else None
                )
                layer["A_log"] = take(p + "linear_attn.A_log").float()
                layer["dt_bias"] = take(p + "linear_attn.dt_bias").float()
                layer["gnorm"] = take(p + "linear_attn.norm.weight")
            else:
                layer["q_norm"] = 1.0 + take(p + "self_attn.q_norm.weight").float()
                layer["k_norm"] = 1.0 + take(p + "self_attn.k_norm.weight").float()
            self.layers.append(layer)
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

    def swap_head(self, rows: torch.Tensor) -> None:
        """Replace the label rows in place, so recorded graphs read the new rows on their next replay."""
        self.head.copy_(rows.to(self.head.device, torch.float32))

    def enable_lora(self, slots: int, rank: int) -> int:
        """Give every projection ``slots`` empty LoRA slots of ``rank`` per fused member, and the head ``slots``
        label-row sets; returns the bytes one slot takes. A slot is filled in place by ``load_lora``, so recorded
        graphs keep their buffers.
        """
        self.lora_slots, self.lora_rank = slots, rank
        device = self.head.device
        size = 0
        for layer in self.layers:
            for key, linear in list(layer.items()):
                if not isinstance(linear, Linear):
                    continue
                width = max(16, 1 << (len(layer[key + "_keys"]) * rank - 1).bit_length())
                linear.lora_a = torch.zeros(slots, width, linear.in_features, dtype=torch.bfloat16, device=device)
                linear.lora_b = torch.zeros(slots, linear.out_features, width, dtype=torch.bfloat16, device=device)
                size += (linear.lora_a[0].numel() + linear.lora_b[0].numel()) * 2
        self.heads = self.head[None].repeat(slots, 1, 1).contiguous()
        return size + self.heads[0].numel() * self.heads.element_size()

    def read_lora(self, directory: Path) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        """Read a PEFT adapter (``adapter_model.safetensors``) into host blocks, one ``(A, B)`` slot image
        per projection with ``alpha / r`` folded into B; touches no device state, so it can run while the engine
        serves.
        """
        from safetensors import safe_open

        cfg = json.loads((Path(directory) / "adapter_config.json").read_text())
        if not isinstance(cfg, dict) or cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
            raise ValueError("LoRA slots take PEFT LoRA adapters without bias")
        refused = [key for key in _UNSUPPORTED_LORA if cfg.get(key)]
        if cfg.get("alora_invocation_tokens") is not None:
            refused.append("alora_invocation_tokens")
        if refused:
            raise ValueError(f"LoRA slots do not support {', '.join(refused)}")
        rank, alpha = cfg.get("r"), cfg.get("lora_alpha")
        if rank != self.lora_rank or not isinstance(alpha, int | float) or isinstance(alpha, bool):
            raise ValueError(f"LoRA slots take rank {self.lora_rank} adapters with a numeric lora_alpha")
        place: dict[tuple[int, str], tuple[str, int, int, int]] = {}
        blocks: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for index, layer in enumerate(self.layers):
            for key in list(layer):
                if key.endswith("_keys"):
                    name = key[: -len("_keys")]
                    offsets = np.cumsum([0, *layer[name + "_sizes"]])
                    for member, module in enumerate(layer[key]):
                        place[(index, module)] = (name, member, int(offsets[member]), layer[name + "_sizes"][member])
            for name, linear in layer.items():
                if isinstance(linear, Linear) and linear.lora_a is not None:
                    blocks[(index, name)] = (
                        torch.zeros(linear.lora_a.shape[1:], dtype=torch.bfloat16),
                        torch.zeros(linear.lora_b.shape[1:], dtype=torch.bfloat16),
                    )
        pattern = re.compile(r"layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")
        halves: dict[tuple[int, str], set[str]] = {}
        with safe_open(str(Path(directory) / "adapter_model.safetensors"), "pt") as handle:
            for tensor_key in handle.keys():  # noqa: SIM118 - safe_open handles are not mappings
                match = pattern.search(tensor_key)
                if match is None or (int(match[1]), match[2]) not in place:
                    raise ValueError(f"unplaced LoRA tensor {tensor_key}")
                seen = halves.setdefault((int(match[1]), match[2]), set())
                if match[3] in seen:
                    raise ValueError(f"LoRA tensor {tensor_key} repeats its projection's lora_{match[3]}")
                seen.add(match[3])
                index = int(match[1])
                name, member, offset, width = place[(index, match[2])]
                a, b = blocks[(index, name)]
                value = handle.get_tensor(tensor_key).to(torch.float32)
                expected = (rank, a.shape[1]) if match[3] == "A" else (width, rank)
                if tuple(value.shape) != expected:
                    raise ValueError(f"LoRA tensor {tensor_key} has shape {tuple(value.shape)}, expected {expected}")
                cols = slice(member * rank, (member + 1) * rank)
                part = a[cols] if match[3] == "A" else b[offset : offset + width, cols]
                part.copy_(value if match[3] == "A" else value * (alpha / rank))
                # In bf16 every slot runs on every row, so a NaN here would reach the rows of other adapters.
                if not part.isfinite().all():
                    raise ValueError(f"LoRA tensor {tensor_key} is not finite")
        unpaired = sorted(f"layers.{index}.{module}" for (index, module), seen in halves.items() if len(seen) != 2)
        if unpaired:
            raise ValueError(f"LoRA projections need both lora_A and lora_B: {', '.join(unpaired)}")
        device = self.head.device
        return {key: (_staged(a, device), _staged(b, device)) for key, (a, b) in blocks.items()}

    def place_lora(
        self,
        slot: int,
        blocks: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]],
        head: torch.Tensor | None = None,
    ) -> int:
        """Copy ``read_lora`` blocks into ``slot``; returns the projections written. ``head`` replaces the slot's
        label rows; otherwise the slot keeps the base rows.
        """
        for (index, name), (a, b) in blocks.items():
            linear = self.layers[index][name]
            linear.lora_a[slot].copy_(a, non_blocking=a.is_pinned())
            linear.lora_b[slot].copy_(b, non_blocking=b.is_pinned())
        self.heads[slot].copy_(self.head if head is None else head.to(self.head.device, torch.float32))
        return len(blocks)

    def load_lora(self, slot: int, directory: Path, head: torch.Tensor | None = None) -> int:
        """``read_lora`` then ``place_lora``."""
        return self.place_lora(slot, self.read_lora(directory), head)


class Packed:
    """An exact batch (no filler) and its index tensors, sent to the device in one copy.

    With ``prefix`` leading tokens shared by every row, only each row's own tokens are packed and their
    positions start after the prefix; ``own_index``, ``pre_index`` and ``cu_k32`` place own and prefix
    keys in per-row key sequences.
    """

    ids: torch.Tensor
    pos: torch.Tensor
    cu: torch.Tensor
    last: torch.Tensor
    cu_q: torch.Tensor
    own_index: torch.Tensor
    pre_index: torch.Tensor
    cu_k: torch.Tensor

    def __init__(self, rows: Sequence[Sequence[int]], device: torch.device, prefix: int = 0) -> None:
        lengths = [len(row) - prefix for row in rows]
        slots, tokens = len(rows), sum(lengths)
        cu = np.zeros(slots + 1, dtype=np.int64)
        np.cumsum(lengths, out=cu[1:])
        parts = {
            "ids": np.fromiter(itertools.chain.from_iterable(row[prefix:] for row in rows), np.int64, tokens),
            "pos": np.arange(tokens, dtype=np.int64) - np.repeat(cu[:-1], lengths) + prefix,
            "cu": cu,
            "last": cu[1:] - 1,
            "cu_q": np.arange(slots + 1, dtype=np.int64),
        }
        if prefix:
            parts["own_index"] = np.arange(tokens, dtype=np.int64) + prefix * (np.repeat(np.arange(slots), lengths) + 1)
            parts["pre_index"] = ((cu[:-1] + prefix * np.arange(slots))[:, None] + np.arange(prefix)).ravel()
            parts["cu_k"] = cu + prefix * np.arange(slots + 1)
        flat = _staged(torch.from_numpy(np.concatenate(list(parts.values()))), device)
        flat = flat.to(device, non_blocking=flat.is_pinned())
        offset = 0
        for name, value in parts.items():
            setattr(self, name, flat[offset : offset + len(value)])
            offset += len(value)
        self.cu32 = self.cu.to(torch.int32)
        self.cu_q = self.cu_q.to(torch.int32)
        self.cu_k32 = self.cu_k.to(torch.int32) if prefix else self.cu32
        self.slots, self.tokens, self.prefix = slots, tokens, prefix
        self.max_len = max(lengths)
        self.lengths: list[int] | None = lengths


class Engine:
    def __init__(self, model: Model, block_v: int = 16, warps: int = 1) -> None:
        self.m = model
        self.kernels: Any
        if model.head.device.type == "cuda":
            from flash_attn import flash_attn_varlen_func  # ty: ignore[unresolved-import]

            from sie_server.adapters import _qwen3_5_kernels as kernels

            self.kernels, self.attention = kernels, flash_attn_varlen_func
        else:
            from sie_server.adapters import _qwen3_5_portable as portable

            self.kernels, self.attention = portable, portable.attention
        self.block_v, self.warps = block_v, warps
        self.quant = model.linear != "bf16"
        self.lora_rows: tuple[torch.Tensor, torch.Tensor] | None = None
        self.prefix_ids: list[int] = []
        self._prefix: dict[int, Any] = {}

    def prime(self, tokens: int) -> None:
        """Tune each linear's GEMM for every autotune row bucket up to ``tokens``, so no forward tunes on the
        request path. With a kernel cache, a later process reads the tuning results and the compiled kernels.
        """
        if self.m.head.device.type != "cuda":
            return
        from sie_server.adapters import _kernel_cache
        from sie_server.adapters._fp8_triton import _matmul, m_bucket
        from sie_server.adapters._lora_triton import _matmul_lora

        # Triton's own cache directory does not separate GPU products, whose best tiles differ.
        _matmul.cache_results = _matmul_lora.cache_results = _kernel_cache.enable()
        buckets = sorted({m_bucket(rows) for rows in range(1, tokens + 1)})
        seen = set()
        for layer in self.m.layers:
            for linear in layer.values():
                if not isinstance(linear, Linear) or linear.mode != "fp8_triton" or linear.qweight.shape in seen:
                    continue
                seen.add(linear.qweight.shape)
                for rows in buckets:
                    x = torch.randn(rows, linear.qweight.shape[1], device=linear.qweight.device, dtype=torch.bfloat16)
                    if linear.lora_a is not None:
                        slots = torch.arange(rows, device=x.device, dtype=torch.int32) // 24 % linear.lora_a.shape[0]
                        linear(x, slots)
                    linear(x)

    def set_prefix(self, ids: Sequence[int]) -> None:
        """Compute once the per-layer state of tokens that start every row; rows that start with them skip them.

        With LoRA slots the state is kept per slot, block ``lora_slots`` being the base model's; ``refresh_prefix``
        recomputes one slot's block in place after its adapter changes.
        """
        self.prefix_ids, self._prefix = [], {}
        if not ids:
            return
        capture = self._capture_prefix(ids, None)
        slots = getattr(self.m, "lora_slots", 0)
        if slots:
            blocks = [self._capture_prefix(ids, slot) for slot in range(slots)] + [capture]
            capture = {
                index: (
                    tuple(torch.stack([block[index][i] for block in blocks]) for i in range(2))
                    if isinstance(value, tuple)
                    else torch.stack([block[index] for block in blocks])
                )
                for index, value in capture.items()
            }
        self.prefix_ids, self._prefix = list(ids), capture

    def refresh_prefix(self, slot: int) -> None:
        """Recompute LoRA slot ``slot``'s prefix state in place, so recorded graphs read it on their next replay."""
        if not self.prefix_ids:
            return
        fresh = self._capture_prefix(self.prefix_ids, slot)
        for index, value in self._prefix.items():
            stacked: tuple[torch.Tensor, ...] = value if isinstance(value, tuple) else (value,)
            new: tuple[torch.Tensor, ...] = fresh[index] if isinstance(value, tuple) else (fresh[index],)
            for block, state in zip(stacked, new, strict=True):
                block[slot].copy_(state)

    def _capture_prefix(self, ids: Sequence[int], slot: int | None) -> dict[int, Any]:
        capture: dict[int, Any] = {}
        device = self.m.head.device
        saved = self.lora_rows
        if slot is not None:
            self.lora_rows = (
                torch.full((len(ids),), slot, dtype=torch.int32, device=device),
                torch.full((1,), slot, dtype=torch.int32, device=device),
            )
        try:
            self._forward_fused(Packed([list(ids)], device), capture)
        finally:
            self.lora_rows = saved
        return capture

    def _forward_fused(self, b: Any, capture: dict[int, Any] | None = None, every_token: bool = False) -> torch.Tensor:
        """Label logits ``[rows, labels]``, or with ``every_token`` the final hidden states ``[tokens, hidden]``."""
        kk, m, quant = self.kernels, self.m, self.quant
        shared = self._prefix if getattr(b, "prefix", 0) else None
        heads = (m.hk, m.hv, m.dk, m.dv)
        qkv_width, value_width = 2 * m.hk * m.dk + m.hv * m.dv, m.hv * m.dv
        hidden, residual = m.embed[b.ids], None
        lengths = b.lengths
        if not getattr(b, "masked", False) and any(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("Rows must run longest first")
        final = len(m.layers) - 1 if m.types[-1] != "linear_attention" and not every_token else None
        tok_rows, slot_rows = self.lora_rows if self.lora_rows is not None else (None, None)
        for index, (layer, kind) in enumerate(zip(m.layers, m.types, strict=True)):
            x, residual = kk.add_norm(hidden, residual, layer["in_norm"], m.eps, quant)
            if kind == "linear_attention":
                proj = layer["in_proj"](x, tok_rows)
                if capture is not None:
                    capture[index] = proj
                prefix = shared[index] if shared else None
                select = (
                    b.prefix_sel if prefix is not None and prefix.dim() == 3 and getattr(b, "masked", False) else None
                )
                if prefix is not None and prefix.dim() == 3 and select is None:
                    prefix = prefix[-1]
                if getattr(b, "masked", False):
                    out = kk.gdn_masked(
                        proj,
                        layer["conv"],
                        layer["conv_bias"],
                        layer["A_log"],
                        layer["dt_bias"],
                        b.cu,
                        b.slots,
                        heads,
                        b.bounds,
                        block_v=self.block_v,
                        num_warps=self.warps,
                        ieee=False,
                        prefix=prefix,
                        prefix_select=select,
                    )
                else:
                    out = kk.gdn_grouped(
                        proj,
                        layer["conv"],
                        layer["conv_bias"],
                        layer["A_log"],
                        layer["dt_bias"],
                        b.cu,
                        b.lengths,
                        heads,
                        block_v=self.block_v,
                        num_warps=self.warps,
                        ieee=False,
                        prefix=prefix,
                    )
                z = proj[:, qkv_width : qkv_width + value_width]
                hidden = layer["out_proj"](kk.gated_norm(out, z, layer["gnorm"], m.eps, m.hv, quant), tok_rows)
            elif index == final:
                hidden = self._attention_fused(layer, x, b, True, index, capture)
                residual = residual[b.last]
            else:
                hidden = self._attention_fused(layer, x, b, False, index, capture)
            x, residual = kk.add_norm(hidden, residual, layer["post_norm"], m.eps, quant)
            mlp_rows = slot_rows if index == final else tok_rows
            hidden = layer["down"](kk.silu_mul(layer["gate_up"](x, mlp_rows), quant), mlp_rows)
        normed = kk.add_norm(hidden, residual, m.final_norm, m.eps, False)[0]
        if every_token:
            return normed
        last = (normed if final is not None else normed[b.last]).float()
        if slot_rows is None or getattr(m, "heads", None) is None:
            return last @ m.head.t()
        slots, labels = m.heads.shape[0], m.heads.shape[1]
        per = (last @ m.heads.flatten(0, 1).t()).view(-1, slots, labels)
        pick = per.gather(1, slot_rows.long().clamp_min(0)[:, None, None].expand(-1, 1, labels)).squeeze(1)
        return torch.where(slot_rows[:, None] >= 0, pick, last @ m.head.t())

    def _attention_fused(
        self,
        layer: dict[str, Any],
        x: Any,
        b: Any,
        last_only: bool = False,
        index_: int = -1,
        capture: dict[int, Any] | None = None,
    ) -> torch.Tensor:
        kk, m = self.kernels, self.m
        tok_rows, slot_rows = self.lora_rows if self.lora_rows is not None else (None, None)
        qkv = layer["qkv"](x, tok_rows)
        tokens, width = qkv.shape[0], m.nh * m.hd * 2
        index = b.last if last_only else None
        q = kk.norm_rope(qkv, 0, 2 * m.hd, m.nh, m.hd, m.rotary, b.pos, layer["q_norm"], m.inv_freq, m.eps, index)
        key = kk.norm_rope(qkv, width, m.hd, m.nkv, m.hd, m.rotary, b.pos, layer["k_norm"], m.inv_freq, m.eps)
        v = qkv[:, width + m.nkv * m.hd :].view(tokens, m.nkv, m.hd)
        if capture is not None:
            capture[index_] = (key, v.contiguous())
        max_k = b.max_len
        if getattr(b, "prefix", 0):
            shared_k, shared_v = self._prefix[index_]
            rows = tokens + b.slots * b.prefix
            full_k, full_v = key.new_empty(rows, m.nkv, m.hd), key.new_empty(rows, m.nkv, m.hd)
            full_k.index_copy_(0, b.own_index, key)
            full_v.index_copy_(0, b.own_index, v)
            if shared_k.dim() == 4 and getattr(b, "masked", False):
                pick = b.prefix_sel.long()
                full_k.index_copy_(0, b.pre_index, shared_k[pick].reshape(-1, m.nkv, m.hd))
                full_v.index_copy_(0, b.pre_index, shared_v[pick].reshape(-1, m.nkv, m.hd))
            else:
                if shared_k.dim() == 4:
                    shared_k, shared_v = shared_k[-1], shared_v[-1]
                full_k.index_copy_(0, b.pre_index, shared_k.repeat(b.slots, 1, 1))
                full_v.index_copy_(0, b.pre_index, shared_v.repeat(b.slots, 1, 1))
            key, v, max_k = full_k, full_v, b.max_len + b.prefix
        # Told that no row has more than one query, FlashAttention may split the keys of a call with few rows, which
        # rounds differently from the same rows in a larger call. It never splits when the limit is two.
        max_q = 2 if last_only else max(2, b.max_len)
        out = self.attention(
            q,
            key,
            v,
            b.cu_q if last_only else b.cu32,
            b.cu_k32 if getattr(b, "prefix", 0) else b.cu32,
            max_q,
            max_k,
            softmax_scale=m.hd**-0.5,
            causal=True,
        )
        return layer["o_proj"](
            kk.gate(out.reshape(q.shape[0], -1), qkv, m.hd, 2 * m.hd, m.nh, m.hd, index, self.quant),
            slot_rows if last_only else tok_rows,
        )

    def hidden_states(self, rows: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Final hidden states ``[tokens, hidden]`` of packed ``rows``, which run longest first, and their token ids."""
        batch = Packed(rows, self.m.head.device)
        return self._forward_fused(batch, every_token=True), batch.ids

    def run_exact(self, rows: Sequence[Sequence[int]], adapters: Sequence[int] | None = None) -> torch.Tensor:
        """Eager forward over exactly these rows (no filler); returns ``[len(rows), labels]``. With ``adapters`` (a
        LoRA slot or -1 per row) every row runs from its first token, without the shared prefix.
        """
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        ordered = [rows[i] for i in order]
        device = self.m.head.device
        saved = self.lora_rows
        if adapters is not None:
            per_row = torch.tensor([adapters[i] for i in order], dtype=torch.int32)
            lengths = torch.tensor([len(row) for row in ordered])
            self.lora_rows = (per_row.repeat_interleave(lengths).to(device), per_row.to(device))
            shared = 0
        else:
            ids, size = self.prefix_ids, len(self.prefix_ids)
            shared = size if size and all(len(row) > size and list(row[:size]) == ids for row in ordered) else 0
        try:
            logits = self._forward_fused(Packed(ordered, device, shared))
        finally:
            self.lora_rows = saved
        inverse = torch.empty(len(order), dtype=torch.long)
        inverse[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order))
        return logits[inverse.to(logits.device)]


class Bucket:
    """Static buffers for up to ``tokens`` own tokens in up to ``slots`` rows, for one CUDA graph.

    Rows are packed exactly, longest first; tokens a batch leaves unused go to filler rows and unused slots stay empty,
    so every buffer has a fixed size and every kernel a fixed grid. Filler rows fit the smallest delta-rule group. Behind
    a shared prefix that fills that group they are as long as the prefix, because each of them runs the whole prefix. The
    delta rule's group boundaries go to the device with the batch (``gdn_masked``).
    """

    masked = True

    def __init__(
        self, tokens: int, slots: int, max_len: int, device: torch.device, prefix: int, base_block: int = 0
    ) -> None:
        self.filler = GROUPS[0] - prefix if prefix < GROUPS[0] else min(prefix, max_len)
        slots = max(slots, 1 + -(-(tokens - 1) // self.filler))
        self.tokens, self.slots, self.max_len, self.prefix = tokens, slots, max_len, prefix
        self.base_block = base_block
        self.lengths: list[int] | None = None
        sizes = {"ids": tokens, "pos": tokens, "cu": slots + 1, "last": slots, "bounds": len(GROUPS) + 2}
        if prefix:
            sizes.update(own_index=tokens, pre_index=slots * prefix)
        self._sizes = sizes
        self._long = torch.zeros(sum(sizes.values()), dtype=torch.long, device=device)
        self._int = torch.zeros(2 * (slots + 1), dtype=torch.int32, device=device)
        offset = 0
        for name, size in sizes.items():
            setattr(self, name, self._long[offset : offset + size])
            offset += size
        self.cu32 = self._int[: slots + 1]
        self.cu_k32 = self._int[slots + 1 :] if prefix else self.cu32
        self.cu_q = torch.arange(slots + 1, dtype=torch.int32, device=device)
        self._adapters = torch.full((tokens + 2 * slots,), -1, dtype=torch.int32, device=device)
        self.adapter_tok = self._adapters[:tokens]
        self.adapter_slot = self._adapters[tokens : tokens + slots]
        self.prefix_sel = self._adapters[tokens + slots :]
        self.prefix_sel.fill_(base_block)

    def fits(self, rows: Sequence[Sequence[int]]) -> bool:
        used = sum(map(len, rows))
        spare = self.tokens - used
        return spare >= 0 and len(rows) + -(-spare // self.filler) <= self.slots and max(map(len, rows)) <= self.max_len

    def fill(self, rows: Sequence[Sequence[int]], adapters: Sequence[int] | None = None) -> None:
        lengths = [len(row) for row in rows]
        spare = self.tokens - sum(lengths)
        filler = self.filler
        every = lengths + [filler] * (spare // filler) + ([spare % filler] if spare % filler else [])
        used = len(every)
        every += [0] * (self.slots - len(every))
        prefix, slots, tokens = self.prefix, self.slots, self.tokens
        cu = np.zeros(slots + 1, dtype=np.int64)
        np.cumsum(every, out=cu[1:])
        ids = np.zeros(tokens, dtype=np.int64)
        ids[: cu[len(rows)]] = np.fromiter(itertools.chain.from_iterable(rows), np.int64, int(cu[len(rows)]))
        full = np.asarray(lengths, dtype=np.int64) + prefix
        bounds = [0, *(int(np.count_nonzero(full > window)) for window in reversed(GROUPS)), used]
        parts = [
            ids,
            np.arange(tokens, dtype=np.int64) - np.repeat(cu[:-1], every) + prefix,
            cu,
            np.maximum(cu[1:] - 1, 0),
            np.asarray(bounds, dtype=np.int64),
        ]
        if prefix:
            parts.append(np.arange(tokens, dtype=np.int64) + prefix * (np.repeat(np.arange(slots), every) + 1))
            parts.append(((cu[:-1] + prefix * np.arange(slots))[:, None] + np.arange(prefix)).ravel())
        cu_k = cu + prefix * np.arange(slots + 1)
        per_slot = np.full(slots, -1, dtype=np.int32)
        if adapters is not None:
            per_slot[: len(rows)] = np.asarray(adapters, dtype=np.int32)
        blocks = np.where(per_slot >= 0, per_slot, self.base_block).astype(np.int32)
        self._adapters.copy_(
            torch.from_numpy(np.concatenate([np.repeat(per_slot, every), per_slot, blocks])).pin_memory(),
            non_blocking=True,
        )
        self._long.copy_(torch.from_numpy(np.concatenate(parts)).pin_memory(), non_blocking=True)
        self._int.copy_(torch.from_numpy(np.concatenate([cu, cu_k]).astype(np.int32)).pin_memory(), non_blocking=True)


class PackedGraphs:
    """One CUDA graph per token bucket for exact packed batches (filler rows absorb the bucket's spare tokens)."""

    def __init__(self, engine: Engine, buckets: Sequence[int], max_len: int, device: torch.device) -> None:
        self.engine, self.prefix = engine, list(engine.prefix_ids)
        own = max(max_len - len(self.prefix), FILLER)
        base = getattr(engine.m, "lora_slots", 0)
        self.batches = {t: Bucket(t, t // 3 + 8, own, device, len(self.prefix), base) for t in sorted(buckets)}
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.outputs: dict[int, torch.Tensor] = {}
        self.largest = max(self.batches)

    def capture(self, sample: Sequence[Sequence[int]]) -> None:
        size = len(self.prefix)
        own = [list(row[size:]) for row in sample if len(row) > size]
        own.sort(key=len, reverse=True)
        pool = torch.cuda.graph_pool_handle()
        for tokens in sorted(self.batches, reverse=True):
            batch = self.batches[tokens]
            rows, used = [], 0
            for row in own:
                row = row[: batch.max_len]
                if used + len(row) <= tokens and batch.fits([*rows, row]):
                    rows.append(row)
                    used += len(row)
            batch.fill(rows or [[0]])
            self.engine.lora_rows = (batch.adapter_tok, batch.adapter_slot)
            for _ in range(2):
                self.engine._forward_fused(batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with RECORDING_LOCK, torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                self.outputs[tokens] = self.engine._forward_fused(batch)
            self.engine.lora_rows = None
            self.graphs[tokens] = graph
        torch.cuda.synchronize()

    def run(self, rows: Sequence[Sequence[int]], adapters: Sequence[int] | None = None) -> torch.Tensor | None:
        """Logits for ``rows``, longest first; with ``adapters`` (a LoRA slot or -1 per row) rows need only be ordered
        by delta-rule length group, so rows of one adapter can sit together.
        """
        size = len(self.prefix)
        if size and not all(len(row) > size and list(row[:size]) == self.prefix for row in rows):
            return None
        own = [row[size:] for row in rows]
        if adapters is None and any(len(a) < len(b) for a, b in itertools.pairwise(own)):
            return None
        if adapters is not None and any(
            group_of(len(a) + size) < group_of(len(b) + size) for a, b in itertools.pairwise(own)
        ):
            return None
        for tokens, batch in self.batches.items():
            if batch.fits(own):
                batch.fill(own, adapters)
                self.graphs[tokens].replay()
                return self.outputs[tokens][: len(own)]
        return None
