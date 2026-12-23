# Triton reads a kernel's parameter annotations itself, so the kernels' pointer and size arguments stay
# unannotated, and block sizes and other compile-time constants keep Triton's upper-case names.
# ruff: noqa: ANN001, ANN202, N803
"""Fused Triton kernels for the Qwen3.5 label-token forward over many short packed sequences.

``gdn``: the causal depthwise convolution, SiLU, q/k L2 norm, gating and the delta-rule recurrence of a Gated
DeltaNet block in one kernel, read straight from the input projection's output and parallel over (value block,
sequence, value head). Each program walks its sequence's tokens and keeps the convolution window in registers, so
the packed layout needs no chunk table and an empty slot costs one program that exits at once.

``gated_norm``, ``add_norm`` and ``silu_mul`` run one program per token and either write bf16 or quantize the row
for an FP8 GEMM (per-token scale ``amax / 448``).
"""

from __future__ import annotations

from typing import Any

import torch
import triton  # ty: ignore[unresolved-import]
import triton.language as tl  # ty: ignore[unresolved-import]

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


@triton.jit
def _softplus(x):
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _gdn_kernel(
    proj,
    pre,
    stride_t,
    conv_w,
    conv_b,
    a_log,
    dt_bias,
    out,
    cu,
    scale,
    lo,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRE: tl.constexpr,
    MASKED: tl.constexpr,
    pre_sel=None,
    SEL: tl.constexpr = False,
):
    """Gated delta rule recurrence for one sequence, value head and value block; with ``MASKED`` only sequences
    that have tokens of their own and are longer than ``lo`` (prefix included) run. With ``SEL`` the prefix of sequence
    ``n`` is block ``pre_sel[n]``.
    """
    # One grid dimension: CUDA's second and third stop at 65,535, which sequences times heads can pass.
    i = tl.program_id(0)
    i_v, i_nh = i % (V // BV), i // (V // BV)
    i_n, i_hv = i_nh // HV, i_nh % HV
    if SEL:
        pre += tl.load(pre_sel + i_n).to(tl.int64) * PRE * stride_t
    bos = tl.load(cu + i_n).to(tl.int64)
    eos = tl.load(cu + i_n + 1).to(tl.int64)
    if MASKED:
        if (eos > bos) & (eos - bos + PRE > lo):
            _gdn_recurrence(
                proj,
                pre,
                stride_t,
                conv_w,
                conv_b,
                a_log,
                dt_bias,
                out,
                scale,
                i_v,
                i_hv,
                bos,
                eos,
                H,
                HV,
                K,
                V,
                BV,
                B_OFF,
                A_OFF,
                HAS_BIAS,
                PRE,
            )
    else:
        _gdn_recurrence(
            proj,
            pre,
            stride_t,
            conv_w,
            conv_b,
            a_log,
            dt_bias,
            out,
            scale,
            i_v,
            i_hv,
            bos,
            eos,
            H,
            HV,
            K,
            V,
            BV,
            B_OFF,
            A_OFF,
            HAS_BIAS,
            PRE,
        )


@triton.jit
def _gdn_recurrence(
    proj,
    pre,
    stride_t,
    conv_w,
    conv_b,
    a_log,
    dt_bias,
    out,
    scale,
    i_v,
    i_hv,
    bos,
    eos,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PRE: tl.constexpr,
):
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    cq = i_h * K + o_k
    ck = H * K + i_h * K + o_k
    cv = 2 * H * K + i_hv * V + o_v
    wq0 = tl.load(conv_w + cq * 4).to(tl.float32)
    wq1 = tl.load(conv_w + cq * 4 + 1).to(tl.float32)
    wq2 = tl.load(conv_w + cq * 4 + 2).to(tl.float32)
    wq3 = tl.load(conv_w + cq * 4 + 3).to(tl.float32)
    wk0 = tl.load(conv_w + ck * 4).to(tl.float32)
    wk1 = tl.load(conv_w + ck * 4 + 1).to(tl.float32)
    wk2 = tl.load(conv_w + ck * 4 + 2).to(tl.float32)
    wk3 = tl.load(conv_w + ck * 4 + 3).to(tl.float32)
    wv0 = tl.load(conv_w + cv * 4).to(tl.float32)
    wv1 = tl.load(conv_w + cv * 4 + 1).to(tl.float32)
    wv2 = tl.load(conv_w + cv * 4 + 2).to(tl.float32)
    wv3 = tl.load(conv_w + cv * 4 + 3).to(tl.float32)
    if HAS_BIAS:
        bq = tl.load(conv_b + cq).to(tl.float32)
        bk = tl.load(conv_b + ck).to(tl.float32)
        bv = tl.load(conv_b + cv).to(tl.float32)
    else:
        bq = tl.zeros([K], dtype=tl.float32)
        bk = tl.zeros([K], dtype=tl.float32)
        bv = tl.zeros([BV], dtype=tl.float32)
    neg_a = -tl.exp(tl.load(a_log + i_hv).to(tl.float32))
    dtb = tl.load(dt_bias + i_hv).to(tl.float32)
    q1 = tl.zeros([K], dtype=tl.float32)
    q2 = tl.zeros([K], dtype=tl.float32)
    q3 = tl.zeros([K], dtype=tl.float32)
    k1 = tl.zeros([K], dtype=tl.float32)
    k2 = tl.zeros([K], dtype=tl.float32)
    k3 = tl.zeros([K], dtype=tl.float32)
    v1 = tl.zeros([BV], dtype=tl.float32)
    v2 = tl.zeros([BV], dtype=tl.float32)
    v3 = tl.zeros([BV], dtype=tl.float32)
    h = tl.zeros([K, BV], dtype=tl.float32)
    po = out + (bos * HV + i_hv) * V + o_v
    for t in tl.range(0, eos - bos + PRE):
        if t < PRE:
            p = pre + t * stride_t
        else:
            p = proj + (bos + t - PRE) * stride_t
        xq = tl.load(p + cq).to(tl.float32)
        xk = tl.load(p + ck).to(tl.float32)
        xv = tl.load(p + cv).to(tl.float32)
        b_raw = tl.load(p + B_OFF + i_hv).to(tl.float32)
        a_raw = tl.load(p + A_OFF + i_hv).to(tl.float32)
        q = wq3 * xq + wq2 * q1 + wq1 * q2 + wq0 * q3 + bq
        k = wk3 * xk + wk2 * k1 + wk1 * k2 + wk0 * k3 + bk
        v = wv3 * xv + wv2 * v1 + wv1 * v2 + wv0 * v3 + bv
        q3, q2, q1 = q2, q1, xq
        k3, k2, k1 = k2, k1, xk
        v3, v2, v1 = v2, v1, xv
        q = q * tl.sigmoid(q)
        k = k * tl.sigmoid(k)
        v = v * tl.sigmoid(v)
        q = q * (scale / tl.sqrt(tl.sum(q * q) + 1e-6))
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        beta = tl.sigmoid(b_raw)
        h *= tl.exp(neg_a * _softplus(a_raw + dtb))
        v = beta * (v - tl.sum(h * k[:, None], 0))
        h += k[:, None] * v[None, :]
        if t >= PRE:
            tl.store(po, tl.sum(h * q[:, None], 0).to(po.dtype.element_ty))
            po += HV * V


@triton.jit
def _row_ptr(proj, pre, stride_t, bos, pos, PRE: tl.constexpr):
    """Address of logical position ``pos``: the first ``PRE`` positions are the shared prefix rows."""
    if PRE > 0:
        return tl.where(pos < PRE, pre + pos * stride_t, proj + (bos + pos - PRE) * stride_t)
    return proj + (bos + pos) * stride_t


@triton.jit
def _conv_rows(proj, pre, stride_t, bos, valid, pos, cols, conv_w, conv_b, HAS_BIAS: tl.constexpr, PRE: tl.constexpr):
    """SiLU(causal depthwise conv) for a [BT, C] block: tap j reads the token j steps back in the same sequence."""
    acc = tl.zeros([pos.shape[0], cols.shape[0]], dtype=tl.float32)
    for j in tl.static_range(4):
        ok = valid & (pos >= j)
        src = _row_ptr(proj, pre, stride_t, bos, pos - j, PRE)
        x = tl.load(src[:, None] + cols[None, :], mask=ok[:, None], other=0.0)
        acc += x.to(tl.float32) * tl.load(conv_w + cols * 4 + (3 - j)).to(tl.float32)[None, :]
    if HAS_BIAS:
        acc += tl.load(conv_b + cols).to(tl.float32)[None, :]
    return acc * tl.sigmoid(acc)


# Triton compiles a kernel again for every alignment of a pointer and for integers that are 1 or a multiple of 16. This
# kernel takes seconds to compile, and these arguments only locate a sequence.
@triton.jit(do_not_specialize=["cu", "first", "bounds", "group", "pre_sel"])
def _gdn_short_kernel(
    proj,
    pre,
    stride_t,
    conv_w,
    conv_b,
    a_log,
    dt_bias,
    out,
    cu,
    first,
    scale,
    bounds,
    group,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    LEVELS: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IEEE: tl.constexpr,
    PRE: tl.constexpr,
    MASKED: tl.constexpr,
    pre_sel=None,
    SEL: tl.constexpr = False,
):
    """Closed form of the gated delta rule for one sequence of at most BT tokens and one key head.

    With cumulative log decay G and N[t, s] = -beta_t exp(G_t - G_s) k_t.k_s (s < t), the updates are
    U = (I - N)^-1 diag(beta) V (``_unit_lower_inverse``) and the output O = (Q K^T * exp(G_t - G_s), s <= t) U.
    Both value heads that share the key head run in this program.
    """
    i_h = tl.program_id(1)
    if MASKED:
        i_n = tl.load(bounds + group) + tl.program_id(0)
        if i_n < tl.load(bounds + group + 1):
            if SEL:
                pre += tl.load(pre_sel + i_n).to(tl.int64) * PRE * stride_t
            bos = tl.load(cu + i_n).to(tl.int64)
            length = (tl.load(cu + i_n + 1) - bos).to(tl.int64) + PRE
            _gdn_closed(
                proj,
                pre,
                stride_t,
                conv_w,
                conv_b,
                a_log,
                dt_bias,
                out,
                scale,
                i_h,
                bos,
                length,
                H,
                HV,
                K,
                V,
                BT,
                LEVELS,
                B_OFF,
                A_OFF,
                HAS_BIAS,
                IEEE,
                PRE,
            )
    else:
        i_n = first + tl.program_id(0)
        bos = tl.load(cu + i_n).to(tl.int64)
        length = (tl.load(cu + i_n + 1) - bos).to(tl.int64) + PRE
        _gdn_closed(
            proj,
            pre,
            stride_t,
            conv_w,
            conv_b,
            a_log,
            dt_bias,
            out,
            scale,
            i_h,
            bos,
            length,
            H,
            HV,
            K,
            V,
            BT,
            LEVELS,
            B_OFF,
            A_OFF,
            HAS_BIAS,
            IEEE,
            PRE,
        )


@triton.jit
def _gdn_closed(
    proj,
    pre,
    stride_t,
    conv_w,
    conv_b,
    a_log,
    dt_bias,
    out,
    scale,
    i_h,
    bos,
    length,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    LEVELS: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IEEE: tl.constexpr,
    PRE: tl.constexpr,
):
    t = tl.arange(0, BT)
    valid = t < length
    src = _row_ptr(proj, pre, stride_t, bos, t, PRE)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    q = _conv_rows(proj, pre, stride_t, bos, valid, t, i_h * K + o_k, conv_w, conv_b, HAS_BIAS, PRE)
    k = _conv_rows(proj, pre, stride_t, bos, valid, t, H * K + i_h * K + o_k, conv_w, conv_b, HAS_BIAS, PRE)
    q = tl.where(valid[:, None], q * (scale / tl.sqrt(tl.sum(q * q, 1) + 1e-6))[:, None], 0.0)
    k = tl.where(valid[:, None], k / tl.sqrt(tl.sum(k * k, 1) + 1e-6)[:, None], 0.0)
    kk = tl.dot(k, tl.trans(k), input_precision="ieee" if IEEE else "tf32")
    qk = tl.dot(q, tl.trans(k), input_precision="ieee" if IEEE else "tf32")
    lower = t[:, None] > t[None, :]
    causal = t[:, None] >= t[None, :]
    for j in tl.static_range(HV // H):
        i_hv = i_h * (HV // H) + j
        v = _conv_rows(proj, pre, stride_t, bos, valid, t, 2 * H * K + i_hv * V + o_v, conv_w, conv_b, HAS_BIAS, PRE)
        a_raw = tl.load(src + A_OFF + i_hv, mask=valid, other=0.0).to(tl.float32)
        b_raw = tl.load(src + B_OFF + i_hv, mask=valid, other=0.0).to(tl.float32)
        g = -tl.exp(tl.load(a_log + i_hv).to(tl.float32)) * _softplus(a_raw + tl.load(dt_bias + i_hv).to(tl.float32))
        cum = tl.cumsum(tl.where(valid, g, 0.0), 0)
        beta = tl.where(valid, tl.sigmoid(b_raw), 0.0)
        decay = tl.exp(tl.where(causal, cum[:, None] - cum[None, :], -float("inf")))
        inverse = _unit_lower_inverse(tl.where(lower, -beta[:, None] * decay * kk, 0.0), t, LEVELS)
        u = tl.dot(inverse, beta[:, None] * v, input_precision="ieee" if IEEE else "tf32")
        o = tl.dot(qk * decay, u, input_precision="ieee" if IEEE else "tf32")
        tl.store(
            out + ((bos + t - PRE) * HV + i_hv)[:, None] * V + o_v[None, :],
            o.to(out.dtype.element_ty),
            mask=(valid & (t >= PRE))[:, None],
        )


@triton.jit
def _unit_lower_inverse(n, t, LEVELS: tl.constexpr):
    """``(I - N)^-1`` for a strictly lower triangular ``N`` of ``16 * 2**LEVELS`` rows: forward substitution inside
    each 16-row diagonal block, then ``LEVELS`` doublings ``X += X N' X`` that join neighbouring blocks, ``N'`` being
    ``N`` from the first block of a pair to the second. Every intermediate is the inverse of a diagonal block of
    ``I - N`` and stays bounded; the powers of ``N`` in a series do not.
    """
    rows, cols = t[:, None], t[None, :]
    same = rows // 16 == cols // 16
    inner = tl.where(same, n, 0.0)
    x = tl.where(rows == cols, 1.0, 0.0)
    for r in tl.static_range(15):
        col = tl.sum(tl.where(cols % 16 == r, inner, 0.0), 1)
        row = tl.sum(tl.where(rows % 16 == r, x, 0.0), 0)
        x += tl.where(same, col[:, None] * row[None, :], 0.0)
    for level in tl.static_range(LEVELS):
        row_block, col_block = rows // (16 << level), cols // (16 << level)
        join = (row_block // 2 == col_block // 2) & (row_block % 2 == 1) & (col_block % 2 == 0)
        x += tl.dot(tl.dot(x, tl.where(join, n, 0.0), input_precision="ieee"), x, input_precision="ieee")
    return x


def gdn_grouped(
    proj: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu: torch.Tensor,
    lengths: list[int],
    heads: tuple[int, int, int, int],
    groups: tuple[tuple[int, int], ...] = ((16, 4), (32, 4)),
    block_v: int = 16,
    num_warps: int = 1,
    ieee: bool = True,
    prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """``gdn`` for rows sorted longest first: the closed form per length group ``(BT, warps)``, the recurrence above.

    Group bounds apply to the sequence length including the ``prefix`` rows.
    """
    h, hv, k, v = heads
    pre = 0 if prefix is None else prefix.shape[0]
    prefix = proj if prefix is None else prefix
    out = torch.empty(proj.shape[0], hv * v, dtype=torch.bfloat16, device=proj.device)
    qkv = 2 * h * k + hv * v
    common = {
        "H": h,
        "HV": hv,
        "K": k,
        "V": v,
        "B_OFF": qkv + hv * v,
        "A_OFF": qkv + hv * v + hv,
        "HAS_BIAS": conv_b is not None,
        "PRE": pre,
    }
    bias = conv_b if conv_b is not None else conv_w
    count = len(lengths)
    long_rows = sum(1 for n in lengths if n + pre > (groups[-1][0] if groups else 0))
    if long_rows:
        _gdn_kernel[(v // block_v * long_rows * hv,)](
            proj,
            prefix,
            proj.stride(0),
            conv_w,
            bias,
            a_log,
            dt_bias,
            out,
            cu,
            k**-0.5,
            0,
            BV=block_v,
            MASKED=False,
            num_warps=num_warps,
            **common,
        )
    start = long_rows
    bounds = [0, *(group[0] for group in groups)]
    for (bt, warps), lower in zip(reversed(groups), reversed(bounds[:-1]), strict=True):
        end = start
        while end < count and lengths[end] + pre > lower:
            end += 1
        if end > start:
            _gdn_short_kernel[(end - start, h)](
                proj,
                prefix,
                proj.stride(0),
                conv_w,
                bias,
                a_log,
                dt_bias,
                out,
                cu,
                start,
                k**-0.5,
                cu,
                0,
                BT=bt,
                MASKED=False,
                LEVELS=(bt // 16).bit_length() - 1,
                IEEE=ieee,
                num_warps=warps,
                **common,
            )
        start = end
    return out


def gdn_masked(
    proj: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu: torch.Tensor,
    slots: int,
    heads: tuple[int, int, int, int],
    bounds: torch.Tensor,
    groups: tuple[tuple[int, int], ...] = ((16, 4), (32, 4)),
    block_v: int = 16,
    num_warps: int = 1,
    ieee: bool = True,
    prefix: torch.Tensor | None = None,
    prefix_select: torch.Tensor | None = None,
) -> torch.Tensor:
    """``gdn_grouped`` with the group boundaries on the device, for CUDA graphs.

    Sequences are ordered by length group, longest group first; ``bounds[i]:bounds[i + 1]`` are the sequences of the
    recurrence (``i = 0``) and of the closed-form groups from the longest window down. Each launch covers the most
    sequences its group can hold in ``proj``'s tokens. With ``prefix_select``, ``prefix`` is ``[blocks, PRE, width]``
    and sequence ``n`` reads block ``prefix_select[n]``.
    """
    h, hv, k, v = heads
    out = torch.empty(proj.shape[0], hv * v, dtype=torch.bfloat16, device=proj.device)
    qkv = 2 * h * k + hv * v
    pre = 0 if prefix is None else prefix.shape[-2]
    common = {
        "H": h,
        "HV": hv,
        "K": k,
        "V": v,
        "B_OFF": qkv + hv * v,
        "A_OFF": qkv + hv * v + hv,
        "HAS_BIAS": conv_b is not None,
        "PRE": pre,
        "MASKED": True,
        "pre_sel": prefix_select,
        "SEL": prefix_select is not None,
    }
    bias = conv_b if conv_b is not None else conv_w
    prefix = proj if prefix is None else prefix
    tokens = proj.shape[0]

    def most(window: int) -> int:
        return max(1, min(slots, tokens // max(1, window + 1 - pre)))

    _gdn_kernel[(v // block_v * most(groups[-1][0]) * hv,)](
        proj,
        prefix,
        proj.stride(0),
        conv_w,
        bias,
        a_log,
        dt_bias,
        out,
        cu,
        k**-0.5,
        groups[-1][0],
        BV=block_v,
        num_warps=num_warps,
        **common,
    )
    windows = [0, *(group[0] for group in groups)]
    for index, ((bt, warps), lower) in enumerate(zip(reversed(groups), reversed(windows[:-1]), strict=True)):
        _gdn_short_kernel[(most(lower) if lower else slots, h)](
            proj,
            prefix,
            proj.stride(0),
            conv_w,
            bias,
            a_log,
            dt_bias,
            out,
            cu,
            0,
            k**-0.5,
            bounds,
            index + 1,
            BT=bt,
            LEVELS=(bt // 16).bit_length() - 1,
            IEEE=ieee,
            num_warps=warps,
            **common,
        )
    return out


@triton.jit
def _gated_norm_kernel(
    o,
    z,
    z_stride,
    w,
    out,
    scale_out,
    eps,
    HV: tl.constexpr,
    HV_TILE: tl.constexpr,
    V: tl.constexpr,
    QUANT: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, HV_TILE)[:, None]
    cols = tl.arange(0, V)[None, :]
    real = rows < HV
    x = tl.load(o + t * HV * V + rows * V + cols, mask=real, other=0.0).to(tl.float32)
    g = tl.load(z + t * z_stride + rows * V + cols, mask=real, other=0.0).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, 1) / V + eps)[:, None] * tl.load(w + cols).to(tl.float32)
    y = x * g * tl.sigmoid(g)
    if QUANT:
        s = tl.maximum(tl.max(tl.max(tl.where(real, tl.abs(y), 0.0), 1), 0), 1e-12) / 448.0
        tl.store(out + t * HV * V + rows * V + cols, (y / s).to(tl.float8e4nv), mask=real)
        tl.store(scale_out + t, s)
    else:
        tl.store(out + t * HV * V + rows * V + cols, y.to(tl.bfloat16), mask=real)


def gated_norm(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, heads: int, quant: bool) -> Any:
    """``rmsnorm(o per head) * weight * silu(z)``; ``z`` may be a strided column slice of the projection."""
    tokens, width = o.shape
    dim = width // heads
    out = torch.empty(tokens, width, dtype=FP8 if quant else torch.bfloat16, device=o.device)
    scale = torch.empty(tokens, 1, dtype=torch.float32, device=o.device) if quant else out
    _gated_norm_kernel[(tokens,)](
        o,
        z,
        z.stride(0),
        weight,
        out,
        scale,
        eps,
        HV=heads,
        HV_TILE=triton.next_power_of_2(heads),
        V=dim,
        QUANT=quant,
        num_warps=8,
    )
    return (out, scale) if quant else out


@triton.jit
def _add_norm_kernel(
    x,
    res,
    res_out,
    w,
    out,
    scale_out,
    eps,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr,
    QUANT: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x + t * N + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        v += tl.load(res + t * N + offs, mask=mask, other=0.0).to(tl.float32)
    vb = v.to(tl.bfloat16)
    tl.store(res_out + t * N + offs, vb, mask=mask)
    v = vb.to(tl.float32)
    y = v * tl.rsqrt(tl.sum(v * v) / N + eps) * tl.load(w + offs, mask=mask, other=0.0)
    if QUANT:
        s = tl.maximum(tl.max(tl.abs(y)), 1e-12) / 448.0
        tl.store(out + t * N + offs, (y / s).to(tl.float8e4nv), mask=mask)
        tl.store(scale_out + t, s)
    else:
        tl.store(out + t * N + offs, y.to(tl.bfloat16), mask=mask)


def add_norm(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float, quant: bool
) -> tuple[Any, torch.Tensor]:
    """``(rmsnorm(x + residual) * weight, x + residual)``; the norm output is FP8 with row scales when ``quant``."""
    tokens, width = x.shape
    res_out = torch.empty_like(x)
    out = torch.empty(tokens, width, dtype=FP8 if quant else torch.bfloat16, device=x.device)
    scale = torch.empty(tokens, 1, dtype=torch.float32, device=x.device) if quant else out
    _add_norm_kernel[(tokens,)](
        x,
        residual if residual is not None else x,
        res_out,
        weight,
        out,
        scale,
        eps,
        N=width,
        BLOCK=triton.next_power_of_2(width),
        HAS_RES=residual is not None,
        QUANT=quant,
        num_warps=8,
    )
    return ((out, scale) if quant else out), res_out


@triton.jit
def _silu_mul_kernel(gu, out, scale_out, WIDTH: tl.constexpr, BLOCK: tl.constexpr, QUANT: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    s = 1.0
    if QUANT:
        for start in tl.range(0, WIDTH, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            inside = offs < WIDTH
            g = tl.load(gu + t * 2 * WIDTH + offs, mask=inside, other=0.0).to(tl.float32)
            u = tl.load(gu + t * 2 * WIDTH + WIDTH + offs, mask=inside, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.abs(g * tl.sigmoid(g) * u))
        s = tl.maximum(tl.max(amax), 1e-12) / 448.0
        tl.store(scale_out + t, s)
    for start in tl.range(0, WIDTH, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        inside = offs < WIDTH
        g = tl.load(gu + t * 2 * WIDTH + offs, mask=inside, other=0.0).to(tl.float32)
        u = tl.load(gu + t * 2 * WIDTH + WIDTH + offs, mask=inside, other=0.0).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        if QUANT:
            tl.store(out + t * WIDTH + offs, (y / s).to(tl.float8e4nv), mask=inside)
        else:
            tl.store(out + t * WIDTH + offs, y.to(tl.bfloat16), mask=inside)


def silu_mul(gate_up: torch.Tensor, quant: bool) -> Any:
    """``silu(gate) * up`` for ``gate_up = [gate | up]``; FP8 with row scales when ``quant``."""
    tokens, width = gate_up.shape
    inner = width // 2
    out = torch.empty(tokens, inner, dtype=FP8 if quant else torch.bfloat16, device=gate_up.device)
    scale = torch.empty(tokens, 1, dtype=torch.float32, device=gate_up.device) if quant else out
    _silu_mul_kernel[(tokens,)](gate_up, out, scale, WIDTH=inner, BLOCK=2048, QUANT=quant, num_warps=8)
    return (out, scale) if quant else out


@triton.jit
def _norm_rope_kernel(
    src,
    src_stride,
    col,
    head_stride,
    index,
    pos,
    w,
    inv_freq,
    out,
    eps,
    NH: tl.constexpr,
    NH_TILE: tl.constexpr,
    HD: tl.constexpr,
    ROT: tl.constexpr,
    HAS_INDEX: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    row = tl.load(index + r).to(tl.int64) if HAS_INDEX else r
    heads = tl.arange(0, NH_TILE)[:, None]
    j = tl.arange(0, HD)[None, :]
    real = heads < NH
    half = ROT // 2
    partner = tl.where(j < half, j + half, tl.where(j < ROT, j - half, j))
    base = src + row * src_stride + col + heads * head_stride
    x = tl.load(base + j, mask=real, other=0.0).to(tl.float32)
    xp = tl.load(base + partner, mask=real, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / HD + eps)[:, None]
    y = x * rstd * tl.load(w + j)
    yp = xp * rstd * tl.load(w + partner)
    angle = tl.load(pos + row).to(tl.float32) * tl.load(inv_freq + (j % half), mask=j < ROT, other=0.0)
    rotated = tl.where(j < half, y * tl.cos(angle) - yp * tl.sin(angle), y * tl.cos(angle) + yp * tl.sin(angle))
    y = tl.where(j < ROT, rotated, y)
    tl.store(out + r * NH * HD + heads * HD + j, y.to(tl.bfloat16), mask=real)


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
    """Per-head RMSNorm then rotary embedding on the first ``rotary`` dims, read from columns of ``src``.

    Head ``h`` starts at column ``col + h * head_stride``; ``index`` picks the rows (default: every row).
    Returns ``[rows, heads, dim]`` bf16.
    """
    rows = src.shape[0] if index is None else index.shape[0]
    out = torch.empty(rows, heads, dim, dtype=torch.bfloat16, device=src.device)
    _norm_rope_kernel[(rows,)](
        src,
        src.stride(0),
        col,
        head_stride,
        index if index is not None else pos,
        pos,
        weight,
        inv_freq,
        out,
        eps,
        NH=heads,
        NH_TILE=triton.next_power_of_2(heads),
        HD=dim,
        ROT=rotary,
        HAS_INDEX=index is not None,
        num_warps=8,
    )
    return out


@triton.jit
def _gate_kernel(
    x,
    src,
    src_stride,
    col,
    head_stride,
    index,
    out,
    scale_out,
    NH: tl.constexpr,
    NH_TILE: tl.constexpr,
    HD: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    QUANT: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    row = tl.load(index + r).to(tl.int64) if HAS_INDEX else r
    heads = tl.arange(0, NH_TILE)[:, None]
    j = tl.arange(0, HD)[None, :]
    real = heads < NH
    g = tl.load(src + row * src_stride + col + heads * head_stride + j, mask=real, other=0.0).to(tl.float32)
    y = tl.load(x + r * NH * HD + heads * HD + j, mask=real, other=0.0).to(tl.float32) * tl.sigmoid(g)
    if QUANT:
        s = tl.maximum(tl.max(tl.max(tl.where(real, tl.abs(y), 0.0), 1), 0), 1e-12) / 448.0
        tl.store(out + r * NH * HD + heads * HD + j, (y / s).to(tl.float8e4nv), mask=real)
        tl.store(scale_out + r, s)
    else:
        tl.store(out + r * NH * HD + heads * HD + j, y.to(tl.bfloat16), mask=real)


def gate(
    x: torch.Tensor,
    src: torch.Tensor,
    col: int,
    head_stride: int,
    heads: int,
    dim: int,
    index: torch.Tensor | None,
    quant: bool,
) -> Any:
    """``x * sigmoid(gate)`` with the gate read per head from columns of ``src``; FP8 with row scales when ``quant``."""
    rows = x.shape[0]
    out = torch.empty(rows, heads * dim, dtype=FP8 if quant else torch.bfloat16, device=x.device)
    scale = torch.empty(rows, 1, dtype=torch.float32, device=x.device) if quant else out
    _gate_kernel[(rows,)](
        x,
        src,
        src.stride(0),
        col,
        head_stride,
        index if index is not None else x,
        out,
        scale,
        NH=heads,
        NH_TILE=triton.next_power_of_2(heads),
        HD=dim,
        HAS_INDEX=index is not None,
        QUANT=quant,
        num_warps=8,
    )
    return (out, scale) if quant else out
