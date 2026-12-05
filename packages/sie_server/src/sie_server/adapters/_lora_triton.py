# Triton reads a kernel's parameter annotations itself, so the kernels' pointer and size arguments stay
# unannotated, and block sizes and other compile-time constants keep Triton's upper-case names.
# ruff: noqa: ANN001, ANN202, N803
"""Per-row LoRA on the FP8 Triton GEMM.

Every row carries an adapter slot, or -1 for none. ``shrink`` computes ``x @ A[slot].T`` per row as partial sums over
slices of ``K``; ``matmul_lora`` adds the partials and then ``h @ B[slot].T`` in the GEMM's epilogue, so the output is
written once and results do not depend on scheduling. Every kernel visits only the slots present in its row tile,
so rows grouped by slot keep that to one or two, and within one forward size a row's arithmetic does not depend on
the other rows of its tile or batch. Across sizes it can: ``expand`` adds to the GEMM's bf16 output, the epilogue
before rounding, and the GEMM's tile follows the row count.
"""

from __future__ import annotations

import torch
import triton  # ty: ignore[unresolved-import]
import triton.language as tl  # ty: ignore[unresolved-import]

from sie_server.adapters._fp8_triton import K_MULTIPLE, _configs, m_bucket

_SLICE = 512
_ROWS = 16


@triton.jit
def _shrink(
    x_ptr,
    xs_ptr,
    a_ptr,
    rows_ptr,
    h_ptr,
    M,
    K,
    S,
    HAS_SCALE: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SLICE: tl.constexpr,
):
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    part = tl.program_id(1)
    live = om < M
    slot = tl.load(rows_ptr + om, mask=live, other=-1)
    lo = tl.min(tl.where(slot >= 0, slot, S), 0)
    hi = tl.max(slot, 0)
    orr = tl.arange(0, R)
    ok = tl.arange(0, BK)
    if hi >= 0:
        acc = tl.zeros((BM, R), dtype=tl.float32)
        s = lo
        while s <= hi:
            hit = (slot == s)[:, None]
            for k in range(part * SLICE, part * SLICE + SLICE, BK):
                x = tl.load(x_ptr + om[:, None] * K + (k + ok)[None, :], mask=live[:, None], other=0.0)
                a = tl.load(a_ptr + s * R * K + orr[None, :] * K + (k + ok)[:, None])
                acc = tl.where(hit, tl.dot(x.to(tl.bfloat16), a, acc), acc)
            s = tl.min(tl.where(slot > s, slot, S), 0)
        if HAS_SCALE:
            acc = acc * tl.load(xs_ptr + om, mask=live, other=0.0)[:, None]
        tl.store(h_ptr + part * M * R + om[:, None] * R + orr[None, :], acc, mask=live[:, None])


def shrink(
    x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], a_pool: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Partial sums ``[K / slice, M, R]`` float32 of each row of ``x`` times ``A[slot].T`` (``a_pool [S, R, K]``),
    zero for rows of a slotted tile whose slot is -1 and unwritten for tiles without any slot (readers mask by slot).
    ``matmul_lora`` and ``expand`` add the slices up.
    """
    xq, xs = x if isinstance(x, tuple) else (x.contiguous(), None)
    m, k = xq.shape
    slots, r, _ = a_pool.shape
    if k % _SLICE:
        raise ValueError(f"K={k} is not a multiple of {_SLICE}")
    h = torch.empty(k // _SLICE, m, r, device=xq.device, dtype=torch.float32)
    _shrink[(triton.cdiv(m, _ROWS), k // _SLICE)](
        xq,
        xs if xs is not None else xq,
        a_pool,
        rows,
        h,
        m,
        k,
        slots,
        HAS_SCALE=xs is not None,
        R=r,
        BM=_ROWS,
        BK=128,
        SLICE=_SLICE,
        num_warps=4,
    )
    return h


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"], warmup=25, rep=100)
@triton.jit
def _matmul_lora(
    a_ptr,
    b_ptr,
    c_ptr,
    sa_ptr,
    sb_ptr,
    h_ptr,
    lb_ptr,
    rows_ptr,
    M,
    N,
    K,
    S,
    PARTS,
    M_BUCKET,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group = GM * npn
    first = (pid // group) * GM
    size = tl.minimum(npm - first, GM)
    pm = first + (pid % group) % size
    pn = (pid % group) // size
    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    a_ptrs = a_ptr + om[:, None] * K + ok[None, :]
    b_ptrs = b_ptr + on[None, :] * K + ok[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=om[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=on[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK
    sa = tl.load(sa_ptr + om, mask=om < M, other=0.0)
    sb = tl.load(sb_ptr + on, mask=on < N, other=0.0)
    out = acc * sa[:, None] * sb[None, :]
    slot = tl.load(rows_ptr + om, mask=om < M, other=-1)
    lo = tl.min(tl.where(slot >= 0, slot, S), 0)
    hi = tl.max(slot, 0)
    if hi >= 0:
        orr = tl.arange(0, R)
        h = tl.zeros((BM, R), dtype=tl.float32)
        for part in range(PARTS):
            h += tl.load(h_ptr + part * M * R + om[:, None] * R + orr[None, :], mask=(slot >= 0)[:, None], other=0.0)
        s = lo
        while s <= hi:
            lb = tl.load(lb_ptr + s * N * R + on[None, :] * R + orr[:, None], mask=on[None, :] < N, other=0.0)
            out += tl.dot(tl.where((slot == s)[:, None], h, 0.0).to(tl.bfloat16), lb)
            s = tl.min(tl.where(slot > s, slot, S), 0)
    tl.store(c_ptr + om[:, None] * N + on[None, :], out.to(tl.bfloat16), mask=(om[:, None] < M) & (on[None, :] < N))


@triton.jit
def _expand(y_ptr, h_ptr, lb_ptr, rows_ptr, M, N, S, PARTS, R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    live = om < M
    slot = tl.load(rows_ptr + om, mask=live, other=-1)
    hi = tl.max(slot, 0)
    if hi >= 0:
        lo = tl.min(tl.where(slot >= 0, slot, S), 0)
        orr = tl.arange(0, R)
        h = tl.zeros((BM, R), dtype=tl.float32)
        for part in range(PARTS):
            h += tl.load(h_ptr + part * M * R + om[:, None] * R + orr[None, :], mask=(slot >= 0)[:, None], other=0.0)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        s = lo
        while s <= hi:
            lb = tl.load(lb_ptr + s * N * R + on[None, :] * R + orr[:, None], mask=on[None, :] < N, other=0.0)
            acc += tl.dot(tl.where((slot == s)[:, None], h, 0.0).to(tl.bfloat16), lb)
            s = tl.min(tl.where(slot > s, slot, S), 0)
        mask = (slot >= 0)[:, None] & (on[None, :] < N)
        ptrs = y_ptr + om[:, None] * N + on[None, :]
        y = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptrs, (y + acc).to(tl.bfloat16), mask=mask)


def expand(y: torch.Tensor, h: torch.Tensor, b_pool: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Add ``h @ B[slot].T`` to the rows of ``y [M, N]`` (bf16, in place) that carry a slot; ``h`` from ``shrink``."""
    m, n = y.shape
    slots, _, r = b_pool.shape
    _expand[(triton.cdiv(m, _ROWS), triton.cdiv(n, 128))](
        y, h, b_pool, rows, m, n, slots, h.shape[0], R=r, BM=_ROWS, BN=128, num_warps=4
    )
    return y


def matmul_lora(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    h: torch.Tensor,
    b_pool: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """``(xq * xs) @ (wq * ws).T + h @ B[slot].T`` per row in bf16, with ``b_pool [S, N, R]`` and ``h`` from
    ``shrink``.
    """
    m, k = xq.shape
    if k % K_MULTIPLE:
        raise ValueError(f"K={k} is not a multiple of {K_MULTIPLE}")
    n = wq.shape[0]
    slots, _, r = b_pool.shape
    out = torch.empty(m, n, device=xq.device, dtype=torch.bfloat16)
    bucket = m_bucket(m)

    def grid(meta: dict) -> tuple[int]:
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)

    _matmul_lora[grid](xq, wq, out, xs, ws, h, b_pool, rows, m, n, k, slots, h.shape[0], bucket, R=r)
    return out
