# Triton reads a kernel's parameter annotations itself, so the kernels' pointer and size arguments stay
# unannotated, and block sizes and other compile-time constants keep Triton's upper-case names.
# ruff: noqa: ANN001, ANN202, N803
"""FP8 W8A8 for GPUs whose PyTorch row-wise scaled GEMM is slow (Ada): a per-token activation quantizer and a GEMM
with the per-token and per-channel scales applied in its epilogue.
"""

from __future__ import annotations

import torch
import triton  # ty: ignore[unresolved-import]
import triton.language as tl  # ty: ignore[unresolved-import]

FP8 = torch.float8_e4m3fn


@triton.jit
def _quant_rows(x_ptr, q_ptr, s_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x)), 1e-12) / 448.0
    tl.store(q_ptr + row * K + offs, (x / scale).to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row, scale)


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 quantization of a contiguous 2-D ``x``: ``(q [M, K], scale [M, 1] float32)``."""
    x = x.contiguous()
    rows, width = x.shape
    q = torch.empty(rows, width, device=x.device, dtype=FP8)
    scale = torch.empty(rows, 1, device=x.device, dtype=torch.float32)
    _quant_rows[(rows,)](x, q, scale, width, BLOCK=triton.next_power_of_2(width))
    return q, scale


_TILES = (
    (128, 128, 128, 4, 8),
    (128, 256, 64, 4, 8),
    (128, 256, 128, 3, 8),
    (128, 128, 128, 3, 8),
    (128, 128, 64, 4, 8),
    (128, 64, 128, 3, 8),
    (128, 64, 128, 4, 4),
    (64, 128, 128, 3, 8),
    (64, 64, 128, 3, 4),
    (32, 64, 128, 3, 8),
    (32, 64, 128, 4, 4),
    (64, 128, 64, 3, 4),
    (128, 128, 64, 5, 8),
    (256, 128, 64, 3, 8),
    (128, 128, 64, 6, 4),
)


_TUNE_STEP = 128
# Every tile's K step divides this; the K loop reads whole steps.
K_MULTIPLE = 128


def m_bucket(rows: int) -> int:
    """Autotune key for ``rows``: the next power of two up to 128 rows, then the next multiple of 128, so the row
    count of each CUDA graph bucket tunes its own config.
    """
    if rows > _TUNE_STEP:
        return -(-rows // _TUNE_STEP) * _TUNE_STEP
    return 1 << max(4, (rows - 1).bit_length())


def _configs() -> list[triton.Config]:
    return [
        triton.Config({"BM": bm, "BN": bn, "BK": bk, "GM": 8}, num_stages=stages, num_warps=warps)
        for bm, bn, bk, stages, warps in _TILES
    ]


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K"], warmup=5, rep=25)
@triton.jit
def _matmul(
    a_ptr,
    b_ptr,
    c_ptr,
    sa_ptr,
    sb_ptr,
    M,
    N,
    K,
    M_BUCKET,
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
    tl.store(c_ptr + om[:, None] * N + on[None, :], out.to(tl.bfloat16), mask=(om[:, None] < M) & (on[None, :] < N))


def matmul(xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """``(xq * xs) @ (wq * ws).T`` in bf16; ``wq`` is ``[N, K]`` row-major, ``K`` a multiple of the tile."""
    rows, width = xq.shape
    if width % K_MULTIPLE:
        raise ValueError(f"K={width} is not a multiple of {K_MULTIPLE}")
    n = wq.shape[0]
    out = torch.empty(rows, n, device=xq.device, dtype=torch.bfloat16)
    bucket = m_bucket(rows)

    def grid(meta: dict) -> tuple[int]:
        return (triton.cdiv(rows, meta["BM"]) * triton.cdiv(n, meta["BN"]),)

    _matmul[grid](xq, wq, out, xs, ws, rows, n, width, bucket)
    return out
