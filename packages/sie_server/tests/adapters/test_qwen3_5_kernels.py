"""Launch grids of the Qwen3.5 Triton kernels, without a GPU or Triton."""

import importlib.util
import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from sie_server.adapters import _qwen3_5_fast as fast

# CUDA's largest grid along the second and third dimension; the first takes 2**31 - 1.
MAX_GRID = 65_535


@pytest.fixture
def launches(monkeypatch):
    """The kernels module with ``triton.jit`` recording every launch grid, and the recorded grids."""
    grids = []

    class Kernel:
        def __init__(self, function):
            self.name = function.__name__

        def __getitem__(self, grid):
            return lambda *args, **kwargs: grids.append((self.name, grid))

    def jit(function=None, **options):
        return Kernel(function) if function is not None else Kernel

    triton = SimpleNamespace(jit=jit, language=MagicMock())
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    source = importlib.util.find_spec("sie_server.adapters._qwen3_5_kernels")
    module = importlib.util.module_from_spec(source)
    source.loader.exec_module(module)
    return module, grids


@pytest.mark.parametrize(("tokens", "prefix", "value_heads"), [(4096, 157, 48), (8192, 40, 32), (32768, 700, 48)])
def test_a_graph_behind_a_long_shared_prefix_stays_within_cudas_grid_limits(launches, tokens, prefix, value_heads):
    kernels, grids = launches
    bucket = fast.Bucket(tokens, tokens // 3 + 8, 64, torch.device("meta"), prefix=prefix)
    assert bucket.slots * value_heads > MAX_GRID
    heads = (16, value_heads, 128, 128)
    width = 2 * 16 * 128 + 2 * value_heads * 128 + 2 * value_heads
    weights = torch.empty(0, device="meta")

    kernels.gdn_masked(
        torch.empty(tokens, width, device="meta"),
        *(weights, None, weights, weights, weights),
        bucket.slots,
        heads,
        weights,
        prefix=torch.empty(prefix, width, device="meta"),
    )

    recurrence = [grid for name, grid in grids if name == "_gdn_kernel"]
    assert [math.prod(grid) for grid in recurrence] == [128 // 16 * bucket.slots * value_heads]
    assert all(size <= MAX_GRID for _, grid in grids for size in grid[1:])
