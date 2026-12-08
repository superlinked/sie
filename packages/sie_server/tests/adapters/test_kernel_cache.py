"""The kernel cache against Triton's real compiler, which needs no GPU to build a kernel for one."""

import errno
import os
from pathlib import Path

import pytest
import torch

triton = pytest.importorskip("triton")

from sie_server.adapters import _kernel_cache as cache
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

VERSIONS = {"torch": "2.9.1", "triton": "3.5.1"}


@triton.jit
def _double(x):
    triton.language.store(x, triton.language.load(x) * 2.0)


@triton.jit
def _triple(x):
    triton.language.store(x, triton.language.load(x) * 3.0)


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """One worker's environment: a cache root, a GPU product, a driver and package versions."""
    state = {"gpu": "NVIDIA L4", "driver": "580.95.05", **VERSIONS}
    for name in (*cache.ROOT_ENV_VARS, "TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SIE_KERNEL_CACHE_ROOT", str(tmp_path / "kernels"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: state["gpu"])
    monkeypatch.setattr(cache, "_driver_version", lambda: state["driver"])
    monkeypatch.setattr(cache.importlib.metadata, "version", lambda package: state[package])
    monkeypatch.setattr(cache.VerifiedCache, "root", "")
    cache._namespace.cache_clear()
    with triton.knobs.cache.scope(), triton.knobs.compilation.scope():
        yield state
    cache._namespace.cache_clear()


def build(kernel=_double):
    """Compile ``kernel`` as a new process would; returns whether the cache had it, and the binary."""
    cache._namespace.cache_clear()
    hits = []
    triton.knobs.compilation.listener = lambda cache_hit, **_: hits.append(cache_hit)
    source = ASTSource(fn=kernel, signature={"x": "*fp32"})
    compiled = triton.compile(source, target=GPUTarget("cuda", 89, 32))
    return hits[0], compiled.kernel


def stored(root, pattern):
    (path,) = Path(root).rglob(pattern)
    return path


def test_a_second_process_reads_the_kernel_back(machine, tmp_path):
    assert cache.enable()
    hit, binary = build()
    assert not hit
    assert build() == (True, binary)
    assert "TRITON_CACHE_DIR" not in os.environ
    assert stored(tmp_path / "kernels", "_double.cubin").read_bytes() == binary


@pytest.mark.parametrize("name", ["_double.cubin", "_double.json", "__grp___double.json", "_double.cubin.sha256"])
@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.unlink(),
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(path.read_bytes()[:-1]),
        lambda path: path.write_bytes(b"\xff" + path.read_bytes()[1:]),
    ],
    ids=["missing", "empty", "cut", "altered"],
)
def test_a_damaged_file_is_compiled_again_and_replaced(machine, tmp_path, name, damage):
    assert cache.enable()
    _, binary = build()
    damage(stored(tmp_path / "kernels", name))
    assert build() == (False, binary)
    assert build() == (True, binary)


@pytest.mark.parametrize(
    "other",
    [{"gpu": "NVIDIA L40S"}, {"driver": "590.10.01"}, {"torch": "2.10.0"}, {"triton": "3.6.0"}],
    ids=lambda other: next(iter(other)),
)
def test_files_of_another_gpu_driver_or_version_are_not_used(machine, other):
    assert cache.enable()
    build()
    machine.update(other)
    assert not build()[0]
    machine.update({"gpu": "NVIDIA L4", "driver": "580.95.05", **VERSIONS})
    assert build()[0]


def test_a_kernel_whose_source_changed_is_compiled_again(machine, monkeypatch):
    assert cache.enable()
    _, binary = build()
    monkeypatch.setattr(_triple, "_fn_name", _double._fn_name)
    hit, changed = build(_triple)
    assert not hit
    assert changed != binary


def test_a_moved_cache_is_still_read(machine, monkeypatch, tmp_path):
    assert cache.enable()
    build()
    (tmp_path / "kernels").rename(tmp_path / "moved")
    monkeypatch.setattr(cache.VerifiedCache, "root", str(tmp_path / "moved"))
    assert build()[0]


def test_a_full_disk_compiles_without_keeping_the_kernel(machine, monkeypatch, tmp_path):
    assert cache.enable()
    real = cache.FileCacheManager.put

    def put(self, data, filename, binary=True):
        if self.cache_dir.startswith(str(tmp_path)):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data, filename, binary)

    with monkeypatch.context() as full:
        full.setattr(cache.FileCacheManager, "put", put)
        hit, binary = build()
        assert not hit
    assert build() == (False, binary)
    assert build() == (True, binary)


def test_the_directory_is_private_and_another_users_is_refused(machine, monkeypatch, tmp_path):
    assert cache.enable()
    build()
    (namespace,) = (tmp_path / "kernels" / cache._LAYOUT).iterdir()
    assert namespace.stat().st_mode & 0o777 == 0o700

    triton.knobs.cache.manager_class = None
    cache._namespace.cache_clear()
    namespace.chmod(0o2770)
    assert cache.enable()
    assert namespace.stat().st_mode & 0o777 == 0o700

    triton.knobs.cache.manager_class = None
    cache._namespace.cache_clear()
    namespace.chmod(0o707)
    assert not cache.enable()
    namespace.chmod(0o700)
    monkeypatch.setattr(cache.os, "geteuid", lambda: namespace.stat().st_uid + 1)
    assert not cache.enable()


def test_the_cache_stays_off_without_a_root_or_with_tritons_own_settings(machine, monkeypatch, tmp_path):
    monkeypatch.setenv("SIE_KERNEL_CACHE_ROOT", "relative")
    assert not cache.enable()
    monkeypatch.delenv("SIE_KERNEL_CACHE_ROOT")
    assert not cache.enable()
    monkeypatch.setenv("SIE_SGLANG_KERNEL_CACHE_ROOT", str(tmp_path / "shared-root"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    assert not cache.enable()
    assert triton.knobs.cache.manager_class is None
    monkeypatch.delenv("TRITON_CACHE_DIR")
    assert cache.enable()


def test_an_unknown_driver_leaves_the_cache_off(machine, monkeypatch):
    def unknown():
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(cache, "_driver_version", unknown)
    assert not cache.enable()
