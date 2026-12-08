"""A local cache for the Triton kernels this process compiles and the tile sizes it tunes.

Triton keys a compiled kernel by its source, options, target architecture and Triton build, and a tuning result by the
kernel, its candidates and the tuned shape. Neither names the GPU product or the driver, so the files live in a
directory named by those and by the Python, torch and Triton versions.

Triton loads whatever its cache holds. Here every file has a SHA-256 next to it, and a missing, cut or altered file
counts as absent, so Triton compiles or tunes again and replaces it. The digests find damage, not tampering: whoever can
write to the directory can make the worker run other GPU code. It must therefore belong to this worker alone, and is
not a format for sharing kernels between machines.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import triton  # ty: ignore[unresolved-import]
from triton.runtime.cache import FileCacheManager  # ty: ignore[unresolved-import]

logger = logging.getLogger(__name__)

# The chart points the first at a volume that outlives the container; the CUDA images set the second.
ROOT_ENV_VARS = ("SIE_KERNEL_CACHE_ROOT", "SIE_SGLANG_KERNEL_CACHE_ROOT")
_LAYOUT = "triton-v1"


def _driver_version() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],  # noqa: S607
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )
    version = result.stdout.split()
    if not version:
        raise RuntimeError("nvidia-smi reported no driver version")
    return version[0]


@functools.cache
def _namespace(root: str, gpu: str) -> str:
    """The directory below ``root`` for this GPU product, driver and software, created private to this user."""
    parts = [f"gpu={gpu}", f"driver={_driver_version()}", f"python={sys.version_info.major}.{sys.version_info.minor}"]
    parts += [f"{package}={importlib.metadata.version(package)}" for package in ("torch", "triton")]
    path = Path(root) / _LAYOUT / hashlib.sha256("\n".join(parts).encode()).hexdigest()[:20]
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.geteuid() or info.st_mode & stat.S_IWOTH:
        raise PermissionError(f"{path} belongs to another user or is writable by every user")
    if info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        # Kubernetes can give a volume's fsGroup write access to everything on it when it mounts the volume.
        path.chmod(0o700)
    with tempfile.NamedTemporaryFile(dir=path, prefix=".probe-"):
        pass
    return str(path)


@functools.cache
def _scratch() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="sie-kernels-")


class VerifiedCache(FileCacheManager):
    """Triton's file cache with a digest per file; a write that fails goes to a directory of this process."""

    root = ""

    def __init__(self, key: str, override: bool = False, dump: bool = False) -> None:
        if override or dump:
            raise RuntimeError("Triton's kernel override and dump need its own cache manager")
        self.key = key
        try:
            self._open(_namespace(self.root, torch.cuda.get_device_name()))
        except Exception as exc:  # noqa: BLE001 - a cache is never a reason to refuse a load
            logger.warning("Compiling without the kernel cache: %s", exc)
            self._open(_scratch().name)

    def _open(self, directory: str) -> None:
        self.cache_dir = os.path.join(directory, self.key)
        self.lock_path = os.path.join(self.cache_dir, "lock")

    def get_file(self, filename: str) -> str | None:
        path = Path(self._make_path(filename))
        try:
            data, digest = path.read_bytes(), Path(f"{path}.sha256").read_text()
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Ignoring the unreadable kernel cache file %s: %s", path, exc)
            return None
        if hashlib.sha256(data).hexdigest() != digest:
            logger.warning("Ignoring the damaged kernel cache file %s", path)
            return None
        return str(path)

    def get_group(self, filename: str) -> dict[str, str] | None:
        path = self.get_file(f"__grp__{filename}")
        if path is None:
            return None
        files = {name: self.get_file(name) for name in json.loads(Path(path).read_text())["child_paths"]}
        return None if None in files.values() else files  # ty: ignore[invalid-return-type]

    def put(self, data: bytes | str, filename: str, binary: bool = True) -> str:
        data = data if isinstance(data, bytes) else str(data).encode()
        try:
            return self._put(data, filename)
        except OSError as exc:
            logger.warning("Cannot keep compiled kernels in %s: %s", self.cache_dir, exc)
            self._open(_scratch().name)
            return self._put(data, filename)

    def _put(self, data: bytes, filename: str) -> str:
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        path = super().put(data, filename)
        super().put(hashlib.sha256(data).hexdigest(), f"{filename}.sha256")
        return path


def enable() -> bool:
    """Keep this process's Triton kernels under the configured root; False leaves Triton's own cache in place.

    Triton's own cache variables win over the configured root.
    """
    if triton.knobs.cache.manager_class is VerifiedCache:
        return True
    root = next((value for name in ROOT_ENV_VARS if (value := os.environ.get(name, "").strip())), "")
    if not root or any(os.environ.get(name) for name in ("TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER")):
        return False
    if triton.knobs.compilation.override or triton.knobs.compilation.dump_ir:
        return False
    try:
        if not Path(root).is_absolute():
            raise ValueError(f"{root} is not an absolute path")
        path = _namespace(root, torch.cuda.get_device_name())
    except Exception as exc:  # noqa: BLE001 - a cache is never a reason to refuse a load
        logger.warning("Kernel cache disabled: %s", exc)
        return False
    VerifiedCache.root = root
    triton.knobs.cache.manager_class = VerifiedCache
    logger.info("Kernel cache enabled at %s", path)
    return True
