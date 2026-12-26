"""Conservative identity of an immutable model's local execution profile.

The identity is a versioned digest, not a numerical equivalence claim. Both
sides must compute the same descriptor; unknown weights or execution settings
fail closed. Hybrid routing additionally checks the upstream's current record.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import sie_sdk
import torch
from huggingface_hub.utils import HFValidationError, validate_repo_id
from threadpoolctl import ThreadpoolController

import sie_server
from sie_server.config.engine import EngineConfig
from sie_server.config.model import ModelConfig, ResolvedProfile, is_immutable_revision, is_remote_adapter_path
from sie_server.core.inference import is_flash_attention_available

_INFERENCE_DISTRIBUTIONS = (
    "torch",
    "transformers",
    "tokenizers",
    "numpy",
    "threadpoolctl",
    "sentence-transformers",
    "FlagEmbedding",
    "safetensors",
    "onnxruntime",
    "mlx",
    "sglang",
    "tensorrt-llm",
    "flash-attn",
    "triton",
    "peft",
)

_RUNTIME_NONCE = uuid4().hex

# Finding the loaded libraries must never run beside a model load. On Linux
# threadpoolctl calls dl_iterate_phdr with a Python callback, which holds the
# dynamic loader's lock while it waits for the GIL. An import of an extension
# module in another thread holds the GIL while its dlopen waits for the loader's
# lock, so the two stop each other and the whole process for good. The server
# imports this module on its main thread before it starts any other, and NumPy's
# BLAS is loaded by the import above. Reading a found library takes no walk.
_LIBRARIES_LOADED_AT_IMPORT = ThreadpoolController()


def runtime_instance_id() -> str:
    """Opaque identity of this serving process, used for probe provenance."""
    return hashlib.sha256(f"{os.getpid()}:{_RUNTIME_NONCE}".encode()).hexdigest()


# These adapters execute in this Python process and consume the loader's
# revision-pinned model source. Child/vendor engines require effective runtime
# evidence before they can claim the same execution identity.
_PINNED_PROCESS_ADAPTERS = frozenset(
    {
        "sie_server.adapters.bge_m3:BGEM3Adapter",
        "sie_server.adapters.bge_m3_flash:BGEM3FlashAdapter",
        "sie_server.adapters.bert_flash:BertFlashAdapter",
        "sie_server.adapters.bert_flash_cross_encoder:BertFlashCrossEncoderAdapter",
        "sie_server.adapters.qwen2_flash_cross_encoder.adapter:Qwen2FlashCrossEncoderAdapter",
        "sie_server.adapters.nomic_flash:NomicFlashAdapter",
    }
)

# These adapters fall back to an adapter that has no identity when flash
# attention is unavailable, so they are identified only where the flash path is
# certain. The identity binds the device, its compute capability and the
# installed flash-attn build that decide that path.
_FLASH_ONLY_ADAPTERS = frozenset(
    {
        "sie_server.adapters.bert_flash:BertFlashAdapter",
        "sie_server.adapters.bert_flash_cross_encoder:BertFlashCrossEncoderAdapter",
        "sie_server.adapters.qwen2_flash_cross_encoder.adapter:Qwen2FlashCrossEncoderAdapter",
        "sie_server.adapters.nomic_flash:NomicFlashAdapter",
    }
)

# These adapters apply LoRA per request through PEFT and disable the adapter
# layers for base requests, so a sibling profile's LoRA never changes the
# output of a profile that uses none.
_UNMERGED_LORA_ADAPTERS = frozenset(
    {
        "sie_server.adapters.bge_m3_flash:BGEM3FlashAdapter",
    }
)

_HARDWARE_TEXT_MAX_BYTES = 1 << 20
_CPU_FACTS = frozenset(
    {
        "vendor_id",
        "model name",
        "cpu family",
        "model",
        "stepping",
        "microcode",
        "flags",
        "features",
        "cpu implementer",
        "cpu architecture",
        "cpu variant",
        "cpu part",
        "cpu revision",
    }
)
_NUMERICAL_ENVIRONMENT = (
    "ATEN_CPU_CAPABILITY",
    "NVIDIA_TF32_OVERRIDE",
    "CUBLAS_WORKSPACE_CONFIG",
    "MKL_CBWR",
    "MKL_ENABLE_INSTRUCTIONS",
    "MKL_DYNAMIC",
    "OPENBLAS_CORETYPE",
    "ONEDNN_MAX_CPU_ISA",
    "DNNL_MAX_CPU_ISA",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TORCH_BLAS_PREFER_CUBLASLT",
    "CUBLASLT_WORKSPACE_SIZE",
    "DISABLE_ADDMM_CUDA_LT",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
)


def _hardware_text(path: str) -> str:
    with Path(path).open("rb") as stream:
        data = stream.read(_HARDWARE_TEXT_MAX_BYTES + 1)
    if not data or len(data) > _HARDWARE_TEXT_MAX_BYTES:
        raise ValueError("execution hardware facts are unavailable")
    text = data.decode("utf-8").strip()
    if not text:
        raise ValueError("execution hardware facts are unavailable")
    return text


def _cpu_hardware() -> dict[str, Any]:
    system = platform.system()
    if system == "Linux":
        facts: dict[str, set[str]] = {}
        for line in _hardware_text("/proc/cpuinfo").splitlines():
            key, separator, value = line.partition(":")
            key, value = key.strip().lower(), value.strip()
            if separator and key in _CPU_FACTS and value:
                facts.setdefault(key, set()).add(value)
        if not (facts.get("model name") or facts.get("cpu part")) or not (facts.get("flags") or facts.get("features")):
            raise ValueError("CPU execution hardware cannot be identified")
        return {key: sorted(values) for key, values in facts.items()}
    if system == "Darwin":
        try:
            result = subprocess.run(
                [
                    "/usr/sbin/sysctl",
                    "-n",
                    "machdep.cpu.brand_string",
                    "hw.model",
                    "hw.machine",
                    "hw.ncpu",
                    "kern.osversion",
                ],
                capture_output=True,
                check=True,
                timeout=1.0,
            )
        except (OSError, subprocess.SubprocessError):
            raise ValueError("CPU execution hardware cannot be identified") from None
        values = result.stdout.decode("utf-8").strip().splitlines()
        if len(values) != 5 or any(not value for value in values):
            raise ValueError("CPU execution hardware cannot be identified")
        return dict(zip(("brand", "model", "machine", "cores", "os_build"), values, strict=True))
    raise ValueError("CPU execution hardware cannot be identified")


def _execution_hardware(device: str) -> dict[str, Any]:
    """Identify observed hardware, never infer it from a configured device label."""
    resolved = torch.device(device)
    context: dict[str, Any] = {
        "kernel": platform.release(),
        "cpu": _cpu_hardware(),
        "capability": torch.backends.cpu.get_cpu_capability(),
    }
    if resolved.type == "cpu":
        return context
    if resolved.type == "cuda" and platform.system() == "Linux" and torch.version.cuda is not None:
        properties = torch.cuda.get_device_properties(resolved)
        context.update(
            cuda={
                "name": properties.name,
                "capability": [properties.major, properties.minor],
                "total_memory": properties.total_memory,
                "multiprocessors": properties.multi_processor_count,
                "driver": _hardware_text("/proc/driver/nvidia/version"),
            }
        )
        return context
    raise ValueError("execution hardware cannot be identified")


def _json_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 64:
        raise ValueError("profile settings exceed the identity nesting limit")
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("profile settings must use string keys")
        return {key: _json_value(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_value(item, depth=depth + 1) for item in value]
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise ValueError("profile settings cannot be represented in an identity")


@lru_cache(maxsize=1)
def _execution_code() -> dict[str, Any]:
    """Hash shipped serving sources and identify the inference dependency stack."""
    digest = hashlib.sha256()
    for module in (sie_server, sie_sdk):
        if module.__file__ is None:
            raise ValueError("serving sources cannot be identified")
        root = Path(module.__file__).parent
        sources = sorted(root.rglob("*.py"))
        if not sources:
            raise ValueError("serving sources cannot be identified")
        for source in sources:
            name = f"{module.__name__}/{source.relative_to(root).as_posix()}".encode()
            content = source.read_bytes()
            digest.update(len(name).to_bytes(8, "big"))
            digest.update(name)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    dependencies: dict[str, dict[str, str] | None] = {}
    for name in _INFERENCE_DISTRIBUTIONS:
        try:
            installed = distribution(name)
        except PackageNotFoundError:
            dependencies[name] = None
            continue
        record = installed.read_text("RECORD")
        if not record:
            raise ValueError("inference library builds cannot be identified")
        dependencies[name] = {
            "version": installed.version,
            "record_sha256": hashlib.sha256(record.encode()).hexdigest(),
        }
    return {
        "sources": digest.hexdigest(),
        "dependencies": dependencies,
        "python": sys.implementation.cache_tag,
        "platform": [platform.system(), platform.machine()],
    }


@lru_cache(maxsize=1)
def _serving_code_digest() -> str:
    encoded = json.dumps(_execution_code(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def serving_code_digest() -> str | None:
    """Digest of this process's serving sources and inference libraries, or ``None``."""
    try:
        return _serving_code_digest()
    except (OSError, TypeError, ValueError):
        return None


@lru_cache(maxsize=256)
def _adapter_source_available(adapter_path: str) -> bool:
    """Refuse custom/unidentifiable adapters without importing provider code."""
    module_name, separator, class_name = adapter_path.partition(":")
    if not separator or not class_name.isidentifier() or not module_name.startswith("sie_server.adapters."):
        return False
    parts = module_name.split(".")[1:]
    if not all(part.isidentifier() for part in parts) or sie_server.__file__ is None:
        return False
    root = Path(sie_server.__file__).parent.resolve()
    module_path = root.joinpath(*parts)
    source = module_path.with_suffix(".py")
    if not source.is_file():
        source = module_path / "__init__.py"
    if not source.is_file() or not source.resolve().is_relative_to(root):
        return False
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return False
    return any(isinstance(node, ast.ClassDef) and node.name == class_name for node in tree.body)


def _from_numpy_installation(filepath: object) -> bool:
    if not isinstance(filepath, str) or not filepath:
        return False
    package = Path(np.__file__).resolve().parent
    try:
        library = Path(filepath).resolve()
    except (OSError, RuntimeError):
        return False
    return any(library.is_relative_to(root) for root in (package, package.with_name(f"{package.name}.libs")))


def _numerical_libraries() -> dict[str, Any]:
    """Observe the kernels and threads of NumPy's own BLAS without exporting host paths.

    Only libraries loaded from NumPy's installation are observed. A library that
    another package loads later must not change the identity: a process reports
    the same identity before and after it loads a model. The libraries are found
    once, at import, and their thread counts are read on every call.
    """
    keys = ("user_api", "internal_api", "prefix", "version", "num_threads", "threading_layer", "architecture")
    blas = [
        {key: library.get(key) for key in keys}
        for library in _LIBRARIES_LOADED_AT_IMPORT.info()
        if library.get("user_api") == "blas" and _from_numpy_installation(library.get("filepath"))
    ]
    if any(
        library["internal_api"] not in {"openblas", "blis"}
        or not library["version"]
        or not library["architecture"]
        or not library["threading_layer"]
        or not isinstance(library["num_threads"], int)
        or library["num_threads"] < 1
        for library in blas
    ):
        raise ValueError("numerical execution libraries cannot be identified")
    build = np.show_config(mode="dicts")
    numpy_blas = build.get("Build Dependencies", {}).get("blas", {}).get("name")
    uses_accelerate = numpy_blas == "accelerate"
    accelerate = None
    if uses_accelerate:
        if platform.system() != "Darwin":
            raise ValueError("numerical execution libraries cannot be identified")
        accelerate = platform.mac_ver()[0]
        if not accelerate:
            raise ValueError("numerical execution libraries cannot be identified")
    else:
        supported_builds = {
            "openblas": "openblas",
            "openblas64": "openblas",
            "scipy-openblas": "openblas",
            "scipy-openblas64": "openblas",
            "blis": "blis",
        }
        required_api = supported_builds.get(numpy_blas)
        if required_api is None or not any(library["internal_api"] == required_api for library in blas):
            raise ValueError("numerical execution libraries cannot be identified")
    return {
        "numpy_blas": sorted(blas, key=lambda library: json.dumps(library, sort_keys=True)),
        "accelerate_os_version": accelerate,
    }


def _execution_runtime() -> dict[str, Any]:
    """Capture mutable precision/determinism settings on every observation."""
    return {
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cuda_tf32": torch.backends.cuda.matmul.allow_tf32,
        "fp16_reduced_precision": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "attention_backends": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "preferred_blas": str(torch.backends.cuda.preferred_blas_library()),
        "preferred_linalg": str(torch.backends.cuda.preferred_linalg_library()),
        "torch_build": torch.__config__.show(),
        "numpy_build": np.show_config(mode="dicts"),
        "numerical_libraries": _numerical_libraries(),
        "numerical_environment": {name: os.environ.get(name) for name in _NUMERICAL_ENVIRONMENT},
    }


def _profile_uses_lora(profile: ResolvedProfile) -> bool:
    return bool(profile.runtime.get("lora_id")) or bool(profile.loadtime.get("lora_paths"))


def local_profile_identity(
    config: ModelConfig,
    profile_name: str,
    *,
    device: str,
    engine_config: EngineConfig | None = None,
) -> str | None:
    """Identify a pinned local profile without importing its adapter or weights.

    Aliases and profile inheritance do not change identity when their resolved
    settings match. Every resolved setting is included conservatively, even
    batching or admission settings that may be operational rather than semantic.
    Remote profiles and mutable/local/package weights have no identity.
    """
    if (
        config.weights_path is not None
        or config.package_backed
        or not config.hf_id
        or not is_immutable_revision(config.hf_revision)
        or not isinstance(device, str)
        or not device
    ):
        return None
    if any(not is_immutable_revision(revision) for revision in config.hf_tokenizer_dependencies.values()):
        return None
    try:
        validate_repo_id(config.hf_id)
        if Path(config.hf_id).exists():
            return None
        profile = config.resolve_profile(profile_name)
        if (
            is_remote_adapter_path(profile.adapter_path)
            or profile.adapter_path not in _PINNED_PROCESS_ADAPTERS
            or not _adapter_source_available(profile.adapter_path)
        ):
            return None
        if profile.adapter_path in _FLASH_ONLY_ADAPTERS and not (
            device.startswith("cuda") and is_flash_attention_available(device)
        ):
            return None
        if _profile_uses_lora(profile) or (
            config.lora_revisions() and profile.adapter_path not in _UNMERGED_LORA_ADAPTERS
        ):
            return None
        # The loader applies loadtime options after its model/revision kwargs.
        # Nested HF config kwargs can override the library's revision and trust
        # settings too. Refuse those alternate authorities until verified.
        if any(key in profile.loadtime for key in ("model_name_or_path", "revision", "serving_artifact")):
            return None
        if profile.loadtime.get("config_kwargs"):
            return None
        if profile.loadtime.get("trust_remote_code") not in (None, False):
            return None
        if engine_config is not None and not isinstance(engine_config, EngineConfig):
            return None
        if profile.compute_precision is None and engine_config is None:
            return None
        descriptor = {
            "version": 2,
            "hf_id": config.hf_id,
            "hf_revision": config.hf_revision,
            "tokenizer_dependencies": config.hf_tokenizer_dependencies,
            "inputs": config.inputs.model_dump(),
            "tasks": config.tasks.model_dump(),
            "max_sequence_length": config.max_sequence_length,
            "profile": _json_value(profile.model_dump()),
            "execution": _execution_code(),
            "runtime": _execution_runtime(),
            "device": device,
            "hardware": _execution_hardware(device),
            "engine": engine_config.model_dump(mode="json") if engine_config is not None else None,
        }
        # Absent unless set, so identities of models on the default download list are unchanged.
        if config.hf_ignore_patterns is not None:
            descriptor["hf_ignore_patterns"] = config.hf_ignore_patterns
        encoded = json.dumps(
            descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    except (
        OSError,
        TypeError,
        ValueError,
        HFValidationError,
        RecursionError,
        RuntimeError,
        AssertionError,
        AttributeError,
    ):
        return None
    return "v2:sha256:" + hashlib.sha256(encoded).hexdigest()
