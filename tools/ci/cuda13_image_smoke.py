"""Validate CUDA 13 image dependency contracts without a GPU driver."""

from __future__ import annotations

import argparse
import subprocess
import textwrap

ALLOWED_BUNDLES = ("sglang-cu130", "sglang-qwen4", "tensorrt-llm")

COMMON_CHECKS = """
import importlib.metadata
import sie_audio_prep
import sie_sdk
import sie_server
import torch
import transformers

assert torch.version.cuda and torch.version.cuda.startswith("13."), torch.version.cuda
"""

SGLANG_ENGINE_VERSIONS = {
    "sglang-cu130": "1.0.0",
    # Temporary Git pin of SGLang's Qwen4 commit; see bundles/sglang-qwen4.yaml.
    "sglang-qwen4": "0.5.6.post3.dev15657+gb69214f35",
}

SGLANG_CHECKS = """
from pathlib import Path

import flashinfer_jit_cache
import tvm_ffi
import xgrammar
from sie_server.adapters.sglang import cuda13, gemma, generation, qwen4

assert torch.__version__.split("+", 1)[0] == "2.14.1", torch.__version__
expected = {
    "sglang": "{sglang_version}",
    "transformers": "5.19.0",
    "kernels": "0.14.1",
    "flashinfer-python": "0.7.4",
    "xgrammar": "0.2.7",
    "apache-tvm-ffi": "0.1.11",
}
for distribution, version in expected.items():
    assert importlib.metadata.version(distribution) == version, distribution
for distribution, upstream in (
    ("flashinfer-jit-cache", "0.7.4"),
    ("sgl-deep-gemm", "0.2.9"),
    ("sglang-kernel", "0.4.11"),
):
    actual_upstream, separator, variant = importlib.metadata.version(distribution).partition("+")
    assert (actual_upstream, separator, variant) == (upstream, "+", "cu130"), distribution
flashinfer_version = importlib.metadata.version("flashinfer-python")
assert flashinfer_jit_cache.__version__.startswith(flashinfer_version), flashinfer_jit_cache.__version__
providers = {provider.provider_id: provider for provider in flashinfer_jit_cache.get_jit_cache_providers()}
assert set(providers) == {"sm80", "sm89", "sm90a", "sm100a", "sm103a", "sm120f"}, sorted(providers)
for provider in providers.values():
    assert provider.version.startswith(flashinfer_version), provider.provider_id
    assert (Path(provider.jit_cache_dir) / "sampling" / "sampling.so").is_file(), provider.provider_id
assert importlib.metadata.distribution("sglang").files
"""

TENSORRT_LLM_CHECKS = """
import hashlib
import importlib.util
from pathlib import Path

from sie_server.adapters.tensorrt_llm import _server, compat, generation

assert torch.__version__.split("+", 1)[0] == "2.11.0", torch.__version__
expected = {
    "tensorrt-llm": "1.3.0rc24",
    "transformers": "5.5.4",
    "flashinfer-python": "0.6.16",
    "cuda-tile": "1.6.0rc8",
    "triton": "3.6.0",
    "nvidia-cutlass-dsl": "4.5.0",
    "nvidia-cuda-tileiras": "13.1.80",
    "nvidia-matmul-heuristics": "0.1.0.27",
    "cuda-pathfinder": "1.7.0",
    "nvidia-nccl-cu13": "2.28.9",
    "flash-attn-4": "4.0.0b11",
    "torch-c-dlpack-ext": "0.1.3",
    "xgrammar": "0.1.32",
    "apache-tvm-ffi": "0.1.6",
    "mpmath": "1.3.0",
}
for distribution, version in expected.items():
    assert importlib.metadata.version(distribution) == version, distribution

engine = importlib.util.find_spec("tensorrt_llm")
assert engine is not None and engine.submodule_search_locations
engine_root = Path(next(iter(engine.submodule_search_locations)))
guarded_sources = {
    engine_root / "_torch/models/checkpoints/hf/weight_loader.py": compat.HF_WEIGHT_LOADER_SHA256,
    engine_root / "_torch/models/modeling_t5.py": compat.MODELING_T5_SHA256,
}
for source, expected_sha256 in guarded_sources.items():
    assert source.is_file(), source
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_sha256, source

from transformers.models.t5 import tokenization_t5
from transformers import tokenization_utils_tokenizers

compat.verify_exact_transformers_5_sources(tokenization_t5, tokenization_utils_tokenizers)
"""


def validation_script(bundle: str) -> str:
    if bundle in SGLANG_ENGINE_VERSIONS:
        specific = SGLANG_CHECKS.replace("{sglang_version}", SGLANG_ENGINE_VERSIONS[bundle])
    elif bundle == "tensorrt-llm":
        specific = TENSORRT_LLM_CHECKS
    else:
        raise ValueError(f"unsupported CUDA 13 bundle: {bundle}")
    return textwrap.dedent(COMMON_CHECKS + specific)


def docker_commands(bundle: str, image_tag: str) -> list[list[str]]:
    script = validation_script(bundle)
    common = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
    ]
    return [
        [*common, "--entrypoint", "python", image_tag, "-c", script],
        [*common, image_tag, "resolve-deps", "--bundle", bundle, "--models-dir", "/app/models"],
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", choices=ALLOWED_BUNDLES)
    parser.add_argument("image_tag")
    args = parser.parse_args()
    for command in docker_commands(args.bundle, args.image_tag):
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
