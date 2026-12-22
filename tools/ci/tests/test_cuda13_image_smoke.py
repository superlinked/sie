from __future__ import annotations

from unittest.mock import Mock

import pytest

from tools.ci import cuda13_image_smoke


def test_exact_bundle_allowlist():
    assert cuda13_image_smoke.ALLOWED_BUNDLES == ("sglang-cu130", "sglang-qwen4", "tensorrt-llm")


@pytest.mark.parametrize("bundle", cuda13_image_smoke.ALLOWED_BUNDLES)
def test_commands_are_networkless_offline_and_never_publish(bundle):
    compile(cuda13_image_smoke.validation_script(bundle), f"<{bundle}-image-check>", "exec")
    commands = cuda13_image_smoke.docker_commands(bundle, "sie-cuda13-smoke:local")
    assert len(commands) == 2
    for command in commands:
        assert command[:3] == ["docker", "run", "--rm"]
        assert command[3:7] == ["--pull", "never", "--network", "none"]
        assert "HF_HUB_OFFLINE=1" in command
        assert "TRANSFORMERS_OFFLINE=1" in command
        assert not {"push", "login"} & set(command)
    assert commands[1][-5:] == ["resolve-deps", "--bundle", bundle, "--models-dir", "/app/models"]


@pytest.mark.parametrize("bundle", ["sglang-cu130", "sglang-qwen4"])
def test_sglang_check_uses_safe_distribution_and_adapter_surfaces(bundle):
    script = cuda13_image_smoke.validation_script(bundle)
    assert 'distribution("sglang")' in script
    assert "import tvm_ffi" in script
    assert "import xgrammar" in script
    assert "from sie_server.adapters.sglang import cuda13, gemma, generation, qwen4" in script
    assert "import sglang" not in script


@pytest.mark.parametrize(
    ("bundle", "sglang_version"),
    [("sglang-cu130", "1.0.0"), ("sglang-qwen4", "0.5.6.post3.dev15657+gb69214f35")],
)
def test_each_sglang_bundle_pins_its_own_engine(bundle, sglang_version):
    script = cuda13_image_smoke.validation_script(bundle)
    assert f'"sglang": "{sglang_version}",' in script
    assert "{sglang_version}" not in script


def test_sglang_native_wheels_require_exact_cu130_local_variants():
    script = cuda13_image_smoke.validation_script("sglang-cu130")
    assert '("flashinfer-jit-cache", "0.7.4"),' in script
    assert '("sgl-deep-gemm", "0.2.9"),' in script
    assert '("sglang-kernel", "0.4.11"),' in script
    assert '.partition("+")' in script
    assert '(upstream, "+", "cu130")' in script


def test_sglang_image_carries_flashinfer_prebuilt_sampling_module():
    script = cuda13_image_smoke.validation_script("sglang-cu130")
    assert "flashinfer_jit_cache.__version__.startswith(flashinfer_version)" in script
    assert "flashinfer_jit_cache.get_jit_cache_providers()" in script
    assert '{"sm80", "sm89", "sm90a", "sm100a", "sm103a", "sm120f"}' in script
    assert '/ "sampling" / "sampling.so").is_file()' in script


@pytest.mark.parametrize(
    ("bundle", "torch_version"),
    [("sglang-cu130", "2.14.1"), ("sglang-qwen4", "2.14.1"), ("tensorrt-llm", "2.11.0")],
)
def test_each_engine_pins_its_own_torch(bundle, torch_version):
    """The two bundles ship different torch builds, so a point version cannot be shared."""
    script = cuda13_image_smoke.validation_script(bundle)
    assert f'torch.__version__.split("+", 1)[0] == "{torch_version}"' in script
    assert script.count("torch.__version__.split") == 1


def test_common_checks_pin_only_the_cuda_family():
    assert 'torch.version.cuda.startswith("13.")' in cuda13_image_smoke.COMMON_CHECKS
    assert "torch.__version__" not in cuda13_image_smoke.COMMON_CHECKS


def test_tensorrt_check_locates_engine_and_verifies_qualified_sources():
    script = cuda13_image_smoke.validation_script("tensorrt-llm")
    assert 'find_spec("tensorrt_llm")' in script
    assert "import tensorrt_llm" not in script
    assert "HF_WEIGHT_LOADER_SHA256" in script
    assert "MODELING_T5_SHA256" in script
    assert "verify_exact_transformers_5_sources" in script
    assert '"tensorrt-llm": "1.3.0rc24"' in script


def test_unknown_bundle_is_rejected_before_docker(monkeypatch):
    run = Mock()
    monkeypatch.setattr(cuda13_image_smoke.subprocess, "run", run)
    with pytest.raises(ValueError, match="unsupported CUDA 13 bundle"):
        cuda13_image_smoke.docker_commands("unknown", "image:local")
    run.assert_not_called()
