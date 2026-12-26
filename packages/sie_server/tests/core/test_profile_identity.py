import json
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from sie_server.config.engine import EngineConfig
from sie_server.config.model import ModelConfig
from sie_server.core import profile_identity

PIN = "a" * 40
FLASH = "sie_server.adapters.bge_m3_flash:BGEM3FlashAdapter"
EXECUTION_CODE = profile_identity._execution_code
NUMPY_LIBRARY = str(Path(np.__file__).resolve().parent.with_name("numpy.libs") / "libscipy_openblas64_.so")
OTHER_LIBRARY = str(Path(np.__file__).resolve().parent.with_name("scipy.libs") / "libscipy_openblas.so")


def config(**changes: object) -> ModelConfig:
    data = {
        "sie_id": "catalog/model",
        "hf_id": "weights/model",
        "hf_revision": PIN,
        "inputs": {"text": True},
        "tasks": {"encode": {"dense": {"dim": 384}}},
        "max_sequence_length": 512,
        "profiles": {
            "default": {
                "adapter_path": "sie_server.adapters.bge_m3:BGEM3Adapter",
                "max_batch_tokens": 8192,
                "compute_precision": "float32",
                "adapter_options": {
                    "loadtime": {"pooling": "mean", "trust_remote_code": False},
                    "runtime": {"normalize": True},
                },
            }
        },
        **changes,
    }
    return ModelConfig.model_validate(data)


@pytest.fixture(autouse=True)
def execution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        profile_identity, "_execution_code", lambda: {"sources": "f" * 64, "dependencies": {"torch": "2.9"}}
    )


def identity(model: ModelConfig, profile: str = "default", *, device: str = "cpu") -> str | None:
    return profile_identity.local_profile_identity(model, profile, device=device)


def observe_libraries(monkeypatch: pytest.MonkeyPatch, info: Callable[[], list[dict]]) -> None:
    monkeypatch.setattr(profile_identity, "_LIBRARIES_LOADED_AT_IMPORT", SimpleNamespace(info=info))


def test_alias_and_inheritance_preserve_resolved_identity() -> None:
    original = config()
    renamed = config(sie_id="alias/model")
    inherited = config(profiles={**original.model_dump()["profiles"], "other": {"extends": "default"}})
    assert identity(original) == identity(renamed)
    assert identity(original) == identity(inherited, "other")
    result = identity(original)
    assert result is not None
    assert result.startswith("v2:sha256:")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hf_id", "different/weights"),
        ("hf_revision", "b" * 40),
        ("max_sequence_length", 1024),
        ("hf_tokenizer_dependencies", {"tokenizer/model": "b" * 40}),
        ("hf_ignore_patterns", []),
        ("hf_ignore_patterns", ["*.bin"]),
    ],
)
def test_model_semantics_change_identity(field: str, value: object) -> None:
    assert identity(config()) != identity(config(**{field: value}))


def test_default_download_list_keeps_the_version_2_descriptor(monkeypatch: pytest.MonkeyPatch) -> None:
    descriptors: list[dict] = []
    real_dumps = json.dumps

    def capture(value: object, **kwargs: Any) -> str:
        if isinstance(value, dict) and "hf_revision" in value:
            descriptors.append(value)
        return real_dumps(value, **kwargs)

    monkeypatch.setattr(profile_identity.json, "dumps", capture)
    assert identity(config()) is not None
    assert identity(config(hf_ignore_patterns=[])) != identity(config(hf_ignore_patterns=None))
    assert "hf_ignore_patterns" not in descriptors[0]
    assert descriptors[1]["hf_ignore_patterns"] == []


@pytest.mark.parametrize(("section", "key", "value"), [("loadtime", "pooling", "cls"), ("runtime", "normalize", False)])
def test_profile_semantics_change_identity(section: str, key: str, value: object) -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"][section][key] = value
    assert identity(config()) != identity(ModelConfig.model_validate(data))


def test_precision_and_device_change_identity() -> None:
    data = config().model_dump()
    data["profiles"]["default"]["compute_precision"] = "float16"
    assert identity(config()) != identity(ModelConfig.model_validate(data))
    assert identity(config(), device="cpu") != identity(config(), device="cuda:0")


def test_execution_stack_change_changes_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    first = identity(config())
    monkeypatch.setattr(
        profile_identity, "_execution_code", lambda: {"sources": "e" * 64, "dependencies": {"torch": "2.9"}}
    )
    assert identity(config()) != first
    monkeypatch.setattr(
        profile_identity, "_execution_code", lambda: {"sources": "f" * 64, "dependencies": {"torch": "2.10"}}
    )
    assert identity(config()) != first


def test_runtime_settings_are_observed_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_identity, "_execution_runtime", lambda: {"matmul_precision": "highest"})
    first = identity(config())
    assert first is not None
    monkeypatch.setattr(profile_identity, "_execution_runtime", lambda: {"matmul_precision": "high"})
    assert identity(config()) != first


def test_runtime_version_failure_does_not_break_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    def incompatible_cudnn() -> None:
        raise RuntimeError("incompatible cuDNN")

    monkeypatch.setattr(profile_identity.torch.backends.cudnn, "version", incompatible_cudnn)
    assert identity(config()) is None


@pytest.mark.parametrize("revision", [None, "main", "short"])
def test_mutable_weights_have_no_identity(revision: str | None) -> None:
    assert identity(config(hf_revision=revision)) is None


def test_unpinned_tokenizer_has_no_identity() -> None:
    assert identity(config(hf_tokenizer_dependencies={"tokenizer/model": "main"})) is None


def test_remote_profile_cannot_claim_local_identity() -> None:
    data = config().model_dump()
    data["profiles"]["remote"] = {
        "adapter_path": "sie_server.adapters.remote.sie:SieUpstreamAdapter",
        "max_batch_tokens": 8192,
        "adapter_options": {"loadtime": {"upstream": "private", "upstream_model": "served/model"}},
    }
    assert identity(ModelConfig.model_validate(data), "remote") is None


def test_unidentified_custom_adapter_has_no_identity() -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_path"] = "custom.vendor:Adapter"
    assert identity(ModelConfig.model_validate(data)) is None


def test_unserializable_or_nonfinite_options_fail_closed() -> None:
    data = config().model_dump()
    for value in (object(), float("nan")):
        changed = deepcopy(data)
        changed["profiles"]["default"]["adapter_options"]["loadtime"]["custom"] = value
        assert identity(ModelConfig.model_validate(changed)) is None


def test_settings_order_does_not_change_identity() -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"] = {
        "runtime": {"normalize": True},
        "loadtime": {"pooling": "mean", "trust_remote_code": False},
    }
    assert identity(config()) == identity(ModelConfig.model_validate(data))


@pytest.mark.parametrize("source", ["/operator/local/model", "./local-model", "../local-model"])
def test_path_like_hf_source_has_no_identity(source: str) -> None:
    assert identity(config(hf_id=source)) is None


def test_local_weights_override_has_no_identity() -> None:
    assert identity(config(weights_path="/operator/local/model")) is None


def test_repo_shaped_local_directory_has_no_identity(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights" / "model").mkdir(parents=True)
    assert identity(config()) is None


@pytest.mark.parametrize(
    "adapter",
    [
        "sie_server.adapters.sglang:SGLangGenerationAdapter",
        "sie_server.adapters.mlx:MLXGenerationAdapter",
        "sie_server.adapters.bge_m3_flag:BGEM3FlagAdapter",
        "sie_server.adapters.sentence_transformer:SentenceTransformerDenseAdapter",
        "sie_server.adapters.sentence_transformer:SentenceTransformerSparseAdapter",
        "sie_server.adapters.cross_encoder:CrossEncoderAdapter",
    ],
)
def test_child_or_alternative_weights_engine_has_no_identity(adapter: str) -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_path"] = adapter
    data["profiles"]["default"]["adapter_options"]["loadtime"]["mlx_repo"] = "mutable/alternate-repo"
    assert identity(ModelConfig.model_validate(data)) is None


def test_lora_weights_have_no_identity() -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"]["runtime"]["lora_id"] = "mutable/adapter"
    assert identity(ModelConfig.model_validate(data)) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("revision", "main"),
        ("model_name_or_path", "mutable/alternate"),
        ("config_kwargs", {"revision": "main"}),
        ("config_kwargs", {"trust_remote_code": True}),
    ],
)
def test_loadtime_weight_or_remote_code_overrides_have_no_identity(key: str, value: object) -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"]["loadtime"][key] = value
    assert identity(ModelConfig.model_validate(data)) is None


def test_engine_defaults_must_be_identified_and_change_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: {"cuda": "observed test hardware"})
    data = config().model_dump()
    data["profiles"]["default"]["compute_precision"] = None
    model = ModelConfig.model_validate(data)
    assert identity(model, device="cuda:0") is None
    first = profile_identity.local_profile_identity(
        model, "default", device="cuda:0", engine_config=EngineConfig(default_compute_precision="float16")
    )
    second = profile_identity.local_profile_identity(
        model, "default", device="cuda:0", engine_config=EngineConfig(default_compute_precision="float32")
    )
    assert first is not None
    assert second is not None
    assert first != second


def test_remote_code_execution_has_no_identity() -> None:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"]["loadtime"]["trust_remote_code"] = True
    assert identity(ModelConfig.model_validate(data)) is None


def test_deep_options_fail_closed() -> None:
    value: object = "nested"
    for _ in range(1200):
        value = [value]
    data = config().model_dump()
    data["profiles"]["default"]["adapter_options"]["loadtime"]["custom"] = value
    assert identity(ModelConfig.model_validate(data)) is None


@pytest.mark.parametrize(
    "facts",
    [{"cpu": {"brand": "another CPU"}}, {"cuda": {"name": "another GPU"}}, {"cuda": {"driver": "new revision"}}],
)
def test_observed_hardware_changes_identity(monkeypatch: pytest.MonkeyPatch, facts: dict) -> None:
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: {"cpu": {"brand": "first CPU"}})
    first = identity(config())
    assert first is not None
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: facts)
    assert identity(config()) != first


def test_unavailable_hardware_never_claims_execution_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(device: str) -> dict:
        raise ValueError("cannot observe device")

    monkeypatch.setattr(profile_identity, "_execution_hardware", unavailable)
    assert identity(config()) is None


@pytest.mark.parametrize("variable", profile_identity._NUMERICAL_ENVIRONMENT)
def test_numerical_environment_changes_identity(monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    monkeypatch.delenv(variable, raising=False)
    first = identity(config())
    assert first is not None
    monkeypatch.setenv(variable, "different-runtime-setting")
    assert identity(config()) != first


def test_linux_cpu_facts_ignore_frequency_but_bind_all_observed_core_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    cpuinfo = "model name: CPU A\nflags: avx2 fma\nmicrocode: 1\nprocessor: 0\ncpu MHz: 3000\n"
    monkeypatch.setattr(profile_identity, "_hardware_text", lambda path: cpuinfo)
    first = profile_identity._cpu_hardware()
    cpuinfo += "model name: CPU A\nflags: avx2 fma\nmicrocode: 1\nprocessor: 1\ncpu MHz: 2500\n"
    assert profile_identity._cpu_hardware() == first
    cpuinfo += "model name: CPU B\nflags: avx2\nmicrocode: 2\n"
    assert profile_identity._cpu_hardware() != first


@pytest.mark.parametrize("cpuinfo", ["processor: 0\n", "model name: unidentified\n", "flags: avx2\n"])
def test_incomplete_cpu_hardware_facts_fail_closed(monkeypatch: pytest.MonkeyPatch, cpuinfo: str) -> None:
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    monkeypatch.setattr(profile_identity, "_hardware_text", lambda path: cpuinfo)
    assert identity(config()) is None


def test_cuda_hardware_is_observed_with_installed_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_identity, "_numerical_libraries", lambda: {"blas": "observed test BLAS"})
    monkeypatch.setattr(profile_identity, "_cpu_hardware", lambda: {"model": "CPU A"})
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    monkeypatch.setattr(profile_identity.torch.version, "cuda", "13.0")
    monkeypatch.setattr(
        profile_identity.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            name="GPU A", major=9, minor=0, total_memory=80 << 30, multi_processor_count=132
        ),
    )
    driver = "NVRM version: installed driver A"
    monkeypatch.setattr(profile_identity, "_hardware_text", lambda path: driver)
    first = identity(config(), device="cuda:0")
    assert first is not None
    driver = "NVRM version: installed driver B"
    assert identity(config(), device="cuda:0") != first
    driver = "NVRM version: installed driver A"
    monkeypatch.setattr(profile_identity, "_cpu_hardware", lambda: {"model": "CPU B"})
    assert identity(config(), device="cuda:0") != first


def test_device_label_cannot_replace_missing_driver_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(profile_identity, "_cpu_hardware", lambda: {"model": "CPU A"})
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    monkeypatch.setattr(profile_identity.torch.version, "cuda", "13.0")
    monkeypatch.setattr(
        profile_identity.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            name="GPU A", major=9, minor=0, total_memory=80 << 30, multi_processor_count=132
        ),
    )

    def missing(path: str) -> str:
        raise OSError("driver not visible")

    monkeypatch.setattr(profile_identity, "_hardware_text", missing)
    assert identity(config(), device="cuda:0") is None


@pytest.mark.parametrize("content", [b"", b" \n\t", b"x" * ((1 << 20) + 1)])
def test_empty_or_unbounded_hardware_facts_are_refused(tmp_path, content: bytes) -> None:
    path = tmp_path / "facts"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="hardware facts are unavailable"):
        profile_identity._hardware_text(str(path))


@pytest.mark.parametrize("error", [AssertionError, AttributeError, RuntimeError])
def test_cuda_observation_failure_does_not_break_model_metadata(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    monkeypatch.setattr(profile_identity, "_cpu_hardware", lambda: {"model": "CPU A"})
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    monkeypatch.setattr(profile_identity.torch.version, "cuda", "13.0")

    monkeypatch.setattr(profile_identity, "_numerical_libraries", lambda: {"blas": "observed test BLAS"})

    def unavailable(device: object) -> None:
        raise error("CUDA hardware not available")

    monkeypatch.setattr(profile_identity.torch.cuda, "get_device_properties", unavailable)
    assert identity(config(), device="cuda:99") is None


def test_numpy_blas_kernel_and_threads_change_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": "openblas"}}}
    )
    library = {
        "user_api": "blas",
        "internal_api": "openblas",
        "version": "0.3.30",
        "num_threads": 1,
        "architecture": "Haswell",
        "threading_layer": "pthreads",
        "filepath": NUMPY_LIBRARY,
    }
    observe_libraries(monkeypatch, lambda: [library])
    first = identity(config())
    assert first is not None
    library["architecture"] = "SkylakeX"
    assert identity(config()) != first
    library["architecture"] = "Haswell"
    library["num_threads"] = 2
    assert identity(config()) != first


def test_library_paths_do_not_enter_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": "openblas"}}}
    )
    library = {
        "user_api": "blas",
        "internal_api": "openblas",
        "version": "0.3.30",
        "filepath": NUMPY_LIBRARY,
        "architecture": "Haswell",
        "threading_layer": "pthreads",
        "num_threads": 1,
    }
    observe_libraries(monkeypatch, lambda: [library])
    first = identity(config())
    assert first is not None
    library["filepath"] = str(Path(NUMPY_LIBRARY).with_name("libscipy_openblas64_-other.so"))
    assert identity(config()) == first


@pytest.mark.parametrize(
    "libraries",
    [[], [{"user_api": "blas", "internal_api": "openblas", "version": None, "filepath": NUMPY_LIBRARY}]],
)
def test_unknown_numerical_libraries_refuse_identity(monkeypatch: pytest.MonkeyPatch, libraries: list[dict]) -> None:
    observe_libraries(monkeypatch, lambda: libraries)
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Linux")
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: {"cpu": "test CPU"})
    assert identity(config()) is None


@pytest.mark.parametrize("other_blas", [False, True])
def test_accelerate_identity_binds_installed_os_version(monkeypatch: pytest.MonkeyPatch, other_blas: bool) -> None:
    libraries = (
        [
            {
                "user_api": "blas",
                "internal_api": "openblas",
                "version": "0.3.30",
                "num_threads": 1,
                "threading_layer": "pthreads",
                "architecture": "Haswell",
            }
        ]
        if other_blas
        else []
    )
    observe_libraries(monkeypatch, lambda: libraries)
    monkeypatch.setattr(profile_identity.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": "accelerate"}}}
    )
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: {"cpu": "test CPU"})
    monkeypatch.setattr(profile_identity.platform, "mac_ver", lambda: ("15.7", (), "arm64"))
    first = identity(config())
    assert first is not None
    monkeypatch.setattr(profile_identity.platform, "mac_ver", lambda: ("15.8", (), "arm64"))
    assert identity(config()) != first


@pytest.mark.parametrize("api", ["flexiblas", "mkl", "unknown"])
def test_unobserved_kernel_dispatch_never_claims_identity(monkeypatch: pytest.MonkeyPatch, api: str) -> None:
    library = {
        "user_api": "blas",
        "internal_api": api,
        "version": "1.0",
        "num_threads": 1,
        "threading_layer": "pthreads",
        "architecture": "Haswell",
        "current_backend": "OPENBLAS",
        "filepath": NUMPY_LIBRARY,
    }
    observe_libraries(monkeypatch, lambda: [library])
    assert identity(config()) is None
    library["current_backend"] = "MKL"
    assert identity(config()) is None


@pytest.mark.parametrize("build", ["unidentified-system-blas", "mkl", "flexiblas", "blis"])
def test_unrelated_blas_cannot_authorize_numpy_backend(monkeypatch: pytest.MonkeyPatch, build: str) -> None:
    library = {
        "user_api": "blas",
        "internal_api": "openblas",
        "version": "0.3.30",
        "num_threads": 1,
        "threading_layer": "pthreads",
        "architecture": "Haswell",
        "filepath": NUMPY_LIBRARY,
    }
    observe_libraries(monkeypatch, lambda: [library])
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": build}}}
    )
    assert identity(config()) is None


def test_numpy_build_requires_its_own_blas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": "openblas"}}}
    )
    library = {
        "user_api": "blas",
        "internal_api": "openblas",
        "version": "0.3.30",
        "num_threads": 1,
        "threading_layer": "pthreads",
        "architecture": "Haswell",
        "filepath": OTHER_LIBRARY,
    }
    observe_libraries(monkeypatch, lambda: [library])
    assert identity(config()) is None


def test_libraries_other_packages_load_do_not_change_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        profile_identity.np, "show_config", lambda **kwargs: {"Build Dependencies": {"blas": {"name": "openblas"}}}
    )
    numpy_blas = {
        "user_api": "blas",
        "internal_api": "openblas",
        "version": "0.3.30",
        "num_threads": 1,
        "threading_layer": "pthreads",
        "architecture": "Haswell",
        "filepath": NUMPY_LIBRARY,
    }
    loaded = [numpy_blas]
    observe_libraries(monkeypatch, lambda: list(loaded))
    first = identity(config())
    assert first is not None
    loaded.append({**numpy_blas, "architecture": "SkylakeX", "filepath": OTHER_LIBRARY})
    loaded.append({**numpy_blas, "internal_api": "mkl", "filepath": OTHER_LIBRARY})
    loaded.append({"user_api": "openmp", "internal_api": "openmp", "num_threads": 8, "filepath": OTHER_LIBRARY})
    assert identity(config()) == first


_LOAD_PROBE = """
import importlib, json
from sie_server.config.model import ModelConfig
from sie_server.core.profile_identity import local_profile_identity
config = ModelConfig.model_validate_json(%r)
before = local_profile_identity(config, "default", device="cpu")
importlib.import_module("transformers.models.xlm_roberta.modeling_xlm_roberta")
print(json.dumps([before, local_profile_identity(config, "default", device="cpu")]))
"""


def test_identity_is_the_same_before_and_after_the_model_stack_is_imported() -> None:
    script = _LOAD_PROBE % config().model_dump_json()
    result = subprocess.run(  # noqa: S603 - executes the fixed local interpreter
        [sys.executable, "-c", script], capture_output=True, check=True, text=True, timeout=300
    )
    before, after = json.loads(result.stdout.strip().splitlines()[-1])
    assert before is not None
    assert before == after


_STARTUP_PROBE = """
import json, threading
from threadpoolctl import ThreadpoolController
walks = []
find_libraries = ThreadpoolController.__init__
def record(self):
    walks.append([threading.current_thread() is threading.main_thread(), threading.active_count()])
    find_libraries(self)
ThreadpoolController.__init__ = record
import sie_server.cli
from sie_server.config.model import ModelConfig
from sie_server.core.profile_identity import local_profile_identity
at_startup = list(walks)
identity = local_profile_identity(ModelConfig.model_validate_json(%r), "default", device="cpu")
print(json.dumps([at_startup, walks, identity]))
"""


def test_loaded_libraries_are_walked_only_at_startup_while_no_other_thread_runs() -> None:
    """A walk beside a thread that imports an extension module can deadlock the process.

    The walk holds the dynamic loader's lock and waits for the GIL. The import
    holds the GIL and waits for the loader's lock.
    """
    script = _STARTUP_PROBE % config().model_dump_json()
    result = subprocess.run(  # noqa: S603 - executes the fixed local interpreter
        [sys.executable, "-c", script], capture_output=True, check=True, text=True, timeout=300
    )
    at_startup, walks, observed = json.loads(result.stdout.strip().splitlines()[-1])
    assert at_startup == [[True, 1]]
    assert walks == at_startup
    assert observed is not None


def flash_config(**profiles: object) -> ModelConfig:
    data = config().model_dump()
    data["profiles"]["default"]["adapter_path"] = FLASH
    data["profiles"].update(profiles)
    return ModelConfig.model_validate(data)


def test_flash_bge_m3_profile_has_its_own_identity() -> None:
    flash = identity(flash_config())
    assert flash is not None
    assert flash.startswith("v2:sha256:")
    assert flash != identity(config())


def test_sibling_lora_leaves_an_unmerged_lora_family_identified() -> None:
    lora = {"banking": {"extends": "default", "adapter_options": {"runtime": {"lora_id": "mutable/adapter"}}}}
    model = flash_config(**lora)
    assert identity(model) is not None
    assert identity(model) == identity(flash_config())
    assert identity(model, "banking") is None


def test_sibling_lora_still_refuses_other_families() -> None:
    data = config().model_dump()
    data["profiles"]["banking"] = {"extends": "default", "adapter_options": {"runtime": {"lora_id": "mutable/adapter"}}}
    assert identity(ModelConfig.model_validate(data)) is None


class _Installed:
    def __init__(self, record: str | None) -> None:
        self.version = "1.0"
        self._record = record

    def read_text(self, name: str) -> str | None:
        return self._record if name == "RECORD" else None


def test_inference_library_builds_are_bound_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    records: dict[str, str | None] = {"flash-attn": "flash_attn/__init__.py,sha256=a,1\n"}

    def installed(name: str) -> _Installed:
        if name not in records:
            raise PackageNotFoundError(name)
        return _Installed(records[name])

    monkeypatch.setattr(profile_identity, "distribution", installed)
    first = EXECUTION_CODE.__wrapped__()
    assert first["dependencies"]["torch"] is None
    assert first["dependencies"]["flash-attn"]["version"] == "1.0"
    records["flash-attn"] = "flash_attn/__init__.py,sha256=b,1\n"
    assert EXECUTION_CODE.__wrapped__()["dependencies"]["flash-attn"] != first["dependencies"]["flash-attn"]
    records["flash-attn"] = None
    with pytest.raises(ValueError, match="builds cannot be identified"):
        EXECUTION_CODE.__wrapped__()


def test_attention_backend_selection_changes_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    first = identity(config())
    assert first is not None
    enabled = profile_identity.torch.backends.cuda.flash_sdp_enabled()
    monkeypatch.setattr(profile_identity.torch.backends.cuda, "flash_sdp_enabled", lambda: not enabled)
    assert identity(config()) != first


_CATALOG = Path(profile_identity.__file__).resolve().parents[3] / "models"
_FLASH_ONLY_CATALOG = sorted(
    path.name
    for path in _CATALOG.glob("*.yaml")
    if ((yaml.safe_load(path.read_text()).get("profiles") or {}).get("default") or {}).get("adapter_path")
    in profile_identity._FLASH_ONLY_ADAPTERS
)


def flash_device(monkeypatch: pytest.MonkeyPatch, *, available: bool) -> None:
    monkeypatch.setattr(profile_identity, "_execution_hardware", lambda device: {"cuda": {"capability": [8, 9]}})
    monkeypatch.setattr(profile_identity, "is_flash_attention_available", lambda device: available)


def test_flash_only_families_cover_catalog_models() -> None:
    assert len(_FLASH_ONLY_CATALOG) >= 4


@pytest.mark.parametrize("name", _FLASH_ONLY_CATALOG)
def test_catalog_flash_models_are_identified_only_on_the_flash_path(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    model = ModelConfig.model_validate(yaml.safe_load((_CATALOG / name).read_text()))
    engine = EngineConfig()
    flash_device(monkeypatch, available=True)
    value = profile_identity.local_profile_identity(model, "default", device="cuda:0", engine_config=engine)
    assert value is not None
    assert value.startswith("v2:sha256:")
    flash_device(monkeypatch, available=False)
    assert profile_identity.local_profile_identity(model, "default", device="cuda:0", engine_config=engine) is None
    assert profile_identity.local_profile_identity(model, "default", device="cpu", engine_config=engine) is None


@pytest.mark.parametrize(
    "adapter",
    [
        "sie_server.adapters.xlm_roberta_flash:XLMRobertaFlashAdapter",
        "sie_server.adapters.modernbert_flash:ModernBERTFlashAdapter",
        "sie_server.adapters.splade_flash.adapter:SPLADEFlashAdapter",
        "sie_server.adapters.qwen2_flash:Qwen2FlashAdapter",
        "sie_server.adapters.modernbert_flash_cross_encoder:ModernBertFlashCrossEncoderAdapter",
        "sie_server.adapters.jina_flash_cross_encoder:JinaFlashCrossEncoderAdapter",
        "sie_server.adapters.colbert_modernbert_flash.adapter:ColBERTModernBERTFlashAdapter",
        "sie_server.adapters.colbert_rotary_flash:ColBERTRotaryFlashAdapter",
        "sie_server.adapters.gte_sparse_flash:GTESparseFlashAdapter",
        "sie_server.adapters.rope_flash:RoPEFlashAdapter",
    ],
)
def test_flash_families_with_unbound_inputs_have_no_identity(monkeypatch: pytest.MonkeyPatch, adapter: str) -> None:
    flash_device(monkeypatch, available=True)
    data = config().model_dump()
    data["profiles"]["default"]["adapter_path"] = adapter
    assert profile_identity._adapter_source_available(adapter)
    assert identity(ModelConfig.model_validate(data), device="cuda:0") is None


@pytest.mark.parametrize("trust", [True, "true"])
def test_flash_only_families_still_refuse_remote_code(monkeypatch: pytest.MonkeyPatch, trust: object) -> None:
    flash_device(monkeypatch, available=True)
    data = config().model_dump()
    data["profiles"]["default"]["adapter_path"] = (
        "sie_server.adapters.bert_flash_cross_encoder:BertFlashCrossEncoderAdapter"
    )
    assert identity(ModelConfig.model_validate(data), device="cuda:0") is not None
    data["profiles"]["default"]["adapter_options"]["loadtime"]["trust_remote_code"] = trust
    assert identity(ModelConfig.model_validate(data), device="cuda:0") is None


def test_an_identified_fallback_needs_no_flash_path(monkeypatch: pytest.MonkeyPatch) -> None:
    flash_device(monkeypatch, available=False)
    assert identity(flash_config(), device="cuda:0") is not None
