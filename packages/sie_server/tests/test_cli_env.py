from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import Result
from sie_server import cli
from sie_server.app.app_state_config import AppStateConfig
from sie_server.config.engine import EngineConfig
from typer.testing import CliRunner


class _Serve:
    """Run ``sie-server serve`` up to the point where the server would start."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.config: AppStateConfig | None = None
        self.instrumentation: bool | None = None
        self.models_dir = tmp_path / "models"
        self.models_dir.mkdir()
        for name in ("org/one", "org/two"):
            (self.models_dir / f"{name.replace('/', '__')}.yaml").write_text(
                yaml.safe_dump(
                    {
                        "sie_id": name,
                        "package_backed": True,
                        "tasks": {"extract": {}},
                        "profiles": {
                            "default": {
                                "max_batch_tokens": 1024,
                                "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                            }
                        },
                    }
                )
            )
        for variable in [v for v in os.environ if v.startswith("SIE_")]:
            monkeypatch.delenv(variable)
        monkeypatch.setattr(cli, "run_server", self._capture)
        # The result must not depend on the machine that runs the test.
        monkeypatch.setattr(cli, "detect_device", lambda: "cuda")

    def _capture(self, *, config: AppStateConfig, **_: Any) -> None:
        self.config = config
        self.instrumentation = EngineConfig().instrumentation

    def __call__(self, *args: str, **env: str) -> Result:
        return CliRunner().invoke(cli.app, ["serve", *args], env=env)


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Serve:
    return _Serve(monkeypatch, tmp_path)


def test_serve_reads_its_settings_from_the_environment(serve: _Serve) -> None:
    result = serve(SIE_DEVICE="cpu", SIE_MODELS_DIR=str(serve.models_dir), SIE_MODEL_FILTER="org/one")

    assert result.exit_code == 0, result.output
    assert serve.config is not None
    assert serve.config.device == "cpu"
    assert serve.config.models_dir == str(serve.models_dir)
    assert serve.config.model_filter == ["org/one"]


def test_a_flag_wins_over_its_variable(serve: _Serve, tmp_path: Path) -> None:
    result = serve(
        "--device",
        "cpu",
        "--models-dir",
        str(serve.models_dir),
        "--models",
        "org/two",
        SIE_DEVICE="mps",
        SIE_MODELS_DIR=str(tmp_path / "elsewhere"),
        SIE_MODEL_FILTER="org/one",
    )

    assert result.exit_code == 0, result.output
    assert serve.config is not None
    assert serve.config.device == "cpu"
    assert serve.config.models_dir == str(serve.models_dir)
    assert serve.config.model_filter == ["org/two"]


def test_a_bundle_flag_wins_over_the_model_filter_variable(serve: _Serve) -> None:
    result = serve(
        "--bundle", "fake", "--device", "cpu", "--models-dir", str(serve.models_dir), SIE_MODEL_FILTER="org/one"
    )

    assert result.exit_code == 0, result.output
    assert "SIE_MODEL_FILTER is ignored" in result.output
    assert serve.config is not None
    assert serve.config.model_filter == ["org/one", "org/two"]


def test_two_selecting_flags_are_still_an_error(serve: _Serve) -> None:
    result = serve("--bundle", "fake", "--models", "org/one", "--models-dir", str(serve.models_dir))

    assert result.exit_code == 1
    assert "Cannot specify both --bundle and --models" in result.output


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_variable_counts_as_unset(serve: _Serve, blank: str) -> None:
    names = ("SIE_DEVICE", "SIE_DEVICES", "SIE_MODELS_DIR", "SIE_MODEL_FILTER", "SIE_INSTRUMENTATION")
    result = serve("--bundle", "fake", **dict.fromkeys(names, blank))

    assert result.exit_code == 0, result.output
    assert "ignored" not in result.output
    assert serve.config is not None
    assert serve.config.device == "cuda"
    assert serve.config.models_dir == str(Path(cli.DEFAULT_MODELS_DIR).resolve())
    assert serve.config.model_filter
    assert serve.instrumentation is False


@pytest.mark.parametrize("from_flag", [False, True])
@pytest.mark.parametrize(
    ("device", "devices"),
    [("cpu", "cuda:0"), ("mps", "cuda:0"), ("cuda", "cpu"), ("cuda:1", "cuda:0"), ("cuda:2", "cuda:0,cuda:1")],
)
def test_a_chosen_device_outside_the_devices_is_refused(
    serve: _Serve, from_flag: bool, device: str, devices: str
) -> None:
    flags = ("--device", device) if from_flag else ()
    env = {} if from_flag else {"SIE_DEVICE": device}
    result = serve("--bundle", "fake", "--models-dir", str(serve.models_dir), *flags, **env, SIE_DEVICES=devices)

    assert result.exit_code == 1
    assert f"Error: The device '{device}' is not in SIE_DEVICES ({devices})" in result.output
    assert serve.config is None


@pytest.mark.parametrize(
    ("device", "detected", "devices", "expected"),
    [
        ("cpu", "cuda", "cpu", "cpu"),
        ("cuda", "cpu", "cuda:0", "cuda"),
        ("cuda", "cpu", "cuda:0,cuda:1", "cuda"),
        ("cuda:1", "cpu", "cuda:0,cuda:1", "cuda:1"),
        ("cuda:0", "cpu", "cuda", "cuda:0"),
        ("auto", "cpu", "cuda:0", "cuda"),
        ("", "cpu", "cuda:0", "cuda"),
        ("AUTO", "cpu", "cuda:0", "cuda"),
        (" CUDA:0 ", "cpu", "cuda:0", "cuda:0"),
    ],
)
def test_a_device_among_the_devices_starts(
    serve: _Serve, monkeypatch: pytest.MonkeyPatch, device: str, detected: str, devices: str, expected: str
) -> None:
    monkeypatch.setattr(cli, "detect_device", lambda: detected)
    result = serve("--bundle", "fake", "--models-dir", str(serve.models_dir), SIE_DEVICE=device, SIE_DEVICES=devices)

    assert result.exit_code == 0, result.output
    assert serve.config is not None
    assert serve.config.device == expected


def test_a_filter_without_names_selects_no_model(serve: _Serve) -> None:
    result = serve("--device", "cpu", "--models-dir", str(serve.models_dir), SIE_MODEL_FILTER=" , ")

    assert result.exit_code == 0, result.output
    assert serve.config is not None
    assert serve.config.model_filter == []


@pytest.mark.parametrize(
    ("flags", "env"),
    [(("--preload", "org/one"), {}), ((), {"SIE_PRELOAD_MODELS": "org/one"})],
)
def test_a_filter_without_names_refuses_a_preload(serve: _Serve, flags: tuple[str, ...], env: dict[str, str]) -> None:
    result = serve("--device", "cpu", "--models-dir", str(serve.models_dir), *flags, **env, SIE_MODEL_FILTER=" , ")

    assert result.exit_code == 1
    assert "Preload model(s) not in model filter: org/one" in result.output
    assert serve.config is None


def test_a_bundle_without_models_starts_with_a_preload(serve: _Serve) -> None:
    result = serve(
        "--bundle",
        "fake",
        "--device",
        "cpu",
        "--models-dir",
        str(serve.models_dir),
        SIE_POOL="company-a",
        SIE_PRELOAD_MODELS="org/one",
    )

    assert result.exit_code == 0, result.output
    assert serve.config is not None
    assert serve.config.model_filter == []


@pytest.mark.parametrize(
    ("value", "from_variable"),
    [(None, False), ("", False), (" ", False), ("1", True), ("on", True), ("TRUE", True), ("0", False), ("off", False)],
)
def test_instrumentation_comes_from_the_flag_or_the_variable(
    serve: _Serve, value: str | None, from_variable: bool
) -> None:
    args = ("--bundle", "fake", "--device", "cpu", "--models-dir", str(serve.models_dir))
    env = {} if value is None else {"SIE_INSTRUMENTATION": value}

    result = serve(*args, **env)
    assert result.exit_code == 0, result.output
    assert serve.instrumentation is from_variable

    result = serve(*args, "--instrumentation", **env)
    assert result.exit_code == 0, result.output
    assert serve.instrumentation is True


def test_an_invalid_instrumentation_variable_stops_the_start_unless_the_flag_is_given(serve: _Serve) -> None:
    args = ("--bundle", "fake", "--device", "cpu", "--models-dir", str(serve.models_dir))

    result = serve(*args, SIE_INSTRUMENTATION="maybe")
    assert result.exit_code == 2
    assert "'maybe' is not a valid" in result.output
    assert serve.config is None

    result = serve(*args, "--instrumentation", SIE_INSTRUMENTATION="maybe")
    assert result.exit_code == 0, result.output
    assert serve.instrumentation is True
