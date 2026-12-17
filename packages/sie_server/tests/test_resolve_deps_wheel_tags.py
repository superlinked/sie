from __future__ import annotations

from pathlib import Path

import packaging.markers
import packaging.tags
import pytest
import yaml
from sie_server import cli
from sie_server.bundle_requirements import incompatible_wheels, resolve_bundle_requirements
from typer.testing import CliRunner

_PACKAGE = Path(__file__).resolve().parents[1]
_BUNDLES = _PACKAGE / "bundles"
_MODELS = _PACKAGE / "models"
_FLASH_ATTN_WHEEL = "flash_attn-2.7.4+cu129torch2.9-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"


def _target_linux_cpython(monkeypatch: pytest.MonkeyPatch, major: int, minor: int) -> None:
    """Make markers and wheel tags see CPython ``major.minor`` on Linux x86_64."""
    environment = packaging.markers.default_environment()
    version = f"{major}.{minor}"
    monkeypatch.setattr(
        packaging.markers,
        "default_environment",
        lambda: {
            **environment,
            "sys_platform": "linux",
            "platform_system": "Linux",
            "platform_machine": "x86_64",
            "python_version": version,
            "python_full_version": f"{version}.0",
        },
    )
    platforms = ["manylinux_2_28_x86_64", "manylinux_2_24_x86_64", "linux_x86_64"]
    target_tags = [
        *packaging.tags.cpython_tags((major, minor), platforms=platforms),
        *packaging.tags.compatible_tags((major, minor), f"cp{major}{minor}", platforms),
    ]
    monkeypatch.setattr(packaging.tags, "sys_tags", lambda: iter(target_tags))


def _resolve(*args: str) -> object:
    return CliRunner().invoke(cli.app, ["resolve-deps", "--models-dir", str(_MODELS), *args])


@pytest.mark.parametrize("bundle", ["default", "transformers5"])
def test_python_312_output_is_the_bundle_requirements(monkeypatch: pytest.MonkeyPatch, bundle: str) -> None:
    _target_linux_cpython(monkeypatch, 3, 12)
    deps = yaml.safe_load((_BUNDLES / f"{bundle}.yaml").read_text())["deps"]

    result = _resolve("-b", bundle)

    assert result.exit_code == 0, result.output
    assert result.stdout == "".join(f"{line}\n" for line in resolve_bundle_requirements(deps))
    assert _FLASH_ATTN_WHEEL in result.stdout


@pytest.mark.parametrize("bundle", ["default", "transformers5"])
def test_python_313_refuses_the_cp312_flash_attn_wheel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bundle: str
) -> None:
    _target_linux_cpython(monkeypatch, 3, 13)
    constraints = tmp_path / "constraints.txt"

    result = _resolve(
        "-b", bundle, "--lock", str(_PACKAGE.parents[1] / "uv.lock"), "--constraints-output", str(constraints)
    )

    assert result.exit_code == 1
    assert not constraints.exists()
    # The error is the whole output: no requirement reaches stdout.
    assert result.output == (
        f"Error: flash-attn wheel {_FLASH_ATTN_WHEEL} is built for cp312-cp312 (Python 3.12) "
        "and cannot be installed on Python 3.13: rerun with --cpu to leave out CUDA-only packages, "
        "or use Python 3.12\n"
    )


def test_python_313_cpu_output_drops_flash_attn_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    _target_linux_cpython(monkeypatch, 3, 13)
    deps = yaml.safe_load((_BUNDLES / "default.yaml").read_text())["deps"]

    result = _resolve("-b", "default", "--cpu")

    assert result.exit_code == 0, result.output
    assert result.stdout == "".join(f"{line}\n" for line in resolve_bundle_requirements(deps, exclude_cuda=True))
    assert "flash_attn" not in result.stdout


def test_only_active_wheels_with_no_matching_python_and_abi_tag_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _target_linux_cpython(monkeypatch, 3, 13)

    found = incompatible_wheels(
        [
            "pure @ https://example.com/pure-1.0-py3-none-any.whl",
            "stable @ https://example.com/stable-1.0-cp39-abi3-manylinux_2_28_x86_64.whl",
            "macos @ https://example.com/macos-1.0-cp312-cp312-macosx_11_0_arm64.whl ; sys_platform == 'darwin'",
            "sdist @ https://example.com/sdist-1.0.tar.gz",
            "ranged>=1",
            "native @ https://example.com/a/native-1.0-cp311-cp311-linux_x86_64.whl ; sys_platform == 'linux'",
        ]
    )

    assert [(wheel.name, wheel.filename, wheel.wheel_tags, wheel.pythons, wheel.cuda_only) for wheel in found] == [
        ("native", "native-1.0-cp311-cp311-linux_x86_64.whl", ("cp311-cp311",), ("3.11",), False)
    ]
