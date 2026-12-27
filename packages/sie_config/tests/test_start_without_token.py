"""What ``sie-config serve`` says when it starts without a token."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sie_config.cli import app
from typer.testing import CliRunner

_WARNING = "No token is set and sie-config listens on"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SIE_ADMIN_TOKEN", "SIE_CONFIG_READ_TOKEN", "SIE_AUTH_TOKEN", "SIE_DEPLOYMENT_ENV", "SIE_ENV"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("SIE_LOG_LEVEL", raising=False)


def _start(*args: str) -> str:
    with patch("sie_config.cli.uvicorn.run") as run:
        result = CliRunner().invoke(app, ["serve", *args])
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    return result.output


@pytest.mark.parametrize("args", [(), ("--host", "0.0.0.0"), ("--host", "::"), ("--host", "10.0.0.7")])  # noqa: S104
def test_a_start_that_other_machines_can_reach_warns_once(args: tuple[str, ...]) -> None:
    output = _start(*args)

    assert output.count(_WARNING) == 1
    assert "SIE_ADMIN_TOKEN" in output
    assert "--host 127.0.0.1" in output
    assert "From 0.17.0, sie-config refuses to start like this unless SIE_AUTH_MODE=none is set." in output


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "[::1]", "localhost"])
def test_a_start_for_this_machine_does_not_warn(host: str) -> None:
    assert _WARNING not in _start("--host", host)


@pytest.mark.parametrize("name", ["SIE_ADMIN_TOKEN", "SIE_CONFIG_READ_TOKEN", "SIE_AUTH_TOKEN"])
def test_a_start_with_a_token_does_not_warn(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "a-token")

    output = _start()

    assert _WARNING not in output
    assert "a-token" not in output


def test_production_refuses_every_request_and_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_DEPLOYMENT_ENV", "production")

    assert _WARNING not in _start()
