"""What ``sie-config serve`` says at a start that a later release refuses."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sie_config.cli import app
from typer.testing import CliRunner

_WARNING = "No token is set and sie-config listens on"
_REFUSED = "From 0.17.0, sie-config refuses to start like this"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "SIE_ADMIN_TOKEN",
        "SIE_CONFIG_READ_TOKEN",
        "SIE_AUTH_TOKEN",
        "SIE_AUTH_MODE",
        "SIE_DEPLOYMENT_ENV",
        "SIE_ENV",
        "SIE_LOG_LEVEL",
    ):
        monkeypatch.delenv(var, raising=False)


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
    assert f"{_REFUSED} unless SIE_AUTH_MODE=none is set." in output


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "[::1]", "localhost"])
def test_a_start_for_this_machine_does_not_warn(host: str) -> None:
    assert _WARNING not in _start("--host", host)


@pytest.mark.parametrize("name", ["SIE_ADMIN_TOKEN", "SIE_CONFIG_READ_TOKEN", "SIE_AUTH_TOKEN"])
def test_a_start_with_a_token_does_not_warn(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "a-token")

    output = _start()

    assert _WARNING not in output
    assert "a-token" not in output


_PRODUCTION = {"SIE_DEPLOYMENT_ENV": "production"}
_BLANK = "A token variable is set but holds no token, so"
_MODE_ALONE = "does not protect sie-config while no token is set."
_UNKNOWN_MODE = "is not a mode that sie-config knows."


@pytest.mark.parametrize(
    ("env", "host", "warnings"),
    [
        (_PRODUCTION, "0.0.0.0", ["refuses every config request in production."]),  # noqa: S104
        ({"SIE_ADMIN_TOKEN": ""}, "127.0.0.1", [_BLANK]),
        ({"SIE_CONFIG_READ_TOKEN": " ", "SIE_AUTH_MODE": "none"}, "0.0.0.0", [_BLANK]),  # noqa: S104
        ({"SIE_AUTH_MODE": "token"}, "127.0.0.1", [_MODE_ALONE]),
        ({"SIE_AUTH_MODE": "static", **_PRODUCTION}, "0.0.0.0", [_MODE_ALONE]),  # noqa: S104
        ({"SIE_AUTH_MODE": "token"}, "0.0.0.0", [_WARNING]),  # noqa: S104
        ({"SIE_AUTH_MODE": "oidc", "SIE_ADMIN_TOKEN": "a-token"}, "127.0.0.1", [_UNKNOWN_MODE]),
        ({"SIE_AUTH_MODE": "NONE"}, "0.0.0.0", [_UNKNOWN_MODE, _WARNING]),  # noqa: S104
    ],
)
def test_every_other_start_that_a_later_release_refuses_warns(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], host: str, warnings: list[str]
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    output = _start("--host", host)

    assert [output.count(warning) for warning in warnings] == [1] * len(warnings)
    assert output.count(_REFUSED) == len(warnings)
    assert "a-token" not in output


@pytest.mark.parametrize(
    ("env", "host"),
    [
        ({"SIE_AUTH_MODE": "none", **_PRODUCTION}, "0.0.0.0"),  # noqa: S104
        (_PRODUCTION, "127.0.0.1"),
        ({"SIE_AUTH_MODE": "auto"}, "127.0.0.1"),
        ({"SIE_AUTH_MODE": "token", "SIE_AUTH_TOKEN": "a-token", "SIE_ADMIN_TOKEN": ""}, "0.0.0.0"),  # noqa: S104
    ],
)
def test_a_start_that_a_later_release_accepts_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], host: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert _REFUSED not in _start("--host", host)


def test_none_still_warns_that_other_machines_can_reach_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIE_AUTH_MODE", "none")

    output = _start("--host", "0.0.0.0")  # noqa: S104

    assert output.count(_WARNING) == 1
    assert _REFUSED not in output
