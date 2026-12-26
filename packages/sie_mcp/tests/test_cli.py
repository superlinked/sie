import json
import logging
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from sie_mcp import cli
from typer.testing import CliRunner, Result

_PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[Result, dict[str, Any]]]]:
    """Run ``serve`` with settings and a fake server; return the result and what uvicorn was started with."""
    root = logging.getLogger()
    handlers, level = root.handlers, root.level

    def _serve(run: Callable[[], None] = lambda: None, **env: str) -> tuple[Result, dict[str, Any]]:
        started: dict[str, Any] = {}

        def _run(*_args: object, **kwargs: Any) -> None:
            started.update(kwargs)
            run()

        monkeypatch.setattr(cli.uvicorn, "run", _run)
        root.handlers = []
        settings = {"SIE_LOG_LEVEL": None, "SIE_LOG_JSON": None, "COLUMNS": "200", **env}
        return CliRunner().invoke(cli.app, ["serve"], env=settings), started

    yield _serve
    root.handlers = handlers
    root.setLevel(level)


@pytest.mark.parametrize(
    ("name", "level", "root_level"),
    [
        ("INFO", "info", logging.INFO),
        ("warn", "warning", logging.WARNING),
        ("WARN", "warning", logging.WARNING),
        (" Warning ", "warning", logging.WARNING),
        ("trace", "debug", logging.DEBUG),
        ("Critical", "critical", logging.CRITICAL),
    ],
)
def test_serve_accepts_the_usual_log_level_names(serve: Any, name: str, level: str, root_level: int) -> None:
    result, started = serve(SIE_LOG_LEVEL=name)

    assert result.exit_code == 0, result.output
    assert started["log_level"] == level
    assert logging.getLogger().level == root_level


def test_serve_names_the_log_levels_when_it_refuses_one(serve: Any) -> None:
    result, started = serve(SIE_LOG_LEVEL="verbose")

    assert result.exit_code == 2
    assert "SIE_LOG_LEVEL" in result.output
    # One by one, because a narrow terminal breaks the line between them.
    for level in ("debug", "info", "warning", "error", "critical"):
        assert level in result.output
    assert started == {}


def test_serve_writes_json_lines_when_asked(serve: Any) -> None:
    def _log() -> None:
        logging.getLogger("uvicorn.access").warning('%s - "%s"', "127.0.0.1", "GET /healthz")

    result, started = serve(_log, SIE_LOG_JSON="true")

    # Without a config of its own, uvicorn logs through the root logger.
    assert started["log_config"] is None
    line = json.loads(result.output)
    assert line["level"] == "WARNING"
    assert line["logger"] == "uvicorn.access"
    assert line["message"] == '127.0.0.1 - "GET /healthz"'
    assert line["timestamp"].endswith("Z")


@pytest.mark.parametrize(
    ("arguments", "written"),
    [
        (["skill-zip"], ["superlinked-docs-skill.zip"]),
        (
            ["plugin-pack", "--mcp-url", "https://mcp.example.com/mcp"],
            [
                "superlinked-docs-plugin/INSTALL.md",
                "superlinked-docs-plugin/claude-code/parse-document/SKILL.md",
                "superlinked-docs-plugin/cowork/superlinked.md",
                "superlinked-docs-plugin/superlinked-docs-skill.zip",
            ],
        ),
    ],
)
def test_install_pack_commands_work_from_an_installed_wheel(
    tmp_path: Path, arguments: list[str], written: list[str]
) -> None:
    # The files that the wheel holds, in their places.
    wheel = tomllib.loads((_PACKAGE / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    site_packages = tmp_path / "lib" / "python3.12" / "site-packages"
    for package in wheel["packages"]:
        shutil.copytree(_PACKAGE / package, site_packages / Path(package).name)
    for source, target in wheel.get("force-include", {}).items():
        shutil.copytree(_PACKAGE / source, site_packages / target)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    result = subprocess.run(  # noqa: S603 - fixed arguments
        [sys.executable, "-m", "sie_mcp.cli", *arguments],
        env={**os.environ, "PYTHONPATH": str(site_packages)},
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    for name in written:
        assert (work_dir / "dist" / name).is_file()
