import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from sie_mcp import cli
from typer.testing import CliRunner, Result

_PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[Result, dict[str, Any]]]]:
    """Run ``serve`` with settings and a fake server; return the result and what uvicorn was started with."""
    root = logging.getLogger()
    loggers = [root, *(logging.getLogger(name) for name in ("uvicorn", "uvicorn.error", "uvicorn.access"))]
    before = [(logger, logger.handlers, logger.level, logger.propagate) for logger in loggers]

    def _serve(run: Callable[[], None] = lambda: None, **env: str) -> tuple[Result, dict[str, Any]]:
        started: dict[str, Any] = {}

        def _run(target: str, **kwargs: Any) -> None:
            started.update(kwargs)
            sent = pickle.dumps(uvicorn.Config(target, **kwargs))
            # A reload or a second worker starts a process with fresh loggers, which gets only this.
            for logger in loggers:
                logger.handlers = []
            pickle.loads(sent).configure_logging()  # noqa: S301 — made two lines above
            run()

        monkeypatch.setattr(cli.uvicorn, "run", _run)
        for logger in loggers:
            logger.handlers = []
        settings = {"SIE_LOG_LEVEL": None, "SIE_LOG_JSON": None, "COLUMNS": "200", **env}
        return CliRunner().invoke(cli.app, ["serve"], env=settings), started

    yield _serve
    for logger, handlers, level, propagate in before:
        logger.handlers, logger.propagate = handlers, propagate
        logger.setLevel(level)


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


def _log() -> None:
    logging.getLogger("sie_mcp.server").info("ready")
    logging.getLogger("uvicorn.error").info("started")
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/healthz", "1.1", 200)


def test_serve_writes_json_lines_when_asked(serve: Any) -> None:
    result, _started = serve(_log, SIE_LOG_JSON="true")

    lines = [json.loads(line) for line in result.output.splitlines()]
    assert [(line["level"], line["logger"], line["message"]) for line in lines] == [
        ("INFO", "sie_mcp.server", "ready"),
        ("INFO", "uvicorn.error", "started"),
        ("INFO", "uvicorn.access", '127.0.0.1:1 - "GET /healthz HTTP/1.1" 200'),
    ]
    assert all(line["timestamp"].endswith("Z") for line in lines)


def test_serve_writes_each_record_once_as_text(serve: Any) -> None:
    result, _started = serve(_log)

    own, started, access = result.output.splitlines()
    assert own.endswith("INFO sie_mcp.server ready")
    assert started.split() == ["INFO:", "started"]
    assert access.split() == ["INFO:", "127.0.0.1:1", "-", '"GET', "/healthz", 'HTTP/1.1"', "200", "OK"]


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
