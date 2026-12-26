"""The log level option of ``sie-config serve``."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sie_config.cli import app
from typer.testing import CliRunner


@pytest.mark.parametrize(
    ("given", "used"), [("WARN", "warning"), ("warning", "warning"), ("Info", "info"), ("trace", "debug")]
)
def test_serve_accepts_the_usual_level_names(given: str, used: str) -> None:
    with patch("sie_config.cli.uvicorn.run") as run, patch("sie_config.cli.setup_logging") as setup:
        result = CliRunner().invoke(app, ["serve"], env={"SIE_LOG_LEVEL": given})
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["log_level"] == used
    assert setup.call_args.args == (used,)


def test_serve_names_the_levels_it_accepts() -> None:
    with patch("sie_config.cli.uvicorn.run") as run:
        result = CliRunner().invoke(app, ["serve"], env={"SIE_LOG_LEVEL": "verbose"})
    assert result.exit_code == 2
    # One by one, because a narrow terminal breaks the line between them.
    for level in ("debug", "info", "warning", "error", "critical"):
        assert level in result.output
    run.assert_not_called()
