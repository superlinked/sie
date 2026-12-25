"""The MCP registry manifest describes the package that is actually published."""

import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from sie_mcp import cli
from sie_mcp.config import MCPConfig
from typer.testing import CliRunner

_PACKAGE = Path(__file__).resolve().parents[1]
_ROOT = _PACKAGE.parents[1]
_MANIFEST = json.loads((_PACKAGE / "server.json").read_text())
_PYPROJECT = tomllib.loads((_PACKAGE / "pyproject.toml").read_text())["project"]
_PYPI = next(package for package in _MANIFEST["packages"] if package["registryType"] == "pypi")


def test_manifest_names_the_published_package_and_version() -> None:
    assert _PYPI["identifier"] == _PYPROJECT["name"]
    assert _MANIFEST["version"] == _PYPI["version"] == _PYPROJECT["version"]
    assert len(_MANIFEST["description"]) <= 100


def test_release_please_keeps_both_manifest_versions_in_step() -> None:
    config = json.loads((_ROOT / "release-please-config.json").read_text())
    stamped = {
        entry["jsonpath"]
        for entry in config["packages"]["."]["extra-files"]
        if entry["path"] == "packages/sie_mcp/server.json"
    }
    assert stamped == {"$.version", "$.packages[0].version"}


def test_pypi_description_carries_the_ownership_marker() -> None:
    # The registry reads the PyPI description, which is the package README.
    assert _PYPROJECT["readme"] == "README.md"
    readme = (_PACKAGE / _PYPROJECT["readme"]).read_text()
    assert re.search(rf"mcp-name: {re.escape(_MANIFEST['name'])}(?=\s|-->|<)", readme)


def _cli_args(arguments: list[dict[str, Any]]) -> list[str]:
    args: list[str] = []
    for argument in arguments:
        value = argument.get("value", argument.get("default"))
        if argument["type"] == "named":
            args.extend([argument["name"], value])
        else:
            args.append(value)
    return args


def test_manifest_arguments_start_the_server_the_transport_names(monkeypatch: pytest.MonkeyPatch) -> None:
    started: dict[str, Any] = {}
    monkeypatch.setattr(cli.uvicorn, "run", lambda *_args, **kwargs: started.update(kwargs))

    result = CliRunner().invoke(cli.app, _cli_args(_PYPI["packageArguments"]))

    assert result.exit_code == 0, result.output
    port = next(argument for argument in _PYPI["packageArguments"] if argument.get("name") == "--port")
    url = _PYPI["transport"]["url"].replace("{--port}", port["default"])
    assert _PYPI["transport"]["type"] == "streamable-http"
    assert url == f"http://{started['host']}:{started['port']}/mcp"
    assert started["host"] == "127.0.0.1"


def test_manifest_environment_runs_a_local_edge_on_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    variables = {variable["name"]: variable for variable in _PYPI["environmentVariables"]}
    assert variables["SIE_API_KEY"]["isRequired"] is True
    assert variables["SIE_API_KEY"]["isSecret"] is True
    for name in ("SIE_BASE_URL", "SIE_MCP_CONNECTOR_SECRETS", "SIE_MCP_ALLOWED_HOSTS"):
        monkeypatch.delenv(name, raising=False)
        # A blank SIE_BASE_URL with a key stops the edge, so the manifest must not set one.
        assert name not in variables
    monkeypatch.setenv("SIE_API_KEY", "placeholder")
    for name, variable in variables.items():
        if "value" in variable:
            monkeypatch.setenv(name, variable["value"])

    cfg = MCPConfig.from_env()

    assert cfg.allow_anonymous is True
    assert cfg.allowed_hosts == []
    assert cfg.sie_api_key == "placeholder"


def test_image_build_has_the_readme_next_to_pyproject() -> None:
    # The builder stage installs sie-mcp from its pyproject, which reads the readme.
    copies = [
        line.split()[1:-1]
        for line in (_PACKAGE / "Dockerfile").read_text().splitlines()
        if line.startswith("COPY ") and "packages/sie_mcp/pyproject.toml" in line and line.split()[-1] == "./"
    ]
    assert copies
    for sources in copies:
        assert f"packages/sie_mcp/{_PYPROJECT['readme']}" in sources


def test_image_build_has_the_files_that_the_wheel_adds() -> None:
    # Also an editable install, as in the builder stage, reads the force-include sources.
    lines = (_PACKAGE / "Dockerfile").read_text().splitlines()
    install = next(index for index, line in enumerate(lines) if '-e "."' in line)
    added = tomllib.loads((_PACKAGE / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert added["force-include"]
    for source in added["force-include"]:
        assert f"COPY packages/sie_mcp/{source} {source}/" in lines[:install]


def test_pypi_description_links_resolve_off_github() -> None:
    # PyPI renders the readme without the repository, so a relative link breaks there.
    readme = (_PACKAGE / _PYPROJECT["readme"]).read_text()
    targets = re.findall(r"\]\(([^)\s]+)\)", readme)
    assert targets
    assert [target for target in targets if not target.startswith(("https://", "#"))] == []
