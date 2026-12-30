"""Write the name of the bundle whose dependencies ``mise run serve`` must install to a file.

Usage: python -m tools.mise_tasks.serve_bundle <file> [option of ``sie-server serve``]...
The server's own command line reads the options and the variables. ``--help`` prints the help and writes no file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import typer
from sie_sdk.bundle_utils import find_bundle_for_model_adapters
from sie_server import cli
from sie_server.app.app_state_config import ENV_POOL
from sie_server.core.loader import load_model_configs


def dependency_bundle(bundle: str | None, models: str | None, models_dir: str) -> str:
    bundle, models, baked_bundle = cli.select_bundle_or_models(bundle, models)
    names = [name.strip() for name in (models or "").split(",") if name.strip()]
    if bundle or baked_bundle or not names:
        return bundle or baked_bundle or "default"
    adapters = cli._model_adapter_inventory(load_model_configs(models_dir))
    pool_name = os.environ.get(ENV_POOL) or None
    covering = find_bundle_for_model_adapters(names, cli._DEFAULT_BUNDLES_DIR, adapters, pool_name=pool_name)
    if covering is None:
        typer.echo(f"Error: No bundle found covering models: {', '.join(names)}", err=True)
        raise typer.Exit(1)
    return covering


def main(output: Path, args: list[str]) -> None:
    server = typer.main.get_group(cli.app)

    def write_bundle(bundle: str | None, models: str | None, models_dir: str, **_: object) -> None:
        output.write_text(dependency_bundle(bundle, models, models_dir), encoding="utf-8")

    server.commands["serve"].callback = write_bundle
    server(["serve", *args], prog_name="sie-server")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
