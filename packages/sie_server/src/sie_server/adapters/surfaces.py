"""The adapter surfaces manifest: every adapter class that answers a question surface, with its surfaces.

The manifest ships beside the bundles as ``adapter_surfaces.json``. ``sie-config`` and the gateway
read it there, since neither imports the adapters, and decide from it which models answer
``/v1/decisions`` and ``/v1/systemone``. It is generated from each class's ``AdapterSpec.surfaces``
and a test fails when it is stale. Regenerate it with ``mise run adapter-surfaces``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pkgutil
from pathlib import Path

import sie_server.adapters as adapters_pkg
from sie_server.adapters.base import ModelAdapter

MANIFEST_NAME = "adapter_surfaces.json"

# GPU kernel dependencies absent from CPU and macOS environments. Only a private helper module
# (any part of its dotted name starting with ``_``) may fail to import for lack of one. Adapter
# classes live in public modules, so none sits below a private package whose children a failed
# import drops, and a public module that imports a skipped helper fails itself, so a skip can
# never hide an adapter. Any other import failure fails discovery. Skipped modules are not
# recorded in the manifest, which would then differ between machines.
_KERNEL_DEPENDENCIES = frozenset({"triton"})

_COMMENT = (
    "Generated from each adapter class's AdapterSpec.surfaces by `mise run adapter-surfaces`. Do not edit. "
    "sie-config and the gateway read it to decide which models answer /v1/decisions and /v1/systemone. "
    "A class absent from `adapters` answers no question surface."
)


def _is_private(module: str) -> bool:
    return any(part.startswith("_") for part in module.split("."))


def adapter_classes() -> list[type[ModelAdapter]]:
    """Every concrete adapter class defined in a ``sie_server.adapters`` module."""
    classes: list[type[ModelAdapter]] = []
    for info in pkgutil.walk_packages(adapters_pkg.__path__, prefix=f"{adapters_pkg.__name__}."):
        try:
            module = importlib.import_module(info.name)
        except ModuleNotFoundError as error:
            if _is_private(info.name) and (error.name or "").split(".")[0] in _KERNEL_DEPENDENCIES:
                continue
            raise
        classes.extend(
            obj
            for _, obj in inspect.getmembers(module, inspect.isclass)
            if obj.__module__ == info.name and issubclass(obj, ModelAdapter) and not inspect.isabstract(obj)
        )
    return classes


def render() -> str:
    """The manifest as it is committed: class path to surfaces, sorted by class path."""
    adapters = {
        f"{cls.__module__}:{cls.__name__}": list(surfaces)
        for cls in adapter_classes()
        # An adapter without a spec declares no surface.
        if (surfaces := getattr(getattr(cls, "spec", None), "surfaces", ()))
    }
    private = sorted(path for path in adapters if _is_private(path.split(":")[0]))
    if private:
        # Such a module may be skipped where its kernels are missing, so its classes would drop out.
        raise RuntimeError(f"Adapter classes that declare surfaces must live in public modules: {private}")
    return json.dumps({"_comment": _COMMENT, "adapters": dict(sorted(adapters.items()))}, indent=2) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the adapter surfaces manifest.")
    parser.add_argument("--output", type=Path, required=True, help="Path of the manifest to write")
    args = parser.parse_args(argv)
    args.output.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
