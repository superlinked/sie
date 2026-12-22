"""Without ``sie_sdk.canonical_json`` both hash writers fall back to meteorjson.

sie-sdk 0.12.0 does not ship the module and still satisfies the ``sie-sdk>=0.12``
floor of sie-server and sie-config. The fallback must hash the same bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from sie_config import model_registry
from sie_sdk.canonical_json import dumps
from sie_server.api import ws as worker_ws

# Values whose spelling differs between JSON writers: exponents, the decimal
# boundary, non-ASCII, control characters and 64-bit integers.
_AWKWARD_CONFIG = {
    "adapter_path": "sie_server.adapters.bert_flash:BertAdapter",
    "max_batch_tokens": 8192,
    "compute_precision": "float16",
    "adapter_options": {
        "loadtime": {"label": "na\u00efve \u65e5\u672c \U0001f389 \u2028", "control": "tab\t\u0001"},
        "runtime": {"floats": [1e-7, 1e-6, 2.5e-5, 0.1, 1e16, 1.5e17], "ints": [2**63 - 1, 2**64 - 1]},
    },
}


def _hide_canonical_json(monkeypatch: pytest.MonkeyPatch) -> None:
    # A ``None`` entry makes ``import sie_sdk.canonical_json`` raise ImportError.
    monkeypatch.setitem(sys.modules, "sie_sdk.canonical_json", None)


@pytest.mark.parametrize("module", [worker_ws, model_registry], ids=["worker", "config_service"])
def test_writer_falls_back_to_meteorjson_when_the_module_is_missing(
    monkeypatch: pytest.MonkeyPatch, module: object
) -> None:
    assert module._canonical_json_dumps is dumps  # type: ignore[attr-defined]
    _hide_canonical_json(monkeypatch)
    fallback = module._canonical_json_dumps_or_fallback()  # type: ignore[attr-defined]
    assert fallback is not dumps
    items = [{"sie_id": "org/model", "revision": None, "profiles": [{"name": "default", "config": _AWKWARD_CONFIG}]}]
    assert fallback(items) == dumps(items)


def test_worker_hash_is_unchanged_by_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = {"org/model": ("r1", {"default": _AWKWARD_CONFIG, "other": {**_AWKWARD_CONFIG, "max_batch_tokens": 1}})}
    expected = worker_ws._serialize_hash_entries(entries)
    _hide_canonical_json(monkeypatch)
    monkeypatch.setattr(worker_ws, "_canonical_json_dumps", worker_ws._canonical_json_dumps_or_fallback())

    assert worker_ws._serialize_hash_entries(entries) == expected


def test_config_service_hash_is_unchanged_by_the_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundles_dir = tmp_path / "bundles"
    bundles_dir.mkdir()
    (tmp_path / "models").mkdir()
    (bundles_dir / "default.yaml").write_text(
        yaml.dump({"name": "default", "priority": 10, "adapters": ["sie_server.adapters.bert_flash"]})
    )
    registry = model_registry.ModelRegistry(bundles_dir, tmp_path / "models")
    registry.add_model_config({"sie_id": "org/model", "profiles": {"default": _AWKWARD_CONFIG}})
    expected = registry.compute_bundle_config_hash("default")
    assert expected

    _hide_canonical_json(monkeypatch)
    monkeypatch.setattr(model_registry, "_canonical_json_dumps", model_registry._canonical_json_dumps_or_fallback())
    registry._bundle_hash_cache.clear()

    assert registry.compute_bundle_config_hash("default") == expected
