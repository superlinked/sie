"""What sie-config sends for a built-in model that its store also holds.

Workers hash the config they receive and take no work for the bundle while that
hash differs from the control plane's. So every delta and export must carry the
model the hash covers: the stored values, and the built-in ones they lack.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from sie_config.app_factory import AppFactory
from sie_config.model_registry import ModelRegistry
from sie_config.nats_publisher import NatsPublisher
from sie_server.config.model import ModelConfig

_MODEL = "acme/encoder"
_BUILT_IN: dict[str, Any] = {
    "sie_id": _MODEL,
    "hf_id": _MODEL,
    "max_sequence_length": 512,
    "tasks": {"encode": {"dense": {"dim": 384}}},
    "profiles": {
        "default": {"adapter_path": "sie_server.adapters.bert_flash:BertFlashAdapter", "max_batch_tokens": 4096}
    },
}
_ADDED = {"short": {"extends": "default", "max_batch_tokens": 1024}}
_APPEND = {"sie_id": _MODEL, "profiles": _ADDED}
_WHOLE = {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **_ADDED}}


def _write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False))


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _write(
        tmp_path / "bundles/default.yaml",
        {"name": "default", "priority": 10, "adapters": ["sie_server.adapters.bert_flash"]},
    )
    _write(tmp_path / "models/acme__encoder.yaml", _BUILT_IN)
    monkeypatch.setenv("SIE_BUNDLES_DIR", str(tmp_path / "bundles"))
    monkeypatch.setenv("SIE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SIE_CONFIG_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("SIE_CONFIG_RESTORE", "true")
    for name in ("SIE_ADMIN_TOKEN", "SIE_CONFIG_READ_TOKEN", "SIE_AUTH_TOKEN", "SIE_NATS_URL"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@contextmanager
def _started() -> Iterator[TestClient]:
    """The service from its real startup, so entering it again is a restart."""
    with TestClient(AppFactory.create_app()) as client:
        yield client


def _stored(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "store/models/acme__encoder.yaml").read_text())


def _exported(client: TestClient, root: Path) -> dict[str, Any]:
    """The exported model, once a receiver's hash of the export equals the exported hash."""
    snapshot = client.get("/v1/configs/export").json()
    for entry in snapshot["models"]:
        assert yaml.safe_load(entry["raw_yaml"]) == entry["model_config"]
        ModelConfig(**entry["model_config"])  # a worker rejects a partial config
        _write(root / "received/acme__encoder.yaml", entry["model_config"])
    receiver = ModelRegistry(root / "bundles", root / "received")
    assert receiver.compute_bundle_config_hash("default") == snapshot["bundle_config_hashes"]["default"]
    (model,) = snapshot["models"]
    return model["model_config"]


def test_an_added_profile_is_sent_with_the_whole_built_in_model(root: Path) -> None:
    with _started() as client:
        publisher = MagicMock(spec=NatsPublisher, connected=True, router_id="test")
        publisher.publish_config_notification = AsyncMock()
        client.app.state.nats_publisher = publisher

        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201

        sent = publisher.publish_config_notification.await_args.kwargs["model_config_yaml"]
        assert yaml.safe_load(sent) == _WHOLE
        assert _exported(client, root) == _WHOLE
        assert _stored(root) == _APPEND


def test_a_restart_completes_a_stored_profile_from_the_built_in_model(root: Path) -> None:
    # The body 0.13.0 leaves in the store, so an upgrade repairs an affected cluster.
    _write(root / "store/models/acme__encoder.yaml", _APPEND)
    with _started() as client:
        assert _exported(client, root) == _WHOLE
        assert _stored(root) == _APPEND


def test_a_stored_profile_follows_a_later_change_of_the_built_in_model(root: Path) -> None:
    _write(root / "store/models/acme__encoder.yaml", {**_APPEND, "max_sequence_length": 512})
    _write(root / "models/acme__encoder.yaml", {**_BUILT_IN, "max_sequence_length": 1024})
    with _started() as client:
        assert _exported(client, root) == {**_WHOLE, "max_sequence_length": 1024}


@pytest.mark.parametrize(
    "changed",
    [
        {"max_sequence_length": 256},
        {"profiles": {"default": {**_BUILT_IN["profiles"]["default"], "max_batch_tokens": 2048}}},
    ],
    ids=["top-level field", "profile"],
)
def test_a_replaced_built_in_model_survives_a_restart(root: Path, changed: dict[str, Any]) -> None:
    _write(root / "models/acme__encoder.yaml", _WHOLE)
    replacement = {**_BUILT_IN, **changed}
    with _started() as client:
        response = client.put(f"/v1/configs/models/{_MODEL}", content=yaml.safe_dump(replacement))
        assert response.status_code == 200
        assert _exported(client, root) == replacement
    with _started() as client:
        assert _exported(client, root) == replacement


def test_a_whole_model_sent_to_add_a_profile_keeps_the_built_in_profiles_it_leaves_out(root: Path) -> None:
    _write(root / "models/acme__encoder.yaml", _WHOLE)
    added = {"long": {"extends": "default", "max_batch_tokens": 8192}}
    body = yaml.safe_dump({**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **added}})
    expected = {**_WHOLE, "profiles": {**_WHOLE["profiles"], **added}}
    with _started() as client:
        assert client.post("/v1/configs/models", content=body).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected
        assert client.post("/v1/configs/models", content=body).status_code == 200


_OWN = {"own": {"adapter_path": "sie_server.adapters.bert_flash:BertFlashAdapter", "max_batch_tokens": 1024}}


@pytest.mark.parametrize("added", [_ADDED, _OWN], ids=["extends default", "own adapter"])
def test_an_append_that_repeats_the_top_level_fields_keeps_the_built_in_profiles(
    root: Path, added: dict[str, Any]
) -> None:
    _write(root / "store/models/acme__encoder.yaml", {**_BUILT_IN, "profiles": added})
    with _started() as client:
        assert _exported(client, root) == {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **added}}


def test_two_appends_keep_every_profile_after_a_restart(root: Path) -> None:
    whole = {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **_ADDED, **_OWN}}
    with _started() as client:
        for body in (_APPEND, {**_BUILT_IN, "profiles": _OWN}):
            assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 201
        assert _exported(client, root) == whole
    with _started() as client:
        assert _exported(client, root) == whole


def test_an_append_without_a_restore_keeps_the_fields_of_a_stored_whole_model(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(root / "store/models/acme__encoder.yaml", {**_BUILT_IN, "max_sequence_length": 256})
    monkeypatch.setenv("SIE_CONFIG_RESTORE", "false")
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
        assert _stored(root) == {**_WHOLE, "max_sequence_length": 256}


def test_a_top_level_field_added_without_a_profile_is_exported(root: Path) -> None:
    body = {**_BUILT_IN, "hf_revision": "0123abc"}
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 200
        assert _exported(client, root) == body


def test_a_stored_profile_wins_over_a_built_in_one_that_a_release_adds(root: Path) -> None:
    _write(root / "store/models/acme__encoder.yaml", _APPEND)
    shipped = {**_BUILT_IN["profiles"], "short": {"extends": "default", "max_batch_tokens": 512}}
    _write(root / "models/acme__encoder.yaml", {**_BUILT_IN, "profiles": shipped})
    with _started() as client:
        assert _exported(client, root) == _WHOLE


def test_a_stored_model_that_cannot_be_restored_leaves_the_built_in_one_in_place(root: Path) -> None:
    broken = {"sie_id": _MODEL, "profiles": {"short": {"adapter_path": "no.such.bundle:Adapter"}}}
    _write(root / "store/models/acme__encoder.yaml", broken)
    with _started() as client:
        assert _exported(client, root) == _BUILT_IN
