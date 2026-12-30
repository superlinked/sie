"""What sie-config sends for a built-in model that its store also holds.

Workers hash the config they receive and take no work for the bundle while that
hash differs from the control plane's. So every delta and export must carry the
model the hash covers: the stored values, and the built-in ones they lack.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import ValidationError
from sie_config.app_factory import AppFactory
from sie_config.config_api import _MAX_CONFIG_BODY_BYTES
from sie_config.config_store import ConfigStore, StoreUnavailableError, as_replacement, is_replacement
from sie_config.model_registry import ModelRegistry
from sie_config.nats_publisher import NatsPublisher
from sie_sdk.storage import LocalBackend
from sie_server.config.model import ModelConfig

_MODEL = "acme/encoder"
_ADAPTER_PATH = "sie_server.adapters.bert_flash:BertFlashAdapter"
_BUILT_IN: dict[str, Any] = {
    "sie_id": _MODEL,
    "hf_id": _MODEL,
    "max_sequence_length": 512,
    "tasks": {"encode": {"dense": {"dim": 384}}},
    "profiles": {"default": {"adapter_path": _ADAPTER_PATH, "max_batch_tokens": 4096}},
}
_ADDED = {"short": {"extends": "default", "max_batch_tokens": 1024}}
_APPEND = {"sie_id": _MODEL, "profiles": _ADDED}
_WHOLE = {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **_ADDED}}
_MODELS = "/v1/configs/models"

_needs_file_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes a file whatever its mode")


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


_DETAILED = {
    **_WHOLE,
    "hf_revision": "0123abc",
    "inputs": {"text": True, "image": False, "audio": False, "video": False},
    "description": "An encoder.",
}


@pytest.mark.parametrize("left_out", sorted(_DETAILED.keys() - {"sie_id", "tasks", "profiles"}))
def test_a_stored_append_keeps_the_built_in_parts_it_leaves_out(root: Path, left_out: str) -> None:
    # 0.13.0 stores the body as it is, so it can look like a whole model.
    _write(root / "models/acme__encoder.yaml", _DETAILED)
    body = {key: value for key, value in _DETAILED.items() if key != left_out}
    _write(
        root / "store/models/acme__encoder.yaml", {**body, "profiles": {"default": body["profiles"]["default"], **_OWN}}
    )
    with _started() as client:
        assert _exported(client, root) == {**_DETAILED, "profiles": {**_DETAILED["profiles"], **_OWN}}


_REMOTE = {
    "adapter_path": "sie_server.adapters.remote.openai:OpenAIUpstreamAdapter",
    "adapter_options": {"loadtime": {"upstream": "acme", "upstream_model": "acme-large"}},
    "max_batch_tokens": 4096,
}


@pytest.mark.parametrize(
    ("built_in", "replacement"),
    [
        ({"hf_id": _MODEL, "hf_revision": "0123abc"}, {"hf_id": "acme/tuned"}),
        ({"hf_id": _MODEL, "hf_revision": "0123abc"}, {"package_backed": True}),
        ({"package_backed": True}, {"hf_id": _MODEL}),
        ({"weights_path": "/models/encoder"}, {"hf_id": "acme/tuned"}),
        ({"hf_id": _MODEL}, {"hf_id": "acme/tuned", "profiles": _OWN}),
        ({"hf_id": _MODEL}, {"remote_backed": True, "profiles": {"default": _REMOTE}}),
    ],
    ids=["other repository", "to package", "from package", "from path", "no default profile", "to remote"],
)
def test_a_replacement_with_other_weights_stored_by_0_13_0_takes_nothing_from_the_built_in_model(
    root: Path, built_in: dict[str, Any], replacement: dict[str, Any]
) -> None:
    adapters = ["sie_server.adapters.bert_flash", "sie_server.adapters.remote.openai"]
    _write(root / "bundles/default.yaml", {"name": "default", "priority": 10, "adapters": adapters})
    rest = {key: value for key, value in _BUILT_IN.items() if key != "hf_id"}
    _write(root / "models/acme__encoder.yaml", {**rest, "profiles": _WHOLE["profiles"], **built_in})
    _write(root / "store/models/acme__encoder.yaml", {**rest, **replacement})
    with _started() as client:
        assert _exported(client, root) == {**rest, **replacement}


def test_a_replacement_without_a_default_profile_stored_by_0_13_0_keeps_what_it_changed(root: Path) -> None:
    replaced = {**_BUILT_IN, "max_sequence_length": 256, "profiles": _OWN}
    _write(root / "store/models/acme__encoder.yaml", replaced)
    with _started() as client:
        assert _exported(client, root) == {**replaced, "profiles": {**_BUILT_IN["profiles"], **_OWN}}


@pytest.mark.parametrize(
    "changed", [{"hf_id": "acme/encoder-2"}, {"hf_id": None, "package_backed": True}], ids=["repository", "package"]
)
def test_a_stored_append_follows_a_release_that_changes_the_weights(root: Path, changed: dict[str, Any]) -> None:
    stored = {**_APPEND, "hf_id": _MODEL, "hf_revision": "0123abc", "description": "An encoder."}
    _write(root / "store/models/acme__encoder.yaml", stored)
    built_in = {key: value for key, value in {**_BUILT_IN, **changed}.items() if value is not None}
    _write(root / "models/acme__encoder.yaml", built_in)
    with _started() as client:
        expected = {**built_in, "description": "An encoder.", "profiles": _WHOLE["profiles"]}
        assert _exported(client, root) == expected


@pytest.mark.parametrize("repeated", [{}, {"max_sequence_length": 1024}], ids=["left out", "sent"])
def test_a_later_append_does_not_bring_an_outdated_value_back(root: Path, repeated: dict[str, Any]) -> None:
    _write(root / "store/models/acme__encoder.yaml", {**_APPEND, "max_sequence_length": 512})
    released = {**_BUILT_IN, "max_sequence_length": 1024}
    _write(root / "models/acme__encoder.yaml", released)
    body = {key: value for key, value in _BUILT_IN.items() if key != "max_sequence_length"} | repeated
    body["profiles"] = {**_BUILT_IN["profiles"], **_OWN}
    expected = {**released, "profiles": {**_WHOLE["profiles"], **_OWN}}
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected


def test_a_later_append_drops_the_revision_of_weights_that_a_release_replaced(root: Path) -> None:
    _write(root / "store/models/acme__encoder.yaml", {**_APPEND, "hf_id": _MODEL, "hf_revision": "0123abc"})
    released = {**_BUILT_IN, "hf_id": "acme/encoder-2"}
    _write(root / "models/acme__encoder.yaml", released)
    expected = {**released, "profiles": {**_WHOLE["profiles"], **_OWN}}
    with _started() as client:
        body = yaml.safe_dump({"sie_id": _MODEL, "profiles": _OWN})
        assert client.post("/v1/configs/models", content=body).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected


@pytest.mark.parametrize("own", [{}, _OWN["own"]], ids=["inherited adapter", "own adapter"])
def test_only_the_stored_profiles_whose_parent_a_release_removes_are_left_out(root: Path, own: dict[str, Any]) -> None:
    # A worker rejects a profile without its parent, and then takes no work for the bundle.
    orphans = {
        "child": {"extends": "mine", "max_batch_tokens": 512},
        "mine": {**own, "extends": "long-context", "max_batch_tokens": 1024},
    }
    stored = {"sie_id": _MODEL, "description": "An encoder.", "profiles": {**orphans, **_ADDED}}
    _write(root / "store/models/acme__encoder.yaml", stored)
    expected = {**_WHOLE, "description": "An encoder."}
    with _started() as client:
        assert _exported(client, root) == expected
        body = {"sie_id": _MODEL, "profiles": _OWN}
        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 201
    with _started() as client:
        assert _exported(client, root) == {**expected, "profiles": {**_WHOLE["profiles"], **_OWN}}


@pytest.mark.parametrize("name", ["mine", "default"])
def test_a_model_with_only_a_profile_whose_parent_a_release_removes_is_the_built_in_one(root: Path, name: str) -> None:
    orphan = {name: {"extends": "long-context", "max_batch_tokens": 1024}}
    _write(root / "store/models/acme__encoder.yaml", {"sie_id": _MODEL, "profiles": orphan})
    with _started() as client:
        assert _exported(client, root) == _BUILT_IN


@pytest.mark.parametrize("grandchild", [{}, {"shorter": {"extends": "short"}}], ids=["child", "grandchild"])
def test_a_stored_profile_does_not_move_to_a_built_in_parent_with_the_name_of_its_stored_one(
    root: Path, caplog: pytest.LogCaptureFixture, grandchild: dict[str, Any]
) -> None:
    shipped = {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **_OWN}}
    _write(root / "models/acme__encoder.yaml", shipped)
    orphan = {"default": {"extends": "long-context", "max_batch_tokens": 2048}}
    kept = {"mine": {"extends": "own", "max_batch_tokens": 512}}
    stored = {"sie_id": _MODEL, "profiles": {**orphan, **_ADDED, **grandchild, **kept}}
    _write(root / "store/models/acme__encoder.yaml", stored)
    with _started() as client:
        assert _exported(client, root) == {**shipped, "profiles": {**shipped["profiles"], **kept}}
    left_out = [("default", _MODEL, "long-context"), ("short", _MODEL, "default")]
    left_out += [(name, _MODEL, profile["extends"]) for name, profile in grandchild.items()]
    assert [record.args for record in caplog.records if record.levelname == "ERROR"] == left_out


def test_a_profile_left_out_for_its_parent_can_be_added_again(root: Path) -> None:
    orphan = {"mine": {"extends": "long-context", "max_batch_tokens": 1024}}
    _write(root / "store/models/acme__encoder.yaml", {"sie_id": _MODEL, "profiles": {**orphan, **_ADDED}})
    mine = {"mine": {"extends": "default", "max_batch_tokens": 1024}}
    expected = {**_WHOLE, "profiles": {**_WHOLE["profiles"], **mine}}
    with _started() as client:
        body = {"sie_id": _MODEL, "profiles": mine}
        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected


def test_an_unchanged_replacement_keeps_a_field_that_only_the_registry_held(root: Path) -> None:
    described = {**_BUILT_IN, "max_sequence_length": 256, "description": "An encoder."}
    first = {key: value for key, value in described.items() if key != "description"}
    url = f"/v1/configs/models/{_MODEL}"
    with _started() as client:
        assert client.put(url, content=yaml.safe_dump(first)).status_code == 200
        assert client.post("/v1/configs/models", content=yaml.safe_dump(described)).status_code == 200
        assert client.put(url, content=yaml.safe_dump(described)).status_code == 200
    with _started() as client:
        assert _exported(client, root) == described


def test_an_append_survives_a_restart_beside_a_built_in_profile_without_a_bundle(root: Path) -> None:
    unroutable = {"cpu": {"adapter_path": "sie_server.adapters.not_bundled:Adapter", "max_batch_tokens": 4096}}
    _write(root / "models/acme__encoder.yaml", {**_BUILT_IN, "profiles": {**_BUILT_IN["profiles"], **unroutable}})
    expected = {**_WHOLE, "profiles": {**_WHOLE["profiles"], **unroutable}}
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected


@pytest.mark.parametrize("missing", ["tasks", "hf_id"])
def test_a_replacement_that_no_worker_can_take_is_completed_at_a_restart(root: Path, missing: str) -> None:
    # For example a stored append that someone read back, changed and sent with PUT.
    url = f"/v1/configs/models/{_MODEL}"
    body = yaml.safe_dump({key: value for key, value in _WHOLE.items() if key != missing})
    with _started() as client:
        assert client.put(url, content=body).status_code == 200
        assert not is_replacement(client.get(url).text)
    with _started() as client:
        assert _exported(client, root) == _WHOLE


def test_a_replaced_model_with_an_added_profile_survives_a_restart(root: Path) -> None:
    _write(root / "models/acme__encoder.yaml", _DETAILED)
    replaced = {**_BUILT_IN, "max_sequence_length": 256}
    expected = {**replaced, "profiles": {**replaced["profiles"], **_OWN}}
    with _started() as client:
        assert client.put(f"/v1/configs/models/{_MODEL}", content=yaml.safe_dump(replaced)).status_code == 200
        body = yaml.safe_dump({"sie_id": _MODEL, "profiles": _OWN})
        assert client.post("/v1/configs/models", content=body).status_code == 201
        assert _exported(client, root) == expected
    with _started() as client:
        assert _exported(client, root) == expected


def test_a_repeated_replacement_makes_a_removal_stored_by_0_13_0_permanent(root: Path) -> None:
    _write(root / "models/acme__encoder.yaml", _DETAILED)
    _write(root / "store/models/acme__encoder.yaml", _BUILT_IN)
    with _started() as client:
        assert _exported(client, root) == _DETAILED  # 0.13.0 did not mark the replacement
        assert client.put(f"/v1/configs/models/{_MODEL}", content=yaml.safe_dump(_BUILT_IN)).status_code == 200
    with _started() as client:
        assert _exported(client, root) == _BUILT_IN


def test_an_unchanged_replacement_marks_a_stored_document_and_nothing_else(root: Path) -> None:
    path = root / "store/models/acme__encoder.yaml"
    with _started() as client:
        body = yaml.safe_dump(_BUILT_IN)
        assert client.put(f"/v1/configs/models/{_MODEL}", content=body).status_code == 200
        assert not path.exists()  # a re-sync of the built-in catalog stores nothing
    _write(path, _BUILT_IN)
    with _started() as client:
        epoch = client.get("/v1/configs/epoch").json()
        assert client.put(f"/v1/configs/models/{_MODEL}", content=body).status_code == 200
        assert is_replacement(path.read_text())
        assert client.get("/v1/configs/epoch").json() == epoch
    _write(root / "models/acme__encoder.yaml", _DETAILED)
    with _started() as client:
        assert _exported(client, root) == _BUILT_IN


def test_a_returned_model_can_be_sent_back(root: Path) -> None:
    replaced = {**_BUILT_IN, "max_sequence_length": 256}
    url = f"/v1/configs/models/{_MODEL}"
    path = root / "store/models/acme__encoder.yaml"
    with _started() as client:
        assert client.put(url, content=yaml.safe_dump(replaced)).status_code == 200
        returned = client.get(url).text
        assert is_replacement(returned)
        stored = path.read_text()
        assert client.put(url, content=returned).status_code == 200
        assert path.read_text() == stored
        assert client.put(url, content=returned.replace("256", "128")).status_code == 200
        assert path.read_text() == stored.replace("256", "128")


def test_the_mark_in_a_request_does_not_make_an_append_a_replacement(root: Path) -> None:
    with _started() as client:
        body = as_replacement(yaml.safe_dump(_APPEND))
        assert client.post("/v1/configs/models", content=body).status_code == 201
        assert not is_replacement((root / "store/models/acme__encoder.yaml").read_text())
    with _started() as client:
        assert _exported(client, root) == _WHOLE


def test_a_replacement_as_large_as_a_body_may_be_survives_a_restart(root: Path) -> None:
    # The caps count the parsed config, and a restart has none.
    replaced = {**_BUILT_IN, "description": ""}
    room = _MAX_CONFIG_BODY_BYTES - len(yaml.safe_dump(replaced, width=float("inf")))
    replaced["description"] = "x" * room
    body = yaml.safe_dump(replaced, width=float("inf")).ljust(_MAX_CONFIG_BODY_BYTES, "\n")
    assert len(body) == _MAX_CONFIG_BODY_BYTES
    with _started() as client:
        assert client.put(f"/v1/configs/models/{_MODEL}", content=body).status_code == 200
    assert (root / "store/models/acme__encoder.yaml").stat().st_size > _MAX_CONFIG_BODY_BYTES
    with _started() as client:
        assert _exported(client, root) == replaced


def test_an_append_over_an_unreadable_replacement_keeps_the_built_in_model(root: Path) -> None:
    ConfigStore(str(root / "store")).write_model(_MODEL, as_replacement("{broken"))
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
    with _started() as client:
        assert _exported(client, root) == _WHOLE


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


def test_a_top_level_field_added_without_a_profile_is_stored_and_sent(root: Path) -> None:
    body = {**_BUILT_IN, "hf_revision": "0123abc"}
    with _started() as client:
        publisher = MagicMock(spec=NatsPublisher, connected=True, router_id="test")
        publisher.publish_config_notification = AsyncMock()
        client.app.state.nats_publisher = publisher
        before = client.get("/v1/configs/epoch").json()["epoch"]

        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 200

        assert client.get("/v1/configs/epoch").json()["epoch"] == before + 1
        sent = publisher.publish_config_notification.await_args.kwargs
        assert yaml.safe_load(sent["model_config_yaml"]) == body
        assert sent["affected_bundles"] == ["default"]
        assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).status_code == 200
        assert client.get("/v1/configs/epoch").json()["epoch"] == before + 1
    with _started() as client:
        assert _exported(client, root) == body


def test_a_model_with_an_added_profile_is_read_whole(root: Path) -> None:
    url = f"/v1/configs/models/{_MODEL}"
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
        returned = yaml.safe_load(client.get(url).text)
        assert returned == _WHOLE
        changed = {**returned, "max_sequence_length": 256}
        assert client.put(url, content=yaml.safe_dump(changed)).status_code == 200
        assert _exported(client, root) == changed


def test_the_id_of_a_profile_reads_its_model(root: Path) -> None:
    _write(root / "models/acme__encoder.yaml", _WHOLE)
    with _started() as client:
        assert f"{_MODEL}:short" in {model["model_id"] for model in client.get("/v1/configs/models").json()["models"]}
        assert yaml.safe_load(client.get(f"/v1/configs/models/{_MODEL}:short").text) == _WHOLE


@pytest.mark.parametrize("error", [FileNotFoundError("gone"), KeyError("NoSuchKey"), RuntimeError("read failed")])
def test_a_read_during_a_delete_returns_the_built_in_model(
    root: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def deleted(_backend: LocalBackend, path: str) -> str:
        Path(path).unlink()
        raise error

    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        monkeypatch.setattr(LocalBackend, "read_text", deleted)
        response = client.get(f"{_MODELS}/{_MODEL}")

    assert response.status_code == 200
    assert yaml.safe_load(response.text) == _BUILT_IN


def test_a_stored_model_that_cannot_be_read_is_not_taken_as_deleted(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        monkeypatch.setattr(LocalBackend, "read_text", _unavailable)
        response = client.get(f"{_MODELS}/{_MODEL}")
        assert response.status_code == 503
        assert response.json()["detail"]["error"] == "store_unavailable"

        monkeypatch.setattr(ConfigStore, "has_model", _unavailable)
        assert client.get(f"{_MODELS}/{_MODEL}").status_code == 503


@_needs_file_modes
@pytest.mark.parametrize("unreadable", ["models", "epoch"])
def test_a_store_that_cannot_be_read_stops_the_start(root: Path, unreadable: str) -> None:
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
    path = root / "store" / unreadable
    path.chmod(0)
    try:
        with pytest.raises(StoreUnavailableError), _started():
            pass
    finally:
        path.chmod(0o755)


@_needs_file_modes
def test_an_append_does_not_replace_a_stored_model_that_cannot_be_read(root: Path) -> None:
    with _started() as client:
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201
        path = root / "store/models/acme__encoder.yaml"
        path.chmod(0)
        try:
            added = {"sie_id": _MODEL, "profiles": _OWN}
            response = client.post("/v1/configs/models", content=yaml.safe_dump(added))
        finally:
            path.chmod(0o644)
        assert response.status_code == 503
        assert response.json()["detail"]["error"] == "store_unavailable"
        assert _stored(root) == _APPEND


def _unavailable(*_args: object) -> None:
    raise StoreUnavailableError("the store does not answer")


def _change(client: TestClient, route: str) -> Response:
    """One change to a service that stores ``_APPEND``."""
    if route == "append":
        return client.post(_MODELS, content=yaml.safe_dump({"sie_id": _MODEL, "profiles": _OWN}))
    if route == "replace":
        return client.put(f"{_MODELS}/{_MODEL}", content=yaml.safe_dump({**_WHOLE, "max_sequence_length": 256}))
    if route == "alias":
        return client.put("/v1/configs/aliases/live", content=yaml.safe_dump({"target": _MODEL}))
    return client.delete(f"{_MODELS}/{_MODEL}")


@pytest.mark.parametrize("step", ["read_epoch", "increment_epoch"])
@pytest.mark.parametrize("route", ["append", "replace", "delete", "alias"])
def test_an_epoch_that_cannot_be_raised_refuses_a_change_before_anything_is_written(
    root: Path, route: str, step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        with monkeypatch.context() as patch:
            patch.setattr(ConfigStore, step, _unavailable)
            assert _change(client, route).status_code == 503
        assert _stored(root) == _APPEND
        assert not (root / "store/aliases.yaml").exists()
        assert _exported(client, root) == _WHOLE

        assert _change(client, route).is_success
        assert client.get("/v1/configs/epoch").json()["epoch"] == 2


_STORES = {"append": "write_model", "replace": "write_model", "delete": "delete_model", "alias": "write_aliases"}


@pytest.mark.parametrize("route", _STORES)
def test_whoever_sees_the_new_epoch_early_exports_the_new_state(
    root: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The epoch rises before the change is stored, and gateways take the epoch of their export as known."""
    storing, may_store = threading.Event(), threading.Event()
    store = getattr(ConfigStore, _STORES[route])

    def _held(*args: Any) -> Any:
        storing.set()
        assert may_store.wait(10)
        return store(*args)

    def _export() -> tuple[int, Any, Any]:
        snapshot = client.get("/v1/configs/export").json()
        return snapshot["epoch"], snapshot["models"], snapshot["model_aliases"]

    with _started() as client, ThreadPoolExecutor() as pool:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        _, *before = _export()
        monkeypatch.setattr(ConfigStore, _STORES[route], _held)
        change = pool.submit(_change, client, route)
        assert storing.wait(10)
        assert client.get("/v1/configs/epoch").json()["epoch"] == 2
        export = pool.submit(_export)
        with pytest.raises(TimeoutError):
            export.result(timeout=0.2)
        may_store.set()
        assert change.result(10).is_success
        epoch, *seen = export.result(10)
        assert epoch == 2
        assert seen != before
        assert seen == list(_export()[1:])


@pytest.mark.parametrize("route", _STORES)
def test_a_change_that_cannot_be_stored_can_be_sent_again(
    root: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        publisher = MagicMock(spec=NatsPublisher, connected=True, router_id="test")
        publisher.publish_config_notification = AsyncMock()
        client.app.state.nats_publisher = publisher
        with monkeypatch.context() as patch:
            patch.setattr(ConfigStore, _STORES[route], _unavailable)
            assert _change(client, route).status_code == 503
        assert _exported(client, root) == _WHOLE
        publisher.publish_config_notification.assert_not_awaited()

        assert _change(client, route).is_success
        assert client.get("/v1/configs/epoch").json()["epoch"] == 3
        sent = [call.kwargs["epoch"] for call in publisher.publish_config_notification.await_args_list]
        assert sent == ([3] if route in ("append", "replace") else [])


def test_a_delete_that_finds_nothing_keeps_the_epoch(root: Path) -> None:
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        assert client.delete(f"{_MODELS}/{_MODEL}").json()["epoch"] == 2
        again = client.delete(f"{_MODELS}/{_MODEL}").json()
        assert (again["unchanged"], again["epoch"]) == (True, 2)


@pytest.mark.parametrize("route", ["append", "replace", "delete"])
def test_a_store_that_cannot_be_listed_does_not_stop_a_stored_change(
    root: Path, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list only feeds a metric."""
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        publisher = MagicMock(spec=NatsPublisher, connected=True, router_id="test")
        publisher.publish_config_notification = AsyncMock()
        client.app.state.nats_publisher = publisher
        with monkeypatch.context() as patch:
            patch.setattr(ConfigStore, "list_models", _unavailable)
            assert _change(client, route).is_success
        assert client.get("/v1/configs/epoch").json()["epoch"] == 2
        assert publisher.publish_config_notification.await_count == (0 if route == "delete" else 1)


def test_the_returned_model_can_be_sent_back_as_an_append(root: Path) -> None:
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(_APPEND)).status_code == 201
        returned = client.get(f"{_MODELS}/{_MODEL}").text

        same = client.post(_MODELS, content=returned)
        assert same.status_code == 200, same.text
        assert _stored(root) == _APPEND

        more = client.post(_MODELS, content=yaml.safe_dump({**yaml.safe_load(returned), "hf_revision": "a" * 40}))
        assert more.is_success, more.text
        whole = {**_WHOLE, "hf_revision": "a" * 40}
        assert _exported(client, root) == whole
    with _started() as client:
        assert _exported(client, root) == whole


@pytest.mark.parametrize("model", [_MODEL, "acme/other"])
def test_an_added_profile_that_the_store_lost_is_not_taken_as_stored(root: Path, model: str) -> None:
    added = {**_WHOLE, "sie_id": model}
    path = root / "store/models" / f"{model.replace('/', '__')}.yaml"
    with _started() as client:
        assert client.post(_MODELS, content=yaml.safe_dump(added)).status_code == 201
        _write(path, {**added, "profiles": _BUILT_IN["profiles"]})

        repeated = client.post(_MODELS, content=yaml.safe_dump(added))
        assert repeated.status_code == 409, repeated.text
        assert repeated.json()["detail"]["conflicting_profiles"] == list(_ADDED)


@_needs_file_modes
def test_a_write_to_a_read_only_store_says_so(root: Path) -> None:
    with _started() as client:
        (root / "store/models").chmod(0o555)
        try:
            response = client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND))
        finally:
            (root / "store/models").chmod(0o755)
        assert response.status_code == 503
        assert response.json()["detail"]["error"] == "store_unavailable"
        assert _exported(client, root) == _BUILT_IN
        assert client.post("/v1/configs/models", content=yaml.safe_dump(_APPEND)).status_code == 201


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"tasks": None}, "'tasks' is missing"),
        ({"hf_id": None}, "'hf_id'"),
        ({"profiles": {"default": {"adapter_path": _ADAPTER_PATH}}}, "profile 'default' has no 'max_batch_tokens'"),
        (
            {"profiles": {**_WHOLE["profiles"], "tiny": {"extends": "short"}}},
            "profile 'tiny' extends 'short', which extends another profile",
        ),
    ],
)
def test_a_model_that_no_worker_can_load_is_answered_with_a_warning(
    root: Path, change: dict[str, Any], problem: str
) -> None:
    config = {key: value for key, value in {**_WHOLE, "sie_id": "acme/new", **change}.items() if value is not None}
    with pytest.raises(ValidationError):
        ModelConfig(**config)
    with _started() as client:
        for response in (
            client.post("/v1/configs/models", content=yaml.safe_dump(config)),
            client.put("/v1/configs/models/acme/new2", content=yaml.safe_dump({**config, "sie_id": "acme/new2"})),
        ):
            assert response.status_code in (200, 201)
            (warning,) = response.json()["warnings"]
            assert warning.startswith("model_incomplete: ")
            assert problem in warning
            assert warning.endswith(". From 0.17.0, sie-config refuses a new or changed model like this.")


def test_a_model_that_a_worker_can_load_is_answered_without_a_warning(root: Path) -> None:
    with _started() as client:
        for body in (_APPEND, {**_WHOLE, "sie_id": "acme/new"}):
            assert client.post("/v1/configs/models", content=yaml.safe_dump(body)).json()["warnings"] == []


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
