import asyncio
import json
import logging
import tempfile
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sie_config import config_api
from sie_config.app_factory import AppFactory
from sie_config.config_api import router as config_router
from sie_config.config_store import ConfigStore
from sie_config.model_registry import ModelRegistry

ADAPTER = "sie_server.adapters.bert_flash:BertFlashAdapter"

# Shared with the gateway's `model_aliases_hash` tests: both sides must hash
# the same alias map to the same digest.
EMPTY_ALIASES_HASH = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
PARITY_ALIASES = {"acme/classifier": "acme/classifier-v2", "sql": "bf16:/Qwen/Qwen3-4B"}
PARITY_ALIASES_HASH = "8f148dd94bc17272f5e65f1e3cf576bba154eec674877c518d8170c554973711"


def _model_yaml(sie_id: str) -> str:
    return yaml.safe_dump({"sie_id": sie_id, "profiles": {"default": {"adapter_path": ADAPTER}}})


@pytest.fixture
def root():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "bundles").mkdir()
        (root / "models").mkdir()
        (root / "bundles" / "default.yaml").write_text(
            yaml.safe_dump({"name": "default", "priority": 10, "adapters": ["sie_server.adapters.bert_flash"]})
        )
        yield root


def _client(root: Path, *, store: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(config_router)
    app.state.model_registry = ModelRegistry(root / "bundles", root / "models")
    app.state.nats_publisher = None
    app.state.config_store = ConfigStore(str(root / "store")) if store else None
    client = TestClient(app)
    for version in ("acme/classifier-v1", "acme/classifier-v2"):
        assert client.put(f"/v1/configs/models/{version}", content=_model_yaml(version)).status_code == 200
    return client


def _epoch(client: TestClient) -> dict:
    return client.get("/v1/configs/epoch").json()


def test_switch_and_roll_back_an_alias(root: Path) -> None:
    client = _client(root)
    before = _epoch(client)
    assert before["model_aliases_hash"] == EMPTY_ALIASES_HASH

    first = client.put("/v1/configs/aliases/Acme/Classifier", json={"target": "acme/classifier-v1"})
    switch = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})
    rollback = client.put("/v1/configs/aliases/acme/classifier", content="target: acme/classifier-v1\n")

    assert first.status_code == 200
    assert first.json()["alias"] == "acme/classifier"
    assert first.json()["previous_target"] is None
    assert switch.json()["previous_target"] == "acme/classifier-v1"
    assert switch.json()["target"] == "acme/classifier-v2"
    assert rollback.json()["previous_target"] == "acme/classifier-v2"
    assert [r.json()["epoch"] for r in (first, switch, rollback)] == [before["epoch"] + n for n in (1, 2, 3)]
    assert switch.json()["distribution"] == "epoch_export"

    assert client.get("/v1/configs/aliases").json() == {"aliases": {"acme/classifier": "acme/classifier-v1"}}
    assert client.get("/v1/configs/export").json()["model_aliases"] == {"acme/classifier": "acme/classifier-v1"}
    assert _epoch(client)["model_aliases_hash"] == rollback.json()["model_aliases_hash"] != EMPTY_ALIASES_HASH
    assert ConfigStore(str(root / "store")).read_aliases() == {"acme/classifier": "acme/classifier-v1"}


def test_rewriting_the_current_target_is_a_no_op(root: Path) -> None:
    client = _client(root)
    first = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})
    again = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})

    assert again.json()["changed"] is False
    assert again.json()["epoch"] == first.json()["epoch"] == _epoch(client)["epoch"]


def test_delete_alias(root: Path) -> None:
    client = _client(root)
    client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})

    deleted = client.delete("/v1/configs/aliases/acme/classifier")
    absent = client.delete("/v1/configs/aliases/acme/classifier")

    assert deleted.json()["changed"] is True
    assert deleted.json()["previous_target"] == "acme/classifier-v1"
    assert absent.json()["changed"] is False
    assert client.get("/v1/configs/aliases").json() == {"aliases": {}}
    assert _epoch(client)["model_aliases_hash"] == EMPTY_ALIASES_HASH


def test_targets_may_name_a_profile_or_bundle(root: Path) -> None:
    client = _client(root)
    pinned = client.put("/v1/configs/aliases/classifier", json={"target": "default:/acme/classifier-v2"})
    wrong_bundle = client.put("/v1/configs/aliases/classifier", json={"target": "other:/acme/classifier-v2"})

    assert pinned.status_code == 200
    assert wrong_bundle.status_code == 422
    assert wrong_bundle.json()["detail"]["error"] == "alias_target_bundle_conflict"


@pytest.mark.parametrize(
    ("alias", "body", "status", "error"),
    [
        ("acme/classifier", {"target": "acme/missing"}, 422, "alias_target_not_found"),
        ("acme/classifier-v1", {"target": "acme/classifier-v2"}, 409, "alias_conflicts_with_model"),
        ("acme/classifier:fast", {"target": "acme/classifier-v2"}, 400, "invalid_alias"),
        ("acme__classifier", {"target": "acme/classifier-v2"}, 400, "invalid_alias"),
        ("-classifier", {"target": "acme/classifier-v2"}, 400, "invalid_alias"),
        ("acme/classifier", {"target": ""}, 400, "invalid_alias_body"),
        ("acme/classifier", {"target": "acme/classifier-v2", "extra": 1}, 400, "invalid_alias_body"),
    ],
)
def test_invalid_alias_writes_are_refused(root: Path, alias: str, body: dict, status: int, error: str) -> None:
    client = _client(root)
    epoch = _epoch(client)

    response = client.put(f"/v1/configs/aliases/{alias}", json=body)

    assert response.status_code == status
    assert response.json()["detail"]["error"] == error
    assert _epoch(client) == epoch


def test_an_aliased_model_cannot_be_deleted(root: Path) -> None:
    client = _client(root)
    pinned = client.put("/v1/configs/aliases/acme/classifier", json={"target": "default:/acme/classifier-v2"})
    assert pinned.status_code == 200

    refused = client.delete("/v1/configs/models/acme/classifier-v2")
    client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})
    allowed = client.delete("/v1/configs/models/acme/classifier-v2")

    assert refused.status_code == 409
    assert refused.json()["detail"]["aliases"] == ["acme/classifier"]
    assert allowed.status_code == 200


def test_alias_writes_need_the_admin_token(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(root)
    monkeypatch.setenv("SIE_ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("SIE_CONFIG_READ_TOKEN", "read-secret")
    read = {"Authorization": "Bearer read-secret"}
    body = {"target": "acme/classifier-v2"}

    assert client.put("/v1/configs/aliases/acme/classifier", json=body).status_code == 401
    assert client.put("/v1/configs/aliases/acme/classifier", json=body, headers=read).status_code == 403
    assert client.delete("/v1/configs/aliases/acme/classifier", headers=read).status_code == 403
    assert client.get("/v1/configs/aliases").status_code == 401
    assert client.get("/v1/configs/aliases", headers=read).status_code == 200
    accepted = client.put(
        "/v1/configs/aliases/acme/classifier", json=body, headers={"Authorization": "Bearer admin-secret"}
    )
    assert accepted.status_code == 200


def test_aliases_without_a_store_move_the_fingerprint_not_the_epoch(root: Path) -> None:
    client = _client(root, store=False)

    switched = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})

    assert switched.json()["epoch"] == 0
    assert _epoch(client)["epoch"] == 0
    assert _epoch(client)["model_aliases_hash"] != EMPTY_ALIASES_HASH


def test_alias_hash_matches_the_gateway_vector(root: Path) -> None:
    registry = ModelRegistry(root / "bundles", root / "models")
    assert registry.compute_model_aliases_hash() == EMPTY_ALIASES_HASH
    registry.replace_model_aliases(PARITY_ALIASES)
    assert registry.compute_model_aliases_hash() == PARITY_ALIASES_HASH


def test_store_round_trips_aliases(root: Path) -> None:
    store = ConfigStore(str(root / "store"))
    assert store.read_aliases() == {}
    store.write_aliases(PARITY_ALIASES)
    assert store.read_aliases() == PARITY_ALIASES
    assert store.list_models() == []


def test_a_replacement_cannot_drop_a_profile_an_alias_targets(root: Path) -> None:
    client = _client(root)
    with_fast = yaml.safe_dump(
        {
            "sie_id": "acme/classifier-v2",
            "profiles": {"default": {"adapter_path": ADAPTER}, "fast": {"adapter_path": ADAPTER}},
        }
    )
    assert client.put("/v1/configs/models/acme/classifier-v2", content=with_fast).status_code == 200
    assert client.put("/v1/configs/aliases/classifier", json={"target": "acme/classifier-v2:fast"}).status_code == 200

    refused = client.put("/v1/configs/models/acme/classifier-v2", content=_model_yaml("acme/classifier-v2"))

    assert refused.status_code == 409
    assert refused.json()["detail"]["aliases"] == ["classifier"]
    assert client.delete("/v1/configs/models/acme/classifier-v2").status_code == 409


def test_alias_writes_start_from_the_stored_aliases(root: Path) -> None:
    client = _client(root)
    ConfigStore(str(root / "store")).write_aliases({"kept": "acme/classifier-v1"})

    client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})

    stored = ConfigStore(str(root / "store")).read_aliases()
    assert stored == {"kept": "acme/classifier-v1", "acme/classifier": "acme/classifier-v2"}
    assert client.get("/v1/configs/aliases").json()["aliases"] == stored


def test_an_unreadable_alias_store_refuses_alias_writes(root: Path) -> None:
    client = _client(root)
    (root / "store" / "aliases.yaml").write_text("- not a mapping\n")
    epoch = _epoch(client)

    refused = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})

    assert refused.status_code == 503
    assert refused.json()["detail"]["error"] == "aliases_unavailable"
    assert _epoch(client) == epoch


def test_a_model_cannot_take_an_alias_name(root: Path) -> None:
    client = _client(root)
    client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})

    posted = client.post("/v1/configs/models", content=_model_yaml("Acme/Classifier"))
    put = client.put("/v1/configs/models/acme/classifier", content=_model_yaml("acme/classifier"))

    assert posted.status_code == put.status_code == 409
    assert posted.json()["detail"]["error"] == put.json()["detail"]["error"] == "model_id_is_alias"


def test_stored_aliases_guard_model_writes_and_reach_the_export(root: Path) -> None:
    client = _client(root)
    ConfigStore(str(root / "store")).write_aliases({"acme/classifier": "acme/classifier-v1"})

    shadowing = client.put("/v1/configs/models/acme/classifier", content=_model_yaml("acme/classifier"))
    no_op = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v1"})

    assert shadowing.status_code == 409
    assert no_op.json()["changed"] is False
    assert client.get("/v1/configs/export").json()["model_aliases"] == {"acme/classifier": "acme/classifier-v1"}


def test_a_model_id_with_a_colon_is_not_a_profile_of_its_prefix(root: Path) -> None:
    client = _client(root)
    for sie_id in ("acme/base", "acme/base:v1"):
        assert client.put(f"/v1/configs/models/{sie_id}", content=_model_yaml(sie_id)).status_code == 200
    assert client.put("/v1/configs/aliases/pinned", json={"target": "acme/base:v1"}).status_code == 200

    assert client.put("/v1/configs/models/acme/base", content=_model_yaml("acme/base")).status_code == 200
    assert client.delete("/v1/configs/models/acme/base").status_code == 200
    assert client.delete("/v1/configs/models/acme/base:v1").status_code == 409


def test_a_replacement_cannot_drop_the_default_profile_of_a_bare_alias_target(root: Path) -> None:
    client = _client(root)
    client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})
    for profile in ("fast", "DEFAULT"):
        replacement = yaml.safe_dump({"sie_id": "acme/classifier-v2", "profiles": {profile: {"adapter_path": ADAPTER}}})

        refused = client.put("/v1/configs/models/acme/classifier-v2", content=replacement)

        assert refused.status_code == 409, profile
        assert refused.json()["detail"]["aliases"] == ["acme/classifier"]


@pytest.mark.parametrize("document", ["[]\n", "false\n", "0\n", "''\n"])
def test_a_stored_alias_document_that_is_not_a_mapping_is_unreadable(root: Path, document: str) -> None:
    store = ConfigStore(str(root / "store"))
    (root / "store" / "aliases.yaml").write_text(document)
    with pytest.raises(ValueError, match="not a mapping"):
        store.read_aliases()


def test_an_empty_stored_alias_document_is_an_empty_map(root: Path) -> None:
    store = ConfigStore(str(root / "store"))
    (root / "store" / "aliases.yaml").write_text("")
    assert store.read_aliases() == {}


def test_an_unreadable_stored_alias_map_fails_startup(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_dir = root / "store"
    store_dir.mkdir()
    (store_dir / "aliases.yaml").write_text("- not a mapping\n")
    monkeypatch.setenv("SIE_CONFIG_STORE_DIR", str(store_dir))
    monkeypatch.setenv("SIE_CONFIG_RESTORE", "true")
    app = FastAPI()
    app.state.model_registry = ModelRegistry(root / "bundles", root / "models")

    async def start() -> None:
        async with AppFactory._config_store(app):
            pass

    with pytest.raises(ValueError, match="not a mapping"):
        asyncio.run(start())


def test_an_alias_store_with_broken_yaml_refuses_alias_writes(root: Path) -> None:
    client = _client(root)
    (root / "store" / "aliases.yaml").write_text("a: [\n")

    refused = client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/classifier-v2"})

    assert refused.status_code == 503
    assert refused.json()["detail"]["error"] == "aliases_unavailable"


def test_the_alias_count_is_capped(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(root)
    monkeypatch.setattr(config_api, "_MAX_ALIASES", 1)
    assert client.put("/v1/configs/aliases/first", json={"target": "acme/classifier-v1"}).status_code == 200

    refused = client.put("/v1/configs/aliases/second", json={"target": "acme/classifier-v1"})
    moved = client.put("/v1/configs/aliases/first", json={"target": "acme/classifier-v2"})

    assert refused.status_code == 422
    assert refused.json()["detail"]["error"] == "too_many_aliases"
    assert moved.status_code == 200


def test_a_refused_alias_write_is_audited(root: Path, caplog: pytest.LogCaptureFixture) -> None:
    client = _client(root)
    with caplog.at_level(logging.INFO, logger="sie.audit"):
        client.put("/v1/configs/aliases/acme/classifier", json={"target": "acme/missing"})

    entries = [json.loads(record.getMessage()) for record in caplog.records if record.name == "sie.audit"]
    assert [(entry["event"], entry["status"]) for entry in entries] == [("config.put_alias", 422)]
