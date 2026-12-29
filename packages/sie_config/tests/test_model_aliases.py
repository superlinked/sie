import asyncio
import hashlib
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
PARITY_LORA_ALIASES = {"acme/classifier": "default:/acme/policy?lora=policy-v8"}
PARITY_LORA_ALIASES_HASH = "fc50e0a6ef9a1140d01120f5267c9e04c260efbf51b17c5327f404da0e9997b7"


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


def test_resolve_expands_an_alias_as_the_gateway_does(root: Path) -> None:
    client = _client(root)
    assert client.put("/v1/configs/aliases/live", json={"target": "default:/acme/classifier-v2"}).status_code == 200

    response = client.post("/v1/configs/resolve", json={"model": "Live"})

    assert response.status_code == 200
    assert response.json() == client.post("/v1/configs/resolve", json={"model": "acme/classifier-v2"}).json()
    assert client.post("/v1/configs/resolve", json={"model": "other:/live"}).status_code == 409
    assert client.post("/v1/configs/resolve", json={"model": "acme/none"}).status_code == 404


def test_appending_a_profile_cannot_displace_an_independent_alias_route(root: Path) -> None:
    client = _client(root)
    for model in ("acme/base", "acme/base:v1"):
        assert client.put(f"/v1/configs/models/{model}", content=_model_yaml(model)).status_code == 200
    assert client.put("/v1/configs/aliases/pinned", json={"target": "acme/base:v1"}).status_code == 200
    before = _epoch(client)

    addition = yaml.safe_dump({"sie_id": "acme/base", "profiles": {"other": {"adapter_path": ADAPTER}}})
    response = client.post("/v1/configs/models", content=addition)

    assert response.status_code == 409
    assert response.json()["detail"]["aliases"] == ["pinned"]
    assert _epoch(client) == before
    assert client.delete("/v1/configs/aliases/pinned").status_code == 200
    assert client.post("/v1/configs/models", content=addition).status_code == 201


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
    registry.replace_model_aliases(PARITY_LORA_ALIASES)
    assert registry.compute_model_aliases_hash() == PARITY_LORA_ALIASES_HASH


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


@pytest.mark.parametrize("suffix", ["v1", "default", "fast"])
def test_a_model_id_with_a_colon_is_not_a_profile_of_its_prefix(root: Path, suffix: str) -> None:
    client = _client(root)
    target = f"acme/base:{suffix}"
    config = yaml.safe_load(_model_yaml(target))
    config["profiles"]["fast"] = {"extends": "default"}
    base = yaml.safe_dump({**config, "sie_id": "acme/base"})
    assert client.put("/v1/configs/models/acme/base", content=base).status_code == 200
    assert client.put(f"/v1/configs/models/{target}", content=yaml.safe_dump(config)).status_code == 200
    assert client.put("/v1/configs/aliases/pinned", json={"target": target}).status_code == 200
    epoch = _epoch(client)

    refused = client.delete(f"/v1/configs/models/{target}")
    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_aliased"
    assert _epoch(client) == epoch
    models = client.get("/v1/configs/models").json()["models"]
    assert next(model["profiles"] for model in models if model["model_id"] == target) == ["default", "fast"]
    assert client.put("/v1/configs/models/acme/base", content=base).status_code == 200
    assert client.delete("/v1/configs/models/acme/base").status_code == 200
    assert client.delete(f"/v1/configs/models/{target}").status_code == 409


@pytest.mark.parametrize("suffix", ["fast", "v1"])
def test_a_parent_delta_cannot_displace_an_independent_alias_route(root: Path, suffix: str) -> None:
    client = _client(root)
    parent = yaml.safe_load(_model_yaml("acme/base"))
    parent["profiles"]["fast"] = {"extends": "default"}
    target = f"acme/base:{suffix}"
    assert client.put("/v1/configs/models/acme/base", content=yaml.safe_dump(parent)).status_code == 200
    assert client.put(f"/v1/configs/models/{target}", content=_model_yaml(target)).status_code == 200
    assert client.put("/v1/configs/aliases/pinned", json={"target": target}).status_code == 200
    epoch = _epoch(client)

    refused = client.put("/v1/configs/models/acme/base", content=_model_yaml("acme/base"))

    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_aliased"
    assert refused.json()["detail"]["aliases"] == ["pinned"]
    assert _epoch(client) == epoch
    assert client.delete("/v1/configs/aliases/pinned").status_code == 200
    assert client.put("/v1/configs/models/acme/base", content=_model_yaml("acme/base")).json()["replaced"] is True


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


def _lora_model(**config: object) -> str:
    """``acme/policy`` with the LoRAs v7 and v8 on its default profile and v9 alone on ``fast``."""
    profiles = {
        "default": {
            "adapter_path": ADAPTER,
            "adapter_options": {
                "loadtime": {
                    "lora_paths": {"v7": "acme/policy-v7", "v8": {"id": "acme/policy-v8", "revision": "a" * 40}}
                }
            },
        },
        "same": {"extends": "default", "max_batch_tokens": 4096},
        "fast": {"extends": "default", "adapter_options": {"loadtime": {"lora_paths": {"v9": "acme/policy-v9"}}}},
        "listed": {
            "adapter_path": ADAPTER,
            "adapter_options": {"loadtime": {"lora_paths": ["acme/listed", "/data/x"]}},
        },
        "shadowed": {
            "adapter_path": ADAPTER,
            "adapter_options": {
                "loadtime": {"lora_paths": {"v8": "acme/a", "acme/a": "acme/b", "acme/c": "acme/c"}},
            },
        },
        "none": {"adapter_path": ADAPTER, "adapter_options": {"runtime": {"lora_id": []}}},
    }
    return yaml.safe_dump({"sie_id": "acme/policy", "profiles": profiles, **config})


@pytest.fixture
def lora_client(root: Path) -> TestClient:
    client = _client(root)
    assert client.put("/v1/configs/models/acme/policy", content=_lora_model()).status_code == 200
    return client


def test_switch_and_roll_back_between_loras_of_one_model(lora_client: TestClient, root: Path) -> None:
    hashes = []
    for version, previous in (("v7", None), ("v8", "v7"), ("v7", "v8")):
        target = f"acme/policy?lora={version}"
        written = lora_client.put("/v1/configs/aliases/acme/classifier", json={"target": target})

        assert written.status_code == 200
        assert written.json()["target"] == target
        assert written.json()["previous_target"] == (previous and f"acme/policy?lora={previous}")
        # One string map everywhere, which gateways that predate the LoRA form also parse and hash.
        aliases = {"acme/classifier": target}
        assert lora_client.get("/v1/configs/aliases").json() == {"aliases": aliases}
        assert lora_client.get("/v1/configs/export").json()["model_aliases"] == aliases
        assert ConfigStore(str(root / "store")).read_aliases() == aliases
        expected = hashlib.sha256(json.dumps(aliases, separators=(",", ":")).encode()).hexdigest()
        assert _epoch(lora_client)["model_aliases_hash"] == expected
        hashes.append(expected)
    assert hashes[0] == hashes[2] != hashes[1]


@pytest.mark.parametrize(
    ("target", "status"),
    [
        ("acme/policy?lora=v8", 200),
        ("ACME/Policy?lora=v8", 200),
        ("default:/acme/policy?lora=v8", 200),
        ("acme/policy?lora=acme/policy-v8", 200),
        ("acme/policy:same?lora=v8", 200),
        ("acme/policy:fast?lora=v9", 200),
        ("acme/policy:listed?lora=acme/listed", 200),
        ("acme/policy:shadowed?lora=acme/b", 200),
        ("acme/policy:shadowed?lora=acme/c", 200),
        ("acme/policy:shadowed?lora=acme/a", 422),
        ("acme/policy:shadowed?lora=v8", 422),
        ("acme/policy?lora=v9", 422),
        ("acme/policy:fast?lora=v8", 422),
        ("acme/policy:none?lora=v8", 422),
        ("acme/policy:listed?lora=/data/x", 422),
        ("acme/policy?lora=", 422),
        ("acme/policy?lora=V8", 422),
        ("acme/policy?lora=v8?lora=v7", 422),
        ("acme/classifier-v1?lora=v8", 422),
    ],
)
def test_an_alias_selects_only_a_lora_its_target_declares(lora_client: TestClient, target: str, status: int) -> None:
    response = lora_client.put("/v1/configs/aliases/acme/classifier", json={"target": target})

    assert response.status_code == status, response.text
    if status == 422:
        assert response.json()["detail"]["error"] == "alias_lora_not_declared"
        assert lora_client.get("/v1/configs/aliases").json() == {"aliases": {}}


@pytest.mark.parametrize(
    "target", ["acme/missing?lora=v8", "acme/policy?LORA=v8", "acme/policy?rev=1", "first?lora=v8"]
)
def test_a_target_that_is_not_a_model_is_refused(lora_client: TestClient, target: str) -> None:
    assert lora_client.put("/v1/configs/aliases/first", json={"target": "acme/policy?lora=v8"}).status_code == 200

    response = lora_client.put("/v1/configs/aliases/second", json={"target": target})

    assert response.status_code == 422
    assert response.json()["detail"]["error"] == "alias_target_not_found"


def test_a_generation_model_is_selected_by_served_name_only(lora_client: TestClient) -> None:
    generation = _lora_model(tasks={"generate": {"context_length": 1024, "max_output_tokens": 16}})
    assert lora_client.put("/v1/configs/models/acme/policy", content=generation).status_code == 200

    by_id = lora_client.put("/v1/configs/aliases/a", json={"target": "acme/policy?lora=acme/policy-v8"})
    by_name = lora_client.put("/v1/configs/aliases/a", json={"target": "acme/policy?lora=v8"})

    assert (by_id.status_code, by_name.status_code) == (422, 200)
    assert by_id.json()["detail"]["lora_adapters"] == ["v7", "v8"]


def test_a_model_keeps_the_lora_an_alias_selects(lora_client: TestClient) -> None:
    def without(profile: str, lora: str) -> str:
        config = yaml.safe_load(_lora_model())
        del config["profiles"][profile]["adapter_options"]["loadtime"]["lora_paths"][lora]
        return yaml.safe_dump(config)

    path = "/v1/configs/models/acme/policy"
    for alias, target in {"a": "acme/policy?lora=v8", "b": "default:/acme/policy:fast?lora=v9"}.items():
        assert lora_client.put(f"/v1/configs/aliases/{alias}", json={"target": target}).status_code == 200

    unused = lora_client.put(path, content=without("default", "v7"))
    dropped = {lora: lora_client.put(path, content=without(p, lora)) for p, lora in (("default", "v8"), ("fast", "v9"))}
    deleted = lora_client.delete(path)

    assert unused.status_code == 200
    for lora, alias in (("v8", ["a"]), ("v9", ["b"])):
        assert dropped[lora].status_code == 409
        assert dropped[lora].json()["detail"]["error"] == "model_aliased"
        assert dropped[lora].json()["detail"]["aliases"] == alias
    assert deleted.status_code == 409
    assert deleted.json()["detail"]["aliases"] == ["a", "b"]


@pytest.mark.parametrize(
    ("tasks", "lora", "added"),
    [
        ({}, "acme/policy-v8", {"acme/policy-v8": "acme/other"}),
        ({"generate": {"context_length": 1024, "max_output_tokens": 16}}, "v8", {"v9": "v8"}),
    ],
)
def test_a_replacement_cannot_give_an_aliased_lora_name_a_second_meaning(
    lora_client: TestClient, tasks: dict[str, object], lora: str, added: dict[str, str]
) -> None:
    path = "/v1/configs/models/acme/policy"
    config = yaml.safe_load(_lora_model(tasks=tasks))
    assert lora_client.put(path, content=yaml.safe_dump(config)).status_code == 200
    target = f"acme/policy?lora={lora}"
    assert lora_client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200

    config["profiles"]["default"]["adapter_options"]["loadtime"]["lora_paths"].update(added)
    response = lora_client.put(path, content=yaml.safe_dump(config))

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["error"] == "model_aliased"
    assert response.json()["detail"]["aliases"] == ["public"]


@pytest.mark.parametrize("target", ["acme/policy:fast?lora=v9", "acme/policy:fast"])
def test_an_independent_model_cannot_take_over_an_aliased_profile_route(lora_client: TestClient, target: str) -> None:
    assert lora_client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200
    before = _epoch(lora_client)

    refused = lora_client.put("/v1/configs/models/acme/policy:fast", content=_model_yaml("acme/policy:fast"))

    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_aliased"
    assert refused.json()["detail"]["aliases"] == ["public"]
    assert _epoch(lora_client) == before
    unrelated = lora_client.put("/v1/configs/models/acme/policy:other", content=_model_yaml("acme/policy:other"))
    assert unrelated.status_code == 200


@pytest.mark.parametrize("target", ["acme/policy:fast?lora=v9", "acme/policy:fast"])
def test_adding_an_independent_model_cannot_take_over_an_aliased_profile_route(
    lora_client: TestClient, target: str
) -> None:
    assert lora_client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200
    before = _epoch(lora_client)

    refused = lora_client.post("/v1/configs/models", content=_model_yaml("acme/policy:fast"))

    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_aliased"
    assert refused.json()["detail"]["aliases"] == ["public"]
    assert _epoch(lora_client) == before
    unrelated = lora_client.post("/v1/configs/models", content=_model_yaml("acme/policy:other"))
    assert unrelated.status_code == 201


@pytest.mark.parametrize(
    ("target", "changed_profile", "original_profile"),
    [
        ("acme/policy?lora=v8", "default", "same"),
        ("acme/policy:same?lora=v8", "default", "same"),
        ("acme/policy?lora=v8", "grammar", "same"),
        ("acme/policy:same?lora=v8", "scoped", "same"),
        ("acme/policy:Same?lora=v8", "default", "Same"),
        ("acme/policy:Same?lora=v8", "scoped", "Same"),
    ],
)
def test_replacement_cannot_redirect_a_generation_alias(
    lora_client: TestClient, target: str, changed_profile: str, original_profile: str
) -> None:
    path = "/v1/configs/models/acme/policy"
    config = yaml.safe_load(
        _lora_model(tasks={"generate": {"context_length": 1024, "max_output_tokens": 16, "grammar_profile": "grammar"}})
    )
    profiles = config["profiles"]
    profiles["grammar"] = {"extends": "default"}
    profiles["same"]["grammar_profile"] = "scoped"
    profiles[original_profile] = profiles.pop("same")
    profiles["scoped"] = {"extends": "default"}
    assert lora_client.put(path, content=yaml.safe_dump(config)).status_code == 200
    assert lora_client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200

    paths = profiles["default"]["adapter_options"]["loadtime"]["lora_paths"]
    paths["v7"] = "acme/new-v7"
    assert lora_client.put(path, content=yaml.safe_dump(config)).status_code == 200
    before = _epoch(lora_client)
    profiles["same"] = profiles.pop(original_profile)
    profiles[changed_profile]["adapter_options"] = {"loadtime": {"lora_paths": {**paths, "v8": "acme/other"}}}
    response = lora_client.put(path, content=yaml.safe_dump(config))

    assert response.status_code == 409
    assert response.json()["detail"]["error"] == "model_aliased"
    assert response.json()["detail"]["aliases"] == ["public"]
    assert _epoch(lora_client) == before

    if original_profile != "same":
        profiles[changed_profile]["adapter_options"]["loadtime"]["lora_paths"]["v8"] = paths["v8"]
        assert lora_client.put(path, content=yaml.safe_dump(config)).status_code == 200


@pytest.mark.parametrize("append", [False, True])
def test_generation_alias_uses_registry_precedence_for_case_collisions(lora_client: TestClient, append: bool) -> None:
    path = "/v1/configs/models/acme/policy"
    config = yaml.safe_load(_lora_model(tasks={"generate": {"context_length": 1024, "max_output_tokens": 16}}))
    profiles = config["profiles"]
    profiles["Same"] = profiles.pop("same")
    if not append:
        profiles["same"] = {"extends": "default"}
    assert lora_client.put(path, content=yaml.safe_dump(config)).status_code == 200
    target = "acme/policy:same?lora=v8"
    assert lora_client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200
    before = _epoch(lora_client)

    changed = {"extends": "default", "adapter_options": {"loadtime": {"lora_paths": {"v8": "acme/other"}}}}
    if append:
        addition = {"sie_id": "acme/policy", "profiles": {"same": changed}}
        response = lora_client.post("/v1/configs/models", content=yaml.safe_dump(addition))
    else:
        profiles["same"] = changed
        profiles["Same"] = profiles.pop("Same")
        response = lora_client.put(path, content=yaml.safe_dump(config, sort_keys=False))

    assert response.status_code == 409
    assert response.json()["detail"]["aliases"] == ["public"]
    assert _epoch(lora_client) == before


@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("target", ["acme/policy?lora=v8", "acme/policy:same?lora=v8"])
def test_case_variant_model_id_preserves_aliased_lora_source(root: Path, append: bool, target: str) -> None:
    client = _client(root, store=False)
    models = "/v1/configs/models"
    config = yaml.safe_load(_lora_model(tasks={"generate": {"context_length": 1024, "max_output_tokens": 16}}))
    assert client.put(f"{models}/acme/policy", content=yaml.safe_dump(config)).status_code == 200
    assert client.put("/v1/configs/aliases/public", json={"target": target}).status_code == 200
    before = _epoch(client)

    config["sie_id"] = "Acme/Policy"
    paths = config["profiles"]["default"]["adapter_options"]["loadtime"]["lora_paths"]
    original = paths["v8"]
    paths["v8"] = "acme/other"
    write = client.post if append else client.put
    path = models if append else f"{models}/Acme/Policy"
    refused = write(path, content=yaml.safe_dump(config))

    assert refused.status_code == 409
    assert refused.json()["detail"]["error"] == "model_aliased"
    assert refused.json()["detail"]["aliases"] == ["public"]
    assert _epoch(client) == before
    paths["v8"] = original
    assert write(path, content=yaml.safe_dump(config)).status_code == (201 if append else 200)
