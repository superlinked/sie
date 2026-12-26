"""Model ids and bodies that a write must refuse, with an answer that says why."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sie_config.config_api import router
from sie_config.config_store import ConfigStore
from sie_config.model_registry import ModelRegistry

_ADAPTER = "sie_server.adapters.bert_flash"


def _body(model_id: str) -> str:
    return yaml.safe_dump({"sie_id": model_id, "profiles": {"default": {"adapter_path": f"{_ADAPTER}:Bert"}}})


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    for name in ("bundles", "models"):
        (tmp_path / name).mkdir()
    bundle = {"name": "default", "priority": 10, "adapters": [_ADAPTER]}
    (tmp_path / "bundles/default.yaml").write_text(yaml.safe_dump(bundle))
    app = FastAPI()
    app.include_router(router)
    app.state.model_registry = ModelRegistry(tmp_path / "bundles", tmp_path / "models")
    app.state.nats_publisher = None
    app.state.config_store = ConfigStore(str(tmp_path / "store"))
    return TestClient(app)


@pytest.mark.parametrize("model_id", ["acme/my__model", "acme/" + "m" * 250])
def test_an_id_the_store_cannot_hold_is_refused(client: TestClient, model_id: str) -> None:
    url = f"/v1/configs/models/{model_id}"
    for response in (
        client.post("/v1/configs/models", content=_body(model_id)),
        client.put(url, content=_body(model_id)),
        client.delete(url),
    ):
        assert response.status_code == 400
        assert response.json()["detail"]["error"] == "invalid_model_id"


def test_the_longest_accepted_id_can_be_stored(client: TestClient) -> None:
    model_id = "acme/" + "m" * 230
    assert client.put(f"/v1/configs/models/{model_id}", content=_body(model_id)).status_code == 200
    longer = f"{model_id}m"
    assert client.put(f"/v1/configs/models/{longer}", content=_body(longer)).status_code == 400


@pytest.mark.parametrize("profile", ["short", "very__fast"])
def test_a_profile_route_may_be_longer_than_a_model_id(client: TestClient, profile: str) -> None:
    model_id = "acme/" + "m" * 230
    body = yaml.safe_load(_body(model_id))
    body["profiles"][profile] = body["profiles"]["default"]
    assert client.put(f"/v1/configs/models/{model_id}", content=yaml.safe_dump(body)).status_code == 200
    response = client.get(f"/v1/configs/models/{model_id}:{profile}")
    assert response.status_code == 200, response.text
    assert yaml.safe_load(response.text)["sie_id"] == model_id


def test_a_built_in_model_that_no_store_could_hold_is_still_returned(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "models/old.yaml").write_text(_body("acme/my__model"))
    client.app.state.model_registry = ModelRegistry(tmp_path / "bundles", tmp_path / "models")
    client.app.state.config_store = None
    response = client.get("/v1/configs/models/acme/my__model")
    assert response.status_code == 200, response.text


def test_a_key_given_twice_is_refused(client: TestClient) -> None:
    profile = f"profiles:\n  {{name}}:\n    adapter_path: {_ADAPTER}:Bert\n"
    body = "sie_id: acme/twice\n" + profile.format(name="default") + profile.format(name="other")
    for response in (
        client.post("/v1/configs/models", content=body),
        client.put("/v1/configs/models/acme/twice", content=body),
    ):
        assert response.status_code == 422
        (detail,) = response.json()["detail"]["details"]
        assert detail["message"] == "'profiles' is given twice (line 5, column 1)"


def test_a_merged_key_may_be_given_again(client: TestClient) -> None:
    body = (
        "sie_id: acme/merged\nprofiles:\n"
        f"  default: &base\n    adapter_path: {_ADAPTER}:Bert\n    max_batch_tokens: 1024\n"
        "  small:\n    <<: *base\n    max_batch_tokens: 512\n"
    )
    assert client.post("/v1/configs/models", content=body).status_code == 201
    returned = yaml.safe_load(client.get("/v1/configs/models/acme/merged").text)
    assert returned["profiles"]["small"]["max_batch_tokens"] == 512
