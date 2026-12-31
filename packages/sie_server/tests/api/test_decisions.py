"""OpenAI Decisions wire contract and the direct worker dispatch boundary."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import jsonschema
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from sie_server.api import decisions, systemone
from sie_server.config.engine import EngineConfig
from sie_server.config.model import AdapterOptions, ExtractTask, ModelConfig, ProfileConfig, Tasks
from sie_server.core.inference_output import ExtractItemError, ExtractOutput
from sie_server.core.registry import ModelRegistry
from sie_server.core.timing import RequestTiming
from sie_server.core.worker import WorkerResult
from sie_server.core.worker.types import LoraLoadFailedError
from sie_server.types.responses import ErrorCode

FIXTURE = json.loads((Path(__file__).resolve().parents[3] / "wire-fixtures" / "decisions.json").read_text())


def assert_contract(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key, value in expected.items():
            assert_contract(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_contract(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected)
    else:
        assert type(actual) is type(expected)
        assert actual == expected


@pytest.mark.parametrize("case", FIXTURE["requests"], ids=lambda case: case["name"])
def test_shared_contract(case):
    request, questions = decisions.normalize_request(case["request"])
    assert request.model_dump() == case["systemone"]
    response = decisions.response_from_systemone(
        {"model": request.model, "answers": case["native_answers"], "usage": {"input_tokens": 42}}, questions
    )
    assert_contract(response, case["response"])


@pytest.mark.parametrize("versions", [("v7", "v8"), ("v7", None), (7, 7)])
def test_answers_without_one_version_are_not_delivered(versions):
    case = next(case for case in FIXTURE["requests"] if case["name"] == "versioned_answers")
    _, questions = decisions.normalize_request(case["request"])
    answers = {f"question_{i}": {"type": "noul", "noul": 0.5, "version": v} for i, v in enumerate(versions)}
    body = {"model": "m", "answers": answers, "usage": {"input_tokens": 42}}
    with pytest.raises((TypeError, ValueError)):
        decisions.response_from_systemone(body, questions)


@pytest.mark.parametrize("case", FIXTURE["invalid_requests"], ids=lambda case: case["name"])
def test_shared_invalid_contract(case):
    with pytest.raises(HTTPException) as caught:
        decisions.normalize_request(case["request"])
    assert caught.value.status_code == 400
    assert isinstance(caught.value.detail, dict)
    assert caught.value.detail["param"] == case["param"]


@pytest.fixture
def dispatch(monkeypatch):
    case = FIXTURE["requests"][0]
    config = ModelConfig(
        sie_id=case["request"]["model"],
        hf_id=case["request"]["model"],
        tasks=Tasks(extract=ExtractTask()),
        profiles={
            "default": ProfileConfig(
                adapter_path="sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter", max_batch_tokens=8192
            )
        },
    )
    registry = MagicMock(spec=ModelRegistry)
    registry.has_model.return_value = True
    registry.get_config.return_value = config
    route = SimpleNamespace(key="route", headers=lambda: {"X-SIE-Served-By": "local"})
    route_mock = AsyncMock(return_value=route)
    monkeypatch.setattr(systemone, "route_request", route_mock)
    timing = RequestTiming()
    output = ExtractOutput(entities=[[]], data=[copy.deepcopy(case["native_answers"])], input_token_counts=[42])
    worker = AsyncMock(return_value=WorkerResult(output=output, timing=timing))
    monkeypatch.setattr(systemone, "_extract_via_worker", worker)
    app = FastAPI()
    app.include_router(decisions.router)
    app.include_router(systemone.router)
    app.state.registry = registry
    return SimpleNamespace(client=TestClient(app), worker=worker, route=route_mock, registry=registry, output=output)


def test_route_uses_native_worker_and_preserves_headers(dispatch):
    case = FIXTURE["requests"][0]
    response = dispatch.client.post("/v1/decisions", json=case["request"])
    assert response.status_code == 200
    assert_contract(response.json(), case["response"])
    assert response.headers["x-sie-served-by"] == "local"
    assert int(response.headers["content-length"]) == len(response.content)
    args = dispatch.worker.call_args
    assert args.args[2][0].text == case["request"]["input"]
    assert args.kwargs["output_schema"] == case["systemone"]["questions"]
    assert args.kwargs["options"]["overflow_policy"] == "error"


def test_openapi_publishes_optional_nullable_lora_extensions(dispatch):
    schema = dispatch.client.app.openapi()["paths"]["/v1/decisions"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]
    for field in ("lora_adapter", "lora", "lora_id"):
        assert field not in schema["required"]
        assert {option["type"] for option in schema["properties"][field]["anyOf"]} == {"string", "null"}
        assert schema["properties"][field]["description"]


@pytest.mark.parametrize("case", FIXTURE["invalid_requests"], ids=lambda case: case["name"])
def test_invalid_request_does_not_dispatch(dispatch, case):
    response = dispatch.client.post("/v1/decisions", json=case["request"])
    assert response.status_code == 400
    assert response.json()["error"]["param"] == case["param"]
    dispatch.worker.assert_not_awaited()
    dispatch.route.assert_not_awaited()


FIXED_QUESTION_ADAPTER_PATH = "sie_server.adapters.sglang.label_token:SGLangLabelTokenAdapter"


@pytest.mark.parametrize("case", FIXTURE["fixed_requests"], ids=lambda case: case["name"])
def test_shared_fixed_question_contract(case):
    request = decisions.normalize_fixed_request(case["request"], tuple(case["labels"]))
    assert request.items == case["extract"]["items"]
    assert request.output_schema == case["extract"]["output_schema"]
    if "refused" in case:
        with pytest.raises(decisions.ItemRefusedError) as refused:
            decisions.response_from_extract(case["native_results"], request, case["input_tokens"])
        refusal = {"code": refused.value.code, "message": refused.value.message, "param": refused.value.param}
        assert refusal == {"param": "input"} | case["refused"]
        return
    if "failed" in case:
        with pytest.raises(decisions.ItemFailedError) as failed:
            decisions.response_from_extract(case["native_results"], request, case["input_tokens"])
        status = decisions.failure_status(failed.value.code)
        expected = {key: case["failed"][key] for key in ("status", "code", "message")}
        assert {"status": status, "code": failed.value.code, "message": failed.value.message} == expected
        return
    response = decisions.response_from_extract(case["native_results"], request, case["input_tokens"])
    assert_contract(response, case["response"])
    assert list(response) == list(case["response"])


@pytest.mark.parametrize("case", FIXTURE["fixed_invalid_requests"], ids=lambda case: case["name"])
def test_shared_fixed_question_invalid_contract(case):
    with pytest.raises(HTTPException) as caught:
        decisions.normalize_fixed_request(case["request"], tuple(case["labels"]))
    assert caught.value.status_code == 400
    detail = caught.value.detail
    expected = {key: case[key] for key in ("param", "code", "message")}
    assert {key: detail[key] for key in ("param", "code", "message")} == expected


def fixed_model(dispatch, labels=("spam", "harassment", "violence")):
    profile = dispatch.registry.get_config.return_value.profiles["default"]
    profile.adapter_path = FIXED_QUESTION_ADAPTER_PATH
    profile.adapter_options = AdapterOptions(loadtime={"labels": {name: f" {name.upper()}" for name in labels}})


@pytest.mark.parametrize("selection", ["broken", "undeclared"])
def test_a_lora_that_cannot_serve_refuses_every_input_without_naming_one(dispatch, selection):
    fixed_model(dispatch)
    fields = {"lora": "org/undeclared"} if selection == "undeclared" else {}
    dispatch.worker.side_effect = LoraLoadFailedError("tone", model="acme/decide", reason="bad field")
    response = dispatch.client.post(
        "/v1/decisions", json={"model": "acme/decide", "inputs": [{"input": "a"}, {"input": "b"}], **fields}
    )
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    expected_code = "INVALID_REQUEST" if selection == "undeclared" else "INVALID_INPUT"
    assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", None, expected_code)
    assert ("failed to load" if selection == "broken" else "declares") in error["message"]


@pytest.mark.parametrize("case", FIXTURE["fixed_requests"], ids=lambda case: case["name"])
def test_fixed_question_route_runs_one_extract_of_every_input(dispatch, case):
    if any("error" in result and "code" not in result["error"] for result in case["native_results"]):
        pytest.skip("the in-process worker always reports an error code; the contract test covers this case")
    fixed_model(dispatch, case["labels"])
    dispatch.output.data = [result["data"] for result in case["native_results"]]
    dispatch.output.entities = [[] for _ in case["native_results"]]
    dispatch.output.errors = [
        None if "error" not in result else ExtractItemError(**result["error"]) for result in case["native_results"]
    ]
    dispatch.output.input_token_counts = [case["input_tokens"]] + [0] * (len(case["native_results"]) - 1)
    request = case["request"] | {"model": "acme/decide"}
    response = dispatch.client.post("/v1/decisions", json=request)
    if "refused" in case:
        assert response.status_code == 400
        assert response.json()["error"] == {"param": "input"} | case["refused"] | {"type": "invalid_request_error"}
    elif "failed" in case:
        assert response.status_code == case["failed"]["status"]
        retry_after = case["failed"].get("retry_after")
        assert response.headers.get("retry-after") == retry_after
        if retry_after is not None:
            assert response.headers["retry-after-ms"] == str(int(retry_after) * 1000)
            assert response.headers["x-sie-error-code"] == case["failed"]["code"]
        assert response.json()["error"] == {
            "message": case["failed"]["message"],
            "type": "invalid_request_error" if case["failed"]["code"] == "invalid_request" else "server_error",
            "param": None,
            "code": case["failed"]["code"],
        }
    else:
        assert response.status_code == 200, response.text
        assert_contract(response.json(), case["response"] | {"model": "acme/decide"})
    dispatch.worker.assert_awaited_once()
    args = dispatch.worker.call_args
    assert [{k: v for k, v in (("text", i.text), ("metadata", i.metadata)) if v is not None} for i in args.args[2]] == (
        case["extract"]["items"]
    )
    assert args.kwargs["output_schema"] == case["extract"]["output_schema"]
    assert dispatch.route.call_args.kwargs["queued_items"] == len(case["extract"]["items"])


def test_fixed_question_single_input_refusal_is_a_400_naming_the_input(dispatch):
    fixed_model(dispatch)
    dispatch.output.errors = [ExtractItemError(code="INVALID_INPUT", message="This model needs a segment")]
    request = {"model": "acme/decide", "input": "hi", "questions": [{"type": "predicate", "name": "spam"}]}
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": "This model needs a segment",
        "type": "invalid_request_error",
        "param": "input",
        "code": "INVALID_INPUT",
    }


@pytest.mark.parametrize("case", FIXTURE["fixed_invalid_requests"], ids=lambda case: case["name"])
def test_fixed_question_invalid_request_does_not_dispatch(dispatch, case):
    fixed_model(dispatch, case["labels"])
    response = dispatch.client.post("/v1/decisions", json=case["request"] | {"model": "acme/decide"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == case["param"]
    dispatch.worker.assert_not_awaited()


@pytest.mark.parametrize("known", [True, False])
def test_other_models_still_require_instructions_and_refuse_the_new_fields(dispatch, known):
    dispatch.registry.has_model.return_value = known
    request = {"model": "acme/decide", "input": "hi", "questions": [{"type": "predicate", "name": "spam"}]}
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "questions[0].instructions"
    for field, value in (("segment", "chat"), ("inputs", [{"input": "hi"}])):
        response = dispatch.client.post("/v1/decisions", json=request | {field: value})
        assert response.status_code == 400
        assert response.json()["error"]["param"] == field
    dispatch.worker.assert_not_awaited()
    request["questions"][0]["instructions"] = "Is this spam?"
    dispatch.registry.has_model.return_value = True
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 200
    assert set(response.json()) == {"model", "answers", "usage"}
    assert dispatch.worker.call_args.kwargs["output_schema"] == {
        "question_0": {"type": "noul", "instructions": "Is this spam?"}
    }


def test_unknown_model_error_is_openai_shaped(dispatch):
    dispatch.registry.has_model.return_value = False
    dispatch.registry.model_names = []
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_NOT_FOUND"
    dispatch.worker.assert_not_awaited()


def test_retry_headers_survive(dispatch):
    dispatch.route.side_effect = HTTPException(
        503, {"code": "MODEL_LOADING", "message": "loading"}, headers={"Retry-After": "30"}
    )
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert response.json()["error"]["code"] == "MODEL_LOADING"


@pytest.mark.parametrize("invalid_probability", [-0.1, 1.1, True, "0.9", None, float("nan"), float("inf")])
def test_invalid_predicate_output_is_server_error(dispatch, invalid_probability):
    dispatch.output.data[0]["question_0"]["noul"] = invalid_probability
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"


@pytest.mark.parametrize(
    "probabilities", [{"option_0": 0.9}, {"option_0": 0.9, "option_1": 0.9}, {"option_0": -0.1, "option_1": 1.1}]
)
def test_invalid_distribution_is_server_error(dispatch, probabilities):
    dispatch.output.data[0]["question_1"]["probabilities"] = probabilities
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 500


def test_body_limit_precedes_model_work(dispatch, monkeypatch):
    monkeypatch.setattr(decisions, "MAX_BODY_BYTES", 16)
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 413
    assert "error" in response.json()
    dispatch.worker.assert_not_awaited()


@pytest.mark.parametrize("raw", ["{", "[]", "null"])
def test_malformed_body_is_openai_shaped(dispatch, raw):
    response = dispatch.client.post("/v1/decisions", content=raw)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_model_refusal_preserves_code_and_names_input(dispatch):
    dispatch.output.errors = [ExtractItemError(code=ErrorCode.INPUT_TOO_LONG.value, message="too long")]
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INPUT_TOO_LONG"
    assert response.json()["error"]["param"] == "input"


@pytest.mark.parametrize(
    ("endpoint", "fault"),
    [
        ("decisions", "empty_output"),
        ("decisions", "oversized_predicate"),
        ("decisions", "oversized_choice"),
        ("systemone", "empty_output"),
        ("systemone", "oversized_choice"),
    ],
)
def test_malformed_worker_results_keep_the_public_error_envelope(dispatch, endpoint, fault):
    if fault == "empty_output":
        dispatch.output.entities = []
    elif fault == "oversized_predicate":
        dispatch.output.data[0]["question_0"]["noul"] = 10**4000
    else:
        dispatch.output.data[0]["question_1"]["probabilities"]["option_0"] = 10**4000
    case = FIXTURE["requests"][0]
    body = case["request" if endpoint == "decisions" else "systemone"]
    response = dispatch.client.post(f"/v1/{endpoint}", json=body)
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error" if endpoint == "decisions" else "detail"]
    assert error["code"] == "INTERNAL_ERROR"
    assert error["message"] == "model returned an invalid decision result"


@pytest.mark.parametrize("endpoint", ["decisions", "systemone"])
@pytest.mark.parametrize("selector", ["lora_adapter", "lora", "lora_id"])
@pytest.mark.parametrize("value", [None, "org/legal"])
def test_lora_selection_reaches_worker_without_losing_explicit_null(dispatch, endpoint, selector, value):
    config = dispatch.registry.get_config.return_value
    config.profiles["default"].adapter_options = AdapterOptions(
        loadtime={"lora_paths": {"legal": "org/legal"}}, runtime={"lora_id": "org/legal"}
    )
    case = FIXTURE["requests"][0]
    body = copy.deepcopy(case["request"] if endpoint == "decisions" else case["systemone"])
    body[selector] = value
    response = dispatch.client.post(f"/v1/{endpoint}", json=body)
    assert response.status_code == 200, response.text
    assert dispatch.worker.call_args.kwargs["options"] == {"overflow_policy": "error", "lora": value}
    assert dispatch.route.call_args.kwargs["request_options"][selector] == value


@pytest.mark.parametrize("endpoint", ["decisions", "systemone"])
@pytest.mark.parametrize(
    "selectors",
    [
        {"lora_adapter": "legal"},
        {"lora": "legal"},
        {"lora_adapter": "legal", "lora": "legal"},
    ],
)
def test_served_lora_alias_is_admitted_on_decision_routes(dispatch, endpoint, selectors):
    dispatch.registry.get_config.return_value.profiles["default"].adapter_options = AdapterOptions(
        loadtime={"lora_paths": {"legal": "org/legal"}}
    )
    case = FIXTURE["requests"][0]
    body = copy.deepcopy(case["request"] if endpoint == "decisions" else case["systemone"])
    response = dispatch.client.post(f"/v1/{endpoint}", json={**body, **selectors})
    assert response.status_code == 200, response.text
    assert dispatch.worker.call_args.kwargs["options"]["lora"] == "legal"


@pytest.mark.parametrize(
    ("selectors", "param"),
    [
        ({"lora_adapter": "v1", "lora": "v2"}, "lora"),
        ({"lora_id": "v2", "lora_adapter": None}, "lora_id"),
        ({"lora": "v1", "lora_id": None}, "lora_id"),
        ({"lora_adapter": "v1", "lora": "v1", "lora_id": "v2"}, "lora_id"),
        ({"lora": False}, "lora"),
        ({"lora_id": " "}, "lora_id"),
    ],
)
def test_decisions_names_the_invalid_lora_selector(dispatch, selectors, param):
    body = FIXTURE["requests"][0]["request"]
    response = dispatch.client.post("/v1/decisions", json={**body, **selectors})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == param
    dispatch.route.assert_not_awaited()
    dispatch.worker.assert_not_awaited()


@pytest.mark.parametrize("endpoint", ["decisions", "systemone"])
@pytest.mark.parametrize(
    "selectors",
    [
        {"lora_adapter": None, "lora": "org/legal"},
        {"lora_adapter": "org/legal", "lora_id": "other"},
        {"lora_adapter": False},
        {"lora_adapter": " "},
        {"lora_id": "legal"},  # Legacy lora_id remains source-ID-only.
        {"lora_adapter": "org/undeclared"},
    ],
)
def test_bad_lora_selection_is_rejected_before_route_or_worker(dispatch, endpoint, selectors):
    dispatch.registry.get_config.return_value.profiles["default"].adapter_options = AdapterOptions(
        loadtime={"lora_paths": {"legal": "org/legal"}}
    )
    case = FIXTURE["requests"][0]
    body = copy.deepcopy(case["request"] if endpoint == "decisions" else case["systemone"])
    response = dispatch.client.post(f"/v1/{endpoint}", json={**body, **selectors})
    assert response.status_code == (400 if endpoint == "decisions" else 422), response.text
    dispatch.route.assert_not_awaited()
    dispatch.worker.assert_not_awaited()


@pytest.mark.parametrize(
    "adapter_path",
    [
        "sie_server.adapters.gliner2.decide_lora:GLiNER2DecideLoraAdapter",
        "sie_server.adapters.laya.runtime_lora:LayaLoraAdapter",
        "sie_server.adapters.pplx_decider.runtime_lora:PerplexityDecisionLoraAdapter",
    ],
)
def test_explicit_decision_facade_paths_are_admitted_without_loading_them(dispatch, adapter_path):
    # Admission contract only; facade execution is covered by its owning adapter tests.
    dispatch.registry.get_config.return_value.profiles["default"].adapter_path = adapter_path
    response = dispatch.client.post("/v1/decisions", json=FIXTURE["requests"][0]["request"])
    assert response.status_code == 200, response.text
    dispatch.worker.assert_awaited_once()


@pytest.mark.parametrize("code", ["INPUT_TOO_LONG", "INVALID_INPUT"])
def test_systemone_keeps_the_refusal_of_an_input_a_fixed_question_model_answers_input_error(dispatch, code):
    fixed_model(dispatch)
    dispatch.output.data = [{"spam": {"type": "input_error", "code": code, "message": "cannot read"}}]
    request = {"model": "acme/decide", "state": "hi", "questions": {"spam": {"type": "noul"}}}
    response = dispatch.client.post("/v1/systemone", json=request)
    assert response.status_code == 422
    assert response.json()["detail"] == [
        {"type": "value_error", "loc": ["body", "state"], "msg": "cannot read", "code": code}
    ]


def test_fixed_question_requests_are_bounded_by_their_answers():
    labels = tuple(f"label_{index}" for index in range(33))
    inputs = [{"input": "x"}] * decisions.MAX_INPUTS
    assert decisions.MAX_INPUTS * 32 == decisions.MAX_ANSWERS
    assert decisions.normalize_fixed_request(
        {"model": "m", "inputs": inputs, "questions": [{"type": "predicate", "name": name} for name in labels[:32]]},
        labels,
    ).batch
    for body, param in (
        ({"model": "m", "inputs": inputs}, "inputs"),
        ({"model": "m", "input": "x", "questions": [{"type": "predicate", "name": "label_0"}] * 200}, None),
    ):
        if param is None:
            decisions.normalize_fixed_request(body, labels)
            continue
        with pytest.raises(HTTPException) as caught:
            decisions.normalize_fixed_request(body, labels)
        assert caught.value.detail["param"] == param


def test_batch_entries_and_results_are_typed_in_the_published_schema():
    request = decisions._inlined(decisions.DecisionRequest.model_json_schema())
    entry = request["properties"]["inputs"]["items"]
    assert entry["required"] == ["input"]
    assert entry["additionalProperties"] is False
    assert entry["properties"]["segment"] == {
        "description": "The kind of content of input, one of the model's segments.",
        "maxLength": decisions.MAX_SEGMENT_CHARS,
        "minLength": 1,
        "title": "Segment",
        "type": "string",
    }
    assert "$defs" not in str(request)
    results = decisions.DecisionBatchResponse.model_json_schema()["properties"]["results"]["items"]["anyOf"]
    assert [option["$ref"].rsplit("/", 1)[1] for option in results] == ["DecisionInputAnswers", "DecisionInputRefusal"]


@pytest.mark.parametrize(
    ("message", "valid"),
    [
        ({"role": "user", "content": "x"}, True),
        (
            {"type": "message", "role": "assistant", "phase": None, "content": [{"type": "output_text", "text": "y"}]},
            True,
        ),
        ({"role": "user", "content": "x", "tool_calls": []}, False),
        ({"role": "tool", "content": "x"}, False),
        ({"role": "user", "content": []}, False),
        ({"role": "user", "content": [{"type": "input_text", "text": "x"}]}, True),
        ({"role": "user", "content": [{"type": "input_image"}]}, False),
        ({"role": "user", "content": [{"type": "input_text"}]}, False),
        ({"role": "user", "content": [{"type": "output_text", "text": "x"}]}, False),
        ({"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}, True),
        ({"role": "assistant", "content": [{"type": "refusal", "text": "no"}]}, False),
        ({"role": "assistant", "content": [{"type": "output_text", "text": "y", "extra": 1}]}, False),
    ],
)
def test_published_messages_take_only_the_fields_the_route_reads(message, valid):
    schema = decisions._inlined(decisions.DecisionRequest.model_json_schema())
    validator = jsonschema.Draft202012Validator(schema)
    questions = [{"type": "predicate", "instructions": "x"}]
    assert validator.is_valid({"model": "m", "input": [message], "questions": questions}) is valid
    try:
        decisions._input([message])
    except HTTPException:
        accepted = False
    else:
        accepted = True
    assert accepted is valid


def test_a_segmented_request_publishes_text_input_only():
    schema = decisions._inlined(decisions.DecisionRequest.model_json_schema())
    validator = jsonschema.Draft202012Validator(schema)
    messages = [{"role": "user", "content": "x"}]
    questions = [{"type": "predicate", "instructions": "x"}]
    assert validator.is_valid({"model": "m", "input": messages, "questions": questions})
    assert not validator.is_valid({"model": "m", "input": messages})
    assert not validator.is_valid({"model": "m", "input": messages, "questions": questions, "segment": "chat"})
    assert validator.is_valid({"model": "m", "input": "x", "segment": "chat"})
    assert validator.is_valid({"model": "m", "input": "x"})
    batch = {"model": "m", "inputs": [{"input": "x"}]}
    assert validator.is_valid(batch | {"questions": [{"type": "predicate", "name": "spam"}]})
    assert not validator.is_valid(batch | {"questions": [{"type": "predicate"}]})
    assert not validator.is_valid(batch | {"questions": [{"type": "score", "name": "spam"}]})
    assert not validator.is_valid(batch | {"questions": [42]})
    assert not validator.is_valid(batch | {"questions": [{"type": "predicate", "name": "spam", "instructions": None}]})
    assert validator.is_valid(batch | {"questions": [{"type": "predicate", "name": "spam", "instructions": "x"}]})
    long = "x" * (decisions.MAX_FIELD_CHARS + 1)
    assert not validator.is_valid(batch | {"questions": [{"type": "predicate", "name": "spam", "instructions": long}]})
    assert validator.is_valid({"model": "m", "input": "x", "questions": [{"type": "score", "instructions": "x"}]})


def test_every_decision_error_status_publishes_the_error_envelope():
    app = FastAPI()
    app.include_router(decisions.router)
    responses = app.openapi()["paths"]["/v1/decisions"]["post"]["responses"]
    for status_code in ("400", "404", "408", "413", "429", "500", "502", "503"):
        schema = responses[status_code]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/DecisionError"), status_code
    envelope = TypeAdapter(decisions.DecisionError).json_schema()
    profile_error = {
        "error": {
            "message": "machine profile mismatch",
            "type": "invalid_request_error",
            "param": None,
            "code": "INVALID_INPUT",
            "requested_profile": "l4",
            "worker_identity": "cpu",
        }
    }
    assert jsonschema.Draft202012Validator(envelope).is_valid(profile_error)


def test_the_published_request_takes_only_the_fields_the_route_reads():
    schema = decisions._inlined(decisions.DecisionRequest.model_json_schema())
    validator = jsonschema.Draft202012Validator(schema)
    batch = {"model": "m", "inputs": [{"input": "x"}]}
    for selector in ("lora_adapter", "lora", "lora_id"):
        assert validator.is_valid(batch | {selector: "legal", "safety_identifier": "user-1"})
    assert not validator.is_valid(batch | {"segments": "chat"})


def test_a_segment_must_be_valid_unicode():
    body = {"model": "m", "inputs": [{"input": "x", "segment": "\ud800"}]}
    with pytest.raises(HTTPException) as caught:
        decisions.normalize_fixed_request(body, ("spam",))
    assert caught.value.detail["param"] == "inputs[0].segment"


def test_a_full_batch_fits_the_default_queue():
    assert EngineConfig.model_fields["max_concurrent_requests"].default >= decisions.MAX_INPUTS


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        ({"answers": []}, True),
        ({"version": "v1", "results": [{"answers": []}, {"error": {"message": "m", "code": "INVALID_INPUT"}}]}, True),
        ({}, False),
        ({"answers": [], "results": []}, False),
        ({"answers": [], "results": None}, False),
        ({"results": [], "answers": None}, False),
        ({"results": [{"answers": [], "error": {"message": "m", "code": "c"}}]}, False),
        ({"results": []}, False),
    ],
)
def test_published_response_schema_takes_exactly_one_payload(body, valid):
    schema = TypeAdapter(decisions.DecisionResponse | decisions.DecisionBatchResponse).json_schema()
    usage = {
        "input_tokens": 0,
        "input_tokens_details": {},
        "output_tokens": 0,
        "output_tokens_details": {},
        "total_tokens": 0,
    }
    validator = jsonschema.Draft202012Validator(schema)
    assert validator.is_valid({"model": "m", "usage": usage} | body) is valid


def _labelled(adapter_path, labels):
    return ProfileConfig(
        adapter_path=adapter_path,
        max_batch_tokens=8192,
        adapter_options=AdapterOptions(loadtime={"labels": {name: f" {name.upper()}" for name in labels}}),
    )


@pytest.mark.parametrize(
    ("default", "expected"),
    [
        (_labelled(FIXED_QUESTION_ADAPTER_PATH, ["spam", "violence"]), ("spam", "violence")),
        (
            ProfileConfig(
                adapter_path="sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter", max_batch_tokens=8192
            ),
            None,
        ),
    ],
)
def test_fixed_question_labels_come_from_the_default_profile(default, expected):
    config = ModelConfig(
        sie_id="acme/policy",
        hf_id="acme/policy",
        tasks=Tasks(extract=ExtractTask()),
        profiles={"other": _labelled(FIXED_QUESTION_ADAPTER_PATH, ["harassment"]), "default": default},
    )
    registry = MagicMock(spec=ModelRegistry)
    registry.has_model.return_value = True
    registry.get_config.return_value = config
    assert systemone.fixed_question_labels(registry, "acme/policy") == expected


def test_a_batch_answered_by_versioned_and_unversioned_weights_is_rejected():
    request = decisions.normalize_fixed_request(
        {
            "model": "m",
            "inputs": [{"input": "a"}, {"input": "b"}],
            "questions": [{"type": "predicate", "name": "spam"}],
        },
        ("spam",),
    )
    results = [
        {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "v7"}}},
        {"data": {"question_0": {"type": "noul", "noul": 0.5}}},
    ]
    with pytest.raises(decisions.ItemFailedError, match="mix versioned and unversioned") as failed:
        decisions.response_from_extract(results, request, 0)
    assert failed.value.code in decisions.RETRYABLE_ITEM_CODES


def test_a_batch_input_over_the_text_limit_is_its_own_error(dispatch, monkeypatch):
    fixed_model(dispatch)
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", 8)
    dispatch.output.data = [{"question_0": {"type": "noul", "noul": 0.25}}]
    dispatch.output.entities = [[]]
    dispatch.output.errors = [None]
    dispatch.output.input_token_counts = [3]
    request = {
        "model": "acme/decide",
        "inputs": [{"input": "x" * 20}, {"input": "hello"}],
        "questions": [{"type": "predicate", "name": "spam"}],
    }
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert results[0]["error"]["code"] == "INPUT_TOO_LONG"
    assert results[1] == {"answers": [{"type": "predicate", "name": "spam", "probability": 0.25}]}
    sent = dispatch.worker.call_args.args[2]
    assert [item.text for item in sent] == ["hello"]


def test_a_batch_whose_inputs_are_all_over_the_limit_still_checks_the_machine_profile(dispatch, monkeypatch):
    fixed_model(dispatch)
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", 2)
    request = {
        "model": "acme/decide",
        "inputs": [{"input": "long text"}],
        "questions": [{"type": "predicate", "name": "spam"}],
    }
    response = dispatch.client.post("/v1/decisions", json=request, headers={"X-SIE-MACHINE-PROFILE": "bad profile!"})
    assert response.status_code == 400, response.text
    remote = dispatch.client.post("/v1/decisions", json=request, headers={"X-SIE-Remote": "invalid"})
    assert remote.status_code == 400, remote.text
    undeclared = dispatch.client.post("/v1/decisions", json={**request, "lora_adapter": "org/undeclared"})
    dispatched = dispatch.client.post(
        "/v1/decisions", json={**request, "inputs": [{"input": "x"}], "lora_adapter": "org/undeclared"}
    )
    assert (undeclared.status_code, undeclared.json()) == (400, dispatched.json()), undeclared.text
    ok = dispatch.client.post("/v1/decisions", json=request)
    assert ok.status_code == 200, ok.text
    assert ok.json()["results"][0]["error"]["code"] == "INPUT_TOO_LONG"
    dispatch.worker.assert_not_awaited()


def test_a_single_input_is_sized_by_the_item_byte_limit_as_a_batch_entry_is(dispatch, monkeypatch):
    fixed_model(dispatch)
    dispatch.output.data = [{"question_0": {"type": "noul", "noul": 0.25}}]
    dispatch.output.errors = [None]
    text = "x" * (decisions.MAX_FIELD_CHARS + 1)
    request = {"model": "acme/decide", "input": text, "questions": [{"type": "predicate", "name": "spam"}]}
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", len(text))
    assert dispatch.client.post("/v1/decisions", json=request).status_code == 200
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", len(text) - 1)
    refused = dispatch.client.post("/v1/decisions", json=request)
    error = refused.json()["error"]
    assert (refused.status_code, error["param"], error["code"]) == (400, "input", "INPUT_TOO_LONG")


def test_version_is_published_as_an_optional_string():
    for shape in (decisions.DecisionResponse, decisions.DecisionBatchResponse):
        schema = shape.model_json_schema()
        assert schema["properties"]["version"]["type"] == "string"
        assert "anyOf" not in schema["properties"]["version"]
        assert "version" not in schema["required"]


def test_a_worker_error_without_a_code_or_message_reads_as_a_server_fault():
    request = decisions.normalize_fixed_request({"model": "m", "input": "a"}, ("spam",))
    with pytest.raises(decisions.ItemFailedError) as failed:
        decisions.response_from_extract([{"data": {}, "error": {}}], request, 0)
    assert (failed.value.code, failed.value.message) == ("inference_error", decisions.ITEM_FAILED_MESSAGE)


def test_more_results_than_dispatched_inputs_is_a_server_fault(dispatch, monkeypatch):
    fixed_model(dispatch)
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", 8)

    async def extract(*args, **kwargs):
        answer = {"data": {"question_0": {"type": "noul", "noul": 0.5}}}
        return [answer, answer], 0, {}

    monkeypatch.setattr(systemone, "decision_extract", extract)
    request = {
        "model": "acme/decide",
        "inputs": [{"input": "x" * 20}, {"input": "hello"}],
        "questions": [{"type": "predicate", "name": "spam"}],
    }
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 500


def test_a_malformed_refusal_answer_is_a_worker_failure_before_versions_are_compared():
    request = decisions.normalize_fixed_request(
        {"model": "m", "inputs": [{"input": "a"}, {"input": "b"}, {"input": "c"}]}, ("spam",)
    )
    results = [
        {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "v7"}}},
        {"data": {"question_0": {"type": "noul", "noul": 0.5, "version": "v8"}}},
        {"data": {"question_0": {"type": "input_error", "version": "v8"}}},
    ]
    with pytest.raises(decisions.ItemFailedError) as failed:
        decisions.response_from_extract(results, request, 0)
    assert failed.value.code == "inference_error"


def test_a_system_one_refusal_answer_without_an_input_code_is_a_server_fault():
    error = systemone._item_error({"data": {"q": {"type": "input_error"}}})
    assert error is not None
    assert (error[0].status_code, error[1]) == (500, "INTERNAL_ERROR")
    nested = systemone._item_error({"data": {"q": {"type": "input_error", "error": {"code": "INVALID_INPUT"}}}})
    assert nested is not None
    assert (nested[0].status_code, nested[1]) == (500, "INTERNAL_ERROR")
    beside = systemone._item_error({"error": {"code": "INVALID_INPUT"}, "data": {"q": {"type": "input_error"}}})
    assert beside is not None
    assert (beside[0].status_code, beside[1]) == (500, "INTERNAL_ERROR")
    refused = systemone._item_error({"data": {"q": {"type": "input_error", "code": "INPUT_TOO_LONG"}}})
    assert refused is not None
    assert (refused[0].status_code, refused[1]) == (422, "INPUT_TOO_LONG")


@pytest.mark.parametrize("case", FIXTURE["fixed_route_refusals"], ids=lambda case: case["name"])
def test_shared_fixed_question_refusals_keep_the_gateway_order(dispatch, monkeypatch, case):
    fixed_model(dispatch, case["labels"])
    monkeypatch.setattr("sie_server.types.inputs.MAX_ITEM_TEXT_BYTES", case["item_text_bytes"])
    request = case["request"] | {"model": "acme/decide"}
    response = dispatch.client.post("/v1/decisions", json=request, headers=case["headers"])
    assert response.status_code == case["status"], response.text
    if "results" in case:
        assert response.json()["results"] == case["results"]
    else:
        error = response.json()["error"]
        assert {key: error[key] for key in case["error"]} == case["error"]
    dispatch.worker.assert_not_awaited()


def test_an_unsupported_key_that_is_not_valid_unicode_is_reported_escaped(dispatch):
    fixed_model(dispatch)
    raw = '{"model": "acme/decide", "inputs": [{"input": "x", "\\ud800": 1}]}'
    response = dispatch.client.post("/v1/decisions", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "inputs[0].\\ud800"


def test_a_worker_result_that_cannot_be_formatted_is_a_server_fault(dispatch):
    fixed_model(dispatch)
    dispatch.output.data = []
    dispatch.output.entities = [[]]
    dispatch.output.errors = None
    request = {"model": "acme/decide", "input": "x", "questions": [{"type": "predicate", "name": "spam"}]}
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 500, response.text
    assert response.json()["error"]["type"] == "server_error"


def test_a_fixed_question_503_without_a_retry_hint_gets_one(dispatch, monkeypatch):
    fixed_model(dispatch)

    async def unloading(*args, **kwargs):
        raise HTTPException(503, {"message": "model is unloading", "code": "MODEL_NOT_LOADED"})

    monkeypatch.setattr(systemone, "decision_extract", unloading)
    request = {"model": "acme/decide", "input": "x", "questions": [{"type": "predicate", "name": "spam"}]}
    response = dispatch.client.post("/v1/decisions", json=request)
    assert response.status_code == 503
    assert (response.headers["retry-after"], response.headers["retry-after-ms"]) == ("1", "1000")
