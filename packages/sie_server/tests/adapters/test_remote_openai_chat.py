import json

import pytest
from sie_server.adapters.remote._http import RemoteUpstreamError
from sie_server.adapters.remote._openai_chat import ChatStreamParser

USAGE = {"prompt_tokens": 37, "completion_tokens": 2, "total_tokens": 39}


def wire(choices: list[dict], **fields: object) -> bytes:
    return json.dumps({"choices": choices, **fields}).encode()


def choice(*, index: int = 0, stream: bool = False, finish: object = "stop", **fields: object) -> dict:
    container = {"role": "assistant", "content": "answer", **fields}
    return {"index": index, "delta" if stream else "message": container, "finish_reason": finish}


def test_buffered_chat_replaces_identity_and_discards_untrusted_metadata() -> None:
    parser = ChatStreamParser("requested/model")
    result = parser.completion(
        wire(
            [choice(reasoning_content="private", metadata={"key": "secret"})],
            usage={**USAGE, "prompt_tokens_details": {"cached_tokens": 3, "secret": "discard"}},
            id="secret-upstream-id",
            model="secret-model",
            system_fingerprint="secret",
        )
    )
    assert result["id"].startswith("chatcmpl-")
    assert result["model"] == "requested/model"
    assert result["object"] == "chat.completion"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "answer"}
    assert result["usage"] == {**USAGE, "prompt_tokens_details": {"cached_tokens": 3}}
    assert "secret" not in json.dumps(result)


def test_stream_requires_finish_usage_and_done_and_reuses_local_identity() -> None:
    parser = ChatStreamParser("requested/model")
    first = parser.parse(wire([choice(stream=True, finish=None, content="ans")]))
    last = parser.parse(wire([choice(stream=True, content="wer")]))
    usage = parser.parse(wire([], usage=USAGE))
    assert first is not None
    assert last is not None
    assert usage is not None
    assert first["id"] == last["id"] == usage["id"]
    assert first["created"] == last["created"]
    assert usage["usage"] == USAGE
    assert parser.parse(b"[DONE]") is None
    parser.finish()


@pytest.mark.parametrize(
    "events",
    [
        [],
        [wire([choice(stream=True, finish=None)])],
        [wire([choice(stream=True)])],
    ],
)
def test_done_without_finished_choices_and_usage_fails(events: list[bytes]) -> None:
    parser = ChatStreamParser("model")
    for event in events:
        parser.parse(event)
    with pytest.raises(RemoteUpstreamError):
        parser.parse(b"[DONE]")


def test_finished_stream_without_done_is_truncated() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True)], usage=USAGE))
    with pytest.raises(RemoteUpstreamError, match="terminal event"):
        parser.finish()


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {**USAGE, "prompt_tokens": True},
        {**USAGE, "completion_tokens": -1},
        {**USAGE, "total_tokens": 38},
        {**USAGE, "prompt_tokens_details": {"cached_tokens": 38}},
    ],
)
def test_buffered_chat_refuses_missing_and_invalid_exact_usage(usage: object) -> None:
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model").completion(wire([choice()], usage=usage))


@pytest.mark.parametrize(
    "choices",
    [
        [],
        [choice(index=True)],
        [choice(index=1)],
        [choice(finish=None)],
        [choice(finish=[])],
        [choice(finish="unknown")],
        [choice(role="tool")],
        [choice(content={"private": "secret"})],
        [choice(), choice()],
    ],
)
def test_buffered_chat_refuses_invalid_choices(choices: list[dict]) -> None:
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model").completion(wire(choices, usage=USAGE))


def test_multiple_choices_must_all_finish() -> None:
    parser = ChatStreamParser("model", choices=2)
    parser.parse(wire([choice(index=0, stream=True)]))
    early = parser.parse(wire([], usage=USAGE))
    assert early is not None
    assert "usage" not in early
    with pytest.raises(RemoteUpstreamError):
        parser.parse(b"[DONE]")


def test_duplicate_finished_choice_fails() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True)], usage=USAGE))
    with pytest.raises(RemoteUpstreamError):
        parser.parse(wire([choice(stream=True)]))


@pytest.mark.parametrize("finish", ["stop", "tool_calls"])
def test_usage_event_restating_the_finished_choice_is_accounting_only(finish: str) -> None:
    parser = ChatStreamParser("model")
    if finish == "tool_calls":
        call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        parser.parse(wire([choice(stream=True, finish=None, content="", tool_calls=[call])]))
    finished = parser.parse(wire([choice(stream=True, finish=finish, content="")]))
    restated = {"content": "", "reasoning": None, "reasoning_details": [], "tool_calls": None}
    trailing = parser.parse(wire([choice(stream=True, finish=finish, **restated)], usage=USAGE))
    assert finished is not None
    assert trailing is not None
    assert trailing["choices"] == []
    assert trailing["usage"] == USAGE
    assert parser.parse(b"[DONE]") is None
    parser.finish()


@pytest.mark.parametrize(
    ("restated", "usage"),
    [
        ({"finish": "stop"}, None),
        ({"finish": "length"}, USAGE),
        ({"finish": None}, USAGE),
        ({"content": "more"}, USAGE),
        ({"reasoning": "more"}, USAGE),
        ({"refusal": "no"}, USAGE),
        ({"role": "tool"}, USAGE),
        ({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}, USAGE),
        ({"reasoning_details": [{"type": "reasoning.text", "text": "more"}]}, USAGE),
    ],
)
def test_finished_choice_restated_with_anything_new_fails(restated: dict, usage: dict | None) -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True)]))
    fields = {"finish": "stop", "content": "", **restated}
    with pytest.raises(RemoteUpstreamError):
        parser.parse(wire([choice(stream=True, **fields)], **({} if usage is None else {"usage": usage})))


def test_restated_choice_with_logprobs_fails() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True)]))
    restated = {**choice(stream=True, content=""), "logprobs": {"content": []}}
    with pytest.raises(RemoteUpstreamError):
        parser.parse(wire([restated], usage=USAGE))


def test_running_usage_is_not_final_and_the_last_usage_after_every_finish_stands() -> None:
    parser = ChatStreamParser("model")
    running = {"prompt_tokens": 37, "completion_tokens": 1, "total_tokens": 38}
    final = {**USAGE, "prompt_tokens_details": {"cached_tokens": 3}}
    first = parser.parse(wire([choice(stream=True, finish=None, content="ans")], usage=running))
    finished = parser.parse(wire([choice(stream=True, content="wer")], usage=USAGE))
    trailing = parser.parse(wire([], usage=final))
    assert first is not None
    assert "usage" not in first
    assert finished is not None
    assert finished["usage"] == USAGE
    assert trailing is not None
    assert trailing["usage"] == final
    assert parser.parse(b"[DONE]") is None
    parser.finish()


def test_running_usage_cannot_stand_in_for_the_final_usage() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True, finish=None)], usage=USAGE))
    parser.parse(wire([choice(stream=True)]))
    with pytest.raises(RemoteUpstreamError):
        parser.parse(b"[DONE]")


def test_invalid_usage_after_every_finish_fails() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True)], usage=USAGE))
    with pytest.raises(RemoteUpstreamError):
        parser.parse(wire([], usage={**USAGE, "total_tokens": 40}))


def test_tool_calls_preserve_only_function_wire_fields() -> None:
    tools = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "weather", "arguments": '{"city":"Budapest"}', "private": "discard"},
            "secret": "discard",
        }
    ]
    payload = ChatStreamParser("model").completion(
        wire([choice(finish="tool_calls", content=None, tool_calls=tools)], usage=USAGE)
    )
    assert payload["choices"][0]["message"]["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Budapest"}'}}
    ]


def test_partial_tool_delta_and_nullable_optional_fields_are_valid() -> None:
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True, finish=None, role=None, tool_calls=None)]))
    payload = parser.parse(
        wire([choice(stream=True, finish=None, tool_calls=[{"index": 0, "id": "call_1", "type": "function"}])])
    )
    assert payload is not None
    assert payload["choices"][0]["delta"]["tool_calls"] == [{"index": 0, "id": "call_1", "type": "function"}]
    parser.parse(
        wire(
            [
                choice(
                    stream=True,
                    finish=None,
                    tool_calls=[
                        {"index": 0, "id": None, "type": None, "function": {"name": "weather", "arguments": ""}}
                    ],
                )
            ]
        )
    )
    parser.parse(
        wire(
            [
                choice(
                    stream=True,
                    finish="tool_calls",
                    tool_calls=[{"index": 0, "id": None, "type": None, "function": {"name": None, "arguments": "{}"}}],
                )
            ],
            usage=USAGE,
        )
    )
    assert parser.parse(b"[DONE]") is None
    parser.finish()


@pytest.mark.parametrize("missing", ["id", "type", "name", "arguments", "all"])
def test_incomplete_streamed_tool_calls_cannot_finish(missing: str) -> None:
    tool = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "weather", "arguments": ""}}
    if missing in ("id", "type"):
        del tool[missing]
    elif missing == "all":
        tool = {"index": 0, "function": {"arguments": "{}"}}
    else:
        del tool["function"][missing]
    parser = ChatStreamParser("model")
    parser.parse(wire([choice(stream=True, finish=None, tool_calls=[tool])]))
    with pytest.raises(RemoteUpstreamError):
        parser.parse(wire([choice(stream=True, finish="tool_calls")], usage=USAGE))


def test_tool_finish_without_any_calls_is_invalid() -> None:
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model").parse(wire([choice(stream=True, finish="tool_calls")], usage=USAGE))


def test_buffered_tool_requires_explicit_type() -> None:
    tool = {"id": "call_1", "function": {"name": "weather", "arguments": "{}"}}
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model").completion(wire([choice(finish="tool_calls", tool_calls=[tool])], usage=USAGE))


@pytest.mark.parametrize("field", ["id", "name"])
def test_streamed_tool_headers_are_bounded_across_fragments(field: str) -> None:
    parser = ChatStreamParser("model")
    for text in ("a" * 256, "b"):
        tool = {"index": 0, field: text} if field == "id" else {"index": 0, "function": {field: text}}
        if text == "b":
            with pytest.raises(RemoteUpstreamError):
                parser.parse(wire([choice(stream=True, finish=None, tool_calls=[tool])]))
        else:
            parser.parse(wire([choice(stream=True, finish=None, tool_calls=[tool])]))


def test_tool_state_is_scoped_to_each_choice_and_allows_argument_fragments() -> None:
    parser = ChatStreamParser("model", choices=2)
    for index in (0, 1):
        header = {"index": 0, "id": f"call_{index}", "type": "function", "function": {"name": "weather"}}
        parser.parse(wire([choice(index=index, stream=True, finish=None, content=None, tool_calls=[header])]))
        arguments = {"index": 0, "function": {"arguments": "not valid JSON"}}
        parser.parse(
            wire([choice(index=index, stream=True, finish="tool_calls", content=None, tool_calls=[arguments])])
        )
    parser.parse(wire([], usage=USAGE))
    assert parser.parse(b"[DONE]") is None
    parser.finish()


def test_valid_unicode_remains_wire_encodable() -> None:
    result = ChatStreamParser("model").completion(wire([choice(content="🌤 Budapest")], usage=USAGE))
    assert "🌤 Budapest".encode() in json.dumps(result, ensure_ascii=False).encode()


@pytest.mark.parametrize(
    ("details", "expected"),
    [
        ({"reasoning_tokens": 1, "secret": "discard"}, {"reasoning_tokens": 1}),
        ({"reasoning_tokens": 0}, {"reasoning_tokens": 0}),
        ({"reasoning_tokens": 5}, {"reasoning_tokens": 2}),
        ({"reasoning_tokens": None}, None),
        ({"reasoning_tokens": -1}, None),
        ({"reasoning_tokens": True}, None),
        ({"reasoning_tokens": "3"}, None),
        ({}, None),
        (None, None),
        ("malformed", None),
    ],
    ids=["reported", "zero", "over-completion", "null", "negative", "bool", "string", "empty", "absent", "malformed"],
)
def test_reasoning_tokens_are_kept_within_the_completion(details: object, expected: dict | None) -> None:
    result = ChatStreamParser("model").completion(
        wire([choice()], usage={**USAGE, "completion_tokens_details": details})
    )
    assert result["usage"].get("completion_tokens_details") == expected
    assert {key: result["usage"][key] for key in USAGE} == USAGE


def test_nullable_cache_count_is_omitted() -> None:
    result = ChatStreamParser("model").completion(
        wire([choice()], usage={**USAGE, "prompt_tokens_details": {"cached_tokens": None}})
    )
    assert result["usage"] == USAGE


@pytest.mark.parametrize("field", ["content", "refusal", "id", "name", "arguments", "token"])
@pytest.mark.parametrize("stream", [False, True])
def test_retained_strings_must_be_utf8_encodable(field: str, stream: bool) -> None:
    item = choice(stream=stream, finish=None if stream else "tool_calls")
    if field in ("content", "refusal"):
        item["delta" if stream else "message"][field] = "\ud800"
    elif field == "token":
        item["logprobs"] = {"content": [{"token": "\ud800", "logprob": -1}]}
    else:
        tool = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
        if stream:
            tool["index"] = 0
        if field == "id":
            tool[field] = "\ud800"
        else:
            tool["function"][field] = "\ud800"
        item["delta" if stream else "message"]["tool_calls"] = [tool]
    parser = ChatStreamParser("model")
    with pytest.raises(RemoteUpstreamError):
        if stream:
            parser.parse(wire([item]))
        else:
            parser.completion(wire([item], usage=USAGE))


@pytest.mark.parametrize("logprob", [True, float("nan"), float("inf"), 0.5, -(10**500)])
def test_invalid_logprobs_fail_with_a_fixed_error(logprob: object) -> None:
    item = choice()
    item["logprobs"] = {"content": [{"token": "text", "logprob": logprob}]}
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model").completion(wire([item], usage=USAGE))


@pytest.mark.parametrize("data", [b"{", b'{"error":{"message":"secret"}}', b"x" * ((1 << 20) + 1)])
def test_invalid_and_oversized_events_never_expose_upstream_errors(data: bytes) -> None:
    with pytest.raises(RemoteUpstreamError) as raised:
        ChatStreamParser("model").parse(data)
    assert "secret" not in str(raised.value)


@pytest.mark.parametrize("stream", [False, True])
def test_an_error_in_place_of_the_answer_is_named_without_repeating_it(stream: bool) -> None:
    error = {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "upstream/model",
        "error": {"code": "server_error", "message": "secret provider detail"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    parser = ChatStreamParser("model")
    with pytest.raises(RemoteUpstreamError) as raised:
        if stream:
            parser.parse(json.dumps(error).encode())
        else:
            parser.completion(json.dumps(error).encode())
    assert str(raised.value) == "upstream sent an error instead of a chat answer"


@pytest.mark.parametrize(
    ("code", "sent"),
    [
        ("503", "error 503"),
        ("0503", "error 503"),
        ("5" * 5000, "an error"),
        ("0" * 5000, "an error"),
    ],
)
def test_an_error_code_string_names_a_status_only_when_it_is_one(code: str, sent: str) -> None:
    error = {"error": {"code": code, "message": "secret provider detail"}}
    with pytest.raises(RemoteUpstreamError) as raised:
        ChatStreamParser("model").completion(json.dumps(error).encode())
    assert str(raised.value) == f"upstream sent {sent} instead of a chat answer"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_discarded_reasoning_cannot_leak_through_logprobs(stream: bool, reasoning_field: str) -> None:
    raw = choice(stream=stream, **{reasoning_field: "private reasoning"})
    raw["logprobs"] = {"content": [{"token": "private reasoning", "logprob": -0.5}]}
    parser = ChatStreamParser("model")
    payload = wire([raw], usage=USAGE)
    result = parser.parse(payload) if stream else parser.completion(payload)
    assert result is not None
    assert result["choices"][0]["logprobs"] is None
    assert "private reasoning" not in json.dumps(result)


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_reasoning_is_kept_only_on_request(field: str) -> None:
    kept = ChatStreamParser("model", keep_reasoning=True).completion(wire([choice(**{field: "private"})], usage=USAGE))
    assert kept["choices"][0]["message"] == {"role": "assistant", "content": "answer", "reasoning_content": "private"}
    dropped = ChatStreamParser("model").completion(wire([choice(**{field: "private"})], usage=USAGE))
    assert "private" not in json.dumps(dropped)
    streamed = ChatStreamParser("model", keep_reasoning=True).parse(
        wire([choice(stream=True, finish=None, content=None, **{field: "step"})])
    )
    assert streamed is not None
    assert streamed["choices"][0]["delta"]["reasoning_content"] == "step"


def test_kept_reasoning_must_be_text() -> None:
    with pytest.raises(RemoteUpstreamError):
        ChatStreamParser("model", keep_reasoning=True).completion(wire([choice(reasoning_content=7)], usage=USAGE))
