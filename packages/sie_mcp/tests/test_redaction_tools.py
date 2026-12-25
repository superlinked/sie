"""``redact_pii`` and ``extract_entities`` as an MCP client calls them."""

import base64
import codecs
import json
from typing import Any, NamedTuple

import pytest

pytest.importorskip("mcp", reason="sie_mcp.server requires the optional `mcp` package")

from sie_mcp import server as server_module
from sie_mcp.app import build_app
from starlette.testclient import TestClient

_TOOLS = ["redact_pii", "extract_entities"]
# More than one request of windows.
_LONG_TEXT = "Zoe Example lives in Franklin and pays 5 EUR. " * 300


class _Detection(NamedTuple):
    value: str
    label: str
    score: float
    window: int | None = None


class _FakeSIE:
    """Finds the first copy of each value in ``detections``, in every text window or in ``window`` only.

    Fails the text windows in ``failed``.
    """

    def __init__(self, detections: list[_Detection], *, failed: set[int], positions: bool) -> None:
        self.detections = detections
        self.failed = failed
        self.positions = positions
        self.texts: list[str] = []

    async def extract(self, model: str, items: list[dict[str, str]], **kwargs: object) -> list[dict[str, Any]]:
        results = []
        for item in items:
            text = item["text"]
            entities = []
            for value, label, score, window in self.detections:
                start = text.find(value)
                if start != -1 and window in (None, len(self.texts)):
                    entity: dict[str, Any] = {"text": value, "label": label, "score": score}
                    entities.append(entity | ({"start": start, "end": start + len(value)} if self.positions else {}))
            result: dict[str, Any] = {"entities": entities}
            if len(self.texts) in self.failed:
                result["error"] = {"code": "INFERENCE_ERROR", "message": "extraction failed"}
            results.append(result)
            self.texts.append(text)
        return results

    async def close(self) -> None:
        pass


def _call(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    text: str | bytes,
    detections: list[_Detection] | None = None,
    *,
    failed: set[int] | None = None,
    positions: bool = True,
) -> tuple[dict[str, Any], _FakeSIE]:
    """Call ``tool`` over HTTP with ``text``, bytes as ``content_base64``."""
    sie = _FakeSIE(detections or [], failed=failed or set(), positions=positions)
    monkeypatch.setattr(server_module, "SIEAsyncClient", lambda *_args, **_kwargs: sie)
    monkeypatch.delenv("SIE_MCP_PUBLIC_URL", raising=False)
    monkeypatch.setenv("SIE_MCP_CONNECTOR_SECRETS", "placeholder")
    arguments: dict[str, Any] = (
        {"content": text} if isinstance(text, str) else {"content_base64": base64.b64encode(text).decode()}
    )
    if tool == "extract_entities":
        arguments["labels"] = ["person"]
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    headers = {"Accept": "application/json, text/event-stream", "Authorization": "Bearer placeholder"}
    with TestClient(build_app()) as client:
        response = client.post("/mcp", json=call, headers=headers)
    assert response.status_code == 200
    data = next(line for line in response.text.splitlines() if line.startswith("data: "))
    return json.loads(data.removeprefix("data: "))["result"], sie


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize(
    ("text", "failed_window"),
    [("Zoe Example lives in Franklin.", 0), (_LONG_TEXT, 0), (_LONG_TEXT, 3), (_LONG_TEXT, 10)],
    ids=["only", "first", "middle", "second request"],
)
def test_a_failed_text_window_is_an_error_without_any_text(
    monkeypatch: pytest.MonkeyPatch, tool: str, text: str, failed_window: int
) -> None:
    detections = [_Detection("Zoe Example", "person", 0.9)]

    result, sie = _call(monkeypatch, tool, text, detections, failed={failed_window})

    assert len(sie.texts) > failed_window
    assert result["isError"] is True
    assert result.get("structuredContent") is None
    (content,) = result["content"]
    assert "a part of the text could not be processed: extraction failed" in content["text"]
    for word in ("Zoe", "Franklin", "PERSON"):
        assert word not in content["text"]


def test_redact_pii_refuses_a_detection_without_a_position(monkeypatch: pytest.MonkeyPatch) -> None:
    detections = [_Detection("Zoe Example", "person", 0.9)]

    result, _ = _call(monkeypatch, "redact_pii", "Zoe Example lives in Franklin.", detections, positions=False)

    assert result["isError"] is True
    assert "gave no position for a detection" in result["content"][0]["text"]
    assert "Zoe" not in result["content"][0]["text"]


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        ("Zoë pays 5 €".encode(), "Zoë pays 5 €"),
        ("Zoë pays 5 €".encode("utf-8-sig"), "Zoë pays 5 €"),
        (codecs.BOM_UTF16_LE + "Zoë pays 5 €".encode("utf-16-le"), "Zoë pays 5 €"),
        (codecs.BOM_UTF16_BE + "Zoë pays 5 €".encode("utf-16-be"), "Zoë pays 5 €"),
    ],
    ids=["utf-8", "utf-8 with mark", "utf-16 little endian", "utf-16 big endian"],
)
def test_text_bytes_are_read_by_their_byte_order_mark(monkeypatch: pytest.MonkeyPatch, raw: bytes, text: str) -> None:
    result, sie = _call(monkeypatch, "redact_pii", raw, [_Detection("Zoë", "person", 0.9)])

    assert sie.texts == [text]
    assert result["structuredContent"]["redacted_text"] == "[PERSON_1] pays 5 €"


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize(
    "raw",
    [
        "Zoë Example".encode("cp1252"),
        "Zoe Example".encode("utf-16-le"),
        "Zoe Example".encode("utf-32"),
        b"Zoe Example\x00",
        codecs.BOM_UTF16_LE + b"odd",
    ],
    ids=["cp1252", "utf-16 without mark", "utf-32", "NUL", "half a utf-16 unit"],
)
def test_bytes_that_are_not_valid_text_are_refused(monkeypatch: pytest.MonkeyPatch, tool: str, raw: bytes) -> None:
    result, sie = _call(monkeypatch, tool, raw)

    assert result["isError"] is True
    assert "content_base64 must be UTF-8 text" in result["content"][0]["text"]
    assert sie.texts == []


@pytest.mark.parametrize(
    ("detections", "redacted", "label_counts"),
    [
        (
            [_Detection("354 Main Street", "address", 0.9), _Detection("Street, Franklin", "location", 0.4)],
            "Ship to [ADDRESS_1], IL 61725 today.",
            {"address": 1},
        ),
        (
            [
                _Detection("354 Main Street", "address", 0.5),
                _Detection("Street, Franklin", "location", 0.4),
                _Detection("Franklin, IL 61725", "place", 0.8),
            ],
            "Ship to [PLACE_1] today.",
            {"place": 1},
        ),
        (
            [_Detection("354 Main Street, Franklin, IL 61725", "address", 0.4), _Detection("Franklin", "place", 0.9)],
            "Ship to [PLACE_1] today.",
            {"place": 1},
        ),
        (
            [_Detection("354 Main Street", "address", 0.9), _Detection(", Franklin", "place", 0.8)],
            "Ship to [ADDRESS_1][PLACE_1], IL 61725 today.",
            {"address": 1, "place": 1},
        ),
    ],
    ids=["partly covered", "chain", "inside a longer one", "side by side"],
)
def test_redact_pii_masks_every_character_of_overlapping_detections(
    monkeypatch: pytest.MonkeyPatch, detections: list[_Detection], redacted: str, label_counts: dict[str, int]
) -> None:
    text = "Ship to 354 Main Street, Franklin, IL 61725 today."

    result, _ = _call(monkeypatch, "redact_pii", text, detections)

    answer = result["structuredContent"]
    assert answer["redacted_text"] == redacted
    assert answer["metadata"]["label_counts"] == label_counts


def test_redact_pii_masks_copies_of_a_detection_that_overlaps_another(monkeypatch: pytest.MonkeyPatch) -> None:
    detections = [_Detection("Elizabeth Johnson", "person", 0.9), _Detection("Call Elizabeth Johnson", "person", 0.4)]

    result, _ = _call(
        monkeypatch, "redact_pii", "Call Elizabeth Johnson. ELIZABETH JOHNSON signed for Elizabeth Johnson.", detections
    )

    assert result["structuredContent"]["redacted_text"] == "[PERSON_1]. [PERSON_2] signed for [PERSON_2]."
    assert result["structuredContent"]["metadata"]["span_count"] == 3


_ADDRESS = "354 Main Street, Franklin, IL 61725"
_LONG_ADDRESS = " ".join(f"Block{number}" for number in range(40))


# The first window holds words 0 to 255 of the text, the second one starts at word 224.
@pytest.mark.parametrize(
    ("words_before", "address", "detections", "redacted"),
    [
        (253, _ADDRESS, [("354 Main Street", 0.9, 0)], "[ADDRESS_1], Franklin, IL 61725"),
        (253, _ADDRESS, [("354 Main Street", 0.9, 0), ("Street, Franklin, IL 61725", 0.4, 1)], "[ADDRESS_1]"),
        (220, _ADDRESS, [("Franklin, IL 61725", 0.9, 1)], "354 Main Street, [ADDRESS_1]"),
        (220, _ADDRESS, [("354 Main Street, Franklin", 0.4, 0), ("Franklin, IL 61725", 0.9, 1)], "[ADDRESS_1]"),
        (
            220,
            _LONG_ADDRESS,
            [
                (_LONG_ADDRESS.partition(" Block36")[0], 0.9, 0),
                ("Block4 " + _LONG_ADDRESS.partition("Block4 ")[2], 0.4, 1),
            ],
            "[ADDRESS_1]",
        ),
    ],
    ids=["end of the first", "end of the first and overlap", "start of the second", "start and overlap", "both"],
)
def test_redact_pii_masks_a_detection_at_the_edge_of_a_text_window(
    monkeypatch: pytest.MonkeyPatch,
    words_before: int,
    address: str,
    detections: list[tuple[str, float, int]],
    redacted: str,
) -> None:
    before, after = "word " * words_before, " word" * 100

    result, sie = _call(
        monkeypatch,
        "redact_pii",
        before + address + after,
        [_Detection(value, "address", score, window) for value, score, window in detections],
    )

    assert len(sie.texts) == 2
    assert result["structuredContent"]["redacted_text"] == before + redacted + after


def test_redact_pii_does_not_mask_copies_of_a_detection_cut_by_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    before, after = "word " * 255, " costs 354 EUR." + " word" * 100
    detections = [_Detection("354", "id number", 0.9, 0), _Detection(_ADDRESS, "address", 0.4, 1)]

    result, _ = _call(monkeypatch, "redact_pii", before + _ADDRESS + after, detections)

    assert result["structuredContent"]["redacted_text"] == before + "[ADDRESS_1]" + after


def test_extract_entities_leaves_out_a_detection_cut_by_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "word " * 255 + _ADDRESS + " word" * 100
    detections = [_Detection("354", "id number", 0.9, 0), _Detection(_ADDRESS, "address", 0.4, 1)]

    result, _ = _call(monkeypatch, "extract_entities", text, detections)

    (entity,) = result["structuredContent"]["entities"]
    assert entity["text"] == _ADDRESS
    assert text[entity["start"] : entity["end"]] == _ADDRESS
