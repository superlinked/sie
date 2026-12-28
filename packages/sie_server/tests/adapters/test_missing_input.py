"""An item without the text or image a model needs is the caller's mistake, not a failed model call."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import sie_server.adapters
from sie_server.adapters.colqwen2 import ColQwen2Adapter
from sie_server.adapters.nemo_colembed import NemoColEmbedAdapter
from sie_server.types.inputs import ImageInput, InvalidInputError, Item

_ADAPTERS = Path(sie_server.adapters.__path__[0])
_MISSING_INPUT = {
    "ERR_REQUIRES_TEXT",
    "ERR_REQUIRES_TEXT_OR_IMAGE",
    "_ERR_NO_IMAGES",
    "_ERR_NO_INPUT",
    "_ERR_REQUIRES_TEXT",
}


def _missing_input_errors() -> list[tuple[str, str]]:
    """Where an adapter raises one of the missing-input messages, and the error type it raises."""
    found = []
    for path in sorted(_ADAPTERS.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            names = {name.id for arg in node.exc.args for name in ast.walk(arg) if isinstance(name, ast.Name)}
            if names & _MISSING_INPUT:
                found.append((f"{path.relative_to(_ADAPTERS)}:{node.lineno}", ast.unparse(node.exc.func)))
    return found


def test_adapters_report_a_missing_input_as_invalid_input() -> None:
    found = _missing_input_errors()

    assert len(found) > 20
    assert [place for place, error in found if error != "InvalidInputError"] == []


def test_colqwen2_refuses_a_query_without_text(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = ColQwen2Adapter("test/model")
    encode_text = MagicMock(return_value=(np.zeros((1, 4), dtype=np.float32), None))
    monkeypatch.setattr(adapter, "_check_loaded", lambda: None)
    monkeypatch.setattr(adapter, "_encode_text", encode_text)

    with pytest.raises(InvalidInputError, match="requires either text or images"):
        adapter.encode([Item(text="hello"), Item(images=[ImageInput(data=b"image")])], ["multivector"], is_query=True)
    encode_text.assert_not_called()


def test_nemo_colembed_refuses_a_document_without_an_image(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = NemoColEmbedAdapter("test/model")
    monkeypatch.setattr(adapter, "_check_loaded", lambda: None)
    prepared = [SimpleNamespace(payload=None), SimpleNamespace(payload=None)]

    with pytest.raises(InvalidInputError, match="requires either text or images"):
        adapter.encode(
            [Item(images=[ImageInput(data=b"image")]), Item(text="hello")], ["multivector"], prepared_items=prepared
        )
