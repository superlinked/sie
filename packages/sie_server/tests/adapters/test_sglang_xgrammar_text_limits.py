"""The XGrammar text-limit hook, against stand-ins for SGLang, XGrammar and llguidance."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

_COMPAT_DIR = Path(__file__).resolve().parents[2] / "src/sie_server/adapters/sglang/_compat"
_VOCAB = 128
_QUOTE = ord('"')
_NEWLINE_ESCAPE = 1
_RAW_TAB = 9
_STOPS = [2, 63]
_LIMITED = json.dumps({"type": "string", "maxLength": 2})


def _pack(allowed: set[int], row: torch.Tensor) -> None:
    for word in range(row.numel()):
        value = sum(1 << bit for bit in range(32) if word * 32 + bit in allowed)
        row[word] = value - (1 << 32) if value >= 1 << 31 else value


def _allowed(row: torch.Tensor) -> set[int]:
    return {token for token in range(_VOCAB) if (int(row[token // 32]) >> (token % 32)) & 1}


def _text(read: list[int], limit: int | None) -> set[int]:
    """The tokens after ``read``: a quote, then text of at most ``limit`` tokens, then a quote."""
    if not read:
        return {_QUOTE}
    if read.count(_QUOTE) == 2:
        return set()
    characters = set(range(65, 91)) | {_NEWLINE_ESCAPE}
    return {_QUOTE} | (characters if limit is None or len(read) - 1 < limit else set())


class _XGrammarMatcher:
    stop_token_ids = _STOPS

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema
        self.read: list[int] = []

    def allowed(self) -> set[int]:
        if self.read and self.read[-1] in _STOPS:
            return set()
        limit = self.schema.get("maxLength")
        allowed = _text(self.read, limit)
        if limit is not None:
            # XGrammar's fault: no escapes, and raw control characters pass.
            allowed = (allowed - {_NEWLINE_ESCAPE}) | ({_RAW_TAB} if self.read else set())
        return allowed or set(_STOPS)


class _LLMatcher:
    def __init__(self, tokenizer: Any, grammar: str, read: list[int] | None = None) -> None:
        self.tokenizer = tokenizer
        self.grammar = grammar
        self.read = list(read or [])

    @staticmethod
    def grammar_from_json_schema(schema: str, defaults: dict[str, Any]) -> str:
        assert defaults == {"whitespace_flexible": True, "lenient": True, "coerce_one_of": True}
        if "unreadable" in schema:
            raise ValueError("unsupported")
        return schema

    def is_error(self) -> bool:
        return "unsatisfiable" in self.grammar

    def get_error(self) -> str:
        return "unsatisfiable"

    def allowed(self) -> set[int]:
        if "dead end" in self.grammar:
            return set()
        return _text(self.read, json.loads(self.grammar)["maxLength"]) or {0}

    def is_accepting(self) -> bool:
        return self.read.count(_QUOTE) == 2

    def validate_tokens(self, tokens: list[int]) -> int:
        probe = self.deep_copy()
        for count, token in enumerate(tokens):
            if token not in probe.allowed():
                return count
            probe.read.append(token)
        return len(tokens)

    def consume_token(self, token: int) -> bool:
        assert token in self.allowed()
        self.read.append(token)
        return True

    def rollback(self, count: int) -> None:
        assert 0 < count <= len(self.read)
        del self.read[-count:]

    def deep_copy(self) -> _LLMatcher:
        return _LLMatcher(self.tokenizer, self.grammar, self.read)


class _InvalidGrammar:
    pass


def _xgrammar_backend_module() -> ModuleType:
    class XGrammarGrammar:
        def __init__(self, matcher: _XGrammarMatcher, key_string: str) -> None:
            self.matcher = matcher
            self.key_string = key_string
            self.accepted_tokens: list[int] = []

        def is_terminated(self) -> bool:
            return bool(self.matcher.read) and self.matcher.read[-1] in _STOPS

        def accept_token(self, token: int) -> None:
            if token not in self.matcher.allowed():
                raise ValueError("Tokens not accepted")
            self.matcher.read.append(token)
            self.accepted_tokens.append(token)

        def try_accept_tokens(self, tokens: list[int]) -> bool:
            for accepted, token in enumerate(tokens):
                if token not in self.matcher.allowed():
                    if accepted:
                        self.rollback(accepted)
                    return False
                self.matcher.read.append(token)
                self.accepted_tokens.append(token)
            return True

        def rollback(self, k: int) -> None:
            del self.matcher.read[-k:]
            self.accepted_tokens = self.accepted_tokens[:-k]

        def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
            _pack(self.matcher.allowed(), vocab_mask[idx])

        def copy(self) -> XGrammarGrammar:
            return XGrammarGrammar(_XGrammarMatcher(self.matcher.schema), self.key_string)

    class XGrammarGrammarBackend:
        def __init__(self, tokenizer: Any, vocab_size: int, model_eos_token_ids: list[int] | None = None) -> None:
            self.compiled: list[str] = []

        def dispatch_json(self, key_string: str) -> Any:
            self.compiled.append(key_string)
            try:
                schema = json.loads(key_string)
            except ValueError:
                return _InvalidGrammar()
            if not isinstance(schema.get("maxLength", 0), int):
                return _InvalidGrammar()
            if schema.get("title") == "only with limits" and "maxLength" not in schema:
                return _InvalidGrammar()
            return XGrammarGrammar(_XGrammarMatcher(schema), key_string)

    module = ModuleType("xgrammar_backend")
    module.XGrammarGrammar = XGrammarGrammar  # type: ignore[attr-defined]
    module.XGrammarGrammarBackend = XGrammarGrammarBackend  # type: ignore[attr-defined]
    module.InvalidGrammarObject = _InvalidGrammar  # type: ignore[attr-defined]
    return module


@pytest.fixture
def compat(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    llguidance = ModuleType("llguidance")
    llguidance.LLMatcher = _LLMatcher  # type: ignore[attr-defined]
    hf = ModuleType("llguidance.hf")
    hf.from_tokenizer = lambda tokenizer, n_vocab: (tokenizer, n_vocab)  # type: ignore[attr-defined]
    llguidance_torch = ModuleType("llguidance.torch")
    llguidance_torch.fill_next_token_bitmask = lambda matcher, mask, idx: _pack(  # type: ignore[attr-defined]
        matcher.allowed(), mask[idx]
    )
    for name, module in (("llguidance", llguidance), ("llguidance.hf", hf), ("llguidance.torch", llguidance_torch)):
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "sie_xgrammar_text_limits", _COMPAT_DIR / "sie_xgrammar_text_limits.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def backend(compat: ModuleType) -> Any:
    module = _xgrammar_backend_module()
    compat._patch_xgrammar_module(module)
    compat._patch_xgrammar_module(module)
    return module.XGrammarGrammarBackend("tokenizer", _VOCAB, model_eos_token_ids=_STOPS)  # type: ignore[attr-defined]


def _mask(grammar: Any, rows: int = 1, idx: int = 0) -> set[int]:
    vocab_mask = torch.full((rows, _VOCAB // 32), -1, dtype=torch.int32)
    grammar.fill_vocab_mask(vocab_mask, idx)
    assert all(int(word) == -1 for row in range(rows) if row != idx for word in vocab_mask[row])
    return _allowed(vocab_mask[idx])


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "string", "minLength": 1, "maxLength": 5}, {"type": "string"}),
        (
            {"type": "object", "properties": {"maxLength": {"type": "integer"}, "a": {"maxLength": 3}}},
            {"type": "object", "properties": {"maxLength": {"type": "integer"}, "a": {}}},
        ),
        ({"$defs": {"minLength": {"minLength": 1}}}, {"$defs": {"minLength": {}}}),
        ({"items": {"anyOf": [{"maxLength": 1}, {"type": "null"}]}}, {"items": {"anyOf": [{}, {"type": "null"}]}}),
        (
            {"enum": [{"maxLength": 1}], "const": {"minLength": 1}},
            {"enum": [{"maxLength": 1}], "const": {"minLength": 1}},
        ),
        ({"maxLength": "5"}, {"maxLength": "5"}),
        ({"maxLength": True}, {"maxLength": True}),
        ({"maxLength": -1}, {"maxLength": -1}),
        (True, True),
    ],
)
def test_only_text_limits_are_removed(compat: ModuleType, schema: Any, expected: Any) -> None:
    before = json.dumps(schema)
    assert compat.without_text_limits(schema) == expected
    assert json.dumps(schema) == before


def test_llguidance_judges_only_the_structure_and_the_text_limits(compat: ModuleType) -> None:
    schema = {
        "type": "object",
        "minProperties": 1,
        "required": ["format"],
        "additionalProperties": False,
        "properties": {
            "format": {"type": "string", "format": "date", "pattern": "^a", "maxLength": 9},
            "n": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/required"}},
        },
        "$defs": {"required": {"enum": [{"minimum": 1}], "minLength": 2, "maximum": 3}},
    }
    assert compat.without_other_constraints(schema) == {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "format": {"type": "string", "maxLength": 9},
            "n": {"type": "array", "items": {"$ref": "#/$defs/required"}},
        },
        "$defs": {"required": {"enum": [{"minimum": 1}], "minLength": 2}},
    }


_BRANCHED = {
    "anyOf": [
        {"properties": {"n": {"maximum": 0, "pattern": "a"}, "s": {"maxLength": 2}}, "required": ["n", "s"]},
        {"properties": {"n": {"minimum": 1}, "s": {"maxLength": 5}}},
    ]
}


def test_llguidance_tells_branches_apart(compat: ModuleType, backend: Any) -> None:
    grammar = backend.dispatch_json(json.dumps(_BRANCHED))
    expected = json.loads(json.dumps(_BRANCHED))
    del expected["anyOf"][0]["properties"]["n"]["pattern"]
    assert json.loads(grammar._sie_limits.grammar) == expected


def test_a_branch_constraint_llguidance_cannot_read_is_left_out(compat: ModuleType, backend: Any) -> None:
    schema = {"oneOf": [{"maxLength": 2, "required": ["unreadable"]}, {"type": "null"}]}
    grammar = backend.dispatch_json(json.dumps(schema))
    assert json.loads(grammar._sie_limits.grammar) == {"oneOf": [{"maxLength": 2}, {"type": "null"}]}


def _named(kind: str, **annotations: str) -> dict[str, Any]:
    return {"type": "object", "properties": {"title": {"type": kind}}, **annotations}


def test_objects_that_differ_in_an_annotation_name_get_different_keys(compat: ModuleType, backend: Any) -> None:
    schema = {"properties": {"a": _named("string"), "b": _named("integer"), "c": _named("string", title="C")}}
    before = json.dumps(schema)
    backend.dispatch_json(before)
    a, b, c = json.loads(backend.compiled[0])["properties"].values()
    assert a[compat._KEY_MARKER] != b[compat._KEY_MARKER]
    assert a[compat._KEY_MARKER] == c[compat._KEY_MARKER]
    assert {key: value for key, value in a.items() if key != compat._KEY_MARKER} == _named("string")
    assert json.dumps(schema) == before


@pytest.mark.parametrize(
    ("schema", "marked"),
    [
        ({"title": "T", "description": "D", "properties": {"a": {"title": "A"}}}, False),
        ({"properties": {"a": {"enum": ["title"]}}}, False),
        ({"const": {"title": 1}}, True),
        ({"enum": [[{"default": 1}]]}, True),
        ({"$defs": {"description": {"type": "string"}}}, True),
    ],
)
def test_only_names_and_values_are_marked(compat: ModuleType, schema: Any, marked: bool) -> None:
    assert (compat._KEY_MARKER in compat.with_distinct_cache_keys(schema)) is marked


def test_limited_text_keeps_escapes_and_its_limit(backend: Any) -> None:
    grammar = backend.dispatch_json(_LIMITED).copy()
    grammar.accept_token(_QUOTE)
    assert _NEWLINE_ESCAPE in _mask(grammar, rows=3, idx=1)
    assert _RAW_TAB not in _mask(grammar)
    grammar.accept_token(_NEWLINE_ESCAPE)
    grammar.accept_token(ord("A"))
    assert _mask(grammar) == {_QUOTE}
    with pytest.raises(ValueError, match="not accepted"):
        grammar.accept_token(ord("B"))
    assert grammar.accepted_tokens == [_QUOTE, _NEWLINE_ESCAPE, ord("A")]
    grammar.accept_token(_QUOTE)
    assert _mask(grammar) == set(_STOPS)
    grammar.accept_token(_STOPS[1])
    assert grammar.is_terminated()
    grammar.accept_token(ord("A"))


def test_rollback_keeps_both_grammars_in_step(backend: Any) -> None:
    grammar = backend.dispatch_json(_LIMITED).copy()
    for token in (_QUOTE, ord("A"), ord("B"), _QUOTE, _STOPS[0]):
        grammar.accept_token(token)
    grammar.rollback(0)
    assert grammar.is_terminated()
    grammar.rollback(3)
    assert grammar.accepted_tokens == [_QUOTE, ord("A")]
    assert _mask(grammar) == set(range(65, 91)) | {_NEWLINE_ESCAPE, _QUOTE}


def test_several_tokens_are_accepted_together_or_not_at_all(backend: Any) -> None:
    grammar = backend.dispatch_json(_LIMITED).copy()
    assert not grammar.try_accept_tokens([_QUOTE, 65, 66, 67])
    # llguidance reads these; XGrammar refuses the last one.
    assert not grammar.try_accept_tokens([_QUOTE, _QUOTE, _STOPS[0], _STOPS[0]])
    assert grammar.accepted_tokens == []
    assert _mask(grammar) == {_QUOTE}
    assert grammar.try_accept_tokens([_QUOTE, 65, 66, _QUOTE, _STOPS[0]])
    assert grammar.is_terminated()


def test_copies_do_not_share_their_state(backend: Any) -> None:
    built = backend.dispatch_json(_LIMITED)
    first, second = built.copy(), built.copy()
    first.accept_token(_QUOTE)
    assert _mask(second) == {_QUOTE}
    assert _mask(first) != {_QUOTE}


@pytest.mark.parametrize(
    "schema",
    [
        '{"type": "string"}',
        "$$ANY$$",
        '{"maxLength": 2, "title": "unreadable"}',
        '{"maxLength": 2, "title": "unsatisfiable"}',
        '{"maxLength": "2"}',
    ],
)
def test_other_schemas_reach_xgrammar_unchanged(compat: ModuleType, backend: Any, schema: str) -> None:
    grammar = backend.dispatch_json(schema)
    assert backend.compiled == [schema]
    assert not hasattr(grammar, "_sie_limits")


def test_a_schema_xgrammar_accepts_only_with_its_limits_stays_accepted(backend: Any) -> None:
    schema = '{"maxLength": 2, "title": "only with limits"}'
    grammar = backend.dispatch_json(schema)
    assert backend.compiled == ['{"title": "only with limits"}', schema]
    assert grammar.matcher.schema["maxLength"] == 2
    assert not hasattr(grammar, "_sie_limits")


def test_limits_that_leave_no_token_are_dropped(backend: Any, caplog: pytest.LogCaptureFixture) -> None:
    grammar = backend.dispatch_json('{"maxLength": 2, "title": "dead end"}').copy()
    assert _mask(grammar) == {_QUOTE}
    grammar.accept_token(_QUOTE)
    grammar.rollback(1)
    assert grammar.copy()._sie_limits is None
    assert "limits are dropped" in caplog.text


def test_an_engine_without_the_backend_class_is_refused(compat: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="does not expose"):
        compat._patch_xgrammar_module(ModuleType("xgrammar_backend"))


@pytest.mark.parametrize("enabled", [True, False])
def test_child_sitecustomize_installs_the_hook(tmp_path: Path, enabled: bool) -> None:
    package = tmp_path / "sglang/srt/constrained"
    package.mkdir(parents=True)
    for parent in (tmp_path / "sglang", tmp_path / "sglang/srt", package):
        (parent / "__init__.py").touch()
    (package / "xgrammar_backend.py").write_text(
        "class InvalidGrammarObject:\n    pass\n"
        "class XGrammarGrammar:\n    pass\n"
        "class XGrammarGrammarBackend:\n    def dispatch_json(self, key):\n        pass\n"
    )
    llguidance = tmp_path / "llguidance"
    llguidance.mkdir()
    (llguidance / "__init__.py").write_text("import json\nclass LLMatcher:\n    pass\n")
    (llguidance / "hf.py").write_text("from_tokenizer = None\n")
    (llguidance / "torch.py").write_text("fill_next_token_bitmask = None\n")
    (tmp_path / "torch.py").touch()
    env = {key: value for key, value in os.environ.items() if not key.startswith("SIE_SGLANG_")}
    env["PYTHONPATH"] = os.pathsep.join((str(_COMPAT_DIR), str(tmp_path)))
    if enabled:
        env["SIE_SGLANG_XGRAMMAR_TEXT_LIMITS"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend as B; "
            "print(getattr(B, '_sie_xgrammar_text_limits', False))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(enabled)
