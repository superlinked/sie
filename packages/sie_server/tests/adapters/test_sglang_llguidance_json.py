"""The llguidance JSON hook, against stand-ins for SGLang's XGrammar and llguidance backends."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

_COMPAT_DIR = Path(__file__).resolve().parents[2] / "src/sie_server/adapters/sglang/_compat"
_VOCAB = 100
_STOP = 2
_QUOTE, _COMMA, _SEVEN, _LETTER, _BACKSLASH = (ord(character) for character in '",7A\\')
_PAIR = 99  # The token "42".
_DIGITS = set(range(ord("0"), ord("9") + 1)) | {_PAIR}
_LIMIT = 4


class _Tokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {chr(token): token for token in range(32, 91)} | {"42": _PAIR, "7" * 9: _VOCAB}


class _LLTokenizer(SimpleNamespace):
    def decode_bytes(self, tokens: list[int]) -> bytes:
        return b"".join(b"42" if token == _PAIR else bytes([token]) for token in tokens)


def _fill(allowed: set[int], row: torch.Tensor) -> None:
    for word in range(row.numel()):
        value = sum(1 << bit for bit in range(32) if word * 32 + bit in allowed)
        row[word] = value - (1 << 32) if value >= 1 << 31 else value


def _allowed(row: torch.Tensor) -> set[int]:
    return {token for token in range(_VOCAB) if (int(row[token // 32]) >> (token % 32)) & 1}


class _LLMatcher:
    """Allows the tokens of ``allowed`` at every step."""

    def __init__(self, grammar: str) -> None:
        self.allowed = _DIGITS | {_COMMA}
        self.read: list[int] = []

    @staticmethod
    def grammar_from_json_schema(schema: str, defaults: dict[str, Any]) -> str:
        assert defaults == {"whitespace_flexible": True, "lenient": True, "coerce_one_of": True}
        if "unreadable" in schema:
            raise ValueError("unsupported")
        return schema

    def deep_copy(self) -> _LLMatcher:
        matcher = object.__new__(_LLMatcher)
        matcher.allowed, matcher.read = self.allowed, list(self.read)
        return matcher


def _llguidance_backend(stop_tokens: bool) -> ModuleType:
    class GuidanceGrammar:
        def __init__(self, llguidance_tokenizer: Any, serialized_grammar: str) -> None:
            self.llguidance_tokenizer = llguidance_tokenizer
            self.serialized_grammar = serialized_grammar
            self.ll_matcher = _LLMatcher(serialized_grammar)
            self.finished = False

        def accept_token(self, token: int) -> None:
            if token == _STOP:
                self.finished = True
            elif token not in self.ll_matcher.allowed:
                raise ValueError("Tokens not accepted")
            self.ll_matcher.read.append(token)

        def rollback(self, num_tokens: int) -> None:
            self.finished = False
            del self.ll_matcher.read[-num_tokens:]

        def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
            _fill(self.ll_matcher.allowed, vocab_mask[idx])

        @staticmethod
        def fill_vocab_mask_batched(entries: list[Any], vocab_mask: torch.Tensor) -> None:
            for entry in entries:
                _fill(entry.grammar.ll_matcher.allowed, vocab_mask[entry.row])

        def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device: Any) -> torch.Tensor:
            raise AssertionError("the mask of an earlier step")

    class GuidanceBackend:
        def __init__(self, tokenizer: Any, n_vocab: int | None = None) -> None:
            self.llguidance_tokenizer = _LLTokenizer(tokenizer=tokenizer, n_vocab=n_vocab, stops=None)

    class GuidanceBackendWithStopTokens:
        def __init__(self, tokenizer: Any, n_vocab: int | None = None, eos_token_ids: Any = None) -> None:
            self.llguidance_tokenizer = _LLTokenizer(tokenizer=tokenizer, n_vocab=n_vocab, stops=eos_token_ids)

    module = ModuleType("llguidance_backend")
    module.LLMatcher = _LLMatcher  # type: ignore[attr-defined]
    module.GuidanceGrammar = GuidanceGrammar  # type: ignore[attr-defined]
    module.GuidanceBackend = GuidanceBackendWithStopTokens if stop_tokens else GuidanceBackend  # type: ignore[attr-defined]
    return module


def _xgrammar_backend() -> ModuleType:
    class XGrammarGrammar:
        def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device: Any) -> torch.Tensor:
            return torch.full((batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32)

        def apply_vocab_mask(self, logits: Any, vocab_mask: Any) -> str:
            return "xgrammar's kernel"

    class XGrammarGrammarBackend:
        def __init__(self, tokenizer: Any, vocab_size: int, model_eos_token_ids: Any = None) -> None:
            self.any_whitespace = True
            self.stop_tokens = model_eos_token_ids

        def dispatch_json(self, key_string: str) -> tuple[str, str]:
            return ("xgrammar", key_string)

    module = ModuleType("xgrammar_backend")
    module.XGrammarGrammar = XGrammarGrammar  # type: ignore[attr-defined]
    module.XGrammarGrammarBackend = XGrammarGrammarBackend  # type: ignore[attr-defined]
    return module


@pytest.fixture
def hook(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("SIE_SGLANG_JSON_NUMBER_MAX_DIGITS", raising=False)
    spec = importlib.util.spec_from_file_location("sie_llguidance_json", _COMPAT_DIR / "sie_llguidance_json.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _backend(hook: Any, monkeypatch: pytest.MonkeyPatch, *, digits: int | None = None, stop_tokens: bool = True) -> Any:
    if digits is not None:
        monkeypatch.setenv("SIE_SGLANG_JSON_NUMBER_MAX_DIGITS", str(digits))
    monkeypatch.setitem(sys.modules, hook._LLGUIDANCE_MODULE, _llguidance_backend(stop_tokens))
    module: Any = _xgrammar_backend()
    hook._patch_xgrammar_module(module)
    hook._patch_xgrammar_module(module)
    return module.XGrammarGrammarBackend(_Tokenizer(), _VOCAB, model_eos_token_ids=[_STOP])


def _mask(grammar: Any) -> set[int]:
    vocab_mask = grammar.allocate_vocab_mask(_VOCAB, 3, "cpu")
    grammar.fill_vocab_mask(vocab_mask, 1)
    assert all(int(word) == -1 for row in (0, 2) for word in vocab_mask[row])
    return _allowed(vocab_mask[1])


def _read(grammar: Any, *tokens: int) -> Any:
    for token in tokens:
        grammar.accept_token(token)
    return grammar


def test_objects_that_list_their_properties_are_closed(hook: Any) -> None:
    item = {"type": "object", "properties": {"properties": {"type": "string"}}}
    schema = {
        "properties": {"a": item, "b": {"properties": {}, "additionalProperties": True}, "c": {"type": "object"}},
        "$defs": {"properties": {"items": item}},
        "enum": [{"properties": 1}],
    }
    before = json.dumps(schema)
    closed = item | {"additionalProperties": False}
    assert hook.close_objects(schema) == {
        "properties": schema["properties"] | {"a": closed},
        "$defs": {"properties": {"items": closed}},
        "enum": [{"properties": 1}],
        "additionalProperties": False,
    }
    assert json.dumps(schema) == before


@pytest.mark.parametrize(
    "schema",
    [
        {"allOf": [{"properties": {"a": {}}}, {"properties": {"b": {}}}]},
        {"properties": {"a": {}}, "anyOf": [{"properties": {"b": {}}}, {}]},
        {"items": {"properties": {"a": {}}, "oneOf": [{"properties": {"b": {}}}]}},
        True,
        {"type": "string"},
    ],
)
def test_merged_objects_stay_open(hook: Any, schema: Any) -> None:
    assert hook.close_objects(schema) == schema


def test_alternatives_are_closed_one_by_one(hook: Any) -> None:
    closed = hook.close_objects({"anyOf": [{"properties": {"a": {}}}, {"type": "null"}]})
    assert closed == {"anyOf": [{"properties": {"a": {}}, "additionalProperties": False}, {"type": "null"}]}


@pytest.mark.parametrize(("stop_tokens", "expected"), [(True, [_STOP]), (False, None)])
def test_llguidance_enforces_json_schemas(
    hook: Any, monkeypatch: pytest.MonkeyPatch, stop_tokens: bool, expected: Any
) -> None:
    backend = _backend(hook, monkeypatch, stop_tokens=stop_tokens)
    grammar = backend.dispatch_json('{"properties": {"title": {"maxLength": 5}}}')
    assert json.loads(grammar.serialized_grammar) == {
        "properties": {"title": {"maxLength": 5}},
        "additionalProperties": False,
    }
    built = grammar.llguidance_tokenizer
    assert (type(built.tokenizer), built.n_vocab, built.stops) == (_Tokenizer, _VOCAB, expected)
    assert backend.stop_tokens == [_STOP]
    assert grammar.apply_vocab_mask(None, None) == "xgrammar's kernel"
    assert _mask(_read(grammar, *[_SEVEN] * 50)) == _DIGITS | {_COMMA}


@pytest.mark.parametrize("schema", ["$$ANY$$", '{"title": "unreadable"}'])
def test_what_llguidance_cannot_read_reaches_xgrammar_unchanged(
    hook: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, schema: str
) -> None:
    assert _backend(hook, monkeypatch).dispatch_json(schema) == ("xgrammar", schema)
    assert "XGrammar does" in caplog.text
    assert schema not in caplog.text


def test_a_tokenizer_that_llguidance_cannot_read_leaves_the_schemas_to_xgrammar(
    hook: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class SlowTokenizerBackend:
        def __init__(self, tokenizer: Any, n_vocab: int | None = None, eos_token_ids: Any = None) -> None:
            raise ValueError("Only fast tokenizers are supported")

    llguidance: Any = _llguidance_backend(stop_tokens=True)
    llguidance.GuidanceBackend = SlowTokenizerBackend
    monkeypatch.setenv("SIE_SGLANG_JSON_NUMBER_MAX_DIGITS", str(_LIMIT))
    monkeypatch.setitem(sys.modules, hook._LLGUIDANCE_MODULE, llguidance)
    module: Any = _xgrammar_backend()
    hook._patch_xgrammar_module(module)
    backend = module.XGrammarGrammarBackend(_Tokenizer(), _VOCAB, model_eos_token_ids=[_STOP])
    assert "Only fast tokenizers are supported" in caplog.text
    caplog.clear()
    assert backend.dispatch_json("{}") == ("xgrammar", "{}")
    assert not caplog.records


@pytest.mark.parametrize(
    ("tokens", "bounded"),
    [
        ([_SEVEN] * 3, False),
        ([_SEVEN] * 4, True),
        ([_PAIR, _PAIR], True),
        ([_SEVEN] * 3 + [_COMMA, _SEVEN], False),
        ([_QUOTE] + [_SEVEN] * 9, False),
        ([_QUOTE, _BACKSLASH, _QUOTE] + [_SEVEN] * 9, False),
        ([_QUOTE, _BACKSLASH, _BACKSLASH, _QUOTE, _COMMA] + [_SEVEN] * 4, True),
    ],
)
def test_a_long_digit_run_closes_a_number_and_not_a_text(
    hook: Any, monkeypatch: pytest.MonkeyPatch, tokens: list[int], bounded: bool
) -> None:
    grammar = _backend(hook, monkeypatch, digits=_LIMIT).dispatch_json("{}")
    # No quotation mark: the text may still be shorter than its ``minLength``.
    grammar.ll_matcher.allowed = _DIGITS | {_COMMA, _LETTER}
    grammar._sie_tokens.extend(tokens)
    assert _mask(grammar) == {_COMMA, _LETTER} | (set() if bounded else _DIGITS)


def test_a_number_that_cannot_end_keeps_its_digits(hook: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    grammar = _backend(hook, monkeypatch, digits=_LIMIT).dispatch_json("{}")
    grammar.ll_matcher.allowed = _DIGITS
    assert _mask(_read(grammar, *[_SEVEN] * 9)) == _DIGITS


def test_a_batch_bounds_the_digits_of_its_json_rows(hook: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(hook, monkeypatch, digits=_LIMIT)
    long, short = (_read(backend.dispatch_json("{}"), *[_SEVEN] * count) for count in (5, 1))
    other = SimpleNamespace(ll_matcher=SimpleNamespace(allowed={_LETTER}))
    entries = [SimpleNamespace(grammar=grammar, row=row) for row, grammar in enumerate((short, long, other))]
    vocab_mask = short.allocate_vocab_mask(_VOCAB, 3, "cpu")
    long.fill_vocab_mask_batched(entries, vocab_mask)
    assert [_allowed(row) for row in vocab_mask] == [_DIGITS | {_COMMA}, {_COMMA}, {_LETTER}]


def test_rollback_and_copies_keep_their_own_state(hook: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    built = _backend(hook, monkeypatch, digits=_LIMIT).dispatch_json("{}")
    grammar, other = built.copy(), built.copy()
    _read(grammar, *[_SEVEN] * 4, _STOP, _SEVEN)
    assert grammar.finished
    grammar.rollback(0)
    assert grammar.finished
    grammar.rollback(1)
    assert _mask(grammar) == {_COMMA}
    grammar.rollback(1)
    assert _mask(grammar) == _DIGITS | {_COMMA}
    assert built.ll_matcher.read == other.ll_matcher.read == other._sie_tokens == []


def test_an_engine_without_the_backend_class_is_refused(hook: Any) -> None:
    with pytest.raises(RuntimeError, match="does not expose"):
        hook._patch_xgrammar_module(ModuleType("xgrammar_backend"))


@pytest.mark.parametrize("enabled", [True, False])
def test_child_sitecustomize_installs_the_hook(tmp_path: Path, enabled: bool) -> None:
    package = tmp_path / "sglang/srt/constrained"
    package.mkdir(parents=True)
    for parent in (tmp_path / "sglang", tmp_path / "sglang/srt", package):
        (parent / "__init__.py").touch()
    (package / "xgrammar_backend.py").write_text(
        "class XGrammarGrammar:\n    allocate_vocab_mask = apply_vocab_mask = None\n"
        "class XGrammarGrammarBackend:\n    def dispatch_json(self, key):\n        pass\n"
    )
    (package / "llguidance_backend.py").write_text(
        "import json\nclass GuidanceGrammar:\n    pass\nclass GuidanceBackend:\n    pass\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("SIE_SGLANG_")}
    env["PYTHONPATH"] = os.pathsep.join((str(_COMPAT_DIR), str(tmp_path)))
    if enabled:
        env["SIE_SGLANG_LLGUIDANCE_JSON"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend as B; "
            "print(getattr(B, '_sie_llguidance_json', False))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(enabled)
