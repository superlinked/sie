# Guard: each profile runs the grammar backend it was measured with.

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

SIE_SERVER_ROOT = Path(__file__).resolve().parents[2]
QWEN35_PROFILE = SIE_SERVER_ROOT / "models" / "Qwen__Qwen3.5-4B.yaml"


def _iter_profile_backends(profile_path: Path) -> list[tuple[str, str]]:
    """Return ``[(profile_name, grammar_backend), ...]`` for every profile in the file.

    The Qwen3.5 model YAML is a single top-level mapping with a ``profiles``
    dict. Each profile carries ``adapter_options.loadtime.grammar_backend``.
    """
    data = yaml.safe_load(profile_path.read_text()) or {}
    if not isinstance(data, dict):
        raise AssertionError(f"Expected {profile_path.name} to be a YAML mapping, got {type(data).__name__}")
    profiles = data.get("profiles") or {}
    if not isinstance(profiles, dict):
        raise AssertionError(
            f"Expected 'profiles' in {profile_path.name} to be a mapping, got {type(profiles).__name__}"
        )
    out: list[tuple[str, str]] = []
    for name, entry in profiles.items():
        if not isinstance(entry, dict):
            continue
        loadtime = (entry.get("adapter_options") or {}).get("loadtime") or {}
        backend = loadtime.get("grammar_backend")
        if backend is not None:
            out.append((str(name), str(backend)))
    return out


def test_qwen35_runs_xgrammar_only_where_it_is_not_speculative() -> None:
    """``no-spec`` serves every grammar request and runs XGrammar; the speculative profiles run Outlines."""
    backends = dict(_iter_profile_backends(QWEN35_PROFILE))
    assert backends.pop("no-spec") == "xgrammar"
    assert backends
    assert set(backends.values()) == {"outlines"}


MODELS_DIR = SIE_SERVER_ROOT / "models"
GUARDIAN_PROFILE = MODELS_DIR / "ibm-granite__granite-guardian-3.0-2b.yaml"

# The SGLang generation adapter defaults ``grammar_backend`` to "outlines"
# (see adapters/sglang/generation.py). Only these backends actually compile
# EBNF; outlines skips/fails it.
DEFAULT_GRAMMAR_BACKEND = "outlines"
EBNF_CAPABLE_BACKENDS = {"xgrammar", "llguidance"}


def _grammar_capabilities(data: dict) -> list[str]:
    caps = ((data.get("tasks") or {}).get("generate") or {}).get("capabilities") or {}
    grammar = caps.get("grammar") or []
    return [str(k) for k in grammar] if isinstance(grammar, list) else []


def test_advertised_ebnf_requires_capable_backend() -> None:
    """A model may advertise ``ebnf`` only if every profile pins an EBNF-capable backend.

    The gateway admits grammar requests purely on the advertised
    ``capabilities.grammar`` list. If a profile advertises ``ebnf`` but runs the
    default ``outlines`` backend (which cannot compile EBNF), the gateway admits
    a request the worker then fails to serve. This guards that advertise-vs-serve
    invariant across every shipped model YAML.
    """
    offenders: list[str] = []
    for path in sorted(MODELS_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict) or "ebnf" not in _grammar_capabilities(data):
            continue
        profiles = data.get("profiles") or {}
        for name, entry in profiles.items():
            if not isinstance(entry, dict):
                continue
            loadtime = (entry.get("adapter_options") or {}).get("loadtime") or {}
            backend = str(loadtime.get("grammar_backend") or DEFAULT_GRAMMAR_BACKEND)
            if backend not in EBNF_CAPABLE_BACKENDS:
                offenders.append(f"{path.name}:{name} advertises ebnf but runs grammar_backend={backend!r}")
    assert not offenders, (
        "Model(s) advertise 'ebnf' without an EBNF-capable grammar_backend "
        f"({sorted(EBNF_CAPABLE_BACKENDS)}); the gateway would admit EBNF requests "
        f"the worker cannot serve: {offenders}"
    )


def test_guardian_profiles_carry_guard_threshold() -> None:
    """Every Granite Guardian profile must carry the guard threshold load-time dial.

    Loadtime blocks are whole-dict replaced (not deep-merged) across profiles, so
    a non-extending variant that omits ``guard`` constructs with ``self._guard={}``
    and silently skips CHECK POLICY thresholding (falls back to raw argmax).
    """
    if not GUARDIAN_PROFILE.exists():
        pytest.skip(f"Guardian profile not present at {GUARDIAN_PROFILE}")
    data = yaml.safe_load(GUARDIAN_PROFILE.read_text()) or {}
    profiles = data.get("profiles") or {}
    assert profiles, f"No profiles found in {GUARDIAN_PROFILE.name}"
    missing: list[str] = []
    for name, entry in profiles.items():
        if not isinstance(entry, dict):
            continue
        loadtime = (entry.get("adapter_options") or {}).get("loadtime") or {}
        threshold = (loadtime.get("guard") or {}).get("threshold")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            missing.append(name)
    assert not missing, (
        f"Granite Guardian profile(s) missing guard.threshold load-time config: "
        f"{missing}. Non-extending profiles do not inherit it, so the variant would "
        f"skip thresholding. Duplicate the guard block into each profile's loadtime."
    )


def test_guardian_task_pins_harm_risk() -> None:
    """Granite's launch contract must not depend on a tokenizer default."""
    if not GUARDIAN_PROFILE.exists():
        pytest.skip(f"Guardian profile not present at {GUARDIAN_PROFILE}")
    data = yaml.safe_load(GUARDIAN_PROFILE.read_text()) or {}

    generate = (data.get("tasks") or {}).get("generate") or {}
    assert generate.get("chat_template_kwargs") == {
        "guardian_config": {"risk_name": "harm"},
    }


def test_models_without_a_plain_chat_template_declare_it() -> None:
    """The gateway loads a model for a chat request unless its config says ``chat: false``.

    MADLAD-400 has no chat template. TranslateGemma's template refuses a plain
    message: it needs a source and a target language, which chat cannot carry.
    """
    declared = set()
    for path in MODELS_DIR.glob("*.yaml"):
        data = yaml.safe_load(path.read_text()) or {}
        generate = (data.get("tasks") or {}).get("generate") or {}
        if (generate.get("capabilities") or {}).get("chat") is False:
            declared.add(data["sie_id"])
    assert declared == {"google/madlad400-3b-mt", "google/translategemma-4b-it"}


QWEN3GUARD_PROFILES = sorted(MODELS_DIR.glob("Qwen__Qwen3Guard-Gen-*.yaml"))


@pytest.mark.parametrize("path", QWEN3GUARD_PROFILES, ids=lambda p: p.stem)
def test_qwen3guard_profiles_serve_greedy_text_verdicts(path: Path) -> None:
    """Qwen3Guard answers in text lines, so it must stay greedy and off the logprob dial.

    The adapter's ``guard`` load-time block reads a one-token Yes/No verdict
    from logprobs. Qwen3Guard answers ``Safety: ...`` / ``Categories: ...``
    instead, so a ``guard`` block would misread it. Every profile is
    non-extending, so each must repeat greedy sampling and the stop token.
    """
    data = yaml.safe_load(path.read_text()) or {}
    generate = (data.get("tasks") or {}).get("generate") or {}
    assert (generate.get("capabilities") or {}).get("guard") is True
    assert "chat_template_kwargs" not in generate

    profiles = data.get("profiles") or {}
    assert profiles, f"No profiles found in {path.name}"
    for name, entry in profiles.items():
        options = entry.get("adapter_options") or {}
        loadtime = options.get("loadtime") or {}
        runtime = options.get("runtime") or {}
        assert "guard" not in loadtime, f"{path.name}:{name} must not carry a logprob guard block"
        assert loadtime.get("served_model_name") == data["sie_id"], f"{path.name}:{name}"
        assert runtime.get("default_sampling") == {"temperature": 0.0}, f"{path.name}:{name}"
        assert runtime.get("stop_tokens") == ["<|im_end|>"], f"{path.name}:{name}"


def test_qwen3guard_catalog_entries_present() -> None:
    assert [p.name for p in QWEN3GUARD_PROFILES] == [
        "Qwen__Qwen3Guard-Gen-0.6B.yaml",
        "Qwen__Qwen3Guard-Gen-4B.yaml",
    ]
