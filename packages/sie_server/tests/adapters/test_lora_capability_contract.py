"""One LoRA lifecycle contract, run against the cross-encoder runtime and the shared runtime.

Each scenario drives a runtime directly: declare, bind, fetch, load, select, unload, discard and
close. The cross-encoder runtime is a separate implementation of the lifecycle that the shared
runtime (``DetachedLoraRuntime``, here its GLiClass family) implements once. Every scenario
holds for both.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from gliclass import GLiClassModel, GLiClassModelConfig
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from safetensors.torch import load_file, save_file
from sentence_transformers import CrossEncoder
from sie_server.adapters import _peft_lora_runtime
from sie_server.adapters.cross_encoder import _lora as cross_encoder_lora
from sie_server.adapters.cross_encoder._lora import CrossEncoderLora
from sie_server.adapters.gliclass.runtime_lora import GLiClassLora
from sie_server.adapters.lora import LoraRefusedError, LoraUnavailableError
from sie_server.core.load_errors import permanent_lora_failure
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

PIN = "a" * 40
OTHER_PIN = "b" * 40
ENCODER = {
    "vocab_size": 32,
    "hidden_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "max_position_embeddings": 64,
    "hidden_dropout_prob": 0,
    "attention_probs_dropout_prob": 0,
}


@dataclass(frozen=True)
class Runtime:
    """One runtime under the contract: how to build it, what it binds and where its encoder layers are."""

    build: Callable[[dict[str, str], dict[str, str | None] | None, int], Any]
    target: Any
    model: torch.nn.Module
    layers: str

    def module(self, layer: int, projection: str) -> str:
        return f"{self.layers}{layer}.attention.self.{projection}"


def _cross_encoder(directory: Path) -> Runtime:
    vocab = directory / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *[f"w{i}" for i in range(27)]]))
    BertTokenizerFast(vocab_file=str(vocab), model_max_length=64).save_pretrained(directory)
    with torch.random.fork_rng():
        torch.manual_seed(29)
        BertForSequenceClassification(BertConfig(**ENCODER, num_labels=1)).save_pretrained(directory)
    outer = CrossEncoder(str(directory), device="cpu")
    return Runtime(CrossEncoderLora, outer, outer.model, "bert.encoder.layer.")


def _shared(directory: Path) -> Runtime:
    del directory
    with torch.random.fork_rng():
        torch.manual_seed(29)
        model = GLiClassModel(
            GLiClassModelConfig(
                encoder_config=BertConfig(**ENCODER),
                encoder_model="local-tiny",
                vocab_size=ENCODER["vocab_size"],
                scorer_type="simple",
                class_token_index=29,
                text_token_index=30,
                example_token_index=31,
                prompt_first=False,
                dropout=0,
            )
        ).eval()
    return Runtime(GLiClassLora, model, model, "model.encoder_model.encoder.layer.")


@pytest.fixture(params=["cross_encoder", "shared"])
def runtime(request, tmp_path, monkeypatch) -> Runtime:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    directory = tmp_path / "model"
    directory.mkdir()
    return {"cross_encoder": _cross_encoder, "shared": _shared}[request.param](directory)


def _adapter(runtime: Runtime, path: Path, modules: list[str], seed: int = 1, **overrides: Any) -> str:
    path.mkdir()
    LoraConfig(r=4, lora_alpha=8, lora_dropout=0, bias="none", task_type=None, target_modules=modules).save_pretrained(
        path
    )
    if overrides:
        config = json.loads((path / "adapter_config.json").read_text())
        config.update(overrides)
        (path / "adapter_config.json").write_text(json.dumps(config))
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name in modules:
        layer = runtime.model.get_submodule(name)
        weights[f"base_model.model.{name}.lora_A.weight"] = torch.randn(4, layer.in_features, generator=generator)
        weights[f"base_model.model.{name}.lora_B.weight"] = torch.randn(layer.out_features, 4, generator=generator)
    save_file(weights, path / "adapter_model.safetensors")
    return str(path)


def _paths(runtime: Runtime, tmp_path: Path) -> dict[str, str]:
    """Two declared adapters on disjoint encoder projections."""
    return {
        "a": _adapter(runtime, tmp_path / "a", [runtime.module(0, "query"), runtime.module(1, "value")], 1),
        "b": _adapter(runtime, tmp_path / "b", [runtime.module(0, "key")], 2),
    }


def _bound(runtime: Runtime, paths: dict[str, str], max_loaded: int = 2, revisions=None) -> Any:
    lora = runtime.build(paths, revisions, max_loaded)
    lora.bind(runtime.target)
    return lora


def _declared(runtime: Runtime, tmp_path: Path, max_loaded: int = 2) -> tuple[Any, dict[str, str]]:
    paths = _paths(runtime, tmp_path)
    return _bound(runtime, paths, max_loaded), paths


def _pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve a pinned source to its local directory, as a cached snapshot of that commit would."""

    def resolve(source: str, revision: str | None = None, **_: Any) -> Path:
        assert revision == PIN
        return Path(source)

    monkeypatch.setattr(cross_encoder_lora, "resolve_lora_source", resolve)
    monkeypatch.setattr(_peft_lora_runtime, "resolve_lora_source", resolve)


def _output(runtime: Runtime, name: str) -> torch.Tensor:
    with torch.random.fork_rng():
        torch.manual_seed(7)
        features = torch.randn(3, runtime.model.get_submodule(name).in_features)
    with torch.no_grad():
        return runtime.model.get_submodule(name)(features)


def _adapter_bytes(path: str) -> int:
    return sum(
        tensor.numel() * tensor.element_size() for tensor in load_file(f"{path}/adapter_model.safetensors").values()
    )


def test_a_declared_adapter_attaches_selects_and_detaches(runtime, tmp_path):
    lora, paths = _declared(runtime, tmp_path)
    target = runtime.module(0, "query")
    original, before = runtime.model.get_submodule(target), _output(runtime, target)

    assert lora.load("a") == _adapter_bytes(paths["a"])
    assert runtime.model.get_submodule(target) is original

    lora.select("a")
    assert isinstance(runtime.model.get_submodule(target), LoraLinear)
    assert not torch.equal(_output(runtime, target), before)

    lora.select(None)
    assert runtime.model.get_submodule(target) is original
    assert torch.equal(_output(runtime, target), before)


def test_loading_a_resident_adapter_again_changes_nothing(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path, max_loaded=1)
    size = lora.load("a")

    assert lora.load("a") == size
    with pytest.raises(ValueError, match="capacity is exhausted"):
        lora.load("b")


def test_an_alias_and_its_source_name_the_same_adapter(runtime, tmp_path):
    lora, paths = _declared(runtime, tmp_path, max_loaded=1)
    lora.load("a")

    lora.select(paths["a"])
    assert isinstance(runtime.model.get_submodule(runtime.module(0, "query")), LoraLinear)
    lora.unload(paths["a"])
    with pytest.raises(LoraUnavailableError):
        lora.select("a")


def test_an_undeclared_name_is_refused(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path)

    for call in (lora.fetch, lora.load, lora.unload, lora.discard, lora.select):
        with pytest.raises(ValueError, match="not declared"):
            call("undeclared")


def test_capacity_is_freed_by_unloading(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path, max_loaded=1)
    lora.load("a")

    with pytest.raises(ValueError, match="capacity is exhausted"):
        lora.load("b")
    lora.unload("a")
    assert lora.load("b") > 0


def test_a_declared_adapter_that_is_not_resident_is_unavailable(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path)

    with pytest.raises(LoraUnavailableError):
        lora.select("a")
    with pytest.raises(LoraUnavailableError):
        lora.unload("a")


def test_unloading_one_adapter_keeps_the_other_resident(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path)
    query, key = runtime.module(0, "query"), runtime.module(0, "key")
    original, before = runtime.model.get_submodule(query), _output(runtime, key)
    lora.load("a")
    lora.load("b")

    lora.unload("a")
    assert runtime.model.get_submodule(query) is original
    lora.select("b")
    assert not torch.equal(_output(runtime, key), before)
    with pytest.raises(LoraUnavailableError):
        lora.select("a")


def test_unloading_the_last_adapter_restores_the_base_model(runtime, tmp_path):
    modules = dict(runtime.model.named_modules())
    flags = [(parameter, parameter.requires_grad) for parameter in runtime.model.parameters()]
    lora, _ = _declared(runtime, tmp_path)
    lora.load("a")
    lora.select("a")
    lora.load("b")

    lora.unload("a")
    lora.unload("b")
    assert dict(runtime.model.named_modules()) == modules
    assert not getattr(runtime.model, "peft_config", None)
    assert all(parameter.requires_grad == flag for parameter, flag in flags)


def test_a_prefetched_snapshot_is_consumed_by_its_load(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path)
    snapshot = lora.fetch("a")

    assert lora.fetch("a") == snapshot
    assert lora.load("a", source=snapshot) > 0
    assert not Path(snapshot).exists()


def test_a_source_other_than_the_fetched_snapshot_is_refused(runtime, tmp_path):
    lora, paths = _declared(runtime, tmp_path)
    lora.fetch("a")

    with pytest.raises(ValueError, match="validated snapshot"):
        lora.load("a", source=paths["a"])


def test_discarding_a_prefetched_snapshot_removes_it(runtime, tmp_path):
    lora, _ = _declared(runtime, tmp_path)
    snapshot = lora.fetch("a")

    lora.discard("a")
    assert not Path(snapshot).exists()
    with pytest.raises(ValueError, match="validated snapshot"):
        lora.load("a", source=snapshot)


def test_fetch_refuses_a_revision_other_than_the_pin(runtime, tmp_path, monkeypatch):
    _pinned(monkeypatch)
    paths = _paths(runtime, tmp_path)
    lora = _bound(runtime, paths, revisions={paths["a"]: PIN})

    with pytest.raises(ValueError, match="revision differs"):
        lora.fetch("a", OTHER_PIN)
    assert lora.load("a", PIN) > 0


def test_load_refuses_a_revision_other_than_the_pin(runtime, tmp_path, monkeypatch):
    _pinned(monkeypatch)
    paths = _paths(runtime, tmp_path)
    lora = _bound(runtime, paths, revisions={paths["a"]: PIN})

    with pytest.raises(ValueError, match="revision differs"):
        lora.load("a", OTHER_PIN)


def test_load_refuses_a_revision_other_than_the_pin_with_a_prefetched_source(runtime, tmp_path, monkeypatch):
    _pinned(monkeypatch)
    paths = _paths(runtime, tmp_path)
    lora = _bound(runtime, paths, revisions={paths["a"]: PIN})
    snapshot = lora.fetch("a", PIN)

    with pytest.raises(ValueError, match="revision differs"):
        lora.load("a", OTHER_PIN, source=snapshot)


@pytest.mark.parametrize("pin", ["main", "A" * 40], ids=["branch", "uppercase"])
def test_construction_refuses_a_pin_that_is_not_an_immutable_commit(runtime, tmp_path, pin):
    with pytest.raises(ValueError, match="40-hex"):
        runtime.build({"a": str(tmp_path / "a")}, {str(tmp_path / "a"): pin}, 1)


@pytest.mark.parametrize(
    ("paths", "max_loaded"),
    [
        ({"a/b": "source"}, 1),
        ({"": "source"}, 1),
        ({"a": ""}, 1),
        ({"a": "b", "b": "c"}, 1),
        ({"a": "source"}, 0),
        ({"a": "source"}, True),
    ],
    ids=["unsafe-alias", "empty-alias", "empty-source", "alias-shadows-source", "zero-capacity", "bool-capacity"],
)
def test_construction_refuses_an_invalid_declaration(runtime, paths, max_loaded):
    # The runtimes word these refusals differently. The contract is the refusal itself.
    with pytest.raises(ValueError):  # noqa: PT011
        runtime.build(paths, None, max_loaded)


@pytest.mark.parametrize("value", [True, 0, "on", [1], {"rank": 2}], ids=["true", "number", "string", "list", "object"])
def test_an_unknown_active_config_field_is_refused(runtime, tmp_path, value):
    path = _adapter(runtime, tmp_path / "future", [runtime.module(0, "query")], future_feature=value)
    lora = _bound(runtime, {"future": path}, 1)

    with pytest.raises(ValueError, match="Unsupported LoRA configuration field 'future_feature'"):
        lora.fetch("future")


@pytest.mark.parametrize("name", ["/srv/private/lora", "token=secret", "a" * 65, "line\nbreak", ""])
def test_a_field_name_that_is_no_identifier_is_not_shown(runtime, tmp_path, name):
    path = _adapter(runtime, tmp_path / "future", [runtime.module(0, "query")], **{name: True})
    lora = _bound(runtime, {"future": path}, 1)

    with pytest.raises(LoraRefusedError) as refused:
        lora.fetch("future")

    assert str(refused.value) == "Unsupported LoRA configuration field"


@pytest.mark.parametrize("content", ["[]", "null", '{"peft_type": "NEW"}', "{}"])
def test_a_config_that_declares_no_lora_is_refused_for_good(runtime, tmp_path, content):
    path = _adapter(runtime, tmp_path / "wrong", [runtime.module(0, "query")])
    (Path(path) / "adapter_config.json").write_text(content)
    lora = _bound(runtime, {"wrong": path}, 1)

    with pytest.raises(ValueError) as failed:  # noqa: PT011 - the test asserts how the error is classified
        lora.fetch("wrong")
    assert permanent_lora_failure(failed.value) is not None


@pytest.mark.parametrize("value", [None, False, [], {}], ids=["null", "false", "empty-list", "empty-object"])
def test_an_unknown_inactive_config_field_is_tolerated(runtime, tmp_path, value):
    path = _adapter(runtime, tmp_path / "future", [runtime.module(0, "query")], future_feature=value)
    lora = _bound(runtime, {"future": path}, 1)

    assert lora.load("future") == _adapter_bytes(path)


@pytest.mark.parametrize("feature", ["use_dora", "use_rslora", "fan_in_fan_out"])
def test_an_unsupported_config_feature_is_refused(runtime, tmp_path, feature):
    path = _adapter(runtime, tmp_path / "feature", [runtime.module(0, "query")], **{feature: True})
    lora = _bound(runtime, {"feature": path}, 1)

    with pytest.raises(ValueError, match=f"does not support {feature}"):
        lora.fetch("feature")


def test_a_target_outside_the_encoder_is_refused(runtime, tmp_path):
    outside = next(
        name
        for name, module in runtime.model.named_modules()
        if type(module) is torch.nn.Linear and not name.startswith(runtime.layers)
    )
    path = _adapter(runtime, tmp_path / "outside", [outside])
    lora = _bound(runtime, {"outside": path}, 1)

    with pytest.raises(ValueError, match="must resolve only to the supported"):
        lora.fetch("outside")


def test_an_unbound_or_closed_runtime_refuses_the_lifecycle(runtime, tmp_path):
    paths = _paths(runtime, tmp_path)
    unbound = runtime.build(paths, None, 2)
    lora = _bound(runtime, paths)

    with pytest.raises(RuntimeError):
        unbound.fetch("a")
    lora.load("a")
    lora.close()
    for call in (lora.fetch, lora.load):
        with pytest.raises(RuntimeError):
            call("a")
