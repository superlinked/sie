"""sie-config stamps each model with the question surfaces of its adapter classes, read from the manifest beside the bundles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from sie_config.model_registry import ModelRegistry

BUNDLES_DIR = Path(__file__).resolve().parents[2] / "sie_server" / "bundles"
FIXTURE = json.loads((Path(__file__).resolve().parents[2] / "wire-fixtures" / "adapter_surfaces.json").read_text())
CLASSIFIER = "sie_server.adapters.sequence_classification.adapter:SequenceClassificationAdapter"
DECIDER = "sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter"


def _model(models_dir: Path, sie_id: str, profiles: dict[str, dict]) -> None:
    config = {"sie_id": sie_id, "profiles": profiles}
    (models_dir / f"{sie_id.replace('/', '__')}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def test_a_model_is_stamped_with_the_shipped_surfaces_of_the_classes_its_profiles_name(tmp_path: Path) -> None:
    _model(
        tmp_path,
        "acme/clauses",
        {
            "default": {"adapter_path": CLASSIFIER, "max_batch_tokens": 4096},
            "longer": {"extends": "default", "max_batch_tokens": 8192},
            "open": {"adapter_path": DECIDER, "max_batch_tokens": 4096},
        },
    )
    _model(tmp_path, "acme/embedder", {"default": {"adapter_path": "sie_server.adapters.bert_flash:BertFlashAdapter"}})
    # A custom class in a bundled module is not in the manifest, so it answers no question surface.
    _model(tmp_path, "acme/custom", {"default": {"adapter_path": "sie_server.adapters.gliner2.decide:CustomAdapter"}})

    registry = ModelRegistry(BUNDLES_DIR, tmp_path)

    assert registry.get_model_surfaces("acme/clauses") == {
        DECIDER: ["decisions"],
        CLASSIFIER: ["decisions", "fixed_questions"],
    }
    assert registry.get_model_surfaces("acme/embedder") == {}
    assert registry.get_model_surfaces("acme/custom") == {}
    assert registry.get_model_surfaces("acme/absent") == {}


def test_a_model_is_stamped_as_the_shared_fixture_says(tmp_path: Path) -> None:
    bundles, models = tmp_path / "bundles", tmp_path / "models"
    bundles.mkdir()
    models.mkdir()
    (bundles / "default.yaml").write_text("name: default\nadapters:\n  - sie_server.adapters.bert_flash\n")
    (bundles / "adapter_surfaces.json").write_text(json.dumps(FIXTURE["manifest"]))
    for case in FIXTURE["models"]:
        config = case["model_config"]
        _model(models, config["sie_id"], config["profiles"])

    registry = ModelRegistry(bundles, models)

    for case in FIXTURE["models"]:
        assert registry.get_model_surfaces(case["model_config"]["sie_id"]) == case["surfaces"], case["name"]
    # sha256 of the fixture's `adapters` object, compact and key-sorted.
    assert (
        registry.compute_adapter_surfaces_hash() == "d88734a0fedc21d1b91a1884da8fa4dc56c8565c0bc769c203ecaae986b6c4de"
    )


@pytest.mark.parametrize("manifest", [None, "{not json", '{"adapters": {"a:B": "decisions"}}', "[]"])
def test_without_a_readable_manifest_models_carry_no_surfaces(tmp_path: Path, manifest: str | None) -> None:
    bundles, models = tmp_path / "bundles", tmp_path / "models"
    bundles.mkdir()
    models.mkdir()
    (bundles / "default.yaml").write_text("name: default\nadapters:\n  - sie_server.adapters.gliner2.decide\n")
    if manifest is not None:
        (bundles / "adapter_surfaces.json").write_text(manifest)
    _model(models, "acme/decider", {"default": {"adapter_path": DECIDER}})

    registry = ModelRegistry(bundles, models)

    assert registry.list_bundles() == ["default"]
    # None is sent as null, and each gateway then uses its compiled-in manifest.
    assert registry.get_model_surfaces("acme/decider") is None
    assert registry.compute_adapter_surfaces_hash() == "compiled-fallback"


def test_a_manifest_the_process_cannot_reach_falls_back_without_failing_the_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundles, models = tmp_path / "bundles", tmp_path / "models"
    bundles.mkdir()
    models.mkdir()
    (bundles / "default.yaml").write_text("name: default\nadapters:\n  - sie_server.adapters.gliner2.decide\n")
    (bundles / "adapter_surfaces.json").write_text(json.dumps({"adapters": {DECIDER: ["decisions"]}}))
    _model(models, "acme/decider", {"default": {"adapter_path": DECIDER}})

    def denied(original):  # Every call on the manifest path fails as EACCES would.
        def call(self: Path, *args, **kwargs):
            if self.name == "adapter_surfaces.json":
                raise PermissionError(13, "Permission denied", str(self))
            return original(self, *args, **kwargs)

        return call

    for method in ("exists", "read_text"):
        monkeypatch.setattr(Path, method, denied(getattr(Path, method)))

    registry = ModelRegistry(bundles, models)

    assert registry.list_bundles() == ["default"]
    assert registry.get_model_surfaces("acme/decider") is None
    assert registry.compute_adapter_surfaces_hash() == "compiled-fallback"


def test_the_manifest_hash_follows_its_content(tmp_path: Path) -> None:
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    hashes = []
    for content in ['{"adapters": {"a:B": ["decisions"]}}', '{"adapters": {"a:B": ["decisions", "fixed_questions"]}}']:
        (bundles / "adapter_surfaces.json").write_text(content)
        hashes.append(ModelRegistry(bundles, tmp_path).compute_adapter_surfaces_hash())
    assert all(hashes)
    assert hashes[0] != hashes[1]


def test_a_restart_that_loads_a_manifest_changes_the_hash(tmp_path: Path) -> None:
    bundles = tmp_path / "bundles"
    bundles.mkdir()
    (bundles / "default.yaml").write_text("name: default\nadapters:\n  - sie_server.adapters.gliner2.decide\n")
    without = ModelRegistry(bundles, tmp_path).compute_adapter_surfaces_hash()
    (bundles / "adapter_surfaces.json").write_text(json.dumps({"adapters": {DECIDER: ["decisions"]}}))
    with_manifest = ModelRegistry(bundles, tmp_path).compute_adapter_surfaces_hash()

    # A gateway skips an empty hash, so the state without a manifest must have one it can outgrow.
    assert without == "compiled-fallback"
    assert with_manifest not in {"", without}
