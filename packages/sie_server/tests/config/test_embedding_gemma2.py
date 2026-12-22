"""Catalog identity and transformers5 routing for google/embeddinggemma-2."""

from pathlib import Path

import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.core.loader import load_model_configs, resolve_adapter_class

SERVER = Path(__file__).resolve().parents[2]
MODELS = SERVER / "models"
BUNDLES = SERVER / "bundles"
MODEL_ID = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
MODULE = "sie_server.adapters.pytorch_embedding_tf5.adapter"
# Model card and config_sentence_transformers.json. Trailing spaces are part of
# the published prompts, and the prompts are kept inside the mean pool.
QUERY_TEMPLATE = "task: search result | query: {text}"
DOCUMENT_TEMPLATE = "title: none | text: {text}"


def test_embeddinggemma2_descriptor_is_pinned_text_encode() -> None:
    config = load_model_configs(MODELS)[MODEL_ID]
    assert config.sie_id == config.hf_id == MODEL_ID
    assert config.hf_revision == REVISION
    assert config.inputs.text
    assert not config.inputs.image
    assert not config.inputs.audio
    assert not config.inputs.video
    assert config.max_sequence_length == 8192
    assert config.tasks.encode is not None
    assert config.tasks.encode.dense is not None
    assert config.tasks.encode.dense.dim == 768
    assert config.tasks.score is None
    assert config.tasks.extract is None
    profile = config.resolve_profile("default")
    assert profile.compute_precision == "bfloat16"
    assert profile.max_batch_tokens == 16384
    assert profile.adapter_path == f"{MODULE}:PyTorchEmbeddingTF5Adapter"
    assert resolve_adapter_class(config, MODELS).__name__ == "PyTorchEmbeddingTF5Adapter"
    assert dict(profile.loadtime) == {
        "pooling": "mean",
        # The card's text-only deployment: the image and audio towers are not loaded.
        "config_overrides": {"vision_config": None, "audio_config": None},
        "dense_dim_field": "text_config.embedding_dim",
        "matryoshka_dims": [128, 256, 512, 768],
        # The card reports NaN activations in float16.
        "float16_overflows": True,
    }
    assert dict(profile.runtime) == {
        "normalize": True,
        "pooling": "mean",
        "query_template": QUERY_TEMPLATE,
        "doc_template": DOCUMENT_TEMPLATE,
    }


def test_embeddinggemma2_is_served_only_from_the_transformers5_bundle() -> None:
    bundle = yaml.safe_load((BUNDLES / "transformers5.yaml").read_text())
    assert MODULE in bundle["adapters"]
    # Every transformers release the bundle admits ships EmbeddingGemma2Model.
    spec = SpecifierSet(bundle["deps"]["transformers"])
    assert Version("5.19.0") in spec
    assert Version("5.18.1") not in spec
    assert Version("4.57.6") not in spec
    assert MODEL_ID in match_bundle_models(BUNDLES / "transformers5.yaml", MODELS)

    default = yaml.safe_load((BUNDLES / "default.yaml").read_text())
    assert MODULE not in default["adapters"]
    assert default["deps"]["transformers"] == "==4.57.6"
    assert MODEL_ID not in match_bundle_models(BUNDLES / "default.yaml", MODELS)

    for bundle_path in sorted(BUNDLES.glob("*.yaml")):
        if bundle_path.name == "transformers5.yaml":
            continue
        assert MODEL_ID not in match_bundle_models(bundle_path, MODELS)
