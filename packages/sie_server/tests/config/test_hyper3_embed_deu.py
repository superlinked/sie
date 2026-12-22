"""Catalog identity and transformers5 routing for hyper3labs/hyper3-embed-deu."""

from pathlib import Path

from sie_sdk.bundle_utils import match_bundle_models
from sie_server.core.loader import load_model_configs, resolve_adapter_class

SERVER = Path(__file__).resolve().parents[2]
MODELS = SERVER / "models"
BUNDLES = SERVER / "bundles"
MODEL_ID = "hyper3labs/hyper3-embed-deu"


def test_descriptor_is_pinned_dense_text_encode() -> None:
    config = load_model_configs(MODELS)[MODEL_ID]
    assert config.sie_id == config.hf_id == MODEL_ID
    # The checkpoint's own code runs at load: moving this pin needs a review of it.
    assert config.hf_revision == "88b959f6b49424e5a3fd9fd5f776f52de5e0a037"
    assert config.max_sequence_length == 4096
    assert config.tasks.encode is not None
    assert config.tasks.encode.dense is not None
    assert config.tasks.encode.dense.dim == 1536
    assert config.tasks.encode.multivector is None
    assert resolve_adapter_class(config, MODELS).__name__ == "SentenceTransformerTF5DenseAdapter"
    assert config.resolve_profile("default").loadtime == {"trust_remote_code": True}


def test_prompts_come_from_the_checkpoint() -> None:
    """A template would put the prompt inside the pool, which the model excludes."""
    runtime = load_model_configs(MODELS)[MODEL_ID].resolve_profile("default").runtime
    assert not {"query_template", "doc_template", "default_instruction"} & set(runtime)


def test_only_the_transformers5_bundle_serves_it() -> None:
    serving = {path.stem for path in BUNDLES.glob("*.yaml") if MODEL_ID in match_bundle_models(path, MODELS)}
    assert serving == {"transformers5"}
