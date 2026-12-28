"""Decision families stay pinned, text-only and confined to their runtime bundle."""

from pathlib import Path

import pytest
import yaml
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.api.systemone import _is_decision_model
from sie_server.config.model import ModelConfig

SERVER = Path(__file__).resolve().parents[2]
MODELS = (
    ("vllm-sr/d3-ultra", "37fee01926f3de396620e794201b074fb427ac2d", "transformers5"),
    ("vllm-sr/d3-mini", "df99bf4ca4418bc6908ee68e9b7479af1f3b8800", "transformers5"),
    ("baselabs/elephant-1", "14537f08b0374edf9867ed0a4d2bd8df59e0400c", "transformers5"),
    ("baselabs/joey-1", "9efbe485efbed9598dfca5294cbbe8da00e21908", "transformers5"),
    ("baselabs/mammoth-1", "9d1962f193e48a68cf0f3598dc7fb4462fd23ad9", "transformers5"),
    ("Cloudflare/clef-flash", "22b75507981345858dd152fbd9a6f8c0c4068b0a", "transformers5"),
    ("perplexity-ai/pplx-decider-v1.2", "cce0f3f80033e9d89d80831d5281fd72124aacce", "transformers5"),
    ("perplexity-ai/pplx-decider-v1.3", "1e8da83870a39a7213293b152d895c69ca8182e1", "transformers5"),
    ("perplexity-ai/pplx-decider-flash-v1.3", "3df8d577c17facbdc995536bfb65785f1582a1e6", "transformers5"),
    ("PelaAI/KnowLine-4B-Gen5.5", "890ecc3765a16c8e22b884807e19827fa695eb9a", "sglang-cu130"),
    ("PelaAI/KnowLine-31B-Gen1", "a45b64060e1d6928e7e20bdffd2c482e4ebf7de6", "sglang-cu130"),
    ("PelaAI/KnowLine-31B-Gen2", "fd99a9ed2255d8a67dd47a44cc429e638f611593", "sglang-cu130"),
    ("superlinked/policy-vector-v3", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "transformers5"),
)
# Models whose weights are an adapter on another model's checkpoint.
BASES = {"superlinked/policy-vector-v3": "Qwen/Qwen3.5-9B"}


@pytest.mark.parametrize(("name", "revision", "bundle_name"), MODELS)
def test_decision_family_contract_and_bundle_routing(name, revision, bundle_name):
    path = SERVER / "models" / f"{name.replace('/', '__')}.yaml"
    config = ModelConfig.model_validate(yaml.safe_load(path.read_text()))
    assert config.hf_revision == revision
    assert (config.sie_id, config.hf_id) == (name, BASES.get(name, name))
    assert config.inputs.text is True
    assert config.inputs.image is config.inputs.audio is config.inputs.video is False
    assert config.tasks.extract is not None
    assert config.tasks.encode is config.tasks.score is config.tasks.generate is None
    assert _is_decision_model(config)
    for bundle in (SERVER / "bundles").glob("*.yaml"):
        assert (name in match_bundle_models(bundle, SERVER / "models")) == (bundle.stem == bundle_name)


def test_cuda13_decisions_reuse_the_bundle_in_a_separate_worker_pool():
    bundle = SERVER / "bundles/sglang-cu130.yaml"
    decisions = {name for name, _, runtime in MODELS if runtime == "sglang-cu130"}
    assert set(match_bundle_models(bundle, SERVER / "models", pool_name="decision")) == decisions
    assert not decisions.intersection(match_bundle_models(bundle, SERVER / "models", pool_name="default"))
