from pathlib import Path

import pytest
import yaml
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.bundle_requirements import resolve_bundle_requirements
from sie_server.core.loader import load_model_configs, resolve_adapter_class

SERVER_ROOT = Path(__file__).resolve().parents[2]
MODELS = SERVER_ROOT / "models"
BUNDLES = SERVER_ROOT / "bundles"
GLINER_ADAPTER = "sie_server.adapters.gliner2.entities:GLiNER2EntitiesAdapter"
PRIVACY_ADAPTER = "sie_server.adapters.privacy_filter.adapter:PrivacyFilterAdapter"


@pytest.mark.parametrize(
    ("model_id", "revision", "adapter_path", "capacity"),
    [
        ("fastino/gliner2.5-base-v1", "ca906247640776a07753514055be9726f9080ead", GLINER_ADAPTER, 4096),
        ("fastino/gliner2.5-small-v1", "7132dc4561c3f94563c6147e75ffa8ef34c4964a", GLINER_ADAPTER, 4096),
        ("fastino/gliner2.5-multi-v1", "2ca71aafb3446d9014e1c55c7ff51c9bc7209c47", GLINER_ADAPTER, 4096),
        ("fastino/gliner2-privacy-filter-PII-multi", "1cb4166094dc58fa8d836429f060d6c95f62b495", GLINER_ADAPTER, 4096),
        ("openai/privacy-filter", "7ffa9a043d54d1be65afb281eddf0ffbe629385b", PRIVACY_ADAPTER, 128000),
    ],
)
def test_native_entity_profiles_are_pinned_discoverable_and_bundle_routed(model_id, revision, adapter_path, capacity):
    catalog = load_model_configs(MODELS)
    config = catalog[model_id]
    assert config.hf_id == model_id
    assert config.hf_revision == revision
    assert config.max_sequence_length == capacity
    assert config.inputs.text is True
    assert config.tasks.extract is not None
    assert config.tasks.encode is None
    assert config.tasks.score is None
    assert config.resolve_profile("default").adapter_path == adapter_path
    assert resolve_adapter_class(config, MODELS).__name__ == adapter_path.split(":")[1]
    assert model_id in match_bundle_models(BUNDLES / "transformers5.yaml", MODELS)
    assert model_id not in match_bundle_models(BUNDLES / "default.yaml", MODELS)


def test_official_privacy_runtime_is_an_immutable_bundle_dependency():
    bundle = yaml.safe_load((BUNDLES / "transformers5.yaml").read_text())
    requirements = resolve_bundle_requirements(bundle["deps"])
    assert "opf @ git+https://github.com/openai/privacy-filter@f7f00ca7fb869683eb732c010299d901457f19c3" in requirements
    assert "gliner2==2.0.0" in requirements
    assert "tiktoken==0.12.0" in requirements
    assert "gliner2[local]" not in requirements


def test_existing_gliner2_routes_keep_their_adapter_and_default_dependency():
    catalog = load_model_configs(MODELS)
    for model_id in ("fastino/gliner2-base-v1", "fastino/gliner2-large-v1"):
        assert (
            catalog[model_id].resolve_profile("default").adapter_path
            == "sie_server.adapters.gliner2.adapter:GLiNER2Adapter"
        )
        assert model_id in match_bundle_models(BUNDLES / "default.yaml", MODELS)
    for model_id in ("fastino/GLiNER2.5-Decide", "fastino/GLiNER2.5-multi-Decide", "fastino/GLiNER2.5-Decide-1B"):
        assert (
            catalog[model_id].resolve_profile("default").adapter_path
            == "sie_server.adapters.gliner2.decide:GLiNER2DecideAdapter"
        )
    default = yaml.safe_load((BUNDLES / "default.yaml").read_text())
    assert default["deps"]["gliner2"] == ">=1.3.2,<=2.0.0"


@pytest.mark.parametrize("model_id", ["knowledgator/gliner-relex-large-v1.0", "Ihor/gliner-biomed-large-v1.0"])
def test_gliner_models_that_ship_their_tokenizer_pin_their_own_repository(model_id):
    config = load_model_configs(MODELS)[model_id]

    assert config.hf_tokenizer_dependencies == {config.hf_id: config.hf_revision}


DEBERTA_V3_SMALL = ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012")
DEBERTA_V3_BASE = ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3")
DEBERTA_V3_LARGE = ("microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f")
MDEBERTA_V3_BASE = ("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d")
BGE_SMALL_EN = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")


@pytest.mark.parametrize(
    ("model_id", "dependency"),
    [
        # Each pinned gliner_config.json names this backbone as model_name and
        # carries no encoder_config, so loading it reads the backbone repository.
        ("gliner-community/gliner_small-v2.5", DEBERTA_V3_SMALL),
        ("gliner-community/gliner_medium-v2.5", DEBERTA_V3_BASE),
        ("gliner-community/gliner_large-v2.5", DEBERTA_V3_LARGE),
        ("urchade/gliner_small-v2.1", DEBERTA_V3_SMALL),
        ("urchade/gliner_medium-v2.1", DEBERTA_V3_BASE),
        ("urchade/gliner_large-v2.1", DEBERTA_V3_LARGE),
        ("EmergentMethods/gliner_large_news-v2.1", DEBERTA_V3_LARGE),
        ("urchade/gliner_multi-v2.1", MDEBERTA_V3_BASE),
        ("urchade/gliner_multi_pii-v1", MDEBERTA_V3_BASE),
        ("numind/NuNER_Zero", DEBERTA_V3_LARGE),
        ("numind/NuNER_Zero-span", DEBERTA_V3_LARGE),
        # Bi-encoder checkpoints always load the labels tokenizer from the
        # gliner_config.json labels_encoder repository.
        ("knowledgator/modern-gliner-bi-base-v1.0", BGE_SMALL_EN),
        ("NeuML/gliner-bert-tiny", ("google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f")),
        # The checkpoint's remote modeling code loads its tokenizer from
        # text_config._name_or_path when the model is constructed.
        ("nvidia/NV-Embed-v2", ("nvidia/NV-Embed-v2", "3fa59658547db50a1e8e3346cf057fd0c77ed6ef")),
    ],
)
def test_models_declare_the_repository_their_load_reads_tokenizer_assets_from(model_id, dependency):
    repository, revision = dependency
    assert load_model_configs(MODELS)[model_id].hf_tokenizer_dependencies.get(repository) == revision
