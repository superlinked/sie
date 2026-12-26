"""Every component must work in a pipeline: connect to others, and keep its settings when the pipeline is saved."""

from typing import Any

import pytest
import sie_haystack
from haystack import Pipeline

_COMMON = {
    "base_url": "https://sie.example.com",
    "model": "my/model",
    "gpu": "l4",
    "options": {"normalize": False},
    "timeout_s": 5.0,
}

_EXTRA: dict[str, dict[str, Any]] = {
    "SIETextEmbedder": {},
    "SIEDocumentEmbedder": {"meta_fields_to_embed": ["title"]},
    "SIESparseTextEmbedder": {},
    "SIESparseDocumentEmbedder": {"meta_fields_to_embed": ["title"]},
    "SIEImageEmbedder": {},
    "SIEMultivectorTextEmbedder": {},
    "SIEMultivectorDocumentEmbedder": {"meta_fields_to_embed": ["title"]},
    "SIERanker": {"top_k": 3},
    "SIEExtractor": {"labels": ["city"]},
}


@pytest.mark.parametrize("name", _EXTRA)
def test_component_declares_its_inputs_as_types(name: str) -> None:
    """Haystack before 2.24 connects nothing to an input whose annotation is a string."""
    annotations = getattr(sie_haystack, name).run.__annotations__

    assert [text for text in annotations.values() if isinstance(text, str)] == []


@pytest.mark.parametrize(("name", "extra"), _EXTRA.items())
def test_component_keeps_its_settings_when_saved(name: str, extra: dict[str, Any]) -> None:
    settings = {**_COMMON, **extra}
    pipeline = Pipeline()
    pipeline.add_component("component", getattr(sie_haystack, name)(**settings))

    assert pipeline.to_dict()["components"]["component"]["init_parameters"] == settings


def test_an_extractor_takes_the_entities_of_another() -> None:
    pipeline = Pipeline()
    pipeline.add_component("entities", sie_haystack.SIEExtractor(labels=["city"]))
    pipeline.add_component("relations", sie_haystack.SIEExtractor(labels=["located in"]))

    pipeline.connect("entities.entities", "relations.entities")
