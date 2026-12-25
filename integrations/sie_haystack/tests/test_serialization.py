"""A saved pipeline must load with the settings each component was created with."""

from __future__ import annotations

from typing import Any

import pytest
import sie_haystack
from haystack.core.serialization import component_to_dict

_COMMON = {
    "base_url": "https://sie.example.com",
    "model": "my/model",
    "gpu": "l4",
    "options": {"normalize": False},
    "timeout_s": 5.0,
}


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("SIETextEmbedder", {}),
        ("SIEDocumentEmbedder", {"meta_fields_to_embed": ["title"]}),
        ("SIESparseTextEmbedder", {}),
        ("SIESparseDocumentEmbedder", {"meta_fields_to_embed": ["title"]}),
        ("SIEImageEmbedder", {}),
        ("SIEMultivectorTextEmbedder", {}),
        ("SIEMultivectorDocumentEmbedder", {"meta_fields_to_embed": ["title"]}),
        ("SIERanker", {"top_k": 3}),
        ("SIEExtractor", {"labels": ["city"]}),
    ],
)
def test_component_keeps_its_settings_when_saved(name: str, extra: dict[str, Any]) -> None:
    settings = {**_COMMON, **extra}
    component = getattr(sie_haystack, name)(**settings)

    assert component_to_dict(component, "component")["init_parameters"] == settings
