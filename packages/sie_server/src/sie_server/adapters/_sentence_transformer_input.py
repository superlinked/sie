"""Text inputs for Sentence Transformers models that accept several kinds of input."""

from __future__ import annotations

from typing import Any

from sentence_transformers.base.modules import Router, Transformer

_MEDIA = frozenset({"image", "video", "audio"})


def read_strings_as_text(model: Any) -> None:
    """Make every ``Transformer`` of a loaded model, in every route, read a string as text.

    Pictures arrive as decoded images, which keep their kind.
    """
    for module in model.modules():
        if isinstance(module, Transformer):
            module.input_formatter.supported_modalities = ["text"]


def text_input(model: Any, text: str, *, task: str | None = None) -> str | dict[str, str]:
    """``text`` in the library's named form, where the module that reads it for ``task`` takes that form."""
    if _MEDIA.isdisjoint(model.modalities):
        return text
    module = model[0]
    if isinstance(module, Router):
        module = module.sub_modules[module._resolve_route(task=task, modality="text")][0]
    return {"text": text} if isinstance(module, Transformer) else text


def text_pairs(model: Any, pairs: list[tuple[str, str]]) -> list[tuple[Any, Any]]:
    """``pairs`` in the named form, for a reranker that renders a pair as messages with typed parts."""
    module = model[0]
    if (
        not isinstance(module, Transformer)
        or "message" not in module.modalities
        or module.input_formatter.message_format == "flat"
    ):
        return pairs
    return [({"text": query}, {"text": document}) for query, document in pairs]
