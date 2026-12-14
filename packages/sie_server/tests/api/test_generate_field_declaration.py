"""The generation route accepts the fields its request model declares, plus a named exception set."""

from __future__ import annotations

from sie_server.api.generate import _SUPPORTED_FIELDS, _UNDOCUMENTED_FIELDS
from sie_server.types.openapi import GenerateRequestModel


def test_accepted_fields_are_the_model_fields_plus_the_undocumented_ones() -> None:
    assert frozenset(GenerateRequestModel.model_fields) | _UNDOCUMENTED_FIELDS == _SUPPORTED_FIELDS


def test_undocumented_fields_are_named_and_absent_from_the_model() -> None:
    assert {"lora_adapter"} == _UNDOCUMENTED_FIELDS
    assert not _UNDOCUMENTED_FIELDS & set(GenerateRequestModel.model_fields)
