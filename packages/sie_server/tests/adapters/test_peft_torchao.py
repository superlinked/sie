from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import torchao as lora_torchao
from sie_server.adapters.peft_lora_mixin import tolerate_incompatible_torchao
from torch import nn


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.query(x)


def _refused() -> bool:
    msg = "Found an incompatible version of torchao. Found version 0.9.0, but only versions above 0.16.0 are supported"
    raise ImportError(msg)


def _attach() -> nn.Module:
    return get_peft_model(_Tiny(), LoraConfig(r=2, target_modules=["query"]))


def test_an_incompatible_torchao_fails_lora_attachment_without_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lora_torchao, "is_torchao_available", _refused)

    with pytest.raises(ImportError, match="incompatible version of torchao"):
        _attach()


def test_an_incompatible_torchao_counts_as_absent_for_lora_attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lora_torchao, "is_torchao_available", _refused)

    tolerate_incompatible_torchao()
    model = _attach()

    assert lora_torchao.is_torchao_available() is False
    assert model(torch.ones(1, 4)).shape == (1, 4)


def test_a_compatible_answer_passes_through_and_the_tolerance_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lora_torchao, "is_torchao_available", lambda: True)

    tolerate_incompatible_torchao()
    wrapped = lora_torchao.is_torchao_available
    tolerate_incompatible_torchao()

    assert lora_torchao.is_torchao_available is wrapped
    assert wrapped() is True
