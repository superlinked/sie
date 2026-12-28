"""Kokoro-82M acoustic model: phonemes and a voice embedding in, 24 kHz audio out.

Adapted from ``kokoro/model.py`` of kokoro 0.9.4 (https://github.com/hexgrad/kokoro,
Apache-2.0). See ``NOTICE`` in this directory. Changes: config and weights are read
from local paths only (no Hub download), inference only, type annotations, the
ONNX wrapper removed, and convolutions that skip cuDNN autotuning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AlbertConfig

from sie_server.adapters._conv_autotuning import skip_conv_autotuning
from sie_server.adapters.kokoro.istftnet import Decoder
from sie_server.adapters.kokoro.modules import CustomAlbert, ProsodyPredictor, TextEncoder

_MODULE_PREFIX = "module."
#: Components a Kokoro checkpoint must hold, one state dict each.
_COMPONENTS = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")
#: The released checkpoint does not store the affine parameters of the instance
#: norms inside its adaptive normalization layers; they keep their constructor values.
_UNSAVED_SUFFIXES = (".norm.weight", ".norm.bias")


class KModel(nn.Module):
    """Language-blind Kokoro synthesizer; one phoneme sequence per forward pass."""

    def __init__(self, config: str | Path | dict[str, Any], model: str | Path) -> None:
        super().__init__()
        if not isinstance(config, dict):
            with Path(config).open(encoding="utf-8") as reader:
                config = json.load(reader)
        self.vocab: dict[str, int] = config["vocab"]
        self.bert = CustomAlbert(AlbertConfig(vocab_size=config["n_token"], **config["plbert"]))
        self.bert_encoder = nn.Linear(self.bert.config.hidden_size, config["hidden_dim"])
        self.context_length: int = self.bert.config.max_position_embeddings
        self.predictor = ProsodyPredictor(
            style_dim=config["style_dim"],
            d_hid=config["hidden_dim"],
            nlayers=config["n_layer"],
            max_dur=config["max_dur"],
            dropout=config["dropout"],
        )
        self.text_encoder = TextEncoder(
            channels=config["hidden_dim"],
            kernel_size=config["text_encoder_kernel_size"],
            depth=config["n_layer"],
            n_symbols=config["n_token"],
        )
        self.decoder = Decoder(
            dim_in=config["hidden_dim"], style_dim=config["style_dim"], dim_out=config["n_mels"], **config["istftnet"]
        )
        self._load_checkpoint(model)
        # A sequence's length follows its text, so nearly every new text is a new shape.
        skip_conv_autotuning(self)

    def _load_checkpoint(self, model: str | Path) -> None:
        """Load every component's weights, refusing a checkpoint that does not fit the model."""
        checkpoint = torch.load(str(model), map_location="cpu", weights_only=True)
        absent = [key for key in _COMPONENTS if key not in checkpoint]
        if absent:
            msg = f"Kokoro checkpoint is missing components {absent}"
            raise ValueError(msg)
        for key, state_dict in checkpoint.items():
            module = getattr(self, key, None)
            if not isinstance(module, nn.Module):
                msg = f"Kokoro checkpoint has an unknown component {key!r}"
                raise ValueError(msg)
            try:
                module.load_state_dict(state_dict)
            except RuntimeError:
                # The released checkpoint stores DataParallel names ("module." prefix).
                stripped = {k.removeprefix(_MODULE_PREFIX): v for k, v in state_dict.items()}
                result = module.load_state_dict(stripped, strict=False)
                missing = [name for name in result.missing_keys if not name.endswith(_UNSAVED_SUFFIXES)]
                if missing or result.unexpected_keys:
                    msg = (
                        f"Kokoro checkpoint component {key!r} does not match the model: "
                        f"missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
                    )
                    raise ValueError(msg) from None

    @property
    def device(self) -> torch.device:
        return self.bert.device

    @torch.no_grad()
    def forward_with_tokens(
        self, input_ids: torch.Tensor, ref_s: torch.Tensor, speed: float = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_lengths = torch.full(
            (input_ids.shape[0],), input_ids.shape[-1], device=input_ids.device, dtype=torch.long
        )
        text_mask = (
            torch.arange(int(input_lengths.max()))
            .unsqueeze(0)
            .expand(input_lengths.shape[0], -1)
            .type_as(input_lengths)
        )
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(self.device)
        bert_dur = self.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = self.predictor.lstm(d)
        duration = self.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(dim=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=self.device), pred_dur)
        pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=self.device)
        pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
        pred_aln_trg = pred_aln_trg.unsqueeze(0).to(self.device)
        en = d.transpose(-1, -2) @ pred_aln_trg
        f0_pred, n_pred = self.predictor.F0Ntrain(en, s)
        t_en = self.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        audio = self.decoder(asr, f0_pred, n_pred, ref_s[:, :128]).squeeze()
        return audio, pred_dur

    def forward(self, phonemes: str, ref_s: torch.Tensor, speed: float = 1) -> torch.Tensor:
        """Audio for one phoneme string; characters outside the vocabulary are skipped."""
        input_ids = [self.vocab[p] for p in phonemes if p in self.vocab]
        if len(input_ids) + 2 > self.context_length:
            msg = f"{len(input_ids) + 2} phoneme ids exceed the context length {self.context_length}"
            raise ValueError(msg)
        ids = torch.LongTensor([[0, *input_ids, 0]]).to(self.device)
        audio, _ = self.forward_with_tokens(ids, ref_s.to(self.device), speed)
        return audio.squeeze().cpu()
