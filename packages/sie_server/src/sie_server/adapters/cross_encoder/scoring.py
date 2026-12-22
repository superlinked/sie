"""The score transform of a causal yes/no reranker's CrossEncoder fallback.

Off CUDA, ``Qwen2FlashCrossEncoderAdapter`` falls back to ``CrossEncoderAdapter``.
The checkpoint's ``LogitScore`` module gives ``yes - no``, and the activation
chosen here turns that into the score the flash adapter's ``score_mode`` gives.
"""

import torch
from sentence_transformers.cross_encoder.modules.logit_score import LogitScore

# sigmoid(yes - no) is softmax([no, yes])[yes], the ``log_softmax`` score.
_CAUSAL_SCORE_ACTIVATIONS: dict[str, type[torch.nn.Module]] = {
    "logit_diff": torch.nn.Identity,
    "log_softmax": torch.nn.Sigmoid,
}


def causal_score_activation(score_mode: str) -> torch.nn.Module:
    """The activation over ``yes - no`` that gives the flash adapter's score for ``score_mode``."""
    if score_mode not in _CAUSAL_SCORE_ACTIVATIONS:
        msg = f"score_mode must be one of {sorted(_CAUSAL_SCORE_ACTIVATIONS)}, got {score_mode!r}"
        raise ValueError(msg)
    return _CAUSAL_SCORE_ACTIVATIONS[score_mode]()


def check_causal_scorer(model: torch.nn.Sequential) -> None:
    """Refuse a checkpoint whose last module is not a ``LogitScore`` over a yes and a no token."""
    scorer = model[-1]
    if not isinstance(scorer, LogitScore) or scorer.false_token_id is None:
        msg = "A score_mode needs a checkpoint that ends in a LogitScore module over a yes and a no token"
        raise ValueError(msg)
