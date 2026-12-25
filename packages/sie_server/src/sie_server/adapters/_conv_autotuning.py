"""Convolutions that skip cuDNN autotuning, for models that would pay for it again and again.

The server sets ``torch.backends.cudnn.benchmark`` for the whole process. cuDNN
then times its candidate algorithms the first time a thread runs a convolution
on an input shape, and torch keeps the winner for that thread and shape. That
pays off for a model that sees few shapes on one long-lived thread. It does not
for a model whose shapes keep changing, or one that runs on new threads.

``skip_conv_autotuning`` passes the flag per call instead, which leaves the
process setting, and every other model sharing the process, untouched.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

#: Values ``torch._C._get_fp32_precision_getter`` returns.
_FP32_PRECISIONS = frozenset({"none", "ieee", "tf32"})

logger = logging.getLogger(__name__)


def _convolution(
    module: nn.Conv1d | nn.Conv2d | nn.ConvTranspose1d,
    input_: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    padding: tuple[int, ...],
    *,
    transposed: bool,
    output_padding: list[int],
) -> torch.Tensor:
    """The convolution ``torch.nn.functional`` would run, with cuDNN's autotuner off for this call only.

    The other cuDNN settings are read the way ``torch.nn.functional`` reads them.
    CPU autocast has no rule for this operation, so there the input must already
    have the dtype of the weight.
    """
    return torch._convolution(
        input_,
        weight,
        bias,
        list(module.stride),
        list(padding),
        list(module.dilation),
        transposed,
        output_padding,
        module.groups,
        False,  # benchmark
        torch.backends.cudnn.deterministic or torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.enabled,
        cudnn_conv_allows_tf32(),
    )


def cudnn_conv_allows_tf32() -> bool:
    """Whether cuDNN convolutions may use TF32, as ``torch.nn.functional`` decides it.

    A precision of ``"none"`` inherits from the level above it: the convolution
    setting, then cuDNN's, then the generic one. The legacy
    ``torch.backends.cudnn.allow_tf32`` writes the convolution setting, and its
    getter refuses to answer when convolution and RNN settings differ, so it is
    not read here.
    """
    for backend, op in (("cuda", "conv"), ("cuda", "all"), ("generic", "all")):
        precision = torch._C._get_fp32_precision_getter(backend, op)
        if precision != "none":
            return precision == "tf32"
    return False


def per_call_benchmark_supported() -> bool:
    """Whether this torch build has the private functions the per-call path calls.

    ``torch._convolution`` and ``torch._C._get_fp32_precision_getter`` are not
    public API and can change or disappear in a torch release. One tiny CPU
    convolution through the same call checks that both still exist and take the
    arguments used here; if not, a model keeps torch's own convolutions.
    """
    try:
        for backend, op in (("cuda", "conv"), ("cuda", "all"), ("generic", "all")):
            if torch._C._get_fp32_precision_getter(backend, op) not in _FP32_PRECISIONS:
                return False
        x = torch.arange(6.0).reshape(1, 1, 6)
        weight = torch.tensor([[[1.0, -2.0, 3.0]]])
        bias = torch.tensor([0.5])
        with torch.no_grad():
            got = torch._convolution(
                x, weight, bias, [1], [1], [1], False, [0], 1, False, False, True, cudnn_conv_allows_tf32()
            )
            want = F.conv1d(x, weight, bias, padding=1)
        return got.shape == want.shape and bool(torch.allclose(got, want))
    except (AttributeError, TypeError, RuntimeError):  # removed, or arguments no longer accepted
        return False


#: Checked once at import, so a torch upgrade that changes the private API makes
#: a model fall back to torch's convolutions instead of failing at inference.
_PER_CALL_BENCHMARK = per_call_benchmark_supported()


class _Conv1dNoAutotune(nn.Conv1d):
    def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        padding = self.padding
        if self.padding_mode != "zeros" or isinstance(padding, str) or input.dim() != 3:
            return super()._conv_forward(input, weight, bias)
        return _convolution(self, input, weight, bias, padding, transposed=False, output_padding=[0])


class _Conv2dNoAutotune(nn.Conv2d):
    def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        padding = self.padding
        if self.padding_mode != "zeros" or isinstance(padding, str) or input.dim() != 4:
            return super()._conv_forward(input, weight, bias)
        return _convolution(self, input, weight, bias, padding, transposed=False, output_padding=[0, 0])


class _ConvTranspose1dNoAutotune(nn.ConvTranspose1d):
    def forward(self, input: torch.Tensor, output_size: list[int] | None = None) -> torch.Tensor:
        padding = self.padding
        if self.padding_mode != "zeros" or isinstance(padding, str) or input.dim() != 3:
            return super().forward(input, output_size)
        output_padding = self._output_padding(
            input, output_size, list(self.stride), list(padding), list(self.kernel_size), 1, list(self.dilation)
        )
        return _convolution(
            self, input, self.weight, self.bias, padding, transposed=True, output_padding=list(output_padding)
        )


_NO_AUTOTUNE: dict[type[nn.Module], type[nn.Module]] = {
    nn.Conv1d: _Conv1dNoAutotune,
    nn.Conv2d: _Conv2dNoAutotune,
    nn.ConvTranspose1d: _ConvTranspose1dNoAutotune,
}


def skip_conv_autotuning(model: nn.Module) -> int:
    """Run ``model`` without cuDNN autotuning; returns how many convolutions were switched.

    Switches ``Conv1d``, ``Conv2d`` and ``ConvTranspose1d`` layers, not subclasses
    of them or other kinds, which go on following the process setting.

    Only the layers' forward changes: parameters, buffers, hooks (weight
    normalization) and state-dict names stay as they are. If this torch build
    lacks the private functions the per-call path needs, nothing is switched.
    """
    if not _PER_CALL_BENCHMARK:
        logger.warning(
            "torch._convolution or torch._C._get_fp32_precision_getter is missing or changed in torch %s; "
            "%s keeps torch's convolutions, so cuDNN autotunes each new input shape",
            torch.__version__,
            type(model).__name__,
        )
        return 0
    switched = 0
    for module in model.modules():
        replacement = _NO_AUTOTUNE.get(type(module))
        if replacement is not None:
            module.__class__ = replacement
            switched += 1
    return switched
