"""Convolutions switched away from cuDNN autotuning, Kokoro's among them, leave the process setting alone."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from sie_server.adapters import _conv_autotuning as conv_autotuning
from sie_server.adapters._conv_autotuning import cudnn_conv_allows_tf32, skip_conv_autotuning
from sie_server.adapters.kokoro import model as kokoro_model
from sie_server.adapters.kokoro.istftnet import AdainResBlk1d
from sie_server.adapters.kokoro.model import KModel
from torch import nn
from torch.nn.utils import weight_norm


@pytest.fixture(autouse=True)
def _restore_cudnn_flags() -> Iterator[None]:
    benchmark = torch.backends.cudnn.benchmark
    legacy_tf32 = torch.backends.cudnn.allow_tf32
    conv = torch.backends.cudnn.conv.fp32_precision
    rnn = torch.backends.cudnn.rnn.fp32_precision
    yield
    torch.backends.cudnn.benchmark = benchmark
    # The legacy flag is stored apart from the precision settings; restore it
    # first, or a later read of it (and ``cudnn.flags()``) raises.
    torch.backends.cudnn.allow_tf32 = legacy_tf32
    torch.backends.cudnn.conv.fp32_precision = conv
    torch.backends.cudnn.rnn.fp32_precision = rnn


@pytest.fixture
def convolution_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []
    real = torch._convolution

    def recording(*args: Any) -> torch.Tensor:
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(torch, "_convolution", recording)
    return calls


def _layers() -> nn.ModuleDict:
    torch.manual_seed(0)
    return nn.ModuleDict(
        {
            "plain": nn.Conv1d(4, 6, 5, padding=2),
            "dilated": weight_norm(nn.Conv1d(6, 6, 3, dilation=3, padding=3)),
            "strided": weight_norm(nn.Conv1d(1, 1, 3, stride=2, padding=1)),
            "no_bias": nn.Conv1d(6, 3, 1, bias=False),
            "transposed": weight_norm(
                nn.ConvTranspose1d(6, 6, kernel_size=3, stride=2, groups=6, padding=1, output_padding=1)
            ),
            "upsample": weight_norm(nn.ConvTranspose1d(6, 4, 20, 10, padding=5)),
            "image": nn.Conv2d(3, 4, 3, stride=2, padding=(1, 2)),
            "image_grouped": nn.Conv2d(4, 4, 3, padding=2, dilation=2, groups=4, bias=False),
        }
    )


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    return {
        "plain": torch.randn(1, 4, 37),
        "dilated": torch.randn(1, 6, 37),
        "strided": torch.randn(1, 1, 41),
        "no_bias": torch.randn(1, 6, 29),
        "transposed": torch.randn(1, 6, 23),
        "upsample": torch.randn(1, 6, 17),
        "image": torch.randn(2, 3, 19, 13),
        "image_grouped": torch.randn(1, 4, 9, 11),
    }


def test_switched_layers_compute_the_same_output_as_torch() -> None:
    reference, switched = _layers(), _layers()
    assert skip_conv_autotuning(switched) == 8
    with torch.inference_mode():
        for name, x in _inputs().items():
            torch.testing.assert_close(switched[name](x), reference[name](x), rtol=0, atol=0)


def test_switch_keeps_parameters_hooks_and_state_dict_names() -> None:
    layers = _layers()
    names = list(layers.state_dict())
    skip_conv_autotuning(layers)
    assert list(layers.state_dict()) == names
    assert {"weight_g", "weight_v"} <= set(dict(layers["dilated"].named_parameters()))
    assert layers["dilated"]._forward_pre_hooks
    assert isinstance(layers["plain"], nn.Conv1d)
    assert isinstance(layers["upsample"], nn.ConvTranspose1d)


def test_every_call_turns_the_autotuner_off_and_leaves_the_process_setting_on(
    convolution_calls: list[tuple[Any, ...]],
) -> None:
    torch.backends.cudnn.benchmark = True
    layers = _layers()
    skip_conv_autotuning(layers)
    with torch.inference_mode():
        for name, x in _inputs().items():
            layers[name](x)
    assert len(convolution_calls) == 8
    # Positional arguments of aten::_convolution: ... transposed, output_padding,
    # groups, benchmark, deterministic, cudnn_enabled, allow_tf32.
    assert [call[9] for call in convolution_calls] == [False] * 8
    assert [call[6] for call in convolution_calls] == [False, False, False, False, True, True, False, False]
    assert torch.backends.cudnn.benchmark is True


def test_other_models_layers_still_follow_the_process_setting(convolution_calls: list[tuple[Any, ...]]) -> None:
    torch.backends.cudnn.benchmark = True
    kokoro, other = _layers(), _layers()
    skip_conv_autotuning(kokoro)
    x = _inputs()["plain"]
    with torch.inference_mode():
        kokoro["plain"](x)
        other["plain"](x)
    # Only Kokoro's layer goes through the per-call path; the other layer runs
    # torch's own convolution, which reads the process-wide benchmark flag.
    assert len(convolution_calls) == 1
    assert type(other["plain"]) is nn.Conv1d
    assert torch.backends.cudnn.benchmark is True


def test_other_cudnn_settings_are_passed_through(convolution_calls: list[tuple[Any, ...]]) -> None:
    layer = nn.Conv1d(2, 2, 3)
    skip_conv_autotuning(nn.Sequential(layer))
    x = torch.randn(1, 2, 8)
    with torch.inference_mode():
        torch.backends.cudnn.allow_tf32 = False
        layer(x)
        torch.backends.cudnn.allow_tf32 = True
        layer(x)
        with torch.backends.cudnn.flags(enabled=False, deterministic=True):
            layer(x)
    assert [call[12] for call in convolution_calls] == [False, True, True]
    assert [call[11] for call in convolution_calls] == [True, True, False]
    assert [call[10] for call in convolution_calls] == [False, False, True]


@pytest.mark.parametrize("allow", [True, False])
def test_tf32_matches_the_legacy_flag_the_server_sets(allow: bool) -> None:
    torch.backends.cudnn.allow_tf32 = allow
    assert cudnn_conv_allows_tf32() is allow


def test_tf32_follows_the_convolution_setting_when_rnn_differs() -> None:
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    assert cudnn_conv_allows_tf32() is True
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"
    assert cudnn_conv_allows_tf32() is False


def test_layers_outside_the_switch_are_left_alone() -> None:
    model = nn.Sequential(nn.Conv3d(1, 1, 3), nn.Linear(2, 2), nn.Conv1d(1, 1, 3))
    assert skip_conv_autotuning(model) == 1
    assert type(model[0]) is nn.Conv3d
    assert type(model[1]) is nn.Linear


@pytest.mark.parametrize(("kind", "shape"), [(nn.Conv1d, (2, 9)), (nn.Conv2d, (2, 9, 7))])
def test_unbatched_input_falls_back_to_torch(
    convolution_calls: list[tuple[Any, ...]], kind: type[nn.Conv1d | nn.Conv2d], shape: tuple[int, ...]
) -> None:
    layer = kind(2, 2, 3)
    reference = kind(2, 2, 3)
    reference.load_state_dict(layer.state_dict())
    skip_conv_autotuning(nn.Sequential(layer))
    x = torch.randn(shape)
    torch.testing.assert_close(layer(x), reference(x), rtol=0, atol=0)
    assert convolution_calls == []


def test_kokoro_blocks_have_no_autotuned_convolution_left() -> None:
    block = AdainResBlk1d(8, 4, style_dim=6, upsample=True)
    assert skip_conv_autotuning(block) == 4
    assert not [m for m in block.modules() if type(m) in (nn.Conv1d, nn.ConvTranspose1d)]


_PRIVATE_API_CHANGED = (
    "torch changed a private function the switched convolutions call "
    "(torch._convolution or torch._C._get_fp32_precision_getter); "
    "update _convolution / cudnn_conv_allows_tf32 in sie_server.adapters._conv_autotuning"
)


def test_private_convolution_op_keeps_the_signature_it_is_called_with() -> None:
    schemas = torch._C._jit_get_schemas_for_operator("aten::_convolution")
    default = [s for s in schemas if not s.overload_name]
    assert len(default) == 1, _PRIVATE_API_CHANGED
    assert [argument.name for argument in default[0].arguments] == [
        "input",
        "weight",
        "bias",
        "stride",
        "padding",
        "dilation",
        "transposed",
        "output_padding",
        "groups",
        "benchmark",
        "deterministic",
        "cudnn_enabled",
        "allow_tf32",
    ], _PRIVATE_API_CHANGED


def test_private_precision_getter_answers_for_every_level_read_here() -> None:
    for backend, op in (("cuda", "conv"), ("cuda", "all"), ("generic", "all")):
        assert torch._C._get_fp32_precision_getter(backend, op) in {"none", "ieee", "tf32"}, _PRIVATE_API_CHANGED


def test_this_torch_build_supports_the_per_call_path() -> None:
    assert conv_autotuning.per_call_benchmark_supported() is True, _PRIVATE_API_CHANGED
    assert conv_autotuning._PER_CALL_BENCHMARK is True, _PRIVATE_API_CHANGED


@pytest.mark.parametrize("owner_name", ["torch._convolution", "torch._C._get_fp32_precision_getter"])
def test_a_missing_private_function_is_detected(monkeypatch: pytest.MonkeyPatch, owner_name: str) -> None:
    owner, name = owner_name.rsplit(".", 1)
    monkeypatch.delattr(torch._C if owner == "torch._C" else torch, name)
    assert conv_autotuning.per_call_benchmark_supported() is False


def test_a_changed_convolution_signature_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    def twelve_arguments(*args: Any) -> torch.Tensor:
        if len(args) != 12:
            raise TypeError(f"_convolution() takes 12 positional arguments but {len(args)} were given")
        return torch.zeros(1)

    monkeypatch.setattr(torch, "_convolution", twelve_arguments)
    assert conv_autotuning.per_call_benchmark_supported() is False


def test_without_the_private_api_a_model_keeps_torchs_convolutions(
    monkeypatch: pytest.MonkeyPatch, convolution_calls: list[tuple[Any, ...]]
) -> None:
    monkeypatch.setattr(conv_autotuning, "_PER_CALL_BENCHMARK", False)
    layers, reference = _layers(), _layers()
    assert skip_conv_autotuning(layers) == 0
    assert not [m for m in layers.modules() if type(m) in conv_autotuning._NO_AUTOTUNE.values()]
    with torch.inference_mode():
        for name, x in _inputs().items():
            torch.testing.assert_close(layers[name](x), reference[name](x), rtol=0, atol=0)
    assert convolution_calls == []


def test_kmodel_switches_every_convolution_after_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    monkeypatch.setattr(KModel, "_load_checkpoint", lambda self, model: order.append("load"))
    real_switch = kokoro_model.skip_conv_autotuning
    monkeypatch.setattr(
        kokoro_model, "skip_conv_autotuning", lambda model: order.append("switch") or real_switch(model)
    )
    model = KModel(config=_tiny_config(), model="unused.pth")
    assert order == ["load", "switch"]
    convolutions = [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))]
    assert convolutions
    assert not [m for m in convolutions if type(m) in (nn.Conv1d, nn.ConvTranspose1d)]


def _tiny_config() -> dict[str, Any]:
    return {
        "vocab": {"a": 1, "b": 2},
        "n_token": 8,
        "plbert": {
            "hidden_size": 16,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "max_position_embeddings": 32,
            "num_hidden_layers": 1,
        },
        "hidden_dim": 16,
        "style_dim": 8,
        "n_layer": 1,
        "max_dur": 4,
        "dropout": 0.0,
        "text_encoder_kernel_size": 3,
        "n_mels": 8,
        "istftnet": {
            "upsample_kernel_sizes": [4],
            "upsample_rates": [2],
            "gen_istft_hop_size": 2,
            "gen_istft_n_fft": 4,
            "resblock_dilation_sizes": [[1]],
            "resblock_kernel_sizes": [3],
            "upsample_initial_channel": 8,
        },
    }
