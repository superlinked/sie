"""The label-token engine on a device without CUDA: the reference model's logits, LoRA slots against merged weights,
the delta rule against a float64 recurrence, and a CUDA profile that still loads and answers.
"""

import json

import pytest
import torch
from safetensors.torch import save_file
from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters import _qwen3_5_portable as portable
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.types.inputs import Item
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn import functional as F

RANK = 4
WORDS = ["Message", ":", "Label", *(f"w{index}" for index in range(100)), "YES", "NO", "NONE"]
LABELS = {"spam": " YES", "harassment": " NO"}
LABEL_IDS = [WORDS.index(word) + 1 for word in ("YES", "NO", "NONE")]
MODULES = ["linear_attn.in_proj_qkv", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.v_proj", "mlp.up_proj"]
LENGTHS = [40, 1, 3, 17, 64, 65, 130, 150]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5", reason="requires transformers5")
    configs = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    path = tmp_path_factory.mktemp("portable") / "checkpoint"
    path.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, **{w: i + 1 for i, w in enumerate(WORDS)}}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    config = configs.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    torch.manual_seed(2026)
    model = qwen.Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_((0.05 if parameter.ndim > 1 else 0.2) * torch.randn_like(parameter))
            parameter.copy_(parameter.to(torch.bfloat16))
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}, path / "model.safetensors")
    (path / "config.json").write_text(config.to_json_string())
    return path, model


@pytest.fixture(scope="module")
def adapters(checkpoint, tmp_path_factory):
    """Two PEFT adapters, and per adapter the float32 reference model with its update merged."""
    model, out = checkpoint[1], {}
    for name, seed in (("a", 1), ("b", 2)):
        directory = tmp_path_factory.mktemp(name)
        generator = torch.Generator().manual_seed(seed)
        merged = type(model)(model.config).eval()
        merged.load_state_dict(model.state_dict())
        tensors = {}
        for key, module in merged.model.named_modules():
            if not key.endswith(tuple(MODULES)):
                continue
            a = torch.randn(RANK, module.weight.shape[1], generator=generator) * 0.1
            b = torch.randn(module.weight.shape[0], RANK, generator=generator) * 0.1
            tensors[f"base_model.model.model.{key}.lora_A.weight"] = a
            tensors[f"base_model.model.model.{key}.lora_B.weight"] = b
            with torch.no_grad():
                module.weight.add_(2 * b @ a)
        save_file(tensors, directory / "adapter_model.safetensors")
        (directory / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": RANK, "lora_alpha": 2 * RANK, "bias": "none"})
        )
        out[name] = directory, merged
    return out


def reference(model, row):
    with torch.inference_mode():
        return model(input_ids=torch.tensor([row])).logits[0, -1, LABEL_IDS]


def rows_of(lengths):
    return [[1 + (i * 7 + j * 3) % 100 for j in range(length)] for i, length in enumerate(lengths)]


def test_a_packed_batch_scores_every_row_like_the_reference_model(checkpoint):
    path, model = checkpoint
    rows = rows_of(LENGTHS)
    engine = fast.Engine(fast.Model(path, LABEL_IDS, "cpu", "bf16"))
    with torch.inference_mode():
        got = engine.run_exact(rows)
        alone = torch.cat([engine.run_exact([row]) for row in rows])

    torch.testing.assert_close(got, torch.stack([reference(model, row) for row in rows]), rtol=0.05, atol=0.1)
    torch.testing.assert_close(got, alone, rtol=0.01, atol=0.02)


def test_rows_of_different_slots_share_a_forward_and_score_like_merged_weights(checkpoint, adapters):
    path, model = checkpoint
    rows = rows_of(LENGTHS)
    engine = fast.Engine(fast.Model(path, LABEL_IDS, "cpu", "bf16"))
    engine.m.enable_lora(3, RANK)
    engine.m.load_lora(0, adapters["a"][0])
    engine.m.load_lora(2, adapters["b"][0])
    slots = [(-1, 0, 2)[index % 3] for index in range(len(rows))]
    with torch.inference_mode():
        got = engine.run_exact(rows, slots)

    weights = {-1: model, 0: adapters["a"][1], 2: adapters["b"][1]}
    expected = torch.stack([reference(weights[slot], row) for slot, row in zip(slots, rows, strict=True)])
    torch.testing.assert_close(got, expected, rtol=0.05, atol=0.15)
    assert (expected - torch.stack([reference(model, row) for row in rows])).abs().max() > 1


def test_an_adapter_changes_no_row_of_another_slot(checkpoint, adapters):
    path, _ = checkpoint
    rows = rows_of(LENGTHS)
    engine = fast.Engine(fast.Model(path, LABEL_IDS, "cpu", "bf16"))
    engine.m.enable_lora(2, RANK)
    engine.m.load_lora(0, adapters["a"][0])
    slots = [(-1, 0, 1)[index % 3] for index in range(len(rows))]
    with torch.inference_mode():
        empty = engine.run_exact(rows, slots)
        engine.m.load_lora(1, adapters["b"][0])
        filled = engine.run_exact(rows, slots)
        for layer in engine.m.layers:
            for linear in (value for value in layer.values() if isinstance(value, fast.Linear)):
                linear.lora_a[1] = 3e38
        overflowed = engine.run_exact(rows, slots)

    others = [index for index, slot in enumerate(slots) if slot != 1]
    assert torch.equal(empty[others], filled[others])
    assert not torch.equal(empty, filled)
    assert torch.equal(empty[others], overflowed[others])
    assert not overflowed[slots.index(1)].isfinite().any()


def test_a_cuda_profile_loads_and_answers_without_cuda(checkpoint, adapters):
    path, _ = checkpoint
    adapter = QwenLabelTokenAdapter(
        str(path),
        prompt_template="Message: {text}\nLabel:",
        labels=LABELS,
        none_label=" NONE",
        scoring="sigmoid",
        linear="fp8_triton",
        max_seq_length=128,
        max_forward_tokens=256,
        graph_tokens=[128, 256],
        lora_paths={"a": str(adapters["a"][0]), "b": str(adapters["b"][0])},
        preload_loras=["a"],
        max_loaded_loras=2,
        lora_rank=RANK,
    )
    adapter.load("cpu")
    texts = [" ".join(f"w{(i * 13 + j) % 100}" for j in range(3 + 9 * i)) for i in range(6)]
    schema = {name: {"type": "noul"} for name in LABELS}
    try:
        adapter.warmup()
        adapter.load_lora("b")
        found = {
            name: adapter.extract([Item(text=text) for text in texts], output_schema=schema, options={"lora": name})
            for name in ("a", "b")
        }
        rows = adapter._encode([adapter._render(text) for text in texts])
    finally:
        adapter.unload()

    for name, output in found.items():
        logits = torch.stack([reference(adapters[name][1], row) for row in rows])
        expected = torch.sigmoid(logits[:, :2] - logits[:, 2:])
        got = torch.tensor([[row[label]["noul"] for label in LABELS] for row in output.data])
        torch.testing.assert_close(got, expected, rtol=0, atol=0.05)


def delta_rule(proj, conv_w, a_log, dt_bias, heads):
    """Float64 gated delta rule of one sequence, token by token, on the layout ``gdn_grouped`` reads."""
    h, hv, k, v = heads
    x = proj.double()
    tokens, width = x.shape[0], 2 * h * k + hv * v
    pad = torch.cat([x.new_zeros(3, width), x[:, :width]])
    conv = F.silu(sum(pad[tap : tap + tokens] * conv_w.double()[:, tap] for tap in range(4)))
    q, key, value = conv.split([h * k, h * k, hv * v], 1)
    q, key = (x.view(tokens, h, k) for x in (q, key))
    q, key = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, key))
    q, key = (x.repeat_interleave(hv // h, 1) for x in (q * k**-0.5, key))
    gates = x[:, width + hv * v :]
    beta = torch.sigmoid(gates[:, :hv])
    decay = torch.exp(-torch.exp(a_log.double()) * F.softplus(gates[:, hv:] + dt_bias.double()))
    state, out = x.new_zeros(hv, k, v), []
    for t in range(tokens):
        state = state * decay[t, :, None, None]
        update = beta[t, :, None] * (value.view(tokens, hv, v)[t] - torch.einsum("hkv,hk->hv", state, key[t]))
        state = state + key[t, :, :, None] * update[:, None, :]
        out.append(torch.einsum("hkv,hk->hv", state, q[t]))
    return torch.stack(out).reshape(tokens, hv * v)


@pytest.mark.parametrize("parallel_keys", [False, True])
def test_the_delta_rule_matches_its_recurrence_across_steps(parallel_keys):
    """Nearly parallel keys, beta near 1 and almost no decay are the hardest case for a closed form."""
    heads = (2, 4, 32, 32)
    h, hv, k, v = heads
    lengths = [2 * portable.CHUNK + 3, portable.CHUNK + 1, portable.CHUNK, 17, 5, 1]
    generator = torch.Generator().manual_seed(0)
    qkv = 2 * h * k + hv * v
    proj = torch.randn(sum(lengths), qkv + hv * v + 2 * hv, generator=generator)
    if parallel_keys:
        proj[:, h * k : 2 * h * k] = 1 + 1e-3 * torch.randn(len(proj), h * k, generator=generator)
        proj[:, qkv + hv * v : qkv + hv * v + hv] = 8.0
        proj[:, qkv + hv * v + hv :] = -30.0
    proj = proj.to(torch.bfloat16)
    conv_w = torch.randn(qkv, 4, generator=generator).to(torch.bfloat16)
    a_log, dt_bias = torch.rand(hv, generator=generator), torch.rand(hv, generator=generator)

    got = portable.gdn_grouped(proj, conv_w, None, a_log, dt_bias, torch.empty(0), lengths, heads)

    expected = torch.cat([delta_rule(row, conv_w, a_log, dt_bias, heads) for row in proj.split(lengths)])
    torch.testing.assert_close(got.double(), expected, rtol=0.01, atol=2e-3 * float(expected.abs().max()))


@pytest.mark.parametrize("spoiled", [0, 3, 4])
@pytest.mark.parametrize("kernel", ["delta rule", "attention", "attention of one query"])
def test_a_nan_in_one_sequence_stays_there(kernel, spoiled):
    # The second to fourth share one padded attention call.
    lengths = [2 * portable.CHUNK + 3, portable.CHUNK + 1, portable.CHUNK, portable.CHUNK - 4, 3, 1]
    owner = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    generator = torch.Generator().manual_seed(0)
    h, hv, k, v = heads = (2, 4, 32, 32)

    def run(x):
        if kernel == "delta rule":
            taps = torch.ones(2 * h * k + hv * v, 4, dtype=torch.bfloat16)
            return portable.gdn_grouped(x, taps, None, torch.zeros(hv), torch.zeros(hv), bounds, lengths, heads)
        x = x[:, : 4 * 32].unflatten(-1, (4, 32))
        query = x[bounds[:-1]] if kernel == "attention of one query" else x
        return portable.attention(query, x, x, bounds, bounds, max(lengths), max(lengths), 32**-0.5, causal=True)

    x = torch.randn(sum(lengths), 2 * h * k + 2 * hv * v + 2 * hv, generator=generator).to(torch.bfloat16)
    clean = run(x)
    x[owner == spoiled] = float("nan")
    got = run(x)

    own = (owner if len(got) == len(owner) else torch.arange(len(lengths))) == spoiled
    assert torch.equal(got[~own], clean[~own])
    assert got[own].isnan().all()
