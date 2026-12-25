"""The in-process Qwen3.5 label-token engine on a tiny random checkpoint: the reference model's logits, LoRA slots
against merged weights, rows that score the same whatever adapters share their forward and whatever its size, and the
delta rule's closed form against a float64 recurrence.
"""

import itertools
import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.nn import functional as F

qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5", reason="requires transformers5")
configs = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
pytest.importorskip("flash_attn")
triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
needs_fp8 = pytest.mark.skipif(
    torch.cuda.get_device_capability() < (8, 9), reason="Triton's FP8 type needs SM89 or newer"
)

from sie_server.adapters import _qwen3_5_fast as fast
from sie_server.adapters import _qwen3_5_kernels as kernels
from sie_server.adapters.decision.qwen_label_token import QwenLabelTokenAdapter
from sie_server.types.inputs import Item

TEMPLATE = "Message: {text}\nLabel:"
WORDS = ["Message", ":", "Label", *(f"w{index}" for index in range(200)), "YES", "NO", "NONE"]
LABELS = {"spam": " YES", "harassment": " NO"}
SCHEMA = {"q0": {"type": "noul", "name": "spam"}, "q1": {"type": "noul", "name": "harassment"}}
TARGETS = {
    "linear_attn.in_proj_qkv": "in",
    "linear_attn.out_proj": "out",
    "self_attn.q_proj": "q",
    "self_attn.v_proj": "v",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate",
    "mlp.down_proj": "down",
}
RANK = 8
LABEL_IDS = [WORDS.index(token.strip()) + 1 for token in (*LABELS.values(), " NONE")]
# Qwen3.5-27B's head counts: 24 query and 48 value heads, neither a power of two.
QWEN3_5_27B_HEADS = {
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
}


def tiny_config(**heads):
    heads = {
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        **heads,
    }
    return configs.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=512,
        intermediate_size=2048,
        num_hidden_layers=4,
        head_dim=256,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
        **heads,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    )


def save_checkpoint(path, config, *, wrapped=True, extra=None):
    """A random Qwen3.5 causal LM and its tokenizer in ``path``, the backbone under ``model.language_model.`` (the
    multimodal checkpoint's layout) or under ``model.`` (the causal LM's own); returns the model.
    """
    path.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, **{w: i + 1 for i, w in enumerate(WORDS)}}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"})
    )
    torch.manual_seed(2026)
    config._attn_implementation = "sdpa"
    model = qwen.Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")) or "norm" in name:
                parameter.add_(0.1 * torch.randn_like(parameter))
            else:
                parameter.normal_(0.0, 0.02)
    state = {
        (key.replace("model.", "model.language_model.", 1) if wrapped else key): value.contiguous()
        for key, value in model.state_dict().items()
    }
    save_file({**state, **(extra or {})}, str(path / "model.safetensors"))
    (path / "config.json").write_text(config.to_json_string())
    return model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen3-5-label-token")
    path = root / "checkpoint"
    model = save_checkpoint(path, tiny_config())
    label_ids = LABEL_IDS
    adapters = {}
    for name, seed in (("a", 1), ("b", 2), ("c", 3)):
        adapters[name] = lora(root / name, model, seed)
    return path, model, label_ids, adapters


def lora(directory, model, seed):
    """A PEFT LoRA directory with random A and B, and the deltas it adds to each weight."""
    directory.mkdir()
    generator = torch.Generator().manual_seed(seed)
    alpha = 16
    tensors, deltas = {}, {}
    for index, layer in enumerate(model.model.layers):
        for module in TARGETS:
            parent, child = module.split(".")
            block = getattr(layer, parent, None)
            if block is None or not hasattr(block, child):
                continue
            weight = getattr(block, child).weight
            a = torch.randn(RANK, weight.shape[1], generator=generator) * 0.05
            b = torch.randn(weight.shape[0], RANK, generator=generator) * 0.05
            key = f"base_model.model.model.layers.{index}.{module}"
            tensors[f"{key}.lora_A.weight"], tensors[f"{key}.lora_B.weight"] = a, b
            deltas[(index, module)] = (alpha / RANK) * b @ a
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "r": RANK, "lora_alpha": alpha, "target_modules": list(TARGETS), "bias": "none"}
        )
    )
    return directory, deltas


def reference(model, deltas, rows, label_ids):
    """Label logits of the bf16 reference model, with ``deltas`` merged into its weights."""
    merged = qwen.Qwen3_5ForCausalLM(model.config).eval()
    merged.load_state_dict(model.state_dict())
    with torch.no_grad():
        for (index, module), delta in (deltas or {}).items():
            parent, child = module.split(".")
            getattr(getattr(merged.model.layers[index], parent), child).weight.add_(delta)
    merged = merged.to("cuda", torch.bfloat16)
    out = []
    with torch.inference_mode():
        for row in rows:
            logits = merged(input_ids=torch.tensor([row], device="cuda")).logits[0, -1]
            out.append(logits[label_ids].float())
    return torch.stack(out)


def rows_of(lengths):
    return [[1 + (i * 7 + j * 3) % 200 + 3 for j in range(length)] for i, length in enumerate(lengths)]


LENGTHS = [5, 12, 17, 30, 33, 47, 64, 70, 90, 120]


def test_the_bf16_engine_matches_the_reference_model(checkpoint):
    path, model, label_ids, _ = checkpoint
    rows = rows_of(LENGTHS)
    engine = fast.Engine(fast.Model(path, label_ids, "cuda", "bf16"))
    with torch.inference_mode():
        engine.prime(2048)
        got = engine.run_exact(rows).float()

    torch.testing.assert_close(got, reference(model, None, rows, label_ids), rtol=0.05, atol=0.05)


@pytest.mark.parametrize("linear", ["bf16", pytest.param("fp8_triton", marks=needs_fp8)])
def test_head_counts_that_are_not_powers_of_two_match_the_reference_model(tmp_path, linear):
    model = save_checkpoint(tmp_path / "checkpoint", tiny_config(**QWEN3_5_27B_HEADS))
    rows = rows_of(LENGTHS)
    engine = fast.Engine(fast.Model(tmp_path / "checkpoint", LABEL_IDS, "cuda", linear))
    with torch.inference_mode():
        engine.prime(2048)
        got = engine.run_exact(rows).float()
    expected = reference(model, None, rows, LABEL_IDS)

    assert (got - expected).norm() / expected.norm() < (0.05 if linear == "bf16" else 0.2)


def test_a_large_graph_starts_and_answers_behind_a_long_shared_prefix(tmp_path):
    """The 1,373 rows of this graph times 48 value heads pass 65,535, CUDA's limit for all but the first dimension."""
    model = save_checkpoint(tmp_path / "checkpoint", tiny_config(**QWEN3_5_27B_HEADS))
    loaded = QwenLabelTokenAdapter(
        str(tmp_path / "checkpoint"),
        prompt_template=" ".join(WORDS[3:43]) + " " + TEMPLATE,
        labels=LABELS,
        none_label=" NONE",
        max_seq_length=128,
        max_forward_tokens=4096,
        graph_tokens=[256, 4096],
    )
    loaded.load("cuda")
    try:
        loaded.warmup()
        rows = prompts(loaded, [78] * 8 + [40, 21, 8, 1])
        with torch.inference_mode():
            got = loaded.label_logits(rows).float()
        prefix, eager = len(loaded._graphs.prefix), loaded.eager_forwards
        own = [row[prefix:] for row in rows]
        fits = [tokens for tokens, graph in loaded._graphs.batches.items() if graph.fits(own)]
    finally:
        loaded.unload()

    assert prefix >= 32
    assert (eager, fits) == (0, [4096])
    torch.testing.assert_close(got, reference(model, None, rows, LABEL_IDS), rtol=0.05, atol=0.05)


@needs_fp8
def test_a_later_process_tunes_nothing_and_scores_the_same(checkpoint, monkeypatch, tmp_path):
    from sie_server.adapters import _fp8_triton, _kernel_cache, _lora_triton

    path, _, label_ids, _ = checkpoint
    tuned = (_fp8_triton._matmul, _lora_triton._matmul_lora)
    benches = []
    for kernel in tuned:
        bench = kernel._bench
        monkeypatch.setattr(kernel, "_bench", lambda *a, bench=bench, **k: benches.append(1) or bench(*a, **k))
        monkeypatch.setattr(kernel, "cache_results", False)
    for name in ("TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SIE_KERNEL_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(_kernel_cache.VerifiedCache, "root", "")

    def start():
        """Load as a new process would: nothing compiled or tuned in memory."""
        benches.clear()
        _kernel_cache._namespace.cache_clear()
        for kernel in tuned:
            kernel.cache.clear()
            kernel.fn.device_caches.clear()
        engine = fast.Engine(fast.Model(path, label_ids, "cuda", "fp8_triton"))
        engine.m.enable_lora(2, RANK)
        with torch.inference_mode():
            engine.prime(64)
            logits = engine.run_exact(rows_of(LENGTHS[:4]), [0, 1, -1, 0])
        picks = [{key: str(config) for key, config in kernel.cache.items()} for kernel in tuned]
        return len(benches), logits, picks

    with triton.knobs.cache.scope():
        triton.knobs.cache.manager_class = None
        first, logits, picks = start()
        again, same_logits, same_picks = start()
        for result in tmp_path.rglob("*.autotune.json"):
            result.write_text(result.read_text()[:40])
        damaged, retuned_logits, _ = start()
    _kernel_cache._namespace.cache_clear()

    assert first == damaged > 0
    assert again == 0
    assert same_picks == picks
    assert torch.equal(same_logits, logits)
    assert torch.equal(retuned_logits, logits)


def test_a_causal_lm_checkpoint_loads_its_backbone_and_not_a_vision_tower(tmp_path):
    vision = {"model.visual.blocks.0.norm1.weight": torch.ones(512)}
    model = save_checkpoint(tmp_path / "checkpoint", tiny_config(), wrapped=False, extra=vision)
    loaded = QwenLabelTokenAdapter(
        str(tmp_path / "checkpoint"),
        prompt_template=TEMPLATE,
        labels=LABELS,
        none_label=" NONE",
        max_seq_length=128,
        max_forward_tokens=512,
        reuse_prefix=False,
    )
    loaded.load("cuda")
    rows = rows_of(LENGTHS)
    try:
        with torch.inference_mode():
            got = loaded.label_logits(rows).float()
    finally:
        loaded.unload()

    torch.testing.assert_close(got, reference(model, None, rows, LABEL_IDS), rtol=0.05, atol=0.05)


@pytest.fixture(scope="module", params=["bf16", pytest.param("fp8_triton", marks=needs_fp8)])
def adapter(checkpoint, request):
    path, _, _, adapters = checkpoint
    loaded = QwenLabelTokenAdapter(
        str(path),
        prompt_template=TEMPLATE,
        labels=LABELS,
        none_label=" NONE",
        linear=request.param,
        max_seq_length=128,
        max_forward_tokens=512,
        graph_tokens=[128, 256, 512],
        lora_paths={name: str(directory) for name, (directory, _) in adapters.items()},
        max_loaded_loras=4,
        lora_rank=RANK,
    )
    loaded.load("cuda")
    loaded.warmup()
    loaded.load_lora("a")
    loaded.load_lora("b")
    yield loaded
    loaded.unload()


def slot(adapter, name, checkpoint):
    return adapter._lora_slots[str(checkpoint[3][name][0])]


def prompts(adapter, lengths=LENGTHS):
    """Token rows of rendered prompts, which start with the template's shared prefix; 488 tokens fit one forward."""
    texts = [" ".join(f"w{(index * 7 + j * 3) % 200}" for j in range(length)) for index, length in enumerate(lengths)]
    return adapter._encode([adapter._render(text) for text in texts])


def batch_noise(adapter):
    """How far a row's logits may move with the batch it is in.

    FP8 projections match bitwise at any row count, which leaves the last digits of the float32 label readout. For
    bf16 projections cuBLAS chooses a kernel by the batch's shape.
    """
    return 1e-5 if adapter._linear == "fp8_triton" else 0.05


def ordered(rows, slots):
    """Rows and slots in the order a forward takes them: length group, then slot, then longest first."""
    order = sorted(range(len(rows)), key=lambda i: (-fast.group_of(len(rows[i])), slots[i], -len(rows[i])))
    return [rows[i] for i in order], [slots[i] for i in order]


def test_a_slot_adds_what_merging_the_adapter_adds(adapter, checkpoint):
    _, model, label_ids, adapters = checkpoint
    rows = prompts(adapter)
    a = slot(adapter, "a", checkpoint)
    with torch.inference_mode():
        base = adapter.label_logits(rows).float()
        tuned = adapter.label_logits(rows, [a] * len(rows)).float()
    expected = reference(model, adapters["a"][1], rows, label_ids) - reference(model, None, rows, label_ids)

    noise = (base - reference(model, None, rows, label_ids)).norm() / base.norm()
    error = (tuned - base - expected).norm() / expected.norm()
    assert noise < 0.2
    assert error < 0.2


def test_a_row_scores_the_same_whatever_adapters_share_its_forward(adapter, checkpoint):
    rows = prompts(adapter)
    a, b = slot(adapter, "a", checkpoint), slot(adapter, "b", checkpoint)
    mixed = [(a, b, -1)[index % 3] for index in range(len(rows))]
    with torch.inference_mode():
        together = adapter.label_logits(rows, mixed)
        alone = {s: adapter.label_logits(rows, [s] * len(rows)) for s in (a, b, -1)}

    expected = torch.stack([alone[s][index] for index, s in enumerate(mixed)])
    torch.testing.assert_close(together, expected, rtol=0, atol=batch_noise(adapter))


def test_an_adapter_changes_no_row_of_another_slot(adapter, checkpoint):
    rows = prompts(adapter)
    a, b = slot(adapter, "a", checkpoint), slot(adapter, "b", checkpoint)
    slots = [(a, b, -1)[index % 3] for index in range(len(rows))]
    with torch.inference_mode():
        before = adapter.label_logits(rows, slots).clone()
        adapter._engine.m.load_lora(b, checkpoint[3]["c"][0])
        adapter._engine.refresh_prefix(b)
        try:
            after = adapter.label_logits(rows, slots).clone()
        finally:
            adapter._engine.m.load_lora(b, checkpoint[3]["b"][0])
            adapter._engine.refresh_prefix(b)

    others = [index for index, s in enumerate(slots) if s != b]
    assert torch.equal(before[others], after[others])
    assert not torch.equal(before, after)


def test_a_graph_replay_is_the_same_forward_run_eagerly(adapter, checkpoint):
    rows = prompts(adapter)
    a, b = slot(adapter, "a", checkpoint), slot(adapter, "b", checkpoint)
    rows, slots = ordered(rows, [(a, b, -1)[index % 3] for index in range(len(rows))])
    graphs, engine = adapter._graphs, adapter._engine
    own = [row[len(graphs.prefix) :] for row in rows]
    with torch.inference_mode():
        graphed = graphs.run(rows, slots).clone()
        bucket = next(batch for batch in graphs.batches.values() if batch.fits(own))
        bucket.fill(own, slots)
        engine.lora_rows = (bucket.adapter_tok, bucket.adapter_slot)
        try:
            eager = engine._forward_fused(bucket)[: len(own)]
        finally:
            engine.lora_rows = None

    assert torch.equal(graphed, eager)


def test_reusing_the_prompt_prefix_keeps_results_close(adapter, checkpoint):
    rows = prompts(adapter)
    a = slot(adapter, "a", checkpoint)
    with torch.inference_mode():
        for slots in ([-1] * len(rows), [a] * len(rows)):
            reused = adapter.label_logits(rows, slots).float()
            whole = adapter._engine.run_exact(rows, slots).float()
            assert (reused - whole).norm() / whole.norm() < 0.2


def test_reusing_a_slot_restores_each_adapters_results_exactly(adapter, checkpoint):
    rows = prompts(adapter)
    a, b = slot(adapter, "a", checkpoint), slot(adapter, "b", checkpoint)
    with torch.inference_mode():
        before_a = adapter.label_logits(rows, [a] * len(rows))
        before_b = adapter.label_logits(rows, [b] * len(rows))
    adapter.unload_lora("a")
    adapter.load_lora("c")
    c = slot(adapter, "c", checkpoint)
    with torch.inference_mode():
        with_c = adapter.label_logits(rows, [c] * len(rows))
    adapter.unload_lora("c")
    adapter.load_lora("a")

    assert c == a
    assert slot(adapter, "a", checkpoint) == a
    assert not torch.equal(with_c, before_a)
    with torch.inference_mode():
        assert torch.equal(adapter.label_logits(rows, [a] * len(rows)), before_a)
        assert torch.equal(adapter.label_logits(rows, [b] * len(rows)), before_b)


def test_requests_select_their_adapter(adapter):
    items = [Item(text=" ".join(f"w{(i * 13 + j) % 200}" for j in range(5 + i))) for i in range(6)]
    base = adapter.extract(items, output_schema=SCHEMA).data
    tuned = adapter.extract(items, output_schema=SCHEMA, options={"lora": "a"}).data

    assert all(set(row) == {"q0", "q1"} for row in base + tuned)
    assert base != tuned


def delta_rule(proj, conv_w, a_log, dt_bias, heads):
    """Float64 gated delta rule of one sequence, token by token, on the layout ``gdn_grouped`` reads."""
    h, hv, k, v = heads
    x = proj.double()
    tokens, width = x.shape[0], 2 * h * k + hv * v
    pad = torch.cat([x.new_zeros(3, width), x[:, :width]])
    conv = F.silu(sum(pad[tap : tap + tokens] * conv_w.double()[:, tap] for tap in range(4)))
    q, key, value = conv.split([h * k, h * k, hv * v], 1)
    q, key = q.view(tokens, h, k), key.view(tokens, h, k)
    q = q * k**-0.5 / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q, key = q.repeat_interleave(hv // h, 1), key.repeat_interleave(hv // h, 1)
    value = value.view(tokens, hv, v)
    gates = x[:, width + hv * v :]
    beta = torch.sigmoid(gates[:, :hv])
    decay = torch.exp(-torch.exp(a_log.double()) * F.softplus(gates[:, hv:] + dt_bias.double()))
    state = x.new_zeros(hv, k, v)
    out = []
    for t in range(tokens):
        state = state * decay[t, :, None, None]
        update = beta[t, :, None] * (value[t] - torch.einsum("hkv,hk->hv", state, key[t]))
        state = state + key[t, :, :, None] * update[:, None, :]
        out.append(torch.einsum("hkv,hk->hv", state, q[t]))
    return torch.stack(out).reshape(tokens, hv * v)


@pytest.mark.parametrize("ieee", [False, True])
def test_the_delta_rule_closed_form_stays_exact_when_keys_are_nearly_parallel(ieee):
    """Nearly parallel keys, beta near 1 and almost no decay make ``N`` in ``(I - N)^-1`` close to minus the lower
    triangle of ones, whose powers grow like binomial coefficients: about 1e17 at 64 tokens.
    """
    heads = (2, 4, 64, 64)
    h, hv, k, v = heads
    lengths = [70, 64, 48, 33, 32, 17, 16, 5]
    generator = torch.Generator().manual_seed(0)
    tokens, qkv = sum(lengths), 2 * h * k + hv * v
    proj = torch.randn(tokens, qkv + hv * v + 2 * hv, generator=generator)
    proj[:, h * k : 2 * h * k] = 1 + torch.rand(h * k, generator=generator)
    proj[:, h * k : 2 * h * k] += 1e-3 * torch.randn(tokens, h * k, generator=generator)
    proj[:, qkv + hv * v : qkv + hv * v + hv] = 8.0
    proj[:, qkv + hv * v + hv :] = -30.0
    proj = proj.to("cuda", torch.bfloat16)
    conv_w = torch.zeros(qkv, 4, device="cuda", dtype=torch.bfloat16)
    conv_w[:, 3] = 1.0
    a_log, dt_bias = torch.zeros(hv, device="cuda"), torch.zeros(hv, device="cuda")
    cu = torch.tensor([0, *itertools.accumulate(lengths)], device="cuda")

    groups = ((16, 4), (32, 4), (64, 8))
    got = kernels.gdn_grouped(proj, conv_w, None, a_log, dt_bias, cu, lengths, heads, groups=groups, ieee=ieee)

    errors = []
    for start, end in itertools.pairwise(cu.tolist()):
        want = delta_rule(proj[start:end], conv_w, a_log, dt_bias, heads)
        errors.append(float((got[start:end].double() - want).norm() / want.norm()))
    assert max(errors) < (3e-3 if ieee else 1e-2), errors


def test_a_row_scores_the_same_alone_and_in_a_forward_of_any_size(adapter, checkpoint):
    rows = prompts(adapter, LENGTHS * 3)
    a = slot(adapter, "a", checkpoint)
    slots = [(a, -1)[index % 2] for index in range(len(rows))]
    assert sum(map(len, rows)) > 1024
    with torch.inference_mode():
        together = adapter._engine.run_exact(rows, slots)
        graphed = adapter.label_logits(rows, slots)
        alone = torch.cat([adapter._engine.run_exact([row], [s]) for row, s in zip(rows, slots, strict=True)])
        replayed = torch.cat([adapter.label_logits([row], [s]) for row, s in zip(rows, slots, strict=True)])

    torch.testing.assert_close(alone, together, rtol=0, atol=batch_noise(adapter))
    torch.testing.assert_close(replayed, graphed, rtol=0, atol=batch_noise(adapter))


@pytest.mark.parametrize("quant", [False, pytest.param(True, marks=needs_fp8)])
def test_silu_mul_covers_a_width_that_is_not_a_multiple_of_its_block(quant):
    torch.manual_seed(0)
    gate_up = torch.randn(5, 2 * 3584, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.float().chunk(2, -1)
    expected = torch.nn.functional.silu(gate) * up

    got = kernels.silu_mul(gate_up, quant)

    if quant:
        values, scale = got
        got = values.float() * scale
        peak = expected.abs().amax(-1, keepdim=True)
        assert scale.view(-1).tolist() == pytest.approx((peak / 448.0).view(-1).tolist(), rel=1e-2)
        assert bool(((got - expected).abs() <= 0.07 * expected.abs() + 1e-3 * peak).all())
    else:
        torch.testing.assert_close(got.float(), expected, rtol=1e-2, atol=1e-2)
