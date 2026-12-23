"""Clef on the packed CUDA kernels, on a tiny random checkpoint: the published model's probabilities, whatever rows share
a forward.
"""

import pytest
import torch
from sie_server.adapters.decision.clef import ClefDecisionAdapter
from sie_server.types.inputs import Item

pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5", reason="requires transformers5")
pytest.importorskip("flash_attn")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from .test_clef_decision import SCHEMAS, STATES, reference_probabilities, tiny_checkpoint

HEAD = {"hidden_size": 512, "width": 64, "routing_layers": 2, "layers": 2, "heads": 4, "feedforward": 96}
TEXT = {
    "hidden_size": 512,
    "intermediate_size": 2048,
    "num_hidden_layers": 4,
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
    },
}
needs_fp8 = pytest.mark.skipif(
    torch.cuda.get_device_capability() < (8, 9), reason="Triton's FP8 type needs SM89 or newer"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("clef-cuda")
    model, head = tiny_checkpoint(path, HEAD, **TEXT)
    # With flash-linear-attention installed, Transformers runs its kernels, which read CUDA tensors only.
    return path, model.to("cuda"), head.to("cuda")


@pytest.fixture(scope="module", params=["bf16", pytest.param("fp8_triton", marks=needs_fp8)])
def served(request, checkpoint):
    adapter = ClefDecisionAdapter(
        checkpoint[0], linear=request.param, packed=True, max_seq_length=2048, max_forward_tokens=4096
    )
    # The options' own probabilities, before a question type turns them into an answer.
    adapter._answer = lambda question, probabilities: dict(zip(question.keys, probabilities, strict=True))
    adapter.load("cuda")
    yield adapter, 0.02 if request.param == "bf16" else 0.05
    adapter.unload()


def item(state):
    return Item(text=state) if isinstance(state, str) else Item(metadata={"state": state})


@pytest.mark.parametrize("schema", SCHEMAS)
def test_packed_answers_equal_the_published_model(served, checkpoint, schema):
    adapter, tolerance = served
    _, model, head = checkpoint
    output = adapter.extract([item(state) for state in STATES], output_schema=schema)
    assert output.errors == [None] * len(STATES)
    for state, answers in zip(STATES, output.data, strict=True):
        expected = reference_probabilities(model, head, adapter._tokenizer, state, schema)
        for question_id, probabilities in expected.items():
            assert answers[question_id] == pytest.approx(probabilities, abs=tolerance)


def test_a_row_scores_the_same_alone_and_in_a_packed_batch(served):
    adapter, tolerance = served
    states = [*STATES, "a much longer state. " * 40]
    together = adapter.extract([item(state) for state in states], output_schema=SCHEMAS[2])
    assert together.errors == [None] * len(states)
    for state, answers in zip(states, together.data, strict=True):
        alone = adapter.extract([item(state)], output_schema=SCHEMAS[2])
        assert alone.errors == [None]
        for question_id, probabilities in alone.data[0].items():
            assert answers[question_id] == pytest.approx(probabilities, abs=tolerance)


def test_the_footprint_covers_the_loaded_weights(served):
    adapter, _ = served
    head = sum(weight.nbytes for weight in adapter._head.parameters())
    assert adapter.memory_footprint() > head + adapter._backbone.output_embeddings.nbytes
