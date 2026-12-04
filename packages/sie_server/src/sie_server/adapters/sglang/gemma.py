from typing import ClassVar

from sie_server.adapters.sglang.generation import SGLangGenerationAdapter


class SGLangGemmaAdapter(SGLangGenerationAdapter):
    """Bundle-routing seam for the Gemma worker image.

    Behaviour is identical to :class:`SGLangGenerationAdapter` — Gemma 4 is
    served through the same ``sglang serve`` subprocess with the ``gemma4``
    reasoning/tool parsers set via the model YAML. The only reason this
    subclass exists is routing: bundle compatibility keys on the adapter
    *module* path, and the ``sglang`` bundle declares only
    ``sie_server.adapters.sglang.generation``. Giving Gemma 4 a distinct
    module lets the ``sglang-cu130`` bundle own it without making every
    Qwen3.x model compatible with that bundle too — so the Qwen serving stack
    on the ``sglang`` bundle stays untouched. The launch flags are spelled for
    that bundle's engine.
    """

    # SGLang 1.0 rejects --disable-cuda-graph and names these two flags.
    _CUDA_GRAPH_OFF_FLAGS = ("--disable-decode-cuda-graph", "--disable-prefill-cuda-graph")
    _PREFILL_GRAPH_OFF_FLAG = "--disable-prefill-cuda-graph"
    # SGLang 1.0 refuses LoRA load and unload without an admin API key.
    _LORA_ROUTES_NEED_ADMIN_KEY = True
    # Under SGLang 1.0 and torch 2.14 the Inductor compile worker pool exits
    # during engine startup, and the first compile of the vision encoder's
    # rotary embedding then fails the scheduler. Compiling in the scheduler
    # process avoids the pool.
    _ENGINE_ENV: ClassVar[dict[str, str]] = {"TORCHINDUCTOR_COMPILE_THREADS": "1"}
    _MAMBA_STRATEGY_FLAG = "--mamba-radix-cache-strategy"
    # Gemma 4 is multimodal: SGLang 0.5.13 never captured its prefill graph,
    # and the profiles routed here were sized under that engine.
    _PREFILL_GRAPH_OFF_AT_EVERY_WIDTH = True
