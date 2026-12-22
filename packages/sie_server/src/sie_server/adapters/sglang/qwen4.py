from sie_server.adapters.sglang.cuda13 import SGLangCuda13Adapter


class SGLangQwen4Adapter(SGLangCuda13Adapter):
    """Route Qwen4 generation to the ``sglang-qwen4`` bundle.

    Behaviour is identical to :class:`SGLangCuda13Adapter`. Bundle
    compatibility keys on the adapter module path, so this module lets the
    temporary Qwen4 engine own these profiles without moving any other CUDA 13
    route off the released SGLang engine.
    """
