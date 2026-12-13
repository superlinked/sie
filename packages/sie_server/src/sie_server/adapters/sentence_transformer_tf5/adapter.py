"""Dense sentence-transformers adapter for the ``transformers5`` bundle.

``sentence_transformer`` is served from the default bundle, which pins
transformers 4.57.6 and cannot load architectures added in transformers 5 (for
example a Gemma 4 backbone). Bundle routing goes by adapter module, so the same
module in both bundles would move every existing model to whichever bundle has
the lower priority number. This separate module lets a model choose
transformers 5 through its ``adapter_path`` and leaves the others where they are.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters.sentence_transformer import SentenceTransformerDenseAdapter
from sie_server.core.loader import is_immutable_revision


class SentenceTransformerTF5DenseAdapter(SentenceTransformerDenseAdapter):
    """``SentenceTransformerDenseAdapter`` on transformers 5.

    Unlike its parent, it runs a checkpoint's own code only when the profile
    sets ``trust_remote_code: true``, and then only from a local path or an
    immutable revision.
    """

    spec = AdapterSpec(
        inputs=("text",),
        outputs=("dense",),
        unload_fields=("_model", "_dense_dim"),
    )

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        trust_remote_code: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            **kwargs,
        )

    def load(self, device: str) -> None:
        if (
            self._trust_remote_code
            and not Path(self._model_name_or_path).exists()
            and not is_immutable_revision(self._revision)
        ):
            raise ValueError(
                "Remote-code model loads require an immutable 40-character revision; local model paths are exempt"
            )
        super().load(device)
