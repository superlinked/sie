"""The adapter LoRA hooks for a profile whose runtime-LoRA lifecycle lives in ``self._lora``.

An opt-in runtime-LoRA adapter lists this mixin before its ordinary adapter class, so these
hooks replace the base adapter's refusals. The runtime owns declarations, snapshots,
residency and selection. The adapter only forwards to it.
"""

from __future__ import annotations

from typing import Protocol

from sie_server.adapters.lora import LoraRuntimeConfig


class LoraRuntime(Protocol):
    """The lifecycle a runtime-LoRA adapter forwards to."""

    def runtime_config(self) -> LoraRuntimeConfig: ...

    def fetch(self, name: str, revision: str | None = None) -> str: ...

    def discard(self, name: str) -> None: ...

    def load(self, name: str, revision: str | None = None, *, source: str | None = None) -> int: ...

    def unload(self, name: str) -> None: ...

    def select(self, name: str | None) -> None: ...


class LoraRuntimeDelegation:
    """Forward the adapter LoRA hooks to ``self._lora``."""

    _lora: LoraRuntime

    def supports_lora(self) -> bool:
        return True

    def supports_hot_lora_reload(self) -> bool:
        return True

    def lora_runtime_config(self) -> LoraRuntimeConfig:
        return self._lora.runtime_config()

    def fetch_lora(self, lora_path: str, revision: str | None = None) -> str:
        return self._lora.fetch(lora_path, revision)

    def discard_lora_source(self, lora_path: str) -> None:
        self._lora.discard(lora_path)

    def load_lora(self, lora_path: str, revision: str | None = None, *, source: str | None = None) -> int:
        return self._lora.load(lora_path, revision, source=source)

    def unload_lora(self, lora_name: str) -> None:
        self._lora.unload(lora_name)

    def set_active_lora(self, lora_name: str | None) -> None:
        self._lora.select(lora_name)
