from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import msgspec
import numpy as np
import pytest
import sie_server.api.ws as ws_module
import sie_server.core.numerical_snapshot as numerical_snapshot_module
import sie_server.ipc_server as ipc_server_module
import yaml
from sie_config.model_registry import ModelRegistry as ConfigModelRegistry
from sie_sdk.bundle_utils import match_bundle_models
from sie_server.api.ws import BundleConfigView, compute_bundle_config_hash_cached
from sie_server.config.equivalence import model_contract_digest
from sie_server.config.model import ModelConfig
from sie_server.core.inference_output import ExtractOutput, ScoreOutput
from sie_server.core.profile_identity import runtime_instance_id
from sie_server.core.readiness import mark_not_ready, mark_ready, register_liveness_probe
from sie_server.core.registry import ModelRegistry
from sie_server.core.timing import RequestTiming
from sie_server.core.worker.types import WorkerConfig, WorkerResult
from sie_server.ipc_server import IpcServer, IpcServerError
from sie_server.ipc_types import (
    IPC_VERSION,
    METHOD_PROCESS_GENERATE_WITH_EXECUTION_AUTHORITY_V1,
    METHOD_RUN_BATCH_WITH_EXECUTION_AUTHORITY_V1,
    ApplyModelConfigRequest,
    ApplyModelConfigResponse,
    BatchedF16MultivectorItem,
    BatchedF16MultivectorOutput,
    BatchOutcome,
    DenseOutput,
    DrainResponse,
    EnsureModelReadyResponse,
    GenerateEvent,
    IpcResponseChunkV1,
    ItemOutcome,
    ModelDescriptor,
    MultivectorOutput,
    NumericalAdmissionObservation,
    NumericalProfileObservation,
    NumericalProfileSnapshotRequest,
    NumericalProfileSnapshotResponse,
    PingResponse,
    ProcessEncodeBatchRequest,
    ProcessExtractBatchRequest,
    ProcessGenerateRequest,
    ProcessScoreBatchRequest,
    RawOutput,
    ReplaceModelConfigEntry,
    ReplaceModelConfigsRequest,
    ReplaceModelConfigsResponse,
    ResponseEnvelope,
    RunBatchRequest,
    ScoreOutputRaw,
    SetPinnedModelsRequest,
    SetPinnedModelsResponse,
    SignalGenerateCancelRequest,
    SignalGenerateCancelResponse,
    SparseOutput,
    UnitCounts,
    WorkerCapabilitiesResponse,
)
from sie_server.observability import worker_telemetry
from sie_server.queue_executor import QueueExecutor

_LEN_STRUCT = struct.Struct("!I")


def _pinned_execution_server(monkeypatch: pytest.MonkeyPatch) -> tuple[IpcServer, ModelRegistry, str]:
    registry = ModelRegistry(enable_hot_reload=False)
    registry.add_config(ModelConfig(**yaml.safe_load(_qwen_default_only_yaml())))
    monkeypatch.setattr(
        ws_module,
        "_bundle_adapter_modules",
        lambda _bundle: frozenset({"sie_server.adapters.sglang.generation"}),
    )
    executor = QueueExecutor(registry)
    server = IpcServer(_short_sock_path(), executor, worker_id="w", bundle_id="sglang")
    return server, registry, executor.bundle_config_view("sglang").bundle_config_hash


@pytest.mark.parametrize("method", ["encode", "score", "extract", "run_batch"])
@pytest.mark.parametrize("authority", ["valid", "legacy", "stale", "missing_bundle", "unsupported", "mixed"])
async def test_ipc_batch_execution_checks_live_authority_before_inputs(
    monkeypatch: pytest.MonkeyPatch, method: str, authority: str
) -> None:
    server, registry, expected = _pinned_execution_server(monkeypatch)
    model_id = "Qwen/Qwen3.6-27B"
    item = {
        "work_item_id": "req.0",
        "request_id": "req",
        "item_index": 0,
        "total_items": 1,
        "timestamp": 1.0,
        "bundle_config_hash": expected if authority != "legacy" else None,
    }
    if authority == "stale":
        changed = ModelConfig.model_validate(registry.get_config(model_id).model_dump(mode="json"))
        changed.profiles["default"].max_batch_tokens += 1
        registry.add_config(changed)
    elif authority == "missing_bundle":
        server._bundle_id = ""
    elif authority == "unsupported":
        monkeypatch.setattr(server._executor, "bundle_config_view", lambda _: BundleConfigView(expected, [model_id]))
    op = "encode" if method == "run_batch" else method
    item.update(
        {"query_item": {"text": "query"}, "score_items": [{"text": "doc"}]}
        if op == "score"
        else {"item": {"text": "secret-input"}}
    )
    items = [item]
    if authority == "mixed":
        items.append({**item, "work_item_id": "req.1", "item_index": 1, "bundle_config_hash": "stale"})
    request_type = {
        "encode": ProcessEncodeBatchRequest,
        "score": ProcessScoreBatchRequest,
        "extract": ProcessExtractBatchRequest,
        "run_batch": RunBatchRequest,
    }[method]
    body = {"model_id": model_id, "items": items}
    if method == "run_batch":
        body.update(batch_id=1, lora_key="", total_cost=1)
        body["items"] = [
            {
                "op": "encode",
                "encode": value,
                "work_item_id": value["work_item_id"],
                "request_id": value["request_id"],
                "item_index": value["item_index"],
            }
            for value in items
        ]
    request = msgspec.convert(body, type=request_type)
    inference = AsyncMock(return_value=BatchOutcome(outcomes=[]))
    monkeypatch.setattr(server._executor, f"process_{op}_batch", inference)
    outcome = await getattr(server, f"_handle_{'run_batch' if method == 'run_batch' else 'process_' + method}")(request)
    if authority in {"valid", "legacy"}:
        inference.assert_awaited_once()
    else:
        inference.assert_not_awaited()
        assert len(outcome.outcomes) == len(items)
        assert all(value.disposition == "nak_retry" for value in outcome.outcomes)
        assert all(value.result_msgpack is None and value.units is None for value in outcome.outcomes)


async def test_ipc_uses_control_plane_scope_rather_than_ping_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    server, registry, _ = _pinned_execution_server(monkeypatch)
    config = ModelConfig.model_validate(registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json"))
    alternate = type(config.profiles["default"]).model_validate(config.profiles["default"].model_dump(mode="json"))
    alternate.adapter_path = "sie_server.adapters.mlx.generation:MLXGenerationAdapter"
    config.profiles["alternate"] = alternate
    registry.add_config(config)
    server._executor._record_control_plane_adapters(
        "sglang", ["sie_server.adapters.sglang.generation", "sie_server.adapters.mlx.generation"]
    )
    authority = server._executor.bundle_config_view("sglang")
    assert authority.bundle_config_hash != server._executor.compute_bundle_config_hash("sglang")
    async with server._execution_config(config.sie_id, [authority.bundle_config_hash]) as valid:
        assert valid


async def test_a_registry_profile_outside_the_bundle_hash_cannot_execute_pinned_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, registry, expected = _pinned_execution_server(monkeypatch)
    raw = registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json")
    raw["profiles"]["alternate"] = {
        **raw["profiles"]["default"],
        "adapter_path": "sie_server.adapters.mlx.generation:MLXGenerationAdapter",
    }
    registry.add_config(ModelConfig.model_validate(raw))
    assert registry.has_model(raw["sie_id"] + ":alternate")
    assert server._executor.bundle_config_view("sglang").bundle_config_hash == expected
    assert server._executor.bundle_config_view("sglang").unsupported_models == []
    async with server._execution_config(raw["sie_id"] + ":alternate", [expected]) as valid:
        assert not valid
    async with server._execution_config(raw["sie_id"], [expected]) as valid:
        assert valid


async def test_ipc_inference_holds_live_configuration_until_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    server, registry, expected = _pinned_execution_server(monkeypatch)
    config = ModelConfig.model_validate(registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json"))
    config.profiles["default"].max_batch_tokens += 1
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def execute(_request: ProcessEncodeBatchRequest) -> BatchOutcome:
        entered.set()
        await finish.wait()
        assert server._executor.bundle_config_view("sglang").bundle_config_hash == expected
        return BatchOutcome(outcomes=[])

    monkeypatch.setattr(server._executor, "process_encode_batch", execute)
    req = msgspec.convert(
        {
            "model_id": config.sie_id,
            "items": [
                {
                    "work_item_id": "r.0",
                    "request_id": "r",
                    "item_index": 0,
                    "total_items": 1,
                    "timestamp": 1.0,
                    "item": {"text": "secret"},
                    "bundle_config_hash": expected,
                }
            ],
        },
        type=ProcessEncodeBatchRequest,
    )
    inference = asyncio.create_task(server._handle_process_encode(req))
    await entered.wait()
    reload = asyncio.create_task(registry.add_config_async(config))
    await asyncio.sleep(0)
    assert not reload.done()
    finish.set()
    await asyncio.wait_for(asyncio.gather(inference, reload), 1)
    assert server._executor.bundle_config_view("sglang").bundle_config_hash != expected


@pytest.mark.parametrize("authority", ["stale", "missing_bundle", "different_model", "grammar_rewrite"])
async def test_pinned_generation_refuses_before_processor_or_prewarm(
    monkeypatch: pytest.MonkeyPatch, authority: str
) -> None:
    server, _registry, expected = _pinned_execution_server(monkeypatch)
    model_id = "Qwen/Qwen3.6-27B"
    work_item = {"model_id": model_id, "bundle_config_hash": expected, "generate": {"prompt": "secret"}}
    if authority == "stale":
        work_item["bundle_config_hash"] = "stale"
    elif authority == "missing_bundle":
        server._bundle_id = ""
    elif authority == "different_model":
        work_item["model_id"] = "other/model"
    else:
        work_item["generate"]["grammar"] = {"type": "json"}
        monkeypatch.setattr(
            ipc_server_module, "resolve_grammar_serving_model", lambda _registry, _model: model_id + ":remote"
        )
    processor = AsyncMock()
    monkeypatch.setattr(server, "_get_streaming_processor", processor)
    writer = _CapturingWriter()
    await server._handle_process_generate(
        ProcessGenerateRequest(model_id=model_id, work_item_msgpack=msgpack.packb(work_item, use_bin_type=True)),
        request_id="ipc-r",
        writer=writer,
    )
    processor.assert_not_awaited()
    assert [frame["body"]["kind"] for frame in _decode_written_frames(writer)] == ["nak", "done"]


async def test_generation_retains_config_until_stream_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    server, registry, expected = _pinned_execution_server(monkeypatch)
    config = ModelConfig.model_validate(registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json"))
    entered = asyncio.Event()
    processor = MagicMock()

    async def stream(_message: object, _model: str) -> None:
        entered.set()
        await asyncio.Event().wait()

    processor.process = AsyncMock(side_effect=stream)
    monkeypatch.setattr(server, "_get_streaming_processor", AsyncMock(return_value=processor))
    work_item = {"model_id": config.sie_id, "bundle_config_hash": expected, "generate": {"prompt": "secret"}}
    task = asyncio.create_task(
        server._handle_process_generate(
            ProcessGenerateRequest(
                model_id=config.sie_id, work_item_msgpack=msgpack.packb(work_item, use_bin_type=True)
            ),
            request_id="ipc-r",
            writer=_CapturingWriter(),
        )
    )
    await asyncio.wait_for(entered.wait(), 1)
    config.profiles["default"].max_batch_tokens += 1
    writer = asyncio.create_task(registry.add_config_async(config))
    await asyncio.sleep(0)
    assert not writer.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(writer, 1)
    assert server._executor.bundle_config_view("sglang").bundle_config_hash != expected


async def test_pinned_generation_settles_an_unavailable_grammar_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    server, registry, _ = _pinned_execution_server(monkeypatch)
    raw = registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json")
    raw["tasks"]["generate"]["grammar_profile"] = "missing"
    raw["profiles"]["missing"] = {**raw["profiles"]["default"]}
    registry.add_config(ModelConfig.model_validate(raw))
    registry._configs.pop(raw["sie_id"] + ":missing")
    expected = server._executor.bundle_config_view("sglang").bundle_config_hash
    work_item = {
        "model_id": raw["sie_id"],
        "request_id": "req",
        "reply_subject": "reply.req",
        "bundle_config_hash": expected,
        "generate": {"prompt": "secret", "grammar": {"kind": "json_schema", "value": {"type": "object"}}},
    }
    load = AsyncMock()
    monkeypatch.setattr(registry, "load_async", load)
    writer = _CapturingWriter()
    await server._handle_process_generate(
        ProcessGenerateRequest(model_id=raw["sie_id"], work_item_msgpack=msgpack.packb(work_item, use_bin_type=True)),
        request_id="ipc-r",
        writer=writer,
        require_authority=True,
    )
    events = [frame["body"] for frame in _decode_written_frames(writer)]
    assert [event["kind"] for event in events] == ["in_progress", "publish", "ack", "done"]
    terminal = msgpack.unpackb(events[1]["payload"], raw=False)
    assert terminal["error"]["code"] == "unsupported_field"
    assert terminal["error"]["param"] == "grammar"
    load.assert_not_awaited()


async def test_exported_routing_validation_keeps_ipc_loop_responsive(monkeypatch: pytest.MonkeyPatch) -> None:
    server, registry, _ = _pinned_execution_server(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def validate(*_args, **_kwargs) -> None:
        entered.set()
        release.wait(2)
        finished.set()

    monkeypatch.setattr("sie_server.queue_executor.validate_model_routing", validate)
    request = ReplaceModelConfigsRequest(
        bundle_id="sglang",
        epoch=1,
        bundle_config_hash="",
        models=[ReplaceModelConfigEntry(model_id="Qwen/Qwen3.6-27B", model_config=_qwen_default_only_yaml())],
    )
    task = asyncio.create_task(server._executor.replace_model_configs(request))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        assert not finished.is_set()
        assert registry.has_model("Qwen/Qwen3.6-27B")
    finally:
        release.set()
        await asyncio.wait_for(task, 1)


@pytest.mark.parametrize("shape", ["generate", "options"])
async def test_an_unchanged_bundle_hash_cannot_reinterpret_a_grammar_target(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    server, registry, _ = _pinned_execution_server(monkeypatch)
    raw = registry.get_config("Qwen/Qwen3.6-27B").model_dump(mode="json")
    raw["profiles"]["alternate"] = {
        **raw["profiles"]["default"],
        "adapter_path": "sie_server.adapters.mlx.generation:MLXGenerationAdapter",
    }
    registry.add_config(ModelConfig.model_validate(raw))
    expected = server._executor.bundle_config_view("sglang").bundle_config_hash
    raw["tasks"]["generate"]["grammar_profile"] = "alternate"
    await registry.add_config_async(ModelConfig.model_validate(raw))
    assert server._executor.bundle_config_view("sglang").bundle_config_hash == expected
    assert ipc_server_module.resolve_grammar_serving_model(registry, raw["sie_id"]) == raw["sie_id"] + ":alternate"
    processor = AsyncMock()
    monkeypatch.setattr(server, "_get_streaming_processor", processor)
    work_item = {
        "model_id": raw["sie_id"],
        "bundle_config_hash": expected,
        "generate": {"prompt": "secret", "grammar": {"type": "json"}},
    }
    if shape == "options":
        work_item["options"] = work_item.pop("generate")
        work_item["generate"] = None
    writer = _CapturingWriter()
    await server._handle_process_generate(
        ProcessGenerateRequest(model_id=raw["sie_id"], work_item_msgpack=msgpack.packb(work_item, use_bin_type=True)),
        request_id="ipc-r",
        writer=writer,
    )
    processor.assert_not_awaited()
    assert [frame["body"]["kind"] for frame in _decode_written_frames(writer)] == ["nak", "done"]


@pytest.mark.parametrize("operation", ["score", "extract"])
async def test_run_batch_checks_the_payload_selected_by_its_operation(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    server, _registry, expected = _pinned_execution_server(monkeypatch)
    common = {"work_item_id": "r.0", "request_id": "r", "item_index": 0, "total_items": 1, "timestamp": 1.0}
    encode = {**common, "item": {"text": "decoy"}, "bundle_config_hash": expected}
    selected = {**common, "bundle_config_hash": "stale"}
    selected.update(
        {"query_item": {"text": "secret"}, "score_items": [{"text": "doc"}]}
        if operation == "score"
        else {"item": {"text": "secret"}}
    )
    req = msgspec.convert(
        {
            "model_id": "Qwen/Qwen3.6-27B",
            "batch_id": 1,
            "lora_key": "",
            "total_cost": 1,
            "items": [
                {
                    "op": operation,
                    "encode": encode,
                    operation: selected,
                    "work_item_id": "r.0",
                    "request_id": "r",
                    "item_index": 0,
                }
            ],
        },
        type=RunBatchRequest,
    )
    inference = AsyncMock(return_value=BatchOutcome(outcomes=[]))
    monkeypatch.setattr(server._executor, f"process_{operation}_batch", inference)
    result = await server._handle_run_batch(req)
    inference.assert_not_awaited()
    assert [item.disposition for item in result.outcomes] == ["nak_retry"]


def _short_sock_path() -> Path:
    """Return a UDS path short enough for AF_UNIX on macOS (~104 char limit).

    pytest's ``tmp_path`` ends up under ``/private/var/folders/.../`` which
    overshoots the limit — put sockets in ``/tmp`` with a short random name.
    """
    base = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    # Fall back to /tmp if TMPDIR is itself too long (macOS default TMPDIR is).
    if len(str(base)) > 20:
        base = Path("/tmp")  # noqa: S108
    return base / f"sie-{uuid.uuid4().hex[:12]}.sock"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


class _Client:
    """Minimal UDS IPC client used only by these tests."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, path: Path) -> _Client:
        r, w = await asyncio.open_unix_connection(str(path))
        return cls(r, w)

    async def close(self) -> None:
        self.writer.close()
        with contextlib.suppress(Exception):
            await self.writer.wait_closed()

    async def rpc(self, method: str, body: dict, *, request_id: str = "r1") -> dict:
        envelope = {
            "version": IPC_VERSION,
            "method": method,
            "request_id": request_id,
            "body": body,
        }
        payload = msgpack.packb(envelope, use_bin_type=True)
        self.writer.write(_LEN_STRUCT.pack(len(payload)) + payload)
        await self.writer.drain()

        header = await self.reader.readexactly(_LEN_STRUCT.size)
        (length,) = _LEN_STRUCT.unpack(header)
        resp_bytes = await self.reader.readexactly(length)
        return msgpack.unpackb(resp_bytes, raw=False)


class _ClosedWriter:
    def write(self, _payload: bytes) -> None:
        msg = "unable to perform operation on <UnixTransport closed=True>; the handler is closed"
        raise RuntimeError(msg)

    async def drain(self) -> None:
        return None


class _CapturingWriter:
    def __init__(self) -> None:
        self.buf = bytearray()

    def write(self, payload: bytes) -> None:
        self.buf.extend(payload)

    async def drain(self) -> None:
        return None


@pytest.mark.parametrize("op", ["encode", "score", "extract"])
@pytest.mark.parametrize("authority", ["valid", "stale", "missing", "empty", "decoy"])
async def test_authority_batch_method_never_falls_back_to_unpinned_execution(
    monkeypatch: pytest.MonkeyPatch, op: str, authority: str
) -> None:
    server, _, expected = _pinned_execution_server(monkeypatch)
    inference = AsyncMock(return_value=BatchOutcome(outcomes=[]))
    monkeypatch.setattr(server._executor, f"process_{op}_batch", inference)
    payload = {
        "work_item_id": "req.0",
        "request_id": "req",
        "item_index": 0,
        "total_items": 1,
        "timestamp": 1.0,
        "bundle_config_hash": {"valid": expected, "stale": "stale", "missing": None, "empty": "", "decoy": None}[
            authority
        ],
        "item": {"text": "secret-input"},
        "query_item": {"text": "query"},
        "score_items": [{"text": "doc"}],
    }
    item = {"op": op, op: payload, "work_item_id": "req.0", "request_id": "req", "item_index": 0}
    if authority == "decoy":
        item["score" if op != "score" else "encode"] = {**payload, "bundle_config_hash": expected}
    writer = _CapturingWriter()
    await server._dispatch_frame(
        msgpack.packb(
            {
                "version": IPC_VERSION,
                "method": METHOD_RUN_BATCH_WITH_EXECUTION_AUTHORITY_V1,
                "request_id": "req",
                "body": {
                    "model_id": "Qwen/Qwen3.6-27B",
                    "batch_id": 1,
                    "lora_key": "",
                    "total_cost": 1,
                    "items": [item],
                },
            },
            use_bin_type=True,
        ),
        cast("asyncio.StreamWriter", writer),
    )
    await asyncio.gather(*server._inflight)
    response = _decode_written_frames(writer)[0]
    if authority == "valid":
        assert response["ok"] is True
        inference.assert_awaited_once()
    else:
        inference.assert_not_awaited()
        if authority == "stale":
            assert response["body"]["outcomes"][0]["disposition"] == "nak_retry"
        else:
            assert response["ok"] is False
            assert "requires a nonempty hash" in response["error"]


@pytest.mark.parametrize("authority", ["valid", "stale", "missing", "empty"])
async def test_authority_generation_method_requires_live_hash_before_processor(
    monkeypatch: pytest.MonkeyPatch, authority: str
) -> None:
    server, _, expected = _pinned_execution_server(monkeypatch)
    inference = AsyncMock()
    monkeypatch.setattr(server, "_process_generate", inference)
    writer = _CapturingWriter()
    await server._run_method(
        METHOD_PROCESS_GENERATE_WITH_EXECUTION_AUTHORITY_V1,
        "req",
        {
            "model_id": "Qwen/Qwen3.6-27B",
            "work_item_msgpack": msgpack.packb(
                {
                    "model_id": "Qwen/Qwen3.6-27B",
                    "bundle_config_hash": {"valid": expected, "stale": "stale", "missing": None, "empty": ""}[
                        authority
                    ],
                    "generate": {"prompt": "secret-input"},
                },
                use_bin_type=True,
            ),
        },
        cast("asyncio.StreamWriter", writer),
    )
    if authority == "valid":
        inference.assert_awaited_once()
    else:
        inference.assert_not_awaited()
        frames = _decode_written_frames(writer)
        if authority == "stale":
            assert [frame["body"]["kind"] for frame in frames] == ["nak", "done"]
        else:
            assert frames[0]["ok"] is False
            assert "requires a nonempty generation hash" in frames[0]["error"]


def test_legacy_capability_response_does_not_authorize_execution() -> None:
    response = msgspec.convert({"has_generation_models": True}, type=WorkerCapabilitiesResponse)
    assert response.supports_execution_authority_v1 is False


def _decode_written_frames(writer: _CapturingWriter) -> list[dict]:
    frames: list[dict] = []
    offset = 0
    data = bytes(writer.buf)
    while offset < len(data):
        (length,) = _LEN_STRUCT.unpack(data[offset : offset + _LEN_STRUCT.size])
        offset += _LEN_STRUCT.size
        payload = data[offset : offset + length]
        offset += length
        frames.append(msgpack.unpackb(payload, raw=False))
    return frames


def _written_payloads(writer: _CapturingWriter) -> list[bytes]:
    payloads: list[bytes] = []
    offset = 0
    data = bytes(writer.buf)
    while offset < len(data):
        (length,) = _LEN_STRUCT.unpack(data[offset : offset + _LEN_STRUCT.size])
        offset += _LEN_STRUCT.size
        payloads.append(data[offset : offset + length])
        offset += length
    return payloads


def _make_executor() -> tuple[QueueExecutor, MagicMock]:
    reg = MagicMock()
    reg.model_names = ["test/model"]
    reg.device = "cpu"
    reg.loaded_model_names = ["test/model"]
    reg.loading_model_names = []
    reg.is_loaded.return_value = True
    reg.is_loading.return_value = False
    reg._config_version = 0
    config = MagicMock()
    config.sie_id = "test/model"
    config.outputs = ["dense"]
    config.tasks.generate = object()
    config.model_dump.return_value = {"sie_id": "test/model", "tasks": {"generate": {}}}
    config.resolve_profile.return_value.runtime = {}
    reg.get_config.return_value = config
    reg.get_configs_snapshot.return_value = {}
    return QueueExecutor(reg), reg


def _generation_config(model_id: str, *, revision: str = "v1", generation: bool = True) -> MagicMock:
    config = MagicMock()
    config.tasks.generate = object() if generation else None
    config.model_dump.return_value = {
        "sie_id": model_id,
        "revision": revision,
        "tasks": {"generate": {} if generation else None},
    }
    return config


@pytest.fixture(autouse=True)
def _reset_readiness_state() -> Iterator[None]:
    register_liveness_probe(None)
    mark_not_ready()
    yield
    register_liveness_probe(None)
    mark_not_ready()


def _qwen_profile_variant_yaml() -> str:
    return """
sie_id: Qwen/Qwen3.6-27B
hf_id: Qwen/Qwen3.6-27B
tasks:
  generate:
    context_length: 4096
    max_output_tokens: 4096
max_sequence_length: 4096
profiles:
  default:
    adapter_path: sie_server.adapters.sglang.generation:SGLangGenerationAdapter
    max_batch_tokens: 16384
    kv_budget_tokens: 8192
  rtx-pro-6000:
    adapter_path: sie_server.adapters.sglang.generation:SGLangGenerationAdapter
    max_batch_tokens: 32768
    kv_budget_tokens: 65536
    adapter_options:
      loadtime:
        max_seq_length: 32768
"""


def _qwen_default_only_yaml() -> str:
    return """
sie_id: Qwen/Qwen3.6-27B
hf_id: Qwen/Qwen3.6-27B
tasks:
  generate:
    context_length: 4096
    max_output_tokens: 4096
max_sequence_length: 4096
profiles:
  default:
    adapter_path: sie_server.adapters.sglang.generation:SGLangGenerationAdapter
    max_batch_tokens: 16384
    kv_budget_tokens: 8192
"""


def _qwen_real_colon_config_yaml() -> str:
    return """
sie_id: Qwen/Qwen3.6-27B:rtx-pro-6000
hf_id: Qwen/Qwen3.6-27B
tasks:
  generate:
    context_length: 32768
    max_output_tokens: 4096
max_sequence_length: 32768
profiles:
  default:
    adapter_path: sie_server.adapters.sglang.generation:SGLangGenerationAdapter
    max_batch_tokens: 32768
    kv_budget_tokens: 65536
    adapter_options:
      loadtime:
        max_seq_length: 32768
"""


def _qwen_invalid_legacy_lora_yaml() -> str:
    return """
sie_id: Qwen/Qwen3.6-27B
hf_id: Qwen/Qwen3.6-27B
tasks:
  generate:
    context_length: 4096
    max_output_tokens: 4096
max_sequence_length: 4096
profiles:
  default:
    adapter_path: sie_server.adapters.sglang.generation:SGLangGenerationAdapter
    max_batch_tokens: 16384
    kv_budget_tokens: 8192
    adapter_options:
      runtime:
        lora_id: legacy-lora
"""


def _worker_telemetry_model_yaml(
    model_id: str,
    *,
    default_adapter: str = "sie_server.adapters.sentence_transformer:Adapter",
    accelerated_adapter: str | None = None,
) -> str:
    accelerated_profile = ""
    if accelerated_adapter is not None:
        accelerated_profile = f"""
  accelerated:
    adapter_path: {accelerated_adapter}
    max_batch_tokens: 8192
"""
    return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: {default_adapter}
    max_batch_tokens: 4096
{accelerated_profile}
"""


@pytest.fixture
async def server_and_path():
    executor, _reg = _make_executor()
    sock = _short_sock_path()
    srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
    await srv.start()
    try:
        yield srv, sock
    finally:
        await srv.stop(drain_timeout_s=1.0)


@pytest.fixture
def socket_directory(request: pytest.FixtureRequest) -> Iterator[Path]:
    directory = _short_sock_path().with_suffix("")
    directory.mkdir(mode=0o700)
    try:
        subprocess.run(["/bin/chmod", "+a", request.param, str(directory)], check=True)  # noqa: S603
        yield directory
    finally:
        subprocess.run(["/bin/chmod", "-RN", str(directory)], check=True)  # noqa: S603
        shutil.rmtree(directory)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS access control lists, set with chmod +a")
class TestSocketDirectoryAccessControlList:
    @pytest.mark.parametrize("socket_directory", ["everyone allow read,write,file_inherit"], indirect=True)
    async def test_a_directory_whose_allow_entry_a_socket_would_inherit_is_refused(
        self, socket_directory: Path
    ) -> None:
        executor, _reg = _make_executor()
        server = IpcServer(socket_directory / "ipc.sock", executor, worker_id="w")

        with pytest.raises(PermissionError, match=f"ls -led {socket_directory}.*SIE_IPC_SOCKET_PATH"):
            await server.start()
        assert not (socket_directory / "ipc.sock").exists()

    @pytest.mark.parametrize("socket_directory", ["everyone allow read,write,file_inherit"], indirect=True)
    async def test_a_refused_directory_keeps_the_socket_already_there(self, socket_directory: Path) -> None:
        path = socket_directory / "ipc.sock"
        with socket.socket(socket.AF_UNIX) as running:
            running.bind(str(path))
            bound = path.stat().st_ino
            executor, _reg = _make_executor()
            server = IpcServer(path, executor, worker_id="w")

            with pytest.raises(PermissionError):
                await server.start()
            assert path.stat().st_ino == bound

    @pytest.mark.parametrize("socket_directory", ["everyone deny delete"], indirect=True)
    async def test_a_directory_with_only_a_deny_entry_is_accepted(self, socket_directory: Path) -> None:
        executor, _reg = _make_executor()
        server = IpcServer(socket_directory / "ipc.sock", executor, worker_id="w")

        await server.start()
        try:
            assert stat.S_IMODE((socket_directory / "ipc.sock").stat().st_mode) == 0o600
        finally:
            await server.stop(drain_timeout_s=1.0)


# -----------------------------------------------------------------------------
# Transport / framing
# -----------------------------------------------------------------------------


def _batch_outcome(n: int) -> BatchOutcome:
    return BatchOutcome(
        outcomes=[
            ItemOutcome(
                work_item_id=f"w{i}",
                request_id=f"req{i}",
                item_index=i,
                disposition="publish_and_ack",
                result_msgpack=msgpack.packb({"embedding": [0.25, -1.5, i]}, use_bin_type=True),
                inference_ms=1.0 / (i + 3),
                tokenization_ms=0.125,
                raw_output=RawOutput(dense=DenseOutput(values=[0.1 * i, -0.3, 1e-7, 3.5], dim=4)),
                units=UnitCounts(input_tokens=17 + i, output_tokens=0),
            )
            for i in range(n)
        ]
    )


_RESPONSE_BODY_CASES = [
    pytest.param(
        PingResponse(timestamp_ms=1712.5, worker_id="w", ready=True, loaded_models=["m"], loading_models=["n"]),
        id="ping",
    ),
    pytest.param(
        EnsureModelReadyResponse(
            state="ready",
            batch_budget=32,
            descriptor=ModelDescriptor(
                tokenizer_path="/hf/tokenizer.json", max_seq_len=512, output_types=["dense"], supports_run_batch=True
            ),
            max_batch_tokens=8192,
        ),
        id="ensure_model_ready",
    ),
    pytest.param(
        WorkerCapabilitiesResponse(
            supports_execution_authority_v1=True, generation_models=["g"], supported_models=["a", "b"]
        ),
        id="worker_capabilities",
    ),
    pytest.param(
        NumericalProfileSnapshotResponse(
            runtime_instance_id="rt-1",
            profiles=[
                NumericalProfileObservation(model_id="defaults-only"),
                NumericalProfileObservation(
                    model_id="m",
                    local_identity="m:default",
                    model_contract_sha256="a" * 64,
                    admission=NumericalAdmissionObservation(
                        sha256="b" * 64,
                        kind="k",
                        local_identities=["m:default"],
                        model_contract_sha256="a" * 64,
                        outputs=["dense"],
                        expires_at_unix_ms=1_900_000_000_000,
                    ),
                ),
            ],
            complete=True,
        ),
        id="numerical_profile_snapshot",
    ),
    pytest.param(
        ApplyModelConfigResponse(applied=True, bundle_config_hash="h", config_version=7, unsupported_models=["x"]),
        id="apply_model_config",
    ),
    pytest.param(
        ReplaceModelConfigsResponse(
            applied=True, bundle_config_hash="h", config_version=3, applied_models=["m"], applied_profiles=["m:p"]
        ),
        id="replace_model_configs",
    ),
    pytest.param(SetPinnedModelsResponse(applied=True, pinned_count=2), id="set_pinned_models"),
    pytest.param(SignalGenerateCancelResponse(matched=True), id="signal_generate_cancel"),
    pytest.param(DrainResponse(), id="drain"),
    pytest.param(
        GenerateEvent(kind="publish", reply_subject="_INBOX.1", payload=b"\x00\xfftok", delay_ms=5),
        id="generate_event",
    ),
    pytest.param(_batch_outcome(64), id="batch_outcome_64"),
    pytest.param(_batch_outcome(128), id="batch_outcome_128"),
    pytest.param(
        BatchOutcome(
            outcomes=_batch_outcome(2).outcomes,
            batched_f16_multivectors=[
                BatchedF16MultivectorOutput(
                    values_f16=bytes(range(256)) * 4,
                    items=[
                        BatchedF16MultivectorItem(
                            work_item_id="w0", byte_offset=0, byte_len=512, num_tokens=2, token_dims=128
                        ),
                        BatchedF16MultivectorItem(
                            work_item_id="w1", byte_offset=512, byte_len=512, num_tokens=2, token_dims=128
                        ),
                    ],
                )
            ],
        ),
        id="batch_outcome_f16_multivectors",
    ),
    pytest.param(
        BatchOutcome(
            outcomes=[
                ItemOutcome(
                    work_item_id="w-score",
                    request_id="req-2",
                    item_index=0,
                    disposition="publish_and_ack",
                    raw_output=RawOutput(score=ScoreOutputRaw(scores=[0.9, -0.0, 1e-310], item_ids=["a", "b", "c"])),
                    units=UnitCounts(input_tokens=7, pairs=3, content_input_tokens=5),
                ),
                ItemOutcome(
                    work_item_id="w-sparse",
                    request_id="req-2",
                    item_index=1,
                    disposition="publish_and_ack",
                    raw_output=RawOutput(sparse=SparseOutput(indices=[0, 2**31 - 1], values=[0.5, -1.25], dims=None)),
                    units=UnitCounts(pages=2, images=1, audio_ms=1500, output_tokens=40),
                ),
                ItemOutcome(
                    work_item_id="w-multi",
                    request_id="req-2",
                    item_index=2,
                    disposition="publish_and_ack",
                    raw_output=RawOutput(
                        multivector=MultivectorOutput(
                            values=[0.1] * 20, num_tokens=10, token_dims=2, dtype="float16", values_f16=b"\x00\x3c"
                        )
                    ),
                ),
                ItemOutcome(
                    work_item_id="w-err",
                    request_id="req-2",
                    item_index=3,
                    disposition="nak_retry",
                    nak_delay_ms=250,
                    error="overloaded",
                    error_code="resource_exhausted",
                    retry_after_s=2,
                ),
            ]
        ),
        id="batch_outcome_raw_variants_and_errors",
    ),
    pytest.param(
        GenerateEvent(kind="nak", delay_ms=-1, error="cancelled"),
        id="generate_event_error",
    ),
]


@pytest.mark.parametrize(
    ("ok", "body", "error"),
    [pytest.param(True, case.values[0], None, id=case.id) for case in _RESPONSE_BODY_CASES]
    + [pytest.param(False, None, "boom", id="error_envelope")],
)
def test_response_frame_bytes_match_the_legacy_wire(ok: bool, body: msgspec.Struct | None, error: str | None) -> None:
    # The legacy packb(to_builtins(...)) expression is the wire contract the Rust sidecar decodes.
    legacy = msgpack.packb(
        {
            "version": IPC_VERSION,
            "request_id": "r1",
            "ok": ok,
            "body": None if body is None else msgspec.to_builtins(body, builtin_types=(bytes, memoryview)),
            "error": error,
        },
        use_bin_type=True,
    )

    actual = ipc_server_module._encode_response_envelope(
        ResponseEnvelope(version=IPC_VERSION, request_id="r1", ok=ok, body=body, error=error)  # type: ignore[arg-type]
    )

    assert msgpack.unpackb(actual, raw=False) == msgpack.unpackb(legacy, raw=False)
    assert actual == legacy


class TestFraming:
    @pytest.mark.asyncio
    async def test_small_negotiated_response_preserves_legacy_bytes(self) -> None:
        executor, _reg = _make_executor()
        server = IpcServer(_short_sock_path(), executor, worker_id="w")
        writer = _CapturingWriter()
        envelope = ResponseEnvelope(
            version=IPC_VERSION,
            request_id="r-small",
            ok=True,
            body={"value": [1, 2, 3]},
        )
        expected = msgpack.packb(
            {
                "version": IPC_VERSION,
                "request_id": "r-small",
                "ok": True,
                "body": {"value": [1, 2, 3]},
                "error": None,
            },
            use_bin_type=True,
        )

        await server._write_response_envelope(
            writer,  # type: ignore[arg-type]
            envelope,
            accepts_response_chunks_v1=True,
        )

        assert _written_payloads(writer) == [expected]

    @pytest.mark.asyncio
    async def test_oversized_negotiated_response_chunks_exact_serialized_bytes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ipc_server_module, "_MAX_FRAME_BYTES", 512)
        monkeypatch.setattr(ipc_server_module, "_IPC_RESPONSE_CHUNK_PAYLOAD_BYTES", 128)
        monkeypatch.setattr(ipc_server_module, "_MAX_CHUNKED_IPC_RESPONSE_BYTES", 4096)
        executor, _reg = _make_executor()
        server = IpcServer(_short_sock_path(), executor, worker_id="w")
        writer = _CapturingWriter()
        envelope = ResponseEnvelope(
            version=IPC_VERSION,
            request_id="r-large",
            ok=True,
            body={"blob": b"x" * 1200},
        )
        expected = msgpack.packb(
            {
                "version": IPC_VERSION,
                "request_id": "r-large",
                "ok": True,
                "body": {"blob": b"x" * 1200},
                "error": None,
            },
            use_bin_type=True,
        )

        await server._write_response_envelope(
            writer,  # type: ignore[arg-type]
            envelope,
            accepts_response_chunks_v1=True,
        )

        frames = _decode_written_frames(writer)
        assert len(frames) > 1
        assert all(frame["kind"] == "ipc_response_chunk_v1" for frame in frames)
        assert [frame["chunk_index"] for frame in frames] == list(range(len(frames)))
        assert all(frame["chunk_count"] == len(frames) for frame in frames)
        assert all(frame["total_bytes"] == len(expected) for frame in frames)
        assert all(frame["transfer_digest"] == hashlib.sha256(expected).digest() for frame in frames)
        assert b"".join(frame["payload"] for frame in frames) == expected
        assert all(len(payload) <= 512 for payload in _written_payloads(writer))

    def test_chunk_builtins_preserve_memoryview_as_msgpack_binary(self) -> None:
        payload = b"abcdef"
        chunk = IpcResponseChunkV1(
            version=IPC_VERSION,
            request_id="r-view",
            transfer_digest=b"0" * 32,
            chunk_index=0,
            chunk_count=1,
            total_bytes=len(payload),
            payload=cast("bytes", memoryview(payload)[1:4]),
        )

        builtins = ipc_server_module._to_builtins(chunk)
        assert isinstance(builtins["payload"], memoryview)
        encoded = msgpack.packb(builtins, use_bin_type=True)
        assert msgpack.unpackb(encoded, raw=False)["payload"] == b"bcd"
        assert msgspec.msgpack.Decoder(IpcResponseChunkV1).decode(encoded).payload == b"bcd"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("capability", [False, 1, "true", None])
    async def test_oversized_response_without_exact_v1_capability_returns_compact_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capability: object,
    ) -> None:
        monkeypatch.setattr(ipc_server_module, "_MAX_FRAME_BYTES", 512)
        executor, _reg = _make_executor()
        server = IpcServer(_short_sock_path(), executor, worker_id="w")
        writer = _CapturingWriter()
        envelope = ResponseEnvelope(
            version=IPC_VERSION,
            request_id="r-large",
            ok=True,
            body={"blob": b"x" * 1200},
        )

        await server._write_response_envelope(
            writer,  # type: ignore[arg-type]
            envelope,
            accepts_response_chunks_v1=capability is True,
        )

        frames = _decode_written_frames(writer)
        assert len(frames) == 1
        assert frames[0]["ok"] is False
        assert frames[0]["request_id"] == "r-large"
        assert "not negotiated" in frames[0]["error"]

    @pytest.mark.asyncio
    async def test_negotiated_response_over_logical_bound_returns_compact_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ipc_server_module, "_MAX_FRAME_BYTES", 512)
        monkeypatch.setattr(ipc_server_module, "_IPC_RESPONSE_CHUNK_PAYLOAD_BYTES", 128)
        monkeypatch.setattr(ipc_server_module, "_MAX_CHUNKED_IPC_RESPONSE_BYTES", 800)
        executor, _reg = _make_executor()
        server = IpcServer(_short_sock_path(), executor, worker_id="w")
        writer = _CapturingWriter()
        envelope = ResponseEnvelope(
            version=IPC_VERSION,
            request_id="r-overbound",
            ok=True,
            body={"blob": b"x" * 1200},
        )

        await server._write_response_envelope(
            writer,  # type: ignore[arg-type]
            envelope,
            accepts_response_chunks_v1=True,
        )

        frames = _decode_written_frames(writer)
        assert len(frames) == 1
        assert frames[0]["ok"] is False
        assert "bounds" in frames[0]["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("wire_value", "expected"),
        [(True, True), (False, False), (1, False), ("true", False), (None, False)],
    )
    async def test_request_response_chunk_capability_is_exact_v1_boolean(
        self,
        wire_value: object,
        expected: bool,
    ) -> None:
        executor, _reg = _make_executor()
        server = IpcServer(_short_sock_path(), executor, worker_id="w")
        writer = _CapturingWriter()
        frame = msgpack.packb(
            {
                "version": IPC_VERSION,
                "method": "Ping",
                "request_id": "r-cap",
                "body": {"timestamp_ms": 1.0},
                "accepts_ipc_response_chunks_v1": wire_value,
            },
            use_bin_type=True,
        )

        with patch.object(server, "_run_method", new=AsyncMock()) as run_method:
            await server._dispatch_frame(frame, writer)  # type: ignore[arg-type]

        run_method.assert_awaited_once_with(
            "Ping",
            "r-cap",
            {"timestamp_ms": 1.0},
            writer,
            accepts_response_chunks_v1=expected,
        )

    @pytest.mark.asyncio
    async def test_ping_roundtrip(self, server_and_path) -> None:
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("Ping", {"timestamp_ms": 123.0})
            assert resp["ok"] is True
            assert resp["version"] == IPC_VERSION
            assert resp["request_id"] == "r1"
            assert resp["body"]["timestamp_ms"] == 123.0
            assert resp["body"]["worker_id"] == "worker-test"
            assert resp["body"]["ready"] is False
            assert resp["body"]["bundle_config_hash"] == ""
            assert resp["body"]["loaded_models"] == ["test/model"]
            assert resp["body"]["loading_models"] == []
            assert resp["body"]["runtime_instance_id"] == runtime_instance_id()
            assert srv.is_heartbeat_fresh()
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_identity_ping_skips_the_gpu_check_and_is_no_heartbeat(
        self, server_and_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def gpu_check() -> bool:
            pytest.fail("identity ping ran the GPU check")

        monkeypatch.setattr(ipc_server_module, "gpu_is_healthy_async", gpu_check)
        monkeypatch.setattr(ipc_server_module, "is_ready", lambda: True)
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("Ping", {"timestamp_ms": 0.0, "identity_only": True})
            assert resp["ok"] is True
            assert resp["body"]["runtime_instance_id"] == runtime_instance_id()
            assert not srv.is_heartbeat_fresh()
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_ping_reports_ready_after_worker_ready(self, server_and_path) -> None:
        _srv, sock = server_and_path
        mark_ready()
        client = await _Client.connect(sock)
        try:
            with patch(
                "sie_server.ipc_server.gpu_is_healthy_async",
                new=AsyncMock(return_value=True),
            ) as health:
                resp = await client.rpc("Ping", {"timestamp_ms": 123.0})
            assert resp["ok"] is True
            assert resp["body"]["ready"] is True
            health.assert_awaited_once_with()
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_first_ping_reports_ready_with_the_sidecar_heartbeat_probe(self, server_and_path) -> None:
        srv, sock = server_and_path
        mark_ready()
        register_liveness_probe(srv.is_heartbeat_fresh)
        client = await _Client.connect(sock)
        try:
            with patch(
                "sie_server.ipc_server.gpu_is_healthy_async",
                new=AsyncMock(return_value=True),
            ):
                first = await client.rpc("Ping", {"timestamp_ms": 1.0})
                second = await client.rpc("Ping", {"timestamp_ms": 2.0})
            assert first["body"]["ready"] is True
            assert second["body"]["ready"] is True
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_ping_reports_not_ready_when_gpu_health_fails(self, server_and_path) -> None:
        _srv, sock = server_and_path
        mark_ready()
        client = await _Client.connect(sock)
        try:
            with patch(
                "sie_server.ipc_server.gpu_is_healthy_async",
                new=AsyncMock(return_value=False),
            ) as health:
                resp = await client.rpc("Ping", {"timestamp_ms": 123.0})
            assert resp["ok"] is True
            assert resp["body"]["ready"] is False
            health.assert_awaited_once_with()
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_ping_reports_not_ready_when_gpu_health_raises(self, server_and_path) -> None:
        _srv, sock = server_and_path
        mark_ready()
        client = await _Client.connect(sock)
        try:
            with patch(
                "sie_server.ipc_server.gpu_is_healthy_async",
                new=AsyncMock(side_effect=RuntimeError("nvml unavailable")),
            ) as health:
                resp = await client.rpc("Ping", {"timestamp_ms": 123.0})
            assert resp["ok"] is True
            assert resp["body"]["ready"] is False
            assert resp["body"]["loaded_models"] == ["test/model"]
            health.assert_awaited_once_with()
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_ping_reports_models_in_loading_and_omits_them_after_clear(self) -> None:
        registry = ModelRegistry(enable_hot_reload=False)
        registry._loading.add("org/loading-model")
        executor = QueueExecutor(registry)
        sock = _short_sock_path()
        async with IpcServer(sock, executor, worker_id="w"):
            client = await _Client.connect(sock)
            try:
                loading = await client.rpc("Ping", {"timestamp_ms": 1.0}, request_id="load")
                assert loading["ok"] is True
                assert loading["body"]["loading_models"] == ["org/loading-model"]
                registry._loading.discard("org/loading-model")
                cleared = await client.rpc("Ping", {"timestamp_ms": 2.0}, request_id="clear")
                assert cleared["body"]["loading_models"] == []
            finally:
                await client.close()

    @pytest.mark.asyncio
    async def test_multiple_requests_on_one_connection(self, server_and_path) -> None:
        _srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            r1 = await client.rpc("Ping", {"timestamp_ms": 1.0}, request_id="a")
            r2 = await client.rpc("Ping", {"timestamp_ms": 2.0}, request_id="b")
            assert r1["request_id"] == "a"
            assert r2["request_id"] == "b"
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_unknown_method_returns_error(self, server_and_path) -> None:
        _srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("NoSuchMethod", {})
            assert resp["ok"] is False
            assert "unknown method" in (resp["error"] or "")
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_bad_envelope_version_returns_error(self) -> None:
        executor, _reg = _make_executor()
        sock = _short_sock_path()
        async with IpcServer(sock, executor, worker_id="w"):
            client = await _Client.connect(sock)
            try:
                envelope = {"version": 999, "method": "Ping", "request_id": "r1", "body": {}}
                payload = msgpack.packb(envelope, use_bin_type=True)
                client.writer.write(_LEN_STRUCT.pack(len(payload)) + payload)
                await client.writer.drain()
                header = await client.reader.readexactly(_LEN_STRUCT.size)
                (length,) = _LEN_STRUCT.unpack(header)
                resp_bytes = await client.reader.readexactly(length)
                resp = msgpack.unpackb(resp_bytes, raw=False)
                assert resp["ok"] is False
                assert "unsupported version" in resp["error"]
            finally:
                await client.close()

    @pytest.mark.asyncio
    async def test_malformed_msgpack_closes_connection(self, server_and_path) -> None:
        _srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            client.writer.write(_LEN_STRUCT.pack(3) + b"\xff\xff\xff")
            await client.writer.drain()
            data = await client.reader.read(1)
            assert data == b""  # connection closed on protocol error
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_background_response_to_closed_peer_is_not_method_crash(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        executor, _reg = _make_executor()
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="w")

        caplog.set_level("INFO", logger="sie_server.ipc_server")
        await srv._run_method_task("Ping", "r1", {"timestamp_ms": 1.0}, _ClosedWriter())  # type: ignore[arg-type]

        messages = [record.getMessage() for record in caplog.records]
        assert any("IPC client disconnected before Ping response" in message for message in messages)
        assert not any("IPC method Ping crashed" in message for message in messages)


# -----------------------------------------------------------------------------
# EnsureModelReady
# -----------------------------------------------------------------------------


class TestEnsureModelReady:
    @pytest.mark.asyncio
    async def test_ready_model(self, server_and_path) -> None:
        _srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("EnsureModelReady", {"model_id": "test/model"})
            assert resp["ok"] is True
            assert resp["body"]["state"] == "ready"
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_batch_budget_included_on_ready(self) -> None:
        """Parity #4: EnsureModelReady carries per-model batch budget for the
        Rust consumer's fair-dispatch cap.
        """
        reg = MagicMock()
        reg.model_names = ["test/model"]
        reg.device = "cpu"
        reg.is_loaded.return_value = True
        reg.is_loading.return_value = False
        reg.loaded_model_names = []
        worker = MagicMock()
        worker._batch_config = MagicMock(max_batch_requests=42)
        reg.get_worker.return_value = worker
        executor = QueueExecutor(reg)
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("EnsureModelReady", {"model_id": "test/model"})
                assert resp["ok"] is True
                assert resp["body"]["state"] == "ready"
                assert resp["body"]["batch_budget"] == 42
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)

    @pytest.mark.asyncio
    async def test_max_batch_tokens_included_on_ready_only(self) -> None:
        """EnsureModelReady carries the model's batch cost budget so the
        worker-sidecar sizes the model's scheduler cost cap from it.
        """
        reg = MagicMock()
        reg.model_names = ["test/model"]
        reg.device = "cpu"
        reg.is_loaded.return_value = True
        reg.is_loading.return_value = False
        reg.loaded_model_names = []
        worker = MagicMock()
        worker.config = WorkerConfig(max_batch_tokens=720_000)
        reg.get_worker.return_value = worker
        executor = QueueExecutor(reg)
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("EnsureModelReady", {"model_id": "test/model"})
                assert resp["ok"] is True
                assert resp["body"]["state"] == "ready"
                assert resp["body"]["max_batch_tokens"] == 720_000

                # Not ready (unknown model): no budget, even with a worker.
                reg.has_model.return_value = False
                resp = await client.rpc("EnsureModelReady", {"model_id": "test/model"})
                assert resp["ok"] is True
                assert resp["body"]["state"] == "retry_later"
                assert resp["body"]["max_batch_tokens"] is None
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)


# -----------------------------------------------------------------------------
# ApplyModelConfig
# -----------------------------------------------------------------------------


class TestApplyModelConfig:
    def test_python_bundle_hash_matches_config_registry_and_skips_rust_profiles(self) -> None:
        root = _repo_root()
        bundles_dir = root / "packages/sie_server/bundles"
        models_dir = root / "packages/sie_server/models"
        config_registry = ConfigModelRegistry(bundles_dir, models_dir)

        default_filter = match_bundle_models(bundles_dir / "default.yaml", models_dir)
        default_registry = ModelRegistry(
            models_dir=models_dir,
            model_filter=default_filter,
            enable_hot_reload=False,
        )
        assert any(config.hf_revision for config in default_registry.get_configs_snapshot("default").values())
        assert compute_bundle_config_hash_cached(
            default_registry,
            "default",
        ) == config_registry.compute_bundle_config_hash("default")

        candle_filter = match_bundle_models(bundles_dir / "candle.yaml", models_dir)
        candle_registry = ModelRegistry(
            models_dir=models_dir,
            model_filter=candle_filter,
            enable_hot_reload=False,
        )
        assert compute_bundle_config_hash_cached(candle_registry, "candle") == ""
        assert config_registry.compute_bundle_config_hash("candle")

    @pytest.mark.asyncio
    async def test_apply_model_config_hash_cache_is_per_registry(self) -> None:
        stale_registry = ModelRegistry(models_dir=None)
        stale_registry._config_version = 1
        assert compute_bundle_config_hash_cached(stale_registry, "default") == ""

        registry = ModelRegistry(models_dir=None, model_filter=["existing/model"])
        executor = QueueExecutor(registry)

        resp = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id="test/model",
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default"],
                model_config="""
sie_id: test/model
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
""",
            )
        )

        assert resp.applied is True
        assert resp.bundle_config_hash
        assert resp.config_version == 1

    @pytest.mark.asyncio
    async def test_apply_model_config_adds_registry_config_and_returns_hash(self) -> None:
        registry = ModelRegistry(models_dir=None, model_filter=["existing/model"])
        executor = QueueExecutor(registry)
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc(
                    "ApplyModelConfig",
                    {
                        "bundle_id": "default",
                        "model_id": "test/model",
                        "epoch": 7,
                        "bundle_config_hash": "from-sie-config",
                        "profiles_added": ["default"],
                        "model_config": """
sie_id: test/model
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
""",
                    },
                )
                assert resp["ok"] is True
                assert resp["body"]["applied"] is True
                assert resp["body"]["bundle_config_hash"]
                assert resp["body"]["config_version"] == 1
                assert registry.get_config("test/model").sie_id == "test/model"
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)

    @pytest.mark.asyncio
    async def test_apply_model_config_refreshes_worker_telemetry_catalog_for_added_model(self) -> None:
        lane = "realtime|l4|default"
        model_id = "telemetry/added-model"
        worker_telemetry.configure_worker_metric_context(lane=lane, configs={})
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id=model_id,
                epoch=7,
                bundle_config_hash="",
                profiles_added=["default"],
                model_config=_worker_telemetry_model_yaml(model_id),
            )
        )

        assert worker_telemetry._dimensions(model_id, "default") == (
            lane,
            model_id,
            "default",
            "python",
        )

    @pytest.mark.asyncio
    async def test_apply_model_config_refreshes_worker_telemetry_profiles_and_backend(self) -> None:
        lane = "realtime|l4|default"
        model_id = "telemetry/updated-model"
        worker_telemetry.configure_worker_metric_context(lane=lane, configs={})
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id=model_id,
                epoch=7,
                bundle_config_hash="",
                profiles_added=["default"],
                model_config=_worker_telemetry_model_yaml(model_id),
            )
        )
        assert worker_telemetry._dimensions(model_id, "accelerated") == (
            lane,
            "other",
            "other",
            "other",
        )

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id=model_id,
                epoch=8,
                bundle_config_hash="",
                profiles_added=["default", "accelerated"],
                model_config=_worker_telemetry_model_yaml(
                    model_id,
                    default_adapter="sie_server.adapters.sglang.embedding:SGLangEmbeddingAdapter",
                    accelerated_adapter="sie_server.adapters.sentence_transformer:Adapter",
                ),
            )
        )

        assert worker_telemetry._dimensions(model_id, "default") == (
            lane,
            model_id,
            "default",
            "sglang",
        )
        assert worker_telemetry._dimensions(model_id, "accelerated") == (
            lane,
            model_id,
            "accelerated",
            "python",
        )
        variant_id = f"{model_id}:accelerated"
        assert worker_telemetry._dimensions(variant_id, "default") == (
            lane,
            model_id,
            "accelerated",
            "python",
        )

    @pytest.mark.asyncio
    async def test_apply_model_config_expands_profile_variants(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        executor._descriptor_cache["Qwen/Qwen3.6-27B:rtx-pro-6000"] = MagicMock()

        resp = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id="Qwen/Qwen3.6-27B",
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default", "rtx-pro-6000"],
                model_config=_qwen_profile_variant_yaml(),
            )
        )

        assert resp.applied is True
        assert registry.has_model("Qwen/Qwen3.6-27B")
        assert registry.has_model("Qwen/Qwen3.6-27B:rtx-pro-6000")
        variant = registry.get_config("Qwen/Qwen3.6-27B:rtx-pro-6000")
        assert variant.tasks.generate is not None
        assert variant.tasks.generate.context_length == 32768
        assert variant.max_sequence_length == 32768
        assert "Qwen/Qwen3.6-27B:rtx-pro-6000" not in executor._descriptor_cache

    @pytest.mark.asyncio
    async def test_bundle_hash_ignores_expanded_profile_variant_aliases(self) -> None:
        base_config = ModelConfig(**yaml.safe_load(_qwen_profile_variant_yaml()))
        base_registry = ModelRegistry(models_dir=None, model_filter=["Qwen/Qwen3.6-27B"])
        base_registry._configs[base_config.sie_id] = base_config
        base_registry._config_version += 1
        base_hash = compute_bundle_config_hash_cached(base_registry, "sglang")
        assert base_hash

        expanded_registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(expanded_registry)
        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id="Qwen/Qwen3.6-27B",
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default", "rtx-pro-6000"],
                model_config=_qwen_profile_variant_yaml(),
            )
        )

        assert expanded_registry.has_model("Qwen/Qwen3.6-27B:rtx-pro-6000")
        assert compute_bundle_config_hash_cached(expanded_registry, "sglang") == base_hash

    def test_bundle_hash_keeps_real_colon_config(self) -> None:
        base_config = ModelConfig(**yaml.safe_load(_qwen_default_only_yaml()))
        real_colon_config = ModelConfig(**yaml.safe_load(_qwen_real_colon_config_yaml()))
        base_registry = ModelRegistry(models_dir=None)
        base_registry.add_config(base_config)
        base_hash = compute_bundle_config_hash_cached(base_registry, "sglang")
        assert base_hash

        real_colon_registry = ModelRegistry(models_dir=None)
        real_colon_registry.add_config(base_config)
        real_colon_registry.add_config(real_colon_config)

        assert real_colon_config.synthetic_profile_variant_source is None
        assert real_colon_registry.has_model("Qwen/Qwen3.6-27B:rtx-pro-6000")
        assert compute_bundle_config_hash_cached(real_colon_registry, "sglang") != base_hash

    @pytest.mark.asyncio
    async def test_apply_model_config_removes_dropped_profile_variant(self) -> None:
        base_id = "Qwen/Qwen3.6-27B"
        variant_id = "Qwen/Qwen3.6-27B:rtx-pro-6000"
        registry = ModelRegistry(models_dir=None, model_filter=[base_id, variant_id])
        executor = QueueExecutor(registry)

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id=base_id,
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default", "rtx-pro-6000"],
                model_config=_qwen_profile_variant_yaml(),
            )
        )
        assert registry.has_model(variant_id)

        executor._descriptor_cache[variant_id] = MagicMock()
        loaded = MagicMock()
        loaded.worker = None
        loaded.device = "cpu"
        registry._loaded[variant_id] = loaded

        resp = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id=base_id,
                epoch=8,
                bundle_config_hash="from-sie-config",
                profiles_added=["default"],
                model_config=_qwen_default_only_yaml(),
            )
        )

        assert resp.applied is True
        assert registry.has_model(base_id)
        assert not registry.has_model(variant_id)
        assert variant_id not in registry._loaded
        assert registry._model_filter == {base_id}
        loaded.adapter.unload.assert_called_once()
        assert variant_id not in executor._descriptor_cache

    @pytest.mark.asyncio
    async def test_apply_model_config_invalid_replacement_keeps_dropped_profile_variant(self) -> None:
        base_id = "Qwen/Qwen3.6-27B"
        variant_id = "Qwen/Qwen3.6-27B:rtx-pro-6000"
        lane = "realtime|l4|sglang"
        worker_telemetry.configure_worker_metric_context(lane=lane, configs={})
        registry = ModelRegistry(models_dir=None, model_filter=[base_id, variant_id])
        executor = QueueExecutor(registry)

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id=base_id,
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default", "rtx-pro-6000"],
                model_config=_qwen_profile_variant_yaml(),
            )
        )
        assert registry.has_model(variant_id)
        expected_dimensions = (lane, base_id, "rtx-pro-6000", "sglang")
        assert worker_telemetry._dimensions(base_id, "rtx-pro-6000") == expected_dimensions
        executor._descriptor_cache[variant_id] = MagicMock()

        resp = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id=base_id,
                epoch=8,
                bundle_config_hash="from-sie-config",
                profiles_added=["default"],
                model_config=_qwen_invalid_legacy_lora_yaml(),
            )
        )

        assert resp.applied is True
        assert resp.unsupported_models == [base_id]
        assert registry.has_model(base_id)
        assert registry.has_model(variant_id)
        assert registry._model_filter == {base_id, variant_id}
        assert variant_id in executor._descriptor_cache
        assert worker_telemetry._dimensions(base_id, "rtx-pro-6000") == expected_dimensions

    @pytest.mark.asyncio
    async def test_apply_model_config_serializes_stale_variant_removal(self) -> None:
        base_id = "Qwen/Qwen3.6-27B"
        variant_id = "Qwen/Qwen3.6-27B:rtx-pro-6000"
        registry = ModelRegistry(models_dir=None, model_filter=[base_id, variant_id])
        executor = QueueExecutor(registry)

        await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="sglang",
                model_id=base_id,
                epoch=7,
                bundle_config_hash="from-sie-config",
                profiles_added=["default", "rtx-pro-6000"],
                model_config=_qwen_profile_variant_yaml(),
            )
        )
        assert registry.has_model(variant_id)

        admission_lock = registry._get_load_admission_lock()
        await admission_lock.acquire()
        remove_task = asyncio.create_task(
            executor.apply_model_config(
                ApplyModelConfigRequest(
                    bundle_id="sglang",
                    model_id=base_id,
                    epoch=8,
                    bundle_config_hash="from-sie-config",
                    profiles_added=["default"],
                    model_config=_qwen_default_only_yaml(),
                )
            )
        )
        await asyncio.sleep(0)
        assert not remove_task.done()

        readd_task = asyncio.create_task(
            executor.apply_model_config(
                ApplyModelConfigRequest(
                    bundle_id="sglang",
                    model_id=base_id,
                    epoch=9,
                    bundle_config_hash="from-sie-config",
                    profiles_added=["default", "rtx-pro-6000"],
                    model_config=_qwen_profile_variant_yaml(),
                )
            )
        )

        try:
            await asyncio.sleep(0)
            admission_lock.release()
            await asyncio.gather(remove_task, readd_task)
        finally:
            if admission_lock.locked():
                admission_lock.release()
            for task in (remove_task, readd_task):
                if not task.done():
                    task.cancel()

        assert registry.has_model(base_id)
        assert registry.has_model(variant_id)
        assert registry._model_filter == {base_id, variant_id}

    @pytest.mark.asyncio
    async def test_apply_model_config_rejects_model_id_mismatch(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc(
                    "ApplyModelConfig",
                    {
                        "bundle_id": "default",
                        "model_id": "notification/model",
                        "epoch": 7,
                        "bundle_config_hash": "from-sie-config",
                        "profiles_added": ["default"],
                        "model_config": """
sie_id: yaml/model
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
""",
                    },
                )
                assert resp["ok"] is False
                assert "model_id mismatch" in (resp["error"] or "")
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)

    @pytest.mark.asyncio
    async def test_replace_model_configs_requires_models_field(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        model_config = """
sie_id: kept/model
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
"""
        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=7,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_config,
                    )
                ],
            )
        )
        assert registry.has_model("kept/model")

        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc(
                    "ReplaceModelConfigs",
                    {
                        "bundle_id": "default",
                        "epoch": 8,
                        "bundle_config_hash": "",
                    },
                )
                assert resp["ok"] is False
                assert "Object missing required field `models`" in (resp["error"] or "")
                assert registry.has_model("kept/model")
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)

    @pytest.mark.asyncio
    async def test_replace_model_configs_drops_removed_registry_config(self) -> None:
        lane = "realtime|l4|default"
        worker_telemetry.configure_worker_metric_context(lane=lane, configs={})
        registry = ModelRegistry(models_dir=None, model_filter=["existing/model"])
        executor = QueueExecutor(registry)

        def model_yaml(model_id: str) -> str:
            return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
"""

        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=7,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="stale/model",
                        model_config=model_yaml("stale/model"),
                    ),
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model"),
                    ),
                ],
            )
        )
        assert registry.has_model("stale/model")
        assert registry.has_model("kept/model")
        assert worker_telemetry._dimensions("stale/model", "default") == (
            lane,
            "stale/model",
            "default",
            "python",
        )
        registry._loaded["stale/model"] = MagicMock()
        registry._do_unload = AsyncMock()

        resp = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=8,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model"),
                    )
                ],
            )
        )

        assert resp.applied is True
        assert resp.applied_models == ["kept/model"]
        assert resp.applied_profiles == ["default"]
        registry._do_unload.assert_awaited_once_with("stale/model", reason="config_change")
        assert not registry.has_model("stale/model")
        assert registry.has_model("kept/model")
        assert worker_telemetry._dimensions("stale/model", "default") == (
            lane,
            "other",
            "other",
            "other",
        )
        assert worker_telemetry._dimensions("kept/model", "default") == (
            lane,
            "kept/model",
            "default",
            "python",
        )

    @pytest.mark.asyncio
    async def test_replace_model_configs_expands_profile_variants_from_export(self) -> None:
        registry = ModelRegistry(models_dir=None, model_filter=["Qwen/Qwen3.6-27B:rtx-pro-6000"])
        executor = QueueExecutor(registry)

        resp = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=8,
                bundle_config_hash="from-sie-config",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="Qwen/Qwen3.6-27B",
                        model_config=_qwen_profile_variant_yaml(),
                    )
                ],
            )
        )

        assert resp.applied is True
        assert resp.applied_models == ["Qwen/Qwen3.6-27B", "Qwen/Qwen3.6-27B:rtx-pro-6000"]
        assert resp.applied_profiles == ["default", "rtx-pro-6000"]
        assert registry.has_model("Qwen/Qwen3.6-27B")
        assert registry.has_model("Qwen/Qwen3.6-27B:rtx-pro-6000")
        assert registry._model_filter == {"Qwen/Qwen3.6-27B", "Qwen/Qwen3.6-27B:rtx-pro-6000"}

    @pytest.mark.asyncio
    async def test_replace_model_configs_rejects_duplicate_export_entries(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        previous = ModelConfig(**yaml.safe_load(_worker_telemetry_model_yaml("kept/model")))
        registry.add_config(previous)
        registry._loaded["kept/model"] = MagicMock()
        registry._do_unload = AsyncMock()
        version = registry._config_version

        with pytest.raises(ValueError, match="duplicate model config"):
            await executor.replace_model_configs(
                ReplaceModelConfigsRequest(
                    bundle_id="sglang",
                    epoch=8,
                    bundle_config_hash="from-sie-config",
                    models=[
                        ReplaceModelConfigEntry(
                            model_id="Qwen/Qwen3.6-27B",
                            model_config=_qwen_profile_variant_yaml(),
                        ),
                        ReplaceModelConfigEntry(
                            model_id="Qwen/Qwen3.6-27B",
                            model_config=_qwen_profile_variant_yaml(),
                        ),
                    ],
                )
            )

        assert registry.get_configs_snapshot() == {"kept/model": previous}
        assert registry._config_version == version
        registry._do_unload.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reverse_order", [False, True])
    async def test_replace_model_configs_rejects_pool_conflicts_before_mutation(self, reverse_order: bool) -> None:
        registry = ModelRegistry(models_dir=None, pool_name="default")
        executor = QueueExecutor(registry)
        previous = ModelConfig(**yaml.safe_load(_worker_telemetry_model_yaml("kept/model")))
        registry.add_config(previous)
        registry._loaded["kept/model"] = MagicMock()
        registry._do_unload = AsyncMock()
        version = registry._config_version
        entries = [
            ReplaceModelConfigEntry(model_id="Qwen/Qwen3.6-27B", model_config=_qwen_default_only_yaml()),
            ReplaceModelConfigEntry(model_id="new/model", model_config=_worker_telemetry_model_yaml("new/model")),
        ]
        if reverse_order:
            entries.reverse()

        with pytest.raises(ValueError, match=r"cannot register .* into pool"):
            await executor.replace_model_configs(
                ReplaceModelConfigsRequest(bundle_id="default", epoch=8, bundle_config_hash="", models=entries)
            )

        assert registry.get_configs_snapshot() == {"kept/model": previous}
        assert registry._config_version == version
        registry._do_unload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_replace_model_configs_keeps_loaded_model_for_identical_config(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        def model_yaml(model_id: str) -> str:
            return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
"""

        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=7,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model"),
                    )
                ],
            )
        )
        config_version = registry._config_version
        registry._loaded["kept/model"] = MagicMock()
        registry._do_unload = AsyncMock()

        resp = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=8,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model"),
                    )
                ],
            )
        )

        assert resp.applied is True
        assert resp.applied_models == ["kept/model"]
        registry._do_unload.assert_not_awaited()
        assert registry._config_version == config_version
        assert registry.has_model("kept/model")

    @pytest.mark.asyncio
    async def test_replace_model_configs_unloads_loaded_model_for_changed_config(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        def model_yaml(model_id: str, *, max_batch_tokens: int) -> str:
            return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: {max_batch_tokens}
"""

        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=7,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model", max_batch_tokens=4096),
                    )
                ],
            )
        )
        registry._loaded["kept/model"] = MagicMock()
        registry._do_unload = AsyncMock()

        resp = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=8,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="kept/model",
                        model_config=model_yaml("kept/model", max_batch_tokens=8192),
                    )
                ],
            )
        )

        assert resp.applied is True
        assert resp.applied_models == ["kept/model"]
        assert resp.applied_profiles == ["default"]
        registry._do_unload.assert_awaited_once_with("kept/model", reason="config_change")
        assert registry.get_config("kept/model").profiles["default"].max_batch_tokens == 8192

    @pytest.mark.asyncio
    async def test_replace_model_configs_reports_pool_filtered_models(self) -> None:
        registry = ModelRegistry(models_dir=None, pool_name="customer-a")
        executor = QueueExecutor(registry)

        def model_yaml(model_id: str, *, pool: str | None = None) -> str:
            pool_line = f"pool: {pool}\n" if pool is not None else ""
            return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
{pool_line}tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: 4096
"""

        resp = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=8,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(
                        model_id="default/model",
                        model_config=model_yaml("default/model"),
                    ),
                    ReplaceModelConfigEntry(
                        model_id="tenant/model",
                        model_config=model_yaml("tenant/model", pool="customer-a"),
                    ),
                ],
            )
        )

        assert resp.applied is True
        assert resp.applied_models == ["tenant/model"]
        assert not registry.has_model("default/model")
        assert registry.has_model("tenant/model")

    @pytest.mark.asyncio
    async def test_replace_model_configs_keeps_rejected_models_and_applies_the_rest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def model_yaml(model_id: str, *, max_batch_tokens: int = 4096, profile_extra: str = "") -> str:
            return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: {max_batch_tokens}
{profile_extra}"""

        def request(epoch: int, entries: list[tuple[str, str]]) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=epoch,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id=mid, model_config=body) for mid, body in entries],
            )

        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        await executor.replace_model_configs(
            request(
                7,
                [(model_id, model_yaml(model_id)) for model_id in ("kept/model", "broken/model", "stale/model")],
            )
        )
        previous_broken = registry.get_config("broken/model")
        registry._loaded["broken/model"] = MagicMock()
        registry._do_unload = AsyncMock()

        with caplog.at_level("WARNING", logger="sie_server.queue_executor"):
            resp = await executor.replace_model_configs(
                request(
                    8,
                    [
                        ("kept/model", model_yaml("kept/model", max_batch_tokens=8192)),
                        ("broken/model", model_yaml("broken/model", profile_extra="    max_output_token: 512")),
                        ("renamed/model", model_yaml("other/model")),
                        ("empty/model", ""),
                        ("list/model", "- not\n- a mapping\n"),
                        ("Qwen/Qwen3.6-27B", _qwen_invalid_legacy_lora_yaml()),
                    ],
                )
            )

        assert resp.applied is True
        assert resp.applied_models == ["broken/model", "kept/model"]
        assert registry.get_config("kept/model").profiles["default"].max_batch_tokens == 8192
        assert registry.get_config("broken/model") is previous_broken
        registry._do_unload.assert_not_awaited()
        assert not registry.has_model("stale/model")
        assert not registry.has_model("other/model")

        reference = QueueExecutor(ModelRegistry(models_dir=None))
        expected = await reference.replace_model_configs(
            request(
                8,
                [
                    ("kept/model", model_yaml("kept/model", max_batch_tokens=8192)),
                    ("broken/model", model_yaml("broken/model")),
                ],
            )
        )
        assert expected.bundle_config_hash
        assert resp.bundle_config_hash == expected.bundle_config_hash

        rejected = [
            record.getMessage() for record in caplog.records if "Rejected exported model" in record.getMessage()
        ]
        assert len(rejected) == 5
        assert "'broken/model'" in rejected[0]
        assert "max_output_token" in rejected[0]
        assert "model_id mismatch" in rejected[1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "invalid_config",
        [
            pytest.param("unknown_field: 1\n" + _qwen_profile_variant_yaml(), id="schema"),
            pytest.param(_qwen_invalid_legacy_lora_yaml(), id="default-lora"),
            pytest.param(
                _qwen_profile_variant_yaml().replace(
                    "        max_seq_length: 32768",
                    "        max_seq_length: 32768\n      runtime:\n        lora_id: legacy-lora",
                ),
                id="variant-lora",
            ),
        ],
    )
    async def test_replace_model_configs_keeps_profile_variants_of_a_rejected_model(self, invalid_config: str) -> None:
        def request(epoch: int, model_config: str) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=epoch,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id="Qwen/Qwen3.6-27B", model_config=model_config)],
            )

        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        await executor.replace_model_configs(request(7, _qwen_profile_variant_yaml()))
        previous = {name: registry.get_config(name) for name in ("Qwen/Qwen3.6-27B", "Qwen/Qwen3.6-27B:rtx-pro-6000")}

        resp = await executor.replace_model_configs(request(8, invalid_config))

        assert resp.applied_models == sorted(previous)
        assert all(registry.get_config(name) is config for name, config in previous.items())

    @pytest.mark.asyncio
    async def test_replace_model_configs_retains_parsed_identity_when_export_id_is_empty(self) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)

        def request(model_config: str) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=8,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id="", model_config=model_config)],
            )

        await executor.replace_model_configs(request(_qwen_profile_variant_yaml()))
        previous = registry.get_configs_snapshot()
        version = registry._config_version

        resp = await executor.replace_model_configs(request(_qwen_invalid_legacy_lora_yaml()))

        assert resp.applied_models == sorted(previous)
        assert registry.get_configs_snapshot() == previous
        assert registry._config_version == version

    @pytest.mark.asyncio
    @pytest.mark.parametrize("invalid_first", [False, True])
    @pytest.mark.parametrize(
        "invalid_config",
        [
            pytest.param("unknown_field: 1\n" + _qwen_profile_variant_yaml(), id="schema"),
            pytest.param("sie_id: [broken", id="yaml"),
        ],
    )
    async def test_replace_model_configs_rejects_unidentified_invalid_entry_before_mutation(
        self, invalid_config: str, invalid_first: bool
    ) -> None:
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=7,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id="", model_config=_qwen_profile_variant_yaml())],
            )
        )
        previous = registry.get_configs_snapshot()
        version = registry._config_version
        registry._loaded["Qwen/Qwen3.6-27B"] = MagicMock()
        registry._do_unload = AsyncMock()
        entries = [
            ReplaceModelConfigEntry(model_id="", model_config=invalid_config),
            ReplaceModelConfigEntry(model_id="new/model", model_config=_worker_telemetry_model_yaml("new/model")),
        ]
        if not invalid_first:
            entries.reverse()

        with pytest.raises(ValueError, match=r"cannot identify .*snapshot was not applied"):
            await executor.replace_model_configs(
                ReplaceModelConfigsRequest(bundle_id="sglang", epoch=8, bundle_config_hash="", models=entries)
            )

        assert registry.get_configs_snapshot() == previous
        assert registry._config_version == version
        registry._do_unload.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("invalid_first", [False, True])
    @pytest.mark.parametrize(
        "invalid_config",
        [
            pytest.param("unknown_field: 1\n" + _qwen_profile_variant_yaml(), id="schema"),
            pytest.param(_qwen_invalid_legacy_lora_yaml(), id="legacy-lora"),
        ],
    )
    async def test_replace_model_configs_valid_entry_wins_over_a_rejected_duplicate(
        self, invalid_config: str, invalid_first: bool
    ) -> None:
        def request(epoch: int, model_configs: list[str]) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=epoch,
                bundle_config_hash="",
                models=[
                    ReplaceModelConfigEntry(model_id="Qwen/Qwen3.6-27B", model_config=model_config)
                    for model_config in model_configs
                ],
            )

        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        await executor.replace_model_configs(request(7, [_qwen_profile_variant_yaml()]))

        entries = [invalid_config, _qwen_default_only_yaml()]
        if not invalid_first:
            entries.reverse()
        resp = await executor.replace_model_configs(request(8, entries))

        assert resp.applied_models == ["Qwen/Qwen3.6-27B"]
        assert not registry.has_model("Qwen/Qwen3.6-27B:rtx-pro-6000")


# -----------------------------------------------------------------------------
# Bundle config view: control-plane hash scope and unsupported models
# -----------------------------------------------------------------------------

_ADAPTERS_ADDED_IN_LATER_IMAGE = frozenset(
    {"sie_server.adapters.laya.adapter", "sie_server.adapters.gliformer.adapter"}
)


def _default_bundle_export() -> tuple[list[ReplaceModelConfigEntry], list[str], str]:
    """Export the shipped catalog for the default bundle the way the sidecar forwards it."""
    root = _repo_root()
    config_registry = ConfigModelRegistry(root / "packages/sie_server/bundles", root / "packages/sie_server/models")
    entries = [
        ReplaceModelConfigEntry(
            model_id=model_id,
            model_config=yaml.safe_dump(config_registry.get_full_config(model_id), sort_keys=False),
        )
        for model_id in config_registry.list_models()
        if "default" in config_registry.get_model_export_bundles(model_id)
        and config_registry.get_model_pool_name(model_id) == "default"
    ]
    adapters = config_registry.get_bundle_adapters(["default"])["default"]
    return entries, adapters, config_registry.compute_bundle_config_hash_for_pool("default", "default")


def _route_ids_using(entries: list[ReplaceModelConfigEntry], modules: frozenset[str]) -> list[str]:
    routes = []
    for entry in entries:
        profiles = yaml.safe_load(entry.model_config)["profiles"]
        for profile_name, profile in profiles.items():
            # A profile that extends another runs on its adapter unless it names its own.
            parent = profiles.get(profile.get("extends") or "", {})
            adapter_path = profile.get("adapter_path") or parent.get("adapter_path") or ""
            if adapter_path.split(":", maxsplit=1)[0] in modules:
                routes.append(entry.model_id if profile_name == "default" else f"{entry.model_id}:{profile_name}")
    return sorted(routes)


def _earlier_image(monkeypatch: pytest.MonkeyPatch, adapters: list[str]) -> None:
    earlier = frozenset(adapters) - _ADAPTERS_ADDED_IN_LATER_IMAGE
    monkeypatch.setattr(ws_module, "_bundle_adapter_modules", lambda bundle_id: earlier)


def _sentence_transformer_yaml(model_id: str, *, max_batch_tokens: int = 4096, profile_extra: str = "") -> str:
    return f"""
sie_id: {model_id}
hf_id: sentence-transformers/all-MiniLM-L6-v2
tasks:
  encode:
    dense:
      dim: 384
profiles:
  default:
    adapter_path: sie_server.adapters.sentence_transformer:Adapter
    max_batch_tokens: {max_batch_tokens}
{profile_extra}"""


class TestBundleConfigView:
    @pytest.mark.asyncio
    async def test_earlier_image_keeps_the_control_plane_hash_when_the_bundle_gains_adapters(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entries, adapters, control_plane_hash = _default_bundle_export()
        added_routes = _route_ids_using(entries, _ADAPTERS_ADDED_IN_LATER_IMAGE)
        assert frozenset(adapters) >= _ADAPTERS_ADDED_IN_LATER_IMAGE
        assert added_routes
        _earlier_image(monkeypatch, adapters)

        def request(bundle_adapters: list[str] | None) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=1,
                bundle_config_hash=control_plane_hash,
                models=entries,
                bundle_adapters=bundle_adapters,
            )

        image_scoped = await QueueExecutor(ModelRegistry(models_dir=None)).replace_model_configs(request(None))
        assert image_scoped.bundle_config_hash != control_plane_hash
        assert image_scoped.unsupported_models == []

        resp = await QueueExecutor(ModelRegistry(models_dir=None)).replace_model_configs(request(adapters))
        assert resp.bundle_config_hash == control_plane_hash
        assert resp.unsupported_models == added_routes

        monkeypatch.undo()
        current = await QueueExecutor(ModelRegistry(models_dir=None)).replace_model_configs(request(adapters))
        assert current.bundle_config_hash == control_plane_hash
        assert current.unsupported_models == []

    @pytest.mark.asyncio
    async def test_delta_scope_follows_the_control_plane_and_reports_unsupported_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entries, adapters, control_plane_hash = _default_bundle_export()
        _earlier_image(monkeypatch, adapters)
        executor = QueueExecutor(ModelRegistry(models_dir=None))
        laya = next(entry for entry in entries if entry.model_id == "convaiinnovations/laya")
        others = [entry for entry in entries if entry.model_id != laya.model_id]
        await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=1,
                bundle_config_hash="",
                models=others,
                bundle_adapters=adapters,
            )
        )

        resp = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id=laya.model_id,
                epoch=2,
                bundle_config_hash=control_plane_hash,
                model_config=laya.model_config,
                bundle_adapters=adapters,
            )
        )

        assert resp.bundle_config_hash == control_plane_hash
        assert laya.model_id in resp.unsupported_models

    @pytest.mark.asyncio
    async def test_ping_after_a_sidecar_restart_never_reports_the_scoped_hash_without_its_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entries, adapters, control_plane_hash = _default_bundle_export()
        _earlier_image(monkeypatch, adapters)
        registry = ModelRegistry(models_dir=None)
        executor = QueueExecutor(registry)
        applied = await executor.replace_model_configs(
            ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=1,
                bundle_config_hash=control_plane_hash,
                models=entries,
                bundle_adapters=adapters,
            )
        )
        assert applied.bundle_config_hash == control_plane_hash
        assert applied.unsupported_models

        # A restarted sidecar has no committed state and adopts the Ping hash,
        # which carries no unsupported models.
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000, bundle_id="default")
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                ping = await client.rpc("Ping", {"timestamp_ms": 1.0})
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)

        assert ping["ok"] is True
        assert "unsupported_models" not in ping["body"]
        assert ping["body"]["bundle_config_hash"] != control_plane_hash
        assert ping["body"]["bundle_config_hash"] == compute_bundle_config_hash_cached(registry, "default")

    @pytest.mark.asyncio
    async def test_rejected_entries_keep_the_hash_and_are_reported_unless_their_hashed_fields_match(self) -> None:
        def request(epoch: int, entries: list[tuple[str, str]]) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="default",
                epoch=epoch,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id=mid, model_config=body) for mid, body in entries],
                bundle_adapters=["sie_server.adapters.sentence_transformer"],
            )

        newer_field = "    newer_schema_field: 1"
        executor = QueueExecutor(ModelRegistry(models_dir=None))
        await executor.replace_model_configs(
            request(7, [(mid, _sentence_transformer_yaml(mid)) for mid in ("served/same", "served/changed")])
        )

        resp = await executor.replace_model_configs(
            request(
                8,
                [
                    ("served/same", _sentence_transformer_yaml("served/same", profile_extra=newer_field)),
                    (
                        "served/changed",
                        _sentence_transformer_yaml("served/changed", max_batch_tokens=8192, profile_extra=newer_field),
                    ),
                    ("added/model", _sentence_transformer_yaml("added/model", profile_extra=newer_field)),
                ],
            )
        )

        reference = await QueueExecutor(ModelRegistry(models_dir=None)).replace_model_configs(
            request(
                8,
                [
                    ("served/same", _sentence_transformer_yaml("served/same")),
                    ("served/changed", _sentence_transformer_yaml("served/changed", max_batch_tokens=8192)),
                    ("added/model", _sentence_transformer_yaml("added/model")),
                ],
            )
        )
        assert reference.bundle_config_hash
        assert resp.bundle_config_hash == reference.bundle_config_hash
        assert resp.unsupported_models == ["added/model", "served/changed"]
        assert reference.unsupported_models == []

        accepted = await executor.apply_model_config(
            ApplyModelConfigRequest(
                bundle_id="default",
                model_id="added/model",
                epoch=9,
                bundle_config_hash="",
                model_config=_sentence_transformer_yaml("added/model"),
            )
        )
        assert accepted.bundle_config_hash == reference.bundle_config_hash
        assert accepted.unsupported_models == ["served/changed"]

    @pytest.mark.asyncio
    async def test_rejected_per_model_options_are_reported_when_hashed_fields_change(self) -> None:
        def request(epoch: int, model_config: str) -> ReplaceModelConfigsRequest:
            return ReplaceModelConfigsRequest(
                bundle_id="sglang",
                epoch=epoch,
                bundle_config_hash="",
                models=[ReplaceModelConfigEntry(model_id="Qwen/Qwen3.6-27B", model_config=model_config)],
            )

        executor = QueueExecutor(ModelRegistry(models_dir=None))
        served = await executor.replace_model_configs(request(7, _qwen_profile_variant_yaml()))

        schema_only = await executor.replace_model_configs(
            request(8, "unknown_field: 1\n" + _qwen_profile_variant_yaml())
        )
        assert schema_only.unsupported_models == []
        assert schema_only.bundle_config_hash == served.bundle_config_hash

        legacy_lora = await executor.replace_model_configs(request(9, _qwen_invalid_legacy_lora_yaml()))
        assert legacy_lora.unsupported_models
        assert all(model.startswith("Qwen/Qwen3.6-27B") for model in legacy_lora.unsupported_models)
        assert legacy_lora.bundle_config_hash != served.bundle_config_hash

    @pytest.mark.asyncio
    async def test_unsupported_models_roundtrip_over_ipc(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ws_module, "_bundle_adapter_modules", lambda bundle_id: frozenset())
        executor = QueueExecutor(ModelRegistry(models_dir=None))
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc(
                    "ApplyModelConfig",
                    {
                        "bundle_id": "default",
                        "model_id": "new/model",
                        "epoch": 3,
                        "bundle_config_hash": "",
                        "profiles_added": ["default"],
                        "model_config": _sentence_transformer_yaml("new/model"),
                        "bundle_adapters": ["sie_server.adapters.sentence_transformer"],
                    },
                )
                assert resp["ok"] is True
                assert resp["body"]["unsupported_models"] == ["new/model"]
                assert resp["body"]["bundle_config_hash"]
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)


# -----------------------------------------------------------------------------
# SetPinnedModels
# -----------------------------------------------------------------------------


class TestSetPinnedModels:
    @pytest.mark.asyncio
    async def test_executor_batch_budget_returns_count(self) -> None:
        registry = ModelRegistry(models_dir=None)
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]
        executor = QueueExecutor(registry)

        resp = await executor.set_pinned_models(SetPinnedModelsRequest(models=["org/a", "org/b"]))

        assert resp.applied is True
        assert resp.pinned_count == 2
        assert registry._pinned_models == frozenset({"org/a", "org/b"})

    @pytest.mark.asyncio
    async def test_set_pinned_models_roundtrip_over_ipc(self) -> None:
        registry = ModelRegistry(models_dir=None)
        registry.start_load_async = AsyncMock(return_value=True)  # type: ignore[method-assign]
        executor = QueueExecutor(registry)

        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="worker-test", stale_after_ms=10_000)
        await srv.start()
        try:
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("SetPinnedModels", {"models": ["org/a:fast", "Org/B"]})
                assert resp["ok"] is True
                assert resp["body"]["applied"] is True
                assert resp["body"]["pinned_count"] == 2
                # Lowercased; non-default profile preserved, base kept as-is.
                assert registry._pinned_models == frozenset({"org/a:fast", "org/b"})
            finally:
                await client.close()
        finally:
            await srv.stop(drain_timeout_s=1.0)


# -----------------------------------------------------------------------------
# ProcessEncodeBatch
# -----------------------------------------------------------------------------


class TestProcessEncodeBatch:
    @pytest.mark.asyncio
    async def test_encode_batch_roundtrip(self, server_and_path) -> None:
        _srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            fake_outputs = [{"dense": [0.25, 0.75]}]
            with patch(
                "sie_server.core.encode_pipeline.EncodePipeline.run_encode",
                new_callable=AsyncMock,
                return_value=(fake_outputs, RequestTiming()),
            ):
                resp = await client.rpc(
                    "ProcessEncodeBatch",
                    {
                        "model_id": "test/model",
                        "items": [
                            {
                                "work_item_id": "req-1.0",
                                "request_id": "req-1",
                                "item_index": 0,
                                "total_items": 1,
                                "timestamp": time.time(),
                                "item": {"text": "hello"},
                                "output_types": ["dense"],
                                "is_query": False,
                                "payload_fetch_ms": 0.0,
                            }
                        ],
                    },
                )

            assert resp["ok"] is True
            outcomes = resp["body"]["outcomes"]
            assert len(outcomes) == 1
            outcome = outcomes[0]
            assert outcome["work_item_id"] == "req-1.0"
            assert outcome["disposition"] == "publish_and_ack"
            inner = msgpack.unpackb(outcome["result_msgpack"], raw=False)
            assert inner == {"dense": [0.25, 0.75]}
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_encode_batch_during_drain_rejected(self, server_and_path) -> None:
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            drain_resp = await client.rpc("Drain", {"deadline_ms": 1000})
            assert drain_resp["ok"] is True
            assert srv._drain_event.is_set()

            resp = await client.rpc(
                "ProcessEncodeBatch",
                {
                    "model_id": "test/model",
                    "items": [
                        {
                            "work_item_id": "req-2.0",
                            "request_id": "req-2",
                            "item_index": 0,
                            "total_items": 1,
                            "timestamp": time.time(),
                            "item": {"text": "x"},
                            "output_types": ["dense"],
                            "is_query": False,
                            "payload_fetch_ms": 0.0,
                        }
                    ],
                },
            )
            assert resp["ok"] is False
            assert resp["error"] == "draining"
        finally:
            await client.close()


# -----------------------------------------------------------------------------
# ProcessScoreBatch / ProcessExtractBatch smoke
# -----------------------------------------------------------------------------


class TestProcessScoreAndExtract:
    @pytest.mark.asyncio
    async def test_score_batch_roundtrip(self, server_and_path) -> None:
        srv, sock = server_and_path
        worker = AsyncMock()
        score_output = ScoreOutput(scores=np.array([0.9, 0.1], dtype=np.float32))
        wr = WorkerResult(output=score_output, timing=RequestTiming())
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(wr)
        worker.submit_score_preformed_batch = AsyncMock(return_value=[fut])
        srv._executor._registry.start_worker = AsyncMock(return_value=worker)

        client = await _Client.connect(sock)
        try:
            resp = await client.rpc(
                "ProcessScoreBatch",
                {
                    "model_id": "test/model",
                    "items": [
                        {
                            "work_item_id": "req-s.0",
                            "request_id": "req-s",
                            "item_index": 0,
                            "total_items": 1,
                            "timestamp": time.time(),
                            "query_item": {"text": "q"},
                            "score_items": [
                                {"text": "a", "id": "doc-a"},
                                {"text": "b", "id": "doc-b"},
                            ],
                            "payload_fetch_ms": 0.0,
                        }
                    ],
                },
            )
            assert resp["ok"] is True
            outcomes = resp["body"]["outcomes"]
            assert outcomes[0]["disposition"] == "publish_and_ack"
            # Score output is Rust-frameable. The legacy ``result_msgpack``
            # is None; the parallel arrays land on ``raw_output.score`` and
            # the Rust publisher does the descending stable sort + rank
            # assignment.
            assert outcomes[0]["result_msgpack"] is None
            score = outcomes[0]["raw_output"]["score"]
            assert score["item_ids"] == ["doc-a", "doc-b"]
            assert score["scores"] == pytest.approx([0.9, 0.1])
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_extract_batch_roundtrip(self, server_and_path) -> None:
        srv, sock = server_and_path
        worker = AsyncMock()
        extract_output = ExtractOutput(
            entities=[[{"text": "Alice", "label": "person", "score": 0.99, "start": 0, "end": 5}]]
        )
        wr = WorkerResult(output=extract_output, timing=RequestTiming())
        fut: asyncio.Future[WorkerResult] = asyncio.Future()
        fut.set_result(wr)
        worker.submit_extract_preformed_batch = AsyncMock(return_value=[fut])
        srv._executor._registry.start_worker = AsyncMock(return_value=worker)

        client = await _Client.connect(sock)
        try:
            resp = await client.rpc(
                "ProcessExtractBatch",
                {
                    "model_id": "test/model",
                    "items": [
                        {
                            "work_item_id": "req-e.0",
                            "request_id": "req-e",
                            "item_index": 0,
                            "total_items": 1,
                            "timestamp": time.time(),
                            "item": {"text": "Alice works at Acme."},
                            "labels": ["person"],
                            "payload_fetch_ms": 0.0,
                        }
                    ],
                },
            )
            assert resp["ok"] is True
            outcomes = resp["body"]["outcomes"]
            assert outcomes[0]["disposition"] == "publish_and_ack"
            inner = msgpack.unpackb(outcomes[0]["result_msgpack"], raw=False)
            assert "entities" in inner
        finally:
            await client.close()


# -----------------------------------------------------------------------------
# Heartbeat / readiness
# -----------------------------------------------------------------------------


class TestHeartbeat:
    @pytest.mark.asyncio
    async def test_heartbeat_stale_when_never_pinged(self) -> None:
        executor, _reg = _make_executor()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w", stale_after_ms=100)
        assert srv.is_heartbeat_fresh() is False

    @pytest.mark.asyncio
    async def test_heartbeat_expires(self) -> None:
        executor, _reg = _make_executor()
        sock = _short_sock_path()
        async with IpcServer(sock, executor, worker_id="w", stale_after_ms=50) as srv:
            client = await _Client.connect(sock)
            try:
                await client.rpc("Ping", {"timestamp_ms": 0.0})
                assert srv.is_heartbeat_fresh() is True
                # Simulate stale heartbeat by asking about a future monotonic time.
                future = (srv.last_ping_monotonic or 0.0) + 10.0
                assert srv.is_heartbeat_fresh(now_monotonic=future) is False
            finally:
                await client.close()


# -----------------------------------------------------------------------------
# Generation sidecar IPC
# -----------------------------------------------------------------------------


class TestGenerationSidecarIpc:
    @pytest.mark.asyncio
    async def test_numerical_snapshot_reports_current_process_and_profile_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server, registry, _ = _pinned_execution_server(monkeypatch)
        observed = []

        def identity(config: ModelConfig, profile: str, **kwargs: object) -> str:
            observed.append((config.sie_id, profile, kwargs))
            return "v1:sha256:" + "a" * 64

        monkeypatch.setattr(numerical_snapshot_module, "local_profile_identity", identity)
        config = registry.get_config("Qwen/Qwen3.6-27B")
        response = await server._handle_numerical_profile_snapshot(NumericalProfileSnapshotRequest())
        assert response.runtime_instance_id == runtime_instance_id()
        assert response.complete
        assert msgspec.to_builtins(response.profiles) == [
            {
                "model_id": config.sie_id,
                "local_identity": "v1:sha256:" + "a" * 64,
                "model_contract_sha256": model_contract_digest(config),
            }
        ]
        assert observed == [
            (
                config.sie_id,
                "default",
                {
                    "device": registry.profile_execution_device(config.sie_id) or "",
                    "engine_config": registry.engine_config,
                },
            )
        ]
        assert not registry.loaded_model_names

    @pytest.mark.asyncio
    async def test_numerical_profile_snapshot_is_the_ipc_answer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        server, registry, _ = _pinned_execution_server(monkeypatch)

        direct = await numerical_snapshot_module.numerical_profile_snapshot(registry)
        answered = await server._handle_numerical_profile_snapshot(NumericalProfileSnapshotRequest())

        assert msgspec.to_builtins(direct) == msgspec.to_builtins(answered)
        assert direct.complete
        assert [profile.model_id for profile in direct.profiles] == ["Qwen/Qwen3.6-27B"]

    @pytest.mark.asyncio
    async def test_numerical_snapshot_failure_is_incomplete_and_exposes_no_exception(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level("DEBUG", logger="sie_server.core.numerical_snapshot")
        executor, registry = _make_executor()
        registry.get_configs_snapshot.side_effect = RuntimeError("private upstream credential")
        async with IpcServer(_short_sock_path(), executor, worker_id="w") as server:
            client = await _Client.connect(server.socket_path)
            try:
                response = await client.rpc("NumericalProfileSnapshot", {})
            finally:
                await client.close()
        assert response["ok"]
        assert response["body"] == {"runtime_instance_id": runtime_instance_id(), "profiles": [], "complete": False}
        assert "private" not in str(response)
        assert "Could not collect numerical profile snapshot (error_class=internal)" in caplog.text
        assert "private upstream credential" not in caplog.text

    @pytest.mark.asyncio
    async def test_numerical_snapshot_pins_config_and_reports_a_bounded_roster(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server, registry, _ = _pinned_execution_server(monkeypatch)
        before = registry.get_config("Qwen/Qwen3.6-27B")
        data = before.model_dump(mode="json")
        data["profiles"]["default"]["max_batch_tokens"] += 1
        after = ModelConfig.model_validate(data)
        started, finish = threading.Event(), threading.Event()

        def identity(_config: ModelConfig, _profile: str, **_kwargs: object) -> None:
            started.set()
            assert finish.wait(2)

        monkeypatch.setattr(numerical_snapshot_module, "local_profile_identity", identity)
        snapshot = asyncio.create_task(server._handle_numerical_profile_snapshot(NumericalProfileSnapshotRequest()))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            reload = asyncio.create_task(registry.add_config_async(after))
            await asyncio.sleep(0)
            assert not reload.done()
        finally:
            finish.set()
        response, _ = await asyncio.wait_for(asyncio.gather(snapshot, reload), 2)
        assert response.complete
        assert response.profiles[0].local_identity is None
        assert response.profiles[0].model_contract_sha256 == model_contract_digest(before)
        current = await server._handle_numerical_profile_snapshot(NumericalProfileSnapshotRequest())
        assert current.profiles[0].model_contract_sha256 == model_contract_digest(after)
        assert current.profiles[0].model_contract_sha256 != response.profiles[0].model_contract_sha256
        monkeypatch.setattr(numerical_snapshot_module, "_MAX_NUMERICAL_PROFILES", 0)
        bounded = await server._handle_numerical_profile_snapshot(NumericalProfileSnapshotRequest())
        assert not bounded.complete
        assert bounded.profiles == []

    @pytest.mark.asyncio
    async def test_worker_capabilities_reports_generation_models(self) -> None:
        executor, reg = _make_executor()
        gen_cfg = MagicMock()
        gen_cfg.tasks.generate = object()
        encode_cfg = MagicMock()
        encode_cfg.tasks.generate = None
        reg.get_configs_snapshot.return_value = {
            "encode/model": encode_cfg,
            "z-generate/model": gen_cfg,
        }
        reg.loaded_model_names = ["encode/model"]
        sock = _short_sock_path()
        async with IpcServer(sock, executor, worker_id="w"):
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("WorkerCapabilities", {})
            finally:
                await client.close()

        assert resp["ok"] is True
        assert resp["body"] == {
            "supports_execution_authority_v1": True,
            "supports_numerical_admission_v1": True,
            "has_generation_models": True,
            "generation_models": ["z-generate/model"],
            "supported_models": ["encode/model", "z-generate/model"],
            "loaded_models": ["encode/model"],
        }

    @pytest.mark.asyncio
    async def test_signal_generate_cancel_forwards_to_streaming_processor(self) -> None:
        executor, _reg = _make_executor()
        processor = MagicMock()
        processor.signal_cancel.return_value = True
        sock = _short_sock_path()
        async with IpcServer(sock, executor, worker_id="w") as srv:
            srv._get_streaming_processor = AsyncMock(return_value=processor)  # type: ignore[method-assign]
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("SignalGenerateCancel", {"request_id": "req-123"})
            finally:
                await client.close()

        assert resp["ok"] is True
        assert resp["body"] == {"matched": True}
        srv._get_streaming_processor.assert_awaited_once_with()  # type: ignore[attr-defined]
        processor.signal_cancel.assert_called_once_with("req-123")

    @pytest.mark.asyncio
    async def test_signal_generate_cancel_does_not_prewarm(self) -> None:
        executor, _reg = _make_executor()
        processor = MagicMock()
        processor.signal_cancel.return_value = False
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="w")
        srv._streaming_processor = processor
        srv._prewarm_generation_grammars = AsyncMock()  # type: ignore[method-assign]

        resp = await srv._handle_signal_generate_cancel(
            SignalGenerateCancelRequest(request_id="req-123"),
        )

        assert resp.matched is False
        srv._prewarm_generation_grammars.assert_not_awaited()  # type: ignore[attr-defined]
        processor.signal_cancel.assert_called_once_with("req-123")

    @pytest.mark.asyncio
    async def test_cancel_created_processor_still_prewarms_requested_model_on_generate(self) -> None:
        executor, _reg = _make_executor()
        processor = MagicMock()
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="w")
        srv._prewarm_generation_grammars = AsyncMock()  # type: ignore[method-assign]

        with patch("sie_server.processors.streaming.StreamingProcessor", return_value=processor):
            cancel_processor = await srv._get_streaming_processor()
            generate_processor = await srv._get_streaming_processor(prewarm_model_id="google/madlad400-3b-mt")

        assert cancel_processor is processor
        assert generate_processor is processor
        srv._prewarm_generation_grammars.assert_awaited_once_with(  # type: ignore[attr-defined]
            processor,
            "google/madlad400-3b-mt",
        )

    @pytest.mark.asyncio
    async def test_generation_prewarm_does_not_touch_unrelated_grammar_model(self) -> None:
        executor, reg = _make_executor()
        madlad = _generation_config("google/madlad400-3b-mt")
        qwen = _generation_config("Qwen/Qwen3.5-4B")
        reg.get_config.return_value = madlad
        reg.get_configs_snapshot.return_value = {
            "google/madlad400-3b-mt": madlad,
            "Qwen/Qwen3.5-4B": qwen,
        }
        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id="google/madlad400-3b-mt")

        processor.prewarm_grammars_for_model.assert_awaited_once_with("google/madlad400-3b-mt")
        assert all(
            args != ("Qwen/Qwen3.5-4B",) for args, _kwargs in processor.prewarm_grammars_for_model.await_args_list
        )
        assert reg.get_config.call_count == 1
        assert all(call.args == ("google/madlad400-3b-mt",) for call in reg.get_config.call_args_list)
        madlad.model_dump.assert_called_once_with(mode="json")
        reg.get_configs_snapshot.assert_not_called()

    @pytest.mark.asyncio
    async def test_generation_prewarm_runs_once_per_requested_model(self) -> None:
        executor, reg = _make_executor()
        config = _generation_config("google/madlad400-3b-mt")
        reg.get_config.return_value = config
        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id="google/madlad400-3b-mt")
        await srv._get_streaming_processor(prewarm_model_id="google/madlad400-3b-mt")

        processor.prewarm_grammars_for_model.assert_awaited_once_with("google/madlad400-3b-mt")
        config.model_dump.assert_called_once_with(mode="json")

    @pytest.mark.asyncio
    async def test_generation_prewarm_rejects_unknown_model_before_allocating_state(self) -> None:
        executor, reg = _make_executor()
        reg.get_config.side_effect = KeyError("attacker/unknown")
        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id="attacker/unknown")

        processor.prewarm_grammars_for_model.assert_not_awaited()
        assert srv._generation_prewarm_locks == {}
        assert srv._generation_prewarm_completed == {}
        assert srv._generation_prewarm_authority_cache == {}

    @pytest.mark.asyncio
    async def test_generation_prewarm_rejects_non_generation_model_before_allocating_state(self) -> None:
        executor, reg = _make_executor()
        reg.get_config.return_value = _generation_config("embed/model", generation=False)
        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id="embed/model")

        processor.prewarm_grammars_for_model.assert_not_awaited()
        assert srv._generation_prewarm_locks == {}
        assert srv._generation_prewarm_completed == {}
        assert srv._generation_prewarm_authority_cache == {}

    @pytest.mark.asyncio
    async def test_generation_prewarm_different_models_run_concurrently(self) -> None:
        executor, reg = _make_executor()
        model_ids = ("google/madlad400-3b-mt", "Qwen/Qwen3.5-4B")
        configs = {model_id: _generation_config(model_id) for model_id in model_ids}
        reg.get_config.side_effect = lambda model_id: configs[model_id]
        started = {model_id: asyncio.Event() for model_id in model_ids}
        release = asyncio.Event()

        async def prewarm(model_id: str) -> None:
            started[model_id].set()
            await release.wait()

        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock(side_effect=prewarm)
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor
        tasks: list[asyncio.Task[object]] = []
        results: list[object] = []
        try:
            tasks.append(asyncio.create_task(srv._get_streaming_processor(prewarm_model_id=model_ids[0])))
            await asyncio.wait_for(started[model_ids[0]].wait(), timeout=1)
            tasks.append(asyncio.create_task(srv._get_streaming_processor(prewarm_model_id=model_ids[1])))
            await asyncio.wait_for(started[model_ids[1]].wait(), timeout=1)
        finally:
            release.set()
            results = list(await asyncio.gather(*tasks, return_exceptions=True))

        assert processor.prewarm_grammars_for_model.await_count == 2
        assert results == [processor, processor]

    @pytest.mark.asyncio
    async def test_generation_prewarm_same_model_converges_under_concurrency(self) -> None:
        executor, reg = _make_executor()
        model_id = "google/madlad400-3b-mt"
        reg.get_config.return_value = _generation_config(model_id)
        started = asyncio.Event()
        release = asyncio.Event()

        async def prewarm(_model_id: str) -> None:
            started.set()
            await release.wait()

        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock(side_effect=prewarm)
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor
        first = asyncio.create_task(srv._get_streaming_processor(prewarm_model_id=model_id))
        await asyncio.wait_for(started.wait(), timeout=1)
        second = asyncio.create_task(srv._get_streaming_processor(prewarm_model_id=model_id))
        try:
            await asyncio.sleep(0)
            assert processor.prewarm_grammars_for_model.await_count == 1
            assert second.done() is False
        finally:
            release.set()

        assert await asyncio.gather(first, second) == [processor, processor]
        processor.prewarm_grammars_for_model.assert_awaited_once_with(model_id)

    @pytest.mark.asyncio
    async def test_generation_prewarm_retries_after_ordinary_failure(self) -> None:
        executor, reg = _make_executor()
        model_id = "google/madlad400-3b-mt"
        reg.get_config.return_value = _generation_config(model_id)
        attempts = 0

        async def prewarm(_model_id: str) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("compile failed")

        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock(side_effect=prewarm)
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id=model_id)
        assert model_id not in srv._generation_prewarm_completed
        await srv._get_streaming_processor(prewarm_model_id=model_id)

        assert attempts == 2
        assert srv._generation_prewarm_completed[model_id] == srv._generation_prewarm_authority(model_id)

    @pytest.mark.asyncio
    async def test_generation_prewarm_retries_after_cancellation(self) -> None:
        executor, reg = _make_executor()
        model_id = "google/madlad400-3b-mt"
        reg.get_config.return_value = _generation_config(model_id)
        started = asyncio.Event()
        blocker = asyncio.Event()
        attempts = 0

        async def prewarm(_model_id: str) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                started.set()
                await blocker.wait()

        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock(side_effect=prewarm)
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        first = asyncio.create_task(srv._get_streaming_processor(prewarm_model_id=model_id))
        await asyncio.wait_for(started.wait(), timeout=1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert model_id not in srv._generation_prewarm_completed

        await srv._get_streaming_processor(prewarm_model_id=model_id)

        assert attempts == 2
        assert model_id in srv._generation_prewarm_completed

    @pytest.mark.asyncio
    async def test_generation_prewarm_repeats_after_config_hot_reload(self) -> None:
        executor, reg = _make_executor()
        model_id = "google/madlad400-3b-mt"
        config_v1 = _generation_config(model_id, revision="v1")
        config_v2 = _generation_config(model_id, revision="v2")
        current = [config_v1]
        reg.get_config.side_effect = lambda _model_id: current[0]
        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock()
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id=model_id)
        first_authority = srv._generation_prewarm_completed[model_id]
        current[0] = config_v2
        reg._config_version += 1
        await srv._get_streaming_processor(prewarm_model_id=model_id)

        assert processor.prewarm_grammars_for_model.await_count == 2
        assert srv._generation_prewarm_completed[model_id] != first_authority
        assert srv._generation_prewarm_completed[model_id] == srv._generation_prewarm_authority(model_id)
        config_v1.model_dump.assert_called_once_with(mode="json")
        config_v2.model_dump.assert_called_once_with(mode="json")

    @pytest.mark.asyncio
    async def test_generation_prewarm_inflight_aba_does_not_publish_false_completion(self) -> None:
        executor, reg = _make_executor()
        model_id = "google/madlad400-3b-mt"
        current = [_generation_config(model_id, revision="A")]
        reg.get_config.side_effect = lambda _model_id: current[0]
        attempts = 0

        async def prewarm(_model_id: str) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                current[0] = _generation_config(model_id, revision="B", generation=False)
                reg._config_version += 1
                assert reg.get_config(model_id).tasks.generate is None
                current[0] = _generation_config(model_id, revision="A")
                reg._config_version += 1

        processor = MagicMock()
        processor.prewarm_grammars_for_model = AsyncMock(side_effect=prewarm)
        srv = IpcServer(_short_sock_path(), executor, worker_id="w")
        srv._streaming_processor = processor

        await srv._get_streaming_processor(prewarm_model_id=model_id)

        assert model_id not in srv._generation_prewarm_completed
        await srv._get_streaming_processor(prewarm_model_id=model_id)
        assert attempts == 2
        assert srv._generation_prewarm_completed[model_id] == srv._generation_prewarm_authority(model_id)

    @pytest.mark.asyncio
    async def test_process_generate_sends_progress_before_lazy_processor(self) -> None:
        executor, _reg = _make_executor()
        processor = MagicMock()
        processor.process = AsyncMock()
        sock = _short_sock_path()
        srv = IpcServer(sock, executor, worker_id="w")
        writer = _CapturingWriter()
        work_item_msgpack = msgpack.packb({"request_id": "req-1"}, use_bin_type=True)

        async def get_processor(*, prewarm_model_id: str | None = None) -> MagicMock:
            frames = _decode_written_frames(writer)
            assert [frame["body"]["kind"] for frame in frames] == ["in_progress"]
            assert prewarm_model_id == "test/model"
            return processor

        get_processor_mock = AsyncMock(side_effect=get_processor)
        srv._get_streaming_processor = get_processor_mock  # type: ignore[method-assign]

        await srv._handle_process_generate(
            ProcessGenerateRequest(model_id="test/model", work_item_msgpack=work_item_msgpack),
            request_id="ipc-req-1",
            writer=writer,  # type: ignore[arg-type]
        )

        frames = _decode_written_frames(writer)
        assert [frame["body"]["kind"] for frame in frames] == ["in_progress", "done"]
        assert [frame["request_id"] for frame in frames] == ["ipc-req-1", "ipc-req-1"]
        get_processor_mock.assert_awaited_once_with(prewarm_model_id="test/model")
        processor.process.assert_awaited_once()


# -----------------------------------------------------------------------------
# Socket cleanup
# -----------------------------------------------------------------------------


class TestSocketLifecycle:
    @pytest.mark.asyncio
    async def test_stale_socket_is_unlinked_on_start(self) -> None:
        sock = _short_sock_path()
        sock.touch()
        assert sock.exists()
        executor, _reg = _make_executor()
        async with IpcServer(sock, executor, worker_id="w"):
            # Socket should exist but be of type socket now.
            client = await _Client.connect(sock)
            try:
                resp = await client.rpc("Ping", {"timestamp_ms": 0.0})
                assert resp["ok"] is True
            finally:
                await client.close()

    @pytest.mark.asyncio
    async def test_socket_unlinked_on_stop(self) -> None:
        sock = _short_sock_path()
        executor, _reg = _make_executor()
        srv = IpcServer(sock, executor, worker_id="w")
        await srv.start()
        assert sock.exists()
        await srv.stop(drain_timeout_s=0.5)
        assert not sock.exists()


# -----------------------------------------------------------------------------
# Drain deadline propagation
# -----------------------------------------------------------------------------


class TestDrainDeadline:
    @pytest.mark.asyncio
    async def test_deadline_ms_sets_drain_timeout(self, server_and_path) -> None:
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("Drain", {"deadline_ms": 2500})
            assert resp["ok"] is True
            assert resp["body"]["acknowledged"] is True
            assert srv._drain_deadline_s == pytest.approx(2.5)
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_missing_deadline_leaves_drain_unset(self, server_and_path) -> None:
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("Drain", {})
            assert resp["ok"] is True
            assert srv._drain_deadline_s is None
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_non_positive_deadline_is_ignored(self, server_and_path) -> None:
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            for bad in (0, -1, -1000.5):
                resp = await client.rpc("Drain", {"deadline_ms": bad})
                assert resp["ok"] is True
            assert srv._drain_deadline_s is None
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_bool_deadline_is_ignored(self, server_and_path) -> None:
        """`bool` is a subclass of `int` in Python, so `deadline_ms=True`
        would otherwise set a 1ms timeout and break shutdowns.
        """
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            resp = await client.rpc("Drain", {"deadline_ms": True})
            assert resp["ok"] is True
            assert srv._drain_deadline_s is None
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_repeated_drain_tightens_deadline(self, server_and_path) -> None:
        """Second Drain with a smaller deadline must win; a later drain
        with a LARGER deadline must not loosen the stored budget — Rust
        may retry a Drain RPC and we can't let a retransmit extend the
        SIGTERM countdown.
        """
        srv, sock = server_and_path
        client = await _Client.connect(sock)
        try:
            await client.rpc("Drain", {"deadline_ms": 5000}, request_id="a")
            assert srv._drain_deadline_s == pytest.approx(5.0)
            await client.rpc("Drain", {"deadline_ms": 1000}, request_id="b")
            assert srv._drain_deadline_s == pytest.approx(1.0)
            # Loose retry must not widen the window.
            await client.rpc("Drain", {"deadline_ms": 10_000}, request_id="c")
            assert srv._drain_deadline_s == pytest.approx(1.0)
        finally:
            await client.close()


# -----------------------------------------------------------------------------
# Listen backlog
# -----------------------------------------------------------------------------


def _somaxconn() -> int:
    try:
        return int(Path("/proc/sys/net/core/somaxconn").read_text())
    except (OSError, ValueError):
        return 0


@pytest.mark.skipif(_somaxconn() < 300, reason="needs Linux with net.core.somaxconn >= 300")
@pytest.mark.asyncio
async def test_burst_of_connects_fits_the_listen_backlog(server_and_path) -> None:
    """The sidecar opens one connection per generation stream, so a burst of
    streams connects before the event loop can accept any of them. asyncio's
    default backlog (100) refuses the 101st such connect with EAGAIN.
    """
    _srv, sock = server_and_path
    clients: list[socket.socket] = []
    try:
        # No await between connects: the server cannot accept during the burst.
        for _ in range(300):
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.setblocking(False)
            clients.append(client)
            client.connect(str(sock))
    finally:
        for client in clients:
            client.close()


# -----------------------------------------------------------------------------
# Silence unused-import warning for IpcServerError; kept exported for future tests.
# -----------------------------------------------------------------------------

_ = IpcServerError
