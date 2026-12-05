"""Tests for SGLang embedding adapter (HTTP server mode)."""

import json
import os
import shutil
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
from sie_server.adapters.sglang import _memory, _server
from sie_server.adapters.sglang._server import STARTUP_TIMEOUT_S as _STARTUP_TIMEOUT_S
from sie_server.adapters.sglang._server import parse_device_index
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
from sie_server.core.load_errors import EngineExitedError
from sie_server.core.model_loader import _run_load_with_markers
from sie_server.types.inputs import Item

# Create a random generator for tests
_RNG = np.random.default_rng(42)


class TestSGLangEmbeddingAdapter:
    """Tests for SGLangEmbeddingAdapter with mocked HTTP server."""

    @pytest.fixture
    def adapter(self) -> "SGLangEmbeddingAdapter":
        """Create an adapter instance."""
        return SGLangEmbeddingAdapter(
            model_name_or_path="Qwen/Qwen3-Embedding-8B",
            normalize=True,
            max_seq_length=8192,
            mem_fraction_static=0.85,
            query_template="Instruct: {instruction}\nQuery:{text}",
            default_instruction="Given a query, retrieve relevant passages",
        )

    def test_capabilities(self) -> None:
        """Adapter reports correct capabilities."""
        adapter = SGLangEmbeddingAdapter("test-model")
        caps = adapter.capabilities
        assert caps.inputs == ["text"]
        assert caps.outputs == ["dense"]

    def test_load_contract_flags(self) -> None:
        assert SGLangEmbeddingAdapter.requires_main_thread is False
        assert SGLangEmbeddingAdapter.manages_own_load_timeout is True

    def test_load_required_memory_bytes_uses_mem_fraction_static(self) -> None:
        gb = 1024**3
        adapter = SGLangEmbeddingAdapter("test-model", mem_fraction_static=0.8)

        assert adapter.load_required_memory_bytes(device_type="cuda", device_total_bytes=10 * gb) == 9 * gb
        assert adapter.load_required_memory_bytes(device_type="cpu", device_total_bytes=10 * gb) is None

    def test_startup_timeout_prefers_explicit_profile_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _server.STARTUP_TIMEOUT_ENV_VARS:
            monkeypatch.setenv(name, "120")

        assert _server.resolve_startup_timeout(1800) == 1800

    def test_startup_timeout_accepts_operator_aliases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _server.STARTUP_TIMEOUT_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("SIE_MODEL_READY_TIMEOUT_S", "1234")

        assert _server.resolve_startup_timeout() == 1234

    def test_startup_timeout_skips_non_finite_environment_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _server.STARTUP_TIMEOUT_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("SIE_MODEL_READY_TIMEOUT_S", "inf")
        monkeypatch.setenv("SIE_SERVER_STARTUP_TIMEOUT_S", "1200")

        assert _server.resolve_startup_timeout() == 1200

    @pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "900"])
    def test_startup_timeout_refuses_an_invalid_profile_value(self, monkeypatch: pytest.MonkeyPatch, bad) -> None:
        """A declared budget is used exactly or refused, never replaced by a fallback."""
        for name in _server.STARTUP_TIMEOUT_ENV_VARS:
            monkeypatch.setenv(name, "1200")

        with pytest.raises(ValueError, match="startup_timeout_s"):
            _server.resolve_startup_timeout(bad)

    def test_embedding_adapter_refuses_an_invalid_profile_startup_timeout(self) -> None:
        with pytest.raises(ValueError, match="startup_timeout_s"):
            SGLangEmbeddingAdapter("test-model", startup_timeout_s=0)

    def test_startup_timeout_rejects_liveness_budget_mismatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _server.STARTUP_TIMEOUT_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("SIE_WORKER_LIVENESS_BUDGET_S", "900")

        with pytest.raises(ValueError, match="SIE_WORKER_LIVENESS_BUDGET_S"):
            _server.resolve_startup_timeout(900)

    def test_dims_before_load_returns_none(self) -> None:
        """Dims returns None before first encode."""
        adapter = SGLangEmbeddingAdapter("test-model")
        assert adapter.dims.dense is None

    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """Load starts SGLang server subprocess."""
        # Setup mocks
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.poll.return_value = None  # Process still running
        mock_popen.return_value = mock_process
        mock_requests_get.return_value = MagicMock(status_code=200)

        adapter = SGLangEmbeddingAdapter(
            model_name_or_path="Qwen/Qwen3-Embedding-8B",
            mem_fraction_static=0.85,
            compute_precision="bfloat16",
        )
        adapter.load("cuda:0")

        # Verify Popen was called
        mock_popen.assert_called_once()
        call_args = mock_popen.call_args
        cmd = call_args[0][0]

        assert "python" in cmd[0]
        assert "-m" in cmd
        assert "sglang.launch_server" in cmd
        assert "--model-path" in cmd
        assert "Qwen/Qwen3-Embedding-8B" in cmd
        assert "--is-embedding" in cmd
        assert "--port" in cmd
        assert "30000" in cmd
        assert "--dtype" in cmd
        assert "bfloat16" in cmd

        # Verify health check was called
        mock_requests_get.assert_called()

        # Verify server URL is set
        assert adapter._server_url == "http://localhost:30000"

    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load_trust_remote_code_flag(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """--trust-remote-code is emitted only when trust_remote_code is set.

        gte-Qwen2-7B-instruct opts out (trust_remote_code=False) so SGLang loads
        the stock tokenizer instead of the model's fragile remote-code tokenizer.
        """
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.poll.return_value = None
        mock_popen.return_value = mock_process
        mock_requests_get.return_value = MagicMock(status_code=200)

        def _cmd_for(*, trust_remote_code: bool) -> list[str]:
            mock_popen.reset_mock()
            adapter = SGLangEmbeddingAdapter(
                model_name_or_path="Alibaba-NLP/gte-Qwen2-7B-instruct",
                trust_remote_code=trust_remote_code,
            )
            adapter.load("cuda:0")
            return mock_popen.call_args[0][0]

        assert "--trust-remote-code" in _cmd_for(trust_remote_code=True)
        assert "--trust-remote-code" not in _cmd_for(trust_remote_code=False)

    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load_different_device(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """Load parses device index and sets CUDA_VISIBLE_DEVICES."""
        mock_find_port.return_value = 30001
        mock_process = MagicMock()
        mock_process.poll.return_value = None
        mock_popen.return_value = mock_process
        mock_requests_get.return_value = MagicMock(status_code=200)

        adapter = SGLangEmbeddingAdapter("test-model")
        adapter.load("cuda:1")

        # Check that CUDA_VISIBLE_DEVICES was set to 1
        call_kwargs = mock_popen.call_args[1]
        env = call_kwargs.get("env", {})
        assert env.get("CUDA_VISIBLE_DEVICES") == "1"

    @patch("sie_server.adapters.sglang.embedding.load_tokenizer")
    @patch("sie_server.adapters.sglang.embedding.requests.post")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_model_load_embeds_once_before_ready(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
        mock_post: MagicMock,
        mock_load_tokenizer: MagicMock,
    ) -> None:
        """The first request's one-time set-up runs inside the model load."""
        mock_find_port.return_value = 30000
        mock_popen.return_value.poll.return_value = None
        mock_requests_get.return_value = MagicMock(status_code=200)
        mock_post.return_value = MagicMock(status_code=200, json=lambda: {"data": [{"embedding": [1.0], "index": 0}]})

        adapter = SGLangEmbeddingAdapter("test-model", normalize=False, embed_concurrency=1)
        _run_load_with_markers("test-model", "cuda:0", adapter)

        mock_load_tokenizer.assert_called_once()
        mock_post.assert_called_once()
        assert mock_post.call_args.args[0] == "http://localhost:30000/v1/embeddings"
        assert mock_post.call_args.kwargs["json"]["model"] == "default"
        assert mock_post.call_args.kwargs["timeout"] == adapter._startup_timeout_s

        adapter.encode([Item(text="hello")], output_types=["dense"])

        mock_load_tokenizer.assert_called_once()

    @pytest.mark.parametrize(
        "outcome",
        [
            requests.ConnectionError("refused"),
            requests.ReadTimeout("slow"),
            MagicMock(status_code=500, text="boom", raise_for_status=MagicMock(side_effect=requests.HTTPError("500"))),
        ],
    )
    @patch("sie_server.adapters.sglang.embedding.load_tokenizer")
    @patch("sie_server.adapters.sglang.embedding.requests.post")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_model_load_survives_a_failed_warmup(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
        mock_post: MagicMock,
        mock_load_tokenizer: MagicMock,
        outcome: object,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_find_port.return_value = 30000
        mock_popen.return_value.poll.return_value = None
        mock_requests_get.return_value = MagicMock(status_code=200)
        if isinstance(outcome, Exception):
            mock_post.side_effect = outcome
        else:
            mock_post.return_value = outcome

        adapter = SGLangEmbeddingAdapter("test-model", embed_concurrency=1)
        with caplog.at_level("WARNING", logger="sie_server.adapters.sglang.embedding"):
            _run_load_with_markers("test-model", "cuda:0", adapter)

        mock_load_tokenizer.assert_called_once()
        mock_post.assert_called_once()
        assert adapter._server_url == "http://localhost:30000"
        assert "embedding warmup failed" in caplog.text

    @patch("sie_server.adapters.sglang._server.os.getpgid")
    @patch("sie_server.adapters.sglang._server.os.killpg")
    @patch("sie_server.adapters.sglang.embedding.load_tokenizer")
    @patch("sie_server.adapters.sglang.embedding.requests.post")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_model_load_fails_when_the_engine_exits_during_warmup(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
        mock_post: MagicMock,
        mock_load_tokenizer: MagicMock,
        mock_killpg: MagicMock,
        mock_getpgid: MagicMock,
    ) -> None:
        """The failed load hands back the port, the log, the session and the child."""
        mock_find_port.return_value = 30000
        process = mock_popen.return_value
        process.pid = 12345
        process.poll.return_value = None
        mock_getpgid.return_value = 12345
        mock_requests_get.return_value = MagicMock(status_code=200)

        def engine_exits(*_args: object, **_kwargs: object) -> None:
            process.poll.return_value = 1
            raise requests.ConnectionError("refused")

        mock_post.side_effect = engine_exits
        real_log = _server.open_output_log(prefix="sie_test_sglang_")
        log_path = Path(real_log.name)

        adapter = SGLangEmbeddingAdapter("test-model", embed_concurrency=2)
        with (
            patch("sie_server.adapters.sglang._server.open_output_log", return_value=real_log),
            patch("sie_server.adapters.sglang._server.release_port") as mock_release,
            pytest.raises(EngineExitedError),
        ):
            _run_load_with_markers("test-model", "cuda:0", adapter)

        mock_post.assert_called_once()
        mock_killpg.assert_called()
        mock_release.assert_called_once_with(30000)
        assert adapter._process is None
        assert adapter._session is None
        assert adapter._post_executor is None
        assert adapter._port is None
        assert adapter._server_url is None
        assert adapter._output_file is None
        assert not log_path.exists()

    @patch("sie_server.adapters.sglang._server.terminate_process")
    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_warmup_refuses_an_exited_engine(self, mock_post: MagicMock, mock_terminate: MagicMock) -> None:
        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._server_url = "http://localhost:30000"
        process = MagicMock()
        process.poll.return_value = 1
        adapter._process = process

        with pytest.raises(EngineExitedError):
            adapter.warmup()

        mock_post.assert_not_called()
        mock_terminate.assert_called_once_with(process)
        assert adapter._process is None
        assert adapter._server_url is None

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode(self, mock_post: MagicMock) -> None:
        """Encode returns dense embeddings via HTTP."""
        # Setup mock response - OpenAI-compatible format
        embeddings = _RNG.standard_normal((2, 4096)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [
                {"embedding": embeddings[0].tolist(), "index": 0},
                {"embedding": embeddings[1].tolist(), "index": 1},
            ]
        }
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Pin single-POST concurrency: the default fan-out (SIE_SGLANG_EMBED_
        # CONCURRENCY=8) shards this 2-text batch into two 1-text POSTs, but the
        # mock above serves 2 embeddings per POST — the shard/response mismatch
        # (a893384ba) is what broke this test. concurrency=1 keeps the legacy
        # single blocking POST so the asserts on the one call still hold.
        adapter = SGLangEmbeddingAdapter("test-model", normalize=False, embed_concurrency=1)
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="hello"), Item(text="world")]
        output = adapter.encode(items, output_types=["dense"])

        assert output.batch_size == 2
        assert output.dense is not None
        assert output.dense[0].shape == (4096,)

        # Verify HTTP call (now uses OpenAI-compatible endpoint)
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[0][0] == "http://localhost:30000/v1/embeddings"
        assert call_args[1]["json"]["input"] == ["hello", "world"]

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_normalizes(self, mock_post: MagicMock) -> None:
        """Encode normalizes embeddings when configured."""
        # Setup mock with non-normalized embeddings - OpenAI-compatible format
        embeddings = [3.0, 4.0, 0.0] + [0.0] * 4093
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings, "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter("test-model", normalize=True)
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="test")]
        output = adapter.encode(items, output_types=["dense"])

        # Check normalization (3-4-5 triangle -> norm of 5)
        norm = np.linalg.norm(output.dense[0])
        assert abs(norm - 1.0) < 1e-5

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_with_query_template(self, mock_post: MagicMock) -> None:
        """Encode applies query template for queries."""
        embeddings = _RNG.standard_normal((1, 4096)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter(
            "test-model",
            query_template="Instruct: {instruction}\nQuery:{text}",
            default_instruction="search",
            normalize=False,
        )
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="hello")]
        adapter.encode(items, output_types=["dense"], is_query=True)

        # Check that the formatted text was passed (now uses "input" key)
        call_args = mock_post.call_args
        texts = call_args[1]["json"]["input"]
        assert texts == ["Instruct: search\nQuery:hello"]

    @pytest.mark.parametrize("instruction", ["custom", ""])
    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_with_instruction_override(self, mock_post: MagicMock, instruction: str) -> None:
        """Encode uses provided instruction over default."""
        embeddings = _RNG.standard_normal((1, 4096)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter(
            "test-model",
            query_template="Instruct: {instruction}\nQuery:{text}",
            default_instruction="default",
            normalize=False,
        )
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="hello")]
        adapter.encode(items, output_types=["dense"], instruction=instruction, is_query=True)

        call_args = mock_post.call_args
        texts = call_args[1]["json"]["input"]
        assert texts == [f"Instruct: {instruction}\nQuery:hello"]

    @patch("sie_server.adapters.sglang._server.os.getpgid")
    @patch("sie_server.adapters.sglang._server.os.killpg")
    def test_unload(self, mock_killpg: MagicMock, mock_getpgid: MagicMock) -> None:
        """Unload stops the SGLang server subprocess."""
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.wait.return_value = None
        mock_getpgid.return_value = 12345  # Return same as pid

        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._process = mock_process
        adapter._server_url = "http://localhost:30000"
        adapter.unload()

        # Verify process was terminated
        mock_killpg.assert_called()
        mock_getpgid.assert_called_with(12345)
        assert adapter._server_url is None
        assert adapter._process is None

    @patch("sie_server.adapters.sglang._server.os.getpgid")
    @patch("sie_server.adapters.sglang._server.os.killpg")
    def test_unload_releases_port_and_cleans_output_log(
        self,
        mock_killpg: MagicMock,
        mock_getpgid: MagicMock,
    ) -> None:
        """Unload returns the reserved port to the pool and removes the temp log."""
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.wait.return_value = None
        mock_getpgid.return_value = 12345

        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._process = mock_process
        adapter._server_url = "http://localhost:30000"
        adapter._port = 30000
        adapter._output_file = _server.open_output_log(prefix="sie_test_sglang_")
        log_path = Path(adapter._output_file.name)

        # Order matters: releasing the port before the child is down would hand
        # a live port to a concurrent load, so record both calls on one list.
        events: list[str] = []
        with (
            patch(
                "sie_server.adapters.sglang._server.terminate_process",
                side_effect=lambda *_args, **_kwargs: events.append("terminate"),
            ),
            patch(
                "sie_server.adapters.sglang._server.release_port",
                side_effect=lambda port: events.append(f"release:{port}"),
            ),
        ):
            adapter.unload()

        assert events == ["terminate", "release:30000"]
        assert adapter._port is None
        assert adapter._output_file is None
        assert not log_path.exists()

    @patch("sie_server.adapters.sglang._server.os.getpgid")
    @patch("sie_server.adapters.sglang._server.os.killpg")
    @patch("sie_server.adapters.sglang._server.wait_for_server", return_value=False)
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load_failure_releases_port_and_cleans_output_log(
        self,
        mock_find_port: MagicMock,
        mock_popen: MagicMock,
        mock_wait: MagicMock,
        mock_killpg: MagicMock,
        mock_getpgid: MagicMock,
    ) -> None:
        """A startup-health failure must not leak the reserved port or the temp log."""
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.poll.return_value = None  # Process running but not healthy (timeout path)
        mock_popen.return_value = mock_process
        mock_getpgid.return_value = 12345

        # A real temp file, so the assertion below is "gone from disk" rather
        # than the weaker "attribute was reset".
        real_log = _server.open_output_log(prefix="sie_test_sglang_")
        log_path = Path(real_log.name)

        adapter = SGLangEmbeddingAdapter("test-model")
        with (
            patch("sie_server.adapters.sglang._server.open_output_log", return_value=real_log),
            patch("sie_server.adapters.sglang._server.release_port") as mock_release,
            pytest.raises(RuntimeError, match="failed to start"),
        ):
            adapter.load("cuda:0")

        mock_release.assert_called_once_with(30000)
        assert adapter._port is None
        assert adapter._server_url is None
        assert adapter._output_file is None
        assert not log_path.exists()

    @patch("sie_server.adapters.sglang._server.open_output_log", side_effect=OSError("no space left on device"))
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_output_log_failure_releases_port(
        self,
        mock_find_port: MagicMock,
        mock_open_log: MagicMock,
    ) -> None:
        """The port is reserved before the log is opened, so a /tmp failure must
        still hand it back — otherwise repeated failures exhaust the span.
        """
        mock_find_port.return_value = 30000

        adapter = SGLangEmbeddingAdapter("test-model")
        with (
            patch("sie_server.adapters.sglang._server.release_port") as mock_release,
            pytest.raises(OSError, match="no space left on device"),
        ):
            adapter.load("cuda:0")

        mock_release.assert_called_once_with(30000)
        assert adapter._port is None
        assert adapter._server_url is None

    @patch("sie_server.adapters.sglang._server.subprocess.Popen", side_effect=OSError("exec format error"))
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_launch_failure_releases_port_and_cleans_output_log(
        self,
        mock_find_port: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """A failed exec must release the port and delete the log it opened."""
        mock_find_port.return_value = 30000

        # A real temp file, so the assertion below is "gone from disk" rather
        # than the weaker "attribute was reset".
        real_log = _server.open_output_log(prefix="sie_test_sglang_")
        log_path = Path(real_log.name)

        adapter = SGLangEmbeddingAdapter("test-model")
        with (
            patch("sie_server.adapters.sglang._server.open_output_log", return_value=real_log),
            patch("sie_server.adapters.sglang._server.release_port") as mock_release,
            pytest.raises(OSError, match="exec format error"),
        ):
            adapter.load("cuda:0")

        mock_release.assert_called_once_with(30000)
        assert adapter._port is None
        assert adapter._server_url is None
        assert adapter._output_file is None
        assert not log_path.exists()

    def test_encode_before_load_raises(self) -> None:
        """Encode before load raises error."""
        adapter = SGLangEmbeddingAdapter("test-model")
        items = [Item(text="test")]

        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.encode(items, output_types=["dense"])

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_unsupported_output_type_raises(self, mock_post: MagicMock) -> None:
        """Encode raises for unsupported output types."""
        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="test")]
        with pytest.raises(ValueError, match="Unsupported output types"):
            adapter.encode(items, output_types=["sparse"])

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_requires_text(self, mock_post: MagicMock) -> None:
        """Encode raises for items without text."""
        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._server_url = "http://localhost:30000"

        items = [Item()]  # No text
        with pytest.raises(ValueError, match="requires text"):
            adapter.encode(items, output_types=["dense"])

    def test_memory_footprint_before_load(self) -> None:
        """Memory footprint returns 0 before load."""
        adapter = SGLangEmbeddingAdapter("test-model")
        assert adapter.memory_footprint() == 0

    def test_memory_footprint_after_load(self) -> None:
        """Memory footprint returns 0 (uses system monitoring)."""
        adapter = SGLangEmbeddingAdapter("test-model")
        adapter._server_url = "http://localhost:30000"
        adapter._process = MagicMock()

        # SGLang adapter returns 0 because we rely on system GPU memory monitoring
        assert adapter.memory_footprint() == 0

    def test_parse_device_index(self) -> None:
        """Device index parsing works correctly.

        ``_parse_device_index`` moved to the shared ``_server`` module as
        :func:`parse_device_index` when the adapter package was split.
        """
        assert parse_device_index("cuda") == 0
        assert parse_device_index("cuda:0") == 0
        assert parse_device_index("cuda:1") == 1
        assert parse_device_index("cuda:7") == 7
        assert parse_device_index("cpu") == 0

    @patch("sie_server.adapters.sglang._server.os.getpgid")
    @patch("sie_server.adapters.sglang._server.os.killpg")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    @patch("sie_server.adapters.sglang._server.time.monotonic")
    def test_load_timeout_raises(
        self,
        mock_monotonic: MagicMock,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
        mock_killpg: MagicMock,
        mock_getpgid: MagicMock,
    ) -> None:
        """Load raises if server fails to start within timeout."""
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.poll.return_value = None  # Process running but not healthy
        mock_process.stdout = MagicMock()
        mock_process.stdout.read.return_value = b"startup failed"
        mock_popen.return_value = mock_process
        mock_getpgid.return_value = 12345  # For cleanup

        # Simulate timeout
        mock_monotonic.side_effect = [0, _STARTUP_TIMEOUT_S + 1]
        mock_requests_get.side_effect = Exception("Connection refused")

        adapter = SGLangEmbeddingAdapter("test-model")
        with pytest.raises(RuntimeError, match="failed to start"):
            adapter.load("cuda:0")

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_detects_dimension(self, mock_post: MagicMock) -> None:
        """First encode detects embedding dimension."""
        embeddings = _RNG.standard_normal((1, 2048)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter("test-model", normalize=False)
        adapter._server_url = "http://localhost:30000"

        # Dimension not set initially
        assert adapter._dense_dim is None

        items = [Item(text="test")]
        adapter.encode(items, output_types=["dense"])

        # Dimension detected after first encode
        assert adapter._dense_dim == 2048
        assert adapter.dims.dense == 2048

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_rejects_configured_dense_dim_mismatch(self, mock_post: MagicMock) -> None:
        """Configured dense_dim mismatches fail before NumPy row assignment."""
        embeddings = _RNG.standard_normal((1, 2048)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter("test-model", normalize=False, dense_dim=1024)
        adapter._server_url = "http://localhost:30000"

        with pytest.raises(ValueError, match="configured dense_dim=1024, observed=2048"):
            adapter.encode([Item(text="test")], output_types=["dense"])

    def test_embed_texts_concurrent_preserves_order(self) -> None:
        """Sharded concurrent embedding concatenates shards back in input order."""
        adapter = SGLangEmbeddingAdapter("test-model", embed_concurrency=3)
        adapter._embed_concurrency = 3  # pin past any env override
        adapter._session = MagicMock()
        adapter._post_executor = ThreadPoolExecutor(max_workers=3)
        try:
            # One row per text valued by the text's int id, so a mis-ordered
            # concat across shards would be detectable.
            def fake_post(texts: list[str], model_name: str, session: object) -> np.ndarray:
                return np.array([[float(t)] for t in texts], dtype=np.float32)

            with patch.object(adapter, "_post_embedding_batch", side_effect=fake_post):
                out = adapter._embed_texts([str(i) for i in range(6)], "test-model")
            assert out.shape == (6, 1)
            assert [int(v) for v in out[:, 0]] == list(range(6))
        finally:
            adapter._post_executor.shutdown(wait=True)

    def test_embed_texts_concurrent_propagates_shard_error(self) -> None:
        """A failure in any shard propagates out of the concurrent gather."""
        adapter = SGLangEmbeddingAdapter("test-model", embed_concurrency=3)
        adapter._embed_concurrency = 3  # pin past any env override
        adapter._session = MagicMock()
        adapter._post_executor = ThreadPoolExecutor(max_workers=3)
        try:

            def fake_post(texts: list[str], model_name: str, session: object) -> np.ndarray:
                if "3" in texts:
                    raise RuntimeError("shard boom")
                return np.array([[float(t)] for t in texts], dtype=np.float32)

            with (
                patch.object(adapter, "_post_embedding_batch", side_effect=fake_post),
                pytest.raises(RuntimeError, match="shard boom"),
            ):
                adapter._embed_texts([str(i) for i in range(6)], "test-model")
        finally:
            adapter._post_executor.shutdown(wait=True)


class TestSGLangLoRA:
    """Tests for SGLang LoRA support."""

    def test_lora_paths_init(self) -> None:
        """Adapter accepts lora_paths at init."""
        lora_paths = {"legal": "org/legal-lora", "medical": "/path/to/medical"}
        adapter = SGLangEmbeddingAdapter("test-model", lora_paths=lora_paths)

        assert adapter._lora_paths == lora_paths
        assert adapter.available_loras == []
        adapter._lora.started()
        assert adapter.available_loras == ["legal", "medical"]
        assert adapter.lora_enabled is True

    def test_lora_disabled_by_default(self) -> None:
        """LoRA is disabled when no lora_paths provided."""
        adapter = SGLangEmbeddingAdapter("test-model")

        assert adapter._lora_paths == {}
        assert adapter.available_loras == []
        assert adapter.lora_enabled is False

    def test_max_loras_per_batch_init(self) -> None:
        """Adapter accepts max_loras_per_batch at init."""
        adapter = SGLangEmbeddingAdapter("test-model", max_loras_per_batch=16)
        assert adapter._max_loras_per_batch == 16

    def test_max_loras_per_batch_default(self) -> None:
        """max_loras_per_batch defaults to 8."""
        adapter = SGLangEmbeddingAdapter("test-model")
        assert adapter._max_loras_per_batch == 8

    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load_with_lora(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """Load adds LoRA flags when lora_paths is provided."""
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.poll.return_value = None
        mock_popen.return_value = mock_process
        mock_requests_get.return_value = MagicMock(status_code=200)

        adapter = SGLangEmbeddingAdapter(
            model_name_or_path="test-model",
            lora_paths={"legal": "org/legal-lora", "medical": "/path/to/medical"},
            max_loras_per_batch=4,
        )
        with patch.object(adapter._lora, "fetch", side_effect=lambda source: source):
            adapter.load("cuda:0")

        # Verify command includes LoRA flags
        mock_popen.assert_called_once()
        cmd = mock_popen.call_args[0][0]

        assert "--enable-lora" in cmd
        assert "--lora-paths" in cmd
        # Find the lora-paths value
        lora_idx = cmd.index("--lora-paths")
        assert set(cmd[lora_idx + 1 : lora_idx + 3]) == {"legal=org/legal-lora", "medical=/path/to/medical"}

        assert "--max-loras-per-batch" in cmd
        batch_idx = cmd.index("--max-loras-per-batch")
        assert cmd[batch_idx + 1] == "4"

    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    @patch("sie_server.adapters.sglang._server.find_free_port")
    def test_load_without_lora_no_flags(
        self,
        mock_find_port: MagicMock,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        """Load does not add LoRA flags when lora_paths is empty."""
        mock_find_port.return_value = 30000
        mock_process = MagicMock()
        mock_process.poll.return_value = None
        mock_popen.return_value = mock_process
        mock_requests_get.return_value = MagicMock(status_code=200)

        adapter = SGLangEmbeddingAdapter(model_name_or_path="test-model")
        adapter.load("cuda:0")

        cmd = mock_popen.call_args[0][0]
        assert "--enable-lora" not in cmd
        assert "--lora-paths" not in cmd
        assert "--max-loras-per-batch" not in cmd

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_with_lora(self, mock_post: MagicMock) -> None:
        """Encode selects the LoRA its options name, as SGLang's ``base:adapter`` model name."""
        embeddings = _RNG.standard_normal((1, 4096)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter(
            "test-model",
            lora_paths={"legal": "org/legal-lora"},
            normalize=False,
        )
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="test")]
        adapter._lora.started()
        adapter.encode(items, output_types=["dense"], options={"lora": "legal"})

        # Verify LoRA name is used as model name in request
        call_args = mock_post.call_args
        assert call_args[1]["json"]["model"] == "default:legal"

    @patch("sie_server.adapters.sglang.embedding.requests.post")
    def test_encode_without_lora_uses_default(self, mock_post: MagicMock) -> None:
        """Encode uses 'default' model name when no lora is specified."""
        embeddings = _RNG.standard_normal((1, 4096)).astype(np.float32)
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": embeddings[0].tolist(), "index": 0}]}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        adapter = SGLangEmbeddingAdapter(
            "test-model",
            lora_paths={"legal": "org/legal-lora"},
            normalize=False,
        )
        adapter._server_url = "http://localhost:30000"

        items = [Item(text="test")]
        adapter.encode(items, output_types=["dense"])

        call_args = mock_post.call_args
        assert call_args[1]["json"]["model"] == "default"

    def test_selecting_an_unknown_lora_raises_without_naming_the_served_ones(self) -> None:
        adapter = SGLangEmbeddingAdapter(
            "test-model",
            lora_paths={"legal": "org/legal-lora"},
        )
        adapter._server_url = "http://localhost:30000"

        with pytest.raises(ValueError, match="not declared") as raised:
            adapter.set_active_lora("unknown")

        assert "legal" not in str(raised.value)

    def test_encode_with_an_unknown_lora_raises_without_naming_the_served_ones(self) -> None:
        adapter = SGLangEmbeddingAdapter(
            "test-model",
            lora_paths={"legal": "org/legal-lora"},
        )
        adapter._server_url = "http://localhost:30000"

        with pytest.raises(ValueError, match="not declared") as raised:
            adapter.encode([Item(text="test")], output_types=["dense"], options={"lora": "unknown"})

        assert "legal" not in str(raised.value)

    def test_selecting_a_lora_without_any_served_raises(self) -> None:
        adapter = SGLangEmbeddingAdapter("test-model")  # No lora_paths
        adapter._server_url = "http://localhost:30000"

        with pytest.raises(ValueError, match="not declared"):
            adapter.set_active_lora("legal")


class TestPortReservation:
    """find_free_port reserves ports; release_port returns them to the pool."""

    def test_release_returns_reserved_port_to_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_RESERVED_PORTS", set())
        port = _server.find_free_port()
        assert port in _server._RESERVED_PORTS
        _server.release_port(port)
        assert port not in _server._RESERVED_PORTS

    def test_exhausted_span_recovers_after_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Releasing one port un-bricks allocation after the span exhausts.

        This is the LRU eviction→reload churn scenario: without release_port
        the reserved set only grows, and once all 100 ports are reserved every
        generation-model load fails until a full process restart.
        """
        # Anchor the scan on a port the OS just proved bindable, so the test
        # doesn't depend on the state of the real SGLang range (30000-30099).
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("localhost", 0))
            anchor = s.getsockname()[1]
        monkeypatch.setattr(_server, "_RESERVED_PORTS", set(range(anchor, anchor + 100)))
        with pytest.raises(RuntimeError, match="Could not find free port"):
            _server.find_free_port(anchor)
        _server.release_port(anchor)
        assert _server.find_free_port(anchor) == anchor

    def test_release_tolerates_none_and_unreserved_ports(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_RESERVED_PORTS", set())
        _server.release_port(None)
        _server.release_port(54321)  # never reserved — must be a no-op
        assert not _server._RESERVED_PORTS


class TestKernelCacheEnvironment:
    def test_disabled_without_root(self) -> None:
        assert _server._kernel_cache_env({}, device_indices=[0]) == {}

    @patch("sie_server.adapters.sglang._server.subprocess.run")
    def test_gpu_key_uses_driver_inventory_without_initializing_cuda(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(stdout="NVIDIA H100 80GB HBM3\nNVIDIA H200\n")

        first_key = _server._gpu_cache_key([0])
        second_key = _server._gpu_cache_key([1])

        assert first_key is not None
        assert first_key.startswith("gpu-")
        assert second_key is not None
        assert second_key.startswith("gpu-")
        assert first_key != second_key
        assert mock_run.call_args.args[0] == [
            "nvidia-smi",
            "--query-gpu=name",
            "--format=csv,noheader",
        ]

    @patch("sie_server.adapters.sglang._server.subprocess.run")
    def test_gpu_key_is_shared_by_a_uniform_group(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(stdout="NVIDIA L4\nNVIDIA L4\nNVIDIA L4\nNVIDIA L4\n")

        assert _server._gpu_cache_key([0, 1, 2, 3]) == _server._gpu_cache_key([0])

    @patch("sie_server.adapters.sglang._server.subprocess.run")
    def test_gpu_key_refuses_a_mixed_group(self, mock_run: MagicMock) -> None:
        """A mixed group must not reuse either member's artifacts.

        Kernels compiled for one product are not valid for the other, and a
        cache hit would serve them silently.
        """
        mock_run.return_value = MagicMock(stdout="NVIDIA L4\nNVIDIA H100 80GB HBM3\n")

        assert _server._gpu_cache_key([0, 1]) is None

    def test_scopes_upstream_caches_by_abi_and_gpu(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm120-gpu123")

        env = {_server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path)}
        cache_env = _server._kernel_cache_env(env, device_indices=[0])

        namespace = tmp_path / "v1" / "abi123" / "sm120-gpu123" / "device-0"
        assert cache_env["SGLANG_DG_CACHE_DIR"] == str(namespace / "deep-gemm")
        assert cache_env["FLASHINFER_WORKSPACE_BASE"] == str(namespace / "flashinfer")
        assert cache_env["CUTE_DSL_CACHE_DIR"] == str(namespace / "cutlass")
        assert cache_env["SGLANG_JIT_CACHE_DIR"] == str(namespace / "sglang" / "jit")
        assert cache_env["TRITON_CACHE_DIR"] == str(namespace / "triton")
        assert cache_env["TVM_FFI_CACHE_DIR"] == str(namespace / "tvm-ffi")
        assert all(Path(path).is_dir() for path in cache_env.values())

    def test_group_namespace_is_distinct_from_single_device(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Width-four artifacts must not be served to a width-one load.

        The namespace carries the whole group, so the same card at a different
        width reads a different directory.
        """
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm120-gpu123")
        env = {_server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path)}

        single = _server._kernel_cache_env(dict(env), device_indices=[0])
        group = _server._kernel_cache_env(dict(env), device_indices=[0, 1, 2, 3])

        assert single["TRITON_CACHE_DIR"].endswith("/device-0/triton")
        assert group["TRITON_CACHE_DIR"].endswith("/device-0_1_2_3/triton")
        assert single["TRITON_CACHE_DIR"] != group["TRITON_CACHE_DIR"]

    def test_explicit_upstream_path_wins(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm90-gpu123")
        explicit = tmp_path / "operator-deep-gemm"
        env = {
            _server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path / "managed"),
            "SGLANG_DG_CACHE_DIR": str(explicit),
        }

        cache_env = _server._kernel_cache_env(env, device_indices=[0])

        assert "SGLANG_DG_CACHE_DIR" not in cache_env
        assert not explicit.exists()
        assert "TRITON_CACHE_DIR" in cache_env

    def test_symlinked_root_resolves_to_its_target(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A mount reached through a symlink yields resolved cache paths."""
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm90-gpu123")
        target = tmp_path / "mounted-volume"
        target.mkdir()
        link = tmp_path / "kernel-cache"
        link.symlink_to(target, target_is_directory=True)

        cache_env = _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: str(link)}, device_indices=[0])

        namespace = target.resolve() / "v1" / "abi123" / "sm90-gpu123" / "device-0"
        assert cache_env["SGLANG_JIT_CACHE_DIR"] == str(namespace / "sglang" / "jit")
        assert all(Path(path).is_relative_to(namespace) for path in cache_env.values())

    @pytest.mark.skipif(shutil.which("ninja") is None or shutil.which("cc") is None, reason="needs ninja and cc")
    def test_kept_ninja_build_is_reused_after_its_mtimes_move(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A build whose files come back with new mtimes is reused, not rebuilt.

        A shared volume returns the files of an earlier container's build with
        mtimes later than the ones ninja logged, and a source can come back newer
        than its object.
        """
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm90-gpu123")
        ninja = str(shutil.which("ninja"))
        build = tmp_path / "v1" / "abi123" / "sm90-gpu123" / "device-0" / "tvm-ffi" / "kernel_0123"
        build.mkdir(parents=True)
        (build / "kernel.c").write_text("int kernel(void) { return 0; }\n")
        (build / "build.ninja").write_text(
            "rule cc\n  command = cc -MMD -MF $out.d -c $in -o $out\n  depfile = $out.d\n  deps = gcc\n"
            "build kernel.o: cc kernel.c\n"
        )
        subprocess.run([ninja], cwd=build, check=True, capture_output=True)  # noqa: S603 — trusted test command
        now = time.time()
        os.utime(build / "kernel.o", (now + 60, now + 60))
        os.utime(build / "kernel.c", (now + 120, now + 120))

        _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path)}, device_indices=[0])

        dry_run = subprocess.run(  # noqa: S603 — trusted test command
            [ninja, "-n", "-d", "explain"], cwd=build, check=True, capture_output=True, text=True
        )
        assert "no work to do" in dry_run.stdout, dry_run.stdout + dry_run.stderr

    def test_settles_each_ninja_build_to_its_oldest_logged_output(self, tmp_path: Path) -> None:
        build = tmp_path / "tvm-ffi" / "kernel_0123"
        build.mkdir(parents=True)
        (build / ".ninja_log").write_text(
            "# ninja log v7\n0\t10\t1700000005000000000\tkernel.so\tabc\n0\t5\t1700000002000000000\tkernel.o\tdef\n"
        )
        for name in ("kernel.cu", "kernel.o", "kernel.so", "build.ninja"):
            (build / name).write_text(name)
        triton = tmp_path / "triton" / "entry.json"
        triton.parent.mkdir()
        triton.write_text("{}")
        before = triton.stat().st_mtime_ns

        assert _server._settle_ninja_mtimes(tmp_path) == 5
        assert {path.stat().st_mtime_ns for path in build.iterdir()} == {1_700_000_002_000_000_000}
        assert triton.stat().st_mtime_ns == before
        assert _server._settle_ninja_mtimes(tmp_path) == 0

    def test_reads_every_kept_file_before_the_engine_starts(self, tmp_path: Path) -> None:
        (tmp_path / "triton" / "a").mkdir(parents=True)
        (tmp_path / "triton" / "a" / "kernel.cubin").write_bytes(b"x" * 3_000_000)
        (tmp_path / "deep-gemm").mkdir()
        (tmp_path / "deep-gemm" / "kernel.so").write_bytes(b"y" * 10)

        assert _server._read_kernel_cache(tmp_path) == (2, 3_000_010)

    def test_a_failed_pre_read_keeps_the_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm90-gpu123")
        monkeypatch.setattr(_server, "_read_kernel_cache", MagicMock(side_effect=OSError("transient read error")))

        cache_env = _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path)}, device_indices=[0])

        assert "TVM_FFI_CACHE_DIR" in cache_env

    def test_invalid_or_unwritable_root_falls_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_installed_jit_abi_key", lambda: "abi123")
        monkeypatch.setattr(_server, "_gpu_cache_key", lambda _device_indices: "sm90-gpu123")
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("x")

        assert _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: "relative"}, device_indices=[0]) == {}
        assert _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: str(blocker)}, device_indices=[0]) == {}
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        assert (
            _server._kernel_cache_env({_server.KERNEL_CACHE_ROOT_ENV_VAR: str(loop / "cache")}, device_indices=[0])
            == {}
        )

        with patch(
            "sie_server.adapters.sglang._server.tempfile.NamedTemporaryFile",
            side_effect=OSError("read-only cache"),
        ):
            assert (
                _server._kernel_cache_env(
                    {_server.KERNEL_CACHE_ROOT_ENV_VAR: str(tmp_path / "read-only")},
                    device_indices=[0],
                )
                == {}
            )


def test_startup_failure_error_distinguishes_crash_from_timeout() -> None:
    """A dead child is a crash, not a timeout: the loader reclassifies
    timeout-shaped messages as ModelLoadTimeoutError stamped with elapsed
    time, so the crash message must never match that pattern.
    """
    timeout_error = _server.startup_failure_error(None)
    assert "failed to start within timeout" in str(timeout_error)

    crash_error = _server.startup_failure_error(None, crash_exit_code=-9)
    assert "process exited during startup (exit code -9)" in str(crash_error)
    assert "failed to start within timeout" not in str(crash_error)


class TestLibraryPreread:
    """The environment's shared libraries are read once, before the first engine starts."""

    @pytest.fixture(autouse=True)
    def enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_server.LIBRARY_PREREAD_ENV_VAR, "1")
        monkeypatch.setattr(_server, "_libraries_read", False)

    def test_reads_each_shared_library_and_cuda_binary_once(self, tmp_path: Path) -> None:
        (tmp_path / "torch" / "lib").mkdir(parents=True)
        (tmp_path / "torch" / "lib" / "libtorch_cuda.so").write_bytes(b"a" * 3_000_000)
        (tmp_path / "nvidia").mkdir()
        (tmp_path / "nvidia" / "libcublasLt.so.12").write_bytes(b"b" * 7)
        (tmp_path / "nvidia" / "kernel.cubin").write_bytes(b"c" * 5)
        (tmp_path / "nvidia" / "notes.txt").write_bytes(b"d" * 11)
        (tmp_path / "nvidia" / "libcublasLt.so").symlink_to(tmp_path / "nvidia" / "libcublasLt.so.12")

        assert _server._read_libraries([tmp_path]) == (3, 3_000_012)

    def test_runs_once_per_process(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        read = MagicMock(return_value=(1, 2))
        monkeypatch.setattr(_server, "_read_libraries", read)
        monkeypatch.setattr(_server, "_library_roots", lambda: [tmp_path])

        _server.preread_libraries()
        _server.preread_libraries()

        read.assert_called_once_with([tmp_path])

    def test_off_when_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        read = MagicMock(return_value=(1, 2))
        monkeypatch.setattr(_server, "_read_libraries", read)
        monkeypatch.setenv(_server.LIBRARY_PREREAD_ENV_VAR, "0")

        _server.preread_libraries()

        read.assert_not_called()

    def test_a_failed_pre_read_still_launches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_server, "_read_libraries", MagicMock(side_effect=OSError("transient read error")))

        _server.preread_libraries()

    @patch("sie_server.adapters.sglang._server.follow_engine_output")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    def test_the_engine_starts_after_the_pre_read(
        self, popen: MagicMock, follow: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        order: list[str] = []
        monkeypatch.setattr(_server, "_read_libraries", lambda roots: order.append("read") or (0, 0))
        popen.side_effect = lambda *args, **kwargs: order.append("engine") or MagicMock()

        with _server.open_output_log() as output:
            _server.launch_sglang_server(["python"], device_indices=[0], output_file=output)

        assert order == ["read", "engine"]
        follow.assert_called_once()


class TestWidthAgainstModelShape:
    """A width must divide the dimensions the engine shards across ranks.

    The engine asserts this itself, but only after loading weights, which on a
    multi-accelerator load holds every card in the group for minutes before the
    launch fails, and a supervisor that restarts the worker repeats that.
    """

    @staticmethod
    def _model_dir(tmp_path: Path, **config: object) -> str:
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(tmp_path)

    @pytest.mark.parametrize("width", [1, 2, 4])
    def test_a_dividing_width_is_accepted(self, tmp_path: Path, width: int) -> None:
        path = self._model_dir(tmp_path, num_attention_heads=28, num_key_value_heads=4)

        _server.validate_width_against_model_config(width, model_name_or_path=path)

    def test_a_width_that_splits_attention_heads_unevenly_is_refused(self, tmp_path: Path) -> None:
        path = self._model_dir(tmp_path, num_attention_heads=28, num_key_value_heads=28)

        with pytest.raises(ValueError, match="num_attention_heads=28"):
            _server.validate_width_against_model_config(8, model_name_or_path=path)

    def test_a_width_that_splits_key_value_heads_unevenly_is_refused(self, tmp_path: Path) -> None:
        """Neither a multiple nor a divisor: the heads can be neither split nor replicated."""
        path = self._model_dir(tmp_path, num_attention_heads=24, num_key_value_heads=6)

        with pytest.raises(ValueError, match="num_key_value_heads=6"):
            _server.validate_width_against_model_config(4, model_name_or_path=path)

    def test_fewer_key_value_heads_than_the_width_are_replicated(self, tmp_path: Path) -> None:
        """A width above the group count is legal: the engine replicates the heads.

        Refusing it would reject a shape that serves, which this check exists
        never to do.
        """
        path = self._model_dir(tmp_path, num_attention_heads=32, num_key_value_heads=4)

        _server.validate_width_against_model_config(8, model_name_or_path=path)

    def test_a_multimodal_config_is_checked_against_its_text_stack(self, tmp_path: Path) -> None:
        """Top-level head counts can describe the vision tower, which is not sharded."""
        path = self._model_dir(
            tmp_path,
            num_attention_heads=12,
            text_config={"num_attention_heads": 32, "num_key_value_heads": 8},
        )

        _server.validate_width_against_model_config(8, model_name_or_path=path)

    def test_width_one_is_never_checked(self, tmp_path: Path) -> None:
        """Single-device serving shards nothing, so no division has to hold."""
        path = self._model_dir(tmp_path, num_attention_heads=7, num_key_value_heads=7)

        _server.validate_width_against_model_config(1, model_name_or_path=path)

    def test_an_unreadable_config_checks_nothing(self, tmp_path: Path) -> None:
        """Best effort: this may only turn a later crash into an earlier error.

        It must never reject a shape that would have worked, so a model whose
        config cannot be read without a download is left to the engine.
        """
        _server.validate_width_against_model_config(4, model_name_or_path=str(tmp_path / "absent"))
        _server.validate_width_against_model_config(4, model_name_or_path="org/not-in-any-cache")

    def test_a_malformed_config_checks_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "config.json").write_text("{not json", encoding="utf-8")

        _server.validate_width_against_model_config(4, model_name_or_path=str(tmp_path))

    def test_missing_or_nonsense_head_counts_are_skipped(self, tmp_path: Path) -> None:
        path = self._model_dir(tmp_path, num_attention_heads=0, num_key_value_heads="many")

        _server.validate_width_against_model_config(4, model_name_or_path=path)


class TestEmbeddingEngineLiveness:
    """The embedding adapter must notice its engine dying, like generation does."""

    @staticmethod
    def _adapter() -> object:
        from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter

        return SGLangEmbeddingAdapter(model_name_or_path="org/embed", dense_dim=768)

    def test_an_unloaded_adapter_reports_not_loaded(self) -> None:
        adapter = self._adapter()

        with pytest.raises(RuntimeError, match="not loaded"):
            adapter._check_loaded()

    def test_a_live_engine_passes(self) -> None:
        adapter = self._adapter()
        adapter._server_url = "http://localhost:30005"
        adapter._process = MagicMock(poll=MagicMock(return_value=None))

        adapter._check_loaded()

    def test_a_dead_engine_is_a_terminal_error_not_a_timeout(self) -> None:
        adapter = self._adapter()
        adapter._server_url = "http://localhost:30005"
        adapter._process = MagicMock(poll=MagicMock(return_value=-9))

        with pytest.raises(RuntimeError, match="exited with code -9"):
            adapter._check_loaded()

    def test_the_removed_pooling_option_is_no_longer_accepted(self) -> None:
        """Neither pinned engine declares a pooling flag, so the option was dead.

        It is better refused by the loader's unknown-option check than emitted
        and rejected by the engine at startup.
        """
        from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
        from sie_server.core.loader import reject_unknown_loadtime_options

        with pytest.raises(ValueError, match="pooling_method"):
            reject_unknown_loadtime_options(SGLangEmbeddingAdapter, {"pooling_method": "mean"}, model_name="demo")


class TestEmbeddingGroupLaunch:
    """An embedding profile that declares a width, through the real ``load``."""

    @staticmethod
    def _reserving(port: int) -> object:
        def reserve(start_port: int = _server.BASE_PORT) -> int:
            _server._RESERVED_PORTS.add(port)
            return port

        return reserve

    @patch("sie_server.adapters.sglang._server.os.getpgid", return_value=12345)
    @patch("sie_server.adapters.sglang._server.os.killpg")
    @patch("sie_server.adapters.sglang._server.subprocess.Popen")
    @patch("sie_server.adapters.sglang._server.requests.get")
    def test_a_width_launches_the_whole_group_and_hands_every_port_back(
        self,
        mock_requests_get: MagicMock,
        mock_popen: MagicMock,
        mock_killpg: MagicMock,
        mock_getpgid: MagicMock,
    ) -> None:
        mock_popen.return_value = MagicMock(
            pid=12345, poll=MagicMock(return_value=None), wait=MagicMock(return_value=None)
        )
        mock_requests_get.return_value = MagicMock(status_code=200)
        ports = iter([30011, 30411])
        adapter = SGLangEmbeddingAdapter(
            model_name_or_path="Qwen/Qwen3-Embedding-8B",
            tensor_parallel_size=2,
            watchdog_timeout_s=90.0,
        )

        try:
            with patch(
                "sie_server.adapters.sglang._server.find_free_port",
                side_effect=lambda start_port=_server.BASE_PORT: self._reserving(next(ports))(start_port),
            ):
                adapter.load("cuda:2")

            cmd = mock_popen.call_args[0][0]
            env = mock_popen.call_args.kwargs["env"]
            assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
            assert cmd[cmd.index("--nccl-port") + 1] == "30411"
            assert cmd[cmd.index("--watchdog-timeout") + 1] == "90.0"
            assert "--disable-piecewise-cuda-graph" in cmd
            assert env["CUDA_VISIBLE_DEVICES"] == "2,3"

            adapter.unload()

            assert {30011, 30411}.isdisjoint(_server._RESERVED_PORTS)
        finally:
            _server.release_port(30011)
            _server.release_port(30411)

    def test_a_declared_collective_port_at_width_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="nccl_port applies only above"):
            SGLangEmbeddingAdapter(model_name_or_path="Qwen/Qwen3-Embedding-8B", nccl_port=30499)


@pytest.fixture(autouse=True)
def mock_memory_hardware(monkeypatch):
    """Launch lifecycle tests use synthetic weight metadata and CUDA capacity."""
    monkeypatch.setattr(_memory, "device_memory", lambda _: (80 * _memory.GIB, 80 * _memory.GIB))
    monkeypatch.setattr(_memory.SGLangMemoryBudget, "static_bytes", 8 * _memory.GIB)
