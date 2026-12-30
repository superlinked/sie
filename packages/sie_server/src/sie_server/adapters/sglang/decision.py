"""Selected-label decision scoring through SIE's existing CUDA 13 SGLang engine.

A profile may declare runtime LoRAs with the same ``lora_paths`` and capacity
options as SGLang generation. SGLang selects the adapter per request, so each
call's ``options["lora"]`` goes with its rows and one engine batch may mix
adapters. An adapter that also targets ``lm_head`` scores its label tokens with
its own label rows, so adapters of one base model need not share a head.

The CUDA 13 lane launches SGLang without prefill CUDA graphs. A decision item
is one short prefill, so without them each forward is bound by kernel launches;
a profile may set ``disable_piecewise_cuda_graph: false`` to capture them.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import re
import threading
from collections import deque
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ClassVar, cast
from uuid import uuid4

import requests
import torch
from requests.adapters import HTTPAdapter

from sie_server.adapters._checkpoint import resolve_checkpoint
from sie_server.adapters._spec import AdapterSpec
from sie_server.adapters._transformers_compat import install_transformers_security_fixes
from sie_server.adapters._types import ERR_NOT_LOADED, ComputePrecision
from sie_server.adapters.decision import knowline
from sie_server.adapters.decision.base import MAX_FORWARD_ROWS, MAX_ITEM_TOKENS, DecisionBatchAdapter, Row
from sie_server.adapters.decision.questions import Question, entropy_confidence
from sie_server.adapters.sglang._lora import SGLangLoraMixin
from sie_server.adapters.sglang.cuda13 import SGLangCuda13Adapter
from sie_server.core.inference_output import ExtractOutput
from sie_server.core.load_errors import ModelConfigurationError
from sie_server.types.inputs import InvalidInputError, Item

_COMMIT = re.compile(r"[0-9a-f]{40}")


class EngineResponseError(RuntimeError):
    """The engine answered a decision request with a response that breaks its contract.

    A server-side fault, not an input the caller can fix.
    """


# The engine name of the LoRA the current ``extract`` call holds a lease on.
logger = logging.getLogger(__name__)

_CALL_LORA: ContextVar[str | None] = ContextVar("sie_decision_call_lora", default=None)
# While ``prime_extract_groups`` plans a batch, the engine calls an ``extract`` would make,
# as (rows, label ids, engine LoRA); then the answers to replay in the same order.
_PLANNED_CALLS: ContextVar[list[tuple[list[Row], list[list[int]], str | None]] | None] = ContextVar(
    "sie_decision_planned_calls", default=None
)
_REPLAYED_CALLS: ContextVar[deque[list[list[float]]] | None] = ContextVar("sie_decision_replayed_calls", default=None)
# Primed outputs kept for the worker's per-configuration calls; a missed one is dropped.
_MAX_PRIMED = 256


class _EncodeOnce:
    """The decision tokenizer with a cheaper, remembered ``encode``.

    Tokenization runs under the adapter's tokenizer lock, so it is serial across
    the worker's dispatch threads, and an item is tokenized up to three times: for
    its queue cost estimate, and twice when ``prime_extract_groups`` plans and
    replays a mixed-LoRA batch. Under load the dispatch threads queue on that lock.
    ``encode`` therefore goes straight to the fast tokenizer's Rust backend when the
    backend has no truncation or padding set (the same ids, without the Python
    encoding wrapper), and is remembered for recent texts. Everything but ``encode``
    is the tokenizer's own. Only texts up to ``max_chars`` are kept, so
    the cache holds at most ``maxsize`` short texts and their ids (about 80 MB at
    the defaults); it goes with the adapter's tokenizer on unload.
    """

    def __init__(self, tokenizer: Any, maxsize: int = 4096, max_chars: int = 512) -> None:
        self._tokenizer = tokenizer
        self._max_chars = max_chars
        self._encode = functools.lru_cache(maxsize=maxsize)(self._encode_uncached)

    def _encode_uncached(self, text: str, kwargs: tuple[tuple[str, Any], ...]) -> tuple[int, ...]:
        options = dict(kwargs)
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if (
            backend is not None
            and set(options) <= {"add_special_tokens"}
            and backend.truncation is None
            and backend.padding is None
        ):
            return tuple(backend.encode(text, add_special_tokens=options.get("add_special_tokens", True)).ids)
        return tuple(self._tokenizer.encode(text, **options))

    def encode(self, text: Any, **kwargs: Any) -> list[int]:
        if not isinstance(text, str) or len(text) > self._max_chars:
            return self._tokenizer.encode(text, **kwargs)
        try:
            return list(self._encode(text, tuple(sorted(kwargs.items()))))
        except TypeError:  # an unhashable argument
            return self._tokenizer.encode(text, **kwargs)

    def clear(self) -> None:
        """Drop every kept encoding now, rather than when the proxy is collected."""
        self._encode.cache_clear()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Special methods are looked up on the type, not through ``__getattr__``.
        return self._tokenizer(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


def _split_lora(options: dict[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
    """The call's LoRA selection and the decision options without it."""
    if not isinstance(options, dict) or "lora" not in options:
        return None, options
    rest = {key: value for key, value in options.items() if key != "lora"}
    return options["lora"], rest


class SGLangDecisionAdapter(SGLangLoraMixin, DecisionBatchAdapter):
    """Reuse the generation engine lifecycle while exposing only typed extraction."""

    spec: ClassVar[AdapterSpec] = AdapterSpec(
        inputs=("text",), outputs=("json",), unload_fields=("_tokenizer",), surfaces=("decisions",)
    )
    requires_main_thread = False
    manages_own_load_timeout = True
    # Checkpoint files beyond the tokenizer that ``load`` reads.
    _checkpoint_files: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        max_seq_length: int | None = None,
        max_forward_tokens: int = 16384,
        structured_noul: bool = True,
        temperatures: dict[str, float] | None = None,
        compute_precision: ComputePrecision = "bfloat16",
        revision: str | None = None,
        request_timeout_s: float = 120.0,
        mem_fraction_static: float | None = None,
        extra_launch_args: list[str] | None = None,
        max_concurrent_dispatch: int = 1,
        lora_paths: dict[str, str] | None = None,
        max_loras_per_batch: int = 4,
        max_loaded_loras: int | None = None,
        preload_loras: list[str] | None = None,
        lora_revisions: dict[str, str | None] | None = None,
        max_lora_rank: int | None = None,
        lora_target_modules: list[str] | None = None,
        disable_piecewise_cuda_graph: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if max_seq_length is None:
            max_seq_length = 8192
        if type(max_seq_length) is not int or not 1 <= max_seq_length <= 16384:
            raise ValueError("Decision max_seq_length must be between 1 and 16384")
        if type(max_forward_tokens) is not int or not max_seq_length <= max_forward_tokens <= MAX_ITEM_TOKENS:
            raise ValueError("max_forward_tokens must cover one full row and be at most 32768")
        if type(structured_noul) is not bool:
            raise ValueError("structured_noul must be a boolean")
        if temperatures is not None and (
            not isinstance(temperatures, dict)
            or set(temperatures) - {"choice", "noul", "score"}
            or any(
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                for value in temperatures.values()
            )
        ):
            raise ValueError("Decision temperatures must map question types to positive finite numbers")
        if (
            type(request_timeout_s) not in (int, float)
            or not math.isfinite(request_timeout_s)
            or request_timeout_s <= 0
        ):
            raise ValueError("request_timeout_s must be positive and finite")
        if type(max_concurrent_dispatch) is not int or max_concurrent_dispatch < 1:
            raise ValueError("max_concurrent_dispatch must be a positive integer")
        if any(str(arg).split("=", 1)[0] == "--revision" for arg in extra_launch_args or []):
            raise ValueError("Decision scoring serves the checkpoint revision it loads; omit --revision")
        forbidden = {"trust_remote_code", "grammar_backend", "speculative"}
        if forbidden.intersection(kwargs):
            raise ValueError(f"Decision scoring does not accept {sorted(forbidden.intersection(kwargs))}")
        self._model_name_or_path, self._revision = str(model_name_or_path), revision
        self._compute_precision = compute_precision
        self._max_seq_length, self._max_forward_tokens = max_seq_length, max_forward_tokens
        self._structured_noul, self._request_timeout_s = structured_noul, request_timeout_s
        self._temperatures = dict(temperatures or {})
        self._engine = SGLangCuda13Adapter(
            str(model_name_or_path),
            # SGLang 0.5.20 rejects input_len >= context_len - 6.
            max_seq_length=max_seq_length + 7,
            compute_precision=compute_precision,
            revision=revision,
            trust_remote_code=False,
            grammar_backend=None,
            mem_fraction_static=mem_fraction_static,
            extra_launch_args=extra_launch_args,
            lora_paths=lora_paths,
            max_loras_per_batch=max_loras_per_batch,
            max_loaded_loras=max_loaded_loras,
            preload_loras=preload_loras,
            lora_revisions=lora_revisions,
            max_lora_rank=max_lora_rank,
            lora_target_modules=lora_target_modules,
            disable_piecewise_cuda_graph=disable_piecewise_cuda_graph,
            **kwargs,
        )
        self._lora = self._engine._lora
        self._max_concurrent_dispatch = max_concurrent_dispatch
        self._tokenizer: Any = None
        self._codes: tuple[str, ...] = ()
        self._code_ids: tuple[int, ...] = ()
        self._session: requests.Session | None = None
        self._device: str | None = None
        self._primed: dict[int, tuple[list[Item], ExtractOutput]] = {}
        self._primed_lock = threading.Lock()

    @classmethod
    def reject_unservable_device(cls, device: str, loadtime: Mapping[str, Any], *, model_name: str) -> None:
        """Refuse every device without CUDA."""
        if not device.startswith("cuda"):
            msg = f"Model '{model_name}' needs an NVIDIA GPU, got device {device!r}"
            raise ModelConfigurationError(msg)

    def load(self, device: str) -> None:
        from transformers import AutoTokenizer

        if not device.startswith("cuda"):
            raise ValueError("SGLang decision scoring requires CUDA")
        directory = resolve_checkpoint(
            self._model_name_or_path,
            revision=self._revision,
            allow_patterns=(
                "config.json",
                "tokenizer*",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
                "chat_template*",
                *self._checkpoint_files,
            ),
        )
        install_transformers_security_fixes()
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
        self._configure(directory)
        if Path(self._model_name_or_path).is_dir():
            # Local checkpoint (#1143): launch the engine at the resolved
            # directory the configuration was just read from, not the
            # original path — a symlink retargeted between the config reads
            # above and the engine child's weight load must not swap the
            # weights out from under the scoring config. Checked before the
            # commit-name branch: a local snapshots/<40-hex> target is a
            # local path that happens to be commit-named, and --revision
            # does not pin a local path for the engine's own loader.
            self._engine._model_name_or_path = str(directory)
        elif _COMMIT.fullmatch(directory.name):
            # The engine downloads its own snapshot; launching it at the commit read here keeps
            # the configuration and the weights from one revision.
            self._engine._revision = directory.name
        codes, ids = self._label_tokens(tokenizer)
        try:
            self._engine.load(device)
            self._session = requests.Session()
            self._session.trust_env = False
            pool = max(10, self.max_concurrent_dispatch())
            self._session.mount("http://", HTTPAdapter(pool_connections=pool, pool_maxsize=pool))
        except BaseException:
            self.unload()
            raise
        self._tokenizer, self._codes, self._code_ids, self._device = _EncodeOnce(tokenizer), codes, ids, device

    def _configure(self, directory: Path) -> None:
        """Read checkpoint-side configuration before the engine starts."""

    def _label_tokens(self, tokenizer: Any) -> tuple[tuple[str, ...], tuple[int, ...]]:
        return knowline.labels(tokenizer)

    def unload(self) -> None:
        try:
            self._engine.unload()
        finally:
            if self._session is not None:
                self._session.close()
            if isinstance(self._tokenizer, _EncodeOnce):
                self._tokenizer.clear()
            self._session, self._tokenizer, self._device = None, None, None
            self._codes, self._code_ids = (), ()

    def memory_footprint(self) -> int:
        return self._engine.memory_footprint()

    def load_required_memory_bytes(self, *, device_type: str, device_total_bytes: int) -> int | None:
        return self._engine.load_required_memory_bytes(device_type=device_type, device_total_bytes=device_total_bytes)

    def engine_exit_code(self) -> int | None:
        return self._engine.engine_exit_code()

    def max_concurrent_dispatch(self) -> int:
        """Calls the worker may have in flight to SGLang at once; the engine batches their rows together.

        Above 1, calls for different LoRAs reach the engine side by side, so
        one forward can serve several adapters.
        """
        return self._max_concurrent_dispatch

    def extract_groups_share_one_call(self) -> bool:
        """One batch's configurations, LoRAs included, are answered by one engine call.

        SGLang takes a LoRA per row, so :meth:`prime_extract_groups` scores every
        configuration of a batch, whatever LoRA each selects, in one ``/generate``.
        """
        return True

    def prime_extract_groups(self, groups: list[dict[str, Any]]) -> None:
        """Score every configuration of one batch in one engine call, each row with its own LoRA.

        Each configuration's ``extract`` runs once to plan its engine calls and once
        to replay their answers; its output waits for the worker's own call with the
        same ``items``. A configuration whose LoRA cannot be leased, or whose planning
        fails, is left to that call, which reports the error.
        """
        with contextlib.ExitStack() as leases:
            plans: list[tuple[dict[str, Any], list[tuple[list[Row], list[list[int]], str | None]]]] = []
            for group in groups:
                try:
                    leases.enter_context(self._lora.lease(_split_lora(group.get("options"))[0]))
                except ValueError:
                    continue
                calls: list[tuple[list[Row], list[list[int]], str | None]] = []
                token = _PLANNED_CALLS.set(calls)
                try:
                    self.extract(**group)
                except Exception:  # noqa: BLE001 - the configuration's own call reports it
                    logger.debug("Decision configuration left to its own call", exc_info=True)
                    continue
                finally:
                    _PLANNED_CALLS.reset(token)
                plans.append((group, calls))
            if len(plans) < 2:
                return
            answers: deque[list[float]] = deque()
            for request in self._engine_requests([call for _group, calls in plans for call in calls]):
                rows = [row for call_rows, _ids, _lora in request for row in call_rows]
                ids = [selected for _rows, call_ids, _lora in request for selected in call_ids]
                loras = [lora for call_rows, _ids, lora in request for _row in call_rows]
                answers.extend(self._label_logprobs(rows, ids, loras=loras))
            for group, calls in plans:
                replay = deque([answers.popleft() for _row in call_rows] for call_rows, _ids, _lora in calls)
                token = _REPLAYED_CALLS.set(replay)
                try:
                    output = self.extract(**group)
                finally:
                    _REPLAYED_CALLS.reset(token)
                with self._primed_lock:
                    if len(self._primed) >= _MAX_PRIMED:
                        self._primed.clear()
                    self._primed[id(group["items"])] = (group["items"], output)

    def _engine_requests(
        self, calls: list[tuple[list[Row], list[list[int]], str | None]]
    ) -> list[list[tuple[list[Row], list[list[int]], str | None]]]:
        """Pack planned calls, in order, into engine requests within one forward's limits.

        Each planned call already fits ``MAX_FORWARD_ROWS`` rows and ``max_forward_tokens``
        (its longest row times its row count); consecutive calls share a request while
        the request still does.
        """
        requests: list[list[tuple[list[Row], list[list[int]], str | None]]] = []
        current: list[tuple[list[Row], list[list[int]], str | None]] = []
        for call in calls:
            rows = [row for call_rows, _ids, _lora in current for row in call_rows] + call[0]
            fits = len(rows) <= MAX_FORWARD_ROWS and max(row.length for row in rows) * len(rows) <= (
                self._max_forward_tokens
            )
            if current and not fits:
                requests.append(current)
                current = []
            current.append(call)
        if current:
            requests.append(current)
        return requests

    def extract(self, items: list[Item], *, options: dict[str, Any] | None = None, **kwargs: Any) -> ExtractOutput:
        """Score ``items`` with the LoRA ``options["lora"]`` selects, held resident until the call returns."""
        if _PLANNED_CALLS.get() is None and _REPLAYED_CALLS.get() is None:
            with self._primed_lock:
                primed = self._primed.pop(id(items), None)
            if primed is not None and primed[0] is items:
                return primed[1]
        selected, rest = _split_lora(options)
        with self._lora.lease(selected) as engine_name:
            token = _CALL_LORA.set(engine_name)
            try:
                return super().extract(items, options=rest, **kwargs)
            finally:
                _CALL_LORA.reset(token)

    def extract_item_costs(
        self, items: list[Item], *, options: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[int] | None:
        return super().extract_item_costs(items, options=_split_lora(options)[1], **kwargs)

    def _check_decision_loaded(self) -> None:
        if self._tokenizer is None or self._session is None or self._engine.server_url is None:
            raise RuntimeError(ERR_NOT_LOADED)
        self._engine._check_loaded()

    def _parse_questions(self, schema: dict[str, Any] | None) -> tuple[Question, ...]:
        questions = super()._parse_questions(schema)
        if any(len(question.keys) < 2 for question in questions):
            raise InvalidInputError("KnowLine questions require at least two options")
        return questions

    def _item_rows(self, index: int, item: Item, questions: tuple[Question, ...]) -> list[Row]:
        state = self._raw_state(item)
        with self._tokenizer_guard():
            inputs = knowline.prompts(
                self._tokenizer,
                state,
                questions,
                self._codes,
                structured_noul=self._structured_noul,
                max_seq_length=self._max_seq_length,
            )
        return [
            Row(
                index,
                (question,),
                {"input_ids": torch.tensor(ids, dtype=torch.long)},
                temperature=self._temperatures.get(question.kind, 1.0),
            )
            for question, ids in zip(questions, inputs, strict=True)
        ]

    def _forward(self, rows: list[Row]) -> list[list[float]]:
        ids = [list(self._code_ids[: len(row.question.keys)]) for row in rows]
        distributions: list[list[float]] = []
        for row, values in zip(rows, self._label_logprobs(rows, ids), strict=True):
            peak = max(values)
            weights = [math.exp((value - peak) / row.temperature) for value in values]
            total = math.fsum(weights)
            probabilities = [weight / total for weight in weights]
            if row.question.kind == "noul":
                probabilities.reverse()
            distributions.append(probabilities)
        return distributions

    def _label_logprobs(
        self, rows: list[Row], ids: list[list[int]], *, loras: list[str | None] | None = None
    ) -> list[list[float]]:
        """Next-token log-probabilities of each row's selected label ids, in the order given.

        ``loras`` gives each row its own engine LoRA; by default every row uses the
        LoRA the current ``extract`` call leased.
        """
        planned = _PLANNED_CALLS.get()
        if planned is not None:
            planned.append((rows, ids, _CALL_LORA.get()))
            return [[-math.log(len(selected))] * len(selected) for selected in ids]
        replayed = _REPLAYED_CALLS.get()
        if replayed is not None:
            return replayed.popleft()
        self._check_decision_loaded()
        session = self._session
        if session is None:
            raise RuntimeError(ERR_NOT_LOADED)
        payload: dict[str, Any] = {
            "rid": [uuid4().hex for _ in rows],
            "input_ids": [row.inputs["input_ids"].tolist() for row in rows],
            "sampling_params": {
                "max_new_tokens": 1,
                "min_new_tokens": 0,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repetition_penalty": 1.0,
            },
            "return_logprob": True,
            "logprob_start_len": -1,
            "token_ids_logprob": ids,
        }
        if loras is None:
            lora = _CALL_LORA.get()
            loras = None if lora is None else [lora] * len(rows)
        if loras is not None and any(name is not None for name in loras):
            payload["lora_path"] = loras
        try:
            response = session.post(
                f"{self._engine.server_url}/generate", json=payload, timeout=self._request_timeout_s
            )
            response.raise_for_status()
        except requests.RequestException:
            try:
                session.post(
                    f"{self._engine.server_url}/abort_request",
                    json={"rid": payload["rid"]},
                    timeout=min(10.0, self._request_timeout_s),
                ).raise_for_status()
            except requests.RequestException:
                pass
            raise
        try:
            results = response.json()
        except ValueError as exc:
            raise EngineResponseError("SGLang returned an unreadable decision response") from exc
        if not isinstance(results, list) or len(results) != len(rows):
            raise EngineResponseError("SGLang returned the wrong decision batch size")
        logprobs: list[list[float]] = []
        for row, selected, result in zip(rows, ids, results, strict=True):
            if not isinstance(result, dict):
                raise EngineResponseError("SGLang returned an invalid decision result")
            meta = cast("dict[str, Any]", result)["meta_info"]
            if meta.get("prompt_tokens") != row.length:
                raise EngineResponseError("SGLang changed a decision row's input token count")
            steps = meta.get("output_token_ids_logprobs")
            if not isinstance(steps, list) or len(steps) != 1:
                raise EngineResponseError("SGLang did not return exactly one decision readout")
            entries = steps[0]
            try:
                if any(type(entry[1]) is not int for entry in entries):
                    raise EngineResponseError("SGLang returned a non-integer decision label token id")
                got = {int(entry[1]): entry[0] for entry in entries}
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                raise EngineResponseError("SGLang returned a malformed decision label entry") from exc
            if set(got) != set(selected) or len(entries) != len(selected):
                raise EngineResponseError("SGLang did not return every selected label exactly once")
            values = [got[token] for token in selected]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise EngineResponseError("SGLang returned nonfinite decision label probabilities")
            logprobs.append([float(value) for value in values])
        return logprobs

    def _answer(self, question: Question, probabilities: list[float]) -> dict[str, Any]:
        result = super()._answer(question, probabilities)
        if question.kind != "noul":
            result["confidence"] = entropy_confidence(probabilities)
        return result
