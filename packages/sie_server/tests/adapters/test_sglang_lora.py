"""Runtime LoRA contracts without importing SGLang or allocating a GPU."""

import asyncio
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file
from sie_server.adapters._generation_base import GenerationInvalidRequestError, GenerationLoraLoadingError
from sie_server.adapters.lora import LoraStateUncertainError, LoraUnavailableError
from sie_server.adapters.sglang._lora import SGLangLoraManager, SGLangLoraMixin, leased_generation
from sie_server.adapters.sglang.embedding import SGLangEmbeddingAdapter
from sie_server.adapters.sglang.generation import SGLangGenerationAdapter


def manager(**kwargs):
    return SGLangLoraManager(
        kwargs.pop("paths", {"a": "org/a", "b": "org/b"}),
        preload=kwargs.pop("preload", []),
        revisions=kwargs.pop("revisions", {"org/a": "a" * 40}),
        max_rank=8,
        target_modules=["q_proj"],
        max_per_batch=kwargs.pop("max_per_batch", 2),
        server_url=lambda: "http://localhost:1234",
        mutation_timeout_s=0.5,
        **kwargs,
    )


def prepared(loras, tmp_path, monkeypatch, name="a"):
    """Fetch ``name`` from a valid local adapter and return the validated snapshot the manager keeps."""
    directory = tmp_path / f"source-{name}"
    directory.mkdir(exist_ok=True)
    (directory / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((4, 2), dtype=np.float32)},
        str(directory / "adapter_model.safetensors"),
    )
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: directory)
    return loras.fetch(name)


@pytest.mark.parametrize("preload", ["a", ["a", "a"], ["unknown"], [1], {}])
def test_preload_selector_is_strict(preload):
    with pytest.raises(ValueError, match="preload_loras"):
        manager(preload=preload)


def test_deferred_engine_is_enabled_with_empty_preload():
    loras = manager()
    args = loras.launch_args()
    assert "--enable-lora" in args
    assert "--lora-paths" not in args
    assert args[args.index("--max-lora-rank") + 1] == "8"
    assert loras.runtime_config().preloaded == frozenset()


def test_omitted_selector_preloads_and_pins_existing_sources(monkeypatch):
    loras = manager(preload=None)
    monkeypatch.setattr(loras, "fetch", lambda source: "/cache/" + source.rsplit("/", 1)[1])
    args = loras.launch_args()
    assert args[args.index("--lora-paths") + 1 :] == ["a=/cache/a", "b=/cache/b"]
    loras.started()
    assert loras.available == ["a", "b"]
    with pytest.raises(ValueError, match="pinned"):
        loras.unload("a")


@pytest.mark.parametrize("explicit_preload", [False, True])
@pytest.mark.parametrize(
    ("count", "max_per_batch", "configured", "expected"),
    [(12, 2, None, 12), (2, 16, 3, 16), (2, 2, 1, 2)],
)
def test_startup_only_capacity_preserves_all_pinned_sources_and_batch_size(
    monkeypatch, explicit_preload, count, max_per_batch, configured, expected
):
    monkeypatch.setenv("SIE_MAX_LORAS_PER_MODEL", "10")
    paths = {f"adapter{i}": f"org/adapter{i}" for i in range(count)}
    loras = manager(
        paths=paths,
        preload=list(paths) if explicit_preload else None,
        max_loaded=configured,
        max_per_batch=max_per_batch,
    )
    monkeypatch.setattr(loras, "fetch", lambda source: "/cache/" + source.rsplit("/", 1)[1])
    args = loras.launch_args()
    assert args[args.index("--max-loaded-loras") + 1] == str(expected)
    assert args[args.index("--max-loras-per-batch") + 1] == str(max_per_batch)
    assert set(args[args.index("--lora-paths") + 1 :]) == {f"{alias}=/cache/{alias}" for alias in paths}
    config = loras.runtime_config()
    assert config.max_loaded == expected
    assert config.preloaded == config.pinned == frozenset(paths.values())


@pytest.mark.parametrize("preload", [[], ["a"]])
def test_deferred_capacity_remains_configured_even_with_more_declared_sources(preload):
    paths = {"a": "org/a", "b": "org/b", "c": "org/c", "d": "org/d"}
    loras = manager(paths=paths, preload=preload, max_loaded=3)
    assert loras.runtime_config().max_loaded == 3
    with pytest.raises(ValueError, match="must not exceed"):
        manager(paths=paths, preload=preload, max_loaded=3, max_per_batch=4)
    with pytest.raises(ValueError, match="must not exceed"):
        manager(paths=paths, preload=["a", "b", "c"], max_loaded=2)


@pytest.mark.parametrize("field", ["max_loaded", "max_per_batch"])
@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5, "3"])
def test_startup_only_capacity_does_not_mask_invalid_limits(field, invalid):
    with pytest.raises(ValueError, match="positive"):
        manager(preload=None, **{field: invalid})


def test_admin_key_is_issued_only_for_deferred_adapters_and_cleared_on_close():
    deferred = manager()
    assert deferred.issue_admin_key(required=False) is None
    first = deferred.issue_admin_key(required=True)
    second = deferred.issue_admin_key(required=True)
    assert first
    assert second
    assert first != second
    assert deferred.admin_headers() == {"Authorization": f"Bearer {second}"}
    deferred.close()
    assert deferred.admin_headers() == {}
    assert manager(preload=None).issue_admin_key(required=True) is None


def test_mutation_presents_the_admin_key(monkeypatch):
    post = Mock(return_value=Mock(json=Mock(return_value={"success": True})))
    monkeypatch.setattr("sie_server.adapters.sglang._lora.requests.post", post)
    loras = manager()
    key = loras.issue_admin_key(required=True)
    loras._mutate("unload_lora_adapter", {"lora_name": "a"})
    assert post.call_args.kwargs["headers"] == {"Authorization": f"Bearer {key}"}


def test_undeclared_source_never_fetches_or_calls_engine(monkeypatch):
    fetch = Mock()
    post = Mock()
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", fetch)
    monkeypatch.setattr("sie_server.adapters.sglang._lora.requests.post", post)
    loras = manager()
    for operation in (loras.fetch, loras.load, loras.unload):
        with pytest.raises(ValueError, match="not declared"):
            operation("attacker/arbitrary")
    fetch.assert_not_called()
    post.assert_not_called()


def test_fetch_uses_immutable_revision_and_only_adapter_files(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((4, 2), dtype=np.float32)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    fetch = Mock(return_value=tmp_path)
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", fetch)
    (tmp_path / "unvalidated.safetensors").write_bytes(b"must not reach the engine")
    loras = manager()
    snapshot = Path(loras.fetch("a"))
    assert snapshot != tmp_path
    assert sorted(path.name for path in snapshot.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert (snapshot / "adapter_model.safetensors").read_bytes() == (
        tmp_path / "adapter_model.safetensors"
    ).read_bytes()
    fetch.assert_called_once_with("org/a", "a" * 40)
    with pytest.raises(ValueError, match="revision"):
        loras.fetch("a", "b" * 40)
    loras.close()
    assert not snapshot.exists()
    assert (tmp_path / "adapter_model.safetensors").exists()


def test_sglang_prepares_pinned_cluster_adapter_with_network_denied(tmp_path, monkeypatch):
    cluster = tmp_path / "cluster"
    cached = cluster / "models--org--a" / "snapshots" / ("a" * 40)
    cached.mkdir(parents=True)
    (cached / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((4, 2), dtype=np.float32)},
        str(cached / "adapter_model.safetensors"),
    )
    monkeypatch.setenv("SIE_LOCAL_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("SIE_CLUSTER_CACHE", str(cluster))
    monkeypatch.setenv("SIE_HF_FALLBACK", "false")
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("network forbidden")))
    monkeypatch.setattr("huggingface_hub.snapshot_download", Mock(side_effect=AssertionError("Hub forbidden")))
    loras = manager()
    try:
        prepared = Path(loras.fetch("a"))
        assert prepared != cached
        assert {path.name for path in prepared.iterdir()} == {"adapter_config.json", "adapter_model.safetensors"}
        assert (prepared / "adapter_model.safetensors").read_bytes() == (
            cached / "adapter_model.safetensors"
        ).read_bytes()
    finally:
        loras.close()
    assert not prepared.exists()


@pytest.mark.parametrize(
    "override",
    [
        {"r": 16},
        {"target_modules": ["v_proj"]},
        {"rank_pattern": {"q_proj": 2}},
        {"alpha_pattern": {"q_proj": 2}},
        {"use_rslora": True},
        {"init_lora_weights": "pissa"},
    ],
)
def test_fetch_refuses_unsupported_transform_or_engine_capacity(tmp_path, monkeypatch, override):
    config = {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"], **override}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: tmp_path)
    with pytest.raises(ValueError, match="LoRA"):
        manager().fetch("a")


@pytest.mark.parametrize(
    ("target_modules", "weight"),
    [
        (["q_proj"], "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight"),
        (["q_proj"], "base_model.model.lm_head.lora_A.weight"),
        (["qkv"], "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight"),
    ],
    ids=["undeclared-layer-module", "undeclared-lm-head", "outside-decoder-layers"],
)
def test_fetch_rejects_weights_the_engine_would_not_apply(tmp_path, monkeypatch, target_modules, weight):
    config = {"peft_type": "LORA", "r": 4, "target_modules": target_modules}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    save_file({weight: np.ones((4, 2), dtype=np.float32)}, str(tmp_path / "adapter_model.safetensors"))
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: tmp_path)
    loras = manager()
    loras.target_modules = None
    with pytest.raises(ValueError, match="would not apply"):
        loras.fetch("a")


def test_fetch_accepts_declared_decoder_layer_and_lm_head_weights(tmp_path, monkeypatch):
    config = {"peft_type": "LORA", "r": 4, "target_modules": ["q_proj", "lm_head"]}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    save_file(
        {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": np.ones((2, 4), dtype=np.float32),
            "base_model.model.lm_head.lora_A.weight": np.ones((4, 2), dtype=np.float32),
        },
        str(tmp_path / "adapter_model.safetensors"),
    )
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: tmp_path)
    loras = manager()
    loras.target_modules = None
    try:
        assert Path(loras.fetch("a")).is_dir()
    finally:
        loras.close()


def test_selecting_a_lora_only_checks_it_can_be_selected_now():
    adapter = SGLangEmbeddingAdapter(
        "base",
        lora_paths={"a": "org/a", "b": "org/b"},
        preload_loras=["a"],
        max_lora_rank=8,
        lora_target_modules=["q_proj"],
    )
    assert adapter.max_loras_per_batch() == 8
    adapter._lora.started()
    adapter.set_active_lora("a")
    adapter.set_active_lora(None)
    with pytest.raises(LoraUnavailableError):
        adapter.set_active_lora("b")
    with pytest.raises(ValueError, match="not declared"):
        adapter.set_active_lora("c")
    assert not hasattr(adapter, "_active_lora")


def test_fetch_finishing_after_model_close_does_not_retain_source(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((4, 2), dtype=np.float32)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    entered, release = threading.Event(), threading.Event()

    def download(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return tmp_path

    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", download)
    loras = manager()
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(loras.fetch, "a")
        assert entered.wait(1)
        loras.close()
        release.set()
        with pytest.raises(RuntimeError, match="unloaded during fetch"):
            pending.result(timeout=1)
    assert not loras._snapshots


def test_discard_source_keeps_attached_or_uncertain_views_until_model_close(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.ones((4, 2), dtype=np.float32)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: tmp_path)
    loras = manager()
    unused = Path(loras.fetch("a"))
    loras.discard_source("a")
    assert not unused.exists()
    attached = Path(loras.fetch("a"))
    mutate = Mock()
    monkeypatch.setattr(loras, "_mutate", mutate)
    loras.load("a", source=str(attached))
    loras.discard_source("a")
    assert attached.exists()
    mutate.side_effect = TimeoutError()
    with pytest.raises(LoraStateUncertainError, match="removal"):
        loras.unload("a")
    loras.discard_source("a")
    assert attached.exists()
    loras.close()
    assert not attached.exists()


@pytest.mark.parametrize("alias", ["a=b", "a b", "--option", "a\nb"])
def test_served_name_cannot_be_interpreted_as_cli_syntax(alias):
    with pytest.raises(ValueError, match="served names"):
        SGLangLoraManager(
            {alias: "org/a"},
            preload=None,
            revisions=None,
            max_rank=None,
            target_modules=None,
            max_per_batch=1,
            server_url=lambda: None,
        )


def test_deferred_configuration_requires_an_evictable_slot():
    with pytest.raises(ValueError, match="at least one slot"):
        manager(preload=["a"], max_loaded=1, max_per_batch=1)


@pytest.mark.parametrize("flag", ["--tokenizer-worker-num", "--dp-size", "--data-parallel-size"])
@pytest.mark.parametrize("joined", [True, False])
def test_deferred_generation_requires_single_workers_but_allows_explicit_one(flag, joined):
    config = {
        "mem_fraction_static": 0.5,
        "lora_paths": {"a": "org/a"},
        "preload_loras": [],
        "max_lora_rank": 8,
        "lora_target_modules": ["q_proj"],
    }
    for count in ("1", "2"):
        args = [f"{flag}={count}"] if joined else [flag, count]
        if count == "1":
            SGLangGenerationAdapter("base", **config, extra_launch_args=args)
        else:
            with pytest.raises(ValueError, match="one tokenizer worker"):
                SGLangGenerationAdapter("base", **config, extra_launch_args=args)


def test_fetch_rejects_shared_base_tensor(tmp_path, monkeypatch):
    (tmp_path / "adapter_config.json").write_text('{"peft_type":"LORA","r":4,"target_modules":["q_proj"]}')
    save_file(
        {"base_model.model.q_proj.weight": np.ones((4, 2), dtype=np.float32)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", lambda *args, **kwargs: tmp_path)
    with pytest.raises(ValueError, match="outside the adapter"):
        manager().fetch("a")


@pytest.mark.parametrize("revision", ["b" * 40, "A" * 40], ids=["other", "uppercase"])
def test_load_refuses_a_revision_other_than_the_pin_with_a_prefetched_source(tmp_path, monkeypatch, revision):
    loras = manager()
    snapshot = prepared(loras, tmp_path, monkeypatch)
    mutate = Mock()
    monkeypatch.setattr(loras, "_mutate", mutate)

    with pytest.raises(ValueError, match="revision"):
        loras.fetch("a", revision)
    with pytest.raises(ValueError, match="revision"):
        loras.load("a", revision, source=snapshot)
    mutate.assert_not_called()
    loras.load("a", "a" * 40, source=snapshot)
    mutate.assert_called_once()


def test_load_refuses_a_source_that_is_not_the_fetched_snapshot(tmp_path, monkeypatch):
    loras = manager()
    mutate = Mock()
    monkeypatch.setattr(loras, "_mutate", mutate)

    with pytest.raises(ValueError, match="snapshot"):
        loras.load("a", "a" * 40, source="/cache/a")
    other = prepared(loras, tmp_path, monkeypatch, "b")
    with pytest.raises(ValueError, match="snapshot"):
        loras.load("a", "a" * 40, source=other)
    mutate.assert_not_called()
    assert loras.available == []
    loras.load("a", "a" * 40, source=prepared(loras, tmp_path, monkeypatch))
    mutate.assert_called_once()


def test_an_unpinned_source_refuses_any_revision(tmp_path, monkeypatch):
    loras = manager()
    resolve = Mock()
    monkeypatch.setattr("sie_server.adapters.sglang._lora.resolve_lora_source", resolve)
    mutate = Mock()
    monkeypatch.setattr(loras, "_mutate", mutate)

    with pytest.raises(ValueError, match="revision"):
        loras.fetch("b", "c" * 40)
    resolve.assert_not_called()
    snapshot = prepared(loras, tmp_path, monkeypatch, "b")
    with pytest.raises(ValueError, match="revision"):
        loras.load("b", "c" * 40, source=snapshot)
    mutate.assert_not_called()


@pytest.mark.parametrize("pin", ["main", "a" * 39, "g" * 40, "A" * 40, 7])
def test_construction_refuses_a_pin_that_is_not_an_immutable_commit(pin):
    with pytest.raises(ValueError, match="40-hex"):
        manager(revisions={"org/a": pin})


def test_failed_attach_rolls_back_or_keeps_uncertain_reservation(tmp_path, monkeypatch):
    loras = manager()
    mutate = Mock(side_effect=[RuntimeError("private source failure"), None])
    monkeypatch.setattr(loras, "_mutate", mutate)
    with pytest.raises(RuntimeError, match="private source"):
        loras.load("a", source=prepared(loras, tmp_path, monkeypatch))
    assert mutate.call_args_list[1].args == ("unload_lora_adapter", {"lora_name": "a"})
    assert loras.available == []
    mutate.side_effect = [TimeoutError(), TimeoutError()]
    snapshot = prepared(loras, tmp_path, monkeypatch)
    with pytest.raises(LoraStateUncertainError, match="rollback"):
        loras.load("a", source=snapshot)
    mutate.reset_mock(side_effect=True)
    with pytest.raises(LoraStateUncertainError, match="reload"):
        loras.load("a", source=snapshot)
    mutate.assert_not_called()


def test_eviction_rejects_new_leases_and_drains_before_http(tmp_path, monkeypatch):
    loras = manager()
    mutate = Mock()
    monkeypatch.setattr(loras, "_mutate", mutate)
    loras.load("a", source=prepared(loras, tmp_path, monkeypatch))
    mutate.reset_mock()
    with ThreadPoolExecutor() as pool:
        with loras.lease("a"):
            future = pool.submit(loras.unload, "a")
            with loras._condition:
                assert loras._condition.wait_for(lambda: "org/a" in loras._draining, timeout=0.2)
            with pytest.raises(LoraUnavailableError):
                with loras.lease("a"):
                    pytest.fail("new lease admitted while evicting")
            mutate.assert_not_called()
        future.result(timeout=0.2)
    mutate.assert_called_once_with("unload_lora_adapter", {"lora_name": "a"})
    assert loras.available == []


def test_failed_unload_keeps_adapter_unavailable(tmp_path, monkeypatch):
    loras = manager()
    monkeypatch.setattr(loras, "_mutate", Mock())
    loras.load("a", source=prepared(loras, tmp_path, monkeypatch))
    monkeypatch.setattr(loras, "_mutate", Mock(side_effect=TimeoutError()))
    with pytest.raises(LoraStateUncertainError, match="removal"):
        loras.unload("a")
    assert "org/a" in loras._loaded
    with pytest.raises(LoraUnavailableError):
        with loras.lease("a"):
            pytest.fail("uncertain adapter admitted")


def test_teardown_joins_mutation_before_releasing_port_and_rejects_late_posts(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    response = Mock()
    response.json.return_value = {"success": True}

    def post(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return response

    http = Mock(side_effect=post)
    monkeypatch.setattr("sie_server.adapters.sglang._lora.requests.post", http)
    loras = manager()
    with ThreadPoolExecutor() as pool:
        mutation = pool.submit(loras._mutate, "unload_lora_adapter", {"lora_name": "a"})
        assert entered.wait(1)
        closing = pool.submit(loras.stop_mutations)
        with loras._condition:
            assert loras._condition.wait_for(lambda: loras._closed, timeout=1)
        assert not closing.done()
        # This models a mutation that passed the registry identity gate but
        # did not reach the child before unload began.
        late = pool.submit(loras._mutate, "unload_lora_adapter", {"lora_name": "b"})
        release.set()
        mutation.result(timeout=1)
        closing.result(timeout=1)
        with pytest.raises(RuntimeError, match="unloading"):
            late.result(timeout=1)
    assert http.call_count == 1


def test_teardown_refuses_new_leases_while_existing_lease_can_finish():
    loras = manager(preload=None)
    loras.started()
    with loras.lease("a"):
        loras.stop_mutations()
        with pytest.raises(LoraUnavailableError):
            with loras.lease("a"):
                pytest.fail("adapter admitted during model teardown")
        assert loras._leases["org/a"] == 1
    assert loras._leases["org/a"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["close", "cancel", "error", "complete"])
async def test_generation_lease_released_for_all_iterator_endings(ending, tmp_path, monkeypatch):
    loras = manager()
    monkeypatch.setattr(loras, "_mutate", Mock())
    loras.load("a", source=prepared(loras, tmp_path, monkeypatch))
    gate = asyncio.Event()
    closed = threading.Event()

    class Adapter(SGLangLoraMixin):
        _lora = loras

        @leased_generation
        async def generate(self, *, lora_path=None):
            assert lora_path == "a"
            try:
                yield "first"
                if ending == "error":
                    raise RuntimeError("inference failed")
                await gate.wait()
            finally:
                closed.set()

    stream = Adapter().generate(lora_path="org/a")
    assert await anext(stream) == "first"
    assert loras._leases["org/a"] == 1
    if ending == "close":
        await stream.aclose()
    elif ending == "cancel":
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif ending == "error":
        with pytest.raises(RuntimeError, match="inference failed"):
            await anext(stream)
    else:
        gate.set()
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    assert loras._leases["org/a"] == 0
    assert closed.is_set()


@pytest.mark.asyncio
async def test_generation_missing_lora_and_unsafe_sampling_are_typed():
    class Adapter(SGLangLoraMixin):
        _lora = manager()

        @leased_generation
        async def generate(self, **kwargs):
            yield kwargs

    with pytest.raises(GenerationLoraLoadingError):
        await anext(Adapter().generate(lora_path="a"))
    with pytest.raises(GenerationInvalidRequestError):
        await anext(Adapter().generate(lora_path="a", n=2))
