from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from tools.ci import cpu_stack_smoke, live_sdk, rust_tests

ROOT = Path(__file__).resolve().parents[3]
NATS_PORTS = {"nats": ["nats://127.0.0.1:4222"], "monitoring": ["http://127.0.0.1:8222"]}


def test_rust_fails_without_nats(monkeypatch):
    monkeypatch.setattr(rust_tests.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="nats-server is required"):
        rust_tests.main()


def test_rust_fails_when_broker_exits():
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="NATS exited"):
        rust_tests.wait_for_jetstream("http://127.0.0.1:1/jsz", process)


def test_rust_reads_the_ports_that_nats_reports(tmp_path):
    process = Mock()
    process.poll.return_value = None
    (tmp_path / "nats-server_1.ports").write_text(json.dumps(NATS_PORTS))
    assert rust_tests.wait_for_ports(tmp_path, process) == NATS_PORTS


def test_rust_fails_when_broker_exits_before_it_reports_its_ports(tmp_path):
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="NATS exited"):
        rust_tests.wait_for_ports(tmp_path, process)


def test_rust_runs_real_nats_opt_in_and_cloud_feature_without_benchmarks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SIE_RUN_TELEMETRY_BENCHMARK", "1")
    monkeypatch.setattr(rust_tests.shutil, "which", lambda _: "/test/bin")
    monkeypatch.setattr(rust_tests, "wait_for_jetstream", Mock())
    monkeypatch.setattr(rust_tests, "wait_for_ports", Mock(return_value=NATS_PORTS))
    process = Mock()
    monkeypatch.setattr(rust_tests.subprocess, "Popen", Mock(return_value=process))
    run = Mock()
    monkeypatch.setattr(rust_tests.subprocess, "run", run)
    rust_tests.main()
    commands = [call.args[0] for call in run.call_args_list]
    assert commands == [
        ["cargo", "test", "--locked", "--workspace"],
        ["cargo", "test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage"],
        ["cargo", "test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml"],
    ]
    for call in run.call_args_list:
        assert call.kwargs["env"]["NATS_URL"] == "nats://127.0.0.1:4222"
        assert call.kwargs["env"]["SIE_RUN_NATS_PUBLISHER_TEST"] == "1"
        assert not any("BENCHMARK" in key for key in call.kwargs["env"])
    process.terminate.assert_called_once()


def test_rust_runs_only_the_named_suites(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rust_tests.shutil, "which", lambda _: "/test/bin")
    monkeypatch.setattr(rust_tests, "wait_for_jetstream", Mock())
    monkeypatch.setattr(rust_tests, "wait_for_ports", Mock(return_value=NATS_PORTS))
    monkeypatch.setattr(rust_tests.subprocess, "Popen", Mock(return_value=Mock()))
    run = Mock()
    monkeypatch.setattr(rust_tests.subprocess, "run", run)
    rust_tests.main(("sidecar-cloud-storage", "candle"))
    assert [call.args[0] for call in run.call_args_list] == [
        ["cargo", "test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage"],
        ["cargo", "test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml"],
    ]
    with pytest.raises(ValueError, match="Unknown Rust test suites: gateway"):
        rust_tests.main(("workspace", "gateway"))


def test_ci_rust_test_legs_run_every_suite_once():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["rust-tests"]
    assert job["strategy"]["fail-fast"] is False
    legs = job["strategy"]["matrix"]["include"]
    assert sorted(suite for leg in legs for suite in leg["suites"].split()) == sorted(rust_tests.SUITES)
    commands = [step["run"] for step in job["steps"] if "rust_tests.py" in step.get("run", "")]
    assert commands == [
        "mise exec -- uv run --frozen --project . --no-sync python tools/ci/rust_tests.py ${{ matrix.suites }}"
    ]


def test_live_sdk_fails_when_server_exits():
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="SIE server exited"):
        live_sdk.wait_for_api("http://127.0.0.1:1", process)


def test_live_sdk_reads_the_url_that_the_server_logs(tmp_path):
    process = Mock()
    process.poll.return_value = None
    log = tmp_path / "server.log"
    log.write_text(
        "Starting SIE server on 127.0.0.1:0\nUvicorn running on http://127.0.0.1:8123 (Press CTRL+C to quit)\n"
    )
    assert live_sdk.wait_for_url(log, process) == "http://127.0.0.1:8123"


def test_live_sdk_fails_when_server_exits_before_it_listens(tmp_path):
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="SIE server exited"):
        live_sdk.wait_for_url(tmp_path / "server.log", process)


@pytest.mark.parametrize("endpoint", ["tcp://remote.example:2375", "ssh://remote.example"])
def test_cpu_smoke_rejects_remote_docker(monkeypatch, endpoint):
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        cpu_stack_smoke, "docker", lambda *args: json.dumps([{"Endpoints": {"docker": {"Host": endpoint}}}])
    )
    with pytest.raises(RuntimeError, match="local Unix"):
        cpu_stack_smoke.require_local_docker()


def test_docker_host_override_cannot_hide_remote_endpoint(monkeypatch):
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "tcp://remote.example:2375")
    monkeypatch.setattr(
        cpu_stack_smoke,
        "docker",
        lambda *args: json.dumps([{"Endpoints": {"docker": {"Host": "unix:///var/run/docker.sock"}}}]),
    )
    with pytest.raises(RuntimeError, match="local Unix"):
        cpu_stack_smoke.require_local_docker()


def test_cpu_builds_all_six_images_without_publish(monkeypatch, tmp_path):
    run = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(cpu_stack_smoke.subprocess, "run", run)
    cpu_stack_smoke.build_images("local/test", "a" * 40, tmp_path)
    commands = [call.args[0] for call in run.call_args_list]
    assert len(commands) == 6
    assert all(command[:3] == [sys.executable, "-m", "tools.mise_tasks.docker_task"] for command in commands)
    assert all("--push" not in command for command in commands)
    assert sum(command[3] == "build-server" for command in commands) == 1
    services = [command[command.index("--service") + 1] for command in commands if command[3] == "build-service"]
    assert sorted(services) == sorted(cpu_stack_smoke.SERVICES)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        f"build-{name}.log" for name in ("sie-server", *cpu_stack_smoke.SERVICES)
    )


def test_cpu_build_failures_name_each_image_after_every_build_ran(monkeypatch, tmp_path):
    def run(command, **_kwargs):
        if "sie-config" in command:
            raise subprocess.TimeoutExpired(command, 3600)
        return Mock(returncode=int("sie-gateway" in command))

    calls = Mock(side_effect=run)
    monkeypatch.setattr(cpu_stack_smoke.subprocess, "run", calls)
    with pytest.raises(RuntimeError, match="Docker build failed for sie-config, sie-gateway$"):
        cpu_stack_smoke.build_images("local/test", "a" * 40, tmp_path)
    assert calls.call_count == 6


def test_cpu_stack_task_wraps_one_harness_and_docker_flag_delegates():
    wrapper = (ROOT / "tools/mise_tasks/cpu-stack.bash").read_text()
    test_task = (ROOT / "tools/mise_tasks/test.bash").read_text()
    assert "mise run sync" in wrapper
    assert "python -m tools.ci.cpu_stack_smoke" in wrapper
    assert "exec mise run cpu-stack" in test_task
    assert 'ARGS+=("-m" "docker"' not in test_task
    assert "test_docker_integration.py" not in test_task


def test_read_scoped_catalog_requires_reads_and_a_refused_write(monkeypatch):
    statuses = {
        ("/v1/configs/models", None): 401,
        ("/v1/configs/epoch", "read"): 200,
        ("/v1/configs/export", "read"): 200,
        ("/v1/configs/models", "read"): 403,
    }
    monkeypatch.setattr(
        cpu_stack_smoke, "http_status", lambda _url, path, token=None, body=None: statuses[(path, token)]
    )
    monkeypatch.setattr(cpu_stack_smoke, "config_models", lambda _url, _token: {"model"})
    assert cpu_stack_smoke.require_read_scoped_catalog("http://config", "read") == {"model"}

    statuses[("/v1/configs/models", "read")] = 201
    with pytest.raises(RuntimeError, match="read-token write"):
        cpu_stack_smoke.require_read_scoped_catalog("http://config", "read")


@pytest.mark.parametrize(
    ("override", "log", "error"),
    [
        ({}, "", None),
        ({None: 200}, "", "'no token': 200"),
        ({"wrong": 200}, "", "'wrong token': 200"),
        ({"generated": 401}, "", "'generated token': 401"),
        ({}, "token: generated", "container log"),
    ],
)
def test_the_server_image_must_require_its_token_by_default(monkeypatch, override, log, error):
    statuses = {None: 401, "wrong": 401, "generated": 200, **override}
    monkeypatch.setattr(cpu_stack_smoke, "http_status", lambda _url, _path, token=None: statuses[token])
    monkeypatch.setattr(cpu_stack_smoke, "docker", lambda *args: "generated" if args[0] == "exec" else log)
    if error is None:
        cpu_stack_smoke.require_token_by_default("http://server", "server")
        return
    with pytest.raises(RuntimeError, match=error):
        cpu_stack_smoke.require_token_by_default("http://server", "server")


@pytest.mark.parametrize(
    ("logs", "latest"),
    [
        ("", None),
        ("worker-config: startup export reconcile complete", "export reconcile complete"),
        (
            "worker-config: startup export reconcile failed; will retry\nworker-config: export reconcile complete",
            "export reconcile complete",
        ),
        ("worker-config: startup export reconcile partial; will retry", "export reconcile partial"),
        (
            "worker-config: startup export reconcile complete\nworker-config: epoch poll failed",
            "epoch poll failed",
        ),
    ],
)
def test_latest_reconcile_result_reads_the_last_outcome(logs, latest):
    assert cpu_stack_smoke.latest_reconcile_result(logs) == latest


def test_sidecar_export_reconcile_waits_for_a_complete_result(monkeypatch):
    logs = iter(
        [
            "worker-config: startup export reconcile failed; will retry",
            "worker-config: startup export reconcile failed; will retry\nworker-config: export reconcile complete",
        ]
    )
    monkeypatch.setattr(cpu_stack_smoke, "docker", lambda *args, check=True: next(logs))
    monkeypatch.setattr(cpu_stack_smoke.time, "sleep", lambda _seconds: None)
    cpu_stack_smoke.require_sidecar_export_reconcile("sidecar", timeout=5)


def test_sidecar_export_reconcile_rejects_a_result_that_never_completes(monkeypatch):
    log = "worker-config: startup export reconcile partial; will retry"
    monkeypatch.setattr(cpu_stack_smoke, "docker", lambda *args, check=True: log)
    monkeypatch.setattr(cpu_stack_smoke.time, "sleep", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="latest: export reconcile partial"):
        cpu_stack_smoke.require_sidecar_export_reconcile("sidecar", timeout=0.05)
