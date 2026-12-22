"""Build and exercise the public CPU containers without registry credentials."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nats
from sie_sdk import SIEClient

from tools.ci.live_sdk import smoke_python, wait_for_api
from tools.ci.model_rollout import Rollout, print_report, verify

SERVICES = ("sie-config", "sie-gateway", "sie-server-sidecar", "sie-mcp", "sie-server-rust-cpu")
NATS_SERVER_CONFIG = Path(__file__).resolve().parent / "fixtures" / "sie-cluster-nats.conf"


def docker(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["docker", *args], check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120
    )
    if check and result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout.strip()


def require_local_docker() -> None:
    context = json.loads(docker("context", "inspect"))[0]
    endpoint = context["Endpoints"]["docker"]["Host"]
    if not os.environ.get("DOCKER_CONTEXT"):
        endpoint = os.environ.get("DOCKER_HOST") or endpoint
    if not endpoint.startswith("unix://"):
        raise RuntimeError(f"CPU smoke requires a local Unix Docker endpoint, got {endpoint}")
    system = json.loads(docker("info", "--format", "{{json .}}"))
    if system["OSType"] != "linux":
        raise RuntimeError("CPU smoke requires a Linux Docker daemon")
    print(f"Local Docker: {endpoint}; Linux {system['Architecture']}")


def wait_health(url: str, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Container health did not become ready: {url}")


def config_models(config_url: str, token: str) -> set[str]:
    request = urllib.request.Request(f"{config_url}/v1/configs/models")
    request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=10) as response:
        return {model["model_id"] for model in json.load(response)["models"]}


def http_status(base_url: str, path: str, token: str | None = None, body: bytes | None = None) -> int:
    request = urllib.request.Request(f"{base_url}{path}", data=body, method="GET" if body is None else "POST")
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def require_read_scoped_catalog(config_url: str, read_token: str) -> set[str]:
    write = b"sie_id: ci/read-token-probe\nprofiles:\n  default:\n    adapter_path: a:B\n    max_batch_tokens: 1\n"
    checks = {
        "unauthenticated catalog read": (http_status(config_url, "/v1/configs/models"), 401),
        "read-token epoch": (http_status(config_url, "/v1/configs/epoch", read_token), 200),
        "read-token export": (http_status(config_url, "/v1/configs/export", read_token), 200),
        "read-token write": (http_status(config_url, "/v1/configs/models", read_token, write), 403),
    }
    wrong = {name: status for name, (status, expected) in checks.items() if status != expected}
    if wrong:
        raise RuntimeError(f"sie-config read-token scope is wrong: {wrong}")
    catalog = config_models(config_url, read_token)
    if not catalog:
        raise RuntimeError("sie-config returned an empty model catalog")
    print("sie-config serves the epoch, export and catalog to the read token and refuses its write.")
    return catalog


GENERATED_TOKEN_PATH = "/app/.cache/sie/auth-token"  # noqa: S105 - a file path


def require_token_by_default(server_url: str, container: str) -> None:
    """The image as published, with no auth setting, answers only requests that carry its generated token."""
    token = docker("exec", container, "cat", GENERATED_TOKEN_PATH)
    if token in docker("logs", container):
        raise RuntimeError("sie-server wrote its generated token to the container log")
    checks = {
        "no token": (http_status(server_url, "/v1/models"), 401),
        "wrong token": (http_status(server_url, "/v1/models", "wrong"), 401),
        "generated token": (http_status(server_url, "/v1/models", token), 200),
    }
    wrong = {name: status for name, (status, expected) in checks.items() if status != expected}
    if wrong:
        raise RuntimeError(f"sie-server without SIE_AUTH_MODE does not require its token: {wrong}")
    print("sie-server started without SIE_AUTH_MODE answers 401 unless a request carries its generated token.")


RECONCILE_RESULTS = (
    "export reconcile complete",
    "export reconcile partial",
    "export reconcile failed",
    "epoch poll failed",
)


def latest_reconcile_result(logs: str) -> str | None:
    positions = {result: logs.rfind(result) for result in RECONCILE_RESULTS}
    latest = max(positions, key=positions.__getitem__)
    return latest if positions[latest] >= 0 else None


def require_sidecar_export_reconcile(container: str, timeout: float = 150) -> None:
    deadline = time.monotonic() + timeout
    latest = None
    while time.monotonic() < deadline:
        latest = latest_reconcile_result(docker("logs", container, check=False))
        if latest == "export reconcile complete":
            print("Worker sidecar completed an export reconcile with the read token.")
            return
        time.sleep(2)
    raise RuntimeError(f"Worker sidecar did not complete an export reconcile with the read token; latest: {latest}")


# Three rollouts of a weightless model. In the first two the versions are models
# that differ in dense width only, so a response shows which version served it:
# first both load on the same worker, then the new version is assigned to the
# `surge` pool, so it loads on another worker and the switch moves traffic
# across workers. In the third the versions are LoRAs of one loaded model.
SURGE_POOL = "surge"
ROLLOUT_MODELS: dict[str, tuple[int, str | None, dict[str, str]]] = {
    "ci/same-worker-v1": (384, None, {}),
    "ci/same-worker-v2": (256, None, {}),
    "ci/new-worker-v1": (384, None, {}),
    "ci/new-worker-v2": (256, SURGE_POOL, {}),
    "ci/lora-base": (384, None, {"v1": "ci/lora-v1", "v2": "ci/lora-v2"}),
}
ROLLOUTS = {
    "ci/same-worker": ("ci/same-worker-v1", "ci/same-worker-v2"),
    "ci/new-worker": ("ci/new-worker-v1", "ci/new-worker-v2"),
    "ci/lora": ("ci/lora-base?lora=v1", "ci/lora-base?lora=v2"),
}


def rollout_model_yaml(sie_id: str, dim: int, pool: str | None, loras: dict[str, str]) -> bytes:
    config: dict = {
        "sie_id": sie_id,
        "package_backed": True,
        # A worker pool holds one task class, and the fake catalog model on the
        # default pool generates, so the rollout models declare generate too.
        "tasks": {"encode": {"dense": {"dim": dim}}, "generate": {"context_length": 8192, "max_output_tokens": 64}},
        "profiles": {
            "default": {
                "adapter_path": "sie_server.adapters.fake.adapter:FakeAdapter",
                "max_batch_tokens": 16384,
                "kv_budget_tokens": 8192,
                "adapter_options": {
                    "loadtime": {
                        "memory_footprint_bytes": 67108864,
                        "fault_key": sie_id,
                        "faults": {"slow_load_s": 3.0},
                        **({"lora_paths": loras} if loras else {}),
                    },
                    "runtime": {},
                },
            }
        },
    }
    if pool:
        config["pool"] = pool
    return json.dumps(config).encode()


def require_model_rollouts(config_url: str, admin_token: str, gateway_url: str) -> None:
    for sie_id, (dim, pool, loras) in ROLLOUT_MODELS.items():
        body = rollout_model_yaml(sie_id, dim, pool, loras)
        status = http_status(config_url, "/v1/configs/models", admin_token, body)
        if status not in (200, 201):
            raise RuntimeError(f"sie-config refused {sie_id}: {status}")
    wanted = set(ROLLOUT_MODELS)
    deadline = time.monotonic() + 120
    with SIEClient(gateway_url, timeout_s=10) as client:
        while not wanted <= {model["name"] for model in client.list_models()}:
            if time.monotonic() > deadline:
                raise RuntimeError("Gateway did not list every rollout version")
            time.sleep(1)
    for alias, (v1, v2) in ROLLOUTS.items():
        rollout = Rollout(gateway_url, config_url, admin_token, alias, v1, v2, concurrency=4, phase_s=10.0)
        report = rollout.run()
        name = alias.replace("/", "-")
        (Path(".cache/ci-logs") / f"model-rollout-{name}.json").write_text(json.dumps(report, indent=2))
        print_report(report)
        verify(report)
    print(
        "Model version publish and rollback through a runtime alias served every request, "
        "on one worker, across two and between two LoRAs of one model."
    )


def require_gateway_catalog(gateway_url: str, catalog: set[str]) -> None:
    with SIEClient(gateway_url, timeout_s=30) as client:
        listed = {model["name"] for model in client.list_models()}
    missing = sorted(catalog - listed)
    if missing:
        raise RuntimeError(f"Gateway is missing {len(missing)} sie-config catalog models, for example {missing[:5]}")
    print(f"Gateway loaded the {len(catalog)}-model sie-config catalog through the read token.")


async def assert_nats_refuses_anonymous(url: str) -> None:
    try:
        client = await nats.connect(url, allow_reconnect=False, max_reconnect_attempts=0, connect_timeout=5)
    except Exception as error:
        if "authorization" not in str(error).lower():
            raise
        return
    await client.close()
    raise RuntimeError("NATS accepted an anonymous connection")


def build_images(registry: str, revision: str, logs: Path) -> None:
    common = ["--registry", registry, "--version", "0.0.0", "--source-revision", revision]
    builds = {"sie-server": ["build-server", "--platform", "cpu", "--bundle", "default", *common]}
    builds.update({service: ["build-service", "--service", service, *common] for service in SERVICES})

    def build(name: str) -> str:
        with (logs / f"build-{name}.log").open("w") as log:
            try:
                status = subprocess.run(
                    [sys.executable, "-m", "tools.mise_tasks.docker_task", *builds[name]],
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                ).returncode
            except subprocess.TimeoutExpired:
                return "timed out"
        return f"exit {status}"

    # Concurrent builds write to one log each, printed whole when the build
    # ends, so their output does not interleave.
    failed = []
    with ThreadPoolExecutor(max_workers=len(builds)) as pool:
        for name, outcome in zip(builds, pool.map(build, builds), strict=True):
            print(f"--- docker build {name}: {outcome} ---")
            print((logs / f"build-{name}.log").read_text(), flush=True)
            if outcome != "exit 0":
                failed.append(name)
    if failed:
        raise RuntimeError(f"Docker build failed for {', '.join(failed)}")


def main() -> None:
    require_local_docker()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    registry = f"local/sie-ci-{uuid.uuid4().hex[:8]}"
    logs = Path(".cache/ci-logs")
    logs.mkdir(parents=True, exist_ok=True)
    build_images(registry, revision, logs)
    network = f"sie-ci-{uuid.uuid4().hex[:8]}"
    containers: list[str] = []
    docker("network", "create", network)
    with tempfile.TemporaryDirectory(prefix="sie-cpu-ipc-", dir="/tmp") as ipc:

        def start(
            name: str,
            image: str,
            *,
            env: dict[str, str] | None = None,
            command: tuple[str, ...] = (),
            port: int | None = None,
            shared_ipc: bool = False,
            volumes: tuple[str, ...] = (),
        ) -> str:
            container = f"{network}-{name}"
            args = ["run", "--detach", "--name", container, "--network", network, "--network-alias", name]
            if port is not None:
                args += ["-p", f"127.0.0.1::{port}"]
            for volume in volumes:
                args += ["-v", volume]
            if shared_ipc:
                args += ["--user", "0:0", "-v", f"{ipc}:/var/run/sie"]
            for key, value in (env or {}).items():
                args += ["-e", f"{key}={value}"]
            containers.append(container)
            docker(*args, image, *command)
            if port is None:
                return container
            host_port = docker("port", container, f"{port}/tcp").rsplit(":", 1)[1]
            return f"http://127.0.0.1:{host_port}"

        def image(service: str) -> str:
            return f"{registry}/{service}:v0.0.0"

        nats_passwords = {component: f"p{secrets.token_hex(24)}" for component in ("config", "gateway", "worker")}

        def nats_client_env(component: str) -> dict[str, str]:
            return {
                "SIE_NATS_URL": "nats://nats:4222",
                "SIE_NATS_USER": f"sie-{component}",
                "SIE_NATS_PASSWORD": nats_passwords[component],
            }

        try:
            nats_url = start(
                "nats",
                "nats:2.11.8-alpine",
                env={
                    "SERVER_NAME": "nats",
                    **{f"SIE_NATS_AUTH_{name.upper()}_PASSWORD": value for name, value in nats_passwords.items()},
                },
                command=("-c", "/etc/nats/sie-cluster.conf", "-P", "/tmp/nats.pid"),
                port=4222,
                volumes=(f"{NATS_SERVER_CONFIG}:/etc/nats/sie-cluster.conf:ro",),
            ).replace("http://", "nats://")
            read_token = secrets.token_urlsafe(32)
            admin_token = secrets.token_urlsafe(32)
            config_env = {
                **nats_client_env("config"),
                "SIE_DEPLOYMENT_ENV": "production",
                "SIE_ADMIN_TOKEN": admin_token,
                "SIE_CONFIG_READ_TOKEN": read_token,
            }
            config_url = start("config", image("sie-config"), env=config_env, port=8080)
            wait_health(f"{config_url}/readyz")
            catalog = require_read_scoped_catalog(config_url, read_token)
            # No command and no auth setting: the image's own defaults decide.
            secured_url = start(
                "server-secured",
                f"{registry}/sie-server:v0.0.0-cpu-default",
                env={"SIE_TELEMETRY_DISABLED": "1", "HF_HUB_OFFLINE": "1"},
                port=8080,
            )
            wait_health(f"{secured_url}/healthz")
            require_token_by_default(secured_url, f"{network}-server-secured")
            docker("stop", f"{network}-server-secured")
            worker_env = {
                "SIE_AUTH_MODE": "none",
                "SIE_POOL": "default",
                "SIE_BUNDLE": "fake",
                "SIE_MACHINE_PROFILE": "cpu",
                "SIE_IPC_SOCKET_PATH": "/var/run/sie/ipc.sock",
                "SIE_TELEMETRY_DISABLED": "1",
                "HF_HUB_OFFLINE": "1",
                "SIE_FAKE_MEMORY_BUDGET": "4GiB",
            }
            worker_url = start(
                "worker",
                f"{registry}/sie-server:v0.0.0-cpu-default",
                env=worker_env,
                command=("serve", "--host", "0.0.0.0", "--port", "8080", "--device", "cpu", "-b", "fake"),
                port=8080,
                shared_ipc=True,
            )
            wait_for_api(worker_url)
            surge_env = {**worker_env, "SIE_POOL": SURGE_POOL, "SIE_IPC_SOCKET_PATH": "/var/run/sie/surge.sock"}
            surge_url = start(
                "worker-surge",
                f"{registry}/sie-server:v0.0.0-cpu-default",
                env=surge_env,
                command=("serve", "--host", "0.0.0.0", "--port", "8080", "--device", "cpu", "-b", "fake"),
                port=8080,
                shared_ipc=True,
            )
            # A surge worker serves no catalog model until a config assigns
            # one to its pool, so its model list stays empty: wait for health.
            wait_health(f"{surge_url}/healthz")
            gateway_env = {
                **nats_client_env("gateway"),
                "SIE_AUTH_MODE": "none",
                "SIE_CONFIG_SERVICE_URL": "http://config:8080",
                "SIE_CONFIG_SERVICE_TOKEN": read_token,
                "SIE_GATEWAY_HEALTH_MODE": "nats",
                "SIE_GATEWAY_ENABLE_POOLS": "1",
                "SIE_GATEWAY_REQUEST_TIMEOUT": "60",
                "SIE_GATEWAY_CONFIGURED_GPUS": "cpu",
                "SIE_GATEWAY_CONFIGURED_PHYSICAL_LANES": json.dumps(
                    [{"pool": pool, "machineProfile": "cpu", "bundle": "fake"} for pool in ("default", SURGE_POOL)]
                ),
                "SIE_GATEWAY_STATIC_QUEUE_POOLS": json.dumps({SURGE_POOL: {"bundle": "fake", "gpus": {"cpu": 1}}}),
            }
            gateway_url = start(
                "gateway",
                image("sie-gateway"),
                env=gateway_env,
                command=("--port", "8080", "--host", "0.0.0.0"),
                port=8080,
            )
            sidecar_url = start(
                "sidecar",
                image("sie-server-sidecar"),
                shared_ipc=True,
                port=9095,
                env={
                    **worker_env,
                    **nats_client_env("worker"),
                    "SIE_WORKER_ID": "cpu-smoke",
                    "SIE_GATEWAY_URL": "http://gateway:8080",
                    "SIE_CONFIG_SERVICE_URL": "http://config:8080",
                    "SIE_CONFIG_SERVICE_TOKEN": read_token,
                },
            )
            surge_sidecar_url = start(
                "sidecar-surge",
                image("sie-server-sidecar"),
                shared_ipc=True,
                port=9095,
                env={
                    **surge_env,
                    **nats_client_env("worker"),
                    "SIE_WORKER_ID": "cpu-smoke-surge",
                    "SIE_GATEWAY_URL": "http://gateway:8080",
                    "SIE_CONFIG_SERVICE_URL": "http://config:8080",
                    "SIE_CONFIG_SERVICE_TOKEN": read_token,
                },
            )
            wait_health(f"{sidecar_url}/readyz")
            wait_health(f"{surge_sidecar_url}/readyz")
            require_sidecar_export_reconcile(f"{network}-sidecar")
            wait_health(f"{gateway_url}/readyz")
            require_gateway_catalog(gateway_url, catalog)
            wait_for_api(gateway_url)
            smoke_python(gateway_url)
            require_model_rollouts(config_url, admin_token, gateway_url)
            asyncio.run(assert_nats_refuses_anonymous(nats_url))
            mcp_url = start(
                "mcp",
                image("sie-mcp"),
                env={
                    "SIE_BASE_URL": "http://gateway:8080",
                    "SIE_MCP_ALLOW_ANONYMOUS": "true",
                    "SIE_MCP_OAUTH_ENABLED": "false",
                },
                port=8088,
            )
            wait_health(f"{mcp_url}/healthz")
            rust_url = start(
                "rust",
                f"{registry}/sie-server-rust:v0.0.0-cpu",
                shared_ipc=True,
                port=8080,
                env={"SIE_IPC_SOCKET_PATH": "/var/run/sie/rust.sock", "SIE_DEVICE": "cpu"},
            )
            wait_health(f"{rust_url}/healthz")
            docker("exec", f"{network}-worker", "python", "-c", IPC_SMOKE)
            print(
                "CPU gateway/config/worker/sidecar queue requests over authenticated NATS, "
                "MCP health and Rust worker IPC passed."
            )
        finally:
            for container in reversed(containers):
                (logs / f"{container}.log").write_text(docker("logs", container, check=False))
                docker("rm", "--force", container, check=False)
            docker("network", "rm", network, check=False)


IPC_SMOKE = """
import socket, struct, msgpack
def read_exact(stream, size):
    data = b''
    while len(data) < size:
        part = stream.recv(size - len(data))
        assert part, 'IPC closed before the response completed'
        data += part
    return data
with socket.socket(socket.AF_UNIX) as stream:
    stream.settimeout(15)
    stream.connect('/var/run/sie/rust.sock')
    for method in ('Ping', 'WorkerCapabilities'):
        request = msgpack.packb({'version': 1, 'method': method, 'request_id': method,
                                'body': {'timestamp_ms': 1.0} if method == 'Ping' else {}}, use_bin_type=True)
        stream.sendall(struct.pack('>I', len(request)) + request)
        length = struct.unpack('>I', read_exact(stream, 4))[0]
        assert 0 < length < 1048576
        result = msgpack.unpackb(read_exact(stream, length), raw=False)
        assert result['version'] == 1 and result['request_id'] == method and result['ok'], result
        if method == 'Ping':
            assert isinstance(result['body']['ready'], bool), result
            assert result['body']['worker_id'] == 'sie-server-rust', result
        else:
            assert isinstance(result['body']['supported_models'], list), result
print('CPU Rust worker Ping and WorkerCapabilities IPC passed; no inference model configured')
"""


if __name__ == "__main__":
    main()
