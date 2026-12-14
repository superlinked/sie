"""Storage backends log and raise without a provider error's own text or a caller's URL."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
from sie_sdk import storage
from sie_sdk.storage import AzureBlobBackend, GCSBackend, S3Backend

# Stands in for text a provider error can quote, such as a signed URL.
ECHOED = "fake-secret-token"


def _failing_upload(*_args: Any, **_kwargs: Any) -> None:
    raise OSError(f"upload refused for https://storage.example/obj?sig={ECHOED}")


class _S3Client:
    upload_file = staticmethod(_failing_upload)


class _GcsBlob:
    upload_from_filename = staticmethod(_failing_upload)


class _GcsBucket:
    def blob(self, _path: str) -> _GcsBlob:
        return _GcsBlob()


class _GcsClient:
    def bucket(self, _name: str) -> _GcsBucket:
        return _GcsBucket()


class _AzureBlob:
    upload_blob = staticmethod(_failing_upload)


class _AzureContainer:
    def get_blob_client(self, _path: str) -> _AzureBlob:
        return _AzureBlob()


def _s3() -> tuple[Any, str]:
    backend = S3Backend()
    backend._client = _S3Client()
    return backend, "s3://bucket/models"


def _gcs() -> tuple[Any, str]:
    backend = GCSBackend()
    backend._client = _GcsClient()
    return backend, "gs://bucket/models"


def _azure() -> tuple[Any, str]:
    backend = AzureBlobBackend()
    backend._get_container_client = lambda _url: (_AzureContainer(), "container", "account", "models")  # type: ignore[method-assign]
    return backend, "abfs://container@account.dfs.core.windows.net/models"


@pytest.mark.parametrize("make", [_s3, _gcs, _azure], ids=["s3", "gcs", "azure"])
def test_a_failed_upload_logs_the_error_type_only(make: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    (tmp_path / "weights.bin").write_bytes(b"0")
    backend, destination = make()

    backend.upload_directory(tmp_path, destination)

    assert "Failed to upload" in caplog.text
    assert "OSError" in caplog.text
    assert ECHOED not in caplog.text


@pytest.mark.parametrize(
    ("parse", "kind"),
    [
        (lambda: S3Backend()._parse_s3_url, "an S3"),
        (lambda: GCSBackend()._parse_gcs_url, "a GCS"),
        (lambda: AzureBlobBackend()._parse_azure_url, "an Azure Blob"),
    ],
    ids=["s3", "gcs", "azure"],
)
def test_a_url_for_another_provider_is_not_quoted(parse: Any, kind: str) -> None:
    with pytest.raises(ValueError, match=f"^Not {kind} URL \\(scheme 'https'\\)$") as raised:
        parse()(f"https://account.blob.core.windows.net/container/obj?sig={ECHOED}")
    assert ECHOED not in str(raised.value)


@pytest.mark.parametrize("make", [_s3, _gcs, _azure], ids=["s3", "gcs", "azure"])
def test_a_local_path_is_logged_without_control_characters(
    make: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    (tmp_path / "weights\x1b[2J.bin").write_bytes(b"0")
    backend, destination = make()

    backend.upload_directory(tmp_path, destination)

    assert "Failed to upload" in caplog.text
    assert "weights[2J.bin" in caplog.text
    assert "\x1b" not in caplog.text


class _FailingS3CopyClient:
    def copy(self, *_args: Any, **_kwargs: Any) -> None:
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "CopyObject")


def test_a_copy_source_is_logged_without_control_characters(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="sie_sdk")
    backend = S3Backend()
    backend._client = _FailingS3CopyClient()

    assert backend.try_server_side_copy("s3://src-bucket/a\r\n\x85\u2028forged.bin", "s3://dst-bucket/a.bin") is False

    assert "s3://src-bucket/aforged.bin failed (ClientError)" in caplog.text
    assert not any(char in caplog.text for char in "\r\x85\u2028")


# --- Source sweep -----------------------------------------------------------


def _is_log_safe(arg: ast.expr) -> bool:
    """A constant, an error's type name, a class constant or a ``_log_safe`` call."""
    if isinstance(arg, ast.Constant):
        return True
    if isinstance(arg, ast.Call):
        return isinstance(arg.func, ast.Name) and arg.func.id == "_log_safe"
    if isinstance(arg, ast.Attribute):
        if arg.attr == "__name__":
            return (
                isinstance(arg.value, ast.Call) and isinstance(arg.value.func, ast.Name) and arg.value.func.id == "type"
            )
        return isinstance(arg.value, ast.Name) and arg.value.id == "self" and arg.attr.isupper()
    return False


def _unsafe_log_arguments(source: str) -> list[int]:
    """Lines where a ``logger`` call is given a value that may carry control characters."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "logger"
        ):
            continue
        if node.args and not isinstance(node.args[0], ast.Constant):
            lines.append(node.lineno)
        lines.extend(arg.lineno for arg in node.args[1:] if not _is_log_safe(arg))
    return lines


def test_storage_logs_only_stripped_caller_values() -> None:
    assert _unsafe_log_arguments(Path(storage.__file__).read_text()) == []


@pytest.mark.parametrize(
    "planted",
    [
        'logger.warning("copy of %s failed", src)',
        'logger.debug("Uploading %s to s3://%s/%s", src, _log_safe(bucket), _log_safe(key))',
        'logger.error("Failed to upload %s: %s", _log_safe(path), e)',
        'logger.warning("status %r", copy_props.status)',
        'logger.warning(f"copy of {src} failed")',
    ],
)
def test_the_storage_log_sweep_flags_a_planted_value(planted: str) -> None:
    assert _unsafe_log_arguments(planted) == [1]


@pytest.mark.parametrize(
    "clean",
    [
        'logger.warning("copy of %s failed (%s)", _log_safe(src), type(e).__name__)',
        'logger.warning("timed out after %.0fs", self.SERVER_COPY_TIMEOUT_S)',
        'logger.warning("copy failed", extra={"provider_status": status})',
    ],
)
def test_the_storage_log_sweep_accepts_stripped_values(clean: str) -> None:
    assert _unsafe_log_arguments(clean) == []
