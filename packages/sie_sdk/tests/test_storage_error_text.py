"""Storage backends log and raise without a provider error's own text or a caller's URL."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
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
