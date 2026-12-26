import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import msgpack
import pytest
from sie_sdk import SIEAsyncClient, SIEClient
from sie_sdk.client.async_ import _AioResponse
from sie_sdk.video import to_video_bytes

_MP4 = b"\x00\x00\x00\x18ftypmp42 fake"
_RESPONSE = msgpack.packb({"model": "video-embedder", "items": [{}]}, use_bin_type=True)


def _sent_item(item: Any) -> dict[str, Any]:
    with patch("sie_sdk.client.sync.httpx.Client") as http_client:
        http_client.return_value.post.return_value = MagicMock(status_code=200, content=_RESPONSE)
        client = SIEClient("http://localhost:8080")
        client.encode("video-embedder", item)
        body = http_client.return_value.post.call_args.kwargs["content"]
        client.close()
    return msgpack.unpackb(body, raw=False)["items"][0]


@pytest.mark.parametrize(
    ("suffix", "expected"), [(".mp4", "mp4"), (".MOV", "mov"), (".webm", "webm"), (".mkv", "mkv"), (".bin", None)]
)
@pytest.mark.parametrize("as_type", [str, Path])
def test_encode_reads_a_video_path(tmp_path: Path, suffix: str, expected: str | None, as_type: type) -> None:
    path = tmp_path / f"clip{suffix}"
    path.write_bytes(_MP4)

    assert _sent_item({"video": as_type(path)}) == {"video": {"data": _MP4, "format": expected}}


def test_encode_sends_video_bytes_and_keeps_the_other_fields() -> None:
    item = {"id": "a", "text": "a cat", "images": [b"\xff\xd8\xff\xe0"], "video": _MP4}

    assert _sent_item(item) == {
        "id": "a",
        "text": "a cat",
        "images": [{"data": b"\xff\xd8\xff\xe0", "format": "jpeg"}],
        "video": {"data": _MP4, "format": None},
    }
    assert item["video"] is _MP4


def test_encode_keeps_the_callers_format(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(_MP4)

    assert _sent_item({"video": {"data": path, "format": "mov"}})["video"] == {"data": _MP4, "format": "mov"}
    assert _sent_item({"video": {"data": _MP4}})["video"] == {"data": _MP4, "format": None}


@pytest.mark.parametrize("as_type", [bytearray, memoryview])
def test_encode_takes_every_bytes_type(as_type: type) -> None:
    assert _sent_item({"video": as_type(_MP4)})["video"] == {"data": _MP4, "format": None}
    assert _sent_item({"video": {"data": as_type(_MP4), "format": "mp4"}})["video"] == {"data": _MP4, "format": "mp4"}


@pytest.mark.asyncio
async def test_async_encode_reads_a_video_path_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "clip.webm"
    path.write_bytes(_MP4)
    readers: list[int] = []

    def read_bytes(self: Path) -> bytes:
        readers.append(threading.get_ident())
        return _MP4

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    client = SIEAsyncClient("http://localhost:8080")
    post = AsyncMock(return_value=_AioResponse(200, _RESPONSE, {}))

    with patch.object(client, "_post", post):
        await client.encode("video-embedder", {"video": path})

    assert msgpack.unpackb(post.call_args.kwargs["data"], raw=False)["items"] == [
        {"video": {"data": _MP4, "format": "webm"}}
    ]
    assert len(readers) == 1
    assert readers != [threading.get_ident()]
    await client.close()


def test_a_missing_file_and_a_wrong_type_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"clip\.mp4"):
        to_video_bytes(tmp_path / "clip.mp4")
    with pytest.raises(TypeError, match="Unsupported video type"):
        to_video_bytes(3)  # ty: ignore[invalid-argument-type]
