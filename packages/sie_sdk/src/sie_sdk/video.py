from __future__ import annotations

from pathlib import Path
from typing import Any

VideoLike = bytes | bytearray | memoryview | str | Path

# Suffix → wire-format hint. The server reads the container from the bytes.
_SUFFIX_TO_FORMAT: dict[str, str] = {
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mov",
    ".webm": "webm",
    ".mkv": "mkv",
    ".avi": "avi",
}


def infer_video_format(source: str | Path) -> str | None:
    """Infer a video format hint from a path suffix, or None when the suffix is unknown."""
    return _SUFFIX_TO_FORMAT.get(Path(source).suffix.lower())


def to_video_bytes(video: VideoLike) -> tuple[bytes, str | None]:
    """Resolve a video input to (bytes, format_hint).

    Raises:
        FileNotFoundError: If a path-based input does not exist.
        TypeError: If the input is not bytes-like / str / Path.
    """
    if isinstance(video, (bytes, bytearray, memoryview)):
        return bytes(video), None

    if isinstance(video, (str, Path)):
        path = Path(video)
        if not path.exists():
            msg = f"Video file not found: {path}"
            raise FileNotFoundError(msg)
        return path.read_bytes(), infer_video_format(path)

    msg = f"Unsupported video type: {type(video)}. Expected bytes, str, or Path."
    raise TypeError(msg)


def convert_item_video(item: dict[str, Any]) -> dict[str, Any]:
    """Convert an item's video field to wire format in-place: ``{"data": <bytes>, "format": <str|None>}``.

    A caller-supplied ``format`` wins over the inferred one.
    """
    video = item.get("video")
    if video is None:
        return item

    if isinstance(video, dict) and "data" in video:
        data, inferred = to_video_bytes(video["data"])
        item["video"] = {"data": data, "format": video.get("format", inferred)}
        return item

    data, inferred = to_video_bytes(video)
    item["video"] = {"data": data, "format": inferred}
    return item
