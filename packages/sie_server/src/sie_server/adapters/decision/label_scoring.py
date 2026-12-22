"""The scoring config of label-token weights, shared by the SGLang and the in-process label-token adapters.

Values refitted on every retrain live with the weights, in their directory's ``decision_config.json``
(``format_id: label-token-scoring-v1``): the ``version`` id, the ``scoring`` mode, the per-label ``calibration`` and the
``segments``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sie_server.core.inference_output import ExtractItemError
from sie_server.types.inputs import InvalidInputError, Item

# A request names its segment in at most this many characters.
MAX_SEGMENT_CHARS = 128
# A refused input repeats its message and the version in one answer per question, up to
# the request's answer bound, inside one bounded native reply: both are bounded in
# JSON-encoded bytes, the message here and the version by its printable-ASCII form.
MAX_REFUSAL_BYTES = 160
SCORING_CONFIG = "decision_config.json"
SCORING_FORMAT = "label-token-scoring-v1"
SCORING_MODES = ("softmax", "sigmoid")
_VERSION = re.compile(r"[ -!#-\[\]-~]{1,128}")
_LISTED_SEGMENTS = 8


@dataclass(frozen=True)
class ScoringConfig:
    """A ``decision_config.json``; ``calibration`` or ``scoring`` is None when the file has none and the model YAML's
    applies.
    """

    version: str
    calibration: dict[str, tuple[float, float]] | None
    segments: dict[str, frozenset[str]] | None
    scoring: str | None = None


def parse_calibration(value: Any, labels: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    if not isinstance(value, dict) or set(value) - set(labels):
        raise ValueError("calibration must map configured label names to {scale, bias}")
    for name, entry in value.items():
        if (
            not isinstance(entry, dict)
            or set(entry) - {"scale", "bias"}
            or any(type(number) not in (int, float) or not math.isfinite(number) for number in entry.values())
            or entry.get("scale", 1.0) <= 0
        ):
            raise ValueError(f"calibration for {name!r} needs a positive finite scale and a finite bias")
    return {name: (float(entry.get("scale", 1.0)), float(entry.get("bias", 0.0))) for name, entry in value.items()}


def check_scoring(scoring: Any, *, label_tokens: int, has_none: bool) -> None:
    """Refuse a scoring mode that the model's ``label_tokens`` label tokens, ``none_label`` included, cannot use."""
    if scoring not in SCORING_MODES:
        raise ValueError("scoring must be softmax or sigmoid")
    if scoring == "sigmoid" and not has_none:
        raise ValueError("sigmoid scoring compares each label with none_label, which is required")
    if scoring == "softmax" and label_tokens < 2:
        raise ValueError("softmax scoring needs at least two label tokens, none_label included")


def minimum_segment_labels(*, has_none: bool) -> int:
    """Labels a segment needs so that each has something to be scored against."""
    return 1 if has_none else 2


def read_scoring_config(
    directory: Path, labels: tuple[str, ...], *, has_none: bool, yaml_calibration: bool
) -> ScoringConfig | None:
    """The scoring config of the weights in ``directory``, or None when they have none.

    Raises:
        ValueError: The file is not a valid scoring config for ``labels``, or it and the model YAML both calibrate.
    """
    path = directory / SCORING_CONFIG
    # Only an absent entry means no scoring config; a broken link is a broken checkpoint.
    if not path.exists() and not path.is_symlink():
        return None
    if not path.is_file():
        raise ValueError(f"{SCORING_CONFIG} must be a file")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("format_id") != SCORING_FORMAT:
        raise ValueError(f"{SCORING_CONFIG} must declare format_id {SCORING_FORMAT}")
    if set(config) - {"format_id", "version", "scoring", "calibration", "segments"}:
        raise ValueError(f"{SCORING_CONFIG} accepts only format_id, version, scoring, calibration and segments")
    version = config.get("version")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError(
            f"{SCORING_CONFIG} needs a version id of 1 to 128 printable ASCII characters, without quotes or backslashes"
        )
    scoring = None
    if "scoring" in config:
        scoring = config["scoring"]
        check_scoring(scoring, label_tokens=len(labels) + has_none, has_none=has_none)
    calibration = None
    if "calibration" in config:
        if yaml_calibration:
            raise ValueError("Calibration belongs either to the model YAML or to the checkpoint, not both")
        calibration = parse_calibration(config["calibration"], labels)
    segments = None
    if "segments" in config:
        segments = config["segments"]
        if not isinstance(segments, dict) or not segments:
            raise ValueError("segments must map segment names to the labels that apply")
        minimum = minimum_segment_labels(has_none=has_none)
        for name, applicable in segments.items():
            if (
                not isinstance(name, str)
                or not 1 <= len(name) <= MAX_SEGMENT_CHARS
                or not valid_unicode(name)
                or not isinstance(applicable, list)
                or any(not isinstance(label, str) for label in applicable)
                or len(applicable) < minimum
                or len(set(applicable)) != len(applicable)
                or set(applicable) - set(labels)
            ):
                raise ValueError(
                    f"segment {name!r} must be named in 1 to {MAX_SEGMENT_CHARS} characters"
                    f" and list at least {minimum} distinct configured labels"
                )
        segments = {name: frozenset(applicable) for name, applicable in segments.items()}
    return ScoringConfig(version, calibration, segments, scoring)


def item_segment(item: Item, segments: Collection[str] | None) -> str | None:
    """The segment ``item`` names in its metadata, None for weights without segments.

    Raises:
        InvalidInputError: The item names no segment, an unknown one, or one for weights without segments.
    """
    segment = (item.metadata or {}).get("segment")
    if segments is None:
        if segment is not None:
            raise InvalidInputError("This model has no segments; omit segment")
        return None
    if segment is None:
        raise InvalidInputError(f"This model needs a segment, one of {_segment_names(segments)}")
    if not isinstance(segment, str) or segment not in segments:
        raise InvalidInputError(f"Unknown segment {segment!r:.40}; the model's segments are {_segment_names(segments)}")
    return segment


def _segment_names(segments: Collection[str]) -> str:
    names = sorted(segments)
    listed = ", ".join(repr(name) for name in names[:_LISTED_SEGMENTS])
    return f"[{listed}, ... {len(names)} in all]" if len(names) > _LISTED_SEGMENTS else f"[{listed}]"


def refuses_segment(item: Item, segments: Collection[str] | None) -> bool:
    try:
        item_segment(item, segments)
    except InvalidInputError:
        return True
    return False


def input_error_answer(
    error: ExtractItemError, item: Item, segments: Collection[str] | None, version: str | None
) -> dict[str, Any]:
    """The answer to every question about an ``item`` the model could not read.

    It carries what the item error cannot: the version of the weights, and ``param: segment`` for a refusal of the
    item's segment rather than its text.
    """
    answer = {"type": "input_error", "code": error.code, "message": _bounded(error.message)}
    if refuses_segment(item, segments):
        answer["param"] = "segment"
    if version is not None:
        answer["version"] = version
    return answer


def valid_unicode(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _json_bytes(text: str) -> int:
    return len(json.dumps(text))


def _bounded(message: str) -> str:
    """``message`` cut to at most ``MAX_REFUSAL_BYTES`` once JSON-encoded, escapes and all."""
    if _json_bytes(message) <= MAX_REFUSAL_BYTES:
        return message
    kept, size = [], _json_bytes("...")
    for char in message:
        size += _json_bytes(char) - 2
        if size > MAX_REFUSAL_BYTES:
            break
        kept.append(char)
    return "".join(kept) + "..."
