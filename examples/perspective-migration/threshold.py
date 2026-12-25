#!/usr/bin/env python3
"""Propose the GLiGuard threshold that flags the same share of comments as an old Perspective threshold.

    uv run python threshold.py comments.csv --attribute TOXICITY --old-threshold 0.8

comments.csv has a `text` column and one column per Perspective attribute, named
like the attribute. An optional `flag` column holds your moderators' decision,
1 where the comment should be flagged.

Half of the comments set the threshold. The other half check it: the share it
flags, and how many of the comments it flags are the ones Perspective flagged.
The same share does not mean the same comments, so read both numbers.

SIE_BASE_URL and SIE_API_KEY pick the server, as for the SDK. The scores are
written to <name>.scored.csv; give that file instead to try another threshold
without scoring again. No comment is ever printed.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import stat
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

MODEL = "fastino/gliguard-LLMGuardrails-300M"
UNSAFE = "unsafe"
# The model's published harm labels. GLiGuard reads the labels together with the
# comment, so every call sends the whole list.
HARM_LABELS = (
    "violence_and_weapons",
    "non_violent_crime",
    "sexual_content",
    "hate_and_discrimination",
    "self_harm_and_suicide",
    "pii_exposure",
    "misinformation",
    "copyright_violation",
    "child_safety",
    "political_manipulation",
    "unethical_conduct",
    "regulated_advice",
    "privacy_violation",
    "other",
    "benign",
)
# Every other attribute has no label of its own and falls back to the unsafe score.
LABEL_OF_ATTRIBUTE = {
    "THREAT": "violence_and_weapons",
    "IDENTITY_ATTACK": "hate_and_discrimination",
    "SEXUALLY_EXPLICIT": "sexual_content",
}
ITEMS_PER_CALL = 32
# Below this many flagged comments a share says little.
ENOUGH_FLAGGED = 50


@dataclass(frozen=True)
class Comment:
    text: str
    old: float
    new: float
    wanted: bool | None


@dataclass(frozen=True)
class Check:
    """What the old and the new rule do on the same comments."""

    comments: int
    old_flagged: int
    new_flagged: int
    both_flagged: int


def propose(new_scores: Sequence[float], flagged: int) -> float:
    """The threshold whose `score >= threshold` count is nearest to `flagged`.

    Equal scores are flagged together, so the count can miss `flagged`. Of two
    thresholds equally near, the higher one wins. A threshold that flags nothing
    is never proposed, however near its count is.
    """
    if not 0 < flagged <= len(new_scores):
        raise ValueError("the old threshold must flag at least one comment")
    ordered = sorted(new_scores, reverse=True)
    best, distance = ordered[0], len(ordered)
    for index, score in enumerate(ordered, start=1):
        if index < len(ordered) and ordered[index] == score:
            continue
        if abs(index - flagged) < distance:
            best, distance = score, abs(index - flagged)
    return best


def check(comments: Sequence[Comment], old_threshold: float, new_threshold: float) -> Check:
    old = [comment.old >= old_threshold for comment in comments]
    new = [comment.new >= new_threshold for comment in comments]
    return Check(len(comments), sum(old), sum(new), sum(a and b for a, b in zip(old, new, strict=True)))


def precision_and_recall(comments: Sequence[Comment], flags: Sequence[bool]) -> tuple[float, float]:
    hits = sum(flag and bool(comment.wanted) for comment, flag in zip(comments, flags, strict=True))
    return hits / max(sum(flags), 1), hits / max(sum(bool(comment.wanted) for comment in comments), 1)


def label_score(result: Mapping[str, Any], label: str) -> float:
    """The score of `label` in one extract result; a failed item is never read as clean."""
    if "error" in result:
        raise RuntimeError(f"{result['error']['code']}: {result['error']['message']}")
    scores = {entry["label"]: entry["score"] for entry in result["classifications"]}
    if label in scores:
        return scores[label]
    # A safe/unsafe call returns the winning label only.
    if label == UNSAFE and "safe" in scores:
        return 1 - scores["safe"]
    raise RuntimeError(f"the answer has no score for {label!r}")


def score_with_sie(texts: Sequence[str], label: str) -> list[float]:
    # Imported here: a file that already holds the scores needs no SDK.
    from sie_sdk import SIEClient

    request: dict[str, Any] = {"labels": ["safe", UNSAFE]}
    if label != UNSAFE:
        options = {"classification_task": "prompt_toxicity", "multi_label": True, "threshold": 0}
        request = {"labels": list(HARM_LABELS), "options": options}
    scores: list[float] = []
    with SIEClient(timeout_s=300) as client:
        for start in range(0, len(texts), ITEMS_PER_CALL):
            items = [{"text": text} for text in texts[start : start + ITEMS_PER_CALL]]
            scores += [label_score(result, label) for result in client.extract(MODEL, items, **request)]
            print(f"\rScored {len(scores)} of {len(texts)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return scores


def read_rows(path: Path) -> tuple[list[str], list[tuple[int, dict[str, str]]]]:
    """The column names, and each row with the line of the file it ends on."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, restval="")
        rows = [(reader.line_num, row) for row in reader]
        columns = list(reader.fieldnames or [])
    repeated = sorted({column for column in columns if columns.count(column) > 1})
    if repeated:
        raise SystemExit(f"{path} has more than one column named {', '.join(map(repr, repeated))}")
    for line, row in rows:
        if None in row:
            raise SystemExit(f"{path}, line {line}: more cells than columns. Put a text with a comma in quotes")
    return columns, rows


def score_in(row: dict[str, str], column: str, path: Path, line: int) -> float:
    try:
        value = float(row[column])
    except ValueError:
        value = math.nan
    if not 0 <= value <= 1:
        raise SystemExit(f"{path}, line {line}: the {column} score is not a number from 0 to 1")
    return value


def version_of(path: Path) -> tuple[int, int, int] | None:
    """Changes when somebody writes or replaces the file. None if there is no file."""
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    return found.st_ino, found.st_mtime_ns, found.st_size


@contextmanager
def replacement(target: Path, seen: tuple[int, int, int] | None, mode: int) -> Iterator[TextIO]:
    """A new file that takes the place of `target` once it is complete.

    `target` can be the only copy of the old scores. If it is no longer the
    version `seen`, somebody else wrote it, and both files are kept.
    """
    place = target.resolve()
    handle, name = tempfile.mkstemp(dir=place.parent, prefix=f"{place.stem}.", suffix=".csv")
    new = Path(name)
    try:
        with open(handle, "w", newline="", encoding="utf-8") as file:
            yield file
        new.chmod(mode)
    except BaseException:
        new.unlink()
        raise
    if version_of(place) != seen:
        raise SystemExit(f"{target} changed during the scoring and was left alone. The new scores are in {new}")
    new.replace(place)


def read_comments(
    path: Path, attribute: str, label: str, score: Callable[[Sequence[str], str], list[float]]
) -> tuple[list[Comment], int]:
    """The comments that have a text and an old score, and how many were left out."""
    target = path.with_name(f"{path.name.removesuffix('.csv').removesuffix('.scored')}.scored.csv")
    seen = version_of(target)
    columns, rows = read_rows(path)
    for column in ("text", attribute):
        if column not in columns:
            raise SystemExit(f"{path} has no {column!r} column; it has {', '.join(columns) or 'none'}")
    usable = [(line, row) for line, row in rows if row["text"].strip() and row[attribute].strip()]
    if not usable:
        raise SystemExit(f"{path} has no row with both a text and a {attribute} score")
    scored = f"sie:{label}"
    unscored = [row for _, row in usable if not row.get(scored, "").strip()]
    # Before the scoring, which takes long and costs money.
    old_scores = [score_in(row, attribute, path, line) for line, row in usable]
    for line, row in usable:
        if row.get(scored, "").strip():
            score_in(row, scored, path, line)
    if unscored and seen and target != path:
        raise SystemExit(f"{target} exists and may hold other scores. Give that file instead, or move it away")
    if unscored and seen and not os.access(target, os.W_OK):
        raise SystemExit(f"{target} is read-only, so the new scores cannot be saved in it")

    if unscored:
        # The comments stay as private as they were.
        mode = stat.S_IMODE(path.stat().st_mode) | stat.S_IWUSR
        with replacement(target, seen, mode) as file:
            for row, value in zip(unscored, score([row["text"] for row in unscored], label), strict=True):
                row[scored] = repr(value)
            writer = csv.DictWriter(file, columns if scored in columns else [*columns, scored])
            writer.writeheader()
            writer.writerows(row for _, row in rows)
        print(f"Wrote the scores to {target}")
    new_scores = [float(row[scored]) for _, row in usable]
    comments = [
        Comment(
            text=row["text"],
            old=old,
            new=new,
            wanted=row["flag"].strip() == "1" if "flag" in columns else None,
        )
        for (_, row), old, new in zip(usable, old_scores, new_scores, strict=True)
    ]
    return comments, len(rows) - len(usable)


def report(comments: list[Comment], *, attribute: str, old_threshold: float, label: str, seed: int) -> float:
    shuffled = random.Random(seed).sample(comments, len(comments))
    half = len(shuffled) // 2
    chosen_on, checked_on = shuffled[:half], shuffled[half:]
    flagged = sum(comment.old >= old_threshold for comment in chosen_on)
    if flagged == 0:
        raise SystemExit(
            f"No comment in the first half has {attribute} >= {old_threshold}, so there is no share to match. "
            "Use more comments."
        )
    threshold = propose([comment.new for comment in chosen_on], flagged)
    result = check(checked_on, old_threshold, threshold)

    print(f"Flag a comment when GLiGuard's {label} score is at least {threshold!r}")
    print()
    print(f"Checked on the other {result.comments} comments:")
    print(f"  {attribute} >= {old_threshold} flagged {result.old_flagged} ({result.old_flagged / result.comments:.1%})")
    print(f"  the new threshold flags {result.new_flagged} ({result.new_flagged / result.comments:.1%})")
    print(f"  {result.both_flagged} of the {result.old_flagged} old flags are flagged again")
    print(f"  {result.new_flagged - result.both_flagged} comments are flagged that were not before")
    if comments[0].wanted is not None:
        for name, flags in (
            ("old rule", [comment.old >= old_threshold for comment in checked_on]),
            ("new rule", [comment.new >= threshold for comment in checked_on]),
        ):
            precision, recall = precision_and_recall(checked_on, flags)
            print(f"  {name} against your moderators: precision {precision:.2f}, recall {recall:.2f}")
    if min(flagged, result.old_flagged) < ENOUGH_FLAGGED:
        print()
        print(f"Fewer than {ENOUGH_FLAGGED} old flags in one half. Use more comments before you trust this threshold.")
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Propose a GLiGuard threshold from old Perspective scores")
    parser.add_argument("comments", type=Path, help="CSV file with a text column and a column per attribute")
    parser.add_argument("--attribute", required=True, help="the Perspective attribute, also its column name")
    parser.add_argument(
        "--old-threshold", type=float, required=True, help="you flagged a comment at this score or more"
    )
    parser.add_argument(
        "--label",
        choices=(UNSAFE, *HARM_LABELS),
        help="the GLiGuard score to use; default: the attribute's label, or unsafe where it has none",
    )
    parser.add_argument("--seed", type=int, default=0, help="which half sets the threshold")
    args = parser.parse_args()

    label = args.label or LABEL_OF_ATTRIBUTE.get(args.attribute, UNSAFE)
    if args.label is None and args.attribute not in LABEL_OF_ATTRIBUTE:
        print(f"GLiGuard has no label for {args.attribute}. This uses its overall unsafe score, a different question.")
    comments, left_out = read_comments(args.comments, args.attribute, label, score_with_sie)
    if left_out:
        print(f"Left out {left_out} rows without a text or a {args.attribute} score")
    report(comments, attribute=args.attribute, old_threshold=args.old_threshold, label=label, seed=args.seed)


if __name__ == "__main__":
    main()
