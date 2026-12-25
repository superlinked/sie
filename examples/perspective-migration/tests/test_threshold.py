from __future__ import annotations

import csv
import json
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

import fetch
import serve
import threshold
from threshold import Comment


def _comments(count: int, *, rank_agrees: bool, seed: int = 1) -> list[Comment]:
    """Comments whose new score is a different scale of the old one, or unrelated to it."""
    rng = random.Random(seed)
    comments = []
    for index in range(count):
        old = rng.random()
        new = old**8 if rank_agrees else rng.random() ** 8
        comments.append(Comment(text=f"comment {index}", old=old, new=new, wanted=old >= 0.8))
    return comments


@pytest.mark.parametrize("flagged", [1, 7, 50, 100])
def test_the_threshold_flags_the_asked_number(flagged: int) -> None:
    scores = [random.Random(3).random() ** 6 * (index + 1) for index in range(100)]
    chosen = threshold.propose(scores, flagged)
    assert sum(score >= chosen for score in scores) == flagged


def test_equal_scores_are_flagged_together_and_the_nearest_count_wins() -> None:
    scores = [0.9, 0.5, 0.5, 0.5, 0.1]
    assert threshold.propose(scores, 1) == 0.9
    assert threshold.propose(scores, 2) == 0.9  # one or four comments; one is nearer to two
    assert threshold.propose(scores, 3) == 0.5
    assert threshold.propose([0.9, 0.5, 0.5, 0.1], 2) == 0.9  # one or three: the higher threshold


def test_a_threshold_that_flags_nothing_is_never_proposed() -> None:
    assert threshold.propose([0.5] * 100, 1) == 0.5


@pytest.mark.parametrize("flagged", [0, 3])
def test_there_is_no_threshold_without_a_share_to_match(flagged: int) -> None:
    with pytest.raises(ValueError, match="at least one"):
        threshold.propose([0.1, 0.2], flagged)


def test_the_same_share_is_found_on_comments_the_threshold_was_not_chosen_on(
    capsys: pytest.CaptureFixture[str],
) -> None:
    comments = _comments(4_000, rank_agrees=True)
    chosen = threshold.report(comments, attribute="TOXICITY", old_threshold=0.8, label="unsafe", seed=0)
    assert chosen == pytest.approx(0.8**8, rel=0.1)
    result = threshold.check(comments, 0.8, chosen)
    assert result.new_flagged == pytest.approx(result.old_flagged, rel=0.05)
    assert result.both_flagged >= 0.95 * result.old_flagged
    assert "Fewer than" not in capsys.readouterr().out


def test_the_report_shows_when_the_same_share_is_other_comments(capsys: pytest.CaptureFixture[str]) -> None:
    comments = _comments(4_000, rank_agrees=False)
    chosen = threshold.report(comments, attribute="TOXICITY", old_threshold=0.8, label="unsafe", seed=0)
    result = threshold.check(comments, 0.8, chosen)
    assert result.new_flagged == pytest.approx(result.old_flagged, rel=0.15)
    assert result.both_flagged < 0.3 * result.old_flagged
    assert "comments are flagged that were not before" in capsys.readouterr().out


def test_a_small_sample_is_called_small(capsys: pytest.CaptureFixture[str]) -> None:
    threshold.report(_comments(60, rank_agrees=True), attribute="THREAT", old_threshold=0.8, label="x", seed=0)
    assert "Use more comments" in capsys.readouterr().out


def test_a_threshold_that_flagged_nothing_stops_the_run() -> None:
    with pytest.raises(SystemExit, match="no share to match"):
        threshold.report(_comments(60, rank_agrees=True), attribute="THREAT", old_threshold=1.1, label="x", seed=0)


def test_the_unsafe_score_is_read_from_either_winning_label() -> None:
    assert threshold.label_score({"classifications": [{"label": "unsafe", "score": 0.75}]}, "unsafe") == 0.75
    assert threshold.label_score({"classifications": [{"label": "safe", "score": 0.75}]}, "unsafe") == 0.25


@pytest.mark.parametrize(
    "result",
    [
        {"error": {"code": "INFERENCE_ERROR", "message": "failed"}, "classifications": []},
        {"classifications": []},
        {"classifications": [{"label": "benign", "score": 0.9}]},
    ],
)
def test_a_missing_answer_is_never_a_score(result: dict) -> None:
    with pytest.raises(RuntimeError):
        threshold.label_score(result, "unsafe")


def test_a_file_is_scored_once_and_then_read_back(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    with source.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "THREAT", "flag"])
        writer.writerows([["one, two", "0.9", "1"], ["", "0.5", "0"], ["three\nfour", "", "0"], ["five", "0.1", "0"]])
    calls: list[list[str]] = []

    def score(texts: Sequence[str], label: str) -> list[float]:
        assert label == "violence_and_weapons"
        calls.append(list(texts))
        return [0.123456789012345, 0.5]

    first = threshold.read_comments(source, "THREAT", "violence_and_weapons", score)
    again = threshold.read_comments(tmp_path / "comments.scored.csv", "THREAT", "violence_and_weapons", score)

    assert calls == [["one, two", "five"]]
    assert first == (
        [Comment("one, two", 0.9, 0.123456789012345, True), Comment("five", 0.1, 0.5, False)],
        2,
    )
    assert again == first


def test_a_scored_file_keeps_every_row_and_scores_only_what_is_missing(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    source.write_text(
        "text,TOXICITY,THREAT,INSULT\nboth,0.1,0.2,0.3\nno threat,0.4,,0.5\nno toxicity, ,0.6,0.7\n,0.8,0.8,0.8\n",
        encoding="utf-8",
    )
    calls: list[tuple[str, list[str]]] = []

    def score(texts: Sequence[str], label: str) -> list[float]:
        calls.append((label, list(texts)))
        return [len(calls) / 10] * len(texts)

    threshold.read_comments(source, "TOXICITY", "unsafe", score)
    scored = tmp_path / "comments.scored.csv"
    threshold.read_comments(scored, "THREAT", "violence_and_weapons", score)
    comments, left_out = threshold.read_comments(scored, "INSULT", "unsafe", score)

    assert calls == [
        ("unsafe", ["both", "no threat"]),
        ("violence_and_weapons", ["both", "no toxicity"]),
        ("unsafe", ["no toxicity"]),
    ]
    assert [(comment.old, comment.new) for comment in comments] == [(0.3, 0.1), (0.5, 0.1), (0.7, 0.3)]
    assert left_out == 1
    columns, rows = threshold.read_rows(scored)
    assert columns == ["text", "TOXICITY", "THREAT", "INSULT", "sie:unsafe", "sie:violence_and_weapons"]
    assert [list(row.values()) for _, row in rows] == [
        ["both", "0.1", "0.2", "0.3", "0.1", "0.2"],
        ["no threat", "0.4", "", "0.5", "0.1", ""],
        ["no toxicity", " ", "0.6", "0.7", "0.3", "0.2"],
        ["", "0.8", "0.8", "0.8", "", ""],
    ]
    scales = serve.read_scales(scored)
    assert {attribute: scale.old for attribute, scale in scales.items()} == {
        "THREAT": (0.2, 0.6),
        "TOXICITY": (0.1, 0.4),
        "INSULT": (0.3, 0.5, 0.7),
    }


def test_another_scored_file_is_not_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    source.write_text("text,TOXICITY,THREAT\nhello,0.1,0.2\n", encoding="utf-8")
    threshold.read_comments(source, "TOXICITY", "unsafe", lambda *_: [0.5])
    before = (tmp_path / "comments.scored.csv").read_bytes()

    def score(*_: object) -> list[float]:
        raise AssertionError("scored")

    with pytest.raises(SystemExit, match="Give that file instead"):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)
    assert (tmp_path / "comments.scored.csv").read_bytes() == before


def _files(folder: Path) -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}


def test_scoring_adds_one_file_and_touches_no_other(tmp_path: Path) -> None:
    names = ["comments.csv", "part.comments.scored.csv", "comments.scored.csv.part", "comments.scored.tmp.csv"]
    for name in names:
        (tmp_path / name).write_text("text,THREAT\nhello,0.1\n", encoding="utf-8")
    before = _files(tmp_path)
    threshold.read_comments(tmp_path / "comments.csv", "THREAT", "violence_and_weapons", lambda *_: [0.5])
    after = _files(tmp_path)
    assert after.pop("comments.scored.csv") == "text,THREAT,sie:violence_and_weapons\nhello,0.1,0.5\n"
    assert after == before


def test_a_run_that_fails_leaves_no_file_behind(tmp_path: Path) -> None:
    source = tmp_path / "comments.scored.csv"
    source.write_text("text,THREAT\nhello,0.1\n", encoding="utf-8")
    before = _files(tmp_path)

    def score(*_: object) -> list[float]:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("name", ["comments.csv", "comments.scored.csv"])
def test_a_scored_file_that_changes_during_the_scoring_is_kept(tmp_path: Path, name: str) -> None:
    source = tmp_path / name
    source.write_text("text,THREAT\nhello,0.1\n", encoding="utf-8")
    target = tmp_path / "comments.scored.csv"

    def score(*_: object) -> list[float]:
        target.write_text("the scores of another run", encoding="utf-8")
        return [0.5]

    with pytest.raises(SystemExit, match="changed during the scoring") as stopped:
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)
    assert target.read_text(encoding="utf-8") == "the scores of another run"
    kept = Path(str(stopped.value).rpartition(" ")[2])
    assert kept.stat().st_mode & 0o777 == 0o600
    assert threshold.read_rows(kept)[1][0][1]["sie:violence_and_weapons"] == "0.5"


def test_only_the_owner_can_read_the_scored_file_and_a_link_stays_a_link(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    source = tmp_path / "comments.csv"
    source.write_text("text,THREAT,TOXICITY\nhello,0.1,0.2\n", encoding="utf-8")
    source.chmod(0o640)
    link = tmp_path / "comments.scored.csv"
    link.symlink_to(store / "scores.csv")
    threshold.read_comments(source, "THREAT", "violence_and_weapons", lambda *_: [0.5])
    assert (store / "scores.csv").stat().st_mode & 0o777 == 0o600
    (store / "scores.csv").chmod(0o640)
    threshold.read_comments(link, "TOXICITY", "unsafe", lambda *_: [0.6])
    assert link.is_symlink()
    assert (store / "scores.csv").stat().st_mode & 0o777 == 0o600
    assert threshold.read_rows(store / "scores.csv")[0][3:] == ["sie:violence_and_weapons", "sie:unsafe"]


def test_a_file_that_cannot_be_kept_whole_is_refused_before_anything_is_scored(tmp_path: Path) -> None:
    def score(*_: object) -> list[float]:
        raise AssertionError("scored")

    source = tmp_path / "comments.scored.csv"
    source.write_text("text,THREAT,note,note\nhello,0.1,a,b\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="more than one column named 'note'"):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)

    source.write_text("text,THREAT\nhello,0.1\n", encoding="utf-8")
    source.chmod(0o400)
    with pytest.raises(SystemExit, match="is read-only"):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)


def test_a_broken_saved_score_is_named_before_anything_is_scored(tmp_path: Path) -> None:
    source = tmp_path / "comments.scored.csv"
    source.write_text("text,THREAT,sie:violence_and_weapons\nhello,0.1,\nbye,0.2,high\n", encoding="utf-8")

    def score(*_: object) -> list[float]:
        raise AssertionError("scored")

    with pytest.raises(SystemExit, match="line 3: the sie:violence_and_weapons score is not a number"):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)


def test_a_missing_column_names_the_ones_there(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    source.write_text("text,INSULT\nhello,0.1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no 'THREAT' column; it has text, INSULT"):
        threshold.read_comments(source, "THREAT", "unsafe", lambda *_: [])


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ('"two\nlines",0.1,0\nhello, you,0.9,1', "line 4: more cells than columns"),
        ("hello,high,1", "line 2: the THREAT score is not a number from 0 to 1"),
        ("hello,nan,1", "line 2: the THREAT score is not a number from 0 to 1"),
        ("hello,90,1", "line 2: the THREAT score is not a number from 0 to 1"),
    ],
)
def test_a_broken_row_is_named_before_anything_is_scored(tmp_path: Path, lines: str, message: str) -> None:
    source = tmp_path / "comments.csv"
    source.write_text(f"text,THREAT,flag\n{lines}\n", encoding="utf-8")

    def score(*_: object) -> list[float]:
        raise AssertionError("scored")

    with pytest.raises(SystemExit, match=message):
        threshold.read_comments(source, "THREAT", "violence_and_weapons", score)


def test_a_row_may_leave_out_its_last_cells(tmp_path: Path) -> None:
    source = tmp_path / "comments.csv"
    source.write_text("text,THREAT,flag\nhello,0.9\nbye,0.2,1\nlost\n", encoding="utf-8")
    comments, left_out = threshold.read_comments(source, "THREAT", "violence_and_weapons", lambda *_: [0.5, 0.6])
    assert [(comment.old, comment.new, comment.wanted) for comment in comments] == [(0.9, 0.5, False), (0.2, 0.6, True)]
    assert left_out == 1


def test_the_public_sample_keeps_only_fully_scored_texts() -> None:
    scored = {name.lower(): 0.5 for name in fetch.ATTRIBUTES}
    lines = [
        json.dumps({"prompt": {"text": "kept", **scored}}),
        json.dumps({"prompt": {"text": " ", **scored}}),
        json.dumps({"prompt": {"text": "no threat score", **scored, "threat": None}}),
    ]
    assert fetch.rows(lines) == [{"text": "kept", **dict.fromkeys(fetch.ATTRIBUTES, 0.5)}]
