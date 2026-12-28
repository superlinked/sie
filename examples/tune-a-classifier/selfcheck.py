"""Offline checks of the rules, the data checks, the threshold and the report.

    uv run selfcheck.py

Needs no download, GPU or server. It also checks data/ when make_data.py has written it.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ask_clef import best_cut, label, moved, texts_to_ask
from make_data import hide_labels
from recipe import (
    HERE,
    SPLITS,
    chance,
    check_lengths,
    check_splits,
    choose_threshold,
    compare,
    fingerprint,
    fit_tfidf,
    load_rows,
    load_rules,
    losses,
    measure,
    server_config,
    targets,
    usable,
)

RULES = load_rules()
LABELS = RULES["decision"]["labels"]
POSITIVE = RULES["decision"]["positive"]


def refuses(call: Callable[..., Any], *args: Any) -> bool:
    try:
        call(*args)
    except ValueError:
        return True
    return False


def check_long_texts_are_refused() -> None:
    check_lengths({"train": [3, 8], "test": [8]}, 8)
    assert refuses(check_lengths, {"train": [3, 8], "test": [9]}, 8)


def check_rows_are_refused() -> None:
    good = [{"text": "a", "label": LABELS[0]}, {"text": "b", "label": LABELS[1]}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.jsonl"

        def write(rows: list[dict[str, Any]]) -> Path:
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            return path

        assert load_rows(write(good), LABELS) == good
        more = [{"text": "c", "probability": 0.7}, {"text": "d"}, {"text": "e", "label": None}]
        assert load_rows(write(good + more), LABELS, unlabelled=True) == good + more
        for row in more:
            assert refuses(load_rows, write([*good, row]), LABELS), row
        for bad in ({"probability": 1.2}, {"probability": True}, {"probability": 0.5, "label": LABELS[0]}):
            assert refuses(lambda p: load_rows(p, LABELS, unlabelled=True), write([*good, {"text": "c", **bad}])), bad
        assert refuses(lambda p: load_rows(p, LABELS, unlabelled=True), write(more)), "no labels at all"
        for bad in (
            [*good, {"text": "c", "label": "other"}],
            [*good, {"text": " ", "label": LABELS[0]}],
            [*good, {"label": LABELS[0]}],
            good[:1],
        ):
            assert refuses(load_rows, write(bad), LABELS), bad
        path.write_text("decision: {labels: [no, yes], positive: yes}\n", encoding="utf-8")
        assert refuses(load_rules, path), "unquoted yes and no"
    assert refuses(check_splits, {"train": good, "validation": good[:1], "test": []})


def check_answers_become_targets() -> None:
    rows = [{"text": "a", "label": name} for name in LABELS] + [{"text": "b", "probability": 0.7}]
    assert [chance(row, POSITIVE) for row in rows] == [*(float(name == POSITIVE) for name in LABELS), 0.7]
    assert [usable(row) for row in [*rows, {"text": "c"}]] == [True, True, True, False]
    logits = torch.tensor([[0.3, -1.2], [2.0, 0.5], [0.0, 0.0]])
    loss = torch.nn.functional.cross_entropy
    # A label gives the loss that its class index gives.
    for i in (0, 1):
        assert torch.isclose(
            loss(logits[[i]], targets([rows[i]], LABELS, POSITIVE)), loss(logits[[i]], torch.tensor([i]))
        )
    assert targets([rows[2]], LABELS, POSITIVE)[0, LABELS.index(POSITIVE)] == torch.tensor(0.7)
    assert torch.equal(targets(rows, LABELS[::-1], POSITIVE), targets(rows, LABELS, POSITIVE).flip(1))


class Words:
    """A tokenizer that needs no download."""

    def __call__(self, texts: list[str]) -> dict[str, list[list[str]]]:
        return {"input_ids": [text.split() for text in texts]}


def check_teacher() -> None:
    truth, scores = np.array([0, 1, 0, 1, 0], bool), np.array([0.1, 0.4, 0.3, 0.9, 0.2])
    assert best_cut(truth, scores) == 0.4
    assert best_cut(np.array([1, 1, 0], bool), np.array([0.9, 0.5, 0.5])) == 0.5
    assert moved(0.4, 0.4) == 0.5
    assert 0 < moved(0.0, 0.4) < moved(0.3, 0.4) < 0.5 < moved(1.0, 0.4) < 1

    rows = {
        "train": [{"text": text} for text in ("Known ", "new", "new", "NEW", "in  test", "one too many words")],
        "validation": [{"text": "known", "label": LABELS[0]}],
        "test": [{"text": "in test", "label": LABELS[0]}],
    }
    assert texts_to_ask(rows, 3, Words()) == (["new"], 4, 1)


def check_answers_keep_their_class() -> None:
    [negative] = set(LABELS) - {POSITIVE}
    train = [{"text": "yes", "label": POSITIVE}, {"text": "no", "label": negative}]
    train += [{"text": "at the cut"}, {"text": "just below"}]
    answers = {"yes": 0.4, "no": 0.1, "at the cut": 0.4, "just below": 0.3999999}
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        kept, out = Path(folder) / "clef-answers.jsonl", Path(folder) / "out"
        lines = [{"teacher": RULES["teacher"], "text": text, "probability": p} for text, p in answers.items()]
        kept.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        for name in ("validation", "test"):
            (Path(folder) / f"{name}.jsonl").touch()
        for yes_or_no in (True, False):
            label({"train": train}, RULES, Words(), kept, out, yes_or_no=yes_or_no)
            written = load_rows(out / "train.jsonl", LABELS, unlabelled=True)
            assert [chance(row, POSITIVE) >= 0.5 for row in written] == [True, False, True, False]


def check_hidden_labels() -> None:
    rows = [{"text": str(i), "label": LABELS[i % 2], "types": []} for i in range(100)]
    hidden = hide_labels(rows, 30, 13)
    assert hidden[:30] == random.Random(13).sample(rows, 30), "recipe.py --train-rows 30 draws the same rows"
    assert all(row.keys() == {"text"} for row in hidden[30:])
    assert sorted(int(row["text"]) for row in hidden) == list(range(100))


def check_threshold() -> None:
    truth = np.array([1, 1, 0, 1, 0], bool)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert choose_threshold(truth, scores, 1.0) == 0.8
    assert choose_threshold(truth, scores, 0.75) == 0.6
    assert choose_threshold(~truth, scores, 0.95) is None
    # Two rows share the score 0.8 and only one is positive, so no cut there is precise.
    assert choose_threshold(np.array([1, 1, 0], bool), np.array([0.9, 0.8, 0.8]), 1.0) == 0.9
    at = measure(truth, scores, 0.6)
    assert (at["flagged"], at["precision"], at["recall"]) == (4, 0.75, 1.0)
    never = measure(truth, scores, None)
    assert (never["flagged"], never["precision"], never["recall"]) == (0, None, 0.0)


def check_report_prints_losses() -> None:
    truth = np.array([1, 1, 0, 0], bool)
    rows = [{"text": str(i), "label": LABELS[0], "types": ["x"] if hit else []} for i, hit in enumerate(truth)]
    rules = {**RULES, "decision": {**RULES["decision"], "precision": 0.95}}
    better, worse = np.array([0.9, 0.8, 0.2, 0.1]), np.array([0.9, 0.1, 0.8, 0.2])

    def report(ours: np.ndarray, theirs: np.ndarray) -> list[str]:
        scores = {
            arm: dict.fromkeys(("validation", "test"), s) for arm, s in (("tf-idf", theirs), ("fine-tuned", ours))
        }
        result = compare(dict.fromkeys(SPLITS, rows), dict.fromkeys(SPLITS, truth), scores, rules)
        return losses({**result, "training_seconds": {"tf-idf": 1.0, "fine-tuned": 100.0}})

    lost = report(worse, better)
    for part in ("average precision", "recall", "x: flags 1 of 2, TF-IDF 2", "single rows: 1", "training time"):
        assert any(part in line for line in lost), (part, lost)
    result = compare(
        dict.fromkeys(SPLITS, rows),
        dict.fromkeys(SPLITS, truth),
        {arm: dict.fromkeys(("validation", "test"), better) for arm in ("tf-idf", "fine-tuned")},
        rules,
    )
    for interval, verdict in (((-0.4, -0.2), "is below 0"), ((-0.1, 0.2), "includes 0")):
        settled = {
            **result,
            "average_precision_difference_95": interval,
            "training_seconds": {"tf-idf": 1.0, "fine-tuned": 2.0},
        }
        assert losses(settled)[0].endswith(verdict)
    assert not any(line.startswith(("recall", "x:", "single rows")) for line in report(better, worse))


def check_fingerprint() -> None:
    rows = [{"text": "a", "label": LABELS[0]}, {"text": "b", "label": LABELS[1]}]
    assert fingerprint(rows) == fingerprint([{**row, "types": []} for row in rows])
    assert fingerprint(rows) != fingerprint(rows[::-1])
    assert fingerprint(rows) != fingerprint([rows[0], {**rows[1], "label": LABELS[0]}])


def check_tfidf_learns() -> None:
    texts = [
        "we may end the service at any time",
        "you can write to support",
        "we may end your account",
        "support is free",
    ]
    rows = [{"text": text} for text in texts]
    truth = np.array([1, 0, 1, 0], bool)
    model = fit_tfidf({"train": rows, "validation": rows}, {"train": truth, "validation": truth}, [1.0])
    assert ((model.predict_proba(texts)[:, 1] > 0.5) == truth).all()


def check_server_config() -> None:
    config = server_config(RULES)
    loadtime = config["profiles"]["default"]["adapter_options"]["loadtime"]
    assert list(loadtime["labels"]) == LABELS
    assert list(loadtime["labels"].values()) == [0, 1]
    assert config["max_sequence_length"] == RULES["model"]["max_length"]


def check_data() -> bool:
    if not (HERE / "data").is_dir():
        return False
    rows = {name: load_rows(HERE / "data" / f"{name}.jsonl", LABELS, unlabelled=name == "train") for name in SPLITS}
    check_splits({**rows, "train": [row for row in rows["train"] if usable(row)]})
    return True


def main() -> None:
    check_long_texts_are_refused()
    check_rows_are_refused()
    check_answers_become_targets()
    check_teacher()
    check_answers_keep_their_class()
    check_hidden_labels()
    check_threshold()
    check_report_prints_losses()
    check_fingerprint()
    check_tfidf_learns()
    check_server_config()
    print("ok" if check_data() else "ok (data/ is not there yet: run make_data.py)")


if __name__ == "__main__":
    main()
