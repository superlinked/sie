"""Ask Clef Flash about the training rows that nobody labelled, so that recipe.py can learn from its answers.

    uv run ask_clef.py check    # does it know your rule? Compares it with your own labels
    uv run ask_clef.py label    # writes data-answered/, which recipe.py --data reads

The question is teacher.question in rules.yaml. SIE_BASE_URL (default http://127.0.0.1:8080)
and SIE_API_KEY select the server. Every answer is kept in clef-answers.jsonl next to the
rows, so a run that was stopped goes on where it was. test.jsonl is copied and never asked.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from openai import OpenAI, OpenAIError
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from recipe import HERE, Rows, check_lengths, check_splits, fit_tfidf, load_rows, load_rules, usable
from serve import wait_for_first_answer

FIRST_LOAD_TIMEOUT_S = 3600  # The first request makes the server download 19 GB of weights and load them.
PARALLEL = 32


def ask_one(client: OpenAI, teacher: dict[str, str], text: str) -> float:
    """The probability that the answer to the question about ``text`` is yes."""
    decision = client.decisions.create(
        model=teacher["model"],
        input=text,
        questions=[{"type": "predicate", "instructions": teacher["question"]}],
    )
    return decision.answers[0].probability


def ask(teacher: dict[str, str], texts: list[str], kept: Path) -> np.ndarray:
    """The probability of yes for each text, asking only about those that ``kept`` has no answer for."""
    known: dict[str, float] = {}
    if kept.exists():
        with kept.open(encoding="utf-8") as lines:
            for answer in map(json.loads, lines):
                if answer["teacher"] == teacher:
                    known[answer["text"]] = answer["probability"]
    missing = [text for text in dict.fromkeys(texts) if text not in known]
    if missing:
        base_url = os.environ.get("SIE_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
        key = os.environ.get("SIE_API_KEY", "local")
        with (
            OpenAI(base_url=f"{base_url}/v1", api_key=key, max_retries=8) as client,
            kept.open("a", encoding="utf-8", buffering=1) as out,  # a stopped run leaves whole lines
            ThreadPoolExecutor(PARALLEL) as pool,  # closed first: the requests still running are kept too
        ):
            writing = Lock()

            def no_answer(text: str, error: OpenAIError) -> SystemExit:
                return SystemExit(
                    f"{teacher['model']} at {base_url} did not answer: {error}\nThe text was {text[:200]!r}. The answers"
                    " so far are kept. If only this text fails, take it out of your file and start again."
                )

            def ask_and_keep(text: str) -> None:
                try:
                    probability = ask_one(client, teacher, text)
                except OpenAIError as error:
                    raise no_answer(text, error) from None
                with writing:
                    known[text] = probability
                    out.write(json.dumps({"teacher": teacher, "text": text, "probability": probability}) + "\n")

            print(f"Waiting for {teacher['model']} at {base_url}. The first start downloads its weights.", flush=True)
            once = client.with_options(max_retries=0)
            try:
                wait_for_first_answer(lambda: ask_one(once, teacher, missing[0]), FIRST_LOAD_TIMEOUT_S)
            except OpenAIError as error:
                raise no_answer(missing[0], error) from None
            start = time.monotonic()
            for done in range(0, len(missing), 1000):
                part = missing[done : done + 1000]
                for _ in pool.map(ask_and_keep, part):
                    pass
                seconds = time.monotonic() - start
                asked = done + len(part)
                print(f"  {asked} of {len(missing)} texts asked, {asked / max(seconds, 1):.0f} a second", flush=True)
    return np.array([known[text] for text in texts])


def best_cut(truth: np.ndarray, scores: np.ndarray) -> float:
    """The score from which on "yes" agrees best with the labels, by F1."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    f1 = 2 * np.cumsum(truth[order]) / (np.arange(1, len(ranked) + 1) + truth.sum())
    # Rows with equal scores get the same answer, so only the last of them can be a cut.
    f1[:-1][ranked[1:] == ranked[:-1]] = 0
    return float(ranked[np.argmax(f1)])


def log_odds(probability: float) -> float:
    inside = min(max(probability, 1e-6), 1 - 1e-6)
    return math.log(inside / (1 - inside))


def moved(probability: float, cut: float) -> float:
    """The probability with its log-odds moved so that ``cut`` becomes one half."""
    return 1 / (1 + math.exp(log_odds(cut) - log_odds(probability)))


def plain(text: str) -> str:
    """The text without the differences in case and blanks that make a copy look new."""
    return " ".join(text.casefold().split())


def texts_to_ask(rows: dict[str, Rows], max_length: int, tokenizer: Any) -> tuple[list[str], int, int]:
    """One of each training text without a label, and how many are left out as copies and as too long.

    A text that also has a label, or is in another split, is a copy.
    """
    texts = [row["text"] for row in rows["train"] if not usable(row)]
    seen = {plain(row["text"]) for part in rows.values() for row in part if usable(row)}
    first = {plain(text): text for text in reversed(texts)}
    new = [text for text in dict.fromkeys(texts) if first[plain(text)] == text and plain(text) not in seen]
    lengths = [len(ids) for ids in tokenizer(new)["input_ids"]] if new else []
    short = [text for text, length in zip(new, lengths, strict=True) if length <= max_length]
    return short, len(texts) - len(new), len(new) - len(short)


def check(rows: dict[str, Rows], rules: dict[str, Any], kept: Path) -> None:
    """Judge the teacher on the validation rows, next to TF-IDF trained on the labels alone."""
    positive = rules["decision"]["positive"]
    parts = {
        "train": [row for row in rows["train"] if row.get("label") is not None],
        "validation": rows["validation"],
    }
    truth = {name: np.array([row["label"] == positive for row in part]) for name, part in parts.items()}
    texts = {name: [row["text"] for row in part] for name, part in parts.items()}
    scores = ask(rules["teacher"], texts["train"] + texts["validation"], kept)
    cut = best_cut(truth["train"], scores[: len(texts["train"])])
    judged, right = scores[len(texts["train"]) :], truth["validation"]
    said = judged >= cut
    tfidf = fit_tfidf(parts, truth, rules["tfidf"]["alpha"]).predict_proba(texts["validation"])[:, 1]
    hits = (said & right).sum()
    mine, own = (average_precision_score(right, found) for found in (judged, tfidf))
    print(f"\n{rules['teacher']['model']} on {len(right)} validation rows, {right.sum()} {positive}. A probability of")
    print(f"at least {cut:.3f} counts as {positive}: that fits your {len(texts['train'])} training labels best.\n")
    print(f"  right when it says {positive}: {hits} of {said.sum()}, {hits / max(said.sum(), 1):.0%}")
    print(f"  finds: {hits} of {right.sum()}, {hits / right.sum():.0%}")
    print(f"  average precision: {mine:.3f}, against {own:.3f} of TF-IDF trained on your labels")


def label(
    rows: dict[str, Rows], rules: dict[str, Any], tokenizer: Any, kept: Path, out: Path, *, yes_or_no: bool
) -> None:
    decision, max_length = rules["decision"], rules["model"]["max_length"]
    texts, copies, long = texts_to_ask(rows, max_length, tokenizer)
    print(f"{len(texts)} texts without a label to ask about. Left out: {copies} copies of another text, and")
    print(f"{long} over model.max_length, {max_length} tokens")
    if not texts:
        raise SystemExit("There is no text to ask about")
    labelled = [row for row in rows["train"] if row.get("label") is not None]
    scores = ask(rules["teacher"], [row["text"] for row in labelled] + texts, kept)
    truth = np.array([row["label"] == decision["positive"] for row in labelled])
    cut = best_cut(truth, scores[: len(labelled)])
    chances = [moved(score, cut) for score in scores[len(labelled) :]]
    [negative] = set(decision["labels"]) - {decision["positive"]}
    answered: Rows = [
        {"text": text, "label": decision["positive"] if chance >= 0.5 else negative}
        if yes_or_no
        else {"text": text, "probability": round(chance, 6)}
        for text, chance in zip(texts, chances, strict=True)
    ]
    out.mkdir(exist_ok=True)
    for name in ("validation", "test"):
        shutil.copyfile(kept.parent / f"{name}.jsonl", out / f"{name}.jsonl")
    given = [row for row in rows["train"] if usable(row)]
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in given + answered]
    (out / "train.jsonl").write_text("".join(lines), encoding="utf-8")
    yes = sum(chance >= 0.5 for chance in chances)
    print(f"Wrote {out}: {len(given)} training rows as they were and {len(answered)} with an answer,")
    print(f"{yes} of these {decision['positive']}. Clef Flash's {cut:.3f}, which fits your labels best, is now 0.5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "label"))
    parser.add_argument("--data", type=Path, default=HERE / "data", help="folder with the three .jsonl files")
    parser.add_argument("--yes-or-no", action="store_true", help="label: write the class, not the probability")
    args = parser.parse_args()
    rules = load_rules()
    labels = rules["decision"]["labels"]
    rows = {
        name: load_rows(args.data / f"{name}.jsonl", labels, unlabelled=name == "train")
        for name in ("train", "validation", "test")
    }
    # What recipe.py would refuse after the answers is refused here, before them.
    given = {**rows, "train": [row for row in rows["train"] if usable(row)]}
    check_splits(given)
    source = rules["model"]
    tokenizer = AutoTokenizer.from_pretrained(source["hf_id"], revision=source["revision"])
    lengths = {
        name: [len(ids) for ids in tokenizer([row["text"] for row in part])["input_ids"]]
        for name, part in given.items()
    }
    check_lengths(lengths, source["max_length"])
    data = args.data.absolute()
    kept = data / "clef-answers.jsonl"
    if args.command == "check":
        check(rows, rules, kept)
    else:
        label(rows, rules, tokenizer, kept, data.with_name(f"{data.name}-answered"), yes_or_no=args.yes_or_no)


if __name__ == "__main__":
    main()
