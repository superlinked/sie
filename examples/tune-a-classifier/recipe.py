"""Train TF-IDF and a fine-tuned classifier on the same labels, compare them, and write a model SIE can serve.

    uv run recipe.py                     # every training row
    uv run recipe.py --train-rows 500    # what fewer labels buy

Both train on train.jsonl. The threshold and TF-IDF's regularization are chosen on
validation.jsonl. Every reported number is measured on test.jsonl, which nothing else
reads. The report also lists every comparison the fine-tuned model does not win.

A training row may hold `probability`, a model's chance of the positive class, instead of
`label`: see ask_clef.py. A training row with neither is left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).parent
ADAPTER = "sie_server.adapters.sequence_classification.adapter:SequenceClassificationAdapter"
SPLITS = ("train", "validation", "test")
BOOTSTRAPS = 2000

Rows = list[dict[str, Any]]


def load_rules(path: Path = HERE / "rules.yaml") -> dict[str, Any]:
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))
    labels = rules["decision"]["labels"]
    # YAML reads an unquoted yes or no as a boolean, which no row's label would match.
    if len(labels) != 2 or not all(isinstance(name, str) and name for name in labels) or labels[0] == labels[1]:
        raise ValueError("decision.labels must be two different names; quote yes, no, on and off")
    if rules["decision"]["positive"] not in labels:
        raise ValueError(f"decision.positive must be one of {labels}")
    return rules


def load_rows(path: Path, labels: list[str], *, unlabelled: bool = False) -> Rows:
    """A split's rows. With ``unlabelled``, a row may lack a label and hold a ``probability`` or nothing instead."""
    rows = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"{path.name}:{number}: text must be a non-empty string")
            label, chance = row.get("label"), row.get("probability")
            if chance is not None and (type(chance) not in (int, float) or not 0 <= chance <= 1 or label is not None):
                raise ValueError(f"{path.name}:{number}: probability must be between 0 and 1, in a row without a label")
            if label not in labels and not (unlabelled and label is None):
                raise ValueError(f"{path.name}:{number}: label {label!r} is not one of {labels}")
            rows.append(row)
    if {row["label"] for row in rows if row.get("label") is not None} != set(labels):
        raise ValueError(f"{path.name} needs rows of both labels, {labels}")
    return rows


def usable(row: dict[str, Any]) -> bool:
    return row.get("label") is not None or row.get("probability") is not None


def chance(row: dict[str, Any], positive: str) -> float:
    """What a row says about the positive class: 0 or 1 from a label, or its probability."""
    return float(row["probability"] if row.get("label") is None else row["label"] == positive)


def check_splits(rows: dict[str, Rows]) -> None:
    """Refuse a text that is in two splits: scoring it would measure memory."""
    texts = {name: {row["text"] for row in part} for name, part in rows.items()}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = len(texts[first] & texts[second])
        if shared:
            raise ValueError(f"{shared} texts are in both {first} and {second}; keep each text in one split")


def check_lengths(lengths: dict[str, list[int]], max_length: int) -> None:
    """Refuse texts longer than the window. SIE answers them with INPUT_TOO_LONG instead of cutting them."""
    longer = {name: sum(length > max_length for length in part) for name, part in lengths.items()}
    if any(longer.values()):
        longest = max(max(part) for part in lengths.values())
        raise ValueError(f"texts over model.max_length, {max_length} tokens: {longer}; the longest has {longest}")


def choose_threshold(truth: np.ndarray, scores: np.ndarray, precision: float) -> float | None:
    """The lowest score that flags rows with at least ``precision``, or None when no score does."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    # Rows with equal scores are flagged together, so only the last of them can be a cut.
    last_of_ties = np.append(ranked[1:] != ranked[:-1], True)
    reached = np.cumsum(truth[order]) / np.arange(1, len(ranked) + 1) >= precision
    cuts = np.flatnonzero(last_of_ties & reached)
    return float(ranked[cuts[-1]]) if len(cuts) else None


def flag(scores: np.ndarray, threshold: float | None) -> np.ndarray:
    return np.zeros(len(scores), bool) if threshold is None else scores >= threshold


def measure(truth: np.ndarray, scores: np.ndarray, threshold: float | None) -> dict[str, Any]:
    flagged = flag(scores, threshold)
    hits = int((flagged & truth).sum())
    return {
        "average_precision": float(average_precision_score(truth, scores)),
        "threshold": threshold,
        "flagged": int(flagged.sum()),
        "precision": hits / int(flagged.sum()) if flagged.any() else None,
        "recall": hits / int(truth.sum()),
    }


def difference_interval(truth: np.ndarray, ours: np.ndarray, theirs: np.ndarray, seed: int) -> list[float]:
    """95% interval of the average-precision difference, both arms resampled on the same test rows."""
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    while len(differences) < BOOTSTRAPS:
        pick = rng.integers(0, len(truth), len(truth))
        if truth[pick].any():
            ap = [average_precision_score(truth[pick], arm[pick]) for arm in (ours, theirs)]
            differences.append(ap[0] - ap[1])
    return [float(value) for value in np.percentile(differences, [2.5, 97.5])]


def fit_tfidf(rows: dict[str, Rows], truth: dict[str, np.ndarray], strengths: list[float]) -> Any:
    train, validation = ([row["text"] for row in rows[name]] for name in ("train", "validation"))
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    ).fit(train)
    train_features, validation_features = features.transform(train), features.transform(validation)
    models = [
        LogisticRegression(alpha=strength, class_weight="balanced", max_iter=2000).fit(train_features, truth["train"])
        for strength in strengths
    ]
    best = max(
        models,
        key=lambda m: average_precision_score(truth["validation"], m.predict_proba(validation_features)[:, 1]),
    )
    return make_pipeline(features, best)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def autocast(device: str) -> torch.autocast:
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


def tokenize(tokenizer: Any, texts: list[str], device: str) -> Any:
    return tokenizer(texts, padding=True, return_tensors="pt").to(device)


def targets(rows: Rows, labels: list[str], positive: str) -> torch.Tensor:
    """What the loss compares each row with: a probability for each class, in the order of ``labels``."""
    chances = torch.tensor([chance(row, positive) for row in rows])
    return torch.stack([chances if name == positive else 1 - chances for name in labels], dim=1)


def fine_tune(tokenizer: Any, rows: Rows, rules: dict[str, Any], device: str) -> Any:
    source, train, labels = rules["model"], rules["train"], rules["decision"]["labels"]
    torch.manual_seed(train["seed"])
    shuffle = random.Random(train["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        source["hf_id"],
        revision=source["revision"],
        # The served classes: SIE reads their names from the checkpoint's config.
        id2label=dict(enumerate(labels)),
        label2id={name: index for index, name in enumerate(labels)},
        problem_type="single_label_classification",
        attn_implementation="sdpa",
        reference_compile=False,
    ).to(device)
    # The two losses below round differently, and with few rows that can decide whether a run learns at all.
    # Rows with labels alone keep the one that the README's first tables were measured with.
    answered = any(row.get("label") is None for row in rows)
    size = train["batch_size"]
    steps = math.ceil(len(rows) / size) * train["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"], weight_decay=train["weight_decay"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * train["warmup"]), steps)
    model.train()
    for epoch in range(1, train["epochs"] + 1):
        shuffled = shuffle.sample(rows, len(rows))
        total = torch.zeros((), device=device)
        for start in range(0, len(shuffled), size):
            chunk = shuffled[start : start + size]
            batch = tokenize(tokenizer, [row["text"] for row in chunk], device)
            if answered:
                target = targets(chunk, labels, rules["decision"]["positive"]).to(device)
                with autocast(device):
                    logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), target)
            else:
                target = torch.tensor([labels.index(row["label"]) for row in chunk], device=device)
                with autocast(device):
                    loss = model(**batch, labels=target).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.detach() * len(chunk)
        print(f"  epoch {epoch} of {train['epochs']}, mean training loss {total.item() / len(rows):.4f}", flush=True)
    return model.eval()


def predict(model: Any, tokenizer: Any, texts: list[str], rules: dict[str, Any], device: str) -> np.ndarray:
    """Every text's probability of the positive class."""
    positive = rules["decision"]["labels"].index(rules["decision"]["positive"])
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = np.zeros(len(texts))
    for start in range(0, len(texts), 32):
        chunk = by_length[start : start + 32]
        batch = tokenize(tokenizer, [texts[i] for i in chunk], device)
        with torch.inference_mode(), autocast(device):
            logits = model(**batch).logits
        scores[chunk] = torch.softmax(logits.float(), dim=-1)[:, positive].cpu().numpy()
    return scores


def server_config(rules: dict[str, Any]) -> dict[str, Any]:
    """The SIE model config that serves the checkpoint mounted at /weights."""
    return {
        "sie_id": rules["served_model"],
        "weights_path": "/weights",
        "inputs": {"text": True},
        "tasks": {"extract": {}},
        "max_sequence_length": rules["model"]["max_length"],
        "profiles": {
            "default": {
                "max_batch_tokens": 16384,
                "adapter_path": ADAPTER,
                "adapter_options": {
                    # /v1/decisions checks a question against these before the model is loaded.
                    # The load fails when they differ from the checkpoint's own class names.
                    "loadtime": {"labels": {name: i for i, name in enumerate(rules["decision"]["labels"])}}
                },
            }
        },
    }


def flagged_by_type(rows: Rows, truth: np.ndarray, flagged: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Of the positive rows of each type, how many each arm flags. Empty when no row has `types`."""
    table = []
    for name in sorted({name for row in rows for name in row.get("types", ())}):
        of_type = np.array([name in row.get("types", ()) for row in rows]) & truth
        hits = {arm: int((flags & of_type).sum()) for arm, flags in flagged.items()}
        table.append({"type": name, "rows": int(of_type.sum()), **hits})
    return table


def compare(
    rows: dict[str, Rows],
    truth: dict[str, np.ndarray],
    scores: dict[str, dict[str, np.ndarray]],
    rules: dict[str, Any],
) -> dict[str, Any]:
    """The report. ``scores`` holds each arm's scores of the validation and the test rows."""
    test = truth["test"]
    thresholds = {
        arm: choose_threshold(truth["validation"], of["validation"], rules["decision"]["precision"])
        for arm, of in scores.items()
    }
    flagged = {arm: flag(of["test"], thresholds[arm]) for arm, of in scores.items()}
    right = {arm: flags == test for arm, flags in flagged.items()}
    texts = [row["text"] for row in rows["test"]]
    only = {
        arm: [texts[i] for i in np.flatnonzero(right[arm] & ~right[other])]
        for arm, other in (("tf-idf", "fine-tuned"), ("fine-tuned", "tf-idf"))
    }
    return {
        "rows": {name: {"all": len(part), "positive": int(truth[name].sum())} for name, part in rows.items()},
        "test": {arm: measure(test, of["test"], thresholds[arm]) for arm, of in scores.items()},
        "average_precision_difference_95": difference_interval(
            test, scores["fine-tuned"]["test"], scores["tf-idf"]["test"], rules["train"]["seed"]
        ),
        "flagged_by_type": flagged_by_type(rows["test"], test, flagged),
        "only_this_arm_is_right": only,
    }


def losses(report: dict[str, Any]) -> list[str]:
    """Every comparison that the fine-tuned model loses, ties or cannot settle."""
    ours, theirs = report["test"]["fine-tuned"], report["test"]["tf-idf"]
    found = []
    low, high = report["average_precision_difference_95"]
    if low <= 0:
        verdict = "is below 0" if high < 0 else "includes 0"
        found.append(f"average precision: the interval of the difference, {low:+.3f} to {high:+.3f}, {verdict}")
    for name in ("average_precision", "precision", "recall"):
        mine, other = ours[name], theirs[name]
        if mine is None or (other is not None and other >= mine):
            found.append(f"{name.replace('_', ' ')}: {number(mine)}, TF-IDF {number(other)}")
    for row in report["flagged_by_type"]:
        if row["tf-idf"] >= row["fine-tuned"]:
            found.append(f"{row['type']}: flags {row['fine-tuned']} of {row['rows']}, TF-IDF {row['tf-idf']}")
    missed = len(report["only_this_arm_is_right"]["tf-idf"])
    if missed:
        won = len(report["only_this_arm_is_right"]["fine-tuned"])
        found.append(f"single rows: {missed} that only TF-IDF decides correctly, against {won} the other way round")
    seconds = report["training_seconds"]
    if seconds["tf-idf"] <= seconds["fine-tuned"]:
        found.append(f"training time: {seconds['fine-tuned']:.0f} s, TF-IDF {seconds['tf-idf']:.0f} s without a GPU")
    return found


def fingerprint(rows: Rows) -> str:
    """Identifies the texts and labels in their order, so that scores are only compared with the rows they belong to."""
    return hashlib.sha256(json.dumps([[row["text"], row["label"]] for row in rows]).encode()).hexdigest()


def number(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def show(report: dict[str, Any], rules: dict[str, Any]) -> None:
    rows, decision = report["rows"]["test"], rules["decision"]
    print(f"\nTest set: {rows['all']} rows, {rows['positive']} {decision['positive']}. The threshold is the lowest")
    print(f"score with at least {decision['precision']:.0%} precision on the validation rows.\n")
    print(f"{'':<12}{'average precision':>19}{'precision':>11}{'recall':>8}{'training':>11}")
    for arm, of in report["test"].items():
        seconds = f"{report['training_seconds'][arm]:.1f} s"
        print(
            f"{arm:<12}{of['average_precision']:>19.3f}{number(of['precision']):>11}{of['recall']:>8.3f}{seconds:>11}"
        )
    low, high = report["average_precision_difference_95"]
    difference = report["test"]["fine-tuned"]["average_precision"] - report["test"]["tf-idf"]["average_precision"]
    print(f"\nAverage precision, fine-tuned minus TF-IDF: {difference:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
    if report["flagged_by_type"]:
        print(f"\n{'flagged, by type':<26}{'rows':>6}{'tf-idf':>8}{'fine-tuned':>12}")
        for row in report["flagged_by_type"]:
            print(f"{row['type']:<26}{row['rows']:>6}{row['tf-idf']:>8}{row['fine-tuned']:>12}")
    print("\nWhere the fine-tuned model does not win:")
    for line in losses(report):
        print(f"  - {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data", help="folder with the three .jsonl files")
    parser.add_argument("--train-rows", type=int, help="train on a random subset of this size")
    parser.add_argument("--seed", type=int, help="use this instead of train.seed")
    args = parser.parse_args()
    rules = load_rules()
    if args.seed is not None:
        rules["train"]["seed"] = args.seed
    decision = rules["decision"]
    rows = {
        name: load_rows(args.data / f"{name}.jsonl", decision["labels"], unlabelled=name == "train") for name in SPLITS
    }
    found, rows["train"] = len(rows["train"]), [row for row in rows["train"] if usable(row)]
    left_out = found - len(rows["train"])
    if left_out:
        print(f"Left out: {left_out} training rows without a label or a probability")
    check_splits(rows)
    source = rules["model"]
    tokenizer = AutoTokenizer.from_pretrained(source["hf_id"], revision=source["revision"])
    lengths = {
        name: [len(ids) for ids in tokenizer([row["text"] for row in part])["input_ids"]] for name, part in rows.items()
    }
    check_lengths(lengths, source["max_length"])
    if args.train_rows:
        rows["train"] = random.Random(rules["train"]["seed"]).sample(rows["train"], args.train_rows)
    # A probability counts as the class it favours, here and for TF-IDF. The fine-tuning learns the number itself.
    truth = {name: np.array([chance(row, decision["positive"]) >= 0.5 for row in part]) for name, part in rows.items()}
    print(f"Training on {len(rows['train'])} rows, {truth['train'].sum()} {decision['positive']}")
    answered = sum(row.get("label") is None for row in rows["train"])
    if answered:
        print(f"  {len(rows['train']) - answered} with a label, {answered} with a probability")

    start = time.perf_counter()
    tfidf = fit_tfidf(rows, truth, rules["tfidf"]["alpha"])
    seconds = {"tf-idf": time.perf_counter() - start}
    device = pick_device()
    print(f"Fine-tuning {source['hf_id']} on {device}")
    start = time.perf_counter()
    model = fine_tune(tokenizer, rows["train"], rules, device)
    seconds["fine-tuned"] = time.perf_counter() - start

    texts = {name: [row["text"] for row in rows[name]] for name in ("validation", "test")}
    scores = {
        "tf-idf": {name: tfidf.predict_proba(part)[:, 1] for name, part in texts.items()},
        "fine-tuned": {name: predict(model, tokenizer, part, rules, device) for name, part in texts.items()},
    }
    report = {"rules": rules, "device": device, "training_seconds": seconds, **compare(rows, truth, scores, rules)}
    labelled = len(rows["train"]) - answered
    report["rows"]["train"] |= {"with_label": labelled, "with_probability": answered, "left_out": left_out}
    show(report, rules)

    run = HERE / "runs" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # SIE serves the classifier in float16 on a GPU, so this is the checkpoint it needs.
    model.half().save_pretrained(run / "model")
    tokenizer.save_pretrained(run / "model")
    (run / "server.yaml").write_text(yaml.safe_dump(server_config(rules), sort_keys=False), encoding="utf-8")
    report["test_fingerprint"] = fingerprint(rows["test"])
    report["test_scores"] = scores["fine-tuned"]["test"].tolist()
    (run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote model/, server.yaml and report.json to runs/{run.name}")


if __name__ == "__main__":
    main()
