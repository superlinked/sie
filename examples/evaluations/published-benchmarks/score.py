"""Recompute a result's metrics from its predictions or requests file; print the deltas and any verdict."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import pytrec_eval
from datasets import Dataset, load_dataset

K_VALUES = (1, 3, 5, 10, 20, 100, 1000)
HF_DATASETS = {
    "mteb/SciFact": ("mteb/scifact", "d56462d0e63a25450459c4f213e49ffdb866f7f9"),
    "mteb/NFCorpus": ("mteb/nfcorpus", "ec0fa4fe99da2ff19ca1214b7966684033a58814"),
    "mteb/AskUbuntuDupQuestions": ("mteb/AskUbuntuDupQuestions", "c5691e3c48741d5f83b5cc8e630653d7a8cfc048"),
    "mteb/FiQA2018": ("mteb/fiqa", "27a168819829fe9bcd655c2df245fb19452e8e06"),
    "mteb/SCIDOCS": ("mteb/scidocs", "f8c2fcf00f625baaa80f62ec5bd9e1fff3b8ae88"),
    "mteb/CQADupstackPhysicsRetrieval": ("mteb/cqadupstack-physics", "79531abbd1fb92d06c6d6315a0cbbbf5bb247ea4"),
    "mteb/CosQA": ("CoIR-Retrieval/cosqa", "bc5efb7e9d437246ce393ed19d772e08e4a79535"),
    "mteb/StackOverflowQA": ("CoIR-Retrieval/stackoverflow-qa", "db8f169f3894c14a00251061f957b2063eef2bd5"),
    "mteb/LegalBenchConsumerContractsQA": (
        "mteb/legalbench_consumer_contracts_qa",
        "b23590301ec94e8087e2850b21d43d4956b1cca9",
    ),
    "mteb/MMarcoReranking": ("mteb/MMarcoReranking", "91c0f9d5cbd4cdc7ecd7039c5c2e57740cb62b00"),
    "mteb/T2Reranking": ("mteb/T2Reranking", "a34fe6bc0dff185af1228e49a0f6fb1de1565627"),
    "mteb/CMedQAv1-reranking": ("mteb/CMedQAv1-reranking", "f77f0345c9b6ac0a2447a3a71483d5b27393cb35"),
    "mteb/CMedQAv2-reranking": ("mteb/CMedQAv2-reranking", "01399b6956a4c6bf9edc5b6b90e176aeeb399686"),
    "mteb/NanoFiQA2018Retrieval": ("zeta-alpha-ai/NanoFiQA2018", "4163ba032953d5044a7a6244261413f609c14342"),
}
TASK_ALIASES = {
    "mteb/CMedQAv1Reranking": "mteb/CMedQAv1-reranking",
    "mteb/CMedQAv2Reranking": "mteb/CMedQAv2-reranking",
}
MAIN_SCORE = {
    "mteb/SciFact": "ndcg_at_10",
    "mteb/NFCorpus": "ndcg_at_10",
    "mteb/AskUbuntuDupQuestions": "map_at_1000",
    "mteb/FiQA2018": "ndcg_at_10",
    "mteb/SCIDOCS": "ndcg_at_10",
    "mteb/CQADupstackPhysicsRetrieval": "ndcg_at_10",
    "mteb/CosQA": "ndcg_at_10",
    "mteb/StackOverflowQA": "ndcg_at_10",
    "mteb/LegalBenchConsumerContractsQA": "ndcg_at_10",
    "mteb/MMarcoReranking": "map_at_1000",
    "mteb/T2Reranking": "map_at_1000",
    "mteb/CMedQAv1-reranking": "map_at_1000",
    "mteb/CMedQAv2-reranking": "map_at_1000",
    "mteb/NanoFiQA2018Retrieval": "ndcg_at_10",
}
ROLE_SPLITS = {
    "mteb/SciFact": {"corpus": "corpus", "queries": "queries"},
    "mteb/NFCorpus": {"corpus": "corpus", "queries": "queries"},
    "mteb/AskUbuntuDupQuestions": {"corpus": "test", "queries": "test"},
    "mteb/FiQA2018": {"corpus": "corpus", "queries": "queries"},
    "mteb/SCIDOCS": {"corpus": "corpus", "queries": "queries"},
    "mteb/CQADupstackPhysicsRetrieval": {"corpus": "corpus", "queries": "queries"},
    "mteb/CosQA": {"corpus": "corpus", "queries": "queries"},
    "mteb/StackOverflowQA": {"corpus": "corpus", "queries": "queries"},
    "mteb/LegalBenchConsumerContractsQA": {"corpus": "corpus", "queries": "queries"},
    "mteb/MMarcoReranking": {"corpus": "dev", "queries": "dev"},
    "mteb/T2Reranking": {"corpus": "dev", "queries": "dev"},
    "mteb/CMedQAv1-reranking": {"corpus": "test", "queries": "test"},
    "mteb/CMedQAv2-reranking": {"corpus": "test", "queries": "test"},
    "mteb/NanoFiQA2018Retrieval": {"corpus": "train", "queries": "train"},
}
EVAL_SPLITS = {
    "mteb/MMarcoReranking": "dev",
    "mteb/T2Reranking": "dev",
    "mteb/NanoFiQA2018Retrieval": "train",
}
DEFAULT_EVAL_SPLIT = "test"
QRELS_CONFIGS = {"mteb/NanoFiQA2018Retrieval": "qrels"}
DEFAULT_QRELS_CONFIG = "default"
IGNORE_IDENTICAL_IDS = frozenset({"mteb/FiQA2018"})
LOCAL_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
LOCAL_MAIN_SCORE = "ndcg_at_10"
CLASSIFICATION_FILE = "test.jsonl"
CLASSIFICATION_KIND = "own-data-classification"
EXTRACTION_FILE = "entities.jsonl"
EXTRACTION_KIND = "own-data-extraction"
OCR_FILE = "ocr.jsonl"
OCR_KIND = "own-data-ocr"
IMAGE_FORMATS = {
    ".png": ("png", b"\x89PNG\r\n\x1a\n"),
    ".jpg": ("jpeg", b"\xff\xd8\xff"),
    ".jpeg": ("jpeg", b"\xff\xd8\xff"),
}
# The word rule of examples/ocr-receipts-handwriting: Markdown and HTML around the words do not count against them.
# A table separator line is whitespace around one run of `-`, `:`, `|` and spaces. Its pattern stays within the line
# and no two of its repeats can take the same character, so a long run of whitespace is read in linear time.
OCR_SEPARATOR_LINE = r"(?m)^(?:[^\S\n]*[-:|](?: *[-:|])*|[^\S\n ]* )[^\S\n]*$"
OCR_MARKUP = (r"<[^>]+>", OCR_SEPARATOR_LINE, r"[|#*_`]|\$+")
OCR_WORD_EDGE = "\"'`()[]{}<>,;:!?"
QRELS_HEADER = ["query-id", "corpus-id", "score"]
METRIC_UNIT = "ratio"
AGGREGATION = "task_native"
SCORER_ID = "pytrec-eval"
SCORER_DISTRIBUTION = "pytrec-eval-terrier"
PERFORMANCE_MODE = "isolated_performance"
PERFORMANCE_METRICS = {
    "offered_requests_per_second": ("requests_per_second", "campaign_global"),
    "achieved_requests_per_second": ("requests_per_second", "common_window"),
    "eventual_achieved_requests_per_second": ("requests_per_second", "including_drain"),
    "in_window_success_rate": ("ratio", "campaign_global"),
    "in_window_retry_free_success_rate": ("ratio", "campaign_global"),
    "success_rate": ("ratio", "campaign_global"),
    "retry_free_success_rate": ("ratio", "campaign_global"),
    "scheduling_lag_p99_ms": ("milliseconds", "p99"),
    "latency_p50_ms": ("milliseconds", "p50"),
    "latency_p95_ms": ("milliseconds", "p95"),
    "latency_p99_ms": ("milliseconds", "p99"),
}
LATENCY_PERCENTILES = (50, 95, 99)
NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
PRIMARY_METRIC = "main_score"
BASELINE_METRICS = frozenset(
    {
        PRIMARY_METRIC,
        "accuracy",
        *(f"{family}_at_{k}" for family in ("ndcg", "map", "recall", "precision", "mrr") for k in K_VALUES),
    }
)
DEFAULT_MARGIN = 0.98
VERDICT_PASS = "PASS"
VERDICT_FAIL_REGRESSION = "FAIL (regression)"
VERDICT_FAIL_NO_OUTPUT = "FAIL (no-output)"
VERDICT_WARN_IMPROVEMENT = "WARN (suspicious-improvement)"
VERDICT_MEASUREMENT = "MEASUREMENT"

Qrels = dict[str, dict[str, int]]
Predictions = Mapping[str, Mapping[str, float]]
Rows = list[dict[str, Any]]


def parse_task_key(task_key: str) -> tuple[str, dict[str, str]]:
    task_name, _, query = task_key.partition("?")
    task_name = TASK_ALIASES.get(task_name, task_name)
    if task_name not in HF_DATASETS and not Path(task_name).is_dir():
        raise ValueError(
            f"unknown task {task_name!r}; known tasks: {', '.join(HF_DATASETS)}, or a folder in the BEIR layout"
        )
    pairs = parse_qsl(query, keep_blank_values=True)
    params = dict(pairs)
    if len(params) != len(pairs):
        raise ValueError(f"the task key {task_key!r} repeats a parameter")
    return task_name, params


def eval_split(task_name: str) -> str:
    return EVAL_SPLITS.get(task_name, DEFAULT_EVAL_SPLIT)


def is_local(task_name: str) -> bool:
    """A task name that parse_task_key accepted and that names no published dataset is a local folder."""
    return task_name not in HF_DATASETS


def text_kind(task_name: str) -> str | None:
    """The record kind of a folder of labelled texts, or None for a retrieval folder (one with corpus.jsonl)."""
    folder = Path(task_name)
    if (folder / LOCAL_FILES[0]).exists():
        return None
    if (folder / CLASSIFICATION_FILE).is_file():
        return CLASSIFICATION_KIND
    if (folder / EXTRACTION_FILE).is_file():
        return EXTRACTION_KIND
    if (folder / OCR_FILE).is_file():
        return OCR_KIND
    return None


def _ocr_rows(task_name: str, text: str) -> list[dict[str, str]]:
    folder = Path(task_name).resolve()
    path = Path(task_name) / OCR_FILE
    rows: list[dict[str, str]] = []
    for number, line in enumerate(_records(text), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        image, reference = (row.get("image"), row.get("text")) if isinstance(row, dict) else (None, None)
        if not image or not isinstance(image, str) or not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"{path} line {number} needs an image path and a non-empty text")
        if not (folder / image).resolve().is_relative_to(folder):
            raise ValueError(f"{path} line {number} needs an image inside the folder")
        if Path(image).suffix.lower() not in IMAGE_FORMATS:
            raise ValueError(f"{path} line {number} needs a .png, .jpg or .jpeg image")
        rows.append({"image": image, "text": reference})
    if not rows:
        raise ValueError(f"{path} names no image")
    return rows


def _folder_bytes(task_name: str) -> dict[str, bytes]:
    contents: dict[str, bytes] = {}
    files = {CLASSIFICATION_KIND: (CLASSIFICATION_FILE,), EXTRACTION_KIND: (EXTRACTION_FILE,), OCR_KIND: (OCR_FILE,)}
    kind = text_kind(task_name)
    for name in files.get(kind or "", LOCAL_FILES):
        path = Path(task_name) / name
        if not path.is_file():
            raise ValueError(f"{task_name} is not a folder in the BEIR layout: {name} is missing")
        contents[name] = path.read_bytes()
    if kind == OCR_KIND:
        for row in _ocr_rows(task_name, contents[OCR_FILE].decode("utf-8")):
            path = Path(task_name) / row["image"]
            if not path.is_file():
                raise ValueError(f"{task_name}: the image {row['image']} is missing")
            contents.setdefault(row["image"], path.read_bytes())
    return contents


def _revision(contents: Mapping[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, content in contents.items():
        digest.update(f"{name}\n{hashlib.sha256(content).hexdigest()}\n".encode())
    return digest.hexdigest()


def folder_revision(task_name: str) -> str:
    """SHA-256 over the folder's files, so a result names the exact data it scored."""
    return _revision(_folder_bytes(task_name))


def _checked_bytes(task_name: str, revision: str) -> dict[str, bytes]:
    """Read the folder once and check it against the revision, so a loader parses the bytes that were hashed."""
    contents = _folder_bytes(task_name)
    current = _revision(contents)
    if current != revision:
        raise ValueError(f"{task_name} changed since the run: its files hash to {current}, the run used {revision}")
    return contents


def _local_file(task_name: str, revision: str, name: str) -> tuple[Path, str]:
    return Path(task_name) / name, _checked_bytes(task_name, revision)[name].decode("utf-8")


def _records(text: str) -> list[str]:
    """Split at LF or CRLF only: JSON text may hold U+2028 and other characters `splitlines` breaks on."""
    return [line.removesuffix("\r") for line in text.split("\n")]


def _jsonl_by_id(path: Path, text: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(_records(text), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "_id" not in row or not isinstance(row.get("text"), str):
            raise ValueError(f"{path} line {number} needs an _id and a text string")
        if str(row["_id"]) in rows:
            raise ValueError(f"{path} line {number} repeats the _id {row['_id']}")
        rows[str(row["_id"])] = row
    return rows


def _local_qrels(path: Path, text: str) -> Qrels:
    qrels: Qrels = {}
    for number, line in enumerate(_records(text), start=1):
        fields = line.split("\t")
        if not line.strip() or (number == 1 and [field.strip() for field in fields] == QRELS_HEADER):
            continue
        if len(fields) != 3 or not fields[2].strip().lstrip("-").isdigit():
            raise ValueError(f"{path} line {number} must be query-id, corpus-id and an integer score, tab-separated")
        qrels.setdefault(fields[0], {})[fields[1]] = int(fields[2])
    return qrels


def load_classification(task_name: str, revision: str) -> list[dict[str, str]]:
    path, text = _local_file(task_name, revision, CLASSIFICATION_FILE)
    rows: list[dict[str, str]] = []
    for number, line in enumerate(_records(text), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        label = row.get("label") if isinstance(row, dict) else None
        if not label or not isinstance(label, str) or not isinstance(row.get("text"), str):
            raise ValueError(f"{path} line {number} needs a text and a non-empty label string")
        rows.append({"text": row["text"], "label": label})
    if len({row["label"] for row in rows}) < 2:
        raise ValueError(f"{path} needs texts of at least two labels")
    return rows


def _span(entity: Any, text: str) -> list[Any] | None:
    if not isinstance(entity, dict) or not entity.get("label") or not isinstance(entity["label"], str):
        return None
    start, end = entity.get("start"), entity.get("end")
    valid = all(isinstance(value, int) and not isinstance(value, bool) for value in (start, end))
    return [start, end, entity["label"]] if valid and 0 <= start < end <= len(text) else None


def load_extraction(task_name: str, revision: str) -> list[dict[str, Any]]:
    path, text = _local_file(task_name, revision, EXTRACTION_FILE)
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(_records(text), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        entities = row.get("entities") if isinstance(row, dict) else None
        if entities is None or not isinstance(entities, list) or not isinstance(row.get("text"), str):
            raise ValueError(f"{path} line {number} needs a text string and an entities list")
        spans = [_span(entity, row["text"]) for entity in entities]
        if None in spans:
            raise ValueError(f"{path} line {number} needs start < end inside the text and a label on every entity")
        rows.append({"text": row["text"], "entities": sorted(spans)})
    if not any(row["entities"] for row in rows):
        raise ValueError(f"{path} names no entity")
    return rows


def extraction_metrics(
    gold: Sequence[Sequence[Sequence[Any]]], predicted: Sequence[Sequence[Sequence[Any]]]
) -> dict[str, float]:
    """Micro precision, recall and F1 over exact spans: the same start, end and label."""
    if not gold or len(gold) != len(predicted):
        raise ValueError("extraction metrics need one prediction per labelled text")
    hits = found = expected = 0
    for spans, guesses in zip(gold, predicted, strict=True):
        wanted, got = {tuple(span) for span in spans}, {tuple(span) for span in guesses}
        hits, found, expected = hits + len(wanted & got), found + len(got), expected + len(wanted)
    precision, recall = hits / found if found else 0.0, hits / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "main_score": round(f1, 5),
    }


def load_ocr(task_name: str, revision: str) -> list[dict[str, Any]]:
    contents = _checked_bytes(task_name, revision)
    rows: list[dict[str, Any]] = []
    for row in _ocr_rows(task_name, contents[OCR_FILE].decode("utf-8")):
        image_format, signature = IMAGE_FORMATS[Path(row["image"]).suffix.lower()]
        if not contents[row["image"]].startswith(signature):
            raise ValueError(f"{task_name}: {row['image']} is not a {image_format.upper()} image")
        rows.append({"image": contents[row["image"]], "format": image_format, "text": row["text"]})
    return rows


def ocr_words(text: str, *, markup: bool) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    for pattern in OCR_MARKUP if markup else ():
        text = re.sub(pattern, " ", text)
    words = []
    for raw in text.split():
        word = raw.strip(OCR_WORD_EDGE)
        if word.endswith("."):
            word = word[:-1].strip(OCR_WORD_EDGE)
        if word:
            words.append(word)
    return words


def ocr_metrics(references: Sequence[str], outputs: Sequence[str]) -> dict[str, float]:
    """Exact-word recall over the sample: each reference word counts once when the output holds it."""
    if not references or len(references) != len(outputs):
        raise ValueError("OCR metrics need one output per image")
    expected = found = read = 0
    for reference, output in zip(references, outputs, strict=True):
        wanted, have = ocr_words(reference, markup=False), Counter(ocr_words(output, markup=True))
        expected, found = expected + len(wanted), found + have.total()
        for word in wanted:
            if have[word] > 0:
                have[word] -= 1
                read += 1
    recall, precision = read / expected if expected else 0.0, read / found if found else 0.0
    return {"word_recall": round(recall, 5), "word_precision": round(precision, 5), "main_score": round(recall, 5)}


def classification_metrics(labels: Sequence[str], predicted: Sequence[str | None]) -> dict[str, float]:
    """Accuracy and the macro F1 over the labels of the sample; no prediction counts as wrong."""
    if not labels or len(labels) != len(predicted):
        raise ValueError("classification metrics need one prediction per labelled text")
    f1s = []
    for label in sorted(set(labels)):
        hits = sum(gold == label and guess == label for gold, guess in zip(labels, predicted, strict=True))
        guessed, actual = sum(guess == label for guess in predicted), sum(gold == label for gold in labels)
        f1s.append(2 * hits / (guessed + actual) if guessed + actual else 0.0)
    accuracy = sum(gold == guess for gold, guess in zip(labels, predicted, strict=True)) / len(labels)
    return {"accuracy": round(accuracy, 5), "f1_macro": round(sum(f1s) / len(f1s), 5), "main_score": round(accuracy, 5)}


def scorer_version() -> str:
    return importlib.metadata.version(SCORER_DISTRIBUTION)


def _rows(task_name: str, config: str, split: str, revision: str) -> Dataset:
    rows = load_dataset(HF_DATASETS[task_name][0], config, split=split, revision=revision)
    if not isinstance(rows, Dataset):
        raise TypeError(f"{task_name} {config}/{split} did not load as a single split")
    return rows


def load_corpus(task_name: str, revision: str) -> dict[str, dict[str, str]]:
    if is_local(task_name):
        documents = _jsonl_by_id(*_local_file(task_name, revision, "corpus.jsonl"))
        return {doc_id: {"title": row.get("title") or "", "text": row["text"]} for doc_id, row in documents.items()}
    rows = _rows(task_name, "corpus", ROLE_SPLITS[task_name]["corpus"], revision)
    titles = rows["title"] if "title" in rows.column_names else [""] * len(rows)
    return {
        str(doc_id): {"title": title or "", "text": text or ""}
        for doc_id, title, text in zip(rows["_id"], titles, rows["text"], strict=True)
    }


def load_queries(task_name: str, revision: str) -> dict[str, str]:
    if is_local(task_name):
        queries = _jsonl_by_id(*_local_file(task_name, revision, "queries.jsonl"))
        return {query_id: row["text"] for query_id, row in queries.items()}
    rows = _rows(task_name, "queries", ROLE_SPLITS[task_name]["queries"], revision)
    return {str(query_id): text for query_id, text in zip(rows["_id"], rows["text"], strict=True)}


def load_qrels(task_name: str, revision: str, split: str | None = None) -> Qrels:
    if is_local(task_name):
        return _local_qrels(*_local_file(task_name, revision, "qrels/test.tsv"))
    config = QRELS_CONFIGS.get(task_name, DEFAULT_QRELS_CONFIG)
    rows = _rows(task_name, config, split or eval_split(task_name), revision)
    grades = rows["score"] if "score" in rows.column_names else [1] * len(rows)
    qrels: Qrels = {}
    for query_id, doc_id, grade in zip(rows["query-id"], rows["corpus-id"], grades, strict=True):
        qrels.setdefault(str(query_id), {})[str(doc_id)] = int(grade)
    return qrels


def load_top_ranked(task_name: str, revision: str, split: str | None = None) -> dict[str, list[str]]:
    rows = _rows(task_name, "top_ranked", split or eval_split(task_name), revision)
    return {
        str(query_id): [str(doc_id) for doc_id in doc_ids]
        for query_id, doc_ids in zip(rows["query-id"], rows["corpus-ids"], strict=True)
    }


def _per_query(predictions: Predictions, qrels: Qrels) -> dict[str, dict[str, float]]:
    ks = ",".join(str(k) for k in K_VALUES)
    measures = {f"map_cut.{ks}", f"ndcg_cut.{ks}", f"recall.{ks}", f"P.{ks}"}
    return pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(predictions)


def _mrr(predictions: Predictions, qrels: Qrels) -> dict[str, float]:
    k_max = max(K_VALUES)
    reciprocal_ranks: dict[int, list[float]] = {k: [] for k in K_VALUES}
    for query_id, doc_scores in predictions.items():
        hits = sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)[:k_max]
        relevant = {doc_id for doc_id, grade in qrels[query_id].items() if grade > 0}
        for k in K_VALUES:
            reciprocal_rank = 0.0
            for rank, (doc_id, _) in enumerate(hits[:k]):
                if doc_id in relevant:
                    reciprocal_rank = 1.0 / (rank + 1)
                    break
            reciprocal_ranks[k].append(reciprocal_rank)
    return {f"mrr_at_{k}": sum(ranks) / len(ranks) for k, ranks in reciprocal_ranks.items()}


def retrieval_metrics(predictions: Predictions, qrels: Qrels) -> dict[str, float]:
    if set(predictions) != set(qrels):
        raise ValueError("predictions must cover exactly the qrels queries")
    per_query = _per_query(predictions, qrels)
    count = len(per_query)
    metrics: dict[str, float] = {}
    for prefix, measure in (("ndcg", "ndcg_cut"), ("map", "map_cut"), ("recall", "recall"), ("precision", "P")):
        for k in K_VALUES:
            metrics[f"{prefix}_at_{k}"] = round(sum(s[f"{measure}_{k}"] for s in per_query.values()) / count, 5)
    metrics["accuracy"] = metrics["recall_at_1"]
    metrics.update(_mrr(predictions, qrels))
    return metrics


def task_metrics(predictions: Predictions, qrels: Qrels, task_name: str) -> dict[str, float]:
    if task_name in IGNORE_IDENTICAL_IDS:
        predictions = {
            query_id: {doc_id: value for doc_id, value in doc_scores.items() if doc_id != query_id}
            for query_id, doc_scores in predictions.items()
        }
    metrics = retrieval_metrics(predictions, qrels)
    metrics["main_score"] = metrics[MAIN_SCORE.get(task_name, LOCAL_MAIN_SCORE)]
    return metrics


def metric_rows(metrics: Mapping[str, float]) -> Rows:
    return [
        {"name": name, "unit": METRIC_UNIT, "aggregation": AGGREGATION, "value": value}
        for name, value in sorted(metrics.items())
    ]


def nanoseconds(seconds: float | Fraction) -> int:
    return int(Fraction(str(seconds)) * NS_PER_S)


def nearest_rank(values: Sequence[float], percent: int) -> float:
    if not values:
        raise ValueError("a percentile needs at least one value")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(Fraction(percent * len(ordered), 100)) - 1)]


def _retry_free(row: Mapping[str, Any]) -> bool:
    return row["attempt"] == 1 and row["client_retry_count"] == 0


def performance_metrics(rows: Sequence[Mapping[str, Any]], rate: float, duration_s: float) -> dict[str, float]:
    count = len(rows)
    if count == 0:
        raise ValueError("performance metrics need at least one scheduled request")
    window_ns = nanoseconds(duration_s)
    successes = [row for row in rows if row["status"] == "success"]
    in_window = [row for row in successes if row["completed_offset_ns"] < window_ns]
    metrics = {
        "offered_requests_per_second": float(rate),
        "achieved_requests_per_second": len(in_window) / duration_s,
        "eventual_achieved_requests_per_second": len(successes) / duration_s,
        "in_window_success_rate": len(in_window) / count,
        "in_window_retry_free_success_rate": sum(_retry_free(row) for row in in_window) / count,
        "success_rate": len(successes) / count,
        "retry_free_success_rate": sum(_retry_free(row) for row in successes) / count,
        "scheduling_lag_p99_ms": nearest_rank([row["scheduling_lag_ms"] for row in rows], 99),
    }
    if successes:
        latencies = [(row["completed_offset_ns"] - row["actual_send_offset_ns"]) / NS_PER_MS for row in successes]
        for percent in LATENCY_PERCENTILES:
            metrics[f"latency_p{percent}_ms"] = nearest_rank(latencies, percent)
    return metrics


def performance_metric_rows(metrics: Mapping[str, float]) -> Rows:
    return [
        {"name": name, "unit": unit, "aggregation": aggregation, "value": metrics[name]}
        for name, (unit, aggregation) in PERFORMANCE_METRICS.items()
        if name in metrics
    ]


def compare(rows: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]]) -> Rows:
    reference = {(row["name"], row["aggregation"]): row["value"] for row in reference_rows}
    comparison: Rows = []
    for row in rows:
        key = (row["name"], row["aggregation"])
        if key not in reference:
            continue
        comparison.append(
            {
                "name": row["name"],
                "aggregation": row["aggregation"],
                "reference_value": reference[key],
                "value": row["value"],
                "delta": round(row["value"] - reference[key], 5),
            }
        )
    return comparison


def format_rows(rows: Sequence[Mapping[str, Any]], comparison: Sequence[Mapping[str, Any]]) -> list[str]:
    matched = {(row["name"], row["aggregation"]): row for row in comparison}
    width = max([20, *(len(row["name"]) for row in rows)])
    lines = []
    for row in rows:
        line = f"{row['name']:<{width}} {row['value']:.5f}"
        entry = matched.get((row["name"], row["aggregation"]))
        if entry is not None:
            line += f"  reference {entry['reference_value']:.5f}  delta {entry['delta']:+.5f}"
        lines.append(line)
    return lines


def compute_verdict(
    metrics: Mapping[str, float],
    baseline: Mapping[str, Any] | None,
    *,
    limited: bool,
    margin: float = DEFAULT_MARGIN,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "metric": PRIMARY_METRIC if baseline is None else baseline["metric"],
        "current": None,
        "baseline": None,
        "delta_pct": None,
        "threshold_low": None,
        "threshold_high": None,
        "margin": margin,
    }
    compared = None if limited else baseline
    if compared is not None:
        out["baseline"] = compared["value"]
        out["threshold_low"] = compared["value"] * margin
        out["threshold_high"] = compared["value"] / margin
    if not metrics:
        return {"verdict": VERDICT_FAIL_NO_OUTPUT, "reason": "no_predictions", **out}
    current = out["current"] = metrics[out["metric"]]
    if compared is not None:
        out["delta_pct"] = (current - compared["value"]) / compared["value"] * 100.0
    if current == 0.0:
        return {"verdict": VERDICT_FAIL_NO_OUTPUT, "reason": "current_zero", **out}
    if baseline is None:
        return {"verdict": VERDICT_MEASUREMENT, "reason": "no_baseline", **out}
    if limited:
        return {"verdict": VERDICT_MEASUREMENT, "reason": "limited_run", **out}
    if current < out["threshold_low"]:
        return {"verdict": VERDICT_FAIL_REGRESSION, "reason": "below_margin", **out}
    if current > out["threshold_high"]:
        return {"verdict": VERDICT_WARN_IMPROVEMENT, "reason": "above_margin", **out}
    return {"verdict": VERDICT_PASS, "reason": "within_margin", **out}


def format_verdict(verdict: Mapping[str, Any], baseline: Mapping[str, Any] | None, command: str) -> list[str]:
    label, reason, metric = verdict["verdict"], verdict["reason"], verdict["metric"]
    if reason == "no_baseline":
        return [f"verdict: {label} no baseline"]
    if reason == "limited_run":
        return [f"verdict: {label} limited run, not compared with a full-dataset number"]
    current, value = verdict["current"], verdict["baseline"]
    band = f"{verdict['threshold_low']:.5f} to {verdict['threshold_high']:.5f}" if value is not None else ""
    source = baseline["source"] if baseline is not None else ""
    if reason == "no_predictions":
        lines = [f"verdict: {label} no predictions"]
    elif reason == "current_zero":
        lines = [f"verdict: {label} {metric} is exactly 0"]
    else:
        delta = f"{verdict['delta_pct']:+.2f}%"
        lines = [f"verdict: {label} {metric} {current:.5f} against {value:.5f} from {source} ({delta}, band {band})"]
    if label in {VERDICT_FAIL_REGRESSION, VERDICT_FAIL_NO_OUTPUT}:
        expected = f"{metric} above 0" if value is None else f"{metric} from {band}, {value:.5f} from {source}"
        got = "no predictions" if current is None else f"{metric} {current:.5f}"
        lines += [f"expected: {expected}", f"got: {got}", f"reproduce: {command}"]
    return lines


def recompute_verdict(record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if "baseline" not in record:
        return None
    _, params = parse_task_key(record["task_key"])
    return compute_verdict({row["name"]: row["value"] for row in rows}, record["baseline"], limited="limit" in params)


def scoped_qrels(qrels: Qrels, predictions: Predictions, params: Mapping[str, str]) -> Qrels:
    if "limit" not in params:
        return qrels
    return {query_id: qrels[query_id] for query_id in predictions if query_id in qrels}


def write_json(path: Path, payload: Any, *, compact: bool = False) -> None:
    text = json.dumps(payload, separators=(",", ":")) if compact else json.dumps(payload, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in _records(path.read_text(encoding="utf-8")) if line.strip()]


def _sibling(result_path: Path, record: Mapping[str, Any], key: str, label: str) -> Path:
    name = record["run"][key]
    if name is None:
        raise ValueError(f"{result_path} has no {label} file; its run did not complete")
    recorded = Path(name)
    for candidate in (recorded, result_path.parent / recorded.name):
        if candidate.is_file():
            return candidate
    message = f"{result_path} names the {label} file {recorded.name}, found neither at {recorded} nor beside the result"
    if key == "predictions_path":
        message += "; the quality run has to be repeated to re-derive its metrics"
    raise ValueError(message)


def _quality_rows(result_path: Path, record: Mapping[str, Any]) -> Rows:
    predictions_path = _sibling(result_path, record, "predictions_path", "predictions")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    task_name, params = parse_task_key(record["task_key"])
    dataset = record["dataset"]
    qrels = scoped_qrels(load_qrels(task_name, dataset["revision"], dataset["subset"]), predictions, params)
    return metric_rows(task_metrics(predictions, qrels, task_name))


def _performance_rows(result_path: Path, record: Mapping[str, Any]) -> Rows:
    requests = read_jsonl(_sibling(result_path, record, "requests_path", "requests"))
    level = record["schedule"]["levels"][0]
    return performance_metric_rows(performance_metrics(requests, level["rate"], level["duration_s"]))


def rescore(result_path: Path) -> tuple[dict[str, Any], Rows, Rows]:
    record = json.loads(result_path.read_text(encoding="utf-8"))
    own_data = {
        CLASSIFICATION_KIND: ("label", classification_metrics),
        EXTRACTION_KIND: ("entities", extraction_metrics),
        OCR_KIND: ("text", ocr_metrics),
    }
    if record.get("kind") in own_data:
        gold_key, metrics_of = own_data[record["kind"]]
        gold = [row[gold_key] for row in record["predictions"]]
        guesses = [row["predicted"] for row in record["predictions"]]
        return record, metric_rows(metrics_of(gold, guesses)), []
    if record.get("evaluation_mode") == PERFORMANCE_MODE:
        rows = _performance_rows(result_path, record)
    else:
        rows = _quality_rows(result_path, record)
    reference_rows = [
        {"name": row["name"], "aggregation": row["aggregation"], "value": row["reference_value"]}
        for row in record.get("comparison", [])
    ]
    return record, rows, compare(rows, reference_rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="A results/<id>-<utc>.json file written by run.py")
    parser.add_argument(
        "--write", action="store_true", help="Update metrics, comparison and verdict in the result file"
    )
    args = parser.parse_args(argv)
    try:
        record, rows, comparison = rescore(args.result)
    except ValueError as exc:
        parser.error(str(exc))
    for line in format_rows(rows, comparison):
        print(line)
    verdict = recompute_verdict(record, rows)
    if verdict is not None:
        for line in format_verdict(verdict, record["baseline"], record["run"]["command"]):
            print(line)
    if args.write:
        record["metrics"] = rows
        record["comparison"] = comparison
        if verdict is not None:
            record["verdict"] = verdict
        write_json(args.result, record)


if __name__ == "__main__":
    main()
