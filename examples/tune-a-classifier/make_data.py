"""Download UNFAIR-ToS and write it as the three JSONL files recipe.py reads.

    uv run make_data.py

UNFAIR-ToS (LexGLUE, CC BY 4.0) holds sentences from the Terms of Service of 50
online platforms, each labelled by lawyers with zero or more of eight kinds of
unfair term. Here a sentence is `unfair` when it has at least one. The kinds are
kept in `types`, which only the report reads.

To use your own examples, write train.jsonl, validation.jsonl and test.jsonl
yourself, one object per line with `text` and `label`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent
REPO = "coastalcph/lex_glue"
REVISION = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"
# In the order of the dataset's class ids.
TYPES = (
    "limitation of liability",
    "unilateral termination",
    "unilateral change",
    "content removal",
    "contract by using",
    "choice of law",
    "jurisdiction",
    "arbitration",
)


def read_split(split: str) -> list[dict[str, Any]]:
    path = hf_hub_download(REPO, f"unfair_tos/{split}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
    return [
        {
            "text": row["text"].strip(),
            "label": "unfair" if row["labels"] else "fair",
            "types": [TYPES[index] for index in row["labels"]],
        }
        for row in pq.read_table(path).to_pylist()
    ]


def without_texts_of(rows: list[dict[str, Any]], *others: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the rows whose text is also in one of the other splits."""
    seen = {row["text"] for other in others for row in other}
    return [row for row in rows if row["text"] not in seen]


def main() -> None:
    train, validation, test = (read_split(split) for split in ("train", "validation", "test"))
    kept = {
        "train": without_texts_of(train, validation, test),
        "validation": without_texts_of(validation, test),
        "test": test,
    }
    dropped = {"train": len(train) - len(kept["train"]), "validation": len(validation) - len(kept["validation"])}
    (HERE / "data").mkdir(exist_ok=True)
    for name, rows in kept.items():
        lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
        (HERE / "data" / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
        unfair = sum(row["label"] == "unfair" for row in rows)
        note = f", {dropped[name]} dropped because a later split repeats their text" if name in dropped else ""
        print(f"{name:<10} {len(rows):>5} rows, {unfair} unfair{note}")


if __name__ == "__main__":
    main()
