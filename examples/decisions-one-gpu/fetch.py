"""Write a sample of public comments: data/earlier.jsonl to set the limits on, and data/new.jsonl to decide.

The comments are from Civil Comments (CC0 1.0). Some are hateful or violent.
"""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent
SIZES = {"earlier": 4000, "new": 500}


def main() -> None:
    parquet = hf_hub_download(
        "google/civil_comments",
        "data/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision="f2970eb3a55777454c94069077cc8d9b5866312d",
    )
    texts = sorted({text.strip() for text in pq.read_table(parquet, columns=["text"])["text"].to_pylist()} - {""})
    random.Random(0).shuffle(texts)
    (HERE / "data").mkdir(exist_ok=True)
    for name, size in SIZES.items():
        rows, texts = texts[:size], texts[size:]
        path = HERE / "data" / f"{name}.jsonl"
        path.write_text("".join(json.dumps({"text": text}) + "\n" for text in rows), encoding="utf-8")
        print(f"{len(rows)} comments in {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
