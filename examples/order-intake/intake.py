"""Turn an order sent over chat (a voice note, a photo or a text) into catalog order lines with SIE.

    uv run --frozen python intake.py --samples    # or --text "...", --voice FILE, --photo FILE

Whisper transcribes a voice note and LightOnOCR reads a photo. GLiNER finds the product and the
quantity in each segment of the text, bge-m3 picks catalog candidates and Qwen3 Reranker picks one.
The client reads SIE_BASE_URL, or SIE_API_KEY for SIE Serverless. SIE_OCR_BASE_URL, when set,
sends the photo step to a second server, as a laptop setup needs (see the README), with the key
in SIE_OCR_API_KEY.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sie_sdk import SIEClient

DATA = Path(__file__).resolve().parent / "data"

SPEECH = "openai/whisper-large-v3-turbo"
OCR = "lightonai/LightOnOCR-2-1B"
NER = "urchade/gliner_multi-v2.1"
EMBED = "BAAI/bge-m3"
RERANK = "Qwen/Qwen3-Reranker-0.6B"

LABELS = ["product"]
RERANK_INSTRUCTION = "Given a line from a customer's shop order, find the catalog product it asks for"
CANDIDATES = 5
WAIT = {"provision_timeout_s": 600}  # the first call to an idle model can wait for capacity

# Unit words as customers write them, in English, romanised Hindi, Devanagari and Tamil.
UNITS = {
    "kg": ("kg", "kgs", "kilo", "kilos", "kilogram", "kilograms", "किलो", "கிலோ"),
    "g": ("g", "gm", "gms", "gram", "grams", "ग्राम", "கிராம்"),
    "l": ("l", "ltr", "litre", "litres", "liter", "liters", "लीटर", "லிட்டர்"),
    "ml": ("ml",),
    "dozen": ("dozen", "dozens", "darjan", "दर्जन", "டஜன்"),
    "packet": ("packet", "packets", "pkt", "पैकेट", "பாக்கெட்"),
    "piece": ("piece", "pieces", "pc", "pcs"),
}
UNIT_OF = {word: unit for unit, words in UNITS.items() for word in words}
SMALLER = {"g": ("kg", 1000), "ml": ("l", 1000)}
ENGLISH_NUMBERS = {
    "half": 0.5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12,
}  # fmt: skip
HINDI_NUMBERS = {"ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "das": 10}
NUMBER_WORDS = ENGLISH_NUMBERS | HINDI_NUMBERS
_UNIT = "|".join(sorted(UNIT_OF, key=len, reverse=True))
# Digits and English number words count alone. A Hindi number word counts only before a unit,
# because "do" is also "give": "bhej do" ("send it") is no quantity. A leading decimal point is
# part of the number (".5 kg" is half a kilo), and digits right after a dot never start one.
# Digits joined by dots and commas are one number token, read whole or not at all: parse_quantity
# reads a decimal ("1.5", ".5") and thousands grouping, Western ("1,500.5") or Indian ("1,00,000"),
# and no other, so "1.5.5" is never read as its prefix "1.5".
QUANTITY = re.compile(
    rf"(?<![\w.,])(?:(\.?\d+(?:[.,]\d+)*|{'|'.join(ENGLISH_NUMBERS)})\s*({_UNIT})?|({'|'.join(HINDI_NUMBERS)})\s+({_UNIT}))(?!\w)",
    re.IGNORECASE,
)
# A word as written, Tamil and Devanagari vowel signs included, for telling a product word from a unit word.
WORD = re.compile(r"[^\s\d,.;:()\[\]{}\"!?]+")
NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?|\.\d+")
# Commas (not one between digits), colons, line breaks, sentence ends, list markers and the word
# "and" in three languages.
SEPARATORS = re.compile(r"(?<!\d),|,(?!\d)|[;:\n]|(?<!\d)\.(?!\d)|\s(?:and|aur|और|மற்றும்|&|\+)\s", re.I)


def parse_quantity(text: str) -> tuple[float | None, str | None]:
    """The first number in the text and the unit written after it, as (value, unit).

    A number token that is no decimal or thousands grouping ("2,5", "1.5.5") reads as no value.
    """
    match = QUANTITY.search(text)
    if not match:
        return None, None
    number, unit, word, word_unit = match.groups()
    number = (number or word).lower()
    if number in NUMBER_WORDS:
        value = NUMBER_WORDS[number]
    else:
        value = float(number.replace(",", "")) if NUMBER.fullmatch(number) else None
    unit = unit or word_unit
    return value, UNIT_OF[unit.lower()] if unit else None


def segments(text: str) -> list[str]:
    """Cut a message into the pieces that can each hold one order line."""
    parts = (part.strip(" \t-*•#|>") for part in SEPARATORS.split(text))
    return [part for part in parts if part]


def load_catalog(path: Path = DATA / "catalog.csv") -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["price"] = float(row["price"])
        unit = {"l": "litre"}.get(row["unit"], row["unit"])
        row["document"] = f"{row['name']}, sold by the {unit}. Also called: {row['local_names']}"
    return rows


class ReadError(Exception):
    """A step that SIE reported as failed for this message. It stops the run: an order with a step
    missing cannot be trusted, so no part of it is returned."""


def check(result: dict[str, Any], step: str) -> dict[str, Any]:
    """The result, or ReadError when the SDK reports a per-item error instead of raising."""
    if error := result.get("error"):
        raise ReadError(f"{step} failed: {error.get('code', 'error')}")
    return result


def read_message(client: SIEClient, ocr_client: SIEClient, kind: str, payload: str, ocr_model: str = OCR) -> str:
    """The message as text: a transcript, the text of a photo, or the text itself."""
    if kind == "text":
        return payload
    path = Path(payload)
    media = {"data": path.read_bytes(), "format": path.suffix.lstrip(".").lower().replace("jpg", "jpeg")}
    if kind == "voice":
        result = client.extract(SPEECH, {"audio": media}, instruction="Transcribe the audio verbatim.", **WAIT)
        return (check(result, "transcription").get("data") or {}).get("text", "").strip()
    result = check(ocr_client.extract(ocr_model, {"images": [media]}, **WAIT), "OCR")
    return "\n".join(entity["text"] for entity in result.get("entities", []))


def pair(products: list[dict[str, Any]], quantities: list[re.Match]) -> list[re.Match | None]:
    """The quantity of each product, each used once and never taken across another product.

    A quantity inside the product's own span comes first. Otherwise the segment's order decides:
    in "2 kg sugar 4 kg onions" a product takes the nearest quantity between it and the product
    before it, in "sugar 2 kg onions 4 kg" the nearest between it and the product after it. A
    product with none there gets None, and its line goes to review.
    """
    paired: list[re.Match | None] = [None] * len(products)
    free = list(quantities)
    for i, product in enumerate(products):
        inside = [q for q in free if product["start"] <= q.start() < product["end"]]
        if inside:
            paired[i] = inside[0]
            free.remove(inside[0])
    if not free or all(paired):
        return paired
    # The order is read against the first product still without a quantity: a quantity inside an
    # earlier product's span says nothing about where the others write theirs.
    first = next(product for i, product in enumerate(products) if paired[i] is None)
    before = free[0].start() < first["start"]
    for i, product in enumerate(products):
        if paired[i] is not None:
            continue
        if before:
            low, high = (products[i - 1]["end"] if i else 0), product["start"]
        else:
            low, high = product["end"], (products[i + 1]["start"] if i + 1 < len(products) else math.inf)
        side = [q for q in free if low <= q.start() < high]
        if side:
            paired[i] = side[-1] if before else side[0]
            free.remove(paired[i])
    return paired


def read_quantity(
    part: str, match: re.Match, product: dict[str, Any], products: list[dict[str, Any]]
) -> tuple[float | None, str | None, str | None]:
    """The value and unit of `product`'s quantity, and the word after a bare number when its span holds it.

    A word after a bare number that is no product is a unit this example does not know, such as
    "bags": it is returned as written, never as the catalog's. The product's own span can take that
    word in too ("bags basmati chawal"), so a word inside it is returned for order_line to check. A
    word of another product's span ("sugar 2 onions") names that product, so the unit stays missing.
    Punctuation before the word does not hide it: "2 (bags) basmati chawal" holds "bags" too. The
    word is read whole, vowel signs included, and a unit word this example knows ("(kilo)") is its unit.
    """
    value, unit = parse_quantity(match.group(0))
    held = None
    if unit is None and (word := re.match(r"\W*[^\W\d]", part[match.end() :])):
        at = match.end() + word.end() - 1
        written = WORD.match(part, at).group(0)
        if product["start"] <= at < product["end"]:
            held = written
        elif not any(p["start"] <= at < p["end"] for p in products):
            unit = UNIT_OF.get(written.lower(), written)
    return value, unit, held


def mentions(client: SIEClient, parts: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """One candidate line per product found, and the segments that could not be read."""
    if not parts:
        return [], []
    results = client.extract(NER, [{"text": part} for part in parts], labels=LABELS, **WAIT)
    found, problems = [], []
    for part, result in zip(parts, results, strict=True):
        entities = check(result, f"entity extraction of {part!r}").get("entities", [])
        products = sorted((e for e in entities if e["label"] == "product"), key=lambda e: e["start"])
        # Quantities come from the parser, not GLiNER, so a number word GLiNER skips is still seen.
        quantities = list(QUANTITY.finditer(part))
        problems += [
            f"{q.group(0)!r} in {part!r} is not a number this example reads"
            for q in quantities
            if parse_quantity(q.group(0))[0] is None
        ]
        if not products:
            # GLiNER found no product: a segment with a quantity is still an order line, and the
            # rest of the segment is the best guess at what it names. Its span is empty, so a word
            # after a bare number cannot pass as part of the product: "2 bags rice" goes to review.
            rest = QUANTITY.sub("", part).strip()
            if parse_quantity(part)[0] is None or not rest:
                continue
            if len(quantities) > 1:
                # One guessed product cannot hold several quantities: say so rather than drop them.
                problems.append(f"no product found in {part!r}, which has {len(quantities)} quantities")
            products = [{"text": rest, "start": 0, "end": 0}]
        paired = pair(products, quantities)
        if products[0]["end"]:  # a guessed product was already reported above
            # A quantity no product took points at a product GLiNER missed: report it, do not drop it.
            problems += [f"{q.group(0)!r} in {part!r} went to no product" for q in quantities if q not in paired]
        for product, quantity in zip(products, paired, strict=True):
            value, unit, held = read_quantity(part, quantity, product, products) if quantity else (None, None, None)
            # The reranker reads the whole segment, unless it names more than one product.
            query = part if len(products) == 1 else product["text"]
            found.append(
                {
                    "segment": part,
                    "mention": product["text"],
                    "query": query,
                    "quantity": value,
                    "unit": unit,
                    "word_after_quantity": held,
                }
            )
    return found, problems


def match(client: SIEClient, catalog: list[dict[str, Any]], found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The catalog product each mention names: embeddings pick candidates, the reranker picks one."""
    if not found:
        return []
    docs = [
        check(d, "catalog embedding") for d in client.encode(EMBED, [{"text": r["document"]} for r in catalog], **WAIT)
    ]
    queries = [check(q, "embedding") for q in client.encode(EMBED, [{"text": f["mention"]} for f in found], **WAIT)]
    doc_matrix = np.stack([np.asarray(d["dense"], dtype=np.float32) for d in docs])
    doc_matrix /= np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    matched = []
    for item, query in zip(found, queries, strict=True):
        vector = np.asarray(query["dense"], dtype=np.float32)
        top = np.argsort(-(doc_matrix @ (vector / np.linalg.norm(vector))))[:CANDIDATES]
        candidates = [{"id": catalog[i]["sku"], "text": catalog[i]["document"]} for i in top]
        ranked = client.score(RERANK, {"text": item["query"]}, candidates, instruction=RERANK_INSTRUCTION, **WAIT)
        best = ranked["scores"][0]
        matched.append({**item, "row": next(r for r in catalog if r["sku"] == best["item_id"]), "score": best["score"]})
    return matched


def order_line(item: dict[str, Any], min_score: float) -> dict[str, Any]:
    """A structured order line, or one marked for review with the reason."""
    row, quantity, unit = item["row"], item["quantity"], item["unit"]
    held = item.get("word_after_quantity")
    if unit is None and held and held.lower() not in WORD.findall(f"{row['name']} {row['local_names']}".lower()):
        # A word the catalog does not name this product by is no product word: "2 bags basmati chawal".
        unit = UNIT_OF.get(held.lower(), held)
    if quantity is not None and unit in SMALLER and SMALLER[unit][0] == row["unit"]:
        quantity, unit = quantity / SMALLER[unit][1], SMALLER[unit][0]
    line = {
        "said": item["segment"],
        "sku": row["sku"],
        "product": row["name"],
        "quantity": quantity,
        "unit": unit or (row["unit"] if quantity is not None else None),  # only a missing unit is the catalog's
        "score": round(float(item["score"]), 3),
    }
    if item["score"] < min_score:
        line["review"] = "no catalog product is a confident match"
    elif quantity is None:
        line["review"] = "no quantity given"
    elif unit is not None and unit not in UNITS:
        line["review"] = f"unit {unit!r} not recognised"
    elif unit not in (None, row["unit"]):
        line["review"] = f"ordered in {unit}, sold by {row['unit']}"
    else:
        line["amount"] = round(quantity * row["price"], 2)
    return line


def intake(
    client: SIEClient, ocr_client: SIEClient, kind: str, payload: str, min_score: float, ocr_model: str = OCR
) -> dict[str, Any]:
    text = read_message(client, ocr_client, kind, payload, ocr_model)
    found, problems = mentions(client, segments(text))
    lines = [order_line(item, min_score) for item in match(client, load_catalog(), found)]
    if not lines and not problems:
        # An empty transcript or photo, or a message naming nothing, is no empty order that succeeded.
        read = "no order line was found in" if text.strip() else "no text was read from"
        problems = [f"{read} the {kind} message"]
    order = {
        "kind": kind,
        "text": text,
        "lines": lines,
        "total": round(sum(line.get("amount", 0) for line in lines), 2),
    }
    return {**order, "review": problems} if problems else order


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="an order as typed in a chat")
    source.add_argument("--voice", help="a voice note (wav, mp3, ogg or m4a)")
    source.add_argument("--photo", help="a photo of a handwritten list or a bill (png or jpeg)")
    source.add_argument("--samples", action="store_true", help="every sample message in data/")
    parser.add_argument("--min-score", type=float, default=0.5, help="lowest reranker score accepted")
    parser.add_argument("--ocr-model", default=OCR, help="OCR model id, with a profile suffix if the server needs one")
    args = parser.parse_args(argv)

    if args.samples:
        texts = json.loads((DATA / "messages.json").read_text(encoding="utf-8"))
        jobs = [("voice", str(DATA / "voice-note.wav")), ("photo", str(DATA / "handwritten-order.png"))]
        jobs += [("text", message["text"]) for message in texts]
    else:
        kind = "text" if args.text is not None else "voice" if args.voice else "photo"
        jobs = [(kind, args.text if args.text is not None else args.voice or args.photo)]
    try:
        client = SIEClient(timeout_s=900)
        ocr_url = os.environ.get("SIE_OCR_BASE_URL", "").strip()
        ocr_key = os.environ.get("SIE_OCR_API_KEY", "").strip() or None
        ocr_client = SIEClient(ocr_url, api_key=ocr_key, timeout_s=900) if ocr_url else client
        for kind, payload in jobs:
            order = intake(client, ocr_client, kind, payload, args.min_score, args.ocr_model)
            print(json.dumps(order, ensure_ascii=False, indent=2))
    except ReadError as exc:  # its text is the step, the segment and the error code, never the SDK's message
        print(f"Failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - SDK error text can carry request context; print only its kind.
        print(f"Failed: {type(exc).__name__} {getattr(exc, 'status_code', '')}".rstrip(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
