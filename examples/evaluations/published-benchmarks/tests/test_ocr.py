import json
import shutil
import time
import unittest
from pathlib import Path

from test_classification import ClassificationCase

import score
from score import folder_revision, load_ocr, ocr_metrics, ocr_words, text_kind

FOLDER = Path(__file__).resolve().parent / "ocr-tiny"
# What org/zero reads off each image: it drops a word of two of them and wraps one in Markdown.
MISREAD = {
    "receipt.png": "**TOTAL** 12.50",
    "note.png": "Call Ada at noon.",
    "label.png": "Fragile: this side",
}
RECOMMENDATION = {
    "task": "ocr",
    "basis": "curated",
    "fast": {"model": "org/zero", "runtime_id": "org/zero", "profile": "default", "available": True},
}


def transcripts():
    rows = [json.loads(line) for line in (FOLDER / "ocr.jsonl").read_text().splitlines()]
    return {(FOLDER / row["image"]).read_bytes(): (row["image"], row["text"]) for row in rows}


class ImageClient:
    """A fake endpoint. org/tuned answers in `data` with the exact text; the others answer in entities."""

    def __init__(self):
        self.calls = []
        self.recommended = []
        self.last_retry_count = 0
        self.last_model_revision = None
        self.known = transcripts()

    def recommend(self, task):
        self.recommended.append(task)
        return RECOMMENDATION

    def get_model(self, model):
        return {"name": model, "outputs": ["json"], "loaded": True}

    def extract(self, model, items, **kwargs):
        self.calls.append((model, items, kwargs))
        (item,) = items
        (image,) = item["images"]
        name, text = self.known[image["data"]]
        if model == "org/tuned":
            return [{"id": item["id"], "entities": [], "data": {"text": text}, "request": {"credits_debited": 3}}]
        entities = [{"text": MISREAD[name], "label": "markdown", "score": 1.0}]
        return [{"id": item["id"], "entities": entities, "request": {"credits_debited": 3}}]


class OcrCase(ClassificationCase):
    def setUp(self):
        super().setUp()
        self.folder = self.directory / "my-images"
        shutil.copytree(FOLDER, self.folder)


class MetricsTest(unittest.TestCase):
    def test_word_recall_reads_each_reference_word_once_through_markup(self):
        metrics = ocr_metrics(["TOTAL 12.50 EUR", "a a b"], ["| **TOTAL** | 12.50 |", "a b b"])
        # Read: TOTAL, 12.50, one a and b, of six reference words; four of the six output words are right.
        self.assertEqual(metrics["word_recall"], round(4 / 6, 5))
        self.assertEqual(metrics["word_precision"], round(4 / 5, 5))
        self.assertEqual(metrics["main_score"], metrics["word_recall"])

    def test_no_output_reads_no_word(self):
        self.assertEqual(ocr_metrics(["Call Ada."], [""])["word_recall"], 0.0)

    def test_a_table_separator_line_is_markup_and_a_line_with_words_is_not(self):
        output = "| a | b |\n|---|:--:|\n \t \n- : |\r\n| c - d |"
        self.assertEqual(ocr_words(output, markup=True), ["a", "b", "c", "-", "d"])

    def test_a_long_run_of_whitespace_before_a_word_is_read_promptly(self):
        for run in (" " * 4096, "\n" * 50_000):
            with self.subTest(run=repr(run[:1])):
                started = time.perf_counter()
                words = ocr_words(run + "X", markup=True)
                self.assertLess(time.perf_counter() - started, 1.0)
                self.assertEqual(words, ["X"])


class ReadTest(OcrCase):
    def test_a_folder_of_images_is_read_with_their_bytes(self):
        self.assertEqual(text_kind(str(self.folder)), "own-data-ocr")
        rows = load_ocr(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(rows[0]["text"], "TOTAL 12.50 EUR")
        self.assertEqual(rows[0]["format"], "png")
        self.assertEqual(rows[0]["image"], (self.folder / "receipt.png").read_bytes())

    def test_the_revision_covers_the_images(self):
        before = folder_revision(str(self.folder))
        (self.folder / "note.png").write_bytes((self.folder / "label.png").read_bytes())
        self.assertNotEqual(folder_revision(str(self.folder)), before)

    def test_a_bad_image_is_refused_before_any_request(self):
        (self.folder / "fake.png").write_bytes(b"GIF89a")
        for image, message in (
            ("../receipt.png", "an image inside the folder"),
            ("missing.png", "missing.png is missing"),
            ("receipt.gif", "a .png, .jpg or .jpeg image"),
            ("fake.png", "fake.png is not a PNG image"),
        ):
            with self.subTest(image=image):
                (self.folder / "ocr.jsonl").write_text(json.dumps({"image": image, "text": "x"}) + "\n")
                code, _, stderr, factory = self.compare(ImageClient())
                self.assertEqual(code, 2)
                self.assertIn(message, stderr)
                factory.assert_not_called()

    def test_a_row_without_a_reference_text_is_refused(self):
        (self.folder / "ocr.jsonl").write_text('{"image": "note.png", "text": " "}\n')
        code, _, stderr, _ = self.compare(ImageClient())
        self.assertEqual(code, 2)
        self.assertIn("needs an image path and a non-empty text", stderr)

    def test_run_py_quality_refuses_a_folder_of_images(self):
        argv = ("quality", "--model", "org/zero", "--task", str(self.folder), "--output", "dense")
        code, _, stderr, _ = self.main(ImageClient(), *argv, "--items-per-request", "2")
        self.assertEqual(code, 2)
        self.assertIn("read by run.py compare only", stderr)


class CompareTest(OcrCase):
    def test_one_table_of_word_recall_for_the_pick_and_a_named_model(self):
        client = ImageClient()
        code, lines, _, _ = self.compare(client, "--model", "org/tuned")
        self.assertIsNone(code)
        self.assertEqual(client.recommended, ["ocr"])
        table = self.table(lines)
        self.assertEqual(table[0], ["model", "word_recall", "p50", "ms", "credits"])
        # org/zero reads 9 of the 11 reference words.
        self.assertEqual(table[1][:2], ["org/zero", "0.81818"])
        self.assertEqual(table[2][:2], ["org/tuned", "1.00000"])
        self.assertEqual([row[-1] for row in table[1:]], ["9", "9"])
        _, items, kwargs = client.calls[0]
        self.assertEqual(items[0]["images"][0]["format"], "png")
        self.assertNotIn("text", items[0])
        self.assertIsNone(kwargs["labels"])

    def test_the_result_records_the_texts_and_score_py_recomputes_them(self):
        _, lines, _, _ = self.compare(ImageClient())
        result_path = self.directory / next(line for line in lines if line.startswith("results/"))
        record = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(record["kind"], "own-data-ocr")
        self.assertEqual(record["dataset"]["labels"], [])
        self.assertEqual(
            record["predictions"][0], {"id": "0", "text": "TOTAL 12.50 EUR", "predicted": "**TOTAL** 12.50"}
        )
        _, rows, _ = score.rescore(result_path)
        self.assertEqual(rows, record["metrics"])
        self.assertEqual({row["name"] for row in rows}, {"word_recall", "word_precision", "main_score"})


if __name__ == "__main__":
    unittest.main()
