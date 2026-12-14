import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
import score
from score import classification_metrics, folder_revision, load_classification, text_kind

FOLDER = Path(__file__).resolve().parent / "classify-tiny"
LOCAL = "http://localhost:8080"
LABELS = ["billing", "refund", "shipping"]
KEYWORDS = {"charged": "billing", "invoice": "billing", "parcel": "shipping", "refund": "refund"}
RECOMMENDATION = {
    "task": "classify",
    "basis": "curated",
    "fast": {"model": "org/zero", "runtime_id": "org/zero", "profile": "default", "available": True},
    "best": {"model": "org/large", "runtime_id": "org/large", "profile": "default", "available": True},
}


class ExtractClient:
    """A fake endpoint. org/tuned knows every answer; the other models guess from keywords."""

    def __init__(self, *, loaded=("org/zero",), answers=None, fail_at=None, item_error=False):
        self.calls = []
        self.recommended = []
        self.loaded = set(loaded)
        self.answers = answers or {}
        self.fail_at = fail_at
        self.item_error = item_error
        self.last_retry_count = 0
        self.last_model_revision = None

    def recommend(self, task):
        self.recommended.append(task)
        return RECOMMENDATION

    def get_model(self, model):
        return {"name": model, "outputs": ["json"], "loaded": model in self.loaded}

    def extract(self, model, items, **kwargs):
        self.calls.append((model, items, kwargs))
        if self.fail_at == len(self.calls) - 1:
            raise RuntimeError("boom")
        (item,) = items
        if self.item_error:
            return [{"id": item["id"], "error": {"code": "INPUT_TOO_LONG", "message": "too long"}}]
        guess = self.answers.get(item["text"]) if model == "org/tuned" else None
        guess = guess or next((label for word, label in KEYWORDS.items() if word in item["text"].lower()), None)
        ranked = [{"label": label, "score": 0.9 if label == guess else 0.1} for label in kwargs["labels"]]
        return [
            {
                "id": item["id"],
                "classifications": ranked if guess else [],
                "request": {"credits_debited": 1},
            }
        ]


def answers():
    rows = [json.loads(line) for line in (FOLDER / "test.jsonl").read_text().splitlines()]
    return {row["text"]: row["label"] for row in rows}


class ClassificationCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.folder = self.directory / "my-labels"
        shutil.copytree(FOLDER, self.folder)

    def main(self, client, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        code = None
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(run, "SIEClient", return_value=contextlib.nullcontext(client)) as factory,
            contextlib.chdir(self.directory),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                run.main([*argv, "--endpoint", LOCAL])
            except SystemExit as caught:
                code = caught.code
        return code, stdout.getvalue().splitlines(), stderr.getvalue(), factory

    def compare(self, client, *flags):
        return self.main(client, "compare", "--task", str(self.folder), *flags)

    @staticmethod
    def table(lines):
        start = next(index for index, line in enumerate(lines) if line.startswith("model "))
        return [line.split() for line in lines[start:]]


class MetricsTest(unittest.TestCase):
    def test_accuracy_and_macro_f1_count_no_prediction_as_wrong(self):
        metrics = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", None])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["main_score"], 0.5)
        # a: precision 1/1, recall 1/2, F1 2/3. b: precision 1/2, recall 1/2, F1 1/2.
        self.assertEqual(metrics["f1_macro"], round((2 / 3 + 1 / 2) / 2, 5))

    def test_one_prediction_per_text(self):
        with self.assertRaises(ValueError):
            classification_metrics(["a", "b"], ["a"])


class ReadTest(ClassificationCase):
    def test_a_folder_of_labelled_texts_is_read_as_classification(self):
        self.assertEqual(text_kind(str(self.folder)), "own-data-classification")
        self.assertIsNone(text_kind(str(Path(__file__).resolve().parent / "beir-tiny")))
        rows = load_classification(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(rows[0], {"text": "I was charged twice this month", "label": "billing"})
        self.assertEqual(len(rows), 6)

    def test_a_line_separator_inside_a_text_stays_in_that_text(self):
        (self.folder / "test.jsonl").write_text(
            '{"text": "one\u2028two", "label": "a"}\r\n{"text": "three", "label": "b"}\n', encoding="utf-8"
        )
        rows = load_classification(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(rows, [{"text": "one\u2028two", "label": "a"}, {"text": "three", "label": "b"}])

    def test_a_line_without_a_label_is_refused_before_any_request(self):
        with (self.folder / "test.jsonl").open("a", encoding="utf-8") as texts:
            texts.write('{"text": "no label"}\n')
        code, _, stderr, factory = self.compare(ExtractClient())
        self.assertEqual(code, 2)
        self.assertIn("test.jsonl line 7 needs a text and a non-empty label string", stderr)
        factory.assert_not_called()

    def test_a_sample_of_one_label_is_refused(self):
        (self.folder / "test.jsonl").write_text('{"text": "a", "label": "x"}\n{"text": "b", "label": "x"}\n')
        code, _, stderr, _ = self.compare(ExtractClient())
        self.assertEqual(code, 2)
        self.assertIn("needs texts of at least two labels", stderr)

    def test_a_task_parameter_is_refused(self):
        code, _, stderr, factory = self.main(ExtractClient(), "compare", "--task", f"{self.folder}?limit=2")
        self.assertEqual(code, 2)
        self.assertIn("takes no task parameters", stderr)
        factory.assert_not_called()

    def test_run_py_quality_refuses_a_folder_of_labelled_texts(self):
        argv = ("quality", "--model", "org/zero", "--task", str(self.folder), "--output", "dense")
        code, _, stderr, factory = self.main(ExtractClient(), *argv, "--items-per-request", "2")
        self.assertEqual(code, 2)
        self.assertIn("read by run.py compare only", stderr)
        factory.assert_not_called()


class CompareTest(ClassificationCase):
    def test_one_table_puts_a_zero_shot_pick_beside_a_tuned_model(self):
        client = ExtractClient(answers=answers())
        code, lines, _, _ = self.compare(client, "--model", "org/tuned")
        self.assertIsNone(code)
        self.assertEqual(client.recommended, ["classify"])
        self.assertIn("recommend: fast org/zero", lines)
        self.assertIn("recommend: best org/large left out, not loaded now; name it with --model to wait for it", lines)
        table = self.table(lines)
        self.assertEqual(table[0], ["model", "accuracy", "p50", "ms", "credits"])
        # The keywords find 4 of 6 labels: "Please send my money back" and "The courier has not arrived" miss.
        self.assertEqual(table[1][:2], ["org/zero", "0.66667"])
        self.assertEqual(table[2][:2], ["org/tuned", "1.00000"])
        self.assertEqual([row[-1] for row in table[1:]], ["6", "6"])

    def test_each_text_is_one_request_with_every_label_and_only_the_first_waits(self):
        client = ExtractClient()
        self.compare(client)
        self.assertEqual(len(client.calls), 6)
        for index, (model, items, kwargs) in enumerate(client.calls):
            self.assertEqual(model, "org/zero")
            self.assertEqual(len(items), 1)
            self.assertEqual(kwargs["labels"], LABELS)
            self.assertEqual(kwargs["wait_for_capacity"], index == 0)

    def test_the_first_request_is_left_out_of_the_latency(self):
        ticks = iter(range(0, 10**9, 1_000_000))
        metered = run.MeteredClient(ExtractClient(), clock=lambda: next(ticks))
        rows = load_classification(str(self.folder), folder_revision(str(self.folder)))
        predicted, reasons = run.extract_texts(
            metered, "org/zero", rows, LABELS, run.TEXT_TASKS[score.CLASSIFICATION_KIND]
        )
        self.assertEqual(reasons, [])
        self.assertEqual(len(predicted), 6)
        self.assertEqual(len(metered.query_ms), 5)
        self.assertEqual(metered.credits, 6)

    def test_the_result_records_predictions_and_score_py_recomputes_them(self):
        _, lines, _, _ = self.compare(ExtractClient())
        result_path = self.directory / next(line for line in lines if line.startswith("results/"))
        record = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(record["kind"], "own-data-classification")
        self.assertEqual(record["dataset"]["revision"], folder_revision(str(FOLDER)))
        self.assertEqual(record["dataset"]["labels"], LABELS)
        self.assertEqual(record["predictions"][1], {"id": "1", "label": "shipping", "predicted": "shipping"})
        self.assertEqual(record["predictions"][2]["predicted"], None)
        _, rows, comparison = score.rescore(result_path)
        self.assertEqual(rows, record["metrics"])
        self.assertEqual(comparison, [])

    def test_a_failed_request_or_item_keeps_the_row_and_the_others_run(self):
        for client, reason in (
            (ExtractClient(fail_at=0), "invalid: org/zero: request failed: RuntimeError: boom"),
            (ExtractClient(item_error=True), "invalid: org/zero: text 0 failed: INPUT_TOO_LONG"),
        ):
            with self.subTest(reason=reason):
                code, lines, stderr, _ = self.compare(client)
                self.assertEqual(code, 1)
                self.assertEqual(self.table(lines)[1][:2], ["org/zero", "-"])
                self.assertIn(reason, stderr)

    def test_a_bare_id_and_its_default_profile_run_once(self):
        client = ExtractClient()
        _, lines, _, _ = self.compare(client, "--model", "org/zero:default", "--model", "org/tuned")
        self.assertEqual([row[0] for row in self.table(lines)[1:]], ["org/zero", "org/tuned"])


if __name__ == "__main__":
    unittest.main()
