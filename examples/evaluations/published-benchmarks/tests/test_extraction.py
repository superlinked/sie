import json
import unittest
from pathlib import Path

from test_classification import ClassificationCase

import score
from score import extraction_metrics, folder_revision, load_extraction, text_kind

FOLDER = Path(__file__).resolve().parent / "entities-tiny"
GAZETTEER = {"Ada Lovelace": "person", "London": "location", "Paris": "location", "France": "location"}
GOLD = {
    "Alan Turing": "person",
    "Manchester": "location",
    **GAZETTEER,
}
RECOMMENDATION = {
    "task": "named-entities",
    "basis": "ranked",
    "fast": {"model": "org/zero", "runtime_id": "org/zero", "profile": "default", "available": True},
}


class EntityClient:
    """A fake endpoint. org/tuned finds every entity; the others know only the gazetteer."""

    def __init__(self):
        self.calls = []
        self.recommended = []
        self.last_retry_count = 0
        self.last_model_revision = None

    def recommend(self, task):
        self.recommended.append(task)
        return RECOMMENDATION

    def get_model(self, model):
        return {"name": model, "outputs": ["json"], "loaded": True}

    def extract(self, model, items, **kwargs):
        self.calls.append((model, items, kwargs))
        (item,) = items
        known = GOLD if model == "org/tuned" else GAZETTEER
        entities = [
            {"text": span, "label": label, "score": 0.9, "start": item["text"].index(span), "end": None}
            for span, label in known.items()
            if span in item["text"]
        ]
        for entity in entities:
            entity["end"] = entity["start"] + len(entity["text"])
        # An image region has no offsets and is not a span of the text.
        entities.append({"text": "", "label": "location", "score": 0.5, "start": None, "end": None})
        return [{"id": item["id"], "entities": entities, "request": {"credits_debited": 2}}]


class EntityCase(ClassificationCase):
    def setUp(self):
        super().setUp()
        self.folder = self.directory / "my-entities"
        self.folder.mkdir()
        (self.folder / "entities.jsonl").write_bytes((FOLDER / "entities.jsonl").read_bytes())


class MetricsTest(unittest.TestCase):
    def test_micro_precision_recall_and_f1_over_exact_spans(self):
        gold = [[[0, 3, "person"], [5, 9, "location"]], [[0, 4, "location"]]]
        predicted = [[[0, 3, "person"], [5, 9, "person"]], [[0, 4, "location"], [6, 8, "location"]]]
        metrics = extraction_metrics(gold, predicted)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], round(2 / 3, 5))
        self.assertEqual(metrics["f1"], round(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3), 5))
        self.assertEqual(metrics["main_score"], metrics["f1"])

    def test_nothing_found_scores_zero(self):
        self.assertEqual(extraction_metrics([[[0, 1, "x"]]], [[]])["f1"], 0.0)


class ReadTest(EntityCase):
    def test_a_folder_of_entities_is_read_with_sorted_spans(self):
        self.assertEqual(text_kind(str(self.folder)), "own-data-extraction")
        rows = load_extraction(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(rows[1]["entities"], [[0, 5, "location"], [12, 18, "location"]])

    def test_a_line_separator_inside_a_text_stays_in_that_text(self):
        line = '{"text": "Paris\u2028Rome", "entities": [{"start": 6, "end": 10, "label": "location"}]}'
        (self.folder / "entities.jsonl").write_text(line + "\r\n", encoding="utf-8")
        rows = load_extraction(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(rows, [{"text": "Paris\u2028Rome", "entities": [[6, 10, "location"]]}])

    def test_a_span_outside_the_text_or_without_a_label_is_refused_before_any_request(self):
        for entity in (
            '{"start": 0, "end": 99, "label": "x"}',
            '{"start": 0, "end": 2}',
            '{"start": 2, "end": 2, "label": "x"}',
        ):
            with self.subTest(entity=entity):
                (self.folder / "entities.jsonl").write_text(f'{{"text": "short", "entities": [{entity}]}}\n')
                code, _, stderr, factory = self.compare(EntityClient())
                self.assertEqual(code, 2)
                self.assertIn("needs start < end inside the text and a label on every entity", stderr)
                factory.assert_not_called()

    def test_a_sample_without_any_entity_is_refused(self):
        (self.folder / "entities.jsonl").write_text('{"text": "nothing here", "entities": []}\n')
        code, _, stderr, _ = self.compare(EntityClient())
        self.assertEqual(code, 2)
        self.assertIn("names no entity", stderr)

    def test_run_py_quality_refuses_a_folder_of_entities(self):
        argv = ("quality", "--model", "org/zero", "--task", str(self.folder), "--output", "dense")
        code, _, stderr, _ = self.main(EntityClient(), *argv, "--items-per-request", "2")
        self.assertEqual(code, 2)
        self.assertIn("read by run.py compare only", stderr)


class CompareTest(EntityCase):
    def test_one_table_of_span_f1_for_the_pick_and_a_named_model(self):
        client = EntityClient()
        code, lines, _, _ = self.compare(client, "--model", "org/tuned")
        self.assertIsNone(code)
        self.assertEqual(client.recommended, ["named-entities"])
        table = self.table(lines)
        self.assertEqual(table[0], ["model", "f1", "p50", "ms", "credits"])
        # The gazetteer finds 4 of 6 spans and nothing wrong: precision 1, recall 2/3, F1 0.8.
        self.assertEqual(table[1][:2], ["org/zero", "0.80000"])
        self.assertEqual(table[2][:2], ["org/tuned", "1.00000"])
        self.assertEqual([row[-1] for row in table[1:]], ["6", "6"])
        self.assertEqual({tuple(call[2]["labels"]) for call in client.calls}, {("location", "person")})

    def test_the_result_records_spans_and_score_py_recomputes_them(self):
        _, lines, _, _ = self.compare(EntityClient())
        result_path = self.directory / next(line for line in lines if line.startswith("results/"))
        record = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(record["kind"], "own-data-extraction")
        self.assertEqual(record["dataset"]["labels"], ["location", "person"])
        self.assertEqual(
            record["predictions"][2],
            {"id": "2", "entities": [[0, 11, "person"], [22, 32, "location"]], "predicted": []},
        )
        _, rows, _ = score.rescore(result_path)
        self.assertEqual(rows, record["metrics"])
        self.assertEqual({row["name"] for row in rows}, {"precision", "recall", "f1", "main_score"})


if __name__ == "__main__":
    unittest.main()
