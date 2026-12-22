import contextlib
import io
import json
import shutil
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sie_sdk import ServerError
from test_quality import clock, parse
from test_verdict import DenseClient

import run
from run import MeteredClient, load_quality_data, plan_quality, quality_command_line, run_quality
from score import folder_revision

FOLDER = Path(__file__).resolve().parent / "beir-tiny"
LOCAL = "http://localhost:8080"
RECOMMENDATION = {
    "task": "search",
    "basis": "ranked",
    "fast": {"model": "org/fast", "runtime_id": "org/fast", "profile": "default", "available": True},
    "best": {"model": "org/best", "runtime_id": "org/best", "profile": "default", "available": True},
}


class CompareClient(DenseClient):
    """A fake endpoint: dense vectors by text, one credit per item, and a recommendation."""

    def __init__(self, *, loaded=("org/fast", "org/best"), recommendation=RECOMMENDATION, credits=True, **kwargs):
        super().__init__(**kwargs)
        self.loaded = set(loaded)
        self.recommendation = recommendation
        self.credits = credits
        self.recommended = []

    def recommend(self, task):
        self.recommended.append(task)
        if isinstance(self.recommendation, Exception):
            raise self.recommendation
        return self.recommendation

    def get_model(self, model):
        return {"name": model, "outputs": ["dense"], "loaded": model in self.loaded}

    def encode(self, model, items, **kwargs):
        results = super().encode(model, items, **kwargs)
        if self.credits:
            for result in results:
                result["request"] = {"credits_debited": len(items)}
        return results

    def _encode_item(self, item, output_types):
        try:
            return super()._encode_item(item, output_types)
        except KeyError:
            seed = zlib.crc32(item["text"].encode())
            return {"id": item["id"], "dense": np.random.default_rng(seed).standard_normal(8).astype(np.float32)}


class CompareCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.folder = self.directory / "my-data"
        shutil.copytree(FOLDER, self.folder)

    def compare(self, client, *flags, task=None):
        argv = ["compare", "--task", str(task or self.folder), "--items-per-request", "2", *flags]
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

    def table(self, lines):
        start = next(index for index, line in enumerate(lines) if line.startswith("model "))
        return [line.split() for line in lines[start:]]


class TableTest(CompareCase):
    def test_one_table_for_the_loaded_picks_and_a_named_model(self):
        client = CompareClient(loaded=("org/fast",))
        code, lines, _, _ = self.compare(client, "--model", "org/mine")
        self.assertIsNone(code)
        self.assertIn("recommend: search, basis ranked", lines)
        self.assertIn("recommend: fast org/fast", lines)
        self.assertIn("recommend: best org/best left out, not loaded now; name it with --model to wait for it", lines)
        table = self.table(lines)
        self.assertEqual(table[0], ["model", "ndcg_at_10", "p50", "ms", "credits"])
        self.assertEqual([row[0] for row in table[1:]], ["org/fast", "org/mine"])
        # Per model: a readiness request of 2 documents, 5 documents and 3 queries, one credit each.
        self.assertEqual([row[-1] for row in table[1:]], ["10", "10"])
        self.assertEqual({call[1] for call in client.calls if call[0] == "encode"}, {"org/fast", "org/mine"})

    def test_quality_equals_the_quality_run_its_record_names(self):
        client = CompareClient(loaded=("org/fast",))
        _, lines, _, _ = self.compare(client)
        result = next(line for line in lines if line.startswith("results/"))
        record = json.loads((self.directory / result).read_text(encoding="utf-8"))
        flags = ("--model", "org/fast", "--task", str(self.folder), "--output", "dense", "--items-per-request", "2")
        plan = plan_quality(parse(*flags, "--endpoint", LOCAL))
        expected, _ = run_quality(
            plan, load_quality_data(plan), DenseClient(), results_dir=self.directory / "x", now=clock
        )
        self.assertEqual(record["metrics"], expected["metrics"])
        self.assertEqual(record["run"]["command"], quality_command_line(plan))
        self.assertEqual(self.table(lines)[1][1], f"{expected['verdict']['current']:.5f}")
        self.assertIn({"name": "query_items_per_request", "value": 1}, record["payload"]["parameters"])
        self.assertEqual(record["verdict"]["verdict"], "MEASUREMENT")

    def test_queries_go_one_per_request_and_documents_in_batches(self):
        client = CompareClient(loaded=("org/fast",))
        self.compare(client)
        queries = [call[2] for call in client.calls if call[0] == "encode" and call[3]["is_query"]]
        documents = [call[2] for call in client.calls if call[0] == "encode" and not call[3]["is_query"]]
        self.assertEqual([len(items) for items in queries], [1, 1, 1])
        self.assertEqual([len(items) for items in documents], [2, 2, 2, 1])

    def test_a_pick_named_again_runs_once(self):
        client = CompareClient()
        _, lines, _, _ = self.compare(client, "--model", "org/best")
        self.assertEqual([row[0] for row in self.table(lines)[1:]], ["org/fast", "org/best"])

    def test_a_bare_id_and_its_default_profile_are_one_model_in_first_seen_order(self):
        fast = {**RECOMMENDATION["fast"], "runtime_id": "org/fast:default"}
        client = CompareClient(recommendation={**RECOMMENDATION, "fast": fast})
        flags = ("--model", "org/mine", "--model", "org/fast", "--model", "org/best:default")
        code, lines, _, _ = self.compare(client, *flags)
        self.assertIsNone(code)
        self.assertEqual([row[0] for row in self.table(lines)[1:]], ["org/fast", "org/best", "org/mine"])
        self.assertEqual(len([line for line in lines if line.startswith("results/")]), 3)

    def test_no_recommendation_leaves_the_named_models(self):
        client = CompareClient(recommendation=RuntimeError("404 not found"))
        code, lines, _, _ = self.compare(client, "--model", "org/mine")
        self.assertIsNone(code)
        self.assertIn("recommend: none, RuntimeError: 404 not found", lines)
        self.assertEqual([row[0] for row in self.table(lines)[1:]], ["org/mine"])

    def test_nothing_to_compare_exits_1_with_the_reason(self):
        code, _, stderr, _ = self.compare(CompareClient(loaded=()))
        self.assertEqual(code, 1)
        self.assertIn("no model to compare", stderr)

    def test_credits_the_endpoint_does_not_report_print_a_dash(self):
        _, lines, _, _ = self.compare(CompareClient(credits=False))
        self.assertEqual([row[-1] for row in self.table(lines)[1:]], ["-", "-"])

    def test_a_failed_model_keeps_its_row_and_the_others_still_run(self):
        client = CompareClient(loaded=("org/fast",), fail_at=0)
        code, lines, stderr, _ = self.compare(client, "--model", "org/mine")
        self.assertIsNone(code)
        table = self.table(lines)
        self.assertEqual(table[1], ["org/fast", "-", "-", "-"])
        self.assertNotEqual(table[2][1], "-")
        self.assertIn("invalid: org/fast: readiness request failed", stderr)

    def test_a_pick_without_a_runtime_id_or_model_is_left_out_with_the_reason(self):
        for missing in ("runtime_id", "model"):
            fast = {key: value for key, value in RECOMMENDATION["fast"].items() if key != missing}
            client = CompareClient(recommendation={**RECOMMENDATION, "fast": fast})
            with self.subTest(missing=missing):
                code, lines, _, _ = self.compare(client)
                self.assertIsNone(code)
                self.assertIn("recommend: fast left out, the answer names no runtime_id or model for it", lines)
                self.assertEqual([row[0] for row in self.table(lines)[1:]], ["org/best"])

    def test_every_model_records_the_data_loaded_before_the_recommendation(self):
        client = CompareClient(loaded=("org/fast",))
        recommend = client.recommend

        def recommend_while_the_folder_changes(task):
            with (self.folder / "corpus.jsonl").open("a", encoding="utf-8") as corpus:
                corpus.write('{"_id": "d6", "text": "zeta body"}\n')
            return recommend(task)

        client.recommend = recommend_while_the_folder_changes
        code, lines, _, _ = self.compare(client, "--model", "org/mine")
        self.assertIsNone(code)
        results = [line for line in lines if line.startswith("results/")]
        self.assertEqual(len(results), 2)
        for result in results:
            record = json.loads((self.directory / result).read_text(encoding="utf-8"))
            self.assertEqual(record["dataset"]["revision"], folder_revision(str(FOLDER)))
        self.assertEqual([row[-1] for row in self.table(lines)[1:]], ["10", "10"])

    def test_a_score_task_or_a_two_stage_key_is_refused_before_any_request(self):
        for task in ("mteb/AskUbuntuDupQuestions", f"{self.folder}?candidates_model=org/e&candidates_k=2"):
            code, _, stderr, factory = self.compare(CompareClient(), "--model", "org/mine", task=task)
            self.assertEqual(code, 2)
            self.assertIn("run.py compare scores encode tasks", stderr)
            factory.assert_not_called()

    def test_fifty_queries_and_five_hundred_documents_give_one_table_for_three_models(self):
        folder = self.directory / "sample"
        (folder / "qrels").mkdir(parents=True)
        documents = [{"_id": f"d{index}", "text": f"document number {index}"} for index in range(500)]
        queries = [{"_id": f"q{index}", "text": f"question number {index}"} for index in range(50)]
        (folder / "corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in documents))
        (folder / "queries.jsonl").write_text("".join(json.dumps(row) + "\n" for row in queries))
        qrels = "".join(f"q{index}\td{index * 10}\t1\n" for index in range(50))
        (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n" + qrels)
        client = CompareClient()
        code, lines, _, _ = self.compare(client, "--model", "org/mine", task=folder)
        self.assertIsNone(code)
        table = self.table(lines)
        self.assertEqual([row[0] for row in table[1:]], ["org/fast", "org/best", "org/mine"])
        for row in table[1:]:
            self.assertNotIn("-", row[1:])
            self.assertEqual(row[-1], str(2 + 500 + 50))


class MeteredClientTest(unittest.TestCase):
    def test_times_query_requests_only_and_adds_up_the_reported_credits(self):
        ticks = iter([0, 5_000_000, 10_000_000, 12_000_000, 20_000_000])
        metered = MeteredClient(CompareClient(), clock=lambda: next(ticks))
        documents = [{"id": "d1", "text": "beta body"}, {"id": "d2", "text": "gamma body"}]
        metered.encode("org/fast", documents, output_types=["dense"], is_query=False)
        metered.encode("org/fast", [{"id": "q1", "text": "first query"}], output_types=["dense"], is_query=True)
        metered.encode("org/fast", [{"id": "q2", "text": "second query"}], output_types=["dense"], is_query=True)
        self.assertEqual(metered.query_ms, [5.0, 8.0])
        self.assertEqual(metered.credits, 4)
        self.assertEqual(metered.last_retry_count, 0)

    def test_a_charge_on_a_failed_call_is_counted_and_the_error_raised(self):
        class RefusingClient:
            def encode(self, model, items, **kwargs):
                raise ServerError("count mismatch", "ENCODE_RESULT_COUNT_MISMATCH", request={"credits_debited": 5})

            def score(self, model, query, items, **kwargs):
                raise ServerError("count mismatch", request={"credits_debited": 3})

        metered = MeteredClient(RefusingClient())
        query = [{"id": "q1", "text": "first query"}]
        with self.assertRaises(ServerError):
            metered.encode("org/fast", query, output_types=["dense"], is_query=True)
        with self.assertRaises(ServerError):
            metered.score("org/rerank", {"text": "first query"}, query)
        self.assertEqual(metered.credits, 8)
        self.assertEqual(metered.query_ms, [])

    def test_a_score_response_charge_is_counted(self):
        client = CompareClient()
        client.score = lambda *args, **kwargs: {"scores": [], "request": {"credits_debited": 4}}
        metered = MeteredClient(client)
        metered.score("org/rerank", {"text": "first query"}, [])
        self.assertEqual(metered.credits, 4)

    def test_no_reported_charge_leaves_credits_unknown(self):
        metered = MeteredClient(CompareClient(credits=False))
        metered.encode("org/fast", [{"id": "q1", "text": "first query"}], output_types=["dense"], is_query=True)
        self.assertIsNone(metered.credits)


if __name__ == "__main__":
    unittest.main()
