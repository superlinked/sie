import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_quality import clock, parse, tiny_loaders
from test_verdict import DENSE_FLAGS, DenseClient

import run
import score
from run import load_quality_data, plan_quality, run_quality
from score import folder_revision, load_corpus, load_qrels, load_queries, parse_task_key

FOLDER = Path(__file__).resolve().parent / "beir-tiny"
SHAPE = ("--output", "dense", "--items-per-request", "2")


class FolderCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.folder = self.directory / "my-data"
        shutil.copytree(FOLDER, self.folder)

    def main(self, *argv, client=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        code = None
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(run, "SIEClient", return_value=contextlib.nullcontext(client)) as factory,
            patch.object(run, "http_fetch", side_effect=AssertionError("no lookup for a folder")),
            contextlib.chdir(self.directory),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                run.main(list(argv))
            except SystemExit as caught:
                code = caught.code
        return code, stdout.getvalue(), stderr.getvalue(), factory

    def quality(self, *flags, client=None):
        argv = ["quality", "--model", "example/dense", "--task", str(self.folder), *SHAPE, *flags]
        return self.main(*argv, "--endpoint", "http://localhost:8080", client=client)


class ReadTest(FolderCase):
    def test_a_folder_is_a_task_key_with_the_same_parameters(self):
        self.assertEqual(parse_task_key(f"{self.folder}?limit=2"), (str(self.folder), {"limit": "2"}))

    def test_a_path_that_is_no_folder_is_an_unknown_task(self):
        with self.assertRaisesRegex(ValueError, "or a folder in the BEIR layout"):
            parse_task_key(str(self.directory / "missing"))

    def test_the_three_files_load_as_corpus_queries_and_qrels(self):
        name, revision = str(self.folder), folder_revision(str(self.folder))
        self.assertEqual(load_corpus(name, revision)["d1"], {"title": "Alpha", "text": "alpha body"})
        self.assertEqual(load_corpus(name, revision)["d3"], {"title": "", "text": "gamma body"})
        self.assertEqual(load_queries(name, revision)["q4"], "unjudged query")
        self.assertEqual(load_qrels(name, revision), {"q1": {"d2": 1}, "q2": {"d3": 1}, "q3": {"d2": 2, "d4": 1}})

    def test_the_revision_is_the_hash_of_the_files_and_follows_their_content(self):
        before = folder_revision(str(self.folder))
        self.assertRegex(before, "^[0-9a-f]{64}$")
        self.assertEqual(before, folder_revision(str(FOLDER)))
        with (self.folder / "qrels" / "test.tsv").open("a", encoding="utf-8") as qrels:
            qrels.write("q4\td5\t1\n")
        self.assertNotEqual(folder_revision(str(self.folder)), before)
        with self.assertRaisesRegex(ValueError, "changed since the run"):
            load_qrels(str(self.folder), before)

    def test_a_folder_without_the_qrels_file_is_refused_before_any_request(self):
        (self.folder / "qrels" / "test.tsv").unlink()
        code, _, stderr, factory = self.quality()
        self.assertEqual(code, 2)
        self.assertIn("qrels/test.tsv is missing", stderr)
        factory.assert_not_called()

    def test_a_document_without_text_is_refused_before_any_request(self):
        with (self.folder / "corpus.jsonl").open("a", encoding="utf-8") as corpus:
            corpus.write('{"_id": "d6", "title": "no text"}\n')
        code, _, stderr, factory = self.quality()
        self.assertEqual(code, 2)
        self.assertIn("corpus.jsonl line 6 needs an _id and a text string", stderr)
        factory.assert_not_called()

    def test_a_repeated_id_is_refused(self):
        with (self.folder / "queries.jsonl").open("a", encoding="utf-8") as queries:
            queries.write('{"_id": "q1", "text": "again"}\n')
        with self.assertRaisesRegex(ValueError, "repeats the _id q1"):
            load_queries(str(self.folder), folder_revision(str(self.folder)))

    def test_performance_refuses_a_folder(self):
        argv = ["performance", "--model", "example/dense", "--task", str(self.folder), *SHAPE, "--rate", "1"]
        code, _, stderr, factory = self.main(*argv, "--endpoint", "http://localhost:8080")
        self.assertEqual(code, 2)
        self.assertIn("a local folder is a quality task", stderr)
        factory.assert_not_called()


class RunTest(FolderCase):
    def test_a_folder_scores_like_the_same_data_from_a_published_task(self):
        code, stdout, _, _ = self.quality(client=DenseClient())
        self.assertIsNone(code)
        result_path = self.directory / stdout.splitlines()[1]
        record = json.loads(result_path.read_text(encoding="utf-8"))
        plan = plan_quality(parse(*DENSE_FLAGS))
        expected, _ = run_quality(
            plan, load_quality_data(plan, tiny_loaders()), DenseClient(), results_dir=self.directory / "x", now=clock
        )
        self.assertEqual(record["metrics"], expected["metrics"])
        self.assertEqual(record["dataset"]["name"], str(self.folder))
        self.assertEqual(record["dataset"]["revision"], folder_revision(str(self.folder)))
        self.assertEqual(record["dataset"]["subset"], "test")
        main_score = {row["name"]: row["value"] for row in record["metrics"]}
        self.assertEqual(main_score["main_score"], main_score["ndcg_at_10"])
        self.assertEqual(record["verdict"]["verdict"], "MEASUREMENT")
        self.assertEqual(
            record["official_lookup"],
            {"status": "skipped", "detail": "the results repository has no number for a local folder"},
        )
        self.assertIn("official: none, the results repository has no number for a local folder", stdout)
        self.assertIn(f"--task {self.folder}", record["run"]["command"])

    def test_score_py_recomputes_from_the_folder_and_refuses_a_changed_one(self):
        _, stdout, _, _ = self.quality(client=DenseClient())
        result_path = self.directory / stdout.splitlines()[1]
        with contextlib.chdir(self.directory):
            record, rows, _ = score.rescore(result_path)
        self.assertEqual(rows, record["metrics"])
        with (self.folder / "corpus.jsonl").open("a", encoding="utf-8") as corpus:
            corpus.write('{"_id": "d6", "text": "zeta body"}\n')
        with contextlib.chdir(self.directory), self.assertRaisesRegex(ValueError, "changed since the run"):
            score.rescore(result_path)


if __name__ == "__main__":
    unittest.main()
