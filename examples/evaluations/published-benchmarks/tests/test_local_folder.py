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

    def test_each_file_is_parsed_from_the_bytes_that_were_hashed(self):
        revision = folder_revision(str(self.folder))
        read_bytes = Path.read_bytes
        reads = []

        def read_then_edit(path):
            # Edit every file once all three are read for the hash, before anything parses them.
            content = read_bytes(path)
            reads.append(path.name)
            if len(reads) == 3:
                for name in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
                    target = self.folder / name
                    target.write_text(target.read_text(encoding="utf-8").replace("d2", "dX").replace("q1", "qX"))
            return content

        loaders = (
            (load_corpus, lambda loaded: self.assertEqual(loaded["d2"]["text"], "beta body")),
            (load_queries, lambda loaded: self.assertEqual(loaded["q1"], "first query")),
            (load_qrels, lambda loaded: self.assertEqual(loaded["q1"], {"d2": 1})),
        )
        for loader, check in loaders:
            with self.subTest(loader=loader.__name__):
                shutil.rmtree(self.folder)
                shutil.copytree(FOLDER, self.folder)
                reads.clear()
                with patch.object(Path, "read_bytes", read_then_edit):
                    check(loader(str(self.folder), revision))

    def test_only_the_complete_header_row_is_skipped(self):
        qrels = self.folder / "qrels" / "test.tsv"
        qrels.write_text("query-id-7\td1\t1\nq1\td2\t1\n", encoding="utf-8")
        loaded = load_qrels(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(loaded, {"query-id-7": {"d1": 1}, "q1": {"d2": 1}})
        qrels.write_text("query-id\tcorpus-id\tscore\nq1\td2\t1\n", encoding="utf-8")
        self.assertEqual(load_qrels(str(self.folder), folder_revision(str(self.folder))), {"q1": {"d2": 1}})

    def test_a_record_holding_a_line_separator_character_stays_one_record(self):
        with (self.folder / "corpus.jsonl").open("a", encoding="utf-8") as corpus:
            corpus.write(json.dumps({"_id": "d6", "text": "one\u2028two\u0085three"}, ensure_ascii=False) + "\r\n")
        corpus_rows = load_corpus(str(self.folder), folder_revision(str(self.folder)))
        self.assertEqual(corpus_rows["d6"]["text"], "one\u2028two\u0085three")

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
