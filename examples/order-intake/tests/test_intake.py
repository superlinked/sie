"""Offline checks with SIE replaced at the client seam: no model runs and nothing leaves the machine.

FakeClient's embeddings are bag-of-words vectors and its reranker scores word overlap, so a match
depends on the text sent, not on a canned answer per call.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import intake
import make_fixtures

HINDI_ENGLISH, TAMIL, ENGLISH = (m["text"] for m in json.loads((intake.DATA / "messages.json").read_text("utf-8")))


def words(text: str) -> set[str]:
    # Whitespace and punctuation only: \w would cut Tamil words at their vowel signs.
    return set(re.findall(r"[^\s,.;:()!]+", text.lower()))


class FakeClient:
    """SIEClient's extract, encode and score, answered locally; every call is recorded."""

    def __init__(self, products=(), transcript="", ocr_text="", fail=()) -> None:
        self.products, self.transcript, self.ocr_text = products, transcript, ocr_text
        self.fail = fail  # models, or NER segment texts, whose items come back with a per-item error
        self.calls: list[tuple[str, str, object, dict]] = []

    def extract(self, model, items, **kwargs):
        self.calls.append(("extract", model, items, kwargs))
        error = {"error": {"code": "INVALID_INPUT", "message": "detail"}}
        if model in self.fail:
            return error
        if model == intake.SPEECH:
            return {"data": {"text": self.transcript}}
        if model == intake.OCR:
            return {"entities": [{"text": self.ocr_text, "label": "markdown", "score": 1.0}]}
        return [error if item["text"] in self.fail else {"entities": self.entities(item["text"])} for item in items]

    def entities(self, text: str) -> list[dict]:
        found = [
            {"text": m.group(0), "label": "quantity", "start": m.start(), "end": m.end()}
            for m in intake.QUANTITY.finditer(text)
        ]
        for product in self.products:
            if (start := text.find(product)) >= 0:
                found.append({"text": product, "label": "product", "start": start, "end": start + len(product)})
        return found

    def encode(self, model, items, **kwargs):
        self.calls.append(("encode", model, items, kwargs))
        vectors = [np.full(256, 1e-3, dtype=np.float32) for _ in items]
        for item, vector in zip(items, vectors, strict=True):
            for word in words(item["text"]):
                vector[sum(map(ord, word)) % 256] += 1
        return [{"dense": vector} for vector in vectors]

    def score(self, model, query, items, **kwargs):
        self.calls.append(("score", model, items, kwargs))
        asked = words(query["text"])
        ranked = sorted(((len(asked & words(item["text"])) / 2, item["id"]) for item in items), reverse=True)
        return {"scores": [{"item_id": sku, "score": score, "rank": i} for i, (score, sku) in enumerate(ranked)]}

    def models(self, kind: str) -> list[str]:
        return [model for call, model, _, _ in self.calls if call == kind]


class ParsingTests(unittest.TestCase):
    def test_quantities_in_several_languages(self) -> None:
        cases = {
            "5 kilo basmati chawal": (5, "kg"),
            "2 கிலோ துவரம் பருப்பு": (2, "kg"),
            "3 டஜன் முட்டை": (3, "dozen"),
            "500 g tea leaves": (500, "g"),
            "Milk 6 L": (6, "l"),
            "ten kilos of wheat flour": (10, "kg"),
            "one sugar": (1, None),
            "1.5 litre doodh": (1.5, "l"),
            ".5 kg cheeni": (0.5, "kg"),  # a leading decimal point is part of the number, not 5 kg
            "1,500 g cheeni": (1500, "g"),  # a thousands separator is part of the number
            "1,00,000 g": (100000, "g"),  # so is Indian digit grouping
            "2,5 kg cheeni": (None, "kg"),  # a comma that groups no thousands is no number this reads
            "1,500.5 g cheeni": (1500.5, "g"),  # a grouped number keeps its decimal part
            "1.5.5 kg cheeni": (None, "kg"),  # a number token is read whole or not at all, never its prefix
            "1.5,5 kg cheeni": (None, "kg"),
            ".5.5 kg cheeni": (None, "kg"),
            "item.5 kg": (None, None),  # digits right after a dot in a word start no quantity
            "Also some tomatoes": (None, None),
            "kal subah tak bhej do": (None, None),  # "do" is a number word only before a unit
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(intake.parse_quantity(text), expected)

    def test_messages_split_into_one_item_per_segment(self) -> None:
        expected = (
            "Bhaiya namaste|kal subah tak bhej dena|5 kilo basmati chawal|2 litre sarson ka tel|1 kg cheeni|Thank you!"
        )
        self.assertEqual(intake.segments(HINDI_ENGLISH), expected.split("|"))
        self.assertEqual(intake.segments("- Toor dal 2 kg\n- Milk 1.5 L"), ["Toor dal 2 kg", "Milk 1.5 L"])
        # A comma inside a number does not cut the segment; a comma between items does.
        self.assertEqual(
            intake.segments("1,500 g cheeni, 2 kg namak,3 kg atta"), ["1,500 g cheeni", "2 kg namak", "3 kg atta"]
        )


class PipelineTests(unittest.TestCase):
    def run_intake(self, client: FakeClient, kind: str, payload: str, ocr: FakeClient | None = None) -> dict:
        return intake.intake(client, ocr or client, kind, payload, min_score=0.5)

    def test_text_order_becomes_priced_lines(self) -> None:
        client = FakeClient(products=("basmati chawal", "sarson ka tel", "cheeni"))
        order = self.run_intake(client, "text", HINDI_ENGLISH)
        lines = [(line["sku"], line["quantity"], line["unit"], line.get("amount")) for line in order["lines"]]
        self.assertEqual(lines, [("RICE-BASMATI", 5, "kg", 600), ("OIL-MUSTARD", 2, "l", 360), ("SUGAR", 1, "kg", 45)])
        self.assertEqual(order["total"], 1005)
        self.assertEqual(client.models("extract"), [intake.NER])
        self.assertEqual(client.models("encode"), [intake.EMBED, intake.EMBED])
        self.assertEqual(client.models("score"), [intake.RERANK] * 3)
        self.assertEqual(client.calls[0][3]["labels"], ["product"])
        for _, _, candidates, kwargs in (call for call in client.calls if call[0] == "score"):
            self.assertEqual(len(candidates), intake.CANDIDATES)
            self.assertEqual(kwargs["instruction"], intake.RERANK_INSTRUCTION)

    def test_segment_without_a_product_span_still_becomes_a_line(self) -> None:
        # The fake tags no product, as GLiNER can miss one; the quantity keeps the segment.
        order = self.run_intake(FakeClient(), "text", TAMIL)
        self.assertEqual([line["said"] for line in order["lines"]][:2], ["2 கிலோ துவரம் பருப்பு", "1 லிட்டர் கடலை எண்ணெய்"])
        self.assertEqual([line["sku"] for line in order["lines"]], ["DAL-TOOR", "OIL-GROUNDNUT", "EGGS"])

    def test_grams_are_converted_and_doubtful_lines_go_to_review(self) -> None:
        client = FakeClient(products=("tea leaves", "eggs", "onions", "tomatoes"))
        lines = {line["said"]: line for line in self.run_intake(client, "text", ENGLISH)["lines"]}
        tea = lines["for tomorrow please add 500 g tea leaves"]
        self.assertEqual((tea["sku"], tea["quantity"], tea["unit"], tea["amount"]), ("TEA", 0.5, "kg", 260))
        self.assertEqual(lines["Also some tomatoes if they are fresh"]["review"], "no quantity given")

        order = self.run_intake(FakeClient(products=("biscuits",)), "text", "2 packet biscuits")
        self.assertEqual(order["lines"][0]["review"], "no catalog product is a confident match")
        self.assertEqual(order["total"], 0)

        order = self.run_intake(FakeClient(products=("eggs",)), "text", "2 kg eggs")
        self.assertEqual(order["lines"][0]["review"], "ordered in kg, sold by dozen")

    def test_two_products_in_one_segment_are_ranked_separately(self) -> None:
        client = FakeClient(products=("cheeni", "namak"))
        order = self.run_intake(client, "text", "2 kg cheeni 1 kg namak")
        self.assertEqual([(line["sku"], line["quantity"]) for line in order["lines"]], [("SUGAR", 2), ("SALT", 1)])

    def test_voice_and_photo_are_read_by_their_models(self) -> None:
        client = FakeClient(products=("wheat flour",), transcript="Please send 10 kilos of wheat flour.")
        order = self.run_intake(client, "voice", str(intake.DATA / "voice-note.wav"))
        _, model, item, kwargs = client.calls[0]
        self.assertEqual(model, intake.SPEECH)
        self.assertEqual(item["audio"]["format"], "wav")
        self.assertEqual(item["audio"]["data"][:4], b"RIFF")
        self.assertEqual(kwargs["instruction"], "Transcribe the audio verbatim.")
        self.assertEqual([(line["sku"], line["quantity"]) for line in order["lines"]], [("ATTA", 10)])

        main, ocr = FakeClient(products=("Toor dal",)), FakeClient(ocr_text="Order list\nToor dal 2 kg")
        order = self.run_intake(main, "photo", str(intake.DATA / "handwritten-order.png"), ocr=ocr)
        _, model, item, _ = ocr.calls[0]
        self.assertEqual((model, item["images"][0]["format"]), (intake.OCR, "png"))
        self.assertEqual(item["images"][0]["data"][:8], b"\x89PNG\r\n\x1a\n")
        self.assertNotIn(intake.OCR, main.models("extract"))
        self.assertEqual([(line["sku"], line["quantity"]) for line in order["lines"]], [("DAL-TOOR", 2)])

    def test_a_message_that_gives_no_order_line_goes_to_review(self) -> None:
        voice, photo = str(intake.DATA / "voice-note.wav"), str(intake.DATA / "handwritten-order.png")
        no_entities = FakeClient()
        no_entities.extract = lambda *args, **kwargs: {"entities": []}
        cases = [
            (FakeClient(transcript=""), "voice", voice, None, "no text was read from the voice message"),
            (FakeClient(), "photo", photo, FakeClient(ocr_text=" \n"), "no text was read from the photo message"),
            (FakeClient(), "photo", photo, no_entities, "no text was read from the photo message"),
            (FakeClient(), "text", "see you tomorrow", None, "no order line was found in the text message"),
        ]
        for client, kind, payload, ocr, review in cases:
            with self.subTest(kind=kind, review=review):
                order = self.run_intake(client, kind, payload, ocr=ocr)
                self.assertEqual((order["lines"], order["total"], order.get("review")), ([], 0, [review]))

    def test_a_failed_call_prints_only_its_kind(self) -> None:
        class Failing(FakeClient):
            def extract(self, model, items, **kwargs):
                raise RuntimeError("request context with sk-sie-secret")

        stderr = io.StringIO()
        with (
            mock.patch.object(intake, "SIEClient", lambda *args, **kwargs: Failing()),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(intake.main(["--text", "2 kg sugar"]), 1)
        self.assertEqual(stderr.getvalue().strip(), "Failed: RuntimeError")


class ReviewFixTests(unittest.TestCase):
    def lines(self, text: str, products: tuple[str, ...]) -> list[tuple]:
        order = intake.intake(FakeClient(products=products), FakeClient(), "text", text, min_score=0.5)
        return [(line["sku"], line["quantity"], line["unit"], line.get("review")) for line in order["lines"]]

    def test_a_per_item_error_stops_the_run(self) -> None:
        photo, voice = str(intake.DATA / "handwritten-order.png"), str(intake.DATA / "voice-note.wav")
        failing = {
            "OCR failed: INVALID_INPUT": (FakeClient(), FakeClient(fail=(intake.OCR,)), "photo", photo),
            "transcription failed: INVALID_INPUT": (FakeClient(fail=(intake.SPEECH,)), FakeClient(), "voice", voice),
            # One failed segment leaves an order with a line missing: nothing of it is returned.
            "entity extraction of '2 kg namak' failed: INVALID_INPUT": (
                FakeClient(products=("cheeni",), fail=("2 kg namak",)),
                FakeClient(),
                "text",
                "1 kg cheeni, 2 kg namak",
            ),
        }
        for reason, (client, ocr, kind, payload) in failing.items():
            with self.subTest(reason=reason):
                with self.assertRaises(intake.ReadError) as raised:
                    intake.intake(client, ocr, kind, payload, min_score=0.5)
                self.assertEqual(str(raised.exception), reason)

        stdout, stderr = io.StringIO(), io.StringIO()
        client = FakeClient(products=("cheeni",), fail=("2 kg namak",))
        with (
            mock.patch.object(intake, "SIEClient", lambda *args, **kwargs: client),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(intake.main(["--text", "1 kg cheeni, 2 kg namak"]), 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue().strip(), "Failed: entity extraction of '2 kg namak' failed: INVALID_INPUT")

    def test_each_quantity_goes_to_one_product_in_either_order(self) -> None:
        expected = [("SUGAR", 2, "kg", None), ("ONION", 4, "kg", None)]
        self.assertEqual(self.lines("sugar 2 kg onions 4 kg", ("sugar", "onions")), expected)
        self.assertEqual(self.lines("2 kg sugar 4 kg onions", ("sugar", "onions")), expected)
        self.assertEqual(
            self.lines("one sugar 4 kg onions", ("sugar", "onions")), [("SUGAR", 1, "kg", None)] + expected[1:]
        )
        self.assertEqual(
            self.lines("sugar one kg onions 4 kg", ("sugar", "onions")), [("SUGAR", 1, "kg", None)] + expected[1:]
        )
        # Without product spans, several quantities in one segment go to review, none is dropped quietly.
        client = FakeClient()
        order = intake.intake(client, client, "text", "one sugar 4 kg onions", min_score=0.5)
        self.assertEqual(order["review"], ["no product found in 'one sugar 4 kg onions', which has 2 quantities"])
        client = FakeClient(products=("sugar",))
        order = intake.intake(client, client, "text", "2 kg sugar onions 4 kg", min_score=0.5)
        self.assertEqual(order["review"], ["'4 kg' in '2 kg sugar onions 4 kg' went to no product"])
        # A quantity inside the first product's span does not decide the order for the rest.
        lines = self.lines("2 kg sugar 4 kg onions 6 kg salt", ("2 kg sugar", "onions", "salt"))
        self.assertEqual([line[:2] for line in lines], [("SUGAR", 2), ("ONION", 4), ("SALT", 6)])
        # A product with no quantity of its own is not filled from a neighbour.
        for text in ("sugar 2 kg onions", "2 kg sugar onions 4 kg"):
            self.assertEqual(self.lines(text, ("sugar", "onions"))[1][1:], (None, None, "no quantity given"), text)

    def test_an_unknown_unit_is_never_the_catalog_unit(self) -> None:
        review = "unit 'bags' not recognised"
        self.assertEqual(
            self.lines("2 bags basmati chawal", ("basmati chawal",)), [("RICE-BASMATI", 2, "bags", review)]
        )
        self.assertEqual(self.lines("2 bags basmati chawal", ()), [("RICE-BASMATI", 2, "bags", review)])
        # GLiNER can take the unit word into the product span: a word the catalog does not name the product by
        # is still no product word.
        self.assertEqual(
            self.lines("2 bags basmati chawal", ("bags basmati chawal",)), [("RICE-BASMATI", 2, "bags", review)]
        )
        self.assertEqual(
            self.lines("2 மூட்டை பாஸ்மதி அரிசி", ("மூட்டை பாஸ்மதி அரிசி",)),
            [("RICE-BASMATI", 2, "மூட்டை", "unit 'மூட்டை' not recognised")],
        )
        self.assertEqual(self.lines("2 பாஸ்மதி அரிசி", ("பாஸ்மதி அரிசி",)), [("RICE-BASMATI", 2, "kg", None)])
        # Punctuation between the number and the word after it does not hide that word.
        for text in ("2 (bags) basmati chawal", "2 [bags] basmati chawal", "2 - bags basmati chawal"):
            self.assertEqual(self.lines(text, ("basmati chawal",)), [("RICE-BASMATI", 2, "bags", review)], text)
        self.assertEqual(
            self.lines("2 (bags basmati chawal)", ("bags basmati chawal",)), [("RICE-BASMATI", 2, "bags", review)]
        )
        self.assertEqual(self.lines("2 (basmati chawal)", ("basmati chawal",)), [("RICE-BASMATI", 2, "kg", None)])
        self.assertEqual(self.lines("2 (kg) basmati chawal", ("basmati chawal",)), [("RICE-BASMATI", 2, "kg", None)])
        # The word is read whole, Tamil vowel signs included, and a unit word this example knows is read as its unit.
        self.assertEqual(
            self.lines("2 மூட்டை பாஸ்மதி அரிசி", ("பாஸ்மதி அரிசி",)),
            [("RICE-BASMATI", 2, "மூட்டை", "unit 'மூட்டை' not recognised")],
        )
        for text in ("2 (kilo) basmati chawal", "2 (KG) basmati chawal", "2 [கிலோ] basmati chawal", '2 "kilo" basmati chawal'):
            self.assertEqual(self.lines(text, ("basmati chawal",)), [("RICE-BASMATI", 2, "kg", None)], text)
        self.assertEqual(self.lines("500 (gm) cheeni", ("cheeni",)), [("SUGAR", 0.5, "kg", None)])
        self.assertEqual(
            self.lines("2 (kilo basmati chawal)", ("kilo basmati chawal",)), [("RICE-BASMATI", 2, "kg", None)]
        )
        self.assertEqual(self.lines("one sugar", ("sugar",)), [("SUGAR", 1, "kg", None)])
        self.assertEqual(self.lines("1,500 g sugar", ("sugar",)), [("SUGAR", 1.5, "kg", None)])
        self.assertEqual(self.lines("1,500.5 g sugar", ("sugar",)), [("SUGAR", 1.5005, "kg", None)])
        self.assertEqual(self.lines("1,500 ml milk", ("milk",)), [("MILK", 1.5, "l", None)])
        # A unit after a number this example cannot read is no quantity to convert: the line goes to review.
        for text, product in (("2,5 g sugar", "sugar"), ("2,5 ml milk", "milk"), ("1.5.5 g sugar", "sugar")):
            order = intake.intake(FakeClient(products=(product,)), FakeClient(), "text", text, min_score=0.5)
            self.assertEqual([line["review"] for line in order["lines"]], ["no quantity given"], text)
            self.assertEqual(len(order["review"]), 1, text)
        client = FakeClient(products=("sugar",))
        order = intake.intake(client, client, "text", "2,5 kg sugar", min_score=0.5)
        self.assertEqual([line["review"] for line in order["lines"]], ["no quantity given"])
        self.assertEqual(order["review"], ["'2,5 kg' in '2,5 kg sugar' is not a number this example reads"])
        # Without a product span the segment gives no line, and the number is still reported.
        order = intake.intake(FakeClient(), FakeClient(), "text", "2,5 kg sugar", min_score=0.5)
        self.assertEqual(
            (order["lines"], order["review"]), ([], ["'2,5 kg' in '2,5 kg sugar' is not a number this example reads"])
        )
        # The word after a quantity that names the next product is not this product's unit.
        self.assertEqual(
            self.lines("sugar 2 onions 4 kg", ("sugar", "onions")),
            [("SUGAR", 2, "kg", None), ("ONION", 4, "kg", None)],
        )
        self.assertEqual(self.lines("2 basmati chawal", ("basmati chawal",)), [("RICE-BASMATI", 2, "kg", None)])

    def test_the_photo_fixture_draws_without_the_system_fonts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(make_fixtures, "FONTS", ("/missing.ttf",)),
                mock.patch.object(make_fixtures, "DATA", Path(tmp)),
            ):
                make_fixtures.photo()
            self.assertEqual((Path(tmp) / "handwritten-order.png").read_bytes()[:4], b"\x89PNG")
