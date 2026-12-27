"""The local batch extension keeps one SystemOne result per position."""

import base64
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_http import decide, sample

from torifuda import http
from torifuda.protocol import MODEL, Invalid


def request(**fields):
    return json.loads(sample(**fields))


def body(items):
    return json.dumps({"requests": items}).encode()


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock(spec=["decide_many"])
        self.model.decide_many.side_effect = lambda rows: [decide(row) for row in rows]

    def test_sizes_and_envelope(self):
        for size in range(1, 9):
            results = http.batch(self.model, body([request()] * size))["results"]
            self.assertEqual(results, [http.systemone(Mock(decide=decide), sample())] * size)
        self.model.reset_mock()
        with self.assertRaisesRegex(Invalid, "^invalid_request$"):
            http.batch(self.model, b"[]")
        for data in (b"{}", b'{"requests":[{}],"id":1}', body({}), body([]), body([request()] * 9)):
            with self.assertRaisesRegex(Invalid, "^invalid_batch$"):
                http.batch(self.model, data)
        with self.assertRaisesRegex(Invalid, "duplicate_key"):
            http.batch(self.model, b'{"requests":[{"state":0,"state":1}]}')
        self.model.decide_many.assert_not_called()

    def test_partial_errors_do_not_move_aliases(self):
        rows = [
            request(model="jev-latest"),
            request(model="bad"),
            request(images=[], files=[]),
            request(state="long"),
            request(questions={}),
            None,
            request(model="openjev-latest", files=[]),
        ]

        def classify(valid):
            self.assertEqual([x["model"] for x in valid], [MODEL] * 3)
            self.assertEqual(valid[2]["images"], [])
            return [decide(valid[0]), {"error": "too_many_tokens"}, decide(valid[2])]

        self.model.decide_many.side_effect = classify
        items = http.batch(self.model, body(rows))["results"]
        self.assertEqual(items[0]["model"], "jev-latest")
        self.assertEqual(items[-1]["model"], "openjev-latest")
        self.assertNotIn("raw", items[0])
        self.assertNotIn("image_tokens", items[-1]["usage"])
        self.assertEqual(
            [x["error"] for x in items[1:-1]],
            ["invalid_model", "invalid_images", "too_many_tokens", "invalid_question", "invalid_request"],
        )
        self.model.decide_many.assert_called_once()

    def test_invalid_inputs_and_question_limit(self):
        q = request()["questions"]["q"]
        rows = [
            request(questions={str(i): q for i in range(65)}),
            request(images=["bad"]),
            request(files=[1, 2]),
        ]
        results = http.batch(self.model, body(rows))["results"]
        self.assertEqual(
            [x["error"] for x in results], ["invalid_question", "invalid_image", "invalid_images"]
        )
        self.model.decide_many.assert_not_called()
        http.batch(self.model, body([request(questions={str(i): q for i in range(64)})]))
        self.model.decide_many.assert_called_once()

    def test_image_budget_before_inference(self):
        image = (Path(__file__).resolve().parents[1] / "examples/red.png").read_bytes()
        uri = "data:image/png;base64," + base64.b64encode(image).decode()
        size, pixels = http.read_image(uri, measure_only=True)
        self.assertEqual(size, len(image))
        data = body([request(images=[uri]), request(), request(files=[uri])])
        for field, value in (("IMAGE_LIMIT", size), ("PIXELS", pixels)):
            with (
                patch.object(http, field, value * 2 - 1),
                self.assertRaisesRegex(Invalid, "batch_images_too_large"),
            ):
                http.batch(self.model, data)
            self.model.decide_many.assert_not_called()
        with patch.object(http, "PIXELS", pixels * 2), patch.object(http, "IMAGE_LIMIT", size * 2):
            self.assertEqual(len(http.batch(self.model, data)["results"]), 3)

    def test_image_admission_releases_headers_without_decoding(self):
        from PIL import Image

        image = (Path(__file__).resolve().parents[1] / "examples/red.png").read_bytes()
        uri = "data:image/png;base64," + base64.b64encode(image).decode()
        data = body([request(images=[uri]), request(files=[uri])])
        opened = []
        original = Image.open

        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            opened.append(result)
            return result

        with (
            patch.object(Image, "open", observe),
            patch.object(Image.Image, "load", side_effect=AssertionError("unexpected decode")),
            patch.object(http, "IMAGE_LIMIT", 2 * len(image) - 1),
            self.assertRaisesRegex(Invalid, "batch_images_too_large"),
        ):
            http.batch(self.model, data)
        self.assertEqual(len(opened), 2)
        self.assertTrue(all(image.fp is None for image in opened))
        self.model.decide_many.assert_not_called()
        self.assertEqual(len(http.batch(self.model, data)["results"]), 2)

    def test_individual_image_rejections_and_late_decode(self):
        from PIL import Image

        def uri(data):
            return "data:image/png;base64," + base64.b64encode(data).decode()

        def pixels(width, height):
            stream = io.BytesIO()
            with Image.new("1", (width, height)) as im:
                im.save(stream, "PNG")
            return uri(stream.getvalue())

        def classify(rows):
            for row in rows:
                try:
                    with http.read_image(row["images"][0]):
                        yield decide(row)
                except Invalid as exc:
                    yield {"error": str(exc)}

        self.model.decide_many.side_effect = classify
        data = (Path(__file__).resolve().parents[1] / "examples/red.png").read_bytes()
        good = uri(data)
        truncated = uri(data[:-20])
        self.assertEqual(http.read_image(truncated, measure_only=True)[0], len(data) - 20)
        for image, code, valid in (
            (uri(data.ljust(http.IMAGE_LIMIT + 1, b"x")), "image_too_large", good),
            (pixels(6000, 4001), "image_dimensions", pixels(6000, 4000)),
            (pixels(201, 1), "image_dimensions", uri(data.ljust(http.IMAGE_LIMIT, b"x"))),
            (truncated, "invalid_image", good),
        ):
            payload = body([request(images=[image]), request(files=[valid])])
            self.assertLess(len(payload), http.LINE_LIMIT)
            bad, ok = http.batch(self.model, payload)["results"]
            self.assertEqual(bad, {"error": code})
            self.assertIn("answers", ok)
            self.assertEqual(len(self.model.decide_many.call_args.args[0]), 2 if image == truncated else 1)
        # A header that passes still counts even if the pixels would fail to decode.
        self.model.reset_mock()
        with (
            patch.object(http, "IMAGE_LIMIT", len(data)),
            self.assertRaisesRegex(Invalid, "batch_images_too_large"),
        ):
            http.batch(self.model, body([request(images=[truncated]), request(images=[good])]))
        self.model.decide_many.assert_not_called()
