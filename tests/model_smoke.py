"""Opt-in tests for a verified source and the target GPU. Run as a script."""

import json
import sys
import unittest
from pathlib import Path

from torifuda.cuda import load_torch
from torifuda.system import SetupError, check_cpu, check_environment

check_environment()
check_cpu()
torch = load_torch()

from torifuda import inputs  # noqa: E402
from torifuda.protocol import Invalid, image_url, result  # noqa: E402
from torifuda.runtime import classifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = cls.enterClassContext(classifier(SOURCE))
        cls.text = json.loads((ROOT / "example.json").read_bytes())
        del cls.text["id"]
        cls.color = json.loads((ROOT / "color.json").read_bytes())

    def test_single_owner(self):
        with self.assertRaises(SetupError), classifier(SOURCE):
            self.fail("second model active")

    def test_reference_schema(self):
        model = self.model
        tokenizer = model.processor.tokenizer
        schema = model.schema
        for request in (self.text, dict(self.color, images=[image_url(ROOT / "examples/red.png")])):
            encoded, images, _ = inputs.encode(schema, model.processor, request)
            reference = schema.encode_record(
                tokenizer, dict(request, images=images), processor=model.processor
            )
            self.assertEqual(encoded.input_ids, reference.input_ids)
            self.assertEqual(encoded.questions, reference.questions)
            (q,) = encoded.questions
            question = request["questions"][q.question_id]
            self.assertEqual(list(q.option_ids), sorted(question["criteria"]))
            self.assertEqual(
                list(encoded.input_ids[slice(*q.question_span)]),
                tokenizer.tokenize_segment(question["instructions"]),
            )
            for key, span in zip(q.option_ids, q.option_spans, strict=True):
                expected = schema.render({"description": question["criteria"][key], "option_id": key})
                self.assertEqual(list(encoded.input_ids[slice(*span)]), tokenizer.tokenize_segment(expected))
            raw = dict.fromkeys(q.option_ids, 1 / len(q.option_ids))
            got = result(request, q.question_id, raw, len(encoded.input_ids), encoded.input_ids.count(248056))
            self.assertEqual(got["answers"][q.question_id], schema.systemone_answer(question, raw))

    def test_boundaries_and_history(self):
        model = self.model

        def measure(request):
            response, raw = model.classify(request)
            torch.cuda.synchronize()
            e = model.experts
            print(
                json.dumps(
                    {
                        "tokens": response["usage"]["input_tokens"],
                        "image": response["usage"]["image_tokens"],
                        "free": torch.cuda.mem_get_info()[0],
                        "peak": torch.cuda.max_memory_allocated(),
                        "slots": e.slots,
                        "extra": e.recent.slots if e.recent else 0,
                        "hits": e.hits,
                        "recent_hits": e.restored,
                        "cpu": e.share.count,
                        "uploaded": e.uploaded,
                    }
                ),
                flush=True,
            )
            return response, raw

        original = measure(self.text)
        self.assertEqual(original[0]["answers"]["intent"]["choice"], "return")
        self.assertEqual(set(model.decide(self.text)), {"model", "answers", "usage"})
        for key in ("red", "blue"):
            req = dict(self.color, images=[image_url(ROOT / f"examples/{key}.png")])
            response, _ = measure(req)
            self.assertEqual(response["answers"]["color"]["choice"], key)
            self.assertEqual(response["usage"]["image_tokens"], 64)
        self.assertEqual(measure(self.text), original)
        for reserved in ("<|im_start|>", "<|image_pad|>"):
            with self.assertRaisesRegex(Invalid, "reserved_token"):
                model.decide(dict(self.text, state=reserved))
        empty, _, _ = inputs.encode(model.schema, model.processor, dict(self.text, state=""))

        def sized(n):
            return dict(self.text, state="0" * (n - len(empty.input_ids)))

        saved = {}
        for n in (767, 768, 769, 4095, 4096, 768, 4096):
            pair = measure(sized(n))
            self.assertEqual(pair[0]["usage"]["input_tokens"], n)
            if n > 768:
                self.assertIsNone(model.experts.recent)
            if n in saved:
                self.assertEqual(pair, saved[n])
            saved[n] = pair
        with self.assertRaisesRegex(Invalid, "too_many_tokens"):
            model.decide(sized(4097))
        self.assertEqual(measure(self.text), original)
        self.assertEqual(model.experts.recent.slots, 5)


if __name__ == "__main__":
    SOURCE = Path(sys.argv.pop(1))
    unittest.main()
