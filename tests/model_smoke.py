"""Opt-in tests for a verified source and the target GPU. Run as a script."""

import argparse
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from torifuda import build, cuda
from torifuda.protocol import Invalid, image_url, result
from torifuda.system import ISA_CHOICES, SetupError, check_cpu, check_environment

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Let both parsers finish before importing Torch or touching CUDA.
        check_environment()
        check_cpu(ARGS.cpu_isa)
        check_cpu(ARGS.cpu_isa, build._read_record()["cpu_paths"])
        cls.torch = cuda.load_torch()
        from torifuda.runtime import classifier

        cls.model = cls.enterClassContext(classifier(ARGS.source, format=ARGS.format, cpu_isa=ARGS.cpu_isa))
        cls.text = json.loads((ROOT / "example.json").read_bytes())
        del cls.text["id"]
        cls.color = json.loads((ROOT / "color.json").read_bytes())

    def test_single_owner(self):
        from torifuda.runtime import classifier

        with self.assertRaises(SetupError), classifier(ARGS.source, format=ARGS.format, cpu_isa=ARGS.cpu_isa):
            self.fail("second model active")

    def test_reference_schema(self):
        from torifuda import inputs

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
            got = result(
                request, {q.question_id: raw}, len(encoded.input_ids), encoded.input_ids.count(248056)
            )
            self.assertEqual(got["answers"][q.question_id], schema.systemone_answer(question, raw))

    def test_joint_and_limits(self):
        from torifuda import inputs

        q = {"type": "choice", "instructions": "T", "criteria": {"a": "A", "b": "B"}}
        state = {"場所": ["大阪", None], "台数": 3}
        model = self.model
        nine = dict(q, criteria={str(i): str(i) for i in reversed(range(9))})
        for n in (2, 17, 18, 19):
            questions = {str(i): q for i in reversed(range(n))}
            questions["1"] = nine
            request = dict(self.color, state=state, questions=questions)
            if n == 2:
                request["images"] = [image_url(ROOT / "examples/red.png")]
            encoded, images, _ = inputs.encode(model.schema, model.processor, request)
            reference = model.schema.encode_record(
                model.processor.tokenizer,
                dict(request, images=images, state=model.schema.render(state)),
                processor=model.processor,
            )
            self.assertEqual(encoded.input_ids, reference.input_ids)
            self.assertEqual(encoded.questions, reference.questions)
            with patch.object(inputs, "vision", wraps=inputs.vision) as vision:
                out, raw = model.classify(request)
                self.assertEqual(vision.call_count, len(images))
            self.assertEqual(list(out["answers"]), list(questions))
            self.assertEqual(list(raw), list(questions))
            for name, spec in questions.items():
                self.assertEqual(out["answers"][name], model.schema.systemone_answer(spec, raw[name]))
        for size in (8, 9, 127, 128, 129):
            spec = dict(q, criteria={str(i): "x" for i in range(size)})
            request = dict(self.color, questions={"q": spec})
            if size > 128:
                with self.assertRaisesRegex(Invalid, "invalid_choices"):
                    model.decide(request)
            else:
                self.assertEqual(len(model.decide(request)["answers"]["q"]["probabilities"]), size)
        request = dict(self.color, questions={str(i): q for i in range(64)})
        self.assertEqual(len(model.decide(request)["answers"]), 64)
        request["questions"]["64"] = q
        with self.assertRaisesRegex(Invalid, "invalid_question"):
            model.decide(request)
        with self.assertRaisesRegex(Invalid, "reserved_token"):
            model.decide(dict(self.text, state={"nested": ["<|image_pad|>"]}))
        self.assertEqual(model.decide(self.text)["answers"]["intent"]["choice"], "return")

    def test_mixed_reference_answers(self):
        questions = {
            **self.text["questions"],
            "refund": {"type": "noul"},
            "new": {"type": "noul", "criteria": {"false": "Return", "true": "New order"}},
            "urgency": {"type": "score", "criteria": ["Low", "Normal", "High"]},
            "level": {"type": "score", "criteria": [str(i) for i in range(64)]},
        }
        out, raw = self.model.classify(dict(self.text, questions=questions))
        for key, spec in questions.items():
            self.assertEqual(out["answers"][key], self.model.schema.systemone_answer(spec, raw[key]))

    def test_boundaries_and_history(self):
        from torifuda import experts, inputs

        model = self.model
        torch = self.torch
        slots = 16 if ARGS.format == "q4" else 5

        def measure(request, mode="normal"):
            counted = model.count_tokens(request)
            response, raw = model.classify(request)
            self.assertEqual(counted, {k: response["usage"][k] for k in ("input_tokens", "image_tokens")})
            torch.cuda.synchronize()
            e = model.experts
            if mode != "normal" or response["usage"]["input_tokens"] > 768:
                self.assertIsNone(e.recent)
            elif e.recent is not None:
                self.assertEqual(e.recent.slots, slots)
            print(
                json.dumps(
                    {
                        "cache": mode,
                        "cpu_isa": model.cpu_isa,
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
        stage = model.experts.stage
        workers = set()

        def record_stage(*args):
            workers.add(args[-1])
            return stage(*args)

        for n in (767, 768, 769, 4095, 4096, 768, 4096):
            workers.clear()
            with patch.object(model.experts, "stage", record_stage):
                pair = measure(sized(n))
            expected = 4 if ARGS.format == "q4" or n <= 768 else 6
            self.assertEqual(workers, {expected})
            self.assertEqual(pair[0]["usage"]["input_tokens"], n)
            if n in saved:
                self.assertEqual(pair, saved[n])
            saved[n] = pair
        # The tokenizer emits one token per zero. Check the same boundary
        # with image tokens included in the input budget.
        image = dict(self.color, images=[image_url(ROOT / "examples/red.png")], state="")
        base = model.count_tokens(image)["input_tokens"]
        full = dict(image, state="0" * (4096 - base))
        usage = measure(full)[0]["usage"]
        self.assertEqual((usage["input_tokens"], usage["image_tokens"]), (4096, 64))
        for over in (sized(4097), dict(full, state=full["state"] + "0")):
            for operation in (model.count_tokens, model.decide):
                with self.assertRaisesRegex(Invalid, "too_many_tokens"):
                    operation(over)
        self.assertEqual(measure(self.text), original)
        if ARGS.require_extra:
            self.assertIsNotNone(model.experts.recent, "short-input cache did not return")
            self.assertEqual(model.experts.recent.slots, slots)
        if ARGS.format == "q4":
            self.assertEqual(model.experts.share.count, 0)

        # Release through the normal long-input path. Fail only the optional
        # constructor, never the allocator used by the rest of the model.
        self.assertEqual(measure(sized(769)), saved[769])
        for mode in ("disabled", "oom"):
            with (
                patch.object(experts, "extra_available", return_value=mode == "oom") as available,
                patch.object(experts, "Recent", side_effect=torch.cuda.OutOfMemoryError) as allocate,
            ):
                self.assertEqual(measure(self.text, mode), original)
                self.assertEqual(measure(sized(769), mode), saved[769])
                self.assertEqual(measure(self.text, mode), original)
                self.assertEqual(available.call_count, 2)
                self.assertEqual(allocate.call_count, 2 if mode == "oom" else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("source", type=Path)
    parser.add_argument("--format", choices=("bf16", "q4"), default="bf16")
    parser.add_argument("--cpu-isa", choices=ISA_CHOICES, default="auto")
    parser.add_argument("--require-extra", action="store_true", help="require cache recovery after 4096")
    ARGS, extra = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *extra])
