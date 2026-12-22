"""Reject false positives in the opt-in GPU comparison, without importing Torch."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import batch_smoke as smoke


class SmokeChecks(unittest.TestCase):
    def test_sharing_requirement_rejects_fallback(self):
        args = ["batch_smoke.py", "weights", "--format", "q4"]
        model = SimpleNamespace(format="q4", cache_status={"requested": "standard"})
        runtime = SimpleNamespace(classifier=lambda *a, **kw: nullcontext(model))
        with (
            patch.dict(sys.modules, {"torifuda.runtime": runtime}),
            patch.object(sys, "argv", args),
            patch.multiple(smoke, check_cpu=Mock(), check_environment=Mock()),
            patch.object(smoke.build, "_read_record", return_value={"cpu_paths": ["avx2"]}),
            patch.object(smoke.cuda, "load_torch"),
            patch.object(smoke, "exercise", return_value=[["classify_many", "eight", "shared_space"]]) as run,
        ):
            smoke.main()
            args.append("--require-sharing")
            with self.assertRaisesRegex(SystemExit, "sharing required"):
                smoke.main()
            run.return_value = []
            smoke.main()

    def test_shared_requires_matching_execution_and_diagnostics(self):
        status = {"requested": "standard", "recent": 0, "reason": "shared", "sharing": ["shared"]}
        run = {"width": 2, "shared": True, "layers": 40, "copies": 1, "bytes": 1024}
        self.assertEqual(smoke.route(status, [run], 2, True), "shared")
        for change in ({"width": 1}, {"layers": 39}, {"copies": 0}, {"bytes": 0}):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                smoke.route(status, [{**run, **change}], 2, True)
        serial = [dict(run, shared=False, width=1)] * 2
        with self.assertRaises(AssertionError):
            smoke.route(status, serial, 2, True)
        fallback = dict(status, reason="shared_space", sharing=["shared_space"])
        self.assertEqual(smoke.route(fallback, serial, 2, True), "fallback")
        with self.assertRaises(AssertionError):
            smoke.route(fallback, [run], 2, True)
        with self.assertRaises(AssertionError):
            smoke.route(status, [run], 2, False)

    def test_large_base_requires_serial_runs_and_standard_bits(self):
        status = {"requested": "large-base", "base": 128}
        run = {"width": 1, "shared": False, "layers": 40}
        self.assertEqual(smoke.route(status, [run, run], 2, True), "serial")
        for change in ({"shared": True}, {"width": 2}, {"layers": 39}):
            with self.assertRaises(AssertionError):
                smoke.route(status, [run, dict(run, **change)], 2, True)
        for change in ({"base": 68}, {"sharing": ["shared_space"]}):
            with self.assertRaises(AssertionError):
                smoke.route(dict(status, **change), [run, run], 2, True)
        ref = {"a": {"raw": {"q": {"x": 0.0}}}, "bad": {"error": "invalid_request"}}
        smoke.check_standard(ref, ref)
        with self.assertRaises(AssertionError):
            smoke.check_standard(ref, dict(ref, a={"raw": {"q": {"x": -0.0}}}))

    def test_decide_checks_hidden_scores_and_classify_checks_public_scores(self):
        answer = {"model": "test", "answers": {"q": {}}, "usage": {"input_tokens": 1}}
        raw = {"q": {"a": 0.5, "b": 0.5}}
        changed = {"q": {"a": 0.5, "b": 0.5 + 2**-24}}
        error = {"error": "invalid_request"}
        ref = [error, dict(answer, raw=raw)]
        internal = [(answer, raw)]
        public = [error, answer]
        self.assertEqual(smoke.compare(ref, public, internal, False)["fp32"], 2)
        with self.assertRaises(AssertionError):
            smoke.compare(ref, public, [(answer, changed)], False)
        with self.assertRaises(AssertionError):
            smoke.compare(ref, [error, dict(answer, raw=changed)], internal, True)
        with self.assertRaises(AssertionError):
            smoke.compare(ref, public[::-1], internal, False)
        with self.assertRaises(AssertionError):
            smoke.compare(ref, ref, internal, False)
