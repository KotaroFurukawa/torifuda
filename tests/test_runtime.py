"""Exercise real classifier ownership and bindings without a model or CUDA."""

import importlib
import io
import os
import sys
import threading
import traceback
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import torifuda
from torifuda import cli


class Resource:
    pass


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        (self.root / "joint_head_config.json").write_text("{}")
        modules = {
            name: MagicMock()
            for name in (
                "torch",
                "torch.nn",
                "torch.nn.functional",
                "safetensors",
                "safetensors.torch",
                "tiktoken",
                "numpy",
            )
        }
        self.enterContext(patch.dict(vars(torifuda)))
        self.enterContext(patch.dict(sys.modules, modules))
        runtime = self.runtime = importlib.import_module("torifuda.runtime")
        kernels = importlib.import_module("torifuda.kernels")
        self.enterContext(patch.multiple(runtime, _STREAMS=None, _RESTART=False))
        self.events = []
        self.failures = {}
        self.refs = []
        self.pools = []
        test = self

        def track(obj):
            test.refs.append(weakref.ref(obj))
            return obj

        class Files:
            def __init__(self, root, format):
                self.dense = track(Resource())
                test.step("files")

            def warm(self):
                test.step("warm")

        def read_head(path, *, device):
            test.assertEqual(path, test.root / "joint_head.safetensors")
            test.assertEqual(device, "cuda")
            state = {"weight": track(Resource())}
            test.step("read head")
            return state

        class Head:
            def load_state_dict(self, state, *, strict, assign):
                test.assertIs(strict, True)
                test.assertIs(assign, True)
                self.weight = state["weight"]
                test.step("assign head")

            def to(self, **kwargs):
                test.step("head")
                return self

            def eval(self):
                return self

            def requires_grad_(self, enabled):
                return self

        class Pool(ThreadPoolExecutor):
            def __init__(self, **kwargs):
                self.label = "cpu" if test.pools else "gather"
                test.step("start " + self.label)
                super().__init__(**kwargs)
                test.pools.append(self)

            def shutdown(self, *args, **kwargs):
                super().shutdown(*args, **kwargs)
                test.step(self.label)

        class Experts:
            def __init__(self, files, kernels, pool, copy_stream, expert_cache):
                self.pending = None
                self.requested = expert_cache
                self.reason = "shared_space"
                self.copy = copy_stream
                self.cache = track(Resource())
                self.files = files
                test.step("experts")

        def infer(model, *args, fallback=None):
            data = track(Resource())
            test.step("infer")
            return {"ok": bool(data)}, {}

        @contextmanager
        def stream(value):
            try:
                yield
            finally:
                test.step("leave stream")

        self.gpu = Mock()
        self.gpu.clef_init_v2.side_effect = lambda *_: self.step("init")
        self.gpu.clef_close.side_effect = lambda: self.step("close")
        self.enterContext(patch.object(kernels, "load", return_value=(self.gpu, Mock())))
        self.enterContext(
            patch.multiple(
                runtime,
                check_cpu=lambda _: None,
                check_gpu=lambda _: {
                    "name": "test",
                    "capability": "8.9",
                    "build_target": "86-real",
                    "free": 20 << 30,
                },
                authorize=lambda *_, **kw: self.root,
                load_schema=lambda _: SimpleNamespace(JointSchemaHead=Head),
                load_file=read_head,
                ModelFiles=Files,
                Experts=Experts,
                ThreadPoolExecutor=Pool,
                inputs=SimpleNamespace(Processor=lambda _: None, encode=lambda *_: (None, [], [])),
            )
        )
        self.real_infer = runtime._Classifier.infer
        self.enterContext(patch.object(runtime._Classifier, "infer", infer))
        runtime.torch.get_default_dtype.return_value = runtime.torch.float32
        runtime.torch.empty.return_value.device.type = "cpu"
        runtime.torch.is_autocast_enabled.return_value = False
        cuda = runtime.torch.cuda
        cuda.Stream = Resource
        cuda.stream = stream
        cuda.synchronize = lambda: self.step("sync")
        cuda.empty_cache = self.empty_cache
        self.live_at_clear = []
        self.addCleanup(lambda: self.assertFalse(runtime._OWNER.locked()))

    def step(self, name):
        self.events.append(name)
        fault = self.failures.get(name)
        if isinstance(fault, BaseException):
            raise fault
        return fault

    def empty_cache(self):
        if not self.runtime._OWNER.locked():
            self.fail("released owner before clearing cache")
        self.live_at_clear.append(sum(ref() is not None for ref in self.refs))
        self.step("clear")

    def session(self):
        return self.runtime.classifier(self.root, warm=True)

    def test_warm_stop_between_tensors(self):
        from torifuda.weights import ModelFiles

        first, second = MagicMock(), MagicMock()
        files = SimpleNamespace(experts=[(first, None), (second, None)])
        ModelFiles.warm(files, Mock(side_effect=[False, True]))
        first.view.assert_called_once()
        second.view.assert_not_called()

    def check_released(self):
        self.assertFalse(self.runtime._OWNER.locked())
        self.assertEqual(self.live_at_clear, [0])
        self.assertEqual(self.events[-1], "clear")
        for pool in self.pools:
            with self.assertRaises(RuntimeError):
                pool.submit(lambda: None)

    def test_rejects_outer_torch_settings_before_init_and_each_decision(self):
        torch = self.runtime.torch

        def unsupported():
            return [
                patch.object(torch, "get_default_dtype", return_value=torch.float16),
                patch.object(torch.empty.return_value.device, "type", "meta"),
                patch.object(torch, "is_autocast_enabled", side_effect=lambda device: device == "cuda"),
                patch.object(torch, "is_autocast_enabled", side_effect=lambda device: device == "cpu"),
            ]

        with patch.object(self.runtime.kernels, "load", wraps=self.runtime.kernels.load) as load:
            for context in unsupported():
                with context, self.assertRaisesRegex(self.runtime.SetupError, "PyTorch"), self.session():
                    self.fail("unexpected startup")
            load.assert_not_called()
            self.assertIsNone(self.runtime._STREAMS)
        with self.session() as model:
            for context in unsupported():
                with context, self.assertRaisesRegex(self.runtime.SetupError, "PyTorch"):
                    model.decide({})
            self.assertNotIn("infer", self.events)
            self.assertTrue(model.decide({})["ok"])
        self.check_released()

    def test_cache_configuration(self):
        for value in ("large-base", "large-recent", "other", None, []):
            with (
                self.assertRaises(self.runtime.SetupError),
                self.runtime.classifier(self.root, expert_cache=value),
            ):
                self.fail("invalid cache")
        self.assertNotIn("files", self.events)
        for value in ("standard", "large-base", "large-recent"):
            with self.runtime.classifier(self.root, format="q4", expert_cache=value) as model:
                self.assertEqual(model.experts.requested, value)
                self.assertEqual(model.gpu["build_target"], "86-real")
            with self.assertRaisesRegex(RuntimeError, "closed"):
                _ = model.cache_status

    def test_large_base_checks_real_free_at_all_three_boundaries(self):
        e = importlib.import_module("torifuda.experts")
        cuda = e.torch.cuda
        startup = (11264 + 4050) << 20
        required = (8640 + 4096) << 20
        with self.assertRaisesRegex(e.SetupError, "large-base"):
            e.check_startup_cache("large-base", startup - 1)
        e.check_startup_cache("large-base", startup)
        e.check_startup_cache("large-recent", 11 << 30)
        cuda.memory_reserved.return_value = 9 << 30
        cuda.memory_allocated.return_value = 1 << 30
        cuda.empty_cache = Mock()
        cuda.mem_get_info.side_effect = [(required - 1, 0), (required - 1, 0)]
        with patch.object(e.torch, "empty") as allocate, self.assertRaisesRegex(e.SetupError, "large-base"):
            e.Experts(Mock(q4=True), Mock(), Mock(), Mock(), "large-base")
        allocate.assert_not_called()
        cuda.empty_cache.assert_called_once()
        for reserve in ((4096 << 20) - 1, 4096 << 20):
            cuda.mem_get_info.side_effect = [(required, 0), (reserve, 0)]
            with patch.object(e.torch, "empty") as allocate:
                if reserve < 4096 << 20:
                    with self.assertRaisesRegex(e.SetupError, "large-base"):
                        e.Experts(Mock(q4=True), Mock(), Mock(), Mock(), "large-base")
                else:
                    instance = e.Experts(Mock(q4=True), Mock(), Mock(), Mock(), "large-base")
                    self.assertEqual((instance.slots, instance.short_slots), (128, 16))
                self.assertEqual(allocate.call_args_list[0].args[0], (40, 128, 1769472))

    def test_large_recent_reclaim_failure_and_retry(self):
        e = importlib.import_module("torifuda.experts")
        cuda = e.torch.cuda
        cuda.empty_cache = Mock()
        cuda.OutOfMemoryError = type("MockOOM", (RuntimeError,), {})
        cuda.memory_reserved.return_value = 9 << 30
        cuda.memory_allocated.return_value = 1 << 30
        threshold = (5130 + 1024) << 20
        instance = e.Experts(Mock(q4=True), Mock(), Mock(), Mock(), "large-recent")
        with patch.object(e, "Recent", side_effect=lambda n, **kw: SimpleNamespace(slots=n)) as allocate:
            cuda.mem_get_info.side_effect = [(threshold - 1, 0), (threshold - 1, 0), (2100 << 20, 0)]
            instance.prepare(768)
            self.assertEqual(
                instance.status(),
                {
                    "requested": "large-recent",
                    "base": 68,
                    "short_limit": 76,
                    "recent": 16,
                    "reason": "large_space",
                    "optional_ooms": 0,
                },
            )
            previous = instance.status()
            instance.prepare(1)
            self.assertEqual(instance.status(), previous)
            self.assertEqual(allocate.call_count, 1)
            instance.prepare(769)
            self.assertIsNone(instance.recent)
            cuda.mem_get_info.side_effect = [(threshold, 0), (1024 << 20, 0)]
            instance.prepare(768)
            self.assertEqual(instance.recent.slots, 76)
            self.assertIsNone(instance.reason)
            instance.prepare(769)
            cuda.mem_get_info.side_effect = [(threshold, 0), ((1024 << 20) - 1, 0), (2100 << 20, 0)]
            instance.prepare(768)
            self.assertEqual((instance.reason, instance.recent.slots), ("large_headroom", 16))
            instance.prepare(769)
            cuda.mem_get_info.side_effect = [(threshold, 0), (2100 << 20, 0)] * 2
            allocate.side_effect = [
                cuda.OutOfMemoryError(),
                SimpleNamespace(slots=16),
                cuda.OutOfMemoryError(),
                cuda.OutOfMemoryError(),
            ]
            instance.prepare(768)
            self.assertEqual((instance.reason, instance.recent.slots), ("large_oom", 16))
            instance.prepare(769)
            instance.prepare(768)
            self.assertIsNone(instance.recent)
            self.assertEqual(instance.status()["optional_ooms"], 3)
            cuda.mem_get_info.side_effect = [(threshold, 0)]
            allocate.side_effect = RuntimeError("CUDA failure")
            with self.assertRaisesRegex(RuntimeError, "CUDA failure"):
                instance.prepare(768)

    def test_extra_cache_after_large_input(self):
        experts = importlib.import_module("torifuda.experts")
        cuda = experts.torch.cuda
        cuda.empty_cache = Mock()
        mib = 1 << 20
        cuda.memory_allocated.return_value = 9150 * mib
        cuda.memory_reserved.return_value = 10600 * mib
        # Before reclaiming small blocks, a 1,080 MiB allocation would leave 8 MiB.
        cuda.mem_get_info.side_effect = [(1088 * mib, 0), (2200 * mib, 0)]
        self.assertTrue(experts.extra_available(True))
        cuda.empty_cache.assert_called_once()
        cuda.mem_get_info.side_effect = [(1088 * mib, 0), (1500 * mib, 0)]
        self.assertFalse(experts.extra_available(True))
        cuda.empty_cache.reset_mock()
        cuda.mem_get_info.side_effect = [(1088 * mib, 0), (2300 * mib, 0), (300 * mib, 0)]
        self.assertTrue(experts.extra_available(False))
        self.assertTrue(experts.extra_available(True))
        self.assertFalse(experts.extra_available(True))
        cuda.empty_cache.assert_not_called()

    def test_bf16_extra_cache_headroom(self):
        experts = importlib.import_module("torifuda.experts")
        cuda = experts.torch.cuda
        mib = 1 << 20
        cuda.memory_allocated.return_value = 9430 * mib
        cuda.memory_reserved.return_value = 10226 * mib
        observed = 1275 * mib + 640 * 1024
        for initial, reclaimed, expected in (
            (observed, 2050 * mib, True),
            (observed, 1712 * mib - 1, False),
            (1712 * mib - 1, 1712 * mib, True),
        ):
            with self.subTest(initial=initial, reclaimed=reclaimed):
                cuda.empty_cache = Mock()
                cuda.mem_get_info.side_effect = [(initial, 0), (reclaimed, 0)]
                self.assertEqual(experts.extra_available(False), expected)
                cuda.empty_cache.assert_called_once_with()
        cuda.memory_reserved.return_value = 10600 * mib
        cuda.empty_cache = Mock()
        cuda.mem_get_info.side_effect = [(1200 * mib, 0), (2000 * mib, 0)]
        self.assertTrue(experts.extra_available(False))
        cuda.empty_cache.assert_called_once_with()
        cuda.empty_cache.reset_mock()
        cuda.mem_get_info.side_effect = [(1200 * mib - 1, 0), (1712 * mib, 0)]
        self.assertTrue(experts.extra_available(False))
        self.assertTrue(experts.extra_available(False))
        cuda.empty_cache.assert_not_called()

    def test_only_extra_cache_oom_is_optional(self):
        class MockOOM(RuntimeError):
            pass

        experts = importlib.import_module("torifuda.experts")
        experts.torch.cuda.OutOfMemoryError = MockOOM
        for q4, slots in ((False, 5), (True, 16)):
            e = experts.Experts.__new__(experts.Experts)
            e.requested, e.optional_ooms = "standard", 0
            e.share, e.cache, e.q4, e.recent = Mock(), Mock(shape=(40, 20, 123)), q4, None
            with (
                self.subTest(q4=q4),
                patch.object(experts, "extra_available", return_value=False) as available,
                patch.object(experts, "Recent", side_effect=MockOOM) as allocate,
            ):
                e.prepare(768)
                allocate.assert_not_called()
                self.assertIsNone(e.recent)
                available.return_value = True
                e.prepare(768)
                allocate.assert_called_once_with(slots, width=123, dtype=e.cache.dtype)
                self.assertIsNone(e.recent)
                allocate.side_effect = RuntimeError
                with self.assertRaises(RuntimeError):
                    e.prepare(768)
                allocate.side_effect = None
                e.prepare(768)
                self.assertIs(e.recent, allocate.return_value)
                e.prepare(769)
                self.assertIsNone(e.recent)
            with (
                patch.object(experts.torch, "empty", side_effect=MockOOM),
                self.assertRaises(MockOOM),
            ):
                experts.Experts(Mock(q4=q4), Mock(), Mock(), Mock())

    def test_partial_pair_and_reuse_after_interruption(self):
        one, compute, copy = Resource(), Resource(), Resource()
        primary = KeyboardInterrupt("second stream")
        with patch.object(
            self.runtime.torch.cuda, "Stream", side_effect=[one, primary, compute, copy]
        ) as create:
            with self.assertRaises(KeyboardInterrupt) as interrupted, self.session():
                self.fail("partial pair")
            self.assertIs(interrupted.exception, primary)
            self.assertIsNone(self.runtime._STREAMS)
            self.assertNotIn("files", self.events)
            with self.session() as model:
                self.assertIs(model.stream, compute)
                self.assertIs(model.experts.copy, copy)
            self.failures["files"] = KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt), self.session():
                self.fail("interrupted model load")
            self.failures.clear()
            with self.session() as retry:
                self.assertIs(retry.stream, compute)
                self.assertIs(retry.experts.copy, copy)
            self.assertEqual(create.call_count, 4)
        self.assertFalse(any(ref() is not None for ref in self.refs))

    def test_duplicate_stream_from_shared_pool(self):
        with (
            patch.object(self.runtime.torch.cuda, "Stream", return_value=Resource()),
            self.assertRaisesRegex(self.runtime.SetupError, "distinct"),
            self.session(),
        ):
            self.fail("duplicate stream")
        self.assertIsNone(self.runtime._STREAMS)
        with self.session() as retry:
            self.assertIsNot(retry.stream, retry.experts.copy)

    def test_serial_owners_on_different_threads(self):
        def other():
            with self.session() as model:
                return model.stream, model.experts.copy

        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.session() as model:
                pair = model.stream, model.experts.copy
                with self.assertRaisesRegex(self.runtime.SetupError, "Only one"):
                    pool.submit(other).result()
                self.assertTrue(pool.submit(model.decide, {}).result()["ok"])
            self.assertEqual(pair, pool.submit(other).result())

    def assert_restart_required(self):
        self.assertIsNone(self.runtime._STREAMS)
        with patch.object(self.runtime, "check_gpu") as check:
            with self.assertRaisesRegex(self.runtime.SetupError, "Restart"), self.session():
                self.fail("unsafe retry")
            check.assert_not_called()

    def test_unknown_cleanup_blocks_even_with_primary(self):
        for stage in ("sync", "close", "cpu", "gather", "clear", "leave stream"):
            with self.subTest(stage=stage), patch.object(self.runtime, "_RESTART", False):
                self.pools.clear()
                self.failures = {}
                first = ValueError("inference")
                try:
                    with self.session() as model:
                        self.failures = {"infer": first, stage: RuntimeError("private")}
                        model.decide({})
                except ValueError as exc:
                    self.assertIs(exc, first)
                    self.assertTrue(any("cleanup failed" in n for n in first.__notes__))
                else:
                    self.fail("lost primary")
                self.assert_restart_required()

    def test_unconfirmed_initialization_and_rollback(self):
        for failure in (KeyboardInterrupt(), b"attention: error / cleanup free: failed"):
            with self.subTest(failure=failure), patch.object(self.runtime, "_RESTART", False):
                self.failures = {"init": failure}
                with self.assertRaises((KeyboardInterrupt, RuntimeError)), self.session():
                    self.fail("unknown native state")
                self.assert_restart_required()
        self.failures = {"init": b"attention: allocation failed"}
        with self.assertRaisesRegex(RuntimeError, "allocation failed"), self.session():
            self.fail("failed initialization")
        self.failures.clear()
        with self.session():
            pass

    def test_raised_after_returned_native_success(self):
        checked = self.runtime.Kernels.checked
        for operation in ("init_v2", "close"):
            self.events.clear()
            error = KeyboardInterrupt(operation)

            def after(k, name, *args, operation=operation, error=error):
                checked(k, name, *args)
                if name == operation:
                    raise error

            with (
                patch.object(self.runtime.Kernels, "checked", after),
                self.assertRaises(KeyboardInterrupt) as caught,
                self.session(),
            ):
                pass
            self.assertIs(caught.exception, error)
            self.assertEqual(self.events.count("close"), 1)
            with self.session() as retry:
                self.assertTrue(retry.decide({})["ok"])

    def test_second_state_render_recursion_is_an_input_error(self):
        from torifuda.inputs import encode
        from torifuda.protocol import MODEL, Invalid

        schema = Mock()
        schema.render.return_value = "[]"
        schema.encode_record.side_effect = RecursionError
        processor = Mock()
        processor.tokenizer.max_bytes = 4096
        processor.tokenizer.reserved.search.return_value = None
        request = {"model": MODEL, "state": [], "questions": {"q": {"type": "noul"}}}
        with self.assertRaisesRegex(Invalid, "^invalid_request$"):
            encode(schema, processor, request)
        schema.encode_record.assert_called_once()

    def test_count_tokens_only_encodes(self):
        from torifuda.protocol import Invalid

        request = {"state": "example"}
        with self.session() as model:
            with patch.object(self.runtime.inputs, "encode") as encode:
                encode.return_value = (SimpleNamespace(input_ids=range(42)), [], [(3, 4)])
                self.assertEqual(model.count_tokens(request), {"input_tokens": 42, "image_tokens": 12})
                encode.assert_called_once_with(model.schema, model.processor, request)
                encode.side_effect = Invalid("too_many_tokens")
                with self.assertRaisesRegex(ValueError, "too_many_tokens"):
                    model.count_tokens(request)
            self.assertNotIn("infer", self.events)
            self.assertEqual(model.decide({}), {"ok": True})
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.count_tokens(request)

    def test_owner_and_normal_exit(self):
        with self.session() as model:
            with self.assertRaises(self.runtime.SetupError), self.session():
                self.fail("duplicate owner")
            self.assertEqual(model.decide({}), {"ok": True})
            self.assertNotIn("close", self.events)
        self.assertEqual(self.events[-5:], ["cpu", "gather", "sync", "close", "clear"])
        self.check_released()
        self.assertFalse(model.active)
        for name in ("files", "w", "head", "experts", "executor", "k", "stream"):
            self.assertIsNone(getattr(model, name), name)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.decide({})

    def test_environment_on_each_open_and_before_prefill(self):
        key = "STRATA_Q4_NO_CHUNK"
        with patch.dict(os.environ, {key: ""}), patch.object(self.runtime, "authorize") as authorize:
            with self.assertRaisesRegex(self.runtime.SetupError, key), self.session():
                self.fail("invalid environment")
            authorize.assert_not_called()
            self.assertEqual(self.events, [])
        with self.session() as model:
            with patch.dict(os.environ, {key: "0"}), self.assertRaisesRegex(self.runtime.SetupError, key):
                model.decide({})
            self.assertNotIn("infer", self.events)
            self.assertEqual(model.decide({}), {"ok": True})
        with (
            patch.dict(os.environ, {key: "1"}),
            self.assertRaisesRegex(self.runtime.SetupError, key),
            self.session(),
        ):
            self.fail("changed environment")
        with self.session() as model:
            self.assertEqual(model.decide({}), {"ok": True})

    def test_bad_native_record_before_weights_and_init(self):
        error = self.runtime.SetupError("stale")
        with (
            patch.object(self.runtime.kernels, "load", side_effect=error),
            self.assertRaisesRegex(self.runtime.SetupError, "stale"),
            self.session(),
        ):
            self.fail("bad build")
        self.assertNotIn("files", self.events)
        self.assertNotIn("init", self.events)
        self.check_released()

    def test_interrupt_with_device_weights_then_reopen(self):
        held = []
        for stage in ("read head", "assign head"):
            with self.subTest(stage=stage):
                self.live_at_clear.clear()
                self.events.clear()
                primary = KeyboardInterrupt()
                self.failures = {stage: primary}
                try:
                    with self.session():
                        self.fail("yielded a partial model")
                except KeyboardInterrupt as exc:
                    self.assertIs(exc, primary)
                    held.append(exc)
                self.check_released()
                self.assertNotIn("init", self.events)
                self.assertNotIn("close", self.events)
                self.assertLess(self.events.index("sync"), self.events.index("clear"))
        self.failures.clear()
        with self.session():
            self.assertEqual(len(held), 2)
        self.assertEqual(self.live_at_clear, [0, 0])

    def test_partial_construction(self):
        for stage in ("files", "head", "init", "start gather", "start cpu", "experts", "sync", "warm"):
            with self.subTest(stage=stage), patch.object(self.runtime, "_RESTART", False):
                self.events.clear()
                self.pools.clear()
                self.live_at_clear.clear()
                primary = ValueError(stage)
                self.failures = {stage: primary}
                try:
                    with self.session():
                        self.fail("yielded a partial model")
                except ValueError as exc:
                    self.assertIs(exc, primary)
                self.check_released()
                self.assertEqual(self.events.count("close"), int(stage not in ("files", "head", "init")))
                self.assertEqual(self.events.count("cpu") + self.events.count("gather"), len(self.pools))

    def test_failed_native_init_does_not_close_another_owner(self):
        self.failures["init"] = b"invalid mixer capacity"
        with self.assertRaisesRegex(RuntimeError, "init_v2"), self.session():
            self.fail("opened despite failed initialization")
        self.assertNotIn("close", self.events)
        self.check_released()

    def test_inference_error_and_retry_while_holding_exception(self):
        primary = ValueError("primary")
        self.failures["infer"] = primary
        try:
            with self.session() as model:
                model.decide({})
        except ValueError as exc:
            self.assertIs(exc, primary)
            self.assertFalse(model.active)
            self.check_released()
            self.failures.clear()
            with self.session() as retry:
                self.assertTrue(retry.decide({})["ok"])
        else:
            self.fail("missing primary failure")
        self.assertEqual(self.live_at_clear, [0, 0])

    def test_close_only(self):
        self.failures["close"] = b"failed"
        with self.assertRaisesRegex(RuntimeError, "close failed"), self.session():
            pass
        self.check_released()
        self.assert_restart_required()

    def test_cache_error_alone_fails_the_context(self):
        self.failures["clear"] = MemoryError("clear")
        with self.assertRaises(MemoryError), self.session():
            pass
        self.check_released()

    def test_warm_and_close_fail(self):
        primary = ValueError("warm")
        self.failures = {"warm": primary, "close": b"private"}
        with self.assertRaises(ValueError) as caught, self.session():
            self.fail("yielded a partial model")
        self.assertIs(caught.exception, primary)
        self.assertIn("close", str(primary.__notes__))
        self.check_released()

    def test_cli_shows_only_safe_cleanup_notes(self):
        def run(args):
            with self.session() as model:
                model.decide({"state": "private"})

        primary = ValueError("private")
        primary.add_note("private")
        self.failures = {"infer": primary, "close": b"private", "clear": RuntimeError("private")}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli, "run", run), redirect_stderr(err), redirect_stdout(out):
            self.assertEqual(cli.main(["decide", "--source", "."]), 1)
        self.assertFalse(out.getvalue())
        self.assertNotIn("private", err.getvalue())
        for detail in ("ValueError", "native close", "empty cache"):
            self.assertIn(detail, err.getvalue())
        self.check_released()

    def test_cli_preserves_errors_with_non_list_notes(self):
        def run(args):
            with self.session():
                raise primary

        self.failures["close"] = b"private"
        for notes in (None, 17):
            with self.subTest(notes=notes), patch.object(self.runtime, "_RESTART", False):
                primary = ValueError("private-test")
                primary.__notes__ = notes
                out, err = io.StringIO(), io.StringIO()
                with patch.object(cli, "run", run), redirect_stderr(err), redirect_stdout(out):
                    self.assertEqual(cli.main(["decide", "--source", "."]), 1)
                self.assertFalse(out.getvalue())
                self.assertIn("ValueError", err.getvalue())
                self.assertNotIn("private", err.getvalue())
                self.assertIs(primary.__notes__, notes)
                self.assertFalse(self.runtime._OWNER.locked())
        self.assertEqual(self.live_at_clear, [0, 0])

    def test_primary_and_multiple_cleanup_errors(self):
        primary = ValueError("primary")
        self.failures = {"infer": primary, "close": b"private"}
        for name in ("cpu", "gather", "clear"):
            self.failures[name] = RuntimeError("private")
        try:
            with self.session() as model:
                self.failures["sync"] = RuntimeError("private")
                model.decide({"state": "private"})
        except ValueError as exc:
            self.assertIs(exc, primary)
            notes = " ".join(exc.__notes__).lower()
            self.assertNotIn("private", notes)
            for label in ("cpu", "gather", "sync", "close", "cache"):
                self.assertIn(label, notes)
        else:
            self.fail("lost inference failure")
        self.assertEqual(self.events[-5:], ["cpu", "gather", "sync", "close", "clear"])
        self.check_released()

    def test_first_cleanup_error_wins(self):
        primary = RuntimeError("pool")
        self.failures = {"cpu": primary, "close": b"private", "clear": ValueError("private")}
        with self.assertRaises(RuntimeError) as caught, self.session():
            pass
        self.assertIs(caught.exception, primary)
        self.assertEqual(len(primary.__notes__), 3)
        self.check_released()

    def test_stream_exit_during_inference(self):
        primary = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt) as caught, self.session() as model:
            self.failures = {"infer": primary, "leave stream": RuntimeError("private")}
            model.decide({})
        self.assertIs(caught.exception, primary)
        self.assertIn("stream", str(primary.__notes__))
        self.assertNotIn("private", str(primary.__notes__))
        self.check_released()

    def test_caught_inference_failure_drains_workers_before_free(self):
        pending = threading.Event()
        with self.session() as model:
            self.failures["infer"] = RuntimeError("inference")
            model.executor.submit(lambda: (pending.wait(timeout=5), self.step("worker")))
            try:
                with self.assertRaisesRegex(RuntimeError, "inference"):
                    model.decide({})
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    model.decide({})
            finally:
                pending.set()
        self.assertLess(self.events.index("worker"), self.events.index("close"))
        self.check_released()

    def test_batch_contract(self):
        from torifuda.protocol import Invalid

        def encode(_, __, value):
            if value is None:
                raise Invalid("invalid_request")
            return None, [], []

        with self.session() as model, patch.object(self.runtime.inputs, "encode", side_effect=encode) as fn:
            for value in (None, (), {}, "s", [], [{}] * 9):
                with self.assertRaises(ValueError):
                    model.decide_many(value)
            fn.assert_not_called()
            record = {"state": ["x"]}
            data = [record, None] * 4
            self.assertEqual(model.decide_many(data), [{"ok": True}, {"error": "invalid_request"}] * 4)
            self.assertEqual(data, [{"state": ["x"]}, None] * 4)
            self.assertEqual(model.decide_many([record]), [model.decide(record)])
            self.assertEqual(model.classify_many([record]), [{"ok": True, "raw": {}}])
            with ThreadPoolExecutor(1) as pool:
                self.assertEqual(pool.submit(model.decide_many, [record]).result(), [{"ok": True}])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.decide_many([{}])
        self.check_released()

    def test_batch_snapshot_is_bounded_and_used_for_execution(self):
        from torifuda.protocol import Invalid

        def encode(_, __, item):
            if item is None:
                raise Invalid("invalid_request")
            return None, [], []

        class Oversized(list):
            def copy(self):
                raise AssertionError("unbounded copy")

            def __len__(self):
                return 1

        with self.session() as model, patch.object(self.runtime.inputs, "encode", side_effect=encode) as fn:
            record = {"state": ["x"]}
            for call, ok in (
                (model.classify_many, {"ok": True, "raw": {}}),
                (model.decide_many, {"ok": True}),
            ):
                for invalid in (None, (), {}, [], [record] * 9, Oversized([record] * 100_000)):
                    with self.assertRaises(ValueError):
                        call(invalid)
                fn.assert_not_called()
                for size in (0, 9):
                    batch = [record]

                    def change(items=batch, n=size):
                        items[:] = [None] * n

                    with (
                        self.subTest(call=call.__name__, size=size),
                        patch.object(self.runtime, "check_environment", change),
                    ):
                        self.assertEqual(call(batch), [ok])
                        self.assertEqual(len(batch), size)
                        self.assertIs(fn.call_args.args[-1], record)
                self.assertEqual(call([record, None] * 4), [ok, {"error": "invalid_request"}] * 4)
                self.assertEqual(call([record]), [ok])
                self.assertEqual(fn.call_count, 11)
                fn.reset_mock()
        self.check_released()

    def test_batch_fatal_closes_classifier(self):
        with self.session() as model:
            self.failures["infer"] = RuntimeError("CUDA")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                model.decide_many([{}, {}])
            self.assertEqual(self.events.count("infer"), 1)
            for call, arg in ((model.decide, {}), (model.decide_many, [{}])):
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    call(arg)
        self.check_released()

    def test_shared_plan_keeps_local_positions_and_waits_for_each_tile(self):
        module = importlib.import_module("torifuda.experts")
        expert = module.Experts.__new__(module.Experts)
        expert.tile, expert.slots = 8, 68
        expert.ordered = np.empty(256, dtype=np.int32)
        expert.indices = np.full((1, 256), -1, dtype=np.int32)
        metadata = np.empty(256 * 9 * 2, dtype=np.int32)
        expert.maps = MagicMock()
        expert.maps.numpy.return_value = metadata
        expert.maps.__getitem__.side_effect = lambda s: Mock(cuda=Mock(return_value=metadata[s].copy()))

        # Simulate clef_plan for one use of each distinct ID. Reuse the
        # same ordered buffer as native_plan and pad each position to eight.
        def plan(routes, slots, start):
            flat = routes.ravel()
            order = flat.argsort()
            expert.ordered[: len(flat)] = flat[order]
            pos = metadata[start : start + flat.size * 8].reshape(-1, 8)
            pos.fill(-1)
            pos[:, 0] = order
            groups = [
                module.Group(expert.ordered[i : i + 8], pos[i : i + 8], False) for i in range(0, flat.size, 8)
            ]
            return groups, pos.size

        expert.native_plan = plan
        # Cold first input touches only 8 experts. The second fills all
        # 256 rows, including a tile that depends on the last transfer.
        first = np.arange(248, 256, dtype=np.int32)[::-1]
        second = np.arange(256, dtype=np.int32)[::-1]
        routes = np.concatenate([first, second]).reshape(-1, 8)
        for warm in (False, True):
            expert.hits = expert.active = 0
            if warm:
                expert.indices[0, first] = np.arange(8)
            before = expert.indices.copy()
            with patch.object(module, "np", np):
                base, prime, missing, maps, jobs = expert._shared_plan(0, routes, [1, 32])
            self.assertEqual((base, prime), (8, 0) if warm else (0, 8))
            self.assertEqual((expert.active, expert.hits), (264, 16 if warm else 8))
            self.assertEqual(expert.indices.tolist(), before.tolist())
            pool = np.concatenate([first, missing]) if warm else missing
            self.assertEqual(sorted(pool), list(range(256)))
            self.assertEqual(len(jobs[31 if warm else 32]), 1)
            self.assertEqual(sum(map(len, jobs)), 33)
            for ready, tiles in enumerate(jobs):
                for seq, off, size, cols, rows, index in tiles:
                    self.assertEqual((size, cols, rows), (8, 8, 1))
                    local = maps[off : off + size * cols].reshape(size, cols)[:, 0]
                    slots = maps[index : index + size]
                    self.assertEqual(pool[slots].tolist(), (first, second)[seq][local].tolist())
                    self.assertEqual(ready, max(0, 1 + (slots.max() - base) // 8))

    def test_q4_pool_allocation_boundary(self):
        e = importlib.import_module("torifuda.experts")
        expert = e.Experts.__new__(e.Experts)
        expert.recent = object()
        expert.optional_ooms = 0
        expert.share = Mock(job=None)
        expert.requested = "standard"
        expert.q4 = True
        expert.reset = Mock()
        cuda = e.torch.cuda
        cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        with patch.object(e, "room_for", return_value=0), patch.object(e.torch, "empty") as create:
            self.assertIsNone(expert.shared_pool(4096))
            self.assertIsNone(expert.recent)
            create.assert_not_called()
        with patch.object(e, "room_for", return_value=3 << 30), patch.object(e.torch, "empty") as create:
            create.side_effect = cuda.OutOfMemoryError()
            self.assertIsNone(expert.shared_pool(1024))
            self.assertEqual(expert.optional_ooms, 1)
            create.side_effect = RuntimeError("CUDA")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                expert.shared_pool(1024)
            create.side_effect = None
            cuda.mem_get_info.return_value = (3 << 30, 0)
            self.assertIs(expert.shared_pool(1024), create.return_value)
            self.assertEqual(create.call_args.args[0], (256, 1769472))

    def test_ordered_token_groups_and_serial_fallback(self):
        from torifuda.protocol import Invalid

        def encode(schema, processor, n):
            if n > 4096:
                raise Invalid("too_many_tokens")
            return SimpleNamespace(input_ids=range(n)), [], []

        with (
            self.runtime.classifier(self.root, format="q4") as model,
            patch.object(self.runtime.inputs, "encode", side_effect=encode),
        ):
            model.experts.shared_pool = Mock(return_value=None)
            reply = model.decide_many([768, 769, 4097, 2559, 3177, 9, 4096, 1])
            self.assertEqual(reply, [{"ok": True}] * 2 + [{"error": "too_many_tokens"}] + [{"ok": True}] * 5)
            self.assertEqual([c.args for c in model.experts.shared_pool.call_args_list], [(4096,), (3186,)])
            self.assertEqual(self.events.count("infer"), 7)
            model.experts.shared_pool.side_effect = RuntimeError("CUDA")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                model.decide_many([10, 10])
            with self.assertRaisesRegex(RuntimeError, "closed"):
                model.decide({})
        self.check_released()

    def test_shared_failure_clears_retained_pool_and_never_retries(self):
        def allocate(_):
            pool = Resource()
            self.refs.append(weakref.ref(pool))
            return pool

        def fail(items, pool):
            self.assertEqual(len(items), 2)
            self.assertIs(pool, self.refs[-1]())
            raise RuntimeError("merge failed")

        with self.runtime.classifier(self.root, format="q4") as model:
            model.experts.shared_pool = allocate
            model._run = fail
            self.runtime.inputs.encode = lambda *args: (SimpleNamespace(input_ids=[1]), [], [])
            try:
                model.decide_many([{}, {}])
            except RuntimeError as exc:
                retained = exc
                self.assertEqual(str(exc), "merge failed")
                self.assertIsNotNone(self.refs[-1]())
            else:
                self.fail("silent retry")
            with self.assertRaisesRegex(RuntimeError, "closed"):
                model.decide_many([{}])
        self.assertNotIn("infer", self.events)
        self.assertIsNotNone(retained.__traceback__)
        self.check_released()

    def test_pool_survives_caller_clearing_frames_until_sync(self):
        for clear, sync_fault in ((False, False), (True, False), (True, True)):
            with self.subTest(clear=clear, sync_fault=sync_fault):
                self.check_transfer_lifetime(clear, sync_fault)

    def check_transfer_lifetime(self, clear, sync_fault):
        refs, events = [], []
        primary = KeyboardInterrupt()
        e = importlib.import_module("torifuda.experts")

        class Tile(Resource):
            def __getitem__(self, key):
                return self

        def allocate(tokens):
            pool = Tile()
            refs.append(weakref.ref(pool))
            return pool

        def interrupt(layer, ids, host, dest, threads):
            self.assertIs(dest, refs[0]())
            events.append("submit")
            raise primary

        def run(items, pool):
            ex = model.experts
            ex.tile, ex.serial, ex.recent = 8, 0, None
            ex.filled = [SimpleNamespace(synchronize=lambda: None, record=lambda _: events.append("record"))]
            ex.host = [[1]]
            ex.transfer = interrupt
            ex._shared_plan = lambda *_: (0, 0, [1], None, [[]])
            e.Experts.shared_layer(ex, 0, [SimpleNamespace(size=lambda _: 1)] * 2, None, pool)

        def sync():
            if events != ["submit"]:
                return
            events.append(("sync", refs[0]() is not None))
            if sync_fault:
                raise RuntimeError("sync failed")

        runtime = self.runtime
        with (
            patch.object(runtime, "_UNDRAINED", None, create=True),
            patch.object(runtime, "_RESTART", False),
            patch.object(runtime.torch.cuda, "synchronize", sync),
            patch.object(runtime.inputs, "encode", lambda *_: (SimpleNamespace(input_ids=[1]), [], [])),
        ):
            with (
                self.assertRaises(KeyboardInterrupt) as raised,
                runtime.classifier(self.root, format="q4") as model,
            ):
                model.experts.shared_pool = allocate
                model.experts.copy = Mock()
                model._run = run
                try:
                    model.classify_many([{}, {}])
                except KeyboardInterrupt as exc:
                    self.assertIs(exc, primary)
                    if clear:
                        traceback.clear_frames(exc.__traceback__)
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        model.decide_many([{}, {}])
                    raise
                else:
                    self.fail("lost interrupt")
            self.assertIs(raised.exception, primary)
            self.assertEqual(events, ["submit", ("sync", True)])
            self.assertEqual(len(refs), 1)
            if sync_fault:
                self.assertIn("CUDA sync", str(primary.__notes__))
                self.assert_restart_required()
                self.assertIsNotNone(refs[0]())
            else:
                self.assertIsNone(refs[0]())
                with self.session() as retry:
                    self.assertTrue(retry.decide({})["ok"])

    def test_singleton_and_large_base_use_single_inference(self):
        for cache in ("large-base", "large-recent", "standard"):
            with self.runtime.classifier(self.root, format="q4", expert_cache=cache) as model:
                model.experts.shared_pool = Mock(side_effect=AssertionError("unexpected sharing"))
                self.assertEqual(model.decide_many([{}]), [model.decide({})])
                if cache == "large-base":
                    self.assertEqual(model.decide_many([{}, {}]), [{"ok": True}] * 2)
                model.experts.shared_pool.assert_not_called()
        self.assertEqual(self.live_at_clear, [0, 0, 0])

    def test_recent_groups_flush_before_long_inputs_and_resume(self):
        from torifuda.protocol import Invalid

        def encode(_, __, n):
            if n > 4096:
                raise Invalid("too_many_tokens")
            return SimpleNamespace(input_ids=range(n)), [], []

        def run(items, pool):
            calls.append(([i[0] for i in items], pool))
            return [({"n": i[0]}, {}) for i in items]

        with (
            self.runtime.classifier(self.root, format="q4", expert_cache="large-recent") as model,
            patch.object(self.runtime.inputs, "encode", side_effect=encode),
        ):
            calls = []
            model.experts.prepare = Mock()
            model.experts.shared_pool = Mock(side_effect=lambda tokens: tokens)
            model._run = run
            values = [4097, 768, 12, 769, 4096, 5, 3, 4]
            replies = model.decide_many(values)
            self.assertEqual(
                replies,
                [
                    {"error": "too_many_tokens"},
                    {"n": 768},
                    {"n": 12},
                    {"ok": True},
                    {"ok": True},
                    {"n": 5},
                    {"n": 3},
                    {"n": 4},
                ],
            )
            self.assertEqual(calls, [([768, 12], 780), ([5, 3, 4], 12)])
            calls.clear()
            model.decide_many([768] * 5 + [256, 1, 1])
            self.assertEqual(calls, [([768] * 5 + [256], 4096), ([1, 1], 2)])
            calls.clear()
            model.experts.prepare.reset_mock()
            model.experts.shared_pool.side_effect = None
            model.experts.shared_pool.return_value = None
            self.assertEqual(model.decide_many([2, 3]), [{"n": 2}, {"ok": True}])
            self.assertEqual(calls, [([2], None)])
            model.experts.prepare.assert_called_once_with(2)
            model._run = Mock(side_effect=Invalid("internal"))
            with self.assertRaisesRegex(Invalid, "internal"):
                model.decide_many([2, 3])
            with self.assertRaisesRegex(RuntimeError, "closed"):
                model.decide_many([2, 3])
        self.check_released()

    @contextmanager
    def batch_cache(self, profile):
        from torifuda import experts
        from torifuda.protocol import Invalid

        def encode(_, __, n):
            if n is None:
                raise Invalid("invalid_request")
            return SimpleNamespace(input_ids=range(n)), [], []

        def run(items, pool):
            seen.append(([i[0] for i in items], pool is not None, model.experts.status()["reason"]))
            return [({"n": i[0]}, {"p": 0.123456}) for i in items]

        seen = []
        cuda = experts.torch.cuda
        cuda.OutOfMemoryError = type("MockOOM", (RuntimeError,), {})
        cuda.mem_get_info.return_value = (1 << 40, 0)
        with (
            self.runtime.classifier(self.root, format="q4", expert_cache=profile) as model,
            patch.object(self.runtime._Classifier, "infer", self.real_infer),
            patch.object(self.runtime, "_check_torch_settings"),
            patch.object(self.runtime.inputs, "encode", encode),
            patch.object(experts, "Recent", side_effect=lambda n, **kw: SimpleNamespace(slots=n)),
            patch.object(experts, "extra_available", return_value=True),
        ):
            model.experts = experts.Experts(Mock(q4=True), Mock(), Mock(), Mock(), profile)
            model._run = run
            yield model, experts, seen

    def test_large_base_serial_boundaries_and_invalid_first(self):
        with self.batch_cache("large-base") as (model, _, seen):
            model.experts.shared_pool = Mock(side_effect=AssertionError("unexpected sharing"))
            self.assertEqual(model.decide_many([None]), [{"error": "invalid_request"}])
            self.assertEqual(model.cache_status["reason"], "not_started")
            self.assertEqual(model.decide(768), {"n": 768})
            first = model.experts.recent
            self.assertEqual(first.slots, 16)
            self.assertEqual(
                model.decide_many([769, 768, None, 4096, 5, 6]),
                [{"n": 769}, {"n": 768}, {"error": "invalid_request"}, {"n": 4096}, {"n": 5}, {"n": 6}],
            )
            self.assertEqual(
                seen, [([n], False, "long_input" if n > 768 else None) for n in (768, 769, 768, 4096, 5, 6)]
            )
            self.assertIsNot(first, model.experts.recent)
            self.assertEqual((model.cache_status["base"], model.cache_status["recent"]), (128, 16))
            self.assertNotIn("sharing", model.cache_status)
            model.experts.shared_pool.assert_not_called()
        self.check_released()

    def test_large_base_mandatory_oom_closes_without_fallback(self):
        from torifuda import experts

        cuda = experts.torch.cuda
        cuda.OutOfMemoryError = type("MockOOM", (RuntimeError,), {})
        cuda.mem_get_info.return_value = (20 << 30, 0)
        shapes = []
        original = experts.torch.empty

        def allocate(shape, **kwargs):
            if shape == 0:
                return original(0)
            shapes.append(shape)
            raise cuda.OutOfMemoryError("required base")

        def create(files, *args):
            files.q4 = True
            return experts.Experts(files, *args)

        with (
            patch.object(self.runtime, "Experts", create),
            patch.object(experts.torch, "empty", allocate),
            self.assertRaisesRegex(cuda.OutOfMemoryError, "required base"),
            self.runtime.classifier(self.root, format="q4", expert_cache="large-base"),
        ):
            self.fail("mandatory cache unavailable")
        self.assertEqual(shapes, [(40, 128, 1769472)])
        self.assertEqual(self.events.count("close"), 1)
        self.check_released()
        with self.runtime.classifier(self.root, format="q4") as model:
            self.assertTrue(model.decide({})["ok"])

    def test_sharing_reason_during_fallback_then_single_then_shared(self):
        for profile in ("standard", "large-recent"):
            large = profile == "large-recent"
            reasons = ["shared_space", "shared_oom", "shared_headroom"]
            for reason in reasons:
                with self.subTest(profile=profile, reason=reason), self.batch_cache(profile) as (m, e, seen):
                    self.assertNotIn("sharing", m.cache_status)
                    m.decide(1)
                    cuda = e.torch.cuda
                    free = 0 if reason == "shared_space" else 1 << 40
                    if reason == "shared_headroom":
                        cuda.mem_get_info.return_value = (e.RECENT_RESERVE, 0)
                    with (
                        patch.object(e, "room_for", return_value=free),
                        patch.object(e.torch, "empty") as alloc,
                    ):
                        if reason == "shared_oom":
                            alloc.side_effect = cuda.OutOfMemoryError()
                        self.assertEqual(m.decide_many([23, 24]), [{"n": 23}, {"n": 24}])
                        self.assertEqual(alloc.call_count, int(free > 0))
                    self.assertEqual(seen[1:], [([23], False, reason), ([24], False, reason)])
                    self.assertEqual(m.cache_status["reason"], reason)
                    self.assertEqual(m.cache_status["sharing"], [reason])
                    self.assertEqual(m.cache_status["optional_ooms"], int(reason == "shared_oom"))
                    cuda.mem_get_info.return_value = (1 << 40, 0)
                    self.assertEqual(m.classify(3), ({"n": 3}, {"p": 0.123456}))
                    self.assertNotIn("sharing", m.cache_status)
                    self.assertIsNone(m.cache_status["reason"])
                    self.assertEqual(m.cache_status["recent"], 76 if large else 16)
                    m.decide_many([1, 2])
                    self.assertEqual(seen[-1], ([1, 2], True, None if large else "shared"))
                    self.assertEqual(m.cache_status["sharing"], ["shared"])
                    self.assertEqual(m.cache_status["recent"], 76 if large else 0)

    def test_mixed_sharing_groups_and_invalid_entries(self):
        with self.batch_cache("standard") as (m, e, seen):
            admission = []

            def room(required):
                admission.append(m.experts.reason)
                return 0 if len(admission) == 2 else required

            with patch.object(e, "room_for", room):
                values = [2000, None, 2096, 2048, 2048, 3000, 1096, 7]
                results = m.classify_many(values)
            self.assertEqual(admission, [None] * 3)
            self.assertEqual([r.get("n") for r in results], values)
            self.assertEqual(results[1], {"error": "invalid_request"})
            self.assertEqual(seen[1:3], [([2048], False, "shared_space")] * 2)
            self.assertEqual(seen[-1], ([7], False, None))
            self.assertEqual(m.cache_status["sharing"], ["shared", "shared_space", "shared"])
            m.cache_status["sharing"].clear()
            self.assertEqual(len(m.cache_status["sharing"]), 3)
            self.assertEqual(m.decide_many([None]), [{"error": "invalid_request"}])
            self.assertNotIn("sharing", m.cache_status)
            self.assertEqual(m.decide_many([8]), [{"n": 8}])
            self.assertNotIn("sharing", m.cache_status)

    def test_reduced_cache_retention_and_retry_within_fallback(self):
        with self.batch_cache("large-recent") as (m, e, seen):
            with patch.object(e, "room_for", side_effect=[0, 1 << 40, 1 << 40]) as room:
                m.decide_many([1, 2])
                self.assertEqual(m.cache_status["sharing"], ["large_space"])
                m.decide(3)
                self.assertEqual((m.cache_status["recent"], m.cache_status["reason"]), (16, "large_space"))
                room.assert_called_once()
                m.decide(769)
                self.assertEqual((m.cache_status["recent"], m.cache_status["reason"]), (0, "long_input"))
                m.decide_many([4, 5])
                self.assertEqual(m.cache_status["recent"], 76)
                self.assertEqual(m.cache_status["sharing"], ["shared"])
            m.decide(769)
            with (
                patch.object(e, "room_for", side_effect=[0, 1 << 40]),
                patch.object(e, "extra_available", return_value=False),
            ):
                m.decide_many([6, 7])
            self.assertEqual(seen[-2:], [([6], False, "large_space"), ([7], False, "large_space")])
            self.assertEqual(m.cache_status["recent"], 76)
            self.assertEqual(m.cache_status["sharing"], ["large_space"])
            m.decide_many([8])
            self.assertIsNone(m.cache_status["reason"])
            self.assertNotIn("sharing", m.cache_status)

    def test_standard_pool_headroom_before_inference(self):
        with self.batch_cache("standard") as (m, e, seen):
            reserve = e.RECENT_RESERVE + (4096 << 17)
            required = reserve + (432 << 20)
            cuda = e.torch.cuda
            pools = []

            def allocate(*args, **kwargs):
                pool = Resource()
                pools.append(weakref.ref(pool))
                return pool

            with (
                patch.object(e.torch, "empty", allocate),
                patch.object(cuda, "empty_cache", lambda: self.assertIsNone(pools[-1]())),
                patch.object(
                    cuda,
                    "mem_get_info",
                    side_effect=[(n, 0) for n in (required, reserve - 1, required, reserve)],
                ) as read,
            ):
                m.decide_many([3328, 768])
                self.assertEqual(
                    seen, [([3328], False, "shared_headroom"), ([768], False, "shared_headroom")]
                )
                self.assertEqual(m.cache_status["recent"], 16)
                self.assertEqual(m.cache_status["optional_ooms"], 0)
                self.assertEqual(m.cache_status["sharing"], ["shared_headroom"])
                m.decide_many([3328, 768])
                self.assertEqual(read.call_count, 4)
                self.assertEqual(seen[-1], ([3328, 768], True, "shared"))
                self.assertEqual(m.cache_status["sharing"], ["shared"])
                self.assertEqual(m.cache_status["recent"], 0)
                self.assertEqual(len(pools), 2)
                self.assertIsNone(pools[-1]())

    def test_recent_pool_admission_preserves_cache(self):
        e = importlib.import_module("torifuda.experts")
        cuda = e.torch.cuda
        cuda.empty_cache = Mock()
        cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        instance = e.Experts(Mock(q4=True), Mock(), Mock(), Mock(), "large-recent")
        reserve = e.RECENT_RESERVE + (4096 << 17)
        with patch.object(e, "room_for") as free, patch.object(e.torch, "empty") as create:
            for cache in (None, SimpleNamespace(slots=16)):
                instance.recent = cache
                self.assertIsNone(instance.shared_pool(4096))
                self.assertIs(instance.recent, cache)
            free.assert_not_called()
            cache = instance.recent = SimpleNamespace(slots=76)
            required = reserve + 256 * e.STRIDE
            free.return_value = required - 1
            self.assertIsNone(instance.shared_pool(4096))
            self.assertEqual(instance.reason, "shared_space")
            create.assert_not_called()
            free.return_value = required
            create.side_effect = cuda.OutOfMemoryError()
            self.assertIsNone(instance.shared_pool(4096))
            self.assertEqual(instance.reason, "shared_oom")
            create.side_effect = RuntimeError("CUDA")
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                instance.shared_pool(4096)
            create.side_effect = None
            cuda.mem_get_info.side_effect = [(reserve - 1, 0), (reserve, 0)]
            self.assertIsNone(instance.shared_pool(4096))
            self.assertEqual(instance.reason, "shared_headroom")
            self.assertIs(instance.shared_pool(4096), create.return_value)
            self.assertIsNone(instance.reason)
            self.assertEqual(instance.optional_ooms, 1)
            self.assertIs(instance.recent, cache)
            self.assertEqual(instance.status()["recent"], 76)

    def test_recent_valid_width_and_internal_failure(self):
        def encode(_, __, request):
            return SimpleNamespace(input_ids=[1]), [], []

        with (
            self.runtime.classifier(self.root, format="q4", expert_cache="large-recent") as model,
            patch.object(self.runtime.inputs, "encode", side_effect=encode),
        ):
            model.experts.prepare = Mock()
            model.experts.shared_pool = Mock(return_value=Resource())
            model._run = Mock(side_effect=lambda items, _: [({"n": item[0]}, {}) for item in items])
            for width in (0, 9):
                with self.assertRaises(ValueError):
                    model.classify_many(list(range(width)))
            self.assertEqual(model.decide_many([1]), [{"ok": True}])
            model.experts.shared_pool.assert_not_called()
            for width in range(2, 9):
                values = list(range(width))
                reply = model.decide_many(values)
                self.assertEqual(reply, [{"n": v} for v in values])
                self.assertEqual(values, list(range(width)))
                model.experts.shared_pool.assert_called_with(width)
            model._run.side_effect = RuntimeError("after transfer")
            with self.assertRaisesRegex(RuntimeError, "after transfer"):
                model.decide_many([1, 2])
            with self.assertRaisesRegex(RuntimeError, "closed"):
                model.decide_many([1, 2])
            self.assertEqual(self.events.count("infer"), 1)
        self.check_released()
