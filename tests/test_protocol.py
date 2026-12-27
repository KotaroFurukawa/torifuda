"""Contract checks using a fixed classifier, entirely offline."""

import base64
import io
import json
import subprocess
import sys
import unittest
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from torifuda import cli
from torifuda.protocol import (
    IMAGE_LIMIT,
    LINE_LIMIT,
    MIME,
    MODEL,
    Invalid,
    grid,
    image_url,
    parse,
    read_image,
    result,
    validate,
)

HERE = Path(__file__).resolve().parents[1]


def body(size=2, **extra):
    question = {
        "type": "choice",
        "instructions": "pick",
        "criteria": {str(i): str(i) for i in reversed(range(size))},
    }
    return {"model": MODEL, "state": "", "questions": {"q": question}, **extra}


def encode(obj):
    return json.dumps(obj).encode() + b"\n"


def uri(data, fmt="PNG"):
    return MIME[fmt] + base64.b64encode(data).decode()


def picture(size=(10, 10), fmt="PNG", **kwargs):
    buffer = io.BytesIO()
    Image.new("L", size).save(buffer, format=fmt, **kwargs)
    return uri(buffer.getvalue(), fmt)


class Fixed:
    def __init__(self):
        self.records = []

    def classify(self, request):
        self.records.append(request)
        validate(request)
        raw = {"0": 0.8999874, "1": 0.1000126}
        return result(request, {"q": raw}, 129, 64 if request.get("images") else 0), {"q": raw}


class Decisions(unittest.TestCase):
    def test_order_with_double_digit_ids(self):
        request = body(12)
        choices = request["questions"]["q"]["criteria"]
        raw = dict.fromkeys(sorted(choices), 1 / 12)
        self.assertEqual(list(raw)[:4], ["0", "1", "10", "11"])
        self.assertEqual(result(request, {"q": raw}, 200, 0)["answers"]["q"]["choice"], "11")
        with self.assertRaises(RuntimeError):
            result(request, {"q": dict.fromkeys(map(str, range(12)), 1 / 12)}, 200, 0)

    def test_tie_follows_input_and_not_sorted_ids(self):
        for p, expected in ((0.5, "1"), (0.500001, "0")):
            choice = result(body(), {"q": {"0": p, "1": 1 - p}}, 40, 0)
            self.assertEqual(choice["answers"]["q"]["choice"], expected)
            self.assertEqual(choice["answers"]["q"]["confidence"], 0.5)

    def test_misrouted_or_invalid_outputs_are_fatal(self):
        for q, raw in (
            ("r", {"0": 0.5, "1": 0.5}),
            ("q", {"0": 1.0}),
            ("q", {"0": 1.1, "1": -0.1}),
            ("q", {"0": float("nan"), "1": 1.0}),
            ("q", {"0": 0.9, "1": 0.2}),
            ("q", {"1": 0.4, "0": 0.6}),
        ):
            with self.assertRaises(RuntimeError):
                result(body(), {q: raw}, 120, 0)

    def test_choice_limits(self):
        for size in (2, 8, 9, 127, 128):
            validate(body(size))
        for size in (1, 129):
            with self.assertRaises(Invalid):
                validate(body(size))

    def test_invalid_fields(self):
        question = body()["questions"]["q"]
        for bad in (
            body(model="other"),
            body(unknown=1),
            body(state=None),
            body(state={1: "nonstring"}),
            body(state={"bad": [float("nan")]}),
            body(state=[None, object()]),
            body(questions={" ": question}),
            body(questions={"a": question, "b": dict(question, criteria={})}),
            body(images=None),
            body(images=["one", "two"]),
            body(questions={}),
            [],
            *(
                body(questions={"q": dict(question, **kw)})
                for kw in (
                    {"instructions": " "},
                    {"type": "score"},
                    {"extra": True},
                    {"criteria": {"": "a", "b": "b"}},
                    {"criteria": {"a": "\t", "b": "b"}},
                )
            ),
        ):
            with self.assertRaises(Invalid):
                validate(bad)

    def test_order_and_joint_limits(self):
        q = body()["questions"]["q"]
        for count in (1, 2, 17, 18, 19, 63, 64, 65):
            request = body(state={"文": ["値", None]}, questions={str(i): q for i in reversed(range(count))})
            if count > 64:
                with self.assertRaises(Invalid):
                    validate(request)
                continue
            raw = {k: {"0": 0.5, "1": 0.5} for k in request["questions"]}
            response = result(request, raw, 100, 0)
            self.assertEqual(list(response["answers"]), list(request["questions"]))
            self.assertTrue(all(a["choice"] == "1" for a in response["answers"].values()))
            if count > 1:
                with self.assertRaises(RuntimeError):
                    result(request, dict(reversed(raw.items())), 100, 0)
            raw.pop("0")
            with self.assertRaises(RuntimeError):
                result(request, raw, 100, 0)

    def test_mixed_types_and_numeric_level_order(self):
        request = body(
            questions={
                "choice": body()["questions"]["q"],
                "yes": {"type": "noul", "criteria": {"true": "Y"}},
                "level": {"type": "score", "criteria": [f"L{i}" for i in range(12)]},
            }
        )
        scores = {str(i): 0.0 for i in range(12)}
        scores.update({"1": 0.33333, "11": 0.66667})
        raw = {"choice": {"0": 1, "1": 0}, "yes": {"true": 0.12501, "false": 0.87499}, "level": scores}
        answers = result(request, raw, 220, 0)["answers"]
        self.assertEqual(answers["yes"], {"type": "noul", "noul": 0.125})
        self.assertEqual(answers["level"]["score"], 7.6667)
        self.assertEqual(answers["level"]["confidence"], 0.6667)
        self.assertEqual(answers["level"]["legend"]["11"], "L11")
        for invalid in (
            {"type": "noul", "criteria": {"yes": "Y"}},
            {"type": "noul", "criteria": {"true": None}},
            {"type": "noul", "criteria": []},
            {"type": "score", "criteria": ["only"]},
            {"type": "score", "criteria": ["one", " "]},
            {"type": "score", "criteria": ["one"] * 65},
        ):
            with self.assertRaises(Invalid):
                validate(body(questions={"q": invalid}))

    def test_state_depth_is_independent_of_result_call_stack(self):
        def nested_result(request, frames):
            if frames:
                return nested_result(request, frames - 1)
            return result(request, {"q": {"0": 0.5, "1": 0.5}}, 120, 0)

        value = 0
        for i in range(1000):
            value = [value] if i % 2 else {"x": value}
        request = body(state=value)
        validate(request)
        self.assertIn("answers", nested_result(request, 50))
        for invalid in ([value], {"x": value}):
            with self.assertRaisesRegex(Invalid, "invalid_request"):
                validate(body(state=invalid))
        shared = value[0]
        validate(body(state=[shared, shared]))
        cycle = []
        cycle.append(cycle)
        with self.assertRaisesRegex(Invalid, "invalid_request"):
            validate(body(state=cycle))

    def test_bad_json(self):
        for bad in (
            b"[]",
            b"\xff",
            b'{"q": {"id":1, "id":2}}',
            b"{}",
            b"null",
            b'{"k": NaN}',
            b'{"k":1e999}',
            b'{"k":Infinity}',
            rb'{"k":"\ud800"}',
            b"[" * 1200,
        ):
            with self.assertRaises(Invalid):
                validate(parse(bad))


class Interface(unittest.TestCase):
    def send(self, data, **kw):
        model = Fixed()
        out = io.StringIO()
        code = cli.serve(model, io.BytesIO(data), out, **kw)
        return code, [json.loads(line) for line in out.getvalue().splitlines()], model.records

    def test_non_ascii_id_on_ascii_stdout(self):
        raw = io.BytesIO()
        output = io.TextIOWrapper(raw, encoding="ascii")
        record = body(id="受付番号 〇")
        self.assertEqual(cli.serve(Fixed(), io.BytesIO(encode(record)), output), 0)
        (line,) = raw.getvalue().decode("utf-8").splitlines()
        self.assertEqual(json.loads(line)["id"], record["id"])

    def test_tracking_excluded_and_raw_threshold(self):
        record = body(id="a")
        del record["model"]
        code, (a, b), records = self.send(encode(record) + encode(body(id="b")))
        self.assertEqual(code, 0)
        self.assertEqual(records, [body(), body()])
        self.assertEqual((a.pop("id"), b.pop("id")), ("a", "b"))
        self.assertEqual(a, b)
        self.assertLess(a["raw"]["q"]["0"], 0.9)
        self.assertEqual(a["answers"]["q"]["confidence"], 0.9)

    def test_line_limits_and_drain(self):
        valid = encode(body())
        exact = b" " * (LINE_LIMIT + 1 - len(valid)) + valid
        code, rows, records = self.send(exact[1:] + exact + b" " + exact + b" " * 100000 + exact + valid)
        self.assertEqual(code, 2)
        self.assertEqual(len(records), 3)
        self.assertEqual(rows[2:4], [{"error": "line_too_long", "line": i} for i in (3, 4)])
        self.assertEqual(rows[0], rows[-1])

    def test_id_limits_and_no_input_in_errors(self):
        prefix = b"\xff\nnot-private-record\n" + b"".join(
            encode(body(id=key)) for key in ("", "\t", 7, None, "x" * 129)
        )
        code, rows, records = self.send(prefix + encode(body(id="x" * 128)))
        self.assertEqual(code, 2)
        self.assertEqual(len(records), 1)
        self.assertEqual([r["line"] for r in rows[:-1]], list(range(1, 8)))
        self.assertNotIn("private", str(rows))

    def test_single_file_image(self):
        red = HERE / "examples/red.png"
        self.assertEqual(self.send(encode(body(images=[])), single=True, image=red)[0], 2)
        self.assertEqual(self.send(encode(body()) * 2, single=True)[0], 2)
        file = self.send(encode(body()), single=True, image=red)
        inline = self.send(encode(body(images=[image_url(red)])))
        self.assertEqual(file, inline)
        self.assertEqual(file[0], 0)

    def test_fatal_stops_and_redacts(self):
        stream = io.BytesIO(encode(body()) * 2)
        model = Fixed()
        with patch.object(model, "classify", side_effect=RuntimeError("private")):
            with self.assertRaises(RuntimeError):
                cli.serve(model, stream, io.StringIO())
            self.assertEqual(stream.read(), encode(body()))
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch.object(cli, "run", side_effect=RuntimeError("private")),
        ):
            self.assertEqual(cli.main(["decide", "--source", "."]), 1)
        self.assertFalse(out.getvalue())
        self.assertNotIn("private", err.getvalue())
        self.assertIn("failed", err.getvalue())

    def test_image_requires_file(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
            cli.main(["decide", "--source", ".", "--image", "test"])
        self.assertEqual(failure.exception.code, 2)

    def test_missing_paths_and_conflict_before_startup(self):
        with TemporaryDirectory() as root, patch.object(cli, "check_cpu") as start:
            file = Path(root, "input")
            args = ["decide", "--source", root, "--file", str(file), "--image", root + "/missing"]
            out, err = io.StringIO(), io.StringIO()
            with redirect_stderr(err), redirect_stdout(out):
                self.assertEqual(cli.main(args), 1)
                self.assertFalse(out.getvalue())
                file.write_bytes(encode(body(id="a")))
                self.assertEqual(cli.main(args), 2)
                file.write_bytes(encode(body(id="b", images=[])))
                self.assertEqual(cli.main(args), 2)
            self.assertEqual(
                [json.loads(s) for s in out.getvalue().splitlines()],
                [
                    {"id": "a", "error": "invalid_image_file", "line": 1},
                    {"id": "b", "error": "invalid_images", "line": 1},
                ],
            )
            self.assertNotIn("ready", err.getvalue())
            start.assert_not_called()


class FilePreflight(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "request"
        self.cpu = self.enterContext(patch.object(cli, "check_cpu"))
        self.torch = self.enterContext(patch("torifuda.cuda.load_torch"))
        self.enterContext(patch.object(cli, "libraries", return_value=[]))
        self.decode = self.enterContext(patch("base64.b64decode", wraps=base64.b64decode))
        self.model = Mock(
            cpu_isa="avx2", format="bf16", gpu={"capability": "8.6"}, cache_status={"requested": "standard"}
        )
        runtime = self.runtime = Mock()
        runtime.classifier.return_value = nullcontext(self.model)
        self.enterContext(patch.dict(sys.modules, {"torifuda.runtime": runtime}))

    def invoke(self, data, *options):
        self.path.write_bytes(data)
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = cli.main(["decide", "--source", ".", "--file", str(self.path), *options])
        return status, list(map(json.loads, out.getvalue().splitlines())), err.getvalue()

    def test_cache_argument_and_server_factory(self):
        for command in ("decide", "serve"):
            args = [command, "--source", ".", "--expert-cache"]
            with redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    cli.main(args + ["typo"])
                self.assertEqual(cli.main(args + ["large-base"]), 1)
                self.assertIn("require Q4", err.getvalue())
        self.torch.assert_not_called()

        def server(factory, port, warm):
            with factory() as model:
                self.assertIs(model, self.model)

        with patch("torifuda.http.serve", side_effect=server):
            self.assertEqual(cli.main(args + ["large-recent", "--format", "q4"]), 0)
        self.assertEqual(self.runtime.classifier.call_args.kwargs["expert_cache"], "large-recent")
        self.model.classify.return_value = {}, {}
        self.assertEqual(self.invoke(encode(body()), "--format", "q4", "--expert-cache", "large-base")[0], 0)
        self.assertEqual(self.runtime.classifier.call_args.kwargs["expert_cache"], "large-base")

    def test_batch_factory_and_exit(self):
        self.check_batch_factory("large-recent")

    def test_large_base_batch_factory_and_exit(self):
        self.check_batch_factory("large-base")

    def check_batch_factory(self, profile):
        args = ["batch", "--source", "weights", "--batch-size", "2", "--expert-cache", profile]
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cli.main([*args, "--format", "bf16"]), 1)
            self.assertIn("require Q4", err.getvalue())
        self.torch.assert_not_called()
        self.runtime.classifier.assert_not_called()

        events = []
        ready = {"requested": profile, "recent": 0, "reason": "not_started"}
        self.model.format, self.model.cache_status = "q4", ready

        @contextmanager
        def open_model(*args, **kwargs):
            events.append("open")
            try:
                yield self.model
            finally:
                events.append("close")

        def classify(requests):
            self.assertTrue(err.getvalue().endswith("\n"))
            self.assertEqual(json.loads(err.getvalue())["expert_cache"], ready)
            states = [req["state"] for req in requests]
            events.append(states)
            if fail and "2" in states:
                raise RuntimeError("private")
            return [{"n": n, "raw": {}} for n in states]

        self.runtime.classifier.side_effect = open_model
        self.model.classify_many.side_effect = classify
        args.extend(["--format", "q4", "--cpu-isa", "avx2", "--warm", "--trust-model-code"])
        data = b"".join(encode(body(state=str(n), id="same")) for n in range(3))
        for fail in (False, True):
            events.clear()
            self.runtime.classifier.reset_mock()
            with (
                patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data))),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                self.assertEqual(cli.main(args), int(fail))
            self.runtime.classifier.assert_called_once_with(
                Path("weights"),
                trust=True,
                warm=True,
                format="q4",
                cpu_isa="avx2",
                expert_cache=profile,
            )
            self.assertEqual(events, ["open", ["0", "1"], ["2"], "close"])
            first, *rest = err.getvalue().splitlines()
            self.assertEqual(
                json.loads(first),
                {
                    "ready": True,
                    "libraries": [],
                    "cpu_isa": "avx2",
                    "format": "q4",
                    "gpu": self.model.gpu,
                    "expert_cache": ready,
                },
            )
            self.assertEqual(
                rest,
                [
                    "torifuda: batch stopped, sender could not confirm write and flush for line 3",
                    "torifuda: batch failed (RuntimeError)",
                ]
                if fail
                else [],
            )
            self.assertEqual(
                list(map(json.loads, out.getvalue().splitlines())),
                [{"id": "same", "n": str(n), "raw": {}} for n in range(2 if fail else 3)],
            )

    def test_early_errors_and_precedence(self):
        bad = body(id="a", questions={"ok": {"type": "noul"}, "bad": {"type": "choice"}})
        missing = ("--image", str(self.path.with_name("missing")))
        for request, args, reason in (
            (body(id="a", unknown="private"), (), "invalid_request"),
            (body(id="a", questions={}), (), "invalid_question"),
            (body(id="a", questions={"x": {"type": "invalid"}}), (), "invalid_question"),
            (body(id="a", questions={"x": {"type": "score", "criteria": ["x"]}}), (), "invalid_choices"),
            (
                body(id="a", questions={"x": {"type": "noul", "criteria": {"yes": "x"}}}),
                (),
                "invalid_choices",
            ),
            (bad, (), "invalid_choices"),
            (bad, missing, "invalid_image_file"),
            (dict(bad, images=[]), missing, "invalid_images"),
            (dict(bad, images=None), (), "invalid_images"),
            (dict(bad, images=["u", "v"]), (), "invalid_images"),
            (dict(bad, images=[False]), (), "invalid_choices"),
            (body(id="a", images=[{}]), (), "invalid_image"),
            (body(id="a", images=["file.png"]), (), "invalid_image"),
            (body(id="a", images=[MIME["PNG"]]), (), "invalid_image"),
            (body(id="a", state="<|im_start|>", images=[MIME["PNG"] + "???"]), (), "invalid_image"),
            (body(id="a", images=[MIME["PNG"] + "abc"]), (), "invalid_image"),
            (body(id="a", images=[MIME["JPEG"] + "ab=c"]), (), "invalid_image"),
            (body(id="a", images=[uri(b"x" * (IMAGE_LIMIT + 1))]), (), "image_too_large"),
        ):
            with self.subTest(reason=reason, args=args):
                self.assertEqual(
                    self.invoke(encode(request), *args), (2, [{"line": 1, "id": "a", "error": reason}], "")
                )
        for data, reason in ((b"{", "invalid_json"), (encode(dict(bad, id=None)), "invalid_id")):
            self.assertEqual(self.invoke(data, *missing), (2, [{"line": 1, "error": reason}], ""))
        self.cpu.assert_not_called()
        self.torch.assert_not_called()
        self.runtime.classifier.assert_not_called()
        self.decode.assert_not_called()

    def test_single_snapshot_and_late_errors(self):
        red = HERE / "examples/red.png"
        inline = image_url(red)
        joint = body(id="tag", questions={"b": {"type": "noul"}, "a": {"type": "noul"}})
        raw = {q: {"true": 0.6, "false": 0.4} for q in joint["questions"]}

        def classify(request):
            validate(request)
            for image in request.get("images", []):
                read_image(image)
            return result(request, raw, 129, 64 if request.get("images") else 0), raw

        self.model.classify.side_effect = classify
        opened = []
        original = Path.open

        def record(path, *a, **kw):
            if a == ("rb",):
                opened.append(path)
            return original(path, *a, **kw)

        broken = self.path.with_name("truncated.png")
        broken.write_bytes(red.read_bytes()[:40])
        for images, args, error in (
            ([], (), None),
            ([inline], (), None),
            ([inline], ("--image", str(red)), None),
            ([image_url(broken)], ("--image", str(broken)), "invalid_image"),
            ([uri(b"broken")], (), "invalid_image"),
            ([picture((201, 1))], (), "image_dimensions"),
        ):
            request = dict(joint, images=images)
            data = encode(joint if args else request)
            del request["id"]
            opened.clear()
            for mock in (self.cpu, self.torch, self.runtime.classifier, self.model.classify, self.decode):
                mock.reset_mock()
            with patch.object(Path, "open", record):
                status, (item,), err = self.invoke(data, *args)
            self.assertEqual(opened, [self.path, Path(args[1])] if args else [self.path])
            self.assertEqual(self.decode.call_count, len(images))
            self.cpu.assert_called_once()
            self.torch.assert_called_once()
            self.runtime.classifier.assert_called_once()
            self.model.classify.assert_called_once_with(request)
            self.assertEqual(
                json.loads(err),
                {
                    "ready": True,
                    "cpu_isa": "avx2",
                    "libraries": [],
                    "format": "bf16",
                    "gpu": {"capability": "8.6"},
                    "expert_cache": {"requested": "standard"},
                },
            )
            if error:
                self.assertEqual((status, item), (2, {"id": "tag", "line": 1, "error": error}))
            else:
                self.assertEqual(status, 0)
                self.assertEqual(list(item["answers"]), ["b", "a"])
                self.assertEqual(
                    item, dict(result(request, raw, 129, 64 if images else 0), raw=raw, id="tag")
                )

    def test_valid_base64_passes_without_decoding(self):
        for payload in ("AQ==", "AQI=", "AQID", "AQID==="):
            with self.subTest(payload=payload):
                request = body(images=[MIME["PNG"] + payload])
                out = io.StringIO()
                (row,) = cli.requests(io.BytesIO(encode(request)), out, single=True)
                self.assertEqual(row, (1, {}, request))
                self.assertFalse(out.getvalue())
        self.decode.assert_not_called()

    def test_json_lines_remains_incremental(self):
        first = encode(body(id="bad", questions={}))
        second = encode(body(id="good"))
        stream = io.BytesIO(first + second)
        output = io.StringIO()
        fixed = Fixed()

        def classify(request):
            if not fixed.records:
                self.assertEqual(stream.tell(), len(first))
            else:
                self.assertEqual(
                    json.loads(output.getvalue()), {"line": 1, "id": "bad", "error": "invalid_question"}
                )
            return fixed.classify(request)

        self.model.classify.side_effect = classify
        self.assertEqual(cli.serve(self.model, stream, output), 2)
        self.assertEqual([json.loads(s)["id"] for s in output.getvalue().splitlines()], ["bad", "good"])
        self.assertEqual(len(fixed.records), 2)


class Images(unittest.TestCase):
    def test_exif_and_rgb(self):
        orientation = Image.Exif()
        orientation[274] = 6
        im = read_image(picture((96, 64), "JPEG", exif=orientation))
        self.assertEqual((im.size, im.mode), ((64, 96), "RGB"))

    def test_resize_and_ratio(self):
        for size in ((1, 1), (200, 1), (1, 200), (4096, 300), (256, 256)):
            h, w = grid(read_image(picture(size)))
            self.assertTrue(1 <= h * w <= 384)
        self.assertEqual(grid(read_image(picture((256, 256)))), (8, 8))
        with self.assertRaises(Invalid):
            read_image(picture((201, 1)))

    def test_pixel_limit(self):
        self.assertEqual(read_image(picture((6000, 4000))).size, (6000, 4000))
        with self.assertRaises(Invalid):
            read_image(picture((6001, 4000)))

    def test_size_limit(self):
        raw = (HERE / "examples/red.png").read_bytes()
        exact = raw.ljust(IMAGE_LIMIT, b"\0")
        self.assertEqual(read_image(uri(exact)).size, (256, 256))
        with self.assertRaisesRegex(Invalid, "^image_too_large$"):
            read_image(uri(exact + b"x"))
        with TemporaryDirectory() as root:
            path = Path(root, "exact.png")
            path.write_bytes(exact)
            self.assertEqual(image_url(path), uri(exact))
            path.write_bytes(exact + b"x")
            with self.assertRaisesRegex(Invalid, "^image_too_large$"):
                image_url(path)
            with (
                patch.object(Path, "stat", return_value=SimpleNamespace(st_size=1, st_mode=0o100600)),
                self.assertRaisesRegex(Invalid, "^image_too_large$"),
            ):
                image_url(path)

    def test_palette_warning_then_valid_request(self):
        buf = io.BytesIO()
        image = Image.new("P", (2, 2))
        image.putpalette([0, 0, 0, 255, 255, 255, 128, 128, 128])
        image.save(buf, format="PNG", transparency=b"\x00\x80\xff")
        with self.assertRaisesRegex(Invalid, "^invalid_image$"):
            read_image(uri(buf.getvalue()))
        self.assertEqual(read_image(picture()).mode, "RGB")

    def test_wrong_mime_animation_and_corruption(self):
        raw = (HERE / "examples/red.png").read_bytes()
        animated = picture(save_all=True, append_images=[Image.new("L", (10, 10), 255)])
        for bad in (
            animated,
            uri(raw, "JPEG"),
            uri(raw[:40]),
            uri(b"broken"),
            MIME["PNG"] + "???",
            "https://example.invalid/",
            "file.png",
            {},
            42,
        ):
            with self.assertRaises(Invalid):
                read_image(bad)


class Batch(unittest.TestCase):
    def send(self, data, size=4):
        model = Mock()

        def many(requests):
            results = []
            for request in requests:
                try:
                    answer, raw = Fixed().classify(request)
                except Invalid as exc:
                    results.append({"error": str(exc)})
                else:
                    results.append(dict(answer, raw=raw))
            return results

        model.classify_many.side_effect = many
        out = io.StringIO()
        status = cli.batch(model, io.BytesIO(data), out, size)
        return status, [json.loads(s) for s in out.getvalue().splitlines()], model.classify_many

    def test_parse_order_tail_and_duplicate_id(self):
        ok = encode(body(id="same"))
        bad = encode(body(id="same", questions={}))
        data = b"!\n" + ok + bad + ok + ok + b"null\n" + ok + b"\xff\n" + ok.rstrip()
        status, rows, many = self.send(data)
        self.assertEqual(status, 2)
        self.assertEqual([len(c.args[0]) for c in many.call_args_list], [3, 2, 1])
        self.assertEqual([row.get("line") for row in rows], [1, None, 3, None, None, 6, None, 8, None])
        self.assertEqual(rows[2], {"id": "same", "error": "invalid_question", "line": 3})
        self.assertEqual(rows[1], Interface().send(ok)[1][0])
        self.assertEqual([r for r in rows if "raw" in r], [rows[1]] * 5)

    def test_empty_broken_and_limit(self):
        self.assertEqual(self.send(b"")[:2], (0, []))
        status, rows, many = self.send(b"!\n" * 8, 8)
        self.assertEqual((status, len(rows)), (2, 8))
        many.assert_not_called()
        good = encode(body())
        limit = b" " * (LINE_LIMIT + 1 - len(good)) + good
        status, rows, _ = self.send(limit + b" " + limit + good, 2)
        self.assertEqual(status, 2)
        self.assertEqual(rows[0], rows[2])
        self.assertEqual(rows[1], {"line": 2, "error": "line_too_long"})

    def test_partial_output_and_fatal(self):
        good = encode(body())
        model = Mock()
        model.classify_many.side_effect = [[{"ok": True}] * 2, RuntimeError("private")]
        stream, out, err = io.BytesIO(good * 5), io.StringIO(), io.StringIO()
        with redirect_stderr(err), self.assertRaises(RuntimeError):
            cli.batch(model, stream, out, 2)
        self.assertEqual(stream.read(), good)
        self.assertEqual(len(out.getvalue().splitlines()), 2)
        self.assertIn("sender could not confirm write and flush for line 3", err.getvalue())
        self.assertNotIn("private", err.getvalue())

    def test_late_short_write_and_failed_flush(self):
        class Sink(io.StringIO):
            def __init__(self, failure):
                super().__init__()
                self.failure = failure

            def write(self, data):
                if self.getvalue().count("\n") == 3 and self.failure != "flush":
                    written = super().write(data[:3])
                    if self.failure == "raise":
                        raise OSError("private")
                    return written
                return super().write(data)

            def flush(self):
                if self.failure == "flush" and self.getvalue().count("\n") == 4:
                    raise OSError("private")

        good = encode(body(id="same"))
        for failure in ("short", "raise", "flush"):
            model, out, err = Mock(), Sink(failure), io.StringIO()
            model.classify_many.return_value = [{"n": i} for i in range(3)]
            stream = io.BytesIO(good + b"!\n" + good * 3)
            with self.subTest(failure=failure), redirect_stderr(err), self.assertRaises(OSError):
                cli.batch(model, stream, out, 4)
            model.classify_many.assert_called_once()
            self.assertEqual(stream.read(), good)
            *complete, tail = out.getvalue().split("\n")
            rows = list(map(json.loads, complete))
            self.assertEqual(
                rows[:3],
                [
                    {"id": "same", "n": 0},
                    {"line": 2, "error": "invalid_json"},
                    {"id": "same", "n": 1},
                ],
            )
            if failure == "flush":
                self.assertEqual((rows[3:], tail), ([{"id": "same", "n": 2}], ""))
            else:
                self.assertEqual((len(rows), len(tail)), (3, 3))
            self.assertEqual(
                err.getvalue(),
                "torifuda: batch stopped, sender could not confirm write and flush for line 4\n",
            )

    def test_direct_exit_can_leave_no_diagnostic(self):
        code = """
import os, sys
from torifuda import cli
class Model:
    def classify_many(self, requests):
        if len(requests) == 1:
            os._exit(17)
        return [{"n": 1}, {"n": 2}]
cli.batch(Model(), sys.stdin.buffer, sys.stdout, 2)
"""
        child = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=HERE / "src",
            input=encode(body()) * 3,
            capture_output=True,
            check=False,
            timeout=10,
        )
        self.assertEqual((child.returncode, child.stderr), (17, b""))
        self.assertEqual(child.stdout, encode({"n": 1}) + encode({"n": 2}))

    def test_size_and_flags(self):
        with patch.object(cli, "run", return_value=0) as run, redirect_stderr(io.StringIO()):
            args = ["batch", "--source", ".", "--format", "q4"]
            for size in (0, 9, -1):
                with self.assertRaises(SystemExit):
                    cli.main(args + ["--batch-size", str(size)])
            run.assert_not_called()
            for size in (1, 4, 8):
                self.assertEqual(cli.main(args + ["--batch-size", str(size)]), 0)
                self.assertEqual(run.call_args.args[0].batch_size, size)

    def test_large_recent_flag_and_bounded_rows(self):
        good = encode(body(id="same"))
        for width in range(1, 9):
            args = [
                "batch",
                "--source",
                ".",
                "--format",
                "q4",
                "--expert-cache",
                "large-recent",
                "--batch-size",
                str(width),
            ]
            with patch.object(cli, "run", return_value=0) as run:
                self.assertEqual(cli.main(args), 0)
                selected = run.call_args.args[0]
                self.assertEqual((selected.expert_cache, selected.batch_size), ("large-recent", width))
            for count in (0, 1, 2, 3, 4, 5, 7, 8, 9):
                status, rows, many = self.send((good * count).rstrip(), width)
                self.assertEqual((status, len(rows)), (0, count))
                self.assertTrue(all(row["id"] == "same" for row in rows))
                self.assertEqual(
                    [len(c.args[0]) for c in many.call_args_list],
                    [min(width, count - start) for start in range(0, count, width)],
                )
