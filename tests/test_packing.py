"""No model files or CUDA required. Validate publication and the trust boundary."""

import io
import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from torifuda import cli, verify
from torifuda import packing as q
from torifuda.system import SetupError


class PackTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=str(base / "cache")))
        self.source = base / "source"
        self.source.mkdir()
        self.output = base / "dst"
        self.code = b"test = 1"
        self.index = "model.safetensors.index.json"
        index = b'{"weight_map":{}}'
        (self.source / verify.SCHEMA).write_bytes(self.code)
        (self.source / self.index).write_bytes(index)
        self.files = {verify.SCHEMA: q.metadata(self.code), self.index: q.metadata(index)}
        for module in (verify, q):
            self.enterContext(patch.object(module, "FILES", self.files))
        self.enterContext(patch.object(q, "COPY", (verify.SCHEMA,)))
        self.enterContext(patch.object(q, "check_cpu"))
        self.enterContext(patch.object(q, "check_gpu"))
        torch = Mock()
        torch.inference_mode.return_value = nullcontext()
        self.load = self.enterContext(patch("torifuda.cuda.load_torch", return_value=torch))
        common = b"\x08" + b"\0" * 7 + b"{}      "
        self.expected = {verify.SCHEMA: q.metadata(self.code), q.COMMON: q.metadata(common)}
        self.expected.update({q.layer_name(i): q.metadata(bytes([i])) for i in range(40)})
        data = q.manifest(self.expected)
        self.enterContext(patch.object(q, "PIN", q.metadata(data)["sha256"]))
        self.enterContext(
            patch.object(q, "TOTAL", len(data) + sum(item["size"] for item in self.expected.values()))
        )

        def layer(root, index, i, path):
            self.assertEqual(root, self.source)
            self.assertEqual(index, {})
            path.write_bytes(bytes([i]))
            return self.expected[path.name], 1, 0.01

        self.layer = self.enterContext(patch.object(q, "encode_layer", side_effect=layer))

    def test_verify_publish_and_consent(self):
        with self.assertRaises(SetupError):
            q.pack(self.source, self.output)
        self.load.assert_not_called()
        text = io.StringIO()
        with redirect_stdout(text):
            self.assertEqual(
                cli.main(
                    [
                        "pack-q4",
                        "--source",
                        str(self.source),
                        "--output",
                        str(self.output),
                        "--trust-model-code",
                    ]
                ),
                0,
            )
        self.assertEqual(json.loads(text.getvalue())["bytes"], q.TOTAL)
        self.assertEqual(self.layer.call_count, 40)
        self.assertEqual(verify.authorize(self.output, format="q4"), self.output)
        with self.assertRaises(SetupError):
            verify.authorize(self.output)
        with self.assertRaises(SetupError):
            verify.authorize(self.source, format="q4")
        with self.assertRaises(SetupError):
            verify.authorize(self.output, format="bad")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["verify", "--source", str(self.output), "--format", "q4"]), 0)
        with self.assertRaisesRegex(SetupError, "trust-model-code"):
            verify.authorize(self.output, format="q4")
        verify.authorize(self.output, True, format="q4")
        self.assertEqual(verify.load_schema(self.output).test, 1)
        self.assertNotEqual(
            (self.source / verify.SCHEMA).stat().st_ino, (self.output / verify.SCHEMA).stat().st_ino
        )

    def test_tamper(self):
        q.pack(self.source, self.output, True)
        path = self.output / q.layer_name(0)
        old = path.stat()
        for bad in (b"", b"x"):
            path.write_bytes(bad)
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
            with self.assertRaises(SetupError):
                verify.authorize(self.output, True, format="q4")
            with self.assertRaises(SetupError):
                verify.verify(self.output, True, format="q4")
        manifest = self.output / q.MANIFEST
        saved = manifest.read_bytes()
        for data in (b"", saved.replace(b"v1", b"v2"), b"x" * 65537):
            manifest.write_bytes(data)
            with self.assertRaises(SetupError):
                q.pinned_files(self.output)
        manifest.unlink()
        (self.source / q.MANIFEST).write_bytes(saved)
        manifest.symlink_to(self.source / q.MANIFEST)
        with self.assertRaises(SetupError):
            q.pinned_files(self.output)

    def test_conversion_lower_bound(self):
        with patch.object(q.shutil, "disk_usage") as disk:
            disk.return_value = Mock(free=q.TOTAL - 1)
            with self.assertRaises(SetupError) as failure:
                q.destination(self.source, self.output)
            for field in (str(q.TOTAL - 1), str(q.TOTAL), "filesystem overhead"):
                self.assertIn(field, str(failure.exception))
            for free in (q.TOTAL, q.TOTAL + 1):
                disk.return_value = Mock(free=free)
                self.assertEqual(q.destination(self.source, self.output), self.output)

    def test_refuse_overlap_no_space_or_existing(self):
        link = self.output.parent / "link"
        link.symlink_to(self.source, target_is_directory=True)
        self.output.mkdir()
        for path in (
            link,
            link / "child",
            self.output,
            self.source,
            self.source / "child",
            self.output / "missing" / "child",
        ):
            with self.assertRaises(SetupError):
                q.destination(self.source, path)
        with patch.object(q.shutil, "disk_usage", return_value=Mock(free=0)), self.assertRaises(SetupError):
            q.destination(self.source, self.output / "new")
        stage = self.output.parent / "stage"
        stage.mkdir()
        with self.assertRaises(SetupError):
            q.publish(stage, self.output)
        self.assertTrue(stage.is_dir())
        self.assertTrue(self.output.is_dir())

    def test_interruption_and_bad_digest_leave_no_target(self):
        with (
            patch.object(q, "encode_layer", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            q.pack(self.source, self.output, True)
        with patch.object(q, "PIN", "wrong"), self.assertRaises(SetupError):
            q.pack(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.glob(".torifuda-*")), [])
        verify.authorize(self.source)

    def test_compact_mixed_shards_in_offset_order(self):
        specs = {}
        for i, key in enumerate(("z", "mtp.a", "model.mlp.experts.down_proj", "a")):
            specs[key] = {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}
        data = q.canonical(specs)
        data = len(data).to_bytes(8, "little") + data + b"zzXXYYaa"
        self.files["mixed"] = q.metadata(data)
        path = self.source / "mixed"
        path.write_bytes(data)
        header, spans = q.describe(self.source, {k: "mixed" for k in specs})
        self.assertEqual(json.loads(header[8:])["a"]["data_offsets"], [2, 4])
        out = io.BytesIO()
        q.copy_ranges(out, path, spans["mixed"])
        self.assertEqual(out.getvalue(), b"zzaa")
        with self.assertRaises(SetupError):
            q.copy_ranges(out, path, [(0, len(data) + 1)])
