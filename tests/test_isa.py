"""Exercise CPU/OS detection and dispatch without executing vector code."""

import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from torifuda import cli, system
from torifuda.system import SetupError

MINIMUM = "avx avx2 fma xsave sse4_1 sse4_2 popcnt ssse3 pni"
FULL = MINIMUM + " avx512f avx512cd avx512bw avx512vl avx512dq"


class Selection(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(system.sys, "platform", "linux"))
        self.enterContext(patch.object(system.platform, "machine", return_value="x86_64"))
        self.cpu = self.enterContext(patch.object(Path, "read_text"))

    def flags(self, *cores):
        self.cpu.return_value = "".join(f"flags : {core}\n" for core in cores)

    def test_auto_and_force(self):
        self.flags(FULL)
        self.assertEqual(system.check_cpu(), "avx512")
        self.assertEqual(system.check_cpu("avx2"), "avx2")
        self.assertEqual(system.check_cpu("avx512"), "avx512")
        self.assertEqual(system.check_cpu("auto", ["avx2"]), "avx2")
        with self.assertRaisesRegex(SetupError, "build"):
            system.check_cpu("avx512", ["avx2"])
        self.flags(FULL, MINIMUM)
        self.assertEqual(system.check_cpu(), "avx2")
        self.assertEqual(system.check_cpu("avx2"), "avx2")
        with self.assertRaisesRegex(SetupError, "avx512f"):
            system.check_cpu("avx512")
        with self.assertRaises(SetupError):
            system.check_cpu("unknown")

    def test_required_features(self):
        for flag in MINIMUM.split():
            self.flags(FULL, " ".join(set(FULL.split()) - {flag}))
            with self.subTest(flag=flag), self.assertRaisesRegex(SetupError, flag):
                system.check_cpu()
        for flag in ("avx512f", "avx512bw", "avx512cd", "avx512vl", "avx512dq"):
            self.flags(" ".join(set(FULL.split()) - {flag}))
            self.assertEqual(system.check_cpu(), "avx2")
        self.flags()
        with self.assertRaises(SetupError):
            system.check_cpu()

    def test_refusal_precedes_torch(self):
        self.flags(MINIMUM)
        with (
            patch("torifuda.cuda.load_torch") as load,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as err,
        ):
            for operation in ("decide", "serve"):
                self.assertEqual(cli.main([operation, "--source", "unused", "--cpu-isa", "avx512"]), 1)
                self.assertIn("avx512", err.getvalue())
                load.assert_not_called()

    def test_model_smoke_preflight(self):
        script = Path(__file__).with_name("model_smoke.py")
        # Python 3.12 unittest exits 5 when setUpClass fails before any test.
        for args, flags, code, reason in (
            (["--help"], FULL, 0, "usage:"),
            ([], FULL, 2, "source"),
            (["src", "--format", "int8"], FULL, 2, "invalid choice"),
            (["src", "--cpu-isa", "unknown"], FULL, 2, "invalid choice"),
            (["src", "--unknown"], FULL, 2, "unrecognized arguments"),
            (["src", "--cpu-isa", "avx512"], MINIMUM, 5, "Missing CPU/OS support"),
            (["src", "--cpu-isa", "avx2"], "", 5, "Missing CPU/OS support"),
            (["src", "--cpu-isa", "avx512"], FULL, 5, "CPU path avx512 is absent"),
        ):
            self.flags(flags)
            with (
                self.subTest(args=args, flags=flags),
                patch.object(sys, "argv", [str(script), *args]),
                patch("torifuda.build._read_record", return_value={"cpu_paths": ["avx2"]}),
                patch("torifuda.cuda.load_torch") as load,
                patch("ctypes.CDLL") as native,
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as stop:
                    runpy.run_path(str(script), run_name="__main__")
                self.assertEqual(stop.exception.code, code)
                self.assertIn(reason, err.getvalue() if code else out.getvalue())
                self.assertFalse(out.getvalue() if code else err.getvalue())
                load.assert_not_called()
                native.assert_not_called()
