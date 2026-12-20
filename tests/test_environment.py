"""Exercise startup before CUDA, model or native library access."""

import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from torifuda import build, cli, system


class EnvironmentTests(unittest.TestCase):
    def test_cli_before_torch_and_input(self):
        with (
            patch.dict(os.environ, STRATA_Q4_NO_CHUNK="private-value"),
            patch.object(cli, "check_cpu", side_effect=AssertionError),
            redirect_stderr(io.StringIO()) as errors,
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(cli.main(["decide", "--source", "private-source", "--file", "private-input"]), 1)
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(errors.getvalue(), "torifuda: Unsupported Strata setting: STRATA_Q4_NO_CHUNK\n")
            self.assertEqual(os.environ["STRATA_Q4_NO_CHUNK"], "private-value")

    def test_libc_presence_in_fresh_processes(self):
        # Neither putenv nor a native setenv updates os.environ.
        code = """
import os, sys
from unittest.mock import patch
from torifuda import build, system
key = sys.argv[1]
assert key not in os.environ
os.putenv(key, sys.argv[2])
assert key not in os.environ
with patch.object(build, 'check_cpu'), patch('ctypes.CDLL') as cdll:
    for _ in range(2):
        try:
            build.load()
        except system.SetupError as exc:
            assert str(exc) == 'Unsupported Strata setting: ' + key
        else:
            raise AssertionError
    cdll.assert_not_called()
    os.unsetenv(key)
    system.check_environment()
"""
        for key, value in (
            ("STRATA_Q4_NO_CHUNK", ""),
            ("STRATA_SM89_PERF", "1"),
            ("STRATA_GDN_CHUNK_PROF", ""),
            ("STRATA_Q4_PF_GDN_TC", "0"),
            ("STRATA_QSA_WARD_LSA", "1"),
        ):
            with self.subTest(key=key):
                child = subprocess.run(
                    [sys.executable, "-B", "-c", code, key, value],
                    env={k: v for k, v in os.environ.items() if k != key},
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertEqual(child.stdout + child.stderr, b"")

    def test_only_native_environment_counts(self):
        with patch.dict(os.environ, STRATA_Q4_NO_CHUNK="stale"):
            os.unsetenv("STRATA_Q4_NO_CHUNK")
            self.assertIn("STRATA_Q4_NO_CHUNK", os.environ)
            system.check_environment()

    def test_defaults_upstream_and_unrelated(self):
        system.check_environment()
        settings = {
            "STRATA_ROPE_TABLE": "1",
            "STRATA_ATTN_DAILY": "0",
            "STRATA_HALO_Q4": "1",
            "STRATA_Q4_ELASTIC_IX": "1",
            "STRATA_QSA_VERIFY_SHARE": "1",
            "STRATA_Q4_HIP_NO_CHUNK": "1",
            "STRATA_Q4_NO_CHUNK_BACKUP": "1",
            "Q4_UNRELATED": "1",
        }
        with patch.dict(os.environ, settings):
            for _ in range(2):
                system.check_environment()
                self.assertEqual({k: os.environ[k] for k in settings}, settings)

    def test_protect_conflicting_rope_table(self):
        with patch.dict(os.environ, STRATA_ROPE_TABLE="0"):
            with self.assertRaisesRegex(system.SetupError, "STRATA_ROPE_TABLE$"):
                system.check_environment()
            self.assertEqual(os.environ["STRATA_ROPE_TABLE"], "0")

    def test_dispatch_switches_at_load(self):
        for key in (
            "STRATA_EMULATE_CC",
            "STRATA_SM86_PERF",
            "STRATA_SM89_PERF",
            "STRATA_Q4_GDN_TC_TILES",
            "STRATA_Q4_M_NORM_FUSE",
            "STRATA_GDN_BV8",
            "STRATA_QSA_WARP",
            "STRATA_QSA_LSA_SCAN",
            "STRATA_QSA_PA_V3",
            "STRATA_SELECT_F16",
            "STRATA_TOPK_OLD",
        ):
            with (
                self.subTest(key=key),
                patch.dict(os.environ, {key: "private-value"}),
                patch.object(build, "check_cpu"),
                patch("ctypes.CDLL") as cdll,
            ):
                with self.assertRaisesRegex(system.SetupError, "^Unsupported Strata setting: " + key + "$"):
                    build.load()
                cdll.assert_not_called()
