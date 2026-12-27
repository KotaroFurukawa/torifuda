"""Model-free CUDA selection, link evidence and loader checks."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from torifuda import cuda, system
from torifuda.system import SetupError


class CudaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / cuda.SONAME
        self.path.write_bytes(b"fake")
        self.selection = {"compiler": "/bin/nvcc", "include": str(self.root), "library": str(self.path)}
        self.headers = [self.root / name for name in ("cuda_runtime.h", "cuda_runtime_api.h")]
        for path in self.headers:
            path.touch()

    def test_toolchain_and_wheel(self):
        with patch.dict(os.environ, CUDACXX="/bin/true"), self.assertRaisesRegex(SetupError, "nvcc"):
            cuda.toolkit()
        with patch.object(cuda, "distribution") as package:
            package.return_value.version = "12.5.0"
            with self.assertRaisesRegex(SetupError, "12.6.77"):
                cuda.wheel()
            package.return_value.version = "12.6.77"
            package.return_value.locate_file.return_value = self.path
            with self.assertRaisesRegex(SetupError, "libcudart"):
                cuda.wheel()

    def test_links_and_headers(self):
        actual = "\n".join(self.selection.values())
        headers = "\n".join(map(str, self.headers))
        link = "LOAD " + str(self.path)
        dynamic = " (NEEDED)  Shared library: [libcudart.so.12]"

        def check(cmake=actual, deps=headers, inputs=link, elf=dynamic):
            (self.root / "cuda-selection").write_text(cmake)
            (self.root / "cuda.map").write_text(inputs)
            with patch.object(cuda.subprocess, "check_output", side_effect=[deps, elf]):
                cuda.check_link(self.root, self.selection)

        check()
        for fault in (
            {"cmake": actual + "13"},
            {"deps": headers + "\n/foreign/cuda_runtime.h"},
            {"deps": ""},
            {"inputs": "LOAD /other/libcudart.so"},
            {"inputs": link + "\nLOAD libcudart_static.a"},
            {"elf": dynamic.replace(".12", ".13")},
            {"elf": dynamic + "\n (RUNPATH)"},
            {"elf": ""},
        ):
            with self.subTest(fault=fault), self.assertRaises(SetupError):
                check(**fault)

    def test_maps_and_aliases(self):
        info = self.path.stat()
        dev = f"{os.major(info.st_dev):x}:{os.minor(info.st_dev):x}"
        good = f"1000-1200 r-xp 00000000 {dev} {info.st_ino} /alias/libcudart.so.12\n"
        foreign = f"2000-2200 r-xp 00000000 {dev} {info.st_ino + 1} /other/libcudart.so.12\n"
        with patch.object(Path, "read_bytes") as maps, patch.object(cuda.ctypes, "CDLL", side_effect=OSError):
            maps.return_value = good.encode()
            cuda.check_maps(self.path, required=True)
            maps.return_value = b""
            cuda.check_maps(self.path, required=False)
            for lines in ("", good + good, foreign, foreign.replace(".12", ".13"), good + foreign):
                maps.return_value = lines.encode()
                with self.subTest(lines=lines), self.assertRaisesRegex(SetupError, "restart"):
                    cuda.check_maps(self.path, required=True)

    def test_torch_pin(self):
        for version, api in (("2.7.1", "12.6"), (cuda.TORCH, "12.8")):
            torch = SimpleNamespace(__version__=version, version=SimpleNamespace(cuda=api))
            with self.assertRaisesRegex(SetupError, "cu126"):
                cuda.runtime(torch)

    def test_conversion_space_is_optional_and_separate_from_runtime(self):
        from torifuda.packing import TOTAL

        with (
            patch.object(system, "version", return_value="test"),
            patch.object(system, "check_cpu", return_value="avx2"),
            patch.object(system, "check_gpu", return_value={}),
            patch.object(cuda, "load_torch"),
            patch("torifuda.build.load", return_value=(None, SimpleNamespace(cpu_isa="avx2", built_isa=[]))),
            patch.object(system.shutil, "disk_usage", return_value=SimpleNamespace(free=1)) as disk,
        ):
            info = system.doctor(runtime_only=True)
            self.assertEqual(info["errors"], [])
            self.assertEqual(info["q4_bytes"], TOTAL)
            self.assertNotIn("q4_parent_free", info)
            for free in (TOTAL - 1, TOTAL, TOTAL + 1):
                disk.side_effect = [SimpleNamespace(free=1), SimpleNamespace(free=free)]
                info = system.doctor(runtime_only=True, q4_parent=self.root)
                disk.assert_called_with(self.root)
                self.assertEqual(info["q4_parent_free"], free)
                self.assertEqual(info["q4_shortfall"], max(0, TOTAL - free))
                self.assertEqual(bool(info["errors"]), free < TOTAL)
                self.assertEqual(info["storage_errors"], info["errors"])
                self.assertFalse(info["runtime_errors"])
            disk.side_effect = None
            for path in (self.path, self.root / "missing"):
                info = system.doctor(runtime_only=True, q4_parent=path)
                self.assertIn("--q4-parent", info["storage_errors"][0])
                self.assertNotIn("q4_shortfall", info)
                self.assertFalse(info["runtime_errors"])

    def test_doctor_isolation(self):
        with (
            patch.object(system, "version", return_value="test"),
            patch.object(system, "check_cpu"),
            patch.object(system, "check_gpu"),
            patch.object(cuda, "load_torch"),
            patch.object(cuda, "toolkit", side_effect=SetupError("nvcc missing")) as toolkit,
            patch("torifuda.build.load", side_effect=SetupError("stale")) as load,
        ):
            info = system.doctor(runtime_only=True)
            self.assertEqual(info["runtime_errors"], ["stale"])
            toolkit.assert_not_called()
            load.assert_called_once()
            info = system.doctor()
            self.assertIn("nvcc missing", info["build_errors"])
            self.assertFalse(info["runtime_errors"])
            load.assert_called_once()
