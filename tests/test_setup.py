"""No GPU, model, network or CUDA toolchain required."""

import ctypes
import hashlib
import json
import os
import py_compile
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from torifuda import abi, build, cuda, system, verify
from torifuda.archive import archive
from torifuda.system import SetupError


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        | {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
        stderr=subprocess.PIPE,
    )


class CheckoutFixture:
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / build.SUBMODULE
        self.source.mkdir(parents=True)
        for path in (self.root, self.source):
            git(path, "init", "-q")
        (self.root / ".gitmodules").write_text(
            f'[submodule "{build.SUBMODULE}"]\n path = {build.SUBMODULE}\n url = {build.UPSTREAM}\n'
        )
        (self.source / ".gitignore").write_text("*.log\n")
        self.header = self.source / "input.hpp"
        self.header.write_text("original")
        git(self.source, "add", ".")
        git(self.source, "commit", "-qm", "fixture")
        git(self.root, "add", ".gitmodules", build.SUBMODULE)
        git(self.root, "commit", "-qm", "pin")


class CheckoutTests(CheckoutFixture, unittest.TestCase):
    def rejected(self, path=None):
        with (
            patch.object(build, "ROOT", self.root),
            patch("torifuda.build.check_cpu"),
            patch("torifuda.build.subprocess.run", wraps=subprocess.run) as run,
        ):
            with self.assertRaises((SetupError, OSError)):
                build.build(path)
            self.assertFalse(any(call.args[0][0] == "cmake" for call in run.call_args_list))

    def test_gitlink_and_override_without_submodule(self):
        want = build.check_source(self.root, self.source)
        external = self.root / "clean"
        self.source.rename(external)
        self.rejected()
        self.source.mkdir()
        self.rejected()
        self.assertEqual(build.check_source(self.root, external), want)

    def test_untracked_even_if_ignored(self):
        for name in ("extra.hpp", "generated.log"):
            path = self.source / name
            path.write_text("extra")
            self.rejected()
            path.unlink()

    def test_staged(self):
        self.header.write_text("changed")
        git(self.source, "add", ".")
        self.header.write_text("original")
        self.rejected()

    def test_modified_even_when_assumed_unchanged(self):
        self.header.write_text("modified")
        self.rejected()
        git(self.source, "update-index", "--assume-unchanged", "input.hpp")
        self.rejected()

    def test_wrong_revision(self):
        git(self.source, "commit", "--allow-empty", "-qm", "another")
        self.rejected()

    def test_wrong_explicit_path_never_falls_back(self):
        self.rejected(self.root)
        self.rejected(self.source / "missing")

    def test_no_gitlink(self):
        git(self.root, "rm", "--cached", "-q", build.SUBMODULE)
        git(self.root, "commit", "-qm", "no pin")
        self.rejected()

    def test_changed_modules(self):
        (self.root / ".gitmodules").write_text("")
        self.rejected()

    def commit_metadata(self, contents):
        (self.root / "pyproject.toml").write_text("[project]\n" + contents + "\n")
        git(self.root, "add", "pyproject.toml")
        git(self.root, "commit", "-qm", "package metadata")

    def test_archive_is_generated_from_head_only(self):
        self.commit_metadata('version = "0.1.0"')
        (self.root / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n')
        path = self.root / "source.tar"
        commit = git(self.root, "rev-parse", "HEAD:" + build.SUBMODULE)
        (self.root / build.REVISION).write_bytes(b"bad untracked pin")
        archive(self.root, path)
        folder = "torifuda-0.1.0"
        destination = self.root / "unpacked"
        destination.mkdir()
        sibling = destination / "pyproject.toml"
        sibling.write_text("keep")
        with tarfile.open(path) as tar:
            self.assertEqual(tar.pax_headers["comment"], git(self.root, "rev-parse", "HEAD").decode().strip())
            self.assertTrue(tar.getmember(folder).isdir())
            self.assertTrue(all(m.name == folder or m.name.startswith(folder + "/") for m in tar))
            self.assertCountEqual(
                [m.name for m in tar if m.isfile()],
                [f"{folder}/{name}" for name in (".gitmodules", "pyproject.toml", build.REVISION)],
            )
            self.assertEqual(tar.extractfile(f"{folder}/{build.REVISION}").read(), commit)
            tar.extractall(destination, filter="data")
        self.assertEqual(sibling.read_text(), "keep")
        unpacked = destination / folder
        self.assertEqual(
            (unpacked / "pyproject.toml").read_bytes(), git(self.root, "show", "HEAD:pyproject.toml")
        )
        self.assertEqual(build.expected(unpacked), commit.decode().strip())
        self.assertEqual(build.check_source(unpacked, self.source)["commit"], commit.decode().strip())
        with self.assertRaises(FileExistsError):
            archive(self.root, path)
        git(self.root, "add", build.REVISION)
        git(self.root, "commit", "-qm", "mistaken second pin")
        with self.assertRaises(SetupError):
            archive(self.root, self.root / "bad.tar")

    def test_archive_follows_committed_version(self):
        self.commit_metadata('version = "1.2.3rc1"')
        path = self.root / "release.tar"
        archive(self.root, path)
        with tarfile.open(path) as tar:
            self.assertTrue(tar.getmember("torifuda-1.2.3rc1/STRATA_REVISION").isfile())

    def test_archive_rejects_missing_or_unsafe_version_before_writing(self):
        path = self.root / "bad.tar"
        for contents in ("", "version = 1", 'version = ""', 'version = "1/../other"', 'version = "1\\\\dir"'):
            with self.subTest(contents=contents):
                self.commit_metadata(contents)
                with self.assertRaises(SetupError):
                    archive(self.root, path)
                self.assertFalse(path.exists())

    def test_archive_requires_explicit_clean_upstream(self):
        pin = self.root / build.REVISION
        revision = git(self.root, "rev-parse", "HEAD:" + build.SUBMODULE)
        (self.root / ".git").rename(self.root / "saved")
        self.rejected(self.source)  # plain ZIP
        for data in (
            b"",
            revision[:7],
            revision[:-1],
            b"z" * 40 + b"\n",
            revision * 2,
            b" " + revision,
            revision[:-1] + b"\r\n",
            b"0" * 40 + b"\n",
        ):
            with self.subTest(data=data):
                pin.write_bytes(data)
                self.rejected(self.source)
        pin.unlink()
        other = self.root / "other"
        other.write_bytes(revision)
        pin.symlink_to(other)
        self.rejected(self.source)
        pin.unlink()
        pin.write_bytes(revision)
        self.rejected()
        self.header.write_text("changed")
        self.rejected(self.source)

    def test_git_never_falls_back_to_a_pin_file(self):
        revision = git(self.root, "rev-parse", "HEAD:" + build.SUBMODULE)
        pin = self.root / build.REVISION
        pin.write_bytes(b"0" * 40 + b"\n")
        self.assertEqual(build.expected(self.root), revision.decode().strip())
        pin.write_bytes(revision)
        marker = self.root / ".git"
        marker.rename(self.root / "hidden")
        marker.write_text("gitdir: missing\n")
        self.rejected(self.source)
        marker.unlink()
        marker.symlink_to("missing")
        self.rejected(self.source)


class ToolchainTests(unittest.TestCase):
    def test_record_cmake_and_ninja(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "CMakeCache.txt"
            cache.write_text(f"CMAKE_CXX_COMPILER:FILEPATH={sys.executable}\n")
            with self.assertRaisesRegex(SetupError, "LINKER"):
                build.toolchain(root)
            cache.write_text(cache.read_text() + f"CMAKE_LINKER:FILEPATH={sys.executable}\n")
            commands = "c++ -O2 host.cpp -o libtorifuda_host.so\nnvcc bridge.cu -o libtorifuda.so"
            with patch.object(subprocess, "check_output", side_effect=["cc 1", "ld 2", commands]):
                result = build.toolchain(root)
            self.assertEqual(result["ninja"], commands.splitlines())
            self.assertEqual(result["linker"]["version"], "ld 2")
            self.assertEqual(result["cxx_compiler"]["path"], str(Path(sys.executable).resolve()))


class NativeTests(CheckoutFixture, unittest.TestCase):
    """Real Git trees, with CMake and the dynamic loader replaced."""

    def setUp(self):
        super().setUp()
        self.native = self.root / "native"
        self.native.mkdir()
        self.source_file = self.native / "bridge.cu"
        self.source_file.write_bytes(b"original")
        (self.native / "CMakeLists.txt").write_bytes(b"definition")
        (self.native / "sub").mkdir()
        (self.native / "sub/header.hpp").write_bytes(b"header")
        self.target = self.root / "build"
        self.record = self.target / "native.json"
        self.enterContext(patch.multiple(build, ROOT=self.root, BUILD=self.target))
        self.enterContext(patch.object(build, "check_cpu", return_value="avx512"))
        self.selection = {
            "components": cuda.COMPONENTS,
            "compiler": "/bin/nvcc",
            "include": "/include",
            "library": "/wheel/libcudart.so.12",
        }
        self.select = self.enterContext(patch.object(cuda, "toolkit", return_value=self.selection))
        self.link = self.enterContext(patch.object(cuda, "check_link"))
        self.enterContext(patch.object(build, "toolchain", return_value={"ninja": ["c++ -O3"]}))
        self.enterContext(patch.object(cuda, "load_torch"))
        self.runtime = self.enterContext(patch.object(cuda, "runtime"))
        self.run = subprocess.run
        self.enterContext(patch.object(subprocess, "run", self.cmake))
        self.loader = self.enterContext(patch("ctypes.CDLL", side_effect=self.open_library))
        self.objects = {}
        self.configure = Mock()
        self.compile = Mock()

    def cmake(self, command, **kwargs):
        if command[0] != "cmake":
            return self.run(command, **kwargs)
        if command[1] == "-S":
            self.build_id = command[-1].removeprefix("-DTORIFUDA_BUILD_ID=")
            self.configure()
            return
        for name in build.LIBS:
            path = Path(command[2]) / name
            path.write_bytes((self.build_id + name).encode())
            lib = self.objects[path] = Mock()
            lib.torifuda_api.return_value = abi.API
            lib.torifuda_build_id.return_value = self.build_id.encode()
        self.compile()

    def open_library(self, name):
        return self.objects[Path(name)]

    def publish(self, source=None):
        self.info = build.build(source)
        self.original = self.record.read_bytes()
        self.assertEqual(json.loads(self.original), self.info)
        self.loader.reset_mock()
        self.directory = self.target / self.info["directory"]

    def reject(self):
        self.loader.reset_mock()
        with self.assertRaisesRegex(SetupError, "torifuda build"):
            build.load()
        self.loader.assert_not_called()

    def test_roundtrip_and_document_only_head(self):
        self.publish()
        self.assertEqual(self.info["toolchain"]["ninja"], ["c++ -O3"])
        self.assertEqual(set(self.info["native"]), {"CMakeLists.txt", "bridge.cu", "sub/header.hpp"})
        self.assertEqual(self.info["native"]["bridge.cu"], hashlib.sha256(b"original").hexdigest())
        (self.root / "README.md").write_text("new")
        git(self.root, "add", "README.md")
        git(self.root, "commit", "-qm", "docs")
        self.assertNotEqual(self.info["torifuda"], git(self.root, "rev-parse", "HEAD").decode().strip())
        gpu, host = build.load()
        self.assertEqual(gpu.clef_init_v2.argtypes, (ctypes.c_int, ctypes.c_int))
        self.assertEqual(gpu.clef_close.restype, ctypes.c_char_p)
        self.assertEqual(len(host.cpu_matched.argtypes), 11)
        self.assertIsNone(host.clef_stage.restype)
        self.assertIs(host.clef_stage, host.clef_stage_avx512)
        self.assertIs(host.cpu_matched, host.cpu_matched_avx512)
        self.assertEqual(host.cpu_isa, "avx512")
        self.assertEqual(self.info["cpu_paths"], ["avx2", "avx512"])
        self.source.rename(self.root / "outside")
        self.assertEqual(build.load(), (gpu, host))
        with patch.dict(os.environ, PATH=""):
            self.assertEqual(build.load(), (gpu, host))

    def test_avx2_only_and_explicit_dispatch(self):
        from torifuda import system

        # Only replace platform feature detection. Exercise the real build record.
        with (
            patch.object(build, "check_cpu", system.check_cpu),
            patch.object(system, "TARGETS", {"avx2": set(), "avx512": set()}),
            patch.object(system.platform, "machine", return_value="x86_64"),
            patch.object(system.sys, "platform", "linux"),
        ):
            info = build.build(None, cpu_isa="avx2")
            self.assertEqual(info["cpu_paths"], ["avx2"])
            self.assertIn("-DTORIFUDA_AVX512=OFF", info["commands"][0])
            _, host = build.load()
            self.assertEqual(host.cpu_isa, "avx2")
            self.assertIs(host.clef_stage, host.clef_stage_avx2)
            self.assertIs(host.clef_stage4, host.clef_stage4_avx2)
            self.assertIs(host.cpu_matched, host.cpu_matched_avx2)
            self.loader.reset_mock()
            with self.assertRaisesRegex(SetupError, "build"):
                build.load("avx512")
            self.loader.assert_not_called()
            self.publish()
            _, host = build.load("avx2")
            self.assertIs(host.cpu_matched, host.cpu_matched_avx2)
            del host.clef_stage4_avx2
            with self.assertRaisesRegex(SetupError, "torifuda build"):
                build.load("avx512")

    def test_cuda_identity_and_failed_checks(self):
        self.publish()
        self.link.assert_called_once_with(self.directory, self.selection)
        self.assertEqual(self.runtime.call_count, 1)
        for modified in ({"format": 1}, {"cuda": {**self.selection, "compiler": "/other"}}):
            data = {**self.info, **modified}
            del data["record_sha256"]
            data["record_sha256"] = build.digest(data)
            self.record.write_text(json.dumps(data))
            self.reject()
        self.record.write_bytes(self.original)
        self.link.side_effect = SetupError("wrong link")
        with self.assertRaisesRegex(SetupError, "wrong link"):
            build.build(None)
        self.assertEqual(self.record.read_bytes(), self.original)
        self.runtime.side_effect = SetupError("two runtimes")
        with self.assertRaisesRegex(SetupError, "two runtimes"):
            build.load()
        self.assertEqual(self.loader.call_count, 2)

    def test_changed_gitlink(self):
        self.publish()
        git(self.source, "commit", "--allow-empty", "-qm", "bump")
        git(self.root, "add", build.SUBMODULE)
        git(self.root, "commit", "-qm", "pin changed")
        self.reject()

    def test_source_archive_and_isolated_runtime(self):
        revision = git(self.root, "rev-parse", "HEAD:" + build.SUBMODULE)
        (self.root / ".git").rename(self.root / "hidden")
        pin = self.root / build.REVISION
        pin.write_bytes(revision)
        self.publish(self.source)
        self.assertIsNone(self.info["torifuda"])
        self.source.rename(self.root / "outside")
        pin.write_bytes(b"0" * 40 + b"\n")
        self.reject()
        pin.write_bytes(revision)
        with patch.object(build, "git", side_effect=AssertionError):
            libs = build.load()
            self.native.rename(self.root / "hidden-native")
            self.reject()
            pin.unlink()
            (self.root / ".gitmodules").unlink()
            self.assertEqual(build.load(), libs)
            self.native.symlink_to("missing")
            self.reject()

    def test_native_changes_and_rebuild(self):
        self.publish()
        for name in self.info["native"]:
            with self.subTest(name=name):
                path = self.native / name
                original = path.read_bytes()
                path.write_bytes(b"X" + original[1:])
                self.reject()
                path.unlink()
                self.reject()
                path.write_bytes(original)
        extra = self.native / "sub/extra.hpp"
        extra.write_text("extra")
        self.reject()
        extra.unlink()
        extra.symlink_to(self.source_file)
        self.reject()
        with self.assertRaises(SetupError):
            build.build(None)
        extra.unlink()
        self.source_file.write_bytes(b"revision")
        self.reject()
        self.publish()
        build.load()
        self.native.rename(self.root / "moved")
        self.reject()

    def test_stale_or_unreadable_record(self):
        self.publish()
        self.record.unlink()
        self.reject()
        old = {k: self.info[k] for k in ("directory", "sha256", "torifuda", "strata", "commands")}
        for contents in (
            b"null",
            b"[",
            b"\xff",
            b"[]",
            json.dumps(old).encode(),
            self.original.replace(b"{", b'{"api":1,', 1),
        ):
            self.record.write_bytes(contents)
            self.reject()
        for key, value in (
            ("api", 0),
            ("cpu_paths", ["avx512"]),
            ("directory", "../wrong"),
            ("native", {}),
            ("format", True),
            ("commands", []),
            ("strata", None),
        ):
            data = {**self.info, key: value}
            self.record.write_text(json.dumps(data))
            self.reject()
            del data["record_sha256"]
            data["record_sha256"] = build.digest(data)
            self.record.write_text(json.dumps(data))
            self.reject()
        self.record.unlink()
        self.record.symlink_to(self.source_file)
        self.reject()

    def test_changed_libraries(self):
        self.publish()
        for name in build.LIBS:
            path = self.directory / name
            raw = path.read_bytes()
            path.write_bytes(raw + b"!")
            self.reject()
            path.unlink()
            self.reject()
            path.symlink_to(self.header)
            self.reject()
            path.unlink()
            path.write_bytes(raw)

    def test_mismatched_loaded_library_and_missing_symbols(self):
        self.publish()
        for name, symbol in zip(build.LIBS, ("clef_scatter", "clef_plan"), strict=True):
            path = self.directory / name
            orig = self.objects[path]
            for fault in ("api", "identity", "missing", "legacy"):
                bad = Mock()
                bad.torifuda_api.return_value = 0 if fault == "api" else abi.API
                bad.torifuda_build_id.return_value = (
                    b"wrong" if fault == "identity" else build.identity(self.info).encode()
                )
                if fault == "missing":
                    delattr(bad, symbol)
                if fault == "legacy":
                    del bad.torifuda_api
                self.objects[path] = bad
                with (
                    self.subTest(name=name, fault=fault),
                    self.assertRaisesRegex(SetupError, "torifuda build"),
                ):
                    build.load()
                self.objects[path] = orig

    def test_failed_build_keeps_last_valid_selection(self):
        self.publish()

        def edit_and_restore():
            self.source_file.write_bytes(b"transient")
            self.source_file.write_bytes(b"original")
            os.utime(self.source_file, ns=(1, 1))

        def damage_api():
            list(self.objects.values())[-1].torifuda_api.return_value = 0

        for action in (edit_and_restore, damage_api, subprocess.CalledProcessError(1, "cmake")):
            self.compile.side_effect = action
            with self.assertRaises(SetupError):
                build.build(None)
            self.assertEqual(self.record.read_bytes(), self.original)
            build.load()
        self.compile.side_effect = None
        with patch.object(Path, "replace", side_effect=InterruptedError), self.assertRaises(SetupError):
            build.build(None)
        self.assertEqual(self.record.read_bytes(), self.original)
        build.load()

    def test_changed_during_build(self):
        self.publish()
        for path in (self.native / "CMakeLists.txt", self.native / "new.cu", self.header, self.source_file):
            saved = path.read_bytes() if path.exists() else None
            self.configure.side_effect = lambda path=path: path.write_bytes(b"changed")
            with self.subTest(path=path), self.assertRaises(SetupError):
                build.build(None)
            self.assertEqual(self.record.read_bytes(), self.original)
            if saved is None:
                path.unlink()
            else:
                path.write_bytes(saved)
            build.load()


class VerificationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "release"
        self.root.mkdir()
        self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=tmp.name))
        self.file = self.root / verify.SCHEMA
        source = b"result = 42"
        self.file.write_bytes(source)
        self.enterContext(
            patch.object(
                verify,
                "FILES",
                {verify.SCHEMA: {"size": len(source), "sha256": hashlib.sha256(source).hexdigest()}},
            )
        )

    def test_public_pins(self):
        files = verify.PINS["files"]
        self.assertEqual(len(files), 50)
        self.assertEqual(sum(x["size"] for x in files.values()), 113870203964)
        self.assertEqual(
            files[verify.SCHEMA]["sha256"], "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e"
        )

    def test_consent_and_same_bytes(self):
        verify.verify(self.root)
        with self.assertRaisesRegex(SetupError, "trust-model-code") as denied:
            verify.authorize(self.root)
        for step in ("Review joint_schema_model.py", "verify", "decide", "batch", "serve", "pack-q4"):
            self.assertIn(step, str(denied.exception))
        self.assertEqual(verify.authorize(self.root, True), self.root)
        self.assertEqual(verify.authorize(self.root), self.root)
        self.file.with_suffix(".pyc").write_bytes(b"not code")
        self.assertEqual(verify.load_schema(self.root).result, 42)
        self.file.write_bytes(b"result = 43")
        with self.assertRaises(SetupError):
            verify.load_schema(self.root)
        with self.assertRaises(SetupError):
            verify.authorize(self.root, True)
        with self.assertRaises(SetupError):
            verify.verify(self.root, True)

    def test_missing_or_stale_verification_is_not_a_consent_prompt(self):
        with self.assertRaises(SetupError) as missing:
            verify.authorize(self.root)
        self.assertEqual(str(missing.exception), verify.REVERIFY)
        verify.verify(self.root)
        path = verify.receipt(self.root)
        stale = dict(json.loads(path.read_bytes()), revision="previous")
        path.write_text(json.dumps(stale))
        for trust in (False, True):
            with self.assertRaises(SetupError) as denied:
                verify.authorize(self.root, trust)
            self.assertEqual(str(denied.exception), verify.REVERIFY)
            self.assertEqual(json.loads(path.read_bytes()), stale)

    @patch.object(sys, "pycache_prefix", None)
    def test_schema_ignores_valid_unchecked_bytecode(self):
        # A normal import could accept this older version without checking the source.
        self.file.write_bytes(b"result = 77")
        cached = Path(
            py_compile.compile(
                str(self.file), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
            )
        )
        original = cached.read_bytes()
        self.file.write_bytes(b"result = 42")
        verify.verify(self.root, True)
        self.assertEqual(verify.load_schema(self.root).result, 42)
        self.file.write_bytes(b"result = 43")
        with self.assertRaisesRegex(SetupError, "Changed joint_schema_model"):
            verify.load_schema(self.root)
        self.assertEqual(cached.read_bytes(), original)

    def test_first_use_and_full_rehash(self):
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            verify.authorize(self.root, True)
            verify.authorize(self.root)
            self.assertEqual(digest.call_count, 1)
            verify.verify(self.root)
            self.assertEqual(digest.call_count, 2)

    def test_bad_name_size_and_link(self):
        other = self.root / "copy"
        self.file.rename(other)
        with self.assertRaises(SetupError):
            verify.verify(self.root)
        self.file.symlink_to(other)
        with self.assertRaises(SetupError):
            verify.verify(self.root)
        self.file.unlink()
        self.file.touch()
        with self.assertRaises(SetupError):
            verify.verify(self.root)

    def test_same_size_replacement_and_replayed_receipt(self):
        verify.verify(self.root, True)
        path = verify.receipt(self.root)
        saved = json.loads(path.read_bytes())
        for field in ("revision", "root", "files", "trust_model_code"):
            path.write_text(json.dumps(dict(saved, **{field: "wrong"})))
            with self.assertRaises(SetupError):
                verify.authorize(self.root)
        path.write_text(json.dumps(saved))
        other = self.root / "copy"
        other.write_bytes(self.file.read_bytes())
        other.replace(self.file)
        with self.assertRaises(SetupError):
            verify.authorize(self.root)

    def test_receipt_cannot_be_reused_inside_source(self):
        verify.verify(self.root, True)
        cache = verify.receipt(self.root).parent
        cache.rename(self.root / cache.name)
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)):
            for operation in (verify.authorize, verify.verify):
                with self.assertRaisesRegex(SetupError, "outside"):
                    operation(self.root, True)

    def test_interruption(self):
        target = verify.receipt(self.root)
        for action in ("replace", "fsync"):
            with patch.object(os, action, side_effect=InterruptedError), self.assertRaises(InterruptedError):
                verify.verify(self.root, True)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.iterdir()), [])
        with self.assertRaises(SetupError):
            verify.authorize(self.root)
        verify.verify(self.root, True)
        previous = target.read_bytes()
        with patch.object(os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            verify.verify(self.root)
        self.assertEqual(list(target.parent.iterdir()), [target])
        self.assertEqual(target.read_bytes(), previous)
        self.assertEqual(verify.authorize(self.root), self.root)
        verify.verify(self.root)
        with self.assertRaisesRegex(SetupError, "trust-model-code"):
            verify.authorize(self.root)


class EnvironmentTests(unittest.TestCase):
    def test_cpu_guard_precedes_loading(self):
        with (
            patch.object(Path, "read_text", return_value="flags : avx avx2 fma"),
            patch("ctypes.CDLL") as load,
        ):
            with self.assertRaisesRegex(SetupError, "avx512"):
                build.load("avx512")
            load.assert_not_called()

    @patch("torifuda.cuda.runtime")
    def test_gpu_visibility(self, runtime):
        for count in (0, 2):
            cuda = Mock()
            cuda.device_count.return_value = count
            with self.assertRaisesRegex(SetupError, f"{count} visible.*sm_86.*CUDA_VISIBLE_DEVICES"):
                system.check_gpu(SimpleNamespace(cuda=cuda))
            cuda.get_device_name.assert_not_called()
            cuda.get_device_capability.assert_not_called()
            cuda.mem_get_info.assert_not_called()

    @patch("torifuda.cuda.runtime")
    def test_gpu_capability_and_memory(self, runtime):
        cuda = Mock()
        torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.6"))
        cuda.device_count.return_value = 1
        cuda.get_device_name.return_value = "Example GPU"
        for major, minor in ((7, 5), (8, 0), (8, 7), (9, 0), (12, 0)):
            cuda.get_device_capability.return_value = (major, minor)
            with self.assertRaisesRegex(
                SetupError, rf"Example GPU.*{major}\.{minor}.*sm_86.*sm_89.*CUDA_VISIBLE_DEVICES"
            ):
                system.check_gpu(torch)
        cuda.mem_get_info.assert_not_called()
        for minor in (6, 9):
            cuda.get_device_capability.return_value = (8, minor)
            cuda.mem_get_info.return_value = (11 << 30) - 1, 12 << 30
            with self.assertRaisesRegex(SetupError, rf"Example GPU.*8\.{minor}.*11263 MiB.*11 GiB.*[Ff]ree"):
                system.check_gpu(torch)
            for free in (11 << 30, (11 << 30) + 1):
                cuda.mem_get_info.return_value = free, 12 << 30
                report = system.check_gpu(torch)
                self.assertEqual(report["name"], "Example GPU")
                self.assertEqual(report["capability"], f"8.{minor}")
                self.assertEqual(report["build_target"], "86-real")
                self.assertEqual(report["free"], free)
