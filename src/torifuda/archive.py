"""Create a local source archive of the committed Torifuda HEAD."""

import argparse
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from .build import REVISION, SUBMODULE, expected, git, is_root
from .system import ROOT, SetupError


def archive_prefix(root, head):
    # Read the same commit we package, even if the working tree has changed.
    try:
        metadata = git(root, "cat-file", "blob", head + ":pyproject.toml")
        version = tomllib.loads(metadata.decode("utf-8"))["project"]["version"]
    except (KeyError, TypeError, ValueError, SetupError) as exc:
        raise SetupError("Cannot read the committed project version") from exc
    if not isinstance(version, str) or not re.fullmatch(r"[0-9][0-9A-Za-z._+!-]*", version):
        raise SetupError("Invalid project version for a source archive")
    return f"torifuda-{version}/"


def archive(root, output):
    if not is_root(root):
        raise SetupError("Create a source archive from a Torifuda Git clone")
    head = git(root, "rev-parse", "HEAD").decode().strip()
    revision = expected(root)
    if git(root, "ls-tree", head, "--", REVISION):
        raise SetupError("STRATA_REVISION must not be tracked")
    if git(root, "rev-parse", head + ":" + SUBMODULE).decode().strip() != revision:
        raise SetupError("Strata gitlink changed")
    prefix = archive_prefix(root, head)
    with TemporaryDirectory() as tmp:
        pin = Path(tmp) / REVISION
        pin.write_bytes((revision + "\n").encode("ascii"))
        # --add-file uses the prefix in effect at that point in the argument list.
        data = git(root, "archive", "--format=tar", "--prefix=" + prefix, "--add-file=" + str(pin), head)
    with output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .tar file")
    archive(ROOT, parser.parse_args().output)
