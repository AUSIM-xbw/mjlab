#!/usr/bin/env python3
"""Validate and extract a controller delta archive deterministically.

Archives must contain one top-level ``controller/`` prefix. Extraction targets
are package directories (for example ``.../src/controller``), so the prefix is
removed only after all members have passed path and package-shape checks.
"""

from __future__ import annotations

import argparse
import posixpath
import tarfile
from pathlib import Path


REQUIRED_FILES = ("package.xml", "CMakeLists.txt", "include/mpc.h")


def validate_members(archive: Path) -> list[str]:
    with tarfile.open(archive, "r") as tar:
        names = [member.name for member in tar.getmembers() if member.name]
    if not names:
        raise ValueError("archive is empty")

    normalized = []
    for name in names:
        name = name.replace("\\", "/")
        if name.startswith("/") or name == ".." or name.startswith("../"):
            raise ValueError(f"unsafe archive member: {name}")
        clean = posixpath.normpath(name)
        if clean != name or clean.startswith("../") or "/../" in f"/{clean}/":
            raise ValueError(f"non-canonical archive member: {name}")
        if clean != "controller" and not clean.startswith("controller/"):
            raise ValueError(f"expected controller/ prefix, got: {name}")
        normalized.append(clean)

    members = set(normalized)
    missing = [f"controller/{required}" for required in REQUIRED_FILES if f"controller/{required}" not in members]
    if missing:
        raise ValueError("missing required package files: " + ", ".join(missing))
    return normalized


def extract(archive: Path, target: Path) -> None:
    validate_members(archive)
    if not target.is_dir():
        raise ValueError(f"extraction target is not an existing directory: {target}")

    with tarfile.open(archive, "r") as tar:
        for member in tar.getmembers():
            if not (member.isdir() or member.isreg()):
                raise ValueError(f"unsupported archive member type: {member.name}")
            normalized = member.name.replace("\\", "/")
            if normalized == "controller":
                continue
            relative = normalized.split("/", 1)[1]
            if not relative:
                continue
            member.name = relative
            tar.extract(member, target)

    missing = [target / required for required in REQUIRED_FILES if not (target / required).is_file()]
    if missing:
        raise RuntimeError("post-extraction files missing: " + ", ".join(str(path) for path in missing))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        members = validate_members(args.archive)
        extract(args.archive, args.target)
    except (OSError, tarfile.TarError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"validated {len(members)} members and extracted to {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
