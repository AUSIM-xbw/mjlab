"""Check MZ2603 run files, including individual members of compressed archives."""

import argparse
import csv
import gzip
import hashlib
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Protocol


class Readable(Protocol):
  def read(self, size: int, /) -> bytes: ...


def digest(stream: Readable) -> tuple[int, str]:
  sha = hashlib.sha256()
  size = 0
  while chunk := stream.read(1024 * 1024):
    sha.update(chunk)
    size += len(chunk)
  return size, sha.hexdigest()


def verify(assets: Path, repo: Path) -> None:
  index = repo / "reports/RUN_FILES.csv.gz"
  groups: dict[Path, dict[str, tuple[int, str]]] = defaultdict(dict)
  with gzip.open(index, "rt", encoding="utf8", newline="") as stream:
    for row in csv.DictReader(stream):
      root = {"experiment": repo, "artifacts": assets}[row["branch"].split("/")[0]]
      item = (root / row["stored_as"]).resolve()
      if not item.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid file path {item}")
      name = row["member"]
      if name in groups[item]:
        raise ValueError(f"Duplicate entry {item} {name}")
      groups[item][name] = (int(row["size_bytes"]), row["sha256"])

  count = 0
  for item, expected in groups.items():
    if not item.is_file():
      raise FileNotFoundError(item)
    if item.name.endswith(".tar.gz"):
      with tarfile.open(item, "r|gz") as archive:
        for entry in archive:
          if not entry.isfile() or entry.name not in expected:
            raise ValueError(f"Unexpected archive member {item} {entry.name}")
          member = archive.extractfile(entry)
          if member is None or digest(member) != expected.pop(entry.name):
            raise ValueError(f"Content mismatch {item} {entry.name}")
          count += 1
    elif len(expected) == 1:
      name, reference = expected.popitem()
      opener = gzip.open if item.suffix == ".gz" and not name.endswith(".gz") else open
      with opener(item, "rb") as data:
        if digest(data) != reference:
          raise ValueError(f"Content mismatch {item}")
      count += 1
    if expected:
      raise ValueError(f"Unverified entries in {item} {list(expected)[:5]}")
  print(f"Verified {count:,} run files from {len(groups):,} stored files.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "assets", type=Path, help="Root of the downloaded artifacts branch"
  )
  verify(parser.parse_args().assets, Path(__file__).resolve().parents[1])
