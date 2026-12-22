"""Create a review archive with a source patch and independently check every member."""

import subprocess
import tempfile
import zipfile
from pathlib import Path

from benchmark_v1.common import read, rows, save, sha

from .base import HERE, OUT, REVIEW


def main():
  base = read(REVIEW / "identity.json")["base"]
  patch = REVIEW / "P01-A.patch"
  patch.write_bytes(
    subprocess.check_output(
      [
        "git",
        "diff",
        "--binary",
        base,
        "--",
        "AGENTS.md",
        "docs/source/changelog.rst",
        "scripts/p01.sh",
        "scripts/p01",
      ]
    )
  )
  assert b"scripts/p01/train.py" in patch.read_bytes()
  (REVIEW / "COMMANDS.md").write_bytes((HERE / "README.md").read_bytes())
  (REVIEW / "student.yaml").write_bytes((OUT / "assets/student.yaml").read_bytes())
  for name in (
    "audit.csv",
    "samples.csv",
    "gradients.csv",
    "intersections.csv",
    "mutation.csv",
    "resume.csv",
    "val.csv",
    "independence.csv",
    "limit_trace.csv.gz",
    "tests.json",
    "benchmark_smoke/paired.csv",
    "receipt_contract.json",
  ):
    assert (REVIEW / name).stat().st_size
  assert (
    len(rows(REVIEW / "samples.csv")) == 360 and len(rows(REVIEW / "curves.csv")) == 256
  )
  assert read(REVIEW / "smoke.json")["discarded"]
  save(
    REVIEW / "source.json",
    dict(
      base=base,
      patch=sha(patch),
      files={p.name: sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},
      entry=sha(HERE.parent / "p01.sh"),
    ),
  )
  checks = REVIEW / "SHA256SUMS"
  members = [p for p in sorted(REVIEW.rglob("*")) if p.is_file() and p != checks]
  checks.write_text("".join(f"{sha(p)}  {p.relative_to(REVIEW)}\n" for p in members))
  out = OUT / "MZ2603-P01-A-Review.zip"
  with zipfile.ZipFile(
    out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7
  ) as z:
    for p in [*members, checks]:
      z.write(p, p.relative_to(REVIEW))
  with zipfile.ZipFile(out) as z, tempfile.TemporaryDirectory(dir=OUT) as scratch:
    assert not z.testzip()
    z.extractall(scratch)
    for line in (Path(scratch) / checks.name).read_text().splitlines():
      h, key = line.split("  ", 1)
      assert sha(Path(scratch) / key) == h
    assert len(z.namelist()) == len(members) + 1
  out.with_suffix(".zip.sha256").write_text(f"{sha(out)}  {out.name}\n")
  print(out, sha(out), len(members), out.stat().st_size)


if __name__ == "__main__":
  main()
