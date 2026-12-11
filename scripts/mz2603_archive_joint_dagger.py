"""Build and read back hashed release archives for the joint DAgger study."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mz2603_collect import digest
from mz2603_prepare_corpus import write_json

PREFIX = "mz2603-joint-dagger-20261210"
ASSET_LIMIT = 1_950_000_000


def read(path):
  return json.loads(path.read_bytes())


def member(source, name, application, sha=None):
  return {
    "source": str(source.resolve(strict=True)),
    "path": name,
    "purpose": application,
    "expected_sha256": sha,
  }


def check_entries(entries):
  names = set()
  for entry in entries:
    path = Path(entry["path"])
    source = Path(entry["source"])
    if (
      path.is_absolute()
      or ".." in path.parts
      or path.as_posix() in names
      or not source.is_file()
      or source.stat().st_size >= ASSET_LIMIT
    ):
      raise ValueError(f"Invalid or duplicate archive member {entry}")
    names.add(path.as_posix())


def write_tar(output, group, parts, *, prefix: str | None = None):
  check_entries(parts)
  destination = output / f"{prefix or PREFIX}-{group}.tar.zst"
  temporary = destination.with_suffix(".zst.partial")
  inventory = {}
  with temporary.open("xb") as out:
    with subprocess.Popen(
      ["zstd", "-T2", "-3", "-q"], stdin=subprocess.PIPE, stdout=out
    ) as process:
      if process.stdin is None:
        raise RuntimeError("Archive compression did not expose a writer")
      with tarfile.open(fileobj=process.stdin, mode="w|") as tar:
        for part in sorted(parts, key=lambda row: row["path"]):
          path, name = Path(part["source"]), part["path"]
          sha = digest(path)
          if part["expected_sha256"] is not None and part["expected_sha256"] != sha:
            raise ValueError(f"Frozen source changed at {path}")
          info = tar.gettarinfo(str(path), arcname=name)
          info.uid = info.gid = info.mtime = 0
          info.uname = info.gname = ""
          info.mode = 0o644
          with path.open("rb") as stream:
            tar.addfile(info, fileobj=stream)
          inventory[name] = {
            "path": name,
            "bytes": info.size,
            "sha256": sha,
            "purpose": part["purpose"],
            "experiment_group": group,
            "storage": {"asset": destination.name},
          }
      process.stdin.close()
      if process.wait() != 0:
        raise RuntimeError(f"zstd failed for {destination}")
  seen = set()
  with subprocess.Popen(
    ["zstd", "-qdc", str(temporary)], stdout=subprocess.PIPE
  ) as process:
    if process.stdout is None:
      raise RuntimeError("Archive decompression did not expose a reader")
    with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
      for info in tar:
        row = inventory[info.name]
        data = tar.extractfile(info)
        if data is None or info.name in seen or info.size != row["bytes"]:
          raise ValueError(f"Archive directory entry changed at {info.name}")
        with data:
          checksum = hashlib.sha256()
          while block := data.read(1024 * 1024):
            checksum.update(block)
          if checksum.hexdigest() != row["sha256"]:
            raise ValueError(f"Archive read-back SHA-256 differs for {info.name}")
        seen.add(info.name)
    process.stdout.read()
    if process.wait() or seen != inventory.keys():
      raise RuntimeError(f"Read-back was incomplete for {destination}")
  if temporary.stat().st_size >= ASSET_LIMIT:
    raise ValueError(f"Release asset exceeds the planned size cap: {destination}")
  os.link(temporary, destination)
  temporary.unlink()
  item = {
    "name": destination.name,
    "bytes": destination.stat().st_size,
    "sha256": digest(destination),
    "members": len(inventory),
  }
  print(
    f"Verified archive {item['name']} with {item['members']} original files", flush=True
  )
  return item, list(inventory.values())


def verify_or_write(output, group, entries, *, prefix: str | None = None):
  index = output / f"{group}.verified.json"
  if index.exists():
    old = read(index)
    asset = output / old["asset"]["name"]
    if (
      digest(asset) != old["asset"]["sha256"]
      or sorted(entry["path"] for entry in entries)
      != sorted(row["path"] for row in old["files"])
      or any(
        entry["expected_sha256"] not in (None, row["sha256"])
        for entry, row in zip(
          sorted(entries, key=lambda x: x["path"]),
          sorted(old["files"], key=lambda x: x["path"]),
          strict=True,
        )
      )
    ):
      raise ValueError(
        f"A finalized archive changed or has different members for {group}"
      )
    return old
  asset, files = write_tar(output, group, entries, prefix=prefix)
  result = {"asset": asset, "files": files}
  write_json(index, result)
  return result


def training_groups(study, audit):
  scope = {}
  for group, report in audit["groups"].items():
    rows = []
    run = study / "runs" / group
    for checkpoint in report["checkpoints"]:
      path = Path(checkpoint["path"])
      rows.append(
        member(
          path,
          f"runs/{group}/{path.name}",
          "Policy and AdamW checkpoint",
          checkpoint["sha256"],
        )
      )
    for name, role in {
      "config.yaml": "Expanded run configuration",
      "objectives.yaml": "Actual objective weights",
      "mixture.json": "Actual mixture",
      "recipe.json": "Frozen recipe and fingerprints",
      "training_metrics.jsonl": "Original per-update training trace",
      "gradient_diagnostics.jsonl": "Original per-loss and per-module gradient diagnostics",
      "optimization_index.npz": "Original optimization windows, response rows and masks",
      "training_exposure.json": "Actual optimization exposure",
      "result.json": "Run summary",
      "DONE.json": "Final checkpoint and result fingerprints",
      "latest.json": "Original resumable checkpoint locator",
    }.items():
      rows.append(
        member(
          run / name,
          f"runs/{group}/{name}",
          role,
          report["training_metrics_sha256"]
          if name == "training_metrics.jsonl"
          else None,
        )
      )
    scope[f"training-{group.lower()}"] = rows
  return scope


def chunked(group, files, part_budget):
  current, stored, number = [], 0, 1
  for row in files:
    size = Path(row["source"]).stat().st_size
    if size > part_budget:
      raise ValueError(f"Archive member is larger than a part: {row['path']}")
    if current and stored + size > part_budget:
      yield f"{group}-part{number}", current
      current, stored, number = [], 0, number + 1
    current.append(row)
    stored += size
  if current:
    yield (group if number == 1 else f"{group}-part{number}"), current


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--index", type=Path, required=True)
  parser.add_argument("--study", type=Path)
  parser.add_argument("--audit", type=Path)
  parser.add_argument("--files", type=Path, help="Groups of explicit files to archive")
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument(
    "--part-budget",
    type=int,
    default=ASSET_LIMIT - 10_000_000,
    help="Maximum uncompressed member bytes per independently extractable part",
  )
  args = parser.parse_args()
  if not 0 < args.part_budget <= ASSET_LIMIT - 10_000_000 or args.jobs < 1:
    parser.error(
      "Use a positive part budget below the asset size cap and positive jobs"
    )
  if args.index.exists():
    raise FileExistsError(args.index)
  if args.files:
    groups = read(args.files)
  elif args.study and args.audit:
    groups = training_groups(args.study, read(args.audit))
  else:
    parser.error("Provide an explicit file list or verified training study")
  parts = [
    part
    for group, entries in groups.items()
    for part in chunked(group, entries, args.part_budget)
  ]
  args.out.mkdir(parents=True, exist_ok=True)
  with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    indexes = list(pool.map(lambda part: verify_or_write(args.out, *part), parts))
  write_json(
    args.index,
    {
      "assets": [row["asset"] for row in indexes],
      "files": [file for row in indexes for file in row["files"]],
    },
  )


if __name__ == "__main__":
  main()
