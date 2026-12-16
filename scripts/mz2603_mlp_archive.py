"""Freeze the selected single-graph runtime and index local evidence."""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from mz2603_mlp_collect import ASSET_URDF, CFG, paths

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def copy(src, dest):
  if dest.exists():
    if sha(src) != sha(dest):
      raise RuntimeError(f"Different content already present at {dest}")
  else:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    assert sha(src) == sha(dest)


def package(root, selection):
  desc = read(root / "reports" / (selection + ".json"))
  assert desc["test_opened"] == 0 and desc["validation_only"]
  tag = desc["chosen"]
  candidate = desc["candidates"][tag]
  source = root / "exports" / candidate["run"] / tag
  contract = read(source / "contract.json")
  assert contract["graph_verified"] and contract["weights"] == candidate["model"]
  assert contract["parameters"] == 5568528 and contract["input"] == [1, 384]
  assert sha(contract["weights"]["path"]) == contract["weights"]["sha256"]
  out = root / "release"
  for name, digest in contract["files"].items():
    assert sha(source / name) == digest
    copy(source / name, out / name)
  copy(source / "contract.json", out / "contract.json")
  copy(contract["weights"]["path"], out / "selected.pt")
  _, _, executor = paths(root)
  for asset in (executor, CFG, ASSET_URDF):
    copy(asset, out / asset.name)
  for key in ("README.md", "HOST.md", "RUNBOOK.md", "TABLES.md"):
    src = Path("reports/mz2603_pure_mlp") / key
    copy(src, root / "source" / src)
    if key == "HOST.md":
      contents = src.read_text().replace("](../../", "](../source/")
      dest = out / key
      if dest.exists() and dest.read_text() != contents:
        raise RuntimeError("Host documentation already frozen")
      dest.write_text(contents)
    else:
      copy(src, out / key)
  copy(root / "reports" / (selection + ".json"), out / "selection.json")
  verification = read(root / "onnx/selected/check.json")
  assert verification["graph"] == sha(out / "policy.onnx") and verification[
    "executor"
  ] == sha(executor)
  assert all(
    r["complete"] and r["replay_identical"] and r["features_identical"]
    for r in verification["validation"]
  )
  assert verification["teacher_queries"] == 0 and len(verification["validation"]) == 2
  copy(root / "onnx/selected/check.json", out / "host_check.json")
  evidence = Path("reports/mz2603_pure_mlp/evidence")
  for path in evidence.rglob("*"):
    if path.is_file():
      copy(path, out / "evidence" / path.relative_to(evidence))
      copy(path, root / "source" / path)
  dump(
    out / "bundle.json",
    dict(
      chosen=tag,
      passed=desc["passed"],
      report_only=desc.get("report_only", []),
      original_passed=desc.get("original_passed", desc["passed"]),
      validation_only=True,
      files={
        str(path.relative_to(out)): sha(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "bundle.json"
      },
    ),
  )
  print("bundle", tag, sha(out / "policy.onnx"), desc["passed"])


def index(root):
  # Large waveform and cache hashes recorded on write and verified during
  # ingestion/scoring. Do not silently substitute files from a different run.
  seen = {}
  for group in ("demos", "cache", "runs"):
    for p in (root / group).rglob("*.json"):
      if p.stem.isdigit() and "scores" not in p.parts:
        data = read(p)
        for key, check in (
          ("pack", "sha256"),
          ("file", "cache_sha256"),
          ("input", "input_sha256"),
        ):
          if key in data:
            path = Path(data[key])
            if path.is_relative_to(root):
              if path in seen and seen[path] != data[check]:
                raise ValueError(f"Conflicting digest {path}")
              seen[path] = data[check]
  if not all(p.is_file() for p in seen):
    raise ValueError("An indexed local artifact is missing")
  items: list[dict] = []
  kinds = Counter()
  for p in sorted(root.rglob("*")):
    if not p.is_file() or p.name == "ARTIFACT_MANIFEST.json":
      continue
    rel = p.relative_to(root)
    if p.suffix == ".partial":
      raise RuntimeError(f"Pending output {rel}")
    category = rel.parts[0]
    experiment = (
      rel.parts[1]
      if len(rel.parts) > 2 and category in ("training", "exports", "runs", "onnx")
      else category
    )
    digest = seen.get(p)
    entry = dict(
      path=str(rel),
      category=category,
      group=experiment,
      bytes=p.stat().st_size,
      sha256=digest or sha(p),
      hash_source="producer metadata" if digest else "archive read",
    )
    items.append(entry)
    kinds[category] += 1
  dump(
    root / "ARTIFACT_MANIFEST.json",
    dict(
      schema=1,
      local_only=True,
      external_dependencies=(
        "freeze/protocol.json, freeze/compact_all.json and the project checkout"
      ),
      files=items,
      count=len(items),
      bytes=sum(e["bytes"] for e in items),
      counts=dict(kinds),
    ),
  )
  print("indexed", len(items), kinds)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("selection")
  args = p.parse_args()
  root = args.root
  package(root, args.selection)
  for pattern in (
    "scripts/mz2603_mlp_*",
    "scripts/mz2603_timed_contacts.py",
    "src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/*.py",
    "src/mjlab/tasks/mz2603_distillation/unified/timed/*.py",
    "configs/mz2603_pure_mlp.yaml",
    "tests/test_mz2603_pure_mlp.py",
  ):
    for path in Path().glob(pattern):
      if path.is_file():
        copy(path, root / "source" / path)
  index(root)


if __name__ == "__main__":
  main()
