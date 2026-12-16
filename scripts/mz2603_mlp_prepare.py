"""Freeze the existing split metadata and prepare only missing Train inputs."""

import argparse
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mz2603_collect_unified_policy import prepare_input

from mjlab.tasks.mz2603_distillation.holdout import reject_validation
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def prep(arg):
  root, row = arg
  reject_validation(row)
  output = root / "inputs" / "train"
  key = root / "proof" / f"{row['id']}.json"
  if key.exists():
    old = read(key)
    if any(old[k] != v for k, v in row.items()):
      raise ValueError("Source metadata changed")
    if "input" in old and sha(root / old["input"]) != old["input_sha256"]:
      raise ValueError("Changed cached input")
    return old
  try:
    result = prepare_input(row, root, output)
  except (
    ValueError,
    RuntimeError,
    OSError,
    KeyError,
    AssertionError,
    IndexError,
  ) as err:
    result = dict(row, input_failure=f"{type(err).__name__}: {err}")
  dump(key, result)
  return result


def freeze(root, bc, joint, base):
  manifest = read(base / "reference/inputs.json")
  config = read(base / "protocol.json")
  assert (
    config["playback_ns"],
    config["horizon_ns"],
    config["tick_ns"],
    config["test"],
  ) == (25000000, 15000000, 5000000, 0)
  for tag in ("native", "executor", "angles", "model"):
    obj = manifest[tag]
    assert sha(obj["path"]) == obj["sha256"]
  val = set()
  for g, n in (("fixed", 31), ("new", 29)):
    assert len(manifest["cohorts"][g]) == n
    for row in manifest["cohorts"][g]:
      assert sha(base / "reference" / g / f"{row['id']}.npz") == row["sha256"]
      val.add(row["source_sha256"])
  sources = {}
  held = set(val)
  parts = set()
  held_parts = set()
  checks = {}
  packs = {}
  teacher = None
  for file, existing in [
    (bc / "sources/frozen_sources.json", bc / "packs-train/manifest.json"),
    (joint / "sources/new_frozen.json", base / "packs/manifest.json"),
  ]:
    for path in (file, existing):
      checks[str(path)] = sha(path)
    for ep in read(file)["episodes"]:
      h = ep["source_sha256"]
      hashes = {it["sha256"] for it in ep["source_parts"]}
      if ep["split"] != "train":
        held.add(h)
        held_parts.update(hashes)
        continue
      reject_validation(ep)
      assert ep["id"] not in sources and not hashes & parts
      parts.update(hashes)
      sources[ep["id"]] = ep
    catalog = read(existing)
    if teacher is None:
      teacher = catalog["provenance"]
    assert teacher == catalog["provenance"] and catalog["control_period_ns"] == 5000000
    for e in catalog["episodes"]:
      assert (
        e["split"] == "train"
        and e["source_sha256"] == sources[e["id"]]["source_sha256"]
      )
      if e["status"] == "accepted":
        packs[e["id"]] = dict(
          id=e["id"],
          pack=str(existing.parent / e["path"]),
          input=e["source_input"],
          sha256=e["sha256"],
          input_sha256=e["input_sha256"],
          source_sha256=e["source_sha256"],
          ticks=e["audit"]["ticks"],
          action_ticks=e["audit"]["action_ticks"],
        )
  assert len(sources) == len(set(x["source_sha256"] for x in sources.values())) == 4112
  assert (
    not {x["source_sha256"] for x in sources.values()} & held and not parts & held_parts
  )
  assert len(packs) == 1009 and len(val) == 60
  pending = [r for i, r in sources.items() if i not in packs and i >= 100000]
  pending.sort(key=lambda r: r["source_duration_ns"])
  assert len(pending) == 3101
  # Existing Teacher rejects remain rejected. Never open a sealed stream.
  folder = root / "freeze"
  protocol = dict(
    base=str(base),
    bc=str(bc),
    joint=str(joint),
    teacher=teacher,
    parent=config["parent"],
    validation=manifest["cohorts"],
    test_opened=0,
    inputs=checks,
    train=len(sources),
    hours=sum(r["source_duration_ns"] for r in sources.values()) / 3.6e12,
    cached=len(packs),
    pending=len(pending),
    previously_rejected=sorted(set(sources) - set(packs) - {e["id"] for e in pending}),
    seed=26121217,
  )
  for name, data in (
    ("protocol", protocol),
    ("sources", list(sources.values())),
    ("existing", list(packs.values())),
    ("pending", dict(episodes=pending, data_contract="unified_teacher_200hz_v1")),
  ):
    dest = folder / (name + ".json")
    if dest.exists() and read(dest) != data:
      raise ValueError(f"Changed {name}")
    dump(dest, data)
  print(
    "Train",
    len(sources),
    protocol["hours"],
    "h. Existing",
    len(packs),
    "New",
    len(pending),
    "Validation",
    len(val),
    "Test closed.",
    flush=True,
  )
  return pending


def main():
  a = argparse.ArgumentParser()
  for name in ("root", "bc", "joint", "base"):
    a.add_argument(name, type=Path)
  a.add_argument("--workers", type=int, default=12)
  args = a.parse_args()
  pending = freeze(args.root, args.bc, args.joint, args.base)
  d = args.root / "prepared"
  (d / "inputs/train").mkdir(parents=True, exist_ok=True)
  (d / "proof").mkdir(exist_ok=True)
  entries = []
  with ProcessPoolExecutor(
    max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
  ) as pool:
    for row in pool.map(prep, ((d, x) for x in pending)):
      entries.append(row)
      if len(entries) % 128 == 0:
        print(
          "prepared",
          len(entries),
          "errors",
          sum("input_failure" in r for r in entries),
          flush=True,
        )
  dump(d / "selection.json", entries)
  print(
    "prepared",
    len(entries),
    Counter(
      r["input_failure"][:120] for r in entries if "input_failure" in r
    ).most_common(10),
  )


if __name__ == "__main__":
  main()
