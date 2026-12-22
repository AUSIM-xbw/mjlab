"""Materialize compact statistics per immutable slice, retaining the raw timeline separately."""

import multiprocessing as mp
import sys
import time
from collections import defaultdict

import numpy as np
from benchmark_v1.common import read, save, sha, table
from benchmark_v1.runtime import DetachmentRule, configure

from .base import caltime, cases_of, stage, target
from .cells import points
from .evaluation import score
from .measures import Measures
from .records import load, wave, write


def path(batch, part, index):
  return stage(batch) / "statistics" / part / f"{index:04}"


def dump(directory, tables, arrays, scales, ids):
  directory.mkdir(parents=True, exist_ok=True)
  hashes = {}
  for key, items in tables.items():
    if not items:
      continue
    f = directory / (key + ".csv.gz")
    table(f, items)
    hashes[f.name] = sha(f)
  for k, x in {**arrays, "moments": scales.payload()}.items():
    f = directory / (k + ".npz.zst")
    hashes[f.name] = write(f, x)
  save(directory / "done.json", dict(ids=ids, digests=hashes))


def base_slice(task):
  batch, index, cases = task
  d = path(batch, "native", index)
  if (d / "done.json").exists():
    return index
  tables = defaultdict(list)
  cells = []
  joint = []
  measures = Measures()
  rule = DetachmentRule.from_config()
  lock = caltime()
  ids = []
  support = []
  candidates_by_id = {}
  for i, c in cases:
    f = wave(c)
    meta = read(f.with_suffix(".json"))
    w = load(f, check=True)
    p = target(c).poses[:, :2]
    w["body_state"] = w["body_state"].astype("f8")
    if c["suite"] != "D4":
      from .anchors import candidates

      candidates_by_id[c["id"]] = candidates(c, w, p)
    results = score(c, p, w, tables, rule, lock)
    support.append(results["own"])
    measures.observe(
      w, ["all", c["suite"], c["group"], c["kind"], c["suite"] + "-" + c["group"]]
    )
    pts, combos = points(i, p, w, results)
    assert pts[(pts["fk"] == 0) & (pts["h"] == 0)]["ticks"].sum() == len(p)
    cells.append(pts)
    joint.append(combos)
    row = {
      k: c[k]
      for k in (
        "id",
        "family_id",
        "batch_id",
        "split",
        "suite",
        "kind",
        "group",
        "pair",
        "hand",
        "difficulty",
        "relation",
        "bank_index",
        "target_digest",
        "input",
        "input_sha256",
        "witness",
        "witness_sha256",
        "q0_digest",
        "attempt",
        "member",
      )
    }
    row.update(
      index=i,
      q0_yaw=c["q0"][0],
      q0_pitch=c["q0"][1],
      max_mm=max(c["step_mm"]),
      max_deg=max(c["step_deg"]),
      initial_mm=max(c["initial_mm"]),
      initial_deg=max(c["initial_deg"]),
      seed=c["seed"],
      proof=c["proof"],
      path=f,
      **{
        k: meta[k]
        for k in (
          "ticks",
          "reason",
          "bytes",
          "sha256",
          "receipt_delta",
          "valid",
          "axis",
          "hands",
        )
      },
    )
    tables["base"].append(row)
    ids.append(c["id"])
  save(stage(batch) / "candidates" / f"{index:04}.json", candidates_by_id)
  dump(
    d,
    tables,
    dict(
      cells=dict(pts=np.concatenate(cells), joint=np.concatenate(joint)),
      support=dict(own=np.stack(support)),
    ),
    measures,
    ids,
  )
  return index


def main(key, part, nt, watch=False):
  configure()
  root = stage(key)
  if part == "native":
    items = cases_of(key)
    process = base_slice

    def present(c):
      return wave(c).with_suffix(".json").exists()
  else:
    from .correction import prepare, recovery_slice
    from .records import branch

    prepare(key)
    items = read(root / "anchors.json")["anchors"]
    process = recovery_slice

    def present(c):
      return branch(c).with_suffix(".json").exists()

  todo = {
    i // 60: list(enumerate(items[i : i + 60], i))
    for i in range(0, len(items), 60)
    if not (path(key, part, i // 60) / "done.json").exists()
  }
  start = time.monotonic()
  while todo:
    ready = [i for i, ls in todo.items() if all(present(c) for _, c in ls)]
    if not ready:
      if not watch:
        raise RuntimeError(f"missing {key} {part} {list(todo)[:3]}")
      time.sleep(15)
      continue
    with mp.get_context("fork").Pool(min(nt, len(ready))) as pool:
      for i in pool.imap_unordered(process, [(key, i, todo[i]) for i in ready]):
        del todo[i]
        print("SLICE", part, key, i, len(todo), round(time.monotonic() - start, 1))
  print("ANALYZED", key, part)


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2], int(sys.argv[3]), "--watch" in sys.argv)
