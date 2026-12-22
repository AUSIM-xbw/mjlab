"""A2 shadow only for real on-policy collection. Each lane owns its full state."""

import gc
import math
import sys
from time import monotonic

import numpy as np
from benchmark_v1.common import (
  checked,
  digest,
  episode,
  read,
  rows,
  save,
  sha,
  table,
  wavepath,
)
from p01.base import benchmark
from p01.evaluate import MODEL, calibration
from p01.model import weights
from p01b.common import QUICK, SOURCE
from p01b.fleet import batch, start_workers, stop_workers
from p02.base import cases_of, target

from .core import BC, ENDS, OUT, TT, checkpoint, endpoints, full, name
from .engine import load_net, policy


def bench_episode(c):
  return episode(SOURCE, c)


def selected(r):
  by_id = cases_of("B01")
  tasks: list[dict] = []
  for row in rows(OUT / "online" / f"R{r}.csv"):
    i = int(row["index"])
    c = by_id[i]
    assert c["id"] == row["id"] and c["input_sha256"] == row["sha256"]
    assert c["q0_digest"] == row["q0"] and c["split"] == "Train" and c["ticks"] == 4060
    tasks.append(dict(c, index=i))
  assert len(tasks) == 360
  return tasks


def directory(g, r):
  return TT / "online" / g / f"round{r}"


def check_pool(g, r, items, model, seconds):
  dest = directory(g, r)
  records = []
  ids = []
  for c in items:
    p = dest / (c["id"] + ".json")
    m = read(p)
    assert m["frozen"] == model["weights"] and m["input_sha256"] == c["input_sha256"]
    assert m["shadow_queries"] == m["commits"] and not m["wrong_receipts"]
    assert not m["misses"] and m["pre_max"] <= 1e-10
    f = dest / (c["id"] + ".samples.npz")
    with np.load(checked(f, m["features_hash"])) as x:
      k = x["k"]
      assert len(k) == m["valid"] and x["x"].shape == (len(k), 638)
      assert (k < 4000).all() and np.all(k[:-1] < k[1:])
      ids.append(4000 * c["index"] + k)
    records.append(
      dict(
        m,
        family=c["family_id"],
        q0_digest=c["q0_digest"],
        hand=c["hand"],
        role=c["kind"],
        design=c["group"],
        pair=c["pair"],
      )
    )
  keys = np.concatenate(ids)
  assert len(keys) == len(np.unique(keys)) == sum(r["valid"] for r in records)
  np.save(dest / "ids.npy", keys)
  table(OUT / "online" / f"{g}-r{r}.csv", records)
  info = dict(
    group=g,
    round=r,
    model_step=model["step"],
    model=model["sha256"],
    frozen=model["weights"],
    samples=len(keys),
    ids=sha(dest / "ids.npy"),
    seconds=seconds,
    records=len(items),
    total={
      k: sum(x[k] for x in records)
      for k in [
        "main",
        "tail",
        "ticks",
        "axes",
        "valid",
        "shadow_queries",
        "commits",
        "resync",
        "wrong_receipts",
        "misses",
      ]
    },
    errors=sum(len(x["errors"]) for x in records),
    terminal=sum(x["termination"] != "complete" for x in records),
  )
  save(OUT / "online" / f"{g}-r{r}.json", info)
  save(dest / "index.json", dict(info, cases=records))
  print("COLLECTED", info)


def collect(g, r, proof=False):
  start = monotonic()
  dest = directory(g, r)
  if not proof and (dest / "index.json").exists():
    return
  tasks: list[dict] = selected(r)
  home = TT
  if proof:
    tasks = [tasks[0], next(c for c in tasks if c.get("initial_override"))]
    tasks = [dict(c, ticks=128) for c in tasks]
    home = TT / "checks/fleet"
    dest = home / "online" / g / f"round{r}"
  dest.mkdir(parents=True, exist_ok=True)
  pending = [c for c in tasks if not (dest / (c["id"] + ".json")).exists()]
  actors = start_workers(
    range(min(20, len(pending))), online=r, read_episode=target, output=home
  )
  if proof:
    net = policy("N0", read(OUT / "preflight/trial-scale.json")).eval()
    model = dict(weights=weights(net))
  else:
    net, model = load_net(checkpoint(g, *[("BC", BC), ("DA", ENDS[0])][r - 1]))
  if pending:
    # Keep each native shadow and its 20 s timeline together. All batches
    # use the same frozen model and the pool is assembled in roster order.
    for begin in range(0, len(pending), 120):
      group = pending[begin : begin + 120]
      parties = [
        (pipe, net, g, model["weights"], group[i :: len(actors)])
        for i, pipe, _ in actors
        if i < len(group)
      ]
      batch(parties, 0, online=r, read_episode=target)
      gc.collect()
    stop_workers(actors)
  assert weights(net) == model["weights"]
  if proof:
    info = [read(dest / (c["id"] + ".json")) for c in tasks]
    assert all(x["shadow_queries"] == x["commits"] == 128 for x in info)
    save(OUT / "preflight/fleet.json", dict(probes=info))
  else:
    check_pool(g, r, tasks, model, monotonic() - start)


def fixed(specs):
  started = monotonic()
  complete = full(*specs[0][1:])
  assert all(full(*s[1:]) == complete for s in specs)
  tags = [name(*s) for s in specs]
  rows_ = {c["id"]: c for c in benchmark()["cases"]}
  cases = [
    rows_[r["id"]]
    for r in rows(OUT / "preflight/fixed.csv")
    if r["calibration"] == "True" or complete or r["quick"] == "True"
  ]
  cal = [c for c in cases if c["suite"] == "Calibration8"]
  assert len(cal) == 8 and len(cases) == (170 if complete else 24)
  groups = min(28, max(12, len(tags))) // len(tags)
  actors = start_workers(
    range(groups * len(tags)), read_episode=bench_episode, output=TT
  )
  models = []
  for i, (tag, spec) in enumerate(zip(tags, specs, strict=True)):
    net, item = load_net(checkpoint(*spec))
    assert item["id"] == tag
    key = digest(
      [
        item["sha256"],
        item["config"],
        sha(OUT / "preflight/fixed.csv"),
        "no-shadow",
        sha(OUT / "data/scale.json"),
      ]
    )
    dest = TT / "replays" / tag
    actors_i = actors[groups * i : groups * (i + 1)]
    models.append((tag, dest, net, item, key, actors_i))
  short = sorted((c for c in cases if c["suite"] != "B1"), key=lambda c: c["ticks"])
  long = [c for c in cases if c["suite"] == "B1"]
  # Avoid a full long tail per short lane or per endpoint.
  parts = max(1, math.ceil(len(tags) * len(short) / 336))
  slices = [list(q) for q in np.array_split(np.array(short, dtype=object), parts)] + [
    long
  ]
  if len(tags) == 1 and not complete:
    slices = [cases]
  timing = []
  for j, chunk in enumerate(slices):
    batches = []
    for tag, dest, net, _item, key, workers in models:
      todo = [
        c for c in chunk if not wavepath(dest, MODEL, c).with_suffix(".json").exists()
      ]
      for i, (_, pipe, _) in enumerate(workers):
        lane = todo[i::groups]
        if lane:
          batches.append((pipe, net, tag, key, lane))
    if batches:
      seconds = batch(batches, 0, read_episode=bench_episode)
      timing.append(
        dict(
          chunk=j, seconds=seconds, models=tags, lanes=sum(len(b[-1]) for b in batches)
        )
      )
      save(TT / "logs" / f"{tags[0]}-{j}-simulation.json", timing[-1])
      gc.collect()
  stop_workers(actors)
  for tag, dest, net, item, key, _ in models:
    assert weights(net) == item["weights"]
    rec = []
    for c in cases:
      m = read(wavepath(dest, MODEL, c).with_suffix(".json"))
      assert m["signature"] == key and m["input_sha256"] == c["input_sha256"]
      assert (
        m["teacher_calls"] == 0
        and m["endpoint"] == tag
        and m["quick"] == (c["id"] in QUICK)
      )
      rec.append(m)
    tau = calibration(dest, cal, False)
    out = OUT / "benchmark" / tag
    table(out / "runs.csv", rec)
    (out / "calibration.csv").write_bytes((dest / "fits.csv").read_bytes())
    info = dict(
      **{k: item[k] for k in ("group", "arm", "step", "id", "weights", "parent")},
      model=item["sha256"],
      signature=key,
      calibration=len(cal),
      tau_ms=tau,
      quick=sum(r["quick"] for r in rec),
      tests=len(rec) - len(cal),
      complete=sum(r["complete"] for r in rec),
      planned=sum(r["planned"] for r in rec),
      ticks=sum(r["ticks"] for r in rec),
      teacher_calls=sum(r["teacher_calls"] for r in rec),
      seconds=monotonic() - started,
      shared=timing,
    )
    save(out / "endpoint.json", info)
    save(dest / "endpoint.json", info)
    print("EVALUATED", tag, info["tests"], info["complete"], info["tau_ms"])


if __name__ == "__main__":
  if sys.argv[1] == "collect":
    collect(sys.argv[2], int(sys.argv[3]), "proof" in sys.argv)
  else:
    jobs = {name(*spec): spec for spec in endpoints()}
    pending = [
      jobs[tag]
      for tag in sys.argv[2:]
      if not (TT / "replays" / tag / "endpoint.json").exists()
    ]
    if pending:
      fixed(pending)
