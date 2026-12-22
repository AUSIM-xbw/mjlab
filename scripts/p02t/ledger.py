"""Reopen named states, trace actual blocks to frozen orders and retain per-step logs."""

import sys
from collections import Counter

import numpy as np
from benchmark_v1.common import checked, load, read, rows, save, sha, table
from p01.dataset import hash_array
from p01b.learning import adam_steps, setup
from p02.base import OUT as PRIOR

from .cache import BASE, FORK
from .core import BC, ENDS, OUT, STEPS, TT, checkpoint, full, name
from .engine import FIELDS, PARTS, PREF, Trainer, rate
from .offline import SEGMENTS
from .sampling import BOUND, ROOT, keyname, mapping
from .train import SEGMENT, TRAIN, destination


def orders():
  frozen = read(PREF / "orders.json")
  q = load(checked(ROOT / "quotas.npz", frozen["quotas"]))
  np.savez_compressed(TRAIN / "quotas.npz", **q)
  strata = np.load(ROOT / "kinds.npy")
  count = len(frozen["names"])
  seen = np.zeros((57600, 4), dtype="i8")
  results = []
  for key, h in frozen["files"].items():
    group, arm = key.split("-")
    plan = np.load(checked(mapping(group, arm), h["sha256"]), mmap_mode="r")
    goals = q[group if arm == "BC" else key]
    assert list(plan.shape) == h["shape"] and len(goals) == len(plan)
    for i in range(0, len(plan), 1024):
      chunk = plan[i : i + 1024]
      rec = chunk >= BOUND
      labels = strata[np.minimum(chunk // BASE, len(strata) - 1)].astype("i4")
      if rec.any():
        assert key == "C-BC"
        labels[rec] = count
        u = chunk[rec] - BOUND
        k = u % FORK - 40
        assert np.all((k >= 0) & (k < 200))
        bins = np.searchsorted([10, 40, 100], k, side="right")
        np.add.at(seen, (u // FORK, bins), 1)
      labels += np.arange(len(chunk), dtype="i4")[:, None] * (count + 1)
      actual = np.bincount(labels.ravel(), minlength=len(chunk) * (count + 1))
      np.testing.assert_array_equal(
        actual.reshape(len(chunk), -1), goals[i : i + len(chunk)]
      )
    results.append(
      dict(
        order=key,
        steps=len(plan),
        positions=plan.size,
        first=hash_array(plan[0]),
        last=hash_array(plan[-1]),
        verified=True,
      )
    )
    print("ORDER", key, plan.shape)
  assert seen.sum() == 26843546
  table(PREF / "verified-orders.csv", results)
  source = {
    (m["id"], m["sign"]): m
    for m in rows(PRIOR / "recovery/branches.csv.gz")
    if m["sign"] in ("plus", "minus")
  }
  counts = Counter()
  for m in rows(OUT / "data/train-index.csv.gz"):
    if m["sign"] == "base":
      continue
    j = (int(m["offset"]) - 40 - BOUND) // FORK
    entry = source[m["id"], m["sign"]]
    assert int(entry["valid"]) == int(m["valid"])
    for segment, n in zip(SEGMENTS, seen[j], strict=True):
      counts[segment, "all", "all"] += int(n)
      for field in ("grade", "part", "sign", "suite", "event", "kind", "group", "k"):
        counts[segment, field, entry[field]] += int(n)
  table(
    TRAIN / "recovery.csv",
    [
      dict(
        groups="C and D each",
        ms=ts,
        dimension=d,
        level=z,
        draws=n,
        fraction=n / int(seen.sum()),
      )
      for (ts, d, z), n in counts.items()
    ],
  )
  save(
    PREF / "order-audit.json",
    dict(
      files=len(results),
      bins=seen.sum(0),
      per_group=int(seen.sum()),
      verified_per_step=True,
    ),
  )


def state(g, arm, t):
  path = checkpoint(g, arm, t)
  tag = name(g, arm, t)
  m = read(TRAIN / "states" / (tag + ".json"))
  assert m == read(path.with_suffix(".json")) and m["id"] == tag
  tr = Trainer(g, arm, path)
  assert tr.t == t == adam_steps(tr.opt)
  assert (
    sum(m["sampler"]["consumed"]) + m["sampler"]["r1"] + m["sampler"]["r2"] == 2048 * t
  )
  if arm != "BC":
    assert m["parent"] == read(checkpoint(g, "BC", BC).with_suffix(".json"))["sha256"]
  if full(arm, t):
    metrics = rows(OUT / "val" / tag / "summary.csv")
    sets = {u["pool"]: u["axes"] for u in metrics if u["dimension"] == "all"}
    expected = {
      u["pool"]: u["axes"]
      for u in rows(OUT / "val/zero/summary.csv")
      if u["dimension"] == "all"
    }
    assert sets == expected and len(sets) == 3
  return dict(
    id=tag,
    group=g,
    arm=arm,
    step=t,
    file=str(path),
    digest=m["sha256"],
    weights=m["weights"],
    parent=m["parent"],
    adam=adam_steps(tr.opt),
    lr=m["scheduler"]["lr"],
    bytes=m["bytes"],
  )


def check(g):
  setup()
  blocks = []
  lineage = [state(g, "BC", 0)]
  fixed = rows(TT / "validation/periodic" / (name(g, "BC", 0) + ".csv"))
  totals: list[dict] = []
  h = read(PREF / "orders.json")
  for arm in ("BC", "DA", "BCplus"):
    base = 0 if arm == "BC" else BC
    stages = STEPS if arm == "BC" else ENDS
    root = destination(g, arm)
    order_name = keyname(g) + "-" + arm
    order = np.load(
      checked(mapping(g, arm), h["files"][order_name]["sha256"]), mmap_mode="r"
    )
    values = []
    schedules = []
    i = base
    counts = np.zeros(5, "i8")
    for t in range(base + SEGMENT, stages[-1] + 1, SEGMENT):
      doc = read(root / f"{t}.json")
      rec = load(checked(root / f"{t}.npz", doc["sha256"]))
      log = rec["updates"]
      assert log.shape == (SEGMENT, len(FIELDS)) and np.isfinite(log).all()
      assert (log[:, 5] > 0).all() and (log[:, 5] <= 32768).all()
      np.testing.assert_array_equal(
        rec["rates"], [rate(j) for j in range(t - SEGMENT + 1, t + 1)]
      )
      schedules.append(rec["rates"])
      values.append(log)
      for b in doc["blocks"]:
        assert i + 1 == b["start"] and (b["arm"], b["group"]) == (arm, g)
        assert b["base_plan"] == hash_array(order[i - base : b["step"] - base])
        i = b["step"]
        counts += b["counts"]
        blocks.append(
          dict(
            b,
            segment=t,
            segment_s=doc["seconds"],
            fixed_loss=doc["balance"],
            **dict(zip(PARTS, b["counts"], strict=True)),
          )
        )
      assert i == t
      val = rows(TT / "validation/periodic" / (name(g, arm, t) + ".csv"))
      assert len(val) == 10 and float(val[-1]["total"]) == doc["balance"]
      fixed.extend(val)
      if t in stages:
        lineage.append(state(g, arm, t))
        assert counts.sum() == (t - base) * 2048
        assert counts[2] == ((t * 2048 + 10) // 20 if g in "CD" and arm == "BC" else 0)
        assert counts[3] == (
          8192 * (1024 if t == ENDS[0] else 1280) if arm == "DA" else 0
        )
        assert counts[4] == (8192 * 768 if arm == "DA" and t == ENDS[-1] else 0)
        totals.append(
          dict(
            id=name(g, arm, t),
            group=g,
            arm=arm,
            step=t,
            updates=t - base,
            positions=counts.sum(),
            **dict(zip(PARTS, counts, strict=True)),
          )
        )
    np.savez_compressed(
      TRAIN / f"{g}-{arm}.npz",
      updates=np.concatenate(values),
      rates=np.concatenate(schedules),
      fields=np.array(FIELDS),
      steps=np.arange(base + 1, i + 1, dtype="i8"),
    )
  assert len(lineage) == 11
  table(TRAIN / f"{g}-states.csv", lineage)
  table(TRAIN / f"{g}-blocks.csv.gz", blocks)
  table(TRAIN / f"{g}-counts.csv", totals)
  table(OUT / "val" / f"{g}-periodic.csv.gz", fixed)
  end = [x for x in totals if full(x["arm"], x["step"])]
  save(
    TRAIN / f"{g}-verified.json",
    dict(
      states=len(lineage),
      fixed=len(fixed) // 10,
      updates=sum(x["updates"] for x in end),
      positions=sum(x["positions"] for x in end),
      source_counts={p: sum(x[p] for x in end) for p in PARTS},
      config=sha(PREF / "formal.json"),
    ),
  )
  print("VERIFIED", g, len(lineage), len(blocks))


if __name__ == "__main__":
  for label in sys.argv[1:]:
    if label == "orders":
      orders()
    else:
      check(label)
