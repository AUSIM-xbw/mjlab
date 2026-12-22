"""Pair by exact case and source tick, including a four-way second-round contrast."""

import argparse
from collections import defaultdict
from functools import partial
from multiprocessing import get_context

import numpy as np
from benchmark_v1.behavior import joint_diffs, mean, norm, pairs, rms, vel
from benchmark_v1.common import HANDS, episode, load, read, save, table, wavepath
from benchmark_v1.delay import costs, fit
from p01.base import AX, benchmark
from p01.dataset import hash_array

from .common import A2, GROUPS, PB, QUICK, REPORT, SOURCE, endpoints, full, name
from .score import REFERENCES, TAUS, file, locals_for

TARGET = REPORT / "contrasts"
METRICS = [
  "sync_mm",
  "sync_deg",
  "M2",
  "M3",
  "linear_rms",
  "angular_rms",
  "J5",
  "B30",
  "p_ms",
  "r_ms",
  "M4_p",
  "M4_r",
]


def designs():
  plan: list[dict] = []

  def add(kind, tags, coeff=(1, -1), include_full=False):
    key = f"{kind}__{'__'.join(tags)}"
    for scope in ["quick", "full"] if include_full else ["quick"]:
      plan.append(dict(key=key, kind=kind, scope=scope, tags=tags, coeff=coeff))

  def ref(tag, isfull):
    for r in REFERENCES:
      add("student_minus_" + r, [tag, r], include_full=isfull)
    add("four_controllers", [tag, *REFERENCES], (), isfull)

  for a, n in [(a, n) for g, a, n in endpoints() if g == "N0L0" and n != 512]:
    for loss in ["L0", "L1"]:
      add(
        "N1_minus_N0",
        [name(arch + loss, a, n) for arch in ("N1", "N0")],
        include_full=full(a, n),
      )
    for arch in ["N0", "N1"]:
      add(
        "L1_minus_L0",
        [name(arch + loss, a, n) for loss in ("L1", "L0")],
        include_full=full(a, n),
      )
    four = [name(g, a, n) for g in GROUPS]
    add("factorial", four, (), full(a, n))
    for tag in four:
      ref(tag, full(a, n))
  for g in GROUPS:
    base = name(g, "BC", 8192)
    for n in (8704, 9216):
      d, b = [name(g, a, n) for a in ("DA", "BCplus")]
      add("DA_minus_BCplus", [d, b])
      add("BCplus_minus_BC8192", [b, base])
      add("DA_minus_BC8192", [d, base], include_full=n == 9216)
    add(
      "round2_difference",
      [name(g, a, n) for a in ("DA", "BCplus") for n in (9216, 8704)],
      (1, -1, -1, 1),
    )
  plan.append(
    dict(
      key="all_quick",
      kind="all_students",
      scope="quick",
      tags=[name(*u) for u in endpoints() if u[2] != 512],
      coeff=[],
    )
  )
  plan.append(
    dict(
      key="all_full",
      kind="all_students",
      scope="full",
      tags=[name(*u) for u in endpoints() if full(*u[1:])],
      coeff=[],
    )
  )
  return plan


def common_diffs(items, coeff):
  values = {}
  for metric in METRICS:
    x = [u.get(metric) for u in items]
    values[metric] = float(np.dot(x, coeff)) if all(y is not None for y in x) else None
  return values


def measurements(c, ep, tag, x, targets):
  # One delay sweep per controller and hand, even when many contrasts reference it.
  n = c["samples"]
  s = int(x["support"].sum())
  fk = x["fk"]
  ref = tag in REFERENCES
  lag = TAUS[tag] if ref else read(PB / "replays" / tag / "endpoint.json")["tau_ms"]
  grouped = {item["hash"]: item["mask"] for item in targets}
  p = wavepath(A2 if ref else PB / "replays" / tag, tag if ref else "P01", c)
  with np.load(p) as z:
    velocity = z["body_state"][:s, 19 + AX]
  results = {}
  for sig, mask in grouped.items():
    j, b = joint_diffs(velocity, mask[:s])
    results[sig] = dict(
      J5=rms(j[np.isfinite(j).all(1)]), B30=rms(b[np.isfinite(b).all(1)])
    )
  for h, _hand in enumerate(HANDS):
    target = ep.poses[:s, h]
    y = fk[:, h]
    loss = costs(target, y) if s else None
    speed = vel(y[:s]) if s > 1 else None
    maps = {}
    for sig, mask in grouped.items():
      select = mask[:s]
      active = pairs(select) if s else select
      entry = dict(
        results[sig],
        model=tag,
        tau=lag,
        linear_rms=rms(norm(speed[0][active])) if speed else None,
        angular_rms=rms(norm(speed[1][active])) if speed else None,
      )
      for j, channel in enumerate("pr"):
        f = (
          fit(loss, target, select, j, periodic=c["scenario"] == "S03")[0]
          if s
          else dict(ms=None, status="no_support")
        )
        entry.update({channel + "_ms": f["ms"], channel + "_status": f["status"]})
      # Local delay uses a 50 Hz phase in windows with continuous 200 Hz support.
      loc = defaultdict(list)
      locals_for(loc, {}, target, loss, select, select, c["scenario"] == "S03", n)
      entry["local_ms"] = {
        (row["channel"], row["start"]): row["common_ms"]
        for row in loc["local"]
        if row["common_ms"] is not None
      }
      maps[sig] = entry
    for t in targets:
      mask = t["mask"]
      for period in (4, 1) if c["suite"] == "B1" else (1,):
        phase = np.arange(n) % period == 0
        mk = mask & phase
        count = int(mk.sum())
        own = int((x["ok"] & phase).sum())
        row = dict(
          maps[t["hash"]],
          total=phase.sum(),
          own=own,
          common=count,
          lost=own - count,
          loss_fraction=1 - count / own if own else None,
          sync_mm=mean(x["sync"][mk, h, 0]),
          sync_deg=mean(x["sync"][mk, h, 1]),
          M2=mean(x["aligned"][mk, h, 0]) if lag is not None else None,
          M3=mean(x["aligned"][mk, h, 1]) if lag is not None else None,
        )
        if period == 4:
          for j, channel in enumerate("pr"):
            f = (
              fit(loss, target, mk[:s], j)[0]
              if s
              else dict(ms=None, status="no_support")
            )
            row.update({channel + "_ms": f["ms"], channel + "_status": f["status"]})
        t["rows"][h, period][tag] = row


def one(c, plans):
  uid = c["id"]
  selected = [p for p in plans if p["scope"] == "full" or uid in QUICK]
  if not selected:
    return [], []
  tags = sorted({tag for p in selected for tag in p["tags"]})
  data = {tag: load(file(tag, uid)) for tag in tags}
  ep = episode(SOURCE, c)
  tasks = defaultdict(list)
  jobs = []
  for p in selected:
    mask = np.all(np.stack([data[tag]["ok"] for tag in p["tags"]]), axis=0)
    job: dict = dict(p, mask=mask, hash=hash_array(mask), rows=defaultdict(dict))
    jobs.append(job)
    for tag in p["tags"]:
      tasks[tag].append(job)
  for tag in tags:
    measurements(c, ep, tag, data[tag], tasks[tag])
  values = []
  deltas = []
  for job in jobs:
    for (h, period), records in job["rows"].items():
      keys = dict(
        contrast=job["key"],
        kind=job["kind"],
        scope=job["scope"],
        suite=c["suite"],
        scenario=c["scenario"],
        id=uid,
        hand=HANDS[h],
        role=c["hand_roles"][h],
        hz=200 // period,
        primary=period == (4 if c["suite"] == "B1" else 1),
        mask200=job["hash"],
      )
      items = [records[k] for k in job["tags"]]
      both = set.intersection(*(set(x["local_ms"]) for x in items))
      for row in items:
        local = row.pop("local_ms")
        for ch in "pr":
          matches = [local[k] for k in sorted(both) if k[0] == ch]
          row[f"M4_{ch}_n"] = len(matches)
          row[f"M4_{ch}"] = (
            rms(np.array(matches) - row["tau"]) if row["tau"] is not None else None
          )
        values.append(dict(keys, **row))
      if job["coeff"]:
        deltas.append(
          dict(
            keys,
            **common_diffs(items, job["coeff"]),
            total=items[0]["total"],
            common=items[0]["common"],
            own_min=min(x["own"] for x in items),
            own_max=max(x["own"] for x in items),
          )
        )
  return values, deltas


def rollup(rows, key):
  out = []
  for cuts in [(), ("suite",), ("suite", "scenario"), ("hand",), ("role",)]:
    bins = defaultdict(list)
    fields = ["contrast", "kind", "scope", *key, *cuts]
    for x in rows:
      if x["primary"]:
        bins[tuple(x[k] for k in fields)].append(x)
    for group, items in bins.items():
      a = dict(zip(fields, group, strict=True))
      a.update(
        by="+".join(cuts) or "all",
        case_hands=len(items),
        eligible=sum(x["common"] > 0 for x in items),
        total=sum(x["total"] for x in items),
        common=sum(x["common"] for x in items),
      )
      if key:
        a.update(own=sum(x["own"] for x in items), lost=sum(x["lost"] for x in items))
      for k in METRICS:
        vals = [x[k] for x in items if x[k] is not None]
        a[k] = mean(vals)
        a[k + "_n"] = len(vals)
      out.append(a)
  return out


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--available", action="store_true")
  opts = parser.parse_args()
  plans = designs()
  if opts.available:
    plans = [
      p
      for p in plans
      if all(
        tag in REFERENCES or (REPORT / "benchmark" / tag / "scored.json").exists()
        for tag in p["tags"]
      )
    ]
  cases = [c for c in benchmark()["cases"] if c["suite"] != "Calibration8"]
  table(TARGET / "designs.csv", plans)
  values = []
  deltas = []
  with get_context("fork").Pool(opts.workers) as pool:
    for i, (v, d) in enumerate(pool.imap(partial(one, plans=plans), cases)):
      values.extend(v)
      deltas.extend(d)
      if not (i + 1) % 20:
        print("PAIRED", i + 1, len(values), flush=True)
  assert len(deltas) == sum(
    (344 if p["scope"] == "full" else 36) for p in plans if p["coeff"]
  )
  assert len(values) == sum(
    len(p["tags"]) * (344 if p["scope"] == "full" else 36) for p in plans
  )
  for label, items in [("measures", values), ("changes", deltas)]:
    table(TARGET / (label + ".csv.gz"), items)
    table(
      TARGET / (label + "_summary.csv"),
      rollup(items, ["model"] if label == "measures" else []),
    )
  save(
    TARGET / "counts.json",
    dict(plans=len(plans), measures=len(values), changes=len(deltas)),
  )
  print("PAIRS COMPLETE", len(plans), len(values), len(deltas))


if __name__ == "__main__":
  main()
