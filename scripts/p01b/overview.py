"""Report planned exposure first, then primary B1 and B2-B4 by suite and role."""

import argparse
from collections import Counter, defaultdict

from benchmark_v1.behavior import mean
from benchmark_v1.common import read, rows, save, table

from .common import QUICK, REPORT, endpoints, name
from .score import TAUS

DEST = REPORT / "overview"
COUNTS = "n ready accepted adjacent trusted bypass guard guard_deceleration command state high_request high_applied high_applied_ready static velocity stopping recovery modified native negative low other".split()


def parts(items, fields):
  out = defaultdict(list)
  for row in items:
    out[tuple(row[f] for f in fields)].append(row)
  for vals, values in out.items():
    yield dict(zip(fields, vals, strict=True)), values


def compute(tag, t):
  base = REPORT / "benchmark" / tag
  info = read(base / "endpoint.json")

  def get(key):
    p = base / "tables" / (key + ".csv.gz")
    return rows(p) if p.exists() else []

  runs = rows(base / "runs.csv")
  assert len(runs) == 8 + info["tests"] and len(set(x["id"] for x in runs)) == len(runs)
  assert all(int(x["teacher_calls"]) == 0 for x in runs)
  cal = [r for r in runs if r["suite"] == "Calibration8"]
  fits = rows(base / "calibration.csv")
  channels = Counter((r["hand"], r["channel"]) for r in fits if r["ms"])
  reasons = Counter(r["status"] for r in fits)
  missing = [f"{h}_{k}" for h in ("left", "right") for k in "pr" if not channels[h, k]]
  assert len(cal) == 8
  full_cal = all(r["complete"] == "True" for r in cal)
  assert (info["tau_ms"] is not None) == (not missing and full_cal)
  t["calibration"].append(
    dict(
      model=tag,
      **{
        k: info[k]
        for k in (
          "group",
          "arm",
          "step",
          "tau_ms",
          "weights",
          "signature",
          "teacher_calls",
          "ticks",
          "planned",
          "seconds",
        )
      },
      complete=sum(x["complete"] == "True" for x in cal),
      available=int(info["tau_ms"] is not None),
      reason="incomplete"
      if not full_cal
      else "missing channels"
      if missing
      else "identified",
      missing="|".join(missing),
      **{f"{h}_{k}": channels[h, k] for h in ("left", "right") for k in "pr"},
      **reasons,
    )
  )
  support = {x["id"]: x for x in get("support") if x["controller"] == "P01"}
  constraints = {x["id"]: x for x in get("constraints")}
  health = {x["id"]: x for x in get("P0_P1")}
  base_rows = {x["id"]: x for x in get("matrix")}
  assert len(support) == len(constraints) == len(health) == info["tests"]
  assert {u for u in support if u in QUICK} == set(QUICK)
  assert int(info["complete"]) == sum(x["complete"] == "True" for x in runs)
  for x in runs:
    uid = x["id"]
    key = dict(model=tag, **x)
    if x["suite"] != "Calibration8":
      d = constraints[uid]
      h = health[uid]
      s = support[uid]
      key.update(
        **{k: d[k] for k in COUNTS + ["restarts", "entry_rejected", "never_received"]},
        **{
          k: h[k]
          for k in [
            "contact",
            "nonfinite",
            "violation_ticks",
            "sustained",
            "overspeed",
            "overacceleration",
            "detached",
            "near_limit",
          ]
        },
        **{k: s[k] for k in ["own", "common", "lost"]},
        scenario=base_rows[uid]["scenario"],
        status_group=base_rows[uid]["status_group"],
        execution=base_rows[uid]["execution"],
      )
      if (
        int(d["accepted"]) == 0
        or x["reason"]
        or int(s["own"]) == 0
        or d["entry_rejected"] == "True"
      ):
        t["exceptions"].append(key)
    t["runs"].append(key)
  for label in ["Q1", "Q2_Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "recovery_own"]:
    for a in get(label):
      if a["controller"] != "P01":
        continue
      if a.get("status"):
        t["events"].append(dict(model=tag, metric=label, **a))
  hands = [r for r in get("hands") if r["primary"] == "True"]
  for scope in ["quick", "full"] if info["tests"] == 162 else ["quick"]:
    root = dict(
      model=tag, scope=scope, step=info["step"], arm=info["arm"], group=info["group"]
    )
    selected = [
      r
      for r in t["runs"]
      if r["model"] == tag
      and r["suite"] != "Calibration8"
      and (scope == "full" or r["id"] in QUICK)
    ]
    assert len(selected) == (16 if scope == "quick" else 162)
    for by in [[], ["suite"], ["suite", "scenario"]]:
      for key, items in parts(selected, by):
        n = len(items)
        totals = {
          k: sum(int(x[k]) for x in items)
          for k in COUNTS
          + [
            "own",
            "common",
            "lost",
            "contact",
            "sustained",
            "overspeed",
            "overacceleration",
            "nonfinite",
            "violation_ticks",
            "restarts",
          ]
        }
        assert totals["own"] >= totals["common"]
        planned = sum(int(x["main"]) for x in items)
        t["coverage"].append(
          dict(
            root,
            by="+".join(by) or "all",
            **key,
            planned=n,
            planned_ticks=planned,
            received=sum(int(x["accepted"]) > 0 for x in items),
            never_received=sum(x["never_received"] == "True" for x in items),
            rejected_entry=sum(x["entry_rejected"] == "True" for x in items),
            bypassed=sum(int(x["bypass"]) > 0 for x in items),
            complete=sum(x["complete"] == "True" for x in items),
            failed=sum(bool(x["reason"]) for x in items),
            physics=sum(x["reason"] == "physics" for x in items),
            detachment=sum(x["reason"] == "detachment" for x in items),
            eligible=sum(int(x["own"]) > 0 for x in items),
            paired=sum(int(x["common"]) > 0 for x in items),
            eligible_rate=totals["own"] / planned,
            common_rate=totals["common"] / planned,
            **totals,
          )
        )
    cards = [r for r in hands if scope == "full" or r["id"] in QUICK]
    for by in [
      [],
      ["suite"],
      ["suite", "scenario"],
      ["hand"],
      ["role"],
      ["suite", "scenario", "role"],
    ]:
      for key, items in parts(cards, ["controller", "domain", *by]):
        data = {}
        for k in ["p_sync", "r_sync", "M2", "M3", "p_ms", "r_ms"]:
          values = [float(row[k]) for row in items if row.get(k)]
          data[k] = mean(values)
          data[k + "_n"] = len(values)
        t["tracking"].append(
          dict(
            root,
            by="+".join(by) or "all",
            **key,
            case_hands=len(items),
            supported=sum(int(x["ticks"]) > 0 for x in items),
            **data,
          )
        )
    if scope == "quick":
      t["quick"].extend(dict(model=tag, **r) for r in cards)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--available", action="store_true")
  opts = parser.parse_args()
  t = defaultdict(list)
  for spec in endpoints():
    tag = name(*spec)
    if spec[2] == 512:
      continue
    if opts.available and not (REPORT / "benchmark" / tag / "scored.json").exists():
      continue
    compute(tag, t)
  events = []
  for key, items in parts(
    t["events"], ["model", "metric", "suite", "scenario", "role", "status"]
  ):
    events.append(dict(key, count=len(items)))
  t["behavior"] = events
  for k, items in t.items():
    if items:
      table(DEST / (k + ".csv.gz" if k in ("quick", "events") else k + ".csv"), items)
  counts = {
    k: sum(1 for row in t["runs"] if row["suite"] == k)
    for k in ("Calibration8", "B1", "B2", "B3", "B4")
  }
  out = dict(
    runs=len(t["runs"]),
    cases=counts,
    complete=sum(row["complete"] == "True" for row in t["runs"]),
    reason=dict(Counter(row["reason"] for row in t["runs"] if row["reason"])),
    steps=sum(int(r["ticks"]) for r in t["runs"]),
    teacher_calls=sum(int(r["teacher_calls"]) for r in t["runs"]),
    endpoints=len(t["calibration"]),
    tau_identified=sum(x["available"] for x in t["calibration"]),
    reference_tau_ms=TAUS,
  )
  if not opts.available:
    assert out["runs"] == 2032 and out["endpoints"] == 36
    assert counts == dict(Calibration8=288, B1=136, B2=992, B3=432, B4=184)
  save(DEST / "counts.json", out)
  print("OVERVIEW COMPLETE", out)


if __name__ == "__main__":
  main()
