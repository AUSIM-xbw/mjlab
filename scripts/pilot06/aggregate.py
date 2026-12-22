"""Reduce over equal-weight cases and hands; density counts remain tick-weighted."""

import json
from collections import Counter, defaultdict

import numpy as np
from benchmark_v1.common import read, rows, table

from .base import HANDS, ROOT, N, frozen, wave
from .density import library
from .signals import CACHE, OUT


def compact(p, x):
  from benchmark_v1.common import clean

  p.parent.mkdir(exist_ok=True, parents=True)
  p.write_text(
    json.dumps(
      x, default=clean, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
  )


def average(rows, key):
  v = [r[key] for r in rows if r.get(key) is not None]
  return float(np.mean(v)) if v else None


def reduce_cases(t):
  lookup = {r["id"]: r for r in t["execution"]}
  groups = defaultdict(list)
  for row in t["cases"]:
    for f in [
      ("suite", "difficulty", "domain"),
      ("suite", "difficulty", "domain", "task"),
      ("suite", "difficulty", "domain", "hand", "role"),
      ("suite", "difficulty", "domain", "task", "hand", "role"),
    ]:
      groups[tuple((k, row[k]) for k in f)].append(row)
  metrics = "M1_p_ms M1_r_ms M2 M3 M2_p95 M3_p95 sync_p sync_r M4_p_rms M4_r_rms Q1_bias_mm Q1_bias_deg Q1_vibration_mm Q1_vibration_deg Q23_p_cross_rms Q23_r_cross_rms Q23_p_near_count Q23_p_near_ms Q23_p_catchup_max Q4_gain Q4_phase_deg Q5_stable_ms Q5_settled Q5_overshoot_mm Q6_rebound_max Q7_peak_mm Q7_peak_deg Q8_settled Q8_static_settled".split()
  result = []
  for k, g in groups.items():
    cases = defaultdict(list)
    for x in g:
      cases[x["id"]].append(x)
    e = [lookup[name] for name in cases]
    row = dict(
      dict(k),
      cases=len(cases),
      hands=len(g),
      planned=len(e) * N,
      executed=sum(x["observed"] for x in e),
      received=sum(x["received"] for x in e),
      eligible=sum(x["eligible"] for x in e),
      completed=sum(x["completed"] for x in e),
      early=sum(not x["completed"] for x in e),
      failed=sum(x["termination"] != "full" for x in e),
      hand_ticks=sum(x["ticks"] for x in g),
      label_full=sum(x["full"] for x in e),
      partial=sum(x["partial"] for x in e),
      none=sum(x["none"] for x in e),
      unidentifiable_p=sum(x["M1_p_ms"] is None for x in g),
      unidentifiable_r=sum(x["M1_r_ms"] is None for x in g),
    )
    for name in metrics:
      v = [z for items in cases.values() if (z := average(items, name)) is not None]
      row[name] = np.mean(v) if len(v) else None
      row[name + "_n"] = len(v)
    for j in ("p", "r"):
      row["M4_" + j + "_windows"] = sum(x["M4_" + j + "_n"] for x in g)
    result.append(row)
  t["metrics"] = result
  t["denominators"] = [r for r in result if "hand" not in r and "task" not in r]
  for axis in {r["axis"] for r in t["labels"]}:
    for mode in ("valid", "exact"):
      some = [r for r in t["labels"] if r["axis"] == axis and r["mode"] == mode]
      buckets = defaultdict(list)
      for r in some:
        for idx in [("all", "all"), (r["suite"], "all"), (r["suite"], r["task"])]:
          buckets[idx].append(r)
      for (suite, task), g in buckets.items():
        stats = {
          key: sum(x[key] for x in g)
          for key in ("ticks", "axis_valid", "full", "partial", "none")
        }
        t["label_groups"].append(
          dict(
            suite=suite,
            task=task,
            axis=axis,
            mode=mode,
            **stats,
            rate=stats["axis_valid"] / stats["ticks"],
            max_gap=max(x["gap_ticks"] for x in g),
            max_full_gap=max(x["longest_without_full"] for x in g),
          )
        )
  t["label_groups"].sort(key=lambda x: (x["suite"], x["task"], x["mode"], x["axis"]))


def clips(t, cases):
  events = t["events"]
  index = {c["id"]: c for c in cases}
  rows = [r for r in t["cases"] if r["domain"] == "observed"]
  out = []

  def pick(label, test, score, denom, metric):
    candidates = sorted([e for e in test if score(e) is not None], key=score)
    if not candidates:
      out.append(
        dict(category=label, selection="none", exposed=denom, count=0, metric=metric)
      )
      return
    for select, i in [("typical", (len(candidates) - 1) // 2), ("worse", -1)]:
      e = candidates[i]
      a = int(e["start"])
      stop = next(x["observed"] for x in t["execution"] if x["id"] == e["id"])
      b = min(int(e["end"]), stop)
      focus = a
      if e["event"] == "hold":
        focus = max(a, b - 200)
      if e["event"] == "held_disturbance":
        focus = a + (b - a) // 2
      if e["event"] == "hole_valid":
        focus = a
      if e["event"] == "turn":
        focus = e["target_tick"]
      pair = index[e["id"]]["pair_id"]
      compare = candidates[0] if i == -1 else candidates[-1]
      out.append(
        dict(
          category=label,
          selection=select,
          exposed=denom,
          count=len(candidates),
          metric=metric,
          id=e["id"],
          pair_id=pair,
          hand=e.get("hand", "both"),
          task=e["task"],
          start=max(0, focus - 70),
          end=min(stop, focus + 151),
          focus=focus,
          interval_a=a,
          interval_b=b,
          score=score(e),
          contrast=compare["id"],
          contrast_tick=compare["start"],
          contrast_score=score(compare),
        )
      )

  def choices(kind):
    return [
      e
      for e in events
      if e["event"] == kind and e.get("domain", "observed") == "observed"
    ]

  for h in HANDS:
    pick(
      h + "_static",
      [e for e in choices("hold") if e["hand"] == h and e["task"] == "hold"],
      lambda x: x.get("mm"),
      sum(r["task"] == "hold" and r["hand"] == h for r in rows),
      "bias_mm",
    )
  pick(
    "near_slow",
    [e for e in choices("near_stop_p") if e["speed"] <= 20.001],
    lambda e: e["ms"],
    sum(
      r.get("Q23_p_steady_ms", 0) > 0
      and index[r["id"]]["parameters"].get("speed_mm_s", 1e5) <= 20.001
      for r in rows
    ),
    "duration_ms",
  )
  pick(
    "stop",
    [
      e
      for e in choices("stop")
      if e["task"] in ("stop", "linear")
      and (e.get("exit_count") or not e.get("settled") or not e.get("final_in_band"))
    ],
    lambda e: e.get("max_mm"),
    len([e for e in choices("stop") if e["task"] in ("stop", "linear")]),
    "unstable_max_mm",
  )
  pick(
    "held",
    choices("held_disturbance"),
    lambda e: e["peak"],
    sum(r["role"] == "hold" and index[r["id"]]["moving"] != [] for r in rows),
    "baseline_change_mm",
  )
  pick(
    "boundary",
    choices("Q8_static_recover"),
    lambda e: e.get("max_mm"),
    sum(r["suite"] == "D4" and r["role"] == "move" for r in rows),
    "post_return_max_mm",
  )
  pick(
    "moving",
    choices("Q8_recover"),
    lambda e: e.get("max_mm"),
    len(choices("Q8_recover")),
    "moving_return_mm",
  )
  pick("gap", choices("hole_valid"), lambda e: e["ms"], len(cases), "label_gap_ms")
  pick(
    "correction",
    [e for e in choices("peak_request_difference") if e["peak"] > 1e-5],
    lambda e: e["peak"],
    len(cases),
    "max_abs_req_app",
  )
  pick(
    "reversal",
    choices("turn"),
    lambda e: e.get("rebound"),
    len(choices("turn")),
    "rebound_mm_s",
  )
  for r in rows:
    if r.get("M2") is not None:
      r["start"] = min(400, int(r["support"]) // 2)
      r["end"] = r["support"]
      r["event"] = "reference"
  covered = {
    row["id"] for row in t["execution"] if row["eligible"] == N and row["full"] >= N - 5
  }
  valid = [
    r
    for r in rows
    if r["difficulty"] == "timed"
    and r["role"] == "move"
    and r["ticks"] == N
    and r["id"] in covered
  ]
  pick("reference", valid, lambda e: e["M2"], len(valid), "observed_M2_mm")
  for r in rows:
    for k in ("start", "end", "event"):
      r.pop(k, None)
  return out


def main():
  cases = frozen()
  OUT.mkdir(exist_ok=True, parents=True)
  t = defaultdict(list)
  hist = defaultdict(Counter)

  def collect(bins):
    for g, h, k, v, data in bins:
      freq = hist[g, h, k, v]
      for row in data:
        freq[tuple(row[:-1])] += int(row[-1])

  library_bins, bank = library()
  collect(library_bins)
  dashboard = ROOT / "viewer"
  compact(dashboard / "bank.json", bank)
  for c in cases:
    doc = read(CACHE / (c["id"] + ".json"))
    assert doc["sha256"] == read(wave(c).with_suffix(".json"))["sha256"]
    z = doc["tables"]
    collect(z.pop("bins"))
    for k, v in z.items():
      t[k].extend(v)
    t["manifest"].append(
      {
        k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        if isinstance(v, (dict, list))
        else v
        for k, v in c.items()
      }
    )
  reduce_cases(t)
  t["clips"] = clips(t, cases)
  for item in rows(OUT / "pairs.csv"):
    if item["category"] != "C6":
      continue
    k = int(item["source_tick"])
    t["clips"].append(
      dict(
        category="preview",
        selection="response" if item["request_tick"] else "no response",
        id=item["base"],
        contrast=item["variant"],
        focus=k,
        contrast_tick=k,
        hand=item["hand"],
        start=k - 10,
        end=k + 36,
        pair_id=item["pair_id"],
        metric="max_abs_req_diff",
        score=float(item["request_max"]),
        count=int(bool(item["request_tick"])),
        exposed=1,
      )
    )

  def bins():
    for (g, h, k, v), freq in sorted(hist.items()):
      for key, value in sorted(freq.items()):
        yield dict(
          pool=g,
          hand=h,
          layer=k,
          dimension=v,
          **{f"b{i}": u for i, u in enumerate(key)},
          count=value,
        )

  table(OUT / "coverage_bins.csv", bins())
  for (g, h, k, v), freq in sorted(hist.items()):
    t["bin_summary"].append(
      dict(
        pool=g,
        hand=h,
        layer=k,
        dimension=v,
        occupied=len(freq),
        ticks=sum(freq.values()),
      )
    )
  score = {(x["id"], x["hand"]): x for x in t["cases"] if x["domain"] == "eligible"}
  observed = {(x["id"], x["hand"]): x for x in t["cases"] if x["domain"] == "observed"}
  dots = t.pop("dots")
  for item in dots:
    key = item["id"], item["hand"]
    item.update({k: score[key][k] for k in ["M2", "M3"]})
    item.update(sync=observed[key]["sync_p"], observed=observed[key]["M2"])
  compact(
    dashboard / "index.json",
    dict(
      data=dots,
      pairs=rows(OUT / "pairs.csv"),
      clips=t["clips"],
      tau=read(ROOT / "calibrate/calibration/A2.json")["tau_ms"],
    ),
  )
  for name, rs in t.items():
    if not rs:
      continue
    print(name, len(rs), flush=True)
    table(
      OUT
      / (
        name + (".csv.gz" if name in ("local", "intersections", "mpc_axes") else ".csv")
      ),
      rs,
    )


if __name__ == "__main__":
  main()
