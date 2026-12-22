"""Build the compact delivery tables and the local, searchable case index."""

import csv
import gzip
import sys
from collections import Counter, defaultdict

import numpy as np
from benchmark_v1.common import read, rows, save, table

from .base import BATCHES, OUT, ROOT, N, cases_of, runs, stage, target
from .evaluation import dynamics
from .measures import EDGES, Measures
from .records import load, read_wave
from .review import aggregate, groups, records


def join_tables(files, dest):
  names = []
  for f in files:
    with gzip.open(f, "rt", encoding="utf8", newline="") as s:
      names.extend(k for k in next(csv.reader(s)) if k not in names)
  dest.parent.mkdir(parents=True, exist_ok=True)
  with gzip.open(dest, "wt", encoding="utf8", newline="", compresslevel=5) as s:
    writer = csv.DictWriter(s, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    for f in files:
      with gzip.open(f, "rt", encoding="utf8", newline="") as t:
        for row in csv.DictReader(t):
          writer.writerow(row)


def export(batches, out):
  for part, folder in [
    ("native", "teacher"),
    ("pairs", "pairs"),
    ("forks", "recovery"),
  ]:
    files = defaultdict(list)
    for b in batches:
      for g in groups(stage(b), part):
        for f in sorted(g.glob("*.csv.gz")):
          files[f.name].append(f)
    for name, fs in files.items():
      target = folder
      if name in ["base.csv.gz", "anchors.csv.gz"]:
        target = "manifests"
      join_tables(fs, out / target / name)
    if part != "pairs":
      scale = Measures()
      candidate = []
      for b in batches:
        t, stats = aggregate(stage(b), part, scale)
        candidate.append(dict(batch=b, **stats))
        table(out / f"coverage/{part}-{b}-actions.csv.gz", t)
      save(
        out / f"coverage/{part}-scales.json",
        dict(cumulative=candidate, histogram_upper_edges=EDGES),
      )
    print("MERGED", part)
  table(out / "coverage/growth.csv", rows(stage(batches[-1]) / "coverage.csv"))


def scalar(s):
  return float(s) if s not in ("", None, "nan") else None


def average(values):
  a = [x for x in values if x is not None and np.isfinite(x)]
  return float(np.mean(a)) if a else None


def summarize(rows_, fields):
  r: dict = dict(n=len(rows_))
  for name in fields:
    ok = [x[name] for x in rows_ if x.get(name) is not None and np.isfinite(x[name])]
    r[name] = float(np.mean(ok)) if ok else None
    r[name + "_n"] = len(ok)
    r[name + "_median"] = np.median(ok) if ok else None
    r[name + "_p95"] = np.percentile(ok, 95) if ok else None
  return r


def strata(batch, items, axes, fields):
  out = []
  for axis in ["all", *axes]:
    by = defaultdict(list)
    for x in items:
      by[x.get(axis, "all")].append(x)
    for key, ls in sorted(by.items(), key=lambda v: str(v[0])):
      row = dict(batch=batch, group_by=axis, level=key, **summarize(ls, fields))
      for ch in ["M2", "M3"]:
        valid = [
          (x[ch], x["own"]) for x in ls if x.get(ch) is not None and x.get("own")
        ]
        if valid:
          row[ch + "_tick_weighted"] = sum(x * w for x, w in valid) / sum(
            w for _, w in valid
          )
      for name in [
        "ticks",
        "valid",
        "own",
        "command_limit",
        "state_limit",
        "corrected",
        "accepted",
        "deviated_valid",
        "stable_valid",
        "both_changed",
        "q_changed",
      ]:
        if name in ls[0]:
          row["total_" + name] = sum(x[name] for x in ls if x[name] is not None)
      out.append(row)
  return out


def index(root):
  meta = {r["id"]: r for r in records(root, "native", "P0_P1")}
  hands = defaultdict(list)
  hand_stats = []
  dom = defaultdict(list)
  for r in records(root, "native", "hands"):
    if r["domain"] == "own":
      hands[r["id"]].append(r)
    if r["domain"].startswith(
      ("speed", "spin", "pitch", "own_", "rotate_", "translate_")
    ):
      dom[r["domain"]].append(
        dict(
          id=r["id"],
          hand=r["hand"],
          M2=scalar(r["M2"]),
          M3=scalar(r["M3"]),
          own=int(r["ticks"]),
        )
      )
  for domain, items in dom.items():
    by_id = defaultdict(list)
    for value in items:
      by_id[value["id"]].append(value)
    equal = [
      dict(
        M2=average(x["M2"] for x in pair),
        M3=average(x["M3"] for x in pair),
        own=sum(x["own"] for x in pair),
      )
      for pair in by_id.values()
    ]
    for r in strata(root.name, equal, [], ["M2", "M3"]):
      hand_stats.append(dict(r, group_by="motion_or_pitch", level=domain))
  base = []
  movement = {}
  for x in records(root, "native", "dynamics"):
    if x["source"] == "target" and x["channel"] == "mm_s" and int(x["bin"]) in (1, 2):
      movement[x["id"]] = max(movement.get(x["id"], 0), int(x["longest"]))
  limits = defaultdict(list)
  for x in records(root, "native", "limits"):
    limits[x["id"]].append(int(x["start"]))
  q9 = defaultdict(dict)
  for x in records(root, "native", "Q9"):
    if x["group"] == "all":
      q9[x["id"]][x["kind"]] = scalar(x["rms"])
  cells = {}
  for d in groups(root, "native"):
    z = load(d / "cells.npz.zst", keys=["pts"])["pts"]
    x = z[(z["fk"] == 0) & (z["start"] == 0)]
    for r in x:
      cells[int(r["id"]), int(r["h"])] = [int(x) for x in r["xyz"] // 4]
  sides = []
  for r in records(root, "native", "base"):
    key = r["id"]
    h = meta[key]
    t = {
      k: r[k]
      for k in (
        "id",
        "family_id",
        "suite",
        "group",
        "kind",
        "pair",
        "difficulty",
        "relation",
        "reason",
      )
    }
    t.update(
      batch=root.name,
      q0_pitch=float(r["q0_pitch"]),
      q0_yaw=float(r["q0_yaw"]),
      valid=int(r["valid"]),
      target_digest=r["target_digest"],
      q0_digest=r["q0_digest"],
      slow=movement.get(key, 0),
      limit_start=min(limits[key], default=None),
      **q9[key],
    )
    for name in [
      "ticks",
      "own",
      "accepted",
      "initial_reject",
      "longest_rejection",
      "not_received",
      "contact",
      "low_pitch",
      "negative_pitch",
      "command_limit",
      "state_limit",
      "braking",
      "corrected",
      "ik_failed",
      "guard",
      "bypass",
    ]:
      t[name] = int(h[name] == "True") if name == "initial_reject" else int(h[name])
    t["pitch"] = (
      "negative" if t["q0_pitch"] < 0 else "low" if t["q0_pitch"] < 0.025 else "regular"
    )
    t["yaw"] = int(np.floor(t["q0_yaw"] * 6 / np.pi))
    t["workspace"] = "/".join(map(str, cells[int(r["index"]), int(r["hand"])]))
    t["available"] = t["valid"] / N
    for name in ["M2", "M3", "p_sync", "r_sync", "p_ms", "r_ms", "p_M4", "r_M4"]:
      t[name] = average(scalar(x.get(name)) for x in hands[key])
    for j, x in enumerate(hands[key]):
      sides.append(
        dict(
          hand=x["hand"],
          role=x["role"],
          workspace="/".join(map(str, cells[int(r["index"]), j])),
          own=int(x["ticks"]),
          **{k: scalar(x.get(k)) for k in ("M2", "M3", "p_ms", "r_ms")},
        )
      )
    base.append(t)
  hand_stats += strata(
    root.name, sides, ["role", "hand", "workspace"], ["M2", "M3", "p_ms", "r_ms"]
  )
  anchors = []
  for r in records(root, "forks", "branches"):
    t = {
      k: r[k]
      for k in (
        "id",
        "sign",
        "parent",
        "part",
        "grade",
        "position_grade",
        "orientation_grade",
        "kind",
        "suite",
        "group",
        "status",
        "event",
        "prior",
        "reason",
      )
    }
    for k in [
      "stable_ms",
      "confirmed_ms",
      "peak_mm",
      "peak_deg",
      "hold_peak",
      "request_rms",
      "copy_rms",
      "target_mm",
      "target_deg",
      "q_changed",
      "both_changed",
      "modified",
      "peak_applied",
    ]:
      t[k] = scalar(r.get(k))
    for k in [
      "k",
      "length",
      "valid",
      "physical",
      "deviated_valid",
      "stable_valid",
      "escaped_valid",
    ]:
      t[k] = int(r[k]) if r.get(k) else 0
    t.update(
      batch=root.name,
      swallowed=r.get("swallowed") == "True",
      unrecovered=int(t["status"] == "unrecovered"),
      stable=int(t["status"] == "stable"),
      empty=int(t["status"] == "none"),
      correction=t["deviated_valid"] / 200,
      available=t["valid"] / 200,
    )
    anchors.append(t)
  return base, anchors, hand_stats


def clips(base, anchors):
  choices = []
  by_id = {
    c["id"]: c for key in sorted({r["batch"] for r in base}) for c in cases_of(key)
  }

  def locate(t, r):
    c = by_id[r["id"]]
    if t == "limit":
      return r["limit_start"]
    if t == "C6":
      return 529
    if t == "turn" and c["reversals"]:
      return int(c["reversals"][0])
    if t == "failure":
      return max(0, r["ticks"] - 1)
    if t == "slow":
      bins = dynamics(target(c).poses[:, :2])[1]
      lo, hi = max(
        (
          tuple(span)
          for hand in (0, 1)
          for level in [1, 2]
          for span in runs(bins[:, hand, 0] == level)
        ),
        key=lambda x: x[1] - x[0],
      )
      return int((lo + hi) // 2)
    if t in {
      "negative",
      "low",
      "rejected",
      "ik_failed",
      "contact",
      "zero_label",
      "state_limit",
    }:
      w = read_wave(c, ["body_state", "admitted", "ik_admitted", "contact_mm", "axis"])
      pitch = w["body_state"][1 : N + 1, 1]
      cond = {
        "low": (pitch >= 0) & (pitch < 0.025),
        "negative": pitch < 0,
        "rejected": ~w["admitted"][:N],
        "ik_failed": ~w["ik_admitted"][:N],
        "contact": w["contact_mm"][:N] > 0,
        "zero_label": ~w["axis"][:N].any(1),
      }
      if t == "state_limit":
        from p01.base import AX, HI, LO

        q = w["body_state"][1 : N + 1, AX]
        cond[t] = ((q > HI + 1e-6) | (q < LO - 1e-6)).any(1)
      if cond[t].any():
        return int(max(runs(cond[t]), key=lambda x: x[1] - x[0])[0])
    if r["suite"] == "D4":
      return {
        "D4-enter": 200,
        "D4-dwell": 1000,
        "D4-return": 1800,
        "D4-follow": 2600,
      }.get(t, 2300)
    return int(c["windows"].get("cruise", [300])[0])

  def add(t, subset, metric, group, rule="all"):
    valid = [r for r in subset if r.get(metric) is not None]
    valid.sort(key=lambda row: (row[metric], row["id"]))
    if not valid:
      choices.append(dict(pool=group, event=t, count=0))
      return
    for how, i in (
      [("ordinary", len(valid) // 4), ("median", len(valid) // 2), ("worst", -1)]
      if rule == "all"
      else [("event", -1)]
    ):
      r = valid[i]
      tick = int(r["length"]) if group == "fork" else min(locate(t, r), r["ticks"] - 1)
      choices.append(
        dict(
          pool=group,
          event=t,
          count=len(valid),
          selection=how,
          id=r["id"],
          sign=r.get("sign", ""),
          hand="both",
          score=metric,
          value=r[metric],
          start=max(0, tick - 30),
          end=min(
            min(N, r["ticks"] + 1) if group == "native" else r["physical"] + 1,
            tick + 160,
          ),
          tick=tick,
        )
      )

  for k in (
    "D2",
    "D3",
    "D4",
    "G2",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "turn",
    "rotate",
    "linear",
  ):
    add(
      k,
      [r for r in base if k in (r["suite"], r["group"], r["pair"], r["kind"])],
      "M2" if k != "rotate" else "M3",
      "native",
    )
  for stage_name in ("enter", "dwell", "return", "follow"):
    add(
      "D4-" + stage_name,
      [r for r in base if r["suite"] == "D4"],
      "M2",
      "native",
      "event",
    )
  for t, field in [
    ("slow", "slow"),
    ("state_limit", "state_limit"),
    ("contact", "contact"),
    ("ik_failed", "ik_failed"),
    ("limit", "limit_start"),
    ("negative", "negative_pitch"),
    ("low", "low_pitch"),
    ("rejected", "not_received"),
  ]:
    add(
      t,
      [r for r in base if r[field] is not None and (r[field] > 0 or t == "limit")],
      field,
      "native",
      "event",
    )
  add("failure", [r for r in base if r["reason"]], "ticks", "native", "event")
  add(
    "zero_label", [r for r in base if not r["valid"]], "not_received", "native", "event"
  )
  for part in sorted({r["part"] for r in anchors}):
    add(part, [r for r in anchors if r["part"] == part], "peak_mm", "fork")
  for title, flt, metric in [
    ("unrecovered", "unrecovered", "peak_mm"),
    ("no_excitation", "empty", "peak_applied"),
    ("swallowed", "swallowed", "peak_applied"),
    ("held_hand", "hold_peak", "hold_peak"),
  ]:
    add(title, [r for r in anchors if r.get(flt)], metric, "fork", "event")
  return choices


def rollup(batches):
  assets = ROOT / ("dev/dashboard" if batches == ["DEV"] else "dashboard")
  out = assets / "review" if batches == ["DEV"] else OUT
  export(batches, out)
  base = []
  anchors = []
  strata_native = []
  strata_fork = []
  count = []
  hand_rows = []
  for key in batches:
    root = stage(key)
    b, a, h = index(root)
    base.extend(b)
    anchors.extend(a)
    hand_rows.extend(h)
    for ref, ls, who, fields, stats in [
      (
        b,
        base,
        ["suite", "group", "kind", "difficulty", "relation", "pitch", "yaw", "pair"],
        [
          "M2",
          "M3",
          "p_sync",
          "r_sync",
          "p_ms",
          "r_ms",
          "p_M4",
          "r_M4",
          "J5",
          "B30",
          "available",
        ],
        strata_native,
      ),
      (
        a,
        anchors,
        ["suite", "group", "kind", "part", "grade", "sign", "event", "prior"],
        [
          "peak_mm",
          "peak_deg",
          "stable_ms",
          "stable",
          "unrecovered",
          "empty",
          "correction",
          "available",
          "copy_rms",
          "request_rms",
          "target_mm",
          "target_deg",
        ],
        strata_fork,
      ),
    ]:
      stats.extend(strata(key, ref, who, fields))
      stats.extend(strata(key + "+", ls, who, fields))
    for pool, ls in [("native", base), ("forks", anchors)]:
      for attribute in (
        "suite",
        "group",
        "kind",
        "pair" if pool == "native" else "part",
      ):
        for name, n in Counter(r[attribute] for r in ls).items():
          count.append(
            dict(
              cumulative=key,
              pool=pool,
              attribute=attribute,
              name=name,
              records=n,
              ticks=n * (4000 if pool == "native" else 200),
            )
          )
    print("INDEX", key, len(b), len(a))
  picked = clips(base, anchors)
  table(out / "clips/selection.csv", picked)
  table(out / "teacher/cases.csv.gz", base)
  table(out / "teacher/strata.csv.gz", strata_native)
  table(out / "teacher/hand_strata.csv.gz", hand_rows)
  table(out / "recovery/strata.csv.gz", strata_fork)
  table(out / "manifests/cumulative.csv", count)
  for key, entries in [("native", base), ("forks", anchors)]:
    save(assets / (key + ".json"), entries)
  save(
    assets / "summary.json",
    dict(
      batches=batches,
      clips=picked,
      growth=rows(stage(batches[-1]) / "coverage.csv"),
      stats=[read(stage(b) / "reviewed.json") for b in batches],
      severity=read(OUT / "recovery/severity.json"),
      native=[r for r in strata_native if r["group_by"] in ("kind", "all")],
      forks=[r for r in strata_fork if r["group_by"] in ("part", "grade", "all")],
    ),
  )
  print("INDEX READY", assets)


if __name__ == "__main__":
  rollup(["DEV"] if "DEV" in sys.argv else BATCHES)
