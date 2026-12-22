"""Portable strata, coordinate conventions, deduplicated target counts and representative windows."""

import csv
import gzip
import sys
from collections import Counter, defaultdict

import numpy as np
from benchmark_v1.common import read, rows, table

from .base import AX, BATCHES, LIBRARY, OUT, ROOT, N, cases_of, stage, target, xyzcode
from .coverage import STAT, combine, indexed, summary
from .forks import extract
from .records import branch, load, read_wave
from .review import groups
from .rollup import average, scalar


def portable_cells(keys, out):
  candidate = load(LIBRARY / "cells.npz.zst")
  previous = load(LIBRARY / "P01.npz.zst")
  rows_by = []
  holes = []
  for key in keys:
    cells = load(stage(key) / "cumulative.npz.zst")
    for hand in (0, 1):
      for suffix in ("100", "rot"):
        k = f"h{hand}_{suffix}"
        # Independent counts and missing cells remain visible in a compact table.
        store = {}

        def entry(i, store=store, key=key, hand=hand, suffix=suffix):
          i = int(i)
          if i not in store:
            coord = (
              dict(
                x_mm=(i // 512**2 - 256 + 0.5) * 100,
                y_mm=((i // 512) % 512 - 256 + 0.5) * 100,
                z_mm=(i % 512 - 256 + 0.5) * 100,
              )
              if suffix == "100"
              else dict(direction=i // 12, twist=i % 12)
            )
            store[i] = dict(batch=key, hand=hand, grid=suffix, key=i, **coord)
          return store[i]

        for i, count in zip(candidate[k], candidate[k + "_n"], strict=True):
          entry(i)["candidate"] = count
        for layer in ("target", "accepted", "FK", "supervised"):
          name = layer + "_" + k
          for r in cells[name]:
            row = entry(r[0])
            for col, val in zip(STAT, r[1:], strict=True):
              row[layer + "_" + col] = (
                int(val) if not col.startswith("sum") else round(val, 5)
              )
          for r in previous[name]:
            entry(r[0])["P01_" + layer] = int(r[1])
        for row in store.values():
          if row.get("target_ticks") and not row.get("supervised_ticks"):
            holes.append(
              {
                k: row.get(k)
                for k in (
                  "batch",
                  "hand",
                  "grid",
                  "key",
                  "x_mm",
                  "y_mm",
                  "z_mm",
                  "direction",
                  "twist",
                  "candidate",
                  "target_ticks",
                  "target_families",
                  "accepted_ticks",
                )
              }
            )
          rows_by.append(row)
  table(out / "coverage/marginal_cells.csv.gz", rows_by)
  table(out / "coverage/holes.csv.gz", holes)


def motion_table(keys, out):
  growth = []
  for h in (0, 1):
    previous = {}
    for key in keys:
      cases = cases_of(key)
      families, q = indexed(cases)
      batches = defaultdict(list)
      for d in groups(stage(key), "native"):
        x = load(d / "cells.npz.zst", keys=["pts"])["pts"]
        z = x[(x["fk"] == 0) & (x["h"] == h) & (x["linear"] >= 0) & (x["spin"] >= 0)]
        for layer, pts in (("target", z), ("supervised", z[z["valid"]])):
          codes = np.ravel_multi_index(
            tuple(pts[k] for k in ("pitch", "arm", "axis", "linear", "spin")),
            (3, 13, 48, 8, 7),
          )
          batches[layer].append((codes, pts))
      rows_by = {}
      for layer, slices in batches.items():
        codes = np.concatenate([item[0] for item in slices])
        pts = np.concatenate([item[1] for item in slices])
        current = summary(codes, families[pts["id"]], q[pts["id"]], pts, True)
        before = previous.get(layer, current[:0])
        all_rows = combine([before, current])
        earlier = set(before[:, 0].astype(int))
        previous[layer] = all_rows
        growth.append(
          dict(
            batch=key,
            hand=h,
            layer=layer,
            cells=len(all_rows),
            new=len(all_rows) - len(before),
            independent3=(all_rows[:, 1] >= 3).sum(),
            ticks=all_rows[:, 3].sum(),
          )
        )
        for entry in all_rows:
          code = int(entry[0])
          pitch, arm, axis, linear, spin = np.unravel_index(code, (3, 13, 48, 8, 7))
          r = rows_by.setdefault(
            code, dict(pitch=pitch, arm=arm, direction=axis, linear=linear, spin=spin)
          )
          r[layer + "_new"] = int(code not in earlier)
          for col, v in zip(STAT[:6], entry[1:7], strict=True):
            r[layer + "_" + col] = int(v)
      table(out / f"coverage/{key}-motion-h{h}.csv.gz", list(rows_by.values()))
      print("MOTION", key, h, len(rows_by))
      del batches, pts, slices, codes
  table(out / "coverage/combinations.csv", growth)


def distinct_targets(key, out):
  root = stage(key)
  cases = cases_of(key)
  unique = set()
  keep = []
  for c in cases:
    x = c["target_digest"]
    if x in unique:
      assert c["pair"] == "C3"
    keep.append(x not in unique)
    unique.add(x)
  keep = np.array(keep, dtype=bool)
  support = defaultdict(Counter)
  for d in groups(root, "native"):
    z = load(d / "cells.npz.zst", keys=["pts"])["pts"]
    for h in (0, 1):
      x = z[(z["h"] == h) & (z["fk"] == 0) & keep[z["id"]]]
      for step in [1, 2, 4]:
        a = xyzcode(x["xyz"], step)
        grid, inv = np.unique(a, return_inverse=True)
        for name, values in [
          ("ticks", x["ticks"]),
          ("motion", x["ticks"] * ((x["linear"] > 0) | (x["spin"] > 0))),
          ("events", x["event"]),
        ]:
          totals = np.bincount(inv, weights=values)
          support[h, step, name].update(
            {int(i): int(n) for i, n in zip(grid, totals, strict=True)}
          )
  items = []
  for hand in (0, 1):
    for step in [1, 2, 4]:
      ticks = support[hand, step, "ticks"]
      assert sum(ticks.values()) == len(unique) * N
      for cell, count in ticks.items():
        items.append(
          dict(
            hand=hand,
            mm=25 * step,
            cell=cell,
            ticks=count,
            motion=support[hand, step, "motion"][cell],
            events=support[hand, step, "events"][cell],
          )
        )
  table(out / f"coverage/{key}-unique_targets.csv.gz", items)
  return dict(
    batch=key,
    cases=len(cases),
    unique=len(unique),
    shared=len(cases) - len(unique),
    families=len({c["family_id"] for c in cases}),
    distinct_q0=len({c["q0_digest"] for c in cases}),
  )


def inspect_clip(c, a, chosen):
  k = 0 if a is None else a["k"]
  p = target(c).poses[:, :2]
  if a is not None:
    w = load(branch(a))
    seq = [(sign, extract(w, sign)) for sign in ("zero", "plus", "minus")]
  else:
    seq = [("native", read_wave(c))]
  out = []
  for sign, record in seq:
    if not record:
      continue
    state = record["body_state"]
    for local in range(int(chosen["start"]), min(int(chosen["end"]), len(state))):
      i = local + k
      if i >= len(p):
        continue
      r = dict(
        id=chosen["id"],
        sign=sign,
        tick=i,
        relative_tick=local,
        time_ms=i * 5,
        pulse=bool(a and local < a["length"]),
      )
      for h in (0, 1):
        for j, name in enumerate(("x", "y", "z", "qx", "qy", "qz", "qw")):
          r[f"fk{h}_{name}"] = state[local, 38 + h * 7 + j]
          r[f"target{h}_{name}"] = p[i, h, j]
      if local < len(record["raw"]):
        r.update(
          accepted=record["admitted"][local],
          ik=record["ik_result"][local],
          bypass=record["bypass"][local],
          axis="".join("1" if z else "0" for z in record["axis"][local]),
        )
        for name, x in [
          ("q", state[local, AX]),
          ("raw", record["raw"][local]),
          ("drive", record.get("drive", record["raw"])[local]),
          ("adopted", record["receipt"][local, 3]),
        ]:
          for j, v in enumerate(x):
            r[f"{name}{j}"] = round(float(v), 8)
      out.append(r)
  return out


def short_tables(keys, out):
  ls = rows(out / "clips/selection.csv")
  by_batch = {k: {x["id"]: x for x in cases_of(k)} for k in keys}
  by_anchor = {
    k: {a["id"]: a for a in read(stage(k) / "anchors.json")["anchors"]} for k in keys
  }
  windows = defaultdict(list)
  seen = set()
  for entry in ls:
    uid = entry.get("id")
    if not uid:
      continue
    key = uid.split("-")[0]
    a = by_anchor[key].get(uid)
    c = by_batch[key][a["parent"] if a else uid]
    group = [c]
    if a is None and c["group"] != "G1":
      group = [q for q in by_batch[key].values() if q["family_id"] == c["family_id"]]
    for member in group:
      clip_id = uid if a else member["id"]
      query = (clip_id, entry["start"], entry["end"])
      if query not in seen:
        windows[clip_id].extend(inspect_clip(member, a, entry))
        seen.add(query)
  for uid, data in windows.items():
    unique = {(r["sign"], r["tick"]): r for r in data}
    table(out / f"clips/windows/{uid}.csv.gz", [unique[x] for x in sorted(unique)])
  print("WINDOWS", len(windows))


def contrasts(out):
  summary = []
  for name in ("matched", "C6"):
    group = defaultdict(list)
    for r in rows(out / f"pairs/{name}.csv.gz"):
      if name == "matched":
        group[r["pair"], r["window"], r["hand"]].append(r)
      else:
        group["C6-order", r["kind"], "both"].append(r)
    for (pair, window, hand), members in group.items():

      def defined(k, members=members):
        return [float(x[k]) for x in members if x.get(k) not in ("", "nan", None)]

      fields = (
        [
          "raw_rms",
          "adopted_rms",
          "M2_difference",
          "M3_difference",
          "position_contrast",
          "orientation_contrast",
          "position_shape_residual",
        ]
        if name == "matched"
        else ["preview", "reference", "request", "executed", "feedback", "history"]
      )
      row = dict(pair=pair, window=window, hand=hand, count=len(members))
      for k in fields:
        values = defined(k)
        row.update(
          {
            k + "_n": len(values),
            k + "_mean": average(values),
            k + "_median": np.median(values) if values else None,
          }
        )
      for k in (
        ["n_a", "n_b", "n", "axes"]
        if name == "matched"
        else ["pure_n", "pure_visible", "pure_response"]
      ):
        row[k] = sum(defined(k))
      if name == "matched":
        row.update(
          valid_pairs=sum(float(x["n"]) > 0 for x in members),
          distinct_source=sum(x["prefix"] != str(N) for x in members),
        )
      else:
        row.update(
          pure_pairs=sum(int(x["pure_n"]) > 0 for x in members),
          history_first=sum(x["history_first"] == "True" for x in members),
        )
      summary.append(row)
  table(out / "pairs/summary.csv", summary)
  events = defaultdict(Counter)
  for root in [out / "recovery/phases.csv.gz"]:
    with gzip.open(root, "rt", encoding="utf8") as f:
      for r in csv.DictReader(f):
        event = events[r["stage"]]
        for k in (
          "ticks",
          "valid",
          "axes",
          "state_changed",
          "action_changed",
          "both_changed",
          "matched_axes",
        ):
          event[k] += int(r[k])
        for k, cnt in [("request_rms", "matched_axes"), ("copy_rms", "axes")]:
          x = scalar(r[k])
          if x is not None:
            event[k] += x * x * int(r[cnt])
  phases = []
  for k, r in events.items():
    for name, n in [("request_rms", "matched_axes"), ("copy_rms", "axes")]:
      r[name] = np.sqrt(r[name] / r[n]) if r[n] else None
    phases.append(dict(stage=k, **r))
  table(out / "recovery/phase_summary.csv", phases)


def main(keys):
  out = ROOT / "dev/dashboard/review" if keys == ["DEV"] else OUT
  portable_cells(keys, out)
  motion_table(keys, out)
  table(out / "coverage/distinct.csv", [distinct_targets(key, out) for key in keys])
  contrasts(out)
  short_tables(keys, out)
  print("EVIDENCE PASS")


if __name__ == "__main__":
  main(["DEV"] if "DEV" in sys.argv else BATCHES)
