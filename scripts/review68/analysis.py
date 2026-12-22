"""Offline reduction only. Each process owns whole synchronized recordings."""

import csv
import gzip
import io
import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_teleop import b0

from . import behaviors, events, scoring, targets
from .shared import (
  HERE,
  METRICS,
  PAIRS,
  ROLES,
  ROOT,
  SIDES,
  check,
  identity,
  input_data,
  load,
  names,
  read,
  save,
  seal,
  sealed,
  sha,
  table,
  verify_record,
  wave_path,
)


def packed(path, rows):
  keys = list(dict.fromkeys(k for r in rows for k in r))
  with (
    path.open("wb") as raw,
    gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=5) as stream,
    io.TextIOWrapper(stream, encoding="utf8", newline="") as f,
  ):
    w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


@lru_cache(maxsize=1)
def parameters():
  return DetachmentRule.from_config(), ConstrainedStep()


def single(task):
  run, cache, row, m, c = task
  roles = names(m)
  poses = input_data(row)["poses"].astype(float)
  hands = targets.label(poses, c)
  records = []
  partial = defaultdict(list)
  arrays: dict[str, Any] = {}
  for role in ROLES:
    if m.get("source_roles"):
      from a2.historical import record

      info, w, args = record(m, role, row)
    else:
      info = verify_record(run / "waves", m, role, row)
      w = load(wave_path(run / "waves", role, row))
      args = parameters()
    records.append(scoring.lane(w, info, row, poses, c, *args))
  raw, common, trusted = scoring.common_masks(records, len(poses))
  arrays.update(common=common, safe=raw, trusted=trusted)
  for h, hand in enumerate(hands):
    arrays[f"labels{h}"] = np.stack(list(hand["labels"].values()), axis=1)
  for role, rec in zip(ROLES, records, strict=True):
    info, w = rec["meta"], rec["w"]
    n = min(len(poses) - 1, rec["last"])
    tau = w["waist_effort_nm"][:n, :2].astype(float)
    good = trusted[:n]
    health = dict(
      info,
      regular_ticks=n,
      **rec["health"],
      trusted_n=int(good.sum()),
      common_n=int(raw[1:].sum()),
      yaw_rms=scoring.rms(tau[good, 0]),
      pitch_rms=scoring.rms(tau[good, 1]),
      wave=info.get("path", str(wave_path(run / "waves", role, row).relative_to(run))),
    )
    partial["matrix"].append(health)
    partial["tracks"].extend(scoring.tracks(row, rec, common))
    partial["joints"].extend(
      scoring.joint_scores(row, rec, m["contract"]["axes"], c["worst_ms"] // 5)
    )
    arrays[role + "_err"] = rec["error"]
    arrays[role + "_valid"] = rec["valid"]
    if rec["score"] is not None:
      score = rec["score"]
      arrays[role + "_weighted"] = np.column_stack(
        [score["total"], score["common"], *(score["weighted"][k] for k in b0.ACTIVE)]
      )[:n]
      arrays[role + "_mask"] = np.column_stack([score["masks"][k] for k in b0.ACTIVE])[
        :n
      ]
      arrays[role + "_flags"] = np.stack(
        [rec["flags"][k] for k in scoring.FLAGS], axis=1
      )
    for h, hand in enumerate(hands):
      values = behaviors.analyze_hand(row, poses, h, hand, rec, common, c)
      for key, items in zip(
        ("groups", "episodes", "stalls", "local_delay"), values, strict=True
      ):
        partial[key].extend(items)
  partial["events"] = events.trace_events(
    row, hands, records, common, partial["episodes"], partial["stalls"], c
  )
  arrays["label_names"] = np.asarray(list(hands[0]["labels"]))
  arrays["terms"] = np.asarray(["total", "common8", *b0.ACTIVE])
  path = cache / f"{row['id']}.npz"
  np.savez(path, **arrays)
  partial["derived"].append(
    dict(identity(row), sha256=sha(path), models=" ".join(roles))
  )
  return dict(partial)


def totals(rows, tracks, mat, models, cache):
  grouped = defaultdict(list)
  for row in rows:
    data = load(cache / f"{row['id']}.npz")
    for role in ROLES:
      x = data[role + "_err"][::4]
      for scope in ("official", "common"):
        for side, idx in (("both", [0, 1]), ("left", [0]), ("right", [1])):
          ok = np.isfinite(x[:, idx]).all(2)
          if scope == "common":
            ok &= data["common"][::4, idx]
          grouped[role, scope, side].append(x[:, idx][ok])
  for (role, scope, side), arr in grouped.items():
    name = models[ROLES.index(role)]
    items = [
      d
      for d in tracks
      if (d["controller"], d["scope"], d["hand"]) == (name, scope, side)
    ]
    lags = [d["delay_ms"] for d in items if d["delay_ms"] is not None]
    counts = [d for d in mat if d["controller"] == name]
    dense = sum(d["dense_frames"] for d in items)
    result = dict(
      controller=name,
      scope=scope,
      hand=side,
      complete=sum(d["complete"] for d in items),
      failed=sum(not d["complete"] for d in items),
      early=sum(d["ticks"] < r["ticks"] for r, d in zip(rows, counts, strict=True)),
      delay_ms=np.mean(lags) if lags else None,
      **scoring.describe(np.concatenate(arr)),
      dense_frames=dense,
    )
    result["coverage"] = result["frames"] / (
      sum(r["knots"] for r in rows) * (2 if side == "both" else 1)
    )
    for k in ("dense_mm", "dense_deg"):
      result[k] = (
        sum((d[k] or 0) * d["dense_frames"] for d in items) / dense if dense else None
      )
    for key in (
      "regular_ticks",
      "packets",
      "accepted",
      "rejected",
      "trusted_n",
      "common_n",
      "exact",
      "approximate",
      "no_solution",
      "braking",
      "constraints",
      *(k + "_ticks" for k in scoring.FLAGS),
    ):
      vals = [d[key] for d in counts if key in d]
      result[key] = (
        sum(vals)
        if vals and not (key == "ik_failure_ticks" and role != "teacher")
        else None
      )
    for key in ("yaw_rms", "pitch_rms", "correction_rms"):
      weight = "regular_ticks" if key == "correction_rms" else "trusted_n"
      items = [d for d in counts if d.get(key) is not None]
      result[key] = (
        np.sqrt(
          np.average([d[key] ** 2 for d in items], weights=[d[weight] for d in items])
        )
        if items
        else None
      )
    yield result


def comparisons(rows, models, c):
  for a, b in PAIRS:
    for scope in ("official", "common"):
      pool = [
        d
        for d in rows
        if d["first"] == models[a] and d["second"] == models[b] and d["scope"] == scope
      ]
      for k in METRICS:
        tol = c["tolerance"][k]
        for side in (*SIDES, "both"):
          subset = [r for r in pool if r["hand"] == side]
          valid = [r for r in subset if not r["failed"] and r[k] is not None]
          values = np.array([d[k] for d in valid])
          signs = {
            s: {
              r["id"]: r[k]
              for r in pool
              if r["hand"] == s and not r["failed"] and r[k] is not None
            }
            for s in SIDES
          }
          pairs = [
            (v, signs["right"][i])
            for i, v in signs["left"].items()
            if i in signs["right"]
          ]
          result = dict(
            first=models[a],
            second=models[b],
            scope=scope,
            metric=k,
            hand=side,
            failed=sum(x["failed"] for x in subset),
            missing=sum(x[k] is None and not x["failed"] for x in subset),
            tolerance=tol,
            strict_better=(values < 0).sum(),
            strict_equal=(values == 0).sum(),
            strict_worse=(values > 0).sum(),
            better=(values < -tol).sum(),
            equal=(abs(values) <= tol).sum(),
            worse=(values > tol).sum(),
            left_bad_right_good=sum(other > 0 > r for other, r in pairs),
            left_good_right_bad=sum(other < 0 < r for other, r in pairs),
            mixed_tolerance=sum(
              (other > tol and r < -tol) or (r > tol and other < -tol)
              for other, r in pairs
            ),
          )
          if valid:
            result.update(
              min_id=valid[values.argmin(axis=0)]["id"],
              min_delta=values.min(),
              max_id=valid[values.argmax(axis=0)]["id"],
              max_delta=values.max(),
              track_mean=values.mean(),
            )
          yield result


def reward_rows(rows, cache, models, clips):
  for row in rows:
    d = load(cache / f"{row['id']}.npz")
    selected = {x["event_id"]: x for x in clips if x["id"] == row["id"]}
    selected["track"] = dict(start_ms=0, end_ms=(row["samples"] - 1) * 5)
    for key, x in selected.items():
      a, b = x["start_ms"] // 5, x["end_ms"] // 5
      for j, term in enumerate(d["terms"]):
        means: list[Any] = []
        entries = []
        for role, name in zip(ROLES, models, strict=True):
          values = d.get(role + "_weighted")
          y = values[a:b, j] if values is not None else np.array([])
          applicable = (
            d[role + "_mask"][a:b, j - 2]
            if j >= 2 and len(y)
            else np.ones(len(y), bool)
          )
          means.append(y.mean() if len(y) == b - a and len(y) else None)
          entries.append(
            dict(
              id=row["id"],
              session=row["session"],
              event_id=key,
              start_ms=a * 5,
              end_ms=b * 5,
              controller=name,
              term=str(term),
              frames=len(y),
              valid=int(applicable.sum()),
              mean=means[-1],
              valid_mean=y[applicable].mean() if applicable.any() else None,
            )
          )
        for item in entries:
          for i, other in PAIRS:
            item[f"{ROLES[i]}_minus_{ROLES[other]}"] = (
              float(means[i]) - float(means[other])
              if means[i] is not None and means[other] is not None
              else None
            )
          yield item


def analyze(run, out, only=None):
  m = sealed(run / "manifest.json")
  physical = sealed(run / "physical.json")
  check(run / "manifest.json", physical["manifest"])
  rows = [x for x in m["rows"] if only is None or x["id"] == only]
  if not rows:
    raise ValueError("Unknown Validation68 id")
  c = read(out / "thresholds.json")
  if c["dt_ms"] != 5:
    raise ValueError("The physical clock is immutable")
  models = names(m)
  cache = out / "derived"
  cache.mkdir()
  save(out / "b0_recipe.json", b0.recipe())
  save(out / "manifest.json", m)
  coverage, percentiles = targets.coverage(rows, c)
  table(out / "coverage.csv", coverage)
  save(
    out / "calibration.json",
    dict(
      percentiles=percentiles,
      p=[1, 5, 25, 50, 75, 95, 99],
      config=sha(out / "thresholds.json"),
      implementation=sha(HERE / "targets.py"),
      coverage=sha(out / "coverage.csv"),
    ),
  )
  data = defaultdict(list)
  jobs = [(run, cache, row, m, c) for row in rows]
  with ProcessPoolExecutor(
    max_workers=min(len(rows), int(os.getenv("REVIEW68_WORKERS", "6"))),
    mp_context=multiprocessing.get_context("fork"),
  ) as pool:
    for row, part in zip(rows, pool.map(single, jobs), strict=True):
      for k, items in part.items():
        data[k].extend(items)
      print(row["id"], "windows and events", len(part["events"]), flush=True)
  for key in ("tracks", "matrix", "joints", "stalls", "local_delay", "derived"):
    table(out / (key + ".csv"), data[key])
  for key in ("groups", "episodes", "events"):
    packed(out / (key + ".csv.gz"), data[key])
  summary = list(totals(rows, data["tracks"], data["matrix"], models, cache))
  table(out / "summary.csv", summary)
  paired = list(
    scoring.pair_rows(
      data["tracks"],
      ["session", "id", "input_sha256", "hand", "scope"],
      METRICS,
      models,
    )
  )
  table(out / "paired.csv", paired)
  directions = list(comparisons(paired, models, c))
  table(out / "directions.csv", directions)
  behavior = list(
    behaviors.aggregate(
      coverage,
      models,
      data["groups"],
      data["episodes"],
      data["stalls"],
      sum(x["samples"] - 1 for x in rows),
      c,
    )
  )
  table(out / "behavior_metrics.csv", behavior)
  metrics = [
    *behaviors.WEIGHTED,
    *behaviors.DETAIL_METRICS,
    "absolute_per_min",
    "relative_per_min",
  ]
  table(
    out / "behavior_pairs.csv",
    list(scoring.pair_rows(behavior, ["hand", "group", "scope"], metrics, models)),
  )
  clips = events.select(data["events"], c)
  duration = {r["id"]: (r["samples"] - 1) * 5 for r in rows}
  for x in clips:
    x["context_end_ms"] = min(x["context_end_ms"], duration[x["id"]])
  previews = events.examples(clips)
  preview_ids = {x["event_id"] for x in previews}
  for x in clips:
    x["preview"] = x["event_id"] in preview_ids
  table(out / "clips.csv", clips)
  table(
    out / "events.csv",
    [
      x
      for x in data["events"]
      if x["kind"] in ("behavior", "stall") or x["event_id"] in preview_ids
    ],
  )
  table(out / "reward_terms.csv", list(reward_rows(rows, cache, models, clips)))
  save(
    out / "review.json",
    dict(
      models=models,
      summary=summary,
      tracks=data["tracks"],
      behavior=behavior,
      coverage=coverage,
      clips=clips,
      directions=directions,
      thresholds=c,
      flags=scoring.FLAGS,
      axes=m["contract"]["axes"],
      matrix=data["matrix"],
      event_count=len(data["events"]),
      terms=["total", "common8", *b0.ACTIVE],
      preview=[x["event_id"] for x in previews],
    ),
  )
  save(
    out / "products.json",
    dict(
      files={x.name: sha(x) for x in sorted(out.iterdir()) if x.is_file()},
      code={
        str(p.relative_to(ROOT)): sha(p)
        for p in [
          *sorted(HERE.glob("*.py")),
          ROOT / "scripts/mz2603_rl_validation_score.py",
          ROOT / "scripts/mz2603_rl_smooth.py",
          ROOT / "src/mjlab/tasks/mz2603_teleop/standard_motion/scoring.py",
        ]
      },
    ),
  )
  seal(out / "products.json")
  print(
    "Analysis",
    len(rows),
    "tracks,",
    len(data["events"]),
    "events,",
    len(previews),
    "previews",
  )
