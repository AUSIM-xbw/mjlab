"""Engineering signals from complete feedback histories, with common support per pair."""

import sys
from pathlib import Path

import numpy as np
from review68.shared import (
  check,
  load,
  read,
  read_table,
  save,
  seal,
  sealed,
  sha,
  table,
)

from mjlab.tasks.mz2603_teleop.standard_motion.benchmark import windows

from .layout import DONOR, SUITES, location
from .pairs import SIDES, all_models, contrasts, label, series, sub, value

BEHAVIORS = (
  "linear_still",
  "linear_slow",
  "linear_medium",
  "linear_fast",
  "held_hand",
  "moving_hand",
  "hold",
  "slow_steady",
  "after_stop",
  "turn",
  "start",
  "deceleration",
)
RATES = (
  "corrected",
  "contact",
  "low_pitch",
  "pitch_negative",
  "yaw_outside_old",
  "yaw_near_P1",
  "across_midline",
  "elbow_over420",
  "either_elbow_over420",
  "guard",
  "failed",
  "arm_angle_trigger",
  "elbow_trigger",
  "yaw_trigger",
)
RMS = (
  "J5",
  "B30",
  "J5_side",
  "B30_side",
  "correction_rms",
  "yaw_effort_rms_Nm",
  "pitch_effort_rms_Nm",
  "lateral_rms_mm_s",
  "along_error_rms_mm_s",
)
BANDS = ("all", "psi_le_0.5", "psi_gt_0.5")


def index(run, keys):
  traces = {}
  for key in keys:
    root = run / "measurements" / key[0] / key[1]
    meta = sealed(root / "verified.json")
    entries = read_table(check(root / "index.csv", meta["index"]))
    for row in entries:
      if row["model"] != label(key) or (
        row.get("file") and row["sha256"] != meta["frames"][row["file"]]
      ):
        raise ValueError(row)
      traces[key, row["suite"], row["id"]] = row
  if len(traces) != len(keys) * 93:
    raise ValueError("Missing frame index")
  return traces


def sets(run):
  for suite in SUITES:
    m = sealed(DONOR / suite / "manifest.json")
    for row in m["rows" if suite == "validation68" else "cases"]:
      yield suite, row


def stats(d, h):
  """Column-wise sums permit different validity clocks, e.g. history and torque."""
  n = len(d["valid_pair"])
  t = np.arange(n)
  active = d["psi_enabled"][:n]
  yaw = d["yaw"][:n]
  pitch = d["pitch"][:n]
  phi = d["phi"][:n, h]
  width = d["elbow"][:n, h]
  max_width = d["elbow"][:n].max(1)
  psi = abs(d["psi"][:n])
  tgt = d["target_speed"][:n, h]
  moving = tgt > 1e-8
  trusted = d["trusted"][:n]
  bias = d["bias"][:n, h]
  valid = d["valid"][:n, h]

  def mask(ok, x):
    return np.where(ok, x, np.nan)

  a = dict(
    sync_mm=mask(valid, d["sync_mm"][:n, h]),
    sync_deg=mask(valid, d["sync_deg"][:n, h]),
    bias_x_mm=mask(valid, bias[:, 0]),
    bias_y_mm=mask(valid, bias[:, 1]),
    bias_z_mm=mask(valid, bias[:, 2]),
    speed_mm_s=d["speed"][:n, h],
    target_speed_mm_s=tgt,
    along_mm_s=mask(moving, d["along"][:n, h]),
    along_bias_mm_s=mask(moving, d["along"][:n, h] - tgt),
    along_error_rms_mm_s=mask(moving, (d["along"][:n, h] - tgt) ** 2),
    lateral_rms_mm_s=mask(moving, d["lateral"][:n, h] ** 2),
    J5=mask(t >= 1, d["jerk2"][:n]),
    B30=mask(t >= 11, d["bend2"][:n]),
    J5_side=mask(t >= 1, d["jerk_side2"][:n, h]),
    B30_side=mask(t >= 11, d["bend_side2"][:n, h]),
    correction_rms=d["correction_rms"][:n] ** 2,
    corrected=d["corrected"][:n],
    guard=d["guard"][:n],
    contact=d["contact"][:n] > 0,
    failed=d["failed"][:n],
    low_pitch=(pitch >= 0) & (pitch < 0.025),
    pitch_negative=pitch < 0,
    yaw_effort_rms_Nm=mask(trusted, d["tau"][:n, 0] ** 2),
    pitch_effort_rms_Nm=mask(trusted, d["tau"][:n, 1] ** 2),
    yaw_rad=yaw,
    abs_yaw_rad=abs(yaw),
    pitch_rad=pitch,
    yaw_rate_rad_s=d["yaw_rate"][:n],
    abs_yaw_rate_rad_s=abs(d["yaw_rate"][:n]),
    yaw_outside_old=abs(yaw) > 0.5,
    yaw_near_P1=abs(abs(yaw) - 1.047) <= 0.01,
    psi_disabled_missing=~d["psi_both"][:n],
    psi_disabled_radius=(~active) & d["psi_both"][:n],
    psi_outside_old=mask(active, psi > 0.5),
    psi_outside_P1=mask(active, psi > 1.047),
    psi_outside_clip=mask(active, psi > 0.997),
    yaw_err_raw_rad=mask(active, d["err_raw"][:n]),
    yaw_err_clipped_rad=mask(active, d["err_clip"][:n]),
    abs_yaw_err_raw_rad=mask(active, abs(d["err_raw"][:n])),
    abs_yaw_err_clipped_rad=mask(active, abs(d["err_clip"][:n])),
    phi_rad=phi,
    abs_phi_rad=abs(phi),
    confidence=d["confidence"][:n, h],
    phi_rate_rad_s=d["phi_rate"][:n, h],
    abs_phi_rate_rad_s=abs(d["phi_rate"][:n, h]),
    elbow_mm=1000 * width,
    max_elbow_mm=1000 * max_width,
    elbow_over420=width > 0.42,
    either_elbow_over420=max_width > 0.42,
    across_midline=width < 0,
    shoulder_target_wrist_mm=mask(valid, 1000 * d["radial"][:n, h]),
    shoulder_measured_wrist_mm=1000 * d["measured_radial"][:n, h],
    radial_margin_mm=mask(valid, 1000 * d["radial_gap"][:n, h]),
    normalized_arm_margin=d["normalized_gap"][:n, h],
    arm_margin_rad=d["arm_gap"][:n, h],
    wrist_margin_rad=d["wrist_gap"][:n, h],
    joint_margin_rad=d["joint_gap"][:n],
    arm_angle_trigger=d["features"][:n, 0] > 0,
    elbow_trigger=d["features"][:n, 1] > 0,
    yaw_trigger=d["features"][:n, 2] > 0,
  )
  masks = dict(
    all=np.ones(n, bool),
    **{"psi_le_0.5": active & (psi <= 0.5), "psi_gt_0.5": active & (psi > 0.5)},
  )
  if "labels" in d:
    masks.update(
      {
        k: d["labels"][:n, h, i]
        for i, k in enumerate(d["label_names"])
        if k in BEHAVIORS
      }
    )
  x = np.stack(list(a.values()))
  ok = np.isfinite(x)
  return list(a), np.where(ok, x, 0.0), ok, masks, d["valid_pair"][:, h]


def moments(x, valid, groups):
  m = groups.astype(float)
  return np.stack((x @ m.T, valid.astype(float) @ m.T), axis=-1).transpose(1, 0, 2)


def flatten(names, state):
  result = {}
  for k, (total, count) in zip(names, state, strict=True):
    y = total / count if count else None
    if k in RMS and count:
      y = float(np.sqrt(y))
    result[k] = y
    if k in RATES:
      result[k + "_ticks"] = int(round(total))
      result[k + "_s"] = total * 0.005
  for field, k in (
    ("frames", "yaw_rad"),
    ("trusted", "pitch_effort_rms_Nm"),
    ("psi_enabled", "psi_outside_clip"),
    ("moving", "along_mm_s"),
    ("valid_targets", "sync_mm"),
    ("J5_n", "J5"),
    ("B30_n", "B30"),
  ):
    result[field] = int(state[names.index(k), 1])
  return result


def extremes(d, a, b, h):
  if a >= b:
    return {}
  s = slice(a, b)
  return dict(
    yaw_span_rad=np.ptp(d["yaw"][s]),
    pitch_span_rad=np.ptp(d["pitch"][s]),
    penetration_peak_mm=d["contact"][s].max(),
    correction_peak=d["correction_peak"][s].max(),
    min_wrist_gap_rad=d["wrist_gap"][s, h].min(),
    min_arm_gap_rad=d["arm_gap"][s, h].min(),
    peak_elbow_mm=d["elbow"][s, h].max() * 1000.0,
  )


def measure(run, keys, traces, out):
  raw = []
  stand = []
  paired_std = []
  pools = {}
  diffs = {}
  comparisons = contrasts(keys)
  cfg = read(DONOR / "standard/thresholds.json")
  for suite, row in sets(run):
    val = suite == "validation68"
    idx = row["id"]
    main = "track" if val else cfg["primary_window"][row["scenario"]]
    ranges = {"track": (0, int(row["samples"]) - 1)} if val else windows(row, cfg)
    a, b = ranges[main]
    if not val:
      ranges["last500"] = (max(0, row["samples"] - 101), row["samples"] - 1)
    prepared = {}
    for key in keys:
      r = traces[key, suite, str(idx)]
      if not r.get("file"):
        continue
      d = load(check(run / r["file"], r["sha256"]))
      n = min(int(r["regular"]), int(r["ticks"]))
      for h, hand in enumerate(SIDES[:2]):
        names, x, ok, groups, safe = stats(d, h)
        base = dict(
          model=label(key),
          id=idx,
          hand=hand,
          session=row.get("session"),
          input_sha256=r["input_sha256"],
          complete=r["complete"],
        )
        if val:
          rows = moments(
            x[:, :n], ok[:, :n], np.stack([mask[:n] for mask in groups.values()])
          )
          for name, state in zip(groups, rows, strict=True):
            pool = key, hand, name
            pools[pool] = pools.get(pool, 0) + state
            if name == "all":
              raw.append(dict(base, **flatten(names, state), **extremes(d, 0, n, h)))
        else:
          masks = np.stack(
            [(np.arange(n) >= lo) & (np.arange(n) < hi) for lo, hi in ranges.values()]
          )
          for (name, (lo, hi)), state in zip(
            ranges.items(), moments(x[:, :n], ok[:, :n], masks), strict=True
          ):
            stand.append(
              dict(
                base,
                scenario=row["scenario"],
                window=name,
                primary=name == main,
                start_ms=lo * 5,
                end_ms=hi * 5,
                **flatten(names, state),
                **extremes(d, lo, min(n, hi), h),
              )
            )
        prepared[key, h] = (
          x[:, a : min(b, n)],
          ok[:, a : min(b, n)],
          {k: v[a : min(b, n)] for k, v in groups.items()},
          safe[a : min(b, n)],
        )
    for j, k in comparisons:
      for h, hand in enumerate(SIDES[:2]):
        if (j, h) not in prepared or (k, h) not in prepared:
          continue
        x, u, left, s = prepared[j, h]
        y, v, right, q = prepared[k, h]
        n = min(len(q), len(s))
        if not n:
          continue
        common = s[:n] & q[:n]
        joint = u[:, :n] & v[:, :n]
        selection = np.stack([common & left[g][:n] & right[g][:n] for g in left])
        both = np.stack(
          [moments(np.where(joint, z[:, :n], 0.0), joint, selection) for z in (x, y)]
        )
        if val:
          for name, state in zip(left, both.transpose(1, 0, 2, 3), strict=True):
            pair = j, k, hand, name
            diffs[pair] = diffs.get(pair, 0) + state
        else:
          f, g = [flatten(names, z) for z in both[:, 0]]
          paired_std.append(
            dict(
              case=idx,
              scenario=row["scenario"],
              window=main,
              first=label(j),
              second=label(k),
              hand=hand,
              frames=f["frames"],
              trusted=f["trusted"],
              **{"delta_" + k1: sub(f[k1], g[k1]) for k1 in f},
            )
          )
    if (val and row["order"] % 10 == 0) or (not val and idx == "S08_0mm"):
      print("Engineering", suite, idx, flush=True)
  table(out / "validation_signals.csv", raw)
  table(out / "standard_signals.csv", stand)
  table(out / "standard_signal_pairs.csv", paired_std)
  joint_rows = []
  for (j, k, hand, group), states in diffs.items():
    f, g = [flatten(names, z) for z in states]
    joint_rows.append(
      dict(
        first=label(j),
        second=label(k),
        hand=hand,
        group=group,
        frames=f["frames"],
        trusted=f["trusted"],
        psi_enabled=f["psi_enabled"],
        **{"delta_" + k1: sub(f[k1], g[k1]) for k1 in f},
      )
    )
  table(out / "validation_signal_pairs.csv", joint_rows)
  pooled = [
    dict(model=label(k), hand=h, group=g, **flatten(names, z))
    for (k, h, g), z in pools.items()
  ]
  table(out / "validation_strata.csv", pooled)
  e0 = []
  bias = []
  for ex, step, key in series(keys):
    common = dict(experiment=ex, step=step)
    e0.extend(
      dict(common, **r)
      for r in pooled
      if r["model"] == label(key) and r["group"] in BANDS
    )
    bias.extend(
      dict(common, **r)
      for r in stand
      if r["model"] == label(key)
      and r["scenario"] in ("S01", "S04", "S08")
      and (r["primary"] or r["window"] == "last500")
    )
  if e0:
    table(out / "E0_signals.csv", e0)
    table(out / "E0_static.csv", bias)


def behaviors(run, out, keys):
  profiles = {}
  records = []
  for key in keys:
    src = location(run, *key, "validation68") / "report/behavior_metrics.csv"
    p = {}
    for x in read_table(src):
      if x["controller"] != key[1]:
        continue
      records.append(dict(model=label(key), **x))
      if x["scope"] == "raw":
        p[x["hand"], x["group"]] = x
    profiles[key] = p
  table(out / "behavior_metrics.csv", records)
  changes = []
  for j, k in contrasts(keys):
    for (hand, group), a in profiles[j].items():
      b = profiles[k].get((hand, group), {})
      r = dict(
        first=label(j),
        second=label(k),
        hand=hand,
        group=group,
        first_status=a["status"],
        second_status=b.get("status"),
      )
      for col in a:
        if col in ("hand", "group", "controller", "scope", "status"):
          continue
        r["delta_" + col] = sub(value(a[col]), value(b.get(col)))
      changes.append(r)
  table(out / "behavior_deltas_raw.csv", changes)


def main(run):
  out = run / "tables/signals"
  out.mkdir(parents=True, exist_ok=True)
  keys = all_models(run)
  traces = index(run, keys)
  table(out / "tick_index.csv", list(traces.values()))
  measure(run, keys, traces, out)
  behaviors(run, out, keys)
  dest = out / "verified.json"
  save(
    dest,
    dict(
      models=[label(k) for k in keys],
      waves=len(traces),
      files={p.name: sha(p) for p in sorted(out.glob("*.csv"))},
    ),
  )
  seal(dest)


if __name__ == "__main__":
  main(Path(sys.argv[1]))
