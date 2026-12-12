"""Independent source-clock scores, physical checks and raw prediction statistics."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG, MAX_LAG_MS, pose_valid
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES, GAP_NS

HANDS = ("left", "right")


def stats(a):
  a = np.asarray(a, dtype=np.float64)
  v = a[np.isfinite(a)]
  return {
    "n": len(v),
    "sum": float(v.sum()),
    "mean": float(v.mean()) if v.size else None,
    "max": float(v.max()) if v.size else None,
  }


def combine(rows):
  n = sum(x["n"] for x in rows)
  total = sum(x["sum"] for x in rows)
  return {
    "n": n,
    "mean": total / n if n else None,
    "max": max((x["max"] for x in rows if x["n"]), default=None),
  }


def endpoint_errors(w, predicted, metrics, conditions):
  """Re-score the original targets, including braking, over the common lag window."""
  ns = w["original_target_stamp_ns"]
  clock = predicted["body_state_ns"]
  fk = predicted["body_state"][:, 2 * BODY_AXES :].reshape(-1, 3, 7)
  outcome = {}
  for j, hand in enumerate(HANDS):
    target = w["original_target"][:, j]
    use = (
      pose_valid(target) & (ns >= clock[0]) & (ns + MAX_LAG_MS * 1000000 <= clock[-1])
    )
    idx = (ns[use] // TICKS_NS).astype(int)
    values = metrics[hand]
    assert values["samples"] == len(idx)
    desired = Rotation.from_quat(target[use, 3:])
    observed = Slerp(clock / 1e9, Rotation.from_quat(fk[:, j, 3:]))
    fields = {}
    for label in ("source_clock", "fitted"):
      if label not in values:
        continue
      ms = values[label]["delay_ms"]
      stamps = ns[use] + int(ms * 1000000)
      xyz = np.column_stack([np.interp(stamps, clock, v) for v in fk[:, j, :3].T])
      dp = 1000 * np.linalg.norm(xyz - target[use, :3], axis=-1)
      dr = np.rad2deg((desired.inv() * observed(stamps / 1e9)).magnitude())
      np.testing.assert_allclose(
        [dp.mean(), dr.mean()],
        [
          values[label]["position_mm"]["mean"],
          values[label]["orientation_deg"]["mean"],
        ],
        rtol=0,
        atol=1e-7,
      )
      fields[label] = {
        "position_mm": stats(dp),
        "orientation_deg": stats(dr),
        "delay_ms": ms,
      }
      if label == "source_clock":
        assert ms == 0
        for name, condition in conditions.items():
          fields[name] = {
            "position_mm": stats(dp[condition[idx]]),
            "orientation_deg": stats(dr[condition[idx]]),
          }
    outcome[hand] = fields
  return outcome


def intervals(event, invalid, reseed):
  """Consecutive event runs. A new seed or target interruption censors a run."""
  at = np.flatnonzero(event)
  if not len(at):
    return []
  bad = invalid[at]
  boundary = (np.diff(at) * TICKS_NS > GAP_NS) | (np.diff(np.cumsum(reseed)[at]) > 0)
  begin = np.flatnonzero(bad & np.r_[True, ~bad[:-1] | boundary])
  end = np.flatnonzero(bad & np.r_[~bad[1:] | boundary, True])
  runs = []
  for a, b in zip(begin, end, strict=True):
    recovered = b + 1 < len(at) and not boundary[b] and not bad[b + 1]
    runs.append(
      {
        "start_tick": int(at[a]),
        "last_tick": int(at[b]),
        "events": int(b - a + 1),
        "span_ms": int(at[b] - at[a] + 1) * 5,
        "return_tick": int(at[b + 1]) if recovered else None,
      }
    )
  return runs


def run_stats(runs):
  returns = [
    (r["return_tick"] - r["start_tick"]) * 5
    for r in runs
    if r["return_tick"] is not None
  ]
  return {
    "runs": len(runs),
    "returned": len(returns),
    "censored": len(runs) - len(returns),
    "median_return_ms": float(np.median(returns)) if returns else None,
    "p95_return_ms": float(np.quantile(returns, 0.95)) if returns else None,
    "longest": max(runs, key=lambda r: r["span_ms"], default=None),
  }


def health(w, limits, caps, *, teacher=False):
  qv = w["body_cmd"]
  cmd = qv[:, :, 0]
  v = qv[:, :, 1]
  measured = w["body_state"][1:, AXES]
  actual = w["applied_acceleration"]
  delta = abs(actual - w["raw_acceleration" if teacher else "selected_acceleration"])
  count = {
    "ticks": len(cmd),
    "self_contact_ticks": int((w["penetration_mm"] > 0).sum()),
    "self_contact_gt1mm_ticks": int((w["penetration_mm"] > 1).sum()),
    "detached_axis_ticks": int(
      limits.sustained(limits.axis_mask(cmd, v, measured)).sum()
    ),
    "accel_saturation_ticks": int(
      (abs(actual) >= 0.999 * caps.a_max.numpy()).any(1).sum()
    ),
    "speed_saturation_ticks": int((abs(v) >= 0.999 * caps.v_max.numpy()).any(1).sum()),
    "a_limit_exceeded_ticks": int(
      (abs(actual) > caps.a_max.numpy() + 1e-7).any(1).sum()
    ),
    "v_limit_exceeded_ticks": int((abs(v) > caps.v_max.numpy() + 1e-7).any(1).sum()),
  }
  moments = {
    "contact_mm": stats(w["penetration_mm"]),
    "applied_abs_a": stats(abs(actual)),
    "abs_cmd_state_gap_rad": stats(abs(cmd - measured)),
  }
  if not teacher:
    changed = delta > 1e-8
    count.update(
      {
        "corrected_ticks": int(changed.any(1).sum()),
        "corrected_axes": int(changed.sum()),
        "nominal_recovery_ticks": int(
          (w["nominal_constraint_flags"] == 2).any(1).sum()
        ),
        "tracking_ticks": int((w["mode"] == "tracking").sum()),
        "hold_ticks": int((w["mode"] == "hold").sum()),
        "braking_ticks": int((w["mode"] == "braking").sum()),
        "reseeds": int(w["reseed"].sum()),
      }
    )
    moments.update(
      {
        "selected_to_applied_abs_a": stats(delta),
        "correction_abs_a_when_changed": stats(delta[changed]),
        "raw_abs_a": stats(abs(w["raw_acceleration"])),
      }
    )
  for key, q in (("physical", measured), ("nominal", cmd)):
    over = np.maximum(np.maximum(limits.lower - q, q - limits.upper), 0)
    moments[key + "_overrun_rad"] = stats(over.max(1))
    count[key + "_gt1mrad_ticks"] = int((over.max(1) > 0.001).sum())
    count[key + "_gt1urad_ticks"] = int((over.max(1) > 1e-6).sum())
  return count, moments


def score_episode(w, s, ref, entry, limits, caps):
  target = s["event"]
  over = abs(s["signed_overrun_rad"]) * 1000
  issue = target & (over > 0).any(1)
  rejected = target & (s["shadow_r2_reason"] > 2)
  anomaly = target & (
    issue | s["jump_axes"].any(1) | s["elbow_norm_bad"].any(1) | s["raw_collision"]
  )
  tracking = w["mode"] == "tracking"
  count, moments = health(w, limits, caps)
  count.update(
    {
      "events": int(target.sum()),
      "position_illegal": int(issue.sum()),
      "raw_anomaly": int(anomaly.sum()),
      "shadow_reject": int(rejected.sum()),
      "shadow_project": int((s["shadow_r2_reason"] == 2).sum()),
      "shadow_pass": int((s["shadow_r2_reason"] == 1).sum()),
      "raw_discontinuous": int((s["jump_axes"].any(1) & target).sum()),
      "elbow_norm_bad": int((s["elbow_norm_bad"].any(1) & target).sum()),
      "elbow_error_gt60deg": int(
        ((s["elbow_angle_error_deg"] > 60).any(1) & target).sum()
      ),
      "raw_collision": int((s["raw_collision"] & target).sum()),
      "position_illegal_tracking": int((issue & tracking).sum()),
      "shadow_reject_tracking": int((rejected & tracking).sum()),
    }
  )
  assert (
    count["shadow_reject"] + count["shadow_pass"] + count["shadow_project"]
    == count["events"]
  )
  for group, idx in (
    ("all", target),
    ("illegal", issue),
    ("legal", target & ~issue),
    ("shadow_reject", rejected),
  ):
    for key, a in {
      "raw_ik_mae_mrad": abs(s["teacher_ik_delta_rad"]) * 1000,
      "raw_fk_mm": s["raw_fk_mm"],
      "raw_fk_deg": s["raw_fk_deg"],
      "elbow_error_deg": s["elbow_angle_error_deg"],
      "reference_q_mae_mrad": s["reference_q_mae_rad"] * 1000,
      "reference_v_mae_rad_s": s["reference_v_mae_rad_s"],
      "raw_abs_a": abs(w["raw_acceleration"]),
      "applied_abs_a": abs(w["applied_acceleration"]),
      "applied_to_teacher_abs_a": abs(
        w["applied_acceleration"] - ref["applied_acceleration"]
      ),
    }.items():
      moments[f"{group}_{key}"] = stats(a[idx])
  moments["peak_axis_overrun_when_illegal_mrad"] = stats(over[issue].max(1))
  runs = {}
  for name, flag in (
    ("illegal", issue),
    ("shadow_reject", rejected),
    ("any_anomaly", anomaly),
  ):
    runs[name] = intervals(target, flag, w["reseed"])
  for j, axis in enumerate(JOINT_NAMES):
    idx = target & (over[:, j] > 0)
    moments[axis] = stats(over[idx, j])
    runs[axis] = intervals(target, idx, w["reseed"])
    count[axis + "_lower"] = int(((s["signed_overrun_rad"][:, j] < 0) & target).sum())
  per_hand = endpoint_errors(
    w,
    w,
    entry["endpoint"]["student"],
    {
      "illegal": issue,
      "shadow_reject": rejected,
      "any_anomaly": anomaly,
      "normal": target & ~anomaly,
      "not_tracking": ~tracking,
    },
  )
  return {
    "counts": count,
    "moments": moments,
    "intervals": runs,
    "hands": per_hand,
    "completed": entry["completed"],
  }


def summary(rows):
  counts = Counter()
  for row in rows:
    counts.update(row["counts"])
  moments = {
    k: combine([row["moments"][k] for row in rows]) for k in rows[0]["moments"]
  }
  runs = {
    k: run_stats([r | {"id": row["id"]} for row in rows for r in row["intervals"][k]])
    for k in rows[0].get("intervals", {})
  }
  hands = {}
  for key in rows[0]["hands"]["left"]:
    data: dict = {}
    for hand in HANDS:
      entries = [row["hands"][hand][key] for row in rows if key in row["hands"][hand]]
      data[hand] = {
        k: combine([e[k] for e in entries]) for k in ("position_mm", "orientation_deg")
      }
      if entries and "delay_ms" in entries[0]:
        data[hand]["delay_ms_median"] = float(
          np.median([e["delay_ms"] for e in entries])
        )
    for k in ("position_mm", "orientation_deg"):
      values = [data[side][k]["mean"] for side in HANDS]
      data[k] = float(np.mean(values)) if None not in values else None
    hands[key] = data
  rates = {}
  for key, value in counts.items():
    if key.endswith("_ticks") and not key.endswith("axis_ticks"):
      rates[key[:-6]] = value / counts["ticks"]
    elif key in (
      "position_illegal",
      "shadow_reject",
      "shadow_project",
      "raw_collision",
      "raw_discontinuous",
      "elbow_norm_bad",
      "raw_anomaly",
    ):
      rates[key] = value / counts["events"]
  for key in ("position_illegal", "shadow_reject"):
    if counts[key]:
      rates[key + "_tracking"] = counts[key + "_tracking"] / counts[key]
  return {
    "ids": [x["id"] for x in rows],
    "completed": sum(x["completed"] for x in rows),
    "counts": dict(counts),
    "rates": rates,
    "moments": moments,
    "runs": runs,
    "endpoint": hands,
  }


def analyze(study, name, report_teacher=False):
  root = study / "shadow" / name
  index = read(root / "index.json")
  source = Path(index["source"])
  native = Path(index["teacher_comparison"])
  metrics = read(source / "metrics.json")
  frozen = read(study / "FROZEN_STUDY.json")
  assert {Path(k).name: v for k, v in metrics["asset_sha256"].items()} == {
    Path(k).name: v for k, v in frozen["physics_assets"].items()
  }
  limits = DetachmentRule.from_config()
  caps = DifferentiableExecutor(CONFIG / "controller.yaml")
  keys = {int(k) for k in index["rows"]}
  rows = []
  for entry in metrics["episodes"]:
    ident = int(entry["input"].split("_")[0])
    if ident not in keys:
      continue
    path = Path(entry["input"]).stem
    raw = source / path / "waveform.npz"
    extra = root / f"{ident}.npz"
    link = index["rows"][str(ident)]
    assert digest(raw) == link["raw_sha256"] and digest(extra) == link["shadow_sha256"]
    with (
      np.load(raw) as wave,
      np.load(extra) as auxiliary,
      np.load(native / path / "waveform.npz") as teacher,
    ):
      w = dict(wave)
      ref = {
        k: teacher[k]
        for k in (
          "body_state",
          "body_state_ns",
          "body_cmd",
          "penetration_mm",
          "raw_acceleration",
          "applied_acceleration",
        )
      }
      np.testing.assert_array_equal(ref["body_state_ns"], w["body_state_ns"])
      if report_teacher:
        count, moments = health(ref, limits, caps, teacher=True)
        fields = {
          "counts": count,
          "moments": moments,
          "hands": endpoint_errors(w, ref, entry["endpoint"]["teacher"], {}),
          "completed": entry["endpoint"]["teacher_completion"],
        }
      else:
        fields = score_episode(w, dict(auxiliary), ref, entry, limits, caps)
      rows.append({"id": ident, "input_sha256": entry["input_sha256"], **fields})
  if len(rows) != len(keys):
    raise ValueError("Missing E3 episode")
  out = study / "scored"
  out.mkdir(exist_ok=True)
  label = ("teacher-" + name) if report_teacher else name
  report = summary(rows)
  write_json(
    out / (label + ".json"),
    {
      "name": label,
      "checkpoint_sha256": None if report_teacher else metrics["checkpoint_sha256"],
      "mode": "Teacher" if report_teacher else metrics["execution_mechanism"],
      "records": rows,
      "summary": report,
    },
  )
  print(
    label,
    len(rows),
    report["endpoint"]["source_clock"]["position_mm"],
    report["rates"].get("position_illegal"),
    flush=True,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", type=Path, required=True)
  p.add_argument("--names", nargs="+", required=True)
  p.add_argument("--teacher", action="store_true")
  args = p.parse_args()
  for name in args.names:
    analyze(args.study, name, args.teacher)


if __name__ == "__main__":
  main()
