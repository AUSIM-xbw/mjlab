"""Independent source-time scoring of autonomous physical states and receipts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from mz2603_evaluate_unified import score
from mz2603_r3_compare import compare, health_ok
from mz2603_r3_score import HANDS, endpoint_errors, health, summary
from mz2603_teacher_acceptance import CONFIG, MAX_LAG_MS, ROLL, pose_valid
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def verify(w, entry):
  n = entry["ticks"]
  t = np.arange(n + 1) * TICKS_NS
  np.testing.assert_array_equal(w["body_state_ns"], t)
  np.testing.assert_array_equal(w["decision_ns"], t[:-1])
  np.testing.assert_array_equal(w["sequence"], np.arange(1, n + 1))
  assert np.all(w["command_endpoint_ns"] == t[1:, None])
  assert all(np.isfinite(a).all() for a in w.values() if a.dtype.kind == "f")
  state = w["body_state"]
  with np.load(entry["A0"]["path"]) as raw:
    np.testing.assert_allclose(state[0], raw["body_state"][0], atol=1e-5, rtol=0)
  q = w["body_cmd"][:, :, 0]
  v = w["body_cmd"][:, :, 1]
  a = w["applied_acceleration"]
  q0 = np.vstack((state[0, AXES], q[:-1]))
  v0 = np.vstack((np.zeros(16), v[:-1]))
  a0 = np.vstack((np.zeros(16), a[:-1]))
  obs = w["observation"]
  np.testing.assert_array_equal(
    obs[:, 306:354], np.column_stack((q0, v0, a0)).astype(np.float32)
  )
  np.testing.assert_array_equal(obs[:, 208:224], state[:-1, AXES])
  np.testing.assert_array_equal(obs[:, 272:288], state[:-1, BODY_AXES + AXES])
  carry = ~w["ik_reseed"][1:]
  np.testing.assert_array_equal(obs[1:, 450:466][carry], w["ik_q"][:-1][carry])
  np.testing.assert_array_equal(obs[1:, 472][carry], w["ik_admitted"][:-1][carry])
  assert not np.any(w["target_arrival_ns"] > t[:-1])
  np.testing.assert_array_equal(
    w["selected_acceleration"][w["tracking"]], w["raw_acceleration"][w["tracking"]]
  )
  dq = np.max(np.abs(q - q0 - 0.0025 * (v0 + v)))
  dv = np.max(np.abs(v - v0 - 0.005 * a))
  if max(dq, dv) > 1.0e-8:
    raise ValueError("Integration discrepancy")
  return dict(dq=float(dq), dv=float(dv), roll=float(abs(state[:, ROLL]).max()))


def one(folder, entry, bounds, caps):
  done = read(folder / "done.json")
  wave = folder / "waveform.npz"
  if done["failure"] or done["ticks"] != entry["ticks"] or sha(wave) != done["sha256"]:
    raise ValueError(f"Incomplete replay {done}")
  assert done["input_sha256"] == entry["sha256"] == sha(entry["input"])
  with np.load(wave) as data:
    w = dict(data)
  if any(k.startswith("teacher") for k in w):
    raise ValueError("Unexpected Teacher input in autonomous waveforms")
  audit = verify(w, entry)
  with np.load(entry["input"]) as f:
    origin = f["target_available_ns"][0]
    stamps = f["original_target_stamp_ns"] - origin
    target = f["original_poses"]
    index = w["target_index"]
    event = index >= 0
    np.testing.assert_array_equal(
      w["target_stamp_ns"][event], f["target_stamp_ns"][index[event]] - origin
    )
    np.testing.assert_array_equal(
      w["target_arrival_ns"][event], f["target_available_ns"][index[event]] - origin
    )
  clock = w["body_state_ns"]
  state = w["body_state"]
  metrics = score(stamps, target, clock, state)
  ref = dict(original_target_stamp_ns=stamps, original_target=target)
  hands = endpoint_errors(ref, w, metrics, {})
  counts, moments = health(w, bounds, caps, teacher=True)
  counts.update(
    corrected_ticks=int((w["constraint_flags"] != 0).any(1).sum()),
    tracking_ticks=int(w["tracking"].all(1).sum()),
  )
  segments = np.diff(np.r_[0, w["penetration_mm"] > 1, 0].astype(int))
  widths = np.where(segments < 0)[0] - np.where(segments > 0)[0]
  counts["long_contacts"] = int((widths >= 10).sum())
  values = {}
  actual = state[:, 2 * BODY_AXES :].reshape(-1, 3, 7)
  for j, h in enumerate(HANDS):
    keep = (
      pose_valid(target[:, j])
      & (stamps >= 0)
      & (stamps + MAX_LAG_MS * 1000000 <= clock[-1])
    )
    t = stamps[keep]
    xyz = np.column_stack([np.interp(t, clock, col) for col in actual[:, j, :3].T])
    orient = Slerp(clock / 1e9, Rotation.from_quat(actual[:, j, 3:]))(t / 1e9)
    dr = np.rad2deg(
      (Rotation.from_quat(target[keep, j, 3:]).inv() * orient).magnitude()
    )
    dp = np.linalg.norm(xyz - target[keep, j, :3], axis=1) * 1000
    assert abs(dp.mean() - hands[h]["source_clock"]["position_mm"]["mean"]) < 1.0e-7
    assert abs(dr.mean() - hands[h]["source_clock"]["orientation_deg"]["mean"]) < 1.0e-7
    values[h] = np.column_stack((t, dp, dr))
  return dict(
    id=entry["id"],
    input_sha256=entry["sha256"],
    hands=hands,
    counts=counts,
    moments=moments,
    completed=True,
    audit=audit,
    sha256=done["sha256"],
    longest_contact_ms=int(widths.max(initial=0) * 5),
  ), values


def analyze(study, run, cohort, tag):
  root = study / "rollouts" / run / cohort / tag
  protocol = read(root / "protocol.json")
  assert not protocol["teacher_queries"] and not protocol["limit"]
  assert sha(protocol["checkpoint"]) == protocol["sha256"]
  dest = study / "scores" / run / cohort / tag
  dest.mkdir(parents=True, exist_ok=True)
  bounds = DetachmentRule.from_config()
  caps = DifferentiableExecutor(CONFIG / "controller.yaml")
  phase = Path(read(study / "protocol.json")["phase0"])
  baseline = phase / "scored" / cohort
  rows = []
  points = []
  for entry in protocol["inputs"]:
    num = str(entry["id"])
    detail, values = one(root / num, entry, bounds, caps)
    rows.append(detail)
    for h in HANDS:
      with np.load(baseline / "A0" / (num + ".npz")) as data:
        np.testing.assert_array_equal(values[h][:, 0], data[h][:, 0])
    points.append(values)
    np.savez(dest / (num + ".npz"), **values)
    dump(dest / (num + ".json"), detail)
  report = summary(rows)
  info = read(phase / "inputs.json")
  report["full_cohort"] = report["ids"] == [a["id"] for a in info["cohorts"][cohort]]
  report["passed_physical"] = bool(health_ok(report))
  base = {}
  for g in ("A0", "A1", "D"):
    previous = [read(baseline / g / (str(r["id"]) + ".json")) for r in rows]
    base[g] = dict(
      delta=compare(rows, previous), endpoint=summary(previous)["endpoint"]
    )
  report["versus"] = base
  report["hash"] = protocol["sha256"]
  report["audit_max"] = {k: max(r["audit"][k] for r in rows) for k in rows[0]["audit"]}
  report["longest_contact_ms"] = max(r["longest_contact_ms"] for r in rows)

  def quantile(pts):
    return np.percentile(pts, [50, 95, 99], axis=0).T.tolist()

  report["p50_95_99_mm_deg"] = {
    h: quantile(np.concatenate([p[h][:, 1:] for p in points])) for h in HANDS
  }
  report["pooled_p50_95_99_mm_deg"] = quantile(
    np.concatenate([p[h][:, 1:] for p in points for h in HANDS])
  )
  dump(dest / "report.json", report)
  with (dest / "recordings.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
      [
        "recording",
        "left_mm",
        "right_mm",
        "left_deg",
        "right_deg",
        "vs_teacher_mm",
        "vs_D6_mm",
        "contact_ticks",
        "sha256",
      ]
    )
    for row in rows:
      writer.writerow(
        [
          row["id"],
          *(
            row["hands"][h]["source_clock"][metric]["mean"]
            for metric in ("position_mm", "orientation_deg")
            for h in HANDS
          ),
          *(
            base[g]["delta"]["position_mm"]["deltas_by_id"][str(row["id"])]
            for g in ("A0", "D")
          ),
          row["counts"]["self_contact_gt1mm_ticks"],
          row["sha256"],
        ]
      )
  s = report["endpoint"]["source_clock"]
  print(
    run,
    cohort,
    tag,
    len(rows),
    s["position_mm"],
    s["orientation_deg"],
    "vs teacher",
    base["A0"]["delta"]["position_mm"]["delta"],
    "healthy",
    health_ok(report),
    "contacts",
    report["counts"]["self_contact_gt1mm_ticks"],
    flush=True,
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("cohort", choices=("fixed", "new"))
  parser.add_argument("run")
  parser.add_argument("models", nargs="+")
  args = parser.parse_args()
  for name in args.models:
    analyze(args.study, args.run, args.cohort, name)
