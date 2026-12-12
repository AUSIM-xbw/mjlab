"""Offline R2 decisions and raw IK diagnostics using the actual executed history."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import verified_prefix
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
  IKDecision,
)
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.observation import DT, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES

PROFILE = Path(__file__).resolve().parents[1] / "configs/mz2603_no_ik_gate.yaml"
R3 = "R3-NoIKGate"


def history(w):
  """Reconstruct the pre-event state from physical row order, including gaps."""
  accepted = w["ik_admitted"]
  incoming = w["target_available"]
  q = w["predicted_ik"]
  n = len(q)
  reset = w["reseed"].copy()
  reset[0] = True
  row = np.arange(n)
  seed = np.maximum.accumulate(np.where(reset, row, 0))
  last = np.maximum.accumulate(np.r_[-1, np.where(accepted, row, -1)[:-1]])
  init = last < seed
  before = np.where(
    init[:, None], w["body_state"][seed][:, AXES], w["used_ik"][last]
  ).astype(np.float32)
  dt = np.where(
    incoming & ~init, (w["target_stamp_ns"] - w["target_stamp_ns"][last]) * 1e-9, DT
  ).astype(np.float32)
  if "observation_482" in w:
    obs = w["observation_482"]
    np.testing.assert_array_equal(w["history_updated"], incoming)
    np.testing.assert_array_equal(w["used_ik"], np.where(incoming[:, None], q, before))
    np.testing.assert_array_equal(obs[:, S["ik_dt"]][:, 0], dt)
    np.testing.assert_array_equal(
      obs[:, S["ik_dt"]][:, 1], np.where(init, np.float32(DT), dt[last])
    )
    np.testing.assert_array_equal(obs[:, 481].astype(bool), init)
    np.testing.assert_array_equal(obs[:, S["ik_q"]][:, -N:], before)
    np.testing.assert_array_equal(
      obs[~init, S["elbow"]], w["predicted_elbow"][last[~init]]
    )
    v = (q[:, :2] - before[:, :2]) / dt[:, None]
    v[init] = 0
    np.testing.assert_allclose(
      obs[:, S["waist_v"]], np.where(init[:, None], 0, v[last]), atol=1e-6, rtol=0
    )
    valid = obs[:, S["ik_valid"]].astype(bool)
    slots = obs[:, S["ik_q"]].reshape(-1, 7, N)
    live = np.flatnonzero(~reset)
    np.testing.assert_array_equal(valid[live, -1], incoming[live - 1])
    np.testing.assert_array_equal(valid[live, :-1], valid[live - 1, 1:])
    np.testing.assert_array_equal(slots[live, :-1], slots[live - 1, 1:])
    assert not valid[reset].any()
    np.testing.assert_array_equal(
      slots[reset], np.repeat(before[reset, None], 7, axis=1)
    )
    assert not w["nonfinite_output"].any()
    np.testing.assert_array_equal(
      obs[:, S["state_q"]][:, -16:], w["body_state"][:-1, AXES]
    )
    np.testing.assert_array_equal(
      obs[:, S["state_v"]][:, -16:], w["body_state"][:-1, BODY_AXES + AXES]
    )
    np.testing.assert_array_equal(obs[:, 158:160].astype(bool), w["raw_target_valid"])
    np.testing.assert_array_equal(
      obs[:, S["command_q"]],
      np.vstack([before[0], w["body_cmd"][:-1, :, 0]]).astype(np.float32),
    )
    for key, value in (
      ("command_v", w["body_cmd"][:, :, 1]),
      ("previous_a", w["applied_acceleration"]),
    ):
      np.testing.assert_array_equal(
        obs[:, S[key]], np.vstack([np.zeros(N), value[:-1]]).astype(np.float32)
      )
  return before, dt, init


def native_receipts(w):
  n = len(w["decision_ns"])
  np.testing.assert_array_equal(w["decision_ns"], np.arange(n) * TICKS_NS)
  np.testing.assert_array_equal(w["body_state_ns"], np.arange(n + 1) * TICKS_NS)
  np.testing.assert_array_equal(
    w["command_endpoint_ns"],
    np.broadcast_to((w["decision_ns"] + TICKS_NS)[:, None], (n, N)),
  )
  if "execution_sequence" in w:
    np.testing.assert_array_equal(w["execution_sequence"], np.arange(1, n + 1))
  for key in (
    "body_cmd",
    "body_state",
    "applied_acceleration",
    "raw_acceleration",
    "predicted_ik",
    "predicted_elbow",
    "reference_q",
    "reference_v",
    "reference_logits",
  ):
    if not np.isfinite(w[key]).all():
      raise ValueError(f"Nonfinite {key}")
  a = w["applied_acceleration"]
  q, v = w["body_cmd"][:, :, 0], w["body_cmd"][:, :, 1]
  q0 = np.vstack([w["body_state"][0, AXES], q[:-1]])
  v0 = np.vstack([np.zeros(N), v[:-1]])
  np.testing.assert_allclose(q, q0 + DT * v0 + 0.5 * DT**2 * a, atol=1e-10, rtol=0)
  np.testing.assert_allclose(v, v0 + DT * a, atol=1e-10, rtol=0)
  track = w["mode"] == "tracking"
  np.testing.assert_array_equal(
    w["raw_acceleration"][track], w["selected_acceleration"][track]
  )


def compare_teacher(w, teacher, ik):
  """Independent E3 comparison only. Train uses live same-visit labels."""
  n = len(w["decision_ns"])
  idx = w["target_index"]
  event = idx >= 0
  stamps = ik["stamp_ns"]
  assert np.array_equal(ik["event_id"], np.arange(len(stamps)))
  np.testing.assert_array_equal(stamps[idx[event]], w["target_stamp_ns"][event])
  np.testing.assert_array_equal(ik["decision_ns"][idx[event]], w["decision_ns"][event])
  ok = event & ik["admitted"][idx] & np.isin(ik["result"][idx], (1, 2))
  hands = w["raw_target_valid"]
  valid = np.column_stack((event, event, np.repeat(hands, 7, axis=1))) & ok[:, None]
  native = ik["position"][idx]
  angle = ik["elbow_angle"][idx]
  refs = reference_labels(
    w["decision_ns"],
    teacher["reference_ns"][:n],
    teacher["reference_count"][:n],
    teacher["reference_q"][:n],
    teacher["reference_v"][:n],
  )
  return (
    native,
    valid,
    angle,
    hands & ok[:, None],
    refs.position,
    refs.velocity,
    refs.valid,
  )


@torch.no_grad()
def shadow(policy, guard, w, poses, labels):
  native_receipts(w)
  before, dt, init = history(w)
  event = w["target_available"]
  q = w["predicted_ik"]
  elbow = w["predicted_elbow"]
  result = guard.assess(
    torch.from_numpy(q),
    torch.from_numpy(elbow),
    torch.from_numpy(before),
    policy.q_min,
    policy.q_max,
    policy.v_max,
    torch.from_numpy(dt),
    initializing=torch.from_numpy(init),
    incoming=torch.from_numpy(event),
  )
  decision = result.reason.numpy()
  if "projection_decision" in w:
    np.testing.assert_array_equal(decision, w["projection_decision"])
  lower = np.maximum(policy.q_min.numpy(), guard.lower.numpy())
  upper = np.minimum(policy.q_max.numpy(), guard.upper.numpy())
  over = np.maximum(q - upper, 0) - np.maximum(lower - q, 0)
  jump = np.maximum(
    policy.v_max.numpy() * dt[:, None],
    np.where(init[:, None], np.float32(0.60), np.float32(0.15)),
  )
  pairs = elbow.reshape(-1, 2, 2)
  norms = np.linalg.norm(pairs, axis=-1)
  geometry = guard.geometry
  clearance = np.empty(len(q), np.float32)
  raw_pose = np.empty((len(q), 2, 7))
  for i, values in enumerate(q):
    clearance[i] = geometry.clearance(values)
    raw_pose[i, :, :3] = geometry.data.xpos[geometry.hands]
    raw_pose[i, :, 3:] = geometry.data.xquat[geometry.hands][:, [1, 2, 3, 0]]
  target = poses[w["target_index"], :2]
  valid = w["raw_target_valid"]
  pos = np.linalg.norm(raw_pose[..., :3] - target[..., :3], axis=-1) * 1000
  rot = np.full(valid.shape, np.nan)
  rot[valid] = np.rad2deg(
    (
      Rotation.from_quat(raw_pose[valid, 3:]).inv()
      * Rotation.from_quat(target[valid, 3:])
    ).magnitude()
  )
  native, ok, angle, valid_angles, rq, rv, refmask = labels
  diff = np.arctan2(pairs[..., 0], pairs[..., 1]) - angle
  diff = np.abs(np.rad2deg(np.arctan2(np.sin(diff), np.cos(diff))))
  dq = np.where(ok, q - native, np.nan)
  ref_n = refmask.sum((1, 2))

  def mae(pred, label):
    error = np.where(refmask, abs(pred - label), 0).sum((1, 2))
    return np.where(ref_n > 0, error / np.maximum(ref_n, 1), np.nan).astype(np.float32)

  return {
    "decision_ns": w["decision_ns"],
    "event": event,
    "shadow_r2_reason": decision,
    "signed_overrun_rad": over,
    "jump_axes": abs(q - before) > jump,
    "elbow_norm": norms,
    "elbow_norm_bad": (norms < guard.config.min_elbow_norm)
    | (norms > guard.config.max_elbow_norm),
    "elbow_angle_error_deg": np.where(valid_angles, diff, np.nan).astype(np.float32),
    "raw_clearance_m": clearance,
    "raw_collision": clearance < 0,
    "raw_fk_mm": np.where(valid, pos, np.nan).astype(np.float32),
    "raw_fk_deg": rot.astype(np.float32),
    "teacher_ik_delta_rad": dq.astype(np.float32),
    "reference_q_mae_rad": mae(w["reference_q"], rq),
    "reference_v_mae_rad_s": mae(w["reference_v"], rv),
    "reference_axes": ref_n.astype(np.int16),
  }


def write_shadow(path, values, original):
  with path.open("xb") as handle:
    np.savez_compressed(handle, **values)
  reason = values["shadow_r2_reason"]
  return {
    "raw_sha256": digest(original),
    "shadow_sha256": digest(path),
    "ticks": len(reason),
    "r2": dict(Counter(IKDecision(int(k)).name for k in reason)),
    "position_events": int(
      (values["event"] & (values["signed_overrun_rad"] != 0).any(1)).sum()
    ),
  }


def evaluate(root, teacher, out, policy, guard, lookup, ids):
  report = read(root / "metrics.json")
  if digest(Path(report["checkpoint"])) != report["checkpoint_sha256"]:
    raise ValueError("Unverified rollout weights")
  rows = {}
  for entry in report["episodes"]:
    ident = int(entry["input"].split("_")[0])
    if ids and ident not in ids:
      continue
    row = lookup[ident]
    path = Path(row["input"])
    assert digest(path) == entry["input_sha256"] == row["sha256"]
    src = root / path.stem / "waveform.npz"
    with (
      np.load(src) as actor,
      np.load(teacher / path.stem / "waveform.npz") as ref,
      np.load(teacher / path.stem / "ik.npz") as ik,
    ):
      w = dict(actor)
      poses = read_episode(path)
      events = w["target_available"]
      np.testing.assert_array_equal(
        poses.stamp_ns[w["target_index"][events]], w["target_stamp_ns"][events]
      )
      values = shadow(policy, guard, w, poses.poses, compare_teacher(w, ref, dict(ik)))
      rows[str(ident)] = write_shadow(out / f"{ident}.npz", values, src)
  return rows


def capture(root, out, policy, guard):
  data = read(root / "manifest.json")
  rows = {}
  for entry in data["recordings"]:
    if not entry["verified_prefix_ticks"]:
      continue
    source = verified_prefix(root, entry)
    w, t = source["student"], source["teacher"]
    verify_trajectory_clocks(w, t)
    angle = t["teacher_ik_elbow"].reshape(-1, 2, 2)
    labels = (
      t["teacher_ik_q"],
      t["teacher_ik_mask"],
      np.arctan2(angle[:, :, 0], angle[:, :, 1]),
      t["teacher_elbow_mask"][:, ::2],
      t["teacher_reference_q"],
      t["teacher_reference_v"],
      t["teacher_reference_mask"],
    )
    values = shadow(policy, guard, w, w["received_targets"], labels)
    ident = str(entry["source"]["id"])
    rows[ident] = write_shadow(
      out / f"{ident}.npz", values, root / entry["files"]["student"]["path"]
    )
  return rows


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", type=Path, required=True)
  p.add_argument("--name", required=True)
  p.add_argument("--root", type=Path, required=True)
  p.add_argument("--teacher", type=Path)
  p.add_argument("--ids", type=int, nargs="+")
  args = p.parse_args()
  torch.set_num_threads(1)
  frozen = read(args.study / "FROZEN_STUDY.json")
  policy = load_policy(Path(frozen["parent"]["path"]), test_only=False)
  guard = ExecutionMechanism.load(PROFILE, "R2-0.5mrad").event_rule(
    DetachmentRule.from_config()
  )
  out = args.study / "shadow" / args.name
  out.mkdir(parents=True, exist_ok=False)
  if args.teacher:
    lookup = {
      row["id"]: row for row in frozen["fixed_validation"] + frozen["new_validation"]
    }
    rows = evaluate(args.root, args.teacher, out, policy, guard, lookup, args.ids)
  else:
    rows = capture(args.root, out, policy, guard)
  write_json(
    out / "index.json",
    {
      "source": str(args.root),
      "teacher_comparison": str(args.teacher or "same_visit"),
      "rows": rows,
    },
  )
  print(args.name, len(rows), sum(r["ticks"] for r in rows.values()), flush=True)


if __name__ == "__main__":
  main()
