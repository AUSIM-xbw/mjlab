"""Kinematic and reference errors in the locked-roll simulation's base_link frame."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.sequence_dataset import (
  TraceEpisode,
  reference_labels,
)
from mjlab.tasks.mz2603_distillation.target_completion import pose_valid


class HandFK:
  def __init__(self):
    self.model = get_spec(hold_roll=True).compile()
    self.data = mujoco.MjData(self.model)
    self.joints = [int(self.model.joint(n).qposadr[0]) for n in JOINT_NAMES]
    self.hands = [self.model.body(n).id for n in ("Larm09_link", "Rarm09_link")]
    base = self.model.body("base_link").id
    mujoco.mj_kinematics(self.model, self.data)
    if not (
      np.allclose(self.data.xpos[base], 0)
      and np.allclose(self.data.xquat[base], [1, 0, 0, 0])
    ):
      raise ValueError("Standalone FK must be expressed in the fixed base_link frame")

  def __call__(self, q):
    x = q.reshape(-1, 16)
    out = np.empty((len(x), 2, 7))
    for i, row in enumerate(x):
      self.data.qpos[self.joints] = row
      mujoco.mj_kinematics(self.model, self.data)
      out[i, :, :3] = self.data.xpos[self.hands]
      out[i, :, 3:] = self.data.xquat[self.hands]
    return out[:, :, [0, 1, 2, 4, 5, 6, 3]].reshape(*q.shape[:-1], 2, 7)


def pose_distance(a, b):
  qa, qb = a[..., 3:], b[..., 3:]
  qa = qa / np.maximum(np.linalg.norm(qa, axis=-1, keepdims=True), 1e-12)
  qb = qb / np.maximum(np.linalg.norm(qb, axis=-1, keepdims=True), 1e-12)
  qa = np.where((qa * qb).sum(axis=-1, keepdims=True) < 0, -qa, qa)
  return np.stack(
    (
      1000 * np.linalg.norm(a[..., :3] - b[..., :3], axis=-1),
      np.rad2deg(
        4
        * np.arctan2(np.linalg.norm(qa - qb, axis=-1), np.linalg.norm(qa + qb, axis=-1))
      ),
    ),
    axis=-1,
  )


def add(stats, key, error, valid):
  e = np.asarray(error, np.float64)
  m = np.broadcast_to(valid, e.shape) & np.isfinite(e)
  x = np.where(m, e, 0)
  value = np.stack((m.sum(0), x.sum(0), (x * x).sum(0)))
  stats[key] = stats.get(key, 0) + value


def serialized(data):
  d = {}
  for key, (n, s, q) in data.items():

    def mean(value, n=n):
      v = np.divide(value, n, out=np.full(np.shape(value), np.nan), where=n > 0)
      return np.where(np.isfinite(v), v, None).tolist()

    dest = d
    for k in key[:-1]:
      dest = dest.setdefault(k, {})
    dest[key[-1]] = {
      "n": n.astype(int).tolist(),
      "mean": mean(s),
      "rmse": np.where(n > 0, np.sqrt(q / np.maximum(n, 1)), None).tolist(),
    }
  return d


def masks(ep, repairs):
  j = ep.event_rows
  admitted = ep.ik["admitted"][j] & np.isin(ep.ik["result"][j], (1, 2))
  covered = admitted[:, None] & repairs["available"][:, None]
  exact = repairs["exact"]
  repaired = repairs["repaired"]
  m = {
    "all": np.broadcast_to(admitted[:, None], (len(j), 2)),
    "exact_unrepaired": covered & exact & ~repaired,
    "approximate_unrepaired": covered & ~exact & ~repaired,
    "collision_repaired": covered & repaired,
  }
  return admitted, m


def event_waveform(ep, root, role, k, fk, pred, repairs):
  admitted, groups = masks(ep, repairs)
  event = ep.event_rows
  teacher_q = ep.ik["position"][event]
  student_fk = fk(pred["ik"])
  teacher_fk = fk(np.nan_to_num(teacher_q))
  corrected = ep.poses[:, :2].copy()
  corrected[..., :3] += repairs["translation_base_m"]
  path = root / "kinematic_events" / role
  path.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    path / f"{k}.npz",
    target_stamp_ns=ep.stamps,
    target_available_ns=ep.arrivals,
    decision_ns=ep.ik["decision_ns"][event],
    accepted=admitted,
    exact=repairs["exact"],
    collision_repaired=repairs["repaired"],
    repair_metadata_available=repairs["available"],
    raw_target=ep.raw_poses[:, :2],
    effective_target=ep.poses[:, :2],
    repair_adjusted_target=corrected,
    repair_translation_base_m=repairs["translation_base_m"],
    student_q=pred["ik"],
    teacher_q=teacher_q,
    teacher_elbow_rad=ep.ik["elbow_angle"][event],
    student_elbow_rad=np.arctan2(pred["elbow"][:, ::2], pred["elbow"][:, 1::2]),
    student_hand_FK_base=student_fk,
    teacher_hand_FK_base=np.where(admitted[:, None, None], teacher_fk, np.nan),
  )
  return admitted, groups, student_fk, teacher_fk, corrected


def layers(ep, root, role, k, fk):
  stats = {}
  with np.load(root / "same_state" / role / "B0" / f"{k}.npz") as file:
    pred = {n: file[n] for n in file.files}
  with np.load(root / "repairs" / role / f"{k}.npz") as file:
    repairs = {n: file[n] for n in file.files}
  if not (
    np.array_equal(ep.stamps, pred["target_stamp_ns"])
    and np.array_equal(ep.stamps, repairs["target_stamp_ns"])
  ):
    raise ValueError(
      "IK trajectories must share source event indices and integer target times"
    )
  admit, groups, pf, tf, corrected = event_waveform(
    ep, root, role, k, fk, pred, repairs
  )
  j = ep.event_rows
  teacher = ep.ik["position"][j]
  add(stats, ("ik", "joint_error_rad"), pred["ik"] - teacher, admit[:, None])
  theta = np.arctan2(pred["elbow"][:, ::2], pred["elbow"][:, 1::2])
  delta = theta - ep.ik["elbow_angle"][j]
  add(
    stats,
    ("ik", "elbow_wrapped_error_deg"),
    np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))),
    admit[:, None],
  )
  effective = ep.poses[:, :2]
  raw = ep.raw_poses[:, :2]
  for name, mask in groups.items():
    for key, a, b, extra in (
      ("student_FK_to_raw", pf, raw, pose_valid(raw)),
      ("teacher_FK_to_raw", tf, raw, pose_valid(raw)),
      ("student_FK_to_effective", pf, effective, pose_valid(effective)),
      ("teacher_FK_to_effective", tf, effective, pose_valid(effective)),
      ("teacher_FK_to_repair_adjusted", tf, corrected, pose_valid(effective)),
      ("student_FK_to_repair_adjusted", pf, corrected, pose_valid(effective)),
      ("student_FK_to_teacher_FK", pf, tf, np.ones_like(mask)),
    ):
      add(
        stats,
        ("ik", "task_space", name, key),
        pose_distance(a, b),
        (mask & extra)[..., None],
      )
  add(
    stats,
    ("ik", "collision_repair_translation_mm"),
    np.linalg.norm(repairs["translation_base_m"], axis=-1) * 1000,
    groups["collision_repaired"],
  )
  qs = slice(0, 2)
  left = slice(2, 9)
  right = slice(9, 16)
  valid_counts = np.zeros((13, 16, 4), np.int64)
  for start in range(0, ep.ticks, 256):
    d = ep.read(
      start,
      start + 256,
      (
        "decision_ns",
        "reference_count",
        "reference_stamp_ns",
        "reference_position",
        "reference_velocity",
        "body_state",
      ),
    )
    tq, tv, keep = reference_labels(d)
    stop = start + len(tq)
    sq, sv, cls = (pred[x][start:stop] for x in ("q_ref", "v_ref", "validity_logits"))
    for key, delta in (("q_error_rad", sq - tq), ("v_error_rad_s", sv - tv)):
      add(stats, ("preview", key), delta, keep)
    hit = cls >= 0
    valid_counts += np.stack(
      [
        (hit & keep).sum(0),
        (hit & ~keep).sum(0),
        (~hit & keep).sum(0),
        (~hit & ~keep).sum(0),
      ],
      -1,
    )
    left_valid = keep[..., qs].all(-1) & keep[..., left].all(-1)
    right_valid = keep[..., qs].all(-1) & keep[..., right].all(-1)
    by_hand = np.stack([left_valid, right_valid], -1)
    reference = fk(tq)
    for key, candidate in (
      ("both", sq),
      ("waist_only", np.concatenate((sq[..., :2], tq[..., 2:]), -1)),
      ("arms_only", np.concatenate((tq[..., :2], sq[..., 2:]), -1)),
    ):
      add(
        stats,
        ("preview", "fk_difference", key),
        pose_distance(fk(candidate), reference),
        by_hand[..., None],
      )
    if start == 0:
      # Physically locked roll is projected to zero for all reference FKs.
      # The real constraint has finite compliance; this is an independent check.
      check = d["body_state"][::31]
      diff = pose_distance(fk(check[:, AXES]), check[:, 38:52].reshape(-1, 2, 7))
      add(
        stats,
        ("fk_vs_sim_feedback_sampled_first_chunk", "position_mm_orientation_deg"),
        diff,
        True,
      )
  stats[("preview", "validity_counts_tp_fp_fn_tn")] = np.stack(
    (np.zeros_like(valid_counts), valid_counts, np.zeros_like(valid_counts))
  ).astype(float)
  return stats, {
    "source_events": len(j),
    "admitted": int(admit.sum()),
    "available_after_replay": int((repairs["available"] & admit).sum()),
    "max_IK_replay_delta_rad": float(repairs["max_ik_difference_rad"]),
    "collision_repaired_by_hand": groups["collision_repaired"].sum(0).tolist(),
  }


def describe(stats):
  stats = stats.copy()
  _, confusion, _ = stats.pop(("preview", "validity_counts_tp_fp_fn_tn"))
  d = serialized(stats)
  tp, fp, fn, tn = confusion.sum((0, 1))
  d["preview"]["validity"] = {
    "per_node_axis_TP_FP_FN_TN": confusion.astype(int).tolist(),
    "precision": float(tp / max(1, tp + fp)),
    "recall": float(tp / max(1, tp + fn)),
    "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
    "teacher_valid_fraction": float((tp + fn) / max(1, confusion.sum())),
  }
  return d


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--manifest", type=Path, required=True)
  p.add_argument("--root", type=Path, required=True)
  p.add_argument("--ids", type=int, nargs="+", required=True)
  p.add_argument("--role", choices=("Teacher", "R8"), required=True)
  a = p.parse_args()
  fk = HandFK()
  m = json.loads(a.manifest.read_text())
  paths = dict(zip(m["groups"]["validation"], m["validation"], strict=True))
  sums = {}
  records = []
  for k in a.ids:
    ep = TraceEpisode(
      a.manifest.parent / paths[k] if a.role == "Teacher" else a.root / "B0" / str(k)
    )
    st, c = layers(ep, a.root, a.role, k, fk)
    for key, v in st.items():
      sums[key] = sums.get(key, 0) + v
    records.append({"id": k, "ik_events": c, "layers": describe(st)})
    print(a.role, k, flush=True)
  (a.root / f"layers_{a.role}.json").write_text(
    json.dumps(
      {
        "joint_order": JOINT_NAMES,
        "preview_offset_ms": list(range(0, 65, 5)),
        "task_space_channels": ["position_mm", "orientation_deg"],
        "hands": ["left", "right"],
        "FK": "base_link to L/Rarm09_link; fixed roll=0; full same-side chain and both waist labels required",
        "IK_repair": "per-arm collision flags and body-frame translation directly from selected Express solve; body coordinates share the input base frame; target postmultiply tool transform leaves translation increments in the same base.",
        "aggregate": describe(sums),
        "recordings": records,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
