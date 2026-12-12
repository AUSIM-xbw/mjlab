"""Paired local derivatives at real R2 Train visits. No optimizer is constructed."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.corrected_training import (
  fixed_observation_forward,
  gradient_norm,
  ik_limit_loss,
  parameter_groups,
)
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
  IKDecision,
)
from mjlab.tasks.mz2603_distillation.unified.losses import masked_mean
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES

CATEGORIES = {
  1: "normal",
  2: "slight_projected",
  3: "outside_repair",
  4: "continuity",
  6: "collision_rejection",
}


def collect(path):
  data = read(path)
  if data["split"] != "train" or data["mechanism"]["name"] != "R2-0.5mrad":
    raise ValueError("Expected R2 Train visits")
  pieces = []
  for entry in data["recordings"]:
    names = entry["files"]

    def file(name, names=names):
      return check_file(path.parent / names[name]["path"], names[name]["sha256"])

    with np.load(file("student")) as s, np.load(file("teacher")) as t:
      code = s["projection_decision"]
      good = (
        t["action_mask"].any(1)
        & t["teacher_reference_mask"].any((1, 2))
        & (s["applied_owner"] == "student")
        & s["shadow_receipt_committed"]
      )
      rows = []
      for c in CATEGORIES:
        indexes = np.flatnonzero(good & (code == c))
        if len(indexes):
          rows.extend(
            indexes[np.linspace(0, len(indexes) - 1, min(len(indexes), 32), dtype=int)]
          )
      if not rows:
        continue
      evidence = {
        "id": np.full(len(rows), entry["source"]["id"]),
        "tick": np.array(rows),
      }
      for key in (
        "observation_482",
        "predicted_ik",
        "projection_decision",
        "decision_ns",
      ):
        evidence[key] = s[key][rows]
      for key in (
        "action_mask",
        "teacher_action_preview_a",
        "teacher_ik_q",
        "ik_mask",
        "teacher_ik_mask",
        "teacher_reference_q",
        "teacher_reference_v",
        "teacher_reference_mask",
      ):
        evidence[key] = t[key][rows]
      pieces.append(evidence)
  return {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}


def measure(model, rule, sample):
  x = sample["observation_482"]
  pred, event = fixed_observation_forward(model, x, rule)
  q = pred.ik_position
  reference = sample["teacher_reference_mask"]
  losses = {
    "action": masked_mean(
      pred.acceleration,
      sample["teacher_action_preview_a"].float(),
      sample["action_mask"],
      model.a_scale,
    ),
    "reference": 0.5
    * masked_mean(
      pred.reference_position, sample["teacher_reference_q"], reference, model.q_scale
    )
    + 0.3
    * masked_mean(
      pred.reference_velocity, sample["teacher_reference_v"], reference, model.v_scale
    ),
    "ik": masked_mean(q, sample["teacher_ik_q"], sample["ik_mask"], model.q_scale),
    "ik_native_diagnostic": masked_mean(
      q, sample["teacher_ik_q"], sample["teacher_ik_mask"], model.q_scale
    ),
  }
  low = torch.maximum(model.q_min, rule.lower)
  high = torch.minimum(model.q_max, rule.upper)
  violation = (q - high).relu() - (low - q).relu()
  limit, _ = ik_limit_loss(q, low, high, torch.ones_like(q, dtype=torch.bool), 0.030)
  losses["ik_limit"] = limit / q.numel()
  modules = parameter_groups(model)
  params = [p for group in modules.values() for p in group]
  details = {}
  arrays = {
    "q_raw": q.detach().numpy(),
    "reason": event.reason.numpy(),
    "overrun_rad": violation.detach().numpy(),
    "a": pred.acceleration.detach().numpy(),
  }
  for key, loss in losses.items():
    grad, *g = torch.autograd.grad(
      loss, [q, *params], retain_graph=True, allow_unused=True
    )
    by_module = {}
    start = 0
    for name, group in modules.items():
      by_module[name] = gradient_norm(g[start : start + len(group)])
      start += len(group)
    arrays[key + "_dq"] = grad.numpy()
    direction = grad * violation.detach()
    details[key] = {
      "objective": float(loss.detach()),
      "d_raw_ik_norm": float(grad.norm()),
      "nonzero_rows": int(grad.any(-1).sum()),
      "parameter_gradient_l2": by_module,
      "overrun_components": int(violation.count_nonzero()),
      "downhill_inward_components": int((direction > 0).sum()),
      "downhill_outward_components": int((direction < 0).sum()),
      "overrun_gradient_l2": float(grad[violation != 0].norm()),
    }
  return details, arrays


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for arg in ("capture", "profiles", "out"):
    parser.add_argument("--" + arg, required=True, type=Path)
  args = parser.parse_args()
  torch.set_num_threads(1)
  parent = read(args.capture)["parent"]
  weights = check_file(Path(parent["path"]), parent["sha256"])
  if (
    parent["sha256"]
    != "6b5885e1435ca28bc31c8275b1716c807b26a710dccc5a2ff286f9a6eb9903e7"
  ):
    raise ValueError("Expected frozen D6 Step 128")
  policy = load_policy(weights, test_only=False)
  bounds = DetachmentRule.from_config()
  rules = [
    ExecutionMechanism.load(args.profiles, k).event_rule(bounds)
    for k in ("R2-0.5mrad", "R3-NoIKGate")
  ]
  samples = collect(args.capture)
  args.out.mkdir(parents=True, exist_ok=False)
  groups = {}
  for c, name in CATEGORIES.items():
    rows = np.flatnonzero(samples["projection_decision"] == c)
    if not len(rows):
      raise ValueError(f"No real R2 observations for {name}")
    batch = {k: torch.from_numpy(v[rows]) for k, v in samples.items()}
    a, g = measure(policy, rules[0], batch)
    b, h = measure(policy, rules[1], batch)
    np.testing.assert_array_equal(g["q_raw"], h["q_raw"])
    np.testing.assert_array_equal(g["reason"], np.full(len(rows), c))
    assert np.all(h["reason"] == IKDecision.RAW_EVENT)
    if c in (3, 4, 6):
      for key in ("action", "reference"):
        assert a[key]["d_raw_ik_norm"] == 0 and b[key]["d_raw_ik_norm"] > 0
    if c == 2:
      assert (
        a["action"]["overrun_gradient_l2"] == 0
        and b["action"]["overrun_gradient_l2"] > 0
      )
    obs = batch["observation_482"]
    jump = torch.maximum(
      policy.v_max * obs[:, 479:480], torch.where(obs[:, 481:482].bool(), 0.60, 0.15)
    )
    beyond = (
      (batch["predicted_ik"] - obs[:, SLICES["ik_q"]][:, -16:]).abs() > jump
    ).any(-1)
    if c == 4:
      assert beyond.all()
    evidence = args.out / f"{name}.npz"
    np.savez_compressed(
      evidence,
      **{k: v.numpy() for k, v in batch.items()},
      **{"r2_" + k: v for k, v in g.items()},
      **{"r3_" + k: v for k, v in h.items()},
    )
    groups[name] = {
      "rows": len(rows),
      "real_r2_code": c,
      "raw_continuity_failures": int(beyond.sum()),
      "max_overrun_mrad": float(1000 * abs(h["overrun_rad"]).max()),
      "recapture_ik_max_abs_delta_rad": float(
        abs(h["q_raw"] - samples["predicted_ik"][rows]).max()
      ),
      "action_axes": int(batch["action_mask"].sum()),
      "compatible_ik_axes": int(batch["ik_mask"].sum()),
      "R2": a,
      "R3": b,
      "vectors": evidence.name,
      "sha256": digest(evidence),
    }
    print(name, len(rows), a["action"]["d_raw_ik_norm"], b["action"]["d_raw_ik_norm"])
  write_json(
    args.out / "GRADIENT_PATH_AUDIT.json",
    {
      "checkpoint": parent,
      "capture_sha256": digest(args.capture),
      "profiles_sha256": digest(args.profiles),
      "source": "DAGR-02 real Train visits with executable corrective Teacher action labels. Up to 32 equally spaced eligible visits per recording and R2 reason.",
      "gradient_scope": "Same FP32 inputs and D6 parameters. Channel-balanced Huber. Reference q/v and native IK diagnostics use available matched labels for this derivative probe only. Training masks remain unchanged. No gradient through physics.",
      "optimizer_updates": 0,
      "cases": groups,
    },
  )


if __name__ == "__main__":
  main()
