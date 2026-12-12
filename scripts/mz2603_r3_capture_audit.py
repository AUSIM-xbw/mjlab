"""Audit the actual R3 trajectory/receipt join and label coverage by raw IK state."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import verified_prefix

from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  counterfactual_targets,
)
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES


def counts(active, teacher):
  hands = teacher["ik_mask"].reshape(-1, 16)
  fk = np.column_stack([hands[:, :9].all(-1), hands[:, np.r_[0:2, 9:16]].all(-1)])
  values = Counter(ticks=int(active.sum()))
  for key, mask in {
    "action": teacher["action_mask"],
    "ik": hands,
    "elbow": teacher["elbow_mask"],
    "fk": fk,
    "reference": teacher["reference_mask"],
    "validity": teacher["validity_mask"],
    "ik_limit_event": teacher["raw_event"],
    "supervised": hands | teacher["action_mask"],
  }.items():
    values[key + "_elements"] = int(mask[active].sum())
    values[key + "_ticks"] = int(
      mask[active].reshape(int(active.sum()), int(np.prod(mask.shape[1:]))).any(1).sum()
    )
  for name, n in Counter(teacher["teacher_branch_result"][active]).items():
    values["teacher_" + name] = n
  return values


def report(count):
  return dict(count) | {
    "coverage": {
      k[:-6]: v / count["ticks"] if count["ticks"] else None
      for k, v in count.items()
      if k.endswith("_ticks")
    }
  }


def check_labels(actor, t, shadow, vmax, rules):
  n = len(actor["decision_ns"])
  state = actor["body_state"][:-1]
  np.testing.assert_array_equal(t["teacher_query_q_state"], state[:, AXES])
  np.testing.assert_array_equal(t["teacher_query_v_state"], state[:, BODY_AXES + AXES])
  assert (actor["owner"] == "student").all() and (
    actor["applied_owner"] == "student"
  ).all()
  assert (
    not t["executed_teacher_recovery_mask"].any()
    and not t["reference_mask"].any()
    and not t["validity_mask"].any()
  )
  np.testing.assert_array_equal(shadow["decision_ns"], actor["decision_ns"])
  q1 = t["teacher_reference_q"][:, 1]
  v1 = t["teacher_reference_v"][:, 1]
  scale = rules["action_position_scale_rad"]

  def cost(q, v):
    return ((q - q1) / scale) ** 2 + rules["action_velocity_weight"] * (
      (v - v1) / vmax
    ) ** 2

  improvement = cost(actor["body_cmd"][:, :, 0], actor["body_cmd"][:, :, 1]) - cost(
    t["teacher_action_preview_q"], t["teacher_action_preview_v"]
  )
  np.testing.assert_allclose(
    improvement, t["teacher_action_improvement"], rtol=1e-10, atol=1e-10
  )
  eligible = (
    t["teacher_counterfactual_a_mask"]
    & t["teacher_reference_mask"][:, 1]
    & actor["target_active"][:, None]
    & (abs(q1 - t["teacher_nominal_start_q"]) <= 2 * scale)
  )
  np.testing.assert_array_equal(eligible, t["teacher_action_candidate_mask"])
  usable = (
    actor["feedback_fresh"]
    & (
      ~np.isin(
        actor["guard_reason"], ["all_hands_missing", "malformed_target", "target_jump"]
      )
    )
    & (actor["penetration_mm"] <= 1)
    & ~actor["physical_limit_axes"].any(1)
    & ~actor["severe_detachment_axes"].any(1)
  )
  np.testing.assert_array_equal(
    eligible & usable[:, None] & (improvement > rules["minimum_action_improvement"]),
    t["action_mask"],
  )
  ok = (t["teacher_branch_result"] == "compatible") & usable
  np.testing.assert_array_equal(t["ik_mask"], t["teacher_ik_mask"] & ok[:, None])
  np.testing.assert_array_equal(t["elbow_mask"], t["teacher_elbow_mask"] & ok[:, None])
  slots = actor["observation_482"][:, SLICES["targets"]][:, -2:].astype(bool)
  t["raw_event"] = np.column_stack(
    (slots.any(1), slots.any(1), np.repeat(slots, 7, axis=1))
  )
  assert len(improvement) == n


def audit(study):
  capture = study / "capture"
  shadow = study / "shadow" / "train"
  manifest = read(capture / "manifest.json")
  index = read(shadow / "index.json")
  config = Path("configs/mz2603_d7_joint.yaml")
  assert manifest["capture_config_sha256"] == digest(config)
  rules = yaml.safe_load(config.read_text())["capture"]
  model = load_policy(Path(manifest["parent"]["path"]), test_only=False)
  assert manifest["mechanism"]["name"] == "R3-NoIKGate" and manifest["train_ready"]
  assert all(row["source"]["split"] == "train" for row in manifest["recordings"])
  masks = {}
  episodes = []
  for entry in manifest["recordings"]:
    ident = str(entry["source"]["id"])
    record = {
      "id": ident,
      "complete": entry["complete_stimulus"],
      "failure": entry["failure"],
      "visits": entry["executed_ticks"],
      "prefix": entry["verified_prefix_ticks"],
      "retained": entry["train_retained"],
      "supervised": entry["counts"].get("supervised_ticks", 0),
    }
    episodes.append(record)
    if not entry["verified_prefix_ticks"]:
      continue
    source = verified_prefix(capture, entry)
    actor, t = source["student"], source["teacher"]
    contact = actor["penetration_mm"] > 1.0
    physical = actor["physical_limit_axes"].any(1)
    record["physical_checks"] = {
      "contact_gt1mm_ticks": int(contact.sum()),
      "max_contact_mm": float(actor["penetration_mm"].max()),
      "physical_gt1mrad_ticks": int(physical.sum()),
      "last_ten_contact_ticks": int(contact[-10:].sum()),
      "last_ten_physical_limit_ticks": int(physical[-10:].sum()),
    }
    if (entry["failure"] or "").startswith("persistent_physical_limit_or_contact"):
      assert (physical | contact)[-rules["unhealthy_ticks"] :].all()
    counterfactual_targets(actor, t, source["ik_events"], verify_ik=True)
    trace = shadow / (ident + ".npz")
    assert digest(trace) == index["rows"][ident]["shadow_sha256"]
    with np.load(trace) as extra:
      s = dict(extra)
    check_labels(actor, t, s, model.v_max.numpy(), rules)
    events = s["event"]
    prev = actor["observation_482"][:, SLICES["ik_q"]][:, -16:]
    out = ((prev < model.q_min.numpy()) | (prev > model.q_max.numpy())).any(1)
    invalid = (s["signed_overrun_rad"] != 0).any(1) & events
    subset = {
      "all": np.ones(len(prev), bool),
      "event": events,
      "illegal_position": invalid,
      "illegal_previous_history": events & out,
      "raw_anomaly": events
      & (
        invalid
        | s["raw_collision"]
        | s["elbow_norm_bad"].any(1)
        | s["jump_axes"].any(1)
      ),
      "shadow_rejected": s["shadow_r2_reason"] > 2,
      "failed_prefix": np.full(len(prev), not entry["complete_stimulus"]),
    }
    for key, active in subset.items():
      val = counts(active, t)
      if key == "all":
        assert record["supervised"] == val["supervised_ticks"]
      if key == "illegal_position":
        record["illegal_coverage"] = report(val)
      if entry["train_retained"]:
        masks.setdefault(key, Counter()).update(val)
  assert masks["all"]["supervised_ticks"] == manifest["retained"]["supervised_ticks"]
  write_json(
    study / "DAGGER_CAPTURE_AUDIT.json",
    {
      "capture_sha256": digest(capture / "manifest.json"),
      "coverage": {k: report(v) for k, v in masks.items()},
      "effective_minutes": manifest["supervised_minutes"],
      "recordings": episodes,
      "same_state_q_v_nominal_q_v_previous_a_and_5ms_clocks": True,
      "rechecked_ik_id_and_timestamp": True,
      "recomputed_executable_action_cost_and_masks": True,
      "teacher_recovery_ticks": 0,
      "test_or_validation_supervision": 0,
      "raw_history_rule": "Teacher must be legal, collision free, within continuity distance of raw prior and within the elbow branch. Student overrun alone is not a veto.",
      "reference_validity": "masked in DAgger, preserved in BC",
      "raw_ik_limit": "Every exposed valid target axis. Exposure requires an action or compatible IK label in the original D6 sampler.",
    },
  )
  print(
    "Committed train prefix ticks",
    masks["all"]["ticks"],
    "effective minutes",
    manifest["supervised_minutes"],
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", type=Path, required=True)
  audit(p.parse_args().study)
