"""Check frozen native limits, early Reference drift, and same-target Train pairs."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import ASSET_URDF, digest
from mz2603_dagger_diagnosis_parity import file_in, policy_and_stats
from mz2603_dagger_diagnosis_sweep import (
  CASES,
  PRIOR,
  STEPS,
  model_records,
  read,
  verify_assets,
)
from mz2603_evaluate_joint_dagger_diagnostics import evaluate_response
from mz2603_evaluate_unified import score
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_joint import validate
from mz2603_train_unified_policy import load_split

from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import MZ2603_XML
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import Status, urdf_bounds
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.observation import DT, JOINT_NAMES, N
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES

ASSETS = (
  CONFIG / "controller.yaml",
  CONFIG / "analytic_ik_service_node.yaml",
  ASSET_URDF,
  MZ2603_XML,
)


def native_assets(prior, recipe, audit):
  e3 = prior / "post-training/e3-fixed"
  fixed = read(e3 / "D0/metrics.json")["asset_sha256"]
  path = next(
    Path(p) for p in fixed if p.endswith("/libmz2603_acceleration_executor.so")
  )
  return verify_assets(recipe, audit, read(e3 / "plan.json"), path.parent)


def limits(prior, recipe, audit, policy):
  controller, analytic, urdf, scene = ASSETS
  yaml_ik = yaml.safe_load(analytic.read_text())
  yaml_mpc = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"]
  profile = yaml_mpc["trajectory_mpc"]
  common, overrides = profile["common"], profile["teleop"].get("joints", {})
  physical = {
    e.attrib["name"]: list(map(float, e.attrib["range"].split()))
    for e in ET.parse(scene).iter("joint")
    if "range" in e.attrib
  }
  bare_ik = {
    f"Waist{i}_Joint": [
      yaml_ik["waist_shoulder"][key]["lower_bound"],
      yaml_ik["waist_shoulder"][key]["upper_bound"],
    ]
    for i, key in enumerate(("yaw", "pitch"), 1)
  }
  for side in ("left_arm", "right_arm"):
    arm = yaml_ik[side]
    bare_ik.update(
      zip(
        arm["joint_names"],
        np.deg2rad(
          np.stack([arm["joint_lower_bound"], arm["joint_upper_bound"]], axis=1)
        ).tolist(),
        strict=True,
      )
    )
  bounded = DetachmentRule.from_config()
  geom = WaistKinematics("cpu")
  native = native_assets(prior, recipe, audit)
  mechanical = geom.a.numpy(), geom.b.numpy()
  params = common["joints"]
  limits_by_axis = {}
  urdf_limits = urdf_bounds(urdf, JOINT_NAMES)
  for i, name in enumerate(JOINT_NAMES):
    cfg = params[name] | overrides.get(name, {})
    with_guard = cfg["stopping_distance_enabled"]
    margin = cfg["stopping_position_margin"]
    mpc_limits = (urdf_limits[i] + [margin, -margin]).tolist() if with_guard else None
    limits_by_axis[name] = {
      "policy_candidate_position_rad": [float(policy.q_min[i]), float(policy.q_max[i])],
      "policy_analytic_input_bounds_rad": bare_ik[name],
      "urdf_rad": urdf_limits[i].tolist(),
      "scene_position_range_rad": physical[name],
      "detachment_position_rad": [float(bounded.lower[i]), float(bounded.upper[i])],
      "teleop_mpc_and_executor_active_position_bounds_rad": mpc_limits,
      "velocity_cap_rad_s": cfg["max_velocity"],
      "acceleration_cap_rad_s2": cfg["max_acceleration"],
      "stopping_distance_enabled": with_guard,
      "separate_whole_body_mpc_legacy_profile": yaml_mpc["whole_body_mpc"][
        "joint_limits"
      ][name],
    }
  q0 = policy.q_mean.detach().cpu().numpy().astype(np.float64)
  demonstrations = {}
  with NativeAccelerationExecutor(native, controller, urdf) as integration:
    for i, (q_value, v_value, request) in enumerate(
      (
        (0.0001, -0.2, 0.0),
        (-0.03, 0.0, 0.0),
        (-0.03, 0.0, 5.0),
        (0.551, 0.0, 0.0),
        (0.549, 0.0, 100.0),
        (0.2, 3.95, 100.0),
        (0.2, 0.0, -100.0),
        (0.549, 0.4, 0.0),
      )
    ):
      q, v, a = q0.copy(), np.zeros(N), np.zeros(N)
      q[1], v[1], a[1] = q_value, v_value, request
      receipt = integration.integrate(a, q, v, 0, sequence=i + 1)
      physical_q, physical_v = geom.project_command(
        torch.tensor([[receipt.position[1], 0.0]], dtype=torch.float64),
        torch.tensor([[receipt.velocity[1], 0.0]], dtype=torch.float64),
      )
      demonstrations[str(i)] = {
        "initial_pitch_q_v_a": [q_value, v_value, request],
        "native_receipt_pitch_q_v_a": [
          float(x[1])
          for x in (receipt.position, receipt.velocity, receipt.acceleration)
        ],
        "native_effort_nm": float(receipt.effort[1]),
        "pitch_projected_inside_simulation_command_rad": float(physical_q[0, 0]),
        "pitch_projected_inside_simulation_command_rad_s": float(physical_v[0, 0]),
        "formula_q_error": float(
          np.abs(
            receipt.position - (q + v * DT + 0.5 * receipt.acceleration * DT**2)
          ).max()
        ),
        "formula_v_error": float(
          np.abs(receipt.velocity - (v + receipt.acceleration * DT)).max()
        ),
      }
  return {
    "frozen_source_sha256": {p.name: digest(p) for p in (*ASSETS, native)},
    "joint_limits": limits_by_axis,
    "effective_parallel_faces": {
      "A": mechanical[0].tolist(),
      "b": mechanical[1].tolist(),
    },
    "simulation_waist": {
      "command_uses_all_faces": True,
      "state_pitch_lower_hard": True,
      "state_pitch_upper_xml_soft": True,
      "state_coupled_and_roll_faces_hard": True,
      "receipt_is_not_modified_by_actuator_projection": True,
    },
    "detachment_rule": {
      "overshoot_rad": bounded.overshoot_rad,
      "boundary_band_rad": bounded.boundary_band_rad,
      "ticks": bounded.sustained_ticks,
      "requires_outward_nonzero_velocity": True,
    },
    "native_pitch_receipt_probes": demonstrations,
  }


@torch.inference_mode()
def historical(args, recipe, audit, records, normalization):
  args.out.mkdir(parents=True, exist_ok=False)
  manifest = read(args.validation)
  arm = Path(recipe["arm_angles"])
  ik = CONFIG / "analytic_ik_service_node.yaml"
  if (
    digest(arm) != recipe["arm_angles_sha256"]
    or digest(ik) != manifest["provenance"]["sha256"][ik.name]
    or manifest["provenance"]["measured_arm_angles_sha256"]
    != recipe["arm_angles_sha256"]
  ):
    raise ValueError("Reference labels and measured geometry differ")
  requested = {
    row["source_sha256"]: row
    for row in recipe["fixed_validation"]
    if row["id"] in CASES
  }
  paths = []
  for row in manifest["episodes"]:
    if row["source_sha256"] in requested:
      path = args.validation.parent / row["path"]
      if (
        row["split"] != "validation"
        or row["status"] != "accepted"
        or row["input_sha256"] != requested[row["source_sha256"]]["sha256"]
        or digest(path) != row["sha256"]
      ):
        raise ValueError("The historical E1 cohort has changed")
      paths.append(path)
  if len(paths) != len(CASES):
    raise ValueError("Expected the same diagnostic recordings for E1 and E3")
  eps, _ = load_split(paths, "validation")
  config = argparse.Namespace(episode_batch=len(eps), bptt=64, device=args.device)
  names = args.models or [
    "J0-000000",
    *(f"{group}-{step:06d}" for group in ("B1", "D1", "D4") for step in STEPS),
  ]
  with MeasuredArmAngles(arm, ik) as angles:
    results = {}
    for name in names:
      policy = policy_and_stats(records[name], normalization, args.device)
      results[name] = validate(policy, eps, config, angles) | {
        "checkpoint": records[name]
      }
      write_json(
        args.out / "CHECKPOINT_REFERENCE_E1.json",
        {
          "pack_manifest_sha256": digest(args.validation),
          "optimizer_updates": 0,
          "runs": results,
        },
      )
      print(f"Scored historical Reference and action {name}", flush=True)
    evaluate_response(args, recipe, {name: records[name] for name in names})
    (args.out / "metrics.json").rename(args.out / "CHECKPOINT_HELD_RESPONSE.json")


def rms(difference, mask):
  data = difference[mask]
  return {
    "count": len(data),
    "rmse": float(np.sqrt(np.square(data).mean())) if len(data) else None,
  }


def paired_train(args):
  capture = args.prior / "capture"
  cap = read(capture / "manifest.json")
  sources = {row["source_id"]: row for row in cap["episodes"]}
  teacher_root = args.teacher_run / "teacher/train"
  teacher_metrics = read(teacher_root / "metrics.json")
  recorded = {row["input"]: row for row in teacher_metrics["simulated"]}
  if read(args.teacher_run / "provenance.json") != cap["native_provenance"]:
    raise ValueError("Independent and counterfactual Teacher native code differs")
  report = {}
  args.out.mkdir(parents=True, exist_ok=False)
  for selection in read(args.teacher_run / "selection.json"):
    ident = selection["id"]
    row = sources[ident]
    path = Path(selection["input"])
    if selection["split"] != "train" or digest(path) != row["input_sha256"]:
      raise ValueError("Teacher and J0 must see the same frozen Train input")
    independent_record = recorded[path.name]
    if (
      independent_record["failure"]
      or independent_record["ticks"] != independent_record["expected_ticks"]
    ):
      raise ValueError(f"Independent Teacher failed for {ident}")
    teacher_path = teacher_root / path.stem / "waveform.npz"
    teacher = archive(teacher_path)
    student = archive(file_in(capture, row["files"]["student_execution"]))
    same = archive(file_in(capture, row["files"]["teacher_counterfactual"]))
    count = min(len(student["decision_ns"]), len(teacher["decision_ns"]))
    clock = student["decision_ns"][:count]
    if not np.array_equal(clock, teacher["decision_ns"][:count]):
      raise ValueError("Physical decision clocks differ on matched Train targets")
    if not np.array_equal(student["body_state"][0], teacher["body_state"][0]):
      # State reset projection runs in the evaluated environment on its own
      # batch. Report its measured difference rather than silently aligning.
      starting_delta = float(
        np.abs(student["body_state"][0] - teacher["body_state"][0]).max()
      )
      if starting_delta > 1e-5:
        raise ValueError("Teacher and J0 had different initial feedback")
    else:
      starting_delta = 0.0
    t_mask = teacher["status"][:count] == Status.TRACKING
    valid = same["teacher_counterfactual_a_mask"][:count] & t_mask
    measured_t, measured_s = (
      teacher["body_state"][:count],
      student["body_state"][:count],
    )
    ref = reference_labels(
      clock,
      teacher["reference_ns"][:count],
      teacher["reference_count"][:count],
      teacher["reference_q"][:count],
      teacher["reference_v"][:count],
    )
    ref_common = ref.valid & same["teacher_reference_mask"][:count]
    original_t = student["original_target_stamp_ns"]
    raw = student["original_targets"]
    time_ok = original_t <= clock[-1]
    paired_wave = args.out / f"{ident}.npz"
    np.savez_compressed(
      paired_wave,
      decision_ns=clock,
      a_bc=teacher["applied_acceleration"][:count],
      a_teacher_on_student=same["teacher_counterfactual_a"][:count],
      a_student_raw=student["raw_acceleration"][:count],
      mask=valid,
      bc_qv=measured_t,
      student_qv=measured_s,
      bc_ref_q=ref.position,
      bc_ref_v=ref.velocity,
      student_shadow_ref_q=same["teacher_reference_q"][:count],
      student_shadow_ref_v=same["teacher_reference_v"][:count],
      ref_common=ref_common,
    )
    report[str(ident)] = {
      "cohort": "new" if ident >= 100000 else "prior",
      "device": selection.get("device", "TEST-044"),
      "input_sha256": row["input_sha256"],
      "original_student_wave_sha256": row["files"]["student_execution"]["sha256"],
      "independent_teacher_wave_sha256": digest(teacher_path),
      "paired_trace_sha256": digest(paired_wave),
      "paired_ticks": count,
      "initial_feedback_max_abs_difference": starting_delta,
      "teacher_bc_same_clock_endpoint": score(
        original_t[time_ok],
        raw[time_ok],
        teacher["body_state_ns"],
        teacher["body_state"],
      ),
      "j0_same_clock_endpoint": score(
        original_t[time_ok],
        raw[time_ok],
        student["body_state_ns"],
        student["body_state"],
      ),
      "teacher_on_student_vs_teacher_rollout_a": rms(
        same["teacher_counterfactual_a"][:count]
        - teacher["applied_acceleration"][:count],
        valid,
      ),
      "student_action_vs_teacher_on_student": rms(
        student["raw_acceleration"][:count] - same["teacher_counterfactual_a"][:count],
        valid,
      ),
      "joint_q_teacher_vs_student": rms(
        measured_t[:, AXES] - measured_s[:, AXES], valid
      ),
      "joint_v_teacher_vs_student": rms(
        measured_t[:, BODY_AXES + AXES] - measured_s[:, BODY_AXES + AXES], valid
      ),
      "reference_q_teacher_vs_shadow": rms(
        ref.position - same["teacher_reference_q"][:count], ref_common
      ),
      "reference_v_teacher_vs_shadow": rms(
        ref.velocity - same["teacher_reference_v"][:count], ref_common
      ),
    }
  write_json(
    args.out / "PAIRED_TRAIN_DISTRIBUTION.json",
    {
      "runs": report,
      "optimizer_updates": 0,
      "scope": "Archived independent J0 and fresh independent Teacher on the same Train target and initial state",
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("historical", "limits", "paired-train"))
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--validation", type=Path)
  parser.add_argument("--teacher-run", type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--models", nargs="+")
  args = parser.parse_args()
  if args.stage == "paired-train":
    paired_train(args)
    return
  recipe = read(args.prior / "recipe.json")
  audit = read(PRIOR / "TRAINING_AUDIT.json")
  if digest(args.prior / "recipe.json") != audit["recipe_sha256"]:
    raise ValueError("Recipe changed")
  records = model_records(audit)
  norm = Path(read(args.prior / "bc/manifest.json")["normalization"])
  if digest(norm) != recipe["normalization_sha256"]:
    raise ValueError("Normalization changed")
  normalization = read(norm)
  if args.stage == "historical":
    historical(args, recipe, audit, records, normalization)
  else:
    policy = policy_and_stats(records["J0-000000"], normalization, "cpu")
    write_json(args.out, limits(args.prior, recipe, audit, policy))


if __name__ == "__main__":
  main()
