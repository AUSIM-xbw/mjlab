"""Static FP32 R3 export, numerical parity and a native host receipt trace."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mz2603_collect import ASSET_URDF, digest
from mz2603_corrected_e3 import read
from mz2603_export_corrected_d6 import differences, host_assess, outputs, replay_inputs
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file, verified_prefix
from mz2603_r3_shadow import PROFILE, R3
from mz2603_teacher_acceptance import CONFIG
from mz2603_verify_unified_export import pytorch_outputs, verify_signature

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import (
  OUTPUT_NAMES,
  OUTPUT_SHAPES,
  export_onnx,
  host_profile,
  load_policy,
)
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
  IKDecision,
)
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivalQueue
from mjlab.tasks.mz2603_distillation.unified.static_runtime import StaticStudentRunner


def host_test(study, session, profile, out):
  """Use recorded Train feedback. This is an ABI test, never a physical score."""
  capture = study / "capture"
  m = read(capture / "manifest.json")
  index = read(study / "shadow/train/index.json")
  eligible = [row for row in m["recordings"] if row["verified_prefix_ticks"] >= 1024]

  def early_excursions(row):
    ident = str(row["source"]["id"])
    sha = index["rows"][ident]["shadow_sha256"]
    path = check_file(study / "shadow/train" / (ident + ".npz"), sha)
    with np.load(path) as shadow:
      issue = (shadow["signed_overrun_rad"][:2048] != 0).any(1)
      return int((issue & shadow["event"][:2048]).sum())

  entry = max(eligible, key=early_excursions)
  assert entry["source"]["split"] == "train"
  source = verified_prefix(capture, entry)["student"]
  queue = ArrivalQueue(
    read_episode(
      check_file(Path(entry["source"]["input"]), entry["source"]["input_sha256"])
    )
  )
  limits = profile["effective_position_limits"]
  exe, angle = (
    check_file(Path(m[k]["path"]), m[k]["sha256"]) for k in ("executor", "arm_angles")
  )
  data = []

  def infer(observation):
    return session.run(list(OUTPUT_NAMES), {"observation": observation})

  with (
    NativeAccelerationExecutor(
      exe,
      CONFIG / "controller.yaml",
      ASSET_URDF,
      effective_limits=np.column_stack((limits["lower"], limits["upper"])),
      recovery_limit_rad=profile["recovery_limit_rad"],
    ) as native,
    MeasuredArmAngles(angle, CONFIG / "analytic_ik_service_node.yaml") as arm,
  ):
    host = StaticStudentRunner(infer, profile, native, arm, source["body_state"][0])
    for i in range(min(2048, entry["verified_prefix_ticks"])):
      now = i * TICKS_NS
      step = host.step(now, source["body_state"][i], queue.advance(now))
      assert step.observation is not None and not step.nonfinite_output
      assert step.receipt.sequence == i + 1 and step.constraint_flags is not None
      assert step.ik_admitted == (step.frame.event is not None)
      if step.ik_admitted:
        np.testing.assert_array_equal(host.history.q[0, -1].numpy(), step.raw[1])
      if i:
        last = data[-1]
        for key, origin in (
          ("command_q", "q"),
          ("command_v", "v"),
          ("previous_a", "applied_a"),
        ):
          np.testing.assert_array_equal(
            step.observation[SLICES[key]], last[origin].astype(np.float32)
          )
      data.append(
        {
          "observation": step.observation,
          "event": step.ik_admitted,
          "mode": step.mode,
          "q": step.receipt.position,
          "v": step.receipt.velocity,
          "applied_a": step.receipt.acceleration,
          "flags": step.constraint_flags,
          "raw_ik": step.raw[1],
          "raw_a": step.raw[0],
        }
      )
  trace = {k: np.stack([r[k] for r in data]) for k in data[0]}
  np.savez_compressed(out / "host_trace.npz", allow_pickle=False, **trace)
  # Network training bounds on some arm joints are narrower than the
  # physical stops. Match the shadow measurement without changing execution.
  lower = np.maximum(limits["lower"], profile["ik_bounds"]["q_min"])
  upper = np.minimum(limits["upper"], profile["ik_bounds"]["q_max"])
  q = trace["raw_ik"]
  past_stop = (q < limits["lower"]) | (q > limits["upper"])
  issue = (q < lower.astype(np.float32)) | (q > upper.astype(np.float32))
  return {
    "input": entry["source"]["id"],
    "ticks": len(data),
    "events": int(trace["event"].sum()),
    "out_of_bounds_events_advanced": int((issue.any(1) & trace["event"]).sum()),
    "past_physical_stop_events_advanced": int(
      (past_stop.any(1) & trace["event"]).sum()
    ),
    "modes": dict(Counter(trace["mode"])),
    "sha256": digest(out / "host_trace.npz"),
    "scope": "Recorded Train feedback and free-running static ONNX host with constrained native receipts. Not an E3 score.",
  }


@torch.inference_mode()
def export(study, name):
  torch.set_num_threads(1)
  frozen = read(study / "FROZEN_STUDY.json")
  check_file(PROFILE, frozen["profiles_sha256"])
  if name == "D6-000128":
    checkpoint = frozen["parent"]
  else:
    sweep = read(study / "CHECKPOINT_SWEEP.json")
    assert name == sweep["selected_D7"]
    checkpoint = sweep["candidates"][name]["checkpoint"]
  policy = load_policy(
    check_file(Path(checkpoint["path"]), checkpoint["sha256"]), test_only=False
  )
  prepared = study / "prepared"
  recipe = read(prepared / "recipe.json")
  assert recipe["mechanism"] == R3
  bounds = DetachmentRule.from_config()
  guard = ExecutionMechanism.load(PROFILE, "R2-0.5mrad").event_rule(bounds)
  X, index, fingerprint = replay_inputs(prepared, recipe, policy, guard)
  out = study / "onnx" / name
  out.mkdir(exist_ok=False, parents=True)
  path = out / "policy.onnx"
  export_onnx(policy, path)
  operators = verify_signature(path)
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  default = ort.InferenceSession(
    str(path), sess_options=options, providers=["CPUExecutionProvider"]
  )
  # Pin the CPU GEMM implementation before evaluating the D7 checkpoint.
  # The default packed kernel changes FP32 reduction order on this machine.
  options.add_session_config_entry("session.disable_prepacking", "1")
  session = ort.InferenceSession(
    str(path), sess_options=options, providers=["CPUExecutionProvider"]
  )
  expected = pytorch_outputs(policy, X, "cpu", batch_1=True)
  actual = outputs(session, OUTPUT_NAMES, observation=X)
  packed = outputs(default, OUTPUT_NAMES, observation=X)
  metrics = differences(expected, actual)
  obs = torch.from_numpy(X)
  result = host_assess(
    policy,
    guard,
    obs,
    torch.from_numpy(expected["ik_position"]),
    torch.from_numpy(expected["elbow"]),
  )
  reason = result.reason.numpy()
  np.savez_compressed(
    out / "parity.npz",
    observation=X,
    index=index,
    shadow=reason,
    **{"torch_" + k: v for k, v in expected.items()},
    **{"ort_" + k: v for k, v in actual.items()},
    **{"default_ort_" + k: v for k, v in packed.items()},
  )
  profile = host_profile(policy) | {
    "execution_mechanism": R3,
    "simulation_only": True,
    "stopping_constraints": True,
    "profiles_sha256": frozen["profiles_sha256"],
    "model_sha256": digest(path),
    "onnxruntime": {
      "provider": "CPUExecutionProvider",
      "intra_op_num_threads": 1,
      "session.disable_prepacking": "1",
    },
    "checkpoint_sha256": checkpoint["sha256"],
    "recovery_limit_rad": frozen["mechanism"]["recovery_limit_rad"],
    "constrained_executor_sha256": read(study / "PARENT_FREEZE.json")[
      "executor_sha256"
    ],
    "effective_position_limits": {
      "lower": bounds.lower.tolist(),
      "upper": bounds.upper.tolist(),
    },
    "input_fp32": {"observation": [1, 482]},
    "output_fp32": dict(zip(OUTPUT_NAMES, OUTPUT_SHAPES, strict=True)),
    "host": "mjlab.tasks.mz2603_distillation.unified.static_runtime.StaticStudentRunner",
    "rules": [
      "Seed the IK history from measured state. Use available valid targets at the 5 ms decision and pack nominal state from the previous native receipt.",
      "Run one graph. Every finite current event sends raw IK and elbow directly into Reference and Control. No IK projection, replacement or rejection based on plausible geometry.",
      "Commit the raw event and update elbow, waist velocity, valid bits, dt and clocks. No event holds the history slot invalid. Preserve the timeout, discontinuity and nonfinite protections.",
      "Apply constrained native stopping, limits and feedforward to the selected acceleration. Only the applied receipt updates nominal q, v and previous acceleration.",
      "Shadow decisions are diagnostic only. No Teacher takeover. Simulation only.",
    ],
  }
  write_json(out / "host_profile.json", profile)
  trace = host_test(study, session, profile, out)
  report = {
    "name": name,
    "sha256": digest(path),
    "checkpoint": checkpoint,
    "operators": operators,
    "onnxruntime": ort.__version__,
    "torch": str(torch.__version__),
    "batch": 1,
    "samples": len(X),
    "input_sha256": fingerprint,
    "vectors_sha256": digest(out / "parity.npz"),
    "r2_shadow_counts": dict(Counter(IKDecision(int(x)).name for x in reason)),
    "errors": metrics,
    "default_cpu_errors": differences(expected, packed),
    "passed": all(m["passed"] for m in metrics.values()),
    "host_trace": trace,
  }
  write_json(out / "verification.json", report)
  if not report["passed"]:
    raise ValueError("Static FP32 parity threshold failed")
  print(name, len(X), metrics["acceleration"], trace)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", type=Path, required=True)
  parser.add_argument("--model", required=True)
  args = parser.parse_args()
  export(args.study, args.model)
