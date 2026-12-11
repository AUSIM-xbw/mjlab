"""Export the selected batch-1 network and verify its corrected host handoff."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file
from mz2603_verify_unified_export import pytorch_outputs, verify_signature
from onnx import TensorProto

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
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
  IKProjectionGuard,
)
from mjlab.tasks.mz2603_distillation.unified.observation import OBS_DIM, SLICES, N

CONDITIONED_INPUTS = ("observation", "projected_ik", "elbow", "admitted")
CONDITIONED_OUTPUTS = (OUTPUT_NAMES[0], *OUTPUT_NAMES[3:])
CONDITIONED_SHAPES = (OUTPUT_SHAPES[0], *OUTPUT_SHAPES[3:])
LIMITS = {
  "acceleration": 1e-4,
  "reference_velocity": 2e-5,
  "reference_logits": 2e-5,
  "ik_position": 1e-5,
  "elbow": 1e-5,
  "reference_position": 1e-5,
}


class ConditionedForward(torch.nn.Module):
  """Run the Reference and Control nets from the host's own IK decision."""

  def __init__(self, policy):
    super().__init__()
    self.policy = policy

  def forward(self, observation, projected_ik, elbow, admitted):
    out = self.policy.from_ik(observation, projected_ik, elbow, admitted=admitted)
    return (
      out.acceleration,
      out.reference_position,
      out.reference_velocity,
      out.reference_logits,
    )


def host_assess(policy, guard, observation, q, elbow):
  return guard.assess(
    q,
    elbow,
    observation[:, SLICES["ik_q"]][:, -N:],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    observation[:, SLICES["ik_dt"]][:, 0],
    initializing=observation[:, SLICES["initializing"]][:, 0].bool(),
    incoming=observation[:, SLICES["targets"]][:, -2:].bool().any(-1),
  )


def replay_inputs(prepared, recipe, policy, guard):
  source = check_file(
    prepared / "fixed-observation/observation.npy",
    recipe["dagger_files"]["observation"],
  )
  capture = np.load(source, allow_pickle=False, mmap_mode="r")
  pool = np.linspace(0, len(capture) - 1, min(8192, len(capture)), dtype=np.int64)
  batches = torch.from_numpy(capture[pool])
  q, elbow = policy.predict_ik(batches)
  reason = host_assess(policy, guard, batches, q, elbow).reason.numpy()
  selected = [np.linspace(0, len(pool) - 1, 384, dtype=np.int64)]
  for decision in IKDecision:
    group = np.flatnonzero(reason == decision)
    if len(group):
      selected.append(
        group[np.linspace(0, len(group) - 1, min(48, len(group)), dtype=np.int64)]
      )
  index = pool[np.unique(np.concatenate(selected))]
  return capture[index], index, digest(source)


def probe_projection(policy, guard, observation, q, elbow):
  """Exercise a repairable and excessive Waist2 overrun on recorded inputs."""
  lower = torch.maximum(policy.q_min, guard.lower)
  upper = torch.minimum(policy.q_max, guard.upper)
  repair = q.clamp(lower, upper)
  repair[:, 1] = lower[1] - guard.config.max_overrun_rad / 2
  result = host_assess(policy, guard, observation, repair, elbow)
  sample = (result.reason == IKDecision.PROJECTED).nonzero().flatten()
  if not len(sample):
    raise ValueError("No physical input in the parity pool supported the Waist2 probe")
  row = sample[0:1]
  deliberate = repair[row].repeat(2, 1)
  deliberate[1, 1] = lower[1] - 0.040
  return observation[row].repeat(2, 1), deliberate, elbow[row].repeat(2, 1)


def export_conditioned(policy, path, observation):
  example = (
    torch.from_numpy(observation[None]),
    torch.zeros((1, N)),
    torch.ones((1, 4)),
    torch.ones(1, dtype=torch.bool),
  )
  torch.onnx.export(
    ConditionedForward(policy),
    example,
    str(path),
    input_names=list(CONDITIONED_INPUTS),
    output_names=list(CONDITIONED_OUTPUTS),
    opset_version=17,
    dynamo=False,
  )
  graph = onnx.load(str(path))
  onnx.checker.check_model(graph, full_check=True)
  for values, names, shapes, types in (
    (
      graph.graph.input,
      CONDITIONED_INPUTS,
      ((1, OBS_DIM), (1, N), (1, 4), (1,)),
      (TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.BOOL),
    ),
    (
      graph.graph.output,
      CONDITIONED_OUTPUTS,
      CONDITIONED_SHAPES,
      (TensorProto.FLOAT,) * 4,
    ),
  ):
    for value, name, shape, dtype in zip(values, names, shapes, types, strict=True):
      tensor = value.type.tensor_type
      if (
        value.name != name
        or tensor.elem_type != dtype
        or tuple(dim.dim_value for dim in tensor.shape.dim) != shape
      ):
        raise ValueError(f"Unexpected conditioned graph signature for {value.name}")


def outputs(session, names, **inputs):
  values = [
    session.run(list(names), {key: value[i : i + 1] for key, value in inputs.items()})
    for i in range(len(inputs["observation"]))
  ]
  return dict(zip(names, map(np.concatenate, zip(*values, strict=True)), strict=True))


def differences(expected, actual):
  report = {}
  for name, target in expected.items():
    observed = actual[name]
    if observed.shape != target.shape or not np.isfinite(observed).all():
      raise ValueError(f"Invalid ONNX output for {name}")
    delta = np.abs(target - observed)
    report[name] = {
      "max_absolute_error": float(delta.max()),
      "rmse": float(np.sqrt(np.square(delta).mean())),
      "strict_1e_5_mismatches": int((delta > 1e-5 + 1e-4 * np.abs(target)).sum()),
      "absolute_tolerance": LIMITS[name],
      "passed": bool(delta.max() <= LIMITS[name]),
    }
  return report


@torch.inference_mode()
def evaluate(args):
  selection = read(args.selection)
  recipe = read(args.prepared / "recipe.json")
  frozen = read(
    check_file(Path(recipe["parent_selection"]), recipe["parent_selection_sha256"])
  )
  if (
    not selection["winner"]
    or selection["requires_new_validation"]
    or selection["test_episodes"]
  ):
    raise ValueError("Export needs the finalized Validation-only selection")
  checkpoint = selection["winner_checkpoint"]
  model_path = check_file(Path(checkpoint["path"]), checkpoint["sha256"])
  check_file(args.profiles, recipe["profiles_sha256"])
  mechanism = ExecutionMechanism.load(args.profiles, selection["mechanism"])
  if mechanism.projection is None or not mechanism.stopping_constraints:
    raise ValueError("Export needs the selected corrected host profile")
  policy = load_policy(model_path, test_only=False)
  bounds = DetachmentRule.from_config()
  guard = IKProjectionGuard(mechanism.projection, bounds)
  observation, index, fingerprint = replay_inputs(args.prepared, recipe, policy, guard)
  args.out.mkdir(parents=True, exist_ok=False)
  normal, conditioned = args.out / "policy.onnx", args.out / "conditioned.onnx"
  export_onnx(policy, normal)
  operators = verify_signature(normal)
  export_conditioned(policy, conditioned, observation[0])
  options = onnxruntime.SessionOptions()
  options.intra_op_num_threads = 1
  ordinary, host = [
    onnxruntime.InferenceSession(
      str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    for path in (normal, conditioned)
  ]
  expected = pytorch_outputs(policy, observation, "cpu", batch_1=True)
  actual = outputs(ordinary, OUTPUT_NAMES, observation=observation)
  raw_metrics = differences(expected, actual)
  obs = torch.from_numpy(observation)
  qt, et = (torch.from_numpy(expected[key]) for key in OUTPUT_NAMES[1:3])
  qo, eo = (torch.from_numpy(actual[key]) for key in OUTPUT_NAMES[1:3])
  torch_guard = host_assess(policy, guard, obs, qt, et)
  onnx_guard = host_assess(policy, guard, obs, qo, eo)
  probe_obs, probe_q, probe_elbow = probe_projection(policy, guard, obs, qt, et)
  probe = host_assess(policy, guard, probe_obs, probe_q, probe_elbow)
  if probe.reason.tolist() != [IKDecision.PROJECTED, IKDecision.OUTSIDE_REPAIR]:
    raise ValueError("The near-limit probe did not exercise both outcomes")
  combined = torch.cat((obs, probe_obs))
  torch_q = torch.cat((torch_guard.projected, probe.projected))
  onnx_q = torch.cat((onnx_guard.projected, probe.projected))
  torch_e, onnx_e = (torch.cat((value, probe_elbow)) for value in (et, eo))
  torch_mask = torch.cat((torch_guard.admitted, probe.admitted))
  onnx_mask = torch.cat((onnx_guard.admitted, probe.admitted))
  conditioned_forward = ConditionedForward(policy)
  rows = [
    conditioned_forward(*batch)
    for batch in zip(
      combined.split(1),
      torch_q.split(1),
      torch_e.split(1),
      torch_mask.split(1),
      strict=True,
    )
  ]
  torch_conditioned = dict(
    zip(
      CONDITIONED_OUTPUTS,
      (torch.cat(values).numpy() for values in zip(*rows, strict=True)),
      strict=True,
    )
  )
  onnx_conditioned = outputs(
    host,
    CONDITIONED_OUTPUTS,
    observation=combined.numpy(),
    projected_ik=onnx_q.numpy(),
    elbow=onnx_e.numpy(),
    admitted=onnx_mask.numpy(),
  )
  conditioned_metrics = differences(torch_conditioned, onnx_conditioned)
  mismatch = np.flatnonzero((torch_guard.reason != onnx_guard.reason).numpy())
  evidence = args.out / "parity.npz"
  arrays = {
    "observations": observation,
    "frozen_capture_row": index,
    "torch_host_decision": torch_guard.reason.numpy(),
    "onnx_host_decision": onnx_guard.reason.numpy(),
    "torch_projected_ik": torch_q.numpy(),
    "onnx_projected_ik": onnx_q.numpy(),
    "probe_observations": probe_obs.numpy(),
    "probe_q": probe_q.numpy(),
    "probe_elbow": probe_elbow.numpy(),
    "probe_host_decision": probe.reason.numpy(),
  }
  for prefix, values in (
    ("torch", expected),
    ("onnx", actual),
    ("conditioned_torch", torch_conditioned),
    ("conditioned_onnx", onnx_conditioned),
  ):
    arrays.update({f"{prefix}_{key}": value for key, value in values.items()})
  np.savez_compressed(evidence, **arrays)
  write_json(
    args.out / "host_profile.json",
    host_profile(policy)
    | {
      "execution_mechanism": selection["mechanism"],
      "profiles_sha256": digest(args.profiles),
      "effective_position_limits": {
        "lower": bounds.lower.tolist(),
        "upper": bounds.upper.tolist(),
      },
      "projection": vars(mechanism.projection),
      "constrained_executor_sha256": frozen["executor_sha256"],
      "recovery_envelope_rad": mechanism.recovery_limit_rad,
      "nominal_stopping_constraint": mechanism.stopping_constraints,
      "pipeline": [
        "Pack observation from clocked target, measured state, and executed receipt history.",
        "Read raw IK and elbow from policy.onnx.",
        "Apply the host IKProjectionGuard with real event timing and history.",
        "Evaluate conditioned.onnx with the actual projected pose and valid admission bit.",
        "Apply tracking, brake or hold and commit the constrained executor receipt and accepted IK history.",
      ],
    },
  )
  passed = not len(mismatch) and all(
    item["passed"]
    for summary in (raw_metrics, conditioned_metrics)
    for item in summary.values()
  )
  summary = {
    "selected_model": selection["winner"],
    "checkpoint_sha256": checkpoint["sha256"],
    "selection_sha256": digest(args.selection),
    "test_cases": 0,
    "real_captured_cases": len(observation),
    "engineered_host_probes": 2,
    "capture_observation_array_sha256": fingerprint,
    "parity_sha256": digest(evidence),
    "policy_sha256": digest(normal),
    "conditioned_sha256": digest(conditioned),
    "policy_operators": operators,
    "torch_version": str(torch.__version__),
    "onnx_version": onnx.__version__,
    "onnxruntime_version": onnxruntime.__version__,
    "providers": ordinary.get_providers(),
    "unconditioned_fp32_batch_1": raw_metrics,
    "host_conditioned_fp32_batch_1": conditioned_metrics,
    "host_decisions": dict(
      Counter(IKDecision(value).name for value in torch_guard.reason.tolist())
    ),
    "host_decision_mismatch_rows": index[mismatch].tolist(),
    "probe_results": [IKDecision(value).name for value in probe.reason.tolist()],
    "passed": bool(passed),
  }
  write_json(args.out / "ONNX_VERIFICATION.json", summary)
  if not passed:
    raise ValueError(
      "Export or corrected host parity diverged; inspect ONNX_VERIFICATION.json"
    )
  print(
    f"Verified two Batch-1 graphs on {len(observation)} recorded inputs and both host probes."
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("selection", "prepared", "profiles", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  evaluate(parser.parse_args())


if __name__ == "__main__":
  main()
