"""Export and compare static Unified Policy outputs against PyTorch."""

import argparse
import hashlib
import json
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto

from mjlab.tasks.mz2603_distillation.unified.export import (
  CONTRACT,
  OUTPUT_NAMES,
  OUTPUT_SHAPES,
  export_onnx,
  host_profile,
  load_policy,
)
from mjlab.tasks.mz2603_distillation.unified.model import PARAMETER_COUNT, UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT,
  JOINT_NAMES,
  OBS_DIM,
  IKHistory,
  N,
  pack_observation,
)
from mjlab.tasks.mz2603_distillation.unified.static_runtime import (
  load_host_bounds,
  static_admission,
)


def sha256(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def synthetic_cases(seed):
  """Finite physical-unit graph inputs exercising masks and explicit history."""
  names = ("initial", "both_hands", "left_missing", "right_missing", "held_both")
  generator = torch.Generator().manual_seed(seed + 1)
  b = len(names)
  q = torch.rand(b, N, generator=generator) - 0.5
  v = 0.3 * torch.randn(b, N, generator=generator)
  a = 2.0 * torch.randn(b, N, generator=generator)
  actual_q = q[:, None] + 0.002 * torch.arange(4)[None, :, None]
  actual_v = v[:, None].expand(-1, 4, -1)
  left = (0.5, 0.25, 0.9, 1, 0, 0, 0, 1, 0)
  right = (0.5, -0.25, 0.9, 0, -1, 0, 1, 0, 0)
  fk = torch.tensor([*left, *right], dtype=q.dtype).expand(b, -1)
  targets = torch.cat((fk, torch.ones((b, 2))), dim=1)
  targets = targets[:, None, :].expand(-1, 8, -1).clone()
  targets[0, :-1, 18:] = 0
  targets[1:, :, 0] += 0.003 * torch.arange(8)[None, :]
  targets[2, -1, 18] = 0
  targets[3, -1, 19] = 0
  targets[4, -2:, 18:] = 0
  targets[4, -2:, :18] = targets[4, -3, :18]
  elbow = torch.tensor([[0.0, 1.0, 0.0, 1.0]]).expand(b, -1)
  history = IKHistory.reset(q, elbow)
  admitted = torch.tensor([False, True, True, True, False])
  for offset in [0.002, 0.004]:
    history = history.advance(q + offset, elbow, admitted, q.new_full((b,), DT))
  obs = pack_observation(
    targets,
    actual_q,
    actual_v,
    fk,
    q + 0.004,
    v,
    a,
    history,
    DT * torch.tensor([[1], [1], [1], [2], [3]], dtype=q.dtype),
  )
  return obs.numpy(), np.asarray(names)


def write_test_checkpoint(path, seed):
  """Create a labeled graph fixture without borrowing any trained state."""
  torch.manual_seed(seed)
  model = UnifiedPolicy(
    pose_mean=torch.linspace(-0.15, 0.25, 18),
    pose_scale=torch.linspace(0.3, 1.4, 18),
    q_mean=torch.linspace(-0.1, 0.1, N),
    q_scale=torch.linspace(0.5, 1.5, N),
    v_scale=torch.linspace(0.4, 2.0, N),
    a_scale=torch.linspace(10, 30, N),
    q_min=torch.full((N,), -3.0),
    q_max=torch.full((N,), 3.0),
    v_max=torch.full((N,), 6.0),
  )
  torch.save(
    {
      "policy_contract": CONTRACT,
      "joint_names": JOINT_NAMES,
      "policy_state_dict": model.state_dict(),
      "test_only": True,
      "seed": seed,
    },
    path,
  )


def verify_signature(path):
  model = onnx.load(str(path))
  onnx.checker.check_model(model, full_check=True)
  for field, names, shapes in (
    (model.graph.input, ("observation",), ((1, OBS_DIM),)),
    (model.graph.output, OUTPUT_NAMES, OUTPUT_SHAPES),
  ):
    for value, name, shape in zip(field, names, shapes, strict=True):
      tensor = value.type.tensor_type
      if (
        value.name != name
        or tensor.elem_type != TensorProto.FLOAT
        or tuple(d.dim_value for d in tensor.shape.dim) != shape
      ):
        raise ValueError(f"Unexpected static FP32 signature for {value.name}")
  return dict(sorted(Counter(node.op_type for node in model.graph.node).items()))


def compare(predicted, expected, *, atol, rtol):
  result = {}
  for name in OUTPUT_NAMES:
    actual, target = predicted[name], expected[name]
    if actual.shape != target.shape or not np.isfinite(actual).all():
      raise ValueError(f"Invalid output for {name}: {actual.shape}")
    difference = actual - target
    result[name] = {
      "max_abs": float(np.abs(difference).max()),
      "rmse": float(np.sqrt(np.mean(np.square(difference)))),
      "passed": bool(np.allclose(actual, target, atol=atol, rtol=rtol)),
    }
  return result


def pytorch_outputs(policy, observations, device, *, batch_1=False):
  policy.to(device)
  with torch.inference_mode():
    tensor = torch.as_tensor(observations, device=device)
    if batch_1:
      rows = [policy(row) for row in tensor.split(1)]
      outputs = tuple(torch.cat(values) for values in zip(*rows, strict=True))
    else:
      outputs = policy(tensor)
  return {
    name: value.cpu().numpy() for name, value in zip(OUTPUT_NAMES, outputs, strict=True)
  }


def verify(
  checkpoint,
  output,
  observations,
  names,
  *,
  test_only,
  cuda,
  evidence,
  batch_1_reference=False,
):
  ort = import_module("onnxruntime")
  policy = load_policy(checkpoint)
  model_path = output / ("test_only_policy.onnx" if test_only else "policy.onnx")
  export_onnx(policy, model_path)
  operators = verify_signature(model_path)
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  session = ort.InferenceSession(
    str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
  )
  expected = pytorch_outputs(policy, observations, "cpu", batch_1=batch_1_reference)
  rows = [
    session.run(list(OUTPUT_NAMES), {"observation": row[None]}) for row in observations
  ]
  observed = {
    name: np.concatenate(values)
    for name, values in zip(OUTPUT_NAMES, zip(*rows, strict=True), strict=True)
  }
  if any(not np.isfinite(value).all() for value in expected.values()):
    raise ValueError("Nonfinite PyTorch outputs on parity cases")
  tolerance = {"atol": 1e-5, "rtol": 1e-4}
  metrics = compare(observed, expected, **tolerance)
  profile = host_profile(policy)
  bounds = load_host_bounds(profile)
  admission = {}
  payload = dict(observations=observations, names=names)
  for prefix, arrays in (("torch", expected), ("onnx", observed)):
    payload.update({f"{prefix}_{name}": value for name, value in arrays.items()})
    admission[prefix] = static_admission(
      torch.from_numpy(observations),
      *(torch.from_numpy(arrays[name]) for name in OUTPUT_NAMES[:3]),
      bounds,
    ).numpy()
    payload[f"{prefix}_ik_admitted"] = admission[prefix]
  mismatches = admission["torch"] != admission["onnx"]
  summary = {
    "test_only": test_only,
    "policy_contract": CONTRACT,
    "parameters": PARAMETER_COUNT,
    "onnx_filename": model_path.name,
    "checkpoint_sha256": sha256(checkpoint),
    "onnx_sha256": sha256(model_path),
    "torch_version": torch.__version__,
    "onnx_version": onnx.__version__,
    "onnxruntime_version": ort.__version__,
    "providers": session.get_providers(),
    "case_names": names.tolist(),
    "operator_counts": operators,
    "tolerance": tolerance,
    "pytorch_reference_batch_1": batch_1_reference,
    "onnx_cpu": metrics,
    "host_profile": profile,
    "host_ik_admission": {
      "tested_cases": len(names),
      "torch_admitted": int(admission["torch"].sum()),
      "onnx_admitted": int(admission["onnx"].sum()),
      "mismatched_cases": names[mismatches].tolist(),
    },
  }
  if evidence is not None:
    summary["observation_evidence"] = evidence
  cuda_metrics = {}
  if cuda:
    gpu = pytorch_outputs(policy, observations, "cuda", batch_1=batch_1_reference)
    cuda_metrics = compare(gpu, expected, **tolerance)
    summary["torch_cuda"] = cuda_metrics
    payload.update({f"cuda_{name}": value for name, value in gpu.items()})
  parity_path = output / "parity.npz"
  np.savez_compressed(parity_path, **payload)
  summary["parity_sha256"] = sha256(parity_path)
  (output / "onnx_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
  if (
    any(
      not info["passed"] for suite in (metrics, cuda_metrics) for info in suite.values()
    )
    or mismatches.any()
  ):
    raise SystemExit("Export parity failed. See onnx_metrics.json.")


def recorded_cases(path, checkpoint):
  evidence = {"path": str(path.resolve()), "sha256": sha256(path)}
  with np.load(path, allow_pickle=False) as data:
    inputs = data["observations"]
    if inputs.ndim != 2:
      raise ValueError("Expected a float32 observation matrix")
    names = (
      data["names"]
      if "names" in data
      else np.asarray([f"input_{i}" for i in range(len(inputs))])
    )
    if "checkpoint_sha256" in data:
      if data["checkpoint_sha256"].item() != sha256(checkpoint):
        raise ValueError("Graph observations belong to a different E3 checkpoint")
      evidence["e3_metrics_sha256"] = str(data["e3_metrics_sha256"].item())
  if names.shape != (len(inputs),) or names.dtype.kind != "U":
    raise ValueError("Expected one text case name per observation")
  return inputs, names, evidence


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument(
    "--checkpoint", type=Path, help="Selected new-contract checkpoint"
  )
  source.add_argument("--test-only", action="store_true", help="Random graph fixture")
  parser.add_argument("--observations", type=Path, help="NPZ with float32 observations")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=2603)
  parser.add_argument("--cuda", action="store_true", help="Also check PyTorch on CUDA")
  parser.add_argument(
    "--batch-1-reference",
    action="store_true",
    help="Match the Batch-1 PyTorch and ONNX call shapes",
  )
  args = parser.parse_args()
  if args.test_only == bool(args.observations):
    parser.error("Supply --observations with --checkpoint only.")
  evidence = None
  if args.test_only:
    args.out.mkdir(parents=True)
    checkpoint = args.out / "test_only_random_checkpoint.pt"
    write_test_checkpoint(checkpoint, args.seed)
    inputs, names = synthetic_cases(args.seed)
  else:
    checkpoint = args.checkpoint
    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if meta.get("test_only"):
      raise ValueError("Random graph fixture cannot be verified as a checkpoint")
    del meta
    inputs, names, evidence = recorded_cases(args.observations, checkpoint)
  if (
    inputs.ndim != 2
    or inputs.shape[1] != OBS_DIM
    or len(inputs) == 0
    or inputs.dtype != np.float32
    or not np.isfinite(inputs).all()
  ):
    raise ValueError("Expected a non-empty finite float32 [cases,482] input matrix")
  if not args.test_only:
    args.out.mkdir(parents=True)
  verify(
    checkpoint,
    args.out,
    inputs,
    names,
    test_only=args.test_only,
    cuda=args.cuda,
    evidence=evidence,
    batch_1_reference=args.batch_1_reference,
  )


if __name__ == "__main__":
  main()
