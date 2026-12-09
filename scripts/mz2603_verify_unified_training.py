"""Audit the 200 Hz reference representation, executor and response label source."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG

from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.model import (
  UnifiedPolicy,
  continuous_reference,
)
from mjlab.tasks.mz2603_distillation.unified.observation import DT, OBS_DIM, TICKS_NS, N


def errors(values):
  values = np.asarray(values, dtype=np.float64)
  if values.size == 0:
    return {"count": 0}
  return {
    "count": int(values.size),
    "mean_abs": float(np.mean(np.abs(values))),
    "rmse": float(np.sqrt(np.mean(values**2))),
    "p95_abs": float(np.quantile(np.abs(values), 0.95)),
    "max_abs": float(np.max(np.abs(values))),
  }


def reference_audit(wave, device):
  labels = reference_labels(
    wave["decision_ns"],
    wave["reference_ns"],
    wave["reference_count"],
    wave["reference_q"],
    wave["reference_v"],
  )
  q, v = labels.position, labels.velocity
  full = labels.valid.all(1)
  # Compare on axes with all four knots to avoid treating padding as targets.
  q = np.where(full[:, None], q, 0)
  v = np.where(full[:, None], v, 0)
  weight = np.maximum(1, full.sum(0)) * 4
  v_scale = np.maximum(
    np.sqrt(np.square(v.astype(np.float64)).sum((0, 1)) / weight), 0.05
  )
  q_mean = q.sum((0, 1), dtype=np.float64) / weight
  centered = np.where(full[:, None], q - q_mean, 0)
  q_scale = np.maximum(np.sqrt(np.square(centered).sum((0, 1)) / weight), 0.05)
  shape = (len(q), N, 8)
  encoded = np.zeros(shape, dtype=np.float64)
  encoded[..., 0], encoded[..., 1] = (q[:, 0] - q_mean) / q_scale, v[:, 0] / v_scale
  speed = v.astype(np.float64) / v_scale
  displacement = np.diff(q.astype(np.float64), axis=1) / (DT * v_scale)
  r = displacement - speed[:, :-1]
  u = np.diff(speed, axis=1)
  encoded[..., 2::2] = (3 * r - u).transpose(0, 2, 1)
  encoded[..., 3::2] = (u - 2 * r).transpose(0, 2, 1)
  dq, dv = continuous_reference(
    *(
      torch.as_tensor(x, device=device, dtype=torch.float32)
      for x in (encoded, q_mean, q_scale, v_scale)
    )
  )
  pos_err = (dq.cpu().numpy() - q).transpose(0, 2, 1)[full]
  vel_err = (dv.cpu().numpy() - v).transpose(0, 2, 1)[full]
  return {
    "declared_nodes": labels.declared_nodes,
    "off_grid_nodes": labels.unmatched_nodes,
    "nonfinite_nodes": labels.nonfinite_nodes,
    "reference_supervised_ticks": int(labels.supervise.sum()),
    "full_window_axis_frames": int(full.sum()),
    "q_roundtrip_rad": errors(pos_err),
    "v_roundtrip_rad_s": errors(vel_err),
    "normalized_higher_order_coefficients": errors(encoded[..., 2:][full]),
  }


def executor_audit(native, config, device):
  rng = np.random.default_rng(26031208)
  diff = DifferentiableExecutor(config)
  bound_v = diff.v_max.numpy().astype(np.float64)
  bound_a = diff.a_max.numpy().astype(np.float64)
  diff = diff.to(device=device, dtype=torch.float64)
  q = rng.uniform(-0.4, 0.4, (256, N))
  q[:, 1] = rng.uniform(0, 0.8, len(q))
  v = rng.uniform(-1, 1, q.shape) * bound_v
  v[-32:] = np.where(v[-32:] < 0, -1, 1) * (bound_v - 0.10 * DT * bound_a)
  a = rng.uniform(-2, 2, q.shape) * bound_a
  with NativeAccelerationExecutor(native, config, ASSET_URDF) as executor:
    actual = [
      executor.integrate(a[i], q[i], v[i], i * TICKS_NS, sequence=i + 1)
      for i in range(len(q))
    ]
  expected = diff(*(torch.as_tensor(x, device=device) for x in (q, v, a)))
  result = {}
  for track, value in zip(
    ("position", "velocity", "acceleration"), expected, strict=True
  ):
    measured = np.stack([getattr(row, track) for row in actual])
    result[track] = errors(measured - value.cpu().numpy())
    np.testing.assert_allclose(measured, value.cpu().numpy(), atol=1e-11, rtol=1e-11)
  return {
    "comparisons": result,
    "clipped_actions": int(np.sum(np.abs(a - expected[-1].cpu().numpy()) > 1e-9)),
    "finite_effort": bool(np.isfinite([row.effort for row in actual]).all()),
    "endpoint_clock_exact": all(
      np.all(row.endpoint_ns == (i + 1) * TICKS_NS) for i, row in enumerate(actual)
    ),
  }


def probe_audit(probe, wave):
  start = wave["reference_ns"][:, :, 0]
  period = wave["body_cmd_reference_endpoint_ns"] - start
  genuine = (wave["status"] == int(Status.TRACKING)).all(1)
  genuine &= (wave["reference_count"] == 4).all(1) & (period == TICKS_NS).all(1)
  indices = np.flatnonzero(genuine)
  indices = indices[np.linspace(0, len(indices) - 1, min(48, len(indices)), dtype=int)]
  base_error, repeat_error, smooth, clipped = [], [], 0, 0
  for ordinal, i in enumerate(indices):
    tick = SimpleNamespace(
      start_ns=start[i],
      period_ns=period[i],
      reference_stamp_ns=wave["reference_ns"][i],
      position_start=wave["nominal_start_q"][i],
      velocity_start=wave["nominal_start_v"][i],
      previous_acceleration=wave["previous_acceleration"][i],
      reference_position=wave["reference_q"][i],
      reference_velocity=wave["reference_v"][i],
      reference_count=wave["reference_count"][i],
    )
    baseline = probe.solve(tick)
    base_error.extend(baseline["acceleration"] - wave["raw_acceleration"][i])
    name = "q" if ordinal % 2 == 0 else "v"
    x = getattr(tick, "position_start" if name == "q" else "velocity_start")
    delta = np.zeros(N)
    delta[(ordinal // 2) % N] = 0.001 if name == "q" else 0.01
    plus = probe.solve(tick, **{name: x + delta})
    minus = probe.solve(tick, **{name: x - delta})
    repeated = probe.solve(tick)
    repeat_error.extend(repeated["acceleration"] - baseline["acceleration"])
    ok = np.isfinite(plus["acceleration"]) & np.isfinite(minus["acceleration"])
    constrained = (plus["active_constraints"] | minus["active_constraints"]) != 0
    smooth += int(np.sum(ok & ~constrained))
    clipped += int(np.sum(ok & constrained))
  return {
    "frames": int(len(indices)),
    "cold_minus_recorded_batch_rad_s2": errors(
      [x for x in base_error if np.isfinite(x)]
    ),
    "cold_repeat_rad_s2": errors([x for x in repeat_error if np.isfinite(x)]),
    "finite_unconstrained_perturbation_channels": smooth,
    "finite_constrained_perturbation_channels": clipped,
  }


def device_audit(device):
  torch.manual_seed(26031208)
  torch.set_float32_matmul_precision("highest")
  policy = UnifiedPolicy(
    pose_mean=torch.zeros(18),
    pose_scale=torch.ones(18),
    q_mean=torch.zeros(N),
    q_scale=torch.ones(N),
    v_scale=torch.ones(N),
    a_scale=torch.ones(N),
    q_min=-torch.ones(N),
    q_max=torch.ones(N),
    v_max=torch.ones(N),
  ).eval()
  x = torch.randn(32, OBS_DIM)
  x[:, :160].reshape(-1, 8, 20)[..., 18:] = torch.randint(0, 2, (32, 8, 2))
  with torch.inference_mode():
    cpu = policy(x)
    gpu = policy.to(device)(x.to(device))
  for a, b in zip(cpu, gpu, strict=True):
    torch.testing.assert_close(a, b.cpu(), atol=1e-5, rtol=1e-5)
  return {
    "parameters": sum(p.numel() for p in policy.parameters()),
    "device": str(device),
    "output_shapes": [list(x.shape) for x in gpu],
    "max_abs_by_output": [
      float((a - b.cpu()).abs().max()) for a, b in zip(cpu, gpu, strict=True)
    ],
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("waveforms", nargs="+", type=Path)
  parser.add_argument("--native", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  config = CONFIG / "controller.yaml"
  result = {
    "graph": device_audit(args.device),
    "executor": executor_audit(
      args.native / "libmz2603_acceleration_executor.so", config, args.device
    ),
    "episodes": {},
  }
  with NativeMpcProbe(
    args.native / "libmz2603_distillation_native.so", config, ASSET_URDF
  ) as probe:
    for path in args.waveforms:
      with np.load(path, allow_pickle=False) as store:
        wave = {k: store[k] for k in store.files}
      result["episodes"][path.parent.name] = {
        "reference": reference_audit(wave, args.device),
        "probe": probe_audit(probe, wave),
      }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("x") as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write("\n")


if __name__ == "__main__":
  main()
