"""Check the differentiable stopping, velocity and recovery bounds against R3."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import ASSET_URDF
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep


def check(study):
  torch.set_num_threads(2)
  path = Path(read(study / "protocol.json")["phase0"])
  info = read(path / "inputs.json")
  step = ConstrainedStep()
  maximum = np.zeros(3)
  counts = np.zeros(3, dtype=np.int64)
  ticks = 0
  for name, records in info["cohorts"].items():
    for row in records:
      root = path / "runs" / "A1" / name / str(row["id"])
      assert sha(root / "waveform.npz") == read(root / "done.json")["sha256"]
      with np.load(root / "waveform.npz") as f:
        out = step(
          *(
            torch.from_numpy(f[k])
            for k in ("nominal_q", "nominal_v", "selected_acceleration")
          )
        )
        assert out[3].all()
        truth = f["body_cmd"]
        error = [
          abs(x.numpy() - y).max()
          for x, y in zip(
            out[:3],
            (truth[:, :, 0], truth[:, :, 1], f["applied_acceleration"]),
            strict=True,
          )
        ]
        maximum = np.maximum(maximum, error)
        counts += np.bincount(f["constraint_flags"].ravel(), minlength=3)
        ticks += len(truth)
  print("Recorded states", ticks, counts, maximum, flush=True)
  rng = np.random.default_rng(26031215)
  lo, hi = step.lower.numpy(), step.upper.numpy()
  sign = rng.choice([-1, 1], size=(3000, 16))
  q = np.where(sign > 0, hi, lo) - sign * rng.uniform(-0.025, 0.03, sign.shape)
  v = rng.uniform(-0.6, 0.6, q.shape)
  a = rng.normal(0, 90, q.shape)
  out = step(*(torch.from_numpy(x) for x in (q, v, a)))
  error = np.zeros(3)
  flags = np.zeros(3, dtype=np.int64)
  rejected = 0
  with NativeAccelerationExecutor(
    Path(info["executor"]["path"]),
    CONFIG / "controller.yaml",
    ASSET_URDF,
    effective_limits=np.column_stack((lo, hi)),
    recovery_limit_rad=0.030,
  ) as executor:
    for j in range(len(q)):
      try:
        ref = executor.integrate(a[j], q[j], v[j], 0, sequence=j + 1)
      except (ValueError, RuntimeError):
        assert not out[3][j].all()
        rejected += 1
        continue
      assert out[3][j].all()
      flags += np.bincount(executor.last_constraint_flags, minlength=3)
      error = np.maximum(
        error,
        [
          abs(x[j].numpy() - y).max()
          for x, y in zip(
            out[:3], (ref.position, ref.velocity, ref.acceleration), strict=True
          )
        ],
      )
  print("Boundary probe", flags, error, rejected)
  result = dict(
    recorded_ticks=ticks,
    recorded_flags=counts.tolist(),
    max_abs_qva=maximum.tolist(),
    boundary_flags=flags.tolist(),
    boundary_max_abs_qva=error.tolist(),
    matched_rejections=rejected,
  )
  dump(study / "integral_checks.json", result)
  assert np.all(np.maximum(error, maximum) < np.array([1e-9, 1e-8, 1e-6]))
  assert min(flags) > 0


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  check(parser.parse_args().study)
