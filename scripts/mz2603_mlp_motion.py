"""Check coherent displacement rejection on frozen Train perturbations, no rollout."""

import argparse
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.response import (
  MotionResponse,
  estimate,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, sha


@torch.no_grad()
def audit(source, path):
  net, stats = load(path)
  model = net.policy.export_model(stats["a_scale"]).eval().cuda()
  cfg = estimate(source)
  probe = MotionResponse(stats, dict(**cfg, pairs=3))
  with np.load(source) as samples:
    choose = (
      (samples["feature"] == 0)
      & np.isin(samples["recording"], cfg["audit_ids"])
      & samples["mask"].all(1)
    )
    x = torch.tensor(samples["x"][choose], device="cuda")
    dq = torch.tensor(samples["delta"][choose], dtype=torch.float32, device="cuda")
    teacher = torch.tensor(
      (samples["plus"][choose] - samples["minus"][choose]) * 0.5,
      dtype=torch.float32,
      device="cuda",
    )
    q = x[:, 20:36] * probe.stats["q_scale"] + probe.stats["q_mean"]
    nominal_response = teacher

  def change(dx):
    df = probe.measured_fk(q + dx) - probe.measured_fk(q)
    xp = x.clone()
    xp[:, :18] -= df / probe.stats["pose_error"]
    xp[:, 20:36] += dx / probe.stats["q_scale"]
    xp[:, 52:70] += df / probe.stats["pose_scale"]
    return model(xp.clamp(-12, 12))

  def measures(a, b):
    a, b = a.flatten().cpu().numpy(), b.flatten().cpu().numpy()
    return dict(
      fit=float(a @ b / (a @ a)),
      corr=float(np.corrcoef(a, b)[0, 1]),
      error=float(np.linalg.norm(b - a) / np.linalg.norm(a)),
    )

  def project(d):
    return (
      (probe.measured_fk(q + 0.001 * d) - probe.measured_fk(q - 0.001 * d)) / 0.002
    ).reshape(-1, 2, 9)

  y = (change(dq) - change(-dq)) / 2
  desired = project(nominal_response)
  actual = project(y)
  return dict(
    checkpoint=sha(path),
    rows=len(x),
    audit_ids=cfg["audit_ids"],
    joint=measures(nominal_response, y),
    position=measures(desired[:, :, :3], actual[:, :, :3]),
    orientation=measures(desired[:, :, 3:], actual[:, :, 3:]),
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("models", nargs="+")
  args = p.parse_args()
  for candidate in args.models:
    name, path = candidate.split("=", 1)
    stats = audit(args.root / "freeze/perturbations.npz", path)
    print(name, stats)
    dump(args.root / "reports" / (name + "-motion.json"), stats)


if __name__ == "__main__":
  main()
