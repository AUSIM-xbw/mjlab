"""Train-only self-contact clearance loss inputs from actual Teacher contact onsets.

Estimate separation in redundant joint directions at the measured pose. No
collision distance or Jacobian is used by the deployed MLP. These local
approximations are not new Teacher actions or physical performance evidence.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.commands import FRAME_BODIES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import stats
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.response import (
  displacement_response,
  estimate,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def rig(grippers=False):
  model = get_spec(hold_roll=True).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  pairs = [
    (
      model.geom(f"ik_{side}_forearm_collision").id,
      model.geom(f"ik_{segment}_body_collision").id,
    )
    for side in ("left", "right")
    for segment in ("upper", "lower")
  ]
  if grippers:
    pairs = [
      (
        model.geom("ik_left_gripper_collision").id,
        model.geom("ik_right_gripper_collision").id,
      )
    ]
  return SimpleNamespace(
    grippers=grippers,
    m=model,
    d=data,
    pairs=pairs,
    hand=[model.body(h).id for h in FRAME_BODIES[1:3]],
    positions=[model.joint(name).qposadr[0] for name in JOINT_NAMES],
    velocities=[model.joint(name).dofadr[0] for name in JOINT_NAMES],
  )


def direction(ctx, q, check, *, reach=0.009):
  m, d = ctx.m, ctx.d
  d.qpos[ctx.positions] = q
  mujoco.mj_fwdPosition(m, d)
  cutoff = max(0.03, reach + 0.001)
  distances = [mujoco.mj_geomDistance(m, d, *pair, cutoff, None) for pair in ctx.pairs]
  pair = int(np.argmin(distances))
  distance = distances[pair]
  if abs(distance) > reach or abs(distance) < 1e-7:
    return None
  geom = ctx.pairs[pair]
  seg = np.empty(6)
  mujoco.mj_geomDistance(m, d, *geom, cutoff, seg)
  first, second = seg.reshape(2, 3)
  normal = (second - first) / distance

  def jacobian(body, point):
    j = np.empty((6, m.nv))
    mujoco.mj_jac(m, d, j[:3], j[3:], point, body)
    return j[:, ctx.velocities]

  gradient = normal @ (
    jacobian(m.geom_bodyid[geom[1]], second)[:3]
    - jacobian(m.geom_bodyid[geom[0]], first)[:3]
  )
  task = np.concatenate([jacobian(body, d.xpos[body]) for body in ctx.hand])
  # A gripper-to-gripper displacement cannot keep both wrist positions
  # fixed. Preserve both rotations and the translational midpoint, allowing
  # only relative motion parallel to the measured contact normal.
  if ctx.grippers:
    tangent = np.linalg.svd(normal[None], full_matrices=True)[2][1:]
    task = np.concatenate(
      (task[3:6], task[9:12], task[:3] + task[6:9], tangent @ (task[6:9] - task[:3]))
    )
  basis = np.linalg.svd(task, full_matrices=True)[2][len(task) :]
  move = basis.T @ (basis @ gradient)
  strength = np.linalg.norm(move)
  if strength < 0.008:
    return None
  move /= strength
  error = None
  if check:
    samples = []
    for sign in (1.0, -1.0):
      d.qpos[ctx.positions] = q + sign * move * 1.0e-6
      mujoco.mj_fwdPosition(m, d)
      samples.append(mujoco.mj_geomDistance(m, d, *geom, cutoff, None))
    error = abs((samples[0] - samples[1]) / 2.0e-6 - strength)
    if error > 1.0e-4:
      raise ValueError(("inconsistent capsule derivative", strength, error))
  if np.max(abs(task @ move)) > 1e-8:
    raise ValueError("Projection error")
  return pair, move, strength, error, distance


def nearby_times(ctx, src, info):
  """Use sparse center lines for culling only. Final distances use MuJoCo."""
  stride = 10
  poses = (
    src[::stride, 52:70].astype("d") * info["pose_scale"] + info["pose_mean"]
  ).reshape(-1, 2, 9)
  p, x, y = np.split(poses, 3, axis=2)
  z = np.cross(x, y)
  # Both MZ2603 gripper capsules extend backwards along local z.
  assert np.allclose(ctx.m.geom_size[list(ctx.pairs[0]), :2], [0.04, 0.09])
  points = (
    p[:, :, None, :]
    - z[:, :, None, :] * np.linspace(0.034, 0.214, 5)[None, None, :, None]
  )
  diffs = points[:, 0, :, None, :] - points[:, 1, None, :, :]
  d2 = np.square(diffs).sum(-1).min(axis=(1, 2))
  return np.flatnonzero(d2 < 0.150**2) * stride


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("stage", type=Path)
  parser.add_argument("--grippers", action="store_true")
  parser.add_argument("--nearby", action="store_true")
  args = parser.parse_args()
  if args.nearby:
    args.grippers = True
  root = args.root
  rows = read(root / "freeze/compact_all.json")
  verify(rows, root)
  info = stats(root)
  ctx = rig(args.grippers)
  slopes = estimate(root / "freeze/perturbations.npz")["slopes"]
  offsets = (6, 10, 14, 18, 22, 26, 32) if args.grippers else (12, 18, 24, 32, 40, 50)
  if args.nearby:
    offsets = (6, 12, 18, 24)
  effect = {k: displacement_response(slopes, k) for k in offsets}
  labels = []
  checks = []
  seen = 0
  for row in rows:
    if not args.grippers and not row["contacts"]:
      continue
    path = args.stage / f"{row['id']}.npy"
    if sha(path) != row["compact_sha256"]:
      raise ValueError("Shard mismatch")
    src = np.load(path)
    risk = src[:, 566] > (0.05 if args.grippers else 1.0)
    onsets = np.flatnonzero(risk & ~np.r_[False, risk[:-1]])
    if args.nearby:
      onsets = nearby_times(ctx, src, info)
    seen += len(onsets)
    for t in onsets:
      pose = src[t, 20:36].astype("d") * info["q_scale"] + info["q_mean"]
      result = direction(
        ctx, pose, len(checks) < 512, reach=0.050 if args.nearby else 0.009
      )
      if result is None:
        continue
      pair, move, strength, error, distance = result
      if error is not None:
        checks.append(error)
      margin = min(0.006, 0.0025 + 0.0005 * float(src[t : t + 8, 566].max()))
      for k in offsets:
        tick = int(t) - k
        if (
          tick < 0
          or src[tick : t + 1, 564:566].any()
          or not (src[tick, 568:570] == 255).all()
        ):
          continue
        rate = np.clip(margin / (strength * effect[k]), 0.6, 4.0)
        if args.grippers:
          rate = np.clip(margin / (strength * effect[k]), 0.4, 2.5)
        if args.nearby:
          rate = np.clip(
            (0.004 - 0.06 * max(0, distance)) / (strength * effect[k]), 0.18, 1.8
          )
        labels.append(
          (
            row["id"],
            tick,
            int(t),
            pair,
            move,
            strength,
            rate,
            src[tick, :384],
            src[tick, 384:400],
          )
        )
    report_every = 50000 if args.nearby else 2000
    if seen // report_every != (seen - len(onsets)) // report_every:
      print("onsets", seen, "entries", len(labels))
  cols = (
    "recording",
    "tick",
    "contact_tick",
    "pair",
    "direction",
    "sensitivity",
    "rate",
    "x",
    "action",
  )
  values = {
    k: np.array(v) for k, v in zip(cols, zip(*labels, strict=True), strict=True)
  }
  path = root / "freeze" / ("hands.npz" if args.grippers else "clearance.npz")
  if args.nearby:
    path = root / "freeze/nearby.npz"
  with path.open("xb") as output:
    np.savez(
      output,
      recording=values["recording"],
      tick=values["tick"],
      contact_tick=values["contact_tick"],
      pair=values["pair"],
      direction=values["direction"],
      sensitivity=values["sensitivity"],
      rate=values["rate"],
      x=values["x"],
      action=values["action"],
    )
  note = dict(
    source="Train Teacher measured contact onsets, auxiliary local linearization only",
    sha256=sha(path),
    train_manifest=sha(root / "freeze/compact_all.json"),
    contact_onsets=seen,
    examples=len(labels),
    checked=len(checks),
    max_derivative_error=float(max(checks)),
    unique=len(np.unique(values["recording"])),
    pairs=np.bincount(values["pair"], minlength=4).tolist(),
    sensitivity=np.percentile(values["sensitivity"], [5, 50, 95]).tolist(),
    rate=np.percentile(values["rate"], [5, 50, 95]).tolist(),
  )
  if args.grippers:
    note.update(
      source="Train gripper proximity at contact onsets, relative motion only",
      offsets=list(offsets),
      trigger_mm=0.05,
    )
  if args.nearby:
    note.update(
      source="Train gripper approach, separation up to 50 mm", stride=10, limit_mm=50
    )
    note["candidates"] = note.pop("contact_onsets")
    note.pop("trigger_mm")
  dump(path.with_suffix(".json"), note)
  print(note)


if __name__ == "__main__":
  main()
