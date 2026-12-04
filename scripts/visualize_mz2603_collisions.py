"""Render the actual URDF-derived collision geoms loaded by MZ2603 get_spec."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import torch

from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=Path("reports/mz2603_collision"))
  args = parser.parse_args()
  spec = get_spec()
  spec.visual.global_.offwidth = 1000
  spec.visual.global_.offheight = 1000
  model = spec.compile()
  data = mujoco.MjData(model)
  arms = [
    [0.09, 0.18, 0.16, -1.67, -1.60, 0.17, -0.13],
    [-0.09, -0.18, -0.16, 1.67, 1.60, -0.17, -0.13],
  ]
  for side, q in zip(("L", "R"), arms, strict=True):
    for i, value in enumerate(q, 1):
      data.qpos[model.joint(f"{side}arm{i}_Joint").qposadr[0]] = value
  motors, _ = WaistKinematics("cpu").ik(torch.zeros((1, 2), dtype=torch.float64))
  for i, side in enumerate(("left", "right")):
    data.qpos[model.joint(f"tendon_motor_{side}").qposadr[0]] = motors[0, i]
  mujoco.mj_forward(model, data)
  fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
  original_groups = model.geom_group.copy()
  original_colors = model.geom_rgba.copy()
  views = [
    ("Full robot: front", 0, 0, [0, 0, 0.25], 1.35, False),
    ("Left forearm + gripper: side", 90, 0, [0.23, 0.24, 0.22], 1.0, True),
    ("Left forearm + gripper: top", 90, -89.9, [0.23, 0.24, 0.22], 1.0, True),
  ]
  with mujoco.Renderer(model, height=1000, width=1000) as renderer:
    for ax, (title, azimuth, elevation, lookat, distance, isolate) in zip(
      axes, views, strict=True
    ):
      model.geom_group[:] = original_groups
      model.geom_rgba[:] = original_colors
      for i in range(model.ngeom):
        name = model.geom(i).name
        if isolate and not (
          name.startswith(tuple(f"Larm{n:02}" for n in range(4, 9)))
          or name.startswith("ik_left_")
        ):
          model.geom_group[i] = 5
        if original_groups[i] == 1:
          model.geom_rgba[i, 3] = 1
        if name.startswith("ik_"):
          model.geom_rgba[i, 3] = 0.32
      camera = mujoco.MjvCamera()
      camera.lookat[:] = lookat
      camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
      options = mujoco.MjvOption()
      options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
      options.sitegroup[:] = 0
      options.tendongroup[:] = 0
      renderer.update_scene(data, camera=camera, scene_option=options)
      # No overlay geometry: every visible capsule belongs to the compiled model.
      ax.imshow(renderer.render())
      ax.set_title(title, fontsize=14)
      ax.axis("off")
  fig.suptitle(
    "Actual model collision geoms loaded from mz2603.urdf\nBlue: torso | Orange: left arm | Green: right arm | Original IK arm dimensions",
    fontsize=15,
  )
  args.output.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.output / "urdf_collision_loaded.png", dpi=160)
  plt.close(fig)
  records = []
  for i in range(model.ngeom):
    if not model.geom(i).name.startswith("ik_"):
      continue
    delta = data.geom_xmat[i].reshape(3, 3)[:, 2] * model.geom_size[i, 1]
    records.append(
      {
        "name": model.geom(i).name,
        "body": model.body(model.geom_bodyid[i]).name,
        "radius": float(model.geom_size[i, 0]),
        "axis_endpoints": [
          (data.geom_xpos[i] - delta).tolist(),
          (data.geom_xpos[i] + delta).tolist(),
        ],
        "contype": int(model.geom_contype[i]),
        "conaffinity": int(model.geom_conaffinity[i]),
      }
    )
  (args.output / "urdf_collision_loaded.json").write_text(
    json.dumps(
      {"arms": arms, "geoms": records, "home_contact_count": data.ncon}, indent=2
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
