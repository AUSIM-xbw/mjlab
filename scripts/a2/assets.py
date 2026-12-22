"""Materialise a new plant and a separate 200 Hz teacher. Never write to P1."""

import hashlib
import json
import os
from pathlib import Path

import torch
import yaml

from mjlab.asset_zoo.robots.mz2603 import kinematics, profile
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES


def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
  z = Path(os.environ["Z"])
  p = z / "assets/P2"
  p.mkdir(parents=True, exist_ok=True)
  src = z / "source"
  files = profile.definitions()
  for name, data in files.items():
    a = Path(os.environ["U"]) / "assets/P1" / name
    assert a.read_bytes() == data
    if name.startswith("source_"):
      urdf = src / "robot_urdf/robot_description.urdf"
      assert (
        data.replace(
          b'lower="-1.047" upper="1.047"', b'lower="-1.04719755" upper="1.04719755"'
        )
        == urdf.read_bytes()
      )
      (p / f"source_{sha(urdf)}.urdf").write_bytes(urdf.read_bytes())
    elif name == "mz2603.urdf":
      (p / name).write_bytes(
        data.replace(
          b'lower="-1.047" upper="1.047"', b'lower="-1.04719755" upper="1.04719755"'
        )
      )
    elif name == "scene.xml":
      (p / name).write_bytes(
        data.replace(
          b'range="-1.047 1.047"', b'range="-1.04719755 1.04719755"'
        ).replace(b'range="0 0.8"', b'range="-0.01 0.85"')
      )
  if not (p / "meshes").exists():
    (p / "meshes").symlink_to(profile.P0 / "meshes")
  ik = src / "mq02_kinematics" / profile.IK.name
  (p / ik.name).write_text(
    ik.read_text().replace("main_loop_rate_hz: 50.0", "main_loop_rate_hz: 200.0")
  )
  ctl = src / "controller/controller.yaml"
  c = ctl.read_text().replace(
    "dynamics_mode: full_dynamics", "dynamics_mode: target_feedforward"
  )
  for k in ["input", "prediction"]:
    c = c.replace(k + "_period_sec: 0.02", k + "_period_sec: 0.005", 1)
  (p / ctl.name).write_text(c)
  m = yaml.safe_load(c)["/**"]["ros__parameters"]["trajectory_mpc"]
  timing = m["common"]["timing"] | m["teleop"]["timing"]
  assert all(
    timing[k + "_period_sec"] == 0.005 for k in ["control", "input", "prediction"]
  )
  joints = {
    k: m["common"]["joints"][k] | m["teleop"].get("joints", {}).get(k, {})
    for k in JOINT_NAMES
  }
  assert [k for k, x in joints.items() if x["stopping_distance_enabled"]] == [
    "Larm4_Joint",
    "Rarm4_Joint",
  ]
  g = json.loads((profile.P0 / "geometry.json").read_text())
  g["pitch"]["limits"] = [-0.01, 0.85]
  kinematics.GEOMETRY = p / "geometry.json"
  kinematics.GEOMETRY.write_text(json.dumps(g, indent=2))
  k = kinematics.WaistKinematics("cpu")
  q = torch.zeros((100001, 2), dtype=torch.float64)
  q[:, 0] = torch.linspace(-0.008 / 0.89, 0.85, len(q), dtype=q.dtype)
  motor, ok = k.ik(q, check_limits=True)
  info = dict(
    timing=timing,
    joints=joints,
    teacher_mode="target_feedforward",
    spring="target",
    velocity_mapping=False,
    plant_pitch=[-0.01, 0.85],
    effective_pitch=[q[0, 0].item(), 0.85],
    motor_limits=[k.motor_lower.tolist(), k.motor_upper.tolist()],
    sampled_motor=[motor.amin(0).tolist(), motor.amax(0).tolist()],
    points=len(q),
    valid=int(ok.sum()),
  )
  print(info["sampled_motor"], info["motor_limits"], info["valid"])
  assert ok.all()
  (z / "review/plant.json").write_text(json.dumps(info, indent=2))
  (p / "sha.json").write_text(
    json.dumps(
      {
        f.name: sha(f)
        for f in sorted(p.glob("*"))
        if f.is_file() and f.name != "sha.json"
      },
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
