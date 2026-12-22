"""Load the robot's standard URDF capsule triplets into its physical MJCF.

The URDF owns geometry; this adapter only merges cylinder/sphere unions into
native MuJoCo capsules and applies the IK self-collision pair policy.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.sensor import ContactMatch, ContactSensorCfg

MZ2603_URDF = profile.ACTIVE / "mz2603.urdf"
CAPSULE_NAMES = (
  "upper_body",
  "lower_body",
  "left_forearm",
  "left_gripper",
  "right_forearm",
  "right_gripper",
)


def _origin(node: ET.Element) -> tuple[np.ndarray, np.ndarray]:
  origin = node.find("origin")
  xyz = np.fromstring(
    origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" "
  )
  rpy = np.fromstring(
    origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" "
  )
  if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
    raise ValueError("Collision origin must contain finite xyz/rpy triples")
  return xyz, Rotation.from_euler("xyz", rpy).as_matrix()


def load_collision_capsules(spec: mujoco.MjSpec, urdf: Path = MZ2603_URDF) -> None:
  """Replace disabled source mesh colliders with six URDF-derived capsules.

  Bits: 1=external scenery, 2=torso, 4=left arm, 8=right arm.
  Only arm/torso and opposite-arm self pairs are enabled (12 pairs).
  Visuals and CAD inertias remain untouched. No runtime IK/FK is duplicated.
  """
  root = ET.parse(urdf).getroot()
  parsed = []
  seen = set()
  for link in root.findall("link"):
    nodes = {c.get("name"): c for c in link.findall("collision")}
    for name in CAPSULE_NAMES:
      names = [f"ik_{name}_{part}" for part in ("cylinder", "cap0", "cap1")]
      if not any(n in nodes for n in names):
        continue
      if not all(n in nodes for n in names) or name in seen:
        raise ValueError(f"Incomplete or duplicate capsule: {name}")
      cylinder, cap0, cap1 = [nodes.pop(n) for n in names]
      shape = cylinder.find("geometry/cylinder")
      spheres = [cap.find("geometry/sphere") for cap in (cap0, cap1)]
      if shape is None or any(s is None for s in spheres):
        raise ValueError(f"Expected cylinder plus two spheres: {name}")
      radius, length = float(shape.attrib["radius"]), float(shape.attrib["length"])
      radii = [float(s.attrib["radius"]) for s in spheres if s is not None]
      if not (
        np.isfinite([radius, length, *radii]).all() and radius > 0 and length > 0
      ):
        raise ValueError(f"Invalid capsule dimensions: {name}")
      center, rotation = _origin(cylinder)
      a, _ = _origin(cap0)
      b, _ = _origin(cap1)
      endpoints = np.array(
        [center - rotation[:, 2] * length / 2, center + rotation[:, 2] * length / 2]
      )
      if not np.allclose(radii, radius, atol=1e-10, rtol=0) or not np.allclose(
        [a, b], endpoints, atol=1e-9, rtol=0
      ):
        raise ValueError(f"Cylinder and caps must form one capsule: {name}")
      body = spec.body(link.attrib["name"])
      if body is None:
        raise ValueError(f"Unknown collision link: {link.attrib['name']}")
      parsed.append((name, body, a, b, radius))
      seen.add(name)
    if nodes:
      raise ValueError(f"Unsupported collision definitions: {list(nodes)}")
  if seen != set(CAPSULE_NAMES):
    raise ValueError(f"Missing collision capsules: {set(CAPSULE_NAMES) - seen}")
  for geom in list(spec.geoms):
    if geom.name.endswith("_collision_0"):
      spec.delete(geom)
  for name, body, a, b, radius in parsed:
    bit = 4 if name.startswith("left_") else 8 if name.startswith("right_") else 2
    color = (
      (0.95, 0.45, 0.1, 0.3)
      if bit == 4
      else (0.2, 0.8, 0.35, 0.3)
      if bit == 8
      else (0.2, 0.65, 0.95, 0.3)
    )
    body.add_geom(
      name=f"ik_{name}_collision",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[*a, *b],
      size=[radius, 0, 0],
      mass=0,
      group=2,
      contype=bit,
      conaffinity=15 ^ bit,
      rgba=color,
    )


def get_mz2603_self_collision_sensor_cfg(
  entity: str = "robot",
  name: str = "self_collision",
  history_length: int = 4,
) -> ContactSensorCfg:
  """Contact-force history compatible with tracking's self_collision_cost.

  Secondary subtree excludes terrain/objects from the self-collision reward.
  Strongest contact per capsule avoids missing a collision due to slot ordering.
  """
  if history_length < 1:
    raise ValueError("Tracking self_collision_cost requires force history")
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", pattern="ik_.*_collision", entity=entity),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity=entity),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=history_length,
  )
