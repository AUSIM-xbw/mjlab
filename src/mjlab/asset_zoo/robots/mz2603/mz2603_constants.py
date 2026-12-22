"""MZ2603 V1.1 fixed-base asset, native motors and physical parallel waist."""

import xml.etree.ElementTree as ET
from functools import partial

import mujoco

from mjlab.actuator.actuator import TransmissionType
from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.asset_zoo.robots.mz2603.actuators import (
  WAIST_NAMES,
  GasSpringActuatorCfg,
  JointHardStopActuatorCfg,
  ParallelWaistActuatorCfg,
)
from mjlab.asset_zoo.robots.mz2603.collisions import load_collision_capsules
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.sim import MujocoCfg, SimulationCfg

MZ2603_XML = profile.ACTIVE / "scene.xml"
POLICY_JOINT_NAMES = (
  "Waist1_Joint",
  "Waist2_Joint",
  "Waist3_Joint",
  *(f"Larm{i}_Joint" for i in range(1, 8)),
  *(f"Rarm{i}_Joint" for i in range(1, 8)),
)
PUBLIC_JOINT_NAMES = (*POLICY_JOINT_NAMES, "Head1_Joint", "Head2_Joint")


def get_spec(*, hold_roll: bool = False) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(MZ2603_XML))
  # Parsed XML keys are lazy in MuJoCo 4. Materialize qpos explicitly before
  # mjlab's mocap wrapper copies/deletes keyframes, or it sees an empty pose.
  home = ET.parse(MZ2603_XML).find("keyframe/key[@name='home']")
  if home is None:
    raise ValueError("MZ2603 XML must define the home keyframe")
  home_qpos = [float(value) for value in home.attrib["qpos"].split()]
  for key in list(spec.keys):
    spec.delete(key)
  # Old viewer-only mocap meshes have no physical role and cannot be nested in
  # mjlab's movable fixed-base wrapper. The physical sites/tendons stay intact.
  for body in list(spec.bodies):
    if body.mocap:
      spec.delete(body)
  floor = spec.geom("floor")
  if floor is not None:
    spec.delete(floor)
  for light in list(spec.lights):
    spec.delete(light)
  if hold_roll:
    lock = spec.equality("zero_hold_Waist3")
    if lock is None:
      raise ValueError("MZ2603 XML must define the zero-roll constraint")
    lock.active = True
  load_collision_capsules(spec)
  spec.add_key(name="home", qpos=home_qpos)
  return spec


def get_mz2603_robot_cfg(*, hold_roll: bool = False) -> EntityCfg:
  """Fresh configuration; hidden motor joints are not exposed as action targets."""
  return EntityCfg(
    # Use the XML keyframe for defaults, resets and default-offset actions.
    init_state=EntityCfg.InitialStateCfg(joint_pos=None),
    spec_fn=partial(get_spec, hold_roll=hold_roll),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        JointHardStopActuatorCfg(
          target_names_expr=("Waist1_Joint", "[LR]arm.*_Joint", "Head.*_Joint")
        ),
        ParallelWaistActuatorCfg(target_names_expr=WAIST_NAMES),
        GasSpringActuatorCfg(
          target_names_expr=("tendon_gas_left", "tendon_gas_right"),
          transmission_type=TransmissionType.TENDON,
        ),
      )
    ),
  )


def get_mz2603_sim_cfg() -> SimulationCfg:
  """Source physics settings; policy decimation remains a task choice (usually 20)."""
  return SimulationCfg(
    mujoco=MujocoCfg(timestep=0.001, integrator="discrete", iterations=80)
  )
