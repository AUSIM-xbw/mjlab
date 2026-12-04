"""Optional task-facing adapters; physics does not sample DR or calculate rewards."""

from dataclasses import replace
from typing import Literal

import torch

from mjlab.asset_zoo.robots.mz2603.actuators import GasSpringActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.envs.mdp.dr._types import resolve_distribution, resolve_operation
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

_NATIVE_MOTORS = SceneEntityCfg("robot", actuator_names=["motor_.*", "tendon_motor_.*"])


@requires_model_fields("actuator_biasprm")
def native_pid_gains(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float] = (0.9, 1.1),
  kd_range: tuple[float, float] = (0.9, 1.1),
  asset_cfg: SceneEntityCfg = _NATIVE_MOTORS,
  distribution: str = "uniform",
) -> None:
  """Scale nominal native PID gains, independently per selected motor/environment.

  Native PID uses positive biasprm[1:3], unlike position actuators' negative
  coefficients. Select physical actuator names, not control-channel indices.
  ``distribution`` follows mjlab's DR distributions, including ``gaussian``.
  """
  selected = replace(asset_cfg)
  selected.resolve(env.scene)
  _randomize_model_field(
    env,
    env_ids,
    "actuator_biasprm",
    entity_type="actuator",
    ranges={1: kp_range, 2: kd_range},
    axes=[1, 2],
    operation="scale",
    distribution=distribution,
    asset_cfg=selected,
  )


def gas_springs(
  env: ManagerBasedRlEnv, entity_name: str = "robot"
) -> GasSpringActuator:
  """Access physical parameter buffers from a task EventTerm."""
  return next(
    a for a in env.scene[entity_name].actuators if isinstance(a, GasSpringActuator)
  )


def gas_spring_force(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float] = (0.9, 1.1),
  operation: Literal["scale", "add", "abs"] = "scale",
  distribution: str = "uniform",
  shared_between_struts: bool = True,
  force_bounds_n: tuple[float, float] = (0.0, float("inf")),
  entity_name: str = "robot",
) -> None:
  """Task EventTerm for physical spring torque DR via axial force.

  With shared scaling, the full spring generalized torque is scaled by the same
  factor at a given pose. Independent draws model left/right spring mismatch.
  ``ranges`` means (mean, std) for gaussian, otherwise (low, high). Scale/add
  always use the nominal configured force, so repeated resets do not accumulate.
  Negative gaussian draws are clipped by ``force_bounds_n`` (not resampled).
  Sampling only happens when this EventTerm is called; compute/reset never sample.
  """
  if not (0 <= force_bounds_n[0] <= force_bounds_n[1]):
    raise ValueError("Spring force bounds must satisfy 0 <= low <= high")
  spring = gas_springs(env, entity_name)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  nominal = torch.full_like(spring.force_n[env_ids], spring.cfg.force_n)
  columns = 1 if shared_between_struts else nominal.shape[1]
  samples = resolve_distribution(distribution).sample(
    torch.tensor(ranges[0], device=env.device),
    torch.tensor(ranges[1], device=env.device),
    (len(env_ids), columns),
    env.device,
  )
  force = resolve_operation(operation).combine(nominal, samples)
  spring.set_parameters(env_ids, force_n=force.clamp(*force_bounds_n))
