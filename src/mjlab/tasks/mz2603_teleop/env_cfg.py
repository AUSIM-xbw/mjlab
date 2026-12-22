from dataclasses import dataclass, field

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg

from .rewards import WAIST_EFFORT_SCALE_NM, Weights


@dataclass(kw_only=True)
class TeleopCfg(ManagerBasedRlEnvCfg):
  weights: Weights = field(default_factory=Weights)
  b0_track: bool = False
  t03_recipe: str | None = None
  recording_order: str | None = None
  executor_threads: int = 12
  train_reacquire: bool = False
  train_pauses: bool = False
  paired_exploration: bool = False
  path_age_ticks: int = 7
  yaw_scale_nm: float = WAIST_EFFORT_SCALE_NM
  initial_perturb_probability: float = 0.0


def env_cfg(play=False):
  # The wrapper supplies lane-specific recording initial states at reset.
  base = make_mz2603_distillation_env_cfg([[]], [[]])
  base.scene.num_envs = 1 if play else 64
  base.episode_length_s = 1e9 if play else 400.0
  # The physical Actor observation is raw robot feedback. The adapter adds
  # arrived commands, executed history and normalization. No noise term is set.
  actor = base.observations.pop("feedback")
  actor.enable_corruption = not play
  base.observations["actor"] = actor
  base.events["episode_initial_state"].params = {"q": None, "v": None}
  return TeleopCfg(**vars(base))
