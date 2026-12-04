"""MZ2603 teacher and student rollout environment."""

from mjlab.rl import RslRlBaseRunnerCfg
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import (
  make_mz2603_distillation_env_cfg as make_mz2603_distillation_env_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Distillation-MZ2603",
  env_cfg=make_mz2603_distillation_env_cfg(),
  play_env_cfg=make_mz2603_distillation_env_cfg(auto_reset=True),
  rl_cfg=RslRlBaseRunnerCfg(experiment_name="mz2603_distillation"),
)
