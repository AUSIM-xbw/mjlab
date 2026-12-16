"""MZ2603 H50 teleoperation task. No local artifacts are read on import."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import env_cfg
from .runner import TeleopRunner, ppo_cfg
from .vecenv import TeleopVecEnv

TASK = "Mjlab-Teleop-MZ2603"
register_mjlab_task(
  task_id=TASK,
  env_cfg=env_cfg(),
  play_env_cfg=env_cfg(play=True),
  rl_cfg=ppo_cfg(),
  runner_cls=TeleopRunner,
  vecenv_cls=TeleopVecEnv,
)
