"""Use the standard PPO implementation with a physically scaled H50 actor."""

import torch
from rsl_rl.models import MLPModel

from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read
from mjlab.utils.torch import configure_torch_backends

from .commands import checked, h50_root
from .vecenv import TeleopVecEnv


class H50Actor(MLPModel):
  def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
    root = h50_root() / "release"
    contract = read(root / "contract.json")
    if (
      self.obs_dim != 384
      or self.obs_normalization
      or output_dim != 16
      or contract["name"] != "H50"
      or contract["dt_ns"] != 5_000_000
      or tuple(contract["joints"]) != JOINT_NAMES
    ):
      raise ValueError("Expected H50 host observations and 16 compact axes")
    net, scale = load(checked(root / "selected.pt", contract["weights"]["sha256"]))
    self.mlp = net.policy.export_model(scale["a_scale"])
    self.mlp.train(self.training)


def ppo_cfg():
  cfg = RslRlOnPolicyRunnerCfg(
    logger="tensorboard",
    upload_model=False,
    num_steps_per_env=128,
    experiment_name="mz2603_teleop",
  )
  cfg.actor.class_name = f"{__name__}:H50Actor"
  cfg.actor.distribution_cfg = dict(
    class_name="GaussianDistribution", init_std=0.15, std_type="log", learn_std=True
  )
  cfg.critic.hidden_dims = (512, 256, 128)
  cfg.algorithm.learning_rate = 1e-5
  cfg.algorithm.schedule = "fixed"
  cfg.algorithm.num_learning_epochs = 2
  cfg.algorithm.gamma = 0.995
  cfg.algorithm.clip_param = 0.1
  cfg.algorithm.max_grad_norm = 0.5
  return cfg


class TeleopRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    configure_torch_backends(allow_tf32=False)
    torch.manual_seed(train_cfg["seed"])
    super().__init__(env, train_cfg, log_dir, device)

  def learn(self, num_learning_iterations, init_at_random_ep_len=False):
    if not isinstance(self.env, TeleopVecEnv) or self.env.sampler.fixed is not None:
      raise RuntimeError("Fixed replay is inference-only")
    # Never randomize the episode timer independently from packet and receipt state.
    return super().learn(num_learning_iterations, init_at_random_ep_len=False)
