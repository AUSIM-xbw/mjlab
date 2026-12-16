"""Instrumented native RSL-RL PPO. Every run starts from the released H50."""

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mz2603_rl_phase0 import fingerprints, metadata
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import check_nan

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop import TASK, TeleopRunner, TeleopVecEnv, b0, ppo_cfg
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root
from mjlab.tasks.mz2603_teleop.env_cfg import TeleopCfg
from mjlab.tasks.mz2603_teleop.native import reacquire_dir
from mjlab.tasks.mz2603_teleop.paired import (
  PostureActor,
  TargetHistoryActor,
  TemporalActor,
  WaistActor,
  exploration_scale,
  paired_advantage,
  tied_actor,
)
from mjlab.tasks.mz2603_teleop.rewards import (
  ARM_JERK_SCALE,
  ARM_VELOCITY_SCALE,
  EXTRA_TERMS,
  PITCH_BAND_RAD,
  REACH_BAND_M,
  REACH_SCALE_M,
  SLOW_SPEED_M_S,
  STOPPING_SCALE_M,
  STOPPING_SPEED_M_S,
  STOPPING_TIME_S,
  VELOCITY_ERROR_M_S,
  VELOCITY_LAG,
  WAIST_CHANNELS,
  WAIST_EFFORT_SCALE_NM,
  WAIST_JERK_SCALE,
  WAIST_VELOCITY_SCALE,
)
from mjlab.tasks.registry import load_env_cfg


def log(folder, record):
  with (folder / "metrics.jsonl").open("a") as f:
    print(json.dumps(record, allow_nan=False), file=f)
  print(
    {
      k: round(v, 6) if isinstance(v, float) else v
      for k, v in record.items()
      if k
      in (
        "step",
        "kl",
        "clip",
        "anchor_rms",
        "position_mm",
        "reward",
        "acceleration_mismatch_penalty",
        "waist_effort_penalty",
        "low_pitch_penalty",
        "state_jerk_penalty",
        "path_fidelity_penalty",
        "pitch_below_fraction",
        "policy_mismatch_ticks",
        "surrogate",
        "value",
        "guard",
        "failed",
        "elapsed",
      )
    }
  )


def norm(grads):
  return torch.linalg.vector_norm(
    torch.stack([v.detach().norm() for v in grads if v is not None])
  )


def parameter_manifest(actor):
  """Record trainable weights and prove that the frozen ones stay unchanged."""
  result = {}
  for key, p in actor.named_parameters():
    result[key] = dict(
      shape=list(p.shape),
      trainable=p.requires_grad,
      count=p.numel(),
      initial_sha256=hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest(),
    )
  return result


def attach(alg, record):
  for name, net in (("actor", alg.actor), ("critic", alg.critic)):
    params = tuple(p for p in net.parameters() if p.requires_grad)

    def hook(grads, key=name):
      record[key].append(norm(grads))

    torch.autograd.graph.register_multi_grad_hook(params, hook)

  def before(opt, args, kwargs):
    for name, net in (("actor", alg.actor), ("critic", alg.critic)):
      record[name + "_clipped"].append(norm([p.grad for p in net.parameters()]))

  alg.optimizer.register_step_pre_hook(before)


@torch.inference_mode()
def collect(env, runner, obs, *, advantage="gae", decay=0.96):
  alg = runner.alg
  pts = []
  events = []
  reacquired = 0
  disturbed = []
  protection_differences = []
  for k in range(runner.cfg["num_steps_per_env"]):
    if env.paired:
      if not np.array_equal(env.steps[::2], env.steps[1::2]):
        raise ValueError("Paired episode clocks differ")
      # A host can reseed from its *own* FK after a gap. This is an outcome
      # of independent physical exploration, not a change to the source data.
      for j in 2 * np.flatnonzero(env.host[::2, 3] != env.host[1::2, 3]):
        protection_differences.append(
          dict(
            k=k,
            first_lane=int(j),
            recording=env.sampler.active[j].row["id"],
            tick=int(env.steps[j]),
            host=env.host[j : j + 2].tolist(),
          )
        )
    a = alg.act(obs)
    obs, rew, done, extras = env.step(a)
    check_nan(obs, rew, done)
    alg.process_env_step(obs, rew, done, extras)
    tr = env.last
    reacquired += int((tr.host[:, 1] == 7).sum())
    pts.append(
      (
        tr.reward,
        tr.position,
        tr.rotation,
        tr.valid,
        tr.host[:, 3],
        (tr.flags != 0).any(1),
        tr.failed,
        tr.receipt[:, 3].astype(np.float32),
        tr.acceleration_mse,
        tr.terms,
        tr.waist_effort_nm,
        tr.state[:, 1],
        tr.receipt[:, 0, 1],
      )
    )
    if "log" in extras:
      for j in np.flatnonzero(done.cpu().numpy()):
        events.append([k, int(j), env.sampler.active[j].row["id"]])
        if env.perturbed[j]:
          disturbed.append(events[-1])
  alg.compute_returns(obs)
  (
    reward,
    pos,
    rot,
    valid,
    guard,
    limit,
    failed,
    applied,
    mismatch,
    terms,
    waist,
    pitch,
    pitch_cmd,
  ) = (np.stack(x) for x in zip(*pts, strict=True))
  st = alg.storage
  diagnostics = {}
  if advantage.startswith("paired"):
    if not env.paired:
      raise ValueError("Paired advantage needs matched Train recordings")
    signal = paired_advantage(
      torch.as_tensor(reward, device=env.device),
      st.dones.squeeze(-1),
      decay,
      center=advantage == "paired_center",
      cross_fit=advantage == "paired_cross",
      diagnostics=diagnostics,
    )
    sigma = signal.std()
    if not torch.isfinite(sigma) or sigma < 1e-8:
      raise ValueError("Insufficient independent exploration")
    scaled = signal / sigma
    st.advantages.copy_(scaled.clamp(-8, 8).unsqueeze(-1))
    noise = st.actions - st.distribution_params[0]
    diagnostics.update(
      paired_difference_rms=float(
        np.square(reward[:, ::2] - reward[:, 1::2]).mean() ** 0.5
      ),
      paired_advantage_std=sigma.item(),
      paired_outlier_fraction=(scaled.abs() > 8).float().mean().item(),
      paired_noise_product=float(
        (noise[:, ::2] * noise[:, 1::2]).mean() / noise.square().mean()
      ),
    )
  for value in (st.advantages, st.returns, st.values, st.actions_log_prob):
    if not torch.isfinite(value).all():
      raise FloatingPointError("Nonfinite PPO storage")
  data = dict(
    **diagnostics,
    protection_differences=protection_differences,
    reward=float(reward.mean()),
    reacquired=reacquired,
    perturbed_resets=disturbed,
    reward_terms=dict(zip(EXTRA_TERMS, terms.mean((0, 1)).tolist(), strict=True)),
    path_fidelity_penalty=float(
      -env.weights.path_fidelity * terms[..., EXTRA_TERMS.index("path_fidelity")].mean()
    ),
    state_jerk_penalty=float(
      -env.weights.state_jerk * terms[..., EXTRA_TERMS.index("state_jerk")].mean()
    ),
    velocity_bend_penalty=float(
      -env.weights.velocity_bend * terms[..., EXTRA_TERMS.index("velocity_bend")].mean()
    ),
    radial_margin_penalty=float(
      -env.weights.radial_margin * terms[..., EXTRA_TERMS.index("radial_margin")].mean()
    ),
    slow_tracking_penalty=float(
      -env.weights.slow_tracking * terms[..., EXTRA_TERMS.index("slow_tracking")].mean()
    ),
    stopping_error_penalty=float(
      -env.weights.stopping_error
      * terms[..., EXTRA_TERMS.index("stopping_error")].mean()
    ),
    low_pitch_penalty=float(
      -env.weights.low_pitch * terms[..., EXTRA_TERMS.index("low_pitch")].mean()
    ),
    waist_effort_penalty=float(
      -env.weights.waist_effort * terms[..., EXTRA_TERMS.index("waist_effort")].mean()
    ),
    waist_rms_nm=dict(
      zip(
        WAIST_CHANNELS,
        np.sqrt(np.square(waist.astype(float)).mean((0, 1))).tolist(),
        strict=True,
      )
    ),
    waist_mean_abs_nm=dict(
      zip(WAIST_CHANNELS, np.abs(waist).mean((0, 1), dtype=float).tolist(), strict=True)
    ),
    pitch_below_fraction=float((pitch < PITCH_BAND_RAD).mean()),
    pitch_cmd_below_fraction=float((pitch_cmd < PITCH_BAND_RAD).mean()),
    position_mm=float(1000 * pos[valid].mean()),
    p95_mm=float(1000 * np.percentile(pos[valid], 95)),
    angle_deg=float(np.degrees(rot[valid].mean())),
    guard=int(guard.sum()),
    limited=int(limit.sum()),
    policy_mismatch_ticks=int(np.count_nonzero((guard == 0) & (mismatch > 0))),
    guard_mismatch_ticks=int(np.count_nonzero((guard != 0) & (mismatch > 0))),
    acceleration_mismatch_penalty=float(
      env.weights.acceleration_mismatch * mismatch.mean()
    ),
    policy_acceleration_mse=float(mismatch[guard == 0].mean())
    if (guard == 0).any()
    else None,
    guard_acceleration_mse=float(mismatch[guard != 0].mean())
    if (guard != 0).any()
    else None,
    failed=int(failed.sum()),
    resets=events,
    apply_rms=float(np.mean(applied**2) ** 0.5),
    samples=int(guard.size),
    valid_hands=int(valid.sum()),
    return_mean=st.returns.mean().item(),
    value_mean=st.values.mean().item(),
  )
  return obs, data, guard


@torch.no_grad()
def drift(alg, anchor):
  st = alg.storage
  ob = st.observations.flatten(0, 1)
  # Evaluate exactly the states sampled before this update, without fresh noise.
  x = ob["actor"]
  pred = torch.cat([alg.actor.mlp(part) for part in x.split(8192)])
  ref = torch.cat([anchor(part) for part in x.split(8192)])
  old, std = [p.flatten(0, 1) for p in st.distribution_params]
  actions = st.actions.flatten(0, 1)
  alg.actor.distribution.update(pred)
  newstd = alg.actor.output_std
  kl = (
    torch.log(newstd / std)
    + (std.square() + (old - pred).square()) / (2 * newstd.square())
    - 0.5
  ).sum(1)
  diff = alg.actor.get_output_log_prob(actions) - st.actions_log_prob.flatten()
  return dict(
    kl=float(kl.mean()),
    kl_p95=float(torch.quantile(kl, 0.95)),
    clip=float(((diff.exp() - 1).abs() > alg.clip_param).float().mean()),
    anchor_rms=float((pred - ref).square().mean().sqrt()),
    change_rms=float((pred - old).square().mean().sqrt()),
    std=float(newstd.mean()),
  )


def run(args):
  if args.history_only and args.tied:
    raise ValueError("Choose either history-only or shared-weight adaptation")
  if args.tied_profile != "baseline" and not args.tied:
    raise ValueError("--tied-profile requires --tied")
  cfg = load_env_cfg(TASK)
  if not isinstance(cfg, TeleopCfg):
    raise TypeError("The teleoperation task configuration is required")
  cfg.path_age_ticks = args.path_age_ticks
  if not np.isfinite(args.yaw_scale_nm) or args.yaw_scale_nm <= 0:
    raise ValueError("Yaw reward scale must be positive and finite")
  cfg.yaw_scale_nm = args.yaw_scale_nm
  for name in ("constraint", "delta_a"):
    weight = getattr(args, name + "_weight")
    if weight is not None:
      if not np.isfinite(weight) or weight < 0:
        raise ValueError(f"Invalid {name} weight")
      setattr(cfg.weights, name, weight)
  for name in (
    "waist_effort",
    "low_pitch",
    "state_jerk",
    "path_fidelity",
    "velocity_bend",
    "radial_margin",
    "slow_tracking",
    "stopping_error",
  ):
    weight = getattr(args, name + "_weight")
    if not np.isfinite(weight) or weight < 0:
      raise ValueError(f"{name} weight must be finite and nonnegative")
    if weight and name not in args.terms:
      raise ValueError(f"Include {name} in --terms to enable its weight")
    setattr(cfg.weights, name, weight)
  if args.acceleration_mismatch_weight is not None:
    weight = args.acceleration_mismatch_weight
    if not np.isfinite(weight) or weight < 0:
      raise ValueError("Acceleration mismatch weight must be finite and nonnegative")
    cfg.weights.acceleration_mismatch = weight
  for name in EXTRA_TERMS:
    if name not in args.terms:
      setattr(cfg.weights, name, 0.0)
  if getattr(args, "reward_recipe", None):
    # A named frozen recipe takes precedence over legacy flags and defaults.
    cfg.weights = b0.weights()
    cfg.yaw_scale_nm = b0.YAW_SCALE_NM
  if getattr(args, "export_reward_only", False):
    if not args.reward_recipe:
      raise ValueError("Select --reward-recipe B0 or K00")
    with args.dest.open("x") as stream:
      json.dump(b0.recipe(), stream, indent=2)
    return
  folder = args.dest.resolve()
  folder.mkdir(parents=True, exist_ok=False)
  cfg.scene.num_envs = args.envs
  cfg.seed = args.seed
  cfg.train_reacquire = args.train_reacquire
  cfg.train_pauses = args.train_pauses
  cfg.paired_exploration = args.paired or args.advantage.startswith("paired")
  cfg.initial_perturb_probability = args.perturb_probability
  agent = ppo_cfg()
  agent.seed = args.seed
  agent.algorithm.learning_rate = args.lr
  agent.algorithm.num_learning_epochs = args.epochs
  agent.actor.distribution_cfg["init_std"] = args.std
  agent.algorithm.entropy_coef = args.entropy
  agent.num_steps_per_env = args.steps
  agent.max_iterations = args.iterations
  config = dict(
    metadata(),
    ppo=asdict(agent),
    options={**vars(args), "dest": str(folder)},
    rewards=asdict(cfg.weights),
    state_jerk_scales=dict(waist=WAIST_JERK_SCALE, arm=ARM_JERK_SCALE),
    radial_margin=dict(band_m=REACH_BAND_M, scale_m=REACH_SCALE_M),
    slow_tracking=dict(speed_m_s=SLOW_SPEED_M_S, error_m_s=VELOCITY_ERROR_M_S),
    stopping_error=dict(
      braking_time_s=STOPPING_TIME_S,
      speed_m_s=STOPPING_SPEED_M_S,
      scale_m=STOPPING_SCALE_M,
    ),
    velocity_bend=dict(
      lag_ticks=VELOCITY_LAG,
      waist_rad_s=WAIST_VELOCITY_SCALE,
      arm_rad_s=ARM_VELOCITY_SCALE,
    ),
    feedback_scales_nm=dict(yaw=cfg.yaw_scale_nm, pitch=WAIST_EFFORT_SCALE_NM),
    source=sha(__file__),
    train_observer_sha256=sha(reacquire_dir() / "observer.so")
    if args.train_reacquire
    else None,
  )
  std = None
  if args.scaled_std:
    bundle = h50_root() / "release"
    digest = read(bundle / "contract.json")["files"]["normalization.npz"]
    with np.load(checked(bundle / "normalization.npz", digest)) as scale:
      std = exploration_scale(torch.from_numpy(scale["a_scale"]), args.std)
    config["exploration"] = dict(
      initial_std=std.tolist(), normalization_sha256=digest, rms=args.std
    )
  dump(folder / "config.json", config)
  env = TeleopVecEnv(ManagerBasedRlEnv(cfg, device="cuda:0"))
  try:
    runner = TeleopRunner(env, asdict(agent), device="cuda:0")
    alg = runner.alg
    if std is not None:
      distribution = alg.actor.distribution
      if (
        not isinstance(distribution, GaussianDistribution)
        or distribution.std_type != "log"
      ):
        raise TypeError("Expected the Gaussian actor with a log std parameter")
      param = distribution.log_std_param
      target = std.to(param)
      if (
        (target < distribution.std_range[0]) | (target > distribution.std_range[1])
      ).any():
        raise ValueError("Per-axis exploration exceeds RSL-RL variance range")
      with torch.no_grad():
        param.copy_(target.log())
    anchor = copy.deepcopy(alg.actor.mlp).eval().requires_grad_(False)
    tied = None
    if args.history_only:
      alg.actor.requires_grad_(False)
      alg.actor.mlp.history.requires_grad_(True)
    if args.tied:
      tied = tied_actor(alg.actor.mlp, args.tied_profile)
      alg.actor.set_submodule("mlp", tied)
      assert alg.actor.distribution is not None
      alg.actor.distribution.requires_grad_(False)
    if args.critic_lr or args.tied or args.history_only:
      alg.optimizer = torch.optim.Adam(
        [
          {
            "params": [p for p in alg.actor.parameters() if p.requires_grad],
            "lr": args.lr,
          },
          {"params": alg.critic.parameters(), "lr": args.critic_lr or args.lr},
        ]
      )
    if isinstance(tied, TemporalActor):
      alg.optimizer.register_step_post_hook(lambda *_: tied.project())
    alg.train_mode()
    dump(folder / "parameters.json", parameter_manifest(alg.actor))
    assert env.sampler.fixed is None and all(
      r.row["split"] == "train" for r in env.sampler.active.values()
    )
    dump(
      folder / "initial.json",
      dict(
        fingerprints(runner),
        train_ids=[env.sampler.active[j].row["id"] for j in range(env.num_envs)],
        perturbed_lanes=np.flatnonzero(env.perturbed).tolist(),
      ),
    )
    info = {k: [] for k in ("actor", "critic", "actor_clipped", "critic_clipped")}
    attach(alg, info)
    obs = env.get_observations()
    if cfg.paired_exploration:
      torch.testing.assert_close(obs["actor"][::2], obs["actor"][1::2], rtol=0, atol=0)
    if args.tied:
      with torch.no_grad():
        torch.testing.assert_close(
          alg.actor.mlp(obs["actor"]), anchor(obs["actor"]), rtol=0, atol=0
        )
    reason = "budget"
    for step in range(1, args.iterations + 1):
      start = time.monotonic()
      for values in info.values():
        values.clear()
      obs, row, guard = collect(
        env, runner, obs, advantage=args.advantage, decay=args.paired_decay
      )
      if row["failed"]:
        dump(folder / "failure.json", row)
        raise RuntimeError("Physical failure; stop before optimizer update")
      if args.mask_guards:
        with torch.inference_mode():
          alg.storage.advantages[
            torch.as_tensor(guard.astype(bool), device=env.device)
          ] = 0.0
      before = [p.detach().clone() for p in alg.actor.parameters()]
      losses = alg.update()
      runner.current_learning_iteration = step
      row.update(losses, **drift(alg, anchor))
      if tied is not None:
        row["delta"] = dict(zip(tied.names, tied.delta.detach().tolist(), strict=True))
        if isinstance(tied, WaistActor):
          values = tied.waist_delta.detach()
          row["waist_adaptation"] = dict(
            rms=values.square().mean(1).sqrt().tolist(),
            peak=values.abs().amax(1).tolist(),
            saturated=(values.abs() == tied.limit).sum(1).tolist(),
          )
        if isinstance(tied, TargetHistoryActor):
          values = tied.target_delta.detach()
          row["target_adaptation"] = dict(
            scale=tied.scale,
            rms=(values * tied.scale).square().mean((0, 2)).sqrt().tolist(),
            peak=(values * tied.scale).abs().amax((0, 2)).tolist(),
            saturated=(values.abs() == tied.limit).sum((0, 2)).tolist(),
          )
        if isinstance(tied, PostureActor):
          values = tied.posture_delta.detach()
          row["posture_adaptation"] = dict(
            scale=tied.posture_scale,
            rms=(values * tied.posture_scale).square().mean().sqrt().item(),
            peak=(values * tied.posture_scale).abs().max().item(),
            saturated=(values.abs() == tied.limit).sum().item(),
          )
        if isinstance(tied, TemporalActor):
          row["at_radius"] = [
            tied.names[i]
            for i in torch.where(tied.delta.abs() == tied.radius)[0].tolist()
          ]
      for k, values in info.items():
        g = torch.stack(values)
        if not torch.isfinite(g).all():
          raise FloatingPointError(k)
        row[k + "_grad"] = g.tolist()
      row.update(
        step=step,
        update_l2=float(
          norm(
            [
              p.detach() - v
              for p, v in zip(alg.actor.parameters(), before, strict=True)
            ]
          )
        ),
        elapsed=time.monotonic() - start,
        lr=alg.optimizer.param_groups[0]["lr"],
      )
      log(folder, row)
      if row["kl"] > args.stop_kl or row["anchor_rms"] > args.stop_drift:
        reason = "drift_guard"
      if step in args.save or step == args.iterations or reason != "budget":
        if cfg.train_pauses:
          dump(folder / "pauses.json", env.sampler.pause_events)
        runner.save(str(folder / f"step-{step:04}.pt"))
        if tied is not None:
          with torch.no_grad():
            folded = tied.fold()
            state = {
              k: v
              for k, v in alg.actor.state_dict().items()
              if not k.startswith("mlp.")
            }
            state.update({"mlp." + k: v for k, v in folded.state_dict().items()})
            x = alg.storage.observations["actor"].flatten(0, 1)[:4096]
            torch.testing.assert_close(folded(x), alg.actor.mlp(x), atol=0, rtol=0)
            torch.save(
              dict(
                actor_state_dict=state,
                iter=step,
                # RSL-RL's runner expects this key even for actor-only loads.
                infos={},
                source_sha256=sha(folder / f"step-{step:04}.pt"),
              ),
              folder / f"actor-{step:04}.pt",
            )
      if reason != "budget":
        break
    dump(
      folder / "result.json",
      dict(
        fingerprints(runner),
        reason=reason,
        iterations=step,
        samples=step * args.envs * args.steps,
        optimizer_steps=int(next(iter(alg.optimizer.state.values()))["step"]),
      ),
    )
    print("done", reason, step)
  finally:
    env.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("dest", type=Path)
  p.add_argument(
    "--reward-recipe",
    choices=("B0", "K00"),
    help="Frozen reward. Supersedes individual weights, scales and --terms.",
  )
  p.add_argument(
    "--export-reward-only",
    action="store_true",
    help="Write expanded named recipe to DEST without creating an environment",
  )
  p.add_argument("--envs", type=int, default=512)
  p.add_argument("--steps", type=int, default=128)
  p.add_argument("--iterations", type=int, required=True)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--save", type=int, nargs="*", default=[1, 4, 8, 16, 32, 64])
  p.add_argument("--epochs", type=int, default=2)
  p.add_argument("--lr", type=float, default=1e-5)
  p.add_argument("--critic-lr", type=float)
  p.add_argument("--std", type=float, default=0.15)
  p.add_argument(
    "--scaled-std",
    action="store_true",
    help="Use H50 per-axis action scales, preserving the requested exploration RMS",
  )
  p.add_argument("--entropy", type=float, default=0.005)
  p.add_argument("--stop-kl", type=float, default=0.3)
  p.add_argument("--stop-drift", type=float, default=1.0)
  p.add_argument("--mask-guards", action="store_true")
  p.add_argument("--train-reacquire", action="store_true")
  p.add_argument(
    "--train-pauses",
    action="store_true",
    help="Insert 120–400 ms holds into moving Train targets, keeping all original packets",
  )
  p.add_argument(
    "--history-only",
    action="store_true",
    help="Update just the packet, receipt and state-history branch of H50",
  )
  p.add_argument(
    "--tied",
    action="store_true",
    help="Train constrained first and last layer directions",
  )
  p.add_argument(
    "--tied-profile",
    choices=("baseline", "temporal", "waist", "target", "posture"),
    default="baseline",
    help="Weight-sharing subspace for PPO, folded before replay",
  )
  p.add_argument(
    "--paired",
    action="store_true",
    help="Use matched Train lanes with independent noise",
  )
  p.add_argument(
    "--advantage",
    choices=("gae", "paired", "paired_center", "paired_cross"),
    default="gae",
  )
  p.add_argument("--paired-decay", type=float, default=0.96)
  p.add_argument("--perturb-probability", type=float, default=0.0)
  p.add_argument(
    "--yaw-scale-nm",
    type=float,
    default=WAIST_EFFORT_SCALE_NM,
    help="Normalize measured yaw effort independently of pitch in the Train reward",
  )
  p.add_argument(
    "--constraint-weight",
    type=float,
    help="Override the penalty on the fraction of axes reporting an active constraint",
  )
  p.add_argument(
    "--delta-a-weight",
    type=float,
    help="Override the penalty on changes in executed acceleration",
  )
  p.add_argument("--terms", nargs="*", choices=EXTRA_TERMS, default=list(EXTRA_TERMS))
  p.add_argument(
    "--waist-effort-weight",
    type=float,
    default=0.0,
    help="Weight on measured yaw/pitch motor effort (0 keeps the original objective)",
  )
  p.add_argument(
    "--state-jerk-weight",
    type=float,
    default=0.0,
    help="Penalize changes in measured acceleration within each recording",
  )
  p.add_argument(
    "--slow-tracking-weight",
    type=float,
    default=0.0,
    help="Penalize measured hand velocity error near a slow target (Train only)",
  )
  p.add_argument(
    "--stopping-error-weight",
    type=float,
    default=0.0,
    help="Train-only penalty for projected displacement after slowing relative to a target",
  )
  p.add_argument(
    "--radial-margin-weight",
    type=float,
    default=0.0,
    help="Train-only soft margin on shoulder to target wrist distances",
  )
  p.add_argument(
    "--velocity-bend-weight",
    type=float,
    default=0.0,
    help="Train-only penalty on measured velocity second differences at 30 ms spacing",
  )
  p.add_argument(
    "--path-fidelity-weight",
    type=float,
    default=0.0,
    help="Auxiliary cost for deviating from the path at a preset age (Train only)",
  )
  p.add_argument(
    "--path-age-ticks",
    type=int,
    default=7,
    help="Fixed age in 5 ms steps, never fitted",
  )
  p.add_argument(
    "--low-pitch-weight",
    type=float,
    default=0.0,
    help="Quadratic penalty on measured pitch shortfall relative to 0.025 rad",
  )
  p.add_argument(
    "--acceleration-mismatch-weight",
    type=float,
    help="Override the normalized policy-to-executor penalty weight (0 disables it)",
  )
  run(p.parse_args())


if __name__ == "__main__":
  main()
