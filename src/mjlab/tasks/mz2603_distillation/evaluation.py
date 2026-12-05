"""Independent E1/E2/E3 evaluators; no training updates or expert interventions."""

from collections import Counter
from typing import Any, cast

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from mjlab.envs import ManagerBasedRlEnv

from .actions import JointAcceleration
from .commands import AXES, CONTROL_NS, JOINT_NAMES, PLAYBACK_NS, TargetPoseBuffer
from .differentiable_executor import DifferentiableExecutor
from .env_cfg import make_mz2603_distillation_env_cfg
from .losses import policy_tick
from .native import Status
from .rollout import StudentRunner
from .sequence_dataset import episode_groups, group_chunks


class ErrorStats:
  """Exact RMSE/maximum plus deterministic subsampled P95, per output channel."""

  def __init__(self, shape):
    self.shape = shape
    self.count = np.zeros(shape, dtype=np.int64)
    self.squares = np.zeros(shape, dtype=np.float64)
    self.maximum = np.zeros(shape, dtype=np.float64)
    self.samples = []
    self.rng = np.random.default_rng(2603)

  def add(self, error, mask):
    error = np.asarray(error).reshape(-1, *self.shape)
    mask = np.broadcast_to(mask, np.shape(error)).astype(bool)
    if len(error) == 0:
      return
    if np.any(mask & ~np.isfinite(error)):
      raise ValueError("Nonfinite prediction or target on a valid evaluation channel")
    values = np.where(mask, np.abs(error), 0)
    self.count += mask.sum(axis=0)
    self.squares += np.square(values.astype(np.float64)).sum(axis=0)
    self.maximum = np.maximum(self.maximum, values.max(axis=0))
    # Striding 32 control ticks phase-locks to the 50 Hz IK stream and can
    # omit valid events. Sample from rows with at least one supervised value.
    eligible = np.flatnonzero(mask.reshape(len(error), -1).any(axis=1))
    if len(eligible):
      rows = self.rng.choice(eligible, (len(eligible) + 31) // 32, replace=False)
      self.samples.append(np.where(mask[rows], values[rows], np.nan).astype(np.float32))

  def result(self):
    p95 = np.full(self.shape, np.nan)
    if self.samples:
      sample = np.concatenate(self.samples, axis=0)
      valid = np.isfinite(sample).any(axis=0)
      if valid.any():
        p95[valid] = np.nanpercentile(sample[:, valid], 95, axis=0)
    rmse = np.sqrt(self.squares / np.maximum(self.count, 1))

    def nullable(value):
      return np.where(np.isfinite(value) & (self.count > 0), value, None).tolist()

    return {
      "count": self.count.tolist(),
      "rmse": nullable(rmse),
      "p95_sampled": nullable(p95),
      "max_abs": nullable(self.maximum),
    }


@torch.inference_mode()
def evaluate_e1(policy, episodes, device, *, batch_size=8, steps=128):
  stats = {
    "acceleration": ErrorStats((16,)),
    "normalized_acceleration": ErrorStats((16,)),
    "ik_position": ErrorStats((16,)),
    "elbow_deg": ErrorStats((2,)),
    "reference_position": ErrorStats((13, 16)),
    "reference_velocity": ErrorStats((13, 16)),
    "delta_acceleration": ErrorStats((16,)),
  }
  correct, total = np.zeros(16, dtype=np.int64), np.zeros(16, dtype=np.int64)
  tp = fp = fn = 0
  policy.eval()
  for group in episode_groups(episodes, batch_size):
    state = None
    prev_pred = prev_target = prev_mask = None
    for batch in group_chunks(group, steps, device):
      if state is None:
        state = policy.initial_state(batch["control"][:, 0, 48:64])
      outputs = []
      for t in range(batch["control"].shape[1]):
        out, state = policy_tick(policy, batch, t, state)
        outputs.append(out)

      def pred(name, outputs=outputs):
        return torch.stack([getattr(o, name) for o in outputs], dim=1).cpu().numpy()

      def label(name, batch=batch):
        return batch[name].cpu().numpy()

      pa, ta, mask = pred("acceleration"), label("action"), label("action_mask")
      error = pa - ta
      stats["acceleration"].add(error, mask.reshape(-1, 16))
      stats["normalized_acceleration"].add(
        error / policy.normalizer.a_scale.cpu().numpy(), mask.reshape(-1, 16)
      )
      nz = mask & (np.abs(ta) > 0.1)
      correct += ((np.sign(pa) == np.sign(ta)) & nz).sum(axis=(0, 1))
      total += nz.sum(axis=(0, 1))
      pp = np.concatenate((prev_pred[:, None], pa), 1) if prev_pred is not None else pa
      tt = (
        np.concatenate((prev_target[:, None], ta), 1) if prev_target is not None else ta
      )
      mm = (
        np.concatenate((prev_mask[:, None], mask), 1) if prev_mask is not None else mask
      )
      stats["delta_acceleration"].add(
        np.diff(pp, axis=1) - np.diff(tt, axis=1),
        (mm[:, 1:] & mm[:, :-1]).reshape(-1, 16),
      )
      prev_pred, prev_target, prev_mask = pa[:, -1], ta[:, -1], mask[:, -1]
      stats["ik_position"].add(
        pred("ik_position") - label("ik_position"), label("ik_mask").reshape(-1, 16)
      )
      pe, te = (
        pred("elbow").reshape(*label("elbow").shape[:-1], 2, 2),
        label("elbow").reshape(*label("elbow").shape[:-1], 2, 2),
      )
      angle = np.arctan2(pe[..., 0], pe[..., 1]) - np.arctan2(te[..., 0], te[..., 1])
      angle = np.rad2deg((angle + np.pi) % (2 * np.pi) - np.pi)
      em = label("elbow_mask").reshape(*angle.shape, 2).all(axis=-1)
      stats["elbow_deg"].add(angle, em.reshape(-1, 2))
      rm = label("ref_mask")
      for name, key in (
        ("reference_position", "ref_q"),
        ("reference_velocity", "ref_v"),
      ):
        stats[name].add(pred(name) - label(key), rm.reshape(-1, 13, 16))
      valid = pred("reference_validity") >= 0
      active = batch["active"][..., None, None]
      tp += int((valid & rm & active).sum())
      fp += int((valid & ~rm & active).sum())
      fn += int((~valid & rm & active).sum())
  return {
    "level": "E1",
    "joint_names": JOINT_NAMES,
    "episodes": len(episodes),
    **{k: v.result() for k, v in stats.items()},
    "direction_agreement": np.where(
      total > 0, correct / np.maximum(total, 1), None
    ).tolist(),
    "reference_validity": {
      "precision": tp / max(1, tp + fp),
      "recall": tp / max(1, tp + fn),
      "tp": tp,
      "fp": fp,
      "fn": fn,
    },
  }


def endpoint_errors(stamps, targets, clock, measured):
  """Use the same source samples for original, playback and fitted lag scores."""
  valid = np.isfinite(targets).all(axis=-1) & (
    np.linalg.norm(targets[:, 3:], axis=-1) > 1e-8
  )
  valid &= (stamps >= clock[0]) & (stamps + 300_000_000 <= clock[-1])
  stamps, targets = stamps[valid], targets[valid]
  if not len(stamps):
    return {}
  rotation = Rotation.from_quat(targets[:, 3:])
  interpolation = Slerp((clock - clock[0]) / 1e9, Rotation.from_quat(measured[:, 3:]))

  def errors(offset):
    at = stamps + offset
    pos = np.column_stack([np.interp(at, clock, p) for p in measured[:, :3].T])
    ori = interpolation((at - clock[0]) / 1e9)
    return np.linalg.norm(pos - targets[:, :3], axis=-1) * 1000, np.rad2deg(
      (rotation.inv() * ori).magnitude()
    )

  moving_position = (
    np.linalg.norm(targets[:, :3] - targets[0, :3], axis=-1).max() > 0.005
  )
  moving_rotation = np.rad2deg((rotation[0].inv() * rotation).magnitude()).max() > 0.5
  offsets = {"source_clock": 0, "playback_80_ms": PLAYBACK_NS}
  if moving_position or moving_rotation:
    offsets["fitted_for_evaluation"] = min(
      range(0, 300_000_001, CONTROL_NS),
      key=lambda off: np.square(errors(off)[0 if moving_position else 1]).mean(),
    )
  return {name: (off, *errors(off)) for name, off in offsets.items()}


@torch.inference_mode()
def evaluate_integrated(
  policy, episodes, executor_factory, *, device, physical=False, controller_config=None
):
  """E2 uses recorded feedback; E3 uses only live mjlab feedback.

  Both compare against existing matched Teacher Trace v2. E3 starts from the
  original reset state and verifies projection before comparing trajectories.
  """
  policy.eval()
  stats = {name: ErrorStats((16,)) for name in ("q_cmd", "v_cmd", "effort")}
  if physical:
    stats.update(q_state=ErrorStats((16,)), v_state=ErrorStats((16,)))
  results: list[dict[str, Any]] = []
  endpoint_stats = {}
  limits = (
    DifferentiableExecutor(controller_config) if controller_config is not None else None
  )
  bounds = (limits.a_max.numpy(), limits.v_max.numpy()) if limits is not None else None
  for episode in episodes:
    modes = Counter()
    completed = 0
    env = None
    q_err, v_err = [], []
    student_states, teacher_states, clocks = [], [], []
    contacts, teacher_contacts = [], []
    saturation = {role: Counter() for role in ("student", "teacher")}
    inference_ms = []
    transitions = []
    teacher_modes = Counter()
    cmd_feedback = {
      role: {name: ErrorStats((16,)) for name in ("q", "v")}
      for role in ("student", "teacher")
    }
    try:
      with executor_factory() as executor:
        initial = episode.read(0, 1)["body_state"][0]
        if physical:
          env = ManagerBasedRlEnv(
            make_mz2603_distillation_env_cfg(episode.q0[None], episode.v0[None]),
            device=device,
          )
          obs, _ = env.reset()
          feedback = cast(torch.Tensor, obs["feedback"])[0].cpu().numpy().copy()
          initial_difference = float(np.max(np.abs(feedback[:38] - initial[:38])))
          action_term = cast(
            JointAcceleration, env.action_manager.get_term("joint_acceleration")
          )
        else:
          feedback = initial
          initial_difference = 0.0
        runner = StudentRunner(policy, executor, feedback)
        buffer = TargetPoseBuffer(episode.stamps, episode.arrivals, episode.poses)
        for start in range(0, episode.ticks, 4096):
          data = episode.read(start, start + 4096)
          commands, actual, teacher = [], [], []
          actions = []
          for t, now in enumerate(data["decision_ns"]):
            if not physical:
              feedback = data["body_state"][t]
            receipt, _, mode = runner.step(
              int(now),
              feedback,
              buffer.advance(int(now)),
              feedback_stamp_ns=int(now)
              if physical
              else int(data["feedback_stamp_ns"][t].min()),
            )
            if completed >= 32:
              inference_ms.append(runner.last_inference_ns / 1e6)
            if not transitions or mode != transitions[-1]["mode"]:
              transitions.append({"at_ms": int(now) / 1e6, "mode": mode})
            modes[mode] += 1
            if env is not None:
              action_term.queue_receipts([receipt])
              obs, _, done, timeout, _ = env.step(
                torch.as_tensor(
                  receipt.acceleration, device=device, dtype=torch.float32
                )[None]
              )
              next_feedback = (
                cast(torch.Tensor, obs["feedback"])[0].cpu().numpy().copy()
              )
              if bool((done | timeout).any()) or not np.isfinite(next_feedback).all():
                raise RuntimeError("Physical rollout terminated")
              actual.append(next_feedback)
              teacher.append(data["body_state_next"][t])
              sensor = env.scene["self_collision"].data
              contacts.append(float((-sensor.dist_history).clamp_min(0).max()) * 1000)
              feedback = next_feedback
            actions.append(receipt.acceleration)
            commands.append(
              np.stack((receipt.position, receipt.velocity, receipt.effort), -1)
            )
            completed += 1
          cmd = np.stack(commands)
          if bounds is not None:
            for role, a, v in (
              ("student", np.stack(actions), cmd[..., 1]),
              ("teacher", data["applied_acceleration"], data["body_cmd"][..., 1]),
            ):
              saturation[role]["acceleration_axis_ticks"] += int(
                (np.abs(a) >= bounds[0] - 1e-6).sum()
              )
              saturation[role]["velocity_axis_ticks"] += int(
                (np.abs(v) >= bounds[1] - 1e-6).sum()
              )
          for value, count in zip(
            *np.unique(data["status"], return_counts=True), strict=True
          ):
            teacher_modes[Status(int(value)).name.lower()] += int(count)
          error = cmd - data["body_cmd"]
          q_err.append(error[..., 0])
          v_err.append(error[..., 1])
          for i, name in enumerate(("q_cmd", "v_cmd", "effort")):
            stats[name].add(error[..., i], np.ones_like(error[..., i], dtype=bool))
          if actual:
            teacher_contacts.extend(data["contact_penetration_mm"].tolist())
            state_s, state_t = np.stack(actual), np.stack(teacher)
            student_states.append(state_s)
            teacher_states.append(state_t)
            clocks.append(data["decision_ns"] + CONTROL_NS)
            delta = state_s - state_t
            for name, ix in (("q_state", AXES), ("v_state", AXES + 19)):
              d = delta[:, ix]
              stats[name].add(d, np.ones_like(d, dtype=bool))
            for role, command, state in (
              ("student", cmd, state_s),
              ("teacher", data["body_cmd"], state_t),
            ):
              for i, name in enumerate(("q", "v")):
                error_to_feedback = command[..., i] - state[:, AXES + 19 * i]
                cmd_feedback[role][name].add(error_to_feedback, True)
        result: dict[str, Any] = {
          "episode": episode.directory.name,
          "complete": True,
          "ticks": completed,
          "initial_projection_difference": initial_difference,
          "modes": dict(modes),
          "mode_transitions": transitions,
          "teacher_axis_modes": dict(teacher_modes),
        }
        if inference_ms:
          result["inference_ms"] = {
            "count": len(inference_ms),
            "warmup_ticks": 32,
            "mean": float(np.mean(inference_ms)),
            "p50": float(np.percentile(inference_ms, 50)),
            "p95": float(np.percentile(inference_ms, 95)),
            "includes": "input tensor creation through synchronized CPU action; excludes executor and physics",
          }
        q, v = np.concatenate(q_err), np.concatenate(v_err)
        result["saturation"] = {
          role: dict(counts) for role, counts in saturation.items()
        }
        if physical:
          clock = np.concatenate(clocks)
          result["contact"] = {
            role: {
              "positive_ticks": int(np.count_nonzero(np.asarray(depth) > 0)),
              "max_mm": float(max(depth, default=0)),
            }
            for role, depth in (("student", contacts), ("teacher", teacher_contacts))
          }
          result["command_to_feedback"] = {
            role: {name: stat.result() for name, stat in metrics.items()}
            for role, metrics in cmd_feedback.items()
          }
          result["endpoints"] = {}
          for role, states in (
            ("student", student_states),
            ("teacher", teacher_states),
          ):
            fk = np.concatenate(states)[:, 38:].reshape(-1, 3, 7)
            result["endpoints"][role] = {}
            for side, hand in enumerate(("left_hand", "right_hand")):
              scores = endpoint_errors(
                episode.stamps, episode.poses[:, side], clock, fk[:, side]
              )
              hand_result = {}
              for alignment, (offset, pos, ori) in scores.items():
                metrics = {"offset_ms": offset / 1e6}
                for metric, values in (("position_mm", pos), ("orientation_deg", ori)):
                  metrics[metric] = {
                    "rmse": float(np.sqrt(np.square(values).mean())),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(values.max()),
                  }
                  key = (role, hand, alignment, metric)
                  stat = endpoint_stats.setdefault(key, ErrorStats((1,)))
                  stat.add(values[:, None], np.ones((len(values), 1), dtype=bool))
                hand_result[alignment] = metrics
              result["endpoints"][role][hand] = hand_result
        result["prefix"] = [
          {
            "seconds": h * CONTROL_NS / 1e9,
            "q_rmse": float(np.sqrt(np.square(q[:h]).mean())),
            "v_rmse": float(np.sqrt(np.square(v[:h]).mean())),
            "q_endpoint_rmse": float(np.sqrt(np.square(q[h - 1]).mean())),
          }
          for h in sorted(
            {n for n in (20, 40, 100, 200, 1000, 2000, len(q)) if n <= len(q)}
          )
        ]
      results.append(result)
    except (ValueError, RuntimeError, OSError) as error:
      results.append(
        {
          "episode": episode.directory.name,
          "complete": False,
          "ticks": completed,
          "error": str(error),
          "modes": dict(modes),
        }
      )
    finally:
      if env is not None:
        env.close()
      episode.release_cache()
  return {
    "level": "E3" if physical else "E2",
    "joint_names": JOINT_NAMES,
    "episodes": results,
    "completion_rate": sum(r["complete"] for r in results) / max(1, len(results)),
    "endpoint_aggregate": {"/".join(k): v.result() for k, v in endpoint_stats.items()},
    **{k: v.result() for k, v in stats.items()},
  }
