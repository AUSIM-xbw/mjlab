"""Independent E1/E2/E3 evaluators; no training updates or expert interventions."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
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
from .native import ExecutionReceipt, Status
from .rollout import StudentRunner, predict_batch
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
  if len(clock) < 2 or not len(targets):
    return {}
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


def first_sustained_deviation(errors, threshold=0.1, duration=20):
  """First of 20 consecutive post-step samples above 0.10 rad 16-axis RMSE."""
  above = np.sqrt(np.mean(np.square(errors), axis=1)) > threshold
  if len(above) < duration:
    return None
  starts = np.flatnonzero(
    np.convolve(above.astype(int), np.ones(duration, dtype=int), "valid") == duration
  )
  return float((starts[0] + 1) * CONTROL_NS / 1e9) if len(starts) else None


def held_hand_metrics(stamps, arrivals, effective, sources, clock, fk):
  # At a post-step sample both the source playback time and the receipt
  # preceding that physical step must have occurred. A late packet must not
  # hide the previous available goal or supersede a newer source stamp.
  ready = np.maximum(arrivals + CONTROL_NS, stamps + PLAYBACK_NS)
  by_ready = np.argsort(ready, kind="stable")
  by_stamp = np.argsort(stamps, kind="stable")
  rank = np.empty_like(by_stamp)
  rank[by_stamp] = np.arange(len(by_stamp))
  best = by_stamp[np.maximum.accumulate(rank[by_ready])]
  ix = np.searchsorted(ready[by_ready], clock, side="right") - 1
  valid = ix >= 0
  index = best[np.maximum(0, ix)]
  report = {}
  for hand, name in enumerate(("left_hand", "right_hand")):
    mask = valid & np.isin(sources[index, hand], (2, 3))
    result = {"samples": int(mask.sum())}
    if mask.any():
      goal, actual = effective[index[mask], hand], fk[mask, hand]
      dp = np.linalg.norm(actual[:, :3] - goal[:, :3], axis=1) * 1000
      rotation = Rotation.from_quat(goal[:, 3:]).inv() * Rotation.from_quat(
        actual[:, 3:]
      )
      for kind, values in (
        ("position_mm", dp),
        ("orientation_deg", np.rad2deg(rotation.magnitude())),
      ):
        result[kind] = {
          "rmse": float(np.sqrt(np.square(values).mean())),
          "p95": float(np.percentile(values, 95)),
          "max": float(values.max()),
        }
    report[name] = result
  return report


@dataclass
class _StudentTrajectory:
  episode: Any
  teacher: dict[str, np.ndarray]
  command: np.ndarray
  acceleration: np.ndarray
  state: np.ndarray
  penetration: np.ndarray
  inference_ms: list[float] = field(default_factory=list)
  events: list = field(default_factory=list)
  modes: Counter = field(default_factory=Counter)
  transitions: list = field(default_factory=list)
  completed: int = 0
  error: str | None = None
  initial_difference: float = 0.0
  initial_feedback: np.ndarray | None = None

  @classmethod
  def allocate(cls, episode):
    fields = (
      "decision_ns",
      "body_state",
      "feedback_stamp_ns",
      "body_state_next",
      "body_cmd",
      "status",
      "applied_acceleration",
      "contact_penetration_mm",
    )
    parts = {k: [] for k in fields}
    for shard in episode.shards:
      with np.load(shard, allow_pickle=False) as opened:
        for k in fields:
          parts[k].append(opened[k])
    teacher = {k: np.concatenate(v)[: episode.ticks] for k, v in parts.items()}
    return cls(
      episode,
      teacher,
      np.empty_like(teacher["body_cmd"]),
      np.empty_like(teacher["applied_acceleration"]),
      np.empty_like(teacher["body_state_next"]),
      np.empty(episode.ticks),
    )


def _run_worlds(policy, episodes, executor_factory, physics_device, physical):
  """One physical world and native executor per independent target stream."""
  traces = [_StudentTrajectory.allocate(e) for e in episodes]
  initial = np.stack([row.teacher["body_state"][0] for row in traces])
  feedback = initial
  with ExitStack() as stack:
    env = None
    if physical:
      env = ManagerBasedRlEnv(
        make_mz2603_distillation_env_cfg(
          np.stack([e.q0 for e in episodes]), np.stack([e.v0 for e in episodes])
        ),
        device=physics_device,
      )
      stack.callback(env.close)
      obs, _ = env.reset()
      feedback = cast(torch.Tensor, obs["feedback"]).cpu().numpy().copy()
      action_term = cast(
        JointAcceleration, env.action_manager.get_term("joint_acceleration")
      )
    executors = [stack.enter_context(executor_factory()) for _ in episodes]
    runners = [
      StudentRunner(policy, ex, fb) for ex, fb in zip(executors, feedback, strict=True)
    ]
    buffers = [TargetPoseBuffer(e.stamps, e.arrivals, e.raw_poses) for e in episodes]
    # A completed/terminated world may be advanced as padding while other lanes finish.
    # Its subsequent states are excluded from every metric.
    receipts: list[ExecutionReceipt] = [
      ex.integrate(np.zeros(16), fb[AXES], np.zeros(16), 0, sequence=1)
      for ex, fb in zip(executors, feedback, strict=True)
    ]
    for i, row in enumerate(traces):
      row.initial_feedback = feedback[i].copy()
      row.initial_difference = float(np.max(np.abs(feedback[i, :38] - initial[i, :38])))
    for tick in range(max(e.ticks for e in episodes)):
      active = [
        i for i, r in enumerate(traces) if r.error is None and tick < r.episode.ticks
      ]
      if not active:
        break
      now = int(traces[active[0]].teacher["decision_ns"][tick])
      inputs = []
      for i in active:
        row = traces[i]
        if int(row.teacher["decision_ns"][tick]) != now:
          raise ValueError(
            "Batch recordings must use the same reset-relative control clock"
          )
        fb = row.teacher["body_state"][tick] if env is None else feedback[i]
        stamp = (
          int(row.teacher["feedback_stamp_ns"][tick].min()) if env is None else now
        )
        inputs.append(runners[i].prepare(now, fb, buffers[i].advance(now), stamp))
      predictions = predict_batch([runners[i] for i in active], now, inputs)
      for i, action, (_, _, events) in zip(active, predictions, inputs, strict=True):
        row, runner = traces[i], runners[i]
        if not np.isfinite(action).all():
          row.error = "Student produced a nonfinite acceleration"
          continue
        receipt, mode = runner.execute(now, action)
        runner.accept(now, receipt)
        receipts[i] = receipt
        row.events.extend(events)
        row.modes[mode] += 1
        if not row.transitions or row.transitions[-1]["mode"] != mode:
          row.transitions.append({"at_ms": now / 1e6, "mode": mode})
        if tick >= 32:
          row.inference_ms.append(runner.last_inference_ns / 1e6)
        row.command[tick] = np.stack(
          (receipt.position, receipt.velocity, receipt.effort), -1
        )
        row.acceleration[tick] = receipt.acceleration
      if env is not None:
        action_term.queue_receipts(receipts)
        applied = torch.as_tensor(
          np.stack([r.acceleration for r in receipts]),
          device=physics_device,
          dtype=torch.float32,
        )
        obs, _, done, timeout, _ = env.step(applied)
        feedback = cast(torch.Tensor, obs["feedback"]).cpu().numpy().copy()
        terminal = (done | timeout).cpu().numpy() | ~np.isfinite(feedback).all(axis=1)
        depths = (-env.scene["self_collision"].data.dist_history).clamp_min(0).flatten(
          1
        ).amax(1).cpu().numpy() * 1000
        for i in active:
          if terminal[i]:
            traces[
              i
            ].error = "Physical rollout terminated or yielded nonfinite feedback"
          traces[i].state[tick] = feedback[i]
          traces[i].penetration[tick] = depths[i]
        if terminal.any():
          env.reset(
            env_ids=torch.as_tensor(np.flatnonzero(terminal), device=physics_device)
          )
      for i in active:
        if traces[i].error is None:
          traces[i].completed += 1
  return traces


def _rmse(x):
  return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def _score_trajectory(row, bounds, physical, waveform_dir, stats, endpoint_stats):
  ep, n = row.episode, row.completed
  result: dict[str, Any] = {
    "episode": ep.directory.name,
    "ticks": n,
    "expected_ticks": ep.ticks,
    "complete": row.error is None and n == ep.ticks,
    "initial_projection_difference": row.initial_difference,
    "modes": dict(row.modes),
    "mode_transitions": row.transitions,
  }
  if row.error is not None:
    result["error"] = row.error
  if n == 0:
    return result
  t = {k: v[:n] for k, v in row.teacher.items()}
  cmd, a = row.command[:n], row.acceleration[:n]
  err = cmd - t["body_cmd"]
  for i, name in enumerate(("q_cmd", "v_cmd", "effort")):
    stats[name].add(err[..., i], True)
  q, v = err[..., 0], err[..., 1]
  result["joint_error"] = {"q_cmd_rmse": _rmse(q), "v_cmd_rmse": _rmse(v)}
  result["teacher_axis_modes"] = {
    Status(int(k)).name.lower(): int(c)
    for k, c in zip(*np.unique(t["status"], return_counts=True), strict=True)
  }
  result["first_command_deviation_s"] = first_sustained_deviation(q)
  result["deviation_criterion"] = {
    "q_rmse_rad": 0.1,
    "consecutive_ticks": 20,
    "clock": "post-step",
  }
  result["prefix"] = [
    {
      "seconds": h * CONTROL_NS / 1e9,
      "q_rmse": _rmse(q[:h]),
      "v_rmse": _rmse(v[:h]),
      "q_endpoint_rmse": _rmse(q[h - 1]),
    }
    for h in sorted({h for h in (20, 40, 100, 200, 1000, 2000, n) if h <= n})
  ]
  result["saturation"] = {}
  if bounds is not None:
    for role, act, vel in (
      ("student", a, cmd[..., 1]),
      ("teacher", t["applied_acceleration"], t["body_cmd"][..., 1]),
    ):
      ad = np.abs(act) >= bounds[0] - 1e-6
      vd = np.abs(vel) >= bounds[1] - 1e-6
      result["saturation"][role] = {
        "axis_ticks": n * 16,
        "acceleration_axis_ticks": int(ad.sum()),
        "velocity_axis_ticks": int(vd.sum()),
        "acceleration_axis_fraction": float(ad.mean()),
        "velocity_axis_fraction": float(vd.mean()),
      }
  if row.inference_ms:
    values = row.inference_ms
    result["inference_ms"] = {
      "count": len(values),
      "warmup_ticks": 32,
      "mean": float(np.mean(values)),
      "p50": float(np.percentile(values, 50)),
      "p95": float(np.percentile(values, 95)),
      "includes": "joint batch inference through synchronized CPU actions; excludes native executor and physics",
    }
  if not physical:
    return result
  states = {"student": row.state[:n], "teacher": t["body_state_next"]}
  clocks = t["decision_ns"] + CONTROL_NS
  delta = states["student"] - states["teacher"]
  for name, ix in (("q_state", AXES), ("v_state", AXES + 19)):
    stats[name].add(delta[:, ix], True)
    result["joint_error"][name + "_rmse"] = _rmse(delta[:, ix])
  result["first_state_deviation_s"] = first_sustained_deviation(delta[:, AXES])
  result["contact"] = {
    role: {
      "positive_ticks": int(np.count_nonzero(depth > 0)),
      "max_mm": float(depth.max()),
      "positive_fraction": float((depth > 0).mean()),
    }
    for role, depth in (
      ("student", row.penetration[:n]),
      ("teacher", t["contact_penetration_mm"]),
    )
  }
  result["command_to_feedback"] = {}
  result["held_hand"] = {}
  result["endpoints"] = {}
  events = [e for e in row.events if e.available_ns <= t["decision_ns"][-1]]
  count = len(events)
  for role, state in states.items():
    command = cmd if role == "student" else t["body_cmd"]
    result["command_to_feedback"][role] = {}
    for ix, name in enumerate(("q", "v")):
      stat = ErrorStats((16,))
      stat.add(command[..., ix] - state[:, AXES + 19 * ix], True)
      result["command_to_feedback"][role][name] = stat.result()
    fk = state[:, 38:].reshape(n, 3, 7)
    effective = (
      np.asarray([e.pose for e in events]) if role == "student" else ep.poses[:count]
    )
    sources = (
      np.asarray([e.completion_source for e in events])
      if role == "student"
      else ep.completion_source[:count]
    )
    result["held_hand"][role] = (
      held_hand_metrics(
        ep.stamps[:count], ep.arrivals[:count], effective, sources, clocks, fk
      )
      if count
      else {}
    )
    result["endpoints"][role] = {}
    for side, hand in enumerate(("left_hand", "right_hand")):
      scores = endpoint_errors(
        ep.stamps[:count], ep.raw_poses[:count, side], clocks, fk[:, side]
      )
      hand_result = {}
      for alignment, (offset, pos, ori) in scores.items():
        metrics = {"offset_ms": offset / 1e6, "source_target_count": len(pos)}
        for name, values in (("position_mm", pos), ("orientation_deg", ori)):
          metrics[name] = {
            "rmse": _rmse(values),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
          }
          endpoint_stats.setdefault(
            (role, hand, alignment, name), ErrorStats((1,))
          ).add(values[:, None], True)
        hand_result[alignment] = metrics
      if role == "student" and "fitted_for_evaluation" in hand_result:
        hand_result["fitted_for_evaluation"]["sustained_joint_deviation"] = (
          result["first_state_deviation_s"] is not None
        )
      result["endpoints"][role][hand] = hand_result
  if waveform_dir is not None:
    waveform_dir = Path(waveform_dir)
    waveform_dir.mkdir(parents=True, exist_ok=True)
    path = waveform_dir / (ep.directory.name + ".npz")
    np.savez_compressed(
      path,
      clock_ns=clocks,
      student_initial_feedback=row.initial_feedback,
      teacher_initial_feedback=row.teacher["body_state"][0],
      student_cmd=cmd[:, :, :2],
      teacher_cmd=t["body_cmd"][:, :, :2],
      student_state=states["student"],
      teacher_state=states["teacher"],
      student_applied_a=a,
      teacher_applied_a=t["applied_acceleration"],
      raw_target=ep.raw_poses[:count],
      target_stamp=ep.stamps[:count],
      target_available=ep.arrivals[:count],
      student_effective=np.asarray([e.pose for e in events]),
      teacher_effective=ep.poses[:count],
      student_completion_source=np.asarray([e.completion_source for e in events]),
      teacher_completion_source=ep.completion_source[:count],
    )
    result["waveform"] = str(path.resolve())
  return result


@torch.inference_mode()
def evaluate_integrated(
  policy,
  episodes,
  executor_factory,
  *,
  device,
  physical=False,
  controller_config=None,
  waveform_dir=None,
  batch_size=1,
):
  """E2 uses recorded measured feedback. E3 closes the loop using only live feedback."""
  policy.eval()
  stats = {name: ErrorStats((16,)) for name in ("q_cmd", "v_cmd", "effort")}
  if physical:
    stats.update(q_state=ErrorStats((16,)), v_state=ErrorStats((16,)))
  bounds = None
  if controller_config is not None:
    limits = DifferentiableExecutor(controller_config)
    bounds = limits.a_max.numpy(), limits.v_max.numpy()
  results = []
  endpoint_stats = {}
  for start in range(0, len(episodes), batch_size):
    group = episodes[start : start + batch_size]
    for row in _run_worlds(policy, group, executor_factory, device, physical):
      result = _score_trajectory(
        row, bounds, physical, waveform_dir, stats, endpoint_stats
      )
      results.append(result)
      row.episode.release_cache()
  return {
    "level": "E3" if physical else "E2",
    "joint_names": JOINT_NAMES,
    "episodes": results,
    "completion_rate": sum(r["complete"] for r in results) / max(1, len(results)),
    "endpoint_aggregate": {"/".join(k): v.result() for k, v in endpoint_stats.items()},
    **{k: v.result() for k, v in stats.items()},
  }
