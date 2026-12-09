"""Run the 200 Hz teacher and executor in an independent physical closed loop."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from itertools import repeat
from pathlib import Path
from time import perf_counter_ns

import mujoco
import numpy as np
import torch
import yaml
from mz2603_collect import ASSET_URDF, PUBLIC_JOINT_NAMES, REPO, digest, read_feedback
from mz2603_teacher_delay import AXES as GROUPS
from mz2603_teacher_delay import fit_joint_delay, read_recording
from scipy.spatial.transform import Rotation, Slerp

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.dataset import Episode, read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)

CONFIG = REPO / "configs/mz2603_teacher_20261208"
NATIVE = REPO / "artifacts/mz2603_teacher_20261208/native"
N = len(PUBLIC_JOINT_NAMES)
ROLL = PUBLIC_JOINT_NAMES.index("Waist3_Joint")
GAP_NS = 40_000_000
MAX_LAG_MS = 150
TAIL_NS = 300_000_000


def pose_valid(poses):
  return np.isfinite(poses).all(-1) & (np.linalg.norm(poses[..., 3:], axis=-1) > 1e-8)


def stats(x):
  return {
    "mean": float(np.mean(x)),
    "rmse": float(np.sqrt(np.mean(np.square(x)))),
    "p95": float(np.quantile(x, 0.95)),
    "max": float(np.max(x)),
  }


def endpoint(stamps, target, clock, fk):
  """Score the same target rows at every candidate offset."""
  use = (
    pose_valid(target)
    & (stamps >= clock[0])
    & (stamps + MAX_LAG_MS * 1_000_000 <= clock[-1])
  )
  stamps, target = stamps[use] - clock[0], target[use]
  if len(stamps) < 2:
    return {"samples": int(len(stamps))}
  t = clock - clock[0]
  reference = Rotation.from_quat(target[:, 3:])
  slerp = Slerp(t / 1e9, Rotation.from_quat(fk[:, 3:]))
  moving = np.max(np.linalg.norm(target[:, :3] - target[0, :3], axis=1)) >= 0.005
  angular = np.max((reference[0].inv() * reference).magnitude()) >= np.deg2rad(0.5)
  observed_motion = np.max(np.linalg.norm(fk[:, :3] - fk[0, :3], axis=1)) >= 0.005
  rotations = Rotation.from_quat(fk[:, 3:])
  observed_rotation = np.max(
    (rotations[0].inv() * rotations).magnitude()
  ) >= np.deg2rad(0.5)

  def position_errors(lag):
    q = stamps + lag * 1_000_000
    xyz = np.column_stack([np.interp(q, t, p) for p in fk[:, :3].T])
    return np.linalg.norm(xyz - target[:, :3], axis=1) * 1000

  def orientation_errors(lag):
    q = stamps + lag * 1_000_000
    r = slerp(q / 1e9)
    return np.rad2deg((reference.inv() * r).magnitude())

  results = {"samples": len(stamps)}
  lags = {"source_clock": 0, "fixed_50_ms": 50}
  if (moving and observed_motion) or (not moving and angular and observed_rotation):
    fitting_errors = position_errors if moving else orientation_errors
    lags["fitted"] = min(
      range(MAX_LAG_MS + 1),
      key=lambda lag: np.mean(np.square(fitting_errors(lag))),
    )
  for name, lag in lags.items():
    results[name] = {
      "delay_ms": lag,
      "position_mm": stats(position_errors(lag)),
      "orientation_deg": stats(orientation_errors(lag)),
    }
  return results


def joint_comparison(ik, cmd, state, interval, groups):
  result = {}
  for name, axes in groups.items():
    present = np.isfinite(ik["q"][:, axes]).all(-1)
    valid = {k: v[present] for k, v in ik.items()}
    result[name] = {
      "ik_to_cmd": fit_joint_delay(valid, cmd, axes, interval),
      "cmd_to_state": fit_joint_delay(cmd, state, axes, interval),
      "ik_to_state": fit_joint_delay(valid, state, axes, interval),
    }
  return result


def real_reference(path):
  streams = read_recording(path)
  target = streams["/target_pose"]
  state = streams["/body_state"]
  model = get_spec().compile()
  data = mujoco.MjData(model)
  indices = [model.joint(name).qposadr[0] for name in PUBLIC_JOINT_NAMES]
  hands = [model.body(f"{side}arm09_link").id for side in "LR"]
  fk = []
  for q in state["q"]:
    data.qpos[indices] = q
    mujoco.mj_kinematics(model, data)
    fk.append(np.column_stack((data.xpos[hands], data.xquat[hands][:, [1, 2, 3, 0]])))
  fk = np.asarray(fk)
  return {
    "endpoint": {
      s: endpoint(target["ns"], target["poses"][:, i], state["ns"], fk[:, i])
      for i, s in enumerate(("left", "right"))
    },
    "joints": joint_comparison(
      streams["/ik_joint_cmd"],
      streams["/body_cmd"],
      state,
      (int(target["ns"][0]), int(target["ns"][-1])),
      GROUPS,
    ),
  }


@dataclass
class World:
  path: Path
  episode: Episode
  teacher: NativeController
  executor: NativeAccelerationExecutor
  rows: list = field(default_factory=list)
  events: list = field(default_factory=list)
  states: list = field(default_factory=list)
  receipt: ExecutionReceipt | None = None
  failure: str | None = None

  @property
  def ticks(self):
    stop = max(self.episode.available_ns[-1], self.episode.stamp_ns.max() + TAIL_NS)
    return int((stop + CONTROL_NS - 1) // CONTROL_NS)


def step(world, now, buffer, state):
  started = perf_counter_ns()
  tick = world.teacher.teacher_tick(
    now, state[:N], state[N : 2 * N], buffer.advance(now)
  )
  elapsed = perf_counter_ns() - started
  world.events.extend(asdict(event) | {"decision_ns": now} for event in tick.ik_events)
  receipt = world.executor.execute(tick, tick.acceleration)
  world.teacher.commit(receipt)
  world.receipt = receipt
  world.rows.append(
    {
      "decision_ns": now,
      "body_cmd": np.stack(
        (receipt.position, receipt.velocity, receipt.effort), axis=-1
      ),
      "raw_acceleration": tick.acceleration,
      "applied_acceleration": receipt.acceleration,
      "nominal_start_q": tick.position_start,
      "nominal_start_v": tick.velocity_start,
      "previous_acceleration": tick.previous_acceleration,
      "feedback_stamp_ns": tick.feedback_stamp_ns,
      "body_cmd_reference_endpoint_ns": receipt.endpoint_ns,
      "status": tick.status,
      "reference_count": tick.reference_count,
      "reference_ns": tick.reference_stamp_ns,
      "reference_q": tick.reference_position,
      "reference_v": tick.reference_velocity,
      "reference_playback_ns": tick.reference_time_ns,
      "teacher_ns": elapsed,
      "executor_ns": perf_counter_ns() - started - elapsed,
    }
  )


def initial_conditions(episodes):
  model = get_spec(hold_roll=True).compile()
  limits = np.stack([model.joint(name).range for name in PUBLIC_JOINT_NAMES])
  q = np.clip(np.stack([e.q0 for e in episodes]), limits[:, 0], limits[:, 1])
  v = np.stack([e.v0 for e in episodes])
  v[((q <= limits[:, 0]) & (v < 0)) | ((q >= limits[:, 1]) & (v > 0))] = 0
  q[:, ROLL] = v[:, ROLL] = 0
  return q, v, limits


def advance_world(
  world, now, buffer, state, tick_index
) -> tuple[bool, ExecutionReceipt]:
  active = False
  if world.failure is None and tick_index < world.ticks:
    try:
      step(world, now, buffer, state)
      active = True
    except (ValueError, RuntimeError) as error:
      world.failure = str(error)
  receipt = world.receipt
  if receipt is None:
    zero = np.zeros(len(AXES))
    receipt = world.executor.integrate(zero, state[AXES], zero, now, sequence=1)
    world.receipt = receipt
  return active, receipt


@torch.inference_mode()
def simulate(stack, worlds, device, *, teacher_workers=1):
  if teacher_workers < 1:
    raise ValueError("Teacher worker count must be positive")
  q0, v0, limits = initial_conditions([w.episode for w in worlds])
  env = ManagerBasedRlEnv(make_mz2603_distillation_env_cfg(q0, v0), device=device)
  stack.callback(env.close)
  if not np.allclose((env.step_dt, env.physics_dt), (0.005, 0.001)):
    raise RuntimeError("Unexpected control and physics periods")
  buffers = [world.episode.buffer() for world in worlds]
  obs, _ = env.reset()
  state = read_feedback(obs)
  action = env.action_manager.get_term("joint_acceleration")
  if not isinstance(action, JointAcceleration):
    raise RuntimeError("Teacher physics requires the native receipt action term")
  for w, s in zip(worlds, state, strict=True):
    w.states.append(s)
  workers = min(teacher_workers, len(worlds))
  advance = map
  if workers > 1:
    advance = stack.enter_context(ThreadPoolExecutor(max_workers=workers)).map
  for i in range(max(w.ticks for w in worlds)):
    now = i * CONTROL_NS
    # Each lane owns its native instances. Consume every result in lane order
    # before the single physics step, using the same measured feedback snapshot.
    updates = list(
      advance(advance_world, worlds, repeat(now), buffers, state, repeat(i))
    )
    active = [j for j, (ready, _) in enumerate(updates) if ready]
    if not active:
      break
    receipts = [receipt for _, receipt in updates]
    action.queue_receipts(receipts)
    applied = torch.as_tensor(
      np.stack([r.acceleration for r in receipts]), device=device
    )
    started = perf_counter_ns()
    obs, _, done, timeout, _ = env.step(applied)
    state = read_feedback(obs)
    physics_ns = perf_counter_ns() - started
    terminal = (done | timeout).cpu().numpy()
    contact = env.scene["self_collision"].data.dist_history
    penetration = (-contact).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
    for j in active:
      w = worlds[j]
      w.rows[-1]["penetration_mm"] = penetration[j]
      w.rows[-1]["world_batch_step_ns"] = physics_ns
      w.states.append(state[j])
      if terminal[j] or not np.isfinite(state[j]).all():
        w.failure = f"Physical termination or nonfinite feedback at tick {i}"
  return limits


def summarize(world, out, limits, params):
  ep = world.episode
  folder = out / world.path.stem
  folder.mkdir()
  result = {
    "input": world.path.name,
    "input_sha256": digest(world.path),
    "initial_state_source": ep.initial_state_source,
    "ticks": len(world.rows),
    "expected_ticks": world.ticks,
    "failure": world.failure,
    "solver": world.teacher.solver_statistics(),
    "ik_result_counts": dict(
      Counter(f"{e['result']}:{e['reason']}" for e in world.events)
    ),
  }
  if not world.rows:
    return result
  rows = {k: np.stack([r[k] for r in world.rows]) for k in world.rows[0]}
  state = np.stack(world.states)
  clock = np.arange(len(state), dtype=np.int64) * CONTROL_NS
  events = (
    {k: np.stack([e[k] for e in world.events]) for k in world.events[0]}
    if world.events
    else {}
  )
  np.savez_compressed(
    folder / "waveform.npz",
    allow_pickle=False,
    **rows,
    body_state=state,
    body_state_ns=clock,
  )
  np.savez_compressed(folder / "ik.npz", allow_pickle=False, **events)
  q, v = state[:, :N], state[:, N : 2 * N]
  cmd = rows["body_cmd"]
  rule = DetachmentRule.from_config()
  detach = rule.sustained(rule.axis_mask(cmd[..., 0], cmd[..., 1], q[1:, AXES]))
  violation = np.maximum(np.maximum(limits[:, 0] - q, q - limits[:, 1]), 0)
  cap = params["trajectory_mpc"]["common"]["joints"]
  alimit = np.array([cap[j]["max_acceleration"] for j in JOINT_NAMES])
  vlimit = np.array([cap[j]["max_velocity"] for j in JOINT_NAMES])
  result.update(
    reset_q_projection_rad=float(np.max(np.abs(q[0] - ep.q0))),
    reset_v_projection_rad_s=float(np.max(np.abs(v[0] - ep.v0))),
    teacher_wall_ms=stats(rows["teacher_ns"] / 1e6),
    executor_wall_ms=stats(rows["executor_ns"] / 1e6),
    world_batch_step_ms=stats(rows["world_batch_step_ns"] / 1e6),
    physics_control_and_tick_ns=[1_000_000, CONTROL_NS],
    status_axis_ticks={s.name: int(np.sum(rows["status"] == s)) for s in Status},
    references_by_node_count=dict(Counter(rows["reference_count"].ravel().tolist())),
    limit_excursions_gt_1_mrad={
      name: int(np.sum(violation[:, i] > 0.001))
      for i, name in enumerate(PUBLIC_JOINT_NAMES)
      if np.any(violation[:, i] > 0.001)
    },
    maximum_limit_violation_rad=float(violation.max()),
    maximum_roll_rad=float(np.max(np.abs(q[:, ROLL]))),
    pitch_range_rad=[float(q[:, 1].min()), float(q[:, 1].max())],
    acceleration_saturated_axes=np.sum(
      np.abs(rows["applied_acceleration"]) >= 0.999 * alimit, axis=0
    ).tolist(),
    velocity_saturated_axes=np.sum(
      np.abs(cmd[..., 1]) >= 0.999 * vlimit, axis=0
    ).tolist(),
    measured_velocity_peak_rad_s=np.abs(v[:, AXES]).max(axis=0).tolist(),
    severe_outward_detachment_ticks_by_axis=detach.sum(axis=0).tolist(),
    command_state_max_gap_rad=np.abs(cmd[..., 0] - q[1:, AXES]).max(axis=0).tolist(),
    self_collision_gt_1_mm_ticks=int(np.sum(rows["penetration_mm"] > 1)),
    self_collision_peak_mm=float(rows["penetration_mm"].max()),
  )
  with np.load(world.path, allow_pickle=False) as data:
    raw_ns = data["original_target_stamp_ns"] - ep.origin_ns
    raw_poses = data["original_poses"]
  fk = state[:, 2 * N :].reshape(len(state), 3, 7)
  result["endpoint"] = {
    name: endpoint(raw_ns, raw_poses[:, i], clock, fk[:, i])
    for i, name in enumerate(("left", "right"))
  }
  result["raw_missing_hands"] = (~pose_valid(raw_poses[:, :2])).sum(axis=0).tolist()
  gaps = np.flatnonzero(np.diff(raw_ns) > GAP_NS)
  result["target_gaps_ms"] = (np.diff(raw_ns)[gaps] / 1e6).tolist()
  track = (rows["status"] == Status.TRACKING).all(axis=-1)
  gap_recovery = []
  for gap in gaps:
    begin, end = raw_ns[gap : gap + 2]
    inside = (rows["decision_ns"] > begin + 50_000_000) & (rows["decision_ns"] < end)
    resumed = rows["decision_ns"][track & (rows["decision_ns"] >= end)]
    gap_recovery.append(
      {
        "source_gap_begin_ns": int(begin),
        "source_gap_end_ns": int(end),
        "controller_ticks_inside_gap_after_50_ms": int(inside.sum()),
        "tracking_ticks_inside_gap_after_50_ms": int(np.sum(track & inside)),
        "first_all_axes_tracking_ms_after_gap": (
          float((resumed[0] - end) / 1e6) if len(resumed) else None
        ),
      }
    )
  result["gap_recovery"] = gap_recovery
  result["joint_names"] = JOINT_NAMES
  groups = {k: np.searchsorted(AXES, v) for k, v in GROUPS.items()}
  if events:
    use = events["admitted"] & (np.r_[True, np.diff(events["stamp_ns"]) > 0])
    result["joints"] = joint_comparison(
      {"ns": events["stamp_ns"][use], "q": events["position"][use]},
      {"ns": rows["decision_ns"], "q": cmd[..., 0]},
      {"ns": clock, "q": q[:, AXES]},
      (int(raw_ns[0]), int(raw_ns[-1])),
      groups,
    )
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", nargs="*", type=Path)
  parser.add_argument("--real-bag", type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--native", type=Path, default=NATIVE)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  summary = {}
  if args.real_bag:
    summary["recorded_200hz"] = real_reference(args.real_bag)
  if args.inputs:
    ik, controller = (
      CONFIG / "analytic_ik_service_node.yaml",
      CONFIG / "controller.yaml",
    )
    teacher = args.native / "libmz2603_distillation_native.so"
    executor = args.native / "libmz2603_acceleration_executor.so"
    inputs = (ik, controller, teacher, executor, ASSET_URDF)
    fingerprints = {p.name: digest(p) for p in inputs}
    params = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"]
    with ExitStack() as stack:
      worlds = []
      for path in args.inputs:
        ep = read_episode(path)
        worlds.append(
          World(
            path,
            ep,
            stack.enter_context(
              NativeController(
                teacher, ik, controller, ASSET_URDF, origin_ns=ep.origin_ns
              )
            ),
            stack.enter_context(
              NativeAccelerationExecutor(executor, controller, ASSET_URDF)
            ),
          )
        )
      limits = simulate(stack, worlds, args.device)
      summary["simulated"] = [
        summarize(world, args.out, limits, params) for world in worlds
      ]
    if fingerprints != {p.name: digest(p) for p in inputs}:
      raise RuntimeError("A loaded file changed during the run")
    summary["sha256"] = fingerprints
  (args.out / "metrics.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
  )
  print(f"Wrote {args.out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
  main()
