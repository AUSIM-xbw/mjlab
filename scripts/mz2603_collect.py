"""Produce versioned, causal MZ2603 demonstrations from real target-pose episodes."""

import argparse
import hashlib
import json
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  FRAME_NAMES,
  HORIZON_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
  TARGET_NS,
)
from mjlab.tasks.mz2603_distillation.dataset import (
  Episode,
  discover_episodes,
  read_episode,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt, NativeController
from mjlab.tasks.mz2603_distillation.pipeline import ControllerPipeline
from mjlab.tasks.mz2603_distillation.target_completion import (
  COMPLETION_VERSION,
  CompletionSource,
)

REPO = Path(__file__).resolve().parents[1]
CONTROLLER_SOURCE = REPO / "controller-ik-source"
NATIVE_DIR = REPO / "artifacts/mz2603_distillation/native"
TASK_SRC = REPO / "src/mjlab/tasks/mz2603_distillation"
ASSET_URDF = REPO / (
  "src/mjlab/asset_zoo/robots/mz2603/xmls/"
  "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)
IK_CONFIG = (
  CONTROLLER_SOURCE / "mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
)
CONTROLLER_CONFIG = CONTROLLER_SOURCE / "controller/config/MZ2603_V1.1/controller.yaml"
SCENE = REPO / "src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml"
TEACHER_LIBRARY = NATIVE_DIR / "libmz2603_distillation_native.so"
EXECUTOR_LIBRARY = NATIVE_DIR / "libmz2603_acceleration_executor.so"
COLLECTION_ERRORS = (ValueError, RuntimeError, OSError, KeyError)


def digest(path: Path):
  with path.open("rb") as handle:
    return hashlib.file_digest(handle, "sha256").hexdigest()


@cache
def target_provenance():
  paths = [
    Path(__file__),
    TASK_SRC / "target_completion.py",
    TASK_SRC / "pipeline.py",
    TASK_SRC / "dataset.py",
  ]
  return {
    "target_completion": COMPLETION_VERSION,
    "source_sha256": {
      str(path.resolve().relative_to(REPO)): digest(path) for path in paths
    },
  }


def read_feedback(observations):
  feedback = observations["feedback"]
  if not isinstance(feedback, torch.Tensor):
    raise RuntimeError("Expected the flat MZ2603 feedback group")
  return feedback.cpu().numpy().copy()


class Recorder:
  """Disk shards do not reset any controller state."""

  def __init__(self, directory, shard_ticks):
    self.directory = directory
    self.shard_ticks = shard_ticks
    self.rows = []
    self.shards = 0
    self.ticks = 0
    self.episode = None
    self.target_rows = []

  def record_targets(self, events):
    self.target_rows.extend(events)

  def write_targets(self):
    if self.episode is None:
      return
    n = len(self.target_rows)
    if any(event.index != i for i, event in enumerate(self.target_rows)):
      raise ValueError("Recorded target events are not a contiguous causal prefix")
    ep = self.episode
    np.savez_compressed(
      self.directory / "targets.npz",
      stamp_ns=ep.stamp_ns[:n],
      available_ns=ep.available_ns[:n],
      poses=ep.poses[:n],
      effective_poses=np.asarray([e.pose for e in self.target_rows]).reshape(n, 3, 7),
      raw_valid=np.asarray([e.raw_valid for e in self.target_rows], dtype=bool).reshape(
        n, 2
      ),
      completion_source=np.asarray(
        [e.completion_source for e in self.target_rows], dtype=np.uint8
      ).reshape(n, 2),
      q0=ep.q0,
      v0=ep.v0,
    )

  def append(self, row):
    self.rows.append(row)
    self.ticks += 1
    if len(self.rows) >= self.shard_ticks:
      self.flush()

  def flush(self):
    if not self.rows:
      return
    payload: dict[str, Any] = {
      key: np.stack([row[key] for row in self.rows]) for key in self.rows[0]
    }
    np.savez_compressed(self.directory / f"trace_{self.shards:06d}.npz", **payload)
    self.shards += 1
    self.rows.clear()


@dataclass
class Rollout:
  episode: Episode
  pipeline: ControllerPipeline
  recorder: Recorder
  meta: dict[str, Any]
  ik_rows: list[dict[str, Any]] = field(default_factory=list)
  receipt: ExecutionReceipt | None = None

  @property
  def active(self) -> bool:
    return (
      "error" not in self.meta and self.recorder.ticks < self.meta["expected_ticks"]
    )


def start_episode(stack, args, source, directory, provenance, episode=None):
  directory.mkdir()
  recorder = Recorder(directory, args.shard_ticks)
  meta = {
    "schema_version": 2,
    "source": str(source.resolve()),
    "robot": "MZ2603_V1.1",
    "joint_names": JOINT_NAMES,
    "body_joint_names": PUBLIC_JOINT_NAMES,
    "target_pose_groups": FRAME_NAMES,
    "reference_frame": "base_link",
    "pose_format": "xyz_xyzw",
    "control_ns": CONTROL_NS,
    "target_ns": TARGET_NS,
    "playback_ns": PLAYBACK_NS,
    "horizon_ns": HORIZON_NS,
    "ik_offset_ns": 0,
    "roll_locked": True,
    "target_completion": COMPLETION_VERSION,
    "completion_source_codes": {
      item.name.lower(): int(item) for item in CompletionSource
    },
    "provenance": {**provenance, **target_provenance()},
    "result": "failed",
  }
  try:
    if episode is None:
      episode = read_episode(source)
    recorder.episode = episode
    meta.update(
      origin_ns=episode.origin_ns,
      initial_stamp_ns=episode.initial_stamp_ns,
      availability_source=episode.availability_source,
      measured_initial_roll=episode.measured_initial_roll,
      initial_state_source=episode.initial_state_source,
      skipped_initial_targets=episode.skipped_initial_targets,
      expected_ticks=episode.steps,
    )
    teacher = stack.enter_context(
      getattr(args, "teacher_factory", NativeController)(
        args.teacher_library,
        args.ik_config,
        args.controller_config,
        args.urdf,
        origin_ns=episode.origin_ns,
      )
    )
    executor = stack.enter_context(
      NativeAccelerationExecutor(
        args.executor_library, args.controller_config, args.urdf
      )
    )
    meta["solver_workers"] = teacher.solver_workers
    pipeline = ControllerPipeline(teacher, executor, episode.buffer())
    pipeline.reset()
    return Rollout(episode, pipeline, recorder, meta)
  except COLLECTION_ERRORS as error:
    meta["error"] = str(error)
    finish_episode(recorder, meta, [])
    return None


def finish_episode(recorder, meta, ik_rows):
  directory = recorder.directory
  recorder.flush()
  recorder.write_targets()
  if ik_rows:
    payload: dict[str, Any] = {
      key: np.stack([row[key] for row in ik_rows]) for key in ik_rows[0]
    }
    np.savez_compressed(directory / "ik_events.npz", **payload)
  meta.update(ticks=recorder.ticks, shards=recorder.shards, ik_events=len(ik_rows))
  if "error" not in meta and recorder.ticks == meta["expected_ticks"]:
    meta["result"] = "complete"
  if meta.get("data_source") == "dagger":
    meta["teacher_warmup_ticks"] = min(
      recorder.ticks, meta.get("student_start_tick", 0)
    )
    begin, end = meta.get("teacher_recovery_ticks", (0, 0))
    recovery = max(0, min(end, recorder.ticks) - begin)
    if "teacher_recovery_ticks" in meta:
      meta["teacher_recovery_executed_ticks"] = recovery
    meta["student_executed_ticks"] = (
      recorder.ticks - meta["teacher_warmup_ticks"] - recovery
    )
    if meta["result"] == "failed" and meta["student_executed_ticks"] > 0:
      meta["result"] = "partial"
  (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
  print(
    json.dumps(
      {
        "episode": directory.name,
        "ticks": recorder.ticks,
        "result": meta["result"],
        "error": meta.get("error"),
      }
    ),
    flush=True,
  )
  return meta["result"] == "complete"


def student_decision(
  pipeline,
  runner,
  now,
  feedback,
  events,
  predicted,
  *,
  student=True,
  tick=None,
  override=None,
):
  """Execute the designated actor and label its pre-decision state on the side."""
  n = len(PUBLIC_JOINT_NAMES)
  if tick is None:
    tick = pipeline.teacher.teacher_tick(now, feedback[:n], feedback[n : 2 * n], events)
  if student:
    q, v, a, start = runner.q, runner.v, runner.a, runner.endpoint
    if override is None:
      receipt, mode = runner.execute(now, predicted)
      selected = runner.selected_acceleration
    else:
      receipt, mode, selected = override
  else:
    q, v, a, start = (
      tick.position_start,
      tick.velocity_start,
      tick.previous_acceleration,
      tick.start_ns,
    )
    mode = runner.schedule.mode(now, runner.v)
    selected = tick.acceleration
    receipt = pipeline.executor.execute(tick, selected)
  if not all(
    np.array_equal(x, y)
    for x, y in (
      (tick.position_start, q),
      (tick.velocity_start, v),
      (tick.previous_acceleration, a),
      (tick.start_ns, start),
    )
  ):
    raise RuntimeError("Sidecar teacher did not start from actual Student state")
  # A fresh rollout has an independent runner/teacher and one sequential receipt
  # per physical decision. The sidecar must never commit a hypothetical command.
  if tick.sequence != receipt.sequence:
    raise RuntimeError("Teacher and student sequence differ")
  row = pipeline.record(now, events, tick, receipt, selected)
  row.update(
    execution_actor="student" if student else "teacher",
    student_mode=mode,
    student_acceleration=predicted,
    teacher_position_start=tick.position_start,
    teacher_velocity_start=tick.velocity_start,
    teacher_previous_acceleration=tick.previous_acceleration,
    teacher_integration_start_ns=tick.start_ns,
    teacher_integration_period_ns=tick.period_ns,
    position_start=q,
    velocity_start=v,
    previous_acceleration=a,
    integration_start_ns=start,
    integration_period_ns=receipt.endpoint_ns - start,
  )
  return receipt, row, tick.ik_events


def run_batch(
  env, rollouts, student_policy=None, detachment_rule=None, *, diagnostic=None
):
  if not np.isclose(env.step_dt, CONTROL_NS / 1e9, rtol=0, atol=1e-9) or not np.isclose(
    env.physics_dt, 0.001, rtol=0, atol=1e-9
  ):
    raise RuntimeError("mjlab must execute five 1 ms steps per 5 ms command")
  obs, _ = env.reset()
  feedback = read_feedback(obs)
  n = len(PUBLIC_JOINT_NAMES)
  for rollout, initial in zip(rollouts, feedback, strict=True):
    rollout.meta["reset_projection"] = {
      "max_abs_position_rad": float(np.max(np.abs(initial[:n] - rollout.episode.q0))),
      "max_abs_velocity_rad_s": float(
        np.max(np.abs(initial[n : 2 * n] - rollout.episode.v0))
      ),
    }
  action = env.action_manager.get_term("joint_acceleration")
  if not isinstance(action, JointAcceleration):
    raise RuntimeError("MZ2603 requires the native receipt action term")

  students = []
  if student_policy is not None:
    from mjlab.tasks.mz2603_distillation.rollout import StudentRunner, predict_batch

    students = [
      StudentRunner(student_policy, rollout.pipeline.executor, feedback[i])
      for i, rollout in enumerate(rollouts)
    ]
  streaks = np.zeros((len(rollouts), len(JOINT_NAMES)), dtype=np.int32)
  for step in range(max(rollout.meta["expected_ticks"] for rollout in rollouts)):
    pending = []
    now = step * CONTROL_NS
    predictions = {}
    diag_rows = {}
    if students:
      indices, inputs = [], []
      for i, rollout in enumerate(rollouts):
        if rollout.active:
          try:
            events = rollout.pipeline.advance_targets(now, feedback[i])
            inputs.append(students[i].prepare(now, feedback[i], events))
            indices.append(i)
          except COLLECTION_ERRORS as error:
            rollout.meta["error"] = str(error)
      if indices:
        runners = [students[i] for i in indices]
        if diagnostic is None:
          actions = predict_batch(runners, now, inputs)
        else:
          actions, diag_rows = diagnostic.decide(
            runners, now, inputs, indices, rollouts, feedback
          )
        predictions = dict(zip(indices, actions, strict=True))

    for i, rollout in enumerate(rollouts):
      if not rollout.active:
        continue
      try:
        if students:
          receipt, row, ik_results = student_decision(
            rollout.pipeline,
            students[i],
            now,
            feedback[i],
            rollout.pipeline.last_targets,
            predictions[i],
            student=step >= rollout.meta.get("student_start_tick", 0),
            **(diag_rows[i][0] if diagnostic is not None else {}),
          )
          if diagnostic is not None:
            row.update(diag_rows[i][1])
        else:
          receipt, row, ik_results = rollout.pipeline.step(
            now, feedback[i, :n], feedback[i, n : 2 * n], feedback=feedback[i]
          )
      except COLLECTION_ERRORS as error:
        rollout.meta["error"] = str(error)
        continue
      rollout.receipt = receipt
      pending.append((i, row, ik_results))
    if not pending:
      break

    receipts = []
    for i, rollout in enumerate(rollouts):
      if rollout.receipt is None:
        # A world that failed its first tick never contributes a recorded row.
        zero = np.zeros(len(JOINT_NAMES))
        rollout.receipt = rollout.pipeline.executor.integrate(
          zero, feedback[i, AXES], zero, 0, sequence=1
        )
      receipts.append(rollout.receipt)
    action.queue_receipts(receipts)
    applied = torch.as_tensor(
      np.stack([receipt.acceleration for receipt in receipts]),
      dtype=torch.float32,
      device=env.device,
    )
    obs, _, done, timeout, _ = env.step(applied)
    next_feedback = read_feedback(obs)
    terminal = (done | timeout).cpu().numpy()
    contact = env.scene["self_collision"].data
    # The history covers all five substeps. Keep separate maxima per world.
    penetration = (-contact.dist_history).clamp_min(0).flatten(1).amax(1).cpu().numpy()
    for i, row, ik_results in pending:
      rollout = rollouts[i]
      if terminal[i] or not np.isfinite(next_feedback[i]).all():
        rollout.meta["error"] = "Unexpected physical termination or nonfinite feedback"
        continue
      if students:
        try:
          # The final warmup receipt also enables following the imported state
          # on the takeover decision, including a startup-hold boundary.
          takeover = rollout.meta.get("student_start_tick", 0)
          rollout.pipeline.teacher.commit(
            receipts[i], independent_student=step + 1 >= takeover
          )
          students[i].accept(now, receipts[i])
        except COLLECTION_ERRORS as error:
          rollout.meta["error"] = str(error)
          continue
      row.update(
        body_state=feedback[i],
        body_state_next=next_feedback[i],
        contact_penetration_mm=float(penetration[i]) * 1000,
      )
      rollout.recorder.append(row)
      rollout.recorder.record_targets(rollout.pipeline.last_targets)
      rollout.ik_rows.extend(
        {"decision_ns": row["decision_ns"], **asdict(result)} for result in ik_results
      )
      if detachment_rule is not None and row["execution_actor"] == "student":
        receipt = receipts[i]
        measured_q = next_feedback[i, AXES]
        mask = detachment_rule.axis_mask(receipt.position, receipt.velocity, measured_q)
        streaks[i] = np.where(mask, streaks[i] + 1, 0)
        axes = np.flatnonzero(streaks[i] >= detachment_rule.sustained_ticks)
        if len(axes):
          rollout.meta["detachment"] = {
            "decision_ns": now,
            "endpoint_ns": now + CONTROL_NS,
            "student_executed_ticks": step + 1 - rollout.meta["student_start_tick"],
            "joints": [JOINT_NAMES[j] for j in axes],
            "nominal_q": receipt.position[axes].tolist(),
            "nominal_v": receipt.velocity[axes].tolist(),
            "actual_q": measured_q[axes].tolist(),
          }
          # Keep the triggering decision: its input, label, receipt and measured
          # endpoint are complete. Suppress only subsequent Student decisions.
          if step + 1 < rollout.meta["expected_ticks"]:
            rollout.meta["error"] = "severe_nominal_detachment"
    reset_ids = np.flatnonzero(terminal | ~np.isfinite(next_feedback).all(axis=1))
    if reset_ids.size:
      env.reset(env_ids=torch.as_tensor(reset_ids, device=env.device))
    feedback = next_feedback


@torch.inference_mode()
def collect_batch(args, sources, provenance):
  start = perf_counter()
  with ExitStack() as stack:
    rollouts = [
      rollout
      for source, directory in sources
      if (rollout := start_episode(stack, args, source, directory, provenance))
      is not None
    ]
    if not rollouts:
      return 0
    try:
      env = ManagerBasedRlEnv(
        make_mz2603_distillation_env_cfg(
          np.stack([rollout.episode.q0 for rollout in rollouts]),
          np.stack([rollout.episode.v0 for rollout in rollouts]),
        ),
        device=args.device,
      )
      stack.callback(env.close)
      run_batch(env, rollouts)
    except COLLECTION_ERRORS as error:
      for rollout in rollouts:
        if rollout.active:
          rollout.meta["error"] = str(error)
    completed = sum(
      finish_episode(rollout.recorder, rollout.meta, rollout.ik_rows)
      for rollout in rollouts
    )
  print(
    json.dumps(
      {
        "batch_episodes": len(sources),
        "batch_ticks": sum(rollout.recorder.ticks for rollout in rollouts),
        "elapsed_wall_s": perf_counter() - start,
      }
    ),
    flush=True,
  )
  return completed


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", type=Path, nargs="+")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--shard-ticks", type=int, default=4096)
  parser.add_argument(
    "--num-envs", type=int, default=1, help="Independent worlds per batch"
  )
  parser.add_argument("--teacher-library", type=Path, default=TEACHER_LIBRARY)
  parser.add_argument("--executor-library", type=Path, default=EXECUTOR_LIBRARY)
  parser.add_argument("--ik-config", type=Path, default=IK_CONFIG)
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  parser.add_argument("--urdf", type=Path, default=ASSET_URDF)
  args = parser.parse_args()
  if args.shard_ticks < 1 or args.num_envs < 1:
    parser.error("shard-ticks and num-envs must be positive")
  sources = discover_episodes(args.inputs)
  provenance = {
    "git_commit": subprocess.check_output(
      ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip(),
    **{
      name: digest(getattr(args, name))
      for name in (
        "teacher_library",
        "executor_library",
        "ik_config",
        "controller_config",
        "urdf",
      )
    },
    "scene": digest(SCENE),
  }
  args.out.mkdir(parents=True)
  completed = 0
  jobs = [
    (source, args.out / f"{i:06d}_{source.stem}") for i, source in enumerate(sources)
  ]
  for start in range(0, len(jobs), args.num_envs):
    completed += collect_batch(args, jobs[start : start + args.num_envs], provenance)
  print(f"Collected {completed}/{len(sources)} complete episodes", flush=True)
  if completed != len(sources):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
