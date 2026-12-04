"""Produce versioned, causal MZ2603 demonstrations from real target-pose episodes."""

import argparse
import hashlib
import json
import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import (
  CONTROL_NS,
  FRAME_NAMES,
  HORIZON_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
  TARGET_NS,
)
from mjlab.tasks.mz2603_distillation.dataset import discover_episodes, read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import NativeController
from mjlab.tasks.mz2603_distillation.pipeline import ControllerPipeline

REPO = Path(__file__).resolve().parents[1]
CONTROLLER_SOURCE = REPO / "controller-ik-source"
NATIVE_DIR = REPO / "artifacts/mz2603_distillation/native"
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


def digest(path: Path):
  with path.open("rb") as handle:
    return hashlib.file_digest(handle, "sha256").hexdigest()


def read_feedback(observations):
  feedback = observations["feedback"]
  if not isinstance(feedback, torch.Tensor):
    raise RuntimeError("Expected the flat MZ2603 feedback group")
  return feedback[0].cpu().numpy().copy()


class Recorder:
  """Disk shards do not reset any controller state."""

  def __init__(self, directory, shard_ticks):
    self.directory = directory
    self.shard_ticks = shard_ticks
    self.rows = []
    self.shards = 0
    self.ticks = 0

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


@torch.inference_mode()
def collect_episode(args, source, directory, provenance):
  directory.mkdir()
  recorder = Recorder(directory, args.shard_ticks)
  ik_rows = []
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
    "provenance": provenance,
    "result": "failed",
  }
  try:
    episode = read_episode(source)
    np.savez_compressed(
      directory / "targets.npz",
      stamp_ns=episode.stamp_ns,
      available_ns=episode.available_ns,
      poses=episode.poses,
      q0=episode.q0,
      v0=episode.v0,
    )
    meta.update(
      origin_ns=episode.origin_ns,
      initial_stamp_ns=episode.initial_stamp_ns,
      availability_source=episode.availability_source,
      measured_initial_roll=episode.measured_initial_roll,
      expected_ticks=episode.steps,
    )
    with ExitStack() as stack:
      teacher = stack.enter_context(
        NativeController(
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
      env = ManagerBasedRlEnv(
        make_mz2603_distillation_env_cfg(episode.q0[None], episode.v0[None]),
        device=args.device,
      )
      stack.callback(env.close)
      if not np.isclose(
        env.step_dt, CONTROL_NS / 1e9, rtol=0, atol=1e-9
      ) or not np.isclose(env.physics_dt, 0.001, rtol=0, atol=1e-9):
        raise RuntimeError("mjlab must execute five 1 ms steps per 5 ms command")
      pipeline = ControllerPipeline(teacher, executor, episode.buffer())
      pipeline.reset()
      obs, _ = env.reset()
      initial_feedback = read_feedback(obs)
      n = len(PUBLIC_JOINT_NAMES)
      meta["reset_projection"] = {
        "max_abs_position_rad": float(
          np.max(np.abs(initial_feedback[:n] - episode.q0))
        ),
        "max_abs_velocity_rad_s": float(
          np.max(np.abs(initial_feedback[n : 2 * n] - episode.v0))
        ),
      }
      action = env.action_manager.get_term("joint_acceleration")
      if not isinstance(action, JointAcceleration):
        raise RuntimeError("MZ2603 requires the native receipt action term")
      meta["solver_workers"] = teacher.solver_workers
      for step in range(episode.steps):
        feedback = read_feedback(obs)
        receipt, row, ik_results = pipeline.step(
          step * CONTROL_NS, feedback[:n], feedback[n : 2 * n]
        )
        action.queue_receipts([receipt])
        applied = torch.as_tensor(
          receipt.acceleration, dtype=torch.float32, device=env.device
        )[None]
        obs, _, done, timeout, _ = env.step(applied)
        next_feedback = read_feedback(obs)
        if (done | timeout).any() or not np.isfinite(next_feedback).all():
          raise RuntimeError("Unexpected physical termination or nonfinite feedback")
        contact = env.scene["self_collision"].data
        # The history covers all five physics substeps, not only the endpoint.
        penetration = (-contact.dist_history).clamp_min(0).max()
        row.update(
          body_state=feedback,
          body_state_next=next_feedback,
          contact_penetration_mm=float(penetration) * 1000,
        )
        recorder.append(row)
        ik_rows.extend(
          {"decision_ns": row["decision_ns"], **asdict(result)} for result in ik_results
        )
      meta["result"] = "complete"
  except (ValueError, RuntimeError, OSError, KeyError) as error:
    meta["error"] = str(error)
  finally:
    recorder.flush()
    if ik_rows:
      payload: dict[str, Any] = {
        key: np.stack([row[key] for row in ik_rows]) for key in ik_rows[0]
      }
      np.savez_compressed(directory / "ik_events.npz", **payload)
    meta.update(ticks=recorder.ticks, shards=recorder.shards, ik_events=len(ik_rows))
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


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", type=Path, nargs="+")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--shard-ticks", type=int, default=4096)
  parser.add_argument("--teacher-library", type=Path, default=TEACHER_LIBRARY)
  parser.add_argument("--executor-library", type=Path, default=EXECUTOR_LIBRARY)
  parser.add_argument("--ik-config", type=Path, default=IK_CONFIG)
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  parser.add_argument("--urdf", type=Path, default=ASSET_URDF)
  args = parser.parse_args()
  if args.shard_ticks < 1:
    parser.error("shard-ticks must be positive")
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
  for i, source in enumerate(sources):
    completed += collect_episode(
      args, source, args.out / f"{i:06d}_{source.stem}", provenance
    )
  print(f"Collected {completed}/{len(sources)} complete episodes", flush=True)
  if completed != len(sources):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
