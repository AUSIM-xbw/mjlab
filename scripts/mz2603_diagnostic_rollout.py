"""Run diagnostic actions in the same native, causal physical collection loop."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_collect import (
  ASSET_URDF,
  CONTROLLER_CONFIG,
  EXECUTOR_LIBRARY,
  IK_CONFIG,
  SCENE,
  TEACHER_LIBRARY,
  digest,
  finish_episode,
  run_batch,
  start_episode,
)
from mz2603_dagger import from_trace

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.native import NativeController
from mjlab.tasks.mz2603_distillation.rollout import predict_batch
from mjlab.tasks.mz2603_distillation.training import load_policy


class DiagnosticRollout:
  """Adapt a batched inference or native action intervention to the recorder."""

  def __init__(self, intervention):
    self.intervention = intervention

  def decide(self, runners, now, inputs, indices, rollouts, feedback):
    hooks = self.intervention
    if hasattr(hooks, "before_teacher"):
      hooks.before_teacher(runners, now, inputs, indices, rollouts)
    ticks = []
    n = len(PUBLIC_JOINT_NAMES)
    for i, (_, _, events) in zip(indices, inputs, strict=True):
      if hasattr(hooks, "teacher_tick"):
        tick = hooks.teacher_tick(i, rollouts[i], now, feedback[i], events)
      else:
        tick = rollouts[i].pipeline.teacher.teacher_tick(
          now, feedback[i, :n], feedback[i, n : 2 * n], events
        )
      ticks.append(tick)
    if hasattr(hooks, "predict"):
      actions, out = hooks.predict(runners, now, inputs, ticks)
    else:
      actions, out = predict_batch(runners, now, inputs), None
    rows = {}
    for b, (i, runner, action, tick) in enumerate(
      zip(indices, runners, actions, ticks, strict=True)
    ):
      override = (
        hooks.execute(i, runner, now, action, tick, out, b)
        if hasattr(hooks, "execute")
        else None
      )
      fields = hooks.fields(i, now, tick, out, b) if hasattr(hooks, "fields") else {}
      rows[i] = ({"tick": tick, "override": override}, fields)
    return actions, rows


@torch.inference_mode()
def run_diagnostic(
  episodes,
  out,
  checkpoint,
  diagnostic,
  *,
  stop_ticks=None,
  names=None,
  lane_metadata=None,
  device="cuda:0",
  policy_device="cpu",
  teacher_library=TEACHER_LIBRARY,
  teacher_factory=NativeController,
  executor_library=EXECUTOR_LIBRARY,
):
  """Replay each source from reset, record each diagnostic lane as a Trace v2."""
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)
  episodes = [Path(p) for p in episodes]
  names = names if names is not None else [p.name for p in episodes]
  stops = stop_ticks if stop_ticks is not None else [None] * len(episodes)
  metadata = lane_metadata if lane_metadata is not None else [{} for _ in episodes]
  model = load_policy(Path(checkpoint), policy_device)[0].eval()
  args = SimpleNamespace(
    teacher_library=Path(teacher_library),
    teacher_factory=teacher_factory,
    executor_library=Path(executor_library),
    ik_config=IK_CONFIG,
    controller_config=CONTROLLER_CONFIG,
    urdf=ASSET_URDF,
    shard_ticks=1200,
  )
  provenance = {
    **{
      k: digest(getattr(args, k))
      for k in (
        "teacher_library",
        "executor_library",
        "ik_config",
        "controller_config",
        "urdf",
      )
    },
    "checkpoint_sha256": digest(Path(checkpoint)),
    "scene": digest(SCENE),
    "diagnostic_source": digest(Path(__file__)),
  }
  results = []
  with ExitStack() as stack:
    worlds = []
    for path, name, stop, extra in zip(episodes, names, stops, metadata, strict=True):
      source = from_trace(path, None)
      w = start_episode(
        stack, args, Path(source.source), out / name, provenance, source
      )
      if w is None:
        raise RuntimeError(f"Cannot start diagnostic lane {name}")
      if stop is not None:
        if not 0 < stop <= source.steps:
          raise ValueError(f"Requested {stop} ticks for {source.steps}-tick source")
        w.meta["expected_ticks"] = int(stop)
      w.meta.update(
        bc_parent=str(path.resolve()),
        data_source="physical_diagnostic",
        student_start_tick=0,
      )
      w.meta.update(extra)
      worlds.append(w)
    env = ManagerBasedRlEnv(
      make_mz2603_distillation_env_cfg(
        np.stack([w.episode.q0 for w in worlds]),
        np.stack([w.episode.v0 for w in worlds]),
      ),
      device=device,
    )
    stack.callback(env.close)
    run_batch(env, worlds, model, diagnostic=DiagnosticRollout(diagnostic))
    for w in worlds:
      results.append(finish_episode(w.recorder, w.meta, w.ik_rows))
  if not all(results):
    raise RuntimeError(
      f"Incomplete diagnostic lanes: {[n for n, ok in zip(names, results, strict=True) if not ok]}"
    )
  return [out / n for n in names]
