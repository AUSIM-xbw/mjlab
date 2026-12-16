"""Independent Validation68 closed loop with A1 or the frozen A0 teacher."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mz2603_mlp_collect import DT, WIDTH, Parallel, Physics
from mz2603_rl_validation_score import score_run

from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics, teacher_files
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root
from mjlab.tasks.mz2603_teleop.native import assets
from mjlab.tasks.mz2603_teleop.rewards import WAIST_CHANNELS
from mjlab.tasks.mz2603_teleop.validation import prepare


@torch.inference_mode()
def run(dest, threads, revision="A1"):
  if threads <= 0:
    raise ValueError("Need a positive thread count")
  root = h50_root()
  files = teacher_files(root, revision)
  rows = prepare()
  episodes = [read_npz(checked(r["input"], r["input_sha256"])) for r in rows]
  if any(ep.initial_state_source != "measured" for ep in episodes):
    raise ValueError("Missing initial feedback")
  native, executor = files.native, files.executor
  assets(root)  # Same robot and gains as the physical policy replay.
  bridge = checked(root / "lanes.so", read(root / "freeze/abi.json")["library"])
  (dest / "Teacher").mkdir(parents=True, exist_ok=False)
  digest = sha(native)
  dump(
    dest / "recipe.json",
    dict(
      rows=rows,
      teacher=files.provenance,
      ik_config=str(files.ik),
      controller_config=str(files.controller),
      executor=str(executor),
      models={"Teacher": dict(path=str(native), sha256=digest)},
      executor_sha256=sha(executor),
      bridge_sha256=sha(bridge),
      threads=threads,
      waist_channels=WAIST_CHANNELS,
      dt_ns=DT,
      physics_ns=1_000_000,
      teacher_only=True,
      dagger=False,
      test_opened=False,
    ),
  )
  n = len(rows)
  t = max(r["ticks"] for r in rows)
  with ExitStack() as stack:
    batch = Parallel(root, stack, episodes, threads, files=files)
    sim = Physics(stack, episodes)
    batch.start(sim.state)
    yaw = sim.env.sim.mj_model.actuator("robot/motor_Waist1_Joint")
    if yaw.gear[0] != 1:
      raise ValueError("Unexpected yaw transmission")
    waist = next(
      a
      for a in sim.env.scene["robot"].actuators
      if isinstance(a, ParallelWaistActuator)
    )
    label = np.empty((t, n, WIDTH), np.float32)
    state = np.empty((t + 1, n, 59), np.float32)
    receipt = np.empty((t, n, 4, 16), np.float64)
    contact = np.empty((t, n), np.float32)
    effort = np.empty((t, n, len(WAIST_CHANNELS)), np.float32)
    state[0] = sim.state
    start = monotonic()
    for k in range(t):
      receipt[k] = batch.tick(sim.state, label[k])
      state[k + 1], contact[k], done = sim.advance(receipt[k])
      force = sim.env.sim.data.actuator_force
      effort[k] = (
        torch.cat(
          (
            force[:, yaw.id : yaw.id + 1],
            waist.structural_motor_effort,
            force[:, waist.global_actuator_ids],
          ),
          dim=1,
        )
        .cpu()
        .numpy()
      )
      for j, lane in enumerate(batch.lanes):
        if k < lane.ticks and (lane.error or done[j]):
          raise RuntimeError(
            f"{revision} {rows[j]['id']} tick {k} failed {lane.error!r}"
          )
      if (k + 1) % 1000 == 0 or k + 1 in (100, t):
        print(f"{revision} {k + 1}/{t} elapsed {monotonic() - start:.1f}s", flush=True)
    for j, (lane, r) in enumerate(zip(batch.lanes, rows, strict=True)):
      m = r["ticks"]
      if lane.ticks != m or lane.next != r["samples"] or lane.next != lane.count:
        raise ValueError("Missing Teacher inputs")
      x = label[:m, j]
      ik = batch.labels(j)
      np.testing.assert_array_equal(ik["ik_stamp"], np.arange(lane.next) * DT)
      path = dest / "Teacher" / f"{r['id']}.npz"
      np.savez(
        path,
        decision_ns=np.arange(m) * DT,
        body_state_ns=np.arange(m + 1) * DT,
        body_state=state[: m + 1, j],
        receipt=receipt[:m, j],
        contact=contact[:m, j],
        waist_effort_nm=effort[:m, j],
        teacher=x,
        raw_acceleration=x[:, :16],
        **ik,
      )
      dump(
        path.with_suffix(".json"),
        dict(
          r,
          model="Teacher",
          revision=revision,
          model_sha256=digest,
          complete=True,
          failure=None,
          processed=lane.next,
          admitted=int(ik["ik_admitted"].sum()),
          ik_diagnostics=ik_diagnostics(ik, lane.next),
          unmatched=int(x[:, 272].sum()),
          wrong_period=int(x[:, 273].sum()),
          pack=str(path),
          sha256=sha(path),
        ),
      )
  if teacher_files(root, revision) != files:
    raise ValueError("Teacher assets changed during replay")
  print("Completed", revision, n, sum(r["samples"] for r in rows), flush=True)
  score_run(dest, rows)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dest", type=Path)
  parser.add_argument("--threads", type=int, default=10)
  parser.add_argument("--teacher", choices=("A1", "A0"), default="A1")
  args = parser.parse_args()
  run(args.dest.resolve(), args.threads, args.teacher)
