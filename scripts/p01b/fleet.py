"""Schedule CPU-native lanes in parallel with one shared P2 GPU batch.

Each policy retains its original inference batch. All buffers and executor contexts
are private per input. CPU workers are forked before the parent initializes CUDA.
"""

import argparse
import multiprocessing as mp
import random
from contextlib import ExitStack
from time import monotonic
from typing import Any

import numpy as np
import torch
from benchmark_v1.common import episode, load, read, save, wavepath
from benchmark_v1.runtime import (
  Physics,
  check_runtime,
  configure,
  efforts,
  shoulder_reader,
)
from p01.base import AX, ROOT
from p01.features import Kinematics
from p01.plant import assets

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

from .common import PB, REPORT, SOURCE, endpoints, name
from .replay import FIELDS, MODEL, execute, get_net, record, schedule
from .runtime import Lane


def native(pipe, online=0, preview=False, read_episode=None, output=None):
  from .collect import store

  g = Kinematics()
  cfg = assets()
  while True:
    job = pipe.recv()
    if not job:
      return
    tag, key, cases, proof, initial = job
    base = output if output is not None else PB
    dest = (
      base / "online" / tag / f"round{online}" if online else base / "replays" / tag
    )
    with ExitStack() as stack:
      lanes = []
      for c, v in zip(cases, initial, strict=True):
        lane = Lane(
          stack,
          g,
          cfg,
          read_episode(c)
          if read_episode
          else episode(ROOT if online or preview else SOURCE, c),
          v,
          540 if preview else proof or c["ticks"],
          bool(online),
          None,
        )
        lane.uid = c["id"]
        lanes.append(lane)
      active = set(range(len(lanes)))
      cmd = np.zeros((len(lanes), 4, 16))
      x = np.empty((len(lanes), 514), np.float32)
      k = 0
      while True:
        x.fill(0)
        ids = sorted(active)
        ticks = {}
        for j in ids:
          lane = lanes[j]
          ticks[j] = lane.observe(k)
          if lane.w["ready"][k]:
            x[j] = lane.x[k]
        pipe.send((len(ids), x))
        pred = pipe.recv()
        if pred is None:
          break
        for j in ids:
          cmd[j] = lanes[j].execute(k, pred[j], ticks[j])
        pipe.send(cmd)
        state, contact, done, tor, sh, detach = pipe.recv()
        for j in ids:
          lane = lanes[j]
          w = lane.w
          w["body_state"][k + 1] = state[j]
          w["contact_mm"][k] = contact[j]
          w["waist_nm"][k] = tor[j]
          w["shoulders"][k] = sh[j]
          lane.reason = "physics" if done[j] else "detachment" if detach[j] else ""
          w["failed"][k] = bool(lane.reason)
          if lane.reason or k + 1 == lane.n:
            lane.finish(k + 1)
            active.remove(j)
            cmd[j, 1:] = 0
        k += 1
      assert not active
      if preview:
        from .preview import diagnose

        diagnose(tag, key, lanes)
      for c, lane in zip(cases, lanes, strict=True):
        if preview:
          continue
        if proof:
          ref = load(dest / (c["id"] + ".npz") if online else wavepath(dest, MODEL, c))
          fields = FIELDS + (
            "raw axis status ik_stamp ik_result teacher_admitted".split()
            if online
            else []
          )
          for key0 in fields:
            data = lane.w[key0]
            np.testing.assert_array_equal(data, ref[key0][: len(data)], err_msg=key0)
        elif online:
          store(dest, c, lane, key, tag, online)
        else:
          record(dest, c, lane, g.g, key, tag)
    pipe.send("done")
    del lanes, lane, w


@torch.no_grad()
def batch(parties, proof, online=0, preview=False, read_episode=None):
  t = monotonic()
  eps = []
  blocks = []
  for _pipe, _net, _tag, _key, cases in parties:
    j = len(eps)
    if read_episode is None:
      eps.extend(episode(ROOT if online or preview else SOURCE, c) for c in cases)
    else:
      eps.extend(read_episode(c) for c in cases)
    blocks.append(slice(j, len(eps)))
  count = len(eps)
  rule = DetachmentRule.from_config()
  print("PARALLEL", len(parties), count, parties[0][-1][0]["id"])
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    assert check_runtime(sim.env) == read(ROOT / "runtime-0.json")["runtime"]
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    pipes = []
    for (pipe, _net, tag, key, cases), s in zip(parties, blocks, strict=True):
      pipe.send((tag, key, cases, proof, sim.state[s]))
      pipes.append(pipe)
    streak = np.zeros((count, 16), int)
    shared = read_episode is not None and all(
      item[1] is parties[0][1] for item in parties
    )
    k = 0
    while True:
      rows = [pipe.recv() for pipe in pipes]
      n = sum(u for u, _ in rows)
      if not n:
        for pipe in pipes:
          pipe.send(None)
        break
      x = torch.from_numpy(np.concatenate([x for _, x in rows])).cuda()
      output = (
        parties[0][1](x)
        if shared
        else torch.cat([item[1](x[s]) for item, s in zip(parties, blocks, strict=True)])
      )
      pred = output.double().cpu().numpy()
      for pipe, s in zip(pipes, blocks, strict=True):
        pipe.send(pred[s])
      cmd = np.concatenate([pipe.recv() for pipe in pipes])
      state, contact, done = sim.advance(cmd)
      tor, sh = motor(), centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AX])
      terminal = (streak >= rule.sustained_ticks).any(1)
      for pipe, s in zip(pipes, blocks, strict=True):
        pipe.send((state[s], contact[s], done[s], tor[s], sh[s], terminal[s]))
      k += 1
      if k % 500 == 0:
        print("TICK", k, n, round(monotonic() - t, 2))
    for pipe in pipes:
      assert pipe.recv() == "done"
  print("BATCH_DONE", k, count, round(monotonic() - t, 2))
  return monotonic() - t


def start_workers(tags, online=0, preview=False, read_episode=None, output=None):
  ctx = mp.get_context("fork")
  actors = []
  assert not torch.cuda.is_initialized()
  for tag in tags:
    master, worker = ctx.Pipe()
    proc = ctx.Process(
      target=native, args=(worker, online, preview, read_episode, output), daemon=True
    )
    proc.start()
    worker.close()
    actors.append((tag, master, proc))
  configure()
  seed = 4201 if online else 4202
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  return actors


def stop_workers(actors):
  for _, pipe, proc in actors:
    pipe.send(None)
    proc.join()
    assert proc.exitcode == 0


def main():
  p = argparse.ArgumentParser()
  p.add_argument("tags", nargs="+")
  p.add_argument("--proof", action="store_true")
  a = p.parse_args()
  if a.proof:
    assert a.tags == ["N0L0-BC-1024"]
    a.tags *= 2
  else:
    assert (REPORT / "preflight/parallel.json").exists()
    assert len(a.tags) == len(set(a.tags))
  actors = start_workers(a.tags)
  tasks = []
  specs = []
  for tag, pipe, _ in actors:
    spec = next(x for x in endpoints() if name(*x) == tag)
    net, item = get_net(*spec)
    chunks, key = schedule(*spec[1:], item)
    tasks.append((pipe, net, tag, key, chunks))
    specs.append(spec)
  timing: list[dict[str, Any]] = []
  # Quick-only and full endpoints can share Calibration8 and the final B1 batch.
  width = max(len(x[-1]) for x in tasks)
  for i in range(width):
    chunks = [
      x[-1][i]
      if len(x[-1]) == width
      else x[-1][0]
      if i == 0
      else x[-1][-1]
      if i == width - 1
      else []
      for x in tasks
    ]
    parties = []
    for task, cases in zip(tasks, chunks, strict=True):
      dest = PB / "replays" / task[2]
      paths = [wavepath(dest, MODEL, c).with_suffix(".json") for c in cases]
      if not a.proof and all(p.exists() for p in paths):
        continue
      assert a.proof or not any(p.exists() for p in paths)
      parties.append((*task[:-1], cases))
    if parties:
      elapsed = batch(parties, 96 if a.proof else None)
      timing.append(
        dict(
          chunk=i,
          seconds=elapsed,
          models=[x[2] for x in parties],
          ids_by_model={x[2]: [c["id"] for c in x[-1]] for x in parties},
        )
      )
    if a.proof:
      break
  stop_workers(actors)
  if a.proof:
    save(
      REPORT / "preflight/parallel.json",
      dict(batches=timing, steps=96, compared=FIELDS, match="array_equal"),
    )
    print("PARALLEL PASS")
    return
  for spec in specs:
    dest = PB / "replays" / name(*spec)
    save(dest / "parallel.json", timing)
    execute(*spec)
    meta = read(dest / "endpoint.json")
    meta.update(
      shared_batches=timing,
      postprocess_s=meta["seconds"],
      seconds=meta["seconds"]
      + sum(z["seconds"] for z in timing if dest.name in z["models"]),
    )
    save(dest / "endpoint.json", meta)
    save(REPORT / "benchmark" / dest.name / "endpoint.json", meta)
  print("FLEET COMPLETE", a.tags)


if __name__ == "__main__":
  main()
