"""Independent mjlab closed loop. Only explicitly named Train runs query a Teacher."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mz2603_mlp_collect import DT, WIDTH, Parallel, Physics, length

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics, teacher_files
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  Observer,
  measured,
  normalize,
  packets,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  observer_dir,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


class Arrivals:
  """Pack by (5 ms receive tick, lane) for replay. No access to future slots."""

  def __init__(self, eps, steps):
    b = len(eps)
    ticks = np.concatenate(
      [((ep.available_ns + DT - 1) // DT) * b + j for j, ep in enumerate(eps)]
    )
    order = np.argsort(ticks, kind="stable")
    self.edges = np.r_[0, np.cumsum(np.bincount(ticks, minlength=b * steps))].astype(
      np.int32
    )
    self.b = b
    self.s = np.concatenate([ep.stamp_ns for ep in eps])[order]
    self.r = np.concatenate([ep.available_ns for ep in eps])[order]
    self.index = np.concatenate([np.arange(len(ep.stamp_ns)) for ep in eps])[order]
    self.p = packets(np.concatenate([ep.poses for ep in eps])[order])

  def observe(self, host, i, z):
    b = self.b
    edges = self.edges[i * b : i * b + b + 1]
    lo = edges[0]
    span = slice(lo, edges[-1])
    x, f = host.run(
      z, self.s[span], self.r[span], self.p[span], edges - lo, online=True
    )
    valid = f[:, 0] >= 0
    f[valid, 0] = self.index[edges[:-1][valid] + f[valid, 0]]
    return x, f


class Policies:
  """Batch distinct candidates on separate physics lanes in one CUDA graph."""

  def __init__(self, models, n):
    self.models = []
    self.scale = None
    self.n = n
    for path in models.values():
      net, scale = load(path)
      if self.scale is None:
        self.scale = scale
      assert all(np.array_equal(self.scale[k], v) for k, v in scale.items())
      self.models.append(net.policy.export_model(scale["a_scale"]).cuda())
    self.x = torch.zeros((len(models) * n, 512), device="cuda")
    self.graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      for _ in range(3):
        self.predict()
      with torch.cuda.graph(self.graph, stream=stream):
        self.y = self.predict()
    torch.cuda.current_stream().wait_stream(stream)

  def predict(self):
    return torch.cat(
      [
        net(self.x[i * self.n : (i + 1) * self.n, : net.layout.dim])
        for i, net in enumerate(self.models)
      ]
    )

  def __call__(self, x):
    self.x.copy_(torch.from_numpy(normalize(x, self.scale)))
    self.graph.replay()
    return self.y.cpu().numpy()


def audit(state, cmd, pre):
  q = cmd[:, 0]
  v = cmd[:, 1]
  q0 = np.vstack((state[0, AXES], q[:-1]))
  v0 = np.vstack((np.zeros(16), v[:-1]))
  a0 = np.vstack((np.zeros(16), cmd[:-1, 3]))
  np.testing.assert_array_equal(pre, np.column_stack((q0, v0, a0)).astype(np.float32))
  dq = float(abs(q - q0 - 0.0025 * (v0 + v)).max())
  dv = float(abs(v - v0 - 0.005 * cmd[:, 3]).max())
  if max(dq, dv) > 1e-8 or not np.isfinite(state).all():
    raise RuntimeError("Executor history or state corruption")
  return dict(dq=dq, dv=dv, roll_rad=float(abs(state[:, 2]).max()))


@torch.inference_mode()
def run(
  root,
  rows,
  models,
  dest,
  *,
  dagger=False,
  threads=12,
  limit=None,
  teacher_only=False,
  files=None,
):
  started = monotonic()
  if dagger:
    verify(rows, root)
  if teacher_only and (dagger or models):
    raise ValueError("Standalone reference only")
  names = list(models) if models else ["Teacher"]
  for row in rows:
    if sha(row["input"]) != row["input_sha256"]:
      raise ValueError("Changed input")
  episodes = [read_episode(Path(r["input"])) for r in rows] * len(names)
  n = len(rows)
  b = len(episodes)
  t = max(map(length, episodes))
  if limit:
    t = min(t, limit)
  if t * b > (2200000 if (dagger or teacher_only) else 5000000):
    raise ValueError("Split the rollout batch")
  for ep, r in zip(episodes, rows * len(names), strict=True):
    assert r.get("ticks", length(ep)) == length(ep)
  print("run", names, n, t, "teacher_labels", dagger)
  with ExitStack() as stack:
    bounds = None if teacher_only else DetachmentRule.from_config()
    batch = Parallel(
      root, stack, episodes, threads, bounds=bounds, dagger=dagger, files=files
    )
    sim = Physics(stack, episodes)
    batch.start(sim.state)
    if not teacher_only:
      policy = Policies(models, n)
      events = Arrivals(episodes, t)
      host = Observer(observer_dir(), b)
      stack.callback(host.close)
    state = np.empty((t + 1, b, 59), np.float32)
    state[0] = sim.state
    cmd = np.empty((t, b, 4, 16), np.float64)
    pre = np.empty((t, b, 48), np.float32)
    raw = np.empty((t, b, 16), np.float32)
    selected = np.empty((t, b, 16), np.float64)
    flags = np.zeros((t, b, 16), np.int32)
    contact = np.zeros((t, b), np.float32)
    decisions = np.zeros((t, b, 4), np.int32)
    y = np.empty((t, b, WIDTH), np.float32) if batch.query else None
    print("ready", round(monotonic() - started, 2))
    start = monotonic()
    for i in range(t):
      request = None
      if not teacher_only:
        z = measured(sim.state, batch.receipt)
        pre[i] = z[:, 50:]
        x, signals = events.observe(host, i, z)
        decisions[i] = signals
        raw[i] = policy(x)
        hold = signals[:, 3].astype(bool)
        selected[i] = raw[i]
        selected[i, hold] = -batch.receipt[hold, 1] / 0.005
        request = selected[i]
      cmd[i] = batch.tick(sim.state, None if y is None else y[i], request)
      if teacher_only:
        assert y is not None
        raw[i] = y[i, :, :16]
        selected[i] = raw[i]
      flags[i] = batch.flags
      state[i + 1], contact[i], done = sim.advance(cmd[i])
      for j in np.flatnonzero(done):
        lane = batch.lanes[j]
        if not lane.error and i < lane.ticks:
          lane.error = f"physical termination at {i}".encode()
      if (i + 1) % 2000 == 0 or i + 1 == t:
        print(
          "tick",
          i + 1,
          "time_s",
          round(monotonic() - start, 2),
          "errors",
          sum(bool(lane.error) for lane in batch.lanes),
        )
    for j, lane in enumerate(batch.lanes):
      row = rows[j % n]
      tag = names[j // n]
      d = dest / tag
      d.mkdir(parents=True, exist_ok=True)
      key = d / str(row["id"])
      k = min(lane.ticks, t)
      meta = dict(
        row,
        model=tag,
        model_sha256=sha(models[tag]) if tag in models else None,
        dagger=dagger,
        ticks=k,
        complete=lane.ticks == k and not lane.error,
        failure=lane.error.decode(errors="replace") or None,
      )
      if lane.error:
        print("failure", tag, row["id"], lane.error)
        k = min(
          int(
            lane.error.decode().split()[-1]
            if lane.error.startswith(b"physical")
            else lane.error.decode().split(":")[0].split()[-1]
          ),
          k,
        )
        meta["ticks"] = k
      if k:
        extra: dict = {}
        if y is not None:
          extra.update(teacher=y[:k, j], **batch.labels(j))
          meta["ik_diagnostics"] = ik_diagnostics(extra, lane.next)
        if not teacher_only:
          meta["integration"] = audit(state[: k + 1, j], cmd[:k, j], pre[:k, j])
        path = key.with_suffix(".npz")
        np.savez(
          path,
          decision_ns=np.arange(k) * DT,
          body_state_ns=np.arange(k + 1) * DT,
          body_state=state[: k + 1, j],
          receipt=cmd[:k, j],
          raw_acceleration=raw[:k, j],
          selected_acceleration=selected[:k, j],
          constraint_flags=flags[:k, j],
          host=decisions[:k, j],
          contact=contact[:k, j],
          **extra,
        )
        meta.update(pack=str(path), sha256=sha(path))
      dump(key.with_suffix(".json"), meta)
    print("saved", b, "s", round(monotonic() - started, 2))


def validation(root):
  protocol = read(root / "freeze/protocol.json")
  return {
    g: [
      dict(
        id=r["id"],
        input=str(Path(protocol["base"]) / "reference" / g / f"{r['id']}.npz"),
        input_sha256=r["sha256"],
        ticks=r["ticks"],
        source_sha256=r["source_sha256"],
        cohort=g,
        split="validation",
      )
      for r in records
    ]
    for g, records in protocol["validation"].items()
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("name")
  parser.add_argument("models", nargs="*")
  parser.add_argument("--screen", type=int)
  parser.add_argument("--limit", type=int)
  parser.add_argument("--train", type=Path)
  parser.add_argument("--threads", type=int, default=12)
  parser.add_argument("--batch", type=int, default=120)
  parser.add_argument("--reference", action="store_true")
  parser.add_argument("--teacher", choices=("A1", "A0"), default="A1")
  parser.add_argument("--raw", type=Path)
  args = parser.parse_args()
  root = args.root
  models = {tag: Path(path) for tag, path in (v.split("=", 1) for v in args.models)}
  assert bool(models) != args.reference
  if args.train:
    assert not args.raw and not args.reference
    rows = read(args.train)
    verify(rows, root)
  elif args.raw:
    rows = read(args.raw)
  else:
    val = validation(root)
    rows = val["fixed"][: args.screen] + val["new"][: args.screen]
  dest = root / "runs" / args.name
  files = teacher_files(root, args.teacher) if args.reference or args.train else None
  dest.mkdir(exist_ok=True)
  recipe = dict(
    rows=rows,
    models={k: dict(path=str(v), sha256=sha(v)) for k, v in models.items()},
    teacher_only=args.reference,
    limit=args.limit,
    threads=args.threads,
    dagger=bool(args.train),
    batch=args.batch,
    lanes=sha(root / "lanes.so"),
    host=sha(observer_dir() / "observer.so"),
    target_pose_buffer=BUFFER_VERSION,
  )
  if files is not None:
    recipe["teacher"] = files.provenance
  if (dest / "recipe.json").exists():
    if read(dest / "recipe.json") != recipe:
      raise ValueError("Run already exists with different parameters")
  else:
    dump(dest / "recipe.json", recipe)
  for begin in range(0, len(rows), args.batch):
    subset = rows[begin : begin + args.batch]
    if all(
      (dest / tag / f"{e['id']}.json").exists()
      for tag in (list(models) or ["Teacher"])
      for e in subset
    ):
      continue
    run(
      root,
      subset,
      models,
      dest,
      dagger=bool(args.train),
      threads=args.threads,
      limit=args.limit,
      teacher_only=args.reference,
      files=files,
    )


if __name__ == "__main__":
  main()
