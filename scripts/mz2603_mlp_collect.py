"""Batch the frozen native ABI across independent mjlab physics lanes."""

import argparse
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mz2603_collect import read_feedback
from mz2603_teacher_acceptance import TAIL_NS, initial_conditions

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.holdout import reject_validation
from mjlab.tasks.mz2603_distillation.native import (
  NativeController,
  _IkResult,
  _TeacherFrame,
)
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics, teacher_files
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

CFG = profile.CONTROLLER
ASSET_URDF = profile.URDF
DT = 5_000_000
PTR = C.c_void_p
WIDTH = 274


class Lane(C.Structure):
  _fields_ = (
    [
      (k, PTR)
      for k in (
        "teacher",
        "teacher_step",
        "commit",
        "teacher_error",
        "step",
        "report",
        "executor_error",
        "executor",
      )
    ]
    + [(k, C.c_int64) for k in ("ticks", "count", "next")]
    + [(k, PTR) for k in ("poses", "stamp", "arrival", "results")]
    + [("error", C.c_char * 256)]
  )


def ptr(symbol):
  return C.cast(symbol, PTR)


def length(ep):
  return int((max(ep.available_ns[-1], ep.stamp_ns.max() + TAIL_NS) + DT - 1) // DT)


def student_executor(root):
  meta = read(root / "freeze/protocol.json")
  record = read(Path(meta["base"]) / "reference/inputs.json")["executor"]
  path = Path(record["path"])
  if sha(path) != record["sha256"]:
    raise ValueError(f"Changed student executor {path}")
  return path


def paths(root):
  """Historical H50 callers are pinned to A0."""
  files = teacher_files(root, "A0")
  return files.native, files.executor, student_executor(root)


class Parallel:
  def __init__(
    self, root, stack, eps, threads, *, bounds=None, dagger=False, files=None
  ):
    self.student = bounds is not None
    self.query = not self.student or dagger
    self.eps = eps
    b = len(eps)
    self.b = b
    self.threads = min(threads, b)
    self.lanes = (Lane * b)()
    self.buffer = []
    self.ik = []
    self.dll = C.CDLL(str((root / "lanes.so").resolve()))
    if not self.dll.check_lane_abi(
      C.sizeof(Lane), C.sizeof(_TeacherFrame), C.sizeof(_IkResult), WIDTH
    ):
      raise RuntimeError("Batch ABI mismatch")
    self.call = self.dll.advance_lanes
    self.call.argtypes = [PTR, C.c_int, C.c_int, C.c_int64] + [PTR] * 5
    self.call.restype = None
    if files is None:
      files = teacher_files(root, "A1" if self.query else "A0")
    se = student_executor(root) if self.student else None
    for lane, ep in zip(self.lanes, eps, strict=True):
      lane.ticks = length(ep)
      if self.query:
        teacher = stack.enter_context(
          NativeController(
            files.native, files.ik, files.controller, files.urdf, origin_ns=ep.origin_ns
          )
        )
        if teacher.playback_delay_ns != 25_000_000 or teacher.ik_offset_ns != 0:
          raise ValueError("Expected 25 ms playback and original IK target stamps")
        lane.teacher = teacher.handle
        lane.teacher_step = ptr(teacher.dll.mz2603_teacher_step)
        lane.commit = ptr(
          teacher.dll.mz2603_commit_student_execution
          if dagger
          else teacher.dll.mz2603_commit_execution
        )
        lane.teacher_error = ptr(teacher.dll.mz2603_error)
        lane.count = len(ep.stamp_ns)
        raw = (_IkResult * lane.count)()
        self.ik.append(raw)
        arr = (
          np.ascontiguousarray(ep.poses, np.float64),
          np.ascontiguousarray(ep.stamp_ns, np.int64),
          np.ascontiguousarray(ep.available_ns, np.int64),
        )
        self.buffer.append(arr)
        lane.poses, lane.stamp, lane.arrival = (a.ctypes.data for a in arr)
        lane.results = C.addressof(raw)
      if bounds is None:
        executor = stack.enter_context(
          NativeAccelerationExecutor(files.executor, files.controller, files.urdf)
        )
      else:
        assert se is not None
        executor = stack.enter_context(
          NativeAccelerationExecutor(
            se,
            CFG,
            ASSET_URDF,
            effective_limits=np.column_stack((bounds.lower, bounds.upper)),
            recovery_limit_rad=0.030,
          )
        )
        lane.report = ptr(executor.dll.mz2603_executor_step_report_16)
      lane.executor = executor.handle
      lane.step = ptr(executor.dll.mz2603_executor_step_16)
      lane.executor_error = ptr(executor.dll.mz2603_executor_error)
    self.receipt = np.zeros((b, 4, 16), np.float64)
    self.flags = np.zeros((b, 16), np.int32)
    self.i = 0

  def start(self, state):
    self.receipt[:, 0] = state[:, AXES]

  def tick(self, state, labels=None, actions=None):
    b = self.b
    obs = np.ascontiguousarray(state, np.float64)
    assert obs.shape == (b, 59)
    assert self.student == (actions is not None) and self.query == (labels is not None)
    if actions is not None:
      actions = np.ascontiguousarray(actions, np.float64)
      assert actions.shape == (b, 16) and np.isfinite(actions).all()
    if labels is not None:
      assert (
        labels.shape == (b, WIDTH)
        and labels.flags.c_contiguous
        and labels.dtype == np.float32
      )
      labels.fill(0)
    self.call(
      self.lanes,
      b,
      self.threads,
      self.i,
      obs.ctypes.data,
      None if actions is None else actions.ctypes.data,
      self.receipt.ctypes.data,
      None if labels is None else labels.ctypes.data,
      self.flags.ctypes.data,
    )
    self.i += 1
    return self.receipt

  def labels(self, j):
    ik: np.ndarray = np.frombuffer(self.ik[j], dtype=np.dtype(_IkResult))
    assert len(ik) == self.lanes[j].count
    return dict(
      ik_stamp=ik["stamp"],
      ik_result=ik["result"],
      ik_admitted=ik["admitted"],
      ik_q=ik["position"][:, AXES],
      ik_elbow=ik["elbow_angle"],
      ik_residual=ik["residual"],
    )


class Physics:
  def __init__(self, stack, eps):
    q, v, self.limits = initial_conditions(eps)
    self.env = ManagerBasedRlEnv(
      make_mz2603_distillation_env_cfg(q, v), device="cuda:0"
    )
    stack.callback(self.env.close)
    assert np.allclose((self.env.step_dt, self.env.physics_dt), (0.005, 0.001))
    self.state = read_feedback(self.env.reset()[0])
    term = self.env.action_manager.get_term("joint_acceleration")
    assert isinstance(term, JointAcceleration)
    self.term = term

  def advance(self, cmd):
    # Same four arrays as JointAcceleration.queue_receipts, one batched transfer.
    targets = torch.as_tensor(cmd).to(self.term._raw_action)
    assert self.term._queued is None
    self.term._queued = targets.unbind(1)
    obs, _, done, timeout, _ = self.env.step(targets[:, 3])
    self.state = read_feedback(obs)
    contact = self.env.scene["self_collision"].data.dist_history
    penetration = (-contact).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
    terminal = (done | timeout).cpu().numpy() | ~np.isfinite(self.state).all(axis=1)
    return self.state, penetration, terminal


def proof(root, files):
  picked = read(root / "freeze/existing.json")[:4]
  eps = [read_episode(Path(r["input"])) for r in picked]
  native, te = files.native, files.executor
  with ExitStack() as stack:
    lanes = Parallel(root, stack, eps, 4, files=files)
    teachers = [
      stack.enter_context(
        NativeController(native, files.ik, CFG, ASSET_URDF, origin_ns=ep.origin_ns)
      )
      for ep in eps
    ]
    executors = [
      stack.enter_context(NativeAccelerationExecutor(te, CFG, ASSET_URDF)) for _ in eps
    ]
    buffers = [ep.buffer() for ep in eps]
    states = []
    for row in picked:
      with np.load(row["pack"]) as f:
        n = len(f["decision_ns"])
        s = np.zeros((n, 59))
        s[:, AXES] = f["state_q"][:n]
        s[:, 19 + AXES] = f["state_v"][:n]
        states.append(s)
    labels = np.empty((len(eps), WIDTH), np.float32)
    n = min(512, min(map(len, states)))
    for i in range(n):
      now = i * DT
      state = np.stack([s[i] for s in states])
      cmds = lanes.tick(state, labels)
      for j, t in enumerate(teachers):
        assert not lanes.lanes[j].error, lanes.lanes[j].error
        tick = t.teacher_tick(
          now, state[j, :19], state[j, 19:38], buffers[j].advance(now)
        )
        c = executors[j].execute(tick, tick.acceleration)
        t.commit(c)
        np.testing.assert_array_equal(
          cmds[j], np.stack([c.position, c.velocity, c.effort, c.acceleration])
        )
        for k, a in enumerate(
          (
            tick.acceleration,
            tick.position_start,
            tick.velocity_start,
            tick.previous_acceleration,
            tick.status,
          )
        ):
          np.testing.assert_array_equal(
            labels[j, k * 16 : k * 16 + 16], a.astype(np.float32)
          )
        for ik in tick.ik_events:
          raw = lanes.ik[j][ik.event_id]
          assert (
            raw.stamp == ik.stamp_ns
            and raw.result == ik.result
            and raw.admitted == ik.admitted
          )
          np.testing.assert_array_equal(np.array(raw.position)[AXES], ik.position)
    report = dict(
      ids=[r["id"] for r in picked],
      ticks=n * len(eps),
      equal=[
        "q",
        "v",
        "effort",
        "a_applied",
        "a_raw_fp32",
        "nominal_fp32",
        "status",
        "ik",
      ],
      library=sha(root / "lanes.so"),
    )
    if files.revision == "A0":
      dump(root / "freeze/abi.json", report)
    else:
      dump(root / "freeze/abi_A1.json", dict(report, teacher=files.provenance))
    print("ABI exact", report)


@torch.inference_mode()
def collect(root, rows, threads, out, files):
  for row in rows:
    reject_validation(row)
  start = monotonic()
  eps = [read_episode(root / "prepared" / r["input"]) for r in rows]
  b = len(eps)
  t = max(map(length, eps))
  with ExitStack() as stack:
    lanes = Parallel(root, stack, eps, threads, files=files)
    sim = Physics(stack, eps)
    lanes.start(sim.state)
    y = np.empty((t, b, WIDTH), np.float32)
    states = np.empty((t + 1, b, 59), np.float32)
    commands = np.empty((t, b, 4, 16), np.float64)
    contact = np.empty((t, b), np.float32)
    states[0] = sim.state
    print("physics", b, t, "init s", round(monotonic() - start, 2))
    begin = monotonic()
    for i in range(t):
      commands[i] = lanes.tick(sim.state, y[i])
      states[i + 1], contact[i], done = sim.advance(commands[i])
      for j in np.flatnonzero(done):
        lane = lanes.lanes[j]
        if not lane.error and i < lane.ticks:
          lane.error = f"physics termination at {i}".encode()
      if i == 99 or i % 2000 == 1999:
        print(
          "throughput", i + 1, round((i + 1) * b / (monotonic() - begin)), "steps/s"
        )
    errors = 0
    for j, (lane, r) in enumerate(zip(lanes.lanes, rows, strict=True)):
      n = lane.ticks
      key = out / str(r["id"])
      meta = dict(
        id=r["id"],
        input=str(root / "prepared" / r["input"]),
        input_sha256=r["input_sha256"],
        source_sha256=r["source_sha256"],
        teacher=files.provenance,
        split="train",
        ticks=n,
      )
      if lane.error:
        errors += 1
        meta.update(error=lane.error.decode(errors="replace"))
      else:
        assert np.isfinite(commands[:n, j]).all()
        path = key.with_suffix(".npz")
        ik = lanes.labels(j)
        np.savez(
          path,
          body_state=states[: n + 1, j],
          decision_ns=np.arange(n) * DT,
          teacher=y[:n, j],
          receipt=commands[:n, j],
          contact=contact[:n, j],
          **ik,
        )
        meta.update(
          pack=str(path),
          sha256=sha(path),
          tracking=int((y[:n, j, 64:80] == 1).any(1).sum()),
          unmatched=int(y[:n, j, 272].sum()),
          wrong_period=int(y[:n, j, 273].sum()),
          processed=lane.next,
          ik_diagnostics=ik_diagnostics(ik, lane.next),
        )
      dump(key.with_suffix(".json"), meta)
    print("batch", b, "rejects", errors, "elapsed", round(monotonic() - start, 2))


def main():
  a = argparse.ArgumentParser()
  a.add_argument("root", type=Path)
  a.add_argument("--batch", type=int, default=192)
  a.add_argument("--threads", type=int, default=20)
  a.add_argument("--limit", type=int)
  a.add_argument("--begin", type=int, default=0)
  a.add_argument("--end", type=int)
  a.add_argument("--frames", type=int, default=1600000)
  a.add_argument("--proof", action="store_true")
  a.add_argument("--teacher", choices=("A1", "A0"), default="A1")
  args = a.parse_args()
  root = args.root
  files = teacher_files(root, args.teacher)
  if args.proof:
    proof(root, files)
  assert read(root / "freeze/abi.json")["library"] == sha(root / "lanes.so")
  out = root / ("demos" if files.revision == "A0" else f"demos_{files.revision}")
  out.mkdir(exist_ok=True)
  if files.revision != "A0":
    marker = out / "teacher.json"
    if marker.exists():
      if read(marker) != files.provenance:
        raise ValueError(f"Cannot mix teacher assets in {out}")
    elif any(out.iterdir()):
      raise ValueError(f"Unversioned demonstrations in {out}")
    else:
      dump(marker, files.provenance)
  usable = [r for r in read(root / "prepared/selection.json") if "input" in r]
  if args.begin < 0 or args.frames < 1 or args.threads < 1 or args.batch < 1:
    raise ValueError("Invalid batch partition")
  rows = [
    r for r in usable[args.begin : args.end] if not (out / f"{r['id']}.json").exists()
  ][: args.limit]
  print("partition", args.begin, args.end, "remaining", len(rows))
  batch = []
  for r in rows:
    assert (
      r["split"] == "train" and sha(root / "prepared" / r["input"]) == r["input_sha256"]
    )
    if batch and (
      len(batch) >= args.batch
      or (len(batch) + 1) * (r["source_duration_ns"] / DT + 100) > args.frames
    ):
      collect(root, batch, args.threads, out, files)
      batch = []
    batch.append(r)
  if batch:
    collect(root, batch, args.threads, out, files)


if __name__ == "__main__":
  main()
