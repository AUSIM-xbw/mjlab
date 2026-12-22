"""Same scalar teacher/receipt contract as pilot06.simulate, batched across independent worlds."""

import ctypes as C
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from benchmark_v1.common import DT, checked, digest, episode, read, save, sha
from benchmark_v1.runtime import (
  AXES,
  JOINT_NAMES,
  DetachmentRule,
  Geometry,
  Physics,
  check_runtime,
  configure,
  efforts,
  gate,
  shoulder_reader,
  teacher_files,
)
from mz2603_mlp_collect import Parallel, ptr
from pilot06.base import ROOT, frozen, wave
from pilot06.simulate import FIELDS, store

from mjlab.tasks.mz2603_distillation.native import _IkResult, _TeacherFrame

Z = Path(os.environ["Z"])
LIB = Z / "native"
CODE = Path(__file__).parent
PTR = C.c_void_p
FIELDS_MAP = dict(
  zip(
    FIELDS,
    (
      "position_start velocity_start previous_acceleration playback start period endpoint feedback status reference_count reference_stamp reference_position reference_velocity"
    ).split(),
    strict=True,
  )
)


class Stream(Parallel):
  def __init__(self, stack, inputs, tf, nt, ticks):
    super().__init__(LIB, stack, inputs, nt, files=tf)
    self.advance = self.dll.stream_lanes
    self.advance.argtypes = [PTR, C.c_int, C.c_int, C.c_int64] + [PTR] * 8
    self.advance.restype = None
    self.dso = C.CDLL(str(tf.native))
    self.commit = ptr(self.dso.mz2603_commit_student_execution)
    self.recent = np.zeros(self.b, "i4")
    for lane, t in zip(self.lanes, ticks, strict=True):
      lane.ticks = t

  def run(self, state, k, frame, preview, bypass, timing):
    s = np.ascontiguousarray(state, np.float64)
    assert s.shape == (self.b, 59) and frame.dtype.itemsize == C.sizeof(_TeacherFrame)
    self.advance(
      self.lanes,
      self.b,
      self.threads,
      k,
      s.ctypes.data,
      frame.ctypes.data,
      self.receipt.ctypes.data,
      self.recent.ctypes.data,
      preview.ctypes.data,
      bypass.ctypes.data,
      self.commit,
      timing.ctypes.data,
    )
    for j, lane in enumerate(self.lanes):
      if lane.error:
        raise RuntimeError((j, lane.error))
    return self.receipt


def events(stream, j, n, w):
  lane = stream.lanes[j]
  i = np.asarray(stream.buffer[j][2][: lane.next] // DT, dtype=int)
  ev = np.frombuffer(stream.ik[j], dtype=np.dtype(_IkResult), count=lane.next)
  assert (i < n).all() and np.array_equal(ev["stamp"], i * DT)
  w.update(
    ik_stamp=np.full(n, -1, "i8"),
    ik_result=np.zeros(n, "i1"),
    ik_admitted=np.zeros(n, bool),
    ik_reason=np.zeros(n, "S160"),
    ik_q=np.full((n, 16), np.nan),
    elbow=np.full((n, 2), np.nan),
    residual=np.full((n, 2, 2), np.nan),
    admitted=np.zeros(n, bool),
  )
  r = ev["reason"].copy().view("S160").reshape(-1)
  for key, x in zip(
    ("ik_stamp", "ik_result", "ik_admitted", "ik_reason", "ik_q", "elbow", "residual"),
    (
      ev["stamp"],
      ev["result"],
      ev["admitted"],
      r,
      ev["position"][:, AXES],
      ev["elbow_angle"],
      ev["residual"],
    ),
    strict=True,
  ):
    w[key][i] = x
  w["admitted"][i] = ~np.isin(
    r, [b"ik_feedback_or_target_unavailable", b"invalid_dual_hand_target"]
  )
  np.testing.assert_array_equal(
    np.convolve(w["admitted"], np.ones(5, dtype=int))[:n], w["native_preview"]
  )
  w["bypass"] = w["bypass"][:n] | (w["native_preview"] == 0)


def unpack(st, j, f, w, data, failed):
  n = len(f)
  for key, x in data.items():
    w[key] = x[: n + int(key == "body_state"), j]
  for key, raw in FIELDS_MAP.items():
    w[key] = f[raw][:, AXES]
    if key in ("status", "reference_count"):
      w[key] = w[key].astype("i1")
  pre = np.zeros((n, 3, 16))
  pre[0, 0] = w["body_state"][0, AXES]
  pre[1:] = w["receipt"][:-1][:, [0, 1, 3]]
  w.update(
    decision_ns=np.arange(n) * DT,
    body_state_ns=np.arange(n + 1) * DT,
    raw=f["acceleration"][:, AXES],
    pre=pre,
    sequence=f["sequence"].astype("i8"),
    command_valid=f["command_valid"].astype(bool),
    guard=(w["status"] == 3).any(1),
    failed=np.zeros(n, bool),
  )
  w["failed"][-1] = failed
  assert np.all(np.diff(w["sequence"]) == 1)
  events(st, j, n, w)
  return w


@torch.inference_mode()
def batch(cases, dest, tf, sig, threads):
  start = time.monotonic()
  eps = [episode(ROOT, c) for c in cases]
  t = max(c["ticks"] for c in cases)
  n = len(eps)
  gates = [gate(e, c["ticks"]) for e, c in zip(eps, cases, strict=True)]
  inputs, logs = zip(*gates, strict=True)
  bypass = np.stack(
    [np.pad(w["bypass"], (0, t - len(w["bypass"]))) for w in logs], axis=1
  ).copy(order="C")
  rule = DetachmentRule.from_config()
  frames = np.empty((t, n), dtype=np.dtype(_TeacherFrame))
  data = dict(
    body_state=np.empty((t + 1, n, 59)),
    receipt=np.empty((t, n, 4, 16)),
    shoulders=np.empty((t, n, 2, 3)),
    waist_nm=np.empty((t, n, 5)),
    contact_mm=np.empty((t, n)),
    native_preview=np.zeros((t, n), "i4"),
    timing_ns=np.zeros((t, n, 2), "i8"),
  )
  g = Geometry()
  print("begin", time.strftime("%T"), n, cases[0]["id"])
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    rt = check_runtime(sim.env)
    motor, centers = efforts(sim), shoulder_reader(sim)
    st = Stream(stack, inputs, tf, threads, [c["ticks"] for c in cases])
    st.start(sim.state)
    data["body_state"][0] = sim.state
    np.testing.assert_allclose(
      sim.state[:, :38], [np.r_[ep.q0, ep.v0] for ep in eps], atol=2e-6
    )
    streak = np.zeros((n, 16), int)
    live = np.ones(n, bool)
    for k in range(t):
      cmd = st.run(
        sim.state,
        k,
        frames[k],
        data["native_preview"][k],
        bypass[k],
        data["timing_ns"][k],
      )
      data["receipt"][k] = cmd
      state, contact, done = sim.advance(cmd)
      data["body_state"][k + 1] = state
      data["contact_mm"][k] = contact
      data["waist_nm"][k] = motor()
      data["shoulders"][k] = centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AXES])
      detached = (streak >= rule.sustained_ticks).any(1)
      if (k + 1) % 250 == 0:
        print("tick", k + 1, live.sum(), round(time.monotonic() - start, 2))
      for j in np.flatnonzero(
        live & (done | detached | np.array([k + 1 == c["ticks"] for c in cases]))
      ):
        why = "physics" if done[j] else "detachment" if detached[j] else ""
        st.lanes[j].ticks = k + 1
        live[j] = False
        w = unpack(st, j, frames[: k + 1, j], logs[j], data, bool(why))
        store(dest, cases[j], w, k, why, sig, g, rt)
        w.clear()
      if not live.any():
        break
  return rt


def main():
  configure()
  tf = teacher_files(revision="A2")
  files = [
    tf.native,
    tf.executor,
    tf.ik,
    tf.controller,
    tf.urdf,
    LIB / "lanes.so",
    CODE / "fast.cpp",
    Path(__file__),
    CODE.parent / "pilot06/labels.py",
    CODE.parent / "pilot06/simulate.py",
  ]
  dep = dict(
    files={str(p): sha(p) for p in files},
    teacher=tf.provenance,
    axes=JOINT_NAMES,
    physics=read(Z / "assets/P2/sha.json"),
  )
  sig = digest([dep, read(ROOT / "freeze.json")])
  step, nt = int(sys.argv[1]), int(sys.argv[2])
  lock = read(Z / "benchmark/L1/calibration/A2.json")
  assert lock["controller"] == "A2"
  cases = frozen()
  if step < 0:
    cases = [cases[0], cases[-1]]
  dest = ROOT if step >= 0 else ROOT / "repeat"
  while True:
    todo = []
    for c in cases:
      p = wave(c, dest)
      if not p.with_suffix(".json").exists():
        todo.append(c)
      else:
        m = read(p.with_suffix(".json"))
        assert m["signature"] == sig
        checked(p, m["sha256"])
    if not todo:
      break
    sub = todo[: abs(step)]
    rt = batch(sub, dest, tf, sig, nt)
    save(
      dest / "runtime-0.json", dict(**dep, runtime=rt, signature=sig, calibration=lock)
    )


if __name__ == "__main__":
  main()
