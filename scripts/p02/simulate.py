"""Native A2 at every 5 ms step, with the accepted P2 manager and its five substeps."""

import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import monotonic

import numpy as np
import torch
from a2.pilot import Stream, _TeacherFrame, unpack
from benchmark_v1.common import checked, digest, read, save
from benchmark_v1.runtime import (
  DetachmentRule,
  Physics,
  check_runtime,
  configure,
  efforts,
  gate,
  shoulder_reader,
  teacher_files,
)

from .base import AX, RUNTIME, N, cases_of, environment, stage, target
from .records import shrink, wave, write
from .snapshots import SLOTS, capture, persist


def arrays(t, n):
  return dict(
    body_state=np.empty((t + 1, n, 59), "f4"),
    receipt=np.empty((t, n, 4, 16)),
    shoulders=np.empty((t, n, 2, 3)),
    waist_nm=np.empty((t, n, 5)),
    contact_mm=np.empty((t, n)),
    native_preview=np.zeros((t, n), "i4"),
    timing_ns=np.zeros((t, n, 2), "i8"),
  )


def finish(c, st, j, n, frames, logs, data, why, sig, history):
  p = wave(c)
  w = unpack(st, j, frames[:n, j], dict(logs[j]), data, bool(why))
  result, delta = shrink(w)
  h = write(p, result)
  save(
    p.with_suffix(".json"),
    dict(
      id=c["id"],
      ticks=n,
      main=min(n, N),
      reason=why,
      expected=c["ticks"],
      snapshot=persist(c, history, j, n),
      signature=sig,
      input=c["input_sha256"],
      sha256=h,
      bytes=p.stat().st_size,
      receipt_delta=delta,
      valid=result["axis"].any(1).sum(),
      all_axis=result["axis"].all(1).sum(),
      axis=result["axis"].sum(),
      hands=result["hand"].sum(),
      admitted=result["admitted"].sum(),
    ),
  )


@torch.inference_mode()
def batch(cases, tf, nt, sig, ticks=None):
  root = stage(cases[0]["batch_id"])
  start = monotonic()
  eps = [target(c) for c in cases]
  t = ticks or N + 60
  history = {}
  n = len(eps)
  ins, logs = zip(*(gate(e, t) for e in eps), strict=True)
  assert all(not w["outer_reason"].any() for w in logs)
  bypass = np.stack([w["bypass"] for w in logs], axis=1).copy(order="C")
  frames = np.empty((t, n), dtype=np.dtype(_TeacherFrame))
  data = arrays(t, n)
  rule = DetachmentRule.from_config()
  print("BEGIN", cases[0]["id"], n, nt, flush=True)
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    assert check_runtime(sim.env) == RUNTIME["runtime"]
    motor, centers = efforts(sim), shoulder_reader(sim)
    st = Stream(stack, ins, tf, nt, [t] * n)
    st.start(sim.state)
    assert sim.state.dtype == np.float32
    data["body_state"][0] = sim.state
    np.testing.assert_allclose(
      sim.state[:, :38], [np.r_[ep.q0, ep.v0] for ep in eps], rtol=0, atol=2e-6
    )
    streak = np.zeros((n, 16), int)
    live = np.ones(n, bool)
    timers = np.zeros(2)
    workers = stack.enter_context(ThreadPoolExecutor(max_workers=5))
    futures = []
    for k in range(t):
      if k in SLOTS and cases[0]["batch_id"] != "DEV":
        history[k] = capture(sim)
      a = monotonic()
      cmd = st.run(
        sim.state,
        k,
        frames[k],
        data["native_preview"][k],
        bypass[k],
        data["timing_ns"][k],
      )
      b = monotonic()
      data["receipt"][k] = cmd
      state, contact, done = sim.advance(cmd)
      data["body_state"][k + 1] = state
      data["contact_mm"][k] = contact
      data["waist_nm"][k] = motor()
      data["shoulders"][k] = centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AX])
      detached = (streak >= rule.sustained_ticks).any(1)
      timers += [b - a, monotonic() - b]
      if k in [0, 19, 199] or (k + 1) % 500 == 0:
        print("TICK", k + 1, live.sum(), timers.round(2), round(monotonic() - start, 2))
      for j in np.flatnonzero(live & (done | detached | (k + 1 == t))):
        why = "physics" if done[j] else "detachment" if detached[j] else ""
        if why:
          print("TERMINAL", cases[j]["id"], k, why)
        st.lanes[j].ticks = k + 1
        live[j] = False
        futures.append(
          workers.submit(
            finish, cases[j], st, j, k + 1, frames, logs, data, why, sig, history
          )
        )
      if not live.any():
        break
    for f in futures:
      f.result()
  meta: dict = dict(
    n=n,
    nt=nt,
    signature=sig,
    seconds=monotonic() - start,
    timers=timers,
    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    modules=environment(),
    peak_cuda=torch.cuda.max_memory_reserved(),
    ids=[c["id"] for c in cases],
  )
  tag = "repeat-" if ticks else "base-"
  save(root / "runs" / (tag + cases[0]["id"] + ".json"), meta)
  print(
    "BATCH", n, round(float(meta["seconds"]), 2), meta["rss_kib"], meta["peak_cuda"]
  )


def main(key, width, nt, lane, lanes):
  configure()
  tf = teacher_files(revision="A2")
  cases = cases_of(key)
  sig = digest([RUNTIME, read(stage(key) / "freeze.json")["sha256"]])
  pending = []
  for i, c in enumerate(cases):
    if i % lanes != lane:
      continue
    f = wave(c)
    if f.with_suffix(".json").exists():
      meta = read(f.with_suffix(".json"))
      assert meta["signature"] == sig and meta["input"] == c["input_sha256"]
      checked(f, meta["sha256"])
    else:
      pending.append(c)
  print("TODO", key, lane, len(pending))
  for i in range(0, len(pending), width):
    batch(pending[i : i + width], tf, nt, sig)
  print("BASE DONE", key, lane)


if __name__ == "__main__":
  main(sys.argv[1], *map(int, sys.argv[2:]))
