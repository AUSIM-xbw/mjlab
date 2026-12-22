"""Bitwise cross-check of the batched bridge against a direct original single decision path."""

import ctypes as C
from contextlib import ExitStack

import numpy as np
from benchmark_v1.common import DT, episode, save
from benchmark_v1.runtime import command, gate, hold, teacher_files
from pilot06.base import ROOT, frozen

from a2.pilot import FIELDS, Stream, Z, _TeacherFrame, unpack


def check():
  tf = teacher_files(revision="A2")
  cases = frozen()
  rows = []
  eps = [episode(ROOT, c) for c in [cases[0], cases[-1]]]
  n = 128
  with ExitStack() as stack:
    pairs = [gate(ep, n) for ep in eps]
    inp = [a[0] for a in pairs]
    gates = [a[1] for a in pairs]
    s = Stream(stack, inp, tf, 2, [n, n])
    reg = [
      (*stack.enter_context(tf.open(origin_ns=e.origin_ns)), e.buffer()) for e in inp
    ]
    state = np.stack([np.r_[e.q0, e.v0, np.zeros(21)] for e in eps])
    s.start(state)
    res = s.receipt.copy()
    f = np.zeros((n, 2), np.dtype(_TeacherFrame))
    assert f.dtype.itemsize == C.sizeof(_TeacherFrame)
    data = dict(
      body_state=np.repeat(state[None], n + 1, 0),
      receipt=np.zeros((n, 2, 4, 16)),
      native_preview=np.zeros((n, 2), "i4"),
      timing_ns=np.zeros((n, 2, 2), "i8"),
    )
    raw = [[], []]
    acc = np.zeros((2, n), bool)
    for k in range(n):
      t = k * DT
      data["receipt"][k] = s.run(
        state,
        k,
        f[k],
        data["native_preview"][k],
        np.zeros(2, "u1"),
        data["timing_ns"][k],
      )
      for j, (tc, ex, b) in enumerate(reg):
        tick = tc.teacher_tick(t, state[j, :19], state[j, 19:38], b.advance(t))
        raw[j].append(tick)
        acc[j, k] = any(
          ev.reason
          not in ("ik_feedback_or_target_unavailable", "invalid_dual_hand_target")
          for ev in tick.ik_events
        )
        bypass = not acc[j, max(0, k - 4) : k + 1].any()
        rec = (
          hold(ex, res[j, 0], t, tick.sequence, tick.endpoint_ns)
          if bypass
          else ex.execute(tick, tick.acceleration)
        )
        tc.commit(rec, independent_student=bypass)
        res[j] = command(rec)
      np.testing.assert_array_equal(data["receipt"][k], res)
    for j in range(2):
      w = unpack(s, j, f[:, j], gates[j], data, False)
      for key in FIELDS:
        np.testing.assert_array_equal(
          w[key], np.array([getattr(x, key) for x in raw[j]])
        )
      np.testing.assert_array_equal(w["admitted"], acc[j])
      rows.append(
        dict(
          id=cases[-j]["id"],
          ticks=n,
          admitted=int(acc[j].sum()),
          max_difference=0,
          fields=FIELDS + ["receipt"],
        )
      )
  print(rows)
  save(Z / "review/stream.json", rows)


if __name__ == "__main__":
  check()
