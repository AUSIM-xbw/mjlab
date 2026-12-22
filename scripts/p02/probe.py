"""P01 reference timing and native prefix audit in disposable lanes."""

import resource
import sys
import time
from contextlib import ExitStack

import numpy as np
import torch
from a2.pilot import Stream, _TeacherFrame
from benchmark_v1.common import episode, save
from benchmark_v1.runtime import (
  Physics,
  check_runtime,
  configure,
  efforts,
  gate,
  teacher_files,
)
from p01.base import manifest
from pilot06.base import ROOT as OLD
from pilot06.base import wave

from .base import AX, OUT, RUNTIME


@torch.inference_mode()
def probe(n, t, nt):
  configure()
  cases = manifest()
  cases = [cases[i % len(cases)] for i in range(n)]
  unique = {c["id"]: episode(OLD, c) for c in cases}
  eps = [unique[c["id"]] for c in cases]
  inputs, gates = zip(*(gate(e, t) for e in eps), strict=True)
  holds = np.stack([g["bypass"] for g in gates], 1).copy()
  frame = np.empty(n, dtype=np.dtype(_TeacherFrame))
  preview = np.zeros(n, "i4")
  timing = np.zeros((n, 2), "i8")
  check = [0, n // 2, n - 1]
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    rt = check_runtime(sim.env)
    print("runtime", rt == RUNTIME["runtime"], frame.itemsize)
    motor = efforts(sim)
    st = Stream(stack, inputs, teacher_files(revision="A2"), nt, [t] * n)
    st.start(sim.state)
    timer = np.zeros(3)
    metrics = []
    rows = {j: dict(body_state=[], raw=[], receipt=[]) for j in check}
    start = time.monotonic()
    for k in range(t):
      a = time.monotonic()
      cmd = st.run(sim.state, k, frame, preview, holds[k], timing)
      b = time.monotonic()
      for j in rows:
        rows[j]["body_state"].append(sim.state[j].copy())
        rows[j]["raw"].append(frame["acceleration"][j, AX].copy())
        rows[j]["receipt"].append(cmd[j].copy())
      state, contact, done = sim.advance(cmd)
      motor()
      d = time.monotonic()
      timer += [b - a, d - b, timing[:, 0].mean() / 1e9]
      if k in (0, 8, 49, 99, t - 1):
        metrics.append(
          dict(
            k=k,
            elapsed=d - start,
            rate=(k + 1) * n / (d - start),
            ms=timer * 1000 / (k + 1),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          )
        )
        print(metrics[-1])
        if k == 49:
          print(
            "ref_count",
            np.unique(frame["reference_count"][:, AX], return_counts=True),
            "status",
            np.unique(frame["status"][:, AX]),
            "clock",
            [
              (name, np.unique(frame[name][:, AX])[:6])
              for name in ["start", "period", "feedback", "endpoint"]
            ],
          )
    results = {}
    for j, w in rows.items():
      with np.load(wave(cases[j])) as ref:
        results[cases[j]["id"]] = {
          key: float(abs(np.array(x) - ref[key][:t]).max()) for key, x in w.items()
        }
    print(results)
    save(
      OUT / f"provenance/probe{n}-{nt}.json",
      dict(
        runtime_equal=rt == RUNTIME["runtime"],
        lanes=n,
        threads=nt,
        prefix=t,
        metrics=metrics,
        diff=results,
      ),
    )


if __name__ == "__main__":
  probe(*map(int, sys.argv[1:]))
