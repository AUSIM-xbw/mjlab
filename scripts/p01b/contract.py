"""Observe the acceleration at target-feedforward entry in a relinked test copy."""

import ctypes as C
import shlex
import subprocess
from pathlib import Path

import numpy as np
import torch
from benchmark_v1.common import episode, read, save, sha, table
from benchmark_v1.runtime import command, configure
from p01.base import AX, DT, HI, JOINTS, LO, REVIEW, ROOT, A, manifest
from p01.plant import apply, assets, executor, validate

from .common import PB, REPORT
from .runtime import run


def relink(lib):
  base = lib.parent
  build = base / "CMakeFiles/mz2603_acceleration_executor.dir"
  flags = (build / "flags.make").read_text().splitlines()
  obj = PB / "checks/trace.o"
  test = PB / "checks/contract.so"
  source = Path(__file__).with_name("trace.cpp")
  options = [
    arg
    for line in flags
    if line.startswith("CXX_")
    for arg in shlex.split(line.split(" = ")[1])
  ]
  sym = source.read_text().split('#define FFSYM "')[1].split('"')[0]
  cmd = shlex.split((build / "link.txt").read_text())
  assert cmd[cmd.index("-o") + 1] == lib.name
  cmd[cmd.index("-o") + 1] = str(test)
  cmd[1:1] = ["-Wl,--wrap=" + sym, str(obj)]
  args = [["/usr/bin/c++", *options, "-c", str(source), "-o", str(obj)], cmd]
  for line in args:
    subprocess.run(line, cwd=base, check=True)
  save(PB / "checks/relink.json", args)
  return test


def main():
  configure()
  asset = assets()
  lib, cfg, tf = asset
  src = read(REVIEW / "p2_runtime.json")
  assert tf.provenance == src["teacher"] and src["axes"] == JOINTS
  test = relink(lib)
  trace = C.CDLL(str(test)).read_feedforward
  trace.argtypes = [C.c_void_p]
  trace.restype = C.c_int
  ep = episode(ROOT, manifest()[0])
  evidence = []
  with (
    executor(asset) as ex,
    executor((test, cfg, tf)) as diag,
    tf.open(origin_ns=ep.origin_ns) as (teacher, _),
  ):
    b = ep.buffer()
    pre = np.zeros((3, 16))
    pre[0] = ep.q0[AX]
    last = np.zeros(16)
    for k in range(17):
      tick = teacher.teacher_tick(k * DT, ep.q0, ep.v0, b.advance(k * DT))
      np.testing.assert_allclose(tick.previous_acceleration, last, rtol=0, atol=1e-10)
      np.testing.assert_allclose(tick.position_start, pre[0], rtol=0, atol=1e-10)
      req = np.zeros(16)
      j = (k - 7) // 2
      if 0 <= j < 3:
        idx = [0, 2, 7][j]
        req[idx] = [55.0, 90.0, 100.0][j] * (1 if k % 2 else -1)
      rec = apply(ex, req, pre, k, k < 5)
      validate(ex, req, pre, k, k < 5, rec)
      measured = apply(diag, req, pre, k, k < 5)
      np.testing.assert_array_equal(command(rec), command(measured))
      force = np.empty(17)
      assert trace(force.ctypes.data) == k + 1
      np.testing.assert_array_equal(force[AX], rec.acceleration)
      teacher.commit(rec, independent_student=True)
      if 0 <= j < 3:
        margin = min(pre[0, idx] - LO[idx], HI[idx] - pre[0, idx])
        assert margin > 0.09 and A[idx] < abs(req[idx]) < 120
        assert req[idx] == force[AX[idx]]
        evidence.append(
          dict(
            k=k,
            joint=JOINTS[idx],
            margin_rad=margin,
            teacher_limit=A[idx],
            student_limit=120.0,
            request=req[idx],
            integrated=ex.preview(req, pre[0], pre[1], (k - 5) * DT).acceleration[idx],
            feedforward=force[AX[idx]],
            receipt=rec.acceleration[idx],
            effort=rec.effort[idx],
            same_effort=True,
            committed=True,
          )
        )
      last = rec.acceleration.copy()
      pre = command(rec)[[0, 1, 3]]
  table(REPORT / "preflight/feedforward.csv", evidence)
  print("traces", evidence)
  # Probe the exact student entry with and without A2 shadow on its own contexts.
  c = manifest()[0]

  def pulse(i, k, p):
    y = np.zeros(16)
    if k in (7, 8):
      y[[0, 2, 7]] = (55, 90, 100) if k == 7 else (-55, -90, -100)
    return y

  torch.manual_seed(42)
  off, on = run(ROOT, [c, c], None, steps=32, label=[False, True], action=pulse)
  for key in ("body_state", "receipt", "request", "flags", "ready", "source"):
    np.testing.assert_array_equal(off.w[key], on.w[key])
  assert on.shadow.commits == 32 and not on.shadow.errors and off.shadow is None
  save(
    REPORT / "preflight/contract.json",
    dict(
      teacher=tf.provenance,
      executor=sha(lib),
      relinked=sha(test),
      student=sha(cfg),
      names=JOINTS,
      axes=AX,
      trace_count=17,
      probe_active=len(evidence),
      clock=DT,
      shadow=on.shadow.commits,
      label_off=0,
      identical=True,
      pre_max=on.shadow.diff,
      placement="TargetFeedforward::process, aux.acceleration. No replacement of command or force.",
    ),
  )
  print("CONTRACT PASS")


if __name__ == "__main__":
  main()
