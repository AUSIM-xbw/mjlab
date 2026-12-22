"""Only the student executor uses student.yaml. Never execute a teacher decision."""

import re

import numpy as np
import yaml
from benchmark_v1.common import episode, save, sha
from benchmark_v1.runtime import command, teacher_files
from pilot06.base import ROOT

from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor

from .base import AX, DT, HI, JOINTS, LO, OUT, REVIEW, A, V, manifest


def assets():
  tf = teacher_files(revision="A2")
  assert tf.provenance["label"] == "A2@P2"
  lib = tf.executor
  cfg = OUT / "assets/student.yaml"
  txt = tf.controller.read_text()
  loaded = yaml.safe_load(txt)
  j = loaded["/**"]["ros__parameters"]["trajectory_mpc"]
  for i, name in enumerate(JOINTS):
    law = j["common"]["joints"][name]
    assert law["max_acceleration"] == A[i] and law["max_velocity"] == V[i]
    assert law["stopping_distance_enabled"] == (name in ("Larm4_Joint", "Rarm4_Joint"))
    assert "max_acceleration" not in j["teleop"].get("joints", {}).get(name, {})
    law["max_acceleration"] = 120.0
    txt, n = re.subn(
      r"(" + name + r":[^\n]+max_acceleration: )[0-9.]+", r"\g<1>120.0", txt
    )
    assert n == 1
  assert loaded == yaml.safe_load(txt)
  if not cfg.exists():
    cfg.write_text(txt)
  assert cfg.read_text() == txt
  return lib, cfg, tf


def executor(assets):
  lib, cfg, tf = assets
  return NativeAccelerationExecutor(
    lib,
    cfg,
    tf.urdf,
    effective_limits=np.column_stack((LO, HI)),
    recovery_limit_rad=0.030,
  )


def apply(ex, req, pre, k, hold):
  z = np.zeros(16)
  return ex.integrate(
    z if hold else req, pre[0], z if hold else pre[1], (k - 5) * DT, sequence=k + 1
  )


def probe():

  asset = assets()
  lib, cfg, tf = asset
  save(
    REVIEW / "plant.json",
    dict(
      files={
        str(p): sha(p) for p in [lib, cfg, tf.controller, tf.urdf, tf.ik, tf.native]
      },
      teacher=A,
      student=120,
      v=V,
      lower=LO,
      upper=HI,
    ),
  )
  ep = episode(ROOT, manifest()[0])
  with executor(asset) as ex, tf.open(origin_ns=ep.origin_ns) as (teach, _):
    b = ep.buffer()
    pre = np.zeros((3, 16))
    pre[0] = ep.q0[AX]
    for k in range(14):
      tick = teach.teacher_tick(k * DT, ep.q0, ep.v0, b.advance(k * DT))
      req = np.zeros(16)
      if k == 10:
        req[0] = 45.0
      rec = apply(ex, req, pre, k, k < 5)
      print(
        k,
        tick.sequence,
        tick.start_ns[0],
        tick.endpoint_ns[0],
        tick.status[0],
        tick.previous_acceleration[0],
        tick.feedback_stamp_ns[0],
        rec.acceleration[0],
      )
      validate(ex, req, pre, k, k < 5, rec)
      if k == 10:
        assert rec.acceleration[0] == 45 and A[0] == 30
        from dataclasses import replace

        rejected = []
        for what, bad in [
          ("q", replace(rec, position=rec.position + 0.001)),
          ("clock", replace(rec, endpoint_ns=rec.endpoint_ns + DT)),
          ("nonfinite", replace(rec, velocity=rec.velocity * np.nan)),
        ]:
          try:
            teach.commit(bad, independent_student=True)
          except RuntimeError as exc:
            rejected.append([what, str(exc)])
          else:
            raise AssertionError(what)
      teach.commit(rec, independent_student=True)
      if k == 11:
        assert (
          tick.previous_acceleration[0] == 45
          and np.max(abs(tick.acceleration) - A) < 1e-7
        )
        try:
          teach.commit(rec, independent_student=True)
        except ValueError as exc:
          rejected.append(["duplicate", str(exc)])
        else:
          raise AssertionError("duplicate")
      pre = command(rec)[[0, 1, 3]]
    save(
      REVIEW / "receipt_contract.json",
      dict(
        k=10,
        applied=45,
        teacher_limit=A[0],
        accepted=True,
        continuation=3,
        rejected=rejected,
      ),
    )


def validate(ex, req, pre, k, hold, rec):
  q = pre[0]
  v = np.zeros(16) if hold else pre[1]
  p = ex.preview(np.zeros(16) if hold else req, q, v, (k - 5) * DT)
  if (
    rec.sequence != k + 1
    or not np.isfinite(rec.effort).all()
    or any(
      not np.array_equal(getattr(p, key), getattr(rec, key))
      for key in ("position", "velocity", "acceleration", "endpoint_ns")
    )
  ):
    raise ValueError(("independent receipt mismatch", k))
  if np.any(p.endpoint_ns != (k - 4) * DT):
    raise ValueError("receipt clock")


if __name__ == "__main__":
  probe()
