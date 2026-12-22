"""One independent A2 context and one P2 environment per trajectory."""

import time
from contextlib import ExitStack

import numpy as np
from benchmark_v1.common import DT, digest, episode, save, sha
from benchmark_v1.runtime import (
  AXES,
  DetachmentRule,
  Geometry,
  Physics,
  check_runtime,
  command,
  efforts,
  fk_check,
  gate,
  hold,
  shoulder_reader,
)

from .base import wave
from .labels import classify

FIELDS = "position_start velocity_start previous_acceleration reference_time_ns start_ns period_ns endpoint_ns feedback_stamp_ns status reference_count reference_stamp_ns reference_position reference_velocity".split()


def buffers(m, w):
  def z(*s, dt="f8", v=0):
    return np.full((m, *s), v, dtype=dt)

  w.update(
    body_state=np.zeros((m + 1, 59)),
    decision_ns=np.arange(m, dtype="i8") * DT,
    body_state_ns=np.arange(m + 1, dtype="i8") * DT,
    raw=z(16),
    pre=z(3, 16),
    receipt=z(4, 16),
    sequence=z(dt="i8"),
    command_valid=z(dt=bool),
    ik_stamp=z(dt="i8", v=-1),
    ik_result=z(dt="i1"),
    ik_admitted=z(dt=bool),
    ik_reason=z(dt="S160"),
    ik_q=z(16, v=np.nan),
    elbow=z(2, v=np.nan),
    residual=z(2, 2, v=np.nan),
    contact_mm=z(),
    waist_nm=z(5),
    shoulders=z(2, 3),
    failed=z(dt=bool),
    guard=z(dt=bool),
    admitted=z(dt=bool),
    native_preview=z(dt="i1"),
  )
  for k in FIELDS:
    shape = (16, 13) if k in FIELDS[-3:] else (16,)
    w[k] = z(
      *shape,
      dt="i8"
      if k.endswith("_ns")
      else "i1"
      if k in ("reference_count", "status")
      else "f8",
    )
  return w


def store(dest, c, w, k, reason, sig, g, rt):
  m = k + 1
  count = max(1, int(w["reference_count"][:m].max()))
  w = {
    name: (
      x
      if name == "outer_reason"
      else x[: m + 1]
      if name in ("body_state", "body_state_ns")
      else x[:m, :, :count]
      if name in FIELDS[-3:]
      else x[:m]
    )
    for name, x in w.items()
  }
  mask = classify(w)
  w.update(mask)
  w["main"] = np.arange(m) < c["samples"]
  w["ordinary"] = (
    (np.abs(w["raw"] - w["receipt"][:, 3]) > 1e-5)
    & (w["status"] == 1)
    & ~w["bypass"][:, None]
  )
  p = wave(c, dest)
  p.parent.mkdir(exist_ok=True, parents=True)
  with p.with_suffix(".part").open("wb") as stream:
    np.savez_compressed(stream, **w)
  p.with_suffix(".part").replace(p)
  join = w["main"] & w["valid"].all(1)
  meta = dict(
    id=c["id"],
    controller="A2",
    suite=c["suite"],
    ticks=m,
    expected=c["ticks"],
    complete=not reason,
    reason=reason,
    input_sha256=c["input_sha256"],
    sha256=sha(p),
    signature=sig,
    runtime=digest(rt),
    all_axis=int(join.sum()),
    teacher_calls=m,
    **(fk_check(g, w) if np.isfinite(w["body_state"]).all() else {}),
  )
  save(p.with_suffix(".json"), meta)
  print("DONE", c["id"], m, reason or "full", time.strftime("%T"), flush=True)


def batch(cases, folder, dest, sig, tf):
  start = time.monotonic()
  eps = [episode(folder, c) for c in cases]
  ctx = []
  logs = []
  g = Geometry()
  rule = DetachmentRule.from_config()
  n = len(cases)
  print("begin", time.strftime("%T"), n, cases[0]["id"], flush=True)
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    rt = check_runtime(sim.env)
    assert rt["dt"] == 0.001
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    cmd = np.zeros((n, 4, 16))
    cmd[:, 0] = sim.state[:, AXES]
    for j, (ep, c) in enumerate(zip(eps, cases, strict=True)):
      np.testing.assert_allclose(ep.q0, sim.state[j, :19], atol=2e-6)
      np.testing.assert_allclose(ep.v0, sim.state[j, 19:38], atol=2e-6)
      inp, w = gate(ep, c["ticks"])
      ctx.append((*stack.enter_context(tf.open(origin_ns=ep.origin_ns)), inp.buffer()))
      logs.append(buffers(c["ticks"], w))
      w["body_state"][0] = sim.state[j]
    streak = np.zeros((n, 16), int)
    live = set(range(n))
    for k in range(max(x["ticks"] for x in cases)):
      stamp = k * DT
      ids = sorted(live)
      for j in ids:
        w = logs[j]
        teach, ex, b = ctx[j]
        s = sim.state[j]
        events = b.advance(stamp)
        tick = teach.teacher_tick(stamp, s[:19], s[19:38], events)
        assert len(tick.ik_events) == len(events) <= 1
        for ev in tick.ik_events:
          assert ev.stamp_ns <= stamp
          w["ik_stamp"][k] = ev.stamp_ns
          w["ik_admitted"][k] = ev.admitted
          w["ik_result"][k] = ev.result
          w["ik_reason"][k] = ev.reason.encode()
          w["ik_q"][k] = ev.position
          w["elbow"][k] = ev.elbow_angle
          w["residual"][k] = ev.residual
          w["admitted"][k] = ev.reason not in (
            "ik_feedback_or_target_unavailable",
            "invalid_dual_hand_target",
          )
        w["native_preview"][k] = w["admitted"][max(0, k - 4) : k + 1].sum()
        w["bypass"][k] |= w["native_preview"][k] == 0
        w["pre"][k] = cmd[j, [0, 1, 3]]
        bypass = bool(w["bypass"][k])
        rec = (
          hold(ex, cmd[j, 0], stamp, tick.sequence, tick.endpoint_ns)
          if bypass
          else ex.execute(tick, tick.acceleration)
        )
        assert tick.sequence == rec.sequence
        teach.commit(rec, independent_student=bypass)
        cmd[j] = command(rec)
        w["raw"][k] = tick.acceleration
        w["sequence"][k] = tick.sequence
        w["command_valid"][k] = tick.command_valid
        w["guard"][k] = (tick.status == 3).any()
        for field in FIELDS:
          w[field][k] = getattr(tick, field)
        assert tick.reference_stamp_ns.max() <= stamp
      state, contact, done = sim.advance(cmd)
      tor, sh = motor(), centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AXES])
      for j in ids:
        w = logs[j]
        for name, x in [
          ("receipt", cmd),
          ("contact_mm", contact),
          ("waist_nm", tor),
          ("shoulders", sh),
        ]:
          w[name][k] = x[j]
        w["body_state"][k + 1] = state[j]
        why = (
          "physics"
          if done[j]
          else "detachment"
          if (streak[j] >= rule.sustained_ticks).any()
          else ""
        )
        w["failed"][k] = bool(why)
        if why or k + 1 == cases[j]["ticks"]:
          live.remove(j)
          store(dest, cases[j], w, k, why, sig, g, rt)
      if (k + 1) % 500 == 0:
        print("ticks", k + 1, len(live), round(time.monotonic() - start, 2), flush=True)
      if not live:
        break
  print("elapsed", round(time.monotonic() - start, 2), flush=True)
  return rt
