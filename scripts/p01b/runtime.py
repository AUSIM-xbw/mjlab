"""Fresh P2 lanes. The optional labeler has no access to the student executor."""

from contextlib import ExitStack
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import episode, read
from benchmark_v1.runtime import (
  Physics,
  check_runtime,
  command,
  efforts,
  gate,
  shoulder_reader,
)
from p01.base import AX, DT, A
from p01.features import Kinematics, Observer, combine, packets
from p01.plant import apply, assets, executor, validate
from pilot06.base import ROOT
from pilot06.labels import classify
from pilot06.simulate import FIELDS, buffers

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt


class Shadow:
  """Commit each real receipt once per context. A rejected history has no safe substitute."""

  def __init__(self, stack, tf, ep, steps, interrupt):
    self.stack = stack
    self.tf = tf
    self.ep = gate(ep, steps)[0]
    self.start()
    self.interrupt = interrupt
    self.replay = False
    self.unavailable = False
    self.errors = []
    self.commits = 0
    self.issued = 0
    self.query_s = 0.0
    self.commit_s = 0.0
    self.resync = 0
    self.diff = np.zeros(3)
    self.feedback_miss = 0

  def start(self):
    self.teacher, _ = self.stack.enter_context(
      self.tf.open(origin_ns=self.ep.origin_ns)
    )
    self.b = self.ep.buffer()

  def replay_to(self, k, w):

    self.start()
    self.resync += 1
    for i in range(k):
      s = w["body_state"][i]
      t = i * DT
      tick = self.teacher.teacher_tick(t, s[:19], s[19:38], self.b.advance(t))
      q, v, eff, a = w["receipt"][i]
      rec = ExecutionReceipt(
        sequence=tick.sequence,
        position=q,
        velocity=v,
        effort=eff,
        acceleration=a,
        endpoint_ns=np.full(16, (i - 4) * DT, dtype=np.int64),
      )
      self.teacher.commit(rec, independent_student=True)
    self.replay = False

  def ask(self, k, w):
    if self.unavailable:
      return None
    s = w["body_state"][k]
    t = k * DT
    try:
      if self.replay:
        self.replay_to(k, w)
      if k == self.interrupt:
        raise RuntimeError("injected missed shadow query")
      tick = self.teacher.teacher_tick(t, s[:19], s[19:38], self.b.advance(t))
    except RuntimeError as e:
      self.errors.append([k, "query", str(e)])
      if self.replay:
        self.unavailable = True
      self.replay = True
      return None
    actual = np.stack(
      (tick.position_start, tick.velocity_start, tick.previous_acceleration)
    )
    delta = abs(w["pre"][k] - actual).max(1)
    self.diff = np.maximum(self.diff, delta)
    self.feedback_miss += int(np.any(tick.feedback_stamp_ns != t))
    if (
      (delta > 1e-10).any()
      or tick.sequence != k + 1
      or np.any(tick.start_ns != t - 5 * DT)
      or np.any(tick.endpoint_ns != t - 4 * DT)
      or self.feedback_miss
    ):
      raise ValueError(
        ("misaligned teacher", k, delta, tick.feedback_stamp_ns, tick.start_ns)
      )
    for ev in tick.ik_events:
      w["ik_stamp"][k] = ev.stamp_ns
      w["ik_admitted"][k] = ev.admitted
      w["ik_result"][k] = ev.result
      w["ik_reason"][k] = ev.reason.encode()
      w["ik_q"][k] = ev.position
      w["elbow"][k] = ev.elbow_angle
      w["residual"][k] = ev.residual
      w["teacher_admitted"][k] = ev.reason not in (
        "ik_feedback_or_target_unavailable",
        "invalid_dual_hand_target",
      )
    w["native_preview"][k] = w["teacher_admitted"][max(k - 4, 0) : k + 1].sum()
    w["raw"][k] = tick.acceleration
    w["command_valid"][k] = tick.command_valid
    for name in FIELDS:
      w[name][k] = getattr(tick, name)
    return tick

  def commit(self, k, rec):
    try:
      self.teacher.commit(rec, independent_student=True)
      self.commits += 1
    except RuntimeError as e:
      # Never synthesize a receipt after a native rejection.
      self.errors.append([k, "commit", str(e)])
      if np.any(abs(rec.acceleration) > A + 1e-10):
        self.unavailable = True
      else:
        self.replay = True


class Lane:
  def __init__(self, stack, g, asset, ep, s, steps, shadow, interrupt):
    self.ep = ep
    self.hold_count = 0
    self.hold_peak = np.zeros(3)
    self.hold_recovery = 0
    self.uid = ""
    self.p = packets(ep)
    self.n = steps
    self.ex = stack.enter_context(executor(asset))
    self.obs = Observer(g)
    self.shadow = Shadow(stack, asset[2], ep, steps, interrupt) if shadow else None
    self.w = buffers(
      steps,
      dict(
        bypass=np.zeros(steps, bool),
        request=np.zeros((steps, 16)),
        flags=np.zeros((steps, 16), np.int32),
        outer_reason=np.zeros(steps, np.uint8),
        ready=np.zeros(steps, bool),
        teacher_admitted=np.zeros(steps, bool),
        host=np.zeros((steps, 4), np.int32),
        source=np.full((steps, 9), -1, np.int32),
      ),
    )
    self.w["raw"].fill(np.nan)
    self.w["body_state"][0] = s
    self.x = np.full((steps, 514), np.nan, np.float32)
    self.j = np.full((steps, 2, 6, 9), np.nan, np.float32)
    self.reason = ""

  def observe(self, k):
    w = self.w
    pre = w["pre"][k]
    if k:
      pre[:] = w["receipt"][k - 1, [0, 1, 3]]
    else:
      pre[0] = w["body_state"][0, AX]
    x, j = self.obs.step(
      self.p[k] if k < len(self.p) else None, w["body_state"][k], pre
    )
    b = self.obs.window
    if x is not None:
      self.x[k] = x
      self.j[k] = j
      w["ready"][k] = True
      w["source"][k] = b.sources
    w["bypass"][k] = b.bypass(k)
    w["admitted"][k] = b.reason == "accepted"
    w["outer_reason"][k] = 2 if b.reason == "adjacent" else 0
    w["host"][k, 1] = 4 if b.reason == "trusted" else 5 if b.reason == "accepted" else 0
    w["sequence"][k] = k + 1
    if self.shadow:
      start = monotonic()
      tick = self.shadow.ask(k, w)
      self.shadow.query_s += monotonic() - start
      if tick is not None:
        self.shadow.issued += 1
      return tick
    return None

  def execute(self, k, pred, tick):
    w = self.w
    pre = w["pre"][k]
    hold = w["bypass"][k] or (not w["ready"][k] and not self.obs.window.starts)
    if not w["ready"][k]:
      pred = np.zeros(16) if hold else -pre[1] * 200
      w["guard"][k] = not w["bypass"][k]
    if not np.isfinite(pred).all():
      raise ValueError("nonfinite action")
    w["request"][k] = pred
    rec = apply(self.ex, pred, pre, k, hold)
    w["flags"][k] = self.ex.last_constraint_flags
    cmd = command(rec)
    w["receipt"][k] = cmd
    if hold and (not np.array_equal(cmd[0], pre[0]) or cmd[[1, 3]].any()):
      # Preserve native receipts. Measure ulps in position units over one 5 ms interval.
      dt = DT * 1e-9
      delta = abs(cmd[0] - pre[0])
      budget = 8 * np.finfo(float).eps * np.maximum(1.0, abs(pre[0]))
      peaks = np.array([delta.max(), abs(cmd[1]).max(), abs(cmd[3]).max()])
      self.hold_peak = np.maximum(self.hold_peak, peaks)
      residual = np.maximum(
        delta, np.maximum(abs(cmd[1]) * dt, abs(cmd[3]) * dt * dt / 2)
      )
      if np.any(residual > budget):
        # A flagged recovery remains authoritative, with no editing or substitution.
        assert np.all(w["flags"][k, residual > budget] == 2), (
          self.uid,
          k,
          peaks,
          w["flags"][k],
        )
        validate(self.ex, pred, pre, k, hold, rec)
        self.hold_recovery += 1
      else:
        self.hold_count += 1
      if self.hold_count + self.hold_recovery == 1:
        print("HOLD_CHECK", self.uid, k, peaks, w["flags"][k], flush=True)
    if self.shadow and tick is not None:
      validate(self.ex, pred, pre, k, hold, rec)
      start = monotonic()
      self.shadow.commit(k, rec)
      self.shadow.commit_s += monotonic() - start
    return cmd

  def finish(self, m):
    self.w = {
      name: x[: m + int(name in ("body_state", "body_state_ns"))]
      for name, x in self.w.items()
    }
    self.x = self.x[:m]
    self.j = self.j[:m]
    w = self.w
    if self.shadow:
      labels = classify(dict(w, bypass=w["native_preview"] == 0))
      w.update(labels)
      w["axis"] = labels["valid"] & w["ready"][:, None]

  def samples(self):
    w = self.w
    y = np.where(w["axis"], w["raw"], np.nan)
    i = w["axis"].any(1)
    return combine(self.x[i], y[i], self.j[i]), np.flatnonzero(i)


@torch.no_grad()
def run(folder, cases, net, steps=None, *, label=False, action=None, interrupt=None):
  t = monotonic()
  eps = [episode(folder, c) for c in cases]
  rule = DetachmentRule.from_config()
  n = len(cases)
  active = set(range(n))
  asset = assets()
  g = Kinematics()
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    assert check_runtime(sim.env) == read(ROOT / "runtime-0.json")["runtime"]
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    lanes = []
    for i, c in enumerate(cases):
      m = min(c["ticks"], steps or c["ticks"])
      lanes.append(
        Lane(
          stack,
          g,
          asset,
          eps[i],
          sim.state[i],
          m,
          label if isinstance(label, bool) else label[i],
          interrupt.get(i) if interrupt else None,
        )
      )
    for lane, c in zip(lanes, cases, strict=True):
      lane.uid = c["id"]
    cmd = np.zeros((n, 4, 16))
    streak = np.zeros((n, 16), int)
    for k in range(max(lane.n for lane in lanes)):
      ids = sorted(active)
      if not ids:
        break
      ticks = {i: lanes[i].observe(k) for i in ids}
      x = np.zeros((n, 514), np.float32)
      for i in ids:
        if lanes[i].w["ready"][k]:
          x[i] = lanes[i].x[k]
      pred = (
        net(torch.from_numpy(x).cuda()).double().cpu().numpy()
        if net is not None
        else np.zeros((n, 16))
      )
      for i in ids:
        if action:
          pred[i] = action(i, k, pred[i])
        cmd[i] = lanes[i].execute(k, pred[i], ticks[i])
      state, contact, done = sim.advance(cmd)
      tor, sh = motor(), centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AX])
      for i in ids:
        lane = lanes[i]
        w = lane.w
        w["body_state"][k + 1] = state[i]
        w["contact_mm"][k] = contact[i]
        w["waist_nm"][k] = tor[i]
        w["shoulders"][k] = sh[i]
        lane.reason = (
          "physics"
          if done[i]
          else "detachment"
          if (streak[i] >= rule.sustained_ticks).any()
          else ""
        )
        w["failed"][k] = bool(lane.reason)
        if lane.reason or k + 1 == lane.n:
          lane.finish(k + 1)
          active.remove(i)
          cmd[i, 1:] = 0
  print(
    "P2",
    cases[0]["id"],
    n,
    [len(lane.w["request"]) for lane in lanes],
    round(monotonic() - t, 2),
  )
  return lanes
