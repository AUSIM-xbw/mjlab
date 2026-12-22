"""Both controllers use the same feedback-only P1 plant, fresh contexts and a causal gate."""

import copy
import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mz2603_mlp_collect import Physics
from mz2603_mlp_run import Arrivals, Policies
from mz2603_standard_replay import actor_digest, efforts, shoulder_reader
from mz2603_teacher_acceptance import initial_conditions
from t03.physics import check_runtime

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.teacher import teacher_files
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import Observer, measured
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load as load_mlp
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir
from mjlab.tasks.mz2603_teleop.commands import h50_root
from mjlab.tasks.mz2603_teleop.native import NativeBatch, assets, bridge_path
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry
from mjlab.utils.torch import configure_torch_backends

from .common import (
  DT,
  checked,
  digest,
  episode,
  load,
  norm,
  read,
  save,
  sha,
  wavepath,
)

A1 = "66094094f673e24e07cd022ee4714f7493e6b04178304bcdd1e077ecb7f8c1cc"
H50 = "b75deb56d9dbef4d0cff922e373e9216af03f1cf798f6d33f456d388b7d40186"
MLP = "7b59dea130377b75164f872e046546dedbdf19994c2851e132d5ba50f1ab7acb"
NORM = "f7a8e75e4356131b60530ccc552d8f69b898fca7215d9d1e29b1815faf5abe68"
WRAP = "47cc0c36f635c9145981d29b8eb944e78d21a96be06b3fd52d9429b4add38579"
RELEASE = h50_root() / "release"
P1 = Path(os.environ["T03"]) / "engineering/P1/physics.json"


def configure():
  torch.manual_seed(42)
  torch.set_num_threads(1)
  configure_torch_backends(allow_tf32=False)


def identify():
  tf = teacher_files()
  assert tf.provenance["label"] == "A1@" + os.environ["MZ2603_PHYSICS"]
  w = (
    Path(os.environ["MZ2603_LAB_HOME"])
    / "artifacts/mz2603_rl_phase0_20261212/e3/initial_h50.pt"
  )
  hist = read(P1)
  for p, h in hist["paths"].items():
    checked(p, h)
  for p, h in [
    (tf.native, A1),
    (RELEASE / "selected.pt", H50),
    (h50_root() / "training/H50/step-008192.pt", H50),
    (RELEASE / "normalization.npz", NORM),
    (w, WRAP),
  ]:
    checked(p, h)
  net, stats = load_mlp(RELEASE / "selected.pt")
  scale = load(RELEASE / "normalization.npz")
  assert all(np.array_equal(v, scale[k]) for k, v in stats.items())
  policy = net.policy.export_model(stats["a_scale"])
  assert actor_digest(policy) == MLP
  state = torch.load(w, weights_only=False, map_location="cpu")["actor_state_dict"]
  other = copy.deepcopy(policy)
  other.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
  assert actor_digest(other) == MLP
  x = torch.randn(64, 384, generator=torch.Generator().manual_seed(42))
  with torch.no_grad():
    assert torch.equal(policy(x), other(x)) and policy(x).shape == (64, 16)
  files = [
    tf.native,
    tf.ik,
    tf.executor,
    tf.controller,
    tf.urdf,
    w,
    RELEASE / "selected.pt",
    RELEASE / "normalization.npz",
    observer_dir() / "observer.so",
    bridge_path(),
    *assets(h50_root()),
    P1,
  ]
  return dict(
    files={str(p.resolve()): sha(p) for p in files},
    teacher=tf.provenance,
    H50_mlp=actor_digest(policy),
    H50_inference_max_difference=0.0,
    inputs=384,
    axes=JOINT_NAMES,
    torch=str(torch.__version__),
    device=torch.cuda.get_device_name(),
    training=False,
    dr=False,
    test=False,
    history="target-history-v2",
    old_wave_reads=0,
  )


def gate(ep, ticks):
  """Adjacent source packets. Never compare a returning stream to a stale held pose."""
  p = ep.poses[:, :2]
  invalid = ~np.isfinite(p).all((1, 2)) | (norm(p[..., 3:]) < 1e-8).any(1)
  reason = np.zeros(len(p), np.uint8)
  good = np.flatnonzero(~invalid)
  jump = (norm(np.diff(p[good, :, :3], axis=0)) > 0.0225 + 1.0e-15).any(1)
  reason[good[1:][jump]] = 2
  reason[invalid] = 1
  ok = reason == 0
  s, r = ep.stamp_ns, ep.available_ns
  if not (np.all(s <= r) and np.all(np.diff(s) > 0) and np.all(np.diff(r) >= 0)):
    raise ValueError("clock")
  t = np.arange(ticks) * DT
  n = np.searchsorted(r[ok], t, side="right")
  last = np.r_[-1, s[ok]][n]
  left = np.searchsorted(s[ok], t - 5 * DT, side="right")
  preview = np.maximum(0, n - left)
  filtered = replace(ep, stamp_ns=s[ok], available_ns=r[ok], poses=ep.poses[ok])
  return filtered, dict(
    outer_reason=reason,
    last_source_ns=last,
    preview_count=preview.astype("i1"),
    bypass=preview == 0,
  )


def command(c):
  return np.stack((c.position, c.velocity, c.effort, c.acceleration))


def hold(ex, q, now, sequence, endpoint=None):
  """Zero-period native receipt. Its target-state force feedforward is still computed."""
  t = np.full(16, now, np.int64)
  z = np.zeros(16)
  return ex._execute(
    sequence,
    q,
    z,
    z,
    t,
    np.zeros(16, np.int64),
    q,
    z,
    z,
    t + DT if endpoint is None else endpoint,
  )


def fk_check(g, w):
  state = w["body_state"]
  ix = np.unique(np.linspace(0, len(state) - 1, min(len(state), 11), dtype=int))
  actual = np.stack([g.fk(s[:19])[:2] for s in state[ix]])
  obs = state[ix, 38:52].reshape(-1, 2, 7)
  mm = norm((actual - obs)[..., :3]).max() * 1000
  from .common import angle

  deg = angle(actual[..., 3:], obs[..., 3:]).max()
  assert mm < 0.005 and deg < 0.003, (mm, deg)
  return dict(fk_mm=mm, fk_deg=deg, n=len(ix))


@torch.inference_mode()
def batch(folder, dest, model, cases, signature, probe=False):
  eps = [episode(folder, c) for c in cases]
  n = len(cases)
  steps = max(x["ticks"] for x in cases)
  prepared = [gate(e, c["ticks"]) for e, c in zip(eps, cases, strict=True)]
  inputs = [p[0] for p in prepared]
  logs = [p[1] for p in prepared]
  q, v, _ = initial_conditions(eps)
  g = Geometry()
  policy = model == "H50"
  rule = DetachmentRule.from_config()
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    runtime = check_runtime(sim.env)
    np.testing.assert_allclose(sim.state[:, :19], q, atol=2e-6)
    np.testing.assert_allclose(sim.state[:, 19:38], v, atol=2e-6)
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    cmd = np.zeros((n, 4, 16))
    cmd[:, 0] = sim.state[:, AXES]
    if policy:
      net = Policies({"H50": checked(RELEASE / "selected.pt", H50)}, n)
      assert actor_digest(net.models[0]) == MLP
      host = Observer(observer_dir(), batch=n)
      stack.callback(host.close)
      arrivals = Arrivals(inputs, steps)
      native = NativeBatch(h50_root(), n, min(n, 8), stack)

    else:
      tf = teacher_files(revision=model)
      if model == "A1":
        checked(tf.native, A1)
      ctx = [
        (*stack.enter_context(tf.open(origin_ns=e.origin_ns)), e.buffer())
        for e in inputs
      ]
    for j, (w, c) in enumerate(zip(logs, cases, strict=True)):
      m = c["ticks"]

      def buf(*shape, dtype="f8", m=m):
        return np.zeros((m, *shape), dtype=dtype)

      w.update(
        body_state=np.zeros((m + 1, 59)),
        receipt=buf(4, 16),
        raw=buf(16),
        request=buf(16),
        guard=buf(dtype=bool),
        flags=buf(16, dtype="i4"),
        contact_mm=buf(),
        waist_nm=buf(5),
        shoulders=buf(2, 3),
        failed=buf(dtype=bool),
        pre=buf(3, 16),
        reference_ns=buf(7 if policy else 13, dtype="i8") - 1,
        native_preview=buf(dtype="i1"),
        admitted=buf(dtype=bool),
        effective_start=buf(2, 16),
        period_ns=buf(16, dtype="i8"),
        endpoint_ns=buf(16, dtype="i8"),
      )
      w["body_state"][0] = sim.state[j]
      if policy:
        w.update(host=buf(4, dtype="i4"))
      else:
        w.update(
          ik_result=buf(dtype="i1"),
          ik_admitted=buf(dtype=bool),
          ik_reason=buf(dtype="U48"),
          status=buf(16, dtype="i1"),
          reference_count=buf(16, dtype="i1"),
          playback_ns=buf(dtype="i8") - 1,
          ik_q=buf(16) + np.nan,
          ik_stamp=buf(dtype="i8") - 1,
          elbow=buf(2) + np.nan,
          residual=buf(2, 2) + np.nan,
          sequence=buf(dtype="i8"),
          feedback_stamp_ns=buf(16, dtype="i8"),
        )

    def admission(w, k, event):
      w["admitted"][k] = event
      w["native_preview"][k] = w["admitted"][max(0, k - 4) : k + 1].sum()
      w["bypass"][k] |= w["native_preview"][k] == 0
      return w["bypass"][k]

    live = set(range(n))
    streak = np.zeros((n, 16), int)
    for k in range(steps):
      t = k * DT
      indices = sorted(live)
      bypass = np.array([j not in live or logs[j]["bypass"][k] for j in range(n)])
      prev = cmd[:, [0, 1, 3]].copy()
      if policy:
        x, h = arrivals.observe(host, k, measured(sim.state, cmd))
        ages = x[:, [118, 140, 162, 184, 206, 228, 250]]
        refs = np.where(ages < 0, -1, t - np.rint(ages.astype(float) * DT).astype("i8"))
        assert (refs <= t).all()
        for j in indices:
          bypass[j] = admission(logs[j], k, h[j, 0] >= 0)
        x[bypass] = 0.0
        raw = net(x).astype(float) if not bypass.all() else np.zeros((n, 16))
        guard = h[:, 3].astype(bool)
        req = raw.copy()
        req[guard] = -cmd[guard, 1] / 0.005
        req[bypass] = 0
        cmd[bypass, 1] = 0
        cmd, flags = native.execute(np.full(n, k, dtype=np.int64), req, cmd)
        for j in indices:
          w = logs[j]
          if bypass[j]:
            # v_start=a=0 in the constrained native 5ms step; feedforward remains active.
            if np.any(cmd[j, 0] != prev[j, 0]) or cmd[j, [1, 3]].any():
              raise ValueError("stream hold failed")
          w["effective_start"][k] = prev[j, :2]
          w["period_ns"][k] = 0 if bypass[j] else DT
          w["endpoint_ns"][k] = t + DT
          w["flags"][k] = flags[j]
          w["guard"][k] = guard[j]
          w["host"][k] = h[j]
          w["raw"][k] = raw[j] if not bypass[j] else np.nan
          w["request"][k] = req[j]
          w["reference_ns"][k] = refs[j]
      else:
        for j in indices:
          w = logs[j]
          teach, ex, b = ctx[j]
          s = sim.state[j]
          tick = teach.teacher_tick(t, s[:19], s[19:38], b.advance(t))
          bypass[j] = admission(
            w,
            k,
            any(
              ev.reason
              not in ("ik_feedback_or_target_unavailable", "invalid_dual_hand_target")
              for ev in tick.ik_events
            ),
          )
          w["effective_start"][k] = [tick.position_start, tick.velocity_start]
          w["period_ns"][k] = np.where(
            (tick.status == 1) & ~bypass[j], tick.period_ns, 0
          )
          w["endpoint_ns"][k] = tick.endpoint_ns
          if bypass[j]:
            c = hold(ex, prev[j, 0], t, tick.sequence, tick.endpoint_ns)
          else:
            c = ex.execute(tick, tick.acceleration)
          # The frozen native independent-receipt API validates an external zero-speed hold.
          teach.commit(c, independent_student=bool(bypass[j]))
          cmd[j] = command(c)
          w["raw"][k] = tick.acceleration
          w["request"][k] = tick.acceleration if not bypass[j] else 0
          w["flags"][k] = (
            (abs(c.acceleration - tick.acceleration) > 1e-5)
            & (tick.status == 1)
            & ~bypass[j]
          )
          w["status"][k] = tick.status
          w["guard"][k] = (tick.status == 3).any()
          w["reference_count"][k] = tick.reference_count
          axis = int(tick.reference_count.argmax())
          count = int(tick.reference_count[axis])
          if count:
            rt = tick.reference_stamp_ns[axis, :count]
            assert count <= 13 and max(rt) <= t, (k, rt)
            w["reference_ns"][k, :count] = rt
            w["playback_ns"][k] = tick.reference_time_ns[axis]
          if probe and count:
            assert all(
              np.array_equal(tick.reference_stamp_ns[joint, :count], rt)
              for joint in range(16)
              if tick.reference_count[joint] == count
            )
          w["sequence"][k] = tick.sequence
          w["feedback_stamp_ns"][k] = tick.feedback_stamp_ns
          for ev in tick.ik_events:
            assert ev.stamp_ns <= t
            w["ik_q"][k] = ev.position
            w["ik_stamp"][k] = ev.stamp_ns
            w["elbow"][k] = ev.elbow_angle
            w["residual"][k] = ev.residual
            w["ik_result"][k] = ev.result
            w["ik_admitted"][k] = ev.admitted
            w["ik_reason"][k] = ev.reason
      state, contact, done = sim.advance(cmd)
      torque, shoulders = motor(), centers()
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AXES])
      for j in indices:
        w, c = logs[j], cases[j]
        for key, value in (
          ("pre", prev),
          ("receipt", cmd),
          ("contact_mm", contact),
          ("waist_nm", torque),
          ("shoulders", shoulders),
        ):
          w[key][k] = value[j]
        w["body_state"][k + 1] = state[j]
        failure = (
          "physics"
          if done[j]
          else "detachment"
          if (streak[j] >= rule.sustained_ticks).any()
          else ""
        )
        w["failed"][k] = bool(failure)
        if failure or k + 1 == c["ticks"]:
          live.remove(j)
          m = k + 1
          z = {
            key: a[: m + 1]
            if key == "body_state"
            else a
            if key == "outer_reason"
            else a[:m]
            for key, a in w.items()
          }
          z.update(decision_ns=np.arange(m) * DT, body_state_ns=np.arange(m + 1) * DT)
          f = wavepath(dest, model, c)
          f.parent.mkdir(parents=True, exist_ok=True)
          np.savez_compressed(f, **z)
          meta = dict(
            id=c["id"],
            suite=c["suite"],
            controller=model,
            model_sha256=H50 if policy else sha(tf.native),
            signature=signature,
            input_sha256=c["input_sha256"],
            ticks=m,
            expected=c["ticks"],
            complete=not failure,
            reason=failure,
            sha256=sha(f),
            runtime=digest(runtime),
            teacher_calls=0 if policy else m,
            **fk_check(g, z),
          )
          save(f.with_suffix(".json"), meta)
          print(model, c["id"], m, failure or "complete", flush=True)
      if (k + 1) % 1000 == 0:
        print(model, k + 1, steps, len(live), flush=True)
      if not live:
        break
    if policy:
      assert actor_digest(net.models[0]) == MLP
    return runtime
