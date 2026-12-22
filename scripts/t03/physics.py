"""Preflight with the compiled robot, native executors and the live CUDA plant."""

import sys
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml
from mz2603_mlp_collect import Physics
from mz2603_standard_replay import teacher_step
from review68.shared import fingerprint, save, seal, sha, table

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES, profile
from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator
from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.teacher import teacher_files
from mjlab.tasks.mz2603_teleop import posture, t03
from mjlab.tasks.mz2603_teleop.commands import h50_root
from mjlab.tasks.mz2603_teleop.native import (
  NativeBatch,
  assets,
  bridge_path,
  reacquire_dir,
)
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import SOURCE, load_synthetic

P1 = profile.PHYSICS == "P1"
P2 = profile.PHYSICS == "P2"
BOUND = 1.04719755 if P2 else 1.047 if P1 else 0.5
KP = 3000 if P1 or P2 else 2000
MOTORS = ["motor_" + s for s in JOINT_NAMES if s != "Waist2_Joint"] + [
  "tendon_motor_left",
  "tendon_motor_right",
]
TOL = 1e-7


def params(model, prefix):
  mpc = yaml.safe_load(profile.CONTROLLER.read_text())["/**"]["ros__parameters"][
    "trajectory_mpc"
  ]
  if (
    mpc["teleop"]["timing"]["prediction_horizon_sec"],
    mpc["teleop"]["playback_delay_sec"],
  ) != (0.015, 0.025):
    raise ValueError("Teacher timing")
  rule = DetachmentRule.from_config()
  joints = {}
  for name in PUBLIC_JOINT_NAMES:
    j = model.joint(prefix + name)
    info = mpc["common"]["joints"].get(name, {}) | mpc["teleop"].get("joints", {}).get(
      name, {}
    )
    joints[name] = dict(
      range=j.range.tolist(), axis=j.axis.tolist(), limited=bool(j.limited[0]), mpc=info
    )
    if name in JOINT_NAMES:
      i = JOINT_NAMES.index(name)
      np.testing.assert_allclose(
        j.range,
        [-0.01, 0.85]
        if P2 and name == "Waist2_Joint"
        else [rule.lower[i], rule.upper[i]],
        rtol=0,
        atol=TOL,
      )
  np.testing.assert_array_equal(joints["Waist1_Joint"]["range"], [-BOUND, BOUND])
  np.testing.assert_array_equal(
    joints["Waist2_Joint"]["range"], [-0.01, 0.85] if P2 else [0, 0.8]
  )
  lock = model.equality(prefix + "zero_hold_Waist3")
  if not model.eq_active0[lock.id] or np.any(model.eq_data[lock.id, :5]):
    raise ValueError("Roll lock")
  motors = {}
  for name in MOTORS + ["motor_Head1_Joint", "motor_Head2_Joint"]:
    a = model.actuator(prefix + name)
    j = model.joint(a.trnid[0]).name.removeprefix(prefix)
    kp, kd = -a.biasprm[1:3]
    if "arm" in j:
      gains = (500, 10) if int(j[4]) <= 4 else (200, 5)
    elif "Head" in j:
      gains = (120, 12)
    else:
      gains = (KP, 50)
    if (kp, kd) != gains or a.gear[0] != 1 or (name in MOTORS and j not in name):
      raise ValueError((name, j, kp, kd))
    motors[name] = dict(
      joint=j,
      kp=kp,
      kd=kd,
      gear=a.gear[0],
      delay=model.actuator_delay[a.id],
      force_range=a.forcerange.tolist(),
      ctrladr=int(model.actuator_ctrladr[a.id]),
    )
  return dict(
    joints=joints,
    motors=motors,
    lock=True,
    axis_order=list(JOINT_NAMES),
    mpc_time=mpc["teleop"]["timing"],
    dt=model.opt.timestep,
  )


def excitation(g):
  m = g.model
  ids = np.array([m.actuator(name).id for name in MOTORS])
  at = m.actuator_ctrladr[ids]
  out = []
  for key, u in dict(
    position=[0.001, 0, 0],
    velocity=[0, 0.01, 0],
    ff=[0, 0, 1.25],
    negative=[-0.001, -0.01, -1.25],
    saturated=[1, 0, 0],
  ).items():
    d = mj.MjData(m)
    values = []
    for _ in range(32):
      d.qpos[:] = 0
      d.qvel[:] = 0
      d.ctrl[at[:, None] + np.arange(3)] = u
      mj.mj_step(m, d)
      values.append(d.actuator_force[ids].copy())
    for i, j in enumerate(ids):
      a = m.actuator(j)
      expected = np.clip(
        -a.biasprm[1] * u[0] - a.biasprm[2] * u[1] + u[2], *a.forcerange
      )
      trace = np.array(values)[:, i]
      first = int(np.flatnonzero(abs(trace) > 1e-10)[0])
      np.testing.assert_allclose(trace[first:], expected, atol=1e-8, rtol=0)
      if abs(first * m.opt.timestep - m.actuator_delay[j]) > m.opt.timestep:
        raise ValueError(a.name)
      out.append(
        dict(
          motor=a.name,
          mode=key,
          dq=u[0],
          dv=u[1],
          ff=u[2],
          expected=expected,
          actual=trace[-1],
          onset_s=first * m.opt.timestep,
        )
      )
  return out


def inputs(g, dest, yaws):
  rows = []
  for i, yaw in enumerate(yaws):
    q = g.neutral.copy()
    q[0] = yaw
    targets = np.repeat(g.fk(q)[None], 121, axis=0)
    times = np.arange(len(targets)) * 5_000_000
    path = dest / f"pose{i}.npz"
    np.savez(
      path,
      source=SOURCE,
      q0=q,
      v0=g.zero,
      poses=targets,
      stamp_ns=times,
      available_ns=times,
    )
    rows.append(
      dict(
        id=i,
        input=str(path),
        input_sha256=sha(path),
        ticks=len(times) - 1 + 60,
        split="synthetic",
      )
    )
  return rows


def teacher_test(eps):
  files = teacher_files()
  out = []
  for e in eps:
    with files.open(origin_ns=e.origin_ns) as (teacher, exe):
      initial = e.q0[AXES]
      delta = np.zeros(16)
      delta[0] = -np.sign(initial[0])
      sample = exe.integrate(delta, initial, delta * 0, 0, sequence=1)
      if abs(sample.position[0] - initial[0]) > 0.001:
        raise ValueError("A1 executor clipping")
    with files.open(origin_ns=e.origin_ns) as pair:
      ctx = (*pair, e.buffer())
      qs = []
      commands = []
      accepted = 0
      for k in range(50):
        tick, cmd = teacher_step(ctx, k, np.r_[e.q0, e.v0])
        commands.append(cmd[0, 0])
        accepted += int(np.any(tick.status == 1))
        qs.extend(float(ev.position[0]) for ev in tick.ik_events if ev.admitted)
      row = dict(
        reset=e.q0[0],
        integrated=sample.position[0],
        tracking=accepted,
        ik=qs,
        command=commands,
      )
      print("A1", row["reset"], accepted, len(qs), qs[:2], commands[-1], flush=True)
      out.append(row)
  return out


def compare_fk(g):
  widths = []
  rng = np.random.default_rng(42)
  rule = DetachmentRule.from_config()
  for _ in range(48):
    q = g.neutral.copy()
    q[AXES] = rng.uniform(rule.lower, rule.upper)
    g.fk(q)
    xyz = np.stack([g.data.body(f"{s}arm0{i}_Link").xpos for i in (1, 4) for s in "LR"])
    widths.append(
      abs(
        posture.elbow_width(xyz[None]) - posture.elbow_width(t03.frames(q[None, AXES]))
      ).max()
    )
  j = g.model.joint("Waist1_Joint").id
  np.testing.assert_allclose(g.data.xaxis[j], [0, 0, 1], rtol=0, atol=1e-12)
  np.testing.assert_allclose(
    g.data.xanchor[j], [t03.YAW_X, 0, 0.06345], rtol=0, atol=1e-12
  )
  if max(widths) > 1e-12:
    raise ValueError(widths)
  return max(widths)


def check_runtime(env):
  sim = env.sim
  model = sim.mj_model
  desc = params(model, "robot/")
  waist = next(
    a for a in env.scene["robot"].actuators if isinstance(a, ParallelWaistActuator)
  )
  if waist.cfg.use_velocity_target or env.step_dt != 0.005 or env.physics_dt != 0.001:
    raise ValueError("Changed plant")
  ids = [model.actuator("robot/" + x).id for x in MOTORS]
  gpu = sim.wp_model.actuator_biasprm
  if not isinstance(gpu, torch.Tensor):
    import warp as wp

    gpu = wp.to_torch(gpu)
  vals = (
    gpu.detach().cpu().numpy().reshape(-1, len(model.actuator_trnid), 10)[:, ids, 1:3]
  )
  np.testing.assert_array_equal(
    vals, np.broadcast_to(model.actuator_biasprm[ids, 1:3], vals.shape)
  )
  return desc


def sweeps(eps, dest):
  targets = [
    (0, s * v)
    for s in (-1, 1)
    for v in ([0.49, 0.51, 0.8, 1.04, 1.046, 1.047, 1.10] if P1 else [0.49, 0.51])
  ] + [(1, v) for v in (-0.08, 0, 0.025, 0.8, 0.88)]
  n = len(targets)
  with ExitStack() as stack:
    sim = Physics(stack, [eps[0]] * n)
    runtime = check_runtime(sim.env)
    batch = NativeBatch(h50_root(), n, 12, stack, train_reacquire=True)
    amax = batch.max_acceleration
    q = sim.state[:, AXES].astype(float)
    receipt = np.zeros((n, 4, 16))
    receipt[:, 0] = q
    target = q.copy()
    for j, (i, x) in enumerate(targets):
      target[j, i] = x
    history = []
    for k in range(600):
      ref = target if k < 340 else q
      # Engineering servo only, using the unmodified native integrated receipts.
      req = np.clip(100 * (ref - receipt[:, 0]) - 20 * receipt[:, 1], -amax, amax)
      receipt, flags = batch.execute(np.full(n, k, np.int64), req, receipt)
      measured, contact, terminated = sim.advance(receipt)
      if not np.isfinite(measured).all() or terminated.any():
        raise ValueError(("Plant", k, np.flatnonzero(terminated)))
      history.append(
        np.column_stack(
          (receipt[:, 0, :2], receipt[:, 1, :2], measured[:, :3], flags[:, :2], contact)
        )
      )
    h = np.stack(history)
    np.savez(
      dest / "sweeps.npz",
      data=h,
      targets=targets,
      columns=[
        "cmd_y",
        "cmd_p",
        "vel_y",
        "vel_p",
        "yaw",
        "pitch",
        "roll",
        "flags_y",
        "flags_p",
        "contact",
      ],
    )
    detail = []
    for j, (axis, x) in enumerate(targets):
      y = np.clip(x, batch.rule.lower[axis], batch.rule.upper[axis])
      z = h[:, j]
      row = dict(
        axis=axis,
        request=x,
        clamped=y,
        command=z[339, axis],
        actual=z[339, axis + 4],
        maximum=np.max(abs(z[:, axis])),
        vmax=np.max(abs(z[:, axis + 2])),
        return_cmd=z[-1, axis],
        return_actual=z[-1, axis + 4],
        corrected_ticks=int(np.count_nonzero(z[:, axis + 7])),
        roll_max=np.max(abs(z[:, 6])),
      )
      print("Sweep", row, flush=True)
      detail.append(row)
    table(dest / "sweeps.csv", detail)
    for r in detail:
      axis = int(r["axis"])
      if (
        abs(r["clamped"] - r["command"]) > 1e-4
        or r["maximum"] > batch.rule.upper[axis] + 1e-6
        or abs(r["return_cmd"] - q[0, axis]) > 0.001
        or r["vmax"] > 4 + TOL
        or (
          axis == 0
          and (
            abs(r["actual"] - r["command"]) > 0.008 or abs(r["return_actual"]) > 0.008
          )
        )
      ):
        raise ValueError(r)
    return runtime, detail


def main(dest):
  dest.mkdir(parents=True, exist_ok=True)
  g = Geometry()
  files = teacher_files()
  paths = [
    *assets(h50_root()),
    files.executor,
    files.native,
    files.ik,
    profile.ACTIVE / "scene.xml",
    profile.ACTIVE / "mz2603.urdf",
    bridge_path(),
    reacquire_dir() / "observer.so",
    h50_root() / "release/normalization.npz",
  ]
  info = dict(
    profile=profile.PHYSICS,
    paths={str(p.resolve()): sha(p) for p in paths},
    teacher=files.provenance,
    compiled=params(g.model, ""),
    width_max=compare_fk(g),
  )
  print("Model, FK", info["width_max"], flush=True)
  table(dest / "excitation.csv", excitation(g))
  rows = inputs(g, dest, [0, -0.8, 0.8, -1.04, 1.04] if P1 else [0, -0.49, 0.49])
  save(dest / "cases.json", rows)
  eps = [load_synthetic(r["input"]) for r in rows]
  info["ik"] = teacher_test(eps)
  save(dest / "native.json", info)
  info["runtime"], info["sweeps"] = sweeps(eps, dest)
  info["runtime_sha256"] = fingerprint(info["runtime"])
  info["extended_ik"] = all(
    r["tracking"]
    and r["ik"]
    and (
      not r["reset"]
      or np.max(np.sign(r["reset"]) * np.array(r["ik"])) > (0.5 if P1 else 0.2)
    )
    for r in info["ik"]
  )
  file = dest / "physics.json"
  save(file, info)
  seal(file)
  print("Checked", file, info["extended_ik"], info["runtime_sha256"])


if __name__ == "__main__":
  main(Path(sys.argv[1]) / "engineering" / profile.PHYSICS)
