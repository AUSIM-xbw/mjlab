"""Separate GPU diagnostic. P2 sim and frozen single-tick path, no feedback in feedforward."""

from contextlib import ExitStack

import numpy as np
from benchmark_v1.common import episode
from benchmark_v1.runtime import Physics, check_runtime, configure, efforts
from p01.base import manifest

from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator

from .engineering import DT, ROOT, PoseEvent, Z, load, open_teacher, save


def main():
  configure()
  c = next(c for c in manifest() if c["id"] == "D2_003")
  ep = episode(ROOT, c)
  w = load(ROOT / "waves/A2/D2/D2_003.npz")
  n = 320
  d = {}
  with ExitStack() as ctx:
    sim = Physics(ctx, [ep])
    check_runtime(sim.env)
    motor = efforts(sim)
    waist = next(
      a
      for a in sim.env.scene["robot"].actuators
      if isinstance(a, ParallelWaistActuator)
    )
    tc, ex = ctx.enter_context(open_teacher())
    model = sim.env.sim.mj_model
    for k in range(n):
      t = k * DT
      s = w["body_state"][k]
      tick = tc.teacher_tick(t, s[:19], s[19:38], (PoseEvent(k, t, t, ep.poses[k]),))
      rec = ex.execute(tick, tick.acceleration)
      tc.commit(rec)
      cmd = np.stack([rec.position, rec.velocity, rec.effort, rec.acceleration])
      np.testing.assert_array_equal(cmd, w["receipt"][k])
      pre = sim.state[0].copy()
      state, _, done = sim.advance(cmd[None])
      assert not done.any() and not waist.invalid_command.any().item()
      values = dict(
        t_ns=t,
        arrival=ep.available_ns[k],
        source=ep.stamp_ns[k],
        reference=tick.reference_stamp_ns,
        target=ep.poses[k],
        sequence=tick.sequence,
        ik_q=tick.ik_events[0].position,
        request=tick.acceleration,
        receipt=cmd,
        recorded_feedback=s,
        state_in=pre,
        state_out=state[0],
        native_effort=tick.effort,
        held_ctrl=waist.held_ctrl[0].cpu().numpy(),
        ctrl=sim.env.sim.data.ctrl[0].cpu().numpy(),
        force=sim.env.sim.data.actuator_force[0].cpu().numpy(),
        waist_nm=motor()[0],
      )
      for name, x in values.items():
        d.setdefault(name, []).append(np.array(x, copy=True))
    names = [model.actuator(j).name for j in range(len(model.actuator_trnid))]
    channels = {
      key: np.array(getattr(model, key)).tolist()
      for key in dir(model)
      if key.startswith("actuator_ctrl") and ("adr" in key or "num" in key)
    }
  d = {k: np.stack(x) for k, x in d.items()}
  assert not d["held_ctrl"][:, [1, 4]].any()
  assert np.max(np.abs(d["receipt"][:, 1, 1])) > 0.1
  assert np.isfinite(d["ctrl"]).all() and np.isfinite(d["force"]).all()
  effort_error = float(np.abs(d["native_effort"] - d["receipt"][:, 2]).max())
  np.savez_compressed(Z / "review/motor.npz", **d)
  save(
    Z / "review/motor.json",
    dict(
      ticks=n,
      id=c["id"],
      names=names,
      channels=channels,
      step_ns=DT,
      held_ctrl=["Lq", "Lv", "Lff", "Rq", "Rv", "Rff"],
      waist_nm=["yaw", "pitch", "roll", "left", "right"],
      motor_velocity_abs_max=float(np.abs(d["held_ctrl"][:, [1, 4]]).max()),
      receipt_v_pitch_abs_max=float(abs(d["receipt"][:, 1, 1]).max()),
      pitch_command_minus_recorded_feedback_abs_max=float(
        abs(d["receipt"][:, 0, 1] - d["recorded_feedback"][:, 1]).max()
      ),
      request_effort_vs_receipt_abs_max=effort_error,
      receipt_vs_pilot_abs_max=0,
      feedback="recorded_feedback is the teacher input. state_in/out come from a new GPU replay of the exact receipt.",
    ),
  )
  print("paired", n, effort_error)


if __name__ == "__main__":
  main()
