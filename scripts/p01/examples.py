"""Forensic checks independent of average tracking error. Internal solver rejection details may be absent."""

from collections import Counter

import mujoco as mj
import numpy as np
import yaml
from benchmark_v1.behavior import diff, spans
from benchmark_v1.common import checked, load, norm, save, table
from benchmark_v1.generate import Geometry
from pilot06.base import ROOT
from pilot06.signals import data

from mjlab.tasks.mz2603_teleop.posture import arm_angles, wrist_centers

from .base import AX, DT, HI, JOINTS, LO, OUT, REVIEW, N, manifest, roster


def zero_case(g, c, p, w, low, high):
  uid = c["id"]
  proof = c["proof"]
  witness = load(checked(ROOT / c["witness"], c["witness_sha256"]))
  assert proof["timed_witness"]
  s = w["body_state"][0]
  q = s[AX]
  fk = g.fk(s[:19])[:2]
  a, b = diff(fk, p[0])
  q0 = np.asarray(c["q0"])
  h = norm(w["body_state"][:N, 38:41] - p[:, 0, :3]) * 1000
  wrist = wrist_centers(fk)
  swivel, conf = arm_angles(q)
  mj.mj_forward(g.model, g.data)
  out = []
  for side, sign in enumerate([1.0, -1.0]):
    # Joint axes in the P2 initial pose. This is a geometric screen, not an IK failure code.
    def point(i, side=side):
      joint = g.model.joint(JOINTS[1 + side * 7 + i])
      return g.data.xanchor[joint.id].copy()

    shoulder = point(2)
    elbow = point(4) - shoulder
    line = wrist[side] - shoulder
    heading = sign * np.array([-np.sin(q[0]), np.cos(q[0])])
    width = heading @ elbow[:2]
    outward = (
      sign
      * np.array([-line[1], line[0]])
      @ elbow[:2]
      / max(np.linalg.norm(line[:2]), 1e-12)
    )
    out.append(
      dict(
        side=side,
        shoulder=shoulder.tolist(),
        reach=norm(line),
        swivel=swivel[side],
        confidence=conf[side],
        heading_m=width,
        sw_line_m=outward,
        inside_union=max(width, outward) >= -1e-6,
      )
    )
  ikmargin = np.minimum(high - q, q - low)
  assert not w["valid"][:N].any()
  status = w["status"][:N]
  row = dict(
    id=uid,
    timed_witness=True,
    witness_rows=len(witness["q"]),
    witness_start_max=abs(witness["q"][0] - q0).max(),
    input_vs_state=abs(q0 - s[:19]).max(),
    q_initial=q.tolist(),
    sim_margin=np.minimum(HI - q, q - LO).min(),
    ik_margin=ikmargin.min(),
    out_of_ik_bounds=" ".join(
      n for n, r in zip(JOINTS, ikmargin, strict=True) if r < 0
    ),
    initial_mm=norm(a).tolist(),
    initial_deg=norm(b).tolist(),
    contacts0=g.data.ncon,
    max_contact_mm=w["contact_mm"][:N].max(),
    left_sync_mean_mm=h.mean(),
    left_sync_rms_mm=np.sqrt((h**2).mean()),
    ik_start=int(w["ik_result"][0]),
    returned_finite_ik=np.isfinite(w["ik_q"][:N]).all(1).sum(),
    ik3=(w["ik_result"][:N] == 3).sum(),
    ik_admitted=w["ik_admitted"][:N].sum(),
    reason_counts=str(Counter(w["ik_reason"][:N].astype(str))),
    hold=(status == 2).all(1).sum(),
    raw_peak=abs(w["raw"][:N]).max(),
    app_peak=abs(w["receipt"][:N, 3]).max(),
    q_drift=abs(w["receipt"][:N, 0] - q).max(),
    reason3=(w["reason"][:N] == 3).all(1).sum(),
  )
  return row, [dict(id=uid, **r) for r in out]


def independent(w):
  # Scalar decision and per-axis stamp join. No pilot06 reason calculation here.
  events = {int(w["ik_stamp"][k]): k for k in range(N) if w["ik_admitted"][k]}
  n = 0
  for k in range(N):
    if w["bypass"][k] or not w["command_valid"][k]:
      continue
    if not (w["status"][k] == 1).any():
      assert not w["valid"][k].any()
      continue
    for j in range(16):
      count = w["reference_count"][k, j]
      refs = w["reference_stamp_ns"][k, j, :count]
      ids = [events.get(int(s), -1) for s in refs]
      ok = (
        w["status"][k, j] == 1
        and w["period_ns"][k, j] == DT
        and count >= 2
        and np.isfinite(w["raw"][k, j])
        and all(
          0 <= i <= k
          and w["ik_result"][i] in (1, 2)
          and np.isfinite(w["ik_q"][i]).all()
          for i in ids
        )
        and np.isfinite(w["reference_position"][k, j, :count]).all()
        and np.isfinite(w["reference_velocity"][k, j, :count]).all()
      )
      assert bool(ok) == w["valid"][k, j], (k, j)
      if ok:
        assert bool(all(w["ik_result"][i] == 1 for i in ids)) == w["exact"][k, j]
        n += 1
  return n


def main():
  g = Geometry()
  cfg = yaml.safe_load(
    (OUT.parent / "assets/P2/analytic_ik_service_node.yaml").read_text()
  )
  lo, hi = [
    np.r_[
      waist,
      *[
        np.deg2rad(cfg[h + "_arm"]["joint_" + key + "_bound"])
        for h in ("left", "right")
      ],
    ]
    for key, waist in [("lower", LO[:2]), ("upper", HI[:2])]
  ]
  rows = []
  arms = []
  joins = []
  holes = []
  samples = []
  for c, s in zip(manifest(), roster(), strict=True):
    uid = c["id"]
    if (
      s["zero"] != "1"
      and uid not in ("D2_055", "D2_073", "D3_047", "D4_036")
      and s["old_valid"] == "0"
      and not uid.startswith("C6_")
    ):
      continue
    p, w, _ = data(c)
    if s["zero"] == "1":
      row, parts = zero_case(g, c, p, w, lo, hi)
      rows.append(row)
      arms.extend(parts)
    if (
      uid in ("D2_055", "D2_073", "D3_047", "D4_036", "D3_010", "C6_01_A", "C6_01_B")
      or s["zero"] == "1"
    ):
      n = independent(w)
      assert n == int(s["a2_track_valid"]) * 16
      joins.append(dict(id=uid, matched=n, total=N * 16))
    good = w["valid"][:N].all(1)
    old = (w["ik_result"][:N] == 3) & good
    if uid in ("D3_047", "D4_036"):
      fk = w["body_state"][0, 38:52].reshape(2, 7)
      for kind, z in [
        ("valid", good),
        ("no_solution", w["ik_result"][:N] == 3),
        ("bypass", w["bypass"][:N]),
        ("missing", ~good),
      ]:
        for a, b in spans(z):
          holes.append(
            dict(
              id=uid,
              kind=kind,
              left=a,
              right=b,
              count=b - a,
              start_mm=norm(p[0, :, :3] - fk[:, :3]) * 1000,
              max_jump_mm=norm(np.diff(p[:, :, :3], axis=0)).max() * 1000,
            )
          )
    focus = {"D3_047": range(222, 244), "D4_036": range(1884, 1901)}
    for k in sorted(set(np.flatnonzero(old)) | set(focus.get(uid, []))):
      count = w["reference_count"][k, 0]
      knots = w["reference_stamp_ns"][k, 0, :count]
      if old[k]:
        assert (knots < k * DT).all() and all(
          w["ik_admitted"][t // DT] and w["ik_result"][t // DT] in (1, 2) for t in knots
        )
      samples.append(
        dict(
          id=uid,
          k=k,
          valid=good[k],
          exact=w["exact"][k].all(),
          ik=w["ik_result"][k],
          admitted=w["admitted"][k],
          ik_accepted=w["ik_admitted"][k],
          old=old[k],
          reason=w["reason"][k, 0],
          status=w["status"][k, 0],
          refs=(knots // DT).tolist(),
          preview=w["native_preview"][k],
          bypass=w["bypass"][k],
        )
      )
  assert sum(r["old"] for r in samples) == sum(int(x["old_valid"]) for x in roster())
  for name, z in [
    ("no_labels", rows),
    ("initial_geometry", arms),
    ("joins", joins),
    ("holes", holes),
    ("lineage", samples),
  ]:
    table(REVIEW / (name + ".csv"), z)
  save(
    REVIEW / "ik_domain.json",
    dict(
      lower=lo,
      upper=hi,
      unit="rad",
      order=JOINTS,
      solver=cfg["wbs_solver"]["solver_params"],
    ),
  )
  print(len(rows), len(joins), len(samples))


if __name__ == "__main__":
  main()
