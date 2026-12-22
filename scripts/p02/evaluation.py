"""A2-only V1.0.2 support, common calibration and diagnostics for each hand."""

from collections import Counter

import numpy as np
from benchmark_v1.behavior import diff, first, mean, rms, spans, vel
from benchmark_v1.common import norm
from benchmark_v1.delay import costs, fit, interp
from benchmark_v1.score import health, qmetrics
from p01.base import HI, JOINTS, LO, A, V
from pilot06.labels import REASONS
from pilot06.signals import freq

from .base import ANG, AX, HANDS, LIN, N, offset, rated, region, runs

LIMITS = dict(q_lower_rad=LO, q_upper_rad=HI, velocity_rad_s=V, acceleration_rad_s2=A)


def validity(w, section):
  z = w["axis"][section]
  y = w["hand"][section]
  usable = z.any(1)
  reason = w["reason"][section]
  n = len(z)
  out = dict(
    n=n,
    valid=usable.sum(),
    axes=z.sum(),
    hands=y.sum(),
    full=z.all(1).sum(),
    partial=(usable & ~z.all(1)).sum(),
    zero_label=not usable.any(),
    hole=offset(~usable),
    raw_zeros=((w["raw"][section] == 0) & z).sum(),
    approx=((reason == 12) & z).sum(),
    not_ready=(~w["ready"][section]).sum(),
    old_ref=((w["ik_result"][section] == 3) & usable).sum(),
  )
  out.update(
    {"axis_" + label: int((reason == i).sum()) for i, label in enumerate(REASONS)}
  )
  return out


def dynamics(p):
  vals = np.stack([np.stack([norm(u) for u in vel(p[:, h])], -1) for h in range(2)], 1)
  bins = np.stack([rated(vals[..., 0], LIN), rated(vals[..., 1], ANG)], -1)
  bins[~np.isfinite(vals)] = -1
  return vals, bins


def health_tables(c, w, tables, rule):
  n = min(N, len(w["receipt"]))
  key = dict(id=c["id"], suite=c["suite"])
  w.update(
    guard=(w["status"] == 3).any(1),
    request=w["raw"],
    flags=(abs(w["receipt"][:, 3] - w["raw"]) > 1.0e-5)
    & (w["status"] == 1)
    & ~w["bypass"][:, None],
    outer_reason=np.zeros(n, "u1"),
  )
  w["ik_reason"] = w["ik_reason"].astype("U160")
  own, joint = health(w, key, LIMITS, N, rule, tables)
  for typ, q in [
    ("command", w["receipt"][:n, 0]),
    ("state", w["body_state"][1 : n + 1, AX]),
  ]:
    bad = np.maximum(LO - q, q - HI)
    for j in np.flatnonzero((bad > 1e-6).any(0)):
      for left, r in runs(bad[:, j] > 1e-6):
        tables["limits"].append(
          dict(
            id=c["id"],
            kind=typ,
            axis=JOINTS[j],
            start=left,
            end=r,
            ms=(r - left) * 5,
            worst_rad=bad[left:r, j].max(),
            face="low" if q[left, j] < LO[j] else "high",
          )
        )
  admitted = w["admitted"][:n]
  refused = ~admitted
  reentry = np.flatnonzero(admitted[1:] & refused[:-1]) + 1
  ik = w["ik_admitted"][:n]
  pitch = region(w["body_state"][1 : n + 1, 1])
  row = tables["P0_P1"][-1]
  row.update(
    planned=N,
    own=own.sum(),
    observed=len(own),
    missing=N - n,
    initial_reject=bool(refused[0]),
    longest_rejection=offset(refused),
    first_admitted=first(admitted),
    first_ik=first(ik),
    first_ready=first(w["ready"][:n]),
    reconnections=len(reentry),
    first_reconnect=int(reentry[0]) if len(reentry) else None,
    accepted=admitted.sum(),
    reference=(w["reference_count"][:n].max(1) > 0).sum(),
    entry=w["entry"][:n].sum(),
    action_valid=w["valid"][:n].any(1).sum(),
    ik_accepted=ik.sum(),
    braking=(w["status"][:n] == 3).any(1).sum(),
    pitch_regular=(pitch == 2).sum(),
    first_eligible=first(own),
    max_hole=offset(~own),
  )
  return own, joint


def local_delay(y, p, valid, periodic, lock):
  out = {}
  if not len(valid):
    return out
  loss = costs(p, y)
  for j, ch in enumerate("pr"):
    result, _ = fit(loss, p, valid, j, periodic=periodic)
    reasons = Counter()
    modes = []
    for i in range(0, len(valid) - 159, 80):
      sel = slice(i, i + 160)
      if not valid[sel].all():
        reasons["gap"] += 1
        continue
      partial, _ = fit(
        loss[sel], p[sel], np.arange(160) % 4 == 0, j, periodic=periodic, local=True
      )
      reasons[partial["status"]] += 1
      if partial["ms"] is not None:
        modes.append(partial["ms"] - lock)
    out.update(
      {
        ch + "_ms": result["ms"],
        ch + "_id": result["status"],
        ch + "_excitation": result["excursion"],
        ch + "_M4": rms(np.array(modes)),
        ch + "_M4_n": len(modes),
        ch + "_M4_status": dict(reasons),
      }
    )
  return out


def adapt(c, h):
  k = c["kind"]
  params = dict(c["parameters"])
  scenario = "S07"
  windows = dict(c["windows"])
  if k == "sine" and not params.get("sweep") and h in c["moving"]:
    scenario = "S03"
    params.update(hz=freq(c, h))
  elif k in ("stop", "linear"):
    scenario = "S04"
  elif k == "turn" and h in c["moving"]:
    scenario = "S05"
    params.update(channel="p", reversals=c["reversals"])
  elif c["suite"] == "D4":
    scenario = "S08"
    windows.update(recovery=[3400, N])
  return dict(
    c,
    parameters=params,
    scenario=scenario,
    windows=windows,
    feasibility={"return_tick": 2600},
  )


def score(c, p, w, tables, rule, lock):
  own, joint = health_tables(c, w, tables, rule)
  y = w["body_state"][:, 38:52].reshape(-1, 2, 7).astype("f8")
  finite = np.isfinite(y).all((1, 2)) & (norm(y[:, :, 3:]) > 1e-8).all(1)
  end = first(~finite)
  if end is not None:
    y = y[:end]
  n = min(len(own), max(len(y) - 30, 0))
  own = own[:n]
  aligned = interp(y, n, lock)
  observed = np.ones(n, bool)
  actions = w["axis"][:N]
  tables["validity"].append(dict(id=c["id"], **validity(w, slice(0, N))))
  speed, bins = dynamics(p)
  measured, actual_bins = dynamics(y[: min(N, len(y))])
  errors = np.full((N, 2, 2), np.nan)
  sync = np.full_like(errors, np.nan)
  config = region(w["body_state"][:n, 1])
  for h, side in enumerate(HANDS):
    key = dict(id=c["id"], hand=side, role="moving" if h in c["moving"] else "hold")
    for stage, values, classes in [
      ("target", speed, bins),
      ("actual", measured, actual_bins),
    ]:
      for j, name in enumerate(["mm_s", "deg_s"]):
        layer = classes[:, h, j]
        for group in np.unique(layer):
          if group < 0:
            continue
          mask = layer == group
          z = values[mask, h, j]
          tables["dynamics"].append(
            dict(
              key,
              source=stage,
              channel=name,
              bin=group,
              ticks=len(z),
              longest=offset(mask),
              mean=z.mean(),
              peak=z.max(),
            )
          )
    if not n:
      continue
    ref = p[:n, h]
    for a, output in [(aligned[:, h], errors), (y[:n, h], sync)]:
      output[:n, h] = np.stack([norm(ch) for ch in diff(a, ref)], -1)
    move = (bins[:n, h] > 0).any(1)
    side_bins = bins[:n, h]
    active = w["hand"][:n, h]
    regions = {
      "observed": observed,
      "own": own,
      "own_motion": own & move,
      "own_still": own & ~move,
      "supervised": active,
      "translate_fixed_rotation": own & (side_bins[:, 0] > 0) & (side_bins[:, 1] == 0),
      "rotate_fixed_position": own & (side_bins[:, 1] > 0) & (side_bins[:, 0] == 0),
    }
    for code in range(3):
      regions["pitch" + str(code)] = own & (config == code)
    for j, name in enumerate(["speed", "spin"]):
      for s in np.unique(side_bins[:, j]):
        if s >= 0:
          regions[name + str(s)] = own & (side_bins[:, j] == s)
    for domain, ok in regions.items():
      layer = dict(key, domain=domain, ticks=ok.sum(), total=N, tau=lock)
      if domain == "own":
        layer.update(local_delay(y[:, h], ref, ok, c["kind"] == "sine", lock))
      for j, ch in enumerate("pr"):
        err = errors[:n, h, j][ok]
        layer.update(
          {
            ch + "_sync": mean(sync[:n, h, j][ok]),
            "M" + str(j + 2): mean(err),
            ch + "_p95": np.percentile(err, 95) if len(err) else None,
          }
        )
      tables["hands"].append(layer)
    z = adapt(c, h)
    if z["scenario"] == "S05":
      z["parameters"]["reversals"] = [i for i in c["reversals"] if i < n - 1]
    qmetrics(z, ref, y[:n, h], aligned[:, h], own, key, h, lock, joint, tables)
    if z["scenario"] != "S07" and h not in c["moving"]:
      from benchmark_v1.behavior import hold

      tables["Q7"].append(dict(key, start=0, end=n, **hold(ref, aligned[:, h], own)))
    phase = (bins[:, h, 0] > 0) | (bins[:, h, 1] > 0)
    m = norm(np.diff(p[:, h, :3], axis=0))
    for left, r in spans(phase):
      tables["motion_events"].append(
        dict(
          key,
          start=left,
          end=r,
          onset=left,
          brake=r - 1,
          slow=bool((speed[left:r, h, 0] < 20).all()),
          distance_mm=m[max(0, left - 1) : r - 1].sum() * 1000,
          refine=(r - left <= 100),
          cross=bool((p[left:r, h, 1] * (1 - 2 * h) < 0).any()),
        )
      )
    for i in c["reversals"]:
      tables["reversals"].append(dict(key, tick=i))
  legal = np.zeros(N, bool)
  legal[:n] = own
  return dict(
    own=legal,
    errors=errors,
    sync=sync,
    bins=bins,
    measured=actual_bins,
    actual=y[: min(N, len(actions), len(y))],
  )
