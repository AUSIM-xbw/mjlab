"""Per-source scoring from new waves. All comparisons are paired before reduction."""

from collections import defaultdict

import numpy as np
from review68.targets import target_hand
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_teleop.posture import (
  arm_angles,
  wrist_centers,
)

from .behavior import (
  diff,
  first,
  frequency,
  hold,
  joint_diffs,
  mean,
  pairs,
  path,
  recover,
  rms,
  spans,
  turn,
  vel,
)
from .common import (
  HANDS,
  HERE,
  episode,
  load,
  norm,
  read,
  save,
  table,
  wavepath,
)
from .delay import costs, fit, interp, support
from .run import manifest, result_dir, signature, validate

HIST = read(HERE.parent / "review68/thresholds.json")
SIDES = {
  "all": slice(0, 16),
  "waist": slice(0, 2),
  "left": slice(2, 9),
  "right": slice(9, 16),
}


def avg(xs):
  return mean([v for v in xs if v is not None])


def group(items, *keys):
  g = defaultdict(list)
  for x in items:
    g[tuple(x[k] for k in keys)].append(x)
  return g


def common_mask(masks):
  n = min(map(len, masks))
  return np.all(np.stack([x[:n] for x in masks]), axis=0)


def cleanfloat(x):
  return float(x) if np.isfinite(x) else None


def reference_ratio(a, h, eps):
  if a is None or h is None:
    return dict(reason="incomplete")
  if a <= eps:
    return dict(reason="near_zero", delta=h - a)
  return dict(reason="defined", delta=h - a, ratio=h / a, within=h <= 1.25 * a)


def health(w, key, limits, samples, rule, tables):
  m = len(w["receipt"])
  i = slice(0, min(samples, m))
  f = w["body_state"]
  q = f[1:, AXES]
  v = f[1:, 19 + AXES]
  x, y, _, a = w["receipt"].transpose(1, 0, 2)
  lo, hi, vlim, alim = [
    np.array(limits[k])
    for k in ("q_lower_rad", "q_upper_rad", "velocity_rad_s", "acceleration_rad_s2")
  ]
  distance = np.minimum(q - lo, hi - q)
  bad = distance < -1.0e-6
  detach = rule.axis_mask(x, y, q)
  flags = dict(
    state_limit=bad.any(1),
    command_limit=(np.minimum(x - lo, hi - x) < -1.0e-6).any(1),
    overspeed=(abs(y) > vlim + 1.0e-7).any(1),
    overacceleration=(abs(a) > alim + 1.0e-7).any(1),
    detached=detach.any(1),
    sustained=rule.sustained(detach).any(1),
    failure=w["failed"],
    nonfinite=~np.isfinite(f[1:]).all(1),
  )
  invalid = np.any(np.stack([v for k, v in flags.items() if k != "detached"]), axis=0)
  delta = a - w["request"]
  ordinary = ~(w["guard"] | w["bypass"])[:, None] & (abs(delta) > 1.0e-5)
  pitch = q[:, 1]
  ik = w.get("ik_result", np.zeros(m))
  flags.update(
    guard=w["guard"],
    bypass=w["bypass"],
    not_received=~w["admitted"],
    contact=w["contact_mm"] > 0,
    low_pitch=(pitch >= 0) & (pitch < 0.025),
    negative_pitch=pitch < 0,
    ik_failed=ik == 3,
    corrected=ordinary.any(1),
    near_limit=(distance < 0.01).any(1),
    actual_fast=(abs(v) > vlim).any(1),
  )
  for k, flag in flags.items():
    for start, end in spans(flag[i]):
      tables["events"].append(
        dict(key, event=k, start=start, end=end, ms=(end - start) * 5)
      )
  counts = {k: int(x[i].sum()) for k, x in flags.items()}
  healthrow = dict(
    key,
    **counts,
    outer_jump=int((w["outer_reason"][i] == 2).sum()),
    malformed=int((w["outer_reason"][i] == 1).sum()),
    peak_contact_mm=w["contact_mm"].max(),
    ticks=min(samples, m),
    full_ticks=m,
    tail_hold=int(w["bypass"][samples:].sum()),
    all_guard=int(w["guard"].sum()),
    all_bypass=int(w["bypass"].sum()),
    actual_request_rms=rms(delta[i]),
    corrected_axis_ticks=int(ordinary[i].sum()),
    ordinary_rms=rms(delta[i][ordinary[i]]),
    multi_axis=int((ordinary[i].sum(1) > 1).sum()),
    low_pitch_fraction=flags["low_pitch"][i].mean(),
    violation_ticks=int(invalid[i].sum()),
  )
  tables["P0_P1"].append(healthrow)
  swivel, confidence = arm_angles(q[i])
  reach = norm(wrist_centers(f[1:, 38:52].reshape(-1, 2, 7)[i]) - w["shoulders"][i])
  record = dict(
    key,
    min_margin_rad=distance[i].min(),
    yaw_span_rad=np.ptp(q[i, 0]),
    pitch_span_rad=np.ptp(q[i, 1]),
    yaw_start=q[0, 0],
    pitch_start=q[0, 1],
  )
  record["waist_excited"] = (
    max(record["yaw_span_rad"], record["pitch_span_rad"]) >= 0.05
  )
  for j, name in enumerate(["yaw", "pitch", "roll", "motorL", "motorR"]):
    z = w["waist_nm"][i, j]
    record[name + "_rms_nm"] = rms(z)
    record[name + "_peak_nm"] = abs(z).max()
  for j, h in enumerate(HANDS):
    ok = confidence[:, j] > 0.1
    record[h + "_swivel0_rad"] = swivel[0, j] if ok[0] else None
    record[h + "_swivel_span_rad"] = (
      np.ptp(np.unwrap(swivel[ok, j])) if ok.any() else None
    )
    record[h + "_swivel_coverage"] = ok.mean()
    record[h + "_max_reach_mm"] = reach[:, j].max() * 1000
    record[h + "_elbow_min_rad"] = abs(q[i, 5 + 7 * j]).min()
  tables["P4"].append(record)
  if key["suite"] == "B4":
    for lo_tick, hi_tick in spans(flags["near_limit"][i]):
      tables["boundary_limits"].append(
        dict(
          key,
          start=lo_tick,
          end=hi_tick,
          residence_ms=(hi_tick - lo_tick) * 5,
          axis=JOINT_NAMES[int(distance[lo_tick:hi_tick].min(0).argmin())],
        )
      )
  for kind in ("corrected", "guard", "contact", "near_limit"):
    spans_ = spans(flags[kind][i])
    healthrow[kind + "_longest_ms"] = 5 * max((b - a for a, b in spans_), default=0)
  healthrow["ik_approx"] = int((ik[i] == 2).sum())
  healthrow["ik_not_admitted"] = (
    int((~w["ik_admitted"][i]).sum()) if "ik_admitted" in w else None
  )
  healthrow["hold_ticks"] = (
    int((w["status"][i] == 2).any(1).sum()) if "status" in w else None
  )
  healthrow["peripheral"] = int((w["outer_reason"][i] != 0).sum())
  if "host" in w:
    healthrow["native_jump"] = int((w["host"][i, 1] == 4).sum())
  for identity, a0 in (
    ("outer", w["outer_reason"][i]),
    ("native", w["host"][i, 1] if "host" in w else w["ik_reason"][i]),
  ):
    for label in np.unique(a0):
      tables["admission"].append(
        dict(key, stage=identity, label=label, ticks=int((a0 == label).sum()))
      )
  for j, name in enumerate(JOINT_NAMES):
    tables["axes"].append(
      dict(
        key,
        axis=name,
        min_margin=distance[i, j].min(),
        inside_10mrad=int((distance[i, j] < 0.01).sum()),
        actual_v_peak=abs(v[i, j]).max(),
        requested_rms=rms(w["request"][i, j]),
        applied_rms=rms(a[i, j]),
        delta_rms=rms(delta[i, j]),
        modified=int(ordinary[i, j].sum()),
        native_flagged=int((w["flags"][i, j] != 0).sum()),
      )
    )
  # Motion quality is defined on measured state, before endpoint cropping.
  ok = np.isfinite(v).all(1) & ~w["failed"]
  for kind, vals in zip(("J5", "B30"), joint_diffs(v[i], ok[i]), strict=True):
    good = np.isfinite(vals).all(1)
    for zone, sl in SIDES.items():
      z = vals[:, sl]
      e = z[good]
      if len(e):
        peak_axis = np.sqrt((e**2).mean(0)).argmax()
        bounds = (
          np.lib.stride_tricks.sliding_window_view(z, 20, axis=0)
          if len(z) >= 20
          else None
        )
        win = np.sqrt((bounds**2).mean((1, 2))) if bounds is not None else np.array([])
        worst = int(np.nanargmax(win)) if np.isfinite(win).any() else None
        tables["Q9"].append(
          dict(
            key,
            kind=kind,
            group=zone,
            ticks=len(e),
            rms=rms(e),
            worst_axis=JOINT_NAMES[sl][peak_axis],
            worst_rms=rms(e[:, peak_axis]),
            worst100_start=worst + 1 if worst is not None else None,
            worst100_rms=win[worst] if worst is not None else None,
          )
        )
  legal = support(w, samples)
  legal &= ~invalid[: len(legal)]
  return legal, record


def qmetrics(c, ref, fk, out, ok, key, h, tau, joint, tables):
  n = len(ok)
  s = c["scenario"]
  params = c["parameters"]
  windows = c["windows"]
  if n < 2:
    return
  move = s in ("S06", "S07")
  masks = {"whole": [0, n], **windows}
  vel_ref = vel(ref)
  vel_out = vel(out)
  err = diff(out, ref)
  for win, (a, b) in masks.items():
    b = min(n, b)
    mask = ok.copy()
    mask[:a] = False
    mask[b:] = False
    row = dict(key, window=win, start=a, end=b, ticks=int(mask.sum()))
    tables["windows"].append(
      dict(
        row,
        M2=mean(norm(err[0][mask])),
        M3=mean(norm(err[1][mask])),
        speed_rms=rms(norm(vel_out[0][pairs(mask)])),
        spin_rms=rms(norm(vel_out[1][pairs(mask)])),
      )
    )
    if (
      win in ("hold", "dwell")
      or (move and h not in c["moving"] and win in ("whole", "active"))
      or (c["id"] == "S01_control" and win == "whole")
    ):
      row1 = dict(row, **hold(ref, out, mask))
      tables["Q1"].append(row1)
    if win == "whole" or win.startswith("cruise"):
      for channel, name in enumerate(("p", "r")):
        vt = vel_ref[channel]
        speed = norm(vt)
        mag = np.nan_to_num(speed)
        unit = np.nan_to_num(vt / np.maximum(speed, 1.0e-8)[:, None])
        steady = (minimum_filter1d(mag, 11) > 0.98 * maximum_filter1d(mag, 11)) & (
          norm(uniform_filter1d(unit, 11, axis=0)) > 0.995
        )
        steady &= mag >= (1.0 if channel else 5.0)
        r, events = path(
          err[channel], vt, vel_out[channel], pairs(mask), steady, channel
        )
        if r:
          tables["Q2_Q3"].append(dict(row, channel=name, **r))
          for ev in events:
            tables["stalls"].append(dict(key, window=win, channel=name, **ev))
    if s == "S03" and win == "cycles":
      for channel, name in enumerate(("p", "r")):
        res = frequency(ref, fk, mask, channel, params["hz"])
        if res:
          tables["Q4"].append(
            dict(key, axis=params.get("axis", "X"), channel=name, **res)
          )
  if move or c["id"] == "S01_control":
    a, b = c["windows"].get("active", [200, 760])
    mask = ok.copy()
    mask[:a] = False
    mask[b:] = False
    row = dict(
      key,
      start=a,
      end=b,
      control=params.get("control"),
      yaw_span=joint["yaw_span_rad"],
      pitch_span=joint["pitch_span_rad"],
      excited=joint["waist_excited"],
      position=mean(norm(err[0][mask])),
      orientation=mean(norm(err[1][mask])),
    )
    if h not in c["moving"]:
      row.update(hold(ref, out, mask))
    tables["Q7"].append(row)
  if s == "S04":
    a, b = windows["hold"]
    tables["Q5"].append(dict(key, start=a, end=b, **recover(ref, fk, ok, a, min(b, n))))
  if s == "S05":
    ch = int(params.get("channel") == "r")
    for k in params["reversals"]:
      axis = vel_ref[ch][k - 10 : k].mean(0)
      axis = axis / norm(axis)
      tables["Q6"].append(
        dict(
          key, channel="pr"[ch], k=k, axis=axis, **turn(ref, fk, ok, k, axis, ch, tau)
        )
      )
  if c["suite"] == "B1":
    z = target_hand(ref, HIST)
    for a, b, _ in z["stops"]:
      tables["Q5"].append(dict(key, start=a, end=b, **recover(ref, fk, ok, a, b)))
    turns = z["turns"]
    for j, (k, _, _, axis) in enumerate(turns):
      lft = (k + turns[j - 1][0]) // 2 if j else 0
      rgt = (k + turns[j + 1][0]) // 2 if j + 1 < len(turns) else n
      tables["Q6"].append(
        dict(
          key,
          channel="p",
          k=k,
          axis=axis,
          **turn(ref, fk, ok, k, axis, 0, tau, lft, rgt),
        )
      )
  if s == "S08" or c["suite"] == "B4":
    a, b = windows["recovery"]
    b = min(n, b)
    j = c.get("feasibility", {}).get("return_tick", a)
    for start, moving in [(j, True), (a, False)] if j != a else [(a, False)]:
      data = recover(
        ref, out if moving else fk, ok, start, b, moving, tau if moving else 0
      )
      if start < n:
        data.update(
          exposure_mm=norm((fk[start, :3] - ref[start, :3]) * 1000),
          exposure_deg=norm(diff(fk[start : start + 1], ref[start : start + 1])[1][0]),
        )
      tables["Q8"].append(
        dict(
          key,
          start=start,
          end=b,
          reference="moving_return" if moving else "planned_static",
          **data,
        )
      )
    if c["suite"] == "B4":
      for name, (a, b) in windows.items():
        stop = min(n, b)
        for channel, k in enumerate(("mm", "deg")):
          z = norm(err[channel][a:stop])
          mask = ok[a:stop]
          t = vel_out[channel][a:stop]
          speed = norm(t)
          axis = t.T[np.argmax(np.nan_to_num(np.std(t, axis=0)))]
          flips = (
            (abs(axis[1:]) > 1)
            & (abs(axis[:-1]) > 1)
            & (axis[1:] * axis[:-1] < 0)
            & pairs(mask)[1:]
          )
          tables["boundary"].append(
            dict(
              key,
              window=name,
              channel=k,
              mean=mean(z[mask]),
              peak=max(z[mask], default=None),
              oscillations=int(flips.sum()),
              velocity_rms=rms(speed[pairs(mask)]),
              ticks=int(mask.sum()),
            )
          )


def one_case(c, folder, dest, models, tau, tables, limits, rule):
  ep = episode(folder, c)
  waves = {}
  valid = {}
  p4 = {}
  suite = c["suite"]
  n = c["samples"]
  name = c["id"]
  hist = suite == "B1"
  key = dict(
    suite=suite,
    id=name,
    scenario=c["scenario"],
    status_group=c["status"],
    pair=c["pair"],
  )
  for model in models:
    f = wavepath(dest, model, c)
    z = read(f.with_suffix(".json"))
    w = waves[model] = load(f)
    fields = dict(key, controller=model)
    valid[model], p4[model] = health(
      w, fields, limits.get(model, limits), n, rule, tables
    )
    healthrow = tables["P0_P1"][-1]
    status = z["reason"] or (
      "not_received"
      if not w["admitted"].any()
      else "partial_admission"
      if healthrow["not_received"]
      else "complete"
    )
    tables["matrix"].append(
      dict(
        fields,
        execution=status,
        expected=c["ticks"],
        ticks=z["ticks"],
        complete=z["complete"],
        eligible=int(valid[model].sum()),
        source_ticks=n,
        admitted=int(w["admitted"][:n].sum()),
        controller_exposed=int((~(w["guard"] | w["bypass"]))[:n].sum()),
        reason=z["reason"],
        last_t_ms=z["ticks"] * 5,
        fk_mm=z["fk_mm"],
        fk_deg=z["fk_deg"],
        teacher_calls=z["teacher_calls"],
        input_sha256=z["input_sha256"],
        wave=f,
        sha256=z["sha256"],
        signature=z["signature"],
      )
    )
  common = common_mask(valid.values())
  trust = common.copy()
  for model, w in waves.items():
    phase = np.arange(len(common)) + tau[model] / 5
    x = w["body_state"][:, 1]
    pitch = np.interp(phase, np.arange(len(x)), x)
    trust &= pitch >= 0.025
  for h, hand in enumerate(HANDS):
    k0 = dict(key, hand=hand, role=c["hand_roles"][h])
    for model in models:
      w = waves[model]
      s = len(valid[model])
      shared_len = len(common)
      r = ep.poses[:s, h]
      y = w["body_state"][:, 38:52].reshape(-1, 2, 7)[:, h]
      k1 = dict(k0, controller=model, tau=tau[model])
      own = valid[model]
      if s == 0:
        tables["short"].append(dict(k1, reason="no complete delay support"))
        continue
      if not np.isfinite(y).all():
        y = y[: first(~np.isfinite(y).all(1))]
      s = min(s, len(y) - 30)
      if s <= 0:
        continue
      r = r[:s]
      own = own[:s]
      aligned = interp(y, s, tau[model])
      e = diff(aligned, r)
      d = diff(y[:s], r)
      loss = costs(r, y)
      shared = np.zeros(s, bool)
      shared[: min(s, shared_len)] = common[:s]
      high = np.zeros(s, bool)
      high[: min(s, shared_len)] = trust[:s]
      for label, ok in [
        ("common", shared),
        ("own", own),
        ("pitch_ge_025", high),
        ("observed", np.ones(s, bool)),
      ]:
        for period in [4, 1] if hist else [1]:
          mask = ok & (np.arange(s) % period == 0)
          card = dict(
            k1,
            domain=label,
            hz=200 // period,
            primary=period == (4 if hist else 1),
            ticks=int(mask.sum()),
            total=len(range(0, n, period)),
          )
          for ch, u in enumerate(("p", "r")):
            err = norm(e[ch][mask])
            card.update(
              {
                f"M{2 + ch}": mean(err),
                u + "_sync": mean(norm(d[ch][mask])),
                u + "_p95": np.percentile(err, 95) if len(err) else None,
              }
            )
            if label in ("common", "own"):
              a, curve = fit(loss, r, mask, ch, periodic=c["scenario"] == "S03")
              card.update(
                {
                  u + "_ms": a["ms"],
                  u + "_id": a["status"],
                  u + "_best": a["loss"] if a["ms"] is not None else None,
                  u + "_excitation": a["excursion"],
                }
              )
              if curve is not None:
                tables["lag_curves"].append(
                  dict(
                    k1,
                    domain=label,
                    hz=200 // period,
                    channel=u,
                    n=a["n"],
                    status=a["status"],
                    **{f"ms{j}": v for j, v in enumerate(curve)},
                  )
                )
          card["p_minus_r_ms"] = (
            float(card["p_ms"]) - float(card["r_ms"])
            if card.get("p_ms") is not None and card.get("r_ms") is not None
            else None
          )
          tables["hands"].append(card)
      for ch, channel in enumerate("pr"):
        for a in range(0, n - 159, 80):
          b = a + 160
          if b > s:
            u = v = dict(status="short", ms=None, n=0)
          else:
            args = (loss[a:b], r[a:b])
            opts = dict(mode=ch, periodic=c["scenario"] == "S03", local=True)
            sample = np.arange(160) % 4 == 0
            u, _ = fit(*args, own[a:b] & sample, **opts)
            v, _ = fit(*args, shared[a:b] & sample, **opts)
            if not shared[a:b].all():
              v = dict(v, status="gap", ms=None)
            if not own[a:b].all():
              u = dict(u, status="gap", ms=None)
          tables["local"].append(
            dict(
              k1,
              channel=channel,
              start=a,
              end=b,
              own_ms=u["ms"],
              own_status=u["status"],
              common_ms=v["ms"],
              common_status=v["status"],
              samples=v["n"],
            )
          )
      if shared_len >= 2:
        qmetrics(
          c,
          r[:shared_len],
          y[:shared_len],
          aligned[:shared_len],
          common[:s],
          k1,
          h,
          tau[model],
          p4[model],
          tables,
        )
      # Individual exposure and common recovery are both retained.
      if c["scenario"] == "S08" or suite == "B4":
        a, b = c["windows"]["recovery"]
        tables["recovery_own"].append(
          dict(k1, start=a, end=b, **recover(r, y[:s], own, a, min(s, b)))
        )
      if s >= 2:
        vx, omega = vel(r)
        meas_v, meas_w = vel(aligned)
        pitch = np.interp(
          np.arange(s) + tau[model] / 5, np.arange(len(y)), w["body_state"][:, 1]
        )
        bins = dict(
          x=np.floor(r[:, 0] * 5).astype(int),
          y=np.floor(r[:, 1] * 5).astype(int),
          z=np.floor(r[:, 2] * 5).astype(int),
          speed=np.digitize(norm(vx), [5, 25, 50, 100, 200, 400, 800]),
          spin=np.digitize(norm(omega), [1, 5, 15, 30, 60, 120, 240]),
          pitch=np.digitize(pitch, [0.025, 0.1, 0.25, 0.4, 0.6]),
        )
        rv = Rotation.from_quat(r[:, 3:]).as_rotvec()
        bins.update(
          {
            f"rot_{u}": np.floor(np.degrees(rv[:, j]) / 45).astype(int)
            for j, u in enumerate("xyz")
          }
        )
        eligible = pairs(shared)
        for facet, levels in bins.items():
          for val in np.unique(levels[eligible]):
            mask = (levels == val) & eligible
            tables["bins"].append(
              dict(
                k1,
                facet=facet,
                bin=val,
                n=int(mask.sum()),
                M2=mean(norm(e[0][mask])),
                M3=mean(norm(e[1][mask])),
                linear=rms(norm(meas_v[mask])),
                angular=rms(norm(meas_w[mask])),
              )
            )
        cx, cy, cz = [bins[k] for k in "xyz"]
        for plane, x, y in [
          ("xy", cx, cy),
          ("xz", cx, cz),
          ("rx_ry", bins["rot_x"], bins["rot_y"]),
        ]:
          for i, j in np.unique(np.column_stack((x[shared], y[shared])), axis=0):
            mask = (x == i) & (y == j) & shared
            tables["workspace"].append(
              dict(
                k1,
                plane=plane,
                x=i,
                y=j,
                n=int(mask.sum()),
                M2=mean(norm(e[0][mask])),
                M3=mean(norm(e[1][mask])),
              )
            )


def reduce_local(tables, models):
  for items in group(tables["local"], "id", "hand", "channel", "start").values():
    ok = len(items) == len(models) and all(x["common_ms"] is not None for x in items)
    for x in items:
      x["paired"] = ok
  for keys, items in group(
    tables["local"], "suite", "status_group", "controller", "channel"
  ).items():
    sel = [i for i in items if i["paired"]]
    per = []
    within = []
    between = []
    hands = []
    for (case, h), sub in group(items, "id", "hand").items():
      y = [i["common_ms"] - i["tau"] for i in sub if i["paired"]]
      if y:
        within.extend(np.array(y) - np.mean(y))
        between.append(np.mean(y))
        per.append(rms(y))
      tables["local_cases"].append(
        dict(
          suite=keys[0],
          id=case,
          hand=h,
          controller=keys[2],
          channel=keys[3],
          windows=len(sub),
          own=sum(i["own_ms"] is not None for i in sub),
          paired=len(y),
          M4=rms(y),
          within=np.std(y) if y else None,
          offset=mean(y),
        )
      )
    for v in group(sel, "id", "start").values():
      if len(v) == 2:
        hands.append(v[0]["common_ms"] - v[1]["common_ms"])
    tables["M4"].append(
      dict(
        suite=keys[0],
        status_group=keys[1],
        controller=keys[2],
        channel=keys[3],
        windows=len(items),
        own=sum(i["own_ms"] is not None for i in items),
        shared_identified=sum(i["common_ms"] is not None for i in items),
        paired=len(sel),
        M4=rms([i["common_ms"] - i["tau"] for i in sel]),
        case_hand_mean=mean(per),
        within=rms(within),
        between=np.std(between) if between else None,
        two_hand_rms=rms(hands),
        two_hand_n=len(hands),
      )
    )


def reduce_scores(tables, models):
  reduce_local(tables, models)
  static = {
    (x["controller"], x["hand"]): x for x in tables["Q7"] if x["id"] == "S01_control"
  }
  for x in tables["Q7"]:
    control = static.get((x["controller"], x["hand"]))
    if x["control"] and x["role"] == "holding" and control:
      for key in [
        "bias_mm",
        "bias_deg",
        "vibration_mm",
        "vibration_deg",
        "linear_rms",
        "angular_rms",
      ]:
        if x.get(key) is not None and control.get(key) is not None:
          x["extra_" + key] = x[key] - control[key]
  fields = ["M2", "M3", "p_ms", "r_ms", "p_sync", "r_sync", "p_best", "r_best"]
  for _, sub in group(tables["hands"], "controller", "id", "hz", "domain").items():
    assert len(sub) == 2
    row = {
      k: sub[0][k]
      for k in (
        "controller",
        "id",
        "status_group",
        "scenario",
        "pair",
        "suite",
        "hz",
        "domain",
        "primary",
        "tau",
        "ticks",
        "total",
      )
    }
    row.update({k: avg(x.get(k) for x in sub) for k in fields})
    tables["cases"].append(row)
  for (suite, status, model, hz, domain), sub in group(
    tables["cases"], "suite", "status_group", "controller", "hz", "domain"
  ).items():
    a = [x for x in sub if x["M2"] is not None]
    hands = [
      x
      for x in tables["hands"]
      if (x["suite"], x["status_group"], x["controller"], x["hz"], x["domain"])
      == (suite, status, model, hz, domain)
    ]
    lags = {}
    for mode in ("p", "r"):
      vals = [
        [
          x[mode + "_ms"]
          for x in hands
          if x["hand"] == h and x.get(mode + "_ms") is not None
        ]
        for h in HANDS
      ]
      lags["M1_" + mode] = avg(map(mean, vals))
      lags[mode + "_left_n"] = len(vals[0])
      lags[mode + "_right_n"] = len(vals[1])
    tables["suite"].append(
      dict(
        suite=suite,
        stratum=status,
        controller=model,
        hz=hz,
        domain=domain,
        primary=sub[0]["primary"],
        tau_ms=sub[0]["tau"],
        cases=len(sub),
        eligible_cases=len(a),
        ticks=sum(x["ticks"] for x in sub),
        total=sum(x["total"] for x in sub),
        **lags,
        **{k: avg(x[k] for x in a) for k in fields},
        **{
          k + "_frame": np.average([x[k] for x in a], weights=[x["ticks"] for x in a])
          if a
          else None
          for k in ["M2", "M3"]
        },
      )
    )
    for by in ("hand", "role"):
      for (v,), items in group(hands, by).items():
        row = dict(
          suite=suite,
          stratum=status,
          controller=model,
          hz=hz,
          domain=domain,
          group=v,
          n=len(items),
        )
        for k in ("M2", "M3", "p_ms", "r_ms"):
          nums = [x[k] for x in items if x.get(k) is not None]
          row[k + "_n"] = len(nums)
          row[k] = mean(nums)
          for p in [10, 50, 90]:
            row[f"{k}_p{p}"] = np.percentile(nums, p) if nums else None
        tables["hand_role"].append(row)
  for tab, _metric in [("Q5", "settled"), ("Q8", "settled"), ("Q6", "confirmed")]:
    for keys, items in group(
      tables[tab], "suite", "status_group", "scenario", "controller", "role", "hand"
    ).items():
      values = [x for x in items if (tab != "Q8" or x["reference"] == "planned_static")]
      eligible = [x for x in values if x["status"] != "no_exposure"]
      successes = sum(
        x.get("settled", x["status"] == "confirmed") is True for x in eligible
      )
      tables["behavior_status"].append(
        dict(
          table=tab,
          suite=keys[0],
          stratum=keys[1],
          scenario=keys[2],
          controller=keys[3],
          role=keys[4],
          hand=keys[5],
          total=len(values),
          exposed=len(eligible),
          unexposed=len(values) - len(eligible),
          achieved=successes,
          failure_rate=1 - successes / len(eligible) if eligible else None,
        )
      )
  if len(models) != 2:
    return
  for (name, hz), items in group(
    [x for x in tables["hands"] if x["domain"] == "common"], "id", "hz"
  ).items():
    k = items[0]
    s = k["suite"]
    values = {(x["controller"], x["hand"]): x for x in items}
    for field in ["M2", "M3", "p_ms", "r_ms"]:
      ratios: list[dict] = []
      for h in HANDS:
        a, b = [values[m, h].get(field) for m in models]
        z = dict(
          suite=s,
          id=name,
          status_group=k["status_group"],
          hz=hz,
          primary=k["primary"],
          field=field,
          hand=h,
          role=values[models[0], h]["role"],
          **{models[0]: a, models[1]: b},
        )
        if field in ("M2", "M3") and s != "B4" and k["status_group"] != "pending":
          z.update(reference_ratio(a, b, 0.2 if field == "M2" else 0.1))
        elif a is not None and b is not None:
          z.update(reason="absolute_only", delta=b - a)
        ratios.append(z)
        tables["paired"].append(z)
      if field in ("M2", "M3") and s != "B4" and k["status_group"] != "pending":
        left, r = ratios
        both = all(v.get("within") is not None for v in ratios)
        interaction = both and left["within"] and r["within"]
        hidden = (
          both
          and not interaction
          and sum(v[models[1]] for v in ratios)
          <= 1.25 * sum(v[models[0]] for v in ratios)
        )
        tables["reference"].append(
          dict(
            id=name,
            hz=hz,
            suite=s,
            status_group=k["status_group"],
            field=field,
            left=left.get("within"),
            right=r.get("within"),
            both=interaction if both else None,
            masked_by_average=hidden if both else None,
          )
        )
  for keys, items in group(
    tables["reference"], "suite", "status_group", "hz", "field"
  ).items():
    counts = dict(
      suite=keys[0], stratum=keys[1], hz=keys[2], field=keys[3], total=len(items)
    )
    for kind in ("left", "right", "both", "masked_by_average"):
      values = [bool(x[kind]) for x in items if x[kind] is not None]
      counts.update(
        {
          kind + "_n": len(values),
          kind + "_count": sum(values),
          kind + "_fraction": mean(values),
        }
      )
    tables["reference_summary"].append(counts)
  for tab, keys in [
    ("Q1", ["window"]),
    ("Q2_Q3", ["channel", "window"]),
    ("Q4", ["channel"]),
    ("Q5", ["start"]),
    ("Q6", ["k", "channel"]),
    ("Q7", []),
    ("Q8", ["reference"]),
    ("Q9", ["group", "kind"]),
    ("P0_P1", []),
    ("P4", []),
    ("windows", ["window"]),
  ]:
    for vals in group(
      tables[tab], "id", *(["hand"] if tab not in ["Q9", "P0_P1", "P4"] else []), *keys
    ).values():
      if len(vals) != 2:
        continue
      a, b = sorted(vals, key=lambda v: v["controller"])
      z = dict(
        table=tab,
        id=a["id"],
        suite=a["suite"],
        hand=a.get("hand"),
        **{k: a[k] for k in keys},
      )
      for k, x in a.items():
        if (
          k not in z
          and k not in ["start", "end", "tau"]
          and isinstance(x, (float, int, np.number))
          and isinstance(b.get(k), (float, int, np.number))
        ):
          z[k] = float(b[k]) - float(x)
      tables["changes"].append(z)


def score(folder, dest, models, cases, *, limits=None):
  m = manifest(folder)
  tables = defaultdict(list)
  tau = {}
  rule = DetachmentRule.from_config()
  for model in models:
    lock = read(dest / "calibration" / f"{model}.json")
    sig = signature(folder, dest, model)
    assert sig == lock["signature"]
    tau[model] = lock["tau_ms"]
    for c in cases:
      assert validate(folder, dest, model, c, sig), c["id"]
  for j, c in enumerate(cases):
    one_case(c, folder, dest, models, tau, tables, limits or m["limits"], rule)
    if j % 10 == 0:
      print("scored", j + 1, c["id"], flush=True)
  reduce_scores(tables, models)
  for tab, fields in [
    ("suite", ["suite", "stratum", "hz", "domain"]),
    ("M4", ["suite", "status_group", "channel"]),
    ("local_cases", ["suite", "id", "hand", "channel"]),
  ]:
    for pair in group(tables[tab], *fields).values():
      if len(pair) != 2:
        continue
      a, b = sorted(pair, key=lambda q: models.index(q["controller"]))
      out = dict(table=tab, **{k: a[k] for k in fields})
      out.update(
        {
          k: float(b[k]) - float(x)
          for k, x in a.items()
          if k not in fields
          and isinstance(x, (int, float, np.number))
          and isinstance(b.get(k), (int, float, np.number))
        }
      )
      tables["summary_deltas"].append(out)
  result = result_dir(dest, models, cases, m)
  dst = result / "tables"
  for name, data in tables.items():
    if data:
      table(
        dst
        / (
          name
          + (
            ".csv.gz"
            if name
            in (
              "workspace",
              "events",
              "local",
              "bins",
              "lag_curves",
              "changes",
              "windows",
            )
            else ".csv"
          )
        ),
        data,
      )
  save(result / "counts.json", {k: len(a) for k, a in tables.items()})
  print("SCORE", len(cases), models, flush=True)
