"""Per-case A2 accounting. Reuse Benchmark 1.0.2 lag, behavior and P2 checks."""

import argparse
import multiprocessing as mp
import time
from collections import Counter, defaultdict

import numpy as np
from benchmark_v1 import behavior as bh
from benchmark_v1 import delay
from benchmark_v1.common import norm, read, save
from benchmark_v1.score import AXES, JOINT_NAMES, DetachmentRule, health

from .base import DT, HANDS, ROOT, N, frozen, wave
from .density import describe
from .labels import REASONS
from .signals import (
  CACHE,
  data,
  freq,
  longest,
  mask_counts,
  measure,
  mechanism,
  pad,
  plateau,
)


def mean(x):
  return bh.mean(x)


def quantile(x, p=0.95):
  return np.percentile(x, p * 100) if len(x) else None


def tag(a, name):
  return {name + "_" + k: v for k, v in a.items()}


def event(tab, key, name, a, b, **kw):
  tab["events"].append(
    dict(key, event=name, start=int(a), end=int(b), ms=(b - a) * 5, **kw)
  )


def control(c, w, n, key, tab, limits, meta):
  w.update(
    request=w["raw"], flags=w["ordinary"], ik_reason=w["ik_reason"].astype("U160")
  )
  ok, _ = health(w, key, limits, N, DetachmentRule.from_config(), tab)
  rec = w["receipt"][:n]
  post = w["body_state"][1 : n + 1, AXES]
  mask = w["valid"][:n]
  lo, hi = [np.array(limits[k]) for k in ("q_lower_rad", "q_upper_rad")]
  p = post[:, 1]
  low = (p >= 0) & (p < 0.025)
  flags = dict(
    low_pitch=low,
    negative=p < 0,
    measured=((post < lo - 1.0e-6) | (post > hi + 1.0e-6)).any(1),
    command=((rec[:, 0] < lo - 1.0e-6) | (rec[:, 0] > hi + 1.0e-6)).any(1),
    contact=w["contact_mm"][:n] > 0,
    ordinary=w["ordinary"][:n].any(1),
    braking=w["guard"][:n],
    bypass=w["bypass"][:n],
    failure=w["failed"][:n],
    no_solution=w["ik_result"][:n] == 3,
  )
  good = pad(ok, n)
  flags["eligible"] = good
  flags["full_label"] = mask.all(1)
  flags["received"] = w["admitted"][:n]
  for a, x in flags.items():
    for b, y in flags.items():
      if b >= a:
        tab["intersections"].append(
          dict(
            key,
            x=a,
            y=b,
            x_n=x.sum(),
            y_n=y.sum(),
            both=(x & y).sum(),
            low_and_both=(low & x & y).sum(),
            total=n,
          )
        )
  card = dict(
    key,
    **mask_counts(mask),
    completed=meta["complete"],
    termination=meta["reason"] or "full",
    planned=N,
    observed=n,
    received=flags["received"].sum(),
    eligible=good.sum(),
    tail=len(w["receipt"]) - n,
    calibration_support=len(ok),
    max_fk_mm=meta.get("fk_mm"),
    max_fk_deg=meta.get("fk_deg"),
    wave_sha256=meta["sha256"],
    target_sha256=c["input_sha256"],
    wave=str(wave(c)),
    signature=meta["signature"],
  )
  tab["execution"].append(card)
  st = w["status"][:n]
  ik = w["ik_result"][:n]
  knots = w["ref_class"][:n]
  row = dict(
    key,
    ticks=n,
    **{f"IK_{j}": int((ik == j).sum()) for j in range(4)},
    ik_admitted=w["ik_admitted"][:n].sum(),
    no_solution_admitted=((ik == 3) & w["ik_admitted"][:n]).sum(),
    unsolved_current_old_valid=((ik == 3) & mask.any(1)).sum(),
    ik_q_finite=np.isfinite(w["ik_q"][:n]).all(1).sum(),
    command_valid=w["command_valid"][:n].sum(),
    ordinary=flags["ordinary"].sum(),
    braking=flags["braking"].sum(),
    bypass=flags["bypass"].sum(),
    ref_unknown=(knots == 4).sum(),
    stream_startup=min(n, 8),
    history_startup=min(40, n),
    window_gaps=sum(not flags["received"][i - 8 : i + 1].all() for i in range(8, n)),
    valid_ik_residual=np.isfinite(w["residual"][:n]).all((1, 2)).sum(),
  )
  for j, k in enumerate(["invalid", "tracking", "hold", "brake", "reuse"]):
    row[k + "_axis_ticks"] = (st == j).sum()
    row[k + "_any"] = (st == j).any(1).sum()
  tab["teacher_status"].append(row)
  for j, name in enumerate(JOINT_NAMES):
    why = w["reason"][:n, j]
    tab["mpc_axes"].append(
      dict(
        key,
        axis=name,
        n=n,
        period_5ms=(w["period_ns"][:n, j] == DT).sum(),
        raw_finite=np.isfinite(w["raw"][:n, j]).sum(),
        native=w["native"][:n, j].sum(),
        knots=(knots[:, j] != 0).sum(),
        **{"ref_" + str(z): (knots[:, j] == z).sum() for z in range(1, 5)},
        **{"status_" + str(z): (st[:, j] == z).sum() for z in range(5)},
        **{"reason_" + reason: (why == z).sum() for z, reason in enumerate(REASONS)},
      )
    )
  for name in ("exact", "valid"):
    x = w[name][:n]
    full = mask_counts(x)
    for j, axis in enumerate(JOINT_NAMES):
      tab["labels"].append(
        dict(
          key,
          mode=name,
          axis=axis,
          **full,
          axis_valid=x[:, j].sum(),
          rate=mean(x[:, j]),
          gap_ticks=longest(~x[:, j]),
        )
      )
    for a, b in bh.spans(~x.all(1)):
      event(
        tab,
        key,
        "hole_" + name,
        a,
        b,
        axes=",".join(str(u) for u in np.flatnonzero(~x[a:b].all(0))),
        reasons=",".join(REASONS[y] for y in np.unique(w["reason"][a:b][~x[a:b]])),
      )
  delta = abs(rec[:, 3] - w["raw"][:n])
  j = int(np.nan_to_num(delta).max(1).argmax())
  event(
    tab,
    key,
    "peak_request_difference",
    j,
    j + 1,
    peak=delta[j].max(),
    axis=JOINT_NAMES[delta[j].argmax()],
  )
  return ok, flags


def tracking(c, h, key, ref, y, z, tau, ok, err, sync, tab):
  s = len(ok)
  x = ref[:s]
  periodic = c["kind"] == "sine" and not c["parameters"]["sweep"] and h in c["moving"]
  costs = delay.costs(x, y) if s else np.empty((0, 151, 2))
  observed = np.isfinite(err[:s]).all(1)
  for domain, mask in [("observed", observed), ("eligible", ok)]:
    row = dict(key, domain=domain, planned=N, ticks=mask.sum(), support=s, tau_ms=tau)
    for ch, label in enumerate(("p", "r")):
      for e, prefix in ((err, "M" + str(ch + 2)), (sync, "sync_" + label)):
        u = e[:s, ch][mask]
        row[prefix] = mean(u)
        row[prefix + "_p95"] = quantile(u)
        row[prefix + "_peak"] = u.max() if len(u) else None
      diag = (
        delay.fit(costs, x, mask, ch, periodic=periodic)[0]
        if s
        else dict(ms=None, status="short")
      )
      row.update(tag(diag, "M1_" + label))
      ms = []
      statuses = Counter()
      for a in range(0, N - 159, 80):
        b = a + 160
        if b > s:
          fit = dict(status="short", ms=None, n=0)
        else:
          fit = delay.fit(
            costs[a:b],
            x[a:b],
            mask[a:b] & (np.arange(160) % 4 == 0),
            ch,
            local=True,
            periodic=periodic,
          )[0]
        statuses[fit["status"]] += 1
        if fit["ms"] is not None:
          ms.append(fit["ms"])
        tab["local"].append(
          dict(key, domain=domain, channel=label, start=a, end=b, **fit)
        )
      row["M4_" + label + "_n"] = len(ms)
      row["M4_" + label + "_unidentifiable"] = sum(statuses.values()) - len(ms)
      row["M4_" + label + "_rms"] = bh.rms(np.array(ms) - tau)
      row["M4_" + label + "_within"] = (
        np.std(np.asarray(ms, dtype=float)) if ms else None
      )
    if s > 1:
      behavior(c, h, key | dict(domain=domain), x, y[:s], z[:s], mask, tau, row, tab)
    tab["cases"].append(row)


def behavior(c, h, key, x, y, z, mask, tau, row, tab):
  n = len(x)
  t = np.arange(n)
  win = c["windows"]
  active, stop = win["active"]
  a, b = win["hold"]
  moving = h in c["moving"]
  still = mask & (t >= a + min(100, max(0, (b - a) // 3))) & (t < b)
  if not moving:
    still = mask & (t >= 200)
  row.update(tag(bh.hold(x, z, still), "Q1"))
  row["Q1_samples"] = still.sum()
  if still.any():
    event(
      tab,
      key,
      "hold",
      int(np.flatnonzero(still)[0]),
      int(np.flatnonzero(still)[-1]) + 1,
      valid=still.sum(),
      mm=row.get("Q1_bias_mm"),
      deg=row.get("Q1_bias_deg"),
    )
  err = bh.diff(z, x)
  vt = bh.vel(x)
  va = bh.vel(z)
  const = plateau(x)
  for ch, label in enumerate(("p", "r")):
    path, ev = bh.path(err[ch], vt[ch], va[ch], bh.pairs(mask), const[:, ch], bool(ch))
    row.update(tag(path, "Q23_" + label))
    for e in ev:
      event(
        tab,
        key,
        "near_stop_" + label,
        e["start"],
        e["end"],
        peak=e["peak"],
        ratio=e["ratio"],
        speed=norm(vt[ch][e["start"]]),
      )
    if moving and mask.any() and norm(vt[ch][1:]).max(initial=0) < 1.0e-5:
      row["stationary_" + label + "_drift_peak"] = norm(err[ch][mask]).max()
  if c["kind"] == "sine" and moving:
    hz = freq(c, h)
    cycle_start, r = win["cycles"]
    if c["relation"] == "async" and c["hand"] != h:
      cycle_start, r = [round(200 * (1.31 + u / 1.21)) for u in [1.25, 14.75]]
    use = mask & (t >= cycle_start) & (t < r)
    row["Q4_cycles"] = longest(use) * hz / 200
    status = (
      "sweep"
      if c["parameters"]["sweep"]
      else "short"
      if row["Q4_cycles"] < 3
      else "fit"
    )
    ch = int(c["parameters"]["channel"] == "r")
    if status == "fit":
      result = bh.frequency(x, y, use, ch, hz)
      if not result:
        status = "insufficient_excitation"
      row.update(tag(result, "Q4"))
    row.update(Q4_status=status, Q4_channel=ch)
  if moving:
    for kind, lo, hi, mobile in (
      [("Q5", a, b, False)]
      + ([("Q8", *win["moving_return"], True)] if "moving_return" in win else [])
      + ([("Q8_static", a, b, False)] if c["suite"] == "D4" else [])
    ):
      end = min(n, hi)
      stats = bh.recover(x, z, bh.pairs(mask), lo, end, moving=mobile, tau=tau)
      row.update(tag(stats, kind))
      row[kind + "_censored"] = end < hi
      if lo < end:
        event(
          tab,
          key,
          kind + "_recover" if kind != "Q5" else "stop",
          lo,
          end,
          moving=mobile,
          censored=end < hi,
          **stats,
        )
    for i, k in enumerate(c["reversals"]):
      if k >= n:
        continue
      if c["relation"] == "async" and c["hand"] != h:
        k = round(262 + (k - 200) / 1.21)
      d = np.array(c["parameters"]["direction"]) * (-1) ** i
      if c["relation"] == "opposite" and c["hand"] != h:
        d = -d
      stats = bh.turn(x, y, mask, k, d, 0, tau)
      tab["events"].append(
        dict(
          key,
          event="turn",
          target_tick=k,
          ms=(stats["end"] - stats["start"]) * 5,
          **stats,
        )
      )
      row["Q6_events"] = 1 + row.get("Q6_events", 0)
      row["Q6_confirmed"] = int(stats["status"] == "confirmed") + row.get(
        "Q6_confirmed", 0
      )
      if stats.get("rebound") is not None:
        row["Q6_rebound_max"] = max(stats["rebound"], row.get("Q6_rebound_max", 0))
  elif c["moving"]:
    baseline = mask & (t >= 60) & (t < active)
    probe = mask & (t >= active) & (t < stop)
    if baseline.sum() >= 40 and probe.sum() >= 5:
      for label, x0 in zip(("mm", "deg"), err, strict=True):
        change = norm(x0[probe] - x0[baseline].mean(0))
        row["Q7_peak_" + label] = change.max()
        row["Q7_rms_" + label] = bh.rms(change)
        row["Q7_base_" + label] = norm(x0[baseline].mean(0))
      event(
        tab,
        key,
        "held_disturbance",
        active,
        min(n, stop),
        peak=row["Q7_peak_mm"],
        peak_deg=row["Q7_peak_deg"],
        baseline=row["Q7_base_mm"],
      )
    else:
      row["Q7_status"] = "no_matched_lead"


def one(c):
  tab = defaultdict(list)
  key = mechanism(c)
  p, w, meta = data(c, True)
  tau = read(ROOT / "calibrate/calibration/A2.json")["tau_ms"]
  limits = read(ROOT.parent / "review/limits.json")
  n, fk, z, sync, err = measure(p, w, tau)
  ok, flags = control(c, w, n, key, tab, limits, meta)
  if not np.isfinite(fk).all():
    fk = fk[: bh.first(~np.isfinite(fk).all((1, 2)))]
  ok = ok[: min(len(err), max(0, len(fk) - 30))]
  for h, hand in enumerate(HANDS):
    k = dict(
      key,
      hand=hand,
      role="move" if h in c["moving"] else "hold",
      primary=int(c["hand"] == h),
    )
    tracking(c, h, k, p[:, h], fk[:, h], z[:, h], tau, ok, err[:, h], sync[:, h], tab)
    describe(c, k, h, p, fk, w["body_state"][:n, AXES], flags, w, err[:, h], tab, meta)
  f = CACHE / (c["id"] + ".json")
  save(f, dict(sha256=meta["sha256"], tables=tab))
  return c["id"]


def main():
  a = argparse.ArgumentParser()
  a.add_argument("--case")
  a.add_argument("--workers", type=int, default=6)
  a.add_argument("--watch", action="store_true")
  a.add_argument("--redo", action="store_true")
  args = a.parse_args()
  CACHE.mkdir(exist_ok=True)
  left = {c["id"]: c for c in frozen() if not args.case or c["id"] == args.case}
  if not args.redo:
    left = {
      k: c
      for k, c in left.items()
      if not (CACHE / (k + ".json")).exists()
      or read(CACHE / (k + ".json"))["sha256"]
      != read(wave(c).with_suffix(".json"))["sha256"]
    }
  with mp.get_context("fork").Pool(args.workers) as pool:
    while left:
      ready = [c for c in left.values() if wave(c).with_suffix(".json").exists()]
      for name in pool.imap_unordered(one, ready):
        del left[name]
        if len(left) % 10 == 0 or args.case:
          print(time.strftime("%T"), "scored", name, "remaining", len(left), flush=True)
      if not args.watch:
        break
      if not ready:
        time.sleep(12)


if __name__ == "__main__":
  main()
