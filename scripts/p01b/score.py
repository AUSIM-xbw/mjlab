"""V1.0.2 full source support, independent health and matched hand measurements."""

import argparse
from collections import defaultdict
from multiprocessing import get_context
from time import monotonic

import numpy as np
from a2.score import caps
from benchmark_v1.behavior import diff, first, mean, recover, spans
from benchmark_v1.common import (
  HANDS,
  checked,
  episode,
  load,
  norm,
  read,
  save,
  table,
  wavepath,
)
from benchmark_v1.delay import costs, fit, interp
from benchmark_v1.score import health, qmetrics, reduce_scores
from p01.base import AX, HI, JOINTS, LO, A, V, benchmark

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

from .common import A2, PB, QUICK, REPORT, SOURCE

BASE = PB / "scores"
REFERENCES = ["A2", "H50", "A1"]
TAUS = {r: read(A2 / "calibration" / (r + ".json"))["tau_ms"] for r in REFERENCES}
LIMITS = caps(benchmark())
LIMITS["P01"] = dict(LIMITS["A2"], acceleration_rad_s2=[120.0] * 16)
PHASES = (("negative", None, 0.0), ("low", 0.0, 0.025), ("other", 0.025, None))


def angle_bins(p):
  for key, a, b in PHASES:
    yield (
      key,
      np.isfinite(p) & (True if a is None else p >= a) & (True if b is None else p < b),
    )


def constraints(t, key, w):
  m = len(w["request"])
  raw = w["request"]
  q, v, _, a = w["receipt"].transpose(1, 0, 2)
  real = w["body_state"][1:, AX]
  cmd = (q < LO - 1e-6) | (q > HI + 1e-6)
  bad = (real < LO - 1e-6) | (real > HI + 1e-6)
  ready = w["ready"]
  flagged = w["flags"]
  static = np.clip(raw, -120, 120)
  v0 = w["pre"][:, 1]
  bounded = np.clip(static, (-V - v0) * 200, (V - v0) * 200)
  moving = ready[:, None]
  # A 5 ms velocity-only projection separates stopping constraints from static clipping.
  stopping = (abs(a - bounded) > 1e-5) & moving & (flagged != 2)
  # The native effective-limit constructor enables braking on every exposed joint.
  assert (flagged[stopping] == 1).all()
  fields = dict(
    command=cmd,
    state=bad,
    high_request=(abs(raw) > A + 1e-7) & moving,
    high_applied=(abs(a) > A + 1e-7),
    high_applied_ready=(abs(a) > A + 1e-7) & moving,
    static=(abs(raw) > 120 + 1e-7) & moving,
    velocity=(abs(bounded - static) > 1e-5) & moving,
    stopping=stopping,
    recovery=flagged == 2,
    modified=(abs(a - raw) > 1e-5) & moving,
    native=flagged == 1,
  )
  accepted = w["admitted"]
  bypass = w["bypass"]
  rejoined = spans(ready)
  offered = first(accepted)
  events = spans(~accepted)
  for aa, bb in events:
    j = first(ready[bb:])
    t["reconnect"].append(
      dict(
        key,
        start=aa,
        end=bb,
        entry=aa == 0,
        returned=bb if bb < m else None,
        ready_k=bb + j if j is not None else None,
        ms=j * 5 if j is not None else None,
        exhausted=bypass[aa:bb].sum(),
      )
    )
  row = dict(
    key,
    n=m,
    offered=offered,
    accepted=accepted.sum(),
    ready=ready.sum(),
    entry_rejected=not accepted[0],
    never_received=offered is None,
    first_ready=first(ready),
    restarts=max(0, len(rejoined) - 1),
    adjacent=(w["outer_reason"] == 2).sum(),
    trusted=(w["host"][:, 1] == 4).sum(),
    bypass=bypass.sum(),
    guard=w["guard"].sum(),
    guard_deceleration=(w["guard"] & ~bypass & (np.abs(v0) > 1e-8).any(1)).sum(),
  )
  row.update({k: b.any(1).sum() for k, b in fields.items()})
  row.update({k: i.sum() for k, i in angle_bins(real[:, 1])})
  t["constraints"].append(row)
  for i, j in enumerate(JOINTS):
    t["actuator"].append(
      dict(
        key,
        joint=j,
        teacher=A[i],
        peak_request=abs(raw[ready, i]).max(initial=0) if ready.any() else None,
        peak_actual=abs(a[:, i]).max(),
        cmd_over_rad=max(0.0, np.maximum(q[:, i] - HI[i], LO[i] - q[:, i]).max()),
        state_over_rad=max(
          0.0, np.maximum(real[:, i] - HI[i], LO[i] - real[:, i]).max()
        ),
        **{k: b[:, i].sum() for k, b in fields.items()},
      )
    )
  for kind in ("command", "state", "stopping", "recovery"):
    for aa, bb in spans(fields[kind].any(1)):
      t["limits"].append(
        dict(
          key,
          event=kind,
          start=aa,
          end=bb,
          axes="|".join(np.array(JOINTS)[fields[kind][aa:bb].any(0)]),
          returned=bb if bb < m else None,
          duration_ms=5 * (bb - aa),
        )
      )


def file(tag, uid):
  return BASE / tag / "frames" / (uid + ".npz")


def prepare(c, ep, tag, t):
  uid = c["id"]
  n = c["samples"]
  is_ref = tag in REFERENCES
  m = tag if is_ref else "P01"
  p = wavepath(A2 if is_ref else PB / "replays" / tag, m, c)
  meta = read(p.with_suffix(".json"))
  assert meta["input_sha256"] == c["input_sha256"]
  w = load(checked(p, meta["sha256"]))
  tau = TAUS[m] if is_ref else read(PB / "replays" / tag / "endpoint.json")["tau_ms"]
  key = dict(
    suite=c["suite"],
    id=uid,
    scenario=c["scenario"],
    status_group=c["status"],
    pair=c["pair"],
    controller=m,
  )
  legal, posture = health(w, key, LIMITS[m], n, DetachmentRule.from_config(), t)
  h = t["P0_P1"][-1]
  s = min(n, len(w["request"]))
  admitted = int(w["admitted"][:s].sum())
  outcome = meta["reason"] or (
    "not_received"
    if not admitted
    else "partial_admission"
    if h["not_received"]
    else "complete"
  )
  t["matrix"].append(
    dict(
      key,
      execution=outcome,
      expected=c["ticks"],
      ticks=meta["ticks"],
      complete=meta["complete"],
      eligible=int(legal.sum()),
      source_ticks=n,
      admitted=admitted,
      ready=int((~(w["guard"] | w["bypass"]))[:s].sum()),
      reason=meta["reason"],
      last_t_ms=meta["ticks"] * 5,
      fk_mm=meta["fk_mm"],
      fk_deg=meta["fk_deg"],
      teacher_calls=meta["teacher_calls"],
      input_sha256=c["input_sha256"],
      wave=p,
      sha256=meta["sha256"],
      signature=meta["signature"],
    )
  )
  if not is_ref:
    assert meta["teacher_calls"] == 0
    constraints(t, key, {k: v[: s + int(k == "body_state")] for k, v in w.items()})
  fk = w["body_state"][:, 38:52].reshape(-1, 2, 7)
  end = first(~np.isfinite(fk).all((1, 2)))
  if end is not None:
    fk = fk[:end]
  s = min(s, len(fk))
  length = min(len(legal), max(0, len(fk) - 30))
  obs = np.arange(n) < s
  ok = np.zeros(n, bool)
  ok[:length] = legal[:length]
  measured = np.full((n, 2, 2), np.nan)
  aligned = np.full_like(measured, np.nan)
  pch = np.full(n, np.nan)
  pch[:s] = w["body_state"][:s, 1]
  lag_pitch = np.full(n, np.nan)
  if tau is not None and length:
    out = interp(fk, length, tau)
    lag_pitch[:length] = np.interp(
      np.arange(length) + tau / 5, np.arange(len(fk)), w["body_state"][: len(fk), 1]
    )
  for j in range(2):
    if s:
      measured[:s, j] = np.column_stack(
        [norm(z) for z in diff(fk[:s, j], ep.poses[:s, j])]
      )
    if tau is not None and length:
      aligned[:length, j] = np.column_stack(
        [norm(z) for z in diff(out[:, j], ep.poses[:length, j])]
      )
  data = dict(
    ok=ok,
    observed=obs,
    sync=measured,
    aligned=aligned,
    pitch=pch,
    lag_pitch=lag_pitch,
    fk=fk,
    support=np.arange(n) < length,
    waist=np.array(
      [posture[k] for k in ("yaw_span_rad", "pitch_span_rad", "waist_excited")]
    ),
  )
  path = file(tag, uid)
  path.parent.mkdir(exist_ok=True, parents=True)
  np.savez(path, allow_pickle=False, **data)
  return data


def locals_for(t, k1, r, loss, own, shared, periodic, n):
  s = len(r)
  for ch, channel in enumerate("pr"):
    for a in range(0, n - 159, 80):
      b = a + 160
      if b > s:
        u = v = dict(status="short", ms=None, n=0)
      else:
        args = (loss[a:b], r[a:b])
        opts = dict(mode=ch, periodic=periodic, local=True)
        sample = np.arange(160) % 4 == 0
        u, _ = fit(*args, own[a:b] & sample, **opts)
        v, _ = fit(*args, shared[a:b] & sample, **opts)
        if not shared[a:b].all():
          v = dict(v, status="gap", ms=None)
        if not own[a:b].all():
          u = dict(u, status="gap", ms=None)
      t["local"].append(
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


def pair(t, c, ep, data, tau):
  n = c["samples"]
  hist = c["suite"] == "B1"
  common = np.all(np.stack([x["ok"] for x in data.values()]), axis=0)
  trust = common & np.all(
    np.stack([x["lag_pitch"] >= 0.025 for x in data.values()]), axis=0
  )
  extent = min(int(x["support"].sum()) for x in data.values())
  known = all(x is not None for x in tau.values())
  root = dict(
    suite=c["suite"],
    id=c["id"],
    scenario=c["scenario"],
    status_group=c["status"],
    pair=c["pair"],
  )
  for m, x in data.items():
    lag = tau[m]
    key = dict(root, controller=m, tau=lag)
    own = x["ok"]
    valid = x["support"]
    s = int(valid.sum())
    t["support"].append(
      dict(
        key,
        planned=n,
        observed=x["observed"].sum(),
        complete_support=s,
        own=own.sum(),
        common=common.sum(),
        lost=(own & ~common).sum(),
        lost_fraction=(own & ~common).sum() / own.sum() if own.any() else None,
        aligned_possible=known,
      )
    )
    masks = dict(observed=valid, own=own, common=common, pitch_ge_025=trust)
    for h, hand in enumerate(HANDS):
      k1 = dict(key, hand=hand, role=c["hand_roles"][h])
      f = x["fk"][:, h]
      r = ep.poses[:s, h]
      loss = costs(r, f) if s else None
      periodic = c["scenario"] == "S03"
      for period in (4, 1) if hist else (1,):
        phase = np.arange(n) % period == 0
        for domain, mk in masks.items():
          mask = mk & phase
          card = dict(
            k1,
            domain=domain,
            hz=200 // period,
            primary=period == (4 if hist else 1),
            ticks=int(mask.sum()),
            total=int(phase.sum()),
          )
          for ch, u in enumerate("pr"):
            z = x["aligned"][mask, h, ch] if lag is not None else []
            card.update(
              {
                f"M{2 + ch}": mean(z),
                u + "_sync": mean(x["sync"][mask, h, ch]),
                u + "_p95": np.percentile(z, 95) if len(z) else None,
              }
            )
            if domain in ("common", "own"):
              v = (
                fit(loss, r, mask[:s], ch, periodic=periodic)[0]
                if s
                else dict(ms=None, status="no_support", excursion=0)
              )
              card.update(
                {
                  u + "_ms": v["ms"],
                  u + "_id": v["status"],
                  u + "_best": v["loss"] if v["ms"] is not None else None,
                  u + "_excitation": v["excursion"],
                }
              )
          card["p_minus_r_ms"] = (
            float(card["p_ms"]) - float(card["r_ms"])
            if card.get("p_ms") is not None and card.get("r_ms") is not None
            else None
          )
          t["hands"].append(card)
        ix = x["observed"] & phase
        t["all_observed"].append(
          dict(
            k1,
            hz=200 // period,
            ticks=ix.sum(),
            total=phase.sum(),
            p_sync=mean(x["sync"][ix, h, 0]),
            r_sync=mean(x["sync"][ix, h, 1]),
          )
        )
      for domain, ok in (("observed", x["observed"]), ("own", own), ("common", common)):
        for label, mk in angle_bins(x["pitch"]):
          ix = ok & mk
          t["pitch"].append(
            dict(
              k1,
              domain=domain,
              region=label,
              hz=200,
              ticks=ix.sum(),
              p_sync=mean(x["sync"][ix, h, 0]),
              r_sync=mean(x["sync"][ix, h, 1]),
              M2=mean(x["aligned"][ix & valid, h, 0]) if lag is not None else None,
              M3=mean(x["aligned"][ix & valid, h, 1]) if lag is not None else None,
            )
          )
      locals_for(t, k1, r, loss, own, common, periodic, n)
      if extent >= 2:
        # Without calibration, Q diagnostics use unshifted FK, explicitly marked.
        q = dict(k1, timing="aligned" if lag is not None else "sync_only")
        out = interp(f, extent, lag) if lag is not None else f[:extent]
        p4 = dict(
          zip(
            ("yaw_span_rad", "pitch_span_rad", "waist_excited"), x["waist"], strict=True
          )
        )
        qmetrics(
          c,
          r[:extent],
          f[:extent],
          out,
          common[:extent],
          q,
          h,
          lag if lag is not None else np.nan,
          p4,
          t,
        )
      if (c["scenario"] == "S08" or c["suite"] == "B4") and s:
        a, b = c["windows"]["recovery"]
        t["recovery_own"].append(
          dict(k1, start=a, end=b, **recover(r, f[:s], own[:s], a, min(s, b)))
        )


def single(job):
  tag, c = job
  ep = episode(SOURCE, c)
  t = defaultdict(list)
  if tag == "references":
    data = {ref: prepare(c, ep, ref, t) for ref in REFERENCES}
    tau = TAUS
  else:
    x = prepare(c, ep, tag, t)
    data = {"A2": load(file("A2", c["id"])), "P01": x}
    tau = {
      "A2": TAUS["A2"],
      "P01": read(PB / "replays" / tag / "endpoint.json")["tau_ms"],
    }
  pair(t, c, ep, data, tau)
  return t


def clean(z):
  return {
    k: None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
    for k, v in z.items()
  }


def score(tag, pool):
  start = monotonic()
  dest = REPORT / "benchmark" / tag
  info = dest / "scored.json"
  if info.exists():
    return
  ref = tag == "references"
  size = 162 if ref else read(dest / "endpoint.json")["tests"]
  cases = [
    c
    for c in benchmark()["cases"]
    if c["suite"] != "Calibration8" and (size == 162 or c["id"] in QUICK)
  ]
  models = REFERENCES if ref else ["A2", "P01"]
  assert len(cases) == size
  t = defaultdict(list)
  for data in pool.imap(single, [(tag, c) for c in cases]):
    for label, items in data.items():
      t[label].extend(items)
  # M4 is undefined when its calibration is missing. Keep local identification masks.
  for row in t["local"]:
    if row["tau"] is None:
      row["tau"] = np.nan
  reduce_scores(t, models)
  for row in t["windows"]:
    if row["tau"] is None:
      row["sync_mm"] = row.pop("M2")
      row["sync_deg"] = row.pop("M3")
  for row in t["suite"]:
    sub = [
      x
      for x in t["cases"]
      if x["controller"] == row["controller"]
      and x["suite"] == row["suite"]
      and x["status_group"] == row["stratum"]
      and x["domain"] == row["domain"]
      and x["hz"] == row["hz"]
    ]
    row["sync_cases"] = sum(bool(x["ticks"]) for x in sub)
    for k in ("p_sync", "r_sync"):
      row[k] = mean([x[k] for x in sub if x[k] is not None])
  for label, items in t.items():
    if not items:
      continue
    out = (
      BASE / tag
      if label in ["changes", "reference", "reference_summary", "local", "events"]
      else dest / "tables"
    )
    table(out / (label + ".csv.gz"), (clean(row) for row in items))
  counts = {label: len(items) for label, items in t.items()}
  assert counts["support"] == size * len(models)
  save(info, dict(tag=tag, counts=counts, seconds=monotonic() - start))
  print("SCORED", tag, size, counts["hands"], round(monotonic() - start, 2))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("tags", nargs="+")
  ap.add_argument("--workers", type=int, default=6)
  args = ap.parse_args()
  with get_context("fork").Pool(args.workers) as pool:
    for tag in args.tags:
      score(tag, pool)


if __name__ == "__main__":
  main()
