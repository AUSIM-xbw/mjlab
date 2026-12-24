"""Matched 200 Hz measurements only. Never select a checkpoint or grade a student."""

from collections import defaultdict
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from benchmark_v1.behavior import diff, hold, mean
from benchmark_v1.common import (
  HANDS,
  episode,
  load,
  norm,
  read,
  save,
  sha,
  table,
  wavepath,
)
from benchmark_v1.delay import costs, fit, interp
from benchmark_v1.run import validate
from benchmark_v1.score import common_mask, health, qmetrics, reduce_local
from benchmark_v1.verify import Geometry, sample

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

from .endpoints import identity
from .space import AX, native


@lru_cache(maxsize=1)
def geometry():
  return Geometry()


@lru_cache(maxsize=1)
def settings(folder):
  return read(folder / "space/fixed-parameters.json")


def measured_path(w, c, folder, key):
  q = w["body_state"][1 : c["samples"] + 1, AX]
  q = q[np.isfinite(q).all(1)]
  if not len(q):
    return dict(key, ticks=0)
  cfg = settings(folder)
  ref = np.array(cfg["reset"]["q_rad"])[3:]
  gap = native(q, cfg["fingerprints"])[:, :12].min(1) * 1000
  arm = np.abs(np.rad2deg(q[:, 2:] - ref)).max(1)
  return dict(
    key,
    ticks=len(q),
    min_gap_mm=float(gap.min()),
    below_margin=int((gap < cfg["settings"]["margin"]).sum()),
    negative_gap=int((gap < 0).sum()),
    max_arm_deviation_deg=arm.max(),
    yaw_min=q[:, 0].min(),
    yaw_max=q[:, 0].max(),
    pitch_min=q[:, 1].min(),
    pitch_max=q[:, 1].max(),
  )


def aggregate(rows, keys):
  groups = defaultdict(list)
  for r in rows:
    groups[tuple(r[k] for k in keys)].append(r)
  for idx, sub in groups.items():
    row = dict(zip(keys, idx, strict=True))
    row.update(
      hands=len(sub),
      supported=sum(x["ticks"] > 0 for x in sub),
      ticks=sum(x["ticks"] for x in sub),
      planned=sum(x["total"] for x in sub),
    )
    for k in ("sync_mm", "sync_deg", "M2_mm", "M3_deg", "M1_ms"):
      vals = [x[k] for x in sub if x[k] is not None]
      row[k] = mean(vals)
      row[k + "_n"] = len(vals)
      row[k + "_p95"] = np.percentile(vals, 95) if vals else None
    yield row


def motion_metrics(c, ref, fk, aligned, ok, key, h, lag, joint, t):
  # Reuse the original event windows; stationary hands have no reversal events.
  if c["scenario"] == "S05" and h not in c["moving"]:
    c = dict(c, parameters=dict(c["parameters"], reversals=[]))
  k = dict(key, timing="aligned" if lag is not None else "sync_only")
  qmetrics(c, ref, fk, aligned, ok, k, h, lag if lag is not None else np.nan, joint, t)
  if c["id"] == "S01_control":
    for lo, hi in c.get("control_windows", ()):
      take = ok.copy()
      take[:lo] = False
      take[hi:] = False
      t["control_windows"].append(
        dict(k, start=lo, end=hi, ticks=int(take.sum()), **hold(ref, aligned, take))
      )
  if key["role"] == "holding":
    t["held_hand"].append(dict(k, ticks=int(ok.sum()), **hold(ref, aligned, ok)))
  if c["scenario"] == "S01" and "hold" in c["windows"]:
    a, b = c["windows"]["hold"]
    sample = ok.copy()
    sample[:a] = False
    sample[b:] = False
    # Transit to a remote static target must not enter its steady-state metric.
    t["stationary"].append(
      dict(k, ticks=int(sample.sum()), **hold(ref, aligned, sample))
    )


def hand(t, c, h, ref, all_fk, valid, shared, key, lag, joint, active_ref=None):
  s = len(valid)
  bad = np.flatnonzero(~np.isfinite(all_fk).all(1))
  if len(bad):
    s = min(s, max(0, int(bad[0]) - 30))
  r = ref[:s]
  y = all_fk[: s + 30]
  common = np.zeros(s, bool)
  common[: min(s, len(shared))] = shared[:s]
  periodic = c["scenario"] == "S03"
  loss = costs(r, y) if s else None
  unshifted = diff(y[:s], r) if s else None
  aligned = interp(y, s, lag) if s and lag is not None else None
  residual = diff(aligned, r) if aligned is not None else None
  for domain, ok in (
    ("common", common),
    ("own", valid[:s]),
    ("observed", np.ones(s, bool)),
  ):
    info = dict(
      key,
      domain=domain,
      ticks=int(ok.sum()),
      total=c["samples"],
      M1_ms=None,
      M1_status="no_support",
      M2_mm=None,
      M3_deg=None,
      sync_mm=None,
      sync_deg=None,
      p95_mm=None,
      p95_deg=None,
    )
    if ok.any():
      assert unshifted is not None
      fit_p, _ = fit(loss, r, ok, 0, periodic=periodic)
      info.update(
        M1_ms=fit_p["ms"],
        M1_status=fit_p["status"],
        sync_mm=mean(norm(unshifted[0][ok])),
        sync_deg=mean(norm(unshifted[1][ok])),
      )
      if residual is not None:
        p = norm(residual[0][ok])
        a = norm(residual[1][ok])
        info.update(
          M2_mm=mean(p),
          M3_deg=mean(a),
          p95_mm=np.percentile(p, 95),
          p95_deg=np.percentile(a, 95),
        )
    t["hands"].append(info)
  if aligned is not None:
    for start in range(0, s - 159, 80):
      sl = slice(start, start + 160)

      def local(mask, sl=sl):
        assert loss is not None
        if not mask[sl].all():
          return dict(status="gap", ms=None)
        return fit(
          loss[sl], r[sl], np.arange(160) % 4 == 0, 0, periodic=periodic, local=True
        )[0]

      u = local(valid)
      v = local(common)
      t["local"].append(
        dict(
          key,
          channel="p",
          start=start,
          own_ms=u["ms"],
          own_status=u["status"],
          common_ms=v["ms"],
          common_status=v["status"],
        )
      )
  if s >= 2:
    motion_metrics(
      c,
      r,
      y[:s],
      aligned if aligned is not None else y[:s],
      common,
      key,
      h,
      lag,
      joint,
      t,
    )
  # Use the moving target to localize errors of both the moving and held hand.
  if s and c["moving"] and common.any():
    assert unshifted is not None and active_ref is not None
    side = c["side"]
    delta = (active_ref[:s, :3] - active_ref[0, :3]) * [1000, (-1) ** side * 1000, 1000]
    bins = np.floor(delta / 100 + 0.5).astype(int)
    for xyz in np.unique(bins[common], axis=0):
      mask = common & np.all(bins == xyz, axis=1)
      t["regions"].append(
        dict(
          key,
          target_hand=HANDS[side],
          x_mm=100 * xyz[0],
          out_mm=100 * xyz[1],
          z_mm=100 * xyz[2],
          ticks=int(mask.sum()),
          sync_mm=mean(norm(unshifted[0][mask])),
          sync_deg=mean(norm(unshifted[1][mask])),
          M2_mm=mean(norm(residual[0][mask])) if residual is not None else None,
          M3_deg=mean(norm(residual[1][mask])) if residual is not None else None,
        )
      )


def measure(c, folder, dest, tau, limits):
  ep = episode(folder, c)
  t = defaultdict(list)
  rule = DetachmentRule.from_config()
  valid = {}
  joints = {}
  states = {}
  base = dict(
    suite=c["suite"],
    scenario=c["scenario"],
    id=c["id"],
    pair=c["pair"],
    status_group=c["status"],
  )
  for model, delay in tau.items():
    path = wavepath(dest, model, c)
    w = load(path)
    meta = read(path.with_suffix(".json"))
    key = dict(base, controller=model)
    cap = limits["A2" if model == "A2" else "student"]
    valid[model], joints[model] = health(w, key, cap, c["samples"], rule, t)
    t["measured_path"].append(measured_path(w, c, folder, key))
    states[model] = w["body_state"]
    if model != "A2" and meta["teacher_calls"]:
      raise ValueError("Student called Teacher")
    if np.any(w["reference_ns"] > w["decision_ns"][:, None]):
      raise ValueError("Reference not available at decision")
    t["matrix"].append(
      dict(
        key,
        complete=meta["complete"],
        reason=meta["reason"],
        ticks=meta["ticks"],
        expected=c["ticks"],
        tau_ms=delay,
        teacher_calls=meta["teacher_calls"],
        valid=int(valid[model].sum()),
        max_jump_mm=c["max_jump_mm"],
        min_witness_gap_mm=c["feasibility"]["min_gap_mm"],
        input_sha256=c["input_sha256"],
        wave_sha256=meta["sha256"],
        model_sha256=meta["model_sha256"],
      )
    )
  shared = common_mask(valid.values())
  for model, delay in tau.items():
    for h, name in enumerate(HANDS):
      key = dict(base, controller=model, hand=name, role=c["hand_roles"][h], tau=delay)
      state = states[model]
      fk = state[:, 38:52].reshape(-1, 2, 7)[:, h]
      hand(
        t,
        c,
        h,
        ep.poses[:, h],
        fk,
        valid[model],
        shared,
        key,
        delay,
        joints[model],
        ep.poses[:, c["side"]],
      )
      if delay is not None and len(shared) and np.isfinite(state).all():
        raw = t["hands"][-3]
        assert raw["domain"] == "common"
        scored = dict(raw, hz=200, M2=raw["M2_mm"], M3=raw["M3_deg"])
        t["crosscheck"].append(
          sample(geometry(), ep, {"body_state": state}, shared, delay, scored)
        )
  return t


def score(folder, dest, m, models, cal, cases, ckpt, workers):
  tau = {}
  signatures = {}
  for model in models:
    lock = read(dest / "calibration" / f"{model}.json")
    sig = identity(folder, dest, model, ckpt)
    assert sig == lock["signature"]
    for c in cal + cases:
      if not validate(folder, dest, model, c, sig):
        raise ValueError(f"Missing {model}/{c['id']}")
      p = wavepath(dest, model, c).with_suffix(".json")
      meta = read(p)
      assert meta["controller"] == model
      if c["suite"] == "Calibration8":
        assert lock["source"][c["id"]] == meta["sha256"]
    tau[model] = lock["tau_ms"]
    signatures[model] = sig
  controls = sorted(
    {tuple(c["windows"]["active"]) for c in cases if c["parameters"].get("control")}
  )
  cases = [
    dict(c, control_windows=controls) if c["id"] == "S01_control" else c for c in cases
  ]
  t = defaultdict(list)
  task = partial(measure, folder=folder, dest=dest, tau=tau, limits=m["limits"])
  with get_context("fork").Pool(workers) as pool:
    for result in pool.imap(task, cases):
      for k, rows in result.items():
        t[k].extend(rows)
  assert len(t["matrix"]) == len(models) * len(cases)
  assert len(t["hands"]) == len(t["matrix"]) * 6
  reduce_local(t, models)
  for name in ("M4", "local_cases"):
    for r in t[name]:
      r["within_trajectory_sd_ms"] = r.pop("within")
  static = {
    (r["controller"], r["hand"], r["start"], r["end"]): r for r in t["control_windows"]
  }
  for r in t["Q7"]:
    if r["role"] == "holding" and r["control"]:
      ctrl = static.get((r["controller"], r["hand"], r["start"], r["end"]), {})
      for field in (
        "bias_mm",
        "bias_deg",
        "vibration_mm",
        "vibration_deg",
        "linear_rms",
        "angular_rms",
      ):
        if r.get(field) is not None and ctrl.get(field) is not None:
          r["extra_" + field] = r[field] - ctrl[field]
  for r in t["windows"]:
    if r["tau"] is None:
      r.update(sync_mm=r.pop("M2"), sync_deg=r.pop("M3"))
  for name, keys in [("suite", ()), ("scenario", ("scenario", "role", "hand"))]:
    t[name] = list(aggregate(t["hands"], ("suite", "controller", "domain", *keys)))
  out = dest / "results" / ("-".join(models))
  counts = {}
  for name, rows in t.items():
    if rows:
      path = out / (
        name + (".csv.gz" if name in {"events", "local", "regions", "axes"} else ".csv")
      )
      table(path, rows)
      counts[name] = len(rows)
  save(
    out / "measurements.json",
    dict(
      manifest=sha(folder / "manifest.json"),
      signatures=signatures,
      tau_ms=tau,
      level=dest.name,
      counts=counts,
      cases=len(cases),
      clock_hz=200,
      scorer=sha(Path(__file__)),
    ),
  )
  print(out, counts, flush=True)
