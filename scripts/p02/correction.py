"""Differential diagnostics against the paired zero branch on the physical timeline."""

from collections import defaultdict

import numpy as np
from benchmark_v1.behavior import diff, first, rms, spans
from benchmark_v1.common import norm, read

from .base import HANDS, OUT, cases_of, target
from .calibrate import check, grade, relative
from .evaluation import validity
from .measures import Measures
from .records import branch, load, read_wave
from .slices import dump, path

PHASES = ["pre", "deviated", "stable", "escaped", "unknown"]
SLICES = [(0, 10), (10, 40), (40, 100), (100, 200)]
PARENTS = {}
CFG = {}


def prepare(batch):
  PARENTS.update({c["id"]: c for c in cases_of(batch)})
  CFG.update(read(OUT / "recovery/severity.json"))


def ms(i):
  return int(i) * 5 if i is not None else None


def settle(net, d, hand, early):
  # Endpoint at t=1000 ms participates in stability only. No action is queried there.
  p = net["mm"][:, hand].reshape(len(net["mm"]), -1)
  r = net["deg"][:, hand].reshape(len(net["deg"]), -1)
  y = np.stack([p, r], axis=-1)
  noise = np.array([CFG["noise"]["mm"], CFG["noise"]["deg"]])
  peak = y[d : d + 21].max(0)
  pk = y[d : d + 21].argmax(0)
  toler = np.maximum(0.10 * peak, noise)
  active = peak > noise
  peak_i = int(np.where(active, pk, 0).max())
  i = first((y > noise).any((1, 2)))
  sample = y[d : d + 201]
  good = (sample <= toler).all((1, 2))
  good[:peak_i] = False
  enter = first(good)
  blocks = spans(good, 20)
  stable = blocks[0][0] if blocks else None
  confirmed = stable + 19 if stable is not None else None
  out = blocks[0][1] if blocks and blocks[0][1] < len(good) else None
  status = (
    "early"
    if early
    else "short"
    if len(sample) < 201
    else "none"
    if not active.any()
    else "unrecovered"
    if stable is None
    else "escaped"
    if out is not None
    else "stable"
  )
  phase = np.full(200, 4, "u1")
  if active.any() and i is not None:
    ix = np.arange(min(200, len(good)))
    phase[ix] = np.where(ix + d < i, 0, 1)
    if confirmed is not None:
      phase[ix[ix >= confirmed]] = 2
      if out is not None:
        phase[ix[ix >= out]] = 3
  if status == "none":
    enter = stable = confirmed = out = None
  info = dict(
    status=status,
    first_ms=ms(enter),
    stable_ms=ms(stable),
    confirmed_ms=ms(confirmed),
    escape_ms=ms(out),
    onset_ms=ms(i - d) if i is not None else None,
    peak_mm=peak[:, 0].max(),
    peak_deg=peak[:, 1].max(),
    peak_mm_ms=ms(int(pk[np.argmax(peak[:, 0]), 0])),
    peak_deg_ms=ms(int(pk[np.argmax(peak[:, 1]), 1])),
    tol_mm=toler[:, 0].max(),
    tol_deg=toler[:, 1].max(),
    end_mm=sample[-1, :, 0].max(),
    end_deg=sample[-1, :, 1].max(),
  )
  for j, ch in enumerate(["mm", "deg"]):
    v = sample[:, :, j].max(1)
    at = int(np.argmax(v[:21]))
    info[ch + "_decay"] = float(v[-1] / v[at]) if v[at] > noise[j] else None
    info[ch + "_later_excess"] = max(0, float(v[at:].max() - v[at]))
    info[ch + "_whole_peak"] = v.max()
  for field in ("pos", "ang"):
    trace = net[field][d:, hand].reshape(len(sample), -1, 3)
    peak_flat = norm(trace[:21])
    t, h = np.unravel_index(peak_flat.argmax(), peak_flat.shape)
    v = trace[t, h]
    info[field + "_opposite_peak"] = max(
      0, float(-(trace[t:, h] @ (v / max(norm(v), 1e-12))).min())
    )
  return info, phase


def sync(s, p):
  n = min(len(s), len(p))
  e = diff(s[:n, 38:52].astype("f8").reshape(-1, 7), p[:n].reshape(-1, 7))
  return np.stack([norm(q).reshape(n, 2) for q in e], -1)


def one(a, meta, c, p, base, z, w, sign, tables, measures):
  d = a["length"]
  k = a["k"]
  vals = relative(w, z)
  nr = len(w["receipt"])
  total = min(len(z["receipt"]), nr)
  n = max(0, total - d)
  key = dict(id=a["id"], sign=sign)
  v = validity(w, slice(d, None))
  tables["validity"].append(dict(key, **v))
  header = dict(
    key,
    part=a["part"],
    prior=a["prior"],
    kind=c["kind"],
    group=c["group"],
    suite=c["suite"],
    k=k,
    length=d,
    parent=c["id"],
    family_id=c["family_id"],
    event=a["event"],
    r=a["r"],
    physical=nr,
    paired=n,
    valid=v["valid"],
    reason=meta["results"][sign]["reason"],
  )
  trace = np.full((221, 17), np.nan, dtype="f4")
  phase = np.full(200, 4, "u1")
  if not n:
    tables["branches"].append(dict(header, status="short", grade="unknown"))
    return trace, phase
  lost = (
    nr < d + 200 or bool(header["reason"]) or bool(meta["results"]["zero"]["reason"])
  )
  state = w["body_state"]
  errors = sync(state, p[k:])
  threshold = CFG["noise"]
  active = w["axis"].any(1)
  previous = np.vstack([base["receipt"][k - 1, 3], w["receipt"][:-1, 3]])
  delta = w["raw"] - previous
  nom = np.vstack([base["receipt"][k - 1, 0], w["receipt"][:-1, 0]])
  qdiff = abs(vals["q"]).max(1)
  vdiff = abs(vals["v"]).max(1)
  state_diff = (qdiff[:-1] > threshold["q"]) | (vdiff[:-1] > threshold["v"])
  action_diff = abs(vals["raw"]).max(1) > threshold["raw"]
  holds = []
  for h in (0, 1, slice(None)):
    both = isinstance(h, slice)
    info, ph = settle(vals, d, h, lost)
    if both:
      phase = ph
      header.update(info)
      continue
    hold = h not in c["moving"]
    if hold:
      holds.append(info["peak_mm"])
    tables["stability"].append(dict(key, hand=HANDS[h], hold=hold, **info))
  tier, position, orientation = grade([header["peak_mm"], header["peak_deg"]], CFG)
  measures.observe(
    w, ["all", a["part"], tier, c["kind"], c["suite"], c["group"]], nom, True
  )
  head = slice(d, min(nr, d + 200))
  override = (w["flags"] != 0).any(1)
  header.update(
    grade=tier,
    position_grade=position,
    orientation_grade=orientation,
    hold_peak=max(holds, default=None),
    drive_clip=(abs(w["drive"][:d]) > 120).any(1).sum(),
    inject_modified=override[:d].sum(),
    static_free=(abs(w["drive"][:d]) <= 120).all(1).sum(),
    swallowed=bool(abs(vals["applied"][:d]).max() <= threshold["applied"]),
    unchanged=bool(qdiff.max() <= threshold["q"] and vdiff.max() <= threshold["v"]),
    modified=override[head].sum(),
    protection=(w["flags"][head] == 2).any(1).sum(),
    bypass=w["bypass"][head].sum(),
    peak_applied=abs(vals["applied"][:d]).max(),
    driver_rms=rms(w["drive"][:d] - w["raw"][:d]),
    q_peak=qdiff[d : d + 21].max(),
    v_peak=vdiff[d : d + 21].max(),
    target_mm=errors[head, :, 0].mean(),
    target_deg=errors[head, :, 1].mean(),
    request_rms=rms(vals["raw"][d:]),
    copy_rms=rms(delta[head]),
    q_changed=state_diff[d:].sum(),
    both_changed=(state_diff & action_diff)[d:].sum(),
    zero_difference=(~action_diff[d:]).sum(),
  )
  for ch in ["cmd", "q", "v", "raw", "applied"]:
    j = d - int(ch in ("cmd", "raw", "applied"))
    y = abs(vals[ch][j : j + 21]).max(1)
    header.update(
      {ch + "_end": y[0], ch + "_peak": y.max(), ch + "_peak_ms": ms(int(y.argmax()))}
    )
  for j, name in enumerate(PHASES):
    header[name + "_ticks"] = int((phase[:n] == j).sum())
    header[name + "_valid"] = int(((phase[:n] == j) & active[d:total]).sum())
  tables["branches"].append(header)
  for j in range(16):
    tables["injection"].append(
      dict(
        key,
        axis=j,
        direction=a["direction"][j],
        injected_peak=abs(w["drive"][:d, j] - w["raw"][:d, j]).max(),
        adopted_peak=abs(vals["applied"][:d, j]).max(),
        flags=(w["flags"][:d, j] != 0).sum(),
        state_peak=abs(vals["q"][d : d + 21, j]).max(),
      )
    )
  for t in [0, 10, 20, 40, 100, 200]:
    if t > n:
      continue
    i = d + t
    j = min(i, total - 1)
    for h in (0, 1):
      tables["instants"].append(
        dict(
          key,
          t_ms=ms(t),
          last_decision_ms=ms(j - d),
          hand=HANDS[h],
          mm=vals["mm"][i, h],
          deg=vals["deg"][i, h],
          q=qdiff[i],
          v=vdiff[i],
          qcmd=abs(vals["cmd"][i - 1]).max(),
          request=rms(vals["raw"][j]),
          applied=rms(vals["applied"][i - 1]),
          sync_mm=errors[i, h, 0],
          sync_deg=errors[i, h, 1],
        )
      )
  blocks = [(name, phase[:n] == i) for i, name in enumerate(PHASES)]
  blocks.extend(
    (f"{lo * 5}-{hi * 5}", (np.arange(n) >= lo) & (np.arange(n) < hi))
    for lo, hi in SLICES
  )
  for label, mask in blocks:
    ix = d + np.flatnonzero(mask)
    good = ix[active[ix]]
    matched = w["axis"][ix] & z["valid"][ix]
    tables["phases"].append(
      dict(
        key,
        stage=label,
        ticks=len(ix),
        valid=len(good),
        axes=w["axis"][ix].sum(),
        state_changed=state_diff[good].sum(),
        action_changed=action_diff[good].sum(),
        both_changed=(state_diff[good] & action_diff[good]).sum(),
        matched_axes=matched.sum(),
        request_rms=rms(vals["raw"][ix][matched]),
        copy_rms=rms(delta[ix][w["axis"][ix]]),
      )
    )
  trace[: total + 1, :8] = np.c_[
    vals["mm"], vals["deg"], errors[: total + 1].reshape(total + 1, 4)
  ]
  trace[: total + 1, 8:10] = np.c_[qdiff, vdiff]
  trace[:total, 10:] = np.c_[
    abs(vals["cmd"]).max(1),
    abs(vals["raw"]).max(1),
    abs(vals["applied"]).max(1),
    abs(delta[:total]).max(1),
    override[:total],
    state_diff,
    action_diff,
  ]
  return trace, phase


def recovery_slice(task):
  batch, index, items = task
  d = path(batch, "forks", index)
  tables = defaultdict(list)
  measures = Measures()
  traces = []
  phases = []
  ids = []
  for _, a in items:
    c = PARENTS[a["parent"]]
    base = read_wave(c, ["receipt", "body_state", "raw"])
    p = target(c).poses[:, :2]
    path_a = branch(a)
    meta = read(path_a.with_suffix(".json"))
    packed = load(path_a, check=True)
    z = check(packed, a, "zero")
    k = a["k"]
    nr = len(z["receipt"])
    original = {
      key: value[k : k + nr + int(key == "body_state")] for key, value in base.items()
    }
    baseline = relative(z, original)
    tables["zero"].append(
      dict(
        id=a["id"],
        ticks=nr,
        mm_peak=baseline["mm"].max(),
        deg_peak=baseline["deg"].max(),
        q_peak=abs(baseline["q"]).max(),
        raw_rms=rms(baseline["raw"]),
        applied_rms=rms(baseline["applied"]),
        reason=meta["results"]["zero"]["reason"],
      )
    )
    tables["anchors"].append(
      dict(
        a,
        path=path_a,
        sha256=meta["sha256"],
        bytes=meta["bytes"],
        prefix=max(meta["prefix"].values()),
      )
    )
    if meta.get("repeat"):
      base = read_wave(dict(c, repeat=True), ["receipt"])
    for sign in ("plus", "minus"):
      w = check(packed, a, sign)
      tr, ph = one(a, meta, c, p, base, z, w, sign, tables, measures)
      traces.append(tr)
      phases.append(ph)
    ids.append(a["id"])
  dump(
    d,
    tables,
    dict(deltas=dict(trace=np.stack(traces), phase=np.stack(phases))),
    measures,
    ids,
  )
  return index
