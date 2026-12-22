"""Within-family response comparisons and C6 causal order at f64 and f32 precision."""

import multiprocessing as mp
import sys
from collections import defaultdict
from itertools import combinations
from time import monotonic

import numpy as np
from benchmark_v1.behavior import diff, first, mean, rms
from benchmark_v1.common import norm, save, sha, table
from benchmark_v1.delay import interp
from p01.features import encode

from .base import HANDS, N, caltime, cases_of, stage, target
from .records import load, pre, read_wave
from .slices import path


def largest(a, b):
  return abs(a - b).reshape(len(a), -1).max(1)


def axes(w, m):
  return np.broadcast_to(w[m], (len(w[m]), 16, *w[m].shape[2:]))


def comparison(c, i):
  p = target(c).poses[:, :2]
  w = read_wave(c)
  x = load(path(c["batch_id"], "native", i // 60) / "support.npz.zst")
  own = x["own"][i % 60]
  y = w["body_state"][:, 38:52].reshape(-1, 2, 7).astype("f8")
  n = min(len(y) - 30, N)
  return dict(c=c, p=p, w=w, own=own, y=interp(y, n, caltime()), encoded=encode(p))


def c6(a, b, tables):
  u, v = a["w"], b["w"]
  p, q = a["p"], b["p"]
  n = min(len(u["axis"]), len(v["axis"]), N)
  # Each causal window first differs when its newest visible packet does.
  # Compute the maximum across all nine packet rows, including the repeated startup.
  f = a["c"]["family_id"]
  channels = {}

  def track(key, x, y, threshold, unit, nine=False):
    x = x[:n].astype("f8")
    y = y[:n].astype("f8")
    d = largest(x, y)
    e = largest(x.astype("f4"), y.astype("f4"))
    if nine:
      d, e = (
        np.max(np.stack([np.r_[np.zeros(j), v[: n - j]] for j in range(9)]), axis=0)
        for v in (d, e)
      )
    channels[key] = (d, e, threshold, unit)

  track("source", p, q, 1e-6, "m / quaternion")
  track("preview", a["encoded"], b["encoded"], 1.0e-6, "m / 6D", True)
  count = min(u["reference_position"].shape[-1], v["reference_position"].shape[-1])
  valid = (
    np.arange(count)
    < np.minimum(axes(u, "reference_count")[:n], axes(v, "reference_count")[:n])[
      ..., None
    ]
  )
  stamp = [axes(w, "reference_stamp_ns")[:n, :, :count] for w in (u, v)]
  common = valid & (stamp[0] == stamp[1])
  ref_changed = (axes(u, "reference_count")[:n] != axes(v, "reference_count")[:n]).any(
    1
  ) | (valid & ~common).any((1, 2))
  for key, name, tol, unit in [
    ("ref", "reference_position", 1e-6, "rad"),
    ("ref_v", "reference_velocity", 1e-5, "rad/s"),
  ]:
    track(
      key, *[np.where(common, w[name][:n, :, :count], 0.0) for w in (u, v)], tol, unit
    )
  track("pre", pre(u), pre(v), 1e-6, "rad / rad/s / rad/s²")
  track(
    "feedback", u["body_state"][:, :38], v["body_state"][:, :38], 1e-6, "rad / rad/s"
  )
  track("raw", u["raw"], v["raw"], 1e-5, "rad/s²")
  track("adopted", u["receipt"][:, 3], v["receipt"][:, 3], 1e-5, "rad/s²")
  track("nominal", u["receipt"][:, :2], v["receipt"][:, :2], 1e-6, "rad / rad/s")
  for key, (d, e, tol, unit) in channels.items():
    tables["C6_order"].append(
      dict(
        family_id=f,
        channel=key,
        unit=unit,
        threshold=tol,
        numeric=first(d > 0),
        fp32=first(e > 0),
        visible=first(d > tol),
        visible32=first(e > tol),
        peak=float(d.max()),
      )
    )
  history = np.maximum(channels["pre"][0], channels["feedback"][0])
  same = np.maximum.accumulate(history) == 0
  seen = (channels["ref"][0] > 1.0e-6) | (channels["ref_v"][0] > 1.0e-5) | ref_changed
  target_change = channels["preview"][1] > 1e-6
  eligible = target_change & same & u["axis"][:n].all(1) & v["axis"][:n].all(1)
  ref_first = first(seen)
  state_first = first(~same)
  observed = first(channels["raw"][0] > 1e-5)
  onset = first(channels["source"][0] > 0)
  readiness = dict(
    source=onset,
    preview=first(target_change),
    reference=ref_first,
    request=observed,
    executed=first(channels["adopted"][0] > 1e-5),
    feedback=first(channels["feedback"][0] > 1e-6),
    history=state_first,
    pure_n=eligible.sum(),
    pure_visible=(eligible & seen).sum(),
    pure_response=(eligible & (channels["raw"][0] > 1.0e-5)).sum(),
    history_first=state_first is not None
    and (ref_first is None or state_first < ref_first),
  )
  tables["C6"].append(dict(family_id=f, kind=b["c"]["kind"], **readiness))
  for t in range(n):
    row = dict(
      family_id=f,
      t=t,
      pure=int(eligible[t]),
      same_history=int(same[t]),
      ref_shape_or_clock=int(ref_changed[t]),
      matched=int(a["own"][t] & b["own"][t]),
    )
    for name, (x, y, _, _) in channels.items():
      row[name] = x[t]
      row[name + "_32"] = y[t]
    tables["C6_ticks"].append(row)


def match(a, b, tables):
  c = a["c"]
  kind = c["pair"] or "G2"
  right = b["c"]
  n = min(len(a["y"]), len(b["y"]))
  if n < 2:
    return
  group = c["family_id"]
  onset = first(largest(a["encoded"], b["encoded"]) > 0)
  raw = largest(a["w"]["raw"][:n], b["w"]["raw"][:n])
  key = dict(
    family_id=group,
    pair=kind,
    id_a=c["id"],
    id_b=right["id"],
    task_a=c["kind"],
    task_b=right["kind"],
    initial_q=norm(np.array(c["q0"]) - right["q0"]),
    prefix=N if onset is None else onset,
    request_first=first(raw > 1e-5),
    observed_hand=c["hand"],
  )
  base = np.arange(n)
  i = base
  phase = base.astype(float)
  if kind == "C2":
    i = base[base >= 200]
    phase = 200 + (i - 200) / right["parameters"]["time_scale"]
  j = phase.round().astype(int)
  ok_a = a["own"][i]
  ok_b = b["own"][np.floor(phase).astype(int)] & b["own"][np.ceil(phase).astype(int)]
  ok = ok_a & ok_b
  active = (i >= 200) & (
    i < max(c["windows"]["active"][1], right["windows"]["active"][1])
  )
  for h, side in enumerate(HANDS):
    left = a["p"][i, h]
    right_ref = interp(b["p"][:, h], len(i), 5 * (phase - np.arange(len(i))))
    right_y = interp(b["y"][:, h], len(i), 5 * (phase - np.arange(len(i))))
    err_a = diff(a["y"][i, h], left)
    err_b = diff(right_y, right_ref)
    contrast = diff(right_ref, left)
    translation = contrast[0]
    raw_a = a["w"]["raw"][i]
    raw_b = b["w"]["raw"][j]
    app_a = a["w"]["receipt"][i, 3]
    app_b = b["w"]["receipt"][j, 3]
    usable = a["w"]["axis"][i] & b["w"]["axis"][j]
    for window, sel in [("whole", np.ones(len(i), bool)), ("active", active)]:
      common = sel & ok
      acts = usable & sel[:, None]
      row = dict(
        key,
        window=window,
        hand=side,
        n_a=(sel & ok_a).sum(),
        n_b=(sel & ok_b).sum(),
        n=common.sum(),
        axes=acts.sum(),
        phase_samples=sel.sum(),
        raw_rms=rms((raw_a - raw_b)[acts]),
        adopted_rms=rms((app_a - app_b)[acts]),
        position_contrast=mean(norm(translation[sel])),
        orientation_contrast=mean(norm(contrast[1][sel])),
        position_shape_residual=mean(norm((translation - translation[0])[sel])),
        initial_mm=norm(translation[0]),
        initial_deg=norm(contrast[1][0]),
      )
      for k, name in enumerate(["M2", "M3"]):
        x = norm(err_a[k][common])
        y = norm(err_b[k][common])
        row.update(
          {
            name + "_a": mean(x),
            name + "_b": mean(y),
            name + "_difference": mean(y - x),
          }
        )
      tables["matched"].append(row)
  if kind == "C6":
    c6(a, b, tables)


def families(task):
  key, i, fs = task
  directory = stage(key) / "statistics/pairs" / f"{i:04}"
  if (directory / "done.json").exists():
    return i
  tables = defaultdict(list)
  for values in fs:
    seq = [comparison(c, index) for index, c in values]
    for x, y in combinations(seq, 2):
      match(x, y, tables)
  hashes = {}
  for name, items in tables.items():
    f = directory / (name + ".csv.gz")
    table(f, items)
    hashes[f.name] = sha(f)
  save(
    directory / "done.json",
    dict(ids=[s[0][1]["family_id"] for s in fs], digests=hashes),
  )
  return i


def main(key, workers):
  start = monotonic()
  fam = defaultdict(list)
  for i, c in enumerate(cases_of(key)):
    if c["group"] != "G1":
      fam[c["family_id"]].append((i, c))
  groups = list(fam.values())
  with mp.get_context("fork").Pool(workers) as pool:
    for i in pool.imap_unordered(
      families, [(key, j // 10, groups[j : j + 10]) for j in range(0, len(groups), 10)]
    ):
      print("PAIRS", i, round(monotonic() - start, 1))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
