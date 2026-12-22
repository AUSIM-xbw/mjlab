"""Sparse occupied cells. Never form a Cartesian product of two arm samples."""

from functools import lru_cache

import numpy as np
from benchmark_v1.common import load, norm, read

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_teleop.posture import arm_angles

from .base import HANDS, ROOT, N
from .signals import freq, pad, phase, strata
from .space import pose_bins


def config(q):
  yaw, pitch = q[:, 0], q[:, 1]
  e, conf = arm_angles(q)
  b = readbank()
  margin = np.minimum(q - b["lower"], b["upper"] - q).min(1)
  y = np.floor(yaw / 0.15).astype(int)
  p = np.searchsorted([0, 0.025, 0.1, 0.2, 0.4, 0.6, 0.8], pitch, side="right")
  arm = np.where(conf > 0.1, np.floor((e + np.pi) / (np.pi / 6)), -1).astype(int)
  return (
    y,
    p,
    arm,
    np.searchsorted([0, 0.01, 0.025, 0.05, 0.1, 0.2], margin, side="right"),
  )


@lru_cache
def readbank():
  return read(ROOT / "bank.json")


def joint(x):
  return np.minimum(40, np.floor(norm(x[:, 0, :3] - x[:, 1, :3]) / 0.05)).astype(int)


def sparse(keys, arrays):
  # Preserve joint frequencies. Rows contain 1 to 5 integer coordinates.
  a = np.column_stack(keys)
  _, ix, back = np.unique(a, axis=0, return_index=True, return_inverse=True)
  rows = np.column_stack([a[ix], ix] + [np.bincount(back, weights=z) for z in arrays])
  return rows.tolist()


def shape_codes(pose, cfg, distance, v, role, task):
  y, p, arm, g = cfg
  x, b, z, axis, twist = pose.T

  fields = {
    "XY": [x, b],
    "XZ": [x, z],
    "YZ": [b, z],
    "voxel": [x, b, z],
    "pose": [x, b, z, axis, twist],
    "orientation": [axis, twist],
    "waist": [y, p],
    "elbow": [arm],
    "clearance": [g],
    "separation": [distance],
  }
  if v is not None:
    fields.update(
      speed=[v[:, 0]],
      spin=[v[:, 1]],
      speed_spin=[v[:, 0], v[:, 1]],
      space_speed=[x, b, z, v[:, 0]],
      role_speed=[np.full(len(x), role), v[:, 0]],
      waist_held=[y, p, np.full(len(x), 1 - role)],
      configuration_task=[y, p, arm, np.full(len(x), task)],
    )
  return fields


def histograms(fields, masks, hand, group):
  # Bin once, apply all nested denominators to the same position keys.
  bins = []
  for name, coords in fields.items():
    a = np.column_stack(coords)
    keys, inv = np.unique(a, axis=0, return_inverse=True)
    for layer, m in masks.items():
      counts = np.bincount(inv[m], minlength=len(keys))
      ix = np.flatnonzero(counts)
      bins.append(
        [group, hand, layer, name, np.column_stack((keys[ix], counts[ix])).tolist()]
      )
  return bins


def library():
  b = load(ROOT / "configs.npz")
  y, p, arm, g = config(b["q"][:, AXES])
  sep = joint(b["pose"])
  hist = []
  dots = {}
  for h, hand in enumerate(HANDS):
    pose = b["key"][:, h]
    fields = shape_codes(pose, (y, p, arm[:, h], g), sep, None, 0, 0)
    hist.extend(
      histograms(
        fields, dict(library=np.ones(len(p), bool), extreme=b["extreme"]), hand, "bank"
      )
    )
    dots[hand] = sparse(pose.T, [np.ones(len(p))])
  return hist, dots


def describe(c, key, h, p, fk, fb, flags, w, err, tab, meta):
  hand = HANDS[h]
  planned = p[:, h]
  n = len(fb)
  measured = fk[:n, h]
  own = pad(flags["eligible"])
  actual = pad(np.ones(n, bool))
  rec = pad(flags["received"])
  full = pad(flags["full_label"])
  any_label = pad(w["valid"][:n].any(1))
  fault = pad(flags["failure"])
  total = np.ones(N, bool)
  aligned = np.zeros(N)
  aligned[: len(err)] = err[:, 0]
  v, vb = strata(planned)
  angle_rate = np.nan_to_num(v[:, 1])
  speed = np.nan_to_num(v[:, 0])
  moving = int(h in c["moving"])
  a = c["parameters"]
  rate = freq(c, h)
  hz = "chirp" if a.get("sweep") and moving else "multi" if c["suite"] == "D2" else rate
  base = np.broadcast_to(np.array(c["q0"])[AXES], (N, 16))
  source = "initial"
  if c["suite"] == "D2":
    base = load(ROOT / c["witness"])["q"][:, AXES]
    source = "fk_witness"
  y, pi, arm, g = config(base)
  s = int(np.sign(planned[0, 1]) == (2 * h - 1))
  name = f"{y[0]}/{pi[0]}/{arm[0, h]}"
  card = dict(key, hz=hz, configuration=name, cross_midline=s, config_source=source)
  phaseid = phase(c)
  cuts = np.r_[
    0,
    1
    + np.flatnonzero((phaseid[:-1] != phaseid[1:]) | (np.diff(vb, axis=0) != 0).any(1)),
    N,
  ]
  masks = dict(
    executed=actual,
    received=rec,
    eligible=own,
    all_label=full,
    partial_label=any_label & ~full,
    empty_label=actual & ~any_label,
    terminal=fault,
    unscored=actual & ~own,
  )
  joint_bins = {}
  for i, j in zip(cuts[:-1], cuts[1:], strict=True):
    token = (phaseid[i], *vb[i])
    part = joint_bins.setdefault(
      token,
      dict(
        card,
        phase=token[0],
        speed_bin=token[1],
        spin_bin=token[2],
        segments=0,
        longest=0,
        planned=0,
        planned_s=0.0,
        complete=int(meta["complete"]),
        early=int(not meta["complete"]),
        failed_case=int(bool(meta["reason"])),
        peak_speed=0.0,
        peak_spin=0.0,
        **dict.fromkeys(masks, 0),
      ),
    )
    part["segments"] += 1
    part["longest"] = max(part["longest"], int(j - i))
    part["planned"] += int(j - i)
    part["planned_s"] = part["planned"] / 200
    part["peak_speed"] = max(part["peak_speed"], speed[i:j].max())
    part["peak_spin"] = max(part["peak_spin"], angle_rate[i:j].max())
    for label, mask in masks.items():
      part[label] += int(mask[i:j].sum())
  tab["coverage"].extend(joint_bins.values())
  task = sorted(set(r["kind"] for r in cases_list())).index(c["kind"])
  pose = pose_bins(planned)
  group = c["suite"] + "_" + c["difficulty"]
  fields = shape_codes(pose, (y, pi, arm[:, h], g), joint(p), vb, moving, task)
  tab["bins"].extend(
    histograms(
      fields, dict(candidate=total, received=rec, supervised=full), hand, group
    )
  )
  good = np.isfinite(fb).all(1) & np.isfinite(measured).all(1)
  if good.any():
    y1, p1, a1, g1 = config(fb[good])
    real = pose_bins(measured[good])
    _, v1 = strata(measured[good])
    fields = shape_codes(
      real, (y1, p1, a1[:, h], g1), joint(fk[:n][good]), v1, moving, task
    )
    tab["bins"].extend(
      histograms(fields, dict(actual=np.ones(len(real), bool)), hand, group)
    )
    # Sparse per-case aggregates for interactive filtering, never duplicate waveforms.
    reached = sparse(real.T, [np.ones(len(real))])
    ticks = np.flatnonzero(good)
    for cell in reached:
      cell[5] = int(ticks[int(cell[5])])
  else:
    reached = []
  hits = sparse(pose.T, [total, rec, full, own, aligned * own])
  tab["dots"].append(
    dict(
      card,
      points=hits,
      actual=reached,
      speed=np.bincount(vb[:, 0] + 1, minlength=9),
      spin=np.bincount(vb[:, 1] + 1, minlength=8),
      limits=g.min(),
      received=rec.sum(),
      eligible=own.sum(),
      supervised=full.sum(),
      completed=meta["complete"],
      reason=meta["reason"],
      contact=flags["contact"].sum(),
      correction=flags["ordinary"].sum(),
      ik_failed=flags["no_solution"].sum(),
      brake=flags["braking"].sum(),
      bypass=flags["bypass"].sum(),
      peak_speed=speed.max(),
    )
  )


@lru_cache
def cases_list():
  return read(ROOT / "manifest.json")["cases"]
