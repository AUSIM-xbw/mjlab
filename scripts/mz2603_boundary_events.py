"""Extract directed natural boundary visits and their actual correction/release history."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from mz2603_boundary_recovery import JOINTS, read, runs, save, val_sources

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
)
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

J = np.array([JOINT_NAMES.index(name) for name in JOINTS])
Q = AXES[J]
FIELDS = (
  "reference_q",
  "reference_v",
  "command_q",
  "command_v",
  "measured_q",
  "measured_v",
  "raw_a",
  "selected_a",
  "applied_a",
  "teacher_a",
  "label_valid",
  "contact_mm",
)


def trace_arrays(path, start=0):
  """Only node zero, exactly stamped at playback; unavailable reference is NaN."""
  batches = []
  for shard in sorted(path.glob("trace_*.npz")):
    with np.load(shard) as z:
      decision = z["decision_ns"]
      keep = decision >= start * CONTROL_NS
      if not keep.any():
        continue
      t = decision[keep]
      stamps = z["reference_stamp_ns"][keep][:, J]
      counts = z["reference_count"][keep][:, J]
      ok = (stamps == t[:, None, None] - PLAYBACK_NS) & (
        np.arange(stamps.shape[-1]) < counts[:, :, None]
      )
      ids = ok.argmax(2)[:, :, None]

      def node(key, keep=keep, ids=ids, ok=ok):
        v = np.take_along_axis(z[key][keep][:, J], ids, axis=2)[:, :, 0]
        return np.where(ok.any(2), v, np.nan)

      state = z["body_state_next"][keep]
      cmd = z["body_cmd"][keep][:, J]
      label = z["acceleration"][keep][:, J]
      raw = (
        z["student_acceleration"][keep][:, J] if "student_acceleration" in z else label
      )
      batches.append(
        np.stack(
          (
            node("reference_position"),
            node("reference_velocity"),
            cmd[:, :, 0],
            cmd[:, :, 1],
            state[:, Q],
            state[:, 19 + Q],
            raw,
            z["selected_acceleration"][keep][:, J],
            z["applied_acceleration"][keep][:, J],
            label,
            z["label_valid"][keep][:, J],
            np.broadcast_to(z["contact_penetration_mm"][keep, None], (len(t), len(J))),
          ),
          axis=-1,
        )
      )
  return np.concatenate(batches)


def available_sources(stage, include_validation):
  old = stage.parent / "stage1_stage2"
  manifest = old / "training/frozen_training_split.json"
  frozen = read(manifest)
  train = {
    str((manifest.parent / p).resolve()): i
    for p, i in zip(frozen["train"], frozen["groups"]["train"], strict=True)
  }
  sources = []
  for p, k in train.items():
    sources.append(("BC", int(k), Path(p), 0))
  for n in range(1, 9):
    r = old / "dagger" if n == 1 else stage / f"round{n}"
    for file in read(r / "quality_files.json")["quality_files"]:
      q = Path(file)
      for ep in read(q)["usable_episodes"]:
        p = q.parent / ep
        m = read(p / "meta.json")
        sources.append(
          (
            f"DAgger_R{n}",
            int(train[str(Path(m["bc_parent"]).resolve())]),
            p,
            int(m["student_start_tick"]),
          )
        )
  if include_validation:
    root = stage / "root_cause"
    for k in sorted(val_sources(stage / "evaluation")):
      dirs = [root / "oracle/B0" / str(k), root / "boundary/validation" / str(k)]
      p = next(
        p
        for p in dirs
        if (p / "meta.json").exists() and read(p / "meta.json")["result"] == "complete"
      )
      sources.append(("R8_Validation", k, p, 0))
  return sources


def thresholds(sources, workers):
  def get(src):
    all_a = []
    for p in sorted(src[2].glob("trace_*.npz")):
      with np.load(p) as z:
        all_a.append(
          np.where(z["label_valid"][:, J], abs(z["acceleration"][:, J]), np.nan).astype(
            np.float32
          )
        )
    return np.concatenate(all_a)

  with ThreadPoolExecutor(workers) as pool:
    x = np.concatenate(list(pool.map(get, [s for s in sources if s[0] == "BC"])))
  return np.nanpercentile(x, 90, axis=0)


def natural_events(q, side, bound):
  directed = side * (q - bound)
  near = runs(directed >= -0.03)
  if not len(near):
    return
  inner = np.flatnonzero(directed <= -0.06)
  i = 0
  while i < len(near):
    a, b = near[i]
    ix = np.searchsorted(inner, b)
    release = int(inner[ix]) if ix < len(inner) else None
    end = release if release is not None else len(q)
    j = np.searchsorted(near[:, 0], end, side="left")
    holds = near[i:j][np.diff(near[i:j], axis=1)[:, 0] >= 10]
    hold = int(holds[0, 0] + 9) if len(holds) else None
    yield int(a), int(end), release, hold
    i = j


def add_event(
  t, axis, side, bound, threshold, region, meta, severe, events, anchors, waves
):
  a, end, release, hold = region
  if end <= a:
    return
  m = t[:, axis]
  seg = m[a:end]
  vref = seg[:, 1]
  gap = side * (seg[:, 2] - seg[:, 4])
  over = side * (seg[:, 2] - bound)
  sv = severe[a:end, axis]
  sids = np.flatnonzero(sv)
  inward = np.flatnonzero(np.isfinite(vref) & (side * vref < -0.02))
  ri = int(a + inward[0]) if len(inward) else None
  outward = np.flatnonzero((side * seg[:, 3] > 0.02) & (gap > 0))
  oi = int(a + outward[0]) if len(outward) else None
  valid = seg[:, 10].astype(bool)
  large = valid & (side * seg[:, 9] <= -threshold)
  wrong = side * seg[:, 8] >= 0
  weak = (~wrong) & (np.abs(seg[:, 8]) < 0.5 * np.abs(seg[:, 9]))
  raw = side * seg[:, 6]
  j = JOINTS[axis]
  requested_in_currently_outward = large & (side * seg[:, 3] > 0.02)
  at_edge = side * (seg[:, 4] - bound) >= -0.03
  severity = (
    "severe" if sids.size else "gap_gt_0p05" if gap.max() > 0.05 else "gap_le_0p05"
  )
  points = [a, hold, ri, oi, int(a + sids[0]) if len(sids) else None, release]
  first = len(anchors)
  for k in points:
    anchors.append(
      m[k].copy() if k is not None else np.full(len(FIELDS), np.nan, dtype=np.float32)
    )
  if len(sids) or meta[0] == "R8_Validation":
    p = max(0, a - 20)
    n = min(len(m), end + 21)
    off = sum(map(len, waves))
    waves.append(m[p:n])
    full = [off, n - p, p + meta[3]]
  else:
    full = None
  events.append(
    dict(
      axis=j,
      side=side,
      begin=a + meta[3],
      end_exclusive=end + meta[3],
      hold=hold is not None,
      released=release is not None,
      release_after_ms=(end - a) * 5 if release is not None else None,
      reference_inward_tick=ri + meta[3] if ri is not None else None,
      outward_tick=oi + meta[3] if oi is not None else None,
      reference_to_release_ms=(end - ri) * 5
      if ri is not None and release is not None
      else None,
      command_still_outward_after_reference_ticks=int(
        ((side * seg[inward[0] :, 3] > 0.02) & (gap[inward[0] :] > 0)).sum()
      )
      if len(inward)
      else 0,
      nominal_overrun_max=float(max(0, over.max())),
      directed_gap_max=float(gap.max()),
      severity=severity,
      severe_ticks=int(sv.sum()),
      contact_ticks=int((seg[:, 11] > 0).sum()),
      max_contact_mm=float(seg[:, 11].max()),
      ticks=end - a,
      stationary_near_ticks=int((at_edge & (np.abs(seg[:, 5]) <= 0.05)).sum()),
      moving_near_ticks=int((at_edge & (np.abs(seg[:, 5]) > 0.05)).sum()),
      reference_already_inward_at_approach=bool(
        np.isfinite(vref[0]) and side * vref[0] < -0.02
      ),
      large_inward_while_nominal_outward_ticks=int(
        requested_in_currently_outward.sum()
      ),
      large_inward_while_nominal_outward_wrong_applied=int(
        (requested_in_currently_outward & wrong).sum()
      ),
      large_inward_while_nominal_outward_weak_applied=int(
        (requested_in_currently_outward & weak).sum()
      ),
      reference_position_at_least_0p03_inward_of_command_ticks=int(
        (side * (seg[:, 2] - seg[:, 0]) >= 0.03).sum()
      ),
      reference_position_at_least_0p06_inside_physical_edge_ticks=int(
        (side * (bound - seg[:, 0]) >= 0.06).sum()
      ),
      stationary_reference_already_inside_edge_ticks=int(
        ((np.abs(vref) <= 0.02) & (side * (bound - seg[:, 0]) >= 0.06)).sum()
      ),
      valid_reference_ticks=int(np.isfinite(vref).sum()),
      inward_reference_ticks=len(inward),
      large_inward_teacher_ticks=int(large.sum()),
      absolute10_inward_teacher_ticks=int((valid & (side * seg[:, 9] <= -10)).sum()),
      absolute10_inward_applied_wrong=int(
        (valid & (side * seg[:, 9] <= -10) & wrong).sum()
      ),
      absolute10_inward_applied_weak=int(
        (valid & (side * seg[:, 9] <= -10) & weak).sum()
      ),
      large_inward_applied_wrong=int((large & wrong).sum()),
      large_inward_applied_weak=int((large & weak).sum()),
      large_inward_raw_wrong=int((large & (raw >= 0)).sum()),
      large_inward_raw_weak=int(
        (large & (raw < 0) & (np.abs(raw) < 0.5 * np.abs(seg[:, 9]))).sum()
      ),
      large_inward_teacher_abs_sum=float(abs(seg[large, 9]).sum(dtype=np.float64)),
      large_inward_applied_abs_sum=float(abs(seg[large, 8]).sum(dtype=np.float64)),
      large_inward_action_dot=float(
        (seg[large, 8].astype(float) * seg[large, 9]).sum()
      ),
      large_inward_teacher_energy=float(np.square(seg[large, 9], dtype=float).sum()),
      anchor_offset=first,
      anchor_ticks=[k + meta[3] if k is not None else None for k in points],
      private_wave_slice=full,
    )
  )


def process(task, *, root, rule, threshold):
  index, meta = task
  split, rid, path, start = meta
  dest = root / f"{index:05d}"
  done = dest / "events.json"
  if done.is_file() and read(done).get("catalog_version") == 4:
    return
  dest.mkdir(parents=True, exist_ok=True)
  t = trace_arrays(path, start)
  events = []
  anchors = []
  waves = []
  q = t[:, :, 2]
  v = t[:, :, 3]
  measured = t[:, :, 4]
  subset_rule = replace(rule, lower=rule.lower[J], upper=rule.upper[J])
  severe = subset_rule.sustained(subset_rule.axis_mask(q, v, measured))
  for axis, j in enumerate(J):
    for side, bound in ((-1, rule.lower[j]), (1, rule.upper[j])):
      for region in natural_events(measured[:, axis], side, bound):
        add_event(
          t,
          axis,
          side,
          bound,
          threshold[axis],
          region,
          meta,
          severe,
          events,
          anchors,
          waves,
        )
  if anchors:
    np.savez_compressed(
      dest / "measurements.npz",
      anchors=np.stack(anchors),
      waves=np.concatenate(waves) if waves else np.empty((0, len(FIELDS))),
    )
  save(
    done,
    dict(
      catalog_version=4,
      dataset=split,
      recording_id=rid,
      source_index=index,
      source_path=str(path),
      ticks=len(t),
      events=events,
    ),
  )


def run(args):
  stage = args.stage.resolve()
  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=True)
  include = args.part == "validation"
  sources = available_sources(stage, include)
  rule = DetachmentRule.from_config()
  th = out / "train_thresholds.json"
  if not th.exists():
    save(
      th,
      dict(
        criterion="Per-axis 90th percentile of |native teacher acceleration| on valid tracking axes across all frozen BC Train ticks, before Student or Validation reads.",
        joint_names=list(JOINTS),
        thresholds=thresholds(sources, args.workers).tolist(),
      ),
    )
  labels = read(th)["thresholds"]
  tasks = [
    (i, s) for i, s in enumerate(sources) if (s[0] == "R8_Validation") == include
  ]
  priv = out / "event_catalog"
  priv.mkdir(exist_ok=True)
  with ThreadPoolExecutor(args.workers) as pool:
    list(pool.map(partial(process, root=priv, rule=rule, threshold=labels), tasks))
  if include:
    recorded = val_sources(stage / "evaluation")
    rows = [
      compare_validation_rerun(rid, path, recorded[rid][1], rule)
      for _, (_, rid, path, _) in tasks
    ]
    n = sum(row["ticks"] for row in rows)

    def pooled(field):
      return float(np.sqrt(sum(row[field] ** 2 * row["ticks"] for row in rows) / n))

    save(
      out / "validation_parity.json",
      dict(
        recordings=rows,
        ticks=n,
        original_severe_ticks=sum(row["original_severe_ticks"] for row in rows),
        rerun_severe_ticks=sum(row["rerun_severe_ticks"] for row in rows),
        severe_endpoint_disagreements=sum(
          row["severe_endpoint_disagreements"] for row in rows
        ),
        pooled_q_rmse_rad=pooled("q_rmse_rad"),
        pooled_applied_acceleration_rmse=pooled("a_rmse_rad_s2"),
        max_abs_q_rad=max(row["q_max_rad"] for row in rows),
        rerun_contact_ticks=sum(row["contact_ticks"] for row in rows),
      ),
    )


def compare_validation_rerun(recording_id, trace, waveform, rule):
  """Audit independent R8 replay against each original full, frozen R8 recording."""
  shards = []
  for path in sorted(trace.glob("trace_*.npz")):
    with np.load(path) as z:
      shards.append(
        (
          z["body_state_next"],
          z["body_cmd"][..., :2],
          z["applied_acceleration"],
          z["contact_penetration_mm"],
        )
      )
  state, cmd, action, contact = [np.concatenate(v) for v in zip(*shards, strict=True)]
  with np.load(waveform) as z:
    original_state = z["student_state"]
    original_cmd = z["student_cmd"]
    original_action = z["student_applied_a"]

  def confirmed(command, actual):
    return rule.sustained(
      rule.axis_mask(command[..., 0], command[..., 1], actual[:, AXES])
    )

  old = confirmed(original_cmd, original_state)
  new = confirmed(cmd, state)
  if old.shape != new.shape:
    raise ValueError(f"Incomplete Validation diagnostic replay for {recording_id}")
  dq = state[:, AXES].astype(float) - original_state[:, AXES]
  dv = state[:, 19 + AXES].astype(float) - original_state[:, 19 + AXES]
  da = action.astype(float) - original_action
  return dict(
    recording_id=recording_id,
    ticks=len(state),
    original_severe_ticks=int(old.any(1).sum()),
    rerun_severe_ticks=int(new.any(1).sum()),
    original_axis_ticks=old.sum(0).tolist(),
    rerun_axis_ticks=new.sum(0).tolist(),
    severe_endpoint_disagreements=int((new.any(1) != old.any(1)).sum()),
    q_rmse_rad=float(np.sqrt(np.mean(dq**2))),
    q_max_rad=float(np.max(np.abs(dq))),
    v_rmse_rad_s=float(np.sqrt(np.mean(dv**2))),
    a_rmse_rad_s2=float(np.sqrt(np.mean(da**2))),
    max_contact_mm=float(contact.max()),
    contact_ticks=int((contact > 0).sum()),
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--part", choices=["training", "validation"], required=True)
  p.add_argument("--workers", type=int, default=4)
  run(p.parse_args())
