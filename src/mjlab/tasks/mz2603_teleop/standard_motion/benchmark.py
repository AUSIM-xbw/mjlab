"""Window-level evidence. Times refer to synthetic source ticks, not wall time."""

from itertools import combinations

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES

from ..b0 import ACTIVE
from .audit import operating
from .metrics import (
  MS,
  fit_delay,
  harmonic,
  holding,
  joint_window,
  norm,
  reversal,
  rms,
  rot,
  slow_move,
  stopping,
  tracking,
  velocity,
)

SIDES = ("left", "right")
GROUPS = {
  "waist": slice(0, 2),
  "left_arm": slice(2, 9),
  "right_arm": slice(9, 16),
  "all16": slice(0, 16),
}


def windows(spec, cfg):
  windows = {"case": (0, spec["samples"] - 1), **spec["windows"]}
  if spec["id"] == cfg["static_control"]:
    windows["control"] = (200, 760)
  turn = cfg["turn"]
  for k, center in enumerate(spec["parameters"].get("reversals", [])):
    windows[f"turn{k + 1}"] = (
      center - turn["before_ms"] // MS,
      center + turn["after_ms"] // MS,
    )
  return windows


def contributions(base, score, a, b):
  total = score["total"][a:b]
  info = dict(
    base,
    n=b - a,
    total_mean=total.mean(),
    total_sum=total.sum(),
    common_mean=score["common"][a:b].mean(),
    residual_mean=score["residual"][a:b].mean(),
    residual_max=abs(score["residual"][a:b]).max(),
  )
  for name, weight in ACTIVE.items():
    raw = score["unit"][name][a:b]
    part = score["weighted"][name][a:b]
    valid = score["masks"][name][a:b]
    yield dict(
      info,
      term=name,
      weight=weight,
      raw_mean=raw.mean(),
      weighted_mean=part.mean(),
      weighted_sum=part.sum(),
      valid_frames=int(valid.sum()),
      valid_mean=part[valid].mean() if valid.any() else None,
      trigger_rate=float(np.count_nonzero(part) / len(part)),
      availability="valid" if valid.any() else "no eligible frames",
    )


def measure_hand(spec, cfg, record, target, h, name, a, b):
  actual = record["fk"][:, h]
  ref = target[:, h]
  t = ref[a : b + 1]
  p = actual[a : b + 1]
  result = tracking(t, p, np.arange(a, b + 1))
  result.update(fit_delay(t, actual[a:], cfg["lag"]))
  events = []
  if np.ptp(t, axis=0).max() < 1e-10:
    result.update(holding(t, p))
  v, omega = velocity(p)
  result.update(
    speed_rms_mm_s=rms(norm(v)),
    angular_rms_deg_s=rms(omega),
    peak_speed_mm_s=norm(v).max(),
  )
  s = spec["scenario"]
  params = spec["parameters"]
  if name == "cruise" and h in spec["moving"]:
    slow, events = slow_move(t, p, cfg["stall"], a)
    result.update(slow)
  if s == "S03" and name == "cycles":

    def extract(x):
      if params["unit"] == "deg":
        return np.rad2deg((rot(x[:-1, 3:]) * rot(t[0, 3:]).inv()).as_rotvec()[:, 0])
      return 1000 * x[:-1, 0]

    result.update(
      harmonic(np.arange(b - a) * 0.005, extract(t), extract(p), params["hz"])
    )
    result["fit_unit"] = params["unit"]
    result["fit_n"] = b - a
  if name.startswith("turn"):
    center = params["reversals"][int(name[4:]) - 1]
    turn = reversal(ref, actual, center, a, b)
    result.update(turn)
    events.append(
      dict(
        event="reversal", start_ms=a * MS, end_ms=b * MS, center_ms=center * MS, **turn
      )
    )
  if (s == "S04" and name == "hold") or s == "S08" and name == "recovery":
    direction = t[0, :3] - (ref[0, :3] if s == "S04" else p[0, :3])
    stop, departures = stopping(t[0], p, direction, cfg["settle"])
    result.update(stop)
    events.append(
      dict(
        event="stop" if s == "S04" else "recover",
        start_ms=a * MS,
        end_ms=b * MS,
        **stop,
      )
    )
    for i, j in departures:
      events.append(dict(event="re_exit", start_ms=(a + i) * MS, end_ms=(a + j) * MS))
  for event in events:
    start, end = (
      event["start_ms"] // MS,
      (event["end_ms"] + event.get("follow_ms", 0)) // MS,
    )
    for flag in ("contact", "guard", "not_admitted", "state_limit", "command_limit"):
      event[flag] = int(record["flags"][flag][start:end].any())
  return result, events


def joints(record, group, a, b, cfg):
  axes = GROUPS[group]
  v, acc, j, bend = record["signals"]
  width = cfg["turn"]["short_ms"] // MS
  data = dict(
    velocity_rms_rad_s=rms(v[a:b, axes]),
    acceleration_rms_rad_s2=rms(acc[a:b, axes]),
    span_max_rad=np.ptp(record["q"][a : b + 1, axes], axis=0).max(),
  )
  for key, values, start in (("j5", j, max(1, a)), ("b30", bend, max(11, a))):
    stats = joint_window(values[start:b, axes], JOINT_NAMES[axes], start + 1, width)
    data.update({key + "_" + k: value for k, value in stats.items()})
  return data


def mean(rows, key):
  values = [row.get(key) for row in rows]
  return float(np.mean(values)) if values and None not in values else None


def summarize(spec, cfg, tag, record, by_window, common_coverage):
  s = spec["scenario"]
  key = cfg["primary_window"][s]
  primary = by_window[key]
  hands = [primary[SIDES[h]] for h in (spec["moving"] or [0, 1])]
  summary = dict(
    scenario=s,
    case=spec["id"],
    controller=tag,
    window=key,
    start_ms=primary["both"]["start_ms"],
    end_ms=primary["both"]["end_ms"],
    coverage=common_coverage,
    primary=cfg["primary"][s],
    case_sync_mm=by_window["case"]["both"]["sync_mm"],
    case_sync_deg=by_window["case"]["both"]["sync_deg"],
    case_sync50_mm=by_window["case"]["both"]["sync50_mm"],
    case_sync50_deg=by_window["case"]["both"]["sync50_deg"],
    case_lag_ms=mean([by_window["case"][SIDES[h]] for h in spec["moving"]], "lag_ms"),
    case_aligned_mm=mean(
      [by_window["case"][SIDES[h]] for h in spec["moving"]], "aligned_mm"
    ),
    case_aligned_deg=mean(
      [by_window["case"][SIDES[h]] for h in spec["moving"]], "aligned_deg"
    ),
    j5=primary["all16"]["j5_rms"],
    b30=primary["all16"]["b30_rms"],
    yaw_span_rad=primary["system"]["yaw_span_rad"],
    pitch_span_rad=primary["system"]["pitch_span_rad"],
    complete=record["complete"],
    admitted=record["info"]["accepted"],
    failed=not record["complete"] or not record["info"]["accepted"],
  )
  keys = (
    "sync_mm",
    "sync_deg",
    "lag_ms",
    "aligned_mm",
    "aligned_deg",
    "angular_lag_ms",
    "angular_aligned_deg",
    "gain",
    "gain_error",
    "fit_residual",
    "phase_lag_ms",
    "jitter_mm",
    "jitter_deg",
    "speed_std_mm_s",
    "speed_ratio",
    "overshoot_mm",
    "first_quiet_ms",
    "settled_ms",
    "not_settled",
    "lateral_rms_mm_s",
    "reversal_lag_ms",
    "speed_rms_mm_s",
  )
  summary.update({k: mean(hands, k) for k in keys})
  summary["lag_status"] = "/".join(h["lag_status"] for h in hands)
  if s in ("S04", "S08"):
    summary["failed"] |= any(row["not_settled"] for row in hands)
  if s == "S05":
    turns = [x for k, x in by_window.items() if k.startswith("turn")]
    summary["turn_j5"] = max(x["all16"]["j5_rms"] for x in turns)
    summary["reversal_lag_ms"] = mean(
      [x[k] for x in turns for k in SIDES], "reversal_lag_ms"
    )
  if s in ("S06", "S07"):
    held = primary[SIDES[1 - spec["moving"][0]]]
    summary.update(
      held_jitter_mm=held["jitter_mm"],
      held_bias_mm=held["bias_mm"],
      held_max_mm=held["max_error_mm"],
    )
  if s == "S07":
    summary["excited"] = (
      max(summary["yaw_span_rad"], summary["pitch_span_rad"])
      >= cfg["waist_excitation_rad"]
    )
  a, b = spec["windows"][key]
  reward = record["score"]
  summary.update(
    reward=reward["total"][a:b].mean(),
    common_reward=reward["common"][a:b].mean(),
    case_reward=reward["total"][: spec["samples"] - 1].mean(),
  )
  summary.update({term: part[a:b].mean() for term, part in reward["weighted"].items()})
  return summary


def evaluate(spec, cfg, tag, record, target, common, trusted):
  bench, terms, events = [], [], []
  by_window = {}
  base = dict(scenario=spec["scenario"], case=spec["id"], controller=tag)
  for name, (a, b) in windows(spec, cfg).items():
    if b > len(record["safe"]):
      continue
    header = dict(base, window=name, start_ms=a * MS, end_ms=b * MS)
    terms.extend(contributions(header, record["score"], a, b))
    result = by_window[name] = {}

    def add(group, n, data, header=header, result=result):
      row = dict(header, group=group, n=n, **data)
      bench.append(row)
      result[group] = row

    add("system", b - a, operating(record, a, b, trusted))
    for h, side in enumerate(SIDES):
      metrics, marks = measure_hand(spec, cfg, record, target, h, name, a, b)
      add(side, b - a + 1, metrics)
      events.extend(dict(header, group=side) | mark for mark in marks)
    both = [result[k] for k in SIDES]
    fields = (
      "sync_mm",
      "sync_deg",
      "sync50_mm",
      "sync50_deg",
      "lag_ms",
      "aligned_mm",
      "aligned_deg",
      "jitter_mm",
      "jitter_deg",
      "not_settled",
      "speed_rms_mm_s",
    )
    add("both", b - a + 1, {k: mean(both, k) for k in fields})
    for group in GROUPS:
      add(group, b - a, joints(record, group, a, b, cfg))
  m = spec["samples"] - 1
  if len(record["safe"]) >= m:
    a, b = m, len(record["safe"])
    if b > a:
      bench.append(
        dict(
          base,
          group="system",
          window="tail",
          start_ms=a * MS,
          end_ms=b * MS,
          n=b - a,
          **operating(record, a, b, trusted),
        )
      )
    indices = np.flatnonzero(common[:m]) + 1
    for h, side in enumerate(SIDES):
      data = (
        tracking(target[indices, h], record["fk"][indices, h], indices)
        if len(indices)
        else {}
      )
      bench.append(
        dict(
          base,
          group=side,
          window="common_valid",
          start_ms=0,
          end_ms=m * MS,
          n=len(indices),
          coverage=len(indices) / m,
          **data,
        )
      )
    summary = summarize(spec, cfg, tag, record, by_window, len(indices) / m)
  else:
    summary = dict(
      base, window=cfg["primary_window"][spec["scenario"]], failed=True, complete=False
    )
  return bench, terms, events, summary


def difference(a, b, key):
  x, y = a.get(key), b.get(key)
  return x - y if x is not None and y is not None else None


def compare(a, b, cfg):
  """Conservative dominance on independent diagnostics. Never rank by return alone."""
  row = {k: a[k] for k in ("scenario", "case", "window")}
  row.update(first=a["controller"], second=b["controller"])
  s = a["scenario"]
  key = cfg["primary"][s]
  keys = ["sync_mm", "sync_deg", key]
  extra = [
    "lag_ms",
    "aligned_mm",
    "aligned_deg",
    "angular_lag_ms",
    "angular_aligned_deg",
    "case_lag_ms",
    "case_aligned_mm",
    "case_aligned_deg",
    "case_sync_mm",
    "case_sync_deg",
    "j5",
    "b30",
    "gain",
    "gain_error",
    "phase_lag_ms",
    "reversal_lag_ms",
    "held_bias_mm",
    "first_quiet_ms",
    "settled_ms",
    "not_settled",
    "common_reward",
    "reward",
    *ACTIVE,
  ]
  if s in ("S02", "S03", "S05", "S06", "S07"):
    if "roll" in a["case"]:
      keys.extend(["angular_lag_ms", "angular_aligned_deg"])
    else:
      keys.extend(["lag_ms", "aligned_mm", "aligned_deg"])
  if s == "S03":
    keys.append("gain_error")
  if s == "S04":
    keys.append("settled_ms")
  delta = {k: difference(a, b, k) for k in dict.fromkeys(keys + extra)}
  row.update(
    primary=key, delta_primary=delta[key], **{"delta_" + k: v for k, v in delta.items()}
  )
  tie = cfg["ties"]
  limits = {
    **tie,
    "angular_lag_ms": tie["lag_ms"],
    "angular_aligned_deg": tie["aligned_deg"],
  }
  faster = [k for k in keys if delta[k] is not None and delta[k] < -limits[k]]
  slower = [k for k in keys if delta[k] is not None and delta[k] > limits[k]]
  row.update(first_better="|".join(faster), second_better="|".join(slower))

  def classify(reward):
    if a["failed"] or b["failed"]:
      return "failure"
    if (
      a["case"] == "S08_0mm" or not a.get("excited", True) or not b.get("excited", True)
    ):
      return "unexcited"
    if any(delta[k] is None for k in keys + [reward]):
      return "incomparable"
    if faster and slower:
      return "tradeoff"
    if not (faster or slower) or abs(delta[reward]) <= tie["reward"]:
      return "tie"
    return "consistent" if bool(faster) == (delta[reward] > 0) else "opposite"

  row.update(verdict=classify("reward"), common_verdict=classify("common_reward"))
  if delta["reward"] is not None:
    row["largest_term"] = max(ACTIVE, key=lambda k: abs(delta[k]))
    row["pivotal"] = "|".join(
      k
      for k in ACTIVE
      if (delta["reward"] - delta[k]) * delta["reward"] < 0
      and min(abs(delta["reward"]), abs(delta["reward"] - delta[k])) > tie["reward"]
    )
  return row


def pairs(rows, cfg):
  return [compare(a, b, cfg) for a, b in combinations(rows, 2)]
