"""Summarize natural visits by physical side, severity, corpus and true control clock."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from mz2603_boundary_events import FIELDS, JOINTS, J
from mz2603_boundary_recovery import read, runs, save

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

SUMS = (
  "ticks",
  "severe_ticks",
  "contact_ticks",
  "valid_reference_ticks",
  "inward_reference_ticks",
  "reference_position_at_least_0p03_inward_of_command_ticks",
  "reference_position_at_least_0p06_inside_physical_edge_ticks",
  "stationary_reference_already_inside_edge_ticks",
  "stationary_near_ticks",
  "moving_near_ticks",
  "command_still_outward_after_reference_ticks",
  "large_inward_teacher_ticks",
  "large_inward_applied_wrong",
  "large_inward_applied_weak",
  "large_inward_raw_wrong",
  "large_inward_raw_weak",
  "absolute10_inward_teacher_ticks",
  "absolute10_inward_applied_wrong",
  "absolute10_inward_applied_weak",
  "large_inward_while_nominal_outward_ticks",
  "large_inward_while_nominal_outward_wrong_applied",
  "large_inward_while_nominal_outward_weak_applied",
  "large_inward_action_dot",
  "large_inward_teacher_energy",
)


def summarize(events):
  t = Counter({key: sum(e[key] for e in events) for key in SUMS})
  t["events"] = len(events)
  t["recordings"] = len({e["rid"] for e in events})
  t["windows"] = len({e["index"] for e in events})
  t["confirmed_visits_50ms"] = sum(e["hold"] for e in events)
  t["confirmed_and_released"] = sum(e["hold"] and e["released"] for e in events)
  t["left_censored_at_takeover"] = sum(e["left_censored"] for e in events)
  t["release_right_censored"] = sum(not e["released"] for e in events)
  t["reference_inward_observed"] = sum(
    e["reference_inward_tick"] is not None for e in events
  )
  t["has_reference_no_inward_observed"] = sum(
    e["reference_inward_tick"] is None and e["valid_reference_ticks"] > 0
    for e in events
  )
  t["no_valid_reference"] = sum(e["valid_reference_ticks"] == 0 for e in events)
  t["with_any_severe_detachment"] = sum(e["severe_ticks"] > 0 for e in events)
  t["with_any_contact"] = sum(e["contact_ticks"] > 0 for e in events)
  t["with_large_reverse_while_nominal_outward"] = sum(
    e["large_inward_while_nominal_outward_ticks"] > 0 for e in events
  )
  t["completed_physical_releases"] = sum(e["released"] for e in events)

  def quantile(field):
    v = [e[field] for e in events if e[field] is not None and not e["left_censored"]]
    return np.percentile(v, [25, 50, 75]).tolist() if v else None

  out: dict[str, Any] = dict(t)
  out.update(
    completed_release_ms_q25_median_q75=quantile("release_after_ms"),
    completed_reference_to_release_ms_q25_median_q75=quantile(
      "reference_to_release_ms"
    ),
    large_inward_applied_projection_gain=t["large_inward_action_dot"]
    / t["large_inward_teacher_energy"]
    if t["large_inward_teacher_energy"]
    else None,
    nominal_overrun_max_rad=max(e["nominal_overrun_max"] for e in events),
  )
  return out


def validation_events(document, directory, rule):
  """Portable event anchors and half-open phase intervals; full raw traces stay local."""
  if not document["events"]:
    return []
  with np.load(directory / "measurements.npz") as archive:
    anchors = archive["anchors"]
    wave = archive["waves"]
  rows = []
  for e in document["events"]:
    offset, n, first = e["private_wave_slice"]
    m = wave[offset : offset + n]
    begin, end = e["begin"], e["end_exclusive"]
    sl = slice(begin - first, end - first)
    joint = J[JOINTS.index(e["axis"])]
    sr = replace(rule, lower=rule.lower[[joint]], upper=rule.upper[[joint]])
    severe = sr.sustained(sr.axis_mask(m[:, 2:3], m[:, 3:4], m[:, 4:5]))[:, 0]
    side = e["side"]
    edge = rule.upper[joint] if side == 1 else rule.lower[joint]
    near = side * (m[:, 4] - edge) >= -0.03
    phases = {
      "near_stationary": near & (abs(m[:, 5]) <= 0.05),
      "near_moving": near & (abs(m[:, 5]) > 0.05),
      "reference_velocity_inward": side * m[:, 1] < -0.02,
      "static_reference_inside_0p06": (abs(m[:, 1]) <= 0.02)
      & (side * (edge - m[:, 0]) >= 0.06),
      "nominal_continues_outward": (side * m[:, 3] > 0.02)
      & (side * (m[:, 2] - m[:, 4]) > 0),
      "confirmed_severe": severe,
      "whole_body_self_contact": m[:, 11] > 0,
    }
    if int(severe[sl].sum()) != e["severe_ticks"]:
      raise ValueError("Boundary event and retained physical waveform disagree")
    a = anchors[e["anchor_offset"] : e["anchor_offset"] + 6]
    rows.append(
      {
        **{
          k: e[k]
          for k in (
            "axis",
            "side",
            "begin",
            "end_exclusive",
            "severity",
            "left_censored",
            "hold",
            "released",
            "release_after_ms",
            "reference_to_release_ms",
            "anchor_ticks",
            "severe_ticks",
            "nominal_overrun_max",
            "directed_gap_max",
            "contact_ticks",
            "max_contact_mm",
            "valid_reference_ticks",
            "large_inward_while_nominal_outward_ticks",
            "large_inward_while_nominal_outward_wrong_applied",
            "large_inward_while_nominal_outward_weak_applied",
          )
        },
        "phase_ranges": {
          name: (begin + runs(mask[sl])).tolist() for name, mask in phases.items()
        },
        "phase_readings": [
          [float(x) if np.isfinite(x) else None for x in row]
          if tick is not None
          else None
          for tick, row in zip(e["anchor_ticks"], a, strict=True)
        ],
      }
    )
  return rows


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--part", choices=("all", "training", "validation"), default="all")
  a = p.parse_args()
  phase = defaultdict(list)
  corpus = Counter()
  raw = defaultdict(list)
  nwindows = Counter()
  validation = {}
  rule = DetachmentRule.from_config()
  for f in sorted((a.root / "event_catalog").glob("*/events.json")):
    d = read(f)
    assert d.get("catalog_version") == 4
    src = d["dataset"]
    if a.part != "all" and (a.part == "validation") != (src == "R8_Validation"):
      continue
    cat = "DAgger" if src.startswith("DAgger") else src
    start = read(Path(d["source_path"]) / "meta.json").get("student_start_tick", 0)
    corpus[src] += d["ticks"]
    nwindows[src] += 1
    for e in d["events"]:
      e.update(
        index=d["source_index"],
        rid=d["recording_id"],
        left_censored=e["begin"] == start,
      )
      side = "upper" if e["side"] == 1 else "lower"
      phase[cat, e["axis"], side].append(e)
      raw[cat, e["severity"]].append(e)
      if cat != src:
        raw[src, e["severity"]].append(e)
    if src == "R8_Validation":
      validation[d["recording_id"]] = {
        "ticks": d["ticks"],
        "events": validation_events(d, f.parent, rule),
      }
  definitions = {
    "entry": "Measured endpoint reaches within 0.03rad of a physical/command-side bound. All close approaches up to the first 0.06rad inward crossing form one hysteretic visit; a held visit needs ten consecutive 5ms near ticks. Parallel pitch upper is the actuator soft command limit, not a hard stop.",
    "reference": "Exact current playback reference node at decision–80ms; absent counts kept separate. First observed inward node velocity beyond 0.02rad/s; it may already be inward when the visit starts.",
    "severity": "The standard production same-axis 0.15rad outside and gap, physical bound within 0.03, outward velocity for 10 consecutive ticks. Otherwise divide by max directed nominal–actual gap above 0.05rad. This classification uses only retained window support.",
    "large_reverse": "Per-axis inward native Teacher acceleration at or above BC tracking |a| P90; additional absolute 10rad/s² stratum. Applied wrong means sign stationary or outward. Weak inward means below half native same-state request. Raw Student network counts separately.",
    "censoring": "A takeover may start against a boundary. Time-to-release quantiles only use observed beginning and end. Right-censoring includes trajectory end or collection cutoff. No imputation. Counts describe observed windows and are not independent episode hazard estimates.",
    "contact": "Any positive self-contact anywhere on the robot during that axis visit; not a joint-specific attribution.",
    "anchors": [
      "near entry",
      "sustained hold confirmation",
      "first observed inward reference",
      "first observed outward integration",
      "first severe confirmation",
      "physical release",
    ],
  }
  output = {
    "definitions": definitions,
    "phase_fields": FIELDS,
    "thresholds": read(a.root / "train_thresholds.json"),
    "executed_ticks_by_source": dict(corpus),
    "windows_by_source": dict(nwindows),
    "by_axis_and_side": {},
    "by_axis_side_severity": {},
    "by_source_severity": {},
  }
  for corpus_name in sorted({k[0] for k in phase}):
    table = output["by_axis_and_side"].setdefault(corpus_name, {})
    detail = output["by_axis_side_severity"].setdefault(corpus_name, {})
    for joint in JOINTS:
      for side in ("lower", "upper"):
        events = phase[corpus_name, joint, side]
        table.setdefault(joint, {})[side] = (
          summarize(events) if events else {"events": 0}
        )
        detail.setdefault(joint, {})[side] = {
          k: summarize(v)
          for k in ("gap_le_0p05", "gap_gt_0p05", "severe")
          if (v := [e for e in events if e["severity"] == k])
        }
  for (source, severity), events in raw.items():
    output["by_source_severity"].setdefault(source, {})[severity] = summarize(events)
  save(a.out, output)
  if validation:
    if len(validation) != 31:
      return
    src = "R8_Validation"
    save(
      a.root / "natural_validation.json",
      dict(
        definitions=definitions,
        thresholds=output["thresholds"],
        phase_fields=FIELDS,
        clock="Episode-local zero-based 5 ms decision ticks. q_cmd is the receipt and measured q/v are the endpoint of that control interval. Each range is [begin,end).",
        recordings=validation,
        total_ticks=corpus[src],
        recording_count=nwindows[src],
        by_axis_and_side=output["by_axis_and_side"][src],
        by_axis_side_severity=output["by_axis_side_severity"][src],
        by_severity=output["by_source_severity"].get(src, {}),
      ),
    )


if __name__ == "__main__":
  main()
