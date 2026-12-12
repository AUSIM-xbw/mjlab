"""Trace matched R2 stalls in R3 and summarize raw IK excursions at each step."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_audit_unified_e3_layers import intervals as contiguous
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_r3_compare import HIST, PARENT, primary
from mz2603_r3_score import HANDS, endpoint_errors, stats

from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES

FOCUS = (162, 595, 726, 788, 1028, 467)


def path_for(model, ident):
  if model == PARENT:
    return "baseline-fixed"
  if model == "D6-000256" and ident == 726:
    return "r2-sentinel"
  return "r2-" + model


def load(study, key, ident, *, full=True):
  folder = study / "shadow" / key
  index = read(folder / "index.json")
  root = Path(index["source"])
  entry = next(
    e
    for e in read(root / "metrics.json")["episodes"]
    if int(e["input"].split("_")[0]) == ident
  )
  original = root / Path(entry["input"]).stem / "waveform.npz"
  if full:
    assert digest(original) == index["rows"][str(ident)]["raw_sha256"]
  with np.load(original) as src:
    w = dict(src) if full else {k: src[k] for k in ("ik_admitted", "target_available")}
  with np.load(folder / f"{ident}.npz") as extra:
    s = dict(extra) if full else {}
  return w, s, entry


def legacy_stall(w):
  events = np.flatnonzero(w["target_available"])
  starts, ends = contiguous(~w["ik_admitted"][events])
  if not len(starts):
    return (0, 0)
  spans = events[ends - 1] - events[starts] + 1
  i = spans.argmax()
  return int(spans[i]), int(events[starts[i]])


def window(w, s, entry, start, ticks):
  ix = np.arange(len(w["mode"]))
  active = (ix >= start) & (ix < start + ticks)
  event = active & s["event"]
  issue = (s["signed_overrun_rad"] != 0).any(1) & s["event"]
  assessment = endpoint_errors(w, w, entry["endpoint"]["student"], {"window": active})
  hands = {hand: assessment[hand]["window"] for hand in HANDS}
  for key in ("position_mm", "orientation_deg"):
    vals = [hands[h][key]["mean"] for h in HANDS]
    hands[key] = float(np.mean(vals)) if None not in vals else None
  return {
    "source_clock": hands,
    "events": int(event.sum()),
    "tracking_ticks": int((active & (w["mode"] == "tracking")).sum()),
    "hold_ticks": int((active & (w["mode"] == "hold")).sum()),
    "braking_ticks": int((active & (w["mode"] == "braking")).sum()),
    "reseeds": int(w["reseed"][active].sum()),
    "shadow_reject": int((s["shadow_r2_reason"][event] > 2).sum()),
    "out_of_bounds": int(issue[event].sum()),
    "max_overrun_mrad": float(
      1000 * abs(s["signed_overrun_rad"][event]).max(initial=0)
    ),
    "ends_in_bounds": bool(not issue[event][-1]),
    "raw_ik_error_mrad": stats(abs(s["teacher_ik_delta_rad"][event]) * 1000),
    "raw_fk_mm": stats(s["raw_fk_mm"][event]),
    "reference_q_error_mrad": stats(s["reference_q_mae_rad"][event] * 1000),
    "reference_v_error_rad_s": stats(s["reference_v_mae_rad_s"][event]),
    "abs_raw_acceleration": stats(abs(w["raw_acceleration"][active])),
    "abs_applied_acceleration": stats(abs(w["applied_acceleration"][active])),
    "max_penetration_mm": float(w["penetration_mm"][active].max()),
    "executor_corrections": int(
      (abs(w["selected_acceleration"] - w["applied_acceleration"])[active] > 1e-8)
      .any(1)
      .sum()
    ),
  }


def stalls(study):
  result = {}
  for ident in FOCUS:
    runs = {}
    for model in HIST:
      w, _, _ = load(study, path_for(model, ident), ident, full=False)
      runs[model] = legacy_stall(w)
    model = max(runs, key=lambda name: runs[name][0])
    ticks, start = runs[model]
    if not ticks:
      raise ValueError(f"No rejected events found at {ident}")
    a, s, e = load(study, path_for(model, ident), ident)
    b, t, f = load(study, HIST[model] + "-" + model, ident)
    assert e["input_sha256"] == f["input_sha256"]
    for key in (
      "original_target_stamp_ns",
      "original_target",
      "decision_ns",
      "target_available",
    ):
      np.testing.assert_array_equal(a[key], b[key])
    x = window(a, s, e, start, ticks)
    y = window(b, t, f, start, ticks)
    for hand in HANDS:
      assert (
        x["source_clock"][hand]["position_mm"]["n"]
        == y["source_clock"][hand]["position_mm"]["n"]
      )
    result[f"{ident:04d}"] = {
      "checkpoint": model,
      "input_sha256": e["input_sha256"],
      "R2_max_span_ms_by_checkpoint": {
        name: span * 5 for name, (span, _) in runs.items()
      },
      "start_ms": start * 5,
      "stop_ms_exclusive": (start + ticks) * 5,
      "span_ms": ticks * 5,
      "R2": x,
      "R3": y,
    }
    print(
      ident,
      model,
      start * 5,
      ticks * 5,
      *[
        (w["hold_ticks"], w["out_of_bounds"], w["source_clock"]["position_mm"])
        for w in (x, y)
      ],
    )
  write_json(
    study / "MATCHED_STALLS.json",
    {
      "design": "For each named trajectory take the longest consecutive rejected-event interval across the seven historical R2 policies. Replay scores from the independent R3 rollout on identical source timestamps, including holds. This descriptive selection favors failures, not an unbiased effect size.",
      "clock": "5 ms control ticks, from first rejected event to last plus one tick. Historical event-only definition, including gaps or reseeds if no accepted event intervenes.",
      "records": result,
    },
  )


def stability(row):
  counts, moments = row["counts"], row["moments"]
  joints = {}
  for axis in JOINT_NAMES:
    n = moments[axis]["n"]
    low = counts[axis + "_lower"]
    joints[axis] = {
      "low": low,
      "high": n - low,
      "fraction": n / counts["events"],
      "amplitude_mrad": moments[axis],
      "duration": row["runs"][axis],
    }
  return {
    "ids": row["ids"],
    "events": counts["events"],
    "primary_mm": primary(row),
    "tracking_rate": row["rates"]["tracking"],
    "raw_out_of_bounds_fraction": row["rates"]["position_illegal"],
    "shadow_reject_fraction": row["rates"]["shadow_reject"],
    "overrun_peak_per_event_mrad": moments["peak_axis_overrun_when_illegal_mrad"],
    "episodes": row["runs"]["illegal"],
    "all_anomalies": row["runs"]["any_anomaly"],
    "raw_ik_mae_mrad": moments["all_raw_ik_mae_mrad"],
    "raw_fk_error_mm": moments["all_raw_fk_mm"],
    "endpoint_during_illegal": row["endpoint"]["illegal"],
    "endpoint_during_anomalies": row["endpoint"]["any_anomaly"],
    "reference_and_action_during_illegal": {
      k: v for k, v in moments.items() if k.startswith("illegal_")
    },
    "axes": joints,
  }


def progression(study):
  anchor = read(study / "RUNTIME_COMPARISON.json")["before_D7"][PARENT]
  sweep = read(study / "CHECKPOINT_SWEEP.json")
  flow = {}
  for cohort in ("diagnostic", "sentinel"):
    data = {PARENT: stability(anchor[cohort]["R3"])}
    for name, entry in sorted(sweep["candidates"].items()):
      item = stability(entry[cohort])
      assert (
        item["events"] == data[PARENT]["events"] and item["ids"] == data[PARENT]["ids"]
      )
      data[name] = item
    rates = [x["raw_out_of_bounds_fraction"] for x in data.values()]
    flow[cohort] = {
      "steps": data,
      "monotonic_nonincrease": bool((np.diff(rates) <= 0).all()),
      "final_change_percentage_points": 100 * (rates[-1] - rates[0]),
    }
  full = read(study / "FULL_EVALUATION.json")
  write_json(
    study / "RAW_IK_STABILITY.json",
    {
      "denominator": "Finite target events; either hand. Position uses union over 16 raw axes before any gate. Tracking separately uses all 5 ms ticks.",
      "duration": "Consecutive events until the next legal event. Gaps over 40 ms, reseeding and termination censor unresolved runs. Span includes last illegal tick. No assumption that all returns are caused by learning.",
      "error_support": "For raw-illegal errors original target timestamps are in [decision, decision+5ms). Supports can change between models. See MATCHED_STALLS.json for fixed windows.",
      "gradients": "GRADIENT_PATH_AUDIT.json, derivatives of neural losses only",
      "progression": flow,
      "full": {
        cohort: {
          mode: stability(entry["scores"][mode]) for mode in ("D6_R2", "D6_R3", "D7_R3")
        }
        for cohort, entry in full["cohorts"].items()
      },
      "matched_R2_stalls": read(study / "MATCHED_STALLS.json")["records"],
    },
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=["stalls", "progression"])
  parser.add_argument("--study", type=Path, required=True)
  args = parser.parse_args()
  {"stalls": stalls, "progression": progression}[args.phase](args.study)
