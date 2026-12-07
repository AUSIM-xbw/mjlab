"""Aggregate actual fixed validation rollouts against cumulative executed DAgger hours."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
  return json.loads(path.read_text())


def round_scores(checkpoint, evaluation, collection):
  metrics = evaluation["e3"]["summary"]
  endpoint = metrics["endpoints"]["student"]["playback_80_ms"]
  physics = metrics["physics"]["student"]
  rec = metrics["recovery"]
  counts = collection["counts"] if collection else {}
  result = {
    "round": checkpoint["round"],
    "label": checkpoint["label"],
    "checkpoint_sha256": checkpoint["sha256"],
    "updates": checkpoint["updates"],
    "cumulative_dagger_hours": checkpoint["cum_student_ticks"] / 720000,
    "completed": metrics["completed"],
    "requested": metrics["requested"],
    "action_rmse": evaluation["e1"]["pooled_rmse"]["acceleration"],
    "normalized_action_rmse": evaluation["e1"]["pooled_rmse"][
      "normalized_acceleration"
    ],
    "e2_q_cmd_rmse": evaluation["e2"]["pooled_rmse"]["q_cmd"],
    "position_p95_mm": endpoint["position_p95_mean_mm"],
    "orientation_p95_deg": endpoint["orientation_p95_mean_deg"],
    **metrics["joint_error"],
    "severe_recordings": physics["severe_recordings"],
    "severe_fraction": physics["severe_fraction"],
    "large_nominal_overshoot_fraction": physics["large_nominal_overshoot_fraction"],
    "max_nominal_overshoot_rad": physics["max_nominal_overshoot_rad"],
    "hard_violation_fraction": physics["physical_hard_violation_fraction"],
    "velocity_saturation": physics["velocity_saturated_axis_fraction"],
    "contact_fraction": physics["contact_fraction"],
    "max_contact_mm": physics["max_contact_mm"],
    "first_deviation_median_s": rec["first_deviation_median_s"],
    "deviated_time_fraction": rec["deviated_time_fraction"],
    "recovery_fraction": rec["recovery_fraction"],
    "completed_recoveries": rec["recovered_deviations"],
    "deviations": rec["sustained_deviations"],
    "initial_0p5s_q_rmse": rec["initial_q_state_rmse_rad"]["0.5"],
    "collection_severe_truncated": counts.get("truncated"),
    "collection_attempts": counts.get("attempted"),
    "collection_truncated_fraction": counts.get("truncated", 0) / counts["attempted"]
    if counts
    else None,
  }
  return result


def plot(rows, teacher, output):
  """Rates use the denominator in each legend; fitted lag never scores tracking."""
  hours = [r["cumulative_dagger_hours"] for r in rows]
  suffixes = {"early": "e", "mid": "m"}
  labels = [
    (
      "B"
      if r["round"] == 1
      else f"R{r['round']}" + suffixes.get(r["label"].rsplit("_", 1)[-1], "")
    )
    for r in rows
  ]
  x = np.arange(len(rows))
  endpoint = teacher["endpoints"]["teacher"]["playback_80_ms"]
  physics = teacher["physics"]["teacher"]
  fig, axes = plt.subplots(3, 3, figsize=(14.0, 8.6), constrained_layout=True)
  colors = ("#076c78", "#b44e27", "#6456a0")
  panels = [
    ("E1 action error", "RMSE (rad/s²)", [("action_rmse", "Student", 1)], None),
    (
      "Hand position · 80 ms",
      "Mean P95 (mm)",
      [("position_p95_mm", "Student", 1)],
      endpoint["position_p95_mean_mm"],
    ),
    (
      "Hand orientation · 80 ms",
      "Mean P95 (deg)",
      [("orientation_p95_deg", "Student", 1)],
      endpoint["orientation_p95_mean_deg"],
    ),
    (
      "Joint tracking vs Teacher",
      "RMSE (rad)",
      [("q_cmd_rmse", "Command", 1), ("q_state_rmse", "Measured", 1)],
      None,
    ),
    (
      "Velocity saturation",
      "Saturated axis-ticks (%)",
      [("velocity_saturation", "Student", 100)],
      physics["velocity_saturated_axis_fraction"] * 100,
    ),
    (
      "Self-contact",
      "Control ticks (%)",
      [("contact_fraction", "Student", 100)],
      physics["contact_fraction"] * 100,
    ),
    (
      "Severe detachment",
      "Fraction (%)",
      [
        ("severe_fraction", "Evaluation ticks", 100),
        ("collection_truncated_fraction", "Collection windows", 100),
      ],
      physics["severe_fraction"] * 100,
    ),
    (
      "First sustained deviation",
      "Median onset (s)",
      [("first_deviation_median_s", "Student", 1)],
      None,
    ),
    (
      "Recovery",
      "Fraction (%)",
      [
        ("recovery_fraction", "Recovered episodes of deviation", 100),
        ("deviated_time_fraction", "Time deviated", 100),
      ],
      None,
    ),
  ]
  for ax, (title, unit, series, reference) in zip(axes.flat, panels, strict=True):
    for color, (key, name, factor) in zip(colors, series, strict=False):
      y = [r[key] * factor if r[key] is not None else np.nan for r in rows]
      ax.plot(x, y, "o-", lw=1.8, ms=5, color=color, label=name, zorder=3)
    if reference is not None:
      ax.axhline(reference, color="#505761", ls="--", linewidth=1.2, label="Teacher")
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.set_ylabel(unit, fontsize=9)
    ax.set_xticks(
      x,
      [
        f"\n{label[-1]}" if label.endswith(("e", "m")) else f"{h:.2f}\n{label}"
        for h, label in zip(hours, labels, strict=True)
      ],
      fontsize=7 if len(rows) > 12 else 8,
    )
    ax.grid(axis="y", alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(bottom=0)
    if len(series) > 1 or reference is not None:
      ax.legend(loc="best", fontsize=7, frameon=False)
  fig.supxlabel(
    "Checkpoint and cumulative QC-accepted Student execution (hours)  ·  "
    "e / m = early / midpoint before each round endpoint",
    fontsize=11,
  )
  fig.savefig(output, dpi=160)
  plt.close(fig)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage2", type=Path, required=True)
  p.add_argument("--reports", type=Path, required=True)
  p.add_argument("--validation", type=Path)
  p.add_argument("--test", type=Path)
  args = p.parse_args()
  stage = args.stage2
  args.reports.mkdir(parents=True, exist_ok=True)
  results = []
  evaluations = {}
  for line in (stage / "training/checkpoints.jsonl").read_text().splitlines():
    ck = json.loads(line)
    file = stage / "evaluation" / ck["label"] / "metrics.json"
    if not file.exists():
      continue
    d = read(file)
    if d["checkpoint_sha256"] != ck["sha256"]:
      raise ValueError(f"Evaluation checksum mismatch for {ck['label']}")
    qf = stage / f"round{ck['round']}" / "quality_files.json"
    results.append(round_scores(ck, d, read(qf) if qf.exists() else None))
    evaluations[ck["label"]] = {
      "e1": d["e1"],
      "e2": d["e2"],
      "e3_summary": d["e3"]["summary"],
      "recordings": d["e3"]["recordings"],
      "single_hand_specialist": d["single_hand_specialist"],
      "manifest_sha256": d["manifest_sha256"],
      "detachment_sha256": d["detachment_sha256"],
    }
  if not results:
    raise ValueError("No completed physical evaluations")
  public = {"learning_curve": results, "fixed_validation": evaluations}
  for name, path in (("validation", args.validation), ("test", args.test)):
    if path:
      final = read(path)
      if final["suite"] != name:
        raise ValueError("Final evaluation suite mismatch")
      public[name] = final
  output = args.reports / "stage2_evaluation.json"
  temp = output.with_suffix(".tmp")
  temp.write_text(json.dumps(public, separators=(",", ":"), allow_nan=False) + "\n")
  temp.replace(output)
  registry = stage / "evaluation/results.jsonl"
  temp = registry.with_suffix(".tmp")
  temp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in results))
  temp.replace(registry)
  plot(
    results,
    next(iter(evaluations.values()))["e3_summary"],
    args.reports / "stage2_learning_curve.png",
  )


if __name__ == "__main__":
  main()
