"""Summarize fixed validation evaluations and plot paired policy control traces."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

HANDS = ("left_hand", "right_hand")
COLORS = {"Teacher": "#344654", "A · BC": "#ce7238", "B · DAgger": "#16807b"}


def read_json(path):
  return json.loads(path.read_text())


def endpoint_value(ep, role, hand, alignment, metric):
  metrics = ep.get("endpoints", {}).get(role, {}).get(hand, {}).get(alignment, {})
  return metrics.get(metric, {}).get("p95")


def summarize_e3(ep):
  return {
    key: ep[key]
    for key in (
      "complete",
      "ticks",
      "expected_ticks",
      "error",
      "initial_projection_difference",
      "joint_error",
      "first_command_deviation_s",
      "first_state_deviation_s",
      "saturation",
      "contact",
      "held_hand",
      "endpoints",
    )
    if key in ep
  }


def sample_counts(ticks):
  return {
    "recordings": len(ticks),
    "control_ticks": sum(ticks),
    "control_seconds": sum(ticks) * 0.005,
    "ticks_per_recording": ticks,
  }


def e1_counts(report):
  ticks = report.get("requested_control_ticks")
  if ticks is None:
    # Historic reports retained their exact trace directories and chosen prefix.
    ticks = [
      read_json(Path(p) / "meta.json")["ticks"] for p in report["recording_directories"]
    ]
    if report["prefix_seconds"] is not None:
      ticks = [min(n, round(report["prefix_seconds"] * 200)) for n in ticks]
  return {
    **sample_counts(ticks),
    "valid_acceleration_axis_labels": int(np.sum(report["acceleration"]["count"])),
    "valid_preview_joint_nodes": int(np.sum(report["reference_position"]["count"])),
  }


def pooled_rmse(stat):
  count = np.asarray(stat["count"])
  active = count > 0
  if not active.any():
    return None
  rmse = np.asarray(stat["rmse"], dtype=float)
  return float(np.sqrt(np.average(np.square(rmse[active]), weights=count[active])))


def paired_inference(deltas):
  changes = np.asarray(deltas, dtype=float)
  if not len(changes):
    return {"count": 0}
  rng = np.random.default_rng(26031205)
  draws = rng.choice(changes, (10000, len(changes)), replace=True)
  nonzero = changes[changes != 0]
  p = binomtest(int((nonzero < 0).sum()), len(nonzero)).pvalue if len(nonzero) else 1
  return {
    "count": len(changes),
    "improved_recordings": int((changes < 0).sum()),
    "median_B_minus_A_mm": float(np.median(changes)),
    "mean_B_minus_A_mm": float(changes.mean()),
    "median_bootstrap_95_percent_interval_mm": np.percentile(
      np.median(draws, axis=1), [2.5, 97.5]
    ).tolist(),
    "two_sided_exact_sign_p": float(p),
  }


def plot_stages(rows, dest):
  order = [
    "warm_start",
    "stage1a_epoch1",
    "stage1a_epoch2",
    "stage1a_epoch3",
    "R1",
    "R2",
    "R3",
    "group_A",
    "group_B",
  ]
  short = ["Warm", "BC 1", "BC 2", "BC 3", "R1", "R2", "R3", "A", "B"]
  by_name = {r["label"]: r for r in rows}
  fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True, layout="constrained")
  measures = (
    ("E1_acceleration_RMSE_rad_s2", "E1 · acceleration RMSE (rad/s²)"),
    ("E2_q_cmd_prefix_5s_rmse_rad", "E2 · 5 s command RMSE (rad)"),
    ("E3_fixed_80ms_mean_hand_position_P95_mm", "E3 · endpoint P95 at 80 ms (mm)"),
  )
  for ax, (key, title) in zip(axes, measures, strict=True):
    for j, name in enumerate(order):
      value = by_name.get(name, {}).get(key)
      if value is not None:
        color = (
          COLORS["A · BC"]
          if name == "group_A"
          else COLORS["B · DAgger"]
          if name == "group_B"
          else COLORS["Teacher"]
        )
        ax.bar(j, value, color=color, width=0.62)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
  axes[-1].set_xticks(np.arange(len(order)), labels=short)
  fig.savefig(dest, dpi=180)
  plt.close(fig)


def plot_pairs(rows, dest):
  fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
  for axis, (attr, ylabel) in zip(
    axes,
    (
      ("fixed_p95_mm", "Hand position P95 at 80 ms (mm)"),
      ("velocity_saturation_fraction", "Saturated axis-ticks (%)"),
    ),
    strict=True,
  ):
    for row in rows:
      a, b = row["A"].get(attr), row["B"].get(attr)
      if a is None or b is None:
        continue
      v = np.array([a, b]) * (100 if attr.endswith("fraction") else 1)
      axis.plot([0, 1], v, color="#a1afb2", lw=1)
      axis.scatter(
        [0, 1], v, c=[COLORS["A · BC"], COLORS["B · DAgger"]], s=26, zorder=2
      )
    axis.set_xticks([0, 1], labels=["A · BC", "B · DAgger"])
    axis.set_xlim(-0.18, 1.18)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)
  fig.savefig(dest, dpi=180)
  plt.close(fig)


def plot_waveforms(first, second, dest):
  # Chosen before seeing outputs: first primary validation recording, left elbow.
  with (
    np.load(first, allow_pickle=False) as a,
    np.load(second, allow_pickle=False) as b,
  ):
    common = min(len(a["clock_ns"]), len(b["clock_ns"]))
    teacher = a if len(a["clock_ns"]) >= len(b["clock_ns"]) else b
    if not np.array_equal(a["clock_ns"][:common], b["clock_ns"][:common]):
      raise ValueError("Physical waveform timelines differ")
    if not np.allclose(a["teacher_cmd"][:common], b["teacher_cmd"][:common]):
      raise ValueError("Teacher reference differs between paired rollouts")
    fig, axes = plt.subplots(
      4, 1, figsize=(11.2, 8.4), sharex=True, layout="constrained"
    )
    headings = (
      "Left elbow command (rad)",
      "Left elbow feedback (rad)",
      "Left hand error (mm)",
      "Right hand error (mm)",
    )
    for ax, title in zip(axes, headings, strict=True):
      ax.set_ylabel(title)
      ax.grid(alpha=0.18)
      ax.spines[["top", "right"]].set_visible(False)
    for name, data, role in (
      ("Teacher", teacher, "teacher"),
      ("A · BC", a, "student"),
      ("B · DAgger", b, "student"),
    ):
      clock = data["clock_ns"]
      time = clock * 1e-9
      stroke = np.arange(len(time)) % 4 == 0
      state = data[role + "_state"]
      axes[0].plot(
        time[stroke],
        data[role + "_cmd"][stroke, 5, 0],
        color=COLORS[name],
        lw=1.1,
        label=name,
      )
      axes[1].plot(time[stroke], state[stroke, 6], color=COLORS[name], lw=1.1)
      for hand, ax in enumerate(axes[2:]):
        goals = data["raw_target"][:, hand, :]
        times = data["target_stamp"] + 80_000_000
        valid = (
          np.isfinite(goals).all(axis=1) & (times >= clock[0]) & (times <= clock[-1])
        )
        xyz = state[:, 38 + hand * 7 : 41 + hand * 7]
        pos = np.column_stack([np.interp(times, clock, j) for j in xyz.T])
        error = np.where(
          valid, np.linalg.norm(goals[:, :3] - pos, axis=1) * 1e3, np.nan
        )
        ax.plot(times * 1e-9, error, color=COLORS[name], lw=1.05)
    axes[0].legend(loc="upper right", ncols=3, frameon=False)
    axes[-1].set_xlabel(
      "Time since reset (s); endpoints use the source target at t − 80 ms"
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--evaluations", type=Path, required=True)
  parser.add_argument("--fixed-ids", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  fixed = read_json(args.fixed_ids)
  ids = fixed["paired_final_E3"]
  hold_id = fixed["extra_single_hand_validation"]
  labels = [
    json.loads(line)
    for line in (args.evaluations / "results.jsonl").read_text().splitlines()
    if line.strip()
  ]
  all_models = {}
  paired = {}
  held = {}
  files = {}
  for row in labels:
    label = row["label"]
    folder = args.evaluations / label
    e1, e2, e3 = [read_json(folder / (level + ".json")) for level in ("E1", "E2", "E3")]
    e1_stats = {
      k: e1[k]
      for k in (
        "acceleration",
        "normalized_acceleration",
        "direction_agreement",
        "reference_validity",
        "reference_position",
        "reference_velocity",
        "delta_acceleration",
        "ik_position",
        "elbow_deg",
      )
    }
    e1_stats["pooled_reference_q_rmse_rad"] = pooled_rmse(e1["reference_position"])
    e1_stats["pooled_reference_v_rmse_rad_s"] = pooled_rmse(e1["reference_velocity"])
    key_metrics = {
      k: v for k, v in row.items() if k.startswith(("E1_", "E2_", "E3_", "complete_"))
    }
    all_models[label] = {
      "checkpoint_sha256": row["sha256"],
      "updates": row["updates"],
      "selection": key_metrics,
      "coverage": {
        "E1": e1_counts(e1),
        "E2": sample_counts([r["ticks"] for r in e2["episodes"]]),
        "E3": sample_counts([r["ticks"] for r in e3["episodes"]]),
      },
      "e1": e1_stats,
      "e2_recordings": [
        {
          "recording": f"V{i + 1:02d}",
          **{
            k: r[k]
            for k in (
              "complete",
              "ticks",
              "expected_ticks",
              "joint_error",
              "first_command_deviation_s",
              "saturation",
              "prefix",
              "error",
            )
            if k in r
          },
        }
        for i, r in enumerate(e2["episodes"])
      ],
      "e3_primary": [summarize_e3(r) for r in e3["episodes"]],
    }
    if label not in ("group_A", "group_B"):
      continue
    ext = read_json(folder / "E3_paired_extra.json")
    by_id = {
      int(k): r
      for report in (e3, ext)
      for k, r in zip(report["recording_ids"], report["episodes"], strict=True)
    }
    files[label] = by_id[ids[0]].get("waveform")
    held[label] = summarize_e3(by_id[hold_id])
    paired[label] = by_id
  output = {
    "protocol": {
      "fixed_E1_recordings": len(fixed["E1"]),
      "fixed_E2_recordings": len(fixed["E2"]),
      "primary_E3_recordings": len(fixed["E3"]),
      "additional_paired_E3_recordings": len(ids) - len(fixed["E3"]),
      "clock": "5 ms control; post-step state time is decision + 5 ms",
      "joint_order": list(e1["joint_names"]),
      "E1_preview": "Exact RMSE and maximum per [13 reference nodes,16 joints], sampled P95, and pooled RMSE weighted by valid joint-node labels. Grid spans t−80 through t−20 ms in 5 ms steps.",
      "E2": "Prefix q/v RMSE measures all control ticks and all 16 axes since reset. joint_error gives the complete available recording. Saturation divides limited joint-ticks by 16 times the number of control ticks.",
      "endpoints": "Both actors scored against identical raw hand targets on common source support at 0, 80, and fitted 0..300 ms. Per-recording percentiles are exact.",
      "hold": "Held hand position/orientation relative to each actor's causal fixed FK anchor, evaluated at 80 ms playback.",
      "deviation": "First sample of 20 consecutive post-step ticks with 16-axis joint-position RMSE > 0.1 rad against the teacher trajectory.",
      "paired_statistic": "Mean of the two source-hand fixed-80ms position P95s per session. B minus A in mm; negative favors B. Interval uses 10,000 paired session bootstrap medians, seed 26031205.",
    },
    "candidates": all_models,
    "extra_single_hand": held,
  }
  plot_stages(labels, args.out / "stage1_stage2_evaluation_progress.png")
  if set(paired) == {"group_A", "group_B"}:
    comparisons = []
    for i, k in enumerate(ids):
      comparison: dict[str, Any] = {"recording": f"V{i + 1:02d}"}
      for label in paired:
        ep = paired[label][k]
        scored = summarize_e3(ep)
        p95 = [
          endpoint_value(ep, "student", h, "playback_80_ms", "position_mm")
          for h in HANDS
        ]
        scored["fixed_p95_mm"] = (
          float(np.mean(p95)) if ep["complete"] and None not in p95 else None
        )
        scored["velocity_saturation_fraction"] = (
          ep.get("saturation", {}).get("student", {}).get("velocity_axis_fraction")
        )
        comparison[label[-1]] = scored
      comparisons.append(comparison)
    changes = [
      r["B"]["fixed_p95_mm"] - r["A"]["fixed_p95_mm"]
      for r in comparisons
      if r["A"]["fixed_p95_mm"] is not None and r["B"]["fixed_p95_mm"] is not None
    ]
    output["paired_final"] = {
      "sessions": comparisons,
      "effect": paired_inference(changes),
    }
    plot_pairs(comparisons, args.out / "stage1_stage2_paired_e3.png")
    if all(files.values()):
      plot_waveforms(
        files["group_A"],
        files["group_B"],
        args.out / "stage1_stage2_control_waveforms.png",
      )
  (args.out / "stage1_stage2_evaluation.json").write_text(
    json.dumps(output, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
