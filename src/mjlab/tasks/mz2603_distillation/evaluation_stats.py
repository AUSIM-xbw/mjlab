"""Coverage and pooled-error statistics shared by checkpoint reports."""

import json
from pathlib import Path

import numpy as np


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
      json.loads((Path(p) / "meta.json").read_text())["ticks"]
      for p in report["recording_directories"]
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
