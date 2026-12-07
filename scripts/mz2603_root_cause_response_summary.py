"""Summarize smooth feedback and separately retain constrained one-sided data."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_root_cause_baseline import FIXED, STAGE
from mz2603_root_cause_feedback import PERTURBATIONS, N, action_comparison

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES

STRATA = (
  "all",
  "normal",
  "small_deviation",
  "large_deviation",
  "recovering",
  "boundary",
)


def finite_mean(a):
  subset = a[np.isfinite(a)]
  return float(subset.mean()) if len(subset) else None


def scores(student, native, smooth):
  if not smooth.any():
    return {}
  # A matched subset of (state, perturbed axis) for diagonal statistics.
  # Retain complete output vectors for precisely those input perturbations.
  diagonal = np.diagonal(student, axis1=1, axis2=2)
  axes = {
    name: {
      "samples": int(mask.sum()),
      "mean_student": finite_mean(diagonal[mask, i]),
      "mean_teacher": finite_mean(native[mask, i]),
    }
    for i, (name, mask) in enumerate(zip(JOINT_NAMES, smooth.T, strict=True))
  }
  a, b = diagonal[smooth], native[smooth]
  cross = student.transpose(0, 2, 1)[smooth]
  index = np.nonzero(smooth)[1]
  cross[np.arange(len(cross)), index] = 0
  error = cross.copy()
  error[np.arange(len(error)), index] = a - b
  active = np.abs(b) > 0.05
  products = np.dot(a, b)
  energy_student = np.sum(cross**2) + np.dot(a, a)
  energy_teacher = np.dot(b, b)
  return {
    "axis_probes": len(b),
    "student_diagonal": float(a.mean()),
    "teacher_diagonal": float(b.mean()),
    "projection_gain": float(products / energy_teacher) if energy_teacher else None,
    "matrix_cosine": float(products / np.sqrt(energy_student * energy_teacher))
    if energy_student and energy_teacher
    else None,
    "direction_nonzero_teacher": float(
      np.mean(np.sign(a[active]) == np.sign(b[active]))
    )
    if active.any()
    else None,
    "matrix_rmse": float(np.sqrt(np.mean(error**2))),
    "cross_axis_rms": float(np.sqrt(np.sum(cross**2) / (len(cross) * (N - 1)))),
    "axis": axes,
  }


def constrained(student, native_plus, native_minus, flags, status, keep):
  def side(values):
    return [finite_mean(values[keep[:, j], j]) for j in range(N)]

  return {
    "points": int(keep.sum()),
    "teacher_accel_cap_points": int((keep & (flags & 1 != 0)).sum()),
    "teacher_velocity_cap_points": int((keep & (flags & 2 != 0)).sum()),
    "teacher_boundary_infeasible_points": int((keep & (flags & 4 != 0)).sum()),
    "solver_non_success_points": int((keep & ~status).sum()),
    "teacher_plus_direction_means": side(native_plus),
    "teacher_minus_direction_means": side(native_minus),
    "student_plus_direction_means": side(student[0]),
    "student_minus_direction_means": side(student[1]),
  }


def analyze(root):
  rows = []
  for path in sorted(root.glob("*.json")):
    if not path.stem.isdecimal():
      continue
    desc = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as w:
      rows.append((int(path.stem), desc, {k: w[k] for k in w.files}))
  if not rows:
    raise ValueError("No measured feedback trials")
  student, native, previous, compare, eligible = (
    np.concatenate([w[k] for _, _, w in rows])
    for k in ("student", "native", "positive", "native_chain", "eligible")
  )
  # The native axis solve is analytically separable. Off diagonals are zero
  # by construction; archived full Student matrices preserve all cross axes.
  exact = native[:, 0]["acceleration"] - previous
  finite = np.isfinite(exact)
  sample_keys: list[tuple[int, int, list[str]]] = [
    (rec, tick, labels)
    for rec, desc, _ in rows
    for tick, labels in desc["recording_states"]
  ]
  names = ("X0", "X1", "X2", "X3_raw")
  fixed = np.concatenate(
    [np.full(len(w["eligible"]), rec in FIXED, dtype=bool) for rec, _, w in rows]
  )
  result = {
    "joint_names": JOINT_NAMES,
    "recording_ids": [rec for rec, _, _ in rows],
    "states": [
      {"recording_id": rec, "tick": tick, "strata": labels}
      for rec, tick, labels in sample_keys
    ],
    "native_teacher_reference_positive_control": {
      "axis_samples": int(finite.sum()),
      "RMSE_rad_s2": float(np.sqrt(np.mean(exact[finite] ** 2))),
      "median_absolute_rad_s2": float(np.median(np.abs(exact[finite]))),
      "p99_absolute_rad_s2": float(np.percentile(np.abs(exact[finite]), 99)),
      "max_absolute_rad_s2": float(np.max(np.abs(exact[finite]))),
      "within_0.001_rad_s2_fraction": float(np.mean(np.abs(exact[finite]) < 0.001)),
      "notes": "independent native cold workspace versus contemporaneous warm streaming solve",
    },
    "same_state_native_action": {
      name: action_comparison(compare[:, i], compare[:, 0], eligible)
      for i, name in enumerate(names)
    },
    "same_state_native_action_fixed_8": {
      name: action_comparison(compare[:, i], compare[:, 0], eligible & fixed[:, None])
      for i, name in enumerate(names)
    },
    "same_state_native_action_by_recording": {
      str(rec): desc["same_state_native_action"] for rec, desc, _ in rows
    },
    "same_state_x3_executable": action_comparison(
      compare[:, 5], compare[:, 4], eligible
    ),
    "response": {},
  }
  matrices = {}
  for k, (var, delta) in enumerate(PERTURBATIONS):
    offset = 1 + 2 * N * k
    plus = (student[:, :, offset : offset + N] - student[:, :, :1]) / delta
    minus = (student[:, :, :1] - student[:, :, offset + N : offset + 2 * N]) / delta
    central = (plus + minus).transpose(0, 1, 3, 2) / 2
    case = f"{var}_{delta:g}"
    matrices[case + "_student"] = central
    matrices[case + "_student_plus"] = plus.transpose(0, 1, 3, 2)
    matrices[case + "_student_minus"] = minus.transpose(0, 1, 3, 2)
    base, p, m = (native[:, i]["acceleration"] for i in (0, 1 + 2 * k, 2 + 2 * k))
    native_plus, native_minus = (p - base) / delta, (base - m) / delta
    axis_teacher = (native_plus + native_minus) / 2
    teacher_matrix = np.zeros((len(base), N, N))
    teacher_matrix[:, np.arange(N), np.arange(N)] = axis_teacher
    matrices[case + "_teacher"] = teacher_matrix
    bits = native[:, [0, 1 + 2 * k, 2 + 2 * k]]["active_constraints"]
    flags = bits[:, 0] | bits[:, 1] | bits[:, 2]
    valid = np.isfinite(native_plus) & np.isfinite(native_minus)
    nonlinear = np.abs(native_plus - native_minus) > 0.2 + 0.10 * np.abs(axis_teacher)
    smooth = valid & ~nonlinear & (flags == 0)
    matrices[case + "_teacher_plus"] = native_plus
    matrices[case + "_teacher_minus"] = native_minus
    matrices[case + "_teacher_constraint_flags"] = flags
    matrices[case + "_smooth"] = smooth
    book = {}
    for stratum in STRATA:
      state = np.array(
        [stratum == "all" or stratum in labels for _, _, labels in sample_keys]
      )
      groups = {}
      for j, mode in enumerate(("R8", "R8_teacher_preview")):
        sides = (
          np.diagonal(plus[:, j], axis1=1, axis2=2),
          np.diagonal(minus[:, j], axis1=1, axis2=2),
        )
        groups[mode] = {
          "smooth": scores(central[:, j], axis_teacher, smooth & state[:, None]),
          "one_sided": constrained(
            sides, native_plus, native_minus, flags, valid, ~smooth & state[:, None]
          ),
        }
      book[stratum] = groups
    result["response"][case] = book
  np.savez_compressed(root / "matrices.npz", allow_pickle=False, **matrices)
  (root / "response.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=STAGE / "root_cause/feedback")
  analyze(parser.parse_args().root)


if __name__ == "__main__":
  main()
