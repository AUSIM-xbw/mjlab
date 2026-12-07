"""Recover per-arm Express repair diagnostics on each recorded state and receipt."""

import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np
from mz2603_collect import ASSET_URDF, CONTROLLER_CONFIG, IK_CONFIG

from mjlab.tasks.mz2603_distillation.commands import TargetPoseBuffer
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  bind,
)
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode


class Repair(C.Structure):
  _fields_ = [
    ("available", C.c_int32),
    ("exact", C.c_int32 * 2),
    ("repaired", C.c_int32 * 2),
    ("translation", (C.c_double * 3) * 2),
  ]


def replay(ep, file, library, student, parity_only=False):
  available = np.zeros(len(ep.stamps), bool)
  exact = np.zeros((len(ep.stamps), 2), bool)
  repaired = np.zeros_like(exact)
  shift = np.zeros((len(ep.stamps), 2, 3))
  max_ik = max_action = 0.0
  sq_action = changed_action = total_action = 0
  peak_action = None
  fallback_receipt_ticks = []
  target = TargetPoseBuffer(ep.stamps, ep.arrivals, ep.poses)
  fields = (
    "decision_ns",
    "body_state",
    "position_start",
    "velocity_start",
    "previous_acceleration",
    "body_cmd",
    "applied_acceleration",
    "integration_end_ns",
    "acceleration",
  )
  with NativeController(
    library, IK_CONFIG, CONTROLLER_CONFIG, ASSET_URDF, origin_ns=ep.meta["origin_ns"]
  ) as teacher:
    teacher.reset()
    if not parity_only:
      enable = bind(
        teacher.dll, "mz2603_diagnostic_enable_ik_repairs", (C.c_void_p,), None
      )
      get = bind(
        teacher.dll,
        "mz2603_diagnostic_ik_repairs",
        (C.c_void_p, C.POINTER(Repair), C.c_size_t),
        C.c_int,
      )
      enable(teacher.handle)
    for start in range(0, ep.ticks, 1200):
      d = ep.read(start, start + 1200, fields)
      for t, now in enumerate(d["decision_ns"]):
        fb = d["body_state"][t]
        events = target.advance(int(now))
        tick = teacher.teacher_tick(int(now), fb[:19], fb[19:38], events)
        if not all(
          np.array_equal(getattr(tick, k), d[k][t])
          for k in ("position_start", "velocity_start", "previous_acceleration")
        ):
          raise ValueError(
            "Recorded feedback did not reproduce the Teacher nominal state"
          )
        da = np.abs(tick.acceleration - d["acceleration"][t])
        keep = np.isfinite(da)
        sq_action += float(np.square(da[keep]).sum())
        changed_action += int((da[keep] > 1.0e-5).sum())
        total_action += int(keep.sum())
        if keep.any() and float(np.nanmax(da)) > max_action:
          k = int(np.nanargmax(da))
          max_action = float(da[k])
          peak_action = (int(now), k, int(tick.status[k]))
        if events:
          labels = (Repair * len(events))()
          if not parity_only and get(teacher.handle, labels, len(events)):
            teacher._fail()
          for ik, label in zip(tick.ik_events, labels, strict=True):
            i = ik.event_id
            j = ep.event_rows[i]
            if not (
              ik.result == ep.ik["result"][j]
              and ik.admitted == ep.ik["admitted"][j]
              and ik.stamp_ns == ep.ik["stamp_ns"][j]
            ):
              raise ValueError(
                "Diagnostic IK status or timestamp differed from the acting run"
              )
            dq = np.abs(ik.position - ep.ik["position"][j])
            if np.isfinite(dq).any():
              max_ik = max(max_ik, float(np.nanmax(dq)))
            available[i] = bool(label.available)
            exact[i] = label.exact[:]
            repaired[i] = label.repaired[:]
            shift[i] = np.asarray(label.translation)
        cmd = d["body_cmd"][t]
        receipt = ExecutionReceipt(
          tick.sequence,
          cmd[:, 0],
          cmd[:, 1],
          cmd[:, 2],
          d["applied_acceleration"][t],
          d["integration_end_ns"][t],
        )
        try:
          teacher.commit(receipt, independent_student=student)
        except RuntimeError as error:
          if student or "differs from the applied step" not in str(error):
            raise
          # Replaying a recorded Teacher receipt can encounter a different
          # wall-clock solver fallback. Preserve the actual recorded endpoint
          # using the native independent-execution checks and count each use.
          teacher.commit(receipt, independent_student=True)
          fallback_receipt_ticks.append(int(now))
  if max_ik > 1e-6:
    raise ValueError(f"Failed to reproduce recorded IK/action: {max_ik}, {max_action}")
  file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    file,
    target_stamp_ns=ep.stamps,
    available=available,
    exact=exact,
    repaired=repaired,
    translation_base_m=shift,
    max_ik_difference_rad=max_ik,
    max_action_difference_rad_s2=max_action,
    action_rms_difference_rad_s2=np.sqrt(sq_action / max(1, total_action)),
    action_changed_axis_labels=changed_action,
    action_axis_labels=total_action,
    independent_receipt_retry_times_ns=fallback_receipt_ticks,
    peak_action_decision_axis_status=np.array(peak_action or [-1, -1, -1]),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--manifest", type=Path, required=True)
  p.add_argument("--library", type=Path, required=True)
  p.add_argument("--recorded-root", type=Path)
  p.add_argument("--ids", nargs="+", type=int, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--control-parity-only", action="store_true")
  a = p.parse_args()
  m = json.loads(a.manifest.read_text())
  valid = dict(zip(m["groups"]["validation"], m["validation"], strict=True))
  for k in a.ids:
    path = a.manifest.parent / valid[k]
    if a.recorded_root:
      path = a.recorded_root / str(k)
    replay(
      TraceEpisode(path),
      a.out / f"{k}.npz",
      a.library,
      a.recorded_root is not None,
      a.control_parity_only,
    )


if __name__ == "__main__":
  main()
