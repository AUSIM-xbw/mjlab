"""The only executed integration/target-feedforward path."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

from .commands import CONTROL_NS, JOINT_NAMES
from .native import (
  DoublePtr,
  ExecutionReceipt,
  Status,
  TeacherTick,
  TimePtr,
  bind,
  double_ptr,
  doubles,
  field,
  time_ptr,
  urdf_bounds,
)

N = len(JOINT_NAMES)


class _Command(C.Structure):
  _fields_ = [
    (name, C.c_double * N)
    for name in ("position", "velocity", "effort", "acceleration")
  ] + [("endpoint_ns", C.c_int64 * N)]


class NativeAccelerationExecutor:
  """Apply acceleration from an explicit integration state.

  No second integrated history: each successful call returns the authoritative
  endpoint. A standalone caller can keep that state without a teacher.
  """

  def __init__(self, library: Path, controller_config: Path, urdf: Path):
    self.dll = C.CDLL(str(library.resolve()))
    if (
      not hasattr(self.dll, "mz2603_executor_step_16")
      or bind(self.dll, "mz2603_executor_abi_version", (), C.c_int)() != 2
    ):
      raise RuntimeError(
        "Rebuild the acceleration executor (ABI 2 with the replay clock)"
      )
    ptr = C.c_void_p
    for name, args, result in (
      ("error", (), C.c_char_p),
      ("joint_name_16", (C.c_int32,), C.c_char_p),
      ("create_16", (C.c_char_p, C.c_char_p, DoublePtr), ptr),
      ("destroy", (ptr,), None),
      (
        "step_16",
        (
          ptr,
          DoublePtr,
          DoublePtr,
          DoublePtr,
          TimePtr,
          TimePtr,
          DoublePtr,
          DoublePtr,
          DoublePtr,
          TimePtr,
          C.POINTER(_Command),
        ),
        C.c_int,
      ),
    ):
      bind(self.dll, "mz2603_executor_" + name, args, result)
    names = tuple(self.dll.mz2603_executor_joint_name_16(i).decode() for i in range(N))
    if names != JOINT_NAMES:
      raise ValueError(f"Executor joint order differs from MZ2603: {names}")
    bounds = urdf_bounds(urdf, JOINT_NAMES)
    self.handle = self.dll.mz2603_executor_create_16(
      os.fsencode(controller_config.resolve()),
      os.fsencode(urdf.resolve()),
      double_ptr(bounds),
    )
    if not self.handle:
      self._fail()

  def _fail(self):
    raise RuntimeError(self.dll.mz2603_executor_error().decode(errors="replace"))

  def close(self):
    if self.handle:
      self.dll.mz2603_executor_destroy(self.handle)
      self.handle = None

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def execute(self, tick: TeacherTick, acceleration) -> ExecutionReceipt:
    if not tick.command_valid or np.any(tick.status == Status.INVALID):
      raise RuntimeError("No valid teacher command to execute")
    # Original hold/brake/reuse decisions are not overridable by a policy.
    period = np.ascontiguousarray(
      np.where(tick.status == Status.TRACKING, tick.period_ns, 0), dtype=np.int64
    )
    return self._execute(
      tick.sequence,
      tick.position_start,
      tick.velocity_start,
      acceleration,
      tick.start_ns,
      period,
      tick.position,
      tick.velocity,
      tick.acceleration,
      tick.endpoint_ns,
    )

  def integrate(
    self,
    acceleration,
    position_start,
    velocity_start,
    start_ns,
    *,
    sequence: int,
  ) -> ExecutionReceipt:
    """Execute a standalone 5 ms control step using the original joint limits."""
    start = np.ascontiguousarray(np.broadcast_to(start_ns, (N,)), dtype=np.int64)
    position = doubles(position_start, (N,))
    velocity = doubles(velocity_start, (N,))
    return self._execute(
      sequence,
      position,
      velocity,
      acceleration,
      start,
      np.full(N, CONTROL_NS, dtype=np.int64),
      position,
      velocity,
      np.zeros(N),
      start,
    )

  def _execute(
    self,
    sequence,
    position,
    velocity,
    acceleration,
    start,
    period,
    hold_position,
    hold_velocity,
    hold_acceleration,
    hold_endpoint,
  ) -> ExecutionReceipt:
    if not self.handle:
      raise RuntimeError("Executor is closed")
    a = doubles(acceleration, (N,))
    if not np.isfinite(a).all():
      raise ValueError("Expected a finite acceleration for every controlled axis")
    raw = _Command()
    if self.dll.mz2603_executor_step_16(
      self.handle,
      double_ptr(position),
      double_ptr(velocity),
      double_ptr(a),
      time_ptr(start),
      time_ptr(period),
      double_ptr(hold_position),
      double_ptr(hold_velocity),
      double_ptr(hold_acceleration),
      time_ptr(hold_endpoint),
      C.byref(raw),
    ):
      self._fail()
    return ExecutionReceipt(
      sequence,
      *(
        field(raw, name)
        for name in ("position", "velocity", "effort", "acceleration", "endpoint_ns")
      ),
    )
