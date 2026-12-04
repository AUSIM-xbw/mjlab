"""The only executed integration/target-feedforward path."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

from .commands import JOINT_NAMES
from .native import (
  DoublePtr, ExecutionReceipt, Status, TeacherTick, TimePtr, bind,
  double_ptr, doubles, field, time_ptr, urdf_bounds,
)

N = len(JOINT_NAMES)


class _Command(C.Structure):
  _fields_ = [
    (name, C.c_double * N)
    for name in ("position", "velocity", "effort", "acceleration")
  ] + [("endpoint_ns", C.c_int64 * N)]


class NativeAccelerationExecutor:
  """Apply a selected acceleration from the teacher's exact execution start.

  No second integrated history: each successful call returns the authoritative
  endpoint, which must be committed to the streaming teacher before advancing.
  """

  def __init__(self, library: Path, controller_config: Path, urdf: Path):
    self.dll = C.CDLL(str(library.resolve()))
    if bind(self.dll, "mz2603_executor_abi_version", (), C.c_int)() != 2:
      raise RuntimeError("Rebuild the acceleration executor (ABI 2)")
    ptr = C.c_void_p
    for name, args, result in (
      ("error", (), C.c_char_p),
      ("joint_name_16", (C.c_int32,), C.c_char_p),
      ("create_16", (C.c_char_p, C.c_char_p, DoublePtr), ptr),
      ("destroy", (ptr,), None),
      ("execute_16", (ptr, DoublePtr, DoublePtr, DoublePtr, TimePtr, TimePtr,
                     DoublePtr, DoublePtr, DoublePtr, TimePtr, C.POINTER(_Command)), C.c_int),
    ):
      bind(self.dll, "mz2603_executor_" + name, args, result)
    names = tuple(self.dll.mz2603_executor_joint_name_16(i).decode() for i in range(N))
    if names != JOINT_NAMES:
      raise ValueError(f"Executor joint order differs from MZ2603: {names}")
    bounds = urdf_bounds(urdf, JOINT_NAMES)
    self.handle = self.dll.mz2603_executor_create_16(
      os.fsencode(controller_config.resolve()), os.fsencode(urdf.resolve()),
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
    a = doubles(acceleration, (N,))
    # Original hold/brake/reuse decisions are not overridable by a policy.
    period = np.ascontiguousarray(
      np.where(tick.status == Status.TRACKING, tick.period_ns, 0), dtype=np.int64
    )
    raw = _Command()
    if self.dll.mz2603_executor_execute_16(
      self.handle, double_ptr(tick.position_start), double_ptr(tick.velocity_start),
      double_ptr(a), time_ptr(tick.start_ns), time_ptr(period),
      double_ptr(tick.position), double_ptr(tick.velocity),
      double_ptr(tick.acceleration), time_ptr(tick.endpoint_ns), C.byref(raw),
    ):
      self._fail()
    return ExecutionReceipt(tick.sequence, *(field(raw, name) for name in
      ("position", "velocity", "effort", "acceleration", "endpoint_ns")))
