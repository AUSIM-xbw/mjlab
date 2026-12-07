"""Offline access to the original controller for causal attribution experiments."""

import ctypes as C
import os

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES

from .commands import CONTROL_NS, JOINT_NAMES, PLAYBACK_NS
from .native import (
  REFERENCE_NODES,
  DoublePtr,
  NativeController,
  TimePtr,
  bind,
  double_ptr,
  doubles,
  time_ptr,
  urdf_bounds,
)

N = len(JOINT_NAMES)
IntPtr = C.POINTER(C.c_int32)


class NativeDiagnosticController(NativeController):
  """The regular stream, with an optional per-call change to explicit inputs."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    dll = self.dll
    native = dll.mz2603_teacher_step
    self._diagnostic_step = bind(
      dll,
      "mz2603_diagnostic_step",
      (*native.argtypes, DoublePtr, TimePtr, DoublePtr, DoublePtr),
      C.c_int,
    )
    self._override = None

  def diagnostic_tick(self, now, q, v, events, *, ik_q=None, ref_q=None, ref_v=None):
    ik = None if ik_q is None or not events else doubles(ik_q, (len(events), N))
    if ref_q is None:
      refs = None
    else:
      stamps = now - PLAYBACK_NS + CONTROL_NS * np.arange(REFERENCE_NODES)
      shape = (REFERENCE_NODES, N)
      refs = (stamps, doubles(ref_q, shape), doubles(ref_v, shape))
    if ik is None and refs is None:
      return self.teacher_tick(now, q, v, events)
    self._override = (ik, refs)
    try:
      return self.teacher_tick(now, q, v, events)
    finally:
      self._override = None

  def _native_step(self, *args):
    if self._override is None:
      return super()._native_step(*args)
    ik, refs = self._override
    grid = (
      (None, None, None)
      if refs is None
      else (
        time_ptr(refs[0]),
        double_ptr(refs[1]),
        double_ptr(refs[2]),
      )
    )
    return self._diagnostic_step(*args, None if ik is None else double_ptr(ik), *grid)


class _ProbeAxis(C.Structure):
  _fields_ = [
    ("acceleration", C.c_double),
    ("max_abs_a", C.c_double),
    ("max_abs_v", C.c_double),
    ("endpoint_q", C.c_double),
    ("endpoint_v", C.c_double),
    ("status", C.c_int32),
    ("active_constraints", C.c_int32),
  ]


class NativeMpcProbe:
  """Native per-axis re-solves with independent workspaces per perturbation."""

  def __init__(self, library, controller_config, urdf):
    self.dll = C.CDLL(str(library.resolve()))
    ptr = C.c_void_p
    create = bind(
      self.dll, "mz2603_diagnostic_mpc_create", (C.c_char_p, DoublePtr), ptr
    )
    self._destroy = bind(self.dll, "mz2603_diagnostic_mpc_destroy", (ptr,), None)
    self._solve = bind(
      self.dll,
      "mz2603_diagnostic_mpc_solve",
      (
        ptr,
        TimePtr,
        TimePtr,
        DoublePtr,
        DoublePtr,
        DoublePtr,
        IntPtr,
        TimePtr,
        DoublePtr,
        DoublePtr,
        C.POINTER(_ProbeAxis),
      ),
      C.c_int,
    )
    self._error = bind(self.dll, "mz2603_error", (), C.c_char_p)
    limits = urdf_bounds(urdf, POLICY_JOINT_NAMES)
    self.handle = create(os.fsencode(controller_config.resolve()), double_ptr(limits))
    if not self.handle:
      raise RuntimeError(self._error().decode())

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self._destroy(self.handle)
    self.handle = None

  def solve(self, tick, *, q=None, v=None, ref_q=None, ref_v=None):
    start = np.ascontiguousarray(tick.start_ns, dtype=np.int64)
    period = np.ascontiguousarray(tick.period_ns, dtype=np.int64)
    stamps = np.ascontiguousarray(tick.reference_stamp_ns, dtype=np.int64)
    shape = (N, REFERENCE_NODES)
    q = doubles(tick.position_start if q is None else q, (N,))
    v = doubles(tick.velocity_start if v is None else v, (N,))
    a = doubles(tick.previous_acceleration, (N,))
    q_ref = doubles(tick.reference_position if ref_q is None else ref_q, shape)
    v_ref = doubles(tick.reference_velocity if ref_v is None else ref_v, shape)
    count = np.ascontiguousarray(tick.reference_count, dtype=np.int32)
    result = (_ProbeAxis * N)()
    if self._solve(
      self.handle,
      time_ptr(start),
      time_ptr(period),
      double_ptr(q),
      double_ptr(v),
      double_ptr(a),
      count.ctypes.data_as(IntPtr),
      time_ptr(stamps),
      double_ptr(q_ref),
      double_ptr(v_ref),
      result,
    ):
      raise RuntimeError(self._error().decode())
    return np.ctypeslib.as_array(result).copy()
