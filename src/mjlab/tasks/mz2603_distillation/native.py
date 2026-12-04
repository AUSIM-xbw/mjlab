"""Streaming production IK/MPC, with an explicit executed-state receipt."""

import ctypes as C
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES

from .commands import AXES, CONTROL_NS, JOINT_NAMES, PoseEvent

MODEL_AXES = len(POLICY_JOINT_NAMES)
BODY_AXES = len(PUBLIC_JOINT_NAMES)
REFERENCE_NODES = 13
ROLL = POLICY_JOINT_NAMES.index("Waist3_Joint")
DoublePtr = C.POINTER(C.c_double)
TimePtr = C.POINTER(C.c_int64)


class Status(IntEnum):
  INVALID = 0
  TRACKING = 1
  HOLD = 2
  BRAKING = 3
  REUSED = 4


class _TeacherFrame(C.Structure):
  _fields_ = (
    [(name, C.c_double * BODY_AXES) for name in ("position", "velocity", "effort")]
    + [(name, C.c_double * MODEL_AXES) for name in
       ("acceleration", "position_start", "velocity_start")]
    + [(name, C.c_int64 * MODEL_AXES) for name in ("playback", "start", "period", "feedback")]
    + [
      ("status", C.c_int32 * MODEL_AXES),
      ("ik_stamp", C.c_int64),
      ("ik_result", C.c_int32),
      ("ik_admitted", C.c_int32),
      ("command_valid", C.c_int32),
      ("ik_reason", C.c_char * 160),
      ("previous_acceleration", C.c_double * MODEL_AXES),
      ("endpoint", C.c_int64 * MODEL_AXES),
      ("reference_count", C.c_int32 * MODEL_AXES),
      ("reference_stamp", (C.c_int64 * REFERENCE_NODES) * MODEL_AXES),
      ("reference_position", (C.c_double * REFERENCE_NODES) * MODEL_AXES),
      ("reference_velocity", (C.c_double * REFERENCE_NODES) * MODEL_AXES),
      ("sequence", C.c_uint64),
    ]
  )


class _IkDiagnostics(C.Structure):
  _fields_ = [
    ("position", C.c_double * MODEL_AXES),
    ("elbow_angle", C.c_double * 2),
    ("residual", (C.c_double * 2) * 2),
  ]


@dataclass(frozen=True)
class TeacherTick:
  sequence: int
  command_valid: bool
  position: np.ndarray
  velocity: np.ndarray
  effort: np.ndarray
  acceleration: np.ndarray
  position_start: np.ndarray
  velocity_start: np.ndarray
  previous_acceleration: np.ndarray
  reference_time_ns: np.ndarray
  start_ns: np.ndarray
  period_ns: np.ndarray
  endpoint_ns: np.ndarray
  feedback_stamp_ns: np.ndarray
  status: np.ndarray
  reference_count: np.ndarray
  reference_stamp_ns: np.ndarray
  reference_position: np.ndarray
  reference_velocity: np.ndarray
  roll_endpoint_ns: int
  ik_stamp_ns: int
  ik_result: int
  ik_admitted: bool
  ik_reason: str
  ik_position: np.ndarray
  ik_elbow_angle: np.ndarray
  ik_residual: np.ndarray


@dataclass(frozen=True)
class ExecutionReceipt:
  sequence: int
  position: np.ndarray
  velocity: np.ndarray
  effort: np.ndarray
  acceleration: np.ndarray
  endpoint_ns: np.ndarray


def bind(dll, name, args, result):
  fn = getattr(dll, name)
  fn.argtypes = args
  fn.restype = result
  return fn


def doubles(value, shape):
  a = np.ascontiguousarray(value, dtype=np.float64)
  if a.shape != shape:
    raise ValueError(f"Expected {shape}, got {a.shape}")
  return a


def double_ptr(value):
  return value.ctypes.data_as(DoublePtr)


def time_ptr(value):
  return value.ctypes.data_as(TimePtr)


def field(raw, name):
  return np.array(getattr(raw, name), copy=True)


def urdf_bounds(urdf: Path, names):
  limits = {
    joint.attrib["name"]: joint.find("limit")
    for joint in ET.parse(urdf).getroot().findall("joint")
  }
  return np.array(
    [(float(limits[name].attrib["lower"]), float(limits[name].attrib["upper"]))
     for name in names], dtype=np.float64,
  )


class NativeController:
  """One continuous teacher context per episode.

  The reference-only mode is solely for parity tests: the original streaming
  controller commits its own action. The production pipeline commits the
  independent executor receipt before the next pose/decision event.
  """

  def __init__(self, library: Path, ik_config: Path, controller_config: Path,
               urdf: Path, *, reference_only: bool = False):
    self.dll = C.CDLL(str(library.resolve()))
    if bind(self.dll, "mz2603_stream_abi_version", (), C.c_int)() != 2:
      raise RuntimeError("Rebuild the streaming teacher (ABI 2)")
    ptr = C.c_void_p
    for name, args, result in (
      ("error", (), C.c_char_p),
      ("joint_name", (C.c_int,), C.c_char_p),
      ("create_stream", (C.c_char_p,) * 3 + (DoublePtr,), ptr),
      ("destroy", (ptr,), None),
      ("reset", (ptr,), C.c_int),
      ("playback_delay", (ptr,), C.c_double),
      ("ik_offset", (ptr,), C.c_int64),
      ("solver_workers", (ptr,), C.c_int),
      ("teacher_tick", (ptr, C.c_int64, DoublePtr, DoublePtr, DoublePtr,
                        C.c_int64, C.c_int64, C.POINTER(_TeacherFrame)), C.c_int),
      ("teacher_ik_diagnostics", (ptr, C.POINTER(_IkDiagnostics)), None),
      ("commit_execution", (ptr, C.c_uint64, DoublePtr, DoublePtr, DoublePtr,
                            TimePtr), C.c_int),
    ):
      bind(self.dll, "mz2603_" + name, args, result)
    names = tuple(self.dll.mz2603_joint_name(i).decode() for i in range(BODY_AXES))
    if names != PUBLIC_JOINT_NAMES:
      raise ValueError(f"Teacher joint order differs from MZ2603: {names}")
    bounds = urdf_bounds(urdf, POLICY_JOINT_NAMES)
    self.handle = self.dll.mz2603_create_stream(
      *(os.fsencode(p.resolve()) for p in (ik_config, controller_config, urdf)),
      double_ptr(bounds),
    )
    if not self.handle:
      self._fail()
    self.reference_only = reference_only
    self.pending: TeacherTick | None = None
    self.playback_delay_ns = round(self.dll.mz2603_playback_delay(self.handle) * 1e9)
    self.ik_offset_ns = self.dll.mz2603_ik_offset(self.handle)
    self.solver_workers = self.dll.mz2603_solver_workers(self.handle)
    self.decision_ns = -CONTROL_NS

  def _fail(self):
    raise RuntimeError(self.dll.mz2603_error().decode(errors="replace"))

  def close(self):
    if self.handle:
      self.dll.mz2603_destroy(self.handle)
      self.handle = None

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def reset(self):
    if self.dll.mz2603_reset(self.handle):
      self._fail()
    self.pending = None
    self.decision_ns = -CONTROL_NS

  def teacher_tick(self, decision_ns: int, position, velocity,
                   event: PoseEvent | None = None) -> TeacherTick:
    if self.pending is not None:
      raise RuntimeError("Commit the previous execution before the next teacher tick")
    if decision_ns != self.decision_ns + CONTROL_NS:
      raise ValueError("Teacher requires consecutive 5 ms decisions")
    q = doubles(position, (BODY_AXES,))
    v = doubles(velocity, (BODY_AXES,))
    pose = None if event is None else doubles(event.pose, (3, 7))
    raw, ik = _TeacherFrame(), _IkDiagnostics()
    if self.dll.mz2603_teacher_tick(
      self.handle, decision_ns, double_ptr(q), double_ptr(v),
      None if pose is None else double_ptr(pose),
      0 if event is None else event.stamp_ns,
      0 if event is None else event.available_ns, C.byref(raw),
    ):
      self._fail()
    self.dll.mz2603_teacher_ik_diagnostics(self.handle, C.byref(ik))
    self.decision_ns = decision_ns

    def compact(name):
      return field(raw, name)[AXES]

    tick = TeacherTick(
      raw.sequence, bool(raw.command_valid),
      *(compact(name) for name in (
        "position", "velocity", "effort", "acceleration", "position_start",
        "velocity_start", "previous_acceleration", "playback", "start", "period",
        "endpoint", "feedback", "status", "reference_count", "reference_stamp",
        "reference_position", "reference_velocity",
      )),
      int(raw.endpoint[ROLL]), raw.ik_stamp, raw.ik_result, bool(raw.ik_admitted),
      raw.ik_reason.decode(errors="replace"), field(ik, "position")[AXES],
      field(ik, "elbow_angle"), field(ik, "residual"),
    )
    if tick.command_valid and (
      abs(raw.position[ROLL]) > 1e-10 or abs(raw.velocity[ROLL]) > 1e-10
      or abs(raw.acceleration[ROLL]) > 1e-10
    ):
      raise RuntimeError("Teacher produced a nonzero command for the locked roll")
    if not self.reference_only:
      self.pending = tick
    return tick

  def commit(self, receipt: ExecutionReceipt):
    tick = self.pending
    if tick is None or tick.sequence != receipt.sequence:
      raise ValueError("Execution receipt does not belong to the pending teacher tick")
    def expand(value, roll_value=0, dtype=np.float64):
      result = np.empty(MODEL_AXES, dtype=dtype)
      result[AXES] = value
      result[ROLL] = roll_value
      return result
    q, v, a = (expand(value) for value in
               (receipt.position, receipt.velocity, receipt.acceleration))
    endpoint = expand(receipt.endpoint_ns, tick.roll_endpoint_ns, np.int64)
    if self.dll.mz2603_commit_execution(
      self.handle, receipt.sequence, double_ptr(q), double_ptr(v), double_ptr(a),
      time_ptr(endpoint),
    ):
      self._fail()
    self.pending = None
