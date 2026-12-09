"""Measured arm-angle initialization using the frozen Express FK geometry."""

import ctypes as c
import os
from pathlib import Path

import numpy as np


class MeasuredArmAngles:
  """A reset-time geometry adapter with no IK solve or Teacher state."""

  def __init__(self, library: Path, ik_config: Path):
    dll = c.CDLL(str(library.resolve()))
    ptr, floats = c.c_void_p, c.POINTER(c.c_float)
    self.create = dll.mz2603_measured_arm_angles_create
    self.create.argtypes, self.create.restype = (c.c_char_p,), ptr
    self.destroy = dll.mz2603_measured_arm_angles_destroy
    self.destroy.argtypes, self.destroy.restype = (ptr,), None
    self.measure = dll.mz2603_measured_arm_angles_seed
    self.measure.argtypes, self.measure.restype = (ptr, floats, floats), c.c_int
    self.handle = self.create(os.fsencode(ik_config.resolve()))
    if not self.handle:
      raise ValueError(f"Could not load MZ2603 arm geometry from {ik_config}")

  def __call__(self, q):
    q = np.ascontiguousarray(q, dtype=np.float32)
    if not self.handle or q.shape != (16,) or not np.isfinite(q).all():
      raise ValueError("Measured arm-angle seed requires a finite 16-axis posture")
    result = np.empty(4, dtype=np.float32)
    ptr = c.POINTER(c.c_float)
    if self.measure(self.handle, q.ctypes.data_as(ptr), result.ctypes.data_as(ptr)):
      raise ValueError("Measured posture has singular Express arm-angle geometry")
    return result

  def close(self):
    if self.handle:
      self.destroy(self.handle)
      self.handle = None

  def __enter__(self):
    return self

  def __exit__(self, *_):
    self.close()
