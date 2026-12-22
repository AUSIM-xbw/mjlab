"""Per-lane clocks and FFI ownership. No Teacher library is loaded."""

import ctypes as C
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import MZ2603_XML
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  Observer,
  measured,
  normalize,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read

from .commands import ARTIFACTS, checked

PTR = C.c_void_p


class Lane(C.Structure):
  _fields_ = [
    (k, PTR) for k in ("observer", "executor", "stamp", "arrival", "packets")
  ] + [("count", C.c_int32), ("cursor", C.c_int32), ("error", C.c_char * 256)]


def assets(root):
  plan = read(root / "freeze/protocol.json")
  release = root / "release"
  name = "libmz2603_acceleration_executor.so"
  digest = read(release / "bundle.json")["files"][name]
  exe = checked(os.getenv("MZ2603_EXECUTOR", release / name), digest)
  if profile.PHYSICS == "P2":
    frozen, urdf = profile.fixed_p1()
    checked(MZ2603_XML, profile.NEW["scene.xml"])
    return exe, frozen / "controller.yaml", urdf
  hashes = profile.expected(plan["teacher"]["sha256"])
  urdf = MZ2603_XML.with_name(next(k for k in hashes if k.endswith(".urdf")))
  cfg = profile.CONTROLLER
  for path in (urdf, cfg, MZ2603_XML):
    checked(path, hashes[path.name])
  return exe, cfg, urdf


def acceleration_limits(controller: Path) -> np.ndarray:
  """Use the executor's per-joint teleop overrides in compact action order."""
  profiles = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"][
    "trajectory_mpc"
  ]
  common = profiles["common"]["joints"]
  overrides = profiles["teleop"].get("joints", {})
  limits = np.array(
    [(common[j] | overrides.get(j, {}))["max_acceleration"] for j in JOINT_NAMES],
    dtype=np.float64,
  )
  if not np.isfinite(limits).all() or (limits <= 0).any():
    raise ValueError("Expected positive finite joint acceleration limits")
  return limits


def bridge_path():
  return Path(
    os.getenv(
      "MZ2603_RL_NATIVE", ARTIFACTS / "mz2603_rl_phase0_20261212/native/teleop.so"
    )
  )


def reacquire_dir():
  return observer_dir(train_reacquire=True)


class NativeBatch:
  def __init__(self, root, n, threads, stack: ExitStack, *, train_reacquire=False):
    self.n = n
    self.threads = min(threads, n)
    if self.threads < 1:
      raise ValueError("Expected positive parallelism")
    self.dll = C.CDLL(str(bridge_path().resolve()))
    self.dll.rl_lane_size.restype = C.c_size_t
    if self.dll.rl_lane_size() != C.sizeof(Lane):
      raise RuntimeError("Invalid teleop ABI")
    self.dll.rl_observe.argtypes = [PTR, PTR, C.c_int] + [PTR] * 4
    self.dll.rl_observe.restype = None
    self.dll.rl_execute.argtypes = [PTR] * 3 + [C.c_int] * 2 + [PTR] * 5
    self.dll.rl_execute.restype = C.c_int
    self.lanes = (Lane * n)()
    self.release = root / "release"
    self.observer_root = observer_dir(train_reacquire=train_reacquire)
    hashes = read(self.release / "contract.json")["files"]
    checked(self.release / "normalization.npz", hashes["normalization.npz"])
    with np.load(self.release / "normalization.npz") as f:
      self.scale = dict(f)
    self.rule = DetachmentRule.from_config()
    bounds = np.column_stack((self.rule.lower, self.rule.upper))
    self.hosts: dict[int, Observer] = {}
    self.records = {}
    stack.callback(self.close_hosts)
    paths = assets(root)
    self.max_acceleration = acceleration_limits(paths[1])
    for lane in self.lanes:
      executor = stack.enter_context(
        NativeAccelerationExecutor(
          *paths, effective_limits=bounds, recovery_limit_rad=0.030
        )
      )
      lane.executor = executor.handle
      self.executor = executor.dll

  def close_hosts(self):
    for host in self.hosts.values():
      host.close()
    self.hosts.clear()

  def reset(self, i, rec):
    if i in self.hosts:
      self.hosts[i].close()
    self.records[i] = rec  # Pin all packet arrays for the lifetime of the C pointers.
    host = self.hosts[i] = Observer(self.observer_root)
    lane = self.lanes[i]
    lane.observer, lane.cursor, lane.error = host.ptr, 0, b""
    lane.stamp, lane.arrival = rec.stamp.ctypes.data, rec.arrival.ctypes.data
    lane.packets, lane.count = rec.targets.ctypes.data, len(rec.stamp)

  def observe(self, steps, state, receipt):
    x = np.empty((self.n, 512), np.float32)
    host = np.empty((self.n, 4), np.int32)
    z = measured(state, receipt)
    self.dll.rl_observe(
      self.hosts[0].lib.observe,
      self.lanes,
      self.n,
      steps.ctypes.data,
      z.ctypes.data,
      x.ctypes.data,
      host.ctypes.data,
    )
    return np.ascontiguousarray(normalize(x, self.scale)[:, :384]), host

  def execute(self, steps, actions, previous):
    if actions.shape != (self.n, 16) or not np.isfinite(actions).all():
      raise ValueError("Expected finite [num_envs,16] acceleration")
    actions = np.ascontiguousarray(actions, dtype=np.float64)
    result = np.empty((self.n, 4, 16), np.float64)
    flags = np.empty((self.n, 16), np.int32)
    if self.dll.rl_execute(
      self.executor.mz2603_executor_step_report_16,
      self.executor.mz2603_executor_error,
      self.lanes,
      self.n,
      self.threads,
      *(x.ctypes.data for x in (steps, actions, previous, result, flags)),
    ):
      raise RuntimeError(
        [(i, lane.error) for i, lane in enumerate(self.lanes) if lane.error]
      )
    return result, flags
