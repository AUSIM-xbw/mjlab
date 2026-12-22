"""The 200 Hz MZ2603 teleoperation teachers, independent of policy weights."""

import ctypes as C
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import profile

from .executor_native import NativeAccelerationExecutor
from .native import NativeController
from .unified.timed.corpus import read, sha

CONFIG = Path(__file__).resolve().parents[4] / "configs/mz2603_teacher_20261208"
A1_BUILD = Path("artifacts/mz2603_teacher_a1_union_20261215/native")
A1_IK_COMMIT = "4992b2d9a763b995baefaa13e9dd91479c8020c7"


def ik_diagnostics(labels, processed: int) -> dict[str, int]:
  """Count input events, not decision ticks. A held point can be admitted by MPC."""
  result = labels["ik_result"][:processed]
  admitted = labels["ik_admitted"][:processed] != 0
  q = labels["ik_q"][:processed]
  if (
    result.shape != (processed,)
    or admitted.shape != result.shape
    or q.shape != (processed, 16)
  ):
    raise ValueError("Inconsistent Teacher IK event count or axes")
  complete = np.isfinite(q).all(axis=1)
  failed = result == 3
  return {
    "events": processed,
    "exact": int((result == 1).sum()),
    "approximate": int((result == 2).sum()),
    "no_solution": int(failed.sum()),
    "incomplete_q": int((~complete).sum()),
    "not_admitted": int((~admitted).sum()),
    "admitted_without_solution": int((failed & admitted).sum()),
  }


@dataclass(frozen=True)
class TeacherFiles:
  revision: str
  native: Path
  ik: Path
  executor: Path
  controller: Path
  urdf: Path
  provenance: dict

  @contextmanager
  def open(self, *, origin_ns: int = 1_000_000_000):
    """Own an independent Teacher and receipt executor for one trajectory."""
    with (
      NativeController(
        self.native, self.ik, self.controller, self.urdf, origin_ns=origin_ns
      ) as teacher,
      NativeAccelerationExecutor(self.executor, self.controller, self.urdf) as executor,
    ):
      if teacher.playback_delay_ns != 25_000_000 or teacher.ik_offset_ns != 0:
        raise ValueError("Expected 25 ms playback and original IK target stamps")
      yield teacher, executor


def teacher_files(root: Path | None = None, revision: str = "A1") -> TeacherFiles:
  """Bind solver, IK configuration and receipt executor as one versioned unit."""
  home = Path(os.getenv("MZ2603_LAB_HOME", Path.home() / "mjlab_mz2603"))
  if revision == "A2":
    if profile.PHYSICS != "P2":
      raise ValueError("A2 requires P2")
    native = Path(os.environ["MZ2603_A2_NATIVE"])
    path = native / "libmz2603_distillation_native.so"
    exe = native / "libmz2603_acceleration_executor.so"
    pins = read(native / "sha.json")
    for f in (path, exe):
      if sha(f) != pins[f.name]:
        raise ValueError(f"Changed A2 library {f}")
    dll = C.CDLL(str(path))
    commit = "6deb116bd8eb453c0e0ceeacb9c3212fd67687c8"
    for fn, value in (
      (dll.mz2603_teacher_revision, "A2"),
      (dll.mz2603_teacher_ik_source_commit, commit),
    ):
      fn.restype = C.c_char_p
      if fn() != value.encode():
        raise ValueError("A2 revision mismatch")
    provenance = dict(
      label="A2@P2",
      revision="A2",
      physics="P2",
      ik_source_commit=commit,
      sha256=pins | profile.NEW,
    )
    return TeacherFiles(
      revision,
      path,
      profile.ACTIVE / profile.IK.name,
      exe,
      profile.CONTROLLER,
      profile.URDF,
      provenance,
    )
  if root is None:
    root = Path(
      os.getenv("MZ2603_H50_ROOT", home / "artifacts/mz2603_pure_mlp_20261212")
    )
  meta = read(root / "freeze/protocol.json")
  paths = read(Path(meta["base"]) / "reference/inputs.json")
  path = Path(paths["native"]["path"])
  exe = path.with_name("libmz2603_acceleration_executor.so")
  ik = CONFIG / "analytic_ik_service_node.yaml"
  provenance = meta["teacher"]
  provenance["revision"] = revision
  hashes = provenance["sha256"]
  if revision == "A1":
    path = Path(os.getenv("MZ2603_A1_NATIVE", home / A1_BUILD)).resolve() / path.name
    ik = CONFIG.parent / "mz2603_teacher_a1" / ik.name
    if not path.is_file():
      raise FileNotFoundError(f"Run scripts/mz2603_rl.sh build-teacher for {path}")
    seal = path.with_name("teacher.sha256")
    if not seal.is_file() or seal.read_text().strip() != f"{sha(path)}  {path.name}":
      raise ValueError("Unverified A1 library. Run scripts/mz2603_rl.sh build-teacher")
    dll = C.CDLL(str(path))
    identify = getattr(dll, "mz2603_teacher_revision", None)
    if identify is None:
      raise ValueError("Missing A1 revision marker on Teacher library")
    identify.restype = C.c_char_p
    if identify() != b"A1":
      raise ValueError("Wrong Teacher revision for A1")
    # Both generations report A1. An old build can still have a valid local seal.
    source = getattr(dll, "mz2603_teacher_ik_source_commit", None)
    if source is not None:
      source.restype = C.c_char_p
    if source is None or source() != A1_IK_COMMIT.encode():
      raise ValueError("Stale A1 IK library. Run scripts/mz2603_rl.sh build-teacher")
    provenance["base_teacher_commit"] = provenance.pop("teacher_commit")
    provenance["ik_source_commit"] = A1_IK_COMMIT
    hashes[path.name] = sha(path)
    hashes[ik.name] = "428b5f243d0c4a0f0b8470fcf39d17747ee66945bf64534d6436846580673901"
  elif revision != "A0":
    raise ValueError(f"Unknown Teacher revision {revision}")
  if profile.PHYSICS == "P1":
    if revision != "A1":
      raise ValueError("P1 requires A1")
    ik = profile.A1_IK
    provenance["physics"] = "P1"
    provenance["label"] = "A1@P1"
    hashes = provenance["sha256"] = profile.expected(hashes)
  urdf, controller = profile.URDF, profile.CONTROLLER
  if profile.PHYSICS == "P2":
    if revision != "A1":
      raise ValueError("Expected A1 or A2")
    p1, urdf = profile.fixed_p1()
    ik = p1 / ik.name
    controller = p1 / "controller.yaml"
    provenance.update(physics="P2", label="A1@P2", executor="P1")
    hashes = provenance["sha256"] = {
      k: v for k, v in hashes.items() if not k.startswith("source_")
    }
    for f in (controller, ik, urdf):
      hashes[f.name] = sha(f)
  for f in (path, exe, ik, controller, urdf):
    if sha(f) != hashes[f.name]:
      raise ValueError(f"Changed teacher asset {f}")
  return TeacherFiles(revision, path, ik, exe, controller, urdf, provenance)
