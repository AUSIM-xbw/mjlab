"""Select one immutable physical specification per process, before registration."""

import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
P0 = HERE / "xmls"
CONFIG = REPO / "configs/mz2603_teacher_20261208"
IK = CONFIG.parent / "mz2603_teacher_a1/analytic_ik_service_node.yaml"
URDF0 = "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
PHYSICS = os.environ.get("MZ2603_PHYSICS", "P0")
if PHYSICS not in ("P0", "P1", "P2"):
  raise ValueError("MZ2603_PHYSICS must be P0, P1 or P2")


def replace_once(text, key, value, count=1):
  if text.count(key) != count:
    raise ValueError(f"Unexpected donor for {key}")
  return text.replace(key, value)


def definitions():
  """Preserve every byte outside the three MIT gains and yaw limit fields."""
  scene = replace_once(
    (P0 / "scene.xml").read_text(), 'range="-0.5 0.5"', 'range="-1.047 1.047"'
  )
  scene = replace_once(scene, 'kp="2000.0" kv="50.0"', 'kp="3000.0" kv="50.0"', 3)
  files = {
    "scene.xml": scene.encode(),
    IK.name: replace_once(
      IK.read_text(),
      "yaw:\n    lower_bound: -0.5\n    upper_bound: 0.5",
      "yaw:\n    lower_bound: -1.047\n    upper_bound: 1.047",
    ).encode(),
    "controller.yaml": replace_once(
      (CONFIG / "controller.yaml").read_text(),
      "Waist1_Joint: {q_min: -0.5, q_max: 0.5,",
      "Waist1_Joint: {q_min: -1.047, q_max: 1.047,",
    ).encode(),
  }
  for name in (URDF0, "mz2603.urdf"):
    data = replace_once(
      (P0 / name).read_text(),
      'lower="-0.5" upper="0.5"',
      'lower="-1.047" upper="1.047"',
    ).encode()
    if name == URDF0:
      name = "source_" + hashlib.sha256(data).hexdigest() + ".urdf"
    files[name] = data
  return files


def materialize(out):
  out.mkdir(parents=True, exist_ok=True)
  for name, data in definitions().items():
    p = out / name
    if p.exists():
      if p.read_bytes() != data:
        raise ValueError(f"Stale P1 asset {p}")
    else:
      with p.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest(), name)
  link = out / "meshes"
  if not link.exists():
    link.symlink_to(P0 / "meshes", target_is_directory=True)
  if link.resolve() != (P0 / "meshes").resolve():
    raise ValueError("Wrong mesh origin")


ACTIVE = P0
URDF = P0 / URDF0
CONTROLLER = CONFIG / "controller.yaml"
A1_IK = IK
NEW = {}
if PHYSICS == "P1":
  ACTIVE = Path(os.environ["MZ2603_P1_ASSETS"]).resolve(strict=True)
  for key, val in definitions().items():
    if (ACTIVE / key).read_bytes() != val:
      raise ValueError(f"Unverified P1 file {key}")
    NEW[key] = hashlib.sha256(val).hexdigest()
  URDF = ACTIVE / next(k for k in NEW if k.startswith("source_"))
  CONTROLLER = ACTIVE / "controller.yaml"
  A1_IK = ACTIVE / IK.name
  if not (ACTIVE / "meshes").samefile(P0 / "meshes"):
    raise ValueError("Wrong mesh origin")


if PHYSICS == "P2":
  import json

  ACTIVE = Path(os.environ["MZ2603_P2_ASSETS"]).resolve(strict=True)
  NEW = json.loads((ACTIVE / "sha.json").read_text())
  for key, digest in NEW.items():
    if hashlib.sha256((ACTIVE / key).read_bytes()).hexdigest() != digest:
      raise ValueError(f"Unverified P2 file {key}")
  URDF = ACTIVE / next(k for k in NEW if k.startswith("source_"))
  CONTROLLER = ACTIVE / "controller.yaml"
  if not (ACTIVE / "meshes").samefile(P0 / "meshes"):
    raise ValueError("Wrong P2 mesh origin")


def fixed_p1():
  root = Path(os.environ["MZ2603_P1_ASSETS"])
  for key, data in definitions().items():
    if (root / key).read_bytes() != data:
      raise ValueError(f"Changed P1 asset {key}")
  return root, next(root.glob("source_*.urdf"))


def expected(previous):
  """Transform only declared asset fingerprints. Binary identities remain locked."""
  if PHYSICS == "P0":
    return previous
  return {
    (URDF.name if k == URDF0 else k): (NEW[URDF.name] if k == URDF0 else NEW.get(k, v))
    for k, v in previous.items()
  }


if __name__ == "__main__":
  materialize(Path(sys.argv[1]))
