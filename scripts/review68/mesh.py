"""Compile the actual fixed-base visual bodies, not collision proxies or IK."""

import base64
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603 import profile

from .shared import encode, read, sha

SCENE = profile.ACTIVE / "scene.xml"


def vec(node, key, fallback="0 0 0"):
  return np.fromstring(node.get(key, fallback), sep=" ")


def quat(node):
  return vec(node, "quat", "1 0 0 0")[[1, 2, 3, 0]]


def triangles(mesh, geom):
  path = SCENE.parent / mesh.attrib["file"]
  stl = path.read_bytes()
  count = int.from_bytes(stl[80:84], "little")
  dtype = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
  records = np.frombuffer(stl, offset=84, dtype=dtype)
  if count != len(records) or not count:
    raise ValueError(f"Expected binary STL: {path}")
  points = records["points"].reshape(-1, 3) * vec(mesh, "scale", "1 1 1")
  points = Rotation.from_quat(quat(geom)).apply(points) + vec(geom, "pos")
  p, q, r = points.reshape(-1, 3, 3).transpose(1, 0, 2)
  normal = np.cross(q - p, r - p)
  normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
  faces = np.column_stack([points, np.repeat(normal, 3, axis=0)]).astype("<f4")
  return dict(
    file=path.name,
    sha256=sha(path),
    triangles=count,
    bounds=[points.min(0), points.max(0)],
    vertices=base64.b64encode(faces.tobytes()).decode("ascii"),
  )


def pack(out):
  manifest = read(out / "manifest.json")
  scene_hash = manifest["contract"]["assets"]["teacher"]["sha256"]["scene.xml"]
  if sha(SCENE) != scene_hash:
    raise ValueError("Visual kinematics do not match the physical replay")
  axes = list(manifest["contract"]["axes"])
  joints = [*axes[:2], "Waist3_Joint", *axes[2:], "Head1_Joint", "Head2_Joint"]
  xml = ET.parse(SCENE)
  meshes = {el.attrib["name"]: el for el in xml.findall("asset/mesh")}
  nodes = []

  def add(body, parent):
    name = body.attrib["name"]
    # The simulator removes viewer mocap. Hidden tendon drivers have no
    # visual geometry or published q, and cannot be inferred from a command.
    if body.get("mocap") == "true" or name.startswith("tendon_motor_"):
      return
    node = dict(name=name, parent=parent, p=vec(body, "pos"), q=quat(body), meshes=[])
    joint = body.find("joint")
    if joint is not None:
      if joint.get("type") != "hinge" or np.any(vec(joint, "pos") != 0):
        raise ValueError("Expected revolute joints at link origin")
      node.update(axis=vec(joint, "axis"), index=joints.index(joint.attrib["name"]))
    for geom in body.findall("geom"):
      if geom.get("group") == "1" and geom.get("type") == "mesh":
        node["meshes"].append(triangles(meshes[geom.attrib["mesh"]], geom))
    current = len(nodes)
    nodes.append(node)
    for child in body.findall("body"):
      add(child, current)

  root = xml.find("worldbody/body[@name='base_link']")
  if root is None:
    raise ValueError("Missing fixed base")
  add(root, -1)
  visual = sum(len(x["meshes"]) for x in nodes)
  if visual != 22 or sorted(x["index"] for x in nodes if "index" in x) != list(
    range(19)
  ):
    raise ValueError("Unexpected MZ2603 V1.1 rig")
  bundle = dict(
    source=sha(SCENE),
    joints=joints,
    links=nodes,
    meshCount=visual,
    triangles=sum(y["triangles"] for x in nodes for y in x["meshes"]),
  )
  (out / "robot.js").write_text("window.MZ2603=" + encode(bundle) + "\n")
