"""Train-only, immutable per-record tensor cache. No Validation or Test labels."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..observation import TICKS_NS
from .window import encode_history

KEYS = {
  "obs": 482,
  "clock": 156,
  "ik": 16,
  "elbow": 4,
  "ik_mask": 16,
  "ref": 64,
  "vel": 64,
  "valid": 64,
  "a": 16,
  "a_mask": 16,
  "reset": 1,
  "event": 1,
  "admit": 1,
  "applied": 16,
  "contact": 1,
}
COLUMNS = {}
offset = 0
for name, width in KEYS.items():
  COLUMNS[name] = slice(offset, offset + width)
  offset += width


def sha(path):
  with open(path, "rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
  return json.loads(Path(path).read_text())


def dump(path, value):
  path = Path(path)
  tmp = path.with_suffix(".partial")
  tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
  tmp.replace(path)


def pack(entry, root, out):
  path = root / entry["path"]
  target = Path(entry["source_input"])
  if entry["split"] != "train" or sha(path) != entry["sha256"]:
    raise ValueError(f"Bad Train entry {path}")
  with np.load(path) as f, np.load(target) as stim:
    if str(f["split"]) != "train" or str(f["source_sha256"]) != entry["source_sha256"]:
      raise ValueError("Training identity mismatch")
    origin = f["target_origin_ns"].item()
    if origin != stim["target_available_ns"][0]:
      raise ValueError("Incorrect event origin")
    now = f["decision_ns"]
    clocks = encode_history(
      now,
      f["source_ns"] - origin,
      f["target_arrival_ns"] - origin,
      f["admitted"],
      f["coalesced_event_count"],
      f["reseed"],
      (
        stim["target_stamp_ns"] - origin,
        stim["target_available_ns"] - origin,
        stim["poses"],
      ),
    )
    obs = f["observation"]
    valid = f["reference_valid"] & f["reference_supervise"][:, None, None]
    if not np.array_equal(
      obs[:, 338:354],
      np.vstack((np.zeros(16), f["applied_acceleration"][:-1])).astype(np.float32),
    ):
      raise ValueError("Wrong prior action")
    if not np.all(f["mpc_period_ns"][f["action_mask"]] == TICKS_NS):
      raise ValueError("Non 5 ms label")
    arrays = (
      obs,
      clocks,
      f["ik_q"],
      f["ik_elbow"],
      f["ik_mask"],
      f["reference_q"],
      f["reference_v"],
      valid,
      f["action"],
      f["action_mask"],
      f["reseed"],
      f["event_present"],
      f["admitted"],
      f["applied_acceleration"],
      f["self_contact_penetration_mm"],
    )
    n = len(now)
    data = np.concatenate([arr.astype(np.float32).reshape(n, -1) for arr in arrays], 1)
    if data.shape != (n, offset) or not np.isfinite(data).all():
      raise ValueError(f"Nonfinite or malformed training data {path}")
    dest = out / f"{entry['id']}.npy"
    np.save(dest, data)
    return dict(
      id=entry["id"],
      pack=str(path),
      pack_sha256=entry["sha256"],
      sha256=sha(dest),
      input=str(target),
      input_sha256=sha(target),
      source_sha256=entry["source_sha256"],
      file=str(dest),
      ticks=n,
      split="train",
    )


def build(study, root, name, count, workers):
  out = study / "cache" / name
  out.mkdir(parents=True, exist_ok=True)
  if name == "fixed":
    entries = read(study / "stimuli/fixed-train.json")[:count]
  else:
    entries = [
      r for r in read(root / "manifest.json")["episodes"] if r["status"] == "accepted"
    ]
  frozen = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
  held = {r["source_sha256"] for c in frozen["cohorts"].values() for r in c}
  if not entries or any(
    e["source_sha256"] in held or e["split"] != "train" for e in entries
  ):
    raise ValueError("Not an independent train source")
  rows = []
  with ThreadPoolExecutor(workers) as pool:
    for row in pool.map(lambda r: pack(r, root, out), entries):
      rows.append(row)
      if len(rows) % 16 == 0:
        print(name, len(rows), sum(x["ticks"] for x in rows), flush=True)
  dump(out / "manifest.json", rows)
  print("Ready", name, len(rows), sum(x["ticks"] for x in rows))
