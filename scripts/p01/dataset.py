"""Fixed tick identifiers. The sampler is independent of network and labels at execution."""

import hashlib

import numpy as np
import torch
from benchmark_v1.common import load

from .base import N, path, roster

PARTS = ["D2", "D3", "D4", "compressed"]
MASKS = ["still", "slow", "startup", "reversal", "dynamic", "compressed", "changed"]


def hash_array(x):
  return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def dataset(split, details=True):
  data = []
  tags = {k: [] for k in ["part", "id", *(MASKS if details else [])]}
  for c in roster():
    if c["split"] != split:
      continue
    f = path(c["id"])
    a = np.load(f, mmap_mode="r")
    keep = np.isfinite(a[:, 514:530]).any(1)
    data.append(torch.from_numpy(a[keep]).cuda())
    tags["id"].append(int(c["index"]) * N + np.flatnonzero(keep))
    cat = "compressed" if c["kind"] == "compressed" else c["suite"]
    tags["part"].append(np.full(keep.sum(), PARTS.index(cat), np.int8))
    if details:
      flags = load(f.with_suffix(".npz"))
      for k in MASKS:
        tags[k].append(flags[k][keep])
  return torch.cat(data), {k: np.concatenate(v) for k, v in tags.items()}
