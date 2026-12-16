"""Lossless bit packing of supervision masks. Never join episode windows."""

from pathlib import Path

import numpy as np
import torch

from ..timed.corpus import sha
from .observer_build import check_feature_cache

WIDTH = 580


def compress(data):
  label = data[:, 512:]
  mask = np.column_stack((label[:, 16:32], label[:, 52:68], label[:, 196:260]))
  if not np.all((mask == 0) | (mask == 1)):
    raise ValueError("Only binary labels may be packed")
  return np.column_stack(
    (
      data[:, :384],
      label[:, :16],
      label[:, 32:52],
      label[:, 68:196],
      label[:, 260:280],
      np.packbits(mask.astype(np.uint8), axis=1, bitorder="little"),
    )
  )


def expand(compact, bits):
  mask = compact[:, 568:].to(torch.int32)
  binary = torch.bitwise_and(mask[:, :, None], bits).ne(0).flatten(1).float()
  return torch.cat(
    (
      compact[:, :400],
      binary[:, :16],
      compact[:, 400:420],
      binary[:, 16:32],
      compact[:, 420:548],
      binary[:, 32:],
      compact[:, 548:568],
    ),
    1,
  )


def load_compact(rows, folder):
  check_feature_cache(rows)
  total = sum(r["ticks"] for r in rows)
  required = total * WIDTH * 2
  if required > torch.cuda.mem_get_info()[0] - 2_200_000_000:
    raise MemoryError(
      f"Compact cache requires {required / 1e9:.2f} GB, leave room for optimizer"
    )
  dst = torch.empty((total, WIDTH), device="cuda", dtype=torch.float16)
  pos = 0
  for i, r in enumerate(rows):
    f = Path(folder) / f"{r['id']}.npy"
    if sha(f) != r["compact_sha256"]:
      raise ValueError("Changed compact shard")
    data = np.load(f)
    end = pos + r["ticks"]
    dst[pos:end].copy_(torch.from_numpy(data))
    pos = end
    if (i + 1) % 500 == 0:
      print("GPU", i + 1, pos)
  return dst
