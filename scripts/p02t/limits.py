"""Replay the first actual detachment against the original P2 command faces."""

import numpy as np
from benchmark_v1.common import read, save
from p01.base import AX, JOINTS
from p02.base import stage
from p02.records import load

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

from .core import OUT


def main():
  rule = DetachmentRule.from_config()
  uid = "B04-F2510-1"
  f = stage("B04") / "native" / (uid + ".npz.zst")
  m = read(f.with_suffix(".json"))
  w = load(f, check=True)
  raw = rule.axis_mask(w["receipt"][:, 0], w["receipt"][:, 1], w["body_state"][1:, AX])
  flags = rule.sustained(raw)
  k, axis = np.argwhere(flags)[0]
  assert (k + 1, JOINTS[axis], m["ticks"], m["reason"], m["valid"]) == (
    34,
    "Larm3_Joint",
    34,
    "detachment",
    29,
  )
  assert rule.sustained_ticks == 10
  save(
    OUT / "preflight/P2-detachment.json",
    dict(
      id=uid,
      source=m["sha256"],
      first_tick=k,
      axis=JOINTS[axis],
      lower=rule.lower,
      upper=rule.upper,
      sustained=rule.sustained_ticks,
      valid=m["valid"],
      terminal=m["reason"],
    ),
  )
  print("DETACHMENT", uid, k + 1, JOINTS[axis], rule.lower[1], rule.upper[1])


if __name__ == "__main__":
  main()
