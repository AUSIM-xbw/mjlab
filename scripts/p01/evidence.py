"""Inventory derived samples, fallback intersections and the two real feedback traces."""

import platform
import sys
from contextlib import ExitStack

import mujoco
import numpy as np
import scipy
import torch
from benchmark_v1.common import checked, episode, load, read, rows, save, sha, table
from pilot06.base import ROOT
from pilot06.labels import REASONS

from .base import AX, BV, CACHE, HERE, OUT, REVIEW, N, manifest, path
from .features import Kinematics
from .plant import assets
from .runner import Lane


def interruption():
  ep = episode(ROOT, manifest()[0])
  w = load(OUT / "independence/interruption_off.npz")
  state = w["body_state"][0]
  rows = []
  with ExitStack() as stack:
    lane = Lane(stack, Kinematics(), assets(), ep, state, 60, False, None)
    lane.p[21:55] = np.nan
    for k in range(60):
      lane.w["body_state"][k] = state
      lane.observe(k)
      cmd = lane.execute(k, np.full(16, 1.0), None)
      if 25 <= k < 55:
        assert lane.w["bypass"][k]
        np.testing.assert_array_equal(cmd[0], lane.w["receipt"][24, 0])
        assert not cmd[[1, 3]].any() and cmd[2].any()
      rows.append(
        dict(
          k=k,
          ready=lane.w["ready"][k],
          bypass=lane.w["bypass"][k],
          guard=lane.w["guard"][k],
          q=cmd[0, 2],
          v=cmd[1, 2],
          a=cmd[3, 2],
          peak_effort=abs(cmd[2]).max(),
        )
      )
  table(REVIEW / "dropout.csv", rows)


def cross():
  found = []
  records = []
  for c in rows(REVIEW / "samples.csv"):
    uid = c["id"]
    file = path(uid)
    checked(file, c["sha256"])
    fl = file.with_suffix(".npz")
    m = load(checked(fl, c["mask_sha256"]))
    orig = OUT / "flags" / (uid + ".npz")
    x = load(orig)
    partial = m["axis"].any(1)
    valid = x["tracking"].all(1)
    brake = x["brake"].any(1)
    assert not (brake & ~x["no_solution"]).any()
    assert not m["active"].any()
    np.testing.assert_array_equal(valid, partial)
    records.append(
      dict(
        id=uid,
        split=c["split"],
        kind=c["kind"],
        brake=brake.sum(),
        brake_axes=x["brake"].sum(),
        brake_unsolved=(brake & x["no_solution"]).sum(),
        passive=x["passive"].sum(),
        passive_unsolved=(x["passive"] & x["no_solution"]).sum(),
        active_extra=0,
        low_label=(partial & x["low_pitch"]).sum(),
        low_and_contact=(x["low_pitch"] & x["contact"]).sum(),
        contact_label=(partial & x["contact"]).sum(),
        train_out_of_benchmark=(partial & ~x["benchmark"]).sum(),
        valid_on_old=(valid & x["no_solution"]).sum(),
        valid_limit=(valid & (x["cmd_limit"] | x["state_limit"])).sum(),
        original_mask=sha(orig),
        **{
          "r" + str(k) + "_axes": n
          for k, n in enumerate(np.bincount(x["reason"].ravel(), minlength=13))
        },
      )
    )
    found.append(int(partial.sum()))
  assert len(found) == 360 and sum(found) == sum(
    int(row["sample"]) for row in rows(REVIEW / "samples.csv")
  )
  table(REVIEW / "intersections.csv", records)
  return {
    k: int(sum(r[k] for r in records))
    for k in records[0]
    if k not in ["id", "kind", "split", "original_mask"]
  }


def main():
  interruption()
  counts = cross()
  sim = read(ROOT / "runtime-0.json")
  save(REVIEW / "p2_runtime.json", sim)

  def size(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())

  perf = rows(REVIEW / "curves.csv")
  rates = []
  for i in range(0, len(perf), 64):
    d = perf[i : i + 64]
    secs = float(d[-1]["elapsed"]) - float(d[7]["elapsed"])
    rates.append(
      dict(
        group=d[0]["arch"] + d[0]["loss"],
        steps_sec=56 / secs,
        ticks_sec=2048 * 56 / secs,
        training_only_seconds=10240 * secs / 56,
      )
    )
  table(REVIEW / "throughput.csv", rates)
  save(
    REVIEW / "environment.json",
    dict(
      python=sys.version,
      executable=sys.executable,
      platform=platform.platform(),
      numpy=np.__version__,
      scipy=scipy.__version__,
      mujoco=mujoco.__version__,
      torch=torch.__version__,
      cuda=torch.version.cuda,
      gpu=torch.cuda.get_device_name(),
      code=HERE,
      root=OUT,
      original=ROOT,
      benchmark=BV,
      masks=OUT / "flags",
      features=CACHE,
      ticks=N,
      axes=AX,
      bytes_features=size(CACHE),
      bytes_flags=size(OUT / "flags"),
      benchmark_freeze=sha(BV / "manifests/freeze.json"),
      reason06=REASONS,
      intersections=counts,
    ),
  )
  print(counts)


if __name__ == "__main__":
  main()
