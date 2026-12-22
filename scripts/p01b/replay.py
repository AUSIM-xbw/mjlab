"""Run each distinct student input once. The designated quick subset reuses full results."""

import argparse
import gc
import random
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import (
  checked,
  digest,
  episode,
  read,
  save,
  sha,
  table,
  wavepath,
)
from benchmark_v1.runtime import configure, fk_check
from p01.base import DT, REVIEW, benchmark
from p01.evaluate import MODEL, calibration
from p01.features import Kinematics
from p01.model import weights

from .common import PB, QUICK, REPORT, SOURCE, ckpt, endpoints, full, name
from .learning import load_network, load_state
from .runtime import run

FIELDS = "body_state receipt failed request flags admitted outer_reason host bypass guard contact_mm shoulders waist_nm pre ready source decision_ns body_state_ns sequence".split()


def get_net(group, arm, n):
  path = ckpt(group, arm, n)
  item = read(path.with_suffix(".json"))
  state = load_state(checked(path, item["sha256"]))
  assert state["group"] == group and state["arm"] == arm and state["steps"] == n
  assert state["config"] == digest(read(REPORT / "config/formal.json"))
  net = load_network(group[:2], state["network"]).eval().requires_grad_(False)
  assert weights(net) == item["weights"]
  return net, item


def record(dest, c, lane, g, signature, tag):
  assert lane.shadow is None
  w = {k: lane.w[k] for k in FIELDS}
  n = len(w["request"])
  light = lane.reason
  assert n == c["ticks"] or light
  assert not w["failed"][:-1].any() and bool(w["failed"][-1]) == bool(light)
  i = np.arange(n)
  np.testing.assert_array_equal(w["decision_ns"], i * DT)
  np.testing.assert_array_equal(w["body_state_ns"], np.arange(n + 1) * DT)
  np.testing.assert_array_equal(w["sequence"], i + 1)
  assert (w["source"] <= i[:, None]).all()
  np.testing.assert_array_equal(w["pre"][1:], w["receipt"][:-1, [0, 1, 3]])
  ep = episode(SOURCE, c)
  delta = abs(w["body_state"][0, :38] - np.r_[ep.q0, ep.v0]).max()
  assert delta <= 2e-6, (tag, c["id"], delta)
  fk = (
    fk_check(g, w)
    if np.isfinite(w["body_state"]).all()
    else dict(fk_mm=None, fk_deg=None)
  )
  p = wavepath(dest, MODEL, c)
  p.parent.mkdir(parents=True, exist_ok=True)
  tmp = p.with_suffix(".part.npz")
  np.savez(tmp, **w)
  tmp.replace(p)
  meta = dict(
    endpoint=tag,
    id=c["id"],
    suite=c["suite"],
    quick=c["id"] in QUICK,
    planned=c["ticks"],
    main=c["samples"],
    ticks=n,
    complete=n == c["ticks"] and not light,
    reason=light,
    termination_k=n - 1 if light else None,
    teacher_calls=0,
    hold_roundoff=lane.hold_count,
    hold_recovery=lane.hold_recovery,
    hold_peak=lane.hold_peak,
    reset_delta=delta,
    input_sha256=c["input_sha256"],
    signature=signature,
    sha256=sha(p),
    bytes=p.stat().st_size,
    first_accepted=first(w["admitted"]),
    first_ready=first(w["ready"]),
    admitted=int(w["admitted"].sum()),
    bypass=int(w["bypass"].sum()),
    guard=int(w["guard"].sum()),
    **fk,
  )
  save(p.with_suffix(".json"), meta)


def first(x):
  k = np.flatnonzero(x)
  return int(k[0]) if len(k) else None


def schedule(arm, n, item):
  cases = benchmark()["cases"]
  cal = [c for c in cases if c["suite"] == "Calibration8"]
  tasks = [
    c
    for c in cases
    if c["suite"] != "Calibration8" and (full(arm, n) or c["id"] in QUICK)
  ]
  assert len(cal) == 8 and len(tasks) == (162 if full(arm, n) else 16)
  tag = item["id"]
  key = digest(
    dict(
      model=item["weights"],
      clock=DT,
      student=sha(REVIEW.parent / "assets/student.yaml"),
      physics="P2",
      manifest=sha(REVIEW / "benchmark.csv"),
      label=False,
      scale=sha(REVIEW / "scale.json"),
    )
  )
  print("START", tag, len(tasks), key)
  # The reset and rolling histories are separate for every lane, including calibration.
  groups = [cal]
  if full(arm, n):
    more = sorted([c for c in tasks if c["suite"] != "B1"], key=lambda c: c["ticks"])
    groups += [more[i : i + 28] for i in range(0, len(more), 28)]
    groups.append([c for c in tasks if c["suite"] == "B1"])
  else:
    groups.append(tasks)
  return groups, key


def execute(group, arm, n):
  dest = PB / "replays" / name(group, arm, n)
  info = dest / "endpoint.json"
  if info.exists():
    return
  random.seed(4202)
  np.random.seed(4202)
  torch.manual_seed(4202)
  t = monotonic()
  net, item = get_net(group, arm, n)
  tag = dest.name
  groups, key = schedule(arm, n, item)
  cal = groups[0]
  tasks = sum(groups[1:], [])
  g = Kinematics().g
  records = []
  for j, chunk in enumerate(groups):
    todo = [
      c for c in chunk if not wavepath(dest, MODEL, c).with_suffix(".json").exists()
    ]
    if todo:
      lanes = run(SOURCE, todo, net, label=False)
      for c, lane in zip(todo, lanes, strict=True):
        record(dest, c, lane, g, key, tag)
      del lane, lanes
      gc.collect()
    for c in chunk:
      p = wavepath(dest, MODEL, c)
      meta = read(p.with_suffix(".json"))
      assert meta["signature"] == key and meta["input_sha256"] == c["input_sha256"]
      records.append(meta)
    if not j:
      tau = calibration(dest, cal, False)
      print("CALIBRATION", tag, tau)
      (REPORT / "benchmark" / tag).mkdir(exist_ok=True, parents=True)
      (REPORT / "benchmark" / tag / "calibration.csv").write_bytes(
        (dest / "fits.csv").read_bytes()
      )
    print("PROGRESS", tag, len(records), round(monotonic() - t, 1))
  assert weights(net) == item["weights"]
  table(REPORT / "benchmark" / tag / "runs.csv", records)
  result = dict(
    **{k: item[k] for k in ["group", "arm", "step", "weights", "id"]},
    signature=key,
    calibration=8,
    tau_ms=tau,
    quick=16,
    tests=len(tasks),
    complete=sum(r["complete"] for r in records),
    planned=sum(r["planned"] for r in records),
    ticks=sum(r["ticks"] for r in records),
    teacher_calls=0,
    seconds=monotonic() - t,
  )
  save(REPORT / "benchmark" / tag / "endpoint.json", result)
  save(info, result)
  print("EVALUATED", result)


def main():
  args = argparse.ArgumentParser()
  args.add_argument("tags", nargs="+")
  opts = args.parse_args()
  configure()
  for tag in opts.tags:
    match = next(y for y in endpoints() if name(*y) == tag)
    assert match[2] != 512
    execute(*match)


if __name__ == "__main__":
  main()
