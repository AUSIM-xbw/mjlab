"""Replay and verify each native prefix before executing independent student receipts."""

import ctypes as C
import resource
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import monotonic

import numpy as np
import torch
from a2.pilot import PTR, Stream, _TeacherFrame, unpack
from benchmark_v1.common import checked, digest, read, save, sha
from benchmark_v1.runtime import (
  DetachmentRule,
  Physics,
  check_runtime,
  configure,
  efforts,
  gate,
  shoulder_reader,
)
from mz2603_mlp_collect import WIDTH, Lane, _IkResult, ptr
from p01.base import A
from p01.plant import assets, executor

from .base import AX, ROOT, RUNTIME, cases_of, stage, target
from .records import branch, read_wave, shrink, wave, write
from .simulate import arrays
from .snapshots import checkpoint, restore


def pulse(a):
  length = a["length"]
  extra = np.zeros((length + 200, 16))
  s = np.sin(np.pi * np.arange(length) / (length - 1))
  s[-1] = 0.0
  extra[:length] = s[:, None] * a["r"] * A * np.array(a["direction"])
  return extra


def channels(a):
  return (
    ["zero", "plus", "minus", "repeat"]
    if a["batch_id"] == "DEV"
    else ["zero", "plus", "minus"]
  )


def extract(w, s):
  return {k[len(s) + 1 :]: v for k, v in w.items() if k.startswith(s + "_")}


def fork_api(st, stack, asset):
  lib = C.CDLL(str(ROOT / "build/fork.so"))
  assert lib.check_lane_abi(
    C.sizeof(Lane), C.sizeof(_TeacherFrame), C.sizeof(_IkResult), WIDTH
  )
  run = lib.fork_lanes
  run.argtypes = [PTR, C.c_int, C.c_int, C.c_int64] + [PTR] * 10
  run.restype = None
  for lane in st.lanes:
    ex = stack.enter_context(executor(asset))
    lane.executor = ex.handle
    lane.report = ptr(ex.dll.mz2603_executor_step_report_16)
    lane.executor_error = ptr(ex.dll.mz2603_executor_error)
  return run


def store(a, base, st, ends, why, frames, logs, data, sig, comparison, origin):
  k = a["k"]
  save_fields = {}
  counts = {}
  for j, sign in zip(base, channels(a), strict=True):
    last = int(ends[j])
    w = unpack(st, j, frames[:last, j], dict(logs[j]), data, bool(why[j]))
    history = {
      name: w[name][:k] for name in ["ik_q", "ik_stamp", "ik_admitted", "ik_result"]
    }
    w = {key: x[k:] for key, x in w.items()}
    if last == k:
      counts[sign] = dict(reason=why[j], ticks=0, axis=0, valid=0, hands=0)
      continue
    out, diff = shrink(w, k, history, a["length"], sign in ("zero", "repeat"))
    counts[sign] = dict(
      reason=why[j],
      ticks=last - k,
      axis=out["axis"].sum(),
      valid=out["axis"].any(1).sum(),
      hands=out["hand"].sum(),
      delta=diff,
    )
    save_fields.update({sign + "_" + key: v for key, v in out.items()})
  path = branch(a)
  h = write(path, save_fields)
  save(
    path.with_suffix(".json"),
    dict(
      id=a["id"],
      k=k,
      mother=a["mother"],
      signature=sig,
      sha256=h,
      bytes=path.stat().st_size,
      results=counts,
      prefix=comparison,
      **origin,
    ),
  )


def evidence(c, k):
  fields = ["raw", "receipt", "body_state"]
  w = read_wave(c, fields)
  return {key: val[: k + int(key == "body_state")].copy() for key, val in w.items()}


@torch.inference_mode()
def batch(items, parents, asset, nt, sig, replicas=1):
  root = stage(items[0]["batch_id"])
  start = monotonic()
  k = items[0]["k"]
  assert all(a["k"] == k for a in items)
  count = len(channels(items[0]))
  copies = count * replicas
  cases = [parents[a["parent"]] for a in items]
  assert all(
    read(wave(c).with_suffix(".json"))["sha256"] == a["mother"]
    for c, a in zip(cases, items, strict=True)
  )
  origin = []
  for i, c in enumerate(cases):
    repeat = items[i].get("repeat", False)
    if repeat:
      cases[i] = dict(c, repeat=True)
    info = read(wave(cases[i]).with_suffix(".json"))
    origin.append(
      dict(repeat=repeat, history_sha256=info["sha256"], snapshot=info.get("snapshot"))
    )
  frozen = bool(origin[0]["snapshot"])
  assert all(bool(r["snapshot"]) == frozen for r in origin)
  with ThreadPoolExecutor(4) as pool:
    source = list(pool.map(lambda c: evidence(c, k), cases))
    if frozen:
      frames_at_k = list(pool.map(lambda c: checkpoint(c, k), cases))
    else:
      frames_at_k = []
  for j, r in enumerate(origin):
    if r["repeat"]:
      ref = evidence(dict(cases[j], repeat=False), k)
      r["delta_from_first"] = {
        key: float(np.max(np.abs(x - ref[key]))) for key, x in source[j].items()
      }
      for name, sl in [
        ("q", slice(0, 19)),
        ("v", slice(19, 38)),
        ("fk", slice(38, None)),
      ]:
        r["delta_from_first"][name] = float(
          np.max(abs(source[j]["body_state"][:, sl] - ref["body_state"][:, sl]))
        )

  eps = [ep for c in cases for ep in [target(c)] * copies]
  stops = np.repeat([k + 200 + a["length"] for a in items], copies)
  ends = stops.copy()
  n = len(eps)
  t = int(max(ends))
  ins, logs = zip(*(gate(e, t) for e in eps), strict=True)
  hold = np.stack([x["bypass"] for x in logs], 1).copy()
  assert not hold.any()
  frames: np.ndarray = np.empty((t, n), dtype=np.dtype(_TeacherFrame))
  data = arrays(t, n)
  data.update(drive=np.zeros((t, n, 16)), flags=np.zeros((t, n, 16), "i4"))
  extra = np.zeros((t - k, n, 16))
  rule = DetachmentRule.from_config()
  print("BEGIN FORK", k, n, nt)
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    assert check_runtime(sim.env) == RUNTIME["runtime"]
    motor, centers = efforts(sim), shoulder_reader(sim)
    st = Stream(stack, ins, asset[2], nt, ends.tolist())
    st.start(sim.state)
    data["body_state"][0] = sim.state
    streak = np.zeros((n, 16), int)
    why = [""] * n
    live = np.ones(n, bool)
    if frozen:
      for j, ref in enumerate(source):
        data["body_state"][: k + 1, j * copies : (j + 1) * copies] = ref["body_state"][
          :, None
        ]
      np.testing.assert_array_equal(sim.state, data["body_state"][0])
    for i in range(k):
      cmd = st.run(
        data["body_state"][i],
        i,
        frames[i],
        data["native_preview"][i],
        hold[i],
        data["timing_ns"][i],
      )
      data["receipt"][i] = cmd
      if frozen:
        state = data["body_state"][i + 1]
        done = np.zeros(n, bool)
      else:
        state, _, done = sim.advance(cmd)
        data["body_state"][i + 1] = state
      streak = (streak + 1) * rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AX])
      assert not (done.any() or (streak >= rule.sustained_ticks).any())
    if frozen:
      # All controller contexts have consumed the complete recorded feedback.
      # An independently restored integration state must yield the same feedback.
      restored = restore(sim, frames_at_k, k, copies)
      np.testing.assert_array_equal(restored, data["body_state"][k])
    chosen = []
    retry = []
    # GPU constraint reductions can diverge by a few bits across worlds.
    # Pick only whole, identical native replays, before observing any pulse.
    live[:] = False
    for j, ref in enumerate(source):
      sl = slice(j * copies, (j + 1) * copies)
      seen = dict(
        body_state=data["body_state"][: k + 1, sl],
        receipt=data["receipt"][:k, sl],
        raw=frames["acceleration"][:k, sl][:, :, AX],
      )
      errors = {
        name: np.max(abs(v - ref[name][:, None]), axis=(0, *range(2, v.ndim)))
        for name, v in seen.items()
      }
      match = np.flatnonzero(np.max(np.stack(list(errors.values())), axis=0) == 0)
      a = items[j]
      if len(match) < count:
        print(
          "DEFER PREFIX",
          a["id"],
          k,
          len(match),
          copies,
          {key: float(np.max(x)) for key, x in errors.items()},
        )
        retry.append(a)
        continue
      lanes = match[:count] + j * copies
      live[lanes] = True
      diff = {name: float(np.max(x[match[:count]])) for name, x in errors.items()}
      chosen.append((a, lanes, diff, origin[j]))
      z = pulse(a)
      extra[: len(z), lanes[1]] = z
      extra[: len(z), lanes[2]] = -z
    for j in np.flatnonzero(~live):
      st.lanes[j].ticks = ends[j] = k
    setup = monotonic() - start
    print("PREFIX VERIFIED", len(chosen), k, round(setup, 2))
    advance = fork_api(st, stack, asset)
    for i in range(k, t if chosen else k):
      state64 = sim.state.astype("f8")
      advance(
        st.lanes,
        n,
        nt,
        i,
        state64.ctypes.data,
        frames[i].ctypes.data,
        st.receipt.ctypes.data,
        st.recent.ctypes.data,
        data["native_preview"][i].ctypes.data,
        st.commit,
        data["timing_ns"][i].ctypes.data,
        extra[i - k].ctypes.data,
        data["drive"][i].ctypes.data,
        data["flags"][i].ctypes.data,
      )
      for j, lane in enumerate(st.lanes):
        if live[j] and lane.error:
          reason = lane.error.decode()
          if "nominal_state_outside_recoverable_envelope" not in reason:
            raise RuntimeError((items[j // copies]["id"], j, reason))
          why[j] = reason
          lane.ticks = ends[j] = i
          live[j] = False
      data["receipt"][i] = st.receipt
      state, contact, done = sim.advance(st.receipt)
      data["body_state"][i + 1] = state
      data["contact_mm"][i] = contact
      data["waist_nm"][i] = motor()
      data["shoulders"][i] = centers()
      streak = (streak + 1) * rule.axis_mask(
        st.receipt[:, 0], st.receipt[:, 1], state[:, AX]
      )
      detached = (streak >= rule.sustained_ticks).any(1)
      for j in np.flatnonzero(live & (done | detached | (i + 1 == stops))):
        why[j] = "physics" if done[j] else "detachment" if detached[j] else ""
        st.lanes[j].ticks = ends[j] = i + 1
        live[j] = False
    with ThreadPoolExecutor(5) as pool:
      futures = [
        pool.submit(
          store, a, lanes, st, ends, why, frames, logs, data, sig, diff, original
        )
        for a, lanes, diff, original in chosen
      ]
      for f in futures:
        f.result()
  elapsed = monotonic() - start
  meta = dict(
    ids=[a["id"] for a, _, _, _ in chosen],
    retry=[a["id"] for a in retry],
    replicas=replicas,
    snapshot=frozen,
    k=k,
    n=n,
    threads=nt,
    setup_prefix_s=setup,
    seconds=elapsed,
    prefix_ticks=n * k,
    ticks=int((ends - k).sum()),
    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    peak_cuda=torch.cuda.max_memory_reserved(),
  )
  tag = "repaired-" if items[0].get("repeat") else "fork-"
  save(root / "runs" / (tag + items[0]["id"] + f"-{replicas}.json"), meta)
  print("FORKS", k, n, round(elapsed, 2), meta["rss_kib"], meta["peak_cuda"])

  return retry


def main(batch_id, width, nt, lane, lanes):
  configure()
  asset = assets()
  f = stage(batch_id) / "anchors.json"
  parents = {c["id"]: c for c in cases_of(batch_id)}
  anchors = read(f)["anchors"]
  sig = digest([sha(f), sha(asset[1]), sha(ROOT / "build/fork.so"), RUNTIME])
  groups = defaultdict(list)
  plan = f.parent / "repeat.json"
  repairs = set(read(plan)["ids"]) if plan.exists() else set()
  for i, a in enumerate(anchors):
    if i % lanes != lane:
      continue
    path = branch(a)
    if path.with_suffix(".json").exists():
      meta = read(path.with_suffix(".json"))
      assert meta["signature"] == sig
      checked(path, meta["sha256"])
    else:
      groups[a["k"]].append(dict(a, repeat=a["id"] in repairs))
  pending = []
  for _, group in sorted(groups.items()):
    for replicas in (1, 2):
      retries = []
      step = max(1, width // replicas)
      for j in range(0, len(group), step):
        retries.extend(batch(group[j : j + step], parents, asset, nt, sig, replicas))
      group = retries
    pending.extend(group)
  if pending:
    raise ValueError(("unmatched native prefixes", [a["id"] for a in pending]))
  print("FORK DONE", batch_id, lane)


if __name__ == "__main__":
  main(sys.argv[1], *map(int, sys.argv[2:]))
