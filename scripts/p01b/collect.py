"""Collect fresh online populations only after the BC barrier. Label before the real receipt."""

import argparse
import gc
import random
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, episode, read, save, sha, table
from benchmark_v1.runtime import configure, gate
from p01.base import AX, DEPS, HI, LO, ROOT, A, N, manifest, roster
from p01.model import weights

from .common import GROUPS, PB, REPORT, ckpt
from .replay import first, get_net
from .runtime import run


def summary(w):
  m = min(N, len(w["request"]))
  flags = w["flags"][:m]
  ready = w["ready"][:m]
  y = w["axis"][:m]
  q = w["receipt"][:m, 0]
  pos = w["body_state"][1 : m + 1, AX]
  cmd = (q < LO - 1e-6) | (q > HI + 1e-6)
  post = (pos < LO - 1e-6) | (pos > HI + 1e-6)
  raw = w["request"][:m]
  applied = w["receipt"][:m, 3]
  reach = y.any(1)
  hands = y[:, DEPS].all(2)
  err = np.where(y, raw - w["raw"][:m], 0)
  reconnect = ready & ~np.r_[False, ready[:-1]]
  accepted = w["admitted"][:m]
  return dict(
    main=m,
    admitted=accepted.sum(),
    ready=ready.sum(),
    adjacent=(w["outer_reason"][:m] == 2).sum(),
    trusted=(w["host"][:m, 1] == 4).sum(),
    bypass=w["bypass"][:m].sum(),
    guard=w["guard"][:m].sum(),
    initial_rejection=not accepted[0],
    first_accepted=first(accepted),
    first_ready=first(ready),
    restarts=max(0, int(reconnect.sum()) - 1),
    outer_rejected=(w["outer_teacher"][:m] != 0).sum(),
    ik_offered=(w["ik_stamp"][:m] >= 0).sum(),
    accepted_ik=w["ik_admitted"][:m].sum(),
    native_accepted=w["teacher_admitted"][:m].sum(),
    no_solution=(w["ik_result"][:m] == 3).sum(),
    old_valid=((w["ik_result"][:m] == 3) & reach).sum(),
    valid=reach.sum(),
    axes=y.sum(),
    left=hands[:, 0].sum(),
    right=hands[:, 1].sum(),
    full=y.all(1).sum(),
    partial=(reach & ~y.all(1)).sum(),
    zero_axes=(y & (w["raw"][:m] == 0)).sum(),
    label_rate=reach.mean(),
    rate_planned=reach.sum() / N,
    command=cmd.any(1).sum(),
    actual=post.any(1).sum(),
    yaw=cmd[:, 0].sum(),
    Rarm7=cmd[:, 15].sum(),
    pitch_negative=(pos[:, 1] < 0).sum(),
    pitch_low=((pos[:, 1] >= 0) & (pos[:, 1] < 0.025)).sum(),
    high_request=(abs(raw[ready]) > A + 1e-7).any(1).sum(),
    high_applied=(abs(applied) > A + 1e-7).any(1).sum(),
    corrected=(abs(applied - raw) > 1.0e-5).any(1).sum(),
    brake=(flags == 2).any(1).sum(),
    error_sum_sq=np.sum(err * err),
    error_rmse=np.sqrt((err**2).sum() / y.sum()) if y.any() else None,
  )


def store(root, c, lane, model, group, r):
  uid = c["id"]
  sh = lane.shadow
  w = lane.w
  n = len(lane.x)
  assert n == c["ticks"] or lane.reason
  assert sh.issued == sh.commits + sum(e[1] == "commit" for e in sh.errors)
  assert not sh.feedback_miss and not np.any(sh.diff > 1e-10)
  np.testing.assert_array_equal(w["pre"][1:], w["receipt"][:-1, [0, 1, 3]])
  assert (w["source"] <= np.arange(n)[:, None]).all()
  ep = lane.ep if "batch_id" in c else episode(ROOT, c)
  delta = abs(w["body_state"][0, :38] - np.r_[ep.q0, ep.v0]).max()
  assert delta < 2e-6
  w["outer_teacher"] = gate(ep, n)[1]["outer_reason"][:n]
  w["main"] = np.arange(n) < N
  w["axis"] &= w["main"][:, None]
  assert not w["axis"][w["bypass"]].any()
  x, k = lane.samples()
  assert np.all(k < N) and np.isfinite(x[:, :514]).all()
  assert not w["axis"][w["failed"] & ~np.isfinite(w["request"]).all(1)].any()
  np.testing.assert_array_equal(
    x[:, 514:530], np.where(w["axis"][k], w["raw"][k], np.nan).astype("f4")
  )
  p = root / (uid + ".npz")
  # Keep each knot referenced by any solver lane, including exact and accepted approximate solutions.
  take = max(1, int(w["reference_count"].max()))
  for name in (
    "reference_position",
    "reference_velocity",
    "reference_stamp_ns",
    "ref_class",
  ):
    w[name] = w[name][..., :take]
  np.savez(p, **w)
  np.savez(root / (uid + ".samples.npz"), x=x, k=k)
  pos = w["body_state"][: min(N, n), 38:52].reshape(-1, 2, 7)
  error = np.linalg.norm(pos[:, :, :3] - ep.poses[: len(pos), :2, :3], axis=-1) * 1000
  meta = dict(
    group=group,
    round=r,
    id=uid,
    index=c["index"],
    kind=c["kind"],
    suite=c["suite"],
    state_source="student/P2",
    frozen=model,
    input_sha256=c["input_sha256"],
    target_digest=c["target_digest"],
    origin_ns=ep.origin_ns,
    observations="student before action",
    sha256=sha(p),
    path=p,
    bytes=p.stat().st_size,
    features_hash=sha(root / (uid + ".samples.npz")),
    reset_max=delta,
    planned=N,
    ticks=n,
    tail=max(0, n - N),
    termination=lane.reason or "complete",
    terminal_k=n - 1 if lane.reason else None,
    shadow_queries=sh.issued,
    commits=sh.commits,
    resync=sh.resync,
    misses=sh.feedback_miss,
    wrong_receipts=0,
    errors=sh.errors,
    unavailable=sh.unavailable,
    pre_max=sh.diff.max(),
    query_s=sh.query_s,
    commit_s=sh.commit_s,
    hold_roundoff=lane.hold_count,
    hold_recovery=lane.hold_recovery,
    hold_peak=lane.hold_peak,
    observed_L_mm=np.nanmean(error[:, 0]),
    observed_R_mm=np.nanmean(error[:, 1]),
    **summary(w),
  )
  save(p.with_suffix(".json"), meta)
  print(
    "ONLINE",
    group,
    r,
    uid,
    n,
    meta["valid"],
    meta["termination"],
    "commits",
    sh.commits,
    "errors",
    str(sh.errors)[:110],
  )


def selection(r):
  by_id = {c["id"]: c for c in manifest()}
  picked = [
    dict(by_id[row["id"]], index=int(row["index"]))
    for row in roster()
    if row["r" + str(r)] == "1" and row["split"] == "Train"
  ]
  assert len(picked) == 30 and all(c["ticks"] == 4060 for c in picked)
  return picked


def collect(group, r, shared=0.0):
  setup = PB / "online" / group / f"round{r}"
  setup.mkdir(parents=True, exist_ok=True)
  if (setup / "index.json").exists():
    return
  arm, n = ("BC", 8192) if r == 1 else ("DA", 8704)
  net, item = get_net(group, arm, n)
  picked = selection(r)
  model = item["weights"]
  start = monotonic()
  for j in range(0, 30, 10):
    batch = picked[j : j + 10]
    todo = [c for c in batch if not (setup / (c["id"] + ".json")).exists()]
    if not todo:
      continue
    lanes = run(ROOT, todo, net, label=True)
    for c, lane in zip(todo, lanes, strict=True):
      store(setup, c, lane, model, group, r)
    del lane, lanes
    gc.collect()
    print("CHUNK", j, monotonic() - start, flush=True)
  assert model == weights(net)
  records = []
  items = []
  ids = []
  for c in picked:
    row = read(setup / (c["id"] + ".json"))
    assert row["frozen"] == model and row["input_sha256"] == c["input_sha256"]
    a = np.load(checked(setup / (c["id"] + ".samples.npz"), row["features_hash"]))
    items.append(a["x"])
    ids.append(c["index"] * N + a["k"])
    records.append(row)
  x = np.concatenate(items)
  code = np.concatenate(ids)
  assert len(x) == len(np.unique(code)) == sum(r["valid"] for r in records)
  np.save(setup / "data.npy", x)
  np.save(setup / "ids.npy", code)
  table(REPORT / "online" / f"{group}-r{r}.csv", records)
  meta = dict(
    group=group,
    round=r,
    model_step=n,
    frozen=model,
    source=item["sha256"],
    cases=records,
    seconds=shared + monotonic() - start,
    shared_batch_s=shared,
    samples=len(x),
    data=sha(setup / "data.npy"),
    ids=sha(setup / "ids.npy"),
  )
  save(setup / "index.json", meta)
  print("POOL", group, r, len(x), meta["seconds"])


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("group", choices=GROUPS)
  parser.add_argument("round", type=int, choices=[1, 2])
  args = parser.parse_args()
  assert all(ckpt(g, "BC", 8192).with_suffix(".json").exists() for g in GROUPS)
  configure()
  random.seed(4201)
  np.random.seed(4201)
  torch.manual_seed(4201)
  collect(args.group, args.round)


if __name__ == "__main__":
  main()
