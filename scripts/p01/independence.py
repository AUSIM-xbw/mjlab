"""Paired deterministic lanes, independent native contexts with and without labeling."""

from time import monotonic

import numpy as np
from benchmark_v1.common import save, table
from benchmark_v1.runtime import configure
from pilot06.base import ROOT
from pilot06.signals import data

from .base import AX, HI, LO, OUT, REVIEW, A, manifest
from .model import init, weights
from .runner import run


def known(i, k, p):
  mode = i // 2
  if mode == 0:
    return p
  z = np.zeros(16)
  if mode == 1:
    z[1] = -100 if k < 12 else (60 if k < 16 else -60 if k < 20 else 0)
  if mode == 2:
    z[4] = 15 if k < 15 else -15 if k < 25 else 0
  if mode == 3:
    z[0] = 180 if k == 9 else -180 if k == 10 else 0
  if mode == 4:
    z[2] = 10 if 5 <= k < 12 else -10 if 12 <= k < 19 else 0
  return z


def main():
  configure()
  t = monotonic()
  cases = {c["id"]: c for c in manifest()}
  modes = ["policy", "near", "no_solution", "over_A2", "interruption", "reconnect"]
  keys = ["D2_057", "D2_001", "D2_004", "D2_001", "D2_001", "D4_036"]
  batch = [
    dict(cases[uid], ticks=n)
    for uid, n in zip(keys, [280, 80, 90, 54, 96, 4000], strict=True)
    for _ in range(2)
  ]
  net = init("N0").eval()
  lanes = run(
    ROOT, batch, net, label=[False, True] * len(keys), action=known, interrupt={9: 16}
  )
  rows = []
  trace = []
  root = OUT / "independence"
  root.mkdir(exist_ok=True)
  for i, (key, name) in enumerate(zip(keys, modes, strict=True)):
    off, on = lanes[2 * i : 2 * i + 2]
    sh = on.shadow
    w = on.w
    m = len(w["request"])
    assert m == len(off.w["request"]) and on.reason == off.reason
    differences = {}
    for field in (
      "body_state",
      "request",
      "receipt",
      "pre",
      "bypass",
      "guard",
      "failed",
      "admitted",
      "ready",
      "flags",
      "source",
    ):
      v = abs(w[field].astype(float) - off.w[field]).max()
      differences[field + "_max"] = v
      assert v == 0, (name, field, v)
    for mode, lane in [("on", on), ("off", off)]:
      np.savez_compressed(root / f"{name}_{mode}.npz", **lane.w)
    ready = np.flatnonzero(w["ready"])
    valid = w["axis"].all(1)
    orig = data(cases[key])[1]
    both = valid & orig["valid"][:m].all(1)
    idx = np.flatnonzero(both)
    if len(idx):
      d = abs(w["raw"][idx] - orig["raw"][idx])
      delta = float(d.max())
      peak = int(idx[d.max(1).argmax()])
    else:
      delta = peak = None
    if name == "policy":
      assert delta and delta > 1e-6 and not sh.errors
    if name == "interruption":
      assert not valid[16] and valid[17] and len(sh.errors) == 1
    if name == "over_A2":
      assert (
        abs(w["receipt"][9, 3, 0] - 120) < 1e-8
        and not sh.unavailable
        and not sh.errors
        and valid[10:].any()
        and sh.commits == m
      )
    if name == "reconnect":
      assert w["bypass"][0] and (
        not len(ready)
        or (ready[0] >= 5 and w["admitted"][ready[0] - 5 : ready[0] + 1].all())
      )
    if name == "no_solution":
      assert (w["ik_result"] == 3).any() and np.any(w["receipt"][:, 3])
    row = dict(
      case=key,
      mode=name,
      requested=batch[i * 2]["ticks"],
      ticks=m,
      termination=on.reason or "complete",
      network=weights(net),
      first_ready=ready[0] if len(ready) else None,
      bypass=w["bypass"].sum(),
      accepted=w["admitted"].sum(),
      labeled=valid.sum(),
      commits=sh.commits,
      misses=sh.feedback_miss,
      q_diff=sh.diff[0],
      v_diff=sh.diff[1],
      prev_app_diff=sh.diff[2],
      errors=str(sh.errors),
      blocked_ticks=m - sh.errors[-1][0] - 1 if sh.unavailable else 0,
      ik3=(w["ik_result"] == 3).sum(),
      hold=(w["status"] == 2).all(1).sum(),
      above_A2=(abs(w["receipt"][:, 3]) > A + 1e-8).any(1).sum(),
      min_margin=np.minimum(w["receipt"][:, 0] - LO, HI - w["receipt"][:, 0]).min(),
      peak_effort=abs(w["receipt"][:, 2]).max(),
      corrected=(abs(w["receipt"][:, 3] - w["request"]) > 1e-6).any(1).sum(),
      peak_label_difference=delta,
      peak_k=peak,
      **differences,
    )
    rows.append(row)
    print(name, row["first_ready"], sh.errors, row["labeled"])
    for k in range(m):
      j = (
        int(abs(w["raw"][k] - orig["raw"][k]).argmax())
        if both[k]
        else [0, 1, 4, 0, 2, 0][i]
      )
      trace.append(
        dict(
          mode=name,
          id=key,
          k=k,
          axis=j,
          ready=w["ready"][k],
          bypass=w["bypass"][k],
          status=w["status"][k, j],
          ik=w["ik_result"][k],
          valid=valid[k],
          q=w["pre"][k, 0, j],
          v=w["pre"][k, 1, j],
          a_prev=w["pre"][k, 2, j],
          teacher_q=w["position_start"][k, j] if w["command_valid"][k] else None,
          teacher_v=w["velocity_start"][k, j] if w["command_valid"][k] else None,
          teacher_a_prev=w["previous_acceleration"][k, j]
          if w["command_valid"][k]
          else None,
          feedback=w["body_state"][k, AX[j]],
          original_feedback=orig["body_state"][k, AX[j]],
          A2_on_student=w["raw"][k, j] if valid[k] else None,
          A2_on_A2=orig["raw"][k, j] if both[k] else None,
          request=w["request"][k, j],
          applied=w["receipt"][k, 3, j],
          q_end=w["receipt"][k, 0, j],
          effort=w["receipt"][k, 2, j],
          measured_end=w["body_state"][k + 1, AX[j]],
        )
      )
    table(REVIEW / "independence.csv", rows)
    table(REVIEW / "shadow.csv.gz", trace)
  save(
    REVIEW / "execution.json",
    dict(
      seconds=monotonic() - t,
      paired_lanes=len(lanes),
      strict_equal=True,
      shadow_atol=1e-10,
    ),
  )


if __name__ == "__main__":
  main()
