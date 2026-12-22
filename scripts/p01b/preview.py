"""Additional C6 diagnostic only. Closed-loop states are compared before the decision."""

import shutil

import numpy as np
from benchmark_v1.common import rows, save, table
from p01.base import REVIEW, manifest

from .common import PB, REPORT, endpoints, name
from .fleet import batch, start_workers, stop_workers
from .replay import first, get_net


def diagnose(tag, key, lanes):
  examples = []
  cases = []
  assert len(lanes) == 12
  for a, b in zip(lanes[::2], lanes[1::2], strict=True):
    same = a.uid[:-2]
    assert same == b.uid[:-2]
    n = min(len(a.x), len(b.x))
    both = a.w["ready"][:n] & b.w["ready"][:n]

    def diff(x, y, n=n):
      return abs(x[:n] - y[:n]).reshape(n, -1).max(1)

    fields = {
      k: diff(a.w[k], b.w[k]) for k in ["pre", "body_state", "request", "receipt"]
    }
    fields.update(
      source=diff(a.ep.poses, b.ep.poses),
      target=diff(a.x[:, :162], b.x[:, :162]),
      feedback=diff(a.w["body_state"][:, :38], b.w["body_state"][:, :38]),
      state=diff(a.x[:, 162:], b.x[:, 162:]),
    )
    exact = (
      both
      & (fields["target"] > 0)
      & (fields["state"] == 0)
      & (fields["body_state"] == 0)
      & (fields["pre"] == 0)
    )
    row = dict(model=tag, pair=same, weights=key, n=n, a_stop=a.reason, b_stop=b.reason)
    for k, d in fields.items():
      row[k] = first(d > (1e-5 if k == "request" else 1e-10))
      row[k + "_exact"] = first(d > 0)
    row.update(
      pure_n=exact.sum(),
      first_pure=first(exact),
      first_pure_action=first(exact & (fields["request"] > 1e-5)),
    )
    cases.append(row)
    for k in range(522, min(538, n)):
      examples.append(
        dict(
          model=tag,
          pair=same,
          k=k,
          both_ready=both[k],
          pure_preview=exact[k],
          **{m: d[k] for m, d in fields.items()},
          slots=[
            abs(a.x[k, i : i + 18] - b.x[k, i : i + 18]).max()
            for i in range(0, 162, 18)
          ],
        )
      )
    d = PB / "preview" / tag
    d.mkdir(exist_ok=True, parents=True)
    for lane in [a, b]:
      np.savez(
        d / (lane.uid + ".npz"),
        x=lane.x,
        **{
          k: lane.w[k]
          for k in ("body_state", "pre", "request", "receipt", "ready", "source")
        },
      )
  table(d / "first.csv", cases)
  table(d / "windows.csv", examples)


def main():
  cases = sorted(
    [c for c in manifest() if c["id"].startswith("C6_")], key=lambda c: c["id"]
  )
  specs = [z for z in endpoints() if z[2] in (8192, 9216)]
  actors = start_workers([name(*s) for s in specs], preview=True)
  tasks = []
  for spec, (tag, pipe, _) in zip(specs, actors, strict=True):
    net, item = get_net(*spec)
    tasks.append((pipe, net, tag, item["weights"], cases))
  dt = batch(tasks, None, preview=True)
  stop_workers(actors)
  dest = REPORT / "panels"
  for k in ["first", "windows"]:
    table(
      dest / f"C6_{k}.csv",
      [row for s in specs for row in rows(PB / "preview" / name(*s) / (k + ".csv"))],
    )
  for filename in ("C6.csv", "C6_trace.csv"):
    shutil.copyfile(REVIEW / filename, dest / ("A2_" + filename))
  save(
    dest / "C6.json",
    dict(
      models=12,
      pairs=6,
      horizon=540,
      benchmark=False,
      seconds=dt,
      ids=[c["id"] for c in cases],
    ),
  )
  print("C6 PASS", dt)


if __name__ == "__main__":
  main()
