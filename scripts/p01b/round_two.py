"""Capture the second online round in parallel without sharing label or receipt state."""

import argparse

from benchmark_v1.common import save
from p01.model import weights

from .collect import collect, selection
from .common import GROUPS, PB, REPORT
from .fleet import batch, start_workers, stop_workers
from .replay import get_net


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--proof", action="store_true")
  opts = parser.parse_args()
  r = 1 if opts.proof else 2
  if r == 2:
    assert (REPORT / "preflight/parallel_online.json").exists()
  items = []
  cases = selection(r)
  for group in GROUPS:
    folder = PB / "online" / group / f"round{r}"
    folder.mkdir(exist_ok=True, parents=True)
    for i in range(0, 10 if opts.proof else 30, 10):
      seq = cases[i : i + 10]
      if not opts.proof and all((folder / (c["id"] + ".json")).exists() for c in seq):
        continue
      items.append((group, seq))
  if items:
    actors = start_workers([g for g, _ in items], r)
    nets = {
      g: get_net(g, "BC" if r == 1 else "DA", 8192 if r == 1 else 8704) for g in GROUPS
    }
    parties = [
      (pipe, nets[g][0], g, nets[g][1]["weights"], seq)
      for (_, pipe, _), (g, seq) in zip(actors, items, strict=True)
    ]
    elapsed = batch(parties, 96 if opts.proof else None, r)
    for net, item in nets.values():
      assert weights(net) == item["weights"]
    stop_workers(actors)
    if opts.proof:
      save(
        REPORT / "preflight/parallel_online.json",
        dict(
          steps=96,
          lanes=len(items) * 10,
          seconds=elapsed,
          match="array_equal: replay fields, raw, axis, status, ik_stamp, ik_result, teacher_admitted",
        ),
      )
      print("ONLINE PARALLEL PASS")
      return
    save(
      PB / "online/parallel.json",
      dict(seconds=elapsed, inputs=[(g, [c["id"] for c in rows]) for g, rows in items]),
    )
  else:
    elapsed = 0
  for g in GROUPS:
    collect(g, 2, elapsed)


if __name__ == "__main__":
  main()
