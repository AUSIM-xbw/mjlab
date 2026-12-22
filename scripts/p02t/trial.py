"""Isolated cache and graph throughput trial. No formal sampler or checkpoint."""

import resource
import time

import numpy as np
import torch
from benchmark_v1.common import load, read, save
from p01.model import weights
from p01.prepare import scale
from p01b.learning import PARAMETERS, setup, update

from .cache import gather, source
from .core import OUT, TT
from .engine import Execution, optimizer, policy, rate
from .sampling import mix


def main():
  setup()
  chunk = 256
  entries = [load(p) for p in sorted((TT / "index/B01/base").glob("*.npz"))]
  assert len(entries) == 120
  ids = np.concatenate([e["ids"] for e in entries])
  sums = scale(np.sum([e["moments"] for e in entries], axis=0))
  save(OUT / "preflight/trial-scale.json", sums)
  sums = read(OUT / "preflight/trial-scale.json")
  rng = np.random.default_rng(42)
  order = mix(ids, rng, chunk * 2048)[: chunk * 2048]
  tic = time.monotonic()
  host = torch.empty((len(order), 638), pin_memory=True)
  src = source()
  slots = np.argsort(order).astype("i4")
  gather(src, order[slots], host.numpy(), slots, nt=12)
  io = time.monotonic() - tic
  batch = host.cuda().view(chunk, 2048, 638)
  assert torch.isfinite(batch).all()
  partitions = torch.zeros((chunk, 5, 2048), device="cuda")
  partitions[:, 0] = 1
  rows = []
  for arch in ("N0", "N1"):
    net = policy(arch, sums)
    obj = optimizer(net)
    run = Execution(net, obj, arch, sums)
    ref = policy(arch, sums)
    opt = torch.optim.AdamW(ref.parameters(), **PARAMETERS)
    for t in range(1, 4):
      target = update(ref, opt, batch[t - 1], "L1", 1, partitions[t - 1])
      val = run.apply(
        batch[t - 1], partitions[t - 1], torch.tensor(3e-4 / 410, device="cuda")
      )
      torch.testing.assert_close(target, val, atol=1e-5, rtol=1e-5)
      same = weights(net) == weights(ref)
      print("EAGER", arch, t, same, float(torch.max(abs(val - target))))
    tic = time.monotonic()
    _, values = run.train(3, batch, partitions)
    elapsed = time.monotonic() - tic
    rows.append(
      dict(
        arch=arch,
        loss=float(values[-1, 3]),
        s=elapsed,
        steps=chunk,
        steps_s=chunk / elapsed,
        data_s=io,
        host_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        gpu_gib=torch.cuda.max_memory_reserved() / 1024**3,
        exact=same,
        lr=rate(3 + chunk),
      )
    )
    print("TRIAL", rows[-1])
  save(OUT / "preflight/trial.json", rows)


if __name__ == "__main__":
  main()
