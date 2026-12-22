"""Recover exact sampled batches at saved boundaries, never replay optimizer steps."""

import numpy as np
import torch
from benchmark_v1.common import rows, table
from p01.base import N, roster
from p01.dataset import hash_array
from p01.model import weights

from .common import CACHE, GROUPS, PB, REPORT, ckpt, name
from .learning import load_network, load_state, setup
from .probes import diagnostics


def main():
  setup()
  ordered = np.load(CACHE / "order.npy", mmap_mode="r")
  examples = np.load(CACHE / "Train.npy", mmap_mode="r")
  codes = np.load(CACHE / "Train.npz")["id"]
  compressed = [
    (int(c["index"]), c["id"])
    for c in roster()
    if c["kind"] == "compressed" and c["split"] == "Train"
  ]
  out = []
  for g in GROUPS:
    for arm, steps in (
      ("BC", [0, 512, 1024, 2048, 4096, 6144]),
      ("BCplus", [8192, 8704]),
      ("DA", [8192, 8704]),
    ):
      info = rows(PB / "logs" / (g + "-" + arm + ".csv"))
      for step in steps:
        path = (
          ckpt(g, "BC" if step <= 8192 else arm, step)
          if step
          else PB / "models" / (g[:2] + "-seed42.pt")
        )
        saved = load_state(path)
        net = load_network(g[:2], saved["network"])
        assert weights(net) == saved["weights"]
        i = step if arm == "BC" else step - 8192
        idx = ordered[step, : 1024 if arm == "DA" else 2048]
        points = [examples[idx]]
        ids = [codes[idx]]
        sources = [np.zeros(len(idx), np.int64)]
        if arm == "DA":
          for r, pos, n in (
            [(1, 0, 1024)] if step == 8192 else [(2, 0, 768), (1, 512 * 1024, 256)]
          ):
            folder = PB / "online" / g / f"round{r}"
            meta = saved["sampler"]["pools"].get(r)
            order = np.load(folder / "order.npy")
            if meta:
              assert hash_array(order) == meta["order"]
            ix = order[pos : pos + n]
            ids.append(np.load(folder / "ids.npy")[ix])
            points.append(np.load(folder / "data.npy", mmap_mode="r")[ix])
            sources.append(np.full(n, r, np.int64))
        x = torch.from_numpy(np.concatenate(points)).cuda()
        token = np.concatenate(ids)
        source = np.concatenate(sources)
        digest = hash_array(np.stack([token, source]))
        assert digest == info[i]["batch"] and int(info[i]["step"]) == step + 1
        strata = {uid: (token // N == z) & (source == 0) for z, uid in compressed}
        strata["regular_demo"] = (source == 0) & ~np.any(
          np.stack(list(strata.values())), axis=0
        )
        d4 = next(k for k, u in compressed if u == "D4_030")
        for r in (1, 2):
          strata[f"pool{r}_030"] = (source == r) & (token // N == d4)
          strata[f"pool{r}_other"] = (source == r) & (token // N != d4)
        probe = name(g, arm, step + 1)
        parts = {k: torch.as_tensor(v, device="cuda") for k, v in strata.items()}
        records = diagnostics(net, x, probe, "pre_update", strata=parts)
        for k in ("L0", "LJp", "LJw"):
          np.testing.assert_allclose(
            records[0][k], float(info[i][k]), rtol=1e-5, atol=1e-7
          )
        out.extend(
          dict(r, group=g, arm=arm, completed=step, batch_sha256=digest)
          for r in records
        )
        assert weights(net) == saved["weights"]
        print("PROBE", probe, len(records))
  table(REPORT / "train/case_probes.csv", out)
  print("PROBE COMPLETE")


if __name__ == "__main__":
  main()
