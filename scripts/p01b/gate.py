"""Formal no-update checks. The optimizer restore test only uses disposable clones."""

import copy

import numpy as np
import torch
from benchmark_v1.common import load, read, save, sha, table
from p01.dataset import hash_array
from p01.model import DIMS, init, weights
from p01.train import randomness

from .common import CACHE, GROUPS, LAMBDA, PB, REPORT, SEED
from .learning import PARAMETERS, Trainer, atomic_save, gpu_data, rate, setup, update
from .probes import diagnostics, fixed


def main():
  setup()
  gate = REPORT / "preflight"
  sampler = read(gate / "sampler.json")
  config = dict(
    groups=GROUPS,
    initialization=SEED,
    AdamW=PARAMETERS,
    clip=1.0,
    LJ=LAMBDA,
    batch=2048,
    dims=DIMS,
    data=read(gate / "data.json"),
    sampler=sampler,
    contract=read(gate / "contract.json"),
    precision="FP32 IEEE",
    lr_steps={
      t: rate(t) for t in [1, 409, 410, 411, 8191, 8192, 8193, 8704, 8705, 9216]
    },
    bc=8192,
    continuation=1024,
    branch_steps=512,
    online_batches=[[1024, 1024, 0], [1024, 768, 256]],
    shadow_evaluation=False,
    streams=dict(optimization=42, initialization=42, collection=4201, evaluation=4202),
  )
  save(REPORT / "config/formal.json", config)
  np.testing.assert_allclose(
    [rate(t) for t in (1, 410, 8192, 8193, 9216)],
    [3e-4 / 410, 3e-4, 3e-5, 3e-5, 1e-5],
    rtol=1e-14,
  )
  assert rate(410) > rate(411) > rate(8192) and rate(8704) > rate(8705)
  data = gpu_data("Train")
  val = gpu_data("Val")
  y = val[:, 514:530]
  zero = y.square().mean().sqrt().item()
  prev = (y - val[:, 256:272]).square().mean().sqrt().item()
  np.testing.assert_allclose([zero, prev], [4.7373, 0.8066], atol=0.00006)
  tags = load(CACHE / "Train.npz")
  order = np.load(CACHE / "order.npy")
  assert sha(CACHE / "order.npy") == sampler["order"]
  probes = []
  proof = []
  for arch in DIMS:
    p = PB / "models" / f"{arch}-seed42.pt"
    if not p.exists():
      net = init(arch, SEED)
      atomic_save(
        dict(
          arch=arch,
          weights=weights(net),
          network=net.state_dict(),
          steps=0,
          rng=randomness(),
        ),
        p,
      )
    a, b = [Trainer(arch + loss, "BC", p) for loss in ("L0", "L1")]
    assert weights(a.net) == weights(b.net) == a.origin and a.opt is not b.opt
    for s, t in zip(a.net.parameters(), b.net.parameters(), strict=True):
      assert s.data_ptr() != t.data_ptr() and torch.equal(s, t)
    for i in range(8):
      sample = data[torch.as_tensor(order[i], device="cuda")]
      entry = diagnostics(
        a.net, sample, arch + "-init", f"train_{i + 1}", reference=True
      )
      for r in entry:
        r["sample_hash"] = hash_array(tags["id"][order[i]])
      probes += entry
    assert (
      all(param.grad is None for param in a.net.parameters())
      and weights(a.net) == a.origin
    )
    probes += fixed(a.net, data, tags, arch + "-init")
    # Unrelated-axis NaNs, one valid hand, then only action supervision.
    example = sample.clone()
    example[:2048, 523:530] = torch.nan
    example[:1024, 516:523] = torch.nan
    probes += diagnostics(a.net, example, arch + "-probe", "masked", reference=True)
    disposable = copy.deepcopy(b)
    v = update(disposable.net, disposable.opt, sample, "L1", 1)
    disposable.t = 1
    path = PB / "checks" / (arch + "-sandbox.pt")
    disposable.save(path)
    restored = Trainer(arch + "L1", "BC", path)
    for copy_net in [restored, disposable]:
      next_values = update(
        copy_net.net,
        copy_net.opt,
        data[torch.as_tensor(order[1], device="cuda")],
        "L1",
        2,
      )
    assert weights(restored.net) == weights(disposable.net)
    assert (
      weights(a.net) == weights(b.net) == a.origin
      and not a.opt.state
      and not b.opt.state
    )
    for s, t in zip(
      restored.opt.state.values(), disposable.opt.state.values(), strict=True
    ):
      assert all(torch.equal(s[k], t[k]) for k in s)
    proof.append(
      dict(
        arch=arch,
        initial=a.origin,
        initial_file=sha(p),
        parameters=DIMS[arch],
        copy_equal=True,
        restore_verified=True,
        trial_after=weights(restored.net),
        trial_norm=v[4].item(),
        trial_next_norm=next_values[4].item(),
      )
    )
    print(arch, proof[-1])
  table(gate / "gradients.csv", probes)
  save(
    gate / "ready.json",
    dict(
      init=proof,
      config=sha(REPORT / "config/formal.json"),
      zero_rmse=zero,
      copy_rmse=prev,
      first_eight=True,
      adam_restore=True,
      formal_updates_before_start=0,
    ),
  )
  print("GATE PASS", zero, prev)


if __name__ == "__main__":
  main()
