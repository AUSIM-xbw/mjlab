"""Only launch after checking frozen inputs, fresh initial states and exact restore."""

import resource
import shutil
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import read, rows, save, sha, table
from p01.dataset import hash_array
from p01.model import DIMS, objective, weights
from p01.train import randomness
from p01b.learning import PARAMETERS, Terms, adam_steps, select, setup
from p02.base import OUT as SOURCE

from .core import BC, ENDS, ORDER, OUT, SSD, TT, VD, checkpoint
from .engine import FIELDS, PARTS, PREF, SUMS, Trainer, rate
from .feed import Feed
from .offline import fixed, fixed_data
from .sampling import ROOT, mapping
from .train import stats


def backward(net, x):
  a = Terms(net, net(x[:, :514]), x)
  params = list(net.parameters())
  cost = select(a.mean(), "L1")
  grad = torch.autograd.grad(cost, params)
  ref = objective(net, x, "L1", lam=0.075)
  assert ref is not None
  torch.testing.assert_close(cost, ref[0], rtol=1e-5, atol=2e-6)
  direct = torch.autograd.grad(ref[0], params)
  g = torch.cat([z.flatten() for z in grad])
  r = torch.cat([z.flatten() for z in direct])
  diff = float((g - r).norm() / r.norm().clamp_min(1e-12))
  assert diff < 2e-5 and torch.isfinite(g).all()
  return dict(
    loss=cost.item(), norm=g.norm().item(), residual=diff, den=a.count.cpu().tolist()
  )


def check_net(g, val):
  setup()
  model = Trainer(g, "BC", checkpoint(g, "BC", 0))
  feed = Feed(model, 8192, chunk=48)
  tic = monotonic()
  b, p, perf = next(feed.batches(0, 48))
  masked = b[0].clone()
  masked[:1024, 523:530] = torch.nan
  masked[:512, 516:523] = torch.nan
  checks = [backward(model.net, s) for s in [b[0], masked]]
  assert all(x.requires_grad for x in model.net.parameters())
  test = model.start()
  learning = np.array([rate(i) for i in (1, 4096, 8192, BC, BC + 1, ENDS[0], ENDS[-1])])
  np.testing.assert_allclose(
    learning[[0, 1, 3, 4, -1]], [3e-4 / 4096, 3e-4, 3e-5, 3e-5, 1e-5], rtol=1e-13
  )
  start = time_step(test, model, 0, b[:16], p[:16])
  fp = model.save(TT / "checks" / (g + "-interrupt.pt"))
  original_hash = sha(fp)
  a = Trainer(g, "BC", fp)
  b2 = Trainer(g, "BC", fp)
  assert (
    a.opt.param_groups[0]["lr"].data_ptr() != b2.opt.param_groups[0]["lr"].data_ptr()
  )
  first = next(iter(a.opt.state.values()))["exp_avg"]
  assert first.data_ptr() != next(iter(b2.opt.state.values()))["exp_avg"].data_ptr()
  before = randomness()
  fixed(model.net, val, "probe")
  after = randomness()
  assert (
    before[0] == after[0]
    and str(before[1]) == str(after[1])
    and torch.equal(before[2], after[2])
    and torch.equal(before[3][0], after[3][0])
  )
  y = time_step(test, model, 16, b[16:], p[16:])
  again = a.start()
  z, p2, other = next(feed.batches(a.t, 48))
  torch.testing.assert_close(z, b[16:], rtol=0, atol=0, equal_nan=True)
  restored = time_step(again, a, 16, z, p2)
  assert hash_array(feed.order[16:48]) == other["base_plan"]
  np.testing.assert_array_equal(restored, y)
  assert weights(a.net) == weights(model.net) != weights(b2.net)
  assert sha(fp) == original_hash and adam_steps(b2.opt) == 16
  for state1, state2 in zip(
    a.opt.state.values(), model.opt.state.values(), strict=True
  ):
    assert all(torch.equal(state1[k], state2[k]) for k in state1)
  lr = torch.tensor(3e-4, device="cuda")
  sandbox = b2.start()
  errors = np.array([sandbox.apply(b[0], p[0], lr)[3].item() for _ in range(96)])
  assert errors[-1] < errors[0] and np.isfinite(errors).all()
  return dict(
    group=g,
    arch=model.arch,
    tests=checks,
    fit=[errors[0], errors[-1]],
    initial=read(checkpoint(g, "BC", 0).with_suffix(".json"))["weights"],
    resumed=weights(a.net),
    optimizer=adam_steps(a.opt),
    prefix=start[0].tolist(),
    sample=other["base_plan"],
    restore_bitwise=True,
    independent=True,
    rng_unchanged=True,
    seconds=monotonic() - tic,
    io=perf,
  )


def time_step(ex, tr, t, b, p):
  lr, y = ex.train(t, b, p)
  stats({}, y)
  tr.t = t + len(b)
  assert adam_steps(tr.opt) == tr.t and lr[0] == rate(t + 1)
  return np.c_[lr, y]


def main():
  tic = monotonic()
  h = read(PREF / "orders.json")
  assert read(PREF / "train-audit.json")["valid"] == 120590984
  assert read(PREF / "val-audit.json")["valid"] == 3023675
  assert (
    read(PREF / "closed.json")["shadow"] == 512
    and read(PREF / "contract.json")["identical"]
  )
  assert (
    len(read(PREF / "fleet.json")["probes"]) == 2
    and len(rows(PREF / "refs.csv")) == 340
  )
  assert read(VD / "review/provenance/limits_probe.json")["tests"] == 96
  assert read(OUT / "data/scale.json") == read(PREF / "trial-scale.json")
  assert read(PREF / "runtime.json")["reference"] == sha(
    SOURCE / "teacher/fixed/source.csv"
  )
  assert h["positions"] == 2415919104 and h["base_pairing"] == 510027366
  assert all(mapping("C", a) == mapping("D", a) for a in ["BC", "DA", "BCplus"])
  assert sha(ROOT / "quotas.npz") == h["quotas"]
  for k in ("A", "B", "C"):
    a = np.load(mapping(k, "BCplus"), mmap_mode="r")
    b = np.load(mapping(k, "DA"), mmap_mode="r")
    np.testing.assert_array_equal(a[:, :1024], b)
  cfg = dict(
    init=42,
    architectures=DIMS,
    optimizer=PARAMETERS,
    clip=1.0,
    lambda_geometry=0.075,
    loss="L1",
    batch=2048,
    precision="FP32 IEEE",
    tf32=False,
    bc=BC,
    warmup=4096,
    lr=[3e-4, 3e-5, 1e-5],
    continuations=ENDS,
    orders=sha(PREF / "orders.json"),
    scale=sha(OUT / "data/scale.json"),
    index=sha(OUT / "data/train-index.csv.gz"),
    val=sha(OUT / "data/val-index.csv.gz"),
    online=[sha(OUT / "online" / f"R{r}.csv") for r in (1, 2)],
    fields=FIELDS,
    sources=PARTS,
    sums=SUMS,
    source=read(PREF / "runtime.json")["reference"],
  )
  save(PREF / "formal.json", cfg)
  init = {}
  for g in ORDER:
    setup()
    tr = Trainer(g, "BC")
    f = checkpoint(g, "BC", 0)
    init[g] = weights(tr.net)
    assert sum(p.numel() for p in tr.net.parameters()) == DIMS[tr.arch]
    if not f.exists():
      tr.save()
    assert read(f.with_suffix(".json"))["weights"] == init[g]
    save(OUT / "train/states" / (f.stem + ".json"), read(f.with_suffix(".json")))
  assert init["A"] == init["B"] == init["C"] == read(PREF / "closed.json")["init"]
  val = fixed_data()
  proof = [check_net(g, val) for g in "BD"]
  table(PREF / "restart.csv", proof)
  # Representative full-sized double-buffer test on disposable state.
  tr = Trainer("C", "BC", checkpoint("C", "BC", 0))
  ex = tr.start()
  stream = Feed(tr, BC)
  speed = []
  for b, p, m in stream.batches(0, 2048):
    start = monotonic()
    result = time_step(ex, tr, tr.t, b, p)
    s = monotonic() - start
    speed.append(
      dict(
        m,
        compute_s=s,
        sps=len(b) / (m["wait_s"] + s),
        final=result[-1, 4],
        host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_bytes=torch.cuda.max_memory_reserved(),
        available_ssd=shutil.disk_usage(SSD).free,
        available_hdd=shutil.disk_usage(TT).free,
      )
    )
    print("LOAD", speed[-1])
    del b, p
  save(
    PREF / "ready.json",
    dict(
      formal=sha(PREF / "formal.json"),
      init=init,
      resume=proof,
      throughput=speed,
      estimated_update_seconds=1179648 / speed[-1]["sps"],
      seconds=monotonic() - tic,
    ),
  )
  print("READY", init, monotonic() - tic)


if __name__ == "__main__":
  main()
