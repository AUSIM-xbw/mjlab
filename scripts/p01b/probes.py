"""Gradient diagnostics on isolated graphs with fixed indices and explicit denominators."""

import numpy as np
import torch
from benchmark_v1.common import load
from p01.dataset import hash_array
from p01.model import components

from .common import CACHE, LAMBDA
from .learning import Terms
from .sampling import ids_by_type


def diagnostics(net, x, label, batch, *, strata=None, reference=False):
  params = list(net.named_parameters())
  names = [n.split(".")[0] for n, _ in params]

  def grads(s):
    tensors = torch.autograd.grad(s, [p for _, p in params], retain_graph=True)
    return torch.cat([t.ravel() for t in tensors])

  def size(a):
    return torch.linalg.vector_norm(a)

  out = net(x[:, :514])
  terms = Terms(net, out, x)
  values = terms.mean()
  if reference:
    a, j, _ = components(net, out, x)
    ref = torch.cat([a[None], j])
    torch.testing.assert_close(values, ref, rtol=1e-5, atol=1e-6)
  rows = []
  offsets = np.cumsum([0] + [p.numel() for _, p in params])
  blocks = {"all": slice(None)}
  for name in ["trunk", "head"]:
    pos = [i for i, s in enumerate(names) if s == name]
    blocks[name] = slice(offsets[pos[0]], offsets[pos[-1] + 1])

  def one(key, mask, whole):
    v = terms.mean(mask, whole)
    task = LAMBDA * v[1:].mean()
    a, j = grads(v[0]), grads(task)
    summed = grads(v[0] + task)
    rel = (size(summed - (a + j)) / size(summed).clamp_min(1e-12)).item()
    assert torch.isfinite(summed).all() and rel < 2e-5, (label, batch, key, rel)
    if key == "all" and reference:
      g = grads(ref[0] + LAMBDA * ref[1:].mean())
      err = (size(g - summed) / size(g).clamp_min(1e-12)).item()
      assert err < 2e-5, err
    else:
      err = None
    count = terms.count if mask is None else terms.den[mask].sum(0)
    den = terms.count if whole else count
    for block, sl in blocks.items():
      g0, g1 = a[sl], j[sl]
      z, o = size(g0).item(), size(g1).item()
      cosine = (
        torch.nn.functional.cosine_similarity(g0, g1, dim=0).item() if z * o else None
      )
      rows.append(
        dict(
          endpoint=label,
          batch=batch,
          subset=key,
          denominator="batch" if whole else "local",
          block=block,
          n=len(x) if mask is None else int(mask.sum()),
          axes=int(den[0]),
          left=int(den[1]),
          right=int(den[2]),
          L0=v[0].item(),
          LJp=v[1].item(),
          LJw=v[2].item(),
          weighted=task.item(),
          L1=(v[0] + task).item(),
          g0=z,
          g1=o,
          ratio=o / z if z else None,
          cosine=cosine,
          total_norm=size(summed[sl]).item(),
          sum_residual=rel,
          reference_residual=err,
        )
      )
    return a, j

  total = one("all", None, False)
  if strata:
    summed = [torch.zeros_like(q) for q in total]
    for k, mask in strata.items():
      if not mask.any():
        continue
      part = one(k, mask, True)
      for s, t in zip(summed, part, strict=True):
        s.add_(t)
      one(k, mask, False)
    for s, t in zip(summed, total, strict=True):
      assert size(s - t) < 2e-5 * size(t) + 1e-7
  return rows


def fixed(net, data, tags, label):
  rows = []
  for name, ix in load(CACHE / "probes.npz").items():
    parts = None
    if name == "mixed":
      cat = ids_by_type(tags["id"][ix])
      comp = tags["compressed"][ix]
      parts = {
        k: torch.as_tensor(v, device="cuda")
        for k, v in dict(
          D2=cat == 0,
          D3=(cat >= 1) & (cat <= 8),
          D4=(cat == 9) & ~comp,
          compressed=comp,
        ).items()
      }
    sample = data[torch.as_tensor(ix, device="cuda")]
    rows += diagnostics(net, sample, label, name, strata=parts)
    for r in rows:
      if r["batch"] == name:
        r["sample_hash"] = hash_array(tags["id"][ix])
  return rows
