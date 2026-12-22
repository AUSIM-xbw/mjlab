"""P01 numerical contracts, including missing supervision and decoded-action gradients."""

import numpy as np
import torch
from benchmark_v1.common import read, rows, save, table
from scipy.spatial.transform import Rotation

from .base import AX, DEPS, JOINTS, PACK, REVIEW, path
from .features import Kinematics, encode, input_scale
from .model import DIMS, components, init, update, weights


def geometry():
  host = Kinematics()
  g = host.g
  results = []
  eps = 1e-6
  for uid, k in [("D2_055", 688), ("D2_073", 161), ("D4_030", 550), ("D3_010", 9)]:
    row = np.load(path(uid), mmap_mode="r")[k, :514]
    q = row[224:240].astype(float)
    fk, J = host.fk(q)
    _, small = host.fk(q, True)
    ref = g.neutral.copy()
    ref[AX] = q
    np.testing.assert_allclose(encode(g.fk(ref)[:2]), fk, rtol=0, atol=1e-12)
    fd = np.empty_like(J)
    for i in range(16):
      offset = np.zeros_like(ref)
      offset[AX[i]] = eps
      plus = g.fk(ref + offset)[:2]
      minus = g.fk(ref - offset)[:2]
      fd[:, :3, i] = (plus[:, :3] - minus[:, :3]) / (2 * eps)
      a = Rotation.from_quat(plus[:, 3:])
      b = Rotation.from_quat(minus[:, 3:])
      fd[:, 3:, i] = (a * b.inv()).as_rotvec() / (2 * eps)
    np.testing.assert_allclose(fd, J, rtol=0, atol=2e-8)
    for h, cols in enumerate(DEPS):
      np.testing.assert_array_equal(small[h], J[h][:, cols])
      assert not np.any(J[h][:, np.setdiff1d(np.arange(16), cols)])
      assert np.linalg.norm(J[h, :, :2], axis=0).min() > 0.01
    results.append(
      dict(
        id=uid,
        k=k,
        linear=abs(fd[:, :3] - J[:, :3]).max(),
        angular=abs(fd[:, 3:] - J[:, 3:]).max(),
        eps=eps,
      )
    )
  table(REVIEW / "jacobian.csv", results)


def loss_tests():
  b = torch.tensor(np.load(path("D2_001"), mmap_mode="r")[50:53], dtype=torch.float64)
  net = init("N0", device="cpu").double()
  y = b[:, 514:530].clone()

  def parts(out, batch=b):
    result = components(net, out, batch)
    assert result is not None
    return result

  act, t, h = parts(y)
  assert act == 0 and h == 2 and not t.any()
  rho = float(np.sqrt(2) - 1 + 0.04)
  for axis in range(16):
    delta = torch.zeros_like(y)
    delta[:, axis] = net.a[axis]
    l0, task, hands = parts(y + delta)
    torch.testing.assert_close(l0, torch.tensor(rho / 16, dtype=l0.dtype))
    assert hands == 2 and (task >= 0).all()
    pair = []
    for i, dep in enumerate(DEPS):
      j = b[:, 530:].reshape(-1, 2, 6, 9)[:, i]
      u = (j @ delta[:, dep, None]).reshape(-1, 2, 3)
      pair.append(u.square().sum(2).mean(0) / net.task.square())
    torch.testing.assert_close(task, (pair[0] + pair[1]) / 2)
    if axis < 2:
      assert all(v.sum() > 0 for v in pair)
    else:
      assert (pair[1 if axis < 9 else 0] == 0).all()
  sym = b.clone()
  sym[:, 584:] = sym[:, 530:584]
  left, right = y.clone(), y.clone()
  left[:, 2] += 1.0
  right[:, 9] += 1.0
  torch.testing.assert_close(parts(left, sym), parts(right, sym))
  partial = b.clone()
  partial[:, 523:530] = torch.nan
  partial[:, 584:] = torch.nan
  bad = left.clone()
  bad[:, 9:] = torch.nan
  l0, t, h = parts(bad, partial)
  assert h == 1 and torch.isfinite(t).all() and t.sum() > 0
  partial[:, 514] = torch.nan
  a, t, h = parts(bad, partial)
  assert h == 0 and not t.any() and a > 0
  partial[:, 514:] = torch.nan
  opt = torch.optim.AdamW(net.parameters())
  sig = weights(net)
  assert (
    update(net, partial, opt, "L1") is None and not opt.state and weights(net) == sig
  )
  e = torch.full_like(y, 0.1, requires_grad=True)

  def scalar(x):
    a, t, _ = parts(x * net.a)
    return a + 0.3 * t.mean()

  assert torch.autograd.gradcheck(scalar, (e,), atol=2e-6, rtol=2e-5)
  for arch in DIMS:
    m = init(arch, device="cpu")
    assert m.encode(b[:, :514].float()).shape == (3, 768)
    assert torch.isfinite(m(b[:, :514].float())).all()
  s = read(REVIEW / "scale.json")
  _, width = input_scale(s)
  for start in [256, 322, 370, 418, 466]:
    assert (width[start : start + 16] == 120).all()
  return dict(
    architectures=DIMS,
    gradcheck=True,
    zero=True,
    single_axis=16,
    waist=True,
    left_right=True,
    missing_hand=True,
    empty_task=True,
    skip_empty=True,
    nan=True,
    scale=True,
  )


def contribution():
  data = [
    r
    for r in rows(PACK / "action_stats.csv")
    if r["mode"] == "valid" and r["signal"] == "request" and r["unit"] == "axis"
  ]

  def vector(part):
    group = {r["axis"]: r for r in data if r["scope"] == part}
    return np.array([[float(group[k]["sum_sq"]), int(group[k]["n"])] for k in JOINTS])

  full = vector("all")
  compressed = vector("compressed")
  audit = {r["split"]: r for r in rows(REVIEW / "audit.csv")}
  for values, name in [(compressed, "compressed"), (full, "All")]:
    np.testing.assert_allclose(
      values[:, 0].sum(), float(audit[name]["sum_sq"]), rtol=1e-10
    )
    assert (values[:, 1] == int(audit[name]["a2_track_valid"])).all()
  base = [
    r
    for r in rows(PACK / "baselines.csv")
    if r["scope"] == "all" and r["mode"] == "valid" and r["unit"] == "axis"
  ]
  assert len(base) == 16
  for key, raw in [("zero_rms", "raw_zero_rmse"), ("continue_rms", "raw_copy_rmse")]:
    value = np.sqrt(np.mean([float(x[key]) ** 2 for x in base]))
    np.testing.assert_allclose(
      value, read(REVIEW / "sensitivity.json")[raw], rtol=1e-10
    )
  both = []
  for i in range(9):
    ids = [i] if i < 2 else [i, i + 7]
    v, n = full[ids].sum(0)
    c, m = compressed[ids].sum(0)
    r = np.sqrt(v / n)
    u = np.sqrt((v - c) / (n - m))
    both.append(
      dict(
        group=i,
        total_n=int(n),
        compressed_n=int(m),
        full_ss=v,
        compressed_ss=c,
        rms_all=r,
        rms_removed=u,
        ratio=u / r,
      )
    )
  table(REVIEW / "all_sensitivity.csv", both)


def main():
  geometry()
  tests = loss_tests()
  contribution()
  save(REVIEW / "tests.json", tests)
  print(tests)


if __name__ == "__main__":
  main()
