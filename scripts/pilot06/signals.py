"""Common time domains, pose and target-derived intervals for the pilot."""

import numpy as np
from benchmark_v1.behavior import spans, vel
from benchmark_v1.common import angle, checked, load, norm, read
from benchmark_v1.delay import interp

from .base import BINS, ROOT, N, wave
from .space import speedbin

OUT = ROOT / "analysis"
CACHE = ROOT / "derived"


def mechanism(c):
  return dict(
    id=c["id"],
    suite=c["suite"],
    task=c["kind"],
    difficulty=c["difficulty"],
    pair_id=c["pair_id"],
    member=c["role"],
  )


def data(c, check=False):
  f = wave(c)
  meta = read(f.with_suffix(".json"))
  w = load(checked(f, meta["sha256"]) if check else f)
  fp = ROOT / c["input"]
  return load(checked(fp, c["input_sha256"]) if check else fp)["poses"][:, :2], w, meta


def measure(p, w, tau):
  # State k is the measurement BEFORE command k.
  fk = w["body_state"][:, 38:52].reshape(-1, 2, 7)
  n = min(len(p), len(fk) - 1)
  usable = np.isfinite(fk).all((1, 2)) & (norm(fk[:, :, 3:]) > 1.0e-8).all(1)
  end = np.flatnonzero(~usable)
  m = min(n, max(0, (int(end[0]) if end.size else len(fk)) - 1 - int(np.ceil(tau / 5))))
  aligned = interp(fk, m, tau)

  def errors(z):
    return np.stack(
      [
        norm(p[: len(z), :, :3] - z[:, :, :3]) * 1000,
        angle(p[: len(z), :, 3:], z[:, :, 3:]),
      ],
      2,
    )

  return n, fk, aligned, errors(fk[:n]), errors(aligned)


def speeds(p):
  a, b = vel(p)
  return np.stack([norm(a), norm(b)], 1)


def freq(c, h):
  if h not in c["moving"]:
    return 0.0
  a = c["parameters"]
  if c["kind"] == "compressed":
    return a["hz"]
  if c["kind"] != "sine":
    return None
  return (
    a["freq"]
    * a["time_scale"]
    * (1.21 if c["relation"] == "async" and h != c["hand"] else 1.0)
  )


def phase(c):
  w = c["windows"]
  names = np.full(N, "lead", dtype="<U19")
  for key in (
    "active",
    "hold",
    "enter",
    "dwell",
    "back",
    "moving_return",
    "cycles",
    "cruise",
  ):
    if key in w:
      a, b = w[key]
      names[a:b] = key
  for k in c["reversals"]:
    names[max(0, k - 5) : k + 6] = "reversal"
  return names


def strata(p):
  v = speeds(p)
  # First sample has no backward difference. Keep it separate.
  return v, np.column_stack(
    [
      np.where(np.isfinite(x), speedbin(x, BINS[k]), -1)
      for x, k in zip(v.T, ("speed", "spin"), strict=True)
    ]
  )


def plateau(p):
  # Require at least five consecutive identical nonzero increments.
  from benchmark_v1.behavior import diff

  result = np.zeros((len(p), 2), bool)
  for j, inc in enumerate(diff(p[1:], p[:-1])):
    equal = norm(np.diff(inc, axis=0)) < 1.0e-9
    for a, b in spans(equal, 4):
      if norm(inc[a]) * 200 > 1.0e-5:
        result[a + 1 : b + 2, j] = True
  return result


def longest(x):
  return max((b - a for a, b in spans(x)), default=0)


def mask_counts(valid):
  a = valid.sum(1)
  return dict(
    full=int((a == 16).sum()),
    partial=int(((a > 0) & (a < 16)).sum()),
    none=int((a == 0).sum()),
    axis_ticks=int(a.sum()),
    ticks=len(a),
    longest_without_full=longest(a != 16),
    longest_without_any=longest(a == 0),
  )


def pad(x, n=N):
  a = np.zeros(n, dtype=bool)
  a[: min(n, len(x))] = x[:n]
  return a
