"""Positive lag matches source at t to measured FK at t+lag. No extrapolation."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .common import (
  HANDS,
  angle,
  checked,
  episode,
  load,
  norm,
  read,
  save,
  table,
  wavepath,
)


def unit(q):
  return q / norm(q)[..., None]


def interp(pair, n, tau):
  """Line and shortest-arc quaternion interpolation. Exact endpoints are legal."""
  f = np.arange(n, dtype=float) + np.asarray(tau) / 5
  if f.min(initial=0) < 0 or f.max(initial=0) > len(pair) - 1:
    raise IndexError("outside measured FK")
  i = np.floor(f).astype(int)
  x, y = pair[i], pair[np.minimum(i + 1, len(pair) - 1)]
  u = (f - i).reshape((n,) + (1,) * (x.ndim - 1))
  p = x[..., :3] * (1 - u) + y[..., :3] * u
  a, b = unit(x[..., 3:]), unit(y[..., 3:])
  dot = (a * b).sum(-1, keepdims=True)
  t = np.arccos(np.minimum(1, abs(dot)))
  b = np.where(dot < 0, -b, b)
  # sinc gives the correct limit as t approaches zero.
  q = unit((1 - u) * np.sinc((1 - u) * t / np.pi) * a + u * np.sinc(u * t / np.pi) * b)
  return np.concatenate((p, q), axis=-1)


def costs(ref, fk):
  """All 151 lags on a shared source support. Outputs [tick,lag,modality]."""
  n = len(ref)
  if len(fk) < n + 30:
    raise ValueError("incomplete lag support")
  out = np.empty((n, 151, 2))
  for k in range(5):
    vals = interp(fk, n + 30 - (k > 0), k)
    y = sliding_window_view(vals, 31 - int(k > 0), axis=0).transpose(0, 2, 1)
    out[:, k::5, 0] = norm(y[..., :3] - ref[:, None, :3]) * 1000
    out[:, k::5, 1] = angle(y[..., 3:], ref[:, None, 3:])
  return out


def excursion(x, mode):
  if not len(x):
    return 0.0
  if mode == 0:
    return norm(np.ptp(x[:, :3], axis=0)) * 1000
  q = x[:, 3:]
  i = angle(q, q[0]).argmax()
  return angle(q, q[i]).max()


def fit(loss, ref, mask, mode, *, periodic=False, local=False):
  n = int(mask.sum())
  result = dict(ms=None, n=n, loss=None, excursion=excursion(ref[mask], mode))
  x = loss[mask, :, mode]
  curve = (np.square(x) if local else x).mean(0) if n else None
  if curve is not None:
    result["loss"] = float(curve.min())
  why = "identified"
  if curve is None or n < 2 or not mask.any():
    why = "no_support"
  elif result["excursion"] < ((40.0, 8.0) if local else (10.0, 2.0))[mode]:
    why = "unexcited"
  elif periodic:
    why = "periodic_use_Q4"
  elif np.ptp(np.flatnonzero(mask)) < 39:
    why = "short"
  elif local and not mask[::4].all():
    why = "gap"
  else:
    k = int(curve.argmin())
    if k in (0, 150):
      why = "edge"
    elif np.min(curve[abs(np.arange(151) - k) >= 20]) <= curve[k] * 1.01 + 1.0e-12:
      why = "flat_or_multimodal"
    else:
      result["ms"] = k
  return dict(result, status=why), curve


def combine(fits):
  v = {}
  for hand in HANDS:
    for axis in ("p", "r"):
      a = [
        u["ms"]
        for u in fits
        if u["hand"] == hand and u["channel"] == axis and u["ms"] is not None
      ]
      if not a:
        raise ValueError(("Calibration incomplete", hand, axis))
      v[f"{hand}_{axis}"] = float(np.mean(a))
  modes = {k: float(np.mean([v[f"{h}_{k}"] for h in HANDS])) for k in ("p", "r")}
  return dict(
    hands=v,
    modalities=modes,
    raw_ms=float(np.mean(list(modes.values()))),
    tau_ms=float(np.mean(list(modes.values()))),
  )


def support(w, samples):
  n = min(samples, len(w["body_state"]) - 30)
  n = max(n, 0)
  valid = (~w["bypass"][:n]) & w["admitted"][:n] & ~w["guard"][:n] & ~w["failed"][:n]
  if "ik_result" in w:
    valid &= w["ik_admitted"][:n] & (w["ik_result"][:n] != 3)
  if n:
    valid &= sliding_window_view(np.isfinite(w["body_state"]).all(1), 31)[:n].all(1)
  return valid


def calibrate(folder, dest, model, cases):
  out = dest / "calibration"
  fits = []
  curves = []
  signatures = set()
  evidence = {}
  for c in cases:
    ep = episode(folder, c)
    p = wavepath(dest, model, c)
    meta = read(p.with_suffix(".json"))
    w = load(checked(p, meta["sha256"]))
    evidence[c["id"]] = meta["sha256"]
    signatures.add(meta["signature"])
    assert meta["complete"]
    valid = support(w, c["samples"])
    for j, h in enumerate(HANDS):
      ref = ep.poses[: len(valid), j]
      fk = w["body_state"][:, 38:52].reshape(-1, 2, 7)[:, j]
      loss = costs(ref, fk)
      for k, axis in enumerate(("p", "r")):
        key = dict(controller=model, id=c["id"], hand=h, channel=axis)
        r, y = fit(loss, ref, valid, k)
        fits.append(dict(key, **r))
        if y is not None:
          curves.extend(
            dict(key, ms=index, cost=v, n=r["n"]) for index, v in enumerate(y)
          )
  assert len(signatures) == 1 and len(evidence) == 8
  lock = dict(
    controller=model, signature=signatures.pop(), source=evidence, **combine(fits)
  )
  f = out / f"{model}.json"
  if f.exists() and read(f) != lock:
    raise ValueError("Changed calibration, choose fresh output root")
  table(out / f"{model}-fits.csv", fits)
  table(out / f"{model}-loss.csv.gz", curves)
  save(f, lock)
  print("LOCK", lock["controller"], lock["tau_ms"], flush=True)
