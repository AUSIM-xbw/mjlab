"""One lossless numeric trajectory per file, branch-only suffixes after a verified prefix."""

from io import BytesIO

import numpy as np
import zstandard as zstd
from benchmark_v1.common import checked, read, sha
from p01.base import DEPS
from pilot06.labels import classify

from .base import AX, DT, N, stage


def wave(c):
  folder = "native_repeat" if c.get("repeat") else "native"
  return stage(c["batch_id"]) / folder / (c["id"] + ".npz.zst")


def history_case(c, a):
  if a is not None and read(branch(a).with_suffix(".json")).get("repeat"):
    return dict(c, repeat=True)
  return c


def branch(a):
  return stage(a["batch_id"]) / "forks" / (a["id"] + ".npz.zst")


def write(path, w):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(".part")
  stream = BytesIO()
  np.savez(stream, **w)
  payload = zstd.ZstdCompressor(level=1, write_checksum=True).compress(
    stream.getbuffer()
  )
  tmp.write_bytes(payload)
  tmp.replace(path)
  return sha(path)


def load(path, keys=None, check=False):
  if check:
    checked(path, read(path.with_suffix(".json"))["sha256"])
  buf = zstd.ZstdDecompressor().decompress(path.read_bytes())
  with np.load(BytesIO(buf)) as z:
    return dict(z) if keys is None else {k: z[k] for k in keys}


def pre(w, first=None):
  n = len(w["receipt"])
  p = np.zeros((n, 3, 16))
  if first is None:
    p[0, 0] = w["body_state"][0, AX]
  else:
    p[0] = first
  p[1:] = w["receipt"][:-1, [0, 1, 3]]
  return p


def shrink(w, k0=0, prefix=None, inject=0, zero=False):
  n = len(w["raw"])
  ticks = np.arange(k0, k0 + n)
  times = ticks[:, None] * DT
  assert np.array_equal(w["sequence"], ticks + 1)
  for key, shift in [("start_ns", -5), ("endpoint_ns", -4), ("feedback_stamp_ns", 0)]:
    assert np.all(w[key] == times + shift * DT), (key, np.unique(w[key] - times)[:8])
  assert np.all(w["command_valid"])
  command = w["receipt"]
  assert np.isfinite(command).all()
  drift = abs(
    np.stack(
      [w[k] for k in ("position_start", "velocity_start", "previous_acceleration")],
      axis=1,
    )
    - w["pre"]
  )
  if drift.max() > 1e-10:
    raise ValueError(
      ("off receipt", np.unravel_index(drift.argmax(), drift.shape), drift.max())
    )
  top = max(1, int(w["reference_count"].max()))
  for key in ("reference_stamp_ns", "reference_position", "reference_velocity"):
    w[key] = w[key][..., :top]
  # Offset all source knots consistently, preserving their causal IK provenance.
  if prefix is None:
    labels = classify(w)
  else:
    active = np.arange(top) < w["reference_count"][..., None]
    back = int(
      np.clip(k0 - (w["reference_stamp_ns"][active].min(initial=k0 * DT) // DT), 0, k0)
    )
    x = {}
    for key in (
      "reference_count",
      "reference_stamp_ns",
      "reference_position",
      "reference_velocity",
      "status",
      "period_ns",
      "command_valid",
      "ik_stamp",
      "ik_result",
      "ik_q",
      "ik_admitted",
      "bypass",
      "raw",
    ):
      prev = (
        prefix[key][k0 - back : k0]
        if key.startswith("ik_")
        else np.zeros((back, *w[key].shape[1:]), w[key].dtype)
      )
      x[key] = np.concatenate((prev, w[key]))
    for key in ("ik_stamp", "reference_stamp_ns"):
      v = x[key]
      v[v >= 0] -= (k0 - back) * DT
    labels = {k: v[back:] for k, v in classify(x).items()}
  keep = (
    "body_state receipt raw status reference_count reference_stamp_ns reference_position reference_velocity period_ns sequence command_valid native_preview bypass failed ik_stamp ik_result ik_q ik_admitted ik_reason elbow residual admitted waist_nm contact_mm shoulders timing_ns"
  ).split()
  out: dict = {k: w[k] for k in keep}
  if prefix is not None:
    out.update(flags=w["flags"], drive=w["drive"])
  # Source files are finite, adjacent and trusted continuously from FK(q0).
  # The independently audited Observer is ready after its sixth accepted packet.
  ready = (ticks >= 5) & (ticks < N)
  main = (ticks < N) & (np.arange(n) >= inject) & (not zero)
  axis = labels["valid"] & (main & ready)[:, None]
  out.update(
    labels,
    main=main,
    ready=ready,
    axis=axis,
    hand=axis[:, DEPS].all(-1),
    target_legal=ticks < N,
    entry=ticks < N,
    decision_ns=times[:, 0],
  )
  for k in ["reference_count", "reference_stamp_ns", "period_ns"]:
    if np.all(out[k] == out[k][:, :1]):
      out[k] = out[k][:, :1]
  for k in ("body_state", "waist_nm", "contact_mm", "shoulders"):
    value = out[k].astype("f4")
    if np.array_equal(value, out[k], equal_nan=True):
      out[k] = value
  return out, float(drift.max())


def read_wave(c, keys=None):
  return load(wave(c), keys)
