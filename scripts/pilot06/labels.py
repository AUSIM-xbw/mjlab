"""Link actual per-axis MPC knots to admitted solver events, independently of present tracking error."""

import numpy as np
from benchmark_v1.common import DT

REASONS = [
  "usable",
  "bypass",
  "command_invalid",
  "native_hold",
  "braking",
  "reused",
  "nontracking",
  "period",
  "nonfinite",
  "few_knots",
  "unknown",
  "no_solution",
  "approximate_excluded",
]


def classify(w):
  n = len(w["status"])
  ns = w["reference_stamp_ns"]
  active = np.arange(ns.shape[-1]) < w["reference_count"][..., None]
  slots = ns // DT
  i = np.clip(slots, 0, n - 1)
  known = (
    (slots >= 0)
    & (slots <= np.arange(n)[:, None, None])
    & (w["ik_stamp"][i] == ns)
    & w["ik_admitted"][i]
  )
  origin = w["ik_result"][i]
  finite = np.isfinite(w["ik_q"]).all(1)[i]
  ref = np.isfinite(w["reference_position"]) & np.isfinite(w["reference_velocity"])
  typ = np.where(
    ~active,
    0,
    np.where(
      ~known,
      4,
      np.where(
        (origin == 3) | ~finite,
        3,
        np.where(ref & ((origin == 1) | (origin == 2)), origin, 4),
      ),
    ),
  )
  reason = np.zeros((n, 16), "u1")
  st = w["status"]
  for code, bad in [
    (12, (typ == 2).any(2)),
    (11, (typ == 3).any(2)),
    (10, (typ == 4).any(2)),
    (9, w["reference_count"] < 2),
    (8, ~np.isfinite(w["raw"])),
    (7, w["period_ns"] != DT),
    (6, st != 1),
    (5, st == 4),
    (4, st == 3),
    (3, st == 2),
    (2, ~w["command_valid"][:, None]),
    (1, w["bypass"][:, None]),
  ]:
    reason = np.where(bad, code, reason).astype("u1")
  native = (
    (st == 1)
    & w["command_valid"][:, None]
    & (w["period_ns"] == DT)
    & np.isfinite(w["raw"])
    & (w["reference_count"] >= 2)
    & (~active | ref).all(2)
  )
  return dict(
    reason=reason,
    native=native,
    exact=reason == 0,
    valid=(reason == 0) | (reason == 12),
    ref_class=typ.astype("u1"),
  )
