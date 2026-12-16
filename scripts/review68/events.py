"""All candidate windows, independent engineering selection and clip evidence."""

from collections import defaultdict

import numpy as np

from .scoring import METRICS, system_events
from .shared import ROLES, SIDES


def trace_events(row, hands, records, common, details, stalls, c):
  """All times in ms. Transition bounds [a,b) have feedback endpoints a+1..b."""
  result = []
  n = row["samples"] - 1
  ctrls = [r["meta"]["controller"] for r in records]

  def event(h, a, b, k, metric, values, kind="window", source="", tags=None):
    side = SIDES[h] if h is not None else "both"
    key = f"{row['id']}-{len(result) + 1:05}"
    cov = common[a + 1 : b + 1, h] if h is not None else common[a + 1 : b + 1]
    exact = values[1] is not None and values[2] is not None
    if tags is None and h is not None:
      tags = " ".join(
        name
        for name, mask in hands[h]["labels"].items()
        if mask[min(n - 1, max(0, k - 1))]
      )
    result.append(
      dict(
        event_id=key,
        id=row["id"],
        session=row["session"],
        hand=side,
        start_ms=a * 5,
        end_ms=b * 5,
        worst_ms=k * 5,
        metric=metric,
        kind=kind,
        labels=tags or "",
        source=source,
        coverage=float(np.mean(cov)) if cov.size else 0,
        **dict(zip(ROLES, values, strict=True)),
        delta=values[2] - values[1] if exact else None,
      )
    )

  def emit(h, a, b, metric, x, kind="window", source="", tags=None):
    if not len(x):
      return
    values = []
    for col in x.T:
      values.append(float(np.mean(col)) if np.isfinite(col).all() else None)
    if np.isfinite(x).all():
      d = x[:, 2] - x[:, 1]
      k = a + 1 + int(np.argmax(d if d.mean() >= 0 else -d))
    else:
      k = a + 1
    event(h, a, b, k, metric, values, kind, source, tags)

  length = c["event_ms"] // 5
  for h in range(2):
    errors = np.stack([r["error"][1:, h, :] for r in records], axis=2)
    for a in range(0, n, length):
      b = min(n, a + length)
      for j, metric in enumerate(METRICS[:4]):
        emit(h, a, b, metric, errors[a:b, j])
    # The target segmentation catalogue gives every group an exact jump
    # link even when it is much shorter than the regular scoring window.
    for key, mask in hands[h]["labels"].items():
      if key in (
        "hold",
        "transition",
        "slow_steady",
        "held_hand",
        "moving_hand",
        "after_stop",
        "turn",
      ):
        continue
      if mask.any():
        from_edges = np.flatnonzero(
          np.diff(np.r_[False, mask, False].astype(int))
        ).reshape(-1, 2)
        for a, b in from_edges:
          if b - a < 1:
            continue
          emit(h, int(a), int(b), "aligned_mm", errors[a:b, 2], "group", "", key)
    for rec in records:
      for flag, a, b in system_events(rec, n):
        if h or b <= a:
          continue
        values = [
          float(r["flags"][flag][a:b].mean())
          if flag in r["flags"]
          and len(r["flags"][flag]) >= b
          and (flag != "ik_failure" or "teacher" in r["w"])
          else None
          for r in records
        ]
        k = a + 1
        if flag == "corrected":
          w = rec["w"]
          k += int(
            np.max(
              abs(w["receipt"][a:b, 3] - w["raw_acceleration"][a:b]), axis=1
            ).argmax(axis=0)
          )
        event(None, a, b, k, flag, values, "status", rec["meta"]["controller"])
      if not h and not rec["meta"]["complete"]:
        k = min(n, rec["last"] + 1)
        event(
          None,
          max(0, k - 1),
          k,
          k,
          "termination",
          [None] * 3,
          "status",
          rec["meta"]["controller"],
        )
  for signal, idx, skip in (("J5", 2, 1), ("B30", 3, 11)):
    for a in range(skip, n, length):
      b = min(n, a + length)
      s = np.full((b - a, 3), np.nan)
      for j, r in enumerate(records):
        if r["signals"] is None:
          continue
        v = r["signals"][idx][a : min(r["last"], b)]
        s[: len(v), j] = np.mean(v**2, axis=1)
      vals = [
        float(np.sqrt(col.mean())) if np.isfinite(col).all() else None for col in s.T
      ]
      diff = s[:, 2] - s[:, 1]
      k = a + 1
      if np.isfinite(diff).all():
        k += int((diff if diff.mean() >= 0 else -diff).argmax(axis=0))
      event(None, a, b, k, signal, vals)
  by_window = defaultdict(dict)
  for d in details:
    if d["scope"] == "raw":
      by_window[d["group"], d["hand"], d["start_ms"], d["end_ms"]][d["controller"]] = d
  for (group, hand, start, end), data in by_window.items():
    h = SIDES.index(hand)
    keys = {
      "hold": ["bias_mm", "jitter_mm"],
      "held_hand": ["jitter_mm", "moving_mm"],
      "transition": ["position_mm"],
      "moving_hand": ["aligned_mm"],
      "after_stop": ["overshoot_mm", "not_settled", "settled_ms"],
      "turn": ["extra_crossings", "impact_mm_s2", "turn_j5"],
      "slow_steady": ["along_error_rms_mm_s", "lateral_rms_mm_s"],
    }[group]
    for key in keys:
      values = [data.get(name, {}).get(key) for name in ctrls]
      i, j = start // 5, end // 5
      k = i + 1
      r = records[2]
      if j <= r["last"]:
        k += int(r["error"][i + 1 : j + 1, h, 0].argmax(axis=0))
        if key == "turn_j5":
          k = i + 1 + int(np.sum(r["signals"][2][i:j] ** 2, axis=1).argmax(axis=0))
        elif (
          key == "overshoot_mm" and data[ctrls[2]].get("overshoot_at_ms") is not None
        ):
          k = i + int(data[ctrls[2]]["overshoot_at_ms"] // 5)
        elif key == "jitter_mm":
          xyz = r["fk"][i : j + 1, h, :3]
          k = i + int(np.linalg.norm(xyz - xyz.mean(0), axis=1).argmax(axis=0))
      event(h, i, j, k, key, values, "behavior", "", group)
  for x in stalls:
    if x["scope"] != "raw":
      continue
    h = SIDES.index(x["hand"])
    a, b = x["start_ms"] // 5, x["end_ms"] // 5
    unit = hands[h]["unit"][a:b]
    rates = []
    for r in records:
      xyz = r["fk"][a : b + 1, h, :3]
      if len(xyz) != b - a + 1:
        rates.append(None)
        continue
      vel = np.diff(xyz, axis=0) * 200000
      rates.append(float((vel * unit).sum(1).mean()))
    event(
      h,
      a,
      b,
      b,
      x["definition"] + "_stall",
      rates,
      "stall",
      x["controller"],
      x["group"],
    )
  return result


def select(events, c):
  """Rank comparable windows only. Do not use reward for retrieval."""
  selected = []
  grouped = defaultdict(list)
  for r in events:
    if r["kind"] not in ("group", "status", "stall") and all(
      r[x] is not None for x in ROLES
    ):
      grouped[
        r["kind"], r["metric"], r["labels"] if r["kind"] == "behavior" else ""
      ].append(r)
  for items in grouped.values():
    eligible = [
      x
      for x in items
      if x["coverage"] == 1
      and (x["kind"] != "window" or x["end_ms"] - x["start_ms"] == c["event_ms"])
    ]
    if not eligible:
      continue
    values = np.asarray([[x[k] for k in ROLES] for x in eligible])
    q25, q50, q75 = np.percentile(values, [25, 50, 75], axis=0)
    ranks = defaultdict(list)
    for r, v in zip(eligible, values, strict=True):
      if r["delta"] != 0:
        ranks["worse" if r["delta"] > 0 else "better"].append((abs(r["delta"]), r))
      if (v[1:] > q75[1:]).all() and v[0] < q50[0] and min(v[1:]) > v[0]:
        ranks["policies"].append((min(v[1:]) - v[0], r))
      if (v > q75).all():
        ranks["all_hard"].append((min(v - q75), r))
      if ((v >= q25) & (v <= q75)).all():
        ranks["typical"].append((-np.linalg.norm(v - q50), r))
    for category, pool in ranks.items():
      used = set()
      for _, x in sorted(pool, key=lambda i: -i[0]):
        if x["id"] in used:
          continue
        if category == "typical" and ranks.get("worse"):
          ref = max(ranks["worse"], key=lambda i: i[0])[1]
          if (
            x["hand"] != ref["hand"]
            or x["labels"].split()[:1] != ref["labels"].split()[:1]
          ):
            continue
        used.add(x["id"])
        selected.append(dict(x, category=category, rank=len(used)))
        if len(used) >= c["top_k"]:
          break
  for kind in ("status", "stall"):
    flags = sorted({x["metric"] for x in events if x["kind"] == kind})
    for key in flags:
      pool = [x for x in events if x["kind"] == kind and x["metric"] == key]
      used = set()
      for x in sorted(pool, key=lambda x: x["start_ms"] - x["end_ms"]):
        if x["id"] in used:
          continue
        used.add(x["id"])
        selected.append(dict(x, category=kind, rank=len(used)))
        if len(used) >= c["top_k"]:
          break
  for x in selected:
    x["context_start_ms"] = max(0, x["start_ms"] - c["context_ms"])
    x["context_end_ms"] = x["end_ms"] + c["context_ms"]
  return selected


def examples(clips):
  """Export a small, diverse, deterministic set of genuine full-rate snippets."""
  picked = []
  for key, category in (
    ("aligned_mm", "worse"),
    ("aligned_mm", "better"),
    ("position_mm", "better"),
    ("position_mm", "worse"),
    ("aligned_deg", "worse"),
    ("aligned_mm", "policies"),
    ("aligned_mm", "all_hard"),
    ("aligned_mm", "typical"),
    ("relative_stall", "stall"),
    ("turn_j5", "worse"),
    ("jitter_mm", "worse"),
    ("overshoot_mm", "better"),
    ("state_limit", "status"),
  ):
    for x in clips:
      if (
        x["category"] != category
        or x["metric"] != key
        or x["end_ms"] - x["start_ms"] > 1800
      ):
        continue
      if any(
        y["id"] == x["id"]
        and y["start_ms"] < x["end_ms"]
        and y["end_ms"] > x["start_ms"]
        for y in picked
      ):
        continue
      picked.append(x)
      break
  return picked
