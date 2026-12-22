"""Candidate histories and perturbation allocation, fixed before measuring the responses."""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from benchmark_v1.common import angle, checked, digest, norm, read, save, sha
from p01.base import HI, LO

from .base import LEVELS, OUT, PARTS, SEED, cases_of, stage, target
from .records import read_wave, wave
from .snapshots import SLOTS

TRIALS = [(0.02, 0.05, 4, 10), (0.05, 0.15, 6, 16), (0.15, 0.30, 10, 20)]


def candidates(c, w=None, p=None):
  f = wave(c)
  meta = read(f.with_suffix(".json"))
  if w is None:
    checked(f, meta["sha256"])
  keys = ["ready", "axis", "admitted", "receipt", "body_state", "failed", "bypass"]
  if w is None:
    w = read_wave(c, keys)
  if p is None:
    p = target(c).poses[:, :2]
  out = []
  for k in [115, 335, 562] if c["batch_id"] == "DEV" else SLOTS:

    def reason(k=k):
      if len(w["ready"]) < k + 220 or w["failed"][: k + 220].any():
        return "short_prefix_or_terminal"
      if not w["ready"][k - 40 : k + 1].all():
        return "not_ready"
      if not w["admitted"][k - 40 : k + 1].all() or w["bypass"][k - 40 : k + 1].any():
        return "disconnected"
      if not w["axis"][k].all():
        return "invalid_request"
      q = w["receipt"][k - 1, 0]
      if np.any(q < LO - 1e-6) or np.any(q > HI + 1e-6):
        return "outside_nominal"
      return ""

    speed = 200000 * norm(p[k, :, :3] - p[k - 1, :, :3])
    spin = 200 * angle(p[k, :, 3:], p[k - 1, :, 3:])
    event = (
      "hold"
      if speed.max() < 1e-5 and spin.max() < 0.001
      else "start"
      if k == 228
      else "turn"
      if any(abs(k - x) < 130 for x in c["reversals"])
      else "rotate"
      if spin.max() >= 5 and speed.max() < 5
      else "slow"
      if speed.max() < 20
      else "dual"
      if speed.min() > 1
      else "motion"
    )
    out.append(
      dict(
        parent=c["id"],
        family_id=c["family_id"],
        kind=c["kind"],
        suite=c["suite"],
        group=c["group"],
        k=k,
        event=event,
        speed=speed,
        spin=spin,
        exclude=reason(),
        mother=meta["sha256"],
      )
    )
  return out


def direction(rng, part, i):
  d = np.zeros(16)
  side = i % 2
  start = 2 + side * 7
  arm = rng.choice([-1.0, 1.0], 7) * rng.uniform(0.15, 1.0, 7)
  if part == "local":
    d[start + (i // 2) % 7] = 1
  if part == "multi":
    d[start : start + 7] = arm
  if part in ("waist", "coupled"):
    d[:2] = rng.choice([-1.0, 1.0], 2) * rng.uniform(0.4, 1.0, 2)
    if i % 3 < 2:
      d[i % 3] = 0
    if part == "coupled":
      d[start : start + 7] = arm
  if part == "bimanual":
    d[2:9] = arm
    d[9:] = arm if i % 3 == 0 else -arm if i % 3 == 1 else rng.uniform(-1.0, 1.0, 7)
  return d / np.max(np.abs(d))


def main(batch):
  dev = batch == "DEV"
  root = stage(batch)
  cases = [c for c in cases_of(batch) if c["suite"] != "D4"]
  seed = [SEED, 0 if dev else int(batch[1:]), 31]
  rng = np.random.default_rng(seed)
  path = root / "anchors.json"
  if path.exists():
    print("FROZEN", sha(path))
    return
  cached = {}
  for f in sorted((root / "candidates").glob("*.json")):
    cached.update(read(f))
  left = [c for c in cases if c["id"] not in cached]
  with ThreadPoolExecutor(4) as pool:
    for c, values in zip(left, pool.map(candidates, left), strict=True):
      cached[c["id"]] = values
  rows = [r for c in cases for r in cached[c["id"]]]
  for c in cases:
    assert cached[c["id"]][0]["mother"] == read(wave(c).with_suffix(".json"))["sha256"]
  eligible = [r for r in rows if not r["exclude"]]
  counts = Counter(r["exclude"] or "eligible" for r in rows)
  print("CANDIDATES", counts, Counter(r["k"] for r in eligible))
  total = 60 if dev else (720 if batch == "V99" else 7200)
  weight = {
    115: 1.3,
    228: 2.1,
    335: 1.6,
    530: 1.3,
    562: 1.2,
    675: 1.1,
    922: 0.65,
    1280: 0.45,
  }
  ordering = sorted(eligible, key=lambda r: rng.exponential() / weight[r["k"]])
  chosen = []
  parent = defaultdict(list)
  family = Counter()
  for limit in range(1, 36):
    for r in ordering:
      f = r["family_id"]
      used = parent[r["parent"]]
      if family[f] >= limit or any(abs(r["k"] - k) < 220 for k in used):
        continue
      chosen.append(r)
      family[f] += 1
      used.append(r["k"])
      if len(chosen) == total:
        break
    if len(chosen) == total:
      break
  assert len(chosen) == total, (len(chosen), counts)
  if dev:
    trials = TRIALS
    assignments = [(part, j) for part in PARTS for j in range(3) for _ in range(4)]
  else:
    config = read(OUT / "recovery/severity.json")
    trials = config["trials"]
    levels = rng.choice(3, total, p=config["probability"])
    assignments = list(
      zip(
        np.repeat(PARTS, np.array([6, 5, 3, 3, 3]) * (total // 20)), levels, strict=True
      )
    )
  rng.shuffle(assignments)
  indices = Counter()
  for i, (r, (part, j)) in enumerate(zip(chosen, assignments, strict=True)):
    low, high, start, end = trials[j]
    d = direction(rng, part, indices[part])
    indices[part] += 1
    r.update(
      id=f"{batch}-A{i + 1:04}",
      batch_id=batch,
      part=part,
      prior=LEVELS[j],
      r=rng.uniform(low, high),
      length=int(rng.integers(start, end + 1)),
      direction=d,
    )
  summary = dict(
    seed=seed,
    selection="weighted random order within increasing family reuse cap; windows disjoint",
    weights=weight,
    candidates=counts,
    parents=len({r["parent"] for r in chosen}),
    reuses=family,
    counts=indices,
    slots=Counter(r["k"] for r in chosen),
    events=Counter(r["event"] for r in chosen),
    base=sha(root / "manifest.json"),
    severity=None if dev else digest(config),
  )
  save(path, dict(summary=summary, anchors=chosen))
  print(
    "ANCHORS", len(chosen), indices, len(family), summary["slots"], summary["events"]
  )


if __name__ == "__main__":
  main(sys.argv[1])
