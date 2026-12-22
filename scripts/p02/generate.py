"""Family-first D2/D3/D4 construction. Only inputs and geometric witnesses are available here."""

import multiprocessing as mp
import sys
from collections import Counter
from time import monotonic

import numpy as np
from benchmark_v1.common import angle, checked, digest, norm, read, save, sha
from benchmark_v1.generate import Geometry, certify, grid, move, smooth, span
from benchmark_v1.runtime import configure
from p01.base import HI, LO
from pilot06 import generation as gen
from pilot06.base import KINDS, T

from .base import AX, BATCHES, LIBRARY, OUT, SEED, N, packed, stage, xyzcode

Q: np.ndarray
D2 = dict(random=864, sparse=432, waypoints=540, coordinated=324)
D3 = dict(zip(KINDS, [192, 464, 398, 202, 172, 212, 388, 132], strict=True))
D4 = dict.fromkeys(("reach", "orient", "conflict", "compressed", "offset"), 144)


def plan(batch):
  if batch == "V99":
    from p02t.holdout import plan as holdout

    return holdout()
  dev = batch == "DEV"
  specs = []
  for d, quota in [("D2", D2), ("D3", D3), ("D4", D4)]:
    for kind, n in quota.items():
      for i in range((2 if d != "D4" else 1) if dev else n):
        specs.append((d, "G1", "", i, [kind]))
  for i in range(1 if dev else 180):
    specs.append(("D3", "G2", "", i, list(KINDS)))
  for j, a in enumerate(gen.PAIRS, 1):
    for i in [0, 5] if dev else range(60):
      k = a[i % 6]
      specs.append(
        ("D3", "G3", "C" + str(j), i, [k, k] if isinstance(k, str) else list(k))
      )
  if not dev:
    assert Counter((d, g) for d, g, _, _, ks in specs for _ in ks) == {
      ("D2", "G1"): 2160,
      ("D4", "G1"): 720,
      ("D3", "G1"): 2160,
      ("D3", "G2"): 1440,
      ("D3", "G3"): 720,
    }
    assert Counter(k for d, _, _, _, ks in specs if d == "D3" for k in ks) == dict(
      zip(KINDS, [432, 864, 648, 432, 432, 432, 648, 432], strict=True)
    )
  return specs


def roster(batch):
  global Q
  idx = 0 if batch == "DEV" else int(batch[1:])
  specs = plan(batch)
  root = stage(batch)
  rng = np.random.default_rng([SEED, idx, 10])
  meta = read(OUT / "coverage/bank.json")
  blocks = []
  for i, h in enumerate(meta["blocks"]):
    with np.load(checked(LIBRARY / f"block{i:02}.npz", h)) as z:
      blocks.append(tuple(z[k] for k in ("q", "bin", "reason", "style")))
  Q, b, why, style = (np.concatenate(x) for x in zip(*blocks, strict=True))
  weights = [Counter(), Counter()]
  if 1 < idx < 99:
    for prev in BATCHES[: idx - 1]:
      assert (stage(prev) / "reviewed.json").is_file()
      with np.load(stage(prev) / "family100.npz") as x:
        for h in (0, 1):
          weights[h].update(
            dict(zip(x[f"key{h}"].tolist(), x[f"count{h}"].tolist(), strict=True))
          )
  keys = xyzcode(b, 4)
  ids = np.arange(len(why))
  domain = (
    (ids % 37 == 0)
    if not idx
    else (ids % 37 != 0) & ((ids + ids // 1024) % 4 == idx - 1)
  )
  if batch == "V99":
    from p02t.holdout import unused

    domain = unused(ids)
  eligible = np.flatnonzero(domain & (why == 0))
  # A random disjoint reserve for each family prevents q0 reuse even after a retry.
  sizes = len(eligible) // len(specs)
  reserves = rng.permutation(eligible)[: len(specs) * sizes].reshape(len(specs), -1)
  ret = []
  for z, spec in enumerate(specs):
    family = f"{batch}-F{z + 1:04}"
    pool = reserves[z, : min(sizes, 36)]
    n = np.array([[weights[h][int(k)] for h, k in enumerate(keys[j])] for j in pool])
    prob = np.minimum(1.0, (n + 1.0) ** -0.5).mean(1)
    edge = z % 20 in (2, 9)
    prob *= np.where(style[pool] >= 8, 1 if edge else 0.006, 0.05 if edge else 1.0)
    if spec[2] in ("C1", "C3"):
      prob *= np.where(style[pool] < 5, 1.0, 0.12)
    order = rng.choice(len(pool), len(pool), replace=False, p=prob / prob.sum())
    for h, k in enumerate(keys[pool[order[0]]]):
      weights[h][int(k)] += 1
    ret.append(
      dict(
        batch=batch,
        family=family,
        spec=spec,
        z=z,
        seed=[SEED, idx, z, 17],
        edge=edge,
        indices=pool[order],
        n=n[order],
        p=(prob / prob.sum())[order],
      )
    )
  f = root / "selection.json"
  obj = dict(
    reserved_per_family=sizes,
    rule="mean_h min(1,1/sqrt(1+n_h100)); prior realized families plus planned first choices",
    edge_share=0.10,
    seed=[SEED, idx, 10],
    families=ret,
  )
  if f.exists():
    assert digest(read(f)) == digest(obj)
  else:
    save(f, obj)
  return ret


def joints(g, c, q, rng, i, trial):
  k = c["kind"]
  x = q[AX]
  y = np.tile(q, (N, 1))
  amp = np.minimum(
    np.r_[0.25, 0.135, np.tile([0.33, 0.23, 0.37, 0.32, 0.46, 0.42, 0.46], 2)],
    0.84 * np.minimum(x - LO, HI - x),
  )
  amp *= rng.uniform(0.32, 1.0, 16) * max(0.26, 0.85**trial)
  if k == "sparse":
    pick = (i + 3 * trial) % 16
    keep = [pick] + ([pick + 1] if i % 3 == 2 and pick not in (1, 8, 15) else [])
    amp[~np.isin(np.arange(16), keep)] = 0
  if k == "waypoints":
    signal = np.zeros((N, 16))
    prev = np.zeros(16)
    for j in range(5):
      target = rng.uniform(-1.0, 1.0, 16) if j < 4 else np.zeros(16)
      signal += smooth((T - 1 - 3.2 * j) / 2.85)[:, None] * (target - prev)
      prev = target
  else:
    f = rng.uniform(0.065, 0.73, 16)
    phase = rng.uniform(0, 2 * np.pi, 16)
    if k == "coordinated":
      f[:] = rng.uniform(0.14, 0.42)
      phase[:] = 0
      phase[2:9] = np.pi
      phase[9:] = np.pi * (i % 2)
    env = smooth((T - 1) / 1.75) * smooth((17 - T) / 1.75)
    signal = env[:, None] * (
      0.71 * np.sin(2 * np.pi * T[:, None] * f + phase)
      + 0.29 * np.cos(2 * np.pi * T[:, None] * f * 0.46 - phase)
    )
  y[:, AX] += amp * signal
  ix = np.arange(N)
  proof = certify(g, ix, y)
  if (
    not proof["continuous_witness"]
    or proof["velocity_ratio"] > 1
    or proof["acceleration_ratio"] > 1
  ):
    raise ValueError("joint geometry or dynamics")
  c.update(
    parameters=dict(amplitude=amp),
    windows=dict(active=[200, 3400], hold=[3400, N]),
    relation=k,
    proof=proof,
  )
  return np.stack([gen.fk(g, j) for j in y]), ix, y


def stress(g, c, q, rng, i):
  p = np.tile(g.fk(q), (N, 1, 1))
  h = c["hand"]
  k = c["kind"]
  d = gen.unit(rng.normal(size=3))
  v = gen.unit([1, 0.13 * d[0], d[2] * 0.4])
  s = span((T - 1) / 4, (T - 9) / 4)
  hz = 0.0
  amount = 0.0
  if k == "reach":
    amount = rng.uniform(0.24, 0.49)
    move(p, h, np.outer(amount * s, v))
  elif k == "orient":
    amount = rng.uniform(118, 178)
    move(p, h, r=np.outer(amount * s, d))
  elif k == "conflict":
    center = p[0, :2, :3].mean(0) + d * 0.064
    for j in (0, 1):
      move(p, j, np.outer(s, center - p[0, j, :3]))
  elif k == "compressed":
    amount = 0.072
    hz = 3.6 + 0.36 * (i % 6)
    sig = s * np.cos(2 * np.pi * hz * (T - 5))
    move(p, h, np.outer(amount * sig, d), np.outer(11 * sig, v))
  elif k == "offset":
    amount = rng.uniform(0.037, 0.091)
    move(p, h, np.outer(amount * s, d))
  delta = 0.025 * span((T - 13) / 1.75, (T - 15.25) / 1.75)
  move(p, h, np.outer(delta, d))
  ix, y = grid(g, q, p[2600:], step=10)
  ret = certify(g, ix, y)
  if not ret["timed_witness"]:
    raise ValueError("unwitnessed return")
  c.update(
    relation="boundary",
    windows=dict(
      active=[200, 3400],
      enter=[200, 1000],
      dwell=[1000, 1800],
      back=[1800, 2600],
      recovery=[2600, N],
      moving_return=[2600, 3400],
      hold=[3400, N],
    ),
    parameters=dict(direction=d, outward=v, hz=hz, amount=amount),
    recovery_proof=ret,
  )
  return p, ix + 2600, y


def check_start(g, q, p):
  init = g.fk(q)[:2]
  mm = norm(init[:, :3] - p[0, :2, :3]) * 1000
  deg = angle(init[:, 3:], p[0, :2, 3:])
  if mm.max() > 0.001 or deg.max() > 0.001:
    raise ValueError("initial pose")
  if np.any(q[AX] < LO) or np.any(q[AX] > HI):
    raise ValueError("initial limits")
  return mm, deg


def create(job, trial, ix0):
  d, group, pair, i, kinds = job["spec"]
  g = gen.geo
  family = job["family"]
  q0 = Q[ix0]
  rng = np.random.default_rng([*job["seed"], trial])
  a = gen.params(rng, i % 6 if pair else i, kinds[0], pair, trial)
  h = int(rng.integers(2))
  seq = []
  for j, k in enumerate(kinds):
    u = f"{family}-{j + 1}"
    q = q0.copy()
    c: dict = dict(
      batch_id=job["batch"],
      family_id=family,
      split="Train" if job["batch"] != "DEV" else "Dev",
      id=u,
      seed=job["seed"],
      attempt=trial,
      bank_index=ix0,
      suite=d,
      group=group,
      kind=k,
      pair=pair,
      member=j,
      hand=h,
      reversals=[],
      edge=job["edge"],
      sampling_n=job["n"][trial],
      sampling_p=job["p"][trial],
    )
    if job["batch"] == "V99":
      c["split"] = "Val"
    if d == "D2":
      p, ix, y = joints(g, c, q, rng, i, trial)
    else:
      if d == "D4":
        p, ix, y = stress(g, c, q, rng, i)
      else:
        a2 = (
          a
          if pair
          else gen.params(rng, i + 7 * j if group == "G2" else i, k, pair, trial)
        )
        if k == "sine" and not pair:
          a2["sweep"] = bool(i % 17 in (5, 11, 16))
        p = gen.d3(c, q, a2, pair, j == 1)
        if j and pair == "C1":
          shift = 0.055 * a["second"]
          p[:, :2, :3] += shift
          q = g.solve(q, p[0])
          c["parameters"]["shift_m"] = shift
        if j and pair == "C3":
          q[:2] += np.where(q[:2] < [0, 0.4], [0.065, 0.046], [-0.065, -0.046])
          q = g.solve(q, p[0])
          c["parameters"]["change_rad"] = q[:2] - q0[:2]
          p = seq[0][2].copy()
        if j and pair in ("C1", "C3"):
          proof0 = certify(g, np.arange(3), np.tile(q, (3, 1)))
          if not proof0["continuous_witness"]:
            raise ValueError("paired initial collision")
        if j and pair == "C6":
          p[:529] = seq[0][2][:529]
        ix, y = np.array([0]), q[None]
      try:
        grid_ix, grid_q = grid(
          g,
          q,
          p,
          step=5
          if k in ("sine", "compressed")
          or (k in ("linear", "stop") and c["parameters"]["speed_mm_s"] > 370)
          else 16,
        )
        c["proof"] = certify(g, grid_ix, grid_q)
        ix, y = grid_ix, grid_q
      except ValueError:
        c["proof"] = dict(
          continuous_witness=False,
          timed_witness=False,
          unknown=True,
          initial_witness=True,
        )
    c["difficulty"] = (
      "boundary" if d == "D4" else "timed" if c["proof"]["timed_witness"] else "pending"
    )
    p = gen.signfix(p)
    if j and pair == "C3":
      p = seq[0][2].copy()
    if j and pair == "C6":
      p[:529] = seq[0][2][:529]
    c["initial_mm"], c["initial_deg"] = check_start(g, q, p)
    delta = norm(np.diff(p[:, :2, :3], axis=0)) * 1000
    ang = angle(p[:-1, :2, 3:], p[1:, :2, 3:])
    if not np.isfinite(p).all() or delta.max() > 22.5 or ang.max() > 7.5:
      raise ValueError("adjacent gate")
    c["step_mm"] = delta.max(0)
    c["step_deg"] = ang.max(0)
    c["q0_digest"] = digest(q)
    moved = (delta.max(0) > 1e-6) | (ang.max(0) > 1e-4)
    c["moving"] = np.flatnonzero(moved)
    if d == "D3":
      if (k == "hold") == bool(moved.any()):
        raise ValueError("role")
      if pair != "C4" and k in ("linear", "stop", "turn", "rotate", "pose"):
        if (delta[:, h].max() > 1e-6) != (k != "rotate") or (
          ang[:, h].max() > 1e-4
        ) != (k in ("rotate", "pose")):
          raise ValueError("channel")
    seq.append((c, q, p, ix, y))
  if pair:
    x, y = seq[0][2], seq[1][2]
    if pair == "C3":
      assert np.array_equal(x, y) and norm(seq[0][1] - seq[1][1]) > 0.03
    elif pair == "C4":
      assert np.array_equal(x[:, h], y[:, h])
    elif pair == "C5":
      assert np.array_equal(x[:, :, :3], y[:, :, :3])
    elif pair == "C6":
      assert np.array_equal(x[:529], y[:529]) and np.any(x[529] != y[529])
  return seq


def init():
  gen.geo = Geometry()


def family(job):
  root = stage(job["batch"])
  path = root / "families" / (job["family"] + ".json")
  if path.exists():
    for c in read(path)["cases"]:
      checked(root / c["input"], c["input_sha256"])
      checked(root / c["witness"], c["witness_sha256"])
    return path
  failures = []
  for trial, index in enumerate(job["indices"]):
    try:
      seq = create(job, trial, index)
      break
    except ValueError as e:
      failures.append(dict(index=index, attempt=trial, reason=str(e)[:160]))
  else:
    raise RuntimeError((job["family"], job["spec"], failures[-3:]))
  cases = []
  for c, q, p, ix, y in seq:
    w = root / "witness" / (c["id"] + ".npz")
    c["witness"] = str(w.relative_to(root))
    c["witness_sha256"] = packed(w, tick=ix.astype("i2"), q=y)
    if c["member"] and c["pair"] == "C3":
      c.update(
        {
          k: cases[0][k]
          for k in (
            "input",
            "input_sha256",
            "target_digest",
            "samples",
            "ticks",
            "max_jump_mm",
            "v0",
          )
        }
      )
      c.update(q0=q, initial_override=True)
    else:
      c = gen.write(root, c, q, p)
    cases.append(c)
  save(path, dict(cases=cases, attempts=failures))
  return path


def main(batch, nt):
  configure()
  t = monotonic()
  root = stage(batch)
  jobs = roster(batch)
  paths = []
  with mp.get_context("fork").Pool(nt, initializer=init) as pool:
    for i, path in enumerate(pool.imap_unordered(family, jobs), 1):
      paths.append(path)
      if i % 200 == 0 or batch == "DEV":
        print("FAMILY", i, path.stem, round(monotonic() - t, 2))
  cases = []
  for p in sorted(paths):
    cases.extend(read(p)["cases"])
  banned = read(OUT / "provenance/isolation.json")["excluded"]
  q = {str(x["q"]): "excluded" for x in banned}
  targets = {x["target"]: "excluded" for x in banned}
  prior = {}
  for prev in ["DEV", *BATCHES] if batch != "DEV" else []:
    if prev == batch:
      break
    f = stage(prev) / "manifest.json"
    prior[prev] = sha(checked(f, read(stage(prev) / "freeze.json")["sha256"]))
    for c in read(f)["cases"]:
      q[c["q0_digest"]] = targets[c["target_digest"]] = c["family_id"]
  assert len(set(c["id"] for c in cases)) == len(cases)
  for c in cases:
    fam = c["family_id"]
    assert q.setdefault(c["q0_digest"], fam) == fam
    assert targets.setdefault(c["target_digest"], fam) == fam
    assert c["input_sha256"] not in {x["sha"] for x in banned}
  f = root / "manifest.json"
  data = dict(
    cases=cases,
    prior=prior,
    selection=sha(root / "selection.json"),
    batch=batch,
    plan_hash=digest(plan(batch)),
    collisions=0,
  )
  if f.exists():
    assert digest(read(f)) == digest(data)
  else:
    save(f, data)
    save(
      root / "freeze.json",
      dict(
        sha256=sha(f),
        seconds=monotonic() - t,
        families=len(jobs),
        count=len(cases),
        attempts=sum(c["attempt"] for c in cases if c["member"] == 0),
      ),
    )
  print("LOCK", batch, read(root / "freeze.json"), Counter(c["kind"] for c in cases))


if __name__ == "__main__":
  main(sys.argv[1], int(sys.argv[2]))
