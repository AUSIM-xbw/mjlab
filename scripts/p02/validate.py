"""Causal 514 features and independent checks against the scalar P01-B receipt path."""

import sys
from contextlib import ExitStack

import numpy as np
from benchmark_v1.common import read, save
from benchmark_v1.runtime import command, configure
from p01.base import DEPS
from p01.features import Kinematics, Observer, packets
from p01.plant import apply, assets, executor, validate
from p01b.runtime import Shadow
from pilot06.labels import classify
from pilot06.simulate import buffers

from .base import OUT, N, cases_of, stage, target
from .forks import extract
from .records import branch, history_case, load, pre, wave


def trajectory(w, a=None, sign=None):
  if a is None:
    return w["body_state"].astype("f8"), w["receipt"]
  u = extract(load(branch(a)), sign)
  k = a["k"]
  return np.concatenate([w["body_state"][:k], u["body_state"]]).astype(
    "f8"
  ), np.concatenate([w["receipt"][:k], u["receipt"]])


def features(c, state, receipt, ticks, kin):
  p = packets(target(c))
  obs = Observer(kin)
  nom = pre(dict(receipt=receipt, body_state=state))
  for i in range(min(N, max(ticks) + 1, len(receipt))):
    x, j = obs.step(p[i], state[i], nom[i])
    assert obs.window.reason == "accepted" and (x is not None) == (i >= 5), (
      c["id"],
      i,
      obs.window.reason,
    )
    if i in ticks:
      if x is not None:
        assert (
          x.shape == (514,)
          and j.shape == (2, 6, 9)
          and np.isfinite(x).all()
          and np.isfinite(j).all()
        )
        assert np.array_equal(x[224:272], nom[i].ravel())
        assert np.array_equal(
          x[:162], p[np.maximum(np.arange(i - 8, i + 1), 0)].ravel()
        )
        assert np.array_equal(x[256:272], receipt[i - 1, 3])
      yield i, x, j


def independent(c, a, sign, kin):
  asset = assets()
  k = a["k"]
  base = load(wave(history_case(c, a)), check=True)
  state, receipt = trajectory(base, a, sign)
  w = extract(load(branch(a), check=True), sign)
  n = len(receipt)
  ep = target(c)
  s = buffers(n, dict(teacher_admitted=np.zeros(n, bool)))
  s.update(
    body_state=state, receipt=receipt, pre=pre(dict(receipt=receipt, body_state=state))
  )
  with ExitStack() as stack:
    sh = Shadow(stack, asset[2], ep, n, None)
    ex = stack.enter_context(executor(asset))
    sh.replay_to(k, s)
    s["teacher_admitted"][:k] = base["admitted"][:k]
    for key in ("ik_stamp", "ik_admitted", "ik_result", "ik_q"):
      s[key][:k] = base[key][:k]
    for i in range(k, n):
      tick = sh.ask(i, s)
      assert tick is not None
      np.testing.assert_array_equal(tick.acceleration, w["raw"][i - k])
      req = w["drive"][i - k]
      hold = w["bypass"][i - k]
      rec = apply(ex, req, s["pre"][i], i, hold)
      validate(ex, req, s["pre"][i], i, hold, rec)
      np.testing.assert_array_equal(command(rec), receipt[i])
      np.testing.assert_array_equal(ex.last_constraint_flags, w["flags"][i - k])
      sh.commit(i, rec)
    assert sh.commits == n - k and not sh.errors
    labels = classify(dict(s, bypass=s["native_preview"] == 0))
    for key in ("valid", "reason", "exact"):
      np.testing.assert_array_equal(w[key], labels[key][k:])
  sample = [k - 1, k, k + a["length"], n - 1]
  checked = list(features(c, state, receipt, sample, kin))
  assert len(checked) == 4
  return dict(id=a["id"], sign=sign, commits=n - k, k=k, observation=sample)


def main(key, part):
  configure()
  root = stage(key)
  cases = cases_of(key)
  kin = Kinematics()
  if part == "base":
    checks = []
    if key == "DEV":
      audited = cases
    else:
      from .review import records

      chosen_ids = {c["id"] for c in [*cases[::300], cases[59], cases[60], cases[-1]]}
      for col, columns in [
        ("validity", ("old_ref", "zero_label")),
        ("P0_P1", ("not_received", "state_limit", "ik_failed")),
      ]:
        entries = list(records(root, "native", col))
        if col == "P0_P1":
          chosen_ids.update(r["id"] for r in entries if int(r["missing"]))
        for field in columns:

          def count(r, field=field):
            return int(r[field] == "True") if field == "zero_label" else int(r[field])

          pick = max(entries, key=count)
          if count(pick):
            chosen_ids.add(pick["id"])
      audited = [c for c in cases if c["id"] in chosen_ids]
    for c in audited:
      w = load(wave(c), check=True)
      n = min(N, len(w["axis"]))
      fields = ["reference_count", "reference_stamp_ns", "period_ns"]
      for f in fields:
        w[f] = np.broadcast_to(w[f], (len(w[f]), 16, *w[f].shape[2:]))
      labels = classify(w)
      for f, v in labels.items():
        np.testing.assert_array_equal(w[f], v)
      np.testing.assert_array_equal(w["hand"], w["axis"][:, DEPS].all(-1))
      sample = {
        0,
        4,
        5,
        8,
        40,
        n - 1,
        *np.random.default_rng(c["seed"]).integers(min(5, n - 1), n, size=4),
      }
      sample = {t for t in sample if t < n}
      for mask in (
        ~w["admitted"],
        ~w["ik_admitted"],
        (w["ik_result"] == 3) & w["axis"].any(1),
        w["bypass"],
      ):
        sample.update(np.flatnonzero(mask[:n])[:1])
      reuse = (w["ik_result"][:n] == 3) & w["axis"][:n].any(1)
      if reuse.any():
        i = int(np.flatnonzero(reuse)[0])
        for j in np.flatnonzero(w["axis"][i]):
          knots = (
            w["reference_stamp_ns"][i, j, : w["reference_count"][i, j]] // 5_000_000
          )
          assert (knots < i).all() and w["ik_admitted"][knots].all()
      state, rec = trajectory(w)
      seen = list(features(c, state, rec, sample, kin))
      assert len(seen) == len(sample)
      checks.append(
        dict(
          id=c["id"],
          ticks=n,
          samples=sorted(sample),
          rejected=int((~w["admitted"][:n]).sum()),
          ik_missed=int((~w["ik_admitted"][:n]).sum()),
          old_reference=int(((w["ik_result"] == 3) & w["axis"].any(1)).sum()),
        )
      )
      if len(checks) % 10 == 0:
        print("observations", len(checks))
  else:
    index = {c["id"]: c for c in cases}
    anchors = read(root / "anchors.json")["anchors"]
    selected = anchors[:: max(len(anchors) // 4, 1)]
    if (root / "repeat.json").exists():
      again = set(read(root / "repeat.json")["ids"])
      for k in sorted({a["k"] for a in anchors if a["id"] in again}):
        chosen = next(a for a in anchors if a["k"] == k and a["id"] in again)
        if chosen not in selected:
          selected.append(chosen)
    checks = [
      independent(index[a["parent"]], a, sign, kin)
      for a in selected
      for sign in ["zero", "plus", "minus"]
    ]
  save(
    OUT / f"provenance/audit-{key}-{part}.json",
    dict(pass_count=len(checks), examples=checks),
  )
  print("AUDIT PASS", key, part, len(checks))


if __name__ == "__main__":
  main(*sys.argv[1:])
