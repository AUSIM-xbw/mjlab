"""Use V1.0.2 time fits and the same hand / tick masks for every pair."""

import sys
from functools import partial
from multiprocessing import get_context

from benchmark_v1.common import save, table
from p01.base import benchmark
from p01b import contrast, score

from .core import BC, ENDS, ORDER, OUT, STEPS, TT, endpoints, full, name


def prepare():
  score.PB = contrast.PB = TT
  score.BASE = TT / "scores"
  score.REPORT = OUT
  # Both implementations use the same in-place reference roster.
  score.REFERENCES[:] = ["A2", "H50"]


def plans():
  out = []

  def add(kind, tags, coeff=(1, -1)):
    is_full = all(
      t in score.REFERENCES or t.endswith(("262144", "278528")) for t in tags
    )
    for scope in ["quick", "full"] if is_full else ["quick"]:
      out.append(
        dict(
          key=kind + "__" + "__".join(tags),
          kind=kind,
          scope=scope,
          tags=tags,
          coeff=coeff,
        )
      )

  for g, a, t in endpoints():
    tag = name(g, a, t)
    for ref in score.REFERENCES:
      add("student_minus_" + ref, [tag, ref])
    if g == "A":
      for b, c in ("BA", "CB", "DC"):
        add(b + "_minus_" + c, [name(b, a, t), name(c, a, t)])
      if a != "BC":
        add(
          "CB_change_" + a,
          [name("C", a, t), name("B", a, t), name("C", "BC", BC), name("B", "BC", BC)],
          (1, -1, -1, 1),
        )
  for g in ORDER:
    parent = name(g, "BC", BC)
    add("late_BC", [name(g, "BC", step) for step in STEPS[-3:]], ())
    add(
      "five_endpoints",
      [parent] + [name(g, a, n) for a in ("DA", "BCplus") for n in ENDS],
      (),
    )
    for lo, hi in zip(STEPS, STEPS[1:], strict=False):
      add("learning", [name(g, "BC", hi), name(g, "BC", lo)])
    for a in ("DA", "BCplus"):
      for n in ENDS:
        add(a + "_minus_BC", [name(g, a, n), parent])
      add(a + "_R2_minus_R1", [name(g, a, ENDS[1]), name(g, a, ENDS[0])])
    for n in ENDS:
      add("DA_minus_BCplus", [name(g, "DA", n), name(g, "BCplus", n)])
    add(
      "R2_difference_in_differences",
      [name(g, a, t) for a in ("DA", "BCplus") for t in reversed(ENDS)],
      (1, -1, -1, 1),
    )
    add(
      "joint_finals", [parent, name(g, "DA", ENDS[-1]), name(g, "BCplus", ENDS[-1])], ()
    )
  add("similar_pass_count", [name("A", "BC", 65536), name("B", "BC", BC)])
  add("all_finals", [name(*x) for x in endpoints() if full(*x[1:])], ())
  return out


def pairs(pool):
  jobs = plans()
  assert len(set((p["key"], p["scope"]) for p in jobs)) == len(jobs)
  dest = OUT / "contrasts"
  table(dest / "designs.csv", jobs)
  cases = [c for c in benchmark()["cases"] if c["suite"] != "Calibration8"]
  vals = []
  deltas = []
  for i, (v, d) in enumerate(pool.imap(partial(contrast.one, plans=jobs), cases)):
    vals.extend(v)
    deltas.extend(d)
    if i % 10 == 0:
      print("PAIRS", i + 1, len(vals), len(deltas))
  for label, data in [("measures", vals), ("changes", deltas)]:
    table(dest / (label + ".csv.gz"), data)
    table(
      dest / (label + "_summary.csv.gz"),
      contrast.rollup(data, ["model"] if label == "measures" else []),
    )
  assert len(deltas) == sum(
    344 if p["scope"] == "full" else 36 for p in jobs if p["coeff"]
  )
  assert len(vals) == sum(
    (344 if p["scope"] == "full" else 36) * len(p["tags"]) for p in jobs
  )
  save(
    dest / "counts.json",
    dict(comparisons=len(jobs), measures=len(vals), changes=len(deltas)),
  )


if __name__ == "__main__":
  prepare()
  with get_context("fork").Pool(5) as pool:
    for tag in sys.argv[1:]:
      if tag == "pairs":
        pairs(pool)
      else:
        score.score(tag, pool)
