"""Apply the frozen E3 gates, then report trajectory-paired uncertainty."""

import argparse
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

GROUPS = ("fixed", "new")
HEALTH = (
  "detach",
  "speed_excess",
  "acceleration_excess",
  "command_jump_gt_0_1rad",
  "state_jump_gt_0_1rad",
)
SCORES = ("position_mm", "angle_deg", "delay_ms", "aligned_mm", "aligned_deg")


def gate(obs, baseline, limit):
  x, b = obs["both"], baseline["both"]
  fail = [k for k in HEALTH if obs["health"][k]]
  if x["position_mm"] >= b["position_mm"]:
    fail.append("position_mm")
  for k in ["angle_deg", "delay_ms", "p95_position_mm", "p99_position_mm"]:
    if x[k] > b[k]:
      fail.append(k)
  if x["aligned_mm"] > limit:
    fail.append("aligned_mm")
  return fail


def comparison(records, tag, reference):
  """Resample whole recordings, keeping hand pairing and sample weights."""
  indices = np.random.default_rng(9982).integers(
    len(records), size=(10000, len(records))
  )

  def sample(model, key):
    point = []
    boot = []
    each = []
    for hand in ("left", "right"):
      h = [r[model]["hands"][hand] for r in records]
      n = np.array([1 if key == "delay_ms" else obs["n"] for obs in h])
      v = np.array([obs[key] for obs in h])
      point.append(np.average(v, weights=n))
      boot.append((v * n)[indices].sum(1) / n[indices].sum(1))
      each.append(v)
    return np.mean(point), np.mean(boot, 0), np.mean(each, 0)

  result = {}
  for key in SCORES:
    x, s, each = sample(tag, key)
    y, t, base = sample(reference, key)
    diff = each - base
    result[key] = dict(
      delta=float(x - y),
      percent=float((x / y - 1) * 100),
      paired_ci95=np.percentile(s - t, [2.5, 97.5]).tolist(),
      wins=int((diff < 0).sum()),
      total=len(diff),
      most_regressed_id=records[int(diff.argmax())]["id"],
      maximum_delta=float(diff.max()),
    )
  return result


def select(root):
  plan = read(root / "plan.json")
  frozen = read(root / "finalists/freeze.json")
  dest = root / "runs/e3"
  recipe = read(dest / "recipe.json")
  if (
    recipe["models"] != frozen["models"]
    or sha(root / "plan.json") != frozen["plan_sha256"]
    or recipe["test_opened"]
    or recipe["teacher_calls"]
    or recipe["dagger"]
  ):
    raise ValueError("Frozen model list or evaluation protocol changed")
  scores = {g: read(dest / "scores" / f"{g}.json") for g in GROUPS}
  for g, n in zip(GROUPS, (31, 29), strict=True):
    rows = {r["id"]: r["ticks"] for r in recipe["rows"] if r["cohort"] == g}
    if len(rows) != n or set(rows) != {r["id"] for r in scores[g]["records"]}:
      raise ValueError(f"Incomplete {g} cohort")
    if any(
      m["health"]["ticks"] != sum(rows.values()) for m in scores[g]["metrics"].values()
    ):
      raise ValueError("Truncated rollout")
  limit = plan["conservative_guards"]["aligned_position_mm_max"]
  goals = plan["stretch_targets"]
  report = {}
  for tag in recipe["models"]:
    errors = []
    missed = []
    pos = []
    for g in GROUPS:
      table = scores[g]["metrics"]
      b = table[tag]["both"]
      errors += [f"{g}/{k}" for k in gate(table[tag], table["H50"], limit)]
      for k, target in (
        ("position_mm", g + "_mm"),
        ("delay_ms", "lag_ms"),
        ("aligned_mm", "aligned_position_mm"),
      ):
        if b[k] > goals[target]:
          missed.append(f"{g}/{k}")
      pos.append(b["position_mm"])
    report[tag] = dict(
      mean_mm=float(np.mean(pos)), failed=errors, missed_targets=missed
    )
  ranking = sorted(
    [k for k in report if not report[k]["failed"]], key=lambda k: report[k]["mean_mm"]
  )
  winner = ranking[0] if ranking else "H50"
  comparisons = {}
  for g in GROUPS:
    records = scores[g]["records"]
    comparisons[g] = {}
    for a, b in [
      (tag, ref) for tag in recipe["models"] for ref in ("H50", "Teacher")
    ] + [(k, "noPPO_" + k) for k in frozen["finalists"]]:
      comparisons[g][f"{a} minus {b}"] = comparison(records, a, b)
  result = dict(
    selected=winner,
    promoted=bool(ranking),
    ranking=ranking,
    gates=report,
    plan_sha256=sha(root / "plan.json"),
    recipe_sha256=sha(dest / "recipe.json"),
    scores={g: sha(dest / "scores" / f"{g}.json") for g in GROUPS},
    comparisons=comparisons,
  )
  dump(root / "selection.json", result)
  print(winner, report)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  select(parser.parse_args().root.resolve())
