"""Apply the frozen gates to complete, matched physical rollouts. No Test input."""

import argparse
import csv
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

CONTACT_GATES = ("contact_gt1", "contact_gt5", "contact_runs_50ms")


def rank_metrics(metrics, report_contacts):
  if not report_contacts:
    return metrics
  # Keep both verdicts. Do not write to the original scores or change physics.
  failed = [k for k in metrics["failed"] if k not in CONTACT_GATES]
  return dict(
    metrics,
    failed=failed,
    passed=not failed,
    original_failed=metrics["failed"],
    original_passed=metrics["passed"],
  )


def select(root, runs, output, *, report_contacts=False):
  groups = ("fixed", "new")
  ranked: dict[str, dict] = {}
  teacher = {}
  measures = []
  expected = read(root / "freeze/protocol.json")["validation"]
  for run in runs:
    path = root / "runs" / run
    recipe = read(path / "recipe.json")
    if recipe["dagger"] or recipe["teacher_only"] or recipe["limit"]:
      raise ValueError("Require an independent, complete Validation run")
    canonical = [row for g in groups for row in expected[g]]
    for row, ref in zip(recipe["rows"], canonical, strict=True):
      if any(row[k] != ref[k] for k in ("id", "source_sha256", "cohort", "ticks")) or (
        row["split"] != "validation" or row["input_sha256"] != ref["sha256"]
      ):
        raise ValueError("Only the frozen 200 Hz Validation inputs can enter selection")
    scores = {g: read(path / "scores" / (g + ".json")) for g in groups}
    for g, r in scores.items():
      assert r["full_cohort"]
      assert [e["id"] for e in r["records"]] == [e["id"] for e in expected[g]]
      if g not in teacher:
        teacher[g] = r["metrics"]["Teacher"]
      assert teacher[g] == r["metrics"]["Teacher"]
    for tag, details in recipe["models"].items():
      assert tag not in ranked and sha(details["path"]) == details["sha256"]
      for row in recipe["rows"]:
        meta = read(path / tag / f"{row['id']}.json")
        assert meta["complete"] and not meta["dagger"] and not meta["failure"]
        assert (
          meta["ticks"] == row["ticks"] and meta["input_sha256"] == row["input_sha256"]
        )
        assert meta["model_sha256"] == details["sha256"]
        assert meta["integration"]["dq"] < 1e-8 and meta["integration"]["dv"] < 1e-8
      pairs = {
        g: rank_metrics(scores[g]["paired"][tag], report_contacts) for g in groups
      }
      failures = {g: x["failed"] for g, x in pairs.items()}
      passed = all(x["passed"] for x in pairs.values())
      stats = {g: scores[g]["metrics"][tag] for g in groups}
      health = (
        "speed_excess",
        "acceleration_excess",
        "detach",
        "command_jump_gt_0_1rad",
        "state_jump_gt_0_1rad",
      )
      physics = all(
        stats[g]["health"][k] <= teacher[g]["health"][k] for g in groups for k in health
      )
      # Timestamp-matched position is the primary development metric.
      order = [int(not passed), int(not physics)]
      for key in ("position_mm", "angle_deg", "aligned_mm", "aligned_deg"):
        order.append(sum(x["delta"][key] for x in pairs.values()) / len(groups))
      ranked[tag] = dict(
        run=run,
        model=details,
        pass_all=passed,
        no_excess_failures=physics,
        failed=failures,
        order=order,
        metrics=stats,
        paired=pairs,
      )
    for g, r in scores.items():
      for e in r["records"]:
        for tag in ["Teacher", *recipe["models"]]:
          for side, values in e[tag]["hands"].items():
            measures.append(
              dict(
                run=run,
                cohort=g,
                id=e["id"],
                method=tag,
                side=side,
                **values,
                **e[tag]["health"],
              )
            )
  rank = sorted(ranked, key=lambda t: ranked[t]["order"])
  chosen = rank[0]
  report: dict = dict(
    plan=sha(root / "freeze/plan.yaml"),
    runs=runs,
    rule=(
      "All gates, physical failures, equal-cohort same-time position, "
      "same-time rotation, aligned position, aligned rotation"
    ),
    validation_only=True,
    test_opened=0,
    teacher=teacher,
    candidates=ranked,
    rank=rank,
    chosen=chosen,
    passed=ranked[chosen]["pass_all"],
  )
  if report_contacts:
    report["rule"] = report["rule"].replace("All gates", "Control gates")
    report.update(
      interpretation="User requested contacts as diagnostics only during development",
      report_only=list(CONTACT_GATES),
      original_passed=all(
        x["original_passed"] for x in ranked[chosen]["paired"].values()
      ),
    )
  out = root / "reports"
  path = out / (output + ".json")
  if path.exists() and read(path) != report:
    raise ValueError("Selection already frozen")
  dump(path, report)
  with (out / (output + ".csv")).open("w") as f:
    cols = list(dict.fromkeys(k for e in measures for k in e))
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    writer.writerows(measures)
  print(chosen, ranked[chosen]["run"], report["passed"], ranked[chosen]["failed"])
  return report


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("output")
  p.add_argument("runs", nargs="+")
  p.add_argument("--report-contacts", action="store_true")
  args = p.parse_args()
  select(args.root, args.runs, args.output, report_contacts=args.report_contacts)
