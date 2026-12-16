"""Independent paired endpoint scores at original packet timestamps only."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep

MS = 1_000_000
HANDS = ("left", "right")
NAMES = ("position_mm", "angle_deg", "aligned_mm", "aligned_deg")


def measure(t, target, clock, fk):
  use = (
    (t >= 0)
    & (t + 150 * MS <= clock[-1])
    & np.isfinite(target).all(1)
    & (np.linalg.norm(target[:, 3:], axis=1) > 1.0e-8)
  )
  t, target = t[use], target[use]
  if not len(t):
    raise ValueError("No valid target for this hand")

  def delta(lag):
    return (
      np.stack([np.interp(t + lag * MS, clock, a) for a in fk[:, :3].T], 1)
      - target[:, :3]
    )

  lag = int(np.argmin([np.square(delta(i)).sum() for i in range(151)]))
  interp = Slerp(clock / 1e9, Rotation.from_quat(fk[:, 3:]))
  desired = Rotation.from_quat(target[:, 3:]).inv()

  def errors(d):
    angle = (desired * interp((t + d * MS) / 1e9)).magnitude()
    return np.column_stack((np.linalg.norm(delta(d), axis=1) * 1000, np.degrees(angle)))

  result = np.column_stack((errors(0), errors(lag)))
  return lag, t, result


def summarize(a):
  result: dict[str, int | float] = dict(n=len(a))
  for j, name in enumerate(NAMES):
    result[name] = float(a[:, j].mean())
    for p in (95, 99):
      result[f"p{p}_{name}"] = float(np.percentile(a[:, j], p))
  return result


def physical(f, rule, caps):
  legacy = "receipt" not in f
  state = f["body_state"]
  if legacy:
    q, v, _ = f["body_cmd"].transpose(2, 0, 1)
    a = f["applied_acceleration"]
    contact = f["penetration_mm"]
  else:
    c = f["receipt"]
    q, v, a = c[:, 0], c[:, 1], c[:, 3]
    contact = f["contact"]
  k = len(q)
  clock = f["body_state_ns"]
  np.testing.assert_array_equal(clock, np.arange(k + 1) * 5 * MS)
  assert state.shape == (k + 1, 59) and np.isfinite(state).all()
  assert all(np.isfinite(t).all() for t in (q, v, a, contact))
  if not legacy and "teacher" not in f:
    selected = f["selected_acceleration"]
    np.testing.assert_array_equal(
      selected[f["host"][:, 3] == 0], f["raw_acceleration"][f["host"][:, 3] == 0]
    )
    q0 = np.vstack((state[0, AXES], q[:-1]))
    v0 = np.vstack((np.zeros(16), v[:-1]))
    assert (
      np.max(abs(q - q0 - 0.0025 * (v + v0))) < 1.0e-8
      and np.max(abs(v - v0 - 0.005 * a)) < 1.0e-8
    )
  edges = np.diff(np.r_[0, contact > 1.0, 0].astype(int))
  durations = np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)
  detached = rule.sustained(rule.axis_mask(q, v, state[1:, AXES]))
  counts = dict(
    ticks=k,
    contact_gt1=int((contact > 1.0).sum()),
    contact_gt5=int((contact > 5.0).sum()),
    contact_runs_50ms=int((durations >= 10).sum()),
    detach=int(detached.sum()),
    speed_excess=int((np.abs(v) > caps.vmax.numpy() + 1.0e-7).any(1).sum()),
    acceleration_excess=int((np.abs(a) > caps.amax.numpy() + 1.0e-7).any(1).sum()),
    accel_saturation=int((np.abs(a) >= 0.999 * caps.amax.numpy()).any(1).sum()),
    speed_saturation=int((np.abs(v) >= 0.999 * caps.vmax.numpy()).any(1).sum()),
    command_jump_gt_0_1rad=int((np.abs(np.diff(q, axis=0)) > 0.1).any(1).sum()),
    state_jump_gt_0_1rad=int(
      (np.abs(np.diff(state[:, AXES], axis=0)) > 0.1).any(1).sum()
    ),
  )
  if not legacy and "teacher" not in f:
    counts.update(
      corrected=int((f["constraint_flags"] != 0).any(1).sum()),
      guard=int(f["host"][:, 3].sum()),
      resets=int(f["host"][:, 2].sum()),
    )
  return state.astype(np.float64), clock, counts


def reference(root):
  protocol = read(root / "freeze/protocol.json")
  return {e["id"]: e for group in protocol["validation"].values() for e in group}, Path(
    protocol["base"]
  )


def evaluate(root, out, rows, tags, rule, caps, custom=None):
  gold, base = reference(root)
  records: list[dict] = []
  grouped = {key: {h: [] for h in HANDS} for key in tags}
  for row in rows:
    idx = row["id"]
    if idx not in gold or gold[idx]["source_sha256"] != row["source_sha256"]:
      raise RuntimeError("Invalid Validation recording")
    assert sha(row["input"]) == row["input_sha256"]
    with np.load(row["input"]) as inp:
      t = inp["original_target_stamp_ns"] - inp["target_available_ns"][0]
      targets = inp["original_poses"][:, :2]
    record = {"id": idx, "group": row["cohort"]}
    arrays = {}
    for tag in tags:
      if tag == "Teacher" and custom is None:
        meta = gold[idx]["A0"]
        path = meta["path"]
      else:
        folder = custom if tag == "Teacher" else out
        assert folder is not None
        meta = read(folder / tag / f"{idx}.json")
        if not meta["complete"] or meta["failure"] or meta["dagger"]:
          raise RuntimeError(
            f"Incomplete independent rollout {tag}/{idx}: {meta['failure']}"
          )
        if meta["input_sha256"] != row["input_sha256"]:
          raise ValueError("Mismatched target")
        path = meta["pack"]
        if (
          tag != "Teacher"
          and meta["model_sha256"] != read(out / "recipe.json")["models"][tag]["sha256"]
        ):
          raise ValueError("Changed model identity")
      assert sha(path) == meta["sha256"]
      with np.load(path) as f:
        if tag != "Teacher" and "teacher" in f:
          raise ValueError("Teacher in Student wave")
        state, clock, counts = physical(f, rule, caps)
      if tag == "Teacher":
        initial = state[0]
      else:
        np.testing.assert_allclose(initial, state[0], atol=1e-5, rtol=0)
      hands = {}
      for j, h in enumerate(HANDS):
        lag, time, errors = measure(
          t, targets[:, j], clock, state[:, 38 + 7 * j : 45 + 7 * j]
        )
        hands[h] = dict(delay_ms=lag, **summarize(errors))
        if tag == "Teacher" and custom is None:
          check = read(base / "reference" / row["cohort"] / "A0" / f"{idx}.json")[
            "hands"
          ][h]
          assert lag == check["fitted"]["delay_ms"]
          np.testing.assert_allclose(
            errors.mean(0),
            [
              check[mode][key]["mean"]
              for mode in ("source_clock", "fitted")
              for key in ("position_mm", "orientation_deg")
            ],
            atol=1.0e-7,
            rtol=0,
          )
        grouped[tag][h].append(errors)
        arrays[tag + "_" + h] = errors
        arrays[h + "_ns"] = time
      record[tag] = dict(hands=hands, health=counts, sha256=meta["sha256"])
    np.savez(out / "scores" / f"{idx}.npz", **arrays)
    records.append(record)
    print(
      idx,
      "source mm",
      {
        k: round(sum(record[k]["hands"][h]["position_mm"] for h in HANDS) / 2, 2)
        for k in tags
      },
    )
  report = {}
  for tag in tags:
    hands = {}
    for h in HANDS:
      values = np.concatenate(grouped[tag][h])
      hands[h] = dict(
        delay_ms=float(np.mean([r[tag]["hands"][h]["delay_ms"] for r in records])),
        **summarize(values),
      )
    merged = summarize(np.concatenate(grouped[tag]["left"] + grouped[tag]["right"]))
    for key in ("delay_ms", *NAMES):
      merged[key] = float(np.mean([hands[h][key] for h in HANDS]))
    contacts = {
      k: sum(r[tag]["health"][k] for r in records) for k in records[0][tag]["health"]
    }
    report[tag] = dict(hands=hands, both=merged, health=contacts)
    print(
      rows[0]["cohort"],
      tag,
      *(round(merged[k], 3) for k in ("delay_ms", *NAMES)),
      contacts["contact_gt1"],
    )
  return report, records, grouped


def compare(report, records, grouped, plan):
  cfg = plan["validation"]
  gates = cfg["maximum_excess"]
  indices = np.random.default_rng(plan["seed"]).integers(
    0, len(records), (cfg["bootstrap"], len(records))
  )
  comparison = {}

  def boot(tag, h):
    samples = grouped[tag][h]
    sizes = np.array([len(x) for x in samples])
    sums = np.array([x.sum(0) for x in samples])
    means = sums[indices].sum(1) / sizes[indices].sum(1)[:, None]
    lag = np.array([r[tag]["hands"][h]["delay_ms"] for r in records])
    return np.column_stack((lag[indices].mean(1), means))

  baseline = report["Teacher"]
  ref = np.mean([boot("Teacher", h) for h in HANDS], 0)
  for tag, item in report.items():
    if tag == "Teacher":
      continue
    stat = np.mean([boot(tag, h) for h in HANDS], 0) - ref
    delta = {
      key: item["both"][key] - baseline["both"][key]
      for key in item["both"]
      if key != "n"
    }
    ci = {
      key: np.percentile(stat[:, j], [2.5, 97.5]).tolist()
      for j, key in enumerate(("delay_ms", *NAMES))
    }
    fail = []
    for key, v in delta.items():
      if key.startswith("p9"):
        th = (gates["tail_ratio_p95_p99"] - 1) * baseline["both"][key]
      elif key == "delay_ms":
        th = gates["mean_delay_ms"]
      else:
        th = gates["mean_position_mm" if key.endswith("_mm") else "mean_angle_deg"]
      if v > th:
        fail.append(key)
    for k in (
      "contact_gt1",
      "contact_gt5",
      "contact_runs_50ms",
      "detach",
      "speed_excess",
      "acceleration_excess",
      "command_jump_gt_0_1rad",
      "state_jump_gt_0_1rad",
    ):
      if item["health"][k] > baseline["health"][k]:
        fail.append(k)
    if any(r[tag]["hands"][h]["delay_ms"] in (0, 150) for r in records for h in HANDS):
      fail.append("delay_boundary")
    comparison[tag] = dict(
      delta=delta, paired_bootstrap_95=ci, failed=fail, passed=not fail
    )
  return comparison


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("name")
  parser.add_argument("--ref")
  args = parser.parse_args()
  root = args.root
  out = root / "runs" / args.name
  plan = yaml.safe_load((root / "freeze/plan.yaml").read_text())
  recipe = read(out / "recipe.json")
  if recipe["limit"] or recipe["dagger"] or recipe["teacher_only"]:
    raise ValueError("Not an independent E3 run")
  rule = DetachmentRule.from_config()
  caps = ConstrainedStep()
  (out / "scores").mkdir(exist_ok=True)
  for g in ("fixed", "new"):
    rows = [r for r in recipe["rows"] if r["cohort"] == g]
    if not rows:
      continue
    report, records, grouped = evaluate(
      root,
      out,
      rows,
      ["Teacher", *recipe["models"]],
      rule,
      caps,
      root / "runs" / args.ref if args.ref else None,
    )
    result = dict(
      cohort=g,
      n=len(rows),
      full_cohort=len(rows) == plan["validation"]["cohorts"][g],
      metrics=report,
      paired=compare(report, records, grouped, plan),
      records=records,
    )
    dump(out / "scores" / (g + ".json"), result)


if __name__ == "__main__":
  main()
