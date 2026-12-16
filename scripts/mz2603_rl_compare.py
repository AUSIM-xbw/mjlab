"""Audit the full H50 paired replay, including per-step and per-record differences."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root


def check_reward(wave, inp):
  """Independent dense scoring on packet source times from the 200 Hz input."""
  t = inp["target_stamp_ns"] - inp["target_available_ns"][0]
  pose = inp["poses"]
  state = wave["body_state"].astype(float)
  steps = wave["body_state_ns"]
  mask = wave["reward_valid"]
  if not np.isfinite(wave["reward"]).all():
    raise ValueError("Invalid reward")
  errors = []
  for h in range(2):
    p = pose[:, h]
    ok = (
      (t > 0)
      & (t <= steps[-1])
      & np.isfinite(p).all(1)
      & (np.linalg.norm(p[:, 3:], axis=1) > 1e-8)
    )
    idx = (t[ok] - 1) // TICK
    np.testing.assert_array_equal(idx, np.flatnonzero(mask[:, h]))
    if not len(idx):
      continue
    fk = state[:, 38 + h * 7 : 45 + h * 7]
    pos = np.stack([np.interp(t[ok], steps, col) for col in fk[:, :3].T], 1)
    rot = Slerp(steps / 1e9, Rotation.from_quat(fk[:, 3:]))(t[ok] / 1e9)
    dp = np.linalg.norm(pos - p[ok, :3], axis=1)
    dr = (rot.inv() * Rotation.from_quat(p[ok, 3:])).magnitude()
    errors.append(
      [
        np.max(abs(dp - wave["reward_position_m"][idx, h])),
        np.max(abs(dr - wave["reward_rotation_rad"][idx, h])),
      ]
    )
  err = np.max(errors, axis=0)
  if err.max() > 1e-6:
    raise ValueError(f"Source-time reward mismatch {err}")
  return dict(samples=int(mask.sum()), max_m=float(err[0]), max_rad=float(err[1]))


def check_wave(row, old, new):
  idx = row["id"]
  paths = []
  for folder, name in ((old, "H50"), (new, "RL_H50")):
    meta = read(folder / name / f"{idx}.json")
    if (
      not meta["complete"]
      or meta["dagger"]
      or meta["input_sha256"] != row["input_sha256"]
    ):
      raise ValueError(f"Incompatible recording {idx}")
    paths.append(checked(folder / name / f"{idx}.npz", meta["sha256"]))
  with np.load(paths[0]) as a, np.load(paths[1]) as b, np.load(row["input"]) as inp:
    detail = {}
    for key in a.files:
      x, y = a[key], b[key]
      if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError(f"{key} representation differs")
      if not np.array_equal(x, y):
        delta = abs(x - y).reshape(len(x), -1).max(1)
        diff = np.flatnonzero(delta)
        detail[key] = dict(
          first_index=int(diff[0]), changed=len(diff), max_abs=float(delta.max())
        )
    fk = []
    for j in (38, 45):
      distance = (
        np.linalg.norm(
          a["body_state"][:, j : j + 3] - b["body_state"][:, j : j + 3], axis=1
        )
        * 1000
      )
      fk.append(
        dict(
          mean_mm=float(np.mean(distance)),
          peak_mm=float(distance.max()),
          peak_tick=int(distance.argmax()),
        )
      )
    result = dict(
      id=idx,
      ticks=row["ticks"],
      equal=not detail,
      changes=detail,
      hand_delta=fk,
      reward_check=check_reward(b, inp),
      sha256=sha(paths[1]),
    )
    if "body_state" in detail:
      i = detail["body_state"]["first_index"]
      result["first_state_difference"] = dict(
        state_tick=i,
        seconds=i * 0.005,
        max_abs=float(abs(a["body_state"][i] - b["body_state"][i]).max()),
        same_prior_cmd=bool(np.array_equal(a["receipt"][:i], b["receipt"][:i])),
        contact_mm=float(b["contact"][i - 1]),
      )
    return result


def compare(dest):
  old = h50_root() / "runs/reduced"
  new = read(dest / "recipe.json")
  prev = read(old / "recipe.json")
  if prev["models"]["H50"]["sha256"] != new["models"]["RL_H50"]["sha256"]:
    raise ValueError("Checkpoint mismatch")
  if new["rows"] != prev["rows"]:
    raise ValueError("Different cohort or recording order")
  proof = read(dest / "frozen.json")
  if proof["before"] != proof["after"] or proof["after"]["updates"]:
    raise RuntimeError("Changed weights")
  output = {}
  for group in ("fixed", "new"):
    a = read(old / "scores" / f"{group}.json")
    b = read(dest / "scores" / f"{group}.json")
    rows = [r for r in new["rows"] if r["cohort"] == group]
    records = []
    for row, left, right in zip(rows, a["records"], b["records"], strict=True):
      assert row["id"] == left["id"] == right["id"]
      trace = check_wave(row, old, dest)
      trace["delta_by_hand"] = {
        h: {
          k: v - left["H50"]["hands"][h][k]
          for k, v in right["RL_H50"]["hands"][h].items()
        }
        for h in ("left", "right")
      }
      records.append(trace)
    orig = a["metrics"]["H50"]
    replay = b["metrics"]["RL_H50"]
    delta = {k: v - orig["both"][k] for k, v in replay["both"].items()}
    output[group] = dict(
      count=len(records),
      equal=sum(r["equal"] for r in records),
      baseline=orig,
      replay=replay,
      delta=delta,
      records=records,
    )
    print(group, output[group]["equal"], "of", len(records), "exact", delta)
    for r in records:
      if not r["equal"]:
        print(
          r["id"],
          r.get("first_state_difference"),
          [h["position_mm"] for h in r["delta_by_hand"].values()],
        )
  dump(dest / "comparison.json", output)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dest", type=Path)
  compare(parser.parse_args().dest)
