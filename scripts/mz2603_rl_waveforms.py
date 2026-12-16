"""Independently audit clocks, dense rewards, control signals and integration."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from mz2603_rl_compare import check_reward

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read
from mjlab.tasks.mz2603_teleop.commands import checked


def audit(folder):
  replay = folder / "runs/e3"
  plan = read(replay / "recipe.json")
  assert read(replay / "frozen.json")["before"] == read(replay / "frozen.json")["after"]
  evidence: list[dict[str, Any]] = []
  for row in plan["rows"]:
    k = row["ticks"]
    with np.load(checked(row["input"], row["input_sha256"])) as inp:
      for name, weights in plan["models"].items():
        meta = read(replay / name / f"{row['id']}.json")
        assert meta["complete"] and not meta["failure"] and not meta["dagger"]
        assert meta["input_sha256"] == row["input_sha256"]
        assert meta["model_sha256"] == weights["sha256"]
        assert meta["model"] == name and meta["ticks"] == k
        with np.load(checked(meta["pack"], meta["sha256"])) as wave:
          assert "teacher" not in wave.files
          np.testing.assert_array_equal(wave["decision_ns"], np.arange(k) * TICK)
          np.testing.assert_array_equal(wave["body_state_ns"], np.arange(k + 1) * TICK)
          for field in (
            "receipt",
            "raw_acceleration",
            "selected_acceleration",
            "reward",
          ):
            assert np.isfinite(wave[field]).all()
          cmd = wave["receipt"]
          assert cmd.shape == (k, 4, 16)
          a = cmd[:, 3]
          raw = wave["raw_acceleration"]
          guard = wave["host"][:, 3].astype(bool)
          previous_v = np.vstack((np.zeros((1, 16)), cmd[:-1, 1]))
          expected = np.where(guard[:, None], -previous_v / 0.005, raw)
          np.testing.assert_array_equal(expected, wave["selected_acceleration"])
          da = np.diff(a, axis=0)
          evidence.append(
            dict(
              tag=name,
              group=row["cohort"],
              id=row["id"],
              ticks=k,
              integration=meta["integration"],
              check=check_reward(wave, inp),
              reward=float(wave["reward"].mean()),
              guards=int(guard.sum()),
              a_ss=float(np.sum(a * a)),
              da_ss=float(np.sum(da * da)),
              peak_abs=float(np.max(abs(a))),
              max_contact_mm=float(wave["contact"].max()),
            )
          )
    if len(evidence) % 100 == 0:
      print("Verified", len(evidence), "recordings")
  result = {}
  for g in ("fixed", "new"):
    result[g] = {}
    for tag in plan["models"]:
      rows = [x for x in evidence if x["group"] == g and x["tag"] == tag]
      ticks = sum(x["ticks"] for x in rows)
      result[g][tag] = dict(
        a_rms=float(np.sqrt(sum(x["a_ss"] for x in rows) / (16 * ticks))),
        da_rms=float(
          np.sqrt(sum(x["da_ss"] for x in rows) / (16 * (ticks - len(rows))))
        ),
        a_max=max(x["peak_abs"] for x in rows),
        contact_max_mm=max(x["max_contact_mm"] for x in rows),
        reward_mean=sum(x["reward"] * x["ticks"] for x in rows) / ticks,
        ticks=ticks,
        guards=sum(x["guards"] for x in rows),
      )
  report = dict(
    files=len(evidence),
    ticks=sum(x["ticks"] for x in evidence),
    reward_valid=sum(x["check"]["samples"] for x in evidence),
    integration_max={
      k: max(x["integration"][k] for x in evidence) for k in ["dq", "dv", "roll_rad"]
    },
    reward_max={k: max(x["check"][k] for x in evidence) for k in ["max_m", "max_rad"]},
  )
  print(report)
  dump(
    folder / "wave_audit.json", dict(summary=report, details=result, records=evidence)
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  audit(p.parse_args().root.resolve())
