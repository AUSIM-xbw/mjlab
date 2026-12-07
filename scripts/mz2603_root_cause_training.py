"""Run a paired R8 loss/window-sampling continuation without changing the controller."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from mjlab.tasks.mz2603_distillation.dagger import mixed_batches, training_episodes
from mjlab.tasks.mz2603_distillation.training import fit

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "artifacts/mz2603_distillation/stage2"
STUDY = STAGE / "root_cause/training"
R8_SHA256 = "dba86ec25f61ee73c80387383088a549062731f7b69eb1da411f4a9f2a3f3f95"
CONTROLLER = ROOT / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"


def read(path):
  return json.loads(path.read_text())


def digest(path):
  with path.open("rb") as file:
    return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
  tmp.replace(path)


def sample_correction_windows(windows, rng, *, index):
  # Draw a whole recurrent trajectory, including the complete Teacher warmup.
  # Each collection round keeps precisely the same number of candidate lanes.
  # Drawing from a separate RNG preserves the baseline stream scheduler RNG.
  cloned = copy.deepcopy(rng)
  sampler = np.random.default_rng(int(cloned.bit_generator.random_raw()) ^ 0x42D7)
  by_source_length = defaultdict(list)
  for i, trace in enumerate(windows):
    duration = trace.ticks - trace.meta["student_start_tick"]
    key = (index[str(trace.directory)]["round"], int(duration).bit_length())
    by_source_length[key].append(i)
  sampled = windows.copy()
  for positions in by_source_length.values():
    weights = np.array(
      [index[str(windows[i].directory)]["weight"] for i in positions], dtype=float
    )
    chosen = sampler.choice(
      positions, size=len(positions), replace=True, p=weights / weights.sum()
    )
    for original, substitute in zip(positions, chosen, strict=True):
      sampled[original] = windows[substitute]
  return sampled


def run(group, seed, updates, study, device):
  baseline = STAGE / "training/round8"
  start = baseline / "latest.pt"
  assert digest(start) == R8_SHA256
  out = study / f"seed_{seed}" / group
  out.mkdir(parents=True, exist_ok=False)
  mixture = read(baseline / "mixture.json")
  cfg = yaml.safe_load((baseline / "config.yaml").read_text())
  cfg["training"].update(
    seed=seed,
    learning_rate=2e-5,
    warmup_updates=12,
    schedule_updates=updates,
    save_every_updates=0,
    restart_schedule=True,
    restart_optimizer=False,
    quadratic_action=group in ("E1", "E3"),
    measure_parameter_step=True,
  )
  (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
  inputs = [Path(p) for p in mixture["quality_manifests"]]
  latest = [Path(p) for p in mixture["latest_quality_manifests"]]
  for p in [*inputs, *latest]:
    assert (
      digest(p)
      == (mixture["quality_manifests"] | mixture["latest_quality_manifests"])[str(p)]
    )
  resample = None
  if group in ("E2", "E3"):
    index_path = study / "window_weights.json"
    weights = read(index_path)
    resample = partial(sample_correction_windows, index=weights["windows"])
    mixture["window_weight_sha256"] = digest(index_path)
    mixture["window_sampling"] = weights["rule"]
  manifest = Path(mixture["train_manifest"])
  assert digest(manifest) == mixture["train_manifest_sha256"]
  write(out / "mixture.json", mixture)
  episodes = training_episodes(manifest, inputs, latest)
  original = torch.load(start, map_location="cpu", weights_only=True)
  steps0 = original["updates"]
  write(
    out / "recipe.json",
    {
      "group": group,
      "seed": seed,
      "optimizer_updates": updates,
      "initial_checkpoint_sha256": R8_SHA256,
      "initial_optimizer_step": steps0,
      "configuration_sha256": digest(out / "config.yaml"),
      "data_index_sha256": digest(out / "mixture.json"),
    },
  )
  fit(
    cfg,
    episodes,
    out / "mixture.json",
    out,
    device,
    CONTROLLER,
    resume=start,
    stage="integration",
    max_updates=steps0 + updates,
    start_new_epoch=True,
    batches_fn=partial(
      mixed_batches,
      dagger_fraction=mixture["dagger_update_fraction"],
      latest_fraction=mixture["latest_dagger_update_fraction"],
      dagger_batch_size=mixture["dagger_batch_size"],
      resample_windows=resample,
    ),
  )
  child = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
  assert child["updates"] == steps0 + updates and digest(start) == R8_SHA256
  normalizer = [k for k in original["model"] if k.startswith("normalizer.")]
  assert len(normalizer) == 6 and all(
    torch.equal(original["model"][k], child["model"][k]) for k in normalizer
  )
  rows = [
    json.loads(line)
    for line in (out / "training_metrics.jsonl").read_text().splitlines()
  ]
  assert len(rows) == updates
  actual = hashlib.sha256()
  streams = {}
  for row in rows:
    batch = [
      row[k]
      for k in (
        "source",
        "group_sha256",
        "tick_offset",
        "batch_ticks",
        "valid_action_axis_labels",
      )
    ]
    actual.update((json.dumps(batch) + "\n").encode())
  for name in {r["source"] for r in rows}:
    part = [r for r in rows if r["source"] == name]
    streams[name] = {
      "updates": len(part),
      "supervised_ticks": sum(r["batch_ticks"] for r in part),
      "valid_axis_labels": sum(r["valid_action_axis_labels"] for r in part),
      "gradient_norm_mean": float(np.mean([r["grad_norm"] for r in part])),
      "gradient_norm_p95": float(np.quantile([r["grad_norm"] for r in part], 0.95)),
      "clip_rate": float(
        np.mean([r["grad_norm"] > cfg["training"]["gradient_clip"] for r in part])
      ),
      "adam_step_norm_mean": float(np.mean([r["parameter_step_l2"] for r in part])),
      "adam_step_norm_sum": sum(r["parameter_step_l2"] for r in part),
    }
  by_block = defaultdict(float)
  for name, param in original["model"].items():
    if not name.startswith("normalizer.") and param.is_floating_point():
      by_block[name.split(".")[0]] += float(
        (child["model"][name].double() - param).square().sum()
      )
  write(
    out / "result.json",
    read(out / "recipe.json")
    | {
      "checkpoint_sha256": digest(out / "latest.pt"),
      "model_update": child["updates"],
      "normalizer_tensors_equal": normalizer,
      "actual_sample_order_sha256": actual.hexdigest(),
      "lr_first_peak_last": [
        rows[0]["lr_used"],
        max(r["lr_used"] for r in rows),
        rows[-1]["lr_used"],
      ],
      "exposure": read(out / "training_exposure.json"),
      "streams": streams,
      "net_parameter_delta_l2_by_block": {k: v**0.5 for k, v in by_block.items()},
      "net_parameter_delta_l2": sum(by_block.values()) ** 0.5,
    },
  )
  if group in ("E1", "E3"):
    other = out.parent / ("E0" if group == "E1" else "E2") / "result.json"
    if other.exists():
      assert actual.hexdigest() == read(other)["actual_sample_order_sha256"]


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("group", choices=("E0", "E1", "E2", "E3"))
  ap.add_argument("--seed", type=int, default=26040801)
  ap.add_argument("--updates", type=int, default=400)
  ap.add_argument("--study", type=Path, default=STUDY)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  run(args.group, args.seed, args.updates, args.study, args.device)
