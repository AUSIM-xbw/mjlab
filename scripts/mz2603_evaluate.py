"""Evaluate one checkpoint on fixed Trace v2 episodes, independently of training."""

import argparse
import hashlib
import json
from pathlib import Path

from mjlab.tasks.mz2603_distillation.evaluation import evaluate_e1, evaluate_integrated
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.sequence_dataset import load_split
from mjlab.tasks.mz2603_distillation.training import load_policy

REPO = Path(__file__).resolve().parents[1]
CONTROLLER = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
URDF = REPO / (
  "src/mjlab/asset_zoo/robots/mz2603/xmls/"
  "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)
EXECUTOR = (
  REPO / "artifacts/mz2603_distillation/native/libmz2603_acceleration_executor.so"
)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--split", choices=("train", "validation", "test"), default="validation"
  )
  parser.add_argument("--level", choices=("E1", "E2", "E3", "E4"), default="E1")
  parser.add_argument("--max-episodes", type=int)
  parser.add_argument(
    "--recording-ids",
    nargs="+",
    type=int,
    help="Preselected recording IDs in manifest.groups",
  )
  parser.add_argument(
    "--prefix-seconds",
    type=float,
    help="Evaluate from reset through this time (explicitly reported)",
  )
  parser.add_argument(
    "--waveforms", type=Path, help="Private matched E3 command/feedback waveforms"
  )
  parser.add_argument(
    "--shortest-first",
    action="store_true",
    help="Use the shortest complete episodes in the chosen split",
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--batch-size", type=int, default=8)
  parser.add_argument(
    "--policy-device", help="Inference device, independently of physics"
  )
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER)
  parser.add_argument("--urdf", type=Path, default=URDF)
  parser.add_argument("--executor-library", type=Path, default=EXECUTOR)
  args = parser.parse_args()
  if args.max_episodes is not None and args.max_episodes < 1:
    parser.error("--max-episodes must be positive")
  split = "test" if args.level == "E4" else args.split
  policy_device = args.policy_device or args.device
  policy, payload = load_policy(args.checkpoint, policy_device)
  if args.batch_size < 1:
    parser.error("--batch-size must be positive")
  episodes = load_split(args.manifest, split, args.recording_ids)
  if args.prefix_seconds is not None:
    if args.prefix_seconds < 0.005:
      parser.error("--prefix-seconds must cover at least one 5 ms tick")
    for episode in episodes:
      episode.ticks = min(episode.ticks, round(args.prefix_seconds * 200))
  if args.shortest_first:
    episodes.sort(key=lambda episode: (episode.ticks, episode.directory.name))
  episodes = episodes[: args.max_episodes]
  if not episodes:
    parser.error("The requested split contains no selected episodes")
  if args.level == "E1":
    report = evaluate_e1(policy, episodes, policy_device, batch_size=args.batch_size)
  else:
    report = evaluate_integrated(
      policy,
      episodes,
      lambda: NativeAccelerationExecutor(
        args.executor_library, args.controller_config, args.urdf
      ),
      device=args.device,
      physical=args.level in ("E3", "E4"),
      controller_config=args.controller_config,
      waveform_dir=args.waveforms,
      batch_size=args.batch_size,
    )
  report.update(
    level=args.level,
    split=split,
    checkpoint=str(args.checkpoint.resolve()),
    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    updates=payload["updates"],
    recording_ids=args.recording_ids,
    batch_size=args.batch_size,
    physics_device=args.device,
    inference_device=policy_device,
    prefix_seconds=args.prefix_seconds,
    recording_directories=[str(e.directory) for e in episodes],
    requested_control_ticks=[e.ticks for e in episodes],
  )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  if report.get("completion_rate", 1.0) < 1:
    raise SystemExit("At least one rollout failed; see the saved evaluation report")


if __name__ == "__main__":
  main()
