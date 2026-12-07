"""Replay R8 and diagnostic oracles on recorded, authoritative 5 ms histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.oracle import MODES, OracleValues
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode, group_chunks
from mjlab.tasks.mz2603_distillation.training import load_policy


@torch.inference_mode()
def replay(episodes, model, mode, out, ids, device="cpu"):
  states = None
  arrays = []
  event_cursor = np.zeros(len(episodes), dtype=int)
  for episode in episodes:
    fields = {"policy_a": np.empty((episode.ticks, 16), np.float32)}
    if mode == "B0":
      fields.update(
        ik=np.empty((len(episode.stamps), 16), np.float32),
        elbow=np.empty((len(episode.stamps), 4), np.float32),
        q_ref=np.empty((episode.ticks, 13, 16), np.float32),
        v_ref=np.empty((episode.ticks, 13, 16), np.float32),
        validity_logits=np.empty((episode.ticks, 13, 16), np.float32),
      )
    arrays.append(fields)
  for batch in group_chunks(episodes, 128, device):
    start = batch["tick_offset"]
    if states is None:
      states = model.initial_state(batch["control"][:, 0, 48:64])
    for t in range(batch["control"].shape[1]):
      labels = OracleValues.from_batch(mode, batch, t)
      args = (
        batch["control"][:, t],
        batch["events"][:, t],
        batch["stamps"][:, t],
        batch["arrivals"][:, t],
        batch["event_mask"][:, t],
        batch["decision"][:, t],
        states,
        batch["active"][:, t],
      )
      pred, states = labels.forward(model, *args)
      action = pred.acceleration.cpu().numpy()
      if mode == "B0":
        ref_q, ref_v, valid, ik, elbow = (
          v.cpu().numpy()
          for v in (
            pred.reference_position,
            pred.reference_velocity,
            pred.reference_validity,
            pred.ik_position,
            pred.elbow,
          )
        )
      for lane in np.flatnonzero(batch["active"][:, t]):
        fields = arrays[lane]
        fields["policy_a"][start + t] = action[lane]
        if mode == "B0":
          (
            fields["q_ref"][start + t],
            fields["v_ref"][start + t],
            fields["validity_logits"][start + t],
          ) = (ref_q[lane], ref_v[lane], valid[lane])
          keep = batch["event_mask"][lane, t]
          n = int(keep.sum())
          sl = slice(event_cursor[lane], event_cursor[lane] + n)
          if not np.array_equal(
            episodes[lane].stamps[sl], batch["stamps"][lane, t, keep]
          ):
            raise ValueError(
              "Predicted IK row does not match the original source clock"
            )
          fields["ik"][sl], fields["elbow"][sl] = ik[lane, keep], elbow[lane, keep]
          event_cursor[lane] += n
  out.mkdir(parents=True, exist_ok=True)
  for lane, (recording, fields) in enumerate(zip(ids, arrays, strict=True)):
    if mode == "B0":
      if event_cursor[lane] != len(episodes[lane].stamps):
        raise ValueError("Target history has an unaccounted event")
      fields["target_stamp_ns"] = episodes[lane].stamps
    np.savez(out / f"{recording}.npz", allow_pickle=False, **fields)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=MODES, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument(
    "--recorded-root",
    type=Path,
    help="Alternative same-state traces named by validation recording ID",
  )
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--ids", nargs="+", type=int, required=True)
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()
  torch.set_num_threads(1)
  split = json.loads(args.manifest.read_text())
  selected = dict(zip(split["groups"]["validation"], split["validation"], strict=True))
  paths = [args.manifest.parent / selected[k] for k in args.ids]
  if args.recorded_root:
    paths = [args.recorded_root / str(k) for k in args.ids]
  model = load_policy(args.checkpoint, args.device)[0].eval()
  replay(
    [TraceEpisode(p) for p in paths], model, args.mode, args.out, args.ids, args.device
  )


if __name__ == "__main__":
  main()
