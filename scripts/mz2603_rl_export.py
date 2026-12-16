"""Export the selected physical-unit actor with the same observer used for E3."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from mz2603_mlp_export import inputs, publish

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import normalize
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import MLP
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root
from mjlab.tasks.mz2603_teleop.native import assets


@torch.inference_mode()
def export(root, research=None):
  selected = read(root / "selection.json")
  tag = research or selected["selected"]
  if not tag.isidentifier():
    raise ValueError(tag)
  run = root / "runs/e3"
  ckpt = read(checked(run / "recipe.json", selected["recipe_sha256"]))["models"][tag]
  path = checked(ckpt["path"], ckpt["sha256"])
  source = h50_root() / "release"
  files = read(source / "contract.json")["files"]
  with np.load(checked(source / "normalization.npz", files["normalization.npz"])) as f:
    scales = dict(f)
  actor = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
  model = MLP().eval()
  model.load_state_dict(
    {k[4:]: v for k, v in actor.items() if k.startswith("mlp.")}, strict=True
  )
  original, executed, notes = inputs(run, tag, 384, 64)
  x = np.ascontiguousarray(normalize(original, scales)[:, :384])
  out = root / "research_only" / tag if research else root / "release"
  out.mkdir(parents=True)
  weight_file = "candidate.pt" if research else "selected.pt"
  publish(model, x, executed, notes, ckpt, out, scales, tag)
  shutil.copy2(path, out / weight_file)
  shutil.copy2(root / "selection.json", out / "selection.json")
  for asset in assets(h50_root()):
    shutil.copy2(asset, out / asset.name)
  report = read(out / "contract.json")
  report["weights"]["file"] = weight_file
  report["research_only"] = bool(research)
  report["selected_by_plan"] = selected["selected"]
  report["failed_gates"] = selected["gates"][tag]["failed"]
  report["files"].update(
    {k.name: sha(k) for k in out.iterdir() if k.name != "contract.json"}
  )
  if report["files"][weight_file] != ckpt["sha256"]:
    raise ValueError("Changed actor during export")
  dump(out / "contract.json", report)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument(
    "--research", help="Export a named unpromoted actor separately for analysis"
  )
  args = p.parse_args()
  export(args.root.resolve(), args.research)
