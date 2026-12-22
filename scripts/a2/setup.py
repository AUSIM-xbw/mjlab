"""Bind the frozen 06 inputs, original trajectory bank and the P2 limits in a new output root."""

import json
import os
import shutil
from pathlib import Path

Z = Path(os.environ["Z"])
old = Path(os.environ["O6"])
new = Z / "pilot06"
new.mkdir()
for name in ["targets", "witness"]:
  (new / name).symlink_to(old / name)
for name in ("configs.npz", "manifest.json", "freeze.json"):
  shutil.copy2(old / name, new / name)
plant = json.loads((Z / "review/plant.json").read_text())
bank = json.loads((old / "bank.json").read_text())
bank["lower"][:2] = [-1.04719755, plant["effective_pitch"][0]]
bank["upper"][:2] = [1.04719755, plant["effective_pitch"][1]]
for key, field in [("amax", "max_acceleration"), ("vmax", "max_velocity")]:
  bank[key] = [v[field] for v in plant["joints"].values()]
limits = {
  k: bank[b]
  for k, b in [
    ("q_lower_rad", "lower"),
    ("q_upper_rad", "upper"),
    ("velocity_rad_s", "vmax"),
    ("acceleration_rad_s2", "amax"),
  ]
}
(new / "bank.json").write_text(json.dumps(bank, indent=2))
(Z / "review/limits.json").write_text(json.dumps(limits, indent=2))
for name in [
  "p01/review",
  "p01/assets",
  "pilot06/analysis",
  "pilot06/calibrate",
  "logs",
  "release",
  "viewer",
  "references",
]:
  (Z / name).mkdir(parents=True, exist_ok=True)
