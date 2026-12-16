"""Correct only compatible action labels on independent Student visits.

The Teacher sees the real command receipt at every tick. It still has its own
elbow/waist path, so an unrelated IK branch must not pull the Student into it.
"""

from pathlib import Path

import numpy as np
import torch

from ...native import Status
from ..observation import TICKS_NS
from .corpus import dump, read, sha
from .training import robust


def labels(w):
  x = w["observation"]
  n = len(x)
  if not np.isfinite(x).all():
    raise ValueError("Invalid on-policy input")
  now = np.arange(n) * TICKS_NS
  np.testing.assert_array_equal(w["decision_ns"], now)
  np.testing.assert_array_equal(w["sequence"], np.arange(1, n + 1))
  if not np.all(w["teacher_time_ns"] == now[:, None] - 25_000_000):
    raise ValueError("Wrong Teacher preview clock")
  for key, column, executed in (
    ("teacher_q", 306, w["body_cmd"][:, :, 0]),
    ("teacher_v", 322, w["body_cmd"][:, :, 1]),
    ("teacher_previous_a", 338, w["applied_acceleration"]),
  ):
    np.testing.assert_array_equal(w[key].astype(np.float32), x[:, column : column + 16])
    np.testing.assert_allclose(w[key][1:], executed[:-1], atol=1e-10, rtol=0)
  teacher = w["teacher_a"]
  tracked = (w["teacher_status"] == Status.TRACKING) & w["tracking"]
  if not np.isfinite(teacher[tracked]).all():
    raise ValueError("Invalid tracking label")
  valid = w["teacher_admitted"] & w["ik_admitted"]
  error = np.abs(w["teacher_ik"] - w["ik_q"])
  # Exclude an unrelated null-space choice in either arm. Require the latest
  # valid decision to have a match in this specific 25 ms window.
  match = np.column_stack(
    (
      error[:, :2].max(1) < 0.06,
      error[:, 2:9].max(1) < 0.18,
      error[:, 9:].max(1) < 0.18,
    )
  )
  match[:, 1:] &= match[:, :1]
  t = np.arange(n)
  last = np.maximum.accumulate(np.where(w["ik_admitted"] | w["ik_reseed"], t, -1))
  allow = (last >= 0) & (t - last <= 5) & valid[last]
  same = np.repeat(match[last], [2, 7, 7], axis=1) & allow[:, None]
  # Preserve brake/hold and keep only compatible corrections, never execute
  # Teacher actions to move a visited state back toward the demonstrations.
  diff = np.abs(teacher - w["raw_acceleration"])
  mask = tracked & same & (diff < 15)
  keep = mask.any(1)
  data = np.column_stack((x, np.where(mask, teacher, 0), mask))[keep].astype(np.float32)
  tick = t[keep]
  return (
    data,
    tick,
    dict(
      total=n,
      tracking=int(tracked.sum()),
      compatible=int((tracked & same).sum()),
      used_axes=int(mask.sum()),
      used_ticks=int(keep.sum()),
      hard_ticks=int(((diff > 3) & mask).any(1).sum()),
    ),
  )


class Visits:
  def __init__(self, study, run, updates, batch, seed, model):
    experiment, tag = run.split("/")
    directory = study / "rollouts" / experiment / "train" / tag
    protocol = read(directory / "protocol.json")
    info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
    held = {r["source_sha256"] for rows in info["cohorts"].values() for r in rows}
    train = {
      r["source_sha256"]: r["input_sha256"]
      for key in ("fixed", "new")
      for r in read(study / "cache" / key / "manifest.json")
    }
    if (
      not protocol["teacher_queries"]
      or protocol["split"] != "train"
      or protocol["limit"]
    ):
      raise ValueError("Need real untruncated Train trajectories")
    if sha(protocol["checkpoint"]) != protocol["sha256"]:
      raise ValueError("Unexpected behavior checkpoint")
    arrays = []
    identities = []
    evidence = []
    for r in protocol["inputs"]:
      num = r["id"]
      if (
        r["split"] != "train"
        or r["source_sha256"] in held
        or train.get(r["source_sha256"]) != r["sha256"]
      ):
        raise ValueError("DAgger identity violation")
      folder = directory / str(num)
      path = folder / "waveform.npz"
      done = read(folder / "done.json")
      if (
        done["failure"]
        or sha(path) != done["sha256"]
        or done["ticks"] != r["ticks"]
        or done["input_sha256"] != r["sha256"]
      ):
        raise ValueError("Changed Train replay")
      with np.load(path) as f:
        data, ticks, audit = labels(dict(f))
      evidence.append(dict(id=num, sha256=done["sha256"], **audit))
      arrays.append(data)
      identities.append(np.column_stack((np.full_like(ticks, num), ticks)))
    all_ids = np.vstack(identities)
    choices = np.random.default_rng(seed + 503).integers(
      0, len(all_ids), (updates, batch)
    )
    self.samples = all_ids[choices]
    device = next(model.parameters()).device
    self.rows = torch.as_tensor(np.vstack(arrays), device=device)
    self.indices = torch.as_tensor(choices, device=device)
    self.meta = dict(
      protocol=str(directory / "protocol.json"),
      protocol_sha=sha(directory / "protocol.json"),
      seed=seed + 503,
      supervision=evidence,
      distinct=int(np.unique(choices).size),
      draws=choices.size,
      batch=batch,
      updates=updates,
    )

  def __call__(self, model, step):
    data = self.rows[self.indices[step]]
    x = data[:, :-32]
    target = data[:, -32:-16]
    mask = data[:, -16:]
    out = model(x)
    loss = robust(out.acceleration - target, mask, 3.0)
    return loss, dict(visit_action=loss, visit_axes=mask.sum())

  def save(self, out):
    path = out / "dagger_id_tick.npy"
    np.save(path, self.samples)
    dump(out / "visits.json", dict(**self.meta, sha256=sha(path)))
