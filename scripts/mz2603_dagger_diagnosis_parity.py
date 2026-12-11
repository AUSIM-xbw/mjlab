"""Compare the saved and training-reconstructed history on identical visited states."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.runtime import GAP_NS, candidate_admissible
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

OUTPUTS = (
  "raw_acceleration",
  "predicted_ik",
  "predicted_elbow",
  "reference_q",
  "reference_v",
  "reference_logits",
)
ACTOR = (
  *OUTPUTS,
  "ik_admitted",
  "mode",
  "reseed",
  "decision_ns",
  "guard_reason",
  "target_available",
  "raw_target_valid",
)
DISCRETE = {"ik_valid", "initializing", "ik_admitted", "tracking", "validity"}
FORCED_GUARD = ("target_jump", "all_hands_missing", "malformed_target")
MODEL_NAMES = ("J0-000000", "D1-000256", "D1-000512", "D1-001024", "D1-004687")


@dataclass
class Episode:
  ident: int
  actor: dict
  batch: dict
  source: dict

  @property
  def ticks(self):
    return len(self.actor["decision_ns"])


def file_in(root, record):
  path = root / record["path"]
  if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
    raise ValueError(f"Frozen capture file changed: {path}")
  return path


def policy_and_stats(record, normalizer, device):
  path = Path(record["path"])
  if digest(path) != record["sha256"]:
    raise ValueError(f"Frozen checkpoint changed: {path}")
  policy = load_policy(path, device, test_only=False)
  for name in STAT_KEYS:
    buffer = getattr(policy, name)
    if not torch.equal(
      buffer,
      torch.as_tensor(normalizer[name], dtype=buffer.dtype, device=buffer.device),
    ):
      raise ValueError(f"Normalization/limits differ for {name} in {path}")
  return policy


def load_episodes(prior, geometry, ids):
  capture = prior / "capture"
  data = prior / "dagger-data"
  retained = {r["id"]: r for r in read(data / "manifest.json")["episodes"]}
  rows = read(capture / "manifest.json")["episodes"]
  for row in rows:
    ident = row["source_id"]
    if ids and ident not in ids:
      continue
    payload = archive(file_in(capture, row["files"]["student_execution"]))
    obs = payload["observation_482"]
    ticks = len(obs)
    if obs.shape != (ticks, 482) or ticks != row["executed_ticks"]:
      raise ValueError(f"Invalid observation layout for {ident}")
    now, origin = payload["decision_ns"], int(payload["target_origin_ns"])
    present = payload["target_available"]
    batch = {
      "observation": obs,
      "now_ns": now + origin,
      "source_ns": np.where(present, payload["target_stamp_ns"] + origin, -1),
      "target_arrival_ns": np.where(
        present, payload["target_available_ns"] + origin, -1
      ),
      "event_present": present,
      "feedback_fresh": payload["feedback_fresh"],
      "reseed": payload["reseed"],
      "forced_hold": np.isin(payload["guard_reason"], FORCED_GUARD),
      "active": np.ones(ticks, dtype=bool),
    }
    record = retained.get(ident)
    if record:
      folder = Path(record["arrays"])
      index = read(folder / "index.json")
      if digest(folder / "index.json") != record["array_index_sha256"]:
        raise ValueError(f"Training array index changed for {ident}")
      for name in (
        "observation",
        "source_ns",
        "target_arrival_ns",
        "event_present",
        "feedback_fresh",
        "reseed",
      ):
        path = folder / f"{name}.npy"
        stored = np.load(path, mmap_mode="r", allow_pickle=False)
        if digest(path) != index[path.name] or not np.array_equal(stored, batch[name]):
          raise ValueError(f"Recorded and training {name} differ for {ident}")
    q = obs[:, S["state_q"]][:, -N:]
    batch["measured_elbow"] = np.stack([geometry(p) for p in q])
    yield Episode(ident, {k: payload[k] for k in ACTOR}, batch, row)


class HistoryTap:
  """Retain the inputs consumed by the real joint_chunk implementation."""

  def __init__(self, policy):
    self.policy = policy
    self.observations = []
    self.candidates = None

  def __getattr__(self, key):
    return getattr(self.policy, key)

  def predict_ik(self, obs):
    self.observations.append(obs)
    if self.candidates is not None:
      index = len(self.observations) - 1
      return tuple(x[:, index] for x in self.candidates)
    return self.policy.predict_ik(obs)


def mode_a(policy, episode, device):
  outputs = {key: [] for key in (*OUTPUTS, "ik_admitted", "held_ik")}
  source = episode.batch
  for start in range(0, episode.ticks, 2048):
    end = start + 2048
    obs = torch.from_numpy(source["observation"][start:end]).to(device)
    event = torch.from_numpy(source["event_present"][start:end]).to(device)
    previous = obs[:, S["ik_q"]][:, -N:]
    ik, elbow = policy.predict_ik(obs)
    admits = event & candidate_admissible(
      ik,
      elbow,
      previous,
      policy.q_min,
      policy.q_max,
      policy.v_max,
      obs[:, S["ik_dt"]][:, 0],
      initializing=obs[:, S["initializing"]].bool(),
    )
    out = policy.from_ik(obs, ik, elbow, admitted=admits)
    held = policy.current_node(obs, ik, elbow, admits)[0]
    for key, value in zip(outputs, (*out, admits, held), strict=True):
      outputs[key].append(value.cpu().numpy())
  return {key: np.concatenate(values) for key, values in outputs.items()}


def mode_b(policy, episodes, device, size=64, *, force_actor_candidates=False):
  tap = HistoryTap(policy)
  arrays = [
    {key: [] for key in (*OUTPUTS, "observation", "ik_admitted", "tracking", "held_ik")}
    for _ in episodes
  ]
  q0 = np.stack([e.batch["observation"][0, S["state_q"]][-N:] for e in episodes])
  e0 = np.stack([e.batch["measured_elbow"][0] for e in episodes])
  history = CausalHistory.reset(
    torch.from_numpy(q0).to(device), torch.from_numpy(e0).to(device)
  )
  lengths = np.asarray([episode.ticks for episode in episodes])
  for start in range(0, max(lengths), size):
    rows = np.arange(start, min(start + size, max(lengths)))[None, :]
    active = rows < lengths[:, None]
    i = np.minimum(rows, lengths[:, None] - 1)
    batch = {
      key: torch.from_numpy(
        np.stack([e.batch[key][ix] for e, ix in zip(episodes, i, strict=True)])
      ).to(device)
      for key in episodes[0].batch
      if key != "active"
    }
    batch["active"] = torch.from_numpy(active).to(device)
    if force_actor_candidates:
      tap.candidates = tuple(
        torch.from_numpy(
          np.stack([e.actor[key][ix] for e, ix in zip(episodes, i, strict=True)])
        ).to(device)
        for key in ("predicted_ik", "predicted_elbow")
      )
    result, history, _, admitted, tracking, _ = joint_chunk(
      tap, batch, history, kinematic_bptt=4
    )
    obs = torch.stack(tap.observations, dim=1)
    tap.observations.clear()
    previous = obs[..., S["ik_q"]][..., -N:]
    held = torch.where(admitted[..., None], result.ik_position, previous)
    values = [
      tensor.cpu().numpy()
      for tensor in (*result, obs[..., S["ik_q"].start :], admitted, tracking, held)
    ]
    for stores, mask, *fields in zip(arrays, active, *values, strict=True):
      if mask.any():
        for key, field in zip(stores, fields, strict=True):
          stores[key].append(field[mask])
  return [
    {key: np.concatenate(parts) for key, parts in store.items()} for store in arrays
  ]


def inferred_tracking(episode, admitted, action):
  last = -1
  source = episode.batch
  result = np.zeros(episode.ticks, dtype=bool)
  for i, now in enumerate(source["now_ns"]):
    if source["reseed"][i]:
      last = -1
    finite = np.isfinite(action[i]).all()
    if admitted[i] and finite:
      last = source["target_arrival_ns"][i]
    result[i] = (
      finite
      and source["feedback_fresh"][i]
      and not source["forced_hold"][i]
      and not (source["event_present"][i] and not admitted[i])
      and last >= 0
      and now - last <= GAP_NS
    )
  return result


def difference(a, b, clock, *, discrete=False, tol=1e-6, mask=None):
  if mask is not None:
    a, b, clock = a[mask], b[mask], clock[mask]
  delta = np.abs(a.astype(np.float64) - b)
  different = delta > (0 if discrete else tol)
  rows = different.reshape(len(clock), -1).any(1) if len(clock) else np.empty(0, bool)
  mismatched = np.flatnonzero(rows)
  return {
    "elements": delta.size,
    "mismatched_elements": int(different.sum()),
    "compared_rows": len(clock),
    "mismatched_rows": len(mismatched),
    "sum_squared": float(np.square(delta).sum()),
    "rmse": float(np.sqrt(np.square(delta).mean())) if delta.size else None,
    "max": float(delta.max(initial=0)),
    "tolerance": 0 if discrete else tol,
    "first_ns": int(clock[mismatched[0]]) if len(mismatched) else None,
  }


def diagnosis(episode, a, b):
  actor, obs = episode.actor, episode.batch["observation"]
  clock = actor["decision_ns"]
  prefix = S["ik_q"].start
  rebuilt = np.concatenate([obs[:, :prefix], b["observation"]], 1)
  obs_fields = {
    name: difference(obs[:, part], rebuilt[:, part], clock, discrete=name in DISCRETE)
    for name, part in S.items()
  }
  obs_fields["target_validity"] = difference(
    obs[:, :160].reshape(-1, 8, 20)[..., 18:],
    rebuilt[:, :160].reshape(-1, 8, 20)[..., 18:],
    clock,
    discrete=True,
  )
  a["tracking"] = inferred_tracking(episode, a["ik_admitted"], a["raw_acceleration"])
  a["validity"], b["validity"] = a["reference_logits"] >= 0, b["reference_logits"] >= 0
  at = actor | {
    "tracking": actor["mode"] == "tracking",
    "validity": actor["reference_logits"] >= 0,
  }
  out_tol = {"raw_acceleration": 2e-4, "reference_v": 2e-5, "reference_logits": 2e-5}
  modes = {
    title: {
      k: difference(
        values[k], pred[k], clock, discrete=k in DISCRETE, tol=out_tol.get(k, 1e-5)
      )
      for k in keys
    }
    for title, values, pred, keys in (
      (
        "saved_observation_vs_recorded_network",
        at,
        a,
        (*OUTPUTS, *sorted(DISCRETE - {"ik_valid", "initializing"})),
      ),
      (
        "reconstructed_vs_saved_observation",
        a,
        b,
        (*OUTPUTS, "held_ik", "validity", "tracking", "ik_admitted"),
      ),
    )
  }
  strata = {
    "initial_first_64": np.arange(len(clock)) < 64,
    "at_chunk_boundary": np.arange(len(clock)) % 64 == 0,
    "kinematic_detach_boundary": np.arange(len(clock)) % 4 == 0,
    "no_motion_event": ~actor["target_available"],
    "one_hand_missing": actor["target_available"] & ~actor["raw_target_valid"].all(1),
    "both_hands_missing": actor["guard_reason"] == "all_hands_missing",
    "reseed": actor["reseed"],
    "rejected": actor["target_available"] & ~actor["ik_admitted"],
    "nominal_tracking": actor["mode"] == "tracking",
  }
  return {
    "rows": episode.ticks,
    "source": episode.source["source_sha256"],
    "fields": obs_fields,
    "outputs": modes,
    "stages": {
      event: {
        k: difference(
          a[k], b[k], clock, discrete=k in DISCRETE, tol=out_tol.get(k, 1e-5), mask=mask
        )
        for k in ("ik_admitted", "tracking", "reference_q", "raw_acceleration")
      }
      for event, mask in strata.items()
    },
  }


def pool(per_recording):
  first = next(iter(per_recording.values()))
  fields = {
    f"observation/{name}": [row["fields"][name] for row in per_recording.values()]
    for name in first["fields"]
  }
  fields |= {
    f"{pair}/{name}": [row["outputs"][pair][name] for row in per_recording.values()]
    for pair, values in first["outputs"].items()
    for name in values
  }
  result = {}
  for name, records in fields.items():
    counts = {
      key: sum(r[key] for r in records)
      for key in ("elements", "compared_rows", "mismatched_rows", "mismatched_elements")
    }
    result[name] = counts | {
      "max": max(r["max"] for r in records),
      "rmse": (sum(r["sum_squared"] for r in records) / counts["elements"]) ** 0.5,
      "row_fraction": counts["mismatched_rows"] / counts["compared_rows"],
      "tolerance": records[0]["tolerance"],
    }
  return result


@torch.inference_mode()
def audit(args):
  prior = args.prior
  recipe = read(prior / "recipe.json")
  training = read(PRIOR / "TRAINING_AUDIT.json")
  if digest(prior / "recipe.json") != training["recipe_sha256"]:
    raise ValueError("The recipe does not match the checked training run")
  arm = Path(recipe["arm_angles"])
  if digest(arm) != recipe["arm_angles_sha256"]:
    raise ValueError("Arm angle library changed")
  normalizer = Path(read(prior / "bc/manifest.json")["normalization"])
  if digest(normalizer) != recipe["normalization_sha256"]:
    raise ValueError("Normalization file changed")
  normalization = read(normalizer)
  args.out.mkdir(parents=True, exist_ok=True)
  manifest = prior / "capture/manifest.json"
  with MeasuredArmAngles(arm, CONFIG / "analytic_ik_service_node.yaml") as geometry:
    episodes = list(load_episodes(prior, geometry, args.ids))
  if not episodes:
    raise ValueError("No matching source recordings")
  report = {
    "capture_manifest_sha256": digest(manifest),
    "normalization_sha256": digest(normalizer),
    "optimizer_updates": 0,
    "observation_clock": "physically visited J0 states and same saved packets in A/B",
    "training_history": "joint_chunk with 64 decisions per window and 4-decision IK detach",
    "case_ids": [episode.ident for episode in episodes],
    "runs": {},
  }
  models = model_records(training)
  for name in args.models:
    print(f"Auditing {name} on {len(episodes)} full recordings", flush=True)
    policy = policy_and_stats(models[name], normalization, args.device)
    home = args.out / name
    home.mkdir(exist_ok=False)
    summary = {}
    for i in range(0, len(episodes), args.lanes):
      group = episodes[i : i + args.lanes]
      replayed = mode_b(policy, group, args.device)
      for episode, b in zip(group, replayed, strict=True):
        a = mode_a(policy, episode, args.device)
        result = diagnosis(episode, a, b)
        path = home / f"{episode.ident}.npz"
        np.savez_compressed(
          path,
          **{
            f"{label}_{key}": value
            for label, values in (("a", a), ("b", b))
            for key, value in values.items()
          },
        )
        summary[str(episode.ident)] = result | {"sha256": digest(path)}
      print(f"{name}: {len(summary)}/{len(episodes)}", flush=True)
    report["runs"][name] = {
      "checkpoint": models[name],
      "aggregate": pool(summary),
      "episodes": summary,
    }
    write_json(args.out / "OBSERVATION_PARITY.json", report)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prior", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
  parser.add_argument("--lanes", type=int, default=22)
  parser.add_argument("--ids", nargs="+", type=int)
  audit(parser.parse_args())


if __name__ == "__main__":
  main()
