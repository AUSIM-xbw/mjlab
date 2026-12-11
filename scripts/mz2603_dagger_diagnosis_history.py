"""Test which recorded Teacher labels remain compatible after history reconstruction."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_dagger_diagnosis_controls import rms
from mz2603_dagger_diagnosis_data import gates
from mz2603_dagger_diagnosis_parity import (
  difference,
  file_in,
  load_episodes,
  mode_b,
  policy_and_stats,
)
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  ArrivalQueue,
  ObservationHistory,
)


def output_errors(replay, expert, packed):
  out = {}
  for name, key, label, mask in (
    ("ik", "predicted_ik", "teacher_ik_q", packed["ik_mask"]),
    ("reference_q", "reference_q", "teacher_reference_q", packed["reference_valid"]),
    ("reference_v", "reference_v", "teacher_reference_v", packed["reference_valid"]),
    ("action", "raw_acceleration", "teacher_counterfactual_a", packed["action_mask"]),
  ):
    out[name] = {
      mode: rms(replay[f"{mode}_{key}"] - expert[label], mask) for mode in ("a", "b")
    }
  return out


def audit_rebuilt(args):
  prior, replay_root = args.prior, args.parity
  study = read(replay_root / "OBSERVATION_PARITY.json")
  capture_root = prior / "capture"
  manifest = read(capture_root / "manifest.json")
  if digest(capture_root / "manifest.json") != study["capture_manifest_sha256"]:
    raise ValueError("Observation study is from a different capture")
  recipe = read(prior / "recipe.json")
  norm = Path(read(prior / "bc/manifest.json")["normalization"])
  if digest(norm) != recipe["normalization_sha256"]:
    raise ValueError("Frozen normalization changed")
  policy = policy_and_stats(
    model_records(read(PRIOR / "TRAINING_AUDIT.json"))["J0-000000"], read(norm), "cpu"
  )
  retained = {
    str(row["id"]): row for row in read(prior / "dagger-data/manifest.json")["episodes"]
  }
  args.out.mkdir(parents=True, exist_ok=False)
  final = {}
  for name, check in study["runs"].items():
    totals = Counter()
    rows = {}
    for entry in manifest["episodes"]:
      ident = str(entry["source_id"])
      source = check["episodes"][ident]
      path = replay_root / name / f"{ident}.npz"
      if digest(path) != source["sha256"]:
        raise ValueError("Reconstructed tensors changed")
      actor = archive(file_in(capture_root, entry["files"]["student_execution"]))
      teacher = archive(file_in(capture_root, entry["files"]["teacher_counterfactual"]))
      replay = archive(path)
      a_obs = actor["observation_482"]
      b_obs = np.concatenate(
        (a_obs[:, : S["ik_q"].start], replay["b_observation"]), axis=1
      )
      masks = "action_mask", "ik_mask", "reference_valid"
      if ident in retained:
        packed = {
          key: np.load(
            Path(retained[ident]["arrays"]) / f"{key}.npy", allow_pickle=False
          )
          for key in masks
        }
      else:
        packed = {
          key: np.zeros_like(teacher[source])
          for key, source in zip(
            masks,
            (
              "teacher_counterfactual_a_mask",
              "teacher_ik_mask",
              "teacher_reference_mask",
            ),
            strict=True,
          )
        }
      visits = np.load(args.data_audit / f"{ident}.npz", allow_pickle=False)
      weights = visits["optimizer_visits"]
      for axis in ("action", "ik", "ref"):
        if axis == "action":
          packed_row = packed["action_mask"].any(1)
        elif axis == "ik":
          packed_row = packed["ik_mask"].any(1)
        else:
          packed_row = packed["reference_valid"].any((1, 2))
        totals[f"optimized_rows_with_{axis}"] += int(weights[packed_row].sum())
      tagged = teacher["teacher_ik_mask"].any(1)
      analyses = [
        gates(
          obs,
          teacher["teacher_ik_q"],
          teacher["teacher_ik_elbow"],
          teacher["teacher_ik_mask"],
          teacher["teacher_elbow_mask"],
          policy,
        )
        for obs in (a_obs, b_obs)
      ]
      legal_a, legal_b = [
        tagged & feasible & ~branch for feasible, branch, *_ in analyses
      ]
      down = packed["action_mask"].any(1) | packed["reference_valid"].any((1, 2))
      ref_teacher = teacher["teacher_reference_q"]
      ref_valid = teacher["teacher_reference_mask"]
      last_ik_q = [obs[:, S["ik_q"]][:, -N:] for obs in (a_obs, b_obs)]
      comparisons = {
        "native_matched_ik": tagged,
        "teacher_ik_legal_in_A": legal_a,
        "teacher_ik_legal_in_B": legal_b,
        "A_legal_B_illegal": legal_a & ~legal_b,
        "A_illegal_B_legal": legal_b & ~legal_a,
        "A_and_B_illegal_on_native_match": tagged & ~legal_a & ~legal_b,
        "A_legal_B_illegal_downstream_remains": legal_a & ~legal_b & down,
        "retained_ik_B_illegal": packed["ik_mask"].any(1) & ~legal_b,
        "B_illegal_on_native_match_downstream_remains": tagged & ~legal_b & down,
        "B_rejects_candidate_but_downstream_remains": actor["target_available"]
        & ~replay["b_ik_admitted"]
        & down,
      }
      counts = {k: int(v.sum()) for k, v in comparisons.items()} | {
        f"{k}_optimizer_visits": int(weights[v].sum()) for k, v in comparisons.items()
      }
      totals.update(counts)
      rows[ident] = {
        "counts": counts,
        "packed_label_errors": output_errors(replay, teacher, packed),
        "teacher_ik_minus_student_history_q": {
          label: rms(teacher["teacher_ik_q"] - q, teacher["teacher_ik_mask"])
          for label, q in zip(("A", "B"), last_ik_q, strict=True)
        },
        "teacher_reference_minus_student_history_q": {
          label: rms(ref_teacher - q[:, None], ref_valid)
          for label, q in zip(("A", "B"), last_ik_q, strict=True)
        },
      }
      visits.close()
    final[name] = {"totals": totals, "episodes": rows}
    write_json(
      args.out / "TEACHER_LABEL_REBUILT_HISTORY.json",
      {
        "source_parity_sha256": digest(replay_root / "OBSERVATION_PARITY.json"),
        "optimizer_updates": 0,
        "runs": final,
      },
    )
    print(f"Teacher label feasibility on reconstructed history: {name}", flush=True)


def purely_exogenous_reseeds(actor):
  observer = ObservationHistory(actor["body_state"][0])
  queue = ArrivalQueue(
    SimpleNamespace(
      poses=actor["received_targets"],
      stamp_ns=actor["received_target_stamp_ns"],
      available_ns=actor["received_target_available_ns"],
    )
  )
  guesses = []
  for i, now in enumerate(actor["decision_ns"]):
    frame = observer.advance(now, actor["body_state"][i], queue.advance(now))
    obs = actor["observation_482"][i]
    for arr, name in (
      (frame.targets, "targets"),
      (frame.state_q, "state_q"),
      (frame.state_v, "state_v"),
      (frame.state_fk, "state_fk"),
    ):
      if not np.array_equal(arr.ravel(), obs[S[name]]):
        raise ValueError(f"Runtime exogenous history differs for {name} at {now}")
    guesses.append(frame.reseed)
  return np.asarray(guesses)


@torch.inference_mode()
def isolate(args):
  p = args.prior
  r = read(p / "recipe.json")
  model = model_records(read(PRIOR / "TRAINING_AUDIT.json"))["J0-000000"]
  norm = Path(read(p / "bc/manifest.json")["normalization"])
  policy = policy_and_stats(model, read(norm), args.device)
  study = read(args.parity / "OBSERVATION_PARITY.json")["runs"]["J0-000000"]["episodes"]
  top = {
    int(ident)
    for ident, _ in sorted(
      study.items(), key=lambda x: x[1]["fields"]["waist_v"]["max"], reverse=True
    )[:5]
  }
  ids = args.ids or sorted(top | {336, 101024, 102167})
  arm = Path(r["arm_angles"])
  if digest(arm) != r["arm_angles_sha256"]:
    raise ValueError("Measured arm-angle asset changed")
  with MeasuredArmAngles(arm, CONFIG / "analytic_ik_service_node.yaml") as geometry:
    episodes = list(load_episodes(p, geometry, ids))
  args.out.mkdir(parents=True, exist_ok=False)
  traces = mode_b(policy, episodes, args.device, force_actor_candidates=True)
  findings = {}
  for episode, replay in zip(episodes, traces, strict=True):
    actor = archive(
      file_in(p / "capture", episode.source["files"]["student_execution"])
    )
    exogenous = purely_exogenous_reseeds(actor)
    obs = actor["observation_482"]
    rebuilt = np.concatenate((obs[:, : S["ik_q"].start], replay["observation"]), 1)
    forced_fields = {
      name: difference(
        obs[:, segment],
        rebuilt[:, segment],
        actor["decision_ns"],
        discrete=name in ("ik_valid", "initializing"),
      )
      for name, segment in S.items()
    }
    predicted = np.load(
      args.parity / "J0-000000" / f"{episode.ident}.npz", allow_pickle=False
    )
    mismatches = np.argwhere(
      np.abs(predicted["b_observation"] - obs[:, S["ik_q"].start :]) > 1e-6
    )
    first = int(mismatches[0][0]) if len(mismatches) else None
    if first is None:
      span = slice(0, 0)
    else:
      span = slice(max(0, first - 5), first + 65)
    path = args.out / f"{episode.ident}.npz"
    np.savez_compressed(
      path,
      rebuilt=rebuilt[:, S["ik_q"].start :],
      forced_ik_admitted=replay["ik_admitted"],
      purely_exogenous_reseed=exogenous,
      recorded_reseed=actor["reseed"],
      first_mismatch_clock=actor["decision_ns"][span],
      first_mismatch_recorded_obs=obs[span],
      first_mismatch_rebuilt_obs=predicted["b_observation"][span],
      first_mismatch_actor_waist_candidates=actor["predicted_ik"][span, :2],
      first_mismatch_rebuilt_waist_candidates=predicted["b_predicted_ik"][span, :2],
    )
    findings[str(episode.ident)] = {
      "reproduced_observed_fields_on_plateaus_and_resets": len(exogenous),
      "actor_reseeds_from_exogenous_fault": int(exogenous.sum()),
      "actor_only_reseed_ticks": np.flatnonzero(actor["reseed"] & ~exogenous).tolist(),
      "forced_candidate_history_fields": forced_fields,
      "forced_admission_mismatch": int(
        (actor["ik_admitted"] != replay["ik_admitted"]).sum()
      ),
      "regular_replay_first_ik_history_mismatch_tick": first,
      "sha256": digest(path),
    }
    predicted.close()
  write_json(
    args.out / "OBSERVATION_PARITY_ATTRIBUTION.json",
    {
      "optimizer_updates": 0,
      "scope": "Same recorded IK outputs injected into the genuine CausalHistory recurrence",
      "runs": findings,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("label-rebuilt", "isolate"))
  for flag in ("prior", "parity", "out"):
    parser.add_argument(f"--{flag}", required=True, type=Path)
  parser.add_argument("--data-audit", type=Path)
  parser.add_argument("--ids", nargs="+", type=int)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  if args.stage == "isolate":
    isolate(args)
  else:
    audit_rebuilt(args)


if __name__ == "__main__":
  main()
