"""Capture fresh Train-only DAgger under a frozen corrected E3 mechanism."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import yaml
from mz2603_collect import ASSET_URDF, digest, read_feedback
from mz2603_collect_unified_dagger import (
  RecordedStudent,
  expert_labels,
  source_clock_errors,
)
from mz2603_collect_unified_policy import tree_digest
from mz2603_corrected_e3 import PROFILES, previous, read
from mz2603_evaluate_unified import decision_row
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG, TAIL_NS, initial_conditions

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt, NativeController
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.corrected_capture import (
  CAPTURE_CONTRACT,
  CaptureRules,
  CaptureSupervisor,
  CorrectedRoute,
  branch_compatibility,
  executable_labels,
)
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  verify_trajectory_clocks,
)
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  CandidateGeometry,
  ExecutionMechanism,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import SameVisitedTeacher
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  BODY_AXES,
  ArrivalQueue,
  step_students,
)

CONFIG_PATH = PROFILES.with_name("mz2603_corrected_dagger.yaml")


def sources(prior, seed):
  base = prior / "sources/train_and_fixed_evaluation.json"
  new = prior / "sources/new_frozen.json"
  draw = prior / "draw/selection.json"
  base_rows, new_rows = read(base)["episodes"], read(new)["episodes"]
  combined = {row["id"]: row for row in base_rows}
  held_out = {
    sha
    for row in [*base_rows, *new_rows]
    if row["split"] != "train"
    for sha in (row["source_sha256"], *(p["sha256"] for p in row["source_parts"]))
  }
  bins = defaultdict(list)
  seen = set()
  for row in read(draw):
    ident = row["id"]
    if "input" not in row:
      continue
    source = combined[ident]
    hashes = {row["source_sha256"], *(p["sha256"] for p in row["source_parts"])}
    if (
      row["split"] != "train"
      or source["split"] != "train"
      or source["source_sha256"] != row["source_sha256"]
      or hashes & held_out
      or hashes & seen
    ):
      raise ValueError(f"Incorrect, overlapping, or held-out stimulus {ident}")
    seen.update(hashes)
    motion = row["input_audit"]["position_speed_p95_m_s"]
    family = row.get("device", "prior")
    bins[family, int(motion / 0.5)].append(
      row | {"input": str((draw.parent / row["input"]).resolve()), "family": family}
    )
  rng = np.random.default_rng(seed)
  families = sorted(bins)
  for values in bins.values():
    rng.shuffle(values)
  rng.shuffle(families)
  order = [
    bins[key].pop()
    for _ in range(max(map(len, bins.values())))
    for key in families
    if bins[key]
  ]
  return order, {str(path): digest(path) for path in (base, new, draw)}


def planned_sources(prior, path):
  base = prior / "sources/train_and_fixed_evaluation.json"
  new = prior / "sources/new_frozen.json"
  rows = read(base)["episodes"] + read(new)["episodes"]
  held_out, train = set(), {}
  for row in rows:
    parts = {p["sha256"] for p in row["source_parts"]}
    if row["split"] == "train":
      train[row["id"]] = row
    else:
      held_out.update(parts | {row["source_sha256"]})
  picked = read(path)
  if not picked:
    raise ValueError("Train plan contains no prepared recordings")
  seen = set()
  for row in picked:
    frozen = train.get(row["id"], {})
    hashes = {row["source_sha256"], *(part["sha256"] for part in row["source_parts"])}
    if (
      not frozen
      or any(row.get(key) != value for key, value in frozen.items())
      or hashes & (seen | held_out)
    ):
      raise ValueError(f"Repeated, unfrozen or held-out recording {row['id']}")
    for part in row["source_parts"]:
      if digest(Path(part["path"])) != part["sha256"]:
        raise ValueError(f"Train source part changed for {row['id']}")
    seen.update(hashes)
  return [
    row | {"family": row.get("family", row.get("device", "prior"))} for row in picked
  ], {str(file): digest(file) for file in (base, new, path)}


@dataclass
class Lane:
  source: dict
  queue: ArrivalQueue
  runner: RecordedStudent
  shadow: SameVisitedTeacher
  route: CorrectedRoute
  control: CaptureSupervisor
  states: list
  rows: list = field(default_factory=list)
  labels: list = field(default_factory=list)
  events: list = field(default_factory=list)
  receipt: ExecutionReceipt | None = None
  failure: str | None = None

  @property
  def ticks(self):
    episode = self.queue.episode
    end = max(episode.available_ns[-1], episode.stamp_ns.max() + TAIL_NS)
    return int((end + TICKS_NS - 1) // TICKS_NS)

  def query(self, now, feedback, arrived):
    try:
      return self.shadow.observe(now, feedback, arrived, self.runner.q)
    except (ValueError, RuntimeError) as error:
      self.failure = f"Teacher query before physics on decision {now}: {error}"
      return None


def stacks(rows):
  return {key: np.stack([r[key] for r in rows]) for key in rows[0]} if rows else {}


def update(
  lane,
  now,
  before,
  feedback,
  step,
  teacher,
  penetration,
  wall,
  guards,
  rules,
):
  owner = lane.control.owner
  labels = expert_labels(now, teacher, step)
  lower, upper, vmax, geometry = guards
  compatible = branch_compatibility(
    lane.runner.observation,
    labels,
    lower,
    upper,
    vmax,
    rules,
    geometry,
  )
  flags = lane.control.observe(
    now,
    step,
    feedback,
    penetration,
    lane.route,
    labels,
    compatible == "compatible",
  )
  corrected = executable_labels(
    now,
    teacher,
    step,
    labels,
    lane.route,
    owner,
    flags["target_active"],
    vmax,
    rules,
  )
  usable = (
    owner == "student"
    and not step.nonfinite_output
    and np.isfinite(feedback).all()
    and step.frame.feedback_fresh
    and step.frame.guard_reason
    not in ("target_jump", "all_hands_missing", "malformed_target")
    and penetration <= 1
    and not flags["physical_limit_axes"].any()
    and not flags["severe_detachment_axes"].any()
  )
  row = (
    decision_row(now, step, wall)
    | flags
    | {
      "observation_482": lane.runner.observation,
      "owner": owner,
      "applied_owner": lane.route.applied_owner,
      "actual_selected_acceleration": lane.route.selected,
      "execution_sequence": step.receipt.sequence,
      "feedback_fresh": step.frame.feedback_fresh,
      "penetration_mm": penetration,
      "shadow_receipt_committed": False,
    }
  )
  targets = (
    labels
    | corrected
    | {
      "teacher_query_q_state": before[AXES],
      "teacher_query_v_state": before[BODY_AXES + AXES],
      "teacher_branch_result": compatible,
      "teacher_executed_recovery_a": step.receipt.acceleration,
      "action_mask": corrected["action_mask"] & usable,
      "ik_mask": labels["teacher_ik_mask"] & (compatible == "compatible") & usable,
      "elbow_mask": labels["teacher_elbow_mask"]
      & (compatible == "compatible")
      & usable,
      # The native Teacher owns an independent spline/IK history. Event-level
      # compatibility does not establish provenance of all four preview knots.
      "reference_mask": np.zeros_like(labels["teacher_reference_mask"]),
      "validity_mask": np.zeros_like(labels["teacher_reference_mask"]),
    }
  )
  lane.states.append(feedback)
  lane.rows.append(row)
  lane.labels.append(targets)
  lane.events.extend(
    {"decision_ns": now, **asdict(event)} for event in teacher.ik_events
  )
  try:
    lane.shadow.commit(step.receipt)
    row["shadow_receipt_committed"] = True
  except (ValueError, RuntimeError) as error:
    lane.failure = f"Teacher commit after physics on decision {now}: {error}"
  if lane.control.failure is not None:
    lane.failure = f"{lane.control.failure} after decision {now}"


@torch.inference_mode()
def run_batch(
  args, source, policy, teacher_library, angle_path, mechanism, rules, bounds
):
  episodes = [read_episode(Path(row["input"])) for row in source]
  q0, v0, _ = initial_conditions(episodes)
  ik, controller = CONFIG / "analytic_ik_service_node.yaml", CONFIG / "controller.yaml"
  projection = mechanism.event_rule(bounds)
  effective = np.column_stack((bounds.lower, bounds.upper))
  q_min, q_max, v_max = (
    getattr(policy, name).cpu().numpy() for name in ("q_min", "q_max", "v_max")
  )
  guards = (
    np.maximum(q_min, bounds.lower),
    np.minimum(q_max, bounds.upper),
    v_max,
    CandidateGeometry(),
  )
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(
      make_mz2603_distillation_env_cfg(q0, v0), device=args.device
    )
    stack.callback(env.close)
    if (env.step_dt, env.physics_dt) != (0.005, 0.001):
      raise ValueError("Incorrect independent simulation clock")
    action = env.action_manager.get_term("joint_acceleration")
    if not isinstance(action, JointAcceleration):
      raise ValueError("The capture plant requires native receipts")
    angle = stack.enter_context(MeasuredArmAngles(angle_path, ik))
    state = read_feedback(env.reset()[0])
    lanes = []
    for row, ep, measured in zip(source, episodes, state, strict=True):
      native = stack.enter_context(
        NativeController(
          teacher_library, ik, controller, ASSET_URDF, origin_ns=ep.origin_ns
        )
      )
      actuator = stack.enter_context(
        NativeAccelerationExecutor(
          args.executor,
          controller,
          ASSET_URDF,
          effective_limits=effective,
          recovery_limit_rad=mechanism.recovery_limit_rad,
        )
      )
      route = CorrectedRoute(actuator)
      runner = RecordedStudent(policy, route, angle, measured, projection=projection)
      lanes.append(
        Lane(
          row,
          ArrivalQueue(ep),
          runner,
          SameVisitedTeacher(native),
          route,
          CaptureSupervisor(rules, bounds, independent=mechanism.raw_history),
          [measured],
        )
      )
    workers = stack.enter_context(ThreadPoolExecutor(args.teacher_workers))
    stop = min(
      max(lane.ticks for lane in lanes), args.pilot_ticks or np.iinfo(np.int64).max
    )
    for i in range(stop):
      now = i * TICKS_NS
      active = [
        j for j, lane in enumerate(lanes) if i < lane.ticks and lane.failure is None
      ]
      arrivals = [lanes[j].queue.advance(now) for j in active]
      labels = workers.map(
        Lane.query,
        [lanes[j] for j in active],
        [now] * len(active),
        state[active],
        arrivals,
      )
      current = [
        (j, received, tick)
        for j, received, tick in zip(active, arrivals, labels, strict=True)
        if tick is not None
      ]
      if not current:
        break
      for j, _, tick in current:
        lanes[j].route.prepare(lanes[j].control.owner, tick)
      begin = perf_counter_ns()
      ids = [j for j, _, _ in current]
      steps = step_students(
        [lanes[j].runner for j in ids],
        now,
        state[ids],
        [received for _, received, _ in current],
      )
      wall = perf_counter_ns() - begin
      for j, step in zip(ids, steps, strict=True):
        lanes[j].receipt = step.receipt
      for j, lane in enumerate(lanes):
        if lane.receipt is None:
          zero = np.zeros(N)
          lane.receipt = lane.route.executor.integrate(
            zero, state[j, AXES], zero, now, sequence=1
          )
      receipts = [lane.receipt for lane in lanes if lane.receipt is not None]
      if len(receipts) != len(lanes):
        raise RuntimeError("Missing native receipt before physics")
      action.queue_receipts(receipts)
      values = torch.as_tensor(
        np.stack([r.acceleration for r in receipts]), device=args.device
      )
      before = state
      obs, _, ended, timeout, _ = env.step(values)
      state = read_feedback(obs)
      ended = (ended | timeout).cpu().numpy()
      contact = env.scene["self_collision"].data.dist_history
      penetration = (-contact).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
      for (j, _, tick), step in zip(current, steps, strict=True):
        update(
          lanes[j],
          now,
          before[j],
          state[j],
          step,
          tick,
          penetration[j],
          wall,
          guards,
          rules,
        )
        if ended[j] or not np.isfinite(state[j]).all():
          lanes[j].failure = f"Physical termination on decision {now}"
      if i and i % 2000 == 0:
        print(
          f"Capture physical tick {i}/{stop}, {len(current)} live recordings",
          flush=True,
        )
  return lanes


def publish(lane, root, segment_ticks):
  source, episode = lane.source, lane.queue.episode
  path = root / "recordings" / str(source["id"])
  path.mkdir(parents=True)
  actor, teacher, events = stacks(lane.rows), stacks(lane.labels), stacks(lane.events)
  states = np.stack(lane.states)
  actor |= {
    "body_state": states,
    "body_state_ns": np.arange(len(states), dtype=np.int64) * TICKS_NS,
    "received_target_stamp_ns": episode.stamp_ns,
    "received_target_available_ns": episode.available_ns,
    "received_targets": episode.poses,
  }
  with np.load(source["input"], allow_pickle=False) as stimulus:
    actor |= {
      "original_targets": stimulus["original_poses"],
      "original_target_stamp_ns": stimulus["original_target_stamp_ns"],
      "original_target_available_ns": stimulus["original_target_available_ns"],
    }
  actor |= source_clock_errors(actor, episode.origin_ns)
  shared = {
    "source_sha256": np.asarray(source["source_sha256"]),
    "input_sha256": np.asarray(source["input_sha256"]),
    "target_origin_ns": np.asarray(episode.origin_ns),
    "split": np.asarray("train"),
    "joint_names": np.asarray(JOINT_NAMES),
  }
  counts, sources_count = Counter(), Counter()
  n = len(lane.rows)
  if n:
    committed = actor["shadow_receipt_committed"]
    if lane.runner.raw_history:
      # Save the failed row in the raw files, never expose it to optimization.
      committed = (
        committed & np.isfinite(states[1:]).all(1) & ~actor["nonfinite_output"]
      )
      if not committed[:-1].all():
        raise ValueError("A failed decision cannot precede a later visit")
    for key in ("action_mask", "ik_mask", "elbow_mask"):
      teacher[key] &= committed[:, None]
    if committed.all():
      verify_trajectory_clocks(actor | shared, teacher | shared)
      np.testing.assert_array_equal(teacher["teacher_query_q_state"], states[:-1, AXES])
      np.testing.assert_array_equal(
        teacher["teacher_query_v_state"],
        states[:-1, BODY_AXES + AXES],
      )
    eligible = teacher["action_mask"].any(1) | teacher["ik_mask"].any(1)
    if np.any(eligible & (actor["owner"] != "student")):
      raise ValueError(
        "Teacher recovery frames entered independent Student supervision"
      )
    sources_count.update(actor["applied_owner"])
    counts.update(
      {
        "visits": n,
        "supervised_ticks": int(eligible.sum()),
        "action_ticks": int(teacher["action_mask"].any(1).sum()),
        "action_axes": int(teacher["action_mask"].sum()),
        "action_axes_without_compatible_current_ik": int(
          teacher["action_mask"][teacher["teacher_branch_result"] != "compatible"].sum()
        ),
        "raw_native_ik_axes": int(teacher["teacher_ik_mask"].sum()),
        "compatible_ik_axes": int(teacher["ik_mask"].sum()),
        "elbow_elements": int(teacher["elbow_mask"].sum()),
        "raw_reference_nodes": int(teacher["teacher_reference_mask"].sum()),
        "compatible_reference_nodes": int(teacher["reference_mask"].sum()),
        "compatible_validity_elements": int(teacher["validity_mask"].sum()),
        "executed_recovery_axes": int(teacher["executed_teacher_recovery_mask"].sum()),
        "takeovers": lane.control.takeovers,
        "handbacks": lane.control.handbacks,
        "quick_retakes": lane.control.retakes,
      }
    )
  prefix = int(committed.sum()) if n else 0
  files = {}
  for name, arrays in (("student", actor), ("teacher", teacher), ("ik_events", events)):
    file = path / f"{name}.npz"
    with file.open("xb") as handle:
      np.savez_compressed(handle, **arrays, **shared)
    files[name] = {
      "path": str(file.relative_to(root)),
      "sha256": digest(file),
      "bytes": file.stat().st_size,
    }
  segments = [
    {"start": i, "stop": min(i + segment_ticks, n), "physical_reset": i == 0}
    for i in range(0, n, segment_ticks)
  ]
  entry = {
    "source": source,
    "files": files,
    "expected_ticks": lane.ticks,
    "executed_ticks": n,
    "complete_stimulus": n == lane.ticks and lane.failure is None,
    "failure": lane.failure,
    "verified_prefix_ticks": prefix,
    "raw_history": lane.runner.raw_history,
    "logical_segments": segments,
    "counts": counts,
    "applied_ownership": sources_count,
    "compatibility": dict(Counter(teacher.get("teacher_branch_result", ()))),
    "transitions": [
      {
        "decision_ns": r["decision_ns"],
        "from": r["owner"],
        "to": r["next_owner"],
        "reason": r["ownership_trigger"],
      }
      for r in lane.rows
      if r["ownership_trigger"]
    ],
  }
  write_json(path / "recording.json", entry)
  return entry


def run(args):
  recipe, records, plan, _, original = previous(args.prior)
  config = yaml.safe_load(args.config.read_text())
  rules = CaptureRules(**config["capture"])
  budget = config["sampling"]
  if args.additional_weights:
    additions = read(args.additional_weights)
    if records.keys() & additions.keys():
      raise ValueError("Cannot replace a frozen checkpoint record")
    records.update(additions)
  if args.train_plan:
    if not args.parent:
      raise ValueError("A prepared Train plan requires an approved parent")
    candidates, membership = planned_sources(args.prior, args.train_plan)
  else:
    candidates, membership = sources(args.prior, budget["seed"])
  if args.parent:
    approved = read(args.parent)
    if not approved["freeze_passed"] or approved["executor_sha256"] != digest(
      args.executor
    ):
      raise ValueError("Corrected executor and parent require a passed E3 freeze")
    model, mechanism_name = approved["parent"], approved["mechanism"]
    if args.pilot_ids:
      raise ValueError("An engineering pilot cannot feed formal supervision")
  else:
    model, mechanism_name = args.pilot_model, args.pilot_mechanism
    if not args.pilot_ids or not model or not mechanism_name:
      raise ValueError("A pilot requires explicit Train IDs, checkpoint and mechanism")
    index = {row["id"]: row for row in candidates}
    candidates = [index[id_] for id_ in args.pilot_ids]
  if args.parent and args.pilot_ticks:
    raise ValueError("Formal capture always uses complete recordings")
  checkpoint = records[model]
  if args.parent and (
    approved["parent_sha256"] != checkpoint["sha256"]
    or approved["profiles_sha256"] != digest(args.profiles)
  ):
    raise ValueError("Parent or execution profiles differ from E3 freeze")
  if digest(Path(checkpoint["path"])) != checkpoint["sha256"]:
    raise ValueError("The selected checkpoint changed")
  mechanism = ExecutionMechanism.load(args.profiles, mechanism_name)
  if not mechanism.stopping_constraints or (
    not mechanism.raw_history and mechanism.projection is None
  ):
    raise ValueError("Capture requires both validated execution safeguards")
  teacher = original.with_name("libmz2603_distillation_native.so")
  angle_path = Path(recipe["arm_angles"])
  policy = load_policy(Path(checkpoint["path"]), args.policy_device, test_only=False)
  bounds = DetachmentRule.from_config()
  frozen = {
    "contract": CAPTURE_CONTRACT,
    "split": "train",
    "pilot": args.parent is None,
    "parent_selection_sha256": digest(args.parent) if args.parent else None,
    "parent": checkpoint | {"name": model},
    "mechanism": asdict(mechanism),
    "profiles_sha256": digest(args.profiles),
    "capture_config_sha256": digest(args.config),
    "train_membership": membership,
    "ordered_source_candidates": [row["id"] for row in candidates],
    "teacher": {
      "path": str(teacher),
      "sha256": digest(teacher),
      "frozen": plan["assets"],
    },
    "executor": {"path": str(args.executor), "sha256": digest(args.executor)},
    "arm_angles": {"path": str(angle_path), "sha256": digest(angle_path)},
    "control_period_ns": TICKS_NS,
    "physics_step_ns": 1_000_000,
    "physics_device": args.device,
    "policy_device": args.policy_device,
    "batch_size": args.batch_size,
    "teacher_workers": args.teacher_workers,
    "optimizer_updates": 0,
  }
  args.out.mkdir(parents=True, exist_ok=False)
  write_json(args.out / "PROTOCOL.json", frozen)
  entries, counts = [], Counter()
  for i in range(0, len(candidates), args.batch_size):
    group = candidates[i : i + args.batch_size]
    for row in group:
      if (
        digest(Path(row["input"])) != row["input_sha256"]
        or tree_digest(Path(row["source"])) != row["source_sha256"]
      ):
        raise ValueError(f"Train stimulus fingerprint changed on {row['id']}")
    lanes = run_batch(
      args, group, policy, teacher, angle_path, mechanism, rules, bounds
    )
    for lane in lanes:
      entry = publish(lane, args.out, budget["logical_segment_ticks"])
      # The original D6 contract admits only complete recordings.
      retainable = entry["complete_stimulus"] or (
        mechanism.raw_history
        and entry["verified_prefix_ticks"] > 0
        and entry["counts"]["supervised_ticks"] > 0
      )
      within_budget = (
        not args.parent
        or counts["supervised_ticks"] + entry["counts"]["supervised_ticks"]
        <= budget["maximum_supervised_ticks"]
      )
      entry["train_retained"] = retainable and within_budget and bool(args.parent)
      entries.append(entry)
      if retainable and within_budget:
        counts.update(entry["counts"])
      print(
        f"Train {lane.source['id']}: {entry['counts']} {entry['failure'] or ''}",
        flush=True,
      )
    manifest = frozen | {
      "recordings": entries,
      "retained": counts,
      "supervised_minutes": counts["supervised_ticks"] / 12000,
      "train_ready": bool(args.parent)
      and (
        budget["minimum_supervised_ticks"]
        <= counts["supervised_ticks"]
        <= budget["maximum_supervised_ticks"]
      ),
      "reference_and_validity_supervision": "masked pending compatible spline history",
    }
    write_json(args.out / "manifest.json", manifest)
    if args.parent and counts["supervised_ticks"] >= budget["minimum_supervised_ticks"]:
      break
  if args.parent and not manifest["train_ready"]:
    raise ValueError("Fresh capture did not meet the frozen supervision budget")
  if digest(Path(checkpoint["path"])) != checkpoint["sha256"]:
    raise ValueError("Parent checkpoint changed during capture")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("out", "prior", "executor"):
    parser.add_argument(f"--{key}", required=True, type=Path)
  parser.add_argument("--config", default=CONFIG_PATH, type=Path)
  parser.add_argument("--profiles", default=PROFILES, type=Path)
  parser.add_argument("--parent", type=Path)
  parser.add_argument("--additional-weights", type=Path)
  parser.add_argument("--train-plan", type=Path)
  parser.add_argument("--pilot-model")
  parser.add_argument("--pilot-mechanism")
  parser.add_argument("--pilot-ids", type=int, nargs="+")
  parser.add_argument("--pilot-ticks", type=int)
  parser.add_argument("--batch-size", default=8, type=int)
  parser.add_argument("--teacher-workers", default=6, type=int)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--policy-device", default="cuda:0")
  args = parser.parse_args()
  if min(args.batch_size, args.teacher_workers, args.pilot_ticks or 1) < 1:
    parser.error("Positive batch and worker counts are required")
  run(args)


if __name__ == "__main__":
  main()
