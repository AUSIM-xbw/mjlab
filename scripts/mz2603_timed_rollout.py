"""Independent 200 Hz mjlab closed loops. Teacher queries exist only on Train."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, read_feedback
from mz2603_teacher_acceptance import CONFIG, TAIL_NS, initial_conditions

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt, NativeController
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import (
  SameVisitedTeacher,
  admitted_ik,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, TICKS_NS, ArrivalQueue
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.host import (
  BatchInference,
  StaticInference,
  TimedRunner,
)
from mjlab.tasks.mz2603_distillation.unified.timed.model import (
  Config,
  create,
  load,
  save,
)

DT = TICKS_NS
IK = CONFIG / "analytic_ik_service_node.yaml"
CFG = CONFIG / "controller.yaml"
DEVICE = "cuda:0"


class Lane:
  def __init__(
    self, stack, info, entry, episode, out, bounds, angles, state, dagger, limit
  ):
    self.entry = entry
    self.out = out / str(entry["id"])
    self.out.mkdir()
    self.queue = ArrivalQueue(episode)
    self.bounds = bounds
    self.receipt: ExecutionReceipt | None = None
    executor = stack.enter_context(
      NativeAccelerationExecutor(
        Path(info["executor"]["path"]),
        CFG,
        ASSET_URDF,
        effective_limits=np.column_stack((bounds.lower, bounds.upper)),
        recovery_limit_rad=0.030,
      )
    )
    self.host = TimedRunner(executor, angles, state)
    self.seed = self.host.q.copy()
    self.oracle = None
    if dagger:
      self.oracle = SameVisitedTeacher(
        stack.enter_context(
          NativeController(
            Path(info["native"]["path"]),
            IK,
            CFG,
            ASSET_URDF,
            origin_ns=episode.origin_ns,
          )
        )
      )
    ticks = (
      max(episode.available_ns[-1], episode.stamp_ns.max() + TAIL_NS) + DT - 1
    ) // DT
    if "ticks" in entry and entry["ticks"] != ticks:
      raise ValueError("Replaying an altered input")
    self.n = int(ticks if not limit else min(ticks, limit))
    self.state = np.empty((self.n + 1, len(state)), state.dtype)
    self.state[0] = state
    self.log = {}
    self.bad = np.zeros(16, dtype=int)
    self.failed = None

  def record(self, i, **arrays):
    for name, value in arrays.items():
      if name not in self.log:
        a = np.asarray(value)
        self.log[name] = np.empty((self.n, *a.shape), a.dtype)
      self.log[name][i] = value

  def prepare(self, i):
    events = self.queue.advance(i * DT)
    x = self.state[i]
    obs = self.host.observe(i * DT, x, events)
    assert self.host.pending is not None
    _, frame, _ = self.host.pending
    event = frame.event
    self.record(
      i,
      observation=obs,
      ik_reseed=frame.reseed,
      target_index=-1 if event is None else event.index,
      target_arrival_ns=-1 if event is None else event.available_ns,
      target_stamp_ns=-1 if event is None else event.stamp_ns,
      guard_reason=np.array(frame.guard_reason, dtype="S40"),
    )
    if self.oracle is not None:
      tick = self.oracle.observe(i * DT, x, events, self.seed)
      ik, e, admitted = admitted_ik(frame, tick, self.host.history)
      self.record(
        i,
        teacher_a=tick.acceleration,
        teacher_q=tick.position_start,
        teacher_v=tick.velocity_start,
        teacher_previous_a=tick.previous_acceleration,
        teacher_status=tick.status,
        teacher_ik=ik,
        teacher_elbow=e,
        teacher_admitted=admitted,
        teacher_ref_count=tick.reference_count,
        teacher_time_ns=tick.start_ns,
      )
    return obs

  def act(self, i, prediction):
    self.prediction = prediction
    self.step = self.host.apply(prediction)
    self.receipt = self.step.receipt
    r = self.executed()
    self.record(
      i,
      raw_acceleration=prediction.acceleration,
      selected_acceleration=self.step.selected_acceleration,
      applied_acceleration=r.acceleration,
      command_endpoint_ns=r.endpoint_ns,
      sequence=r.sequence,
      body_cmd=np.stack((r.position, r.velocity, r.effort), axis=-1),
      constraint_flags=self.step.constraint_flags,
      ik_q=prediction.ik,
      ik_elbow=prediction.elbow,
      ik_admitted=self.step.ik_admitted,
      reference_q=prediction.q_ref,
      reference_v=prediction.v_ref,
      probability=prediction.probability,
      mode=np.array(self.step.mode, dtype="S12"),
      tracking=(prediction.ready > 0.5) & (self.step.mode == "tracking"),
    )

  def executed(self) -> ExecutionReceipt:
    if self.receipt is None:
      raise RuntimeError("Missing execution receipt")
    return self.receipt

  def finish(self, i, x, ended, contact):
    self.state[i + 1] = x
    r = self.executed()
    if self.oracle:
      self.oracle.commit(r)
    self.record(i, penetration_mm=contact)
    self.bad = np.where(
      self.bounds.axis_mask(r.position, r.velocity, x[AXES]), self.bad + 1, 0
    )
    if np.any(self.bad >= self.bounds.sustained_ticks):
      self.failed = "sustained severe detachment"
    if ended or not np.isfinite(x).all():
      self.failed = "physics terminated or nonfinite"
    if self.failed or i == self.n - 1:
      n = i + 1
      f = self.out / "waveform.npz"
      np.savez(
        f,
        body_state=self.state[: n + 1],
        body_state_ns=np.arange(n + 1) * DT,
        decision_ns=np.arange(n) * DT,
        **{k: v[:n] for k, v in self.log.items()},
      )
      dump(
        self.out / "done.json",
        dict(
          id=self.entry["id"],
          input_sha256=self.entry["sha256"],
          sha256=sha(f),
          expected=self.n,
          ticks=n,
          failure=self.failed,
        ),
      )
      self.log.clear()
      print("saved", self.out.parent.name, self.entry["id"], n, self.failed, flush=True)


def cohort(study, info, args):
  if args.cohort == "train":
    sources = read(study / "stimuli/dagger.json")
    validation = {r["source_sha256"] for rows in info["cohorts"].values() for r in rows}
    if any(x["split"] != "train" or x["source_sha256"] in validation for x in sources):
      raise ValueError("Forbidden input to DAgger")
  else:
    sources = info["cohorts"][args.cohort]
    if any("validation" not in Path(r["input"]).parts for r in sources):
      raise ValueError("Unexpected evaluation paths")
  if args.ids:
    sources = [r for r in sources if r["id"] in args.ids]
    if len(sources) != len(args.ids):
      raise ValueError("Incomplete requested cohort")
  for row in sources:
    if sha(row["input"]) != row["sha256"]:
      raise ValueError("Stimulus changed")
  return sources


def prepare_models(study, info, requested, static=None):
  for tag in requested:
    file = study / "models" / (tag + ".pt")
    if tag in ("spline", "geometric") and not file.exists():
      torch.manual_seed(26031215)
      file.parent.mkdir(exist_ok=True)
      use = tag == "geometric"
      model = create(
        info["model"]["path"], Config(reference="spline", increment=use, geometry=use)
      )
      save(model, file, stage="zero", parent=info["model"]["sha256"], updates=0)
    yield tag, file, StaticInference(static, file) if static else load(file, DEVICE)


@torch.inference_mode()
def evaluate(args):
  torch.set_num_threads(1)
  study = args.study.resolve()
  info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
  for path, checksum in info["assets"].items():
    if sha(path) != checksum:
      raise RuntimeError(f"Asset changed {path}")
  for key in ("model", "angles", "executor") + (
    ("native",) if args.cohort == "train" else ()
  ):
    if sha(info[key]["path"]) != info[key]["sha256"]:
      raise ValueError(key)
  rows = cohort(study, info, args)
  dest = study / "rollouts" / args.run / args.cohort
  dest.mkdir(parents=True, exist_ok=False)
  if args.static and (args.cohort == "train" or len(args.models) != 1):
    raise ValueError("Static replay requires exactly one Validation model")
  models = list(prepare_models(study, info, args.models, args.static))
  episodes = [read_episode(Path(row["input"])) for row in rows] * len(models)
  q0, v0, _ = initial_conditions(episodes)
  bounds = DetachmentRule.from_config()
  width = len(rows)
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(make_mz2603_distillation_env_cfg(q0, v0), device=DEVICE)
    stack.callback(env.close)
    if (env.step_dt, env.physics_dt) != (0.005, 0.001):
      raise ValueError("Incorrect step sizes")
    action = env.action_manager.get_term("joint_acceleration")
    assert isinstance(action, JointAcceleration)
    angles = stack.enter_context(MeasuredArmAngles(Path(info["angles"]["path"]), IK))
    feedback = read_feedback(env.reset()[0])
    lanes = []
    runners = []
    for tag, file, model in models:
      out = dest / tag
      out.mkdir()
      dump(
        out / "protocol.json",
        dict(
          inputs=rows,
          checkpoint=str(file),
          onnx_sha256=model.hash if args.static else None,
          sha256=sha(file),
          teacher_queries=args.cohort == "train",
          split=args.cohort,
          limit=args.limit,
          control_ns=DT,
          physics_ns=1000000,
          batch=len(episodes),
          device=torch.cuda.get_device_name(0),
          torch=torch.__version__,
          runner=sha(__file__),
          implementation={
            f.name: sha(f)
            for f in Path("src/mjlab/tasks/mz2603_distillation/unified/timed").glob(
              "*.py"
            )
          },
        ),
      )
      runners.append(model if args.static else BatchInference(model, width))
      for row in rows:
        j = len(lanes)
        lanes.append(
          Lane(
            stack,
            info,
            row,
            episodes[j],
            out,
            bounds,
            angles,
            feedback[j],
            args.cohort == "train",
            args.limit,
          )
        )
    end = max(w.n for w in lanes)
    t0 = monotonic()
    for i in range(end):
      active = []
      for j, runner in enumerate(runners):
        ids = [
          k
          for k in range(j * width, (j + 1) * width)
          if i < lanes[k].n and not lanes[k].failed
        ]
        if ids:
          outputs = runner(np.stack([lanes[k].prepare(i) for k in ids]))
          for k, y in zip(ids, outputs, strict=True):
            lanes[k].act(i, y)
          active.extend(ids)
      if not active:
        break
      receipts = [w.executed() for w in lanes]
      action.queue_receipts(receipts)
      obs, _, done, timeout, _ = env.step(
        torch.as_tensor(np.stack([r.acceleration for r in receipts]), device=DEVICE)
      )
      feedback = read_feedback(obs)
      ended = (done | timeout).cpu().numpy()
      penetration = (-env.scene["self_collision"].data.dist_history).clamp_min(
        0
      ).flatten(1).amax(1).cpu().numpy() * 1000
      for k in active:
        lanes[k].finish(i, feedback[k], ended[k], penetration[k])
      if i in (0, 49) or (i + 1) % 500 == 0 or i + 1 == end:
        print("tick", i + 1, end, len(active), round(monotonic() - t0, 2), flush=True)
  failures = {str(w.out): w.failed for w in lanes if w.failed}
  dump(dest / "result.json", dict(failures=failures, episodes=len(lanes)))
  if failures:
    raise RuntimeError(str(failures))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("cohort", choices=("new", "fixed", "train"))
  parser.add_argument("run")
  parser.add_argument("models", nargs="+")
  parser.add_argument("--ids", type=int, nargs="+")
  parser.add_argument("--limit", type=int)
  parser.add_argument(
    "--static", type=Path, help="Verified export directory for CPU inference"
  )
  evaluate(parser.parse_args())
