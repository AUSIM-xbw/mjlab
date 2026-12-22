"""Frozen synthetic inputs and independent MZ2603 physics lanes."""

import hashlib
import os
import platform
from contextlib import ExitStack
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from mz2603_candidate import verify_binding
from mz2603_mlp_collect import Physics
from mz2603_mlp_run import audit
from mz2603_rl_pairs import Group, actor_for
from mz2603_rl_phase0 import metadata, session

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator
from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  FRAME_BODIES,
  JOINT_NAMES,
)
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.teacher import teacher_files
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.b0 import recipe
from mjlab.tasks.mz2603_teleop.commands import REPO, TAIL_NS, checked, h50_root
from mjlab.tasks.mz2603_teleop.posture import shoulder_centers
from mjlab.tasks.mz2603_teleop.standard_motion.cases import (
  Geometry,
  controller_names,
  motions,
)
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import SOURCE, load_synthetic

INFERENCE_BATCH = 25
PACKAGE = REPO / "src/mjlab/tasks/mz2603_teleop"
CONFIG = PACKAGE / "standard_motion/thresholds.json"
POLICY_RECIPE = REPO / "reports/mz2603_buffer68_20261214/policies/recipe.json"
TEACHER = REPO / "reports/mz2603_teacher_a1_union_20261215/release/manifest.json"
MIRROR = REPO / "reports/mz2603_mirror68_20261214/training/Mirror/config.json"


def models(candidate=None):
  if candidate:
    return {
      "H50": h50_root() / "release/selected.pt",
      candidate["name"]: checked(candidate["path"], candidate["sha256"]),
    }
  home = Path(os.getenv("MZ2603_LAB_HOME", Path.home() / "mjlab_mz2603"))
  mirror = home / "artifacts/mz2603_mirror68_20261214/training/Mirror/step-0288.pt"
  return dict(
    H50=h50_root() / "release/selected.pt",
    Mirror_288=Path(os.getenv("MZ2603_MIRROR_288", mirror)),
  )


def identities(candidate=None):
  baseline, release, info = read(POLICY_RECIPE), read(TEACHER), metadata()
  if (
    info["assets"] != profile.expected(baseline["assets"])
    or info["target_pose_buffer"] != "target-history-v2"
  ):
    raise ValueError("Policy host, controller or H50 asset mismatch")
  paths = models(candidate)
  if not candidate:
    checked(paths["Mirror_288"], baseline["models"]["Mirror_288"]["sha256"])
  files = teacher_files()
  if files.provenance["ik_source_commit"] != release["ik_commit"]:
    raise ValueError("A1 revision mismatch")
  for path in (files.native, files.ik, files.controller, files.executor, files.urdf):
    checked(path, profile.expected(release["files"])[path.name])
  return dict(
    **({"candidate": candidate} if candidate else {}),
    teacher=files.provenance,
    assets=info["assets"],
    models={"A1": sha(files.native), **{k: sha(p) for k, p in paths.items()}},
    target_pose_buffer=info["target_pose_buffer"],
    references={
      str(p.relative_to(REPO)): sha(p)
      for p in (
        (POLICY_RECIPE, TEACHER) if candidate else (POLICY_RECIPE, TEACHER, MIRROR)
      )
    },
  )


def package_version(name):
  try:
    return version(name)
  except PackageNotFoundError:
    module = import_module(name.replace("-", "_"))
    return getattr(module, "__version__", "module-sha256-" + sha(module.__file__))


def generate(root, case=None, candidate=None):
  ids = identities(candidate)
  if (root / "manifest.json").exists():
    raise FileExistsError("Generate into a fresh directory")
  (root / "inputs").mkdir(parents=True, exist_ok=False)
  g = Geometry()
  cases = []
  for spec, q, p, w in motions(g):
    name = spec["id"]
    if case and name != case:
      continue
    print("FK", name, flush=True)
    proof = g.verify(g.neutral, p, w)
    if name.startswith("S07"):
      try:
        g.verify(g.neutral, p, np.tile(g.neutral[:2], (len(p), 1)))
      except ValueError:
        proof["fixed_waist_solution_found"] = False
      else:
        proof["fixed_waist_solution_found"] = True
    margin = np.minimum(q[AXES] - g.lim.lower.numpy(), g.lim.upper.numpy() - q[AXES])
    if margin.min() < 0:
      raise ValueError("Reset outside command limits")
    f = root / "inputs" / (name + ".npz")
    stamp = np.arange(len(p), dtype=np.int64) * CONTROL_NS
    np.savez(
      f, stamp_ns=stamp, available_ns=stamp, poses=p, q0=q, v0=g.zero, source=SOURCE
    )
    ep = load_synthetic(f)
    count = len(stamp) - 1 + TAIL_NS // CONTROL_NS
    first = g.fk(ep.q0)
    cases.append(
      dict(
        spec,
        split="synthetic",
        input=str(f.relative_to(root)),
        input_sha256=sha(f),
        samples=len(stamp),
        ticks=count,
        tail=[len(p) - 1, count],
        q0=q.tolist(),
        v0=g.zero.tolist(),
        start_pose=p[0, :2].tolist(),
        initial_error_mm=(
          1000 * np.linalg.norm(first[:2, :3] - p[0, :2, :3], axis=1)
        ).tolist(),
        min_xyz=p[:, :2, :3].min(0).tolist(),
        max_xyz=p[:, :2, :3].max(0).tolist(),
        feasibility=proof,
      )
    )
  if not cases:
    raise ValueError(f"Unknown synthetic case {case}")
  dump(root / "b0_recipe.json", recipe())
  dump(root / "thresholds.json", read(CONFIG))
  sources = [
    Path(__file__),
    PACKAGE / "commands.py",
    PACKAGE / "posture.py",
    REPO / "scripts/mz2603_candidate.py",
    PACKAGE / "rewards.py",
    PACKAGE / "vecenv.py",
    PACKAGE / "native.py",
    PACKAGE / "runner.py",
    PACKAGE / "standard_motion/thresholds.json",
    REPO / "scripts/mz2603_mlp_collect.py",
    REPO / "scripts/mz2603_rl_phase0.py",
    REPO / "scripts/mz2603_rl_pairs.py",
    REPO / "scripts/mz2603_rl.sh",
    PACKAGE / "b0.py",
    PACKAGE / "standard_motion/cases.py",
    PACKAGE / "standard_motion/inputs.py",
    REPO / "scripts/mz2603_rl_train.py",
    REPO / "configs/mz2603_dagger.yaml",
  ]
  obj = dict(
    version=1,
    source=SOURCE,
    seed=42,
    base_commit="72df24886256ea4bbbc6febdf95e6e68c007e41f",
    source_sha256={str(p.relative_to(REPO)): sha(p) for p in sources},
    environment=dict(
      python=platform.python_version(),
      arch=platform.machine(),
      gpu=torch.cuda.get_device_name(),
      packages={
        k: package_version(k)
        for k in ("mujoco", "mujoco-warp", "numpy", "scipy", "rsl-rl-lib", "torch")
      },
    ),
    config_sha256={k: sha(root / k) for k in ("thresholds.json", "b0_recipe.json")},
    controllers=ids,
    axis_order=JOINT_NAMES,
    frames=FRAME_BODIES,
    pose="base_link xyz m xyzw",
    velocity_rad_s=g.lim.vmax.tolist(),
    acceleration_rad_s2=g.lim.amax.tolist(),
    q_lower_rad=g.lim.lower.tolist(),
    q_upper_rad=g.lim.upper.tolist(),
    physics_ns=1000000,
    control_ns=CONTROL_NS,
    teacher_playback_ms=25,
    preview_ms=15,
    training=False,
    test_opened=False,
    dr=False,
    policy_teacher_calls=0,
    inference_batch_per_actor=INFERENCE_BATCH,
    window_semantics="source ticks [a,b] for poses, transitions (a,b], tail excluded from motion and B0",
    expected=len(cases) * 3,
    cases=cases,
  )
  dump(root / "manifest.json", obj)
  (root / "manifest.sha256").write_text(
    sha(root / "manifest.json") + "  manifest.json\n"
  )
  return obj


def frozen(root):
  obj = read(
    checked(root / "manifest.json", (root / "manifest.sha256").read_text().split()[0])
  )
  for name, digest in obj["config_sha256"].items():
    checked(root / name, digest)
  if recipe() != read(root / "b0_recipe.json"):
    raise ValueError("Scoring recipe changed")
  for r in obj["cases"]:
    checked(root / r["input"], r["input_sha256"])
  return obj


def write_wave(dest, row, tag, model_hash, data, reason=None):
  path = dest / tag / (row["id"] + ".npz")
  path.parent.mkdir(exist_ok=True, parents=True)
  if path.exists():
    raise FileExistsError(path)
  n = len(data["receipt"])
  if len(data["body_state"]) != n + 1:
    raise ValueError("Expected T+1 feedback frames")
  if not reason and n != row["ticks"]:
    reason = "short run"
  first = data["body_state"][0]
  np.testing.assert_allclose(first[:38], np.r_[row["q0"], row["v0"]], atol=1e-6)
  np.savez(
    path,
    decision_ns=np.arange(n) * CONTROL_NS,
    body_state_ns=np.arange(n + 1) * CONTROL_NS,
    **data,
  )
  info = dict(
    id=row["id"],
    model=tag,
    input_sha256=row["input_sha256"],
    model_sha256=model_hash,
    ticks=n,
    complete=reason is None,
    failure=reason,
    sha256=sha(path),
    first_feedback_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
  )
  dump(path.with_suffix(".json"), info)
  print(row["id"], tag, n, reason or "complete", flush=True)


def shoulder_reader(sim):
  robot = sim.env.scene["robot"]
  names = ["base_link", "Larm02_Link", "Rarm02_Link"]
  ids, found = robot.find_bodies(names, preserve_order=True)
  if names != found:
    raise ValueError("Missing shoulder frames")
  idx = torch.as_tensor(ids, device=sim.env.device)

  def centers():
    poses = robot.data.body_link_pose_w.index_select(1, idx)
    return shoulder_centers(poses.cpu().numpy())

  return centers


def efforts(sim):
  model = sim.env.sim.mj_model
  yaw = model.actuator("robot/motor_Waist1_Joint")
  if yaw.gear[0] != 1:
    raise ValueError("Unexpected yaw transmission")
  waist = next(
    a for a in sim.env.scene["robot"].actuators if isinstance(a, ParallelWaistActuator)
  )

  def read_motor():
    force = sim.env.sim.data.actuator_force
    return (
      torch.cat(
        (
          force[:, yaw.id : yaw.id + 1],
          waist.structural_motor_effort,
          force[:, waist.global_actuator_ids],
        ),
        dim=1,
      )
      .cpu()
      .numpy()
    )

  return read_motor


def teacher_step(context, k, state):
  teacher, executor, buffer = context
  now = k * CONTROL_NS
  tick = teacher.teacher_tick(now, state[:19], state[19:38], buffer.advance(now))
  tracking = tick.status == 1
  if np.any(
    tracking
    & ((tick.reference_time_ns != now - 25000000) | (tick.period_ns != CONTROL_NS))
  ):
    raise ValueError("A1 playback/period mismatch")
  cmd = executor.execute(tick, tick.acceleration)
  teacher.commit(cmd)
  return tick, np.stack((cmd.position, cmd.velocity, cmd.effort, cmd.acceleration))


@torch.inference_mode()
def teacher_replay(rows, dest, hashes, revision="A1"):
  # Keep f64 TeacherTick.acceleration, including hold and brake samples.
  eps = [load_synthetic(checked(r["input"], r["input_sha256"])) for r in rows]
  files = teacher_files(revision=revision)
  rule = DetachmentRule.from_config()
  with ExitStack() as stack:
    sim = Physics(stack, eps)
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    contexts = [
      (*stack.enter_context(files.open(origin_ns=e.origin_ns)), e.buffer()) for e in eps
    ]
    logs = [
      dict(
        body_state=[s.copy()],
        receipt=[],
        raw_acceleration=[],
        status=[],
        position_start=[],
        velocity_start=[],
        previous_acceleration=[],
        contact=[],
        waist_effort_nm=[],
        shoulders=[],
        failed=[],
        ik_stamp=[],
        ik_result=[],
        ik_admitted=[],
        ik_q=[],
        ik_reason=[],
      )
      for s in sim.state
    ]
    commands = np.zeros((len(rows), 4, 16))
    commands[:, 0] = sim.state[:, AXES]
    live = set(range(len(rows)))
    detached = np.zeros((len(rows), 16), int)

    def finish(j, reason):
      live.remove(j)
      write_wave(
        dest,
        rows[j],
        revision,
        hashes[revision],
        {k: np.asarray(v) for k, v in logs[j].items()},
        reason,
      )

    for k in range(max(r["ticks"] for r in rows)):
      for j in sorted(live):
        log = logs[j]
        try:
          tick, commands[j] = teacher_step(contexts[j], k, sim.state[j])
        except (ValueError, RuntimeError) as exc:
          finish(j, str(exc))
          continue
        log["raw_acceleration"].append(tick.acceleration)
        for name in (
          "status",
          "position_start",
          "velocity_start",
          "previous_acceleration",
        ):
          log[name].append(getattr(tick, name))
        for ev in tick.ik_events:
          if ev.stamp_ns != k * CONTROL_NS:
            raise ValueError("Unexpected A1 stamp")
          for field, val in zip(
            ("stamp", "result", "admitted", "q", "reason"),
            (ev.stamp_ns, ev.result, ev.admitted, ev.position, ev.reason),
            strict=True,
          ):
            log["ik_" + field].append(val)
      if not live:
        break
      try:
        state, contact, done = sim.advance(commands)
        tau = motor()
        shoulders = centers()
      except (RuntimeError, ValueError, FloatingPointError) as exc:
        for j in sorted(live):
          finish(j, f"physics batch aborted at tick {k}: {exc}")
        break
      detached = (detached + 1) * rule.axis_mask(
        commands[:, 0], commands[:, 1], state[:, AXES]
      )
      for j in sorted(live):
        log = logs[j]
        log["receipt"].append(commands[j].copy())
        log["body_state"].append(state[j].copy())
        log["contact"].append(contact[j])
        log["waist_effort_nm"].append(tau[j].copy())
        log["shoulders"].append(shoulders[j].copy())
        log["failed"].append(
          bool(done[j] or (detached[j] >= rule.sustained_ticks).any())
        )
        if done[j]:
          finish(j, "physics terminated or nonfinite")
        elif k + 1 == rows[j]["ticks"]:
          if len(log["ik_stamp"]) != rows[j]["samples"]:
            raise ValueError("Incomplete A1 input delivery")
          finish(j, "sustained detachment" if any(log["failed"]) else None)
      if (k + 1) % 500 == 0:
        print(revision, k + 1, len(live), flush=True)


def actor_digest(actor):
  h = hashlib.sha256()
  for key, value in actor.state_dict().items():
    h.update(key.encode())
    h.update(value.detach().cpu().numpy().tobytes())
  return h.hexdigest()


def policy_replay(rows, dest, hashes, manifest):
  names = controller_names(manifest)
  candidate = manifest["controllers"].get("candidate")
  lanes = rows * 2
  n = len(rows)
  with session(len(lanes), lanes) as (env, runner, proof), torch.inference_mode():
    base = runner.get_inference_policy()
    actors = [actor_for(base, None), actor_for(base, models(candidate)[names[2]])]
    proof["mlp_before"] = [actor_digest(a.mlp) for a in actors]
    proof["inference_before"] = [actor_digest(actor) for actor in actors]
    # The same FP32 network may use different GEMM kernels for a singleton.
    # Duplicate observations only inside inference, never simulate extra cases.
    if n not in (1, INFERENCE_BATCH):
      raise ValueError("Expected the frozen suite or one synthetic case")
    policy = Group(actors, INFERENCE_BATCH)
    obs = env.get_observations()
    fields = (
      "receipt",
      "host",
      "contact",
      "waist_effort_nm",
      "failed",
      "flags",
      "request",
    )
    logs = [
      dict(
        body_state=[s.copy()],
        shoulders=[],
        pre=[],
        raw_acceleration=[],
        **{f: [] for f in fields},
      )
      for s in env.state
    ]
    live = set(range(len(lanes)))

    def finish(j, reason):
      live.remove(j)
      tag = names[1 + j // n]
      data = {f: np.asarray(v) for f, v in logs[j].items()}
      data["selected_acceleration"] = data.pop("request")
      data["constraint_flags"] = data.pop("flags")
      if not reason:
        audit(data["body_state"], data["receipt"], data["pre"].astype(np.float32))
      write_wave(dest, lanes[j], tag, hashes[tag], data, reason)

    for k in range(max(r["ticks"] for r in rows)):
      if n == 1:
        features = obs["actor"].repeat_interleave(INFERENCE_BATCH, dim=0)
        a = policy({"actor": features})[::INFERENCE_BATCH].contiguous()
      else:
        a = policy(obs)
      raw = a.cpu().numpy().copy()
      prev = env.receipt[:, [0, 1, 3]].reshape(len(lanes), 48).copy()
      try:
        obs, _, done, extra = env.step(a)
      except (RuntimeError, ValueError, FloatingPointError) as exc:
        # No post-state was returned. Never manufacture a final transition.
        for j in sorted(live):
          finish(j, f"policy batch aborted at tick {k}: {exc}")
        break
      x = env.last
      terminal = done.cpu().numpy()
      for j in sorted(live):
        log = logs[j]
        log["body_state"].append(x.state[j].copy())
        log["raw_acceleration"].append(raw[j])
        log["shoulders"].append(env.shoulders[j].copy())
        log["pre"].append(prev[j])
        for name in fields:
          log[name].append(getattr(x, name)[j].copy())
        if terminal[j] or k + 1 == lanes[j]["ticks"]:
          row = lanes[j]
          reason = None
          if x.failed[j]:
            reason = "physics terminated or sustained detachment"
          elif k + 1 != row["ticks"] or not extra["time_outs"][j]:
            reason = "unexpected boundary"
          finish(j, reason)
      if not live:
        break
    proof["mlp_after"] = [actor_digest(a.mlp) for a in actors]
    proof["inference_after"] = [actor_digest(actor) for actor in actors]
    if proof["inference_before"] != proof["inference_after"]:
      raise RuntimeError("Inference actor changed")
  if candidate:
    verify_binding(candidate, proof)
  dump(dest / "policy_frozen.json", proof)


def replay(root, smoke=False):
  obj = frozen(root)
  for path, digest in obj["source_sha256"].items():
    checked(REPO / path, digest)
  candidate = obj["controllers"].get("candidate")
  if obj["controllers"] != identities(candidate):
    raise ValueError("Replay assets changed")
  rows = [dict(r, input=str(root / r["input"])) for r in obj["cases"]]
  dest = root / ("smoke" if smoke else "waves")
  dest.mkdir(exist_ok=False)
  if smoke:
    rows = [next((r for r in rows if r["id"] == "S02_L20"), rows[0])]
  hashes = obj["controllers"]["models"]
  torch.manual_seed(42)
  np.random.seed(42)
  teacher_replay(rows, dest, hashes)
  policy_replay(rows, dest, hashes, obj)
  for row in rows:
    records = [read(dest / m / (row["id"] + ".json")) for m in controller_names(obj)]
    for key in ("input_sha256", "first_feedback_sha256"):
      if len({info[key] for info in records}) != 1:
        raise ValueError(f"{row['id']} mismatch: {key}")
    if smoke and not all(x["complete"] for x in records):
      raise RuntimeError("Smoke incomplete")
  if identities(candidate) != obj["controllers"]:
    raise ValueError("Assets changed during replay")
  print("Verified", len(rows) * 3, "rollouts", flush=True)
