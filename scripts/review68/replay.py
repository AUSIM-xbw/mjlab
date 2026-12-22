"""Record the original A1 bridge and E3 policy path, without modifying either."""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mz2603_candidate import candidate_spec, verify_binding
from mz2603_mlp_collect import WIDTH, Parallel, Physics
from mz2603_rl_pairs import Group, actor_for
from mz2603_rl_phase0 import metadata, session
from mz2603_standard_replay import (
  MIRROR,
  POLICY_RECIPE,
  TEACHER,
  actor_digest,
  efforts,
  package_version,
  shoulder_reader,
)
from mz2603_teacher_acceptance import initial_conditions

from mjlab.asset_zoo.robots.mz2603 import profile
from mjlab.tasks.mz2603_distillation.commands import AXES, FRAME_BODIES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.teacher import teacher_files
from mjlab.tasks.mz2603_teleop.commands import h50_root, validation_rows

from .shared import (
  DT,
  ROLES,
  ROOT,
  cache_key,
  check,
  fingerprint,
  identity,
  load,
  names,
  read,
  save,
  seal,
  sealed,
  sha,
  verify_record,
  wave_path,
)

BATCH = 68
IK = "4992b2d9a763b995baefaa13e9dd91479c8020c7"
HISTORICAL = POLICY_RECIPE.parent.parent / "evidence/inputs.json"


def sources():
  files = [
    p
    for p in (ROOT / "src/mjlab").rglob("*")
    if p.suffix in {".py", ".xml", ".urdf", ".stl", ".obj", ".yaml", ".json", ".npz"}
    and ("tasks" not in p.parts or "mz2603" in str(p) or p.parent.name == "tasks")
    and "standard_motion" not in p.parts
  ]
  files.extend(
    ROOT / "scripts" / x
    for x in (
      "mz2603_mlp_collect.py",
      "mz2603_mlp_lanes.cpp",
      "mz2603_rl_batch.cpp",
      "mz2603_collect.py",
      "mz2603_rl_phase0.py",
      "mz2603_rl_pairs.py",
      "mz2603_teacher_acceptance.py",
      "mz2603_standard_replay.py",
      "mz2603_candidate.py",
      "mz2603_rl.sh",
      "review68/replay.py",
      "review68/shared.py",
    )
  )
  files.extend(
    [
      ROOT / "src/mjlab/tasks/mz2603_teleop/standard_motion/inputs.py",
      ROOT / "configs/mz2603_dagger.yaml",
    ]
  )
  return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def assets(revision):
  root = h50_root()
  files = teacher_files(root, revision)
  policy, release, info = read(POLICY_RECIPE), read(TEACHER), metadata()
  if (
    info["assets"] != profile.expected(policy["assets"])
    or info["target_pose_buffer"] != "target-history-v2"
  ):
    raise ValueError("Changed E3 host or execution assets")
  if revision == "A1":
    if files.provenance["ik_source_commit"] != IK or release["ik_commit"] != IK:
      raise ValueError("Wrong A1 solver")
    for path in (files.native, files.ik, files.controller, files.executor, files.urdf):
      check(path, profile.expected(release["files"])[path.name])
  bridge = check(root / "lanes.so", read(root / "freeze/abi.json")["library"])
  return dict(
    teacher=files.provenance,
    solver_files={
      x.name: sha(x)
      for x in (
        files.native,
        files.executor,
        files.controller,
        files.ik,
        files.urdf,
        bridge,
      )
    },
    policy=info,
    contract=sha(root / "release/contract.json"),
  )


def model(name, path):
  if not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}", name):
    raise ValueError("Use a short ASCII checkpoint name")
  return dict(name=name, path=str(Path(path).resolve()), sha256=sha(path))


def prepare(run, teacher, baseline, candidate, reuse, expected=None):
  files = teacher_files(h50_root(), teacher)
  models = {"teacher": model(teacher, files.native)}
  recipe = read(POLICY_RECIPE)
  for role, spec in (("baseline", baseline), ("candidate", candidate)):
    tag, p = spec.split("=", 1)
    models[role] = m = model(tag, p)
    if role == "candidate" and (expected or tag == "RL_B0_0512"):
      models[role] = candidate_spec(spec, expected)
    if tag == "H50" and m["sha256"] not in (
      recipe["assets"]["selected.pt"],
      recipe["models"]["H50"]["sha256"],
    ):
      raise ValueError("Unexpected H50")
    if tag == "Mirror_288":
      check(p, recipe["models"][tag]["sha256"])
  if len({m["name"] for m in models.values()} | {"Target"}) != 4:
    raise ValueError("Duplicate model names")
  source = Path(
    os.getenv("MZ2603_VALIDATION_SOURCE", Path.home() / "data/MZ2603_validation_68")
  )
  windows = read(source / "windows.json")["windows"]
  rows = validation_rows(h50_root())
  if [(identity(x), x["source_sha256"]) for x in rows] != [
    (identity(x), x["source_sha256"]) for x in read(HISTORICAL)
  ]:
    raise ValueError("Validation identities differ from the archived suite")
  episodes = [read_npz(Path(r["input"])) for r in rows]
  q, v, _ = initial_conditions(episodes)
  for j, (r, e, w) in enumerate(zip(rows, episodes, windows, strict=True)):
    data = load(r["input"])
    if w["source_id"] != r["id"] or e.initial_state_source != "measured":
      raise ValueError("Missing source or initial measurement")
    clock = np.arange(r["samples"]) * DT
    np.testing.assert_array_equal(data["poses"][::4], data["original_poses"])
    np.testing.assert_array_equal(e.stamp_ns, clock)
    np.testing.assert_array_equal(e.available_ns, clock)
    r.update(
      first_frame=w["start_frame"],
      knots=len(data["original_poses"]),
      reset_sha256=fingerprint([q[j], v[j]]),
      q0=q[j].tolist(),
      v0=v[j].tolist(),
    )
  counts = (
    len({r["session"] for r in rows}),
    len(rows),
    sum(r["knots"] for r in rows),
    sum(r["samples"] for r in rows),
  )
  if counts != (67, 68, 217857, 871224):
    raise ValueError(counts)
  print("Locked validation", counts, flush=True)
  env = dict(
    python=platform.python_version(),
    arch=platform.machine(),
    packages={
      k: package_version(k)
      for k in (
        "numpy",
        "scipy",
        "torch",
        "mujoco",
        "mujoco-warp",
        "rsl-rl-lib",
        "warp-lang",
      )
    },
    cuda=torch.version.cuda,
    gpu=torch.cuda.get_device_name(),
    driver=subprocess.check_output(
      ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip(),
  )
  contract = dict(
    version=1,
    assets=assets(teacher),
    environment=env,
    sources=sources(),
    seed=42,
    inputs=fingerprint([{k: v for k, v in r.items() if k != "input"} for r in rows]),
    axes=JOINT_NAMES,
    frames=FRAME_BODIES,
    control_ns=DT,
    physics_ns=1000000,
    tail_ms=300,
    playback_ms=25,
    preview_ms=15,
    tf32=False,
    actor_batch=BATCH,
    inference="E3 mean, eval, no gradients, 384->16",
    training=False,
    test_opened=False,
    dr=False,
    policy_teacher_calls=0,
    dagger=False,
  )
  obj = dict(
    schema="review68.v1",
    contract=contract,
    models=models,
    rows=rows,
    command=["scripts/mz2603_rl.sh", "review68", *sys.argv[1:]],
    reuse=str(reuse) if reuse else None,
    checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    references={
      str(x.relative_to(ROOT)): sha(x)
      for x in (TEACHER, MIRROR, POLICY_RECIPE, HISTORICAL)
    },
    locations=dict(
      lab=os.getenv("MZ2603_LAB_HOME", str(Path.home() / "mjlab_mz2603")),
      h50=str(h50_root()),
      source=str(source),
      cache=str(Path(rows[0]["input"]).parent),
      native=str(files.native.parent),
    ),
  )
  save(run / "manifest.json", obj)
  seal(run / "manifest.json")
  return sealed(run / "manifest.json")


def store(dest, m, role, row, data, reason):
  n = len(data["receipt"])
  path = wave_path(dest, role, row)
  path.parent.mkdir(exist_ok=True, parents=True)
  if path.exists() or len(data["body_state"]) != n + 1:
    raise ValueError(f"Invalid or duplicate wave: {path}")
  if not reason and n != row["ticks"]:
    reason = "early termination"
  state = data["body_state"][0]
  np.testing.assert_allclose(state[:38], np.r_[row["q0"], row["v0"]], atol=2e-6)
  clock = np.arange(n + 1, dtype=np.int64) * DT
  np.savez(path, decision_ns=clock[:-1], body_state_ns=clock, **data)
  mdl = m["models"][role]
  save(
    path.with_suffix(".json"),
    dict(
      identity(row),
      role=role,
      controller=mdl["name"],
      model_sha256=mdl["sha256"],
      key=cache_key(m["contract"], mdl),
      complete=not reason,
      failure=reason,
      ticks=n,
      first_feedback=fingerprint(state),
      sha256=sha(path),
    ),
  )


def buffers(n, t):
  return dict(
    body_state=np.empty((t + 1, n, 59), np.float32),
    shoulders=np.empty((t, n, 2, 3)),
    receipt=np.empty((t, n, 4, 16)),
    contact=np.empty((t, n), np.float32),
    waist_effort_nm=np.empty((t, n, 5), np.float32),
    failed=np.zeros((t, n), bool),
  )


def cut(buf, j, k):
  return {name: v[: k + int(name == "body_state"), j] for name, v in buf.items()}


@torch.inference_mode()
def teacher(dest, m, rows):
  files = teacher_files(h50_root(), names(m)[0])
  eps = [read_npz(check(r["input"], r["input_sha256"])) for r in rows]
  if m.get("use_manifest_initial_state"):
    from dataclasses import replace

    ep0 = [
      dict(id=r["id"], raw_q=e.q0, raw_v=e.v0, q0=r["q0"], v0=r["v0"])
      for e, r in zip(eps, rows, strict=True)
    ]
    save(dest.parent / "initial_states.json", ep0)
    eps = [
      replace(e, q0=np.array(r["q0"]), v0=np.array(r["v0"]))
      for e, r in zip(eps, rows, strict=True)
    ]
  n, t = len(rows), max(r["ticks"] for r in rows)
  buf = buffers(n, t)
  labels = np.empty((t, n, WIDTH), np.float32)
  live = set(range(n))
  rule = DetachmentRule.from_config()
  with ExitStack() as stack:
    batch = Parallel(h50_root(), stack, eps, 12, files=files)
    sim = Physics(stack, eps)
    motor = efforts(sim)
    centers = shoulder_reader(sim)
    buf["body_state"][0] = sim.state
    start = monotonic()
    for i in range(t):
      commands = batch.tick(sim.state, labels[i])
      state, contact, done = sim.advance(commands)
      buf["body_state"][i + 1] = state
      buf["receipt"][i] = commands
      buf["contact"][i] = contact
      buf["waist_effort_nm"][i] = motor()
      buf["shoulders"][i] = centers()
      for j in sorted(live):
        lane = batch.lanes[j]
        if not lane.error and not done[j] and i + 1 < lane.ticks:
          continue
        live.remove(j)
        reason = lane.error.decode() or ("physics terminated" if done[j] else None)
        k = i + int(not lane.error)
        data = cut(buf, j, k)
        y = labels[:k, j]
        ik = {key: a[: lane.next] for key, a in batch.labels(j).items()}
        if not reason and (lane.next != rows[j]["samples"] or y[:, 272:].any()):
          raise ValueError("Teacher inputs, playback or reference period")
        rec = data["receipt"]
        data["failed"][:] = rule.sustained(
          rule.axis_mask(rec[:, 0], rec[:, 1], data["body_state"][1:, AXES])
        ).any(1)
        if k and done[j] and not lane.error:
          data["failed"][-1] = True
        if data["failed"].any() and not reason:
          reason = "sustained detachment"
        data.update(
          teacher=y,
          raw_acceleration=y[:, :16],
          selected_acceleration=y[:, :16],
          pre=y[:, 16:64],
          **ik,
        )
        store(dest, m, "teacher", rows[j], data, reason)
      if (i + 1) % 500 == 0 or not live:
        print(
          "Teacher",
          i + 1,
          t,
          "active",
          len(live),
          round(monotonic() - start, 1),
          flush=True,
        )
      if not live:
        break


def policies(dest, m, rows, roles):
  lanes = rows * len(roles)
  n, t = len(lanes), max(r["ticks"] for r in rows)
  buf = buffers(n, t)
  buf.update(
    host=np.empty((t, n, 4), np.int32),
    raw_acceleration=np.empty((t, n, 16), np.float32),
    selected_acceleration=np.empty((t, n, 16)),
    constraint_flags=np.empty((t, n, 16), np.int32),
    pre=np.empty((t, n, 48)),
  )
  live = set(range(n))
  with session(n, lanes) as (env, runner, proof), torch.inference_mode():
    base = runner.get_inference_policy()
    selected = sha(h50_root() / "release/selected.pt")
    actors = []
    for role in roles:
      info = m["models"][role]
      path = check(info["path"], info["sha256"])
      actor = actor_for(base, None if info["sha256"] == selected else path)
      if info["name"] == "H50" and actor_digest(base) != actor_digest(actor):
        raise ValueError("H50 export mismatch")
      actors.append(actor)
    proof["roles"] = roles
    proof["mlp_before"] = [actor_digest(a.mlp) for a in actors]
    proof["inference_before"] = [actor_digest(a) for a in actors]
    policy = Group(actors, BATCH)
    obs = env.get_observations()
    buf["body_state"][0] = env.state
    start = monotonic()
    for i in range(t):
      if len(rows) == 1:
        repeated = obs["actor"].repeat_interleave(BATCH, dim=0)
        a = policy({"actor": repeated})[::BATCH].contiguous()
      else:
        a = policy(obs)
      buf["raw_acceleration"][i] = a.cpu().numpy()
      buf["pre"][i] = env.receipt[:, [0, 1, 3]].reshape(n, 48)
      obs, _, done, extra = env.step(a)
      x = env.last
      buf["body_state"][i + 1] = x.state
      buf["shoulders"][i] = env.shoulders
      for key in ("receipt", "host", "contact", "waist_effort_nm", "failed"):
        buf[key][i] = getattr(x, key)
      buf["selected_acceleration"][i] = x.request
      buf["constraint_flags"][i] = x.flags
      terminal = done.cpu().numpy()
      for j in sorted(live.intersection(np.flatnonzero(terminal))):
        live.remove(j)
        reason = None
        if x.failed[j]:
          reason = "physics terminated or sustained detachment"
        elif i + 1 != lanes[j]["ticks"] or not extra["time_outs"][j]:
          reason = "unexpected boundary"
        store(dest, m, roles[j // len(rows)], lanes[j], cut(buf, j, i + 1), reason)
      if (i + 1) % 500 == 0 or not live:
        print(
          "Policy",
          i + 1,
          t,
          "active",
          len(live),
          round(monotonic() - start, 1),
          flush=True,
        )
      if not live:
        break
    if live:
      raise RuntimeError("Missing episode boundaries")
    proof["mlp_after"] = [actor_digest(a.mlp) for a in actors]
    proof["inference_after"] = [actor_digest(a) for a in actors]
    if proof["inference_after"] != proof["inference_before"]:
      raise RuntimeError("Inference actor changed")
  verify_binding(m["models"]["candidate"], proof)
  save(dest / "frozen.json", proof)


def reuse_references(old, run, m):
  prev = sealed(old / "manifest.json")
  index = sealed(old / "physical.json")
  if index["manifest"] != sha(old / "manifest.json"):
    raise ValueError("Unsealed reference run")
  for role in ROLES[:2]:
    if cache_key(prev["contract"], prev["models"][role]) != cache_key(
      m["contract"], m["models"][role]
    ):
      raise ValueError(f"Stale reference {role}. Use --fresh.")
    for r in m["rows"]:
      info = verify_record(old / "waves", m, role, r)
      if not info["complete"] or index["records"][role][str(r["id"])] != info:
        raise ValueError("Incomplete or modified reference")
    shutil.copytree(old / "waves" / role, run / "waves" / role)
  save(run / "reference_proof.json", index["proof"])


def audit(run, m):
  for role in ROLES:
    info = m["models"][role]
    check(info["path"], info["sha256"])
  for path, digest in m["contract"]["sources"].items():
    check(ROOT / path, digest)
  if fingerprint(assets(names(m)[0])) != fingerprint(m["contract"]["assets"]):
    raise ValueError("Assets changed during replay")
  for r in m["rows"]:
    check(r["input"], r["input_sha256"])


def replay(run, args):
  run.mkdir(parents=True, exist_ok=False)
  m = prepare(
    run,
    args.teacher,
    args.baseline,
    args.candidate,
    args.reuse_references,
    args.candidate_sha256,
  )
  smoke = min(m["rows"], key=lambda x: x["ticks"])
  modes = ["teacher", "policy"]
  if args.reuse_references:
    reuse_references(args.reuse_references, run, m)
    modes = ["candidate"]
  for stage in ("smoke", "waves"):
    folder = run / stage
    folder.mkdir(exist_ok=True)
    with ExitStack() as stack:
      jobs = {}
      for mode in modes:
        log = stack.enter_context((run / f"{stage}-{mode}.log").open("w"))
        cmd = [sys.executable, "-u", "-m", "review68.replay", str(run), stage, mode]
        jobs[mode] = stack.enter_context(
          subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        )
      for mode, proc in jobs.items():
        if proc.wait():
          raise RuntimeError(f"See {run}/{stage}-{mode}.log")
    records = {role: {} for role in ROLES}
    for r in [smoke] if stage == "smoke" else m["rows"]:
      roles = ROLES[2:] if args.reuse_references and stage == "smoke" else ROLES
      first = set()
      for role in roles:
        x = verify_record(folder, m, role, r)
        if stage == "smoke" and not x["complete"]:
          raise RuntimeError(f"Smoke failed: {x}")
        first.add(x["first_feedback"])
        records[role][str(r["id"])] = x
      if len(first) != 1:
        raise ValueError("Inconsistent initial feedback")
    print(stage, "checked", sum(map(len, records.values())), flush=True)
  audit(run, m)
  proof = read(run / "waves/frozen.json")
  if args.reuse_references:
    proof["reference"] = read(run / "reference_proof.json")
  save(
    run / "physical.json",
    dict(
      manifest=sha(run / "manifest.json"),
      records=records,
      proof=proof,
      smoke=smoke["id"],
    ),
  )
  seal(run / "physical.json")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("stage", choices=["smoke", "waves"])
  p.add_argument("mode", choices=["teacher", "policy", "candidate"])
  args = p.parse_args()
  m = sealed(args.run / "manifest.json")
  rows = m["rows"]
  if args.stage == "smoke":
    rows = [min(rows, key=lambda x: x["ticks"])]
  torch.manual_seed(42)
  np.random.seed(42)
  if args.mode == "teacher":
    teacher(args.run / args.stage, m, rows)
  else:
    policies(
      args.run / args.stage,
      m,
      rows,
      ROLES[2:] if args.mode == "candidate" else ROLES[1:],
    )
