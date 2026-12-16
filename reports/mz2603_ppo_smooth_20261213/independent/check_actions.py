"""Verify stored actions from the chosen PT actors and replay the unmodified executor.

Run from the same checkout and environment as the original simulation.
Uses only past receipts, measured states, and packets available on each decision.
A numerical forward comparison and an exact recorded-action replay are separate checks.
No PPO optimizer, Teacher, simulation reset or policy selection is invoked.
"""

import ctypes
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import (
  NativeAccelerationExecutor,
  _Command,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  measured,
  normalize,
  offline,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import MLP
from mjlab.utils.torch import configure_torch_backends

NS = 5_000_000


def read(path):
  return json.loads(path.read_bytes())


def sha(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def check(valid, label):
  if not valid:
    raise ValueError(label)


def load(path, digest):
  data = path.read_bytes()
  check(hashlib.sha256(data).hexdigest() == digest, path)
  return np.load(io.BytesIO(data), allow_pickle=False)


def command_replay(executor, q0, request):
  """Chain returned command q/v starting once at q0. Use no logged q/v after that."""
  n = len(request)
  ticks = np.repeat((np.arange(n, dtype=np.int64) * NS)[:, None], 16, axis=1)
  flags = np.zeros((n, 16), np.int32)
  t = np.ctypeslib.as_ctypes(ticks)
  f = np.ctypeslib.as_ctypes(flags)
  a = np.ctypeslib.as_ctypes(np.ascontiguousarray(request, dtype=np.float64))
  outputs = (_Command * n)()
  period = (ctypes.c_int64 * 16)(*([NS] * 16))
  zeros = (ctypes.c_double * 16)()
  q = (ctypes.c_double * 16)(*q0)
  v = zeros
  step = executor._step_report
  if step is None:
    raise RuntimeError("Missing constrained executor")
  for k in range(n):
    out = outputs[k]
    code = step(
      executor.handle,
      q,
      v,
      a[k],
      t[k],
      period,
      q,
      v,
      zeros,
      t[k],
      ctypes.byref(out),
      f[k],
    )
    if code:
      raise RuntimeError(executor.dll.mz2603_executor_error())
    q, v = out.position, out.velocity
  values = np.frombuffer(outputs, dtype=np.float64).reshape(n, 5, 16)
  check(np.array_equal(values[:, 4].view(np.int64), ticks + NS), "endpoint timestamps")
  return values[:, :4], flags


def host_replay(bundle, inputs, wave):
  st = wave["body_state"][:-1]
  prior = np.zeros_like(wave["receipt"])
  prior[1:] = wave["receipt"][:-1]
  prior[0, 0] = st[0, AXES]
  z = measured(st, prior)
  origin = inputs["target_available_ns"][0]
  stamp = inputs["target_stamp_ns"] - origin
  arrival = inputs["target_available_ns"] - origin
  pose = inputs["poses"]
  n = len(z)
  check(np.array_equal(wave["decision_ns"], np.arange(n) * NS), "decision clock")
  obs, flags = offline(bundle, z, stamp, arrival, pose)
  check(np.array_equal(flags, wave["host"]), "recorded host flags")
  # Remove all later states, receipts and incoming target packets and recompute.
  for end in (1, n // 3, 2 * n // 3):
    limit = int(np.searchsorted(arrival, (end - 1) * NS, side="right"))
    obs0, flags0 = offline(
      bundle, z[:end], stamp[:limit], arrival[:limit], pose[:limit]
    )
    check(np.array_equal(obs0, obs[:end]), "observation prefix")
    check(np.array_equal(flags0, flags[:end]), "host prefix")
  request = wave["raw_acceleration"].astype(float)
  guard = flags[:, 3].astype(bool)
  request[guard] = -prior[guard, 1] / 0.005
  check(np.array_equal(request, wave["selected_acceleration"]), "selected action")
  return obs, guard, request


@torch.inference_mode()
def run(folder):
  configure_torch_backends(allow_tf32=False)
  manifest = folder / "ARTIFACT_MANIFEST.json"
  index = read(manifest)["files"]
  decision = read(folder / "decision.json")
  check(not decision["test_opened"] and not decision["promotion"], "selection")
  outputs = {}
  total_ticks = 0
  rule = DetachmentRule.from_config()
  limits = np.column_stack((rule.lower, rule.upper))
  for name in decision["long_stress"]:
    group, tag = name.split("/")
    base = folder / "groups" / group
    bundle = base / "research_only" / tag
    recipe = base / "runs/e3"
    spec = read(recipe / "recipe.json")
    contract = read(bundle / "contract.json")
    check(
      not spec["test_opened"] and not spec["teacher_calls"] and not spec["dagger"], name
    )
    check(spec["dt_ns"] == NS and len(spec["rows"]) == 60, name)
    check(
      spec["models"][tag]["sha256"]
      == decision["weights"][tag]
      == sha(bundle / "candidate.pt"),
      name,
    )
    for k, v in contract["files"].items():
      file = bundle / k
      check(
        sha(file) == v == index[file.relative_to(folder).as_posix()]["sha256"], file
      )
    state = torch.load(bundle / "candidate.pt", map_location="cpu", weights_only=True)
    net = MLP().eval()
    w = {k[4:]: v for k, v in state["actor_state_dict"].items() if k.startswith("mlp.")}
    net.load_state_dict(w, strict=True)
    net.cuda()
    with np.load(bundle / "normalization.npz") as file:
      scale = dict(file)
    paths = (
      bundle / "libmz2603_acceleration_executor.so",
      bundle / "controller.yaml",
      next(bundle.glob("*.urdf")),
    )
    result = []
    for task in spec["rows"]:
      rid = task["id"]
      path = recipe / tag / f"{rid}.npz"
      check(task["split"] == "validation", rid)
      with load(path, index[path.relative_to(folder).as_posix()]["sha256"]) as replay:
        check("teacher" not in replay.files, rid)
        wave = {
          field: replay[field]
          for field in (
            "body_state",
            "receipt",
            "raw_acceleration",
            "selected_acceleration",
            "host",
            "decision_ns",
            "constraint_flags",
          )
        }
      with load(Path(task["input"]), task["input_sha256"]) as raw:
        obs, guard, request = host_replay(bundle, raw, wave)
      x = torch.from_numpy(np.ascontiguousarray(normalize(obs, scale)[:, :384])).cuda()
      output = torch.cat([net(chunk) for chunk in x.split(60)]).cpu().numpy()
      differences = np.abs(output.astype(float) - wave["raw_acceleration"])
      check(
        differences.shape == (task["ticks"], 16) and np.isfinite(differences).all(), rid
      )
      with NativeAccelerationExecutor(
        *paths, effective_limits=limits, recovery_limit_rad=0.030
      ) as executor:
        receipt, flags = command_replay(executor, wave["body_state"][0, AXES], request)
      check(np.array_equal(flags, wave["constraint_flags"]), "constraint flags")
      delta = np.max(np.abs(receipt - wave["receipt"]), axis=(0, 2))
      check(np.isfinite(delta).all(), rid)
      result.append(
        dict(
          id=rid,
          cohort=task["cohort"],
          ticks=len(x),
          guards=int(guard.sum()),
          max_actor_abs=float(differences.max()),
          squared=float(np.square(differences).sum()),
          max_receipt_abs=delta.tolist(),
        )
      )
    n = sum(r["ticks"] for r in result)
    check(n == 591458, name)
    total_ticks += n
    maximum = max(r["max_actor_abs"] for r in result)
    receipt_abs = np.max([r["max_receipt_abs"] for r in result], axis=0).tolist()
    print(name, n, maximum, receipt_abs, file=sys.stderr, flush=True)
    outputs[tag] = dict(
      ticks=n,
      guards=sum(r["guards"] for r in result),
      actors_sha256=decision["weights"][tag],
      max_actor_abs=maximum,
      actor_rms=(sum(r["squared"] for r in result) / (16 * n)) ** 0.5,
      max_receipt_abs=receipt_abs,
      shortened_input_checks=3 * len(result),
      records=result,
    )
  return dict(
    script_sha256=sha(Path(__file__)),
    manifest_sha256=sha(manifest),
    torch=torch.__version__,
    scope="Five frozen PT research actors. Prefix and guard equality checked, same-input actor acceleration compared; executor replayed from the logged raw actions with only the initial measured q. Receipt order is q, v, effort, applied acceleration.",
    ticks=total_ticks,
    actors=outputs,
  )


if __name__ == "__main__":
  print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
