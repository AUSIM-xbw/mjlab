"""Bind both fixed replay suites to the sealed, post-update T02 endpoint."""

import re
from pathlib import Path

from review68.shared import check, sealed, sha

ENDPOINTS = {
  "RL_B0_0512",
  "B0-P1",
  "E2",
  "E3-0",
  "E3-A",
  "E3-W",
  "E3-B",
  "E3-C",
  "E3-D",
}


def candidate_spec(arg, expected):
  if not arg and expected is None:
    return None
  if not arg or not expected:
    raise ValueError("Specify NAME=FILE with --candidate-sha256")
  tag, path = arg.split("=", 1)
  if not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]{0,60}", tag) or tag in (
    "A0",
    "A1",
    "H50",
    "Mirror_288",
    "Target",
  ):
    raise ValueError("Invalid or reserved candidate name")
  p = check(path, expected).resolve()
  spec = dict(name=tag, path=str(p), sha256=expected)
  if tag in ENDPOINTS:
    spec.update(training=training_proof(spec))
  return spec


def training_proof(spec):
  path = Path(spec["path"])
  endpoint = path.parents[1] / "endpoint.json"
  data = sealed(endpoint)
  result = sealed(check(path.parent / "result.json", data["training_result_sha256"]))
  final = data["final"]
  if (
    data["candidate"] != spec["name"]
    or not data["strict"]
    or path.name != "step-0512.pt"
    or final["path"] != path.name
    or final["sha256"] != spec["sha256"]
    or final["step"] != 512
    or final["mean_max_abs"] != 0
    or (
      result["iterations"],
      result["samples"],
      result["optimizer_steps"],
      result["reason"],
    )
    != (512, 33554432, 4096, "budget")
    or any(final[k] != v for k, v in result["final"].items())
  ):
    raise ValueError("Not the verified T02 endpoint")
  return dict(
    endpoint=sha(endpoint),
    actor=final["actor"],
    mlp=final["mlp"],
    h50_actor=data["h50_actor"],
    h50_mlp=data["initial"]["mlp"],
  )


def verify_binding(spec, proof):
  if spec["name"] not in ENDPOINTS:
    return
  check(spec["path"], spec["sha256"])
  expected = training_proof(spec)
  if spec["training"] != expected:
    raise ValueError("Changed endpoint evidence")
  for field, candidate, baseline in (
    ("inference", "actor", "h50_actor"),
    ("mlp", "mlp", "h50_mlp"),
  ):
    before = proof[field + "_before"]
    identities = [expected[baseline], expected[candidate]]
    if list(proof.get("roles", ())) == ["candidate"]:
      if proof["before"]["actor"] != expected["h50_actor"]:
        raise ValueError("Replay host differs from H50")
      ref = proof.get("reference")
      if ref is not None and (
        ref["roles"] != ["baseline", "candidate"]
        or ref[field + "_before"][0] != expected[baseline]
        or ref[field + "_after"][0] != expected[baseline]
      ):
        raise ValueError("Stale shared reference")
      identities = identities[1:]
    if before != proof[field + "_after"] or before != identities:
      raise ValueError(f"Wrong loaded {field} identity")
  if (
    proof["before"] != proof["after"]
    or proof["after"]["updates"]
    or proof["after"]["iteration"]
  ):
    raise ValueError("Replay updated weights")
