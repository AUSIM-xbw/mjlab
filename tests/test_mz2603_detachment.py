import numpy as np

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule


def test_detachment_requires_simultaneous_sustained_outward_motion():
  rule = DetachmentRule.from_config()
  np.testing.assert_allclose([rule.lower[1], rule.upper[1]], [0.025, 0.55])
  n = rule.sustained_ticks
  q = np.broadcast_to(rule.upper + 0.2, (2 * n + 2, len(rule.upper))).copy()
  v = np.ones_like(q)
  measured = np.broadcast_to(rule.upper, q.shape).copy()
  # A real q/v receipt near a stop retains its label until all conditions stick.
  v[n - 1, 0] = -1
  # Other joints respectively have insufficient excursion, no nearby boundary,
  # or follow sufficiently well despite crossing the soft upper pitch limit.
  q[:, 2] = rule.upper[2] + 0.01
  measured[:, 3] = rule.upper[3] - 0.1
  measured[:, 1] = q[:, 1] - 0.05
  # Exercise a true lower stop as well as a compliant upper stop.
  q[:, 4], v[:, 4], measured[:, 4] = rule.lower[4] - 0.2, -1, rule.lower[4]
  raw = rule.axis_mask(q, v, measured)
  flags = rule.sustained(raw)
  assert not flags[: n - 1].any()
  assert not flags[:, 1:4].any()
  np.testing.assert_array_equal(
    np.flatnonzero(flags[:, 0]), np.arange(2 * n - 1, len(q))
  )
  np.testing.assert_array_equal(np.flatnonzero(flags[:, 4]), np.arange(n - 1, len(q)))
  streak = np.zeros(len(rule.lower), dtype=int)
  for i, mask in enumerate(raw):
    streak = np.where(mask, streak + 1, 0)
    np.testing.assert_equal(streak >= n, flags[i])


def test_mixed_takeovers_cover_session_quartiles_and_keep_full_episodes(
  tmp_path, monkeypatch
):
  import json
  from argparse import Namespace
  from importlib import import_module
  from pathlib import Path

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  plan_collection = import_module("mz2603_dagger").plan_collection
  parents = []
  for i in range(24):
    path = tmp_path / f"recording_{i}"
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"ticks": 15000}))
    parents.append(path)
  prior = tmp_path / "used.jsonl"
  prior.write_text(
    "\n".join(json.dumps({"parent": str(p), "start": 0}) for p in parents[:18])
  )
  opts = Namespace(
    out=tmp_path,
    seed=46,
    num_envs=4,
    workers=2,
    student_seconds=None,
    curriculum="full",
    curriculum_mix=["D1", "D2", "D3", "D4"],
    prefix_seconds=None,
    window_max_seconds=None,
    takeover_seconds=None,
    exclude_windows=[prior],
  )

  def execute(groups):
    for group in groups:
      yield (
        sum(w["stop"] - w["start"] for w in group),
        sum(w["start"] for w in group),
        [],
      )

  plan_collection(opts, parents, {"checkpoint_sha256": "test"}, execute)
  windows = [
    json.loads(line) for line in (tmp_path / "windows.jsonl").read_text().splitlines()
  ]
  full = [w for w in windows if w["curriculum"] == "D4"]
  assert len(full) == 6
  assert {Path(w["parent"]) for w in full} == set(parents[18:])
  assert all(w["start"] == 0 and w["stop"] == 15000 for w in full)
  other = [w for w in windows if w["curriculum"] != "D4"]
  assert {w["start"] * 4 // 15000 for w in other} == {0, 1, 2, 3}
