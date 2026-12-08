"""Core offline-policy regressions, independent of ROS and training convergence."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
)
from mjlab.tasks.mz2603_distillation.dagger import mixed_batches
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.evaluation import evaluate_e1
from mjlab.tasks.mz2603_distillation.losses import (
  DEFAULT_WEIGHTS,
  LossAccumulator,
  masked_terms,
  policy_tick,
)
from mjlab.tasks.mz2603_distillation.observations import (
  causal_window,
  hand_features,
)
from mjlab.tasks.mz2603_distillation.policy import RecurrentPreviewPolicy
from mjlab.tasks.mz2603_distillation.sequence_dataset import (
  TraceEpisode,
  fit_normalizer,
  group_chunks,
  pack,
  reference_labels,
)
from mjlab.tasks.mz2603_distillation.training import TrainingExposure, train_chunk

REPO = Path(__file__).resolve().parents[1]
CONTROLLER = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"


def tiny_policy():
  return RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)


def test_pose_sign_and_missing_hand():
  pose = np.zeros((3, 7))
  pose[:, 6] = 1
  expected = hand_features(pose)
  pose[0, 3:] *= -1
  np.testing.assert_array_equal(hand_features(pose), expected)
  pose[1] = np.nan
  feature = hand_features(pose)
  assert np.isfinite(feature).all()
  assert feature[-2:].tolist() == [1, 0]
  np.testing.assert_array_equal(feature[9:18], 0)


def test_causal_window_only_uses_arrived_nodes():
  stamps = np.arange(8, dtype=np.int64) * 20_000_000
  occupied = np.ones(8, dtype=bool)
  expected = causal_window(stamps, occupied, 140_000_000)
  extended = np.r_[stamps, 0]
  np.testing.assert_array_equal(
    causal_window(extended, np.r_[occupied, False], 140_000_000), expected
  )
  np.testing.assert_array_equal(expected, [2, 3, 4, 5, 6, 7])


def test_empty_event_and_multi_event_gradients():
  torch.manual_seed(3)
  policy = tiny_policy()
  state = policy.initial_state(torch.zeros(2, 16))
  control = torch.zeros(2, 102)
  z = np.empty((2, 0), dtype=np.int64)
  out, state = policy(
    control,
    torch.zeros(2, 0, 39),
    z,
    z,
    z.astype(bool),
    np.zeros(2, dtype=np.int64),
    state,
  )
  assert out.acceleration.shape == (2, 16)
  assert out.reference_position.shape == (2, 13, 16)
  assert torch.isfinite(out.acceleration).all()
  old_h = state.kinematic.clone()
  stamps = np.array([[0, 2_000_000], [0, 0]])
  valid = np.array([[True, True], [False, False]])
  events = torch.randn(2, 2, 39)
  out, state = policy(
    control, events, stamps, stamps, valid, np.full(2, CONTROL_NS), state
  )
  assert out.ik_position.shape == (2, 2, 16)
  assert state.occupied.sum(axis=1).tolist() == [2, 0]
  torch.testing.assert_close(state.kinematic[1], old_h[1])
  out.acceleration.square().mean().backward()
  assert policy.kinematic_gru.weight_ih.grad is not None
  assert torch.isfinite(policy.kinematic_gru.weight_ih.grad).all()


def test_masked_loss_handles_nan_before_subtraction():
  x = torch.tensor([[1.0, 2.0]], requires_grad=True)
  target = torch.tensor([[float("nan"), 3.0]])
  num, den = masked_terms(x, target, torch.tensor([[False, True]]))
  (num.sum() / den.sum()).backward()
  assert x.grad is not None
  assert torch.isfinite(x.grad).all()
  assert x.grad[0, 0] == 0


def test_reference_grid_exact_timestamp_not_array_index():
  now = np.array([100_000_000])
  stamps = np.full((1, 16, 13), -1, dtype=np.int64)
  stamps[0, 0, :3] = [
    now[0] - PLAYBACK_NS - 1,
    now[0] - PLAYBACK_NS + CONTROL_NS,
    now[0] - PLAYBACK_NS + 2 * CONTROL_NS,
  ]
  count = np.zeros((1, 16), dtype=np.int64)
  count[0, 0] = 3
  q = np.zeros((1, 16, 13))
  q[0, 0, :3] = [1, 2, 3]
  rq, rv, mask = reference_labels(
    dict(
      decision_ns=now,
      reference_stamp_ns=stamps,
      reference_count=count,
      reference_position=q,
      reference_velocity=q,
    )
  )
  assert not mask[0, 0, 0]
  assert mask[0, 1:3, 0].all()
  np.testing.assert_array_equal(rq[0, 1:3, 0], [2, 3])
  np.testing.assert_array_equal(rv, rq)


def test_differentiable_integrator_constraints():
  executor = DifferentiableExecutor(CONTROLLER)
  q = torch.zeros(2, 16)
  v = torch.stack((executor.v_max - 0.01, -executor.v_max + 0.01))
  a = torch.stack(
    (torch.full((16,), 1000.0), torch.full((16,), -1000.0))
  ).requires_grad_()
  q1, v1, applied = executor(q, v, a)
  assert torch.all(v1.abs() <= executor.v_max + 1e-6)
  torch.testing.assert_close(
    applied.abs(), torch.full_like(applied, 2.0), atol=1e-3, rtol=0
  )
  torch.testing.assert_close(q1, q + 0.005 * v + 0.5 * 0.005**2 * applied)
  q1.sum().backward()
  assert a.grad is not None
  assert torch.isfinite(a.grad).all()


@pytest.fixture
def trace(tmp_path):
  """A tiny valid schema fixture, not measured robot data."""
  n = 12
  clock = np.arange(n, dtype=np.int64) * CONTROL_NS
  stamps = clock[::4]
  poses = np.zeros((len(stamps), 3, 7))
  poses[..., 6] = 1
  poses[:, 0, 0] = np.arange(len(stamps)) * 0.01
  poses[:, 2] = np.nan
  np.savez(
    tmp_path / "targets.npz",
    stamp_ns=stamps,
    available_ns=stamps,
    poses=poses,
    q0=np.zeros(19),
    v0=np.zeros(19),
  )
  np.savez(
    tmp_path / "ik_events.npz",
    event_id=np.arange(len(stamps)),
    decision_ns=stamps,
    stamp_ns=stamps,
    result=np.ones(len(stamps), dtype=np.int32),
    admitted=np.ones(len(stamps), dtype=bool),
    position=np.zeros((len(stamps), 16)),
    elbow_angle=np.zeros((len(stamps), 2)),
    residual=np.zeros((len(stamps), 2, 2)),
  )
  (tmp_path / "meta.json").write_text(
    json.dumps(dict(schema_version=2, joint_names=JOINT_NAMES, ticks=n))
  )
  feedback = np.zeros((n, 59), dtype=np.float32)
  feedback[:, [44, 51, 58]] = 1
  zero = np.zeros((n, 16))
  times = np.broadcast_to(clock[:, None], (n, 16)).copy()
  refs = np.broadcast_to(
    clock[:, None, None] - PLAYBACK_NS + np.arange(13)[None, None, :] * CONTROL_NS,
    (n, 16, 13),
  ).copy()
  data = dict(
    decision_ns=clock,
    body_state=feedback,
    body_state_next=feedback.copy(),
    position_start=zero,
    velocity_start=zero,
    previous_acceleration=zero,
    feedback_stamp_ns=times,
    integration_period_ns=np.full_like(times, CONTROL_NS),
    reference_stamp_ns=refs,
    reference_count=np.full((n, 16), 13),
    reference_position=np.zeros((n, 16, 13)),
    reference_velocity=np.zeros((n, 16, 13)),
    acceleration=zero,
    label_valid=np.ones((n, 16), dtype=bool),
    status=np.ones((n, 16), dtype=np.int32),
    body_cmd=np.zeros((n, 16, 3)),
    applied_acceleration=zero,
    integration_end_ns=times - PLAYBACK_NS + CONTROL_NS,
    contact_penetration_mm=np.zeros(n),
  )
  for i, (start, end) in enumerate(((0, 5), (5, n))):
    np.savez(
      tmp_path / f"trace_{i:06d}.npz",
      allow_pickle=False,
      **{k: v[start:end] for k, v in data.items()},
    )
  return TraceEpisode(tmp_path)


def test_quadratic_action_changes_only_action_curvature(trace):
  policy = tiny_policy()
  batch = next(group_chunks([trace], 6, "cpu"))
  state = policy.initial_state(batch["control"][:, 0, 48:64])
  out, _ = policy_tick(policy, batch, 0, state)
  scale = policy.normalizer.a_scale
  residual = torch.tensor([0.5, 2.0])
  batch["action_mask"][:, 0] = False
  batch["action_mask"][:, 0, :2] = True
  batch["action"][:, 0, :2] = out.acceleration[:, :2].detach() - scale[:2] * residual
  losses = []
  for quadratic in (False, True):
    accumulator = LossAccumulator(quadratic_action=quadratic)
    accumulator.supervised(out, batch, 0, policy.normalizer)
    losses.append(accumulator.means())
  huber, squared = losses
  torch.testing.assert_close(huber["action"], torch.tensor((0.125 + 1.5) / 2))
  torch.testing.assert_close(squared["action"], torch.tensor((0.125 + 2.0) / 2))
  for result, expected in zip(losses, ([0.25, 0.5], [0.25, 1.0]), strict=True):
    derivative = torch.autograd.grad(
      result["action"], out.acceleration, retain_graph=True
    )[0]
    torch.testing.assert_close(derivative[0, :2] * scale[:2], torch.tensor(expected))
    assert torch.count_nonzero(derivative[0, 2:]) == 0
  for name in set(huber) - {"action"}:
    torch.testing.assert_close(huber[name], squared[name], rtol=0, atol=0)


def test_cross_shard_recurrent_training_and_e1(trace):
  torch.manual_seed(5)
  policy = tiny_policy()
  fit_normalizer(policy, [trace])
  executor = DifferentiableExecutor(CONTROLLER)
  optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
  batches = group_chunks([trace], 6, "cpu")
  first = next(batches)
  assert first["event_mask"].sum() == 2
  state = policy.initial_state(first["control"][:, 0, 48:64])
  state, losses = train_chunk(
    policy,
    executor,
    first,
    state,
    optimizer,
    DEFAULT_WEIGHTS | {"rollout": 0.1},
    4,
    np.random.default_rng(3),
    1.0,
  )
  assert all(np.isfinite(v) for v in losses.values())
  second = next(batches)
  assert second["event_mask"].sum() == 1
  state, losses = train_chunk(
    policy,
    executor,
    second,
    state,
    optimizer,
    DEFAULT_WEIGHTS,
    0,
    np.random.default_rng(4),
    1.0,
  )
  assert all(np.isfinite(v) for v in losses.values())
  report = evaluate_e1(policy, [trace], "cpu", batch_size=1, steps=6)
  assert report["acceleration"]["count"] == [12] * 16
  assert report["ik_position"]["count"] == [3] * 16
  json.dumps(report, allow_nan=False)


def test_batch_padding_does_not_update_other_lane(trace):
  torch.manual_seed(6)
  policy = tiny_policy().eval()
  batch = pack([trace.chunk(0, 4), trace.chunk(0, 1)], "cpu")
  state = policy.initial_state(batch["control"][:, 0, 48:64])
  with torch.no_grad():
    _, state = policy_tick(policy, batch, 0, state)
    h, g = state.kinematic[1].clone(), state.control[1].clone()
    for t in range(1, 4):
      _, state = policy_tick(policy, batch, t, state)
    torch.testing.assert_close(h, state.kinematic[1])
    torch.testing.assert_close(g, state.control[1])


def test_partial_checkpoint_tracks_both_grus_and_sequence_cursor(trace, tmp_path):
  from mjlab.tasks.mz2603_distillation.training import fit, load_policy

  config = {
    "model": {"hidden": 32, "width": 32, "heads": 4, "attention_layers": 1},
    "training": {
      "seed": 17,
      "learning_rate": 3e-4,
      "weight_decay": 1e-4,
      "warmup_updates": 2,
      "schedule_updates": 8,
      "restart_optimizer": True,
      "save_every_updates": 1,
      "batch_size": 1,
      "bptt_steps": 6,
      "gradient_clip": 1.0,
      "epochs": 1,
      "log_every": 20,
    },
    "loss": {"integration": {"rollout": 0.1}},
    "integration": {"steps": 3},
  }
  args = (config, [trace], tmp_path / "manifest.json")
  full, resumed = tmp_path / "full", tmp_path / "resumed"
  fit(*args, full, "cpu", CONTROLLER, stage="integration")
  fit(*args, resumed, "cpu", CONTROLLER, stage="integration", max_updates=1)
  fit(
    *args, resumed, "cpu", CONTROLLER, stage="integration", resume=resumed / "latest.pt"
  )
  expected, full_checkpoint = load_policy(full / "latest.pt", "cpu")
  actual, resumed_checkpoint = load_policy(resumed / "latest.pt", "cpu")
  assert full_checkpoint["epoch_complete"] and resumed_checkpoint["epoch_complete"]
  assert full_checkpoint["updates"] == resumed_checkpoint["updates"] == 2
  for name, value in expected.state_dict().items():
    torch.testing.assert_close(value, actual.state_dict()[name], rtol=0, atol=0)
  metrics = [
    json.loads(row)
    for row in (resumed / "training_metrics.jsonl").read_text().splitlines()
  ]
  assert [r["batch_ticks"] for r in metrics] == [6, 6]
  assert [r["updates"] for r in metrics] == [1, 2]

  periodic = torch.load(full / "update_00001.pt", weights_only=True)
  assert not periodic["epoch_complete"] and periodic["cursor"]["next_batch"] == 1
  config["training"].update(
    restart_optimizer=False, restart_schedule=True, learning_rate=1e-4
  )
  new = tmp_path / "new_round"
  fit(
    *args,
    new,
    "cpu",
    CONTROLLER,
    stage="integration",
    resume=full / "latest.pt",
    start_new_epoch=True,
    max_updates=3,
  )
  updated = torch.load(new / "latest.pt", weights_only=True)
  assert updated["scheduler"]["last_epoch"] == 1
  assert float(next(iter(updated["optimizer"]["state"].values()))["step"]) == 3
  row = json.loads((new / "training_metrics.jsonl").read_text())
  assert row["lr_used"] == pytest.approx(5e-5)
  for name, value in full_checkpoint["model"].items():
    if name.startswith("normalizer."):
      torch.testing.assert_close(value, updated["model"][name], rtol=0, atol=0)


def test_recovery_learning_window_replays_its_complete_prefix(trace):
  trace.meta.update(
    data_source="dagger",
    student_start_tick=2,
    supervision_start_tick=7,
    teacher_recovery_ticks=[9, 10],
  )
  batches = list(group_chunks([trace], 3, "cpu", align_takeovers=True))
  observed = np.concatenate([b["decision"][b["active"]] for b in batches])
  supervised = np.concatenate([b["decision"][b["learning"]] for b in batches])
  np.testing.assert_array_equal(observed, np.arange(trace.ticks) * CONTROL_NS)
  np.testing.assert_array_equal(supervised, np.arange(7, trace.ticks) * CONTROL_NS)
  assert trace.meta["student_start_tick"] == 2


def test_training_exposure_counts_disjoint_and_repeated_supervision():
  exposure = TrainingExposure()
  for offset, mask in (
    (0, [True, True, False, True]),
    (6, [True, True]),
    (1, [True, True]),
  ):
    learning = np.array([mask])
    exposure.observe(
      "dagger",
      {
        "learning": learning,
        "active": np.ones_like(learning),
        "action_mask": torch.from_numpy(learning[..., None]).expand(-1, -1, 16),
        "episode_names": ["window"],
        "recording_sources": ["recording"],
        "tick_offset": offset,
      },
    )
  seen = exposure.summary()["dagger"]
  assert seen["supervised_ticks"] == 7
  assert seen["unique_supervised_ticks"] == 6
  assert seen["repeated_fraction"] == pytest.approx(1 / 7)


def test_dagger_aligned_takeovers_preserve_live_histories_and_exposure(
  trace, tmp_path_factory
):
  torch.manual_seed(19)
  policy = tiny_policy().eval()
  base = tmp_path_factory.mktemp("windows")
  episodes = []
  for i, takeover in enumerate((0, 7)):
    dest = base / str(i)
    shutil.copytree(trace.directory, dest)
    shard = dest / "trace_000000.npz"
    with np.load(shard) as raw:
      values = dict(raw)
    values["body_state"][:, AXES] = (i + 1) * 0.19
    np.savez(shard, **values)
    ep = TraceEpisode(dest)
    ep.meta.update(data_source="dagger", student_start_tick=takeover)
    episodes.append(ep)

  def replay(group, align):
    rows = [[] for ep in group]
    exposure = TrainingExposure()
    with torch.no_grad():
      for index, batch in enumerate(
        group_chunks(group, 3, "cpu", align_takeovers=align)
      ):
        if index == 0:
          state = policy.initial_state(
            batch.get("initial_q", batch["control"][:, 0, 48:64])
          )
        exposure.observe("dagger", batch)
        for t in range(batch["active"].shape[1]):
          out, state = policy_tick(policy, batch, t, state)
          for lane in np.flatnonzero(batch["active"][:, t]):
            live = state.occupied[lane]
            rows[lane].append(
              (
                batch["decision"][lane, t],
                batch["learning"][lane, t],
                state.stamps[lane, live].tolist(),
                torch.cat(
                  (
                    out.acceleration[lane],
                    state.kinematic[lane],
                    state.control[lane],
                    state.nodes[lane, live].flatten(),
                  )
                ),
              )
            )
    return rows, exposure

  result, exposure = replay(episodes, True)
  for ep, lane in zip(episodes, result, strict=True):
    expected = replay([ep], False)[0][0]
    assert len(lane) == ep.ticks
    for actual, single in zip(lane, expected, strict=True):
      assert actual[:3] == single[:3]
      torch.testing.assert_close(actual[3], single[3], rtol=1e-5, atol=2e-6)
    assert exposure.sources["dagger"]["ranges"][str(ep.directory.resolve())] == (
      ep.meta["student_start_tick"],
      ep.ticks,
    )
  assert exposure.summary()["dagger"]["supervised_ticks"] == 17
  assert exposure.summary()["dagger"]["context_ticks"] == 7

  # A lane starting on its Student at t=0 must keep the reset encoder's
  # gradient even if other lanes had several chunks of pure preamble.
  aligned = group_chunks(episodes, 3, "cpu", align_takeovers=True)
  state = None
  optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
  for batch in aligned:
    if state is None:
      state = policy.initial_state(batch["initial_q"])
    if batch["learning"].any():
      assert batch["delayed_resets"][0] == [0]
      train_chunk(
        policy,
        DifferentiableExecutor(CONTROLLER),
        batch,
        state.detach(),
        optimizer,
        DEFAULT_WEIGHTS,
        0,
        np.random.default_rng(5),
        1.0,
      )
      assert float(policy.initial[-1].weight.grad.abs().sum()) > 0
      break
    with torch.no_grad():
      for t in range(batch["active"].shape[1]):
        _, state = policy_tick(policy, batch, t, state)

  episodes[1].meta["training_stream"] = "dagger_latest"
  counts = {}
  for stream, _, batch in mixed_batches(
    [trace, *episodes],
    1,
    2,
    "cpu",
    np.random.default_rng(71),
    dagger_fraction=0.5,
    latest_fraction=2 / 3,
  ):
    counts[stream] = counts.get(stream, 0) + int(batch["learning"].any())
    if stream != "bc":
      assert not batch["rollout_mask"].any()
  assert counts == {"bc": 6, "dagger": 2, "dagger_latest": 4}


def test_dagger_labels_do_not_supervise_future_student_command_targets(trace):
  trace.meta["data_source"] = "dagger"
  rows = trace.chunk(0, trace.ticks)
  assert rows["action_mask"].all()
  assert rows["ik_mask"].any()
  assert not rows["rollout_mask"].any()


def test_batched_causal_indices_keep_latest_two_in_source_time_order():
  from mjlab.tasks.mz2603_distillation.observations import causal_window_indices

  rng = np.random.default_rng(12)
  stamps = rng.integers(-8, 3, size=(7, 15)) * CONTROL_NS
  occupied = rng.random(stamps.shape) > 0.25
  occupied[0] = False
  now = rng.integers(6, 17, len(stamps)) * CONTROL_NS
  indices, valid = causal_window_indices(stamps, occupied, now)
  for lane in range(len(stamps)):
    arrivals = np.flatnonzero(occupied[lane])
    past = [int(i) for i in arrivals if stamps[lane, i] <= now[lane] - PLAYBACK_NS]
    keep = set(sorted(past, key=lambda i: stamps[lane, i])[-2:])
    expected = [
      i for i in arrivals if i in keep or stamps[lane, i] > now[lane] - PLAYBACK_NS
    ]
    assert list(indices[lane, valid[lane]]) == expected


def test_dagger_warmup_is_context_without_optimizer_or_label_exposure(trace, tmp_path):
  from mjlab.tasks.mz2603_distillation.training import fit

  trace.meta.update(data_source="dagger", student_start_tick=6, student_stop_tick=11)
  batch = pack([trace.chunk(0, trace.ticks)], "cpu")
  assert batch["active"].all()
  assert np.flatnonzero(batch["learning"][0]).tolist() == [6, 7, 8, 9, 10]
  assert batch["event_mask"][0, :6].sum() == 2
  assert not batch["action_mask"][0, :6].any()
  assert not batch["ik_mask"][0, :6].any()
  assert not batch["ref_mask"][0, :6].any()
  assert not batch["elbow_mask"][0, :6].any()
  assert not batch["rollout_mask"].any()

  def stream(episodes, size, steps, device, rng):
    for i, part in enumerate(group_chunks(episodes, steps, device)):
      yield "dagger", i == 0, part

  cfg = {
    "model": {"hidden": 32, "width": 32, "heads": 4, "attention_layers": 1},
    "training": {
      "seed": 3,
      "learning_rate": 3e-4,
      "weight_decay": 1e-4,
      "warmup_updates": 1,
      "schedule_updates": 20,
      "batch_size": 1,
      "bptt_steps": 3,
      "gradient_clip": 1.0,
      "epochs": 2,
      "log_every": 20,
    },
    "integration": {"steps": 0},
    "loss": {"bc": {}},
  }
  root = tmp_path / "warmup"
  fit(cfg, [trace], tmp_path / "manifest", root, "cpu", CONTROLLER, batches_fn=stream)
  log = [
    json.loads(x) for x in (root / "training_metrics.jsonl").read_text().splitlines()
  ]
  assert [r["batch_ticks"] for r in log] == [3, 2, 3, 2]
  exposure = json.loads((root / "training_exposure.json").read_text())["dagger"]
  assert exposure["updates"] == 4 and exposure["unique_episodes"] == 1
  assert exposure["supervised_ticks"] == 10 and exposure["unique_supervised_ticks"] == 5
  assert exposure["valid_action_axis_labels"] == 160 and exposure["context_ticks"] == 14
  assert exposure["repeated_fraction"] == 0.5
