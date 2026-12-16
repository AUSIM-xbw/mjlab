"""Teacher migration. No optimizer, training-set writes or physical robot."""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from mjlab.tasks.mz2603_distillation import teacher as teacher_module
from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.holdout import RECORDINGS
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.teacher import (
  A1_BUILD,
  A1_IK_COMMIT,
  CONFIG,
  ik_diagnostics,
  teacher_files,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import sha


def test_ik_counts_distinguish_solve_from_mpc_admission():
  labels = {
    "ik_result": np.array([1, 2, 3, 3, 0]),
    "ik_admitted": np.array([1, 1, 1, 0, 0]),
    "ik_q": np.zeros((5, 16)),
  }
  labels["ik_q"][2:, 3] = np.nan
  assert ik_diagnostics(labels, 4) == {
    "events": 4,
    "exact": 1,
    "approximate": 1,
    "no_solution": 2,
    "incomplete_q": 2,
    "not_admitted": 1,
    "admitted_without_solution": 1,
  }
  with pytest.raises(ValueError, match="event count"):
    ik_diagnostics(labels, 6)


def test_a1_changes_only_waist_sampling_in_the_ik_config():
  name = "analytic_ik_service_node.yaml"
  base = yaml.safe_load((CONFIG / name).read_text())
  actual = yaml.safe_load((CONFIG.parent / "mz2603_teacher_a1" / name).read_text())
  waist = base["wbs_solver"]["waist_sampling"]
  waist["waist_motion"]["min_dt"] = 0.001
  waist["waist_motion"]["pitch_return"]["max_return_speed"] = 0.4
  waist["waist_height"].update(search_lower_bound=-0.00155, search_upper_bound=0.00155)
  waist["waist_pitch"]["search_upper_bound"] = 0.006
  assert actual == base
  assert actual["waist_shoulder"]["yaw"] == {"lower_bound": -0.5, "upper_bound": 0.5}
  assert actual["waist_shoulder"]["pitch"] == {"lower_bound": 0, "upper_bound": 0.8}
  assert not actual["general_config"]["waist3_enabled"]
  ctrl = yaml.safe_load((CONFIG / "controller.yaml").read_text())["/**"][
    "ros__parameters"
  ]
  assert ctrl["forcectrl_processor"]["dynamics_mode"] == "target_feedforward"
  assert ctrl["trajectory_mpc"]["common"]["timing"]["control_period_sec"] == 0.005
  teleop = ctrl["trajectory_mpc"]["teleop"]
  assert teleop["playback_delay_sec"] == 0.025
  assert teleop["timing"]["prediction_horizon_sec"] == 0.015
  assert teleop["timing"]["input_period_sec"] == 0.005
  assert teleop["timing"]["prediction_period_sec"] == 0.005


@pytest.fixture
def installed_pair():
  home = Path(os.getenv("MZ2603_LAB_HOME", Path.home() / "mjlab_mz2603"))
  build = home / A1_BUILD
  if not (Path(os.getenv("MZ2603_A1_NATIVE", build)) / "teacher.sha256").exists():
    pytest.skip("Build the native A1 profile with scripts/mz2603_rl.sh build-teacher")
  return teacher_files(revision="A0"), teacher_files()


def test_a1_never_silently_falls_back_to_a0(installed_pair, tmp_path, monkeypatch):
  a0, a1 = installed_pair
  assert a1.revision == "A1" and a0.revision == "A0"
  assert a1.provenance["ik_source_commit"] == A1_IK_COMMIT
  assert a1.executor == a0.executor and a1.controller == a0.controller
  assert a1.urdf == a0.urdf
  assert sha(a1.ik) != sha(a0.ik) and sha(a1.native) != sha(a0.native)
  monkeypatch.setenv("MZ2603_A1_NATIVE", str(tmp_path))
  with pytest.raises(FileNotFoundError):
    teacher_files()
  (tmp_path / a0.native.name).symlink_to(a0.native)
  with pytest.raises(ValueError, match="Unverified"):
    teacher_files()
  (tmp_path / "teacher.sha256").write_text(f"{sha(a0.native)}  {a0.native.name}\n")
  with pytest.raises(ValueError, match="revision"):
    teacher_files()


def test_a1_rejects_another_ik_commit_with_valid_seal(installed_pair, monkeypatch):
  # A rebuild can change the IK kernel without changing the stream ABI or A1 name.
  monkeypatch.setattr(teacher_module, "A1_IK_COMMIT", "0" * 40)
  with pytest.raises(ValueError, match="Stale A1 IK"):
    teacher_files()


def test_a1_timing_feedforward_and_applied_receipt(installed_pair):
  _, a1 = installed_pair
  row = RECORDINGS[0]
  home = Path(os.getenv("MZ2603_LAB_HOME", Path.home() / "mjlab_mz2603"))
  sample = home / "artifacts/mz2603_validation_68_slerp" / f"{row['id']}.npz"
  if not sample.is_file():
    pytest.skip("Requires the first frozen Validation68 input")
  assert sha(sample) == row["input_sha256"]
  ep = read_npz(sample)
  events = ep.buffer()
  with a1.open(origin_ns=ep.origin_ns) as (teacher, executor):
    first = None
    receipt = None
    for i in range(18):
      t = i * CONTROL_NS
      q, v = ep.q0.copy(), ep.v0.copy()
      if i == 17:
        # Change the measured waist and both arms together. The reference
        # executor below can only see target q/v/a, never this feedback.
        q[[1, 3, 10]] += [0.015, 0.02, -0.02]
        v[[1, 3, 10]] += [-0.1, 0.2, -0.2]
      tick = teacher.teacher_tick(t, q, v, events.advance(t))
      assert tick.acceleration.shape == (16,) and tick.command_valid
      assert tick.ik_events[0].stamp_ns == t and tick.ik_events[0].admitted
      if i == 0:
        first = tick
      if i >= 5:
        assert np.all(tick.status == Status.TRACKING)
        assert np.all(tick.period_ns == CONTROL_NS) and np.all(
          tick.reference_count == 4
        )
        stamps = t - 25_000_000 + np.arange(4) * CONTROL_NS
        np.testing.assert_array_equal(
          tick.reference_stamp_ns[:, :4], np.tile(stamps, (16, 1))
        )
      if i == 11:
        assert receipt is not None
        np.testing.assert_allclose(tick.position_start, receipt.position, atol=1e-10)
        np.testing.assert_allclose(tick.velocity_start, receipt.velocity, atol=1e-10)
        np.testing.assert_array_equal(tick.previous_acceleration, receipt.acceleration)
      requested = tick.acceleration.copy()
      if i == 10:
        with pytest.raises(ValueError):
          executor.execute(tick, requested[:-1])
        with pytest.raises((ValueError, RuntimeError)):
          executor.execute(tick, np.full(16, np.nan))
        requested[[8, 15]] = [120, -120]
      receipt = executor.execute(tick, requested)
      if i == 10:
        np.testing.assert_allclose(receipt.acceleration[[8, 15]], [80, -80])
      else:
        for key in ("position", "velocity", "acceleration", "effort"):
          np.testing.assert_allclose(
            getattr(receipt, key), getattr(tick, key), rtol=0, atol=1e-9
          )
      teacher.commit(receipt)
    teacher.reset()
    events.reset()
    reset = teacher.teacher_tick(0, ep.q0, ep.v0, events.advance(0))
    assert first is not None
    np.testing.assert_array_equal(
      reset.previous_acceleration, first.previous_acceleration
    )
    np.testing.assert_array_equal(
      reset.ik_events[0].position, first.ik_events[0].position
    )
    np.testing.assert_array_equal(reset.effort, first.effort)
