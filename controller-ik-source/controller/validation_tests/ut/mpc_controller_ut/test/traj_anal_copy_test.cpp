#include "traj_anal.h"

#include <gtest/gtest.h>

namespace {

TrajAnal makeTestTrajectory() {
  TrajAnal traj;
  traj.setRes(0.1, 10.0);

  const Eigen::Vector3d start_state(0.0, 0.0, 0.0);
  Eigen::Matrix<double, 2, 3> init_state = Eigen::Matrix<double, 2, 3>::Zero();
  Eigen::Matrix<double, 2, 3> final_state = Eigen::Matrix<double, 2, 3>::Zero();
  Eigen::MatrixXd inner_points(2, 0);
  Eigen::VectorXd piece_times(1);

  final_state(0, 0) = 0.0;
  final_state(1, 0) = 1.0;
  piece_times(0) = 1.0;

  traj.setTraj(start_state, init_state, final_state, inner_points, piece_times);
  return traj;
}

void expectSameTrajectory(TrajAnal& lhs, TrajAnal& rhs) {
  EXPECT_NEAR(lhs.get_traj_duration(), rhs.get_traj_duration(), 1e-9);
  ASSERT_EQ(lhs.get_state_sequence_().size(), rhs.get_state_sequence_().size());

  for (size_t i = 0; i < lhs.get_state_sequence_().size(); ++i) {
    EXPECT_TRUE(lhs.get_state_sequence_()[i].isApprox(rhs.get_state_sequence_()[i], 1e-9));
  }

  EXPECT_TRUE(lhs.getPstate(0.0).isApprox(rhs.getPstate(0.0), 1e-9));
  EXPECT_TRUE(lhs.getPstate(0.5).isApprox(rhs.getPstate(0.5), 1e-9));
}

}  // namespace

TEST(TrajAnalCopyTest, CopyConstructorKeepsTrajectoryState) {
  TrajAnal original = makeTestTrajectory();
  TrajAnal copied(original);

  expectSameTrajectory(original, copied);
}

TEST(TrajAnalCopyTest, CopyAssignmentKeepsTrajectoryState) {
  TrajAnal original = makeTestTrajectory();
  TrajAnal assigned;

  assigned = original;

  expectSameTrajectory(original, assigned);
}

TEST(TrajAnalCopyTest, MoveConstructorKeepsTrajectoryState) {
  TrajAnal original = makeTestTrajectory();
  TrajAnal expected(original);
  TrajAnal moved(std::move(original));

  expectSameTrajectory(expected, moved);
}

