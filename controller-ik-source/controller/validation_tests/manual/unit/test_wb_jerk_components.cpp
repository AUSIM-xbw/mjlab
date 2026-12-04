#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <thread>

#include <Eigen/Dense>

#include "wb_jerk_mpc.hpp"

namespace {

JointJerkMpcConfig oneJointConfig() {
  JointJerkMpcConfig config;
  config.horizon = 8;
  config.dt = 0.02;
  config.solve_time_limit_sec = 0.1;
  config.state_lower.resize(3);
  config.state_upper.resize(3);
  config.state_lower << -2.0, -1.0, -3.0;
  config.state_upper << 2.0, 1.0, 3.0;
  config.jerk_lower = Eigen::VectorXd::Constant(1, -20.0);
  config.jerk_upper = Eigen::VectorXd::Constant(1, 20.0);
  return config;
}

TEST(JointBrakingModelTest, RejectsInvalidLimits) {
  EXPECT_THROW(JointBrakingModel(0.0, -1, 1, 1, 1, 1), std::invalid_argument);
  EXPECT_THROW(JointBrakingModel(0.02, 1, -1, 1, 1, 1), std::invalid_argument);
  EXPECT_THROW(JointBrakingModel(0.02, -1, 1, 0, 1, 1), std::invalid_argument);
  EXPECT_THROW(JointBrakingModel(0.02, -1, 1, 1, 0, 1), std::invalid_argument);
  EXPECT_THROW(JointBrakingModel(0.02, -1, 1, 1, 1, 0), std::invalid_argument);
  EXPECT_THROW(JointBrakingModel(0.02, -1, 1, 1, 1,
                                 std::numeric_limits<double>::infinity()),
               std::invalid_argument);
}

TEST(JointBrakingModelTest, CertifiesLimitsAndProducesFallback) {
  JointBrakingModel model(0.02, -2.0, 2.0, 1.0, 3.0, 20.0);
  EXPECT_FALSE(model.facets().empty());
  EXPECT_TRUE(model.certifiesPosition(-2.1, 2.1));
  EXPECT_FALSE(model.certifiesPosition(-1.9, 2.1));
  EXPECT_TRUE(model.certifiesDerivatives(1.1, 3.1));
  EXPECT_FALSE(model.certifiesDerivatives(0.9, 3.1));

  bool feasible = false;
  EXPECT_NEAR(model.jerk(Eigen::Vector3d::Zero(), feasible), 0.0, 1e-12);
  EXPECT_TRUE(feasible);
  EXPECT_LE(std::abs(model.jerk(Eigen::Vector3d(0.0, 0.2, 0.0), feasible)), 20.0);
  EXPECT_TRUE(feasible);
  EXPECT_LE(std::abs(model.jerk(Eigen::Vector3d(10.0, 4.0, 8.0), feasible)), 20.0);
  EXPECT_FALSE(feasible);

  Eigen::Vector3d invalid = Eigen::Vector3d::Zero();
  invalid(0) = std::numeric_limits<double>::quiet_NaN();
  (void)model.jerk(invalid, feasible);
  EXPECT_FALSE(feasible);
}

TEST(JointBrakingModelTest, SupportsEffectivelyUnboundedPosition) {
  JointBrakingModel model(0.02, -1e6, 1e6, 1.0, 3.0, 20.0);
  EXPECT_FALSE(model.facets().empty());
  EXPECT_FALSE(model.certifiesPosition(-2e6, 2e6));
  EXPECT_TRUE(model.certifiesDerivatives(1.0, 3.0));
}

TEST(MpcExecutorStateTest, IntegratesAndTracksSteps) {
  Eigen::VectorXd state(6), jerk(2);
  state << 1.0, -1.0, 0.5, -0.5, 2.0, -2.0;
  jerk << 3.0, -3.0;
  const auto next = MpcExecutorState::integrated(state, jerk, 0.1);
  EXPECT_NEAR(next(0), 1.0605, 1e-12);
  EXPECT_NEAR(next(1), -1.0605, 1e-12);
  EXPECT_NEAR(next(2), 0.715, 1e-12);
  EXPECT_NEAR(next(3), -0.715, 1e-12);
  EXPECT_NEAR(next(4), 2.3, 1e-12);
  EXPECT_NEAR(next(5), -2.3, 1e-12);

  MpcExecutorState executor;
  executor.initialize(state);
  executor.advance(jerk, 0.1);
  EXPECT_EQ(executor.step(), 1u);
  EXPECT_TRUE(executor.state().isApprox(next));
  executor.clear();
  EXPECT_EQ(executor.step(), 0u);
  EXPECT_EQ(executor.state().size(), 0);
}

TEST(MpcExecutorStateTest, RejectsInvalidStateAndStep) {
  MpcExecutorState executor;
  EXPECT_THROW(executor.initialize(Eigen::VectorXd()), std::invalid_argument);
  EXPECT_THROW(executor.initialize(Eigen::VectorXd::Zero(2)), std::invalid_argument);
  Eigen::VectorXd invalid = Eigen::VectorXd::Zero(3);
  invalid(0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(executor.initialize(invalid), std::invalid_argument);
  EXPECT_THROW(MpcExecutorState::integrated(Eigen::VectorXd::Zero(3),
                                            Eigen::VectorXd(), 0.1),
               std::invalid_argument);
  EXPECT_THROW(MpcExecutorState::integrated(Eigen::VectorXd::Zero(4),
                                            Eigen::VectorXd::Zero(1), 0.1),
               std::invalid_argument);
  EXPECT_THROW(MpcExecutorState::integrated(Eigen::VectorXd::Zero(3),
                                            Eigen::VectorXd::Zero(1), 0.0),
               std::invalid_argument);
}

TEST(TrajectoryReferenceTest, RejectsMalformedReferences) {
  EXPECT_THROW(TrajectoryReference({}, Eigen::MatrixXd(1, 0), {1.0}, 0.2),
               std::invalid_argument);
  EXPECT_THROW(TrajectoryReference({0, 1}, Eigen::MatrixXd::Zero(1, 1), {1}, 0.2),
               std::invalid_argument);
  EXPECT_THROW(TrajectoryReference({0}, Eigen::MatrixXd::Zero(2, 1), {1}, 0.2),
               std::invalid_argument);
  EXPECT_THROW(TrajectoryReference({0}, Eigen::MatrixXd::Zero(1, 1), {1}, 0.0),
               std::invalid_argument);
  EXPECT_THROW(TrajectoryReference({0, 0}, Eigen::MatrixXd::Zero(1, 2), {1}, 0.2),
               std::invalid_argument);
  EXPECT_THROW(TrajectoryReference({0}, Eigen::MatrixXd::Zero(1, 1), {1}, 0.2,
                                   {false, true}),
               std::invalid_argument);
}

TEST(TrajectoryReferenceTest, SamplesSingleAndTwoPointCurves) {
  Eigen::MatrixXd single(1, 1);
  single << 3.0;
  TrajectoryReference constant({2.0}, single, {1.0}, 0.2);
  EXPECT_DOUBLE_EQ(constant.sample(0, -10), 3.0);
  EXPECT_DOUBLE_EQ(constant.sample(0, 10), 3.0);
  EXPECT_EQ(constant.joints(), 1u);
  EXPECT_EQ(constant.points(), 1u);
  EXPECT_DOUBLE_EQ(constant.duration(), 0.0);

  Eigen::MatrixXd two(1, 2);
  two << 0.0, 2.0;
  TrajectoryReference curve({0, 1}, two, {3}, 0.2);
  const auto mid = curve.kinematics(0, 0.5);
  EXPECT_GT(mid.q, 0.0);
  EXPECT_LT(mid.q, 2.0);
  EXPECT_GT(mid.v, 0.0);
  EXPECT_DOUBLE_EQ(curve.sample(0, -0.1), 0.0);
  EXPECT_DOUBLE_EQ(curve.sample(0, 1.1), 2.0);
  EXPECT_THROW(curve.sample(1, 0.5), std::out_of_range);
  EXPECT_THROW(curve.sample(0, std::numeric_limits<double>::quiet_NaN()),
               std::out_of_range);
}

TEST(TrajectoryReferenceTest, HandlesTurningPointsAndLinearJoints) {
  Eigen::MatrixXd positions(3, 4);
  positions << 0, 1, 2, 3, 0, 2, 1, 1.5, 0, 1, 4, 9;
  TrajectoryReference reference({0, 1, 2, 3}, positions, {10, 10, 10}, 0.2,
                                {false, false, true});
  const auto smooth = reference.kinematics(0, 1.5);
  EXPECT_GT(smooth.q, 1.0);
  EXPECT_LT(smooth.q, 2.0);
  EXPECT_TRUE(std::isfinite(smooth.a));
  EXPECT_TRUE(std::isfinite(smooth.jerk));
  const auto turning = reference.kinematics(1, 1.0);
  EXPECT_NEAR(turning.q, 2.0, 1e-12);
  EXPECT_NEAR(turning.v, 0.0, 1e-12);
  const auto linear = reference.kinematics(2, 1.5);
  EXPECT_DOUBLE_EQ(linear.q, 2.5);
  EXPECT_DOUBLE_EQ(linear.v, 3.0);
  EXPECT_DOUBLE_EQ(linear.a, 0.0);
  EXPECT_DOUBLE_EQ(linear.jerk, 0.0);
}

TEST(ReferenceSamplerTest, BuildsWindowAndRejectsBadInputs) {
  Eigen::MatrixXd positions(2, 3);
  positions << 0, 1, 2, 2, 1, 0;
  TrajectoryReference reference({0, 1, 2}, positions, {2, 2}, 0.2, {true, true});
  const auto zero = Eigen::VectorXd::Zero(2);
  const auto window = ReferenceSampler::positions(reference, {1, 0}, 0, 3, 0.5,
                                                   zero, zero);
  ASSERT_EQ(window.rows(), 6);
  ASSERT_EQ(window.cols(), 3);
  EXPECT_DOUBLE_EQ(window(0, 0), 1.5);
  EXPECT_DOUBLE_EQ(window(1, 0), 0.5);
  EXPECT_DOUBLE_EQ(window(2, 0), -1.0);
  EXPECT_DOUBLE_EQ(window(3, 0), 1.0);
  EXPECT_TRUE(window.bottomRows(2).isZero());
  EXPECT_THROW(ReferenceSampler::positions(reference, {0}, 0, 0, 0.1,
                                            Eigen::VectorXd::Zero(1),
                                            Eigen::VectorXd::Zero(1)),
               std::invalid_argument);
  EXPECT_THROW(ReferenceSampler::positions(reference, {0}, 0, 1, 0.0,
                                            Eigen::VectorXd::Zero(1),
                                            Eigen::VectorXd::Zero(1)),
               std::invalid_argument);
  Eigen::VectorXd invalid(1);
  invalid << std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(ReferenceSampler::positions(reference, {0}, 0, 1, 0.1,
                                            Eigen::VectorXd::Zero(1), invalid),
               std::invalid_argument);
}

TEST(JointJerkMpcTest, ValidatesConfigurationAndSettings) {
  JointJerkMpc mpc;
  Eigen::MatrixXd states, jerks;
  EXPECT_THROW(mpc.solve(Eigen::VectorXd(), Eigen::MatrixXd(), Eigen::MatrixXd(),
                         states, jerks),
               std::logic_error);
  auto config = oneJointConfig();
  config.horizon = 0;
  EXPECT_THROW(mpc.configure(config), std::invalid_argument);
  config = oneJointConfig();
  config.jerk_upper.resize(0);
  EXPECT_THROW(mpc.configure(config), std::invalid_argument);
  config = oneJointConfig();
  config.solve_time_limit_sec = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(mpc.configure(config), std::invalid_argument);
  EXPECT_THROW(mpc.setIterationLimit(10), std::invalid_argument);
}

TEST(JointJerkMpcTest, ConfiguresSolvesAndWarmStarts) {
  JointJerkMpc mpc;
  const auto config = oneJointConfig();
  ASSERT_NO_THROW(mpc.configure(config));
  EXPECT_THROW(mpc.setIterationLimit(0), std::invalid_argument);
  EXPECT_THROW(mpc.setIterationLimit(10, 0.0, 1e-5), std::invalid_argument);
  ASSERT_NO_THROW(mpc.setIterationLimit(10000, 1e-4, 1e-4));

  Eigen::MatrixXd states, jerks;
  const auto bad = mpc.solve(Eigen::VectorXd::Zero(2),
                             Eigen::MatrixXd::Zero(3, config.horizon),
                             Eigen::MatrixXd::Zero(1, config.horizon), states, jerks);
  EXPECT_FALSE(bad.successful);
  Eigen::MatrixXd reference = Eigen::MatrixXd::Zero(3, config.horizon);
  reference.row(0).setConstant(0.1);
  const auto jerk_reference = Eigen::MatrixXd::Zero(1, config.horizon);
  const auto result = mpc.solve(Eigen::VectorXd::Zero(3), reference,
                                jerk_reference, states, jerks);
  ASSERT_TRUE(result.successful) << result.solver_status;
  EXPECT_EQ(states.rows(), 3);
  EXPECT_EQ(states.cols(), config.horizon);
  EXPECT_TRUE(states.allFinite());
  EXPECT_TRUE(jerks.allFinite());
  const auto warm = mpc.solve(states.col(0), reference, jerk_reference, states, jerks);
  EXPECT_TRUE(warm.successful) << warm.solver_status;

  Eigen::VectorXd outside = Eigen::VectorXd::Zero(3);
  outside(0) = 1000.0;
  const auto infeasible = mpc.solve(outside, reference, jerk_reference, states, jerks);
  EXPECT_FALSE(infeasible.successful);
}

class WbJerkMpcLifecycleTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!rclcpp::ok()) rclcpp::init(0, nullptr);
  }
  static void TearDownTestSuite() {
    if (rclcpp::ok()) rclcpp::shutdown();
  }
  void SetUp() override {
    node_ = std::make_shared<rclcpp::Node>("wb_jerk_mpc_lifecycle_ut");
    params_.wb_dt = 0.02;
    params_.wb_limits_ready = true;
    params_.vx_limit = 0.5;
    params_.vy_limit = 0.4;
    params_.omega_z_limit = 1.0;
    params_.max_accel_x = 1.0;
    params_.max_accel_y = 1.0;
    params_.max_domega = 2.0;
    params_.body_joint_limit_map["Larm1_Joint"] =
        JointLimitConfig{-2.0, 2.0, 2.0, 5.0};
    for (const auto& name : kGripperJointNames)
      params_.body_joint_limit_map[name] = JointLimitConfig{0.0, 1.0, 10.0, 100.0};
  }

  WbRuntimeData armRuntime(bool stop = false) const {
    WbRuntimeData runtime;
    runtime.stop_requested = stop;
    runtime.received_steady_sec = steady_;
    runtime.received_ros_sec = 10.0;
    runtime.traj.joint_names = {"Larm1_Joint"};
    runtime.body_joint_names = runtime.traj.joint_names;
    runtime.joint_name_to_index["Larm1_Joint"] = 0;
    for (int index = 0; index < 5; ++index) {
      trajectory_msgs::msg::JointTrajectoryPoint point;
      point.positions = {0.05 * index};
      point.velocities = {0.0};
      point.time_from_start.nanosec = static_cast<uint32_t>((index + 1) * 20000000);
      runtime.traj.points.push_back(point);
    }
    return runtime;
  }

  FeedbackSnapshot armFeedback() const {
    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    feedback.body_state_vel["Larm1_Joint"] = 0.0;
    feedback.body_state_received_steady_sec["Larm1_Joint"] = steady_;
    feedback.body_state_sample_ros_sec["Larm1_Joint"] = 10.0;
    return feedback;
  }

  std::shared_ptr<rclcpp::Node> node_;
  WbParams params_;
  double steady_ = 100.0;
};

TEST_F(WbJerkMpcLifecycleTest, ArmLifecycleCoversSolveStopFaultAndReset) {
  WbJerkMpc mpc(*node_, params_, [&] { return steady_; });
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  geometry_msgs::msg::Twist base_velocity;
  bool has_base = false;
  bool base_direct = false;
  auto feedback = armFeedback();

  EXPECT_FALSE(mpc.read(command, aux, base_velocity, has_base, base_direct, 10.0, feedback));
  EXPECT_FALSE(mpc.submit(WbRuntimeData{}, 10.0, feedback));
  auto malformed = armRuntime();
  malformed.joint_name_to_index.clear();
  EXPECT_FALSE(mpc.submit(malformed, 10.0, feedback));

  ASSERT_TRUE(mpc.submit(armRuntime(), 10.0, feedback));
  ASSERT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 10.0, feedback));
  ASSERT_EQ(command.name, std::vector<std::string>{"Larm1_Joint"});
  EXPECT_TRUE(std::isfinite(command.position.front()));
  EXPECT_FALSE(has_base);

  mpc.solve(10.0, feedback);
  steady_ += 0.02;
  feedback.body_state_received_steady_sec["Larm1_Joint"] = steady_;
  command = sensor_msgs::msg::JointState();
  EXPECT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 10.02, feedback));

  auto rolling = armRuntime();
  rolling.received_steady_sec = steady_;
  ASSERT_TRUE(mpc.submit(rolling, 10.02, feedback));
  mpc.requestSolve(feedback);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));

  auto stop = armRuntime(true);
  stop.received_steady_sec = steady_;
  ASSERT_TRUE(mpc.submit(stop, 10.02, feedback));
  steady_ += 0.02;
  feedback.body_state_received_steady_sec["Larm1_Joint"] = steady_;
  EXPECT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 10.04, feedback));

  steady_ += 1.0;
  command = sensor_msgs::msg::JointState();
  EXPECT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 11.04, feedback));
  ASSERT_FALSE(command.position.empty());
  EXPECT_TRUE(std::isnan(command.position.back()));

  mpc.reset();
  EXPECT_FALSE(mpc.read(command, aux, base_velocity, has_base, base_direct, 11.04, feedback));
}

TEST_F(WbJerkMpcLifecycleTest, BaseGripperAndDirectVelocityOutputsAreSupported) {
  WbJerkMpc mpc(*node_, params_, [&] { return steady_; });
  WbRuntimeData runtime;
  runtime.received_steady_sec = steady_;
  runtime.traj.joint_names = {"base_x_joint", "base_y_joint", "base_yaw_joint",
                              kGripperJointNames[0]};
  for (size_t index = 0; index < runtime.traj.joint_names.size(); ++index)
    runtime.joint_name_to_index[runtime.traj.joint_names[index]] = index;
  for (int index = 0; index < 4; ++index) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {0.1 * index, -0.05 * index, 0.02 * index, 0.25 * index};
    point.velocities.assign(4, 0.0);
    point.time_from_start.nanosec = static_cast<uint32_t>((index + 1) * 20000000);
    runtime.traj.points.push_back(point);
  }
  FeedbackSnapshot feedback;
  feedback.has_odom = true;
  feedback.base_x = 0.0;
  feedback.base_y = 0.0;
  feedback.base_yaw = 0.0;
  ASSERT_TRUE(mpc.submit(runtime, 20.0, feedback));

  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  geometry_msgs::msg::Twist base_velocity;
  bool has_base = false;
  bool base_direct = false;
  ASSERT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 20.0, feedback));
  EXPECT_TRUE(has_base);
  EXPECT_FALSE(base_direct);
  ASSERT_EQ(command.name.size(), 1u);
  EXPECT_EQ(command.name.front(), kGripperJointNames[0]);

  mpc.reset();
  WbRuntimeData direct = armRuntime();
  direct.traj.joint_names = {kGripperJointNames[0]};
  direct.body_joint_names.clear();
  direct.joint_name_to_index.clear();
  direct.joint_name_to_index[kGripperJointNames[0]] = 0;
  direct.rm_ctrl_cmd_vel = std::make_shared<geometry_msgs::msg::Twist>();
  direct.rm_ctrl_cmd_vel->linear.x = 0.2;
  for (auto& point : direct.traj.points) point.positions = {0.5};
  ASSERT_TRUE(mpc.submit(direct, 20.0, feedback));
  command = sensor_msgs::msg::JointState();
  has_base = false;
  ASSERT_TRUE(mpc.read(command, aux, base_velocity, has_base, base_direct, 20.0, feedback));
  EXPECT_TRUE(has_base);
  EXPECT_TRUE(base_direct);
}

}  // namespace
