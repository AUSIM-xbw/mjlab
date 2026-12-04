#include "mpc_runtime_contract_fixture.hpp"

namespace runtime_contract {
TEST_F(MpcRuntimeContract, WheelValidationRejectsMissingAndNonfiniteFeedback) {
  auto& wheel = *controller_->wheel_odom_;
  EXPECT_FALSE(wheel.readAndValidateBodyState());
  auto message = std::make_shared<sensor_msgs::msg::JointState>();
  message->name = {kSteerJointNames[0]};
  message->position = {0.0};
  message->velocity = {0.0};
  controller_->BodyStateCallback(message);
  EXPECT_FALSE(wheel.readAndValidateBodyState());
  *message = FullFeedback(0.3);
  controller_->BodyStateCallback(message);
  ASSERT_TRUE(wheel.readAndValidateBodyState());
  const auto valid_velocity = wheel.hub_vel_raw_;
  message->position[JointIndex(*message, kHubJointNames[0])] =
      std::numeric_limits<double>::quiet_NaN();
  controller_->BodyStateCallback(message);
  EXPECT_FALSE(wheel.readAndValidateBodyState());
  EXPECT_EQ(wheel.hub_vel_raw_, valid_velocity);
}

TEST_F(MpcRuntimeContract, WheelForwardKinematicsRecoversStraightAndLateralMotion) {
  constexpr double kSpeed = 0.3;
  auto& wheel = *controller_->wheel_odom_;
  auto message = std::make_shared<sensor_msgs::msg::JointState>(FullFeedback(kSpeed));
  controller_->BodyStateCallback(message);
  ASSERT_TRUE(wheel.readAndValidateBodyState());
  wheel.computeWheelVelocities();
  wheel.computeBodyTwist();
  EXPECT_NEAR(wheel.body_vx_, kSpeed, kTolerance);
  EXPECT_NEAR(wheel.body_vy_, 0.0, kTolerance);
  EXPECT_NEAR(wheel.body_omega_, 0.0, kTolerance);
  for (const auto& joint : kSteerJointNames)
    message->position[JointIndex(*message, joint)] = -M_PI / 2.0;
  controller_->BodyStateCallback(message);
  ASSERT_TRUE(wheel.readAndValidateBodyState());
  wheel.computeWheelVelocities();
  wheel.computeBodyTwist();
  EXPECT_NEAR(wheel.body_vx_, 0.0, kTolerance);
  EXPECT_NEAR(wheel.body_vy_, kSpeed, kTolerance);
  EXPECT_NEAR(wheel.body_omega_, 0.0, kTolerance);
}

TEST_F(MpcRuntimeContract, WheelLeastSquaresRecoversAngularSpeedAndSign) {
  constexpr double kOmega = 0.5;
  auto& wheel = *controller_->wheel_odom_;
  for (size_t index = 0; index < wheel.wheel_pos_.size(); ++index) {
    wheel.wheel_vx_[index] = -wheel.wheel_pos_[index][1] * kOmega;
    wheel.wheel_vy_[index] = wheel.wheel_pos_[index][0] * kOmega;
  }
  wheel.computeBodyTwist();
  EXPECT_NEAR(wheel.body_vx_, 0.0, kTolerance);
  EXPECT_NEAR(wheel.body_vy_, 0.0, kTolerance);
  EXPECT_NEAR(wheel.body_omega_, kOmega * wheel.omega_z_direction_sign_, kTolerance);
  wheel.wheel_pos_ = {};
  wheel.computeBodyTwist();
  EXPECT_DOUBLE_EQ(wheel.body_omega_, 0.0);
}

TEST_F(MpcRuntimeContract, WheelDeadbandsRejectStationaryNoise) {
  auto& wheel = *controller_->wheel_odom_;
  const double noise = wheel.hub_velocity_deadband_rad_s_ / 2.0;
  wheel.hub_vel_raw_.fill(noise);
  wheel.computeWheelVelocities();
  wheel.computeBodyTwist();
  EXPECT_DOUBLE_EQ(wheel.body_vx_, 0.0);
  EXPECT_DOUBLE_EQ(wheel.body_vy_, 0.0);
  EXPECT_DOUBLE_EQ(wheel.body_omega_, 0.0);
  EXPECT_DOUBLE_EQ(wheel.applyDeadband(0.1, 0.0), 0.1);
  EXPECT_DOUBLE_EQ(wheel.applyDeadband(0.1, 0.1), 0.1);
  EXPECT_DOUBLE_EQ(wheel.applyDeadband(-0.01, 0.1), 0.0);
}

TEST_F(MpcRuntimeContract, WheelIntegrationUsesMidpointAndWrapsHeading) {
  constexpr double kDt = 0.2;
  auto& wheel = *controller_->wheel_odom_;
  wheel.body_vx_ = 0.5;
  wheel.body_vy_ = 0.2;
  wheel.body_omega_ = 0.4;
  wheel.integrateOdom(kDt);
  const double midpoint = wheel.body_omega_ * kDt / 2.0;
  EXPECT_NEAR(wheel.odom_x_,
              (wheel.body_vx_ * std::cos(midpoint) - wheel.body_vy_ * std::sin(midpoint)) * kDt,
              kTolerance);
  EXPECT_NEAR(wheel.odom_y_,
              (wheel.body_vx_ * std::sin(midpoint) + wheel.body_vy_ * std::cos(midpoint)) * kDt,
              kTolerance);
  wheel.odom_theta_ = M_PI;
  wheel.integrateOdom(kDt);
  EXPECT_LT(wheel.odom_theta_, M_PI);
  wheel.odom_theta_ = -M_PI;
  wheel.body_omega_ = -0.4;
  wheel.integrateOdom(kDt);
  EXPECT_GT(wheel.odom_theta_, -M_PI);
}

TEST_F(MpcRuntimeContract, WheelPathHasDistanceGateBoundedFifoAndReset) {
  auto& wheel = *controller_->wheel_odom_;
  wheel.path_max_size_ = 2;
  ASSERT_TRUE(wheel.recordPathIfNeeded());
  EXPECT_FALSE(wheel.recordPathIfNeeded());
  wheel.odom_x_ = 1.0;
  ASSERT_TRUE(wheel.recordPathIfNeeded());
  wheel.odom_x_ = 2.0;
  ASSERT_TRUE(wheel.recordPathIfNeeded());
  ASSERT_EQ(wheel.path_poses_.size(), 2u);
  EXPECT_DOUBLE_EQ(wheel.path_poses_.front().pose.position.x, 1.0);
  wheel.publishOdometry();
  wheel.publishWheelVelocity();
  wheel.publishPath();
  wheel.cleanSignCallback(std::make_shared<std_msgs::msg::Int8>());
  EXPECT_TRUE(wheel.reset_requested_.exchange(false));
  wheel.resetOdometry();
  EXPECT_TRUE(wheel.path_poses_.empty());
  EXPECT_DOUBLE_EQ(wheel.odom_x_, 0.0);
  EXPECT_DOUBLE_EQ(wheel.odom_y_, 0.0);
  EXPECT_DOUBLE_EQ(wheel.odom_theta_, 0.0);
}

TEST_F(MpcRuntimeContract, WheelParameterFallbacksRetainFiniteOperationalDefaults) {
  auto& wheel = *controller_->wheel_odom_;
  controller_->set_parameters({rclcpp::Parameter("wheel_odom.rate_hz", -1.0),
      rclcpp::Parameter("wheel_odom.path_max_size", 0),
      rclcpp::Parameter("wheel_odom.path_min_distance", -1.0),
      rclcpp::Parameter("wheel_odom.hub_velocity_deadband_rad_s", -1.0),
      rclcpp::Parameter("wheel_odom.body_vx_deadband", -1.0),
      rclcpp::Parameter("wheel_odom.body_vy_deadband", -1.0),
      rclcpp::Parameter("wheel_odom.body_omega_deadband", -1.0)});
  wheel.loadParams();
  EXPECT_DOUBLE_EQ(wheel.rate_hz_, 100.0);
  EXPECT_EQ(wheel.path_max_size_, 1u);
  EXPECT_DOUBLE_EQ(wheel.path_min_distance_, 0.1);
  EXPECT_DOUBLE_EQ(wheel.hub_velocity_deadband_rad_s_, 0.03);
  EXPECT_DOUBLE_EQ(wheel.body_vx_deadband_, 0.002);
  EXPECT_DOUBLE_EQ(wheel.body_vy_deadband_, 0.002);
  EXPECT_DOUBLE_EQ(wheel.body_omega_deadband_, 0.005);
}
}  // namespace runtime_contract
