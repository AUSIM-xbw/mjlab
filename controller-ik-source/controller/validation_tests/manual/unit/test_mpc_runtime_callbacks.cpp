#include "mpc_runtime_contract_fixture.hpp"

namespace runtime_contract {
TEST_F(MpcRuntimeContract, NativeProfileCreatesAllRuntimeResources) {
  EXPECT_TRUE(controller_->ddr_chain_);
  EXPECT_TRUE(controller_->wb_chain_);
  EXPECT_TRUE(controller_->viservo_chain_);
  EXPECT_TRUE(controller_->forcectrl_processor_);
  EXPECT_TRUE(controller_->forcectrl_processor_enabled_);
  EXPECT_TRUE(controller_->wheel_odom_);
  EXPECT_FALSE(controller_->solve_thread_.joinable());
  EXPECT_FALSE(controller_->publish_thread_.joinable());
  EXPECT_FALSE(controller_->odom_thread_.joinable());
  EXPECT_EQ(controller_->body_state_sub_->get_topic_name(),
            controller_->body_state_topic_);
  EXPECT_EQ(controller_->body_cmd_pub_->get_topic_name(), controller_->body_cmd_topic_);
  EXPECT_GT(controller_->solve_rate_hz_, 0.0);
  EXPECT_GT(controller_->publish_rate_hz_, 0.0);
}

TEST_F(MpcRuntimeContract, BodyBoundaryRejectsMalformedFeedbackAndKeepsSnapshot) {
  auto invalid = std::make_shared<sensor_msgs::msg::JointState>();
  controller_->BodyStateCallback(invalid);
  EXPECT_FALSE(controller_->inbox_.bodyStateSnapshot());
  invalid->name = {"Head1_Joint", "Head2_Joint"};
  invalid->position = {kArmTarget};
  controller_->BodyStateCallback(invalid);
  EXPECT_FALSE(controller_->inbox_.bodyStateSnapshot());
  invalid->position.push_back(kArmTarget);
  invalid->velocity = {kArmSpeed};
  controller_->BodyStateCallback(invalid);
  EXPECT_FALSE(controller_->inbox_.bodyStateSnapshot());
  invalid->velocity.clear();
  controller_->BodyStateCallback(invalid);
  const auto snapshot = controller_->inbox_.bodyStateSnapshot();
  ASSERT_TRUE(snapshot);
  EXPECT_DOUBLE_EQ(snapshot->body_state_pos.at("Head1_Joint"), kArmTarget);
  invalid->position.clear();
  controller_->BodyStateCallback(invalid);
  EXPECT_EQ(controller_->inbox_.bodyStateSnapshot()->body_state_pos, snapshot->body_state_pos);
}

TEST_F(MpcRuntimeContract, OdomCallbackExtractsPoseAndFeedbackState) {
  constexpr double kYaw = 0.7;
  auto odom = std::make_shared<nav_msgs::msg::Odometry>();
  odom->pose.pose.position.x = 2.0;
  odom->pose.pose.position.y = -3.0;
  tf2::Quaternion rotation;
  rotation.setRPY(0.0, 0.0, kYaw);
  odom->pose.pose.orientation = tf2::toMsg(rotation);
  controller_->OdomCallback(odom);
  controller_->BodyStateCallback(
      std::make_shared<sensor_msgs::msg::JointState>(FullFeedback()));
  FeedbackSnapshot feedback;
  WorkChainState state;
  UpperHoldState hold;
  controller_->updateFeedbackAndState(feedback, state, hold);
  EXPECT_TRUE(feedback.has_odom);
  EXPECT_TRUE(feedback.has_body_state);
  EXPECT_DOUBLE_EQ(feedback.base_x, 2.0);
  EXPECT_DOUBLE_EQ(feedback.base_y, -3.0);
  EXPECT_NEAR(feedback.base_yaw, kYaw, kTolerance);
  EXPECT_EQ(state, WorkChainState::IDLE);
  EXPECT_FALSE(feedback.has_goal);
}

TEST_F(MpcRuntimeContract, ManualAndAutoIkCallbacksRespectSharedTimelineAdmission) {
  using Source = force_control::SharedTrajectory::Source;
  SupplyOdomAndBody();
  ASSERT_TRUE(controller_->sharedTrajectory());
  auto* timeline = controller_->sharedTrajectory();
  auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  force_control::ReferenceSample sample;
  controller_->ManualIkCallback(trajectory);
  controller_->AutoIkCallback(trajectory);
  EXPECT_FALSE(timeline->sample("Larm1_Joint", kRosEpochNs, sample));
  SetState(morphi_msgs::msg::FsmState::STATE_TELEOP);
  EXPECT_EQ(timeline->source(), Source::Ik);
  controller_->ManualIkCallback(trajectory);
  trajectory->header.stamp = rclcpp::Time(kRosEpochNs + kInputStepNs);
  controller_->ManualIkCallback(trajectory);
  ASSERT_TRUE(timeline->sample("Larm1_Joint", kRosEpochNs + kInputStepNs, sample));
  EXPECT_NEAR(sample.q, kArmTarget, kTolerance);
  EXPECT_FALSE(controller_->inbox_.consumeViservoJointPosition());
  trajectory->points.front().positions.front() = -kArmTarget;
  trajectory->header.stamp = rclcpp::Time(kRosEpochNs + 2 * kInputStepNs);
  controller_->AutoIkCallback(trajectory);  // Wrong source cannot change the curve.
  ASSERT_TRUE(timeline->sample("Larm1_Joint", kRosEpochNs + kInputStepNs, sample));
  EXPECT_NEAR(sample.q, kArmTarget, kTolerance);
  SetState(morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN);
  ASSERT_EQ(controller_->sharedTrajectory(), timeline);
  EXPECT_EQ(timeline->source(), Source::AutoIk);
  controller_->AutoIkCallback(trajectory);
  trajectory->header.stamp = rclcpp::Time(kRosEpochNs + 3 * kInputStepNs);
  controller_->AutoIkCallback(trajectory);
  ASSERT_TRUE(timeline->sample("Larm1_Joint", kRosEpochNs + 3 * kInputStepNs, sample));
  EXPECT_NEAR(sample.q, -kArmTarget, kTolerance);
  EXPECT_FALSE(controller_->inbox_.consumeViservoJointPosition());
  trajectory->points.clear();
  controller_->AutoIkCallback(trajectory);
  ASSERT_TRUE(timeline->sample("Larm1_Joint", kRosEpochNs + 3 * kInputStepNs, sample));
  EXPECT_NEAR(sample.q, -kArmTarget, kTolerance);
}

TEST_F(MpcRuntimeContract, SharedModelJointOwnerKeepsBatchAndRejectsIkSources) {
  SupplyOdomAndBody();
  ASSERT_TRUE(controller_->sharedTrajectory());
  auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  trajectory->points.front().time_from_start.sec = trajectory->header.stamp.sec;
  trajectory->points.front().time_from_start.nanosec = trajectory->header.stamp.nanosec;
  controller_->WholeBodyTrajCallback(trajectory);
  EXPECT_FALSE(controller_->inbox_.consumeWbPending());
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  controller_->WholeBodyTrajCallback(trajectory);
  ASSERT_TRUE(controller_->inbox_.consumeWbPending());
  controller_->ModelIkCallback(trajectory);
  EXPECT_FALSE(controller_->inbox_.consumeModelIk());
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::Joint);
  force_control::ReferenceSample sample;
  ASSERT_TRUE(controller_->sharedTrajectory()->sample("Larm1_Joint", kRosEpochNs, sample));
  EXPECT_NEAR(sample.q, kArmTarget, kTolerance);
  SetState(morphi_msgs::msg::FsmState::STATE_MOTION);
  controller_->WbIkOverrideCallback(trajectory);
  EXPECT_FALSE(controller_->inbox_.consumeWbIkOverride());
  SetState(morphi_msgs::msg::FsmState::STATE_TELEOP);
  controller_->WholeBodyTrajCallback(trajectory);
  EXPECT_FALSE(controller_->inbox_.consumeWbPending());
}

TEST_F(MpcRuntimeContract, SharedModelIkClaimsStreamAndPreservesOwnerOnHeartbeat) {
  using Source = force_control::SharedTrajectory::Source;
  SupplyOdomAndBody();
  auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  ASSERT_EQ(controller_->sharedTrajectory()->source(), Source::None);
  controller_->ModelIkCallback(trajectory);
  ASSERT_TRUE(controller_->inbox_.consumeModelIk());
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::Ik);
  EXPECT_EQ(controller_->sharedTrajectory()->source(), Source::ModelIk);
  trajectory->header.stamp = rclcpp::Time(kRosEpochNs + kInputStepNs);
  controller_->ModelIkCallback(trajectory);
  force_control::ReferenceSample sample;
  ASSERT_TRUE(controller_->sharedTrajectory()->sample("Larm1_Joint", kRosEpochNs+kInputStepNs, sample));
  EXPECT_NEAR(sample.q, kArmTarget, kTolerance);
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  EXPECT_EQ(controller_->sharedTrajectory()->source(), Source::ModelIk);
  trajectory->points.front().positions.front() = -kArmTarget;
  controller_->WholeBodyTrajCallback(trajectory);
  controller_->AutoIkCallback(trajectory);
  controller_->ManualIkCallback(trajectory);
  EXPECT_FALSE(controller_->inbox_.consumeWbPending());
  ASSERT_TRUE(controller_->sharedTrajectory()->sample("Larm1_Joint", kRosEpochNs+kInputStepNs, sample));
  EXPECT_NEAR(sample.q, kArmTarget, kTolerance);
  SetState(morphi_msgs::msg::FsmState::STATE_NO_CONTROL);
  EXPECT_EQ(controller_->sharedTrajectory()->source(), Source::None);
  EXPECT_FALSE(controller_->inbox_.consumeModelIk());
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  trajectory->points.front().time_from_start.sec=trajectory->header.stamp.sec;
  trajectory->points.front().time_from_start.nanosec=trajectory->header.stamp.nanosec;
  controller_->WholeBodyTrajCallback(trajectory);
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::Joint);
  EXPECT_EQ(controller_->sharedTrajectory()->source(), Source::Batch);
}

TEST_F(MpcRuntimeContract, SharedModelInvalidOrStaleIkDoesNotClaimSource) {
  using Source = force_control::SharedTrajectory::Source;
  SupplyOdomAndBody();
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  auto stale = *trajectory;stale.header.stamp=rclcpp::Time(kRosEpochNs-1);
  controller_->ModelIkCallback(std::make_shared<trajectory_msgs::msg::JointTrajectory>(stale));
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::None);
  EXPECT_EQ(controller_->sharedTrajectory()->source(), Source::None);
  trajectory->points.push_back(trajectory->points.front());
  controller_->ModelIkCallback(trajectory);
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::None);
  trajectory->points.resize(1);
  trajectory->points.front().positions.assign(trajectory->joint_names.size(), NAN);
  controller_->ModelIkCallback(trajectory);
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::None);
  trajectory=std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  trajectory->points.front().time_from_start.sec=trajectory->header.stamp.sec;
  trajectory->points.front().time_from_start.nanosec=trajectory->header.stamp.nanosec;
  controller_->WholeBodyTrajCallback(trajectory);
  EXPECT_EQ(controller_->inbox_.modelSession().source, ModelControlGate::Source::Joint);
}

TEST_F(MpcRuntimeContract, SharedModelIkUsesValidatedLimitClamp) {
  SupplyOdomAndBody();
  SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
  auto trajectory=std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
  trajectory->points.front().positions.front()=1e6;
  controller_->ModelIkCallback(trajectory);
  trajectory->header.stamp=rclcpp::Time(kRosEpochNs+kInputStepNs);
  controller_->ModelIkCallback(trajectory);
  force_control::ReferenceSample sample;
  ASSERT_TRUE(controller_->sharedTrajectory()->sample("Larm1_Joint", kRosEpochNs+kInputStepNs, sample));
  const auto normalized=controller_->inbox_.consumeModelIk();
  ASSERT_TRUE(normalized);
  EXPECT_NEAR(sample.q, normalized->points.front().positions.front(), kTolerance);
  EXPECT_LT(sample.q,1e6);
}

TEST_F(MpcRuntimeContract, VelocitySourcesRespectIndependentFsmGates) {
  constexpr double kVelocity = 0.15;
  auto command = std::make_shared<geometry_msgs::msg::Twist>();
  command->linear.x = kVelocity;
  controller_->ManualCmdVelCallback(command);
  controller_->ModelCmdVelCallback(command);
  controller_->AutoCmdVelCallback(command);
  EXPECT_FALSE(controller_->inbox_.consumeViservoCmdVel());
  SetState(morphi_msgs::msg::FsmState::STATE_TELEOP_MANUAL);
  controller_->ManualCmdVelCallback(command);
  ASSERT_TRUE(controller_->inbox_.consumeViservoCmdVel());
  SetState(morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN);
  controller_->ModelCmdVelCallback(command);
  const auto model = controller_->inbox_.consumeViservoCmdVel();
  ASSERT_TRUE(model);
  EXPECT_DOUBLE_EQ(model->linear.x, kVelocity);
  SetState(morphi_msgs::msg::FsmState::STATE_TRACK_EXEC);
  controller_->AutoCmdVelCallback(command);
  ASSERT_TRUE(controller_->inbox_.consumeViservoCmdVel());
  command->linear.x = std::numeric_limits<double>::quiet_NaN();
  controller_->AutoCmdVelCallback(command);
  EXPECT_FALSE(controller_->inbox_.consumeViservoCmdVel());
}

TEST_F(MpcRuntimeContract, StopRequestRequiresFeedbackAndBuildsActualStopPlan) {
  auto request = std::make_shared<std_msgs::msg::Int8>();
  controller_->ControllerStopRequestCallback(request);
  EXPECT_FALSE(controller_->inbox_.consumeWbStop());
  auto odom = std::make_shared<nav_msgs::msg::Odometry>();
  odom->pose.pose.orientation.w = 1.0;
  controller_->OdomCallback(odom);
  controller_->ControllerStopRequestCallback(request);
  EXPECT_FALSE(controller_->inbox_.consumeWbStop());
  SupplyOdomAndBody();
  controller_->ControllerStopRequestCallback(request);
  const auto stop = controller_->inbox_.consumeWbStop();
  ASSERT_TRUE(stop);
  EXPECT_TRUE(stop->valid);
  EXPECT_FALSE(stop->traj.traj.points.empty());
  EXPECT_TRUE(stop->traj.stop_requested);
  EXPECT_FALSE(controller_->inbox_.consumeWbPending());
  // The callback only queues the stop; the solve thread owns activation.
  EXPECT_EQ(controller_->state_machine_.snapshot().chain, WorkChainState::IDLE);
  EXPECT_FALSE(stop->has_goal);
}
}  // namespace runtime_contract
