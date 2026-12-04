#include "mpc_runtime_contract_fixture.hpp"

namespace runtime_contract {

TEST_F(MpcRuntimeContract, SoftStopHoldsLastPublishedPositionAndKeepsFiniteTorque) {
  SupplyOdomAndBody();
  controller_->gripper_profile_ = MpcController::GripperProfile::kMappingOnly;
  SetState(2);
  controller_->last_published_body_cmd_ = FullFeedback();
  const auto left = JointIndex(controller_->last_published_body_cmd_, "Larm1_Joint");
  const auto grip = JointIndex(controller_->last_published_body_cmd_, "Lgripper_Joint");
  controller_->last_published_body_cmd_.position[left] = .23;
  controller_->last_published_body_cmd_.position[grip] = .7;
  SetState(96);
  auto feedback = *controller_->inbox_.bodyStateSnapshot();
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold, feedback, command, aux);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command, "Larm1_Joint")], .23);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command, "Lgripper_Joint")], .7);
  EXPECT_TRUE(std::all_of(command.velocity.begin(), command.velocity.end(), [](double v) {return v == 0;}));
  ASSERT_TRUE(aux.tracking_reference);
  for (double a : aux.tracking_reference->acceleration) EXPECT_DOUBLE_EQ(a, 0);
  EXPECT_TRUE(controller_->forcectrl_processor_->process(command, aux));
  for (size_t i = 0; i < command.name.size(); ++i)
    if (command.name[i].find("arm") != std::string::npos) EXPECT_TRUE(std::isfinite(command.effort[i]));
  // A repeated heartbeat and an external push cannot move the captured target.
  SetState(96);
  auto moved = FullFeedback(); moved.position[left] = .31;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(moved));
  feedback = *controller_->inbox_.bodyStateSnapshot();
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold, feedback, command, aux);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command, "Larm1_Joint")], .23);
}

TEST_F(MpcRuntimeContract, SoftStopPreservesPvtGripperLimitsAndMappedPosition) {
  SupplyOdomAndBody();
  controller_->gripper_profile_ = MpcController::GripperProfile::kLegacy;
  controller_->gripper_joint_commands_[0] = {90, .8};
  controller_->last_published_body_cmd_ = FullFeedback();
  const auto grip = JointIndex(controller_->last_published_body_cmd_, "Lgripper_Joint");
  controller_->last_published_body_cmd_.position[grip] = .7;
  SetState(96);
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold,
      *controller_->inbox_.bodyStateSnapshot(), command, aux);
  const auto i = JointIndex(command, "Lgripper_Joint");
  EXPECT_DOUBLE_EQ(command.position[i], .7);
  EXPECT_DOUBLE_EQ(command.velocity[i], 90);
  EXPECT_DOUBLE_EQ(command.effort[i], .8);
  ASSERT_TRUE(aux.tracking_reference);
  EXPECT_DOUBLE_EQ(aux.tracking_reference->velocity[i], 0);
}

TEST_F(MpcRuntimeContract, HardStopProducesCompleteNanFrameEvenWithoutFeedback) {
  SetState(97);
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  for (const bool provide_feedback : {false, true}) {
    if (provide_feedback) SupplyOdomAndBody();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    controller_->buildStoppedCommand(ControllerInbox::StopMode::Disable,
        feedback ? *feedback : FeedbackSnapshot{}, command, aux);
    EXPECT_EQ(command.name.size(), kBodyCmdPublishJointOrder.size());
    for (const auto* values : {&command.position, &command.velocity, &command.effort}) {
      EXPECT_EQ(values->size(), command.name.size());
      for (double value : *values) EXPECT_TRUE(std::isnan(value));
    }
    EXPECT_FALSE(aux.tracking_reference);
  }
}

TEST_F(MpcRuntimeContract, BothStopModesRejectTrajectoryGripperAndVelocityInputs) {
  SupplyOdomAndBody();
  for (const uint8_t mode : {96, 97}) {
    SetState(mode);
    auto target = std::make_shared<trajectory_msgs::msg::JointTrajectory>(ArmTrajectory());
    controller_->ManualIkCallback(target);
    controller_->AutoIkCallback(target);
    controller_->ModelIkCallback(target);
    controller_->WholeBodyTrajCallback(target);
    controller_->WbIkOverrideCallback(target);
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>(); velocity->linear.x = .5;
    controller_->ManualCmdVelCallback(velocity);
    controller_->ModelCmdVelCallback(velocity);
    controller_->AutoCmdVelCallback(velocity);
    controller_->ModelChassisCmdVelCallback(velocity);
    auto grip = std::make_shared<sensor_msgs::msg::JointState>();
    grip->name = {"Lgripper_Joint"}; grip->position = {.9};
    controller_->GripperCtrlCallback(grip);
    EXPECT_EQ(controller_->inbox_.consumeViservoJointPosition(), nullptr);
    EXPECT_EQ(controller_->inbox_.consumeViservoCmdVel(), nullptr);
    EXPECT_EQ(controller_->inbox_.consumeModelIk(), nullptr);
    EXPECT_EQ(controller_->inbox_.consumeWbPending(), nullptr);
    EXPECT_EQ(controller_->inbox_.consumeWbIkOverride(), nullptr);
    EXPECT_EQ(controller_->sharedTrajectory()->source(), force_control::SharedTrajectory::Source::None);
    for (double q : controller_->inbox_.gripperControlSnapshot().position) EXPECT_TRUE(std::isnan(q));
  }
}

TEST_F(MpcRuntimeContract, SoftStopFeedbackExpiryClearsOnlyAffectedHoldGroup) {
  SupplyOdomAndBody();
  controller_->last_published_body_cmd_ = FullFeedback();
  const auto left = JointIndex(controller_->last_published_body_cmd_, "Larm1_Joint");
  controller_->last_published_body_cmd_.position[left] = .23;
  SetState(96);
  std::this_thread::sleep_for(std::chrono::milliseconds(55));
  auto state = FullFeedback(); state.position[left] = NAN;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(state));
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold,
      *controller_->inbox_.bodyStateSnapshot(), command, aux);
  for (size_t i = 0; i < command.name.size(); ++i) {
    EXPECT_EQ(std::isnan(command.position[i]), command.name[i].rfind("Larm", 0) == 0);
  }
  state.position[left] = .31;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(state));
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold,
      *controller_->inbox_.bodyStateSnapshot(), command, aux);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command, "Larm1_Joint")], .31);
}

TEST_F(MpcRuntimeContract, HardToSoftStopSeedsFromFeedbackInsteadOfOldTarget) {
  SupplyOdomAndBody();
  controller_->last_published_body_cmd_ = FullFeedback();
  const auto left = JointIndex(controller_->last_published_body_cmd_, "Larm1_Joint");
  controller_->last_published_body_cmd_.position[left] = .23;
  SetState(97); SetState(96);
  sensor_msgs::msg::JointState command;
  force_control::BodyCmdAux aux;
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Hold,
      *controller_->inbox_.bodyStateSnapshot(), command, aux);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command, "Larm1_Joint")], 0);
}

TEST_F(MpcRuntimeContract, FeedbackFaultMaskKeepsHealthyGroupsAndReferenceConsistent) {
  auto feedback=FullFeedback();
  for (size_t i=0;i<feedback.name.size();++i)
    if (feedback.name[i]=="Larm1_Joint") feedback.position[i]=NAN;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(feedback));
  auto command=FullFeedback();
  force_control::BodyCmdAux aux;
  aux.tracking_reference=force_control::ForceControlFrame{
      1,1,0,1,command.name,command.position,command.velocity,
      std::vector<double>(command.name.size(),0)};
  controller_->applyFeedbackFaultMask(command,&aux);
  for (size_t i=0;i<command.name.size();++i) {
    const bool left=command.name[i].rfind("Larm",0)==0;
    EXPECT_EQ(std::isfinite(command.position[i]),!left);
    EXPECT_EQ(std::isfinite(aux.tracking_reference->position[i]),!left);
    if (left) EXPECT_TRUE(std::isnan(command.effort[i]));
  }
}

TEST_F(MpcRuntimeContract, UnownedStartupHoldDoesNotFollowFeedbackDrift) {
  auto feedback=FullFeedback();
  const auto head=JointIndex(feedback,"Head1_Joint");ASSERT_LT(head,feedback.name.size());
  feedback.position[head]=.2;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(feedback));
  sensor_msgs::msg::JointState command;
  controller_->fillMissingJointsFromLastCommandOrNaN(command);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command,"Head1_Joint")],.2);
  feedback.position[head]=.3;
  controller_->BodyStateCallback(std::make_shared<sensor_msgs::msg::JointState>(feedback));
  command=sensor_msgs::msg::JointState{};
  controller_->fillMissingJointsFromLastCommandOrNaN(command);
  EXPECT_DOUBLE_EQ(command.position[JointIndex(command,"Head1_Joint")],.2);
  EXPECT_DOUBLE_EQ(command.velocity[JointIndex(command,"Head1_Joint")],0);
}

TEST_F(MpcRuntimeContract, PositionOnlyWaistTargetPublishesWithZeroVelocity) {
  ASSERT_TRUE(controller_->force_mode_);
  SupplyOdomAndBody();
  sensor_msgs::msg::JointState command;
  command.name = {"Waist2_Joint"};
  command.position = {0.12};

  controller_->fillMissingJointsFromLastCommandOrNaN(command);
  controller_->applyFeedbackFaultMask(command);
  const auto slot = JointIndex(command, "Waist2_Joint");
  ASSERT_LT(slot, command.name.size());
  EXPECT_DOUBLE_EQ(command.position[slot], 0.12);
  EXPECT_DOUBLE_EQ(command.velocity[slot], 0.0);
}

TEST_F(MpcRuntimeContract, DisabledForceProcessorPublishesZeroEffortForEveryJoint) {
  EXPECT_TRUE(controller_->get_parameter("forcectrl_processor.enabled").as_bool());
  EXPECT_FALSE(controller_->set_parameter(
      rclcpp::Parameter("forcectrl_processor.enabled", false)).successful);
  controller_->forcectrl_processor_enabled_ = false;

  sensor_msgs::msg::JointState command;
  command.name = {"Larm1_Joint", "Waist2_Joint", "Rgripper_Joint", kHubJointNames[0]};
  command.position = {0.1, 0.2, 0.3, NAN};
  command.velocity = {0.2, 0.0, 0.04, NAN};
  command.effort = {1.2, NAN, 0.8, 0.5};
  controller_->publishBodyCommand(command);
  EXPECT_EQ(controller_->last_published_body_cmd_.effort, std::vector<double>(4, 0.0));
  EXPECT_DOUBLE_EQ(command.position[1], 0.2);
  EXPECT_DOUBLE_EQ(command.velocity[2], 0.04);
  EXPECT_TRUE(std::isnan(command.position[3]));
  EXPECT_TRUE(std::isnan(command.velocity[3]));

  force_control::BodyCmdAux aux;
  controller_->buildStoppedCommand(ControllerInbox::StopMode::Disable, {}, command, aux);
  controller_->publishBodyCommand(command);
  EXPECT_EQ(controller_->last_published_body_cmd_.effort,
      std::vector<double>(command.name.size(), 0.0));
}

TEST_F(MpcRuntimeContract, MissingJointCompletionDoesNotReviveSharedOwnedHistory) {
  sensor_msgs::msg::JointState history;
  history.name = {"Larm1_Joint", kGripperJointNames[0], "unowned_joint"};
  history.position = {kArmTarget, 0.5, 5.0};
  history.velocity = {kArmSpeed};
  controller_->recordLastPublishedCommands(history);
  sensor_msgs::msg::JointState command;
  command.name = {"Rarm1_Joint"};
  command.position = {-kArmTarget};
  command.velocity = {-kArmSpeed};
  command.effort = {0.0};
  controller_->fillMissingJointsFromLastCommandOrNaN(command);
  EXPECT_EQ(command.name.size(), kBodyCmdPublishJointOrder.size());
  const size_t left = JointIndex(command, "Larm1_Joint");
  const size_t right = JointIndex(command, "Rarm1_Joint");
  const size_t gripper = JointIndex(command, kGripperJointNames[0]);
  ASSERT_LT(gripper, command.name.size());
  EXPECT_TRUE(std::isnan(command.position[left]));
  EXPECT_TRUE(std::isnan(command.velocity[left]));
  EXPECT_DOUBLE_EQ(command.position[right], -kArmTarget);
  EXPECT_TRUE(std::isnan(command.position[gripper]));
  EXPECT_TRUE(std::isnan(command.velocity[gripper]));
  EXPECT_EQ(JointIndex(command, "unowned_joint"), command.name.size());
  EXPECT_TRUE(std::isnan(command.position[JointIndex(command, kSteerJointNames[0])]));
}

TEST_F(MpcRuntimeContract, MissingHistoryProducesExplicitNanForEveryKnownJoint) {
  sensor_msgs::msg::JointState command;
  controller_->fillMissingJointsFromLastCommandOrNaN(command);
  EXPECT_EQ(command.name.size(), kBodyCmdPublishJointOrder.size());
  EXPECT_EQ(command.position.size(), command.name.size());
  EXPECT_EQ(command.velocity.size(), command.name.size());
  EXPECT_EQ(command.effort.size(), command.name.size());
  for (size_t index = 0; index < command.name.size(); ++index) {
    EXPECT_TRUE(std::isnan(command.position[index]));
    EXPECT_TRUE(std::isnan(command.velocity[index]));
    EXPECT_TRUE(std::isnan(command.effort[index]));
  }
}

TEST_F(MpcRuntimeContract, GripperInboxAppendsMissingAndAcceptsMpcPriority) {
  auto control = std::make_shared<sensor_msgs::msg::JointState>();
  controller_->GripperCtrlCallback(control);
  control->name = {kGripperJointNames[0], kGripperJointNames[1]};
  control->position = {0.25, 0.75};
  control->velocity = {kArmSpeed, kArmSpeed};
  controller_->GripperCtrlCallback(control);
  sensor_msgs::msg::JointState command;
  command.name = {kGripperJointNames[0]};
  command.position = {0.5};
  command.velocity = {0.1};
  controller_->augmentWithGripperCtrl(command);
  ASSERT_EQ(command.name.size(), 2u);
  EXPECT_DOUBLE_EQ(command.position[1], 0.75);
  const auto snapshot = controller_->inbox_.gripperControlSnapshot();
  EXPECT_DOUBLE_EQ(snapshot.position[0], 0.5);
  EXPECT_DOUBLE_EQ(snapshot.velocity[0], 0.1);
  command.position[0] = std::numeric_limits<double>::quiet_NaN();
  controller_->augmentWithGripperCtrl(command);
  EXPECT_DOUBLE_EQ(controller_->inbox_.gripperControlSnapshot().position[0], 0.5);
}

TEST_F(MpcRuntimeContract, DeadzoneZerosReachedAxesAndPreservesYawCorrection) {
  FeedbackSnapshot feedback;
  feedback.has_goal = feedback.has_odom = feedback.has_body_state = true;
  for (const auto& joint : kSteerJointNames) feedback.body_state_pos[joint] = 0.0;
  sensor_msgs::msg::JointState command;
  geometry_msgs::msg::Twist velocity;
  velocity.linear.x = 0.5;
  velocity.linear.y = 0.5;
  velocity.angular.z = 0.5;
  feedback.goal_yaw = 1.0;
  controller_->applyChassisGoalDeadzone(command, velocity, feedback);
  EXPECT_DOUBLE_EQ(velocity.linear.x, 0.0);
  EXPECT_DOUBLE_EQ(velocity.linear.y, 0.0);
  EXPECT_DOUBLE_EQ(velocity.angular.z, 0.5);
  ASSERT_EQ(command.name.size(), 8u);
  feedback.goal_yaw = 0.0;
  controller_->applyChassisGoalDeadzone(command, velocity, feedback);
  EXPECT_DOUBLE_EQ(velocity.angular.z, 0.0);
  EXPECT_EQ(controller_->chassis_goal_deadzone_scale_x10_.load(), 11);
  feedback.goal_x = 1.0;
  velocity.linear.x = 0.5;
  controller_->applyChassisGoalDeadzone(command, velocity, feedback);
  EXPECT_DOUBLE_EQ(velocity.linear.x, 0.5);
  EXPECT_EQ(controller_->chassis_goal_deadzone_scale_x10_.load(), 10);
}

TEST_F(MpcRuntimeContract, ChassisIkClipsVelocityAndHoldsZeroCommand) {
  constexpr double kExcessiveSpeed = 100.0;
  FeedbackSnapshot feedback;
  for (const auto& joint : kSteerJointNames) feedback.body_state_pos[joint] = 0.0;
  sensor_msgs::msg::JointState command;
  command.name = {kHubJointNames[0]};
  geometry_msgs::msg::Twist velocity;
  velocity.linear.x = kExcessiveSpeed;
  controller_->solveChassisMotorsFromVW(velocity, command, feedback);
  EXPECT_EQ(command.name.size(), 8u);
  for (size_t index = 0; index < kHubJointNames.size(); ++index) {
    const double expected = controller_->chassis_dz_ik_.vx_limit /
        controller_->chassis_dz_ik_.wheel_radius * controller_->chassis_dz_ik_.hub_signs[index];
    EXPECT_NEAR(command.velocity[JointIndex(command, kHubJointNames[index])], expected,
                kTolerance);
  }
  velocity.linear.x = 0.0;
  controller_->solveChassisMotorsFromVW(velocity, command, feedback);
  for (const auto& joint : kHubJointNames)
    EXPECT_DOUBLE_EQ(command.velocity[JointIndex(command, joint)], 0.0);
  for (const auto& joint : kSteerJointNames)
    EXPECT_DOUBLE_EQ(command.velocity[JointIndex(command, joint)], 0.0);
}

TEST_F(MpcRuntimeContract, PureRotationLocksCanonicalSteerAfterConfirmation) {
  constexpr int kConfirmationFrames = 8;
  FeedbackSnapshot feedback;
  for (const auto& joint : kSteerJointNames) feedback.body_state_pos[joint] = 0.0;
  sensor_msgs::msg::JointState command;
  geometry_msgs::msg::Twist velocity;
  velocity.angular.z = 0.5;
  for (int index = 0; index < kConfirmationFrames; ++index)
    controller_->solveChassisMotorsFromVW(velocity, command, feedback);
  ASSERT_EQ(command.name.size(), 8u);
  const auto expected = controller_->chassis_dz_ik_.pure_rotation_steer_policy.update(
      0.0, 0.0, velocity.angular.z * controller_->chassis_dz_ik_.omega_z_dir_sign,
      controller_->chassis_dz_ik_.length, controller_->chassis_dz_ik_.width,
      controller_->chassis_dz_ik_.wheel_radius, controller_->chassis_dz_ik_.hub_signs);
  ASSERT_TRUE(expected);
  for (size_t index = 0; index < kSteerJointNames.size(); ++index) {
    EXPECT_DOUBLE_EQ(command.position[JointIndex(command, kSteerJointNames[index])],
                     expected->steer_targets[index]);
    EXPECT_DOUBLE_EQ(command.velocity[JointIndex(command, kHubJointNames[index])],
                     expected->hub_velocities[index]);
  }
}

TEST_F(MpcRuntimeContract, PublishedCommandHistoryStoresChassisForStopTrajectory) {
  SupplyOdomAndBody(0.3);
  sensor_msgs::msg::JointState command;
  FeedbackSnapshot feedback;
  geometry_msgs::msg::Twist velocity;
  velocity.linear.x = 0.3;
  controller_->solveChassisMotorsFromVW(velocity, command, feedback);
  controller_->recordLastPublishedCommands(command);
  auto body_feedback = FullFeedback();
  for (const auto& joint : kSteerJointNames)
    body_feedback.position[JointIndex(body_feedback, joint)] =
        command.position[JointIndex(command, joint)];
  controller_->BodyStateCallback(
      std::make_shared<sensor_msgs::msg::JointState>(body_feedback));
  ASSERT_TRUE(controller_->inbox_.lastChassisCommandSnapshot());
  controller_->ControllerStopRequestCallback(std::make_shared<std_msgs::msg::Int8>());
  const auto pending = controller_->inbox_.consumeWbStop();
  ASSERT_TRUE(pending);
  EXPECT_TRUE(pending->has_goal);
  EXPECT_GT(pending->goal_x, 0.0);
  EXPECT_NEAR(pending->goal_y, 0.0, kTolerance);
  controller_->updateLastPublishedBodyPointFromBodyState({{"Head1_Joint", kArmTarget}});
  EXPECT_TRUE(controller_->inbox_.lastBodyPointSnapshot());
}
}  // namespace runtime_contract
