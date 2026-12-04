#include "mpc_runtime_contract_fixture.hpp"

namespace runtime_contract {
TEST_F(MpcRuntimeContract, ModelChassisTopicIsIndependentAndStateGated) {
    EXPECT_EQ(std::string(controller_->model_chassis_cmd_vel_sub_->get_topic_name()),
              "/model/cmd_vel");
    EXPECT_NE(controller_->model_chassis_cmd_vel_topic_, controller_->model_cmd_vel_topic_);
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 0.1;
    for (uint8_t state : {morphi_msgs::msg::FsmState::STATE_TELEOP,
                          morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN,
                          morphi_msgs::msg::FsmState::STATE_TRACK_EXEC}) {
        SetState(state);
        controller_->ModelChassisCmdVelCallback(velocity);
        const auto session = controller_->inbox_.modelSession();
        EXPECT_FALSE(controller_->inbox_.modelChassisCmdVel(session.epoch, 0, 1));
    }
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    controller_->ModelChassisCmdVelCallback(velocity);
    const auto session = controller_->inbox_.modelSession();
    EXPECT_EQ(session.source, ModelControlGate::Source::None);
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto target = controller_->inbox_.modelChassisCmdVel(session.epoch, now, 1000000000);
    ASSERT_TRUE(target);
    EXPECT_DOUBLE_EQ(target->linear.x, 0.1);
}

TEST_F(MpcRuntimeContract, ModelChassisUsesExistingLimitsAndKeepsUpperBodyCommands) {
    SupplyOdomAndBody();
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 100;
    velocity->linear.y = -100;
    velocity->angular.z = 100;
    controller_->ModelChassisCmdVelCallback(velocity);
    const auto session = controller_->inbox_.modelSession();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    ASSERT_TRUE(feedback);
    sensor_msgs::msg::JointState body;
    body.name = {"Larm1_Joint"};
    body.position = {kArmTarget};
    body.velocity = {kArmSpeed};
    body.effort = {0.5};
    geometry_msgs::msg::Twist output;
    ASSERT_TRUE(controller_->applyModelChassisCmdVel(body, output, *feedback, session.epoch));
    EXPECT_DOUBLE_EQ(output.linear.x, controller_->chassis_dz_ik_.vx_limit);
    EXPECT_DOUBLE_EQ(output.linear.y, -controller_->chassis_dz_ik_.vy_limit);
    EXPECT_DOUBLE_EQ(output.angular.z, controller_->chassis_dz_ik_.omega_z_limit);
    EXPECT_DOUBLE_EQ(body.position[0], kArmTarget);
    EXPECT_DOUBLE_EQ(body.velocity[0], kArmSpeed);
    EXPECT_DOUBLE_EQ(body.effort[0], 0.5);
    EXPECT_EQ(body.name.size(), 9U);
    bool moving = false;
    for (const auto& name : kHubJointNames) {
        const auto index = JointIndex(body, name);
        ASSERT_LT(index, body.name.size());
        EXPECT_TRUE(std::isfinite(body.velocity[index]));
        moving |= std::abs(body.velocity[index]) > 1e-6;
    }
    EXPECT_TRUE(moving);
}

TEST_F(MpcRuntimeContract, ModelChassisRequiresFreshSteeringFeedbackAndRejectsOldEpoch) {
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 0.1;
    controller_->ModelChassisCmdVelCallback(velocity);
    const auto session = controller_->inbox_.modelSession();
    sensor_msgs::msg::JointState body;
    geometry_msgs::msg::Twist output;
    ASSERT_TRUE(controller_->applyModelChassisCmdVel(body, output, {}, session.epoch));
    EXPECT_DOUBLE_EQ(output.linear.x, 0);
    for (const auto& name : kHubJointNames)
        EXPECT_DOUBLE_EQ(body.velocity[JointIndex(body, name)], 0);
    SetState(morphi_msgs::msg::FsmState::STATE_NO_CONTROL);
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    EXPECT_FALSE(controller_->applyModelChassisCmdVel(body, output, {}, session.epoch));
    EXPECT_FALSE(controller_->inbox_.modelChassisCmdVel(
        controller_->inbox_.modelSession().epoch, 0, 1));
}

TEST_F(MpcRuntimeContract, ModelChassisStopDoesNotRequireOdomAndInvalidInputCannotKeepMoving) {
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 0.1;
    controller_->ModelChassisCmdVelCallback(velocity);
    controller_->ControllerStopRequestCallback(std::make_shared<std_msgs::msg::Int8>());
    const auto epoch = controller_->inbox_.modelSession().epoch;
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    auto target = controller_->inbox_.modelChassisCmdVel(epoch, now, 1000000000);
    ASSERT_TRUE(target);
    EXPECT_DOUBLE_EQ(target->linear.x, 0);
    controller_->ModelChassisCmdVelCallback(velocity);
    velocity->angular.z = std::numeric_limits<double>::infinity();
    controller_->ModelChassisCmdVelCallback(velocity);
    target = controller_->inbox_.modelChassisCmdVel(epoch, now + 1, 1000000000);
    ASSERT_TRUE(target);
    EXPECT_DOUBLE_EQ(target->linear.x, 0);
    EXPECT_DOUBLE_EQ(target->angular.z, 0);
}

TEST_F(MpcRuntimeContract, ModelChassisDeadbandChecksEachAxisAndPreservesExactThreshold) {
    SupplyOdomAndBody();
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    constexpr double linear_deadband = 0.01;
    constexpr double angular_deadband = 0.05;
    EXPECT_DOUBLE_EQ(controller_->model_chassis_linear_deadband_, linear_deadband);
    EXPECT_DOUBLE_EQ(controller_->model_chassis_angular_deadband_, angular_deadband);
    const auto session = controller_->inbox_.modelSession();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    ASSERT_TRUE(feedback);
    // 正负两侧分别覆盖阈值内、恰好等于和阈值外，不能改成速度范数判断。
    for (double sign : {-1.0, 1.0}) {
        for (double scale : {0.5, 1.0, 2.0}) {
            SCOPED_TRACE(testing::Message() << "sign=" << sign << " scale=" << scale);
            auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
            velocity->linear.x = sign * scale * linear_deadband;
            velocity->linear.y = -sign * scale * linear_deadband;
            velocity->angular.z = sign * scale * angular_deadband;
            controller_->ModelChassisCmdVelCallback(velocity);
            sensor_msgs::msg::JointState body;
            geometry_msgs::msg::Twist output;
            ASSERT_TRUE(controller_->applyModelChassisCmdVel(
                body, output, *feedback, session.epoch));
            EXPECT_DOUBLE_EQ(output.linear.x, scale < 1.0 ? 0.0 : velocity->linear.x);
            EXPECT_DOUBLE_EQ(output.linear.y, scale < 1.0 ? 0.0 : velocity->linear.y);
            EXPECT_DOUBLE_EQ(output.angular.z, scale < 1.0 ? 0.0 : velocity->angular.z);
        }
    }
}

TEST_F(MpcRuntimeContract, ModelChassisDeadbandStopsHubsAndKeepsUpperBodyCommands) {
    SupplyOdomAndBody();
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    const auto session = controller_->inbox_.modelSession();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    ASSERT_TRUE(feedback);
    sensor_msgs::msg::JointState body;
    body.name = {"Larm1_Joint"};
    body.position = {kArmTarget};
    body.velocity = {kArmSpeed};
    body.effort = {0.5};
    geometry_msgs::msg::Twist output;
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 0.12;
    controller_->ModelChassisCmdVelCallback(velocity);
    ASSERT_TRUE(controller_->applyModelChassisCmdVel(
        body, output, *feedback, session.epoch));
    bool moving = false;
    for (const auto& name : kHubJointNames) {
        const auto index = JointIndex(body, name);
        ASSERT_LT(index, body.name.size());
        moving |= std::abs(body.velocity[index]) > 1e-6;
    }
    ASSERT_TRUE(moving);
    // 从运动切到三轴死区内时，当前轮毂速度必须立即归零，上肢不受影响。
    velocity->linear.x = 0.005;
    velocity->linear.y = -0.004;
    velocity->angular.z = 0.03;
    controller_->ModelChassisCmdVelCallback(velocity);
    ASSERT_TRUE(controller_->applyModelChassisCmdVel(
        body, output, *feedback, session.epoch));
    EXPECT_DOUBLE_EQ(output.linear.x, 0.0);
    EXPECT_DOUBLE_EQ(output.linear.y, 0.0);
    EXPECT_DOUBLE_EQ(output.angular.z, 0.0);
    for (const auto& name : kHubJointNames) {
        const auto index = JointIndex(body, name);
        ASSERT_LT(index, body.name.size());
        EXPECT_DOUBLE_EQ(body.velocity[index], 0.0);
    }
    const auto arm = JointIndex(body, "Larm1_Joint");
    ASSERT_LT(arm, body.name.size());
    EXPECT_DOUBLE_EQ(body.position[arm], kArmTarget);
    EXPECT_DOUBLE_EQ(body.velocity[arm], kArmSpeed);
    EXPECT_DOUBLE_EQ(body.effort[arm], 0.5);
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    EXPECT_TRUE(controller_->inbox_.modelChassisCmdVel(session.epoch, now, 1000000000));
}

TEST_F(MpcRuntimeContract, ModelChassisDeadbandZeroThresholdsPreserveSmallCommands) {
    SupplyOdomAndBody();
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    controller_->model_chassis_linear_deadband_ = 0.0;
    controller_->model_chassis_angular_deadband_ = 0.0;
    auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
    velocity->linear.x = 0.00005;
    velocity->linear.y = -0.00004;
    velocity->angular.z = 0.00003;
    controller_->ModelChassisCmdVelCallback(velocity);
    const auto session = controller_->inbox_.modelSession();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    ASSERT_TRUE(feedback);
    sensor_msgs::msg::JointState body;
    geometry_msgs::msg::Twist output;
    ASSERT_TRUE(controller_->applyModelChassisCmdVel(
        body, output, *feedback, session.epoch));
    EXPECT_DOUBLE_EQ(output.linear.x, velocity->linear.x);
    EXPECT_DOUBLE_EQ(output.linear.y, velocity->linear.y);
    EXPECT_DOUBLE_EQ(output.angular.z, velocity->angular.z);
}

TEST_F(MpcRuntimeContract, ModelChassisDeadbandLinearAndAngularThresholdsAreIndependent) {
    SupplyOdomAndBody();
    SetState(morphi_msgs::msg::FsmState::STATE_MODEL);
    const auto session = controller_->inbox_.modelSession();
    const auto feedback = controller_->inbox_.bodyStateSnapshot();
    ASSERT_TRUE(feedback);
    const auto apply = [&](double linear, double angular,
                           double vx, double vy, double wz) {
        controller_->model_chassis_linear_deadband_ = linear;
        controller_->model_chassis_angular_deadband_ = angular;
        auto velocity = std::make_shared<geometry_msgs::msg::Twist>();
        velocity->linear.x = vx;
        velocity->linear.y = vy;
        velocity->angular.z = wz;
        controller_->ModelChassisCmdVelCallback(velocity);
        sensor_msgs::msg::JointState body;
        geometry_msgs::msg::Twist output;
        EXPECT_TRUE(controller_->applyModelChassisCmdVel(
            body, output, *feedback, session.epoch));
        return output;
    };
    const auto linear_filtered = apply(0.002, 0.0001, 0.001, -0.003, 0.0002);
    EXPECT_DOUBLE_EQ(linear_filtered.linear.x, 0.0);
    EXPECT_DOUBLE_EQ(linear_filtered.linear.y, -0.003);
    EXPECT_DOUBLE_EQ(linear_filtered.angular.z, 0.0002);
    const auto angular_filtered = apply(0.0001, 0.003, 0.0002, -0.0003, 0.002);
    EXPECT_DOUBLE_EQ(angular_filtered.linear.x, 0.0002);
    EXPECT_DOUBLE_EQ(angular_filtered.linear.y, -0.0003);
    EXPECT_DOUBLE_EQ(angular_filtered.angular.z, 0.0);
}
}  // namespace runtime_contract
