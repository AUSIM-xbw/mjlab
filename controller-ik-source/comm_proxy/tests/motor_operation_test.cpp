#include "data/command_cache.h"
#include "physical/spi_frame_builder.h"
#include "physical/motor_zero.h"
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

using namespace std::chrono_literals;

class MotorOperationTest : public ::testing::Test {
protected:
    MotorTopology& topology = MotorTopology::instance();
    UnifiedMotorState motors;
    std::unique_ptr<CommandCache> commands;
    std::unique_ptr<MotorCache> feedback;
    std::unique_ptr<SpiFrameBuilder> builder;
    MotorOperationTime time;
    const std::vector<std::string> names{"Larm3_Joint", "Rarm3_Joint"};

    void SetUp() override {
        auto root = YAML::LoadFile(COMM_UT_CONFIG);
        ASSERT_TRUE(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
        std::string error;
        ASSERT_TRUE(topology.configureFromMotorState(motors, &error)) << error;
        commands = std::make_unique<CommandCache>(topology, DataCollectionJointConfigSet{},
            PositionLimitPredictionConfig{}, GripperCommandConfig{});
        commands->initializeDefaults(motors);
        commands->setQueryOnlyMode(true);
        feedback = std::make_unique<MotorCache>(topology, motors);
        builder = std::make_unique<SpiFrameBuilder>(topology, *commands, *feedback, std::vector<ParallelMechanismControlAdapter*>{});
        time = std::chrono::steady_clock::now() + 10s; // deterministic injected clock
        seed();
    }
    void seed(float pos = 0, uint8_t error = 0) {
        for (const auto& name : names) {
            const auto slot = *topology.findByJointName(name);
            MotorFeedbackSample sample;
            sample.motor_id = topology.protocolMotorId(slot.group, slot.motor_index);
            sample.pos = pos; sample.temp = 25; sample.errcode = error;
            feedback->updateMotorState(topology.canId(slot.group), sample.motor_id, sample, time);
        }
    }
    std::vector<MotorCacheSnapshot> snapshots(const std::vector<std::string>& joints) {
        std::vector<MotorCacheSnapshot> result;
        for (const auto& name : joints) {
            const auto slot = *topology.findByJointName(name);
            result.push_back(feedback->getMotorSnapshots(topology.canId(slot.group),
                {topology.protocolMotorId(slot.group, slot.motor_index)}, time).front());
        }
        return result;
    }
    MotorOperationRequest request(MotorOperationType type) {
        return {type, names, {}, true};
    }
    MotorOperationResult apply(const MotorOperationRequest& req) {
        return commands->applyMotorOperation(req, snapshots(req.joint_names));
    }
    MotorOperationResult take(const std::string& mode = "VEL") {
        auto r = request(MotorOperationType::SwitchMode); r.mode = mode; return apply(r);
    }
    MotorOperationResult limits(bool enabled) {
        auto r = request(MotorOperationType::SetPosLimit); r.pos_limit_enabled = enabled; return apply(r);
    }
    void body(float p = -0.1f, float v = -0.05f) {
        for (const auto& name : names)
            ASSERT_TRUE(commands->applyBodyCommand(*topology.findByJointName(name), p, v, 0));
        commands->setQueryOnlyMode(false);
        commands->setTimeoutStopMode(false);
    }
    MotorCmd left(const SPIMessage& frame) { return frame.motor_left.motors[topology.findByJointName(names[0])->motor_index]; }
};

TEST_F(MotorOperationTest, PerJointCalibrationGainsApplyToHoldBodyAndRestore) {
    auto root = YAML::LoadFile(COMM_UT_CONFIG);
    auto controllers = root["comm_proxy"]["ros__parameters"]["controllers"];
    auto left_config = controllers["left_arm_controller"]["joint_config"]["joint3"]["motor_config"];
    auto right_config = controllers["right_arm_controller"]["joint_config"]["joint3"]["motor_config"];
    left_config["calibration_kp"] = 0.0; left_config["calibration_kd"] = 1.0;
    left_config["mit_kp"] = 0.0; // calibration capability is independent of normal gains
    right_config["calibration_kp"] = 4.0; right_config["calibration_kd"] = 2.0;
    ASSERT_TRUE(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
    commands->initializeDefaults(motors);
    const auto* original_left = motors.getMotorState(names[0]);
    const auto* original_right = motors.getMotorState(names[1]);
    const auto check = [&](float kp, float kd, float right_kp, float right_kd) {
        const auto frame = builder->build(1, time);
        EXPECT_FLOAT_EQ(left(frame).kp, kp);
        EXPECT_FLOAT_EQ(left(frame).kd, kd);
        const auto& right = frame.motor_right.motors[topology.findByJointName(names[1])->motor_index];
        EXPECT_FLOAT_EQ(right.kp, right_kp);
        EXPECT_FLOAT_EQ(right.kd, right_kd);
    };
    body();
    check(original_left->kp, original_left->kd, original_right->kp, original_right->kd);
    auto r = request(MotorOperationType::SwitchMode);
    r.joint_names = {names[0]}; r.mode = "MIT";
    ASSERT_TRUE(apply(r).success);
    check(0, 1, original_right->kp, original_right->kd); // only requested joint changes
    ASSERT_TRUE(take("MIT").success);
    check(0, 1, 4, 2); // feedback hold uses each joint's own gains, including kp=0
    body();
    check(0, 1, 4, 2);
    ASSERT_TRUE(limits(false).success);
    check(0, 1, 4, 2);
    ASSERT_TRUE(take("VEL").success);
    check(original_left->kp, original_left->kd, original_right->kp, original_right->kd);
    ASSERT_TRUE(take("MIT").success);
    ASSERT_TRUE(apply(request(MotorOperationType::RestoreMode)).success);
    check(original_left->kp, original_left->kd, original_right->kp, original_right->kd);
    body();
    check(original_left->kp, original_left->kd, original_right->kp, original_right->kd);
}

TEST_F(MotorOperationTest, MissingCalibrationGainsRejectMitBatchWithoutNormalGainFallback) {
    auto root = YAML::LoadFile(COMM_UT_CONFIG);
    auto config = root["comm_proxy"]["ros__parameters"]["controllers"]
                      ["right_arm_controller"]["joint_config"]["joint3"]["motor_config"];
    config.remove("calibration_kp"); config.remove("calibration_kd");
    ASSERT_TRUE(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
    commands->initializeDefaults(motors);
    body();
    EXPECT_EQ(take("MIT").error_code, "MISSING_CALIBRATION_GAINS");
    EXPECT_FALSE(commands->hasMotorOperations());
    EXPECT_FLOAT_EQ(left(builder->build(1, time)).kp, motors.getMotorState(names[0])->kp);
    ASSERT_TRUE(take("VEL").success); // missing calibration gains do not affect other modes
}

TEST_F(MotorOperationTest, InvalidCalibrationConfigurationIsRejected) {
    for (const auto& values : std::vector<std::pair<std::string, std::string>>{
             {"-1", "1"}, {"501", "1"}, {"0", "-1"}, {"0", "5.1"},
             {".nan", "1"}, {"0", ".inf"}, {"null", "1"}}) {
        auto root = YAML::LoadFile(COMM_UT_CONFIG);
        auto config = root["comm_proxy"]["ros__parameters"]["controllers"]
                          ["left_arm_controller"]["joint_config"]["joint3"]["motor_config"];
        config["calibration_kp"] = YAML::Load(values.first);
        config["calibration_kd"] = YAML::Load(values.second);
        UnifiedMotorState invalid;
        EXPECT_FALSE(invalid.yaml_init(root, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
    }
    auto root = YAML::LoadFile(COMM_UT_CONFIG);
    root["comm_proxy"]["ros__parameters"]["controllers"]["left_arm_controller"]
        ["joint_config"]["joint3"]["motor_config"].remove("calibration_kd");
    UnifiedMotorState incomplete;
    EXPECT_FALSE(incomplete.yaml_init(root, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
}

TEST_F(MotorOperationTest, BodyOverridesTemporaryHoldAndCancellationCannotStopBody) {
    ASSERT_TRUE(take().success);
    EXPECT_FLOAT_EQ(left(builder->build(1, time)).vel, 0);
    body();
    EXPECT_LT(left(builder->build(2, time)).vel, 0);
    time += 1s; seed();
    EXPECT_LT(left(builder->build(3, time)).vel, 0);
    commands->stopMotorOperations("CANCELED", names);
    EXPECT_LT(left(builder->build(4, time)).vel, 0);
    commands->setTimeoutStopMode(true);
    EXPECT_EQ(left(builder->build(5, time)).mode_id, static_cast<int>(ControlMode::QUERY));
}

TEST_F(MotorOperationTest, UnknownOperationTypeDoesNotChangeBody) {
    ASSERT_TRUE(take("POS").success);
    body(0.2f, 0.05f);
    auto request = this->request(static_cast<MotorOperationType>(5));
    EXPECT_EQ(apply(request).error_code, "INVALID_TYPE");
    EXPECT_FLOAT_EQ(left(builder->build(1,time)).pos, 0.2f);
    EXPECT_FLOAT_EQ(left(builder->build(2,time)).pos, 0.2f);
}

TEST_F(MotorOperationTest, BodyNaNHoldRemainsAvailableDuringModeOverride) {
    ASSERT_TRUE(take().success);
    const auto slot = *topology.findByJointName(names[0]);
    ASSERT_TRUE(commands->holdBodyCommand(slot));
    commands->setQueryOnlyMode(false);
    EXPECT_FLOAT_EQ(left(builder->build(1, time)).vel, 0);
    seed(0.1f);
    ASSERT_TRUE(take("POS").success);
    ASSERT_TRUE(commands->holdBodyCommand(slot));
    EXPECT_FLOAT_EQ(left(builder->build(2, time)).pos, 0.1f);
}

TEST_F(MotorOperationTest, ModeAndLimitOverridesApplyToBodyCommands) {
    ASSERT_TRUE(take("POS").success);
    ASSERT_TRUE(limits(false).success);
    body(0.2, 0.05);
    auto frame = builder->build(1, time);
    EXPECT_EQ(left(frame).mode_id, static_cast<int>(ControlMode::POS));
    EXPECT_FLOAT_EQ(left(frame).pos, 0.2f);
    EXPECT_FLOAT_EQ(left(frame).vel, motors.getMotorState(names[0])->vel_limit);
    ASSERT_TRUE(take("VEL").success);
    body(0.1, 0.1);
    const auto* config = motors.getMotorState(names[0]);
    seed(config->limit_r - 0.0001f);
    EXPECT_GT(left(builder->build(2, time)).vel, 0);
    ASSERT_TRUE(limits(true).success);
    body(0.1, 0.1);
    EXPECT_FLOAT_EQ(left(builder->build(3, time)).vel, 0);
}

TEST_F(MotorOperationTest, LimitTogglePersistsAndRepeatedSettingDoesNotInterruptBody) {
    ASSERT_TRUE(take().success);
    ASSERT_TRUE(limits(false).success);
    body(0.1f, 0.05f);
    body(0.2f, 0.05f);
    time += 1s; seed();
    ASSERT_TRUE(limits(false).success); // same setting must not interrupt body control
    EXPECT_GT(left(builder->build(1,time)).vel, 0);
    EXPECT_FALSE(limits(false).joints[0].pos_limit_enabled);
    const auto restored = apply(request(MotorOperationType::RestoreMode));
    ASSERT_TRUE(restored.success);
    for (const auto& joint : restored.joints) EXPECT_TRUE(joint.pos_limit_enabled);
}

TEST_F(MotorOperationTest, ChangingLimitHoldsUntilNextBodyAndKeepsVelocityCeiling) {
    ASSERT_TRUE(take("POS").success);
    body(0.2f, 0.05f);
    ASSERT_TRUE(limits(false).success);
    auto frame = builder->build(1,time);
    EXPECT_FLOAT_EQ(left(frame).pos, 0); // temporary feedback hold
    body(0.2f, 0.05f);
    frame = builder->build(2,time);
    EXPECT_FLOAT_EQ(left(frame).pos, 0.2f);
    EXPECT_FLOAT_EQ(left(frame).vel, motors.getMotorState(names[0])->vel_limit);
    EXPECT_FALSE(limits(false).joints[0].pos_limit_enabled);
}

TEST_F(MotorOperationTest, InvalidBatchDoesNotPartiallyCommit) {
    auto r = request(MotorOperationType::SwitchMode); r.mode = "VEL";
    auto fb = snapshots(names); fb[1].fresh = false;
    EXPECT_FALSE(commands->applyMotorOperation(r, fb).success);
    EXPECT_FALSE(commands->hasMotorOperations());
    r.joint_names = {names[0],names[0]};
    EXPECT_EQ(commands->validateMotorOperation(r), "DUPLICATE_JOINT");
}

TEST_F(MotorOperationTest, RestorePreservesFirstSnapshotAndImmediatelyAllowsBodyCommands) {
    const auto initial = motors.getMotorState(names[0])->mode_id;
    ASSERT_TRUE(take("POS").success);
    ASSERT_TRUE(limits(false).success);
    ASSERT_TRUE(take("VEL").success);
    const auto restored = apply(request(MotorOperationType::RestoreMode));
    ASSERT_TRUE(restored.success);
    EXPECT_EQ(restored.joints[0].effective_mode, initial);
    EXPECT_TRUE(restored.joints[0].pos_limit_enabled);
    EXPECT_FALSE(restored.joints[0].override_active);
    EXPECT_TRUE(restored.blocked_joint_names.empty());
    EXPECT_EQ(limits(false).error_code, "NO_MODE_OVERRIDE");
    body(0.05, 0);
    EXPECT_EQ(left(builder->build(1, time)).mode_id, static_cast<int>(initial));
    EXPECT_FLOAT_EQ(left(builder->build(2, time)).pos, 0.05f);
}

TEST_F(MotorOperationTest, ReenableOutsideLimitsStopsAndPreservesDisabledSwitch) {
    ASSERT_TRUE(take("VEL").success);
    ASSERT_TRUE(limits(false).success);
    body(0.1f, 0.05f);
    const float outside = motors.getMotorState(names[0])->limit_r + 0.1f;
    seed(outside);
    auto result = limits(true);
    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.joints[0].pos_limit_enabled);
    EXPECT_FLOAT_EQ(left(builder->build(1,time)).vel, 0);
    result = apply(request(MotorOperationType::RestoreMode));
    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.joints[0].pos_limit_enabled);
}

TEST_F(MotorOperationTest, StaleFeedbackAndFaultsInvalidateTemporaryPositionHold) {
    seed(0.1f);
    ASSERT_TRUE(take("POS").success);
    EXPECT_FLOAT_EQ(left(builder->build(1,time)).pos, 0.1f);
    time += 1s;
    EXPECT_EQ(left(builder->build(2,time)).mode_id, static_cast<int>(ControlMode::VEL));
    seed();
    EXPECT_EQ(left(builder->build(3,time)).mode_id, static_cast<int>(ControlMode::VEL));
    ASSERT_TRUE(take("POS").success);
    seed(0, static_cast<uint8_t>(MotorErrorCode::EncoderFault));
    EXPECT_EQ(left(builder->build(4,time)).mode_id, static_cast<int>(ControlMode::VEL));
    seed();
    EXPECT_EQ(left(builder->build(5,time)).mode_id, static_cast<int>(ControlMode::VEL));
}

TEST_F(MotorOperationTest, UnsupportedModesJointsAndProtocolRangeFailClosed) {
    EXPECT_FALSE(take("TOR").success);
    EXPECT_FALSE(take("PVT").success);
    auto r = request(MotorOperationType::SwitchMode); r.mode = "VEL"; r.joint_names = {"LFHub_Joint"};
    EXPECT_EQ(commands->validateMotorOperation(r), "UNSUPPORTED_JOINT");
    ASSERT_TRUE(take().success); ASSERT_TRUE(limits(false).success);
    seed(100);
    EXPECT_EQ(take().error_code, "PROTOCOL_POSITION_RANGE");
}

TEST_F(MotorOperationTest, FreshCacheHasNoPersistentMaskOrOverride) {
    ASSERT_TRUE(take().success); ASSERT_TRUE(limits(false).success);
    commands = std::make_unique<CommandCache>(topology, DataCollectionJointConfigSet{},
        PositionLimitPredictionConfig{}, GripperCommandConfig{});
    commands->initializeDefaults(motors);
    EXPECT_FALSE(commands->hasMotorOperations());
    EXPECT_TRUE(commands->applyBodyCommand(*topology.findByJointName(names[0]), 0.05, 0, 0));
    const auto resolved = commands->resolve(PhysicalGroup::LeftArm,
        topology.findByJointName(names[0])->motor_index, 0, 0, time);
    EXPECT_EQ(resolved.mode, motors.getMotorState(names[0])->mode_id);
}

TEST_F(MotorOperationTest, SetZeroValidatesShapeButCannotSucceedAsCacheOnlyOperation) {
    body(0.2, 0.05);
    auto zero = request(MotorOperationType::SetZero);
    EXPECT_TRUE(commands->validateMotorOperation(zero).empty());
    EXPECT_EQ(apply(zero).error_code, "HARDWARE_OPERATION_REQUIRED");
    EXPECT_GT(left(builder->build(1, time)).vel, 0);
    zero.mode = "POS";
    EXPECT_EQ(commands->validateMotorOperation(zero), "INVALID_MODE");
    zero.mode.clear(); zero.joint_names = {"Lgripper_Joint"};
    EXPECT_TRUE(commands->validateMotorOperation(zero).empty());
}

TEST_F(MotorOperationTest, ZeroCoversConfiguredPhysicalMotorsAndRejectsHubs) {
    auto zero = request(MotorOperationType::SetZero);
    size_t supported = 0;
    for (const auto& [name, motor] : motors.getAllMotors()) {
        zero.joint_names = {name};
        const bool expected = motor.motor_type == "Encos" || motor.motor_type == "DaMiao" ||
            motor.motor_type == "DaYan" || motor.motor_type == "TaiHu";
        EXPECT_EQ(commands->validateMotorOperation(zero).empty(), expected) << name;
        if (expected) ++supported;
    }
    EXPECT_GT(supported, 20U);
    EXPECT_EQ(commands->motorOperationStatus().size(), motors.getMotorCount());
    zero.joint_names = {"Head1_Joint"};
    zero.type = MotorOperationType::RestoreMode;
    EXPECT_TRUE(commands->validateMotorOperation(zero).empty());
}

TEST(MotorZeroProtocol, VendorResponsesDoNotConfuseEchoWithAcknowledgment) {
    MotorZeroTransaction dm(3, 1, MotorZeroFamily::DaMiao);
    const auto request = dm.request();
    EXPECT_EQ(request.can_id, 1);
    EXPECT_EQ(request.can_data[7], 0xFE);
    EXPECT_EQ(dm.classify(request), MotorZeroStatus::Unconfirmed);
    SpiRawCanFrame receipt{3, 1, 0, {'Z','E','R','O',0xFE}};
    EXPECT_EQ(dm.classify(receipt), MotorZeroStatus::NeedsFeedback);
    MotorZeroTransaction dayond(4, 43, MotorZeroFamily::DaYan);
    auto ack = dayond.request();
    EXPECT_EQ(dayond.classify(ack), MotorZeroStatus::Unconfirmed);
    ack.can_id += 0x100; ack.can_data[1] = 0x1B;
    EXPECT_EQ(dayond.classify(ack), MotorZeroStatus::Acknowledged);
    ack.can_data[2] = 0x4A;
    EXPECT_EQ(dayond.classify(ack), MotorZeroStatus::Unconfirmed);
}

TEST(MotorZeroProtocol, TaiHuUsesSignedOffsetReadbackAndRejectsOverflow) {
    const auto reply = [](uint8_t command, int32_t value) {
        SpiRawCanFrame frame{4, 42, 5, {command}};
        for (unsigned i = 0; i < 4; ++i) frame.can_data[i+1] = uint32_t(value) >> (8*i);
        return frame;
    };
    MotorZeroTransaction taihu(4, 42, MotorZeroFamily::TaiHu, 262144);
    EXPECT_EQ(taihu.classify(reply(0x54, -100)), MotorZeroStatus::Continue);
    EXPECT_EQ(taihu.classify(reply(0x08, -200)), MotorZeroStatus::Continue);
    EXPECT_EQ(taihu.offset, -300);
    EXPECT_EQ(taihu.request().can_data[0], 0x53);
    EXPECT_EQ(taihu.classify({4,42,0,{'Z','E','R','O',0x53}}), MotorZeroStatus::Continue);
    EXPECT_EQ(taihu.classify(reply(0x54, -300)), MotorZeroStatus::Continue);
    EXPECT_EQ(taihu.classify(reply(0x08, 0)), MotorZeroStatus::Acknowledged);
    MotorZeroTransaction overflow(4, 42, MotorZeroFamily::TaiHu, 262144);
    EXPECT_EQ(overflow.classify(reply(0x54, INT32_MAX)), MotorZeroStatus::Continue);
    EXPECT_EQ(overflow.classify(reply(0x08, 1)), MotorZeroStatus::Rejected);
    EXPECT_NE(overflow.request().can_data[0], 0x53);
}

TEST_F(MotorOperationTest, EverySupportedMotorCanSwitchLimitAndRestoreWhileAcceptingBody) {
    for (const auto& [name, motor] : motors.getAllMotors()) {
        if (motor.motor_type == "Syntron" || motor.motor_type == "AMPS") continue;
        SCOPED_TRACE(name);
        const auto slot = *topology.findByJointName(name);
        const bool gripper = name.find("gripper") != std::string::npos;
        const float physical = gripper ? (motor.gripper_spi_closed + motor.gripper_spi_open) / 2
                                       : (motor.limit_l + motor.limit_r) / 2;
        MotorFeedbackSample sample;
        sample.motor_id = topology.protocolMotorId(slot.group, slot.motor_index);
        sample.pos = physical; sample.temp = 25;
        feedback->updateMotorState(topology.canId(slot.group), sample.motor_id, sample, time);
        MotorOperationRequest r{MotorOperationType::SwitchMode, {name}, "VEL", true};
        ASSERT_TRUE(apply(r).success);
        r.type = MotorOperationType::SetPosLimit; r.mode.clear(); r.pos_limit_enabled = false;
        ASSERT_TRUE(apply(r).success);
        commands->setQueryOnlyMode(false);
        const float body_position = gripper ? 0.5f : physical * (motor.invert_direction ? -1 : 1);
        ASSERT_TRUE(commands->applyBodyCommand(slot, body_position, 0, 0));
        const auto resolved = commands->resolve(slot.group, slot.motor_index, gripper ? 0.5f : physical, 0, time);
        EXPECT_EQ(resolved.mode, ControlMode::VEL);
        EXPECT_NEAR(resolved.pos, gripper ? 0.5f : physical, 1e-6);
        r.pos_limit_enabled = true;
        ASSERT_TRUE(apply(r).success);
        r.type = MotorOperationType::RestoreMode;
        const auto result = apply(r);
        ASSERT_TRUE(result.success) << result.error_code;
        EXPECT_EQ(commands->configuredMotorMode(slot), motor.mode_id);
        EXPECT_FALSE(result.joints[0].override_active);
    }
}

TEST_F(MotorOperationTest, GripperTemporaryHoldAndBodyTargetsAreConvertedOnce) {
    const auto slot = *topology.findByJointName("Lgripper_Joint");
    const auto* motor = motors.getMotorState("Lgripper_Joint");
    MotorFeedbackSample sample;
    sample.motor_id = 8; sample.pos = 0.3; sample.temp = 25;
    feedback->updateMotorState(0, 8, sample, time);
    MotorOperationRequest r{MotorOperationType::SwitchMode, {"Lgripper_Joint"}, "MIT", true};
    ASSERT_TRUE(apply(r).success);
    EXPECT_NEAR(builder->build(1,time).motor_left.motors[slot.motor_index].pos, 0.3, 1e-6);
    ASSERT_TRUE(commands->holdBodyCommand(slot));
    commands->setQueryOnlyMode(false);
    EXPECT_NEAR(builder->build(2,time).motor_left.motors[slot.motor_index].pos, 0.3, 1e-6);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 0.25, 0.01, 0));
    const float target = motor->gripper_spi_closed + 0.25f * (motor->gripper_spi_open - motor->gripper_spi_closed);
    auto frame = builder->build(3,time);
    EXPECT_NEAR(frame.motor_left.motors[slot.motor_index].pos, target, 1e-6);
    EXPECT_NEAR(frame.motor_left.motors[slot.motor_index].vel, 0.01 * (motor->gripper_spi_open - motor->gripper_spi_closed), 1e-6);
    ASSERT_TRUE(commands->holdBodyCommand(slot));
    EXPECT_NEAR(builder->build(4,time).motor_left.motors[slot.motor_index].pos, target, 1e-6);
}

TEST_F(MotorOperationTest, ModeCapabilitiesAndPairCompletenessAreCheckedBeforeMutation) {
    MotorOperationRequest r{MotorOperationType::SwitchMode, {"Waist1_Joint"}, "MIT", true};
    EXPECT_EQ(commands->validateMotorOperation(r), "UNSUPPORTED_MODE");
    r.joint_names = {"Waist2_Joint"};
    EXPECT_EQ(commands->validateMotorOperation(r), "UNSUPPORTED_MODE");
    r.joint_names = {"Head1_Joint"};
    EXPECT_EQ(commands->validateMotorOperation(r), "MISSING_CALIBRATION_GAINS");
    const auto first = *topology.findByJointName("Larm3_Joint");
    const auto second = *topology.findByJointName("Larm4_Joint");
    commands->setParallelMotorSlots({first, second});
    r.joint_names = {"Larm3_Joint"}; r.mode = "VEL";
    EXPECT_EQ(commands->validateMotorOperation(r), "PARALLEL_PAIR_REQUIRED");
    r.joint_names.push_back("Larm4_Joint");
    EXPECT_TRUE(commands->validateMotorOperation(r).empty());
    r.mode = "MIT";
    EXPECT_TRUE(commands->validateMotorOperation(r).empty());
    EXPECT_FALSE(commands->hasMotorOperations());
}

TEST_F(MotorOperationTest, ParallelSafetyStopDiscardsTemporaryHold) {
    const auto first = *topology.findByJointName(names[0]);
    const auto second = *topology.findByJointName(names[1]);
    commands->setParallelMotorSlots({first, second});
    ASSERT_TRUE(take().success);
    commands->setQueryOnlyMode(false);
    EXPECT_FLOAT_EQ(left(builder->build(1, time)).vel, 0);
    ASSERT_TRUE(commands->forceStopBodyCommandPair(first, second));
    EXPECT_FLOAT_EQ(left(builder->build(2, time)).vel, 0);
    time += 200ms; seed();
    EXPECT_FLOAT_EQ(left(builder->build(3, time)).vel, 0);
    body();
    EXPECT_LT(left(builder->build(4, time)).vel, 0);
}

TEST_F(MotorOperationTest, GripperBodyPositionModePreservesConfiguredSpeed) {
    const auto slot = *topology.findByJointName("Lgripper_Joint");
    MotorFeedbackSample sample;
    sample.motor_id = 8; sample.pos = 0.3; sample.temp = 25;
    feedback->updateMotorState(0, 8, sample, time);
    MotorOperationRequest r{MotorOperationType::SwitchMode, {"Lgripper_Joint"}, "POS", true};
    ASSERT_TRUE(apply(r).success);
    commands->setQueryOnlyMode(false);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 0.5, 0.25, 0));
    EXPECT_FLOAT_EQ(builder->build(1, time).motor_left.motors[slot.motor_index].vel,
        0.25f);
    r.type = MotorOperationType::SetPosLimit; r.mode.clear();
    ASSERT_TRUE(apply(r).success);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 0.5, 0.25, 0));
    EXPECT_FLOAT_EQ(builder->build(2, time).motor_left.motors[slot.motor_index].vel,
        0.25f);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 1.5, 0.25, 0));
    EXPECT_NEAR(builder->build(3, time).motor_left.motors[slot.motor_index].pos,
        motors.getMotorState("Lgripper_Joint")->gripper_spi_open, 1e-6);
}

TEST_F(MotorOperationTest, GripperBodyVelocityLimitUsesMappedDirection) {
    const auto slot = *topology.findByJointName("Lgripper_Joint");
    MotorFeedbackSample sample;
    sample.motor_id = 8; sample.pos = 0.3; sample.temp = 25;
    feedback->updateMotorState(0, 8, sample, time);
    MotorOperationRequest r{MotorOperationType::SwitchMode, {"Lgripper_Joint"}, "VEL", true};
    ASSERT_TRUE(apply(r).success);
    r.type = MotorOperationType::SetPosLimit; r.mode.clear();
    ASSERT_TRUE(apply(r).success);
    commands->setQueryOnlyMode(false);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 1, -1, 0));
    EXPECT_FLOAT_EQ(commands->resolve(slot.group, slot.motor_index, 0.999f, 0, time).vel, 0);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 0, 1, 0));
    EXPECT_FLOAT_EQ(commands->resolve(slot.group, slot.motor_index, 0.999f, 0, time).vel, 1);
    r.pos_limit_enabled = false;
    ASSERT_TRUE(apply(r).success);
    ASSERT_TRUE(commands->applyBodyCommand(slot, 1, -1, 0));
    EXPECT_FLOAT_EQ(commands->resolve(slot.group, slot.motor_index, 0.999f, 0, time).vel, -1);
}

TEST_F(MotorOperationTest, RollbackRestoresGainsLimitsAndOverrideWhileKeepingNewBodyTargets) {
    body(0.1f, 0.0f);
    const auto before = left(builder->build(1, time));
    auto r = request(MotorOperationType::SwitchMode);
    r.mode = "MIT";
    ASSERT_TRUE(commands->applyMotorOperation(r, snapshots(names), true).success);
    EXPECT_FLOAT_EQ(left(builder->build(2, time)).kp, 0.0f);
    body(0.2f, 0.0f);
    ASSERT_TRUE(commands->rollbackMotorOperation());
    const auto restored = left(builder->build(3, time));
    EXPECT_EQ(restored.mode_id, before.mode_id);
    EXPECT_FLOAT_EQ(restored.kp, before.kp);
    EXPECT_FLOAT_EQ(restored.kd, before.kd);
    EXPECT_FLOAT_EQ(restored.pos, 0.2f);
    const auto status = commands->motorOperationStatus();
    for (const auto& state : status)
        if (state.joint_name == names[0]) EXPECT_FALSE(state.override_active);
    ASSERT_TRUE(take("MIT").success);
    const auto previous = left(builder->build(4, time));
    r.type = MotorOperationType::SetPosLimit; r.mode.clear(); r.pos_limit_enabled = false;
    ASSERT_TRUE(commands->applyMotorOperation(r, snapshots(names), true).success);
    ASSERT_TRUE(commands->rollbackMotorOperation());
    for (const auto& state : commands->motorOperationStatus()) {
        if (state.joint_name != names[0]) continue;
        EXPECT_TRUE(state.override_active);
        EXPECT_TRUE(state.pos_limit_enabled);
        EXPECT_EQ(state.effective_mode, ControlMode::MIT);
    }
    EXPECT_EQ(left(builder->build(5, time)).mode_id, previous.mode_id);
    EXPECT_FLOAT_EQ(left(builder->build(5, time)).kp, previous.kp);
}

TEST_F(MotorOperationTest, RollbackDoesNotResurrectClearedBodyTargets) {
    body();
    auto r = request(MotorOperationType::SwitchMode); r.mode = "MIT";
    ASSERT_TRUE(commands->applyMotorOperation(r, snapshots(names), true).success);
    commands->clearGroupCommands(PhysicalGroup::LeftArm);
    ASSERT_TRUE(commands->rollbackMotorOperation());
    const auto out = left(builder->build(1, time));
    EXPECT_EQ(out.mode_id, static_cast<uint8_t>(ControlMode::QUERY));
}
