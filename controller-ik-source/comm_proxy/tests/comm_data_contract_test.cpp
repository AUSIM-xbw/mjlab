#include "spi_script_fixture.h"

#include <cmath>
#include <limits>
#include <memory>
#include <thread>
#include <gtest/gtest.h>
#include <linux/spi/spidev.h>
#include <yaml-cpp/yaml.h>

#include "data/config_loader.h"
#include "data/command_cache.h"
#include "data/motor_cache.h"
#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "physical/spi_feedback_processor.h"
#include "physical/spi_frame_builder.h"

namespace {
using comm_ut::Reply;
using comm_ut::SpiScript;
using comm_ut::TransferRecord;
constexpr auto kWarmupWait = std::chrono::milliseconds(320);
constexpr uint8_t kSequence = 7;

TEST(RuntimeRateConfig, ReadsTopLevelRateAndRejectsInvalidPeriods) {
  auto root = YAML::LoadFile(COMM_UT_CONFIG);
  auto params = root["comm_proxy"]["ros__parameters"];
  CommProxyRuntimeConfig config;
  for (double rate : {50.0, 200.0, 250.5}) {
    params["state_rate_hz"] = rate;
    ASSERT_TRUE(loadCommProxyRuntimeConfig(root, "rate-test", config));
    EXPECT_DOUBLE_EQ(config.state_rate_hz, rate);
  }
  params.remove("state_rate_hz");
  ASSERT_TRUE(loadCommProxyRuntimeConfig(root, "rate-test", config));
  EXPECT_DOUBLE_EQ(config.state_rate_hz, 200.0);
  for (const auto* value : {"0", "-200", ".nan", ".inf", "1001", "fast"}) {
    params["state_rate_hz"] = YAML::Load(value);
    EXPECT_FALSE(loadCommProxyRuntimeConfig(root, "rate-test", config)) << value;
  }
}

TEST(SpiBusContract, InitializationAndTransferFailuresKeepExplicitStatus) {
  SpiScript unopened;
  unopened.Init({});
  SPIMessage command{};
  SPIReplyMessage received{};
  EXPECT_EQ(unopened.bus.syncSpiFrame(command, received), SPIFrameStatus::IoError);
  EXPECT_EQ(unopened.bus.readMcuVersion(*reinterpret_cast<McuVersionReply*>(&received)), SPIFrameStatus::IoError);
  EXPECT_FALSE(unopened.bus.init("/nonexistent/comm-ut/spi"));
  for (const auto request : {SPI_IOC_WR_MODE, SPI_IOC_WR_MAX_SPEED_HZ, SPI_IOC_WR_BITS_PER_WORD}) {
    SpiScript setup_failure;
    setup_failure.Init({}, request);
    EXPECT_FALSE(setup_failure.bus.init(setup_failure.Path()));
    EXPECT_EQ(setup_failure.bus.get_fd(), -1);
  }
  for (const auto result : {-1, 651}) {
    auto record = Reply(kSequence);
    record.result = result;
    SpiScript failed_transfer;
    failed_transfer.Init({record});
    ASSERT_TRUE(failed_transfer.bus.init(failed_transfer.Path()));
    EXPECT_EQ(failed_transfer.bus.syncSpiFrame(command, received),
        result < 0 ? SPIFrameStatus::IoError : SPIFrameStatus::ShortTransfer);
  }
}

TEST(SpiBusContract, PipelinedRepliesValidateEachWireBoundary) {
  const std::vector<SPIFrameStatus> expected = {SPIFrameStatus::InvalidSof,
    SPIFrameStatus::InvalidReplyType, SPIFrameStatus::InvalidPayloadLength,
    SPIFrameStatus::SeqMismatch, SPIFrameStatus::CrcMismatch, SPIFrameStatus::Ok};
  for (size_t corruption = 0; corruption < expected.size(); ++corruption) {
    SPIReplyMessage payload{};
    payload.motor_head.motors[0].pos = 1.25;
    auto received_record = Reply(kSequence, payload);
    const std::array<size_t, 5> offsets{0, 2, 3, 5, comm_ut::kCrcOffset};
    if (corruption < offsets.size()) ++received_record.wire[offsets[corruption]];
    SpiScript script;
    script.Init({Reply(0), received_record, Reply(0)});
    ASSERT_TRUE(script.bus.init(script.Path()));
    SPIMessage command{};
    command.msg_index = kSequence;
    SPIReplyMessage received{};
    EXPECT_EQ(script.bus.syncSpiFrame(command, received), SPIFrameStatus::NoPendingReply);
    EXPECT_EQ(script.bus.syncSpiFrame(command, received), expected[corruption]);
    if (expected[corruption] == SPIFrameStatus::Ok) EXPECT_FLOAT_EQ(received.motor_head.motors[0].pos, 1.25);
    script.bus.discardPendingReplyTracking();
    EXPECT_EQ(script.bus.syncSpiFrame(command, received), SPIFrameStatus::NoPendingReply);
    EXPECT_STRNE(spiFrameStatusName(expected[corruption]), "Unknown");
  }
  EXPECT_STREQ(spiFrameStatusName(static_cast<SPIFrameStatus>(255)), "Unknown");
}

TEST(SpiBusContract, VersionQueryAcceptsOnlySuccessfulVersionFormat) {
  for (const bool valid : {false, true}) {
    McuVersionReply version{};
    version.command = SPI_VERSION_QUERY_CMD;
    version.format_version = valid ? 1 : 0;
    version.app.major = 2;
    SPIReplyMessage payload{};
    std::memcpy(&payload, &version, sizeof(version));
    std::vector<TransferRecord> records;
    for (uint8_t attempt = 1; attempt <= 3; ++attempt) {
      records.push_back(Reply(0));
      records.push_back(Reply(attempt, payload));
    }
    SpiScript script;
    script.Init(records);
    ASSERT_TRUE(script.bus.init(script.Path()));
    McuVersionReply actual{};
    EXPECT_EQ(script.bus.readMcuVersion(actual), valid ? SPIFrameStatus::Ok : SPIFrameStatus::InvalidPayloadLength);
    if (valid) EXPECT_EQ(actual.app.major, 2);
  }
}

class MotorDataContract : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = YAML::LoadFile(COMM_UT_CONFIG);
    ASSERT_TRUE(loadCommProxyRuntimeConfig(root_, COMM_UT_CONFIG, config_));
    ASSERT_TRUE(motors_.yaml_init(root_, {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
    std::string error;
    auto& topology = MotorTopology::instance();
    ASSERT_TRUE(topology.configureWaistJointOrder(config_.waist_joint_mapping.motor_order, motors_, &error));
    ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
    cache_ = std::make_unique<MotorCache>(topology, motors_);
    commands_ = std::make_unique<CommandCache>(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
    commands_->initializeDefaults(motors_);
    feedback_ = std::make_unique<SpiFeedbackProcessor>(topology, *cache_, *commands_);
  }
  SPIReplyMessage ValidReply() {
    SPIReplyMessage reply{};
    auto& topology = MotorTopology::instance();
    const auto fill = [&](auto& group, PhysicalGroup kind) {
      for (int i = 0; i < topology.motorCount(kind); ++i) {
        group.motors[i].motor_id = topology.protocolMotorId(kind, i);
        group.motors[i].pos = 0.1f;
        group.motors[i].vel = 0.2f;
        group.motors[i].tor = 0.3f;
        group.motors[i].temp = 30.0f;
      }
    };
    fill(reply.motor_left, PhysicalGroup::LeftArm);
    fill(reply.motor_right, PhysicalGroup::RightArm);
    fill(reply.motor_chassis, PhysicalGroup::Chassis);
    fill(reply.motor_head, PhysicalGroup::Head);
    fill(reply.motor_waist, PhysicalGroup::Waist);
    return reply;
  }
  YAML::Node root_;
  CommProxyRuntimeConfig config_;
  UnifiedMotorState motors_;
  std::unique_ptr<MotorCache> cache_;
  std::unique_ptr<CommandCache> commands_;
  std::unique_ptr<SpiFeedbackProcessor> feedback_;
};

TEST_F(MotorDataContract, FeedbackWarmupFaultAndUnavailableResetState) {
  auto reply = ValidReply();
  feedback_->processReply(reply);
  EXPECT_TRUE(feedback_->hasValidState(PhysicalGroup::Head, 0));
  EXPECT_TRUE(feedback_->isNaNState(PhysicalGroup::Head, 0));
  std::this_thread::sleep_for(kWarmupWait);
  feedback_->processReply(reply);
  EXPECT_FALSE(feedback_->isNaNState(PhysicalGroup::Head, 0));
  EXPECT_FLOAT_EQ(feedback_->getMotorState(PhysicalGroup::Head, 0).temp, 30.0f);
  reply.motor_head.motors[0].errcode = static_cast<uint8_t>(MotorErrorCode::MotorOverTemperature);
  feedback_->processReply(reply);
  EXPECT_TRUE(feedback_->isNaNState(PhysicalGroup::Head, 0));
  EXPECT_EQ(feedback_->getMotorState(PhysicalGroup::Head, 0).errcode, reply.motor_head.motors[0].errcode);
  reply.motor_head.motors[0].errcode = static_cast<uint8_t>(MotorErrorCode::InvalidOrTimeoutState);
  feedback_->processReply(reply);
  EXPECT_TRUE(feedback_->isNaNState(PhysicalGroup::Head, 0));
}

TEST_F(MotorDataContract, MalformedFeedbackCannotPopulateValidCache) {
  auto reply = ValidReply();
  reply.motor_head.motors[0].motor_id = 255;
  feedback_->processReply(reply);
  EXPECT_FALSE(feedback_->hasValidState(PhysicalGroup::Head, 0));
  reply = ValidReply();
  reply.motor_head.motors[0].pos = std::numeric_limits<float>::quiet_NaN();
  feedback_->processReply(reply);
  EXPECT_FALSE(feedback_->hasValidState(PhysicalGroup::Head, 0));
  reply.motor_head.motors[0].pos = 2.0e6f;
  feedback_->processReply(reply);
  EXPECT_FALSE(feedback_->hasValidState(PhysicalGroup::Head, 0));
}

TEST_F(MotorDataContract, FourUnavailableArmFramesClearOnlyArmCommands) {
  using Clock = std::chrono::steady_clock;
  const MotorSlot left{PhysicalGroup::LeftArm, 0};
  const MotorSlot right{PhysicalGroup::RightArm, 0};
  const MotorSlot head{PhysicalGroup::Head, 0};
  ASSERT_TRUE(commands_->applyBodyCommand(left, 0.4f, 0.0f, 0.0f));
  ASSERT_TRUE(commands_->applyBodyCommand(right, 0.4f, 0.0f, 0.0f));
  ASSERT_TRUE(commands_->applyBodyCommand(head, 0.2f, 0.0f, 0.0f));

  auto offline_reply = ValidReply();
  for (auto& motor : offline_reply.motor_left.motors) motor.errcode = 255;
  for (auto& motor : offline_reply.motor_right.motors) motor.errcode = 255;
  for (int cycle = 0; cycle < 3; ++cycle) feedback_->processReply(offline_reply);
  EXPECT_TRUE(commands_->hasGroupCommand(PhysicalGroup::LeftArm));
  feedback_->processReply(offline_reply);
  EXPECT_FALSE(commands_->hasGroupCommand(PhysicalGroup::LeftArm));
  EXPECT_FALSE(commands_->hasGroupCommand(PhysicalGroup::RightArm));
  EXPECT_TRUE(commands_->hasGroupCommand(PhysicalGroup::Head));

  for (int cycle = 0; cycle < 3; ++cycle) {
    EXPECT_FALSE(commands_->applyBodyCommand(left, 0.4f, 0.0f, 0.0f));
    EXPECT_FALSE(commands_->applyBodyCommand(right, 0.4f, 0.0f, 0.0f));
  }
  EXPECT_FALSE(commands_->holdBodyCommand(left));
  EXPECT_FALSE(commands_->holdBodyCommand(right));
  EXPECT_TRUE(commands_->applyBodyCommand(head, 0.3f, 0.0f, 0.0f));

  EXPECT_EQ(commands_->resolve(left.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::QUERY);
  EXPECT_EQ(commands_->resolve(right.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::QUERY);

  auto partial_reply = ValidReply();
  partial_reply.motor_right.motors[0].errcode = 255;
  feedback_->processReply(partial_reply);
  std::this_thread::sleep_for(kWarmupWait);
  feedback_->processReply(partial_reply);
  EXPECT_FALSE(commands_->applyBodyCommand(left, 0.2f, 0.0f, 0.0f));
  EXPECT_FALSE(commands_->applyBodyCommand(right, 0.2f, 0.0f, 0.0f));

  const auto full_reply = ValidReply();
  feedback_->processReply(full_reply);
  std::this_thread::sleep_for(kWarmupWait);
  feedback_->processReply(full_reply);
  EXPECT_FALSE(commands_->holdBodyCommand(left));
  EXPECT_FALSE(commands_->holdBodyCommand(right));
  EXPECT_EQ(commands_->resolve(left.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::QUERY);
  EXPECT_EQ(commands_->resolve(right.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::QUERY);

  // A new finite target can resume control even if it differs from the feedback.
  EXPECT_TRUE(commands_->applyBodyCommand(left, 0.2f, 0.0f, 0.0f));
  EXPECT_TRUE(commands_->applyBodyCommand(right, 0.2f, 0.0f, 0.0f));
  EXPECT_EQ(commands_->resolve(left.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::MIT);
  EXPECT_EQ(commands_->resolve(right.group, 0, 0.1f, 0.0f, Clock::now()).mode, ControlMode::MIT);
}

TEST_F(MotorDataContract, RuntimeConfigRejectsInvalidBoundaryFields) {
  const std::vector<std::pair<std::string, YAML::Node>> invalid = {
    {"parallel_mechanisms", YAML::Load("garbage")},
    {"parallel_mechanisms", YAML::Load("{test: {enabled: y, structural_joints: [Waist1_Joint]}}")},
    {"waist_motor_order", YAML::Load("[Waist1_Joint, Waist1_Joint, Waist3_Joint]")},
    {"waist_body_order", YAML::Load("[Waist1_Joint]")},
    {"waist_yaw_joint", YAML::Load("unknown")},
    {"body_err_bad_sof_timeout_ms", YAML::Load("-1")},
    {"startup_motor_debug_group", YAML::Load("unknown")},
    {"body_command_prediction_period_seconds", YAML::Load("0")},
    {"gripper_command_mode", YAML::Load("unknown")}};
  for (const auto& field : invalid) {
    auto changed = YAML::Clone(root_);
    changed["comm_proxy"]["ros__parameters"]["comm_proxy"][field.first] = field.second;
    CommProxyRuntimeConfig parsed;
    EXPECT_FALSE(loadCommProxyRuntimeConfig(changed, "test-fixture", parsed)) << field.first;
  }
  CommProxyRuntimeConfig parsed;
  EXPECT_FALSE(loadCommProxyRuntimeConfig(YAML::Load("{}"), "test-fixture", parsed));
  EXPECT_EQ(normalizeSpiDevicePath(""), "/dev/spidev4.0");
  EXPECT_EQ(normalizeSpiDevicePath("1.0"), "/dev/spidev1.0");
}

TEST_F(MotorDataContract, CommandModesPreserveHoldsAndPrioritizeQueryAndTimeout) {
  auto& topology = MotorTopology::instance();
  EXPECT_FALSE(commands_->hasAnyCommand());
  EXPECT_FALSE(commands_->isQueryOnlyMode());
  EXPECT_FALSE(commands_->holdBodyCommand({PhysicalGroup::LeftArm, -1}));
  EXPECT_FALSE(commands_->updateMotorCommand(PhysicalGroup::Head, 999, 0, 0, 0));
  const auto now = std::chrono::steady_clock::time_point{};
  for (const auto group : topology.commandOrder()) {
    if (topology.motorCount(group) == 0) {
      EXPECT_FALSE(commands_->updateMotorCommand(group, 0, 0.2f, 0.1f, 0.01f));
      EXPECT_FALSE(commands_->holdBodyCommand({group, 0}));
      EXPECT_FALSE(commands_->resolve(group, 0, 0, 0, now).enabled);
      MotorOperationRequest request{};
      request.type = MotorOperationType::SwitchMode;
      request.mode = "VEL";
      request.joint_names = {"LFSteer_Joint"};
      EXPECT_EQ(commands_->validateMotorOperation(request), "UNSUPPORTED_JOINT");
      continue;
    }
    ASSERT_TRUE(commands_->updateMotorCommand(group, 0, 0.2f, 0.1f, 0.01f));
    commands_->markGroupCommandReceived(group);
    EXPECT_TRUE(commands_->hasAnyCommand());
    EXPECT_TRUE(commands_->holdBodyCommand({group, 0}));
    const auto held = commands_->resolve(group, 0, 0.0f, 0.0f, now);
    EXPECT_TRUE(held.enabled);
    commands_->setQueryOnlyMode(true);
    EXPECT_TRUE(commands_->isQueryOnlyMode());
    EXPECT_EQ(commands_->resolve(group, 0, 0, 0, now).mode, ControlMode::QUERY);
    commands_->setQueryOnlyMode(false);
    commands_->setTimeoutStopMode(true);
    const auto stopped = commands_->resolve(group, 0, 0, 0, now);
    EXPECT_TRUE(stopped.enabled);
    EXPECT_TRUE(stopped.mode == ControlMode::QUERY || stopped.force_stop);
    commands_->setTimeoutStopMode(false);
    commands_->clearGroupCommands(group);
    EXPECT_FALSE(commands_->hasGroupCommand(group));
  }
  EXPECT_FALSE(commands_->hasAnyCommand());
  EXPECT_FALSE(commands_->resolve(PhysicalGroup::Head, -1, 0, 0, now).enabled);
  EXPECT_EQ(commands_->resolveGroup(PhysicalGroup::Head, {}, {}, now).size(),
      static_cast<size_t>(topology.motorCount(PhysicalGroup::Head)));
}

TEST_F(MotorDataContract, PairCommandRejectsInvalidSlotsWithoutMutatingAcceptedPair) {
  const MotorSlot first{PhysicalGroup::Waist, 2};
  const MotorSlot second{PhysicalGroup::Waist, 1};
  CommandCache pair_commands(MotorTopology::instance(), {}, config_.position_limit_prediction,
      config_.gripper_command);
  pair_commands.initializeDefaults(motors_);
  std::string error;
  EXPECT_FALSE(pair_commands.applyBodyCommandPair(first,
      std::numeric_limits<float>::quiet_NaN(), 0, 0, second, 0, 0, 0, &error));
  EXPECT_FALSE(error.empty());
  error.clear();
  EXPECT_FALSE(pair_commands.applyBodyCommandPair(first, 0, 0, 0,
      {PhysicalGroup::Waist, -1}, 0, 0, 0, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_TRUE(pair_commands.applyBodyCommandPair(first, 0, 0, 0, second, 0, 0, 0, &error));
  EXPECT_TRUE(pair_commands.hasGroupCommand(PhysicalGroup::Waist));
  EXPECT_FALSE(pair_commands.applyBodyCommandPair(first, 0.01f, 0, 0, second,
      std::numeric_limits<float>::quiet_NaN(), 0, 0, &error));
  EXPECT_FLOAT_EQ(pair_commands.resolve(PhysicalGroup::Waist, first.motor_index,
      0, 0, std::chrono::steady_clock::time_point{}).pos, 0.0f);
}
class DamiaoPvtCollection : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = YAML::LoadFile(COMM_UT_CONFIG);
    auto params = root_["comm_proxy"]["ros__parameters"];
    params["comm_proxy"]["head1_collect"] = "y";
    params["comm_proxy"]["head1"] = -0.2f;
    params["comm_proxy"]["head2_collect"] = "y";
    params["comm_proxy"]["head2"] = 0.1f;
    // Test the selector default independently of the deployed robot profile.
    params["comm_proxy"].remove("head1_effort_source");
    params["comm_proxy"].remove("head2_effort_source");
    for (const auto* joint : {"joint1", "joint2"}) {
      auto motor = params["controllers"]["head_controller"]["joint_config"][joint]["motor_config"];
      motor["run_mode"] = "pvt";
      motor["vel_limit"] = 1.25f;
      motor["current_limit"] = 2.0f;
      motor["pvt_max_current"] = 10.0f;
    }
  }
  YAML::Node Head1() {
    return root_["comm_proxy"]["ros__parameters"]["controllers"]["head_controller"]
                ["joint_config"]["joint1"]["motor_config"];
  }
  bool Load() {
    return loadCommProxyRuntimeConfig(root_, "pvt-test", config_) &&
        motors_.yaml_init(root_, {"kt", "limit_l", "limit_r"}, "pvt-test") &&
        validateDataCollectionMotorConfigs(motors_, config_.data_collection_joints);
  }
  YAML::Node root_;
  CommProxyRuntimeConfig config_;
  UnifiedMotorState motors_;
};

TEST_F(DamiaoPvtCollection, SpiFrameUsesConfiguredPositionSpeedAndCurrentDespiteUpstream) {
  auto second = root_["comm_proxy"]["ros__parameters"]["controllers"]["head_controller"]
                     ["joint_config"]["joint2"]["motor_config"];
  second["vel_limit"] = 2.5f;
  second["current_limit"] = 2.5f;
  second["pvt_max_current"] = 5.0f;
  for (bool inverted : {false, true}) {
    Head1()["invert_direction"] = inverted;
    ASSERT_TRUE(Load());
    auto& topology = MotorTopology::instance();
    std::string error;
    ASSERT_TRUE(topology.configureWaistJointOrder(config_.waist_joint_mapping.motor_order, motors_, &error));
    ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
    CommandCache commands(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
    commands.initializeDefaults(motors_);
    MotorCache feedback(topology, motors_);
    SpiFrameBuilder builder(topology, commands, feedback, std::vector<ParallelMechanismControlAdapter*>{});
    const auto now = std::chrono::steady_clock::now();
    for (bool upstream : {false, true}) {
      if (upstream) {
        ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, 0.4f, 0.8f, 0.9f));
        ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 1}, -0.3f, 0.6f, 0.7f));
      }
      const auto frame = builder.build(0, now);
      const auto& first_cmd = frame.motor_head.motors[0];
      EXPECT_EQ(first_cmd.mode_id, static_cast<uint8_t>(ControlMode::PVT));
      EXPECT_FLOAT_EQ(first_cmd.pos, inverted ? 0.2f : -0.2f);
      EXPECT_FLOAT_EQ(first_cmd.vel, 1.25f); // Magnitude: never direction-inverted.
      EXPECT_FLOAT_EQ(first_cmd.tor, 0.2f);  // 2 A / 10 A, not amperes or Nm.
      const auto& second_cmd = frame.motor_head.motors[1];
      EXPECT_EQ(second_cmd.mode_id, static_cast<uint8_t>(ControlMode::PVT));
      EXPECT_FLOAT_EQ(second_cmd.pos, 0.1f);
      EXPECT_FLOAT_EQ(second_cmd.vel, 2.5f);
      EXPECT_FLOAT_EQ(second_cmd.tor, 0.5f);
    }
    commands.setQueryOnlyMode(true);
    EXPECT_EQ(builder.build(0, now).motor_head.motors[0].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
    commands.setQueryOnlyMode(false);
    commands.setTimeoutStopMode(true);
    EXPECT_EQ(builder.build(0, now).motor_head.motors[0].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
  }
}

TEST_F(DamiaoPvtCollection, DisabledCollectionKeepsUpstreamPvtWithoutMaximumCurrent) {
  root_["comm_proxy"]["ros__parameters"]["comm_proxy"]["head1_collect"] = "n";
  Head1().remove("pvt_max_current");
  ASSERT_TRUE(Load());
  auto& topology = MotorTopology::instance();
  std::string error;
  ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
  CommandCache commands(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
  commands.initializeDefaults(motors_);
  ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, 0.3f, 0.8f, 0.4f));
  const auto cmd = commands.resolve(PhysicalGroup::Head, 0, 0, 0, std::chrono::steady_clock::now());
  EXPECT_EQ(cmd.mode, ControlMode::PVT);
  EXPECT_FLOAT_EQ(cmd.pos, 0.3f);
  EXPECT_FLOAT_EQ(cmd.vel, 0.8f);
  EXPECT_FLOAT_EQ(cmd.tor, 0.4f);
}

TEST_F(DamiaoPvtCollection, PositionCollectionRetainsExistingModeAndSpeed) {
  Head1()["run_mode"] = "position";
  Head1().remove("pvt_max_current");
  ASSERT_TRUE(Load());
  auto& topology = MotorTopology::instance();
  std::string error;
  ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
  CommandCache commands(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
  commands.initializeDefaults(motors_);
  const auto cmd = commands.resolve(PhysicalGroup::Head, 0, 0, 0, std::chrono::steady_clock::now());
  EXPECT_EQ(cmd.mode, ControlMode::POS);
  EXPECT_FLOAT_EQ(cmd.pos, -0.2f);
  EXPECT_FLOAT_EQ(cmd.vel, 1.25f);
  EXPECT_FLOAT_EQ(cmd.tor, 0.0f);
}

TEST_F(DamiaoPvtCollection, ConfigEffortFollowsLiveMotionAndRemainsPositiveWhenInverted) {
  auto policy = root_["comm_proxy"]["ros__parameters"]["comm_proxy"];
  policy["head1_collect"] = "n";
  policy["head2_collect"] = "n";
  policy["head1_effort_source"] = "config";
  policy["head2_effort_source"] = "body_cmd";
  for (bool inverted : {false, true}) {
    Head1()["invert_direction"] = inverted;
    ASSERT_TRUE(Load());
    auto& topology = MotorTopology::instance();
    std::string error;
    ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
    CommandCache commands(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
    commands.initializeDefaults(motors_);
    MotorCache feedback(topology, motors_);
    SpiFrameBuilder builder(topology, commands, feedback, std::vector<ParallelMechanismControlAdapter*>{});
    const auto now = std::chrono::steady_clock::now();
    EXPECT_EQ(builder.build(0, now).motor_head.motors[0].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
    float position = 0.1f;
    for (float upstream : {0.9f, std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
      EXPECT_FLOAT_EQ(commands.resolveBodyCommandEffort({PhysicalGroup::Head, 0}, upstream), 0.2f);
      ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, position, 0.4f, upstream));
      ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 1}, -0.3f, 0.7f, 0.6f));
      const auto frame = builder.build(0, now);
      const auto cmd = frame.motor_head.motors[0];
      EXPECT_EQ(cmd.mode_id, static_cast<uint8_t>(ControlMode::PVT));
      EXPECT_FLOAT_EQ(cmd.pos, inverted ? -position : position);
      EXPECT_FLOAT_EQ(cmd.vel, inverted ? -0.4f : 0.4f);
      EXPECT_FLOAT_EQ(cmd.tor, 0.2f);
      EXPECT_FLOAT_EQ(frame.motor_head.motors[1].tor, 0.6f);
      position += 0.1f;
    }
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, nan, 0.4f, nan));
    EXPECT_FALSE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, 0.2f, nan, nan));
    EXPECT_FALSE(commands.applyBodyCommand({PhysicalGroup::Head, 1}, 0.2f, 0.4f, nan));
    commands.setQueryOnlyMode(true);
    EXPECT_EQ(builder.build(0, now).motor_head.motors[0].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
    commands.setQueryOnlyMode(false);
    commands.setTimeoutStopMode(true);
    EXPECT_EQ(builder.build(0, now).motor_head.motors[0].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
  }
}

TEST_F(DamiaoPvtCollection, HeadEffortSourcesValidateIndependentlyAndDefaultToBodyCommand) {
  const auto original = YAML::Clone(root_);
  for (const auto* key : {"head1_effort_source", "head2_effort_source"}) {
    for (const auto* value : {"fixed", "null", "[]", "true"}) {
      root_ = YAML::Clone(original);
      root_["comm_proxy"]["ros__parameters"]["comm_proxy"][key] = YAML::Load(value);
      EXPECT_FALSE(Load()) << key << "=" << value;
    }
  }
  root_ = YAML::Clone(original);
  auto policy = root_["comm_proxy"]["ros__parameters"]["comm_proxy"];
  policy["head1_collect"] = "n";
  policy["head1_effort_source"] = "config";
  ASSERT_TRUE(Load());
  EXPECT_EQ(config_.data_collection_joints.head1.effort_source, HeadEffortSource::Config);
  EXPECT_EQ(config_.data_collection_joints.head2.effort_source, HeadEffortSource::BodyCommand);
  Head1()["run_mode"] = "mit";
  EXPECT_FALSE(Load());
  policy["head1_collect"] = "y"; // Collection mode takes precedence over the effort selector.
  EXPECT_TRUE(Load());
  policy["head1_collect"] = "n";
  Head1()["run_mode"] = "pvt";
  Head1().remove("pvt_max_current");
  EXPECT_FALSE(Load());
  Head1()["pvt_max_current"] = 1.0f; // current_limit=2 A exceeds the reference maximum.
  EXPECT_FALSE(Load());
  policy.remove("head1_effort_source");
  Head1().remove("pvt_max_current");
  EXPECT_TRUE(Load());
  EXPECT_EQ(config_.data_collection_joints.head1.effort_source, HeadEffortSource::BodyCommand);
}

TEST_F(DamiaoPvtCollection, MitCollectionKeepsDeployedHoldModeAndGains) {
  Head1()["run_mode"] = "mit";
  Head1().remove("pvt_max_current");
  Head1().remove("kp");
  Head1().remove("kd");
  Head1()["mit_kp"] = 23.0f;
  Head1()["mit_kd"] = 1.5f;
  for (bool inverted : {false, true}) {
    Head1()["invert_direction"] = inverted;
    ASSERT_TRUE(Load());
    auto& topology = MotorTopology::instance();
    std::string error;
    ASSERT_TRUE(topology.configureFromMotorState(motors_, &error));
    CommandCache commands(topology, config_.data_collection_joints,
        config_.position_limit_prediction, config_.gripper_command);
    commands.initializeDefaults(motors_);
    MotorCache feedback(topology, motors_);
    SpiFrameBuilder builder(topology, commands, feedback, std::vector<ParallelMechanismControlAdapter*>{});
    for (bool upstream : {false, true}) {
      if (upstream) ASSERT_TRUE(commands.applyBodyCommand({PhysicalGroup::Head, 0}, 0.4f, 0.8f, 0.9f));
      const auto cmd = builder.build(0, std::chrono::steady_clock::now()).motor_head.motors[0];
      EXPECT_EQ(cmd.mode_id, static_cast<uint8_t>(ControlMode::MIT));
      EXPECT_FLOAT_EQ(cmd.pos, inverted ? 0.2f : -0.2f);
      EXPECT_FLOAT_EQ(cmd.vel, 0.0f);
      EXPECT_FLOAT_EQ(cmd.tor, 0.0f);
      EXPECT_FLOAT_EQ(cmd.kp, 23.0f);
      EXPECT_FLOAT_EQ(cmd.kd, 1.5f);
    }
  }
}

TEST_F(DamiaoPvtCollection, RequiresExplicitFiniteCurrentAndSpeedWithinProtocolBounds) {
  const auto original = YAML::Clone(root_);
  for (const auto* key : {"current_limit", "pvt_max_current", "vel_limit"}) {
    root_ = YAML::Clone(original);
    Head1().remove(key);
    EXPECT_FALSE(Load()) << "missing " << key;
    for (const auto* value : {"null", "[]", ".nan", ".inf", "-1"}) {
      root_ = YAML::Clone(original);
      Head1()[key] = YAML::Load(value);
      EXPECT_FALSE(Load()) << key << "=" << value;
    }
  }
  for (const auto& entry : std::vector<std::pair<std::string, float>>{
           {"current_limit", 10.1f}, {"pvt_max_current", 0}, {"vel_limit", 0}, {"vel_limit", 100.1f}}) {
    root_ = YAML::Clone(original);
    Head1()[entry.first] = entry.second;
    EXPECT_FALSE(Load()) << entry.first << "=" << entry.second;
  }
  root_ = YAML::Clone(original);
  Head1()["vel_limit"] = 100.0f;
  for (float current : {0.0f, 10.0f}) {
    Head1()["current_limit"] = current;
    EXPECT_TRUE(Load());
  }
}
}  // namespace
