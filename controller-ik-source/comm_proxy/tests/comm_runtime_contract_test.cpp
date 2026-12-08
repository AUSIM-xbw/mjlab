#include "spi_script_fixture.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <thread>
#include <dlfcn.h>
#include <gtest/gtest.h>
#include <rcl/error_handling.h>
#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>
#include <tinyxml2.h>
#include <morphilog.h>
#include "app/comm_proxy_node.h"
#include "app/comm_proxy_runtime.h"
#include "data/urdf_joint_limits.h"

namespace {
std::atomic<bool> timeout_next_goal_response{false};
}

// Exercise the real rclcpp_action failure path, before its accepted callback.
extern "C" rcl_ret_t rcl_action_send_goal_response(
    const rcl_action_server_t* server, rmw_request_id_t* header, void* response) {
  if (timeout_next_goal_response.exchange(false)) {
    RCL_SET_ERROR_MSG("injected goal response timeout");
    return RCL_RET_TIMEOUT;
  }
  using SendResponse = decltype(&rcl_action_send_goal_response);
  static const auto send = reinterpret_cast<SendResponse>(
      dlsym(RTLD_NEXT, "rcl_action_send_goal_response"));
  if (!send) {
    RCL_SET_ERROR_MSG("cannot resolve real goal response function");
    return RCL_RET_ERROR;
  }
  return send(server, header, response);
}

namespace {
constexpr auto kWaitTimeout = std::chrono::seconds(3);
constexpr auto kPollInterval = std::chrono::milliseconds(2);
constexpr size_t kReplyBudget = 4000;

bool WaitFor(const std::function<bool()>& predicate) {
  const auto deadline = std::chrono::steady_clock::now() + kWaitTimeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(kPollInterval);
  }
  return predicate();
}

void SpinFor(rclcpp::Executor& executor, std::chrono::milliseconds duration) {
  const auto deadline = std::chrono::steady_clock::now() + duration;
  while (std::chrono::steady_clock::now() < deadline) {
    executor.spin_some();
    std::this_thread::sleep_for(kPollInterval);
  }
}

SPIReplyMessage Feedback(const MotorTopology& topology, bool parallel = false) {
  SPIReplyMessage reply{};
  const auto fill = [&](auto& group, PhysicalGroup kind) {
    for (int i = 0; i < topology.motorCount(kind); ++i) {
      group.motors[i].motor_id = topology.protocolMotorId(kind, i);
      group.motors[i].pos = parallel && kind == PhysicalGroup::Waist ? 0.0f : 0.1f;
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

std::vector<comm_ut::TransferRecord> Replies(const SPIReplyMessage& payload) {
  auto record = comm_ut::Reply(0, payload);
  record.result = comm_ut::kWireSize + 1;
  return std::vector<comm_ut::TransferRecord>(kReplyBudget, record);
}

class CommRuntimeContract : public ::testing::Test {
 protected:
  void SetUp() override {
    rclcpp::init(0, nullptr);
    morphilog::Config log;
    log.default_level = morphilog::LogLevel::ERROR;
    log.output.enable_file = false;
    morphilog::init(log);
  }
  void TearDown() override {
    morphilog::shutdown();
    if (rclcpp::ok()) rclcpp::shutdown();
  }
};

TEST_F(CommRuntimeContract, LifecycleRejectsInvalidConfigAndStopIsIdempotent) {
  CommProxyRuntime runtime(YAML::Load("{}"), "invalid-test-config");
  EXPECT_FALSE(runtime.start());
  EXPECT_FALSE(runtime.initialize());
  runtime.requestStop();
  runtime.waitForShutdown();
  runtime.stop();
  runtime.stop();
}

TEST_F(CommRuntimeContract, DamiaoPvtCollectionRequiresCurrentConfigBeforeModeWrites) {
  for (bool valid : {false, true}) {
    // Each runtime's stop() shuts down the global ROS context.
    if (!rclcpp::ok()) rclcpp::init(0, nullptr);
    auto root = YAML::LoadFile(COMM_UT_CONFIG);
    auto params = root["comm_proxy"]["ros__parameters"];
    comm_ut::SpiScript script;
    script.Init(Replies({}));
    params["comm_proxy"]["spidev"] = "/dev/spidev" + script.Path();
    params["urdf_path"] = COMM_UT_URDF;
    params["comm_proxy"]["head1_collect"] = "y";
    params["comm_proxy"]["head1"] = -0.2f;
    auto motor = params["controllers"]["head_controller"]["joint_config"]["joint1"]["motor_config"];
    motor["run_mode"] = "pvt";
    motor["vel_limit"] = 1.25f;
    motor["current_limit"] = 2.0f;
    if (valid) motor["pvt_max_current"] = 10.0f;
    CommProxyRuntime runtime(root, "pvt-runtime-test");
    ASSERT_EQ(runtime.initialize(), valid);
    if (valid) EXPECT_GT(script.Header().mode_config_writes, 0U);
    else EXPECT_EQ(script.Header().mode_config_writes, 0U);
    runtime.stop();
  }
}

TEST(UrdfJointLimits, MatchesNamesBeforeMotorInitializationAndKeepsGripperStroke) {
  auto root = YAML::LoadFile(COMM_UT_CONFIG);
  auto params = root["comm_proxy"]["ros__parameters"];
  params["urdf_path"] = COMM_UT_URDF;
  params.remove("urdf_revolute_limit_margin_rad");  // Older board configs keep the default margin.
  auto arm = params["controllers"]["left_arm_controller"]["joint_config"];
  auto motor = arm["joint2"]["motor_config"];
  motor.remove("pos_limit");
  motor["invert_direction"] = true;
  const auto stroke = arm["joint8"]["motor_config"]["pos_limit"].as<std::vector<float>>();
  UnifiedMotorState motors;
  ASSERT_TRUE(motors.yaml_init(withUrdfJointLimits(root, {}), {"kt", "limit_l", "limit_r"}, "test"));
  const auto* left2 = motors.getMotorState("Larm2_Joint");
  ASSERT_NE(left2, nullptr);
  EXPECT_EQ(left2->motor_id, 2);
  EXPECT_FLOAT_EQ(left2->limit_l, -2.0444f);
  EXPECT_FLOAT_EQ(left2->limit_r, 0.2118f);
  const auto* slide = motors.getMotorState("Waist1_Joint");
  ASSERT_NE(slide, nullptr);
  EXPECT_FLOAT_EQ(slide->limit_l, 0.0f);
  EXPECT_FLOAT_EQ(slide->limit_r, 0.3f);
  const auto* gripper = motors.getMotorState("Lgripper_Joint");
  ASSERT_NE(gripper, nullptr);
  EXPECT_FLOAT_EQ(gripper->limit_l, stroke.at(0));
  EXPECT_FLOAT_EQ(gripper->limit_r, stroke.at(1));
  arm["joint2"]["name"] = "absent_joint";
  EXPECT_THROW(withUrdfJointLimits(root, {}), std::runtime_error);
}

TEST(UrdfJointLimits, ConfiguredStructuralRangeOverridesUrdfAndKeepsMotorStroke) {
  auto root = YAML::LoadFile(COMM_UT_PARALLEL_CONFIG);
  auto params = root["comm_proxy"]["ros__parameters"];
  params["urdf_path"] = COMM_UT_URDF;
  params["urdf_revolute_limit_margin_rad"] = 0.1f;
  auto waist = params["comm_proxy"]["parallel_mechanisms"]["waist"];
  waist["geometry"]["coordinate_ranges"]["roll"]["min"] = -3.0;
  CommProxyRuntimeConfig config;
  ASSERT_TRUE(loadCommProxyRuntimeConfig(root, "fixture", config));
  auto resolved = withUrdfJointLimits(root, config.parallel_mechanisms)["comm_proxy"]["ros__parameters"];
  const auto ranges = resolved["comm_proxy"]["parallel_mechanisms"]["waist"]["geometry"]["coordinate_ranges"];
  EXPECT_FLOAT_EQ(ranges[0][0].as<float>(), -3.0f);
  EXPECT_FLOAT_EQ(ranges[0][1].as<float>(), 0.52f);
  EXPECT_FLOAT_EQ(ranges[1][0].as<float>(), -0.01f);
  EXPECT_FLOAT_EQ(ranges[1][1].as<float>(), 0.55f);
  const auto stroke = resolved["controllers"]["trunk_controller"]["joint_config"]["joint1"]["motor_config"]["pos_limit"];
  EXPECT_FLOAT_EQ(stroke[0].as<float>(), -1.02f);
  EXPECT_FLOAT_EQ(stroke[1].as<float>(), 0.01f);
}

TEST(UrdfJointLimits, ConfigurableMarginAcceptsZeroAndRejectsInvalidRanges) {
  auto root = YAML::LoadFile(COMM_UT_CONFIG);
  auto params = root["comm_proxy"]["ros__parameters"];
  params["urdf_path"] = COMM_UT_URDF;
  for (float margin : {0.0f, 0.1f}) {
    params["urdf_revolute_limit_margin_rad"] = margin;
    const auto resolved = withUrdfJointLimits(root, {});
    const auto arm = resolved["comm_proxy"]["ros__parameters"]["controllers"]["left_arm_controller"]["joint_config"];
    const auto limits = arm["joint6"]["motor_config"]["pos_limit"];
    EXPECT_FLOAT_EQ(limits[0].as<float>(), -0.7854f + margin);
    EXPECT_FLOAT_EQ(limits[1].as<float>(), 0.7854f - margin);
  }
  for (const char* invalid : {"-0.1", ".nan", ".inf", "abc", "100"}) {
    params["urdf_revolute_limit_margin_rad"] = invalid;
    EXPECT_ANY_THROW(withUrdfJointLimits(root, {})) << invalid;
  }
}

TEST_F(CommRuntimeContract, AbsentChassisStartsWithChassislessUrdfAndRejectsPartialConfig) {
  auto root = YAML::LoadFile(COMM_UT_CONFIG);
  auto params = root["comm_proxy"]["ros__parameters"];
  const auto full_chassis = YAML::Clone(params["controllers"]["chassis_controller"]);
  params["controllers"].remove("chassis_controller");
  comm_ut::SpiScript script;
  script.Init(Replies({}));
  tinyxml2::XMLDocument urdf;
  ASSERT_EQ(urdf.LoadFile(COMM_UT_URDF), tinyxml2::XML_SUCCESS);
  auto* robot = urdf.RootElement();
  for (auto* joint = robot->FirstChildElement("joint"); joint;) {
    auto* next = joint->NextSiblingElement("joint");
    const std::string name = joint->Attribute("name");
    if (name.find("Steer_Joint") != std::string::npos || name.find("Hub_Joint") != std::string::npos)
      robot->DeleteChild(joint);
    joint = next;
  }
  const auto path = script.Path() + ".urdf";
  ASSERT_EQ(urdf.SaveFile(path.c_str()), tinyxml2::XML_SUCCESS);
  params["urdf_path"] = path;
  params["comm_proxy"]["spidev"] = "/dev/spidev" + script.Path();
  {
    CommProxyRuntime runtime(root, "chassisless-config");
    ASSERT_TRUE(runtime.initialize());
    EXPECT_EQ(MotorTopology::instance().motorCount(PhysicalGroup::Chassis), 0);
    EXPECT_FALSE(MotorTopology::instance().findByJointName("LFSteer_Joint"));
    EXPECT_FALSE(MotorTopology::instance().isCommandable(PhysicalGroup::Chassis));
    ASSERT_TRUE(runtime.start());
    runtime.stop();
  }
  // An explicitly configured chassis must still exist in the URDF.
  params["controllers"]["chassis_controller"] = full_chassis;
  EXPECT_THROW(withUrdfJointLimits(root, {}), std::runtime_error);
  std::filesystem::remove(path);
  params["urdf_path"] = COMM_UT_URDF;
  UnifiedMotorState motors;
  std::string error;
  auto& topology = MotorTopology::instance();
  ASSERT_TRUE(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, "full-config"));
  ASSERT_TRUE(topology.configureFromMotorState(motors, &error)) << error;
  EXPECT_EQ(topology.motorCount(PhysicalGroup::Chassis), 8);
  EXPECT_TRUE(topology.findByJointName("LFSteer_Joint"));
  params["controllers"]["chassis_controller"]["joint_config"].remove("joint1");
  ASSERT_TRUE(motors.yaml_init(root, {"kt", "limit_l", "limit_r"}, "partial-config"));
  EXPECT_FALSE(topology.configureFromMotorState(motors, &error));
  EXPECT_NE(error.find("LFSteer_Joint"), std::string::npos);
}

TEST_F(CommRuntimeContract, ValidConfigurationStartsWithoutPhysicalSpiAndStopsPromptly) {
  auto root = YAML::LoadFile(COMM_UT_CONFIG);
  comm_ut::SpiScript script;
  script.Init(Replies({}));
  root["comm_proxy"]["ros__parameters"]["comm_proxy"]["spidev"] = "/dev/spidev" + script.Path();
  root["comm_proxy"]["ros__parameters"]["urdf_path"] = COMM_UT_URDF;
  CommProxyRuntime runtime(root, COMM_UT_CONFIG);
  ASSERT_TRUE(runtime.initialize());
  EXPECT_TRUE(runtime.initialize());
  ASSERT_TRUE(runtime.start());
  EXPECT_TRUE(runtime.start());
  runtime.requestStop();
  runtime.waitForShutdown();
  const auto start = std::chrono::steady_clock::now();
  runtime.stop();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
}

TEST_F(CommRuntimeContract, RepeatedImmediateStopCannotLoseExecutorCancellation) {
  constexpr int kShutdownAttempts = 20;
  constexpr auto kShutdownLimit = std::chrono::seconds(1);
  for (int attempt = 0; attempt < kShutdownAttempts; ++attempt) {
    SCOPED_TRACE(attempt);
    if (attempt != 0) rclcpp::init(0, nullptr);
    auto root = YAML::LoadFile(COMM_UT_CONFIG);
    comm_ut::SpiScript script;
    script.Init(Replies({}));
    root["comm_proxy"]["ros__parameters"]["comm_proxy"]["spidev"] =
        "/dev/spidev" + script.Path();
    root["comm_proxy"]["ros__parameters"]["urdf_path"] = COMM_UT_URDF;
    CommProxyRuntime runtime(root, COMM_UT_CONFIG);
    ASSERT_TRUE(runtime.initialize());
    ASSERT_TRUE(runtime.start());
    const auto stop_start = std::chrono::steady_clock::now();
    runtime.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - stop_start, kShutdownLimit);
  }
}

class NodeHarness {
 public:
  NodeHarness() : topology_(MotorTopology::instance()) {}
  void Init(const std::string& path = COMM_UT_CONFIG, const std::string& debug_group = "none",
            const CommProxyRuntimeConfig::MotorOperationConfig& operation = {}, uint64_t zero_reply_mode = 0,
            bool reject_velocity_mode = false, bool bounded_feedback = false,
            std::optional<double> state_rate_hz = std::nullopt,
            const std::function<void(YAML::Node)>& configure = {}) {
    auto root = YAML::LoadFile(path);
    if (configure) configure(root);
    if (!loadCommProxyRuntimeConfig(root, path, config_) ||
        !motors_.yaml_init(root, {"kt", "limit_l", "limit_r"}, path) ||
        !validateDataCollectionMotorConfigs(motors_, config_.data_collection_joints)) {
      throw std::runtime_error("node fixture config invalid");
    }
    std::string error;
    if (!topology_.configureWaistJointOrder(config_.waist_joint_mapping.motor_order, motors_, &error) ||
        !topology_.configureFromMotorState(motors_, &error)) throw std::runtime_error(error);
    cache_ = std::make_unique<MotorCache>(topology_, motors_);
    std::vector<ParallelMechanismControlAdapter*> adapters;
    for (const auto& mechanism : config_.parallel_mechanisms) {
      auto adapter = std::make_unique<ParallelMechanismControlAdapter>(mechanism,
          root["comm_proxy"]["ros__parameters"]["comm_proxy"]["parallel_mechanisms"][mechanism.name]["geometry"],
          topology_, motors_);
      adapters.push_back(adapter.get());
      adapters_.push_back(std::move(adapter));
    }
    node = std::make_shared<CommProxyNode>(queue_, motors_, *cache_,
        std::chrono::milliseconds(config_.body_err_bad_sof_timeout_ms),
        config_.data_collection_joints, config_.position_limit_prediction, config_.gripper_command,
        debug_group, config_.waist_joint_mapping, adapters, operation,
        state_rate_hz.value_or(config_.state_rate_hz));
    script_ = std::make_unique<comm_ut::SpiScript>();
    auto feedback = Feedback(topology_, !config_.parallel_mechanisms.empty());
    if (bounded_feedback) {
      const auto fill = [&](auto& group, PhysicalGroup kind) {
        for (int i = 0; i < topology_.motorCount(kind); ++i) {
          const auto* motor = motors_.getMotorState(topology_.jointName(kind, i));
          group.motors[i].pos = (motor->limit_l + motor->limit_r) / 2;
          if (topology_.jointName(kind, i).find("gripper") != std::string::npos)
            group.motors[i].pos = (motor->gripper_spi_closed + motor->gripper_spi_open) / 2;
          if (!config_.parallel_mechanisms.empty() && kind == PhysicalGroup::Waist)
            group.motors[i].pos = 0;
        }
      };
      fill(feedback.motor_left, PhysicalGroup::LeftArm); fill(feedback.motor_right, PhysicalGroup::RightArm);
      fill(feedback.motor_chassis, PhysicalGroup::Chassis); fill(feedback.motor_head, PhysicalGroup::Head);
      fill(feedback.motor_waist, PhysicalGroup::Waist);
    }
    script_->Init(Replies(feedback), 0, zero_reply_mode, reject_velocity_mode);
    if (!script_->bus.init(script_->Path())) throw std::runtime_error("SPI fixture init failed");
  }
  ~NodeHarness() { Stop(); node.reset(); }
  void Start() {
    running_.store(true);
    worker_ = std::thread([this]() { node->runSpiLoop(script_->bus, running_); });
  }
  void Stop() {
    running_.store(false);
    queue_.stop();
    if (worker_.joinable()) worker_.join();
  }
  sensor_msgs::msg::JointState BodyCommand() {
    sensor_msgs::msg::JointState command;
    for (const auto group : topology_.commandOrder()) {
      for (int i = 0; i < topology_.motorCount(group); ++i) {
        command.name.push_back(topology_.jointName(group, i));
        command.position.push_back(0.0);
        command.velocity.push_back(0.0);
        command.effort.push_back(0.0);
      }
    }
    return command;
  }
  comm_ut::ScriptHeader SpiHeader() const { return script_->Header(); }
  void SeedJointFeedback(const std::string& name, float velocity) {
    const auto slot = *topology_.findByJointName(name);
    MotorFeedbackSample sample;
    sample.motor_id = topology_.protocolMotorId(slot.group, slot.motor_index);
    sample.vel = velocity; sample.temp = 25;
    cache_->updateMotorState(topology_.canId(slot.group), sample.motor_id, sample);
  }
  void SeedArmFeedback(float velocity = 0) {
    for (const auto group : {PhysicalGroup::LeftArm, PhysicalGroup::RightArm}) {
      for (int i = 0; i < topology_.motorCount(group); ++i) {
        MotorFeedbackSample sample;
        sample.motor_id = topology_.protocolMotorId(group, i);
        sample.temp = 25;
        sample.vel = velocity;
        cache_->updateMotorState(topology_.canId(group), sample.motor_id, sample);
      }
    }
  }
  std::shared_ptr<CommProxyNode> node;
 private:
  MotorTopology& topology_;
  CommProxyRuntimeConfig config_;
  UnifiedMotorState motors_;
  std::unique_ptr<MotorCache> cache_;
  std::vector<std::unique_ptr<ParallelMechanismControlAdapter>> adapters_;
  ThreadSPIQueue queue_{100};
  std::unique_ptr<comm_ut::SpiScript> script_;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

TEST_F(CommRuntimeContract, BodyStateRunsAt200HzWithIdleSlowAnd200HzCommands) {
  NodeHarness harness;
  harness.Init(COMM_UT_PARALLEL_CONFIG, "none", {}, 0, false, false, 200.0);
  auto observer = std::make_shared<rclcpp::Node>("body_rate_observer");
  size_t states = 0;
  size_t commands = 0;
  auto command = harness.BodyCommand();
  const auto arm_index = std::find(command.name.begin(), command.name.end(), "Larm3_Joint") - command.name.begin();
  ASSERT_LT(static_cast<size_t>(arm_index), command.name.size());
  command.position[arm_index] = 0.2;
  auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 1);
  bool command_on_feedback = false;
  auto state_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/body_state", rclcpp::QoS(10).best_effort(),
      [&](sensor_msgs::msg::JointState::SharedPtr) {
        ++states;
        if (command_on_feedback) {
          command.position[arm_index] += 0.0001;
          publisher->publish(command);
          ++commands;
        }
      });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  harness.Start();
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return states > 5 && publisher->get_subscription_count() == 1; }));
  const auto measure = [&](const char* phase) {
    const auto before = states;
    const auto frames_before = harness.SpiHeader().body_frame_count;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(750)) {
      // Match the production executor: wait for work instead of adding a 2 ms
      // sleep between the command publisher, subscription, and SPI timer.
      executor.spin_once(std::chrono::milliseconds(1));
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double rate = (states - before) / seconds;
    const double spi_rate = (harness.SpiHeader().body_frame_count - frames_before) / seconds;
    RecordProperty(std::string(phase) + "_state_hz", std::to_string(rate));
    RecordProperty(std::string(phase) + "_spi_hz", std::to_string(spi_rate));
    EXPECT_GT(rate, 180.0);
    EXPECT_LT(rate, 220.0);
    EXPECT_GT(spi_rate, 180.0);
    EXPECT_LT(spi_rate, 220.0);
  };
  measure("idle"); // Query-only must not be limited to the old 50 Hz timer.
  // Model a controller that computes its next target from each feedback sample.
  // This measures 200 Hz command throughput without two independent 5 ms clocks
  // coalescing adjacent targets at their sampling boundary.
  command_on_feedback = true;
  SpinFor(executor, std::chrono::milliseconds(80));
  const auto commands_before = commands;
  const auto changes_before = harness.SpiHeader().left_arm_command_changes;
  measure("command_200hz");
  EXPECT_GE(commands - commands_before, 135u);
  EXPECT_LE(commands - commands_before, 165u);
  // Distinct changing targets must actually reach SPI, not just the ROS cache.
  EXPECT_GE(harness.SpiHeader().left_arm_command_changes - changes_before, 135u);
  RecordProperty("command_200hz_target_changes",
                 std::to_string(harness.SpiHeader().left_arm_command_changes - changes_before));
  SPIMessage sent{};
  auto header = harness.SpiHeader();
  std::memcpy(&sent, header.previous_command.data(), sizeof(sent));
  const auto arm_slot = MotorTopology::instance().findByJointName("Larm3_Joint")->motor_index;
  EXPECT_NEAR(sent.motor_left.motors[arm_slot].pos, command.position[arm_index], 0.0003f);
  EXPECT_NE(sent.motor_left.motors[arm_slot].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
  command_on_feedback = false;
  rclcpp::TimerBase::SharedPtr timer = observer->create_wall_timer(
      std::chrono::milliseconds(40), [&] { publisher->publish(command); });
  measure("command_25hz"); // Active control must not reduce feedback to the command rate.
  timer->cancel();
  timer = observer->create_wall_timer(std::chrono::milliseconds(2), [&] { publisher->publish(command); });
  measure("command_500hz"); // Faster input must not double SPI traffic or queue old targets.
  timer->cancel();
  SpinFor(executor, std::chrono::milliseconds(180));
  measure("timeout"); // The watchdog must not reduce the timeout-stop feedback rate.
  harness.Stop();
  header = harness.SpiHeader();
  std::memcpy(&sent, header.previous_command.data(), sizeof(sent));
  EXPECT_EQ(sent.motor_left.motors[arm_slot].mode_id, static_cast<uint8_t>(ControlMode::QUERY));
  EXPECT_FLOAT_EQ(sent.motor_left.motors[arm_slot].vel, 0.0f);
  EXPECT_FLOAT_EQ(sent.motor_left.motors[arm_slot].tor, 0.0f);
}

TEST_F(CommRuntimeContract, ConfiguredHeadEffortIgnoresNonfiniteRosEffortButPreservesMotionValidation) {
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", {}, 0, false, false, std::nullopt, [](YAML::Node root) {
    auto params = root["comm_proxy"]["ros__parameters"];
    for (int i = 1; i <= 2; ++i) {
      const auto head = "head" + std::to_string(i);
      params["comm_proxy"][head + "_collect"] = "n";
      params["comm_proxy"][head + "_effort_source"] = "config";
      auto motor = params["controllers"]["head_controller"]["joint_config"]
                         ["joint" + std::to_string(i)]["motor_config"];
      motor["run_mode"] = "pvt";
      motor["current_limit"] = static_cast<float>(i);
      motor["pvt_max_current"] = 10.0f;
      motor["invert_direction"] = false;
    }
  });
  auto observer = std::make_shared<rclcpp::Node>("head_effort_observer");
  auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node);
  executor.add_node(observer);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return publisher->get_subscription_count() == 1; }));
  auto command = harness.BodyCommand();
  std::array<size_t, 2> indices{};
  for (size_t i = 0; i < command.name.size(); ++i) {
    if (command.name[i] == "Head1_Joint") indices[0] = i;
    if (command.name[i] == "Head2_Joint") indices[1] = i;
  }
  auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(command); });
  harness.Start();
  const auto reaches = [&](float position, float velocity) {
    return WaitFor([&] {
      executor.spin_some();
      SPIMessage frame{};
      const auto header = harness.SpiHeader();
      std::memcpy(&frame, header.previous_command.data(), sizeof(frame));
      for (int i = 0; i < 2; ++i) {
        const auto& motor = frame.motor_head.motors[i];
        if (motor.mode_id != static_cast<uint8_t>(ControlMode::PVT) ||
            !std::isfinite(motor.pos) || !std::isfinite(motor.vel) || !std::isfinite(motor.tor) ||
            std::abs(motor.pos - position) > 1e-5f || std::abs(motor.vel - velocity) > 1e-5f ||
            std::abs(motor.tor - 0.1f * (i + 1)) > 1e-5f) return false;
      }
      return true;
    });
  };
  float position = 0.2f;
  for (double effort : {std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
    for (auto i : indices) {
      command.position[i] = position;
      command.velocity[i] = position;
      command.effort[i] = effort;
    }
    ASSERT_TRUE(reaches(position, position));
    position += 0.1f;
  }
  // NaN velocity still holds the last accepted target rather than accepting a new position.
  for (auto i : indices) {
    command.position[i] = 0.6;
    command.velocity[i] = std::numeric_limits<double>::quiet_NaN();
  }
  SpinFor(executor, std::chrono::milliseconds(50));
  EXPECT_TRUE(reaches(0.4f, 0.4f));
  harness.Stop();
}

TEST_F(CommRuntimeContract, RealSpiFeedbackReachesRosBodyStateAndMotorTelemetry) {
  NodeHarness harness;
  harness.Init();
  auto observer = std::make_shared<rclcpp::Node>("comm_state_observer");
  std::optional<sensor_msgs::msg::JointState> state;
  std::optional<morphi_msgs::msg::MotorInfoArray> info;
  auto state_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/body_state", rclcpp::QoS(1).best_effort(),
      [&](sensor_msgs::msg::JointState::SharedPtr message) { state = *message; });
  auto info_sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::QoS(1).best_effort(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr message) { info = *message; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node);
  executor.add_node(observer);
  harness.Start();
  ASSERT_TRUE(WaitFor([&]() {
    executor.spin_some();
    return state && info && !state->position.empty() && std::isfinite(state->position.front());
  }));
  EXPECT_EQ(state->name.size(), state->position.size());
  EXPECT_EQ(state->name.size(), state->velocity.size());
  EXPECT_EQ(state->name.size(), state->effort.size());
  EXPECT_EQ(info->error_state, 0u);
  EXPECT_EQ(info->name.size(), info->override_active.size());
  EXPECT_EQ(info->name.size(), info->command_source.size());
  EXPECT_EQ(info->name.size(), info->effective_mode.size());
  EXPECT_EQ(info->name.size(), info->pos_limit_enabled.size());
  EXPECT_EQ(info->name.size(), info->operation_error_code.size());
  EXPECT_EQ(observer->count_publishers("/motor_operation/state"), 0u);
  auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
  ASSERT_TRUE(WaitFor([&]() { executor.spin_some(); return publisher->get_subscription_count() == 1; }));
  const auto command = harness.BodyCommand();
  publisher->publish(command);
  executor.spin_some();
  harness.Stop();
}

TEST_F(CommRuntimeContract, Mz2603OmitsChassisFromTopicsAndSpi) {
  NodeHarness harness;
  harness.Init(COMM_UT_PARALLEL_CONFIG);
  auto observer = std::make_shared<rclcpp::Node>("chassisless_observer");
  std::optional<sensor_msgs::msg::JointState> state;
  std::optional<morphi_msgs::msg::MotorInfoArray> info;
  auto state_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/body_state", rclcpp::SensorDataQoS(),
      [&](sensor_msgs::msg::JointState::SharedPtr value) { state = *value; });
  auto info_sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::SensorDataQoS(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { info = *value; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  harness.Start();
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return state && info; }));
  for (const auto& names : {state->name, info->name}) {
    EXPECT_EQ(names.size(), 21u);
    for (const auto& name : names) {
      EXPECT_EQ(name.find("Steer_Joint"), std::string::npos);
      EXPECT_EQ(name.find("Hub_Joint"), std::string::npos);
    }
  }
  harness.Stop();
  SPIMessage frame{};
  const auto header = harness.SpiHeader();
  std::memcpy(&frame, header.previous_command.data(), sizeof(frame));
  EXPECT_EQ(frame.motor_left.motors[0].motor_id, 1u);
  EXPECT_EQ(frame.motor_head.motors[0].motor_id, 1u);
  for (const auto& motor : frame.motor_chassis.motors) EXPECT_EQ(motor.motor_id, 0u);
}

TEST_F(CommRuntimeContract, DisabledChassisRejectsWholeBodyCommandBeforeUpdatingArmTargets) {
  for (const auto& path : {COMM_UT_CONFIG, COMM_UT_PARALLEL_CONFIG}) {
    SCOPED_TRACE(path);
    NodeHarness harness;
    harness.Init(path);
    auto observer = std::make_shared<rclcpp::Node>("chassis_command_validator");
    auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    harness.Start();
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return publisher->get_subscription_count() == 1; }));
    const auto& topology = MotorTopology::instance();
    auto valid = harness.BodyCommand();
    const auto arm_index = std::find(valid.name.begin(), valid.name.end(), "Larm3_Joint") - valid.name.begin();
    ASSERT_LT(static_cast<size_t>(arm_index), valid.name.size());
    const auto arm_slot = topology.findByJointName("Larm3_Joint")->motor_index;
    const auto arm_target = [&] {
      const auto header = harness.SpiHeader();
      SPIMessage frame{};
      std::memcpy(&frame, header.previous_command.data(), sizeof(frame));
      return frame.motor_left.motors[arm_slot].pos;
    };
    valid.position[arm_index] = 0.2;
    auto outgoing = valid;
    size_t published = 0;
    auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] {
      publisher->publish(outgoing); ++published;
    });
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return std::abs(arm_target() - 0.2f) < 1e-5f; }));
    if (topology.isCommandable(PhysicalGroup::Chassis)) {
      // Complete commands containing enabled chassis joints remain accepted.
      outgoing.position[arm_index] = 0.4;
      ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return std::abs(arm_target() - 0.4f) < 1e-5f; }));
    } else {
      for (int i = 0; i < 8; ++i) {
        const auto name = topology.jointName(PhysicalGroup::Chassis, i);
        SCOPED_TRACE(name);
        ASSERT_TRUE(topology.isDisabledJoint(name));
        outgoing = valid;
        SpinFor(executor, std::chrono::milliseconds(40));
        outgoing.position[arm_index] = 0.4;
        // Check forbidden joints both before and after otherwise valid targets.
        const size_t offset = i % 2 == 0 ? 0 : outgoing.name.size();
        outgoing.name.insert(outgoing.name.begin() + offset, name);
        outgoing.position.insert(outgoing.position.begin() + offset, 0.0);
        outgoing.velocity.insert(outgoing.velocity.begin() + offset, 0.0);
        outgoing.effort.insert(outgoing.effort.begin() + offset, 0.0);
        const auto before = published;
        SpinFor(executor, std::chrono::milliseconds(60));
        EXPECT_GE(published - before, 3u);
        EXPECT_NEAR(arm_target(), 0.2f, 1e-5f);
      }
      // A subsequent valid frame must still be accepted.
      outgoing = valid;
      outgoing.position[arm_index] = 0.4;
      ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return std::abs(arm_target() - 0.4f) < 1e-5f; }));
    }
    harness.Stop();
  }
}

TEST_F(CommRuntimeContract, MotorInfoKeepsPolicyAlignedWithoutMotorFeedback) {
  // No SPI worker: every motor is offline, but configured policy must still publish.
  NodeHarness harness;
  harness.Init();
  UnifiedMotorState motors;
  ASSERT_TRUE(motors.yaml_init(YAML::LoadFile(COMM_UT_CONFIG), {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
  auto observer = std::make_shared<rclcpp::Node>("offline_motor_info_observer");
  std::optional<morphi_msgs::msg::MotorInfoArray> info;
  auto sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::SensorDataQoS(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { info = *value; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return info.has_value(); }));
  ASSERT_FALSE(info->name.empty());
  ASSERT_EQ(info->name.size(), info->override_active.size());
  ASSERT_EQ(info->name.size(), info->command_source.size());
  ASSERT_EQ(info->name.size(), info->effective_mode.size());
  ASSERT_EQ(info->name.size(), info->pos_limit_enabled.size());
  ASSERT_EQ(info->name.size(), info->operation_error_code.size());
  ASSERT_EQ(info->name.size(), info->error_msg.size());
  EXPECT_EQ(info->error_state, 2u);
  for (size_t i = 0; i < info->name.size(); ++i) {
    const auto* motor = motors.getMotorState(info->name[i]);
    ASSERT_NE(motor, nullptr);
    EXPECT_EQ(info->effective_mode[i], motorOperationModeName(motor->mode_id)) << info->name[i];
    EXPECT_FALSE(info->override_active[i]);
    EXPECT_EQ(info->command_source[i], "BODY_CMD");
    EXPECT_TRUE(info->operation_error_code[i].empty());
    EXPECT_FALSE(info->error_msg[i].empty());
  }
}

TEST_F(CommRuntimeContract, DebugCommandsEnableRawCanAndRejectMalformedFrames) {
  NodeHarness harness;
  harness.Init();
  auto observer = std::make_shared<rclcpp::Node>("comm_debug_observer");
  auto debug = observer->create_publisher<std_msgs::msg::String>("/motor_debug", 10);
  auto raw = observer->create_publisher<morphi_msgs::msg::MotorCanFrame>("/motor_can_frame", 10);
  std::optional<morphi_msgs::msg::MotorCanFrame> received;
  auto reply = observer->create_subscription<morphi_msgs::msg::MotorCanFrame>(
      "/motor_can_reply", rclcpp::QoS(10).best_effort(),
      [&](morphi_msgs::msg::MotorCanFrame::SharedPtr message) { received = *message; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node);
  executor.add_node(observer);
  harness.Start();
  ASSERT_TRUE(WaitFor([&]() { executor.spin_some(); return debug->get_subscription_count() == 1; }));
  for (const auto* text : {"unknown", "leftarm", "restore:leftarm", "rightarm", "restore:rightarm",
      "head", "restore:head", "waist", "restore:waist", "chassis", "restore:chassis", "enable", "mixed"}) {
    std_msgs::msg::String message;
    message.data = text;
    debug->publish(message);
    SpinFor(executor, std::chrono::milliseconds(25));
  }
  morphi_msgs::msg::MotorCanFrame frame;
  frame.can_index = 1;
  frame.can_id = 0x123;
  frame.dlc = 2;
  frame.can_data[0] = 0x12;
  frame.can_data[1] = 0x34;
  ASSERT_TRUE(WaitFor([&]() { raw->publish(frame); executor.spin_some(); return received.has_value(); }));
  EXPECT_EQ(received->can_id, frame.can_id);
  EXPECT_EQ(received->can_data, frame.can_data);
  SpinFor(executor, std::chrono::milliseconds(100));
  received.reset();
  for (const auto kind : {0, 1, 2}) {
    auto invalid = frame;
    if (kind == 0) invalid.can_index = 255;
    if (kind == 1) invalid.can_id = 0xffff;
    if (kind == 2) invalid.dlc = 255;
    raw->publish(invalid);
    SpinFor(executor, std::chrono::milliseconds(50));
    EXPECT_FALSE(received) << kind;
  }
  harness.Stop();
}

TEST_F(CommRuntimeContract, ParallelWaistPublishesStructuralAndActuatorStates) {
  NodeHarness harness;
  harness.Init(COMM_UT_PARALLEL_CONFIG);
  auto observer = std::make_shared<rclcpp::Node>("comm_parallel_observer");
  std::optional<sensor_msgs::msg::JointState> actuator;
  std::optional<sensor_msgs::msg::JointState> structural;
  std::optional<sensor_msgs::msg::JointState> transmitted;
  auto actuator_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/parallel/motor_state", rclcpp::QoS(1).best_effort(),
      [&](sensor_msgs::msg::JointState::SharedPtr message) { actuator = *message; });
  auto structural_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/body_state", rclcpp::QoS(1).best_effort(),
      [&](sensor_msgs::msg::JointState::SharedPtr message) { structural = *message; });
  auto command_sub = observer->create_subscription<sensor_msgs::msg::JointState>(
      "/parallel/motor_cmd", rclcpp::QoS(1).best_effort(),
      [&](sensor_msgs::msg::JointState::SharedPtr message) { transmitted = *message; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node);
  executor.add_node(observer);
  harness.Start();
  ASSERT_TRUE(WaitFor([&]() { executor.spin_some();
    return actuator && structural && actuator->position.size() == 2 &&
        std::isfinite(actuator->position[0]) && std::isfinite(actuator->position[1]); }));
  EXPECT_EQ(actuator->name, (std::vector<std::string>{"Waist3_Joint", "Waist2_Joint"}));
  EXPECT_DOUBLE_EQ(actuator->position[0], 0.0);
  EXPECT_DOUBLE_EQ(actuator->position[1], 0.0);
  EXPECT_EQ(structural->name.size(), structural->position.size());
  auto command = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
  ASSERT_TRUE(WaitFor([&]() { executor.spin_some(); return command->get_subscription_count() == 1; }));
  command->publish(harness.BodyCommand());
  ASSERT_TRUE(WaitFor([&]() { executor.spin_some(); return transmitted &&
    transmitted->position.size() == 2 && std::isfinite(transmitted->position[0]) &&
    std::isfinite(transmitted->position[1]); }));
  // The geometry round-trip can leave machine-precision residuals at zero.
  EXPECT_NEAR(transmitted->position[0], 0.0, 1e-12);
  EXPECT_NEAR(transmitted->position[1], 0.0, 1e-12);
  harness.Stop();
}

TEST_F(CommRuntimeContract, ParallelConfigurationInitializesAndStartWaitShutsDown) {
  auto root = YAML::LoadFile(COMM_UT_PARALLEL_CONFIG);
  comm_ut::SpiScript script;
  script.Init(Replies({}));
  root["comm_proxy"]["ros__parameters"]["comm_proxy"]["spidev"] = "/dev/spidev" + script.Path();
  root["comm_proxy"]["ros__parameters"]["urdf_path"] = COMM_UT_URDF;
  CommProxyRuntime runtime(root, COMM_UT_PARALLEL_CONFIG);
  ASSERT_TRUE(runtime.initialize());
  ASSERT_TRUE(runtime.start());
  auto stopper = std::async(std::launch::async, [&runtime]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    runtime.requestStop();
  });
  runtime.waitForShutdown();
  stopper.get();
  runtime.stop();
  EXPECT_FALSE(rclcpp::ok());
}

TEST_F(CommRuntimeContract, MixedVendorZeroVerifiesAllGroupsAndKeepsBodyCommands) {
  using Action = morphi_msgs::action::MotorOperation;
  for (const auto& scenario : std::vector<std::pair<std::string, uint64_t>>{
      {COMM_UT_CONFIG, 4}, {COMM_UT_CONFIG, 5}, {COMM_UT_CONFIG, 6}, {COMM_UT_PARALLEL_CONFIG, 4}}) {
    const auto& path = scenario.first;
    const auto mode = scenario.second;
    SCOPED_TRACE(path + ":" + std::to_string(mode));
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true; config.transfer_timeout_ms = 350;
    NodeHarness harness;
    harness.Init(path, "none", config, mode);
    harness.Start();
    auto observer = std::make_shared<rclcpp::Node>("mixed_zero_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
    auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(harness.BodyCommand()); });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    SpinFor(executor, std::chrono::milliseconds(400));
    EXPECT_EQ(observer->count_publishers("/motor_operation/state"), 0u);
    Action::Goal goal;
    goal.type = Action::Goal::SET_ZERO;
    // Motor names come from the configured physical topology, including grippers.
    goal.joint_names = harness.BodyCommand().name;
    // Exclude hub motors by config type, not by an assumed naming convention.
    UnifiedMotorState motors;
    ASSERT_TRUE(motors.yaml_init(YAML::LoadFile(path), {"kt","limit_l","limit_r"}, path));
    goal.joint_names.erase(std::remove_if(goal.joint_names.begin(), goal.joint_names.end(), [&](const auto& name) {
      const auto type = motors.getMotorState(name)->motor_type;
      return type == "Syntron" || type == "AMPS";
    }), goal.joint_names.end());
    auto accepted = client->async_send_goal(goal);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    auto future = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    const auto result = future.get().result;
    EXPECT_EQ(result->success, mode == 4) << result->error_code << ": " << result->message;
    ASSERT_EQ(result->results.size(), goal.joint_names.size());
    for (size_t i = 0; i < goal.joint_names.size(); ++i) EXPECT_EQ(result->results[i].joint_name, goal.joint_names[i]);
    if (mode == 4) {
      for (const auto& joint : result->results) EXPECT_TRUE(joint.success) << joint.joint_name << joint.message;
      EXPECT_EQ(harness.SpiHeader().zero_write_count, goal.joint_names.size());
    } else EXPECT_EQ(result->error_code, mode == 5 ? "ZERO_UNCONFIRMED" : "ZERO_TIMEOUT");
    EXPECT_TRUE(result->blocked_joint_names.empty());
    EXPECT_GT(harness.SpiHeader().body_frames_after_zero, 0U);
  }
}


TEST_F(CommRuntimeContract, CancelAfterTaiHuWriteReportsUnknownAndDoesNotRepeatWrite) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 4);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("cancel_taihu_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
  auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(harness.BodyCommand()); });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(400));
  Action::Goal goal;
  goal.type = Action::Goal::SET_ZERO; goal.joint_names = {"Waist2_Joint", "Waist3_Joint"};
  auto accepted = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  ASSERT_NE(accepted.get(), nullptr);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return harness.SpiHeader().taihu_written; }));
  client->async_cancel_goal(accepted.get());
  auto future = client->async_get_result(accepted.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  EXPECT_EQ(future.get().code, rclcpp_action::ResultCode::CANCELED);
  const auto result = future.get().result;
  ASSERT_EQ(result->results.size(), 2U);
  EXPECT_EQ(result->results[0].error_code, "ZERO_UNCONFIRMED");
  EXPECT_EQ(result->results[1].error_code, "NOT_EXECUTED");
  SpinFor(executor, std::chrono::milliseconds(200));
  EXPECT_EQ(harness.SpiHeader().zero_write_count, 1U);
}

TEST_F(CommRuntimeContract, LinearZeroUsesMetersPerSecondThreshold) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 4);
  auto observer = std::make_shared<rclcpp::Node>("linear_zero_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  harness.SeedJointFeedback("Waist1_Joint", 0.001); // 1 mm/s exceeds 0.1 mm/s
  Action::Goal goal;
  goal.type = Action::Goal::SET_ZERO; goal.joint_names = {"Waist1_Joint"};
  auto accepted = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  ASSERT_NE(accepted.get(), nullptr);
  auto future = client->async_get_result(accepted.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  EXPECT_EQ(future.get().result->error_code, "MOTOR_MOVING");
  EXPECT_EQ(harness.SpiHeader().zero_write_count, 0U);
}


TEST_F(CommRuntimeContract, AllMotorOperationsPreserveBodyAndRestoreVendorModes) {
  using Action = morphi_msgs::action::MotorOperation;
  for (const std::string path : {COMM_UT_CONFIG, COMM_UT_PARALLEL_CONFIG}) {
    SCOPED_TRACE(path);
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true;
    NodeHarness harness;
    harness.Init(path, "none", config, 0, false, true);
    harness.Start();
    UnifiedMotorState motors;
    ASSERT_TRUE(motors.yaml_init(YAML::LoadFile(path), {"kt","limit_l","limit_r"}, path));
    auto observer = std::make_shared<rclcpp::Node>("all_modes_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
    auto body = harness.BodyCommand();
    for (size_t i = 0; i < body.name.size(); ++i) {
      const auto* motor = motors.getMotorState(body.name[i]);
      body.position[i] = (motor->limit_l + motor->limit_r) / 2 * (motor->invert_direction ? -1 : 1);
      if (path == COMM_UT_PARALLEL_CONFIG &&
          (body.name[i] == "Waist2_Joint" || body.name[i] == "Waist3_Joint")) body.position[i] = 0;
    }
    auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(body); });
    std::optional<morphi_msgs::msg::MotorInfoArray> state;
    auto sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
        "/motor_info", rclcpp::SensorDataQoS(),
        [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    SpinFor(executor, std::chrono::milliseconds(400));
    Action::Goal goal;
    for (const auto& [name, motor] : motors.getAllMotors()) {
      if (motor.motor_type != "Syntron" && motor.motor_type != "AMPS") goal.joint_names.push_back(name);
    }
    const auto send = [&](const Action::Goal& request) -> Action::Result::SharedPtr {
      auto accepted = client->async_send_goal(request);
      if (!WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }) || !accepted.get()) return {};
      auto future = client->async_get_result(accepted.get());
      if (!WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; })) return {};
      return future.get().result;
    };
    goal.type = Action::Goal::SWITCH_MODE; goal.mode = "VEL";
    auto result = send(goal);
    ASSERT_NE(result, nullptr);
    ASSERT_TRUE(result->success) << result->error_code;
    ASSERT_EQ(result->results.size(), goal.joint_names.size());
    goal.type = Action::Goal::SET_POS_LIMIT; goal.mode.clear(); goal.pos_limit_enabled = false;
    result = send(goal); ASSERT_NE(result, nullptr); ASSERT_TRUE(result->success) << result->error_code;
    // An undefined operation type must not disturb MPC.
    goal.type = 5;
    EXPECT_EQ(send(goal), nullptr);
    SpinFor(executor, std::chrono::milliseconds(80));
    ASSERT_TRUE(state.has_value());
    for (const auto& name : goal.joint_names) {
      const size_t i = std::find(state->name.begin(), state->name.end(), name) - state->name.begin();
      ASSERT_LT(i, state->name.size());
      EXPECT_EQ(state->command_source[i], "BODY_CMD") << name;
      EXPECT_EQ(state->effective_mode[i], "VEL") << name;
      EXPECT_TRUE(state->override_active[i]) << name;
      EXPECT_FALSE(state->pos_limit_enabled[i]) << name;
      EXPECT_TRUE(state->operation_error_code[i].empty()) << name;
    }
    goal.type = Action::Goal::SET_POS_LIMIT; goal.pos_limit_enabled = true;
    result = send(goal); ASSERT_NE(result, nullptr); ASSERT_TRUE(result->success) << result->error_code;
    goal.type = Action::Goal::RESTORE_MODE;
    result = send(goal); ASSERT_NE(result, nullptr); ASSERT_TRUE(result->success) << result->error_code;
    for (const auto& joint : result->results)
      EXPECT_EQ(joint.effective_mode, motorOperationModeName(motors.getMotorState(joint.joint_name)->mode_id));
    EXPECT_GT(harness.SpiHeader().mode_config_writes, 1U);
    EXPECT_EQ(harness.SpiHeader().unconfigured_control_frames, 0U);
    EXPECT_TRUE(result->blocked_joint_names.empty());
    if (path == COMM_UT_PARALLEL_CONFIG) {
      goal.type = Action::Goal::SWITCH_MODE; goal.mode = "POS";
      goal.joint_names = {"Waist2_Joint"};
      EXPECT_EQ(send(goal), nullptr); // incomplete pair rejected before mutation
      goal.joint_names.push_back("Waist3_Joint");
      result = send(goal); ASSERT_NE(result, nullptr); ASSERT_TRUE(result->success) << result->error_code;
      SpinFor(executor, std::chrono::milliseconds(80));
      goal.type = Action::Goal::RESTORE_MODE; goal.mode.clear();
      result = send(goal); ASSERT_NE(result, nullptr); ASSERT_TRUE(result->success) << result->error_code;
    }
  }
}

TEST_F(CommRuntimeContract, RejectedDamiaoModeNeverSendsMismatchedControlAndCanRestore) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 0, true);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("rejected_mode_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
  auto timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(harness.BodyCommand()); });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(400));
  for (const std::string mode : {"VEL", "POS"}) {
    Action::Goal goal;
    goal.type = Action::Goal::SWITCH_MODE; goal.joint_names = {"Head1_Joint"};
    goal.mode = mode;
    auto accepted = client->async_send_goal(goal);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    auto future = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    const auto result = future.get().result;
    EXPECT_EQ(result->success, mode == "POS") << result->error_code;
    if (mode == "VEL") {
      EXPECT_EQ(result->error_code, "SPI_TRANSFER_FAILED");
    }
    SpinFor(executor, std::chrono::milliseconds(60));
  }
  EXPECT_EQ(harness.SpiHeader().unconfigured_control_frames, 0U);
  EXPECT_GT(harness.SpiHeader().mode_config_writes, 2U);
}

}  // namespace

TEST_F(CommRuntimeContract, MotorOperationActionKeepsBodyControlThroughSwitchLimitAndRestore) {
  {
    CommProxyRuntimeConfig::MotorOperationConfig operation;
    operation.enabled = true;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", operation);
    harness.Start();
    auto client_node = std::make_shared<rclcpp::Node>("motor_operation_client");
    auto client = rclcpp_action::create_client<morphi_msgs::action::MotorOperation>(client_node, "/motor_operation");
    auto publisher = client_node->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
    std::optional<morphi_msgs::msg::MotorInfoArray> state;
    auto subscription = client_node->create_subscription<morphi_msgs::msg::MotorInfoArray>(
        "/motor_info", rclcpp::SensorDataQoS(),
        [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(client_node);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    SpinFor(executor, std::chrono::milliseconds(400));
    using Action = morphi_msgs::action::MotorOperation;
    const auto send = [&](Action::Goal goal) {
      auto accepted = client->async_send_goal(goal);
      if (!WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }))
        throw std::runtime_error("goal accept timeout");
      const auto handle = accepted.get();
      if (!handle) throw std::runtime_error("unexpected goal rejection");
      auto result = client->async_get_result(handle);
      if (!WaitFor([&] { executor.spin_some(); return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }))
        throw std::runtime_error("goal result timeout");
      return result.get();
    };
    Action::Goal goal;
    goal.joint_names = {"Larm3_Joint", "Rarm3_Joint"};
    goal.type = Action::Goal::SWITCH_MODE; goal.mode = "MIT";
    auto result = send(goal);
    ASSERT_TRUE(result.result->success) << result.result->error_code;
    EXPECT_TRUE(result.result->blocked_joint_names.empty());
    UnifiedMotorState startup;
    ASSERT_TRUE(startup.yaml_init(YAML::LoadFile(COMM_UT_CONFIG), {"kt", "limit_l", "limit_r"}, COMM_UT_CONFIG));
    const auto* left_config = startup.getMotorState("Larm3_Joint");
    const auto* right_config = startup.getMotorState("Rarm3_Joint");
    const auto check_gains = [&](float kp, float kd, float right_kp, float right_kd) {
      EXPECT_TRUE(WaitFor([&] {
        executor.spin_some();
        const auto header = harness.SpiHeader();
        SPIMessage frame{};
        std::memcpy(&frame, header.previous_command.data(), sizeof(frame));
        const auto left = MotorTopology::instance().findByJointName("Larm3_Joint")->motor_index;
        const auto right = MotorTopology::instance().findByJointName("Rarm3_Joint")->motor_index;
        return frame.motor_left.motors[left].kp == kp && frame.motor_left.motors[left].kd == kd &&
               frame.motor_right.motors[right].kp == right_kp && frame.motor_right.motors[right].kd == right_kd;
      }));
    };
    check_gains(left_config->calibration_kp, left_config->calibration_kd,
                right_config->calibration_kp, right_config->calibration_kd);
    goal.type = Action::Goal::SET_POS_LIMIT; goal.mode.clear(); goal.pos_limit_enabled = false;
    ASSERT_TRUE(send(goal).result->success);
    // MPC remains the sole motion input throughout the mode override.
    for (int i = 0; i < 15; ++i) {
      publisher->publish(harness.BodyCommand());
      SpinFor(executor, std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(state.has_value());
    check_gains(left_config->calibration_kp, left_config->calibration_kd,
                right_config->calibration_kp, right_config->calibration_kd);
    for (size_t i = 0; i < state->name.size(); ++i) {
      if (state->name[i] != "Larm3_Joint" && state->name[i] != "Rarm3_Joint") continue;
      EXPECT_TRUE(state->override_active[i]);
      EXPECT_EQ(state->command_source[i], "BODY_CMD");
      EXPECT_FALSE(state->pos_limit_enabled[i]);
      EXPECT_TRUE(state->operation_error_code[i].empty());
    }
    goal.type = Action::Goal::RESTORE_MODE;
    result = send(goal);
    EXPECT_TRUE(result.result->success) << result.result->error_code;
    EXPECT_TRUE(result.result->blocked_joint_names.empty());
    EXPECT_TRUE(result.result->results[0].pos_limit_enabled);
    check_gains(left_config->kp, left_config->kd, right_config->kp, right_config->kd);
    publisher->publish(harness.BodyCommand());
    SpinFor(executor, std::chrono::milliseconds(60));
    for (size_t i = 0; i < state->name.size(); ++i) {
      if (state->name[i] != "Larm3_Joint" && state->name[i] != "Rarm3_Joint") continue;
      EXPECT_FALSE(state->override_active[i]);
      EXPECT_EQ(state->command_source[i], "BODY_CMD");
    }
  }
}

TEST_F(CommRuntimeContract, GoalResponseTimeoutDoesNotLeaveMotorOperationBusy) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig operation;
  operation.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", operation);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("goal_response_timeout_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  std::optional<morphi_msgs::msg::MotorInfoArray> state;
  auto sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::SensorDataQoS(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(400));

  Action::Goal goal;
  goal.type = Action::Goal::SWITCH_MODE;
  goal.mode = "MIT";
  goal.joint_names = {"Larm5_Joint", "Rarm5_Joint"};
  struct ResetInjection {
    ~ResetInjection() { timeout_next_goal_response.store(false); }
  } reset_injection;
  timeout_next_goal_response.store(true);
  auto lost_response = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] {
    executor.spin_some(); return !timeout_next_goal_response.load();
  }));
  SpinFor(executor, std::chrono::milliseconds(100));
  EXPECT_EQ(lost_response.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
  ASSERT_TRUE(state.has_value());
  for (size_t i = 0; i < state->name.size(); ++i) {
    if (state->name[i] == "Larm5_Joint" || state->name[i] == "Rarm5_Joint") {
      EXPECT_FALSE(state->override_active[i]);
    }
  }

  auto retry = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] {
    executor.spin_some(); return retry.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  const auto handle = retry.get();
  ASSERT_NE(handle, nullptr) << "An undelivered goal response must not reserve the Action forever";
  auto result = client->async_get_result(handle);
  ASSERT_TRUE(WaitFor([&] {
    executor.spin_some(); return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  const auto completed = result.get();
  EXPECT_EQ(completed.code, rclcpp_action::ResultCode::SUCCEEDED);
  ASSERT_TRUE(completed.result->success) << completed.result->error_code;
}

TEST_F(CommRuntimeContract, CancelPendingMotorOperationDoesNotBlockBodyControl) {
  {
    CommProxyRuntimeConfig::MotorOperationConfig operation;
    operation.enabled = true;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", operation);
    auto client_node = std::make_shared<rclcpp::Node>("motor_operation_cancel_client");
    using Action = morphi_msgs::action::MotorOperation;
    auto client = rclcpp_action::create_client<Action>(client_node, "/motor_operation");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(client_node);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    ASSERT_TRUE(WaitFor([&] {
      executor.spin_some();
      return client_node->count_publishers("/motor_operation/_action/feedback") > 0 &&
             harness.node->count_subscribers("/motor_operation/_action/feedback") > 0;
    }));
    harness.SeedArmFeedback(); // Keep feedback fresh after discovery; do not start SPI.
    Action::Goal goal;
    goal.type = Action::Goal::SWITCH_MODE; goal.mode = "VEL"; goal.joint_names = {"Larm3_Joint"};
    bool waiting = false;
    rclcpp_action::Client<Action>::SendGoalOptions options;
    options.feedback_callback = [&](auto, auto feedback) { waiting = feedback->stage == "WAITING_FOR_SPI_TRANSFER"; };
    auto accepted = client->async_send_goal(goal, options);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return waiting && accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    const auto handle = accepted.get(); ASSERT_NE(handle, nullptr);
    auto canceled = client->async_cancel_goal(handle);
    auto result = client->async_get_result(handle);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    EXPECT_EQ(result.get().code, rclcpp_action::ResultCode::CANCELED);
    EXPECT_TRUE(result.get().result->blocked_joint_names.empty());
    EXPECT_FALSE(result.get().result->success);
  }
}

TEST_F(CommRuntimeContract, SetZeroRequiresMatchingMotorAckAndReportsPartialResults) {
  using Action = morphi_msgs::action::MotorOperation;
  for (uint64_t reply_mode : {1, 2, 0, 3}) {
    SCOPED_TRACE(reply_mode);
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", config, reply_mode);
    harness.Start();
    auto observer = std::make_shared<rclcpp::Node>("zero_ack_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    auto publisher = observer->create_publisher<sensor_msgs::msg::JointState>("/body_cmd", 10);
    std::optional<morphi_msgs::msg::MotorInfoArray> state;
    auto sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
        "/motor_info", rclcpp::SensorDataQoS(),
        [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    SpinFor(executor, std::chrono::milliseconds(400));
    auto body = harness.BodyCommand();
    const auto index = std::find(body.name.begin(), body.name.end(), "Larm3_Joint") - body.name.begin();
    body.position[index] = 0.2;
    auto body_timer = observer->create_wall_timer(std::chrono::milliseconds(10), [&] { publisher->publish(body); });
    SpinFor(executor, std::chrono::milliseconds(40));
    Action::Goal goal;
    goal.type = Action::Goal::SET_ZERO;
    goal.joint_names = {"Larm3_Joint", "Rarm3_Joint", "Larm4_Joint"};
    auto accepted = client->async_send_goal(goal);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    auto future = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    const auto result = future.get().result;
    ASSERT_EQ(result->results.size(), 3U);
    EXPECT_TRUE(result->blocked_joint_names.empty());
    if (reply_mode == 1) {
      EXPECT_TRUE(result->success) << result->error_code;
      for (const auto& joint : result->results) EXPECT_TRUE(joint.success);
      EXPECT_EQ(harness.SpiHeader().zero_write_count, 3U);
    } else {
      EXPECT_FALSE(result->success);
      const size_t failure_index = reply_mode == 2 ? 1 : 0;
      if (failure_index) { EXPECT_TRUE(result->results[0].success); }
      EXPECT_EQ(result->results[failure_index].error_code, reply_mode == 2 ? "ZERO_REJECTED" : "ZERO_UNCONFIRMED");
      EXPECT_EQ(result->results[failure_index + 1].error_code, "NOT_EXECUTED");
      EXPECT_EQ(harness.SpiHeader().zero_write_count, failure_index + 1);
    }
    SpinFor(executor, std::chrono::milliseconds(80));
    ASSERT_TRUE(state.has_value());
    const auto i = std::find(state->name.begin(), state->name.end(), "Larm3_Joint") - state->name.begin();
    ASSERT_LT(static_cast<size_t>(i), state->name.size());
    EXPECT_EQ(state->command_source[i], "BODY_CMD");
    EXPECT_FALSE(state->override_active[i]);
    EXPECT_TRUE(state->pos_limit_enabled[i]);
    EXPECT_GT(harness.SpiHeader().body_frames_after_zero, 0U);
  }
}

TEST_F(CommRuntimeContract, DelayedZeroAckKeepsBodyFramesFlowingWithoutRepeatingWrite) {
  using Action = morphi_msgs::action::MotorOperation;
  for (uint64_t mode : {10, 11, 12, 13}) {
    SCOPED_TRACE(mode);
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true;
    config.transfer_timeout_ms = 1500;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", config, mode);
    harness.Start();
    auto observer = std::make_shared<rclcpp::Node>("delayed_zero_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    bool feedback_unavailable = false;
    auto state_sub = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
        "/motor_info", rclcpp::SensorDataQoS(), [&](morphi_msgs::msg::MotorInfoArray::SharedPtr state) {
          const auto it = std::find(state->name.begin(), state->name.end(), "Larm3_Joint");
          if (it != state->name.end() && harness.SpiHeader().zero_write_count)
            feedback_unavailable |= state->operation_error_code[it - state->name.begin()] == "FEEDBACK_UNAVAILABLE";
        });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    SpinFor(executor, std::chrono::milliseconds(400));
    Action::Goal goal;
    goal.type = Action::Goal::SET_ZERO;
    goal.joint_names = {"Larm3_Joint"};
    const auto start = std::chrono::steady_clock::now();
    auto accepted = client->async_send_goal(goal);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    auto result = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    EXPECT_EQ(result.get().result->success, mode == 10);
    if (mode != 10) {
      EXPECT_EQ(result.get().result->error_code, mode == 13 ? "ZERO_REJECTED" : "ZERO_UNCONFIRMED");
    }
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(146));
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
    EXPECT_EQ(harness.SpiHeader().zero_write_count, 1U);
    EXPECT_GE(harness.SpiHeader().body_frames_waiting_for_zero, 3U);
    EXPECT_FALSE(feedback_unavailable);
  }
}

TEST_F(CommRuntimeContract, CanceledOrTimedOutQueuedZeroIsNeverSentLater) {
  using Action = morphi_msgs::action::MotorOperation;
  for (bool cancel : {true, false}) {
    SCOPED_TRACE(cancel);
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true;
    config.transfer_timeout_ms = 80;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", config, 1);
    auto observer = std::make_shared<rclcpp::Node>("zero_cancel_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    // Goal services can be discovered before the volatile feedback topic.
    // This test relies on the single queued-zero feedback notification.
    ASSERT_TRUE(WaitFor([&] {
      executor.spin_some();
      return observer->count_publishers("/motor_operation/_action/feedback") > 0 &&
             harness.node->count_subscribers("/motor_operation/_action/feedback") > 0;
    }));
    harness.SeedArmFeedback();
    Action::Goal goal;
    goal.type = Action::Goal::SET_ZERO; goal.joint_names = {"Larm3_Joint"};
    bool waiting = false;
    rclcpp_action::Client<Action>::SendGoalOptions options;
    options.feedback_callback = [&](auto, auto feedback) { waiting = feedback->stage == "WAITING_FOR_ZERO_VERIFICATION"; };
    auto accepted = client->async_send_goal(goal, options);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return waiting && accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    if (cancel) client->async_cancel_goal(accepted.get());
    auto future = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    EXPECT_EQ(future.get().result->error_code, cancel ? "CANCELED" : "ZERO_TIMEOUT");
    EXPECT_EQ(future.get().result->results[0].error_code, "NOT_EXECUTED");
    harness.Start();
    SpinFor(executor, std::chrono::milliseconds(100));
    EXPECT_EQ(harness.SpiHeader().zero_write_count, 0U);
  }
}

TEST_F(CommRuntimeContract, CanceledInFlightZeroKeepsLateAckOutOfNextGoal) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  config.transfer_timeout_ms = 1500;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 14);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("zero_inflight_cancel_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(400));
  Action::Goal goal;
  goal.type = Action::Goal::SET_ZERO; goal.joint_names = {"Larm3_Joint"};
  auto accepted = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready && harness.SpiHeader().zero_write_count == 1; }));
  ASSERT_NE(accepted.get(), nullptr);
  auto result = client->async_get_result(accepted.get());
  client->async_cancel_goal(accepted.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  EXPECT_EQ(result.get().result->error_code, "CANCELED");
  SpinFor(executor, std::chrono::milliseconds(450));
  EXPECT_FALSE(result.get().result->success);
  EXPECT_EQ(harness.SpiHeader().zero_write_count, 1U);
  EXPECT_GE(harness.SpiHeader().body_frames_waiting_for_zero, 3U);
  auto second = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return second.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  ASSERT_NE(second.get(), nullptr);
  auto second_result = client->async_get_result(second.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return second_result.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  EXPECT_TRUE(second_result.get().result->success) << second_result.get().result->error_code;
  EXPECT_EQ(harness.SpiHeader().zero_write_count, 2U);
}

TEST_F(CommRuntimeContract, SetZeroRejectsMovingOrUnavailableFeedbackWithoutWriting) {
  using Action = morphi_msgs::action::MotorOperation;
  for (bool moving : {false, true}) {
    CommProxyRuntimeConfig::MotorOperationConfig config;
    config.enabled = true;
    NodeHarness harness;
    harness.Init(COMM_UT_CONFIG, "none", config, 1);
    auto observer = std::make_shared<rclcpp::Node>("zero_preflight_client");
    auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(harness.node); executor.add_node(observer);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
    if (moving) harness.SeedArmFeedback(0.5);
    Action::Goal goal;
    goal.type = Action::Goal::SET_ZERO; goal.joint_names = {"Larm3_Joint"};
    auto accepted = client->async_send_goal(goal);
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    ASSERT_NE(accepted.get(), nullptr);
    auto future = client->async_get_result(accepted.get());
    ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    EXPECT_EQ(future.get().result->error_code, moving ? "MOTOR_MOVING" : "FEEDBACK_UNAVAILABLE");
    EXPECT_EQ(future.get().result->results[0].error_code, "NOT_EXECUTED");
    harness.Start();
    SpinFor(executor, std::chrono::milliseconds(40));
    EXPECT_EQ(harness.SpiHeader().zero_write_count, 0U);
  }
}

TEST_F(CommRuntimeContract, EncosMitSwitchDoesNotTreatStaleReplyAsSendFailure) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 7);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("failed_mit_switch_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  std::optional<morphi_msgs::msg::MotorInfoArray> state;
  auto subscription = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::SensorDataQoS(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(150));
  ASSERT_TRUE(state.has_value());
  const auto it = std::find(state->name.begin(), state->name.end(), "Larm3_Joint");
  ASSERT_NE(it, state->name.end());
  const auto index = std::distance(state->name.begin(), it);
  const auto original = *state;
  harness.SeedArmFeedback();
  Action::Goal goal;
  goal.type = Action::Goal::SWITCH_MODE;
  goal.joint_names = {"Larm3_Joint"};
  goal.mode = "MIT";
  auto accepted = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  ASSERT_NE(accepted.get(), nullptr);
  auto future = client->async_get_result(accepted.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  const auto result = future.get().result;
  ASSERT_TRUE(result->success) << result->error_code;
  EXPECT_TRUE(result->error_code.empty());
  ASSERT_EQ(result->results.size(), 1U);
  EXPECT_EQ(result->results[0].effective_mode, original.effective_mode[index]);
  SpinFor(executor, std::chrono::milliseconds(60));
  EXPECT_TRUE(state->override_active[index]);
  EXPECT_EQ(state->pos_limit_enabled[index], original.pos_limit_enabled[index]);
  EXPECT_EQ(state->effective_mode[index], original.effective_mode[index]);
  const auto header = harness.SpiHeader();
  EXPECT_GT(header.injected_mode_mismatches, 0U);
  EXPECT_EQ(header.unexpected_velocity_frames, 0U);
}
TEST_F(CommRuntimeContract, FailedMitWriteRestoresPreviousPolicyWithoutVelocityFallback) {
  using Action = morphi_msgs::action::MotorOperation;
  CommProxyRuntimeConfig::MotorOperationConfig config;
  config.enabled = true;
  NodeHarness harness;
  harness.Init(COMM_UT_CONFIG, "none", config, 8);
  harness.Start();
  auto observer = std::make_shared<rclcpp::Node>("failed_mit_switch_client");
  auto client = rclcpp_action::create_client<Action>(observer, "/motor_operation");
  std::optional<morphi_msgs::msg::MotorInfoArray> state;
  auto subscription = observer->create_subscription<morphi_msgs::msg::MotorInfoArray>(
      "/motor_info", rclcpp::SensorDataQoS(),
      [&](morphi_msgs::msg::MotorInfoArray::SharedPtr value) { state = *value; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(harness.node); executor.add_node(observer);
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(2)));
  SpinFor(executor, std::chrono::milliseconds(150));
  ASSERT_TRUE(state.has_value());
  const auto it = std::find(state->name.begin(), state->name.end(), "Larm3_Joint");
  ASSERT_NE(it, state->name.end());
  const auto index = std::distance(state->name.begin(), it);
  const auto original = *state;
  harness.SeedArmFeedback();
  Action::Goal goal;
  goal.type = Action::Goal::SWITCH_MODE;
  goal.joint_names = {"Larm3_Joint"};
  goal.mode = "MIT";
  auto accepted = client->async_send_goal(goal);
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return accepted.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  ASSERT_NE(accepted.get(), nullptr);
  auto future = client->async_get_result(accepted.get());
  ASSERT_TRUE(WaitFor([&] { executor.spin_some(); return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
  const auto result = future.get().result;
  ASSERT_FALSE(result->success);
  EXPECT_EQ(result->error_code, "SPI_TRANSFER_FAILED");
  ASSERT_EQ(result->results.size(), 1U);
  EXPECT_EQ(result->results[0].effective_mode, original.effective_mode[index]);
  SpinFor(executor, std::chrono::milliseconds(60));
  EXPECT_EQ(state->override_active[index], original.override_active[index]);
  EXPECT_EQ(state->pos_limit_enabled[index], original.pos_limit_enabled[index]);
  EXPECT_EQ(state->effective_mode[index], original.effective_mode[index]);
  const auto header = harness.SpiHeader();
  EXPECT_GT(header.injected_mode_mismatches, 0U);
  EXPECT_EQ(header.unexpected_velocity_frames, 0U);
}
