#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <string>
#include <utility>
#include <vector>

#include "data/unified_motor_state.h"

namespace {

constexpr int kMotorId = 7;
constexpr float kVelocityLimit = 2.0f;
constexpr float kPositionLimit = 1.0f;

YAML::Node ValidMotorConfig() {
  return YAML::Load(R"(
comm_proxy:
  ros__parameters:
    controllers:
      arm:
        joint_config:
          joint:
            motor_type: Encos
            motor_config:
              id: 7
              kt: 1
              mit_kp: 3
              mit_kd: 4
              pos_limit: [-1, 1]
              vel_limit: 2
              run_mode: position
)");
}

YAML::Node JointConfig(const YAML::Node& root) {
  return root["comm_proxy"]["ros__parameters"]["controllers"]["arm"]
             ["joint_config"]["joint"];
}

bool LoadMotorConfig(const YAML::Node& root, UnifiedMotorState& motors) {
  return motors.yaml_init(root, {"kt", "kp", "kd", "limit_l", "limit_r"},
                          "motor-boundary-fixture");
}

TEST(MotorConfigBoundary, AliasesPreserveLimitsAndExplicitMotorIdentity) {
  const std::vector<std::pair<std::string, ControlMode>> modes = {
      {"mit", ControlMode::MIT}, {"position", ControlMode::POS},
      {"pos", ControlMode::POS}, {"velocity", ControlMode::VEL},
      {"vel", ControlMode::VEL}, {"torque", ControlMode::TOR},
      {"tor", ControlMode::TOR}, {"dm_pvt", ControlMode::PVT},
      {"pvt", ControlMode::PVT}, {"query", ControlMode::QUERY}};
  for (const auto& mode : modes) {
    auto root = ValidMotorConfig();
    JointConfig(root)["motor_config"]["run_mode"] = mode.first;
    UnifiedMotorState motors;
    ASSERT_TRUE(LoadMotorConfig(root, motors)) << mode.first;
    const auto* motor = motors.getMotorState("joint");
    ASSERT_NE(motor, nullptr);
    EXPECT_EQ(motor->motor_id, kMotorId);
    EXPECT_EQ(motor->mode_id, mode.second);
    EXPECT_FLOAT_EQ(motor->limit_l, -kPositionLimit);
    EXPECT_FLOAT_EQ(motor->limit_r, kPositionLimit);
    EXPECT_FLOAT_EQ(motor->vel_limit, kVelocityLimit);
    EXPECT_EQ(motors.getAllJointNames(), (std::vector<std::string>{"joint"}));
    EXPECT_TRUE(motors.hasMotor("joint"));
    EXPECT_FALSE(motors.hasMotor("missing"));
    EXPECT_EQ(motors.getMotorState("missing"), nullptr);
  }
}

TEST(MotorConfigBoundary, RequiredAttributesAndModesRejectMissingOrInvalidValues) {
  for (const auto* field : {"kt", "mit_kp", "mit_kd", "pos_limit", "id", "run_mode"}) {
    auto root = ValidMotorConfig();
    JointConfig(root)["motor_config"].remove(field);
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(root, motors)) << field;
  }
  auto root = ValidMotorConfig();
  JointConfig(root)["motor_config"]["run_mode"] = "unrecognized";
  UnifiedMotorState motors;
  EXPECT_FALSE(LoadMotorConfig(root, motors));
}

TEST(MotorConfigBoundary, EncosPositionRejectsMalformedLimitsAndMissingVelocity) {
  for (const auto* limits : {"[1, -1]", "[.nan, 1]", "[-1, .inf]", "[null, 1]", "[1]"}) {
    auto root = ValidMotorConfig();
    JointConfig(root)["motor_config"]["pos_limit"] = YAML::Load(limits);
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(root, motors)) << limits;
  }
  for (const auto* velocity : {"null", "0", "-1"}) {
    auto root = ValidMotorConfig();
    JointConfig(root)["motor_config"]["vel_limit"] = YAML::Load(velocity);
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(root, motors)) << velocity;
  }
}

TEST(MotorConfigBoundary, ServoParametersRejectNegativeAndNonfiniteValues) {
  for (const auto* field : {"velocity_servo_kp", "velocity_servo_kd",
                           "velocity_servo_position_deadband",
                           "velocity_servo_target_delta_threshold",
                           "velocity_servo_max_target_step",
                           "velocity_servo_acceleration_limit"}) {
    for (const auto* value : {"-1", ".nan", ".inf"}) {
      auto root = ValidMotorConfig();
      JointConfig(root)["motor_config"][field] = YAML::Load(value);
      UnifiedMotorState motors;
      EXPECT_FALSE(LoadMotorConfig(root, motors)) << field << '=' << value;
    }
    auto root = ValidMotorConfig();
    JointConfig(root)["motor_config"][field] = 0;
    UnifiedMotorState motors;
    EXPECT_TRUE(LoadMotorConfig(root, motors)) << field;
  }
}

TEST(MotorConfigBoundary, GripperMappingRequiresDistinctFiniteEndpointsAndVelocity) {
  const std::vector<std::pair<std::string, std::string>> invalid = {
      {"pos_limit", "[1, 1]"}, {"pos_limit", "[.nan, 1]"},
      {"gripper_spi_open", "0"}, {"gripper_spi_closed", ".inf"},
      {"vel_limit", "0"}};
  for (const auto& field : invalid) {
    auto root = ValidMotorConfig();
    auto params = JointConfig(root)["motor_config"];
    params["location"] = "Lgripper_Joint";
    params["gripper_spi_closed"] = 0;
    params["gripper_spi_open"] = 1;
    params[field.first] = YAML::Load(field.second);
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(root, motors)) << field.first;
  }
  auto root = ValidMotorConfig();
  auto params = JointConfig(root)["motor_config"];
  params["location"] = "Rgripper_Joint";
  params["gripper_spi_closed"] = 0;
  params["gripper_spi_open"] = 1;
  UnifiedMotorState motors;
  ASSERT_TRUE(LoadMotorConfig(root, motors));
  EXPECT_TRUE(motors.hasMotor("Rgripper_Joint"));
}

TEST(MotorConfigBoundary, MalformedControllerStructureCannotLoadMotors) {
  for (const auto* text : {"{}", "{comm_proxy: {}}",
                           "{comm_proxy: {ros__parameters: {}}}",
                           "{comm_proxy: {ros__parameters: {controllers: {}}}}"}) {
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(YAML::Load(text), motors)) << text;
    EXPECT_EQ(motors.getMotorCount(), 0u);
  }
  for (const auto* controller : {"scalar", "{}", "{joint_config: []}",
                                "{joint_config: {joint: {}}}",
                                "{controller: {online_timeout_ms: 0}, joint_config: {}}"}) {
    auto root = ValidMotorConfig();
    root["comm_proxy"]["ros__parameters"]["controllers"]["arm"] = YAML::Load(controller);
    UnifiedMotorState motors;
    EXPECT_FALSE(LoadMotorConfig(root, motors)) << controller;
  }
}

TEST(MotorConfigBoundary, DuplicateLocationsAndMalformedNumbersAreRejected) {
  auto duplicate = ValidMotorConfig();
  auto joints = duplicate["comm_proxy"]["ros__parameters"]["controllers"]
                         ["arm"]["joint_config"];
  joints["joint"]["motor_config"]["location"] = "shared";
  joints["second"] = YAML::Clone(joints["joint"]);
  UnifiedMotorState motors;
  EXPECT_FALSE(LoadMotorConfig(duplicate, motors));
  auto malformed = ValidMotorConfig();
  JointConfig(malformed)["motor_config"]["id"] = "not-an-integer";
  UnifiedMotorState malformed_motors;
  EXPECT_FALSE(LoadMotorConfig(malformed, malformed_motors));
}

}  // namespace
