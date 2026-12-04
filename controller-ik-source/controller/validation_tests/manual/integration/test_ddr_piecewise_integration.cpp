#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "ddr_chain.h"

class DdrChainTestPeer {
public:
    static void solveChassis(
        DdrChain& chain,
        const geometry_msgs::msg::Twist& velocity,
        sensor_msgs::msg::JointState& command,
        const FeedbackSnapshot& feedback) {
        chain.fillBodyCmdChassisFromVW(velocity, command, feedback);
    }
};

namespace {

struct RecordedRotationSample {
    double time_sec = 0.0;
    std::array<double, 4> feedback{};
    std::array<double, 4> target{};
    std::array<double, 4> steer_velocity{};
};

RecordedRotationSample loadRecordedRotationSample() {
    std::ifstream input(CONTROLLER_0917_ROTATION_FIXTURE);
    if (!input) throw std::runtime_error("cannot open 0917 rotation fixture");
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') continue;
        std::stringstream stream(line);
        std::vector<double> values;
        std::string field;
        while (std::getline(stream, field, ',')) values.push_back(std::stod(field));
        if (values.size() != 13) {
            throw std::runtime_error("0917 rotation fixture must have 13 columns");
        }
        RecordedRotationSample sample;
        sample.time_sec = values[0];
        for (size_t wheel = 0; wheel < 4; ++wheel) {
            sample.feedback[wheel] = values[1 + wheel];
            sample.target[wheel] = values[5 + wheel];
            sample.steer_velocity[wheel] = values[9 + wheel];
        }
        return sample;
    }
    throw std::runtime_error("0917 rotation fixture has no data row");
}

class DdrPiecewiseIntegrationTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!rclcpp::ok()) {
            int argc = 0;
            char** argv = nullptr;
            rclcpp::init(argc, argv);
        }
    }

    static void TearDownTestSuite() {
        if (rclcpp::ok()) rclcpp::shutdown();
    }

    void SetUp() override {
        node_ = std::make_shared<rclcpp::Node>("test_ddr_piecewise_integration");
    }

    DdrParams makeParams() const {
        DdrParams params;
        params.dt = 0.1;
        params.T = 4;
        params.delay_num = 0;
        params.Q = {10.0, 10.0, 10.0, 1.0};
        params.R = {0.1, 0.1};
        params.Rd = {0.1, 0.1};
        params.max_speed = 1.0;
        params.min_speed = -1.0;
        params.max_omega = 1.0;
        params.max_iter = 3;
        params.max_mpc_time = 1.0;
        params.max_cv = 0.1;
        params.max_comega = 0.1;
        params.state_seq_res = 0.01;
        params.integral_appr_resInt = 10;
        params.chassis_length = 0.320;
        params.chassis_width = 0.250;
        params.wheel_radius = 0.075;
        params.hub_velocity_direction_signs = {-1, 1, 1, -1};
        return params;
    }

    DdrPubHandles makePublishers() const {
        DdrPubHandles pubs;
        pubs.sequence_pub = node_->create_publisher<sensor_msgs::msg::PointCloud2>(
            "/test/ddr/piecewise_sequence", 1);
        return pubs;
    }

    std::unique_ptr<DdrChain> makeChain() {
        return std::make_unique<DdrChain>(
            makeParams(), makePublishers(), node_->get_clock(), node_->get_logger(),
            state_machine_, deadzone_scale_x10_, []() {});
    }

    morphi_msgs::msg::NavPolyTraj::SharedPtr makeMessage() const {
        auto message = std::make_shared<morphi_msgs::msg::NavPolyTraj>();
        message->traj_start_time = node_->now();
        message->start_position.x = 1.0;
        message->start_position.y = -2.0;
        message->start_position.z = 0.3;
        message->use_piecewise_minco = true;
        message->has_start_rotation = true;
        message->start_rotation_end_time = 0.8;
        message->has_terminal_rotation = true;
        message->terminal_rotation_start_time = 2.2;
        message->piece_durations = {1.0, 2.0};
        message->piece_coefficients.assign(24, 0.0);

        // Coefficient columns are [c5, c4, c3, c2, c1, c0]. Each piece
        // has a fixed yaw and a constant path velocity.
        message->piece_coefficients[5] = 0.3;
        message->piece_coefficients[10] = 0.5;
        message->piece_coefficients[12 + 5] = 0.3;
        message->piece_coefficients[12 + 10] = 0.25;
        return message;
    }

    std::shared_ptr<rclcpp::Node> node_;
    WorkChainStateMachine state_machine_{
        WorkChainState::IDLE, UpperHoldState::HOLD_OFF};
    std::atomic<int> deadzone_scale_x10_{10};
};

TEST_F(DdrPiecewiseIntegrationTest, RestoresPlannerWirePayloadThroughDdrChain) {
    auto chain = makeChain();
    auto message = makeMessage();
    DdrRuntimeData output;
    double start_time = -1.0;

    ASSERT_TRUE(chain->validateTraj(message, output, start_time));
    EXPECT_NEAR(output.duration, 3.0, 1e-12);
    EXPECT_TRUE(output.has_start_rotation);
    EXPECT_DOUBLE_EQ(output.start_rotation_end_time, 0.8);
    EXPECT_TRUE(output.has_terminal_rotation);
    EXPECT_DOUBLE_EQ(output.terminal_rotation_start_time, 2.2);
    const double expected_start_time =
        static_cast<double>(message->traj_start_time.sec) +
        static_cast<double>(message->traj_start_time.nanosec) * 1e-9;
    EXPECT_DOUBLE_EQ(start_time, expected_start_time);
    EXPECT_TRUE(output.traj.getVstate(0.5).isApprox(Eigen::Vector2d(0.0, 0.5), 1e-12));
    EXPECT_TRUE(output.traj.getVstate(1.5).isApprox(Eigen::Vector2d(0.0, 0.25), 1e-12));

    const Eigen::Vector3d pose = output.traj.getPstate(1.5);
    EXPECT_NEAR(pose.x(), 1.0 + 0.625 * std::cos(0.3), 1e-3);
    EXPECT_NEAR(pose.y(), -2.0 + 0.625 * std::sin(0.3), 1e-3);
    EXPECT_NEAR(pose.z(), 0.3, 1e-12);
}

TEST_F(DdrPiecewiseIntegrationTest, RejectsMalformedWirePayload) {
    auto chain = makeChain();
    auto message = makeMessage();
    message->piece_coefficients.pop_back();
    DdrRuntimeData output;
    double start_time = -1.0;

    EXPECT_FALSE(chain->validateTraj(message, output, start_time));
    EXPECT_DOUBLE_EQ(start_time, -1.0);
}

TEST_F(DdrPiecewiseIntegrationTest, LegacyMessageStillUsesKnotSolver) {
    auto chain = makeChain();
    auto message = std::make_shared<morphi_msgs::msg::NavPolyTraj>();
    message->traj_start_time = node_->now();
    message->start_position.x = 0.2;
    message->start_position.y = -0.1;
    message->init_p.x = 0.0;
    message->init_p.y = 0.0;
    message->init_v.x = 0.0;
    message->init_v.y = 0.2;
    message->tail_p.x = 0.0;
    message->tail_p.y = 0.2;
    message->tail_v.x = 0.0;
    message->tail_v.y = 0.2;
    message->t_pts = {1.0};

    DdrRuntimeData output;
    double start_time = -1.0;
    ASSERT_FALSE(message->use_piecewise_minco);
    ASSERT_TRUE(chain->validateTraj(message, output, start_time));
    EXPECT_NEAR(output.duration, 1.0, 1e-12);
    EXPECT_TRUE(output.traj.getVstate(0.5).allFinite());
    EXPECT_TRUE(output.traj.getPstate(0.5).allFinite());
}

TEST_F(DdrPiecewiseIntegrationTest, InvalidRotationMarkerDoesNotReplaceOutput) {
    auto chain = makeChain();
    auto message = makeMessage();
    message->terminal_rotation_start_time = 3.1;
    DdrRuntimeData output;
    output.duration = 99.0;
    double start_time = -1.0;

    EXPECT_FALSE(chain->validateTraj(message, output, start_time));
    EXPECT_DOUBLE_EQ(output.duration, 99.0);
    EXPECT_DOUBLE_EQ(start_time, -1.0);
}

TEST_F(DdrPiecewiseIntegrationTest, RotationMaskFiltersSolveAndClearsOnReplacement) {
    auto chain = makeChain();
    auto marked_message = makeMessage();
    marked_message->start_rotation_end_time = 3.0;
    marked_message->has_terminal_rotation = false;
    marked_message->terminal_rotation_start_time = 0.0;
    DdrRuntimeData marked_runtime;
    double marked_start_time = -1.0;
    ASSERT_TRUE(chain->validateTraj(
        marked_message, marked_runtime, marked_start_time));
    chain->ingestPending(marked_runtime, marked_start_time);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(), true),
              ActivateResult::ACTIVATED);

    MPCState state;
    state.x = 1.0;
    state.y = -2.0;
    state.theta = 0.3;
    chain->setSolveInputState(state);
    DdrInput input;
    input.has_odom = true;
    chain->tick(input);

    FeedbackSnapshot feedback;
    feedback.has_odom = true;
    sensor_msgs::msg::JointState body_command;
    geometry_msgs::msg::Twist marked_command;
    chain->readControlInto(body_command, marked_command, feedback);
    EXPECT_DOUBLE_EQ(marked_command.linear.x, 0.0);

    auto replacement_message = makeMessage();
    replacement_message->has_start_rotation = false;
    replacement_message->start_rotation_end_time = 0.0;
    replacement_message->has_terminal_rotation = false;
    replacement_message->terminal_rotation_start_time = 0.0;
    DdrRuntimeData replacement_runtime;
    double replacement_start_time = -1.0;
    ASSERT_TRUE(chain->validateTraj(
        replacement_message, replacement_runtime, replacement_start_time));
    chain->ingestPending(replacement_runtime, replacement_start_time);
    ASSERT_EQ(chain->activateIfReady(node_->now().seconds(), true),
              ActivateResult::ACTIVATED);
    chain->setSolveInputState(state);
    chain->tick(input);

    geometry_msgs::msg::Twist replacement_command;
    chain->readControlInto(body_command, replacement_command, feedback);
    EXPECT_GT(replacement_command.linear.x, 0.01)
        << "a marker-free replacement must not inherit the preceding mask";
}

TEST_F(DdrPiecewiseIntegrationTest, Recorded0917RotationLocksCanonicalBranch) {
    const auto recorded = loadRecordedRotationSample();
    ASSERT_NEAR(recorded.time_sec, 20.407, 1e-6);
    DdrParams params = makeParams();
    params.pure_rotation_steer_lock_enabled = true;
    DdrChain chain(
        params, makePublishers(), node_->get_clock(), node_->get_logger(),
        state_machine_, deadzone_scale_x10_, []() {});

    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    for (size_t wheel = 0; wheel < 4; ++wheel) {
        feedback.body_state_pos[kSteerJointNames[wheel]] = recorded.feedback[wheel];
    }
    sensor_msgs::msg::JointState command;
    geometry_msgs::msg::Twist preceding_motion;
    preceding_motion.linear.x = -0.3;
    preceding_motion.angular.z = -1.5;
    DdrChainTestPeer::solveChassis(
        chain, preceding_motion, command, feedback);

    geometry_msgs::msg::Twist pure_rotation;
    pure_rotation.angular.z = -1.5;
    for (int frame = 1; frame <= 4; ++frame) {
        DdrChainTestPeer::solveChassis(
            chain, pure_rotation, command, feedback);
    }

    // The recorded failure used the pi-equivalent branch before confirmation.
    for (size_t wheel = 0; wheel < 4; ++wheel) {
        const auto found = std::find(
            command.name.begin(), command.name.end(), kSteerJointNames[wheel]);
        ASSERT_NE(found, command.name.end());
        const size_t index = static_cast<size_t>(
            std::distance(command.name.begin(), found));
        EXPECT_NEAR(command.position[index], recorded.target[wheel], 1e-3);
        if (wheel == 0 || wheel == 3) {
            EXPECT_NEAR(command.velocity[index], recorded.steer_velocity[wheel], 1e-3);
        }
    }

    DdrChainTestPeer::solveChassis(
        chain, pure_rotation, command, feedback);
    const double canonical_angle = std::atan2(0.320, 0.250);
    const std::array<double, 4> canonical{
        canonical_angle, -canonical_angle, canonical_angle, -canonical_angle};
    const double expected_hub_velocity =
        pure_rotation.angular.z * std::hypot(0.160, 0.125) / 0.075;
    for (size_t wheel = 0; wheel < 4; ++wheel) {
        const auto steer = std::find(
            command.name.begin(), command.name.end(), kSteerJointNames[wheel]);
        const auto hub = std::find(
            command.name.begin(), command.name.end(), kHubJointNames[wheel]);
        ASSERT_NE(steer, command.name.end());
        ASSERT_NE(hub, command.name.end());
        const size_t steer_index = static_cast<size_t>(
            std::distance(command.name.begin(), steer));
        const size_t hub_index = static_cast<size_t>(
            std::distance(command.name.begin(), hub));
        EXPECT_NEAR(command.position[steer_index], canonical[wheel], 1e-12);
        EXPECT_LT(std::abs(command.velocity[steer_index]), 0.003);
        EXPECT_NEAR(command.velocity[hub_index], expected_hub_velocity, 1e-12);
    }

    geometry_msgs::msg::Twist reverse_rotation = pure_rotation;
    reverse_rotation.angular.z = -pure_rotation.angular.z;
    DdrChainTestPeer::solveChassis(
        chain, reverse_rotation, command, feedback);
    for (size_t wheel = 0; wheel < 4; ++wheel) {
        const auto steer = std::find(
            command.name.begin(), command.name.end(), kSteerJointNames[wheel]);
        const auto hub = std::find(
            command.name.begin(), command.name.end(), kHubJointNames[wheel]);
        const size_t steer_index = static_cast<size_t>(
            std::distance(command.name.begin(), steer));
        const size_t hub_index = static_cast<size_t>(
            std::distance(command.name.begin(), hub));
        EXPECT_NEAR(command.position[steer_index], canonical[wheel], 1e-12);
        EXPECT_NEAR(command.velocity[hub_index], -expected_hub_velocity, 1e-12);
    }
}

}  // namespace
