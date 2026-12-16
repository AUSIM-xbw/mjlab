#pragma once
#include "common/solver.h"
#include "common/candidate_evaluator.h"
#include <yaml-cpp/yaml.h>
#include <Eigen/Geometry>
#include <array>
#include <limits>
namespace ik {
struct AnalyticOptions : SolverOptions {
    YAML::Node config;
    std::string general_section = "general_config";
};

struct AnalyticFeedback {
    Eigen::VectorXf qpos;
    Preprocess::TimeNs received_steady_ns = 0;
    bool latest_message_valid = false;
};

struct AnalyticResetInput : SolverInput {
    AnalyticFeedback feedback;
    Preprocess::TimeNs steady_now_ns = 0;
    // A completed physical home prefers its exact commanded joints for theta;
    // degenerate sides use the same fresh measured frame instead.
    std::optional<std::array<Eigen::VectorXf, 2>> home_joints;
    std::optional<std::array<float, 3>> published_waist_input;
};

struct AnalyticInput : SolverInput {
    // Same calibrated analytic-wrist targets as the legacy decoded pose snapshot.
    // Transport-specific decoding/calibration must happen exactly once upstream.
    std::array<Eigen::Matrix4f, 2> targets = {
        Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity()};
    std::array<bool, 2> enabled{};
    // Original operator control points, before wrist calibration. Head interest
    // must not use held targets or depend on whether IK reaches the target.
    std::array<Eigen::Vector3f, 2> raw_hand_positions = {
        Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()),
        Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN())};
    std::array<bool, 2> interrupted{};
    AnalyticFeedback feedback;
    Eigen::Matrix4f waist_orientation = Eigen::Matrix4f::Identity();
    bool waist_orientation_valid = false;
    std::optional<float> waist_height;
    Preprocess::TimeNs received_steady_ns = 0;
    bool resync_required = false;
};

struct AnalyticOutput : SolverOutput {
    std::array<Eigen::Vector3f, 2> body_hand_positions = {
        Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()),
        Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN())};
    std::array<Eigen::VectorXf, 2> joints;
    std::array<bool, 2> enabled{};  // includes held compensation
    std::array<bool, 2> publishable{};
    // Legacy /ik_result semantics, independent of finite publishable commands.
    std::array<bool, 2> reported_success{};
    std::array<bool, 2> held_target{};
    std::array<std::optional<ControlPointError>, 2> error;
    // These remain separate even when their values happen to coincide.
    std::array<float, 3> geometry_waist{};
    std::array<float, 3> waist_publish_input{};
    std::array<bool, 3> waist_valid{};
    bool waist_frozen = false;
};

}
