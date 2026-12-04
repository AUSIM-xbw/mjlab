#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Pose = Eigen::Matrix4d;
using JointValues = std::map<std::string, double>;
// 用户接受 MZ2603 左端配置与 URDF 的已知约 0.38 mm 差异；不代表实机精度。
constexpr double POSITION_TOLERANCE = 4e-4;  // 0.4 mm
constexpr double ROTATION_TOLERANCE = 1e-4;  // radians, not float trace/acos.
constexpr double HOTEL_POSITION_TOLERANCE = 1e-4;  // 0.1 mm.

struct Joint {
    std::string name;
    std::string parent;
    Pose origin;
    Eigen::Vector3d axis;
    bool prismatic = false;
};

// Read raw URDF vectors, never the simplified solver geometry.
Eigen::Vector3d vector3(const YAML::Node& node) {
    return {node[0].as<double>(), node[1].as<double>(), node[2].as<double>()};
}

// URDF extrinsic XYZ RPY: Rz(yaw) * Ry(pitch) * Rx(roll).
Pose originPose(const Eigen::Vector3d& xyz, const Eigen::Vector3d& rpy) {
    Pose pose = Pose::Identity();
    pose.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
    pose.topRightCorner<3, 1>() = xyz;
    return pose;
}

// This fixture stores every original origin and axis in the waist/arm chains.
// It is independent of production YAML and includes fixed gripper transforms.
class UrdfChain {
public:
    explicit UrdfChain(const std::string& path, int target_link = 8)
        : target_link_(target_link) {
        const auto fixture = loadHotelYaml(path);
        for (const auto& node : fixture["joints"]) {
            const std::string type = node["type"].as<std::string>("revolute");
            joints_.emplace(node["child"].as<std::string>(), Joint{
                node["name"].as<std::string>(), node["parent"].as<std::string>(),
                originPose(vector3(node["xyz"]), vector3(node["rpy"])),
                vector3(node["axis"]), type == "prismatic"});
        }
    }

    // Compose the raw chain from the selected target link back to base_link.
    // MZ2603 commands link9; the hotel's target remains link8.
    // Missing links/joint values are fixture errors, not silently zeroed joints.
    Pose forward(const JointValues& values, int side) const {
        Pose pose = Pose::Identity();
        std::string link = std::string(side == 0 ? "Larm0" : "Rarm0") +
            std::to_string(target_link_) + "_link";
        for (size_t depth = 0; link != "base_link"; ++depth) {
            if (depth >= joints_.size()) {
                throw std::runtime_error("cyclic URDF fixture");
            }
            const auto& joint = joints_.at(link);
            Pose motion = Pose::Identity();
            if (joint.axis.squaredNorm() > 0.0) {
                if (joint.prismatic) {
                    motion.topRightCorner<3, 1>() =
                        joint.axis.normalized() * values.at(joint.name);
                } else {
                    motion.topLeftCorner<3, 3>() = Eigen::AngleAxisd(
                        values.at(joint.name), joint.axis.normalized())
                        .toRotationMatrix();
                }
            }
            pose = joint.origin * motion * pose;
            link = joint.parent;
        }
        return pose;
    }

private:
    std::map<std::string, Joint> joints_;
    int target_link_;
};

// The historical YAML key also holds MZ2603's link9->analytic wrist transform.
// Keep the target frame explicit in UrdfChain instead of inferring it from TCP.
Pose targetTransform(const YAML::Node& arm) {
    Pose pose;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            pose(row, col) = arm["target_pose_link8_T_ee"][row][col].as<double>();
        }
    }
    return pose;
}

// Return position and orientation errors; AngleAxis avoids float acos noise.
std::array<double, 2> poseError(const Pose& a, const Pose& b) {
    if (!a.allFinite() || !b.allFinite()) {
        throw std::runtime_error("nonfinite pose in geometry comparison");
    }
    const Eigen::Matrix3d delta =
        a.topLeftCorner<3, 3>().transpose() * b.topLeftCorner<3, 3>();
    return {(a.topRightCorner<3, 1>() - b.topRightCorner<3, 1>()).norm(),
            std::abs(Eigen::AngleAxisd(delta).angle())};
}

// Map [waist yaw,pitch,roll,left 7,right 7] physical joint values without using
// solver sign conventions. Both analytic FK and the URDF receive identical q.
JointValues jointMap(const std::array<double, 17>& q) {
    JointValues values;
    for (int i = 0; i < 3; ++i) {
        values["Waist" + std::to_string(i + 1) + "_Joint"] = q[i];
    }
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < 7; ++i) {
            values[std::string(side == 0 ? "Larm" : "Rarm") +
                   std::to_string(i + 1) + "_Joint"] = q[3 + side * 7 + i];
        }
    }
    return values;
}

// Compare FK, then simulate repeated enables: capture URDF pose, solve normally,
// apply the resulting joint command, and recapture URDF pose. This intentionally
// uses URDF FK on both sides of IK, never analytic FK as its own oracle.
// Suppress grid summaries while keeping the failing sample identifiable.
bool checkSample(const YAML::Node& config, const UrdfChain& urdf,
                 const std::array<double, 17>& q, int cycles, size_t id,
                 double position_tolerance = POSITION_TOLERANCE,
                 double rotation_tolerance = ROTATION_TOLERANCE,
                 bool print_summary = true) {
    WholeBodyKinematic body(config);
    auto values = jointMap(q);
    Eigen::VectorXf arms[2] = {Eigen::VectorXf(7), Eigen::VectorXf(7)};
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < 7; ++i) arms[side][i] = q[3 + side * 7 + i];
    }
    const auto waist_direction =
        config["waist_shoulder"]["waist_joint_direction"].as<std::vector<int>>();
    float waist1 = q[0] / waist_direction[0];
    float waist2 = q[1] / waist_direction[1];
    float waist3 = q[2] / waist_direction[2];
    Eigen::Matrix4f shoulders[2], waist;
    body.pWaistKine->forward(
        waist1, waist2, waist3, shoulders[0], shoulders[1], waist);
    // Geometry comparisons require identical physical inputs on both chains.
    // Saturation is covered separately; never compare clamped analytic FK to
    // an unclamped URDF posture and report the difference as a geometry error.
    if (std::abs(waist1 * waist_direction[0] - q[0]) > 1e-6 ||
        std::abs(waist2 * waist_direction[1] - q[1]) > 1e-6 ||
        std::abs(waist3 * waist_direction[2] - q[2]) > 1e-6) {
        std::fprintf(stderr,
                     "FAIL fixture waist clipped sample=%zu; "
                     "use identical legal inputs\n",
                     id);
        return false;
    }
    const Pose offsets[2] = {targetTransform(config["left_arm"]),
                             targetTransform(config["right_arm"])};
    const Pose initial[2] = {urdf.forward(values, 0), urdf.forward(values, 1)};
    bool passed = true;
    double max_fk = 0.0, max_step = 0.0, max_drift = 0.0;
    for (int side = 0; side < 2; ++side) {
        Eigen::Matrix4f local;
        auto* arm = side == 0 ? body.pLeftArmKine.get() : body.pRightArmKine.get();
        if (!arm->forwardTargetPose(arms[side], local)) {
            std::fprintf(stderr, "FAIL FK sample=%zu side=%d invalid input\n",
                         id, side);
            return false;
        }
        const Pose analytic =
            (shoulders[side] * local).cast<double>() * offsets[side].inverse();
        const auto error = poseError(initial[side], analytic);
        max_fk = std::max(max_fk, error[0]);
        if (error[0] > position_tolerance || error[1] > rotation_tolerance) {
            std::fprintf(stderr,
                         "FAIL FK sample=%zu side=%d mm=%.6f rad=%.9f\n",
                         id, side, error[0] * 1000, error[1]);
            passed = false;
        }
    }
    // Startup theta seeds match main.cpp; subsequent solves carry them forward.
    float seeds[2] = {0.02f, static_cast<float>(M_PI) - 0.02f};
    ArmCommandContinuity history;
    history.maxJointStep = body.armContinuityMaxJointStep();
    history.reference = {arms[0], arms[1]};
    for (int cycle = 0; cycle < cycles; ++cycle) {
        const Pose before[2] = {urdf.forward(values, 0), urdf.forward(values, 1)};
        WholeBodySolveResult detail;
        const auto result = body.solveWithThetaSampling(
            history, arms[0], arms[1], (before[0] * offsets[0]).cast<float>(),
            (before[1] * offsets[1]).cast<float>(), true, true,
            waist1, waist2, waist3, seeds[0], seeds[1], 0.05f, &detail);
        if (!result.first || !result.second || detail.leftReachClamped ||
            detail.rightReachClamped) {
            std::printf("FAIL solve sample=%zu cycle=%d success=%d/%d clamp=%d/%d\n",
                        id, cycle, result.first, result.second,
                        detail.leftReachClamped, detail.rightReachClamped);
            return false;
        }
        for (int side = 0; side < 2; ++side) {
            if ((arms[side] - history.reference[side]).cwiseAbs().maxCoeff() >
                history.maxJointStep + 1e-6f) {
                std::printf("FAIL continuity sample=%zu cycle=%d side=%d\n",
                            id, cycle, side);
                return false;
            }
        }
        history.recordPublished({true, true}, {result.first, result.second},
                                arms[0], arms[1]);
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < 7; ++i) {
                values[std::string(side == 0 ? "Larm" : "Rarm") +
                       std::to_string(i + 1) + "_Joint"] = arms[side][i];
            }
            const auto after = urdf.forward(values, side);
            const auto step = poseError(before[side], after);
            const auto drift = poseError(initial[side], after);
            max_step = std::max(max_step, step[0]);
            max_drift = std::max(max_drift, drift[0]);
            if (step[0] > position_tolerance || step[1] > rotation_tolerance ||
                drift[0] > position_tolerance * (cycle + 1)) passed = false;
        }
    }
    if (print_summary) {
        std::printf(
            "sample=%zu cycles=%d fk_mm=%.6f step_mm=%.6f drift_mm=%.6f %s\n",
            id, cycles, max_fk * 1000, max_step * 1000, max_drift * 1000,
            passed ? "PASS" : "FAIL");
    }
    return passed;
}

// Read the production physical-joint bounds, then sample them reproducibly and
// compare both FK chains. Arm bounds are degrees; waist bounds are m/rad.
// A joint-limit box can contain collisions or exceed the IK workspace, so these
// samples only run FK. Invalid bounds or the first mismatch return false;
// this check never solves IK or publishes commands.
bool checkHotelFkLimitBox(const YAML::Node& config, const UrdfChain& urdf) {
    constexpr std::array<const char*, 3> WAIST_AXES = {
        "height", "pitch", "yaw"};
    constexpr size_t SAMPLE_COUNT = 1024;
    constexpr unsigned int RANDOM_SEED = 20261104;
    std::array<double, 17> lower_bounds{};
    std::array<double, 17> upper_bounds{};
    for (size_t axis = 0; axis < WAIST_AXES.size(); ++axis) {
        const auto limits = config["waist_shoulder"][WAIST_AXES[axis]];
        lower_bounds[axis] = limits["lower_bound"].as<double>();
        upper_bounds[axis] = limits["upper_bound"].as<double>();
    }
    for (int side = 0; side < 2; ++side) {
        const auto arm = config[side == 0 ? "left_arm" : "right_arm"];
        for (int joint = 0; joint < 7; ++joint) {
            const int index = 3 + side * 7 + joint;
            lower_bounds[index] =
                arm["joint_lower_bound"][joint].as<double>() * M_PI / 180.0;
            upper_bounds[index] =
                arm["joint_upper_bound"][joint].as<double>() * M_PI / 180.0;
        }
    }
    for (size_t joint = 0; joint < lower_bounds.size(); ++joint) {
        if (!std::isfinite(lower_bounds[joint]) ||
            !std::isfinite(upper_bounds[joint]) ||
            lower_bounds[joint] > upper_bounds[joint]) {
            std::fprintf(stderr, "FAIL hotel FK invalid bounds joint=%zu\n",
                         joint);
            return false;
        }
    }
    std::mt19937 generator(RANDOM_SEED);
    for (size_t sample = 0; sample < SAMPLE_COUNT; ++sample) {
        std::array<double, 17> q{};
        for (size_t joint = 0; joint < q.size(); ++joint) {
            std::uniform_real_distribution<double> distribution(
                lower_bounds[joint], upper_bounds[joint]);
            q[joint] = distribution(generator);
        }
        // IDs 0 and 1 belong to the retained recorded near/bent postures.
        if (!checkSample(config, urdf, q, 0, sample + 2,
                         HOTEL_POSITION_TOLERANCE, ROTATION_TOLERANCE, false)) {
            std::fprintf(stderr, "FAIL hotel FK limit box seed=%u sample=%zu\n",
                         RANDOM_SEED, sample + 2);
            return false;
        }
    }
    std::printf("hotel FK limit box samples=%zu seed=%u PASS\n", SAMPLE_COUNT,
                RANDOM_SEED);
    return true;
}

// Check production saturation independently of the wider geometry fixture.
// Expected physical slots come directly from YAML bounds, not clampJoints();
// the resulting analytic FK must match the raw URDF chain at that same posture.
bool checkProductionWaistClipping(const YAML::Node& config,
                                 const UrdfChain& urdf,
                                 const std::array<double, 17>& arm_sample) {
    WholeBodyKinematic body(config);
    const auto section = config["waist_shoulder"];
    const auto direction = section["waist_joint_direction"].as<std::vector<int>>();
    // Rotation slots are yaw/pitch/roll, not physical RPY argument order.
    const std::array<const char*, 3> names = {"yaw", "pitch", "roll"};
    std::array<double, 3> lower{}, upper{};
    for (int axis = 0; axis < 3; ++axis) {
        lower[axis] = section[names[axis]]["lower_bound"].as<double>();
        upper[axis] = section[names[axis]]["upper_bound"].as<double>();
    }
    bool passed = true;
    for (int axis = 0; axis < 3; ++axis) {
        for (const double sign : {-1.0, 1.0}) {
            auto expected = arm_sample;
            std::array<float, 3> input{};
            for (int j = 0; j < 3; ++j) {
                // Keep other axes inside asymmetric production intervals.
                double requested = (lower[j] + upper[j]) * 0.5;
                if (j == axis) {
                    requested = sign < 0 ? lower[j] - 0.1 : upper[j] + 0.1;
                }
                input[j] = static_cast<float>(requested / direction[j]);
                expected[j] = std::clamp(requested, lower[j], upper[j]);
            }
            Eigen::Matrix4f shoulders[2], waist;
            body.pWaistKine->forward(input[0], input[1], input[2],
                                    shoulders[0], shoulders[1], waist);
            for (int j = 0; j < 3; ++j) {
                if (std::abs(input[j] * direction[j] - expected[j]) > 1e-6) {
                    std::printf("FAIL production clipping axis=%d sign=%.0f slot=%d\n",
                                axis, sign, j);
                    passed = false;
                }
            }
            const auto values = jointMap(expected);
            for (int side = 0; side < 2; ++side) {
                Eigen::VectorXf joints(7);
                for (int j = 0; j < 7; ++j) joints[j] = expected[3 + side * 7 + j];
                Eigen::Matrix4f local;
                auto* arm = side == 0 ? body.pLeftArmKine.get() : body.pRightArmKine.get();
                if (!arm->forwardTargetPose(joints, local)) return false;
                const Pose analytic = (shoulders[side] * local).cast<double>() *
                    targetTransform(config[side == 0 ? "left_arm" : "right_arm"]).inverse();
                const auto error = poseError(urdf.forward(values, side), analytic);
                if (error[0] > POSITION_TOLERANCE || error[1] > ROTATION_TOLERANCE) {
                    std::printf("FAIL clipped FK axis=%d sign=%.0f side=%d mm=%.6f rad=%.9f\n",
                                axis, sign, side, error[0] * 1000, error[1]);
                    passed = false;
                }
            }
        }
    }
    std::printf("production waist clipping and same-posture URDF FK %s\n",
                passed ? "PASS" : "FAIL");
    return passed;
}

// Optional translation fields must not change legacy rotation arithmetic or
// hotel lift geometry. Invalid geometry must fail construction, not emit NaNs.
bool checkLegacyWaist(const std::string& root, const YAML::Node& logistics) {
    for (const auto& model : {"MZ2603_V1.0", "MZ2501_V1.0",
                              "MZ2501_V1.1", "MZ2501_V1.2"}) {
        auto config = loadHotelConfig(
            root + "/config/" + model + "/analytic_ik_service_node.yaml");
        auto section = config["waist_shoulder"];
        section.remove("base_link_X_waist");
        section.remove("pitch_roll_axis_distance");
        WaistKinematic missing(section);
        const bool rotation = missing.waistType == WaistType::kRotation;
        section["base_link_X_waist"] = rotation ? 0.0f : 0.123f;
        section["pitch_roll_axis_distance"] = rotation ? 0.0f : 0.05f;
        WaistKinematic explicit_fields(section);
        float w1 = 0.21f, w2 = 0.08f, w3 = 0.13f;
        Eigen::Matrix4f left[2], right[2], waist[2];
        missing.forward(w1, w2, w3, left[0], right[0], waist[0]);
        explicit_fields.forward(w1, w2, w3, left[1], right[1], waist[1]);
        if (!(left[0].array() == left[1].array()).all() ||
            !(right[0].array() == right[1].array()).all() ||
            !(waist[0].array() == waist[1].array()).all()) {
            std::printf("FAIL legacy optional fields model=%s\n", model);
            return false;
        }
        const Eigen::Matrix3d expected_rotation = rotation ?
            originPose(Eigen::Vector3d::Zero(), {w3, w2, w1}).topLeftCorner<3, 3>().eval() :
            (Eigen::AngleAxisd(w2, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(w3, Eigen::Vector3d::UnitZ())).toRotationMatrix();
        Pose expected = Pose::Identity();
        expected.topLeftCorner<3, 3>() = expected_rotation;
        expected(2, 3) = section["base_link_Z_waist"].as<double>(0.0) +
                         (rotation ? 0.0 : w1);
        if ((expected - waist[0].cast<double>()).norm() > 1e-6) {
            std::printf("FAIL legacy formula model=%s\n", model);
            return false;
        }
    }
    for (const char* field : {"base_link_X_waist", "pitch_roll_axis_distance"}) {
        for (const auto& value : std::vector<YAML::Node>{
                 YAML::Node(std::numeric_limits<float>::quiet_NaN()),
                 YAML::Node(std::numeric_limits<float>::infinity()),
                 YAML::Load("not_a_number"), YAML::Load("[0.005]")}) {
            auto section = YAML::Clone(logistics["waist_shoulder"]);
            section[field] = value;
            bool rejected = false;
            try {
                WaistKinematic invalid(section);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected) return false;
        }
    }
    std::printf("legacy rotation/lift and invalid geometry PASS\n");
    return true;
}

// joint_zero_offset 缺省必须保持旧模型；非法标定值必须在启动阶段失败，不能带着
// 不完整或非有限的零位继续解算。
bool checkJointZeroOffsetConfig(const YAML::Node& hotel) {
    YAML::Node missing = YAML::Clone(hotel["right_arm"]);
    missing.remove("joint_zero_offset");
    YAML::Node explicit_zero = YAML::Clone(missing);
    explicit_zero["joint_zero_offset"] =
        std::vector<float>{0, 0, 0, 0, 0, 0, 0};
    SingleArmKinematic legacy(missing);
    SingleArmKinematic zero(explicit_zero);
    Eigen::VectorXf joints(7);
    joints << -.2f, -.1f, .3f, -1.2f, .4f, -.2f, .1f;
    Eigen::Matrix4f legacy_pose;
    Eigen::Matrix4f zero_pose;
    bool passed = legacy.forwardTargetPose(joints, legacy_pose) &&
        zero.forwardTargetPose(joints, zero_pose) &&
        legacy_pose.isApprox(zero_pose, 1e-7f);

    for (const auto& invalid : std::vector<YAML::Node>{
             YAML::Load("[0, 0]"),
             YAML::Load("[0, 0, .nan, 0, 0, 0, 0]")}) {
        YAML::Node section = YAML::Clone(missing);
        section["joint_zero_offset"] = invalid;
        try {
            SingleArmKinematic arm(section);
            (void)arm;
            passed = false;
        } catch (const std::runtime_error&) {
        }
    }
    std::printf("joint_zero_offset default/validation %s\n",
                passed ? "PASS" : "FAIL");
    return passed;
}

}  // namespace

// Default: FK grid and repeated enables from recorded stationary postures.
// --stdin / --fk-stdin: offline bag validation, 17 joint values per row. The
// latter checks FK even at reach-clamped poses; the former also requires exact
// unclamped IK. No ROS node or commands are published. Bad input returns failure.
int main(int argc, char** argv) {
    try {
        const std::string root = PROJECT_SOURCE_DIR;
        if (argc == 2 && std::string(argv[1]) == "--mz2501-v1.2") {
            const auto hotel = loadHotelConfig(
                root + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
            const UrdfChain hotel_urdf(
                root + "/test/fixtures/mz2501_v1_2_urdf_chain.yaml", 8);
            // Recorded stationary postures around repeated Pico enable edges.
            // The first is near zero waist; the second exercises nonzero pitch/yaw.
            const std::array<double, 17> near = {
                .16, 0, 0,
                .763575613, .129016489, .003712963, -1.384759665,
                -.168039262, -.077941358, -.455057621,
                -.219538689, -.016212460, -.068094254, -.538071632,
                .069237709, .022697451, .316815376};
            const std::array<double, 17> bent = {
                .16, -.585310996, .296703279,
                .707943022, .206568137, -.068053536, -1.672946215,
                -.456023097, .141438991, -.396668851,
                -.596100688, -.174963102, .047450311, -1.733082414,
                .104181699, -.053114958, -.185555726};
            bool passed = checkJointZeroOffsetConfig(hotel);
            passed = checkSample(
                hotel, hotel_urdf, near, 0, 0, HOTEL_POSITION_TOLERANCE,
                ROTATION_TOLERANCE) && passed;
            passed = checkSample(
                hotel, hotel_urdf, bent, 5, 1, HOTEL_POSITION_TOLERANCE,
                ROTATION_TOLERANCE) && passed;
            passed = checkHotelFkLimitBox(hotel, hotel_urdf) && passed;
            return passed ? 0 : 1;
        }
        const auto config = loadHotelConfig(
            root + "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
        const UrdfChain urdf(
            root + "/test/fixtures/mz2603_v1_0_urdf_chain.yaml", 9);
        bool passed = true;
        if (argc == 2 && (std::string(argv[1]) == "--stdin" ||
                          std::string(argv[1]) == "--fk-stdin")) {
            const int cycles = std::string(argv[1]) == "--stdin" ? 1 : 0;
            std::array<double, 17> q{};
            size_t count = 0;
            while (std::cin >> q[0]) {
                for (size_t i = 1; i < q.size(); ++i) {
                    if (!(std::cin >> q[i])) throw std::runtime_error("incomplete joint row");
                }
                if (!std::all_of(q.begin(), q.end(), [](double v) {return std::isfinite(v);})) {
                    throw std::runtime_error("nonfinite joint row");
                }
                passed = checkSample(config, urdf, q, cycles, count++) && passed;
            }
            return count > 0 && std::cin.eof() && passed ? 0 : 1;
        }
        if (argc != 1) {
            throw std::runtime_error("usage: mz2603_urdf_consistency_test [--stdin|--fk-stdin]");
        }
        passed = checkLegacyWaist(root, config) && passed;
        const std::array<double, 17> near = {
            0, 0, 0, .09, .18, .16, -1.67, -1.60, .17, -.13,
            -.09, -.18, -.16, 1.67, 1.60, -.17, .13};
        const std::array<double, 17> bent = {
            -.126927868, .464764327, 0,
            -1.04983723, .67875576, -.11060429, -.89060378,
            -1.73776531, .26820868, .21896511,
            .98693466, -.29033780, -.06141996, 1.08507752,
            1.37966752, -.32104391, .40061414};
        passed = checkProductionWaistClipping(config, urdf, near) && passed;
        // Recorded geometry postures predate the narrower production pitch
        // limit. Widen only this in-memory fixture so both FK chains receive
        // the original angles; retain the independent production clipping test.
        auto geometry_config = YAML::Clone(config);
        geometry_config["waist_shoulder"]["pitch"]["upper_bound"] = 0.8;
        size_t id = 0;
        for (const auto& arm_sample : {near, bent}) {
            for (const auto& waist_sample : std::vector<std::array<double, 3>>{
                     {0, 0, 0}, {0, .464764327, 0}, {-.126927868, .464764327, 0},
                     {.4, .7, .3}, {-.4, .2, -.3}}) {
                auto q = arm_sample;
                std::copy(waist_sample.begin(), waist_sample.end(), q.begin());
                passed = checkSample(geometry_config, urdf, q, 0, id++) && passed;
            }
        }
        passed = checkSample(geometry_config, urdf, near, 10, id++) && passed;
        passed = checkSample(geometry_config, urdf, bent, 10, id++) && passed;
        // Wrist compensation rotates with link9; a zero-wrist-only test could
        // accidentally accept a base-frame correction or the wrong side sign.
        for (double wrist : {-0.35, 0.0, 0.35}) {
            auto q = bent;
            q[7] = -1.2 + wrist;
            q[8] = wrist;
            q[9] = -wrist;
            q[14] = 1.2 + wrist;
            q[15] = -wrist;
            q[16] = wrist;
            passed = checkSample(geometry_config, urdf, q, 0, id++) && passed;
        }
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
