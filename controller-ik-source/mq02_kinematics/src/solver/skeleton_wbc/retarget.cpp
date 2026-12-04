#include "solver/skeleton_wbc/retarget.h"
#include "human2robot/human2robot_constraint.h"

#include <cmath>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace analytic_ik_service {

Status Human2RobotRetarget::initialize(const RetargetConfig& config)
{
    // A failed reinitialization must never leave an old calibration active.
    transform_.reset();
    ik_adapter_.reset();
    chassis_follows_ = config.chassis_follows;
    baseAnchorLatched_ = false;
    try {
        if (!config.left_target_pose_link8_T_ee || !config.right_target_pose_link8_T_ee) {
            throw std::invalid_argument("left/right target_pose_link8_T_ee calibration is required");
        }
        auto adapter = std::make_unique<human2robot::AnalyticIKAdapter>(
            *config.left_target_pose_link8_T_ee, *config.right_target_pose_link8_T_ee);
        const auto coordinates = YAML::LoadFile(config.reference_path)["coordinates"];
        if (!coordinates.IsMap()) {
            throw std::invalid_argument("neutral reference must contain coordinates");
        }
        HumanMotionCaptureData reference;
        for (const auto& coordinate : coordinates) {
            const auto matrix = coordinate.second;
            if (!matrix.IsSequence() || matrix.size() != 4) {
                throw std::invalid_argument("reference pose must be a 4x4 matrix");
            }
            Eigen::Matrix4d pose;
            for (int row = 0; row < 4; ++row) {
                if (!matrix[row].IsSequence() || matrix[row].size() != 4) {
                    throw std::invalid_argument("reference pose must be a 4x4 matrix");
                }
                for (int col = 0; col < 4; ++col) {
                    pose(row, col) = matrix[row][col].as<double>();
                }
            }
            if (!reference.coordinates.emplace(coordinate.first.as<std::string>(), pose).second) {
                throw std::invalid_argument("duplicate reference coordinate");
            }
        }
        auto transform = std::make_unique<human2robot::Human2RobotTransform>(
            config.mapping_path, reference);
        // Adapted PICO endpoints represent arm08_link: reject a legacy TCP
        // mapping instead of silently applying its fingertip offset again.
        for (const char* name : {"leftEE", "rightEE"}) {
            if (!transform->get(name)->T_robot_human.isApprox(Eigen::Matrix4d::Identity(), 1e-10)) {
                throw std::invalid_argument("PICO arm08 targets require identity EE local mapping");
            }
        }
        transform_ = std::move(transform);
        ik_adapter_ = std::move(adapter);
        return {true, {}};
    } catch (const std::exception& error) {
        return {false, error.what()};
    }
}

human2robot::BasePose Human2RobotRetarget::basePoseFromOdom(const human2robot::BasePose& odomPose) const
{
    // odom 与 robot_world 之间只差一个刚体变换，锚定那一拍把它定下来。
    const double phi = baseAnchorWorld_.yaw - baseAnchorOdom_.yaw;
    const double cosine = std::cos(phi), sine = std::sin(phi);
    const double dx = odomPose.x - baseAnchorOdom_.x;
    const double dy = odomPose.y - baseAnchorOdom_.y;
    human2robot::BasePose pose;
    pose.x = baseAnchorWorld_.x + cosine * dx - sine * dy;
    pose.y = baseAnchorWorld_.y + sine * dx + cosine * dy;
    pose.yaw = odomPose.yaw + phi;
    return pose;
}

RetargetResult Human2RobotRetarget::retarget(const HumanMotionCaptureData& frame,
                                             std::optional<human2robot::BasePose> measuredOdom)
{
    RetargetResult result;
    if (!transform_ || !ik_adapter_) {
        result.diagnostics.errors.push_back({"initialize", "retarget is not initialized"});
        return result;
    }
    // 底盘不跟随时，底盘位姿只能来自 odom。拿不到就不产出 ikInput，调用方拒发。
    if (!chassis_follows_ && !measuredOdom) {
        result.diagnostics.errors.push_back({"base_odom", "measured base pose unavailable"});
        return result;
    }
    // Preserve the Skill's torso/SEW constraints and diagnostics. Its snapshot
    // also computes an IK input from legacy mapping calibration; replace that
    // input from world arm08 constraints, never multiply it again. The input
    // adapter has already applied pico_controller_T_link8 to raw controllers.
    if (!chassis_follows_ && baseAnchorLatched_) {
        result = human2robot::Human2RobotRetarget(*transform_, frame, basePoseFromOdom(*measuredOdom))
                     .buildConstraint();
    } else {
        // 底盘跟随：底盘位姿由髋部反算。底盘不跟随且尚未锚定：这一拍同样用髋部反算值，
        // 并把它连同当拍 odom 一起记成锚点——锚定拍的行为因此与历史逐位一致。
        result = human2robot::Human2RobotRetarget(*transform_, frame).buildConstraint();
        if (!chassis_follows_ && result.robotConstraints && result.diagnostics.errors.empty()) {
            baseAnchorOdom_ = *measuredOdom;
            baseAnchorWorld_ = {result.robotConstraints->chassisX, result.robotConstraints->chassisY,
                                result.robotConstraints->chassisYaw};
            baseAnchorLatched_ = true;
        }
    }
    result.ikInput.reset();
    if (result.robotConstraints && result.diagnostics.errors.empty()) {
        try {
            // T_world_analyticEE = T_world_link8 * target_pose_link8_T_ee.
            // Both sampling modes consume this same once-calibrated target.
            result.ikInput = ik_adapter_->toInput(*result.robotConstraints);
        } catch (const std::exception& error) {
            result.diagnostics.errors.push_back({"target_pose_link8_T_ee", error.what()});
        }
    }
    return result;
}

}  // namespace analytic_ik_service
