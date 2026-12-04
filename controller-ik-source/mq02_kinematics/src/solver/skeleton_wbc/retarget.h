#pragma once

#include "human2robot/human2robot_transform.h"
#include "human2robot/analytic_ik_adapter.h"

#include <memory>
#include <optional>
#include <string>

namespace analytic_ik_service {

using HumanMotionCaptureData = human2robot::HumanMotionCaptureData;
using RetargetResult = human2robot::RetargetResult;

struct Status {
    bool ok = false;
    std::string message;
};

struct RetargetConfig {
    std::string mapping_path;
    std::string reference_path;
    // Required arm08 -> analytic EE calibration from the unified IK
    // YAML. No identity fallback: an omitted calibration changes the IK target.
    std::optional<Eigen::Matrix4d> left_target_pose_link8_T_ee;
    std::optional<Eigen::Matrix4d> right_target_pose_link8_T_ee;
    // 底盘是否由本链路跟随。true：底盘位姿由髋部反算，行为与历史逐位一致。
    // false：底盘由外部（遥杆）驱动，位姿必须来自 odom 实测，拿不到就拒发该帧。
    bool chassis_follows = true;
};

// Source-independent mapping. Input poses use the SMPL/BVH coordinate contract
// after input adaptation (controllers already converted to arm08 targets);
// IK, transport and publication belong to the caller.
class Human2RobotRetarget {
public:
    Status initialize(const RetargetConfig& config);
    // measuredOdom 是 odom 系下的底盘平面位姿，由调用方从 odom 读出；chassis_follows
    // 为 false 时是必填的。首次调用用当拍 hip 反算位姿建立 odom -> robot_world 锚定，
    // 之后只做增量换算、不再重锁（odom 是绝对位姿，掉线期间底盘若被外部动过，恢复后
    // 的读数本身已经反映了位移）。拿不到 odom 时不产生 ikInput，由调用方拒发。
    RetargetResult retarget(const HumanMotionCaptureData& frame,
                            std::optional<human2robot::BasePose> measuredOdom);

private:
    // odom 位姿 -> robot_world 底盘位姿。只在锚定建立后调用。
    human2robot::BasePose basePoseFromOdom(const human2robot::BasePose& odomPose) const;

    std::unique_ptr<human2robot::Human2RobotTransform> transform_;
    std::unique_ptr<human2robot::AnalyticIKAdapter> ik_adapter_;
    bool chassis_follows_ = true;
    bool baseAnchorLatched_ = false;
    human2robot::BasePose baseAnchorOdom_{};
    human2robot::BasePose baseAnchorWorld_{};
};

}  // namespace analytic_ik_service
