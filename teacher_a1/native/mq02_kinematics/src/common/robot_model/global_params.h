//
// Created by robot on 2025/12/29.
//

#ifndef GLOBAL_PARAMS_H
#define GLOBAL_PARAMS_H

#include <Eigen/Core>

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

// 腰部
#define SIZE_WAIST 3
#define START_IDX_WAIST 0
// 左臂
#define SIZE_LEFT_ARM 7
#define START_IDX_LEFT_ARM (START_IDX_WAIST + SIZE_WAIST)
// 右臂
#define SIZE_RIGHT_ARM 7
#define START_IDX_RIGHT_ARM (START_IDX_LEFT_ARM + SIZE_LEFT_ARM)
// 左夹爪
#define SIZE_LEFT_GRIPPER 1
#define START_IDX_LEFT_GRIPPER (START_IDX_RIGHT_ARM + SIZE_RIGHT_ARM)
// 右夹爪
#define SIZE_RIGHT_GRIPPER 1
#define START_IDX_RIGHT_GRIPPER (START_IDX_LEFT_GRIPPER + SIZE_LEFT_GRIPPER)

#define TOTAL_NUM_JOINTS (SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM + SIZE_LEFT_GRIPPER + SIZE_RIGHT_GRIPPER)

namespace whole_body {

inline constexpr std::array<const char*, 3> kBaseJointNames = {
    "base_x_joint",
    "base_y_joint",
    "base_yaw_joint",
};

inline constexpr std::array<const char*, SIZE_WAIST> kWaistJointNames = {
    "Waist1_Joint",
    "Waist2_Joint",
    "Waist3_Joint",
};

inline constexpr std::array<const char*, SIZE_LEFT_ARM> kLeftArmJointNames = {
    "Larm1_Joint",
    "Larm2_Joint",
    "Larm3_Joint",
    "Larm4_Joint",
    "Larm5_Joint",
    "Larm6_Joint",
    "Larm7_Joint",
};

inline constexpr std::array<const char*, SIZE_RIGHT_ARM> kRightArmJointNames = {
    "Rarm1_Joint",
    "Rarm2_Joint",
    "Rarm3_Joint",
    "Rarm4_Joint",
    "Rarm5_Joint",
    "Rarm6_Joint",
    "Rarm7_Joint",
};

inline constexpr const char* kLeftGripperJointName = "Lgripper_Joint";
inline constexpr const char* kRightGripperJointName = "Rgripper_Joint";
inline constexpr const char* kLeftGripperAliasName = "Lgripper";
inline constexpr const char* kRightGripperAliasName = "Rgripper";

// 下游接口固定为 Head1=pitch、Head2=yaw；lift 始终追加，rotation 开启头功能时追加，
// 不扩展旧腰臂反馈、reset 或 rosbag qpos 的索引和 TOTAL_NUM_JOINTS。
inline constexpr std::array<const char*, 2> kHeadJointNames = {
    "Head1_Joint", "Head2_Joint",
};

inline const std::vector<std::string>& actuatedBodyJointNames()
{
    static const std::vector<std::string> kJointNames = [] {
        std::vector<std::string> names;
        names.reserve(SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM);
        names.insert(names.end(), kWaistJointNames.begin(), kWaistJointNames.end());
        names.insert(names.end(), kLeftArmJointNames.begin(), kLeftArmJointNames.end());
        names.insert(names.end(), kRightArmJointNames.begin(), kRightArmJointNames.end());
        return names;
    }();
    return kJointNames;
}

inline const std::vector<std::string>& canonicalBodyJointNames()
{
    static const std::vector<std::string> kJointNames = [] {
        std::vector<std::string> names = actuatedBodyJointNames();
        names.push_back(kLeftGripperJointName);
        names.push_back(kRightGripperJointName);
        return names;
    }();
    return kJointNames;
}

inline const std::vector<std::string>& aliasedBodyTrajectoryJointNames()
{
    static const std::vector<std::string> kJointNames = [] {
        std::vector<std::string> names = actuatedBodyJointNames();
        names.push_back(kLeftGripperAliasName);
        names.push_back(kRightGripperAliasName);
        return names;
    }();
    return kJointNames;
}

inline const std::vector<std::string>& jointSpaceTrajectoryJointNames()
{
    static const std::vector<std::string> kJointNames = [] {
        std::vector<std::string> names;
        names.reserve(kBaseJointNames.size() + TOTAL_NUM_JOINTS);
        names.insert(names.end(), kBaseJointNames.begin(), kBaseJointNames.end());
        const auto& body_names = canonicalBodyJointNames();
        names.insert(names.end(), body_names.begin(), body_names.end());
        return names;
    }();
    return kJointNames;
}

inline const std::array<const char*, 3 + SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM>&
jointSpacePlanningJointNames()
{
    static const std::array<const char*, 3 + SIZE_WAIST + SIZE_LEFT_ARM + SIZE_RIGHT_ARM>
        kJointNames = {
            kBaseJointNames[0],
            kBaseJointNames[1],
            kBaseJointNames[2],
            kWaistJointNames[0],
            kWaistJointNames[1],
            kWaistJointNames[2],
            kLeftArmJointNames[0],
            kLeftArmJointNames[1],
            kLeftArmJointNames[2],
            kLeftArmJointNames[3],
            kLeftArmJointNames[4],
            kLeftArmJointNames[5],
            kLeftArmJointNames[6],
            kRightArmJointNames[0],
            kRightArmJointNames[1],
            kRightArmJointNames[2],
            kRightArmJointNames[3],
            kRightArmJointNames[4],
            kRightArmJointNames[5],
            kRightArmJointNames[6],
        };
    return kJointNames;
}

inline const std::unordered_map<std::string, Eigen::Index>& canonicalBodyJointNameToQposIndex()
{
    static const std::unordered_map<std::string, Eigen::Index> kJointNameToQposIndex = {
        {kWaistJointNames[0], START_IDX_WAIST},
        {kWaistJointNames[1], START_IDX_WAIST + 1},
        {kWaistJointNames[2], START_IDX_WAIST + 2},
        {kLeftArmJointNames[0], START_IDX_LEFT_ARM},
        {kLeftArmJointNames[1], START_IDX_LEFT_ARM + 1},
        {kLeftArmJointNames[2], START_IDX_LEFT_ARM + 2},
        {kLeftArmJointNames[3], START_IDX_LEFT_ARM + 3},
        {kLeftArmJointNames[4], START_IDX_LEFT_ARM + 4},
        {kLeftArmJointNames[5], START_IDX_LEFT_ARM + 5},
        {kLeftArmJointNames[6], START_IDX_LEFT_ARM + 6},
        {kRightArmJointNames[0], START_IDX_RIGHT_ARM},
        {kRightArmJointNames[1], START_IDX_RIGHT_ARM + 1},
        {kRightArmJointNames[2], START_IDX_RIGHT_ARM + 2},
        {kRightArmJointNames[3], START_IDX_RIGHT_ARM + 3},
        {kRightArmJointNames[4], START_IDX_RIGHT_ARM + 4},
        {kRightArmJointNames[5], START_IDX_RIGHT_ARM + 5},
        {kRightArmJointNames[6], START_IDX_RIGHT_ARM + 6},
        {kLeftGripperJointName, START_IDX_LEFT_GRIPPER},
        {kRightGripperJointName, START_IDX_RIGHT_GRIPPER},
    };
    return kJointNameToQposIndex;
}

inline const std::unordered_map<std::string, Eigen::Index>& bodyStateJointNameToQposIndex()
{
    static const std::unordered_map<std::string, Eigen::Index> kJointNameToQposIndex = [] {
        auto names = canonicalBodyJointNameToQposIndex();
        names.emplace(kLeftGripperAliasName, START_IDX_LEFT_GRIPPER);
        names.emplace(kRightGripperAliasName, START_IDX_RIGHT_GRIPPER);
        return names;
    }();
    return kJointNameToQposIndex;
}

}  // namespace whole_body

#endif  // GLOBAL_PARAMS_H
