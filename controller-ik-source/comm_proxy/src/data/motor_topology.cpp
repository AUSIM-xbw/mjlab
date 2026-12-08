#include "data/motor_topology.h"

#include "data/unified_motor_state.h"

#include <algorithm>
#include <unordered_set>

MotorTopology& MotorTopology::instance()
{
    static MotorTopology topology;
    return topology;
}

MotorTopology::MotorTopology()
    : group_configs_({{
          {PhysicalGroup::LeftArm, 0, {1, 2, 3, 4, 5, 6, 7, 8},
           {"Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
            "Larm5_Joint", "Larm6_Joint", "Larm7_Joint", "Lgripper_Joint"}},
          {PhysicalGroup::RightArm, 1, {11, 12, 13, 14, 15, 16, 17, 18},
           {"Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
            "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint", "Rgripper_Joint"}},
          {PhysicalGroup::Waist, 4, {41, 42, 43},
           {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint"}},
          {PhysicalGroup::Head, 3, {31, 32},
           {"Head1_Joint", "Head2_Joint"}},
          {PhysicalGroup::Chassis, 2, {21, 22, 23, 24, 25, 26, 27, 28},
           {"LFSteer_Joint", "LFHub_Joint", "RFSteer_Joint", "RFHub_Joint",
            "RRSteer_Joint", "RRHub_Joint", "LRSteer_Joint", "LRHub_Joint"}},
      }}),
      state_publish_order_({PhysicalGroup::LeftArm, PhysicalGroup::RightArm, PhysicalGroup::Chassis,
                            PhysicalGroup::Waist, PhysicalGroup::Head}),
      command_order_({PhysicalGroup::LeftArm, PhysicalGroup::RightArm, PhysicalGroup::Chassis,
                      PhysicalGroup::Waist, PhysicalGroup::Head})
{
    for (const auto& group_config : group_configs_) {
        for (int i = 0; i < static_cast<int>(group_config.joint_names.size()); ++i) {
            joint_name_to_slot_.emplace(group_config.joint_names[i], MotorSlot{group_config.group, i});
        }
    }
}

int MotorTopology::motorCount(PhysicalGroup group) const
{
    if (group == PhysicalGroup::Chassis && !chassis_enabled_) return 0;
    return static_cast<int>(config(group).protocol_motor_ids.size());
}

int MotorTopology::canId(PhysicalGroup group) const
{
    return config(group).can_id;
}

uint8_t MotorTopology::protocolMotorId(PhysicalGroup group, int index) const
{
    return config(group).protocol_motor_ids.at(index);
}

const std::string& MotorTopology::jointName(PhysicalGroup group, int index) const
{
    return config(group).joint_names.at(index);
}

std::optional<MotorSlot> MotorTopology::findByJointName(const std::string& name) const
{
    auto it = joint_name_to_slot_.find(name);
    if (it == joint_name_to_slot_.end() || !isCommandable(it->second.group)) {
        return std::nullopt;
    }
    return it->second;
}

bool MotorTopology::isDisabledJoint(const std::string& name) const
{
    const auto it = joint_name_to_slot_.find(name);
    return it != joint_name_to_slot_.end() && !isCommandable(it->second.group);
}

bool MotorTopology::configureWaistJointOrder(
    const std::vector<std::string>& waist_joint_names,
    const UnifiedMotorState& motor_info,
    std::string* error_message)
{
    auto& waist = group_configs_.at(toIndex(PhysicalGroup::Waist));
    if (waist_joint_names.size() != waist.joint_names.size()) {
        if (error_message != nullptr) {
            *error_message = "waist_motor_order size does not match the physical waist motor count";
        }
        return false;
    }

    std::unordered_set<std::string> unique_names;
    std::unordered_set<int> unique_ids;
    for (std::size_t i = 0; i < waist_joint_names.size(); ++i) {
        const auto& joint_name = waist_joint_names[i];
        const auto* motor = motor_info.getMotorState(joint_name);
        if (motor == nullptr) {
            if (error_message != nullptr) {
                *error_message = "Missing waist motor config for joint " + joint_name;
            }
            return false;
        }
        if (!unique_names.insert(joint_name).second ||
            !unique_ids.insert(motor->motor_id).second) {
            if (error_message != nullptr) {
                *error_message = "Duplicate waist joint name or motor id in waist_motor_order";
            }
            return false;
        }
        if (motor->motor_id <= 0 || motor->motor_id > 255) {
            if (error_message != nullptr) {
                *error_message = "Invalid waist motor id for joint " + joint_name;
            }
            return false;
        }
        waist.joint_names[i] = joint_name;
        waist.protocol_motor_ids[i] = static_cast<uint8_t>(motor->motor_id);
    }

    joint_name_to_slot_.clear();
    for (const auto& group_config : group_configs_) {
        for (int i = 0; i < static_cast<int>(group_config.joint_names.size()); ++i) {
            if (!joint_name_to_slot_.emplace(
                    group_config.joint_names[i], MotorSlot{group_config.group, i}).second) {
                if (error_message != nullptr) {
                    *error_message = "Duplicate joint name in motor topology: " +
                        group_config.joint_names[i];
                }
                return false;
            }
        }
    }
    return true;
}

bool MotorTopology::configureFromMotorState(const UnifiedMotorState& motor_info, std::string* error_message)
{
    const bool chassis_enabled = motor_info.hasChassisController();
    for (auto& group_config : group_configs_) {
        if (group_config.group == PhysicalGroup::Chassis && !chassis_enabled) continue;
        std::unordered_set<int> seen_motor_ids;
        for (int i = 0; i < static_cast<int>(group_config.joint_names.size()); ++i) {
            const std::string& joint_name = group_config.joint_names[i];
            const auto* motor_state = motor_info.getMotorState(joint_name);
            if (motor_state == nullptr) {
                if (error_message != nullptr) {
                    *error_message = "Missing motor config for joint " + joint_name;
                }
                return false;
            }

            if (motor_state->motor_id <= 0 || motor_state->motor_id > 255) {
                if (error_message != nullptr) {
                    *error_message =
                        "Invalid motor id " + std::to_string(motor_state->motor_id) + " for joint " + joint_name;
                }
                return false;
            }

            if (!seen_motor_ids.insert(motor_state->motor_id).second) {
                if (error_message != nullptr) {
                    *error_message = "Duplicate motor id " + std::to_string(motor_state->motor_id) +
                                     " inside one physical group for joint " + joint_name;
                }
                return false;
            }

            group_config.protocol_motor_ids[i] = static_cast<uint8_t>(motor_state->motor_id);
        }
    }

    chassis_enabled_ = chassis_enabled;
    return true;
}

const std::array<PhysicalGroup, 5>& MotorTopology::statePublishOrder() const
{
    return state_publish_order_;
}

const std::array<PhysicalGroup, 5>& MotorTopology::commandOrder() const
{
    return command_order_;
}

bool MotorTopology::isCommandable(PhysicalGroup group) const
{
    if (group == PhysicalGroup::Chassis && !chassis_enabled_) return false;
    return std::find(command_order_.begin(), command_order_.end(), group) != command_order_.end();
}

const MotorTopology::GroupConfig& MotorTopology::config(PhysicalGroup group) const
{
    return group_configs_.at(toIndex(group));
}
