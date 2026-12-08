#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

class UnifiedMotorState;

enum class PhysicalGroup : int {
    LeftArm  = 0,
    RightArm = 1,
    Waist    = 2,
    Head     = 3,
    Chassis  = 4,
};

constexpr int toIndex(PhysicalGroup group) { return static_cast<int>(group); }

struct MotorSlot {
    PhysicalGroup group;
    int motor_index;
};

class MotorTopology
{
public:
    static MotorTopology& instance();

    int motorCount(PhysicalGroup group) const;
    int canId(PhysicalGroup group) const;
    uint8_t protocolMotorId(PhysicalGroup group, int index) const;
    const std::string& jointName(PhysicalGroup group, int index) const;
    std::optional<MotorSlot> findByJointName(const std::string& name) const;
    bool configureWaistJointOrder(
        const std::vector<std::string>& waist_joint_names,
        const UnifiedMotorState& motor_info,
        std::string* error_message = nullptr);
    bool configureFromMotorState(const UnifiedMotorState& motor_info, std::string* error_message = nullptr);

    const std::array<PhysicalGroup, 5>& statePublishOrder() const;
    const std::array<PhysicalGroup, 5>& commandOrder() const;

    bool isCommandable(PhysicalGroup group) const;
    // Recognize configured protocol names even when their group is disabled.
    bool isDisabledJoint(const std::string& name) const;

private:
    struct GroupConfig {
        PhysicalGroup group = PhysicalGroup::LeftArm;
        int can_id = 0;
        std::vector<uint8_t> protocol_motor_ids;
        std::vector<std::string> joint_names;
    };

    MotorTopology();

    const GroupConfig& config(PhysicalGroup group) const;

    // Keep the wire slots fixed; an absent controller disables the logical group.
    bool chassis_enabled_ = true;
    std::array<GroupConfig, 5> group_configs_;
    std::array<PhysicalGroup, 5> state_publish_order_;
    std::array<PhysicalGroup, 5> command_order_;
    std::unordered_map<std::string, MotorSlot> joint_name_to_slot_;
};
