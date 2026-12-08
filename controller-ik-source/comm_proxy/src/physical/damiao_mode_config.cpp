#include "physical/damiao_mode_config.h"

#include <cstring>

namespace {

bool isDamiaoControlMode(ControlMode mode)
{
    return mode == ControlMode::PVT ||
           mode == ControlMode::POS ||
           mode == ControlMode::VEL ||
           mode == ControlMode::TOR ||
           mode == ControlMode::MIT;
}

}  // namespace

bool buildDamiaoModeConfigPayload(
    const MotorTopology& topology,
    const UnifiedMotorState& motor_info,
    DamiaoModeConfigPayload& payload,
    std::string* error)
{
    std::memset(&payload, 0, sizeof(payload));
    payload.command = SPI_DAMIAO_MODE_CONFIG_CMD;
    payload.format_version = SPI_DAMIAO_MODE_CONFIG_VERSION;

    for (PhysicalGroup group : topology.commandOrder()) {
        for (int index = 0; index < topology.motorCount(group); ++index) {
            const std::string& joint_name = topology.jointName(group, index);
            const MotorState* motor = motor_info.getMotorState(joint_name);
            if (motor == nullptr) {
                if (error != nullptr) {
                    *error = "Missing motor config for joint " + joint_name;
                }
                return false;
            }
            if (motor->motor_type != "DaMiao") {
                continue;
            }
            if (!isDamiaoControlMode(motor->mode_id)) {
                if (error != nullptr) {
                    *error = "DaMiao joint " + joint_name +
                        " has non-control run_mode '" + motor->run_mode + "'";
                }
                return false;
            }
            if (payload.count >= SPI_DAMIAO_MODE_CONFIG_MAX_ENTRIES) {
                if (error != nullptr) {
                    *error = "Too many DaMiao motors for one SPI mode config frame";
                }
                return false;
            }

            DamiaoModeConfigEntry& entry = payload.entries[payload.count++];
            entry.can_id = static_cast<uint8_t>(topology.canId(group));
            entry.motor_id = topology.protocolMotorId(group, index);
            entry.mode_id = static_cast<uint8_t>(motor->mode_id);
            entry.status = SPI_DAMIAO_MODE_ENTRY_OK;
        }
    }

    return true;
}
