#pragma once

#include "data/motor_topology.h"
#include "data/unified_motor_state.h"
#include "physical/spi_message.h"

#include <string>

bool buildDamiaoModeConfigPayload(
    const MotorTopology& topology,
    const UnifiedMotorState& motor_info,
    DamiaoModeConfigPayload& payload,
    std::string* error = nullptr);
