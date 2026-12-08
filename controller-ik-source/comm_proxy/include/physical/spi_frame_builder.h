#pragma once

#include "data/command_cache.h"
#include "data/motor_cache.h"
#include "data/motor_topology.h"
#include "adapter/parallel_mechanism_control_adapter.h"
#include "physical/spi_message.h"

#include <chrono>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

class SpiFrameBuilder
{
public:
    SpiFrameBuilder(
        const MotorTopology& topology,
        const CommandCache& command_cache,
        const MotorCache& motor_cache,
        std::vector<ParallelMechanismControlAdapter*> parallel_adapters);
    SpiFrameBuilder(
        const MotorTopology& topology,
        const CommandCache& command_cache,
        const MotorCache& motor_cache,
        std::vector<ParallelMotorPair> parallel_pairs);

    DamiaoModeConfigPayload damiaoModesForFrame(const SPIMessage& frame) const;
    SPIMessage build(uint8_t msg_index, std::chrono::steady_clock::time_point now) const;
    void stopMotorOperations(const std::string& reason) const { command_cache_.stopMotorOperations(reason); }
    std::optional<ResolvedMotorCommand> lastTransmittedCommand(
        PhysicalGroup group,
        int motor_index) const;

private:
    void fillMotorGroup(MotorCmd* motors, PhysicalGroup group, std::chrono::steady_clock::time_point now) const;

    const MotorTopology& topology_;
    const CommandCache& command_cache_;
    const MotorCache& motor_cache_;
    std::vector<std::unique_ptr<ParallelMechanismControlAdapter>> owned_adapters_;
    std::vector<ParallelMechanismControlAdapter*> parallel_adapters_;
    mutable std::mutex output_mutex_;
    mutable std::array<std::array<ResolvedMotorCommand, 8>, 5> last_output_{};
    mutable std::array<std::array<bool, 8>, 5> last_output_valid_{};
    mutable std::array<std::array<float, 8>, 5> last_velocity_{};
    mutable std::array<std::array<std::chrono::steady_clock::time_point, 8>, 5> last_velocity_time_{};
    mutable std::array<std::array<bool, 8>, 5> last_velocity_valid_{};
};
