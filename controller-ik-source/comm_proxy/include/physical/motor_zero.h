#pragma once

#include "physical/spi_message.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

enum class MotorZeroStatus {
    Pending, InFlight, Continue, NeedsFeedback, Acknowledged, Rejected, Unconfirmed, Canceled
};
enum class MotorZeroFamily { Encos, DaMiao, DaYan, TaiHu };

// A sequence of one-shot transactions. Only the SPI worker changes protocol
// state; publishing status releases that state to the Action timer. Each step
// yields to normal body frames. No write is retried automatically.
struct MotorZeroTransaction {
    MotorZeroTransaction(uint8_t can, uint16_t motor, MotorZeroFamily type = MotorZeroFamily::Encos,
                         double resolution = 0)
        : can_index(can), motor_id(motor), family(type), counts_per_turn(resolution) {}
    const uint8_t can_index;
    const uint16_t motor_id;
    const MotorZeroFamily family;
    const double counts_per_turn;
    std::atomic<MotorZeroStatus> status{MotorZeroStatus::Pending};
    std::atomic<bool> write_attempted{false};
    std::chrono::steady_clock::time_point completed_at{};
    unsigned phase = 0;
    int32_t offset = 0;
    static constexpr double position_tolerance = 0.01; // physical motor radians

    void cancelPending() {
        auto expected = MotorZeroStatus::Pending;
        status.compare_exchange_strong(expected, MotorZeroStatus::Canceled);
    }
    bool isWriteStep() const { return family != MotorZeroFamily::TaiHu || phase == 2; }
    SpiRawCanFrame request() const {
        if (family == MotorZeroFamily::Encos)
            return {can_index, 0x7FF, 4,
                    {static_cast<uint8_t>(motor_id >> 8), static_cast<uint8_t>(motor_id), 0, 3}};
        if (family == MotorZeroFamily::DaMiao)
            return {can_index, motor_id, 8, {255,255,255,255,255,255,255,254}};
        if (family == MotorZeroFamily::DaYan)
            return {can_index, motor_id, 8, {0,0x1A,0x4B,0,0,0xFF,0,0}};
        SpiRawCanFrame frame{can_index, motor_id, 1, {}};
        frame.can_data[0] = phase == 0 || phase == 3 ? 0x54 : phase == 2 ? 0x53 : 0x08;
        if (phase == 2) {
            frame.dlc = 5;
            const auto value = static_cast<uint32_t>(offset);
            for (unsigned i = 0; i < 4; ++i) frame.can_data[i+1] = value >> (8*i);
        }
        return frame;
    }
    bool isSendReceipt(const SpiRawCanFrame& reply, uint8_t command) const {
        // MCU-only receipt, never a motor ACK: reserved DLC 0 + "ZERO" + opcode.
        return reply.can_id == motor_id && reply.dlc == 0 &&
            reply.can_data[0] == 'Z' && reply.can_data[1] == 'E' &&
            reply.can_data[2] == 'R' && reply.can_data[3] == 'O' && reply.can_data[4] == command;
    }
    MotorZeroStatus classify(const SpiRawCanFrame& reply) {
        if (reply.can_index != can_index) return MotorZeroStatus::Unconfirmed;
        if (family == MotorZeroFamily::Encos) {
            if (reply.can_id != 0x7FF || reply.dlc != 4 ||
                reply.can_data[0] != static_cast<uint8_t>(motor_id >> 8) ||
                reply.can_data[1] != static_cast<uint8_t>(motor_id) || reply.can_data[2] != 1)
                return MotorZeroStatus::Unconfirmed;
            if (reply.can_data[3] == 3) return MotorZeroStatus::Acknowledged;
            if (reply.can_data[3] == 0) return MotorZeroStatus::Rejected;
            return MotorZeroStatus::Unconfirmed;
        }
        if (family == MotorZeroFamily::DaMiao)
            return isSendReceipt(reply, 0xFE) ? MotorZeroStatus::NeedsFeedback : MotorZeroStatus::Unconfirmed;
        if (family == MotorZeroFamily::DaYan) {
            const auto sent = request();
            if (reply.can_id != motor_id + 0x100 || reply.dlc != 8 || reply.can_data[1] != 0x1B)
                return MotorZeroStatus::Unconfirmed;
            for (unsigned i = 0; i < 8; ++i)
                if (i != 1 && reply.can_data[i] != sent.can_data[i]) return MotorZeroStatus::Unconfirmed;
            return MotorZeroStatus::Acknowledged;
        }
        if (phase == 2) {
            if (!isSendReceipt(reply, 0x53)) return MotorZeroStatus::Unconfirmed;
        } else {
            if (reply.can_id != motor_id || reply.dlc != 5 || reply.can_data[0] != request().can_data[0])
                return MotorZeroStatus::Unconfirmed;
            uint32_t raw = 0;
            for (unsigned i = 0; i < 4; ++i) raw |= uint32_t(reply.can_data[i+1]) << (8*i);
            int32_t value;
            std::memcpy(&value, &raw, sizeof(value));
            if (phase == 0) offset = value;
            if (phase == 1) {
                const int64_t sum = int64_t(offset) + value;
                if (sum < std::numeric_limits<int32_t>::min() || sum > std::numeric_limits<int32_t>::max())
                    return MotorZeroStatus::Rejected;
                offset = static_cast<int32_t>(sum);
            }
            if (phase == 3 && value != offset) return MotorZeroStatus::Unconfirmed;
            if (phase == 4) {
                if (!std::isfinite(counts_per_turn) || counts_per_turn <= 0 ||
                    std::abs(double(value)) * 6.283185307179586 / counts_per_turn > position_tolerance)
                    return MotorZeroStatus::Unconfirmed;
                return MotorZeroStatus::Acknowledged;
            }
        }
        ++phase;
        return MotorZeroStatus::Continue;
    }
};
