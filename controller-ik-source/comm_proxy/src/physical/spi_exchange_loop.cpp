#define MORPHILOG_MODULE "spi_exchange_loop"

#include "physical/spi_exchange_loop.h"

#include <cstring>
#include <exception>
#include <thread>

#include <morphilog.h>

namespace {

constexpr auto kBodySpiRoundTripDiscardThreshold = std::chrono::milliseconds(20);
constexpr auto kRawCanReplyDelay = std::chrono::milliseconds(12);
constexpr auto kEncosZeroReplyTimeout = std::chrono::milliseconds(750);
constexpr auto kEncosZeroPollInterval = std::chrono::milliseconds(20);
constexpr auto kNopPrepareDelay = std::chrono::milliseconds(2);
constexpr uint32_t kSpiTransferTimeoutMs = 10U;

uint8_t* payloadBytes(SPIMessage& msg)
{
    return reinterpret_cast<uint8_t*>(&msg);
}

const uint8_t* payloadBytes(const SPIMessage& msg)
{
    return reinterpret_cast<const uint8_t*>(&msg);
}

const uint8_t* payloadBytes(const SPIReplyMessage& msg)
{
    return reinterpret_cast<const uint8_t*>(&msg);
}

bool isRawCanCommand(const SPIMessage& msg)
{
    return payloadBytes(msg)[0] == SPI_RAW_CAN_CMD;
}

bool isMotorDebugCommand(const SPIMessage& msg)
{
    return payloadBytes(msg)[0] == SPI_MOTOR_DEBUG_CMD;
}

bool isTransferFailure(SPIFrameStatus status)
{
    return status == SPIFrameStatus::IoError || status == SPIFrameStatus::ShortTransfer;
}

SPIMessage buildRawCanSpiMessage(uint8_t msg_index, const SpiRawCanFrame& frame)
{
    SPIMessage msg = {};
    SpiRawCanPayload payload = {};
    payload.command = SPI_RAW_CAN_CMD;
    payload.can_index = frame.can_index;
    payload.can_id = frame.can_id;
    payload.dlc = frame.dlc;
    std::memcpy(payload.can_data, frame.can_data.data(), frame.can_data.size());
    std::memcpy(payloadBytes(msg), &payload, sizeof(payload));
    msg.msg_index = msg_index;
    return msg;
}

SPIMessage buildNopSpiMessage(uint8_t msg_index)
{
    SPIMessage msg = {};
    payloadBytes(msg)[0] = SPI_NOP_CMD;
    msg.msg_index = msg_index;
    return msg;
}

SPIMessage buildMotorDebugSpiMessage(uint8_t msg_index, const MotorDebugState& state)
{
    SPIMessage msg = {};
    SpiMotorDebugPayload payload = {};
    payload.command = SPI_MOTOR_DEBUG_CMD;
    payload.mode = static_cast<uint8_t>(state.mode);
    payload.suppressed_groups = state.suppressed_groups;
    std::memcpy(payloadBytes(msg), &payload, sizeof(payload));
    msg.msg_index = msg_index;
    return msg;
}

bool decodeRawCanReply(const SPIReplyMessage& reply, SpiRawCanFrame& frame)
{
    SpiRawCanPayload payload = {};
    std::memcpy(&payload, payloadBytes(reply), sizeof(payload));
    if (payload.command == 0U) {
        LOG_WARN("RAW CAN reply not available");
        return false;
    }
    if (payload.command != SPI_RAW_CAN_CMD) {
        LOG_WARN("Invalid RAW CAN reply command: got=0x%02X expected=0x%02X",
                 static_cast<unsigned int>(payload.command),
                 static_cast<unsigned int>(SPI_RAW_CAN_CMD));
        return false;
    }
    if (payload.dlc > SPI_CAN_DATA_LEN) {
        LOG_WARN("Invalid RAW CAN reply dlc: got=%u max=%u",
                 static_cast<unsigned int>(payload.dlc),
                 static_cast<unsigned int>(SPI_CAN_DATA_LEN));
        return false;
    }
    if (payload.can_id > SPI_STD_CAN_ID_MAX) {
        LOG_WARN("Invalid RAW CAN reply can_id: got=0x%X max=0x%X",
                 static_cast<unsigned int>(payload.can_id),
                 static_cast<unsigned int>(SPI_STD_CAN_ID_MAX));
        return false;
    }

    frame.can_index = payload.can_index;
    frame.can_id = payload.can_id;
    frame.dlc = payload.dlc;
    std::memcpy(frame.can_data.data(), payload.can_data, frame.can_data.size());
    return true;
}

}  // namespace

SpiExchangeLoop::SpiExchangeLoop(
    ThreadSPIQueue& spi_queue,
    SpiFrameBuilder& frame_builder,
    SpiFeedbackProcessor& feedback_processor,
    std::chrono::milliseconds body_err_bad_sof_timeout)
    : spi_queue_(spi_queue),
      frame_builder_(frame_builder),
      feedback_processor_(feedback_processor),
      body_err_bad_sof_timeout_(body_err_bad_sof_timeout)
{}

void SpiExchangeLoop::requestPeriodicSend()
{
    requestSend("body_timer_periodic", true);
}

void SpiExchangeLoop::requestImmediateSend()
{
    requestSend("body_cmd_immediate", false);
}

bool SpiExchangeLoop::requestRawCanSend(const SpiRawCanFrame& frame)
{
    SPIMessage raw_can_msg = {};
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (spi_frame_in_flight_.load() || pending_motor_zero_ || active_motor_zero_) {
            return false;
        }

        spi_frame_in_flight_.store(true);
        raw_can_msg = buildRawCanSpiMessage(pkt_idx_++, frame);
    }

    enqueuePreparedSpiFrame(raw_can_msg, "raw_can_topic");
    return true;
}

std::shared_ptr<MotorZeroTransaction> SpiExchangeLoop::requestMotorZero(
    uint8_t can_index, uint16_t motor_id, MotorZeroFamily family, double resolution)
{
    auto transaction = std::make_shared<MotorZeroTransaction>(can_index, motor_id, family, resolution);
    return continueMotorZero(transaction) ? transaction : nullptr;
}

bool SpiExchangeLoop::continueMotorZero(const std::shared_ptr<MotorZeroTransaction>& transaction)
{
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (pending_motor_zero_ || active_motor_zero_) return false;
        transaction->status.store(MotorZeroStatus::Pending);
        pending_motor_zero_ = transaction;
        spi_send_pending_.store(true);
    }
    flushPendingSend();
    return true;
}

bool SpiExchangeLoop::requestMotorDebugState(const MotorDebugState& state)
{
    SPIMessage debug_msg = {};
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (spi_frame_in_flight_.load()) {
            if (pending_motor_debug_states_.size() >= 5U) {
                return false;
            }
            pending_motor_debug_states_.push_back(state);
            return true;
        }

        spi_frame_in_flight_.store(true);
        spi_send_pending_.store(false);
        debug_msg = buildMotorDebugSpiMessage(pkt_idx_++, state);
    }

    enqueuePreparedSpiFrame(debug_msg, "motor_debug_topic");
    return true;
}

void SpiExchangeLoop::requestSend(const char* source, bool count_periodic_tick)
{
    if (count_periodic_tick) {
        ++body_spi_tick_count_;
    }

    SPIMessage spi_msg = {};
    bool send_now = false;
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        send_now = prepareLatestSpiFrameLocked(spi_msg);
    }

    if (!send_now) {
        if (count_periodic_tick) {
            ++body_spi_defer_count_;
        }
        return;
    }

    enqueuePreparedSpiFrame(spi_msg, source);
}

void SpiExchangeLoop::run(
    SPIBus& spi_bus,
    std::atomic<bool>& running,
    FeedbackCallback feedback_cb,
    RawCanReplyCallback raw_can_reply_cb)
{
    while (running) {
        SPIMessage spi_cmd = {};
        int unique_id = 0;
        bool publish_feedback = false;
        if (!spi_queue_.pop_wait(spi_cmd, unique_id)) continue;
        (void)unique_id;

        std::shared_ptr<MotorZeroTransaction> zero;
        auto zero_status = MotorZeroStatus::Unconfirmed;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            zero = active_motor_zero_;
        }
        if (zero && !isRawCanCommand(spi_cmd)) zero_status = MotorZeroStatus::InFlight;
        try {
            std::lock_guard<std::mutex> transfer_lock(transfer_mutex_);
            if (isRawCanCommand(spi_cmd)) {
                auto expected = MotorZeroStatus::Pending;
                if (!zero || zero->status.compare_exchange_strong(expected, MotorZeroStatus::InFlight)) {
                    if (zero && zero->isWriteStep()) zero->write_attempted.store(true);
                    if (zero && zero->family == MotorZeroFamily::Encos) {
                        // Send the irreversible write once. Subsequent queue turns
                        // send body frames and query the cached ACK with NOP only.
                        SPIReplyMessage discarded{};
                        const auto status = spi_bus.syncSpiFrame(spi_cmd, discarded, kSpiTransferTimeoutMs);
                        const auto now = std::chrono::steady_clock::now();
                        zero_reply_deadline_ = now + kEncosZeroReplyTimeout;
                        next_zero_poll_ = now;
                        discard_next_body_reply_ = true;
                        zero_status = isTransferFailure(status) ? MotorZeroStatus::Unconfirmed
                                                               : MotorZeroStatus::InFlight;
                    } else {
                        const auto reply = processRawCanFrame(spi_bus, spi_cmd);
                        if (zero) zero_status = reply ? zero->classify(*reply) : MotorZeroStatus::Unconfirmed;
                        if (reply && raw_can_reply_cb) raw_can_reply_cb(*reply);
                    }
                } else zero_status = expected;
            } else if (isMotorDebugCommand(spi_cmd)) {
                processMotorDebugFrame(spi_bus, spi_cmd);
            } else {
                if (operation_arbitration_.load()) {
                    // A queued frame is only a wake-up when runtime mode control is
                    // enabled. Re-resolve after any mode/expiry/stop barrier.
                    spi_cmd = frame_builder_.build(spi_cmd.msg_index, std::chrono::steady_clock::now());
                }
                const bool modes_ok = !operation_arbitration_.load() || synchronizeDamiaoModes(spi_bus, spi_cmd);
                SPIReplyMessage spi_feedback = {};
                const auto transfer_start = std::chrono::steady_clock::now();
                const SPIFrameStatus frame_status = spi_bus.syncSpiFrame(spi_cmd, spi_feedback, kSpiTransferTimeoutMs);
                const auto round_trip = std::chrono::steady_clock::now() - transfer_start;
                ++operation_transfer_count_;
                // Full-duplex RX describes the preceding frame. A stale or
                // invalid reply does not mean the current control write failed.
                // DaMiao still requires its separate mode-configuration ACK.
                operation_transfer_ok_ = modes_ok && !isTransferFailure(frame_status);
                if (!operation_transfer_ok_) {
                    operation_failed_transfer_count_ = operation_transfer_count_;
                    if (operation_arbitration_.load() && !operation_policy_pending_)
                        frame_builder_.stopMotorOperations("SPI_TRANSFER_FAILED");
                }
                if (frame_status == SPIFrameStatus::Ok) {
                    resetBadSofFrameTracking();
                    if (round_trip > kBodySpiRoundTripDiscardThreshold) {
                        const auto elapsed_ms =
                            std::chrono::duration_cast<std::chrono::milliseconds>(round_trip).count();
                        LOG_WARN("Drop SPI reply due to round-trip overtime: index=%u elapsed_ms=%lld",
                                 static_cast<unsigned int>(spi_cmd.msg_index),
                                 static_cast<long long>(elapsed_ms));
                    } else if (!discard_next_body_reply_ && payloadBytes(spi_feedback)[0] != SPI_RAW_CAN_CMD) {
                        feedback_processor_.processReply(spi_feedback);
                        publish_feedback = true;
                    }
                } else if (frame_status == SPIFrameStatus::InvalidSof) {
                    trackBadSofFrame();
                } else {
                    resetBadSofFrameTracking();
                    LOG_WARN("SPI communication issue: index=%u status=%s",
                             static_cast<unsigned int>(spi_cmd.msg_index),
                             spiFrameStatusName(frame_status));
                }
                discard_next_body_reply_ = false;
                if (zero && zero->family == MotorZeroFamily::Encos) {
                    if (std::chrono::steady_clock::now() >= zero_reply_deadline_) {
                        zero_status = MotorZeroStatus::Unconfirmed;
                    } else if (std::chrono::steady_clock::now() >= next_zero_poll_) {
                        zero_status = pollEncosZero(spi_bus, *zero, publish_feedback, raw_can_reply_cb);
                        next_zero_poll_ = std::chrono::steady_clock::now() + kEncosZeroPollInterval;
                    }
                }
            }
        } catch (const std::exception& e) {
            if (zero) zero_status = MotorZeroStatus::Unconfirmed;
            if (operation_arbitration_.load()) {
                std::lock_guard<std::mutex> lock(transfer_mutex_);
                ++operation_transfer_count_;
                operation_transfer_ok_ = false;
                operation_failed_transfer_count_ = operation_transfer_count_;
                if (!operation_policy_pending_)
                    frame_builder_.stopMotorOperations("SPI_TRANSFER_FAILED");
            }
            LOG_ERROR("Motor processing exception: %s", e.what());
        }

        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            if (zero && zero_status != MotorZeroStatus::InFlight) {
                active_motor_zero_.reset();
                zero->completed_at = std::chrono::steady_clock::now();
                zero->status.store(zero_status);
            }
            spi_frame_in_flight_.store(false);
        }
        flushPendingSend();
        if (publish_feedback && feedback_cb) {
            feedback_cb();
        }
    }
}

MotorZeroStatus SpiExchangeLoop::pollEncosZero(SPIBus& bus, MotorZeroTransaction& zero,
    bool& publish_feedback, const RawCanReplyCallback& reply_cb)
{
    // Full duplex: the first NOP reads the preceding body frame; the second
    // reads the first NOP's reply. MCU retains the ACK across reads until expiry.
    for (unsigned i = 0; i < 2; ++i) {
        std::this_thread::sleep_for(kNopPrepareDelay);
        SPIReplyMessage feedback{};
        const auto transfer_start = std::chrono::steady_clock::now();
        const auto status = bus.syncSpiFrame(buildNopSpiMessage(pkt_idx_++), feedback, kSpiTransferTimeoutMs);
        discard_next_body_reply_ = true;
        if (isTransferFailure(status)) return MotorZeroStatus::Unconfirmed;
        if (std::chrono::steady_clock::now() >= zero_reply_deadline_) return MotorZeroStatus::Unconfirmed;
        if (status != SPIFrameStatus::Ok) continue;
        if (payloadBytes(feedback)[0] == SPI_RAW_CAN_CMD) {
            SpiRawCanFrame reply{};
            if (decodeRawCanReply(feedback, reply)) {
                const auto classified = zero.classify(reply);
                if (classified == MotorZeroStatus::Acknowledged || classified == MotorZeroStatus::Rejected) {
                    if (reply_cb) reply_cb(reply);
                    return classified;
                }
            }
        } else if (i == 0 && std::chrono::steady_clock::now() - transfer_start <= kBodySpiRoundTripDiscardThreshold) {
            feedback_processor_.processReply(feedback);
            publish_feedback = true;
        }
    }
    return MotorZeroStatus::InFlight;
}

void SpiExchangeLoop::enableMotorOperationArbitration()
{
    operation_arbitration_.store(true);
}

uint64_t SpiExchangeLoop::synchronizeMotorOperation(const std::function<void()>& operation,
    std::optional<bool> policy_pending)
{
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    operation();
    if (policy_pending) operation_policy_pending_ = *policy_pending;
    return operation_transfer_count_;
}

bool SpiExchangeLoop::motorOperationTransferFailedSince(uint64_t baseline) const
{
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    return operation_failed_transfer_count_ > baseline;
}

std::pair<uint64_t, bool> SpiExchangeLoop::motorOperationTransferState() const
{
    std::lock_guard<std::mutex> lock(transfer_mutex_);
    return {operation_transfer_count_, operation_transfer_ok_};
}

void SpiExchangeLoop::resetSpiCounters()
{
    body_spi_tick_count_ = 0;
    body_spi_defer_count_ = 0;
}

void SpiExchangeLoop::flushPendingSend()
{
    if (spi_frame_in_flight_.load()) {
        return;
    }

    SPIMessage spi_msg = {};
    const char* source = "pending_update";
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (spi_frame_in_flight_.load()) {
            return;
        }
        if (!pending_motor_debug_states_.empty()) {
            spi_frame_in_flight_.store(true);
            spi_msg = buildMotorDebugSpiMessage(pkt_idx_++, pending_motor_debug_states_.front());
            pending_motor_debug_states_.pop_front();
            source = "pending_motor_debug";
        } else {
            if (!pending_motor_zero_ && !spi_send_pending_.load()) return;
            if (!prepareLatestSpiFrameLocked(spi_msg)) return;
        }
    }

    enqueuePreparedSpiFrame(spi_msg, source);
}

bool SpiExchangeLoop::prepareLatestSpiFrameLocked(SPIMessage& spi_msg)
{
    if (spi_frame_in_flight_.load()) {
        spi_send_pending_.store(true);
        return false;
    }

    spi_frame_in_flight_.store(true);
    if (!pending_motor_debug_states_.empty()) {
        spi_msg = buildMotorDebugSpiMessage(pkt_idx_++, pending_motor_debug_states_.front());
        pending_motor_debug_states_.pop_front();
        spi_send_pending_.store(true);
        return true;
    }
    if (pending_motor_zero_) {
        active_motor_zero_ = std::move(pending_motor_zero_);
        spi_msg = buildRawCanSpiMessage(pkt_idx_++, active_motor_zero_->request());
        spi_send_pending_.store(true); // Resume the latest body frame after the transaction.
        return true;
    }
    spi_send_pending_.store(false);
    spi_msg = frame_builder_.build(pkt_idx_++, std::chrono::steady_clock::now());
    return true;
}

void SpiExchangeLoop::enqueuePreparedSpiFrame(const SPIMessage& spi_msg, const char* source)
{
    spi_queue_.push(spi_msg, 0);
    (void)source;
}

bool SpiExchangeLoop::synchronizeDamiaoModes(SPIBus& bus, SPIMessage& frame)
{
    const auto desired = frame_builder_.damiaoModesForFrame(frame);
    DamiaoModeConfigPayload changed{};
    changed.command = SPI_DAMIAO_MODE_CONFIG_CMD;
    changed.format_version = SPI_DAMIAO_MODE_CONFIG_VERSION;
    for (unsigned i = 0; i < desired.count; ++i) {
        const auto& entry = desired.entries[i];
        const auto previous = damiao_modes_.find({entry.can_id, entry.motor_id});
        if (previous == damiao_modes_.end() || previous->second != entry.mode_id)
            changed.entries[changed.count++] = entry;
    }
    if (!changed.count) return true;
    const auto status = bus.configureDamiaoModes(changed, kSpiTransferTimeoutMs);
    bus.discardPendingReplyTracking();
    if (status != SPIFrameStatus::Ok) {
        // MCU may have accepted an unacknowledged request. Force a fresh sync
        // before sending any subsequent control frame for these addresses.
        for (unsigned i = 0; i < changed.count; ++i) {
            const auto& entry = changed.entries[i];
            damiao_modes_.erase({entry.can_id, entry.motor_id});
            const auto query = [&](auto& group) {
                if (group.can_id != entry.can_id) return;
                for (auto& motor : group.motors)
                    if (motor.motor_id == entry.motor_id) motor.mode_id = static_cast<uint8_t>(ControlMode::QUERY);
            };
            query(frame.motor_left); query(frame.motor_right); query(frame.motor_chassis);
            query(frame.motor_head); query(frame.motor_waist);
        }
        return false;
    }
    for (unsigned i = 0; i < changed.count; ++i) {
        const auto& entry = changed.entries[i];
        damiao_modes_[{entry.can_id, entry.motor_id}] = entry.mode_id;
    }
    return true;
}

std::optional<SpiRawCanFrame> SpiExchangeLoop::processRawCanFrame(
    SPIBus& spi_bus,
    const SPIMessage& raw_can_msg)
{
    SPIReplyMessage discarded_reply = {};
    const SPIFrameStatus send_status = spi_bus.syncSpiFrame(raw_can_msg, discarded_reply, kSpiTransferTimeoutMs);
    if (isTransferFailure(send_status)) {
        resetBadSofFrameTracking();
        LOG_WARN("RAW CAN SPI send failed: index=%u status=%s",
                 static_cast<unsigned int>(raw_can_msg.msg_index),
                 spiFrameStatusName(send_status));
        return std::nullopt;
    }
    if (send_status != SPIFrameStatus::Ok && send_status != SPIFrameStatus::NoPendingReply) {
        LOG_WARN("RAW CAN ignored previous SPI reply issue: index=%u status=%s",
                 static_cast<unsigned int>(raw_can_msg.msg_index),
                 spiFrameStatusName(send_status));
    }

    std::this_thread::sleep_for(kRawCanReplyDelay);

    SPIReplyMessage raw_can_reply = {};
    const SPIMessage nop_msg = buildNopSpiMessage(pkt_idx_++);
    const SPIFrameStatus reply_status = spi_bus.syncSpiFrame(nop_msg, raw_can_reply, kSpiTransferTimeoutMs);
    spi_bus.discardPendingReplyTracking();
    if (reply_status != SPIFrameStatus::Ok) {
        resetBadSofFrameTracking();
        LOG_WARN("RAW CAN reply read failed: raw_index=%u nop_index=%u status=%s",
                 static_cast<unsigned int>(raw_can_msg.msg_index),
                 static_cast<unsigned int>(nop_msg.msg_index),
                 spiFrameStatusName(reply_status));
        return std::nullopt;
    }

    SpiRawCanFrame reply = {};
    if (!decodeRawCanReply(raw_can_reply, reply)) {
        resetBadSofFrameTracking();
        return std::nullopt;
    }

    resetBadSofFrameTracking();
    return reply;
}

void SpiExchangeLoop::processMotorDebugFrame(SPIBus& spi_bus, const SPIMessage& debug_msg)
{
    SPIReplyMessage discarded_reply = {};
    const SPIFrameStatus status = spi_bus.syncSpiFrame(debug_msg, discarded_reply, kSpiTransferTimeoutMs);
    spi_bus.discardPendingReplyTracking();
    if (isTransferFailure(status)) {
        resetBadSofFrameTracking();
        LOG_WARN("Motor debug SPI send failed: index=%u status=%s",
                 static_cast<unsigned int>(debug_msg.msg_index),
                 spiFrameStatusName(status));
        return;
    }

    if (status != SPIFrameStatus::Ok && status != SPIFrameStatus::NoPendingReply) {
        LOG_WARN("Motor debug ignored previous SPI reply issue: index=%u status=%s",
                 static_cast<unsigned int>(debug_msg.msg_index),
                 spiFrameStatusName(status));
    }
    resetBadSofFrameTracking();
}

void SpiExchangeLoop::trackBadSofFrame()
{
    const auto now = std::chrono::steady_clock::now();
    if (!bad_sof_window_active_) {
        bad_sof_window_active_ = true;
        bad_sof_alarm_emitted_ = false;
        bad_sof_window_start_ = now;
        return;
    }

    if (!bad_sof_alarm_emitted_ && now - bad_sof_window_start_ >= body_err_bad_sof_timeout_) {
        body_err_active_.store(true);
        bad_sof_alarm_emitted_ = true;
    }
}

void SpiExchangeLoop::resetBadSofFrameTracking()
{
    body_err_active_.store(false);
    bad_sof_window_active_ = false;
    bad_sof_alarm_emitted_ = false;
}
