#pragma once

#include <mutex>
#include <map>

#include "physical/spi_bus.h"
#include "physical/motor_zero.h"
#include "physical/spi_feedback_processor.h"
#include "physical/spi_frame_builder.h"
#include "physical/thread_spi_queue.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>

class SpiExchangeLoop
{
public:
    using FeedbackCallback = std::function<void()>;
    using RawCanReplyCallback = std::function<void(const SpiRawCanFrame&)>;

    SpiExchangeLoop(
        ThreadSPIQueue& spi_queue,
        SpiFrameBuilder& frame_builder,
        SpiFeedbackProcessor& feedback_processor,
        std::chrono::milliseconds body_err_bad_sof_timeout);

    void requestPeriodicSend();
    void requestImmediateSend();
    bool requestRawCanSend(const SpiRawCanFrame& frame);
    std::shared_ptr<MotorZeroTransaction> requestMotorZero(uint8_t can_index, uint16_t motor_id,
        MotorZeroFamily family = MotorZeroFamily::Encos, double resolution = 0);
    bool continueMotorZero(const std::shared_ptr<MotorZeroTransaction>& transaction);
    bool requestMotorDebugState(const MotorDebugState& state);
    void flushPendingSend();
    // Excludes the actual transfer, not just queue preparation. Callers must
    // request a send after leaving this callback to preserve lock ordering.
    // Pending policy failures are rolled back by the Action, not the generic stop path.
    uint64_t synchronizeMotorOperation(const std::function<void()>& operation,
        std::optional<bool> policy_pending = std::nullopt);
    bool motorOperationTransferFailedSince(uint64_t baseline) const;
    std::pair<uint64_t, bool> motorOperationTransferState() const;
    void enableMotorOperationArbitration();
    void run(
        SPIBus& spi_bus,
        std::atomic<bool>& running,
        FeedbackCallback feedback_cb,
        RawCanReplyCallback raw_can_reply_cb);

    uint64_t bodySpiTickCount() const { return body_spi_tick_count_; }
    uint64_t bodySpiDeferCount() const { return body_spi_defer_count_; }
    bool isFrameInFlight() const { return spi_frame_in_flight_.load(); }
    bool bodyErrActive() const { return body_err_active_.load(); }
    void resetSpiCounters();

private:
    void requestSend(const char* source, bool count_periodic_tick);
    bool prepareLatestSpiFrameLocked(SPIMessage& spi_msg);
    void enqueuePreparedSpiFrame(const SPIMessage& spi_msg, const char* source);
    std::optional<SpiRawCanFrame> processRawCanFrame(SPIBus& spi_bus, const SPIMessage& raw_can_msg);
    MotorZeroStatus pollEncosZero(SPIBus& bus, MotorZeroTransaction& zero,
        bool& publish_feedback, const RawCanReplyCallback& reply_cb);
    bool synchronizeDamiaoModes(SPIBus& bus, SPIMessage& frame);
    void processMotorDebugFrame(SPIBus& spi_bus, const SPIMessage& debug_msg);
    void trackBadSofFrame();
    void resetBadSofFrameTracking();

    ThreadSPIQueue& spi_queue_;
    SpiFrameBuilder& frame_builder_;
    SpiFeedbackProcessor& feedback_processor_;
    std::chrono::milliseconds body_err_bad_sof_timeout_;

    mutable std::mutex frame_mutex_;
    mutable std::mutex transfer_mutex_;
    std::atomic<bool> operation_arbitration_{false};
    std::map<std::pair<uint8_t, uint8_t>, uint8_t> damiao_modes_;
    bool operation_policy_pending_ = false;
    uint64_t operation_failed_transfer_count_ = 0;
    uint64_t operation_transfer_count_ = 0;
    bool operation_transfer_ok_ = false;
    std::atomic<uint8_t> pkt_idx_{0};
    std::atomic<bool> spi_frame_in_flight_{false};
    std::atomic<bool> spi_send_pending_{false};
    std::atomic<bool> body_err_active_{false};
    bool bad_sof_window_active_ = false;
    bool bad_sof_alarm_emitted_ = false;
    std::deque<MotorDebugState> pending_motor_debug_states_;
    std::shared_ptr<MotorZeroTransaction> pending_motor_zero_;
    std::shared_ptr<MotorZeroTransaction> active_motor_zero_;
    // SPI worker only: the ticket remains reserved while body frames continue.
    std::chrono::steady_clock::time_point zero_reply_deadline_{};
    std::chrono::steady_clock::time_point next_zero_poll_{};
    bool discard_next_body_reply_ = false;
    std::chrono::steady_clock::time_point bad_sof_window_start_{};
    uint64_t body_spi_tick_count_ = 0;
    uint64_t body_spi_defer_count_ = 0;
};
