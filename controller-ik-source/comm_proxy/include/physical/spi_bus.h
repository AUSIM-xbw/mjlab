/**
 * @file spi_bus.h
 * @brief SPI bus interface
 */

#ifndef SPI_BUS_H
#define SPI_BUS_H

#include "physical/spi_message.h"
#include <cstdint>
#include <string>

enum class SPIFrameStatus : uint8_t {
    Ok = 0,
    NoPendingReply,
    InvalidSof,
    InvalidReplyType,
    InvalidPayloadLength,
    SeqMismatch,
    CrcMismatch,
    IoError,
    ShortTransfer,
};

const char* spiFrameStatusName(SPIFrameStatus status);

class SPIBus {
public:
    bool init(const std::string& device = "/dev/spidev4.0");
    SPIFrameStatus syncSpiFrame(const SPIMessage& cmd, SPIReplyMessage& feedback, uint32_t timeout_ms = 10);
    SPIFrameStatus readMcuVersion(McuVersionReply& version, uint32_t timeout_ms = 10);
    SPIFrameStatus configureDamiaoModes(
        const DamiaoModeConfigPayload& config,
        uint32_t timeout_ms = 10);
    void discardPendingReplyTracking();
    void close();
    int get_fd() const { return _sockfd; }

private:
    SPIFrameStatus recv_feedback(SPIReplyMessage& msg, uint32_t timeout_ms);

    int _sockfd = -1;
    bool _has_pending_reply = false;
    uint8_t _pending_reply_seq = 0;
};

#endif  // SPI_BUS_H
