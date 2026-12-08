/**
 * @file spi_bus.cpp
 * @brief SPI bus implementation
 */

#define MORPHILOG_MODULE "spi_bus"

#include "physical/spi_bus.h"
#include "log_manager.h"

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <thread>

namespace {

constexpr uint8_t kSpiSofByte0 = 0xAAU;
constexpr uint8_t kSpiSofByte1 = 0x55U;
constexpr uint8_t kSpiTypeLongCmd = 0x01U;
constexpr uint8_t kSpiTypeLongReply = 0x81U;
constexpr uint16_t kSpiWireHeaderSize = 6U;
constexpr uint16_t kSpiWireCrcSize = 2U;
constexpr uint16_t kSpiWirePayloadLenOffset = 3U;
constexpr uint16_t kSpiWireSeqOffset = 5U;
constexpr uint16_t kSpiPayloadSize = static_cast<uint16_t>(sizeof(SPIMessage));
constexpr uint16_t kSpiReplyPayloadSize = static_cast<uint16_t>(sizeof(SPIReplyMessage));
constexpr uint16_t kSpiLongWireFrameSize =
    static_cast<uint16_t>(kSpiWireHeaderSize + kSpiPayloadSize + kSpiWireCrcSize);
constexpr uint32_t kSpiSpeedHz = 10000000U;
constexpr uint16_t kSpiTransferTailDelayUs = 2U;
constexpr uint8_t kMcuVersionQueryMaxAttempts = 3U;
constexpr auto kMcuVersionReplyDelay = std::chrono::milliseconds(5);
constexpr uint8_t kDamiaoModeConfigMaxAttempts = 3U;
constexpr uint8_t kDamiaoModeConfigSeqBase = 0x40U;
constexpr auto kDamiaoModeConfigReplyDelay = std::chrono::milliseconds(5);

static_assert(kSpiPayloadSize == 644U, "unexpected SPI payload size");
static_assert(kSpiReplyPayloadSize == 644U, "unexpected SPI reply payload size");
static_assert(kSpiLongWireFrameSize == 652U, "unexpected SPI wire frame size");

uint16_t read_u16_le(const uint8_t* data)
{
    return static_cast<uint16_t>(data[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(data[1]) << 8U);
}

void write_u16_le(uint8_t* data, uint16_t value)
{
    data[0] = static_cast<uint8_t>(value & 0xFFU);
    data[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
}

uint16_t crc16_ccitt_false(const uint8_t* data, size_t length)
{
    uint16_t crc = 0xFFFFU;

    for (size_t i = 0; i < length; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8U;
        for (uint8_t bit = 0; bit < 8U; ++bit) {
            if ((crc & 0x8000U) != 0U) {
                crc = static_cast<uint16_t>((crc << 1U) ^ 0x1021U);
            } else {
                crc = static_cast<uint16_t>(crc << 1U);
            }
        }
    }

    return crc;
}

void fill_transfer(spi_ioc_transfer& transfer, const uint8_t* tx_buffer, uint8_t* rx_buffer, uint32_t length)
{
    std::memset(&transfer, 0, sizeof(transfer));
    transfer.tx_buf = tx_buffer != nullptr ? reinterpret_cast<__u64>(tx_buffer) : 0;
    transfer.rx_buf = rx_buffer != nullptr ? reinterpret_cast<__u64>(rx_buffer) : 0;
    transfer.len = length;
    transfer.speed_hz = kSpiSpeedHz;
    transfer.delay_usecs = kSpiTransferTailDelayUs;
    transfer.bits_per_word = 8;
    transfer.cs_change = 0;
}

void pack_long_command(const SPIMessage& payload, uint8_t* wire_frame)
{
    wire_frame[0] = kSpiSofByte0;
    wire_frame[1] = kSpiSofByte1;
    wire_frame[2] = kSpiTypeLongCmd;
    write_u16_le(wire_frame + kSpiWirePayloadLenOffset, kSpiPayloadSize);
    wire_frame[kSpiWireSeqOffset] = payload.msg_index;
    std::memcpy(wire_frame + kSpiWireHeaderSize, &payload, sizeof(payload));
    write_u16_le(
        wire_frame + kSpiLongWireFrameSize - kSpiWireCrcSize,
        crc16_ccitt_false(wire_frame, kSpiLongWireFrameSize - kSpiWireCrcSize));
}

SPIFrameStatus unpack_long_reply(const uint8_t* wire_frame, size_t length, uint8_t expected_seq, SPIReplyMessage& payload)
{
    if (length != kSpiLongWireFrameSize) {
        LOG_WARN("Invalid SPI reply length: actual=%zu expected=%u",
                 length,
                 static_cast<unsigned int>(kSpiLongWireFrameSize));
        return SPIFrameStatus::ShortTransfer;
    }

    if ((wire_frame[0] != kSpiSofByte0) || (wire_frame[1] != kSpiSofByte1)) {
        LOG_WARN("Invalid SPI reply SOF: got=0x%02X 0x%02X",
                 static_cast<unsigned int>(wire_frame[0]),
                 static_cast<unsigned int>(wire_frame[1]));
        return SPIFrameStatus::InvalidSof;
    }

    if (wire_frame[2] != kSpiTypeLongReply) {
        LOG_WARN("Invalid SPI reply type: got=0x%02X expected=0x%02X",
                 static_cast<unsigned int>(wire_frame[2]),
                 static_cast<unsigned int>(kSpiTypeLongReply));
        return SPIFrameStatus::InvalidReplyType;
    }

    const uint16_t payload_len = read_u16_le(wire_frame + kSpiWirePayloadLenOffset);
    if (payload_len != kSpiReplyPayloadSize) {
        LOG_WARN("Invalid SPI reply payload length: got=%u expected=%u",
                 static_cast<unsigned int>(payload_len),
                 static_cast<unsigned int>(kSpiReplyPayloadSize));
        return SPIFrameStatus::InvalidPayloadLength;
    }

    const uint8_t received_seq = wire_frame[kSpiWireSeqOffset];
    if (received_seq != expected_seq) {
        LOG_WARN("SPI reply seq mismatch: got=%u expected=%u",
                 static_cast<unsigned int>(received_seq),
                 static_cast<unsigned int>(expected_seq));
        return SPIFrameStatus::SeqMismatch;
    }

    const uint16_t received_crc = read_u16_le(wire_frame + length - kSpiWireCrcSize);
    const uint16_t expected_crc = crc16_ccitt_false(wire_frame, length - kSpiWireCrcSize);
    if (received_crc != expected_crc) {
        LOG_WARN("SPI reply CRC mismatch: got=0x%04X expected=0x%04X",
                 static_cast<unsigned int>(received_crc),
                 static_cast<unsigned int>(expected_crc));
        return SPIFrameStatus::CrcMismatch;
    }

    std::memcpy(&payload, wire_frame + kSpiWireHeaderSize, sizeof(payload));
    return SPIFrameStatus::Ok;
}

}  // namespace

const char* spiFrameStatusName(SPIFrameStatus status)
{
    switch (status) {
        case SPIFrameStatus::Ok:
            return "Ok";
        case SPIFrameStatus::NoPendingReply:
            return "NoPendingReply";
        case SPIFrameStatus::InvalidSof:
            return "InvalidSof";
        case SPIFrameStatus::InvalidReplyType:
            return "InvalidReplyType";
        case SPIFrameStatus::InvalidPayloadLength:
            return "InvalidPayloadLength";
        case SPIFrameStatus::SeqMismatch:
            return "SeqMismatch";
        case SPIFrameStatus::CrcMismatch:
            return "CrcMismatch";
        case SPIFrameStatus::IoError:
            return "IoError";
        case SPIFrameStatus::ShortTransfer:
            return "ShortTransfer";
        default:
            return "Unknown";
    }
}

bool SPIBus::init(const std::string& device)
{
    _sockfd = open(device.c_str(), O_RDWR);
    if (_sockfd < 0) {
        LOG_ERROR("SPI device open failed: %s, error: %s", device.c_str(), std::strerror(errno));
        return false;
    }

    // 与参数维护工具共享设备锁，防止两路 SPI 事务交错。
    if (flock(_sockfd, LOCK_EX | LOCK_NB) != 0) {
        LOG_ERROR("SPI device is already in use: %s", device.c_str());
        close();
        return false;
    }

    _has_pending_reply = false;
    _pending_reply_seq = 0;

    uint8_t mode = 0;
    if (ioctl(_sockfd, SPI_IOC_WR_MODE, &mode) < 0) {
        LOG_ERROR("SPI mode setup failed: %s", std::strerror(errno));
        close();
        return false;
    }

    uint32_t speed = kSpiSpeedHz;
    if (ioctl(_sockfd, SPI_IOC_WR_MAX_SPEED_HZ, &speed) < 0) {
        LOG_ERROR("SPI speed setup failed: %s", std::strerror(errno));
        close();
        return false;
    }

    uint8_t bits = 8;
    if (ioctl(_sockfd, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0) {
        LOG_ERROR("SPI bits-per-word setup failed: %s", std::strerror(errno));
        close();
        return false;
    }

    LOG_INFO("SPI device initialized: %s (speed: 10MHz, mode: 0, bits: 8, tail_delay_us: %u)",
             device.c_str(),
             static_cast<unsigned int>(kSpiTransferTailDelayUs));
    return true;
}

SPIFrameStatus SPIBus::recv_feedback(SPIReplyMessage& msg, uint32_t timeout_ms)
{
    (void)timeout_ms;

    if (_sockfd < 0) {
        LOG_ERROR("%s", "SPI device not initialized");
        return SPIFrameStatus::IoError;
    }

    if (!_has_pending_reply) {
        return SPIFrameStatus::NoPendingReply;
    }

    uint8_t tx_buffer[kSpiLongWireFrameSize] = {};
    uint8_t rx_buffer[kSpiLongWireFrameSize] = {};

    spi_ioc_transfer transfer {};
    fill_transfer(transfer, tx_buffer, rx_buffer, kSpiLongWireFrameSize);

    const uint8_t expected_seq = _pending_reply_seq;
    const int ret = ioctl(_sockfd, SPI_IOC_MESSAGE(1), &transfer);
    if (ret < 0) {
        LOG_ERROR("SPI recv failed: %s", std::strerror(errno));
        return SPIFrameStatus::IoError;
    }

    if (ret != kSpiLongWireFrameSize) {
        LOG_ERROR("SPI short recv: actual=%d expected=%u",
                  ret,
                  static_cast<unsigned int>(kSpiLongWireFrameSize));
        return SPIFrameStatus::ShortTransfer;
    }

    _has_pending_reply = false;
    return unpack_long_reply(rx_buffer, sizeof(rx_buffer), expected_seq, msg);
}

SPIFrameStatus SPIBus::syncSpiFrame(const SPIMessage& cmd, SPIReplyMessage& feedback, uint32_t timeout_ms)
{
    (void)timeout_ms;

    if (_sockfd < 0) {
        LOG_ERROR("%s", "SPI device not initialized");
        return SPIFrameStatus::IoError;
    }

    const bool expect_reply = _has_pending_reply;
    const uint8_t expected_seq = _pending_reply_seq;

    uint8_t tx_buffer[kSpiLongWireFrameSize] = {};
    uint8_t rx_buffer[kSpiLongWireFrameSize] = {};
    pack_long_command(cmd, tx_buffer);

    spi_ioc_transfer transfer {};
    fill_transfer(transfer, tx_buffer, rx_buffer, kSpiLongWireFrameSize);

    const int ret = ioctl(_sockfd, SPI_IOC_MESSAGE(1), &transfer);
    if (ret < 0) {
        LOG_ERROR("SPI full-duplex transfer failed: %s", std::strerror(errno));
        return SPIFrameStatus::IoError;
    }

    if (ret != kSpiLongWireFrameSize) {
        LOG_ERROR("SPI short transfer: actual=%d expected=%u",
                  ret,
                  static_cast<unsigned int>(kSpiLongWireFrameSize));
        return SPIFrameStatus::ShortTransfer;
    }

    _pending_reply_seq = cmd.msg_index;
    _has_pending_reply = true;

    if (!expect_reply) {
        return SPIFrameStatus::NoPendingReply;
    }

    return unpack_long_reply(rx_buffer, sizeof(rx_buffer), expected_seq, feedback);
}

SPIFrameStatus SPIBus::readMcuVersion(McuVersionReply& version, uint32_t timeout_ms)
{
    SPIFrameStatus last_status = SPIFrameStatus::NoPendingReply;

    for (uint8_t attempt = 1U; attempt <= kMcuVersionQueryMaxAttempts; ++attempt) {
        SPIMessage query = {};
        SPIReplyMessage raw_reply = {};
        auto* payload = reinterpret_cast<uint8_t*>(&query);
        payload[0] = SPI_VERSION_QUERY_CMD;
        query.msg_index = attempt;

        const SPIFrameStatus send_status = syncSpiFrame(query, raw_reply, timeout_ms);
        if (send_status != SPIFrameStatus::NoPendingReply && send_status != SPIFrameStatus::Ok) {
            LOG_WARN("MCU version query send failed: attempt=%u status=%s",
                     static_cast<unsigned int>(attempt),
                     spiFrameStatusName(send_status));
            last_status = send_status;
            continue;
        }

        std::this_thread::sleep_for(kMcuVersionReplyDelay);

        const SPIFrameStatus reply_status = recv_feedback(raw_reply, timeout_ms);
        if (reply_status != SPIFrameStatus::Ok) {
            LOG_WARN("MCU version query reply failed: attempt=%u status=%s",
                     static_cast<unsigned int>(attempt),
                     spiFrameStatusName(reply_status));
            last_status = reply_status;
            continue;
        }

        std::memcpy(&version, &raw_reply, sizeof(version));
        if (version.command == SPI_VERSION_QUERY_CMD && version.status == 0U && version.format_version != 0U) {
            return SPIFrameStatus::Ok;
        }

        LOG_WARN("Invalid MCU version reply: attempt=%u command=0x%02X status=0x%02X format=%u",
                 static_cast<unsigned int>(attempt),
                 static_cast<unsigned int>(version.command),
                 static_cast<unsigned int>(version.status),
                 static_cast<unsigned int>(version.format_version));
        last_status = SPIFrameStatus::InvalidPayloadLength;
    }

    LOG_ERROR("MCU version query failed after %u attempts: status=%s",
              static_cast<unsigned int>(kMcuVersionQueryMaxAttempts),
              spiFrameStatusName(last_status));
    return last_status;
}

SPIFrameStatus SPIBus::configureDamiaoModes(
    const DamiaoModeConfigPayload& config,
    uint32_t timeout_ms)
{
    if (config.count == 0U) {
        return SPIFrameStatus::Ok;
    }
    if (config.command != SPI_DAMIAO_MODE_CONFIG_CMD ||
        config.format_version != SPI_DAMIAO_MODE_CONFIG_VERSION ||
        config.count > SPI_DAMIAO_MODE_CONFIG_MAX_ENTRIES) {
        LOG_ERROR("Invalid local DaMiao mode config: command=0x%02X version=%u count=%u",
                  static_cast<unsigned int>(config.command),
                  static_cast<unsigned int>(config.format_version),
                  static_cast<unsigned int>(config.count));
        return SPIFrameStatus::InvalidPayloadLength;
    }

    SPIFrameStatus last_status = SPIFrameStatus::NoPendingReply;
    for (uint8_t attempt = 0U; attempt < kDamiaoModeConfigMaxAttempts; ++attempt) {
        discardPendingReplyTracking();

        SPIMessage request = {};
        SPIReplyMessage raw_reply = {};
        std::memcpy(&request, &config, sizeof(config));
        request.msg_index = static_cast<uint8_t>(kDamiaoModeConfigSeqBase + attempt);

        const SPIFrameStatus send_status = syncSpiFrame(request, raw_reply, timeout_ms);
        if (send_status != SPIFrameStatus::NoPendingReply && send_status != SPIFrameStatus::Ok) {
            LOG_WARN("DaMiao mode config send failed: attempt=%u status=%s",
                     static_cast<unsigned int>(attempt + 1U),
                     spiFrameStatusName(send_status));
            last_status = send_status;
            continue;
        }

        std::this_thread::sleep_for(kDamiaoModeConfigReplyDelay);
        const SPIFrameStatus reply_status = recv_feedback(raw_reply, timeout_ms);
        if (reply_status != SPIFrameStatus::Ok) {
            LOG_WARN("DaMiao mode config reply failed: attempt=%u status=%s",
                     static_cast<unsigned int>(attempt + 1U),
                     spiFrameStatusName(reply_status));
            last_status = reply_status;
            continue;
        }

        DamiaoModeConfigPayload reply = {};
        std::memcpy(&reply, &raw_reply, sizeof(reply));
        if (reply.command != SPI_DAMIAO_MODE_CONFIG_CMD ||
            reply.format_version != SPI_DAMIAO_MODE_CONFIG_VERSION ||
            reply.count != config.count ||
            reply.status != SPI_DAMIAO_MODE_STATUS_OK) {
            LOG_ERROR("DaMiao mode config rejected: command=0x%02X version=%u count=%u status=0x%02X",
                      static_cast<unsigned int>(reply.command),
                      static_cast<unsigned int>(reply.format_version),
                      static_cast<unsigned int>(reply.count),
                      static_cast<unsigned int>(reply.status));
            return SPIFrameStatus::InvalidPayloadLength;
        }

        bool entries_match = true;
        for (uint8_t index = 0U; index < config.count; ++index) {
            const DamiaoModeConfigEntry& requested = config.entries[index];
            const DamiaoModeConfigEntry& accepted = reply.entries[index];
            if (accepted.can_id != requested.can_id ||
                accepted.motor_id != requested.motor_id ||
                accepted.mode_id != requested.mode_id ||
                accepted.status != SPI_DAMIAO_MODE_ENTRY_OK) {
                LOG_ERROR("DaMiao mode entry rejected: can=%u motor=%u mode=%u status=0x%02X",
                          static_cast<unsigned int>(accepted.can_id),
                          static_cast<unsigned int>(accepted.motor_id),
                          static_cast<unsigned int>(accepted.mode_id),
                          static_cast<unsigned int>(accepted.status));
                entries_match = false;
            }
        }
        if (!entries_match) {
            return SPIFrameStatus::InvalidPayloadLength;
        }

        return SPIFrameStatus::Ok;
    }

    LOG_ERROR("DaMiao mode config failed after %u attempts: status=%s",
              static_cast<unsigned int>(kDamiaoModeConfigMaxAttempts),
              spiFrameStatusName(last_status));
    return last_status;
}

void SPIBus::discardPendingReplyTracking()
{
    _has_pending_reply = false;
    _pending_reply_seq = 0;
}

void SPIBus::close()
{
    if (_sockfd >= 0) {
        ::close(_sockfd);
        _sockfd = -1;
        _has_pending_reply = false;
        _pending_reply_seq = 0;
        LOG_INFO("%s", "SPI device closed");
    }
}
