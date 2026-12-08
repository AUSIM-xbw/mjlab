#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "physical/spi_bus.h"

namespace comm_ut {
constexpr size_t kWireSize = 652;
constexpr size_t kHeaderSize = 6;
constexpr size_t kCrcOffset = 650;
struct TransferRecord {
  int32_t result = kWireSize;
  std::array<uint8_t, kWireSize> wire{};
};
struct ScriptHeader {
  uint64_t failed_setup = 0;
  uint64_t previous_sequence = 0;
  uint64_t zero_reply_mode = 0; // 0 echo TX; 1 ACK; 2 reject second; 3 wrong embedded ID
  // 4-6 vendor zero replies; 7 stale RX / 8 I/O failure on Encos calibration frames.
  // 10 delayed ACK (146 ms), 11 absent, 12 wrong motor, 13 rejection, 14 ACK at 350 ms.
  uint64_t zero_write_count = 0;
  SpiRawCanPayload cached_zero_reply{};
  uint64_t zero_reply_ready_ns = 0;
  uint64_t zero_reply_expiry_ns = 0;
  uint64_t body_frames_waiting_for_zero = 0;
  uint64_t injected_mode_mismatches = 0;
  uint64_t unexpected_velocity_frames = 0;
  uint64_t mode_config_writes = 0;
  uint64_t unconfigured_control_frames = 0;
  bool reject_velocity_mode = false;
  std::array<std::array<uint8_t, 256>, 5> configured_modes{};
  uint64_t body_frames_after_zero = 0;
  uint64_t body_frame_count = 0;
  uint64_t left_arm_command_changes = 0;
  std::array<std::array<uint8_t, 256>, 5> zeroed{};
  int32_t taihu_offset = 100;
  bool taihu_written = false;
  std::array<uint8_t, sizeof(SPIMessage)> previous_command{};
};

inline uint16_t ReferenceCrc(const uint8_t* bytes, size_t count) {
  uint16_t remainder = 0xffff;
  for (size_t i = 0; i < count; ++i) {
    remainder ^= static_cast<uint16_t>(bytes[i]) << 8;
    for (size_t bit = 0; bit < 8; ++bit) {
      remainder = remainder & 0x8000 ? (remainder << 1) ^ 0x1021 : remainder << 1;
    }
  }
  return remainder;
}

inline TransferRecord Reply(uint8_t sequence, const SPIReplyMessage& payload = {}) {
  TransferRecord record;
  record.wire[0] = 0xaa;
  record.wire[1] = 0x55;
  record.wire[2] = 0x81;
  record.wire[3] = 0x84;
  record.wire[4] = 0x02;
  record.wire[5] = sequence;
  std::memcpy(record.wire.data() + kHeaderSize, &payload, sizeof(payload));
  const auto crc = ReferenceCrc(record.wire.data(), kCrcOffset);
  record.wire[kCrcOffset] = crc & 0xff;
  record.wire[kCrcOffset + 1] = crc >> 8;
  return record;
}

class SpiScript {
 public:
  void Init(const std::vector<TransferRecord>& records, uint64_t failed_setup = 0, uint64_t zero_reply_mode = 0, bool reject_velocity_mode = false) {
    char pattern[] = "/tmp/comm-spi-ut-XXXXXX";
    descriptor_ = ::mkstemp(pattern);
    if (descriptor_ < 0) throw std::runtime_error("mkstemp failed");
    path_ = pattern;
    std::ofstream output(path_, std::ios::binary);
    ScriptHeader header;
    header.failed_setup = failed_setup;
    header.zero_reply_mode = zero_reply_mode;
    header.reject_velocity_mode = reject_velocity_mode;
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    for (const auto& record : records) {
      output.write(reinterpret_cast<const char*>(&record), sizeof(record));
    }
    if (!output) throw std::runtime_error("SPI script write failed");
  }
  ~SpiScript() {
    bus.close();
    if (descriptor_ >= 0) ::close(descriptor_);
    std::error_code error;
    if (!path_.empty()) std::filesystem::remove(path_, error);
  }
  ScriptHeader Header() const {
    ScriptHeader header;
    if (::pread(descriptor_, &header, sizeof(header), 0) != sizeof(header)) throw std::runtime_error("script header read failed");
    return header;
  }
  const std::string& Path() const { return path_; }
  SPIBus bus;
 private:
  std::string path_;
  int descriptor_ = -1;
};
}  // namespace comm_ut
