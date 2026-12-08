#include "spi_script_fixture.h"

#include <cerrno>
#include <cstdarg>
#include <chrono>
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>

extern "C" int __real_open(const char*, int, ...);
extern "C" int __wrap_open(const char* path, int flags, ...) {
  const std::string requested(path);
  constexpr char kDevicePrefix[] = "/dev/spidev/tmp/";
  if (requested.rfind(kDevicePrefix, 0) == 0) {
    return __real_open(requested.substr(std::string("/dev/spidev").size()).c_str(), flags);
  }
  if (flags & O_CREAT) {
    va_list arguments;
    va_start(arguments, flags);
    const mode_t mode = va_arg(arguments, int);
    va_end(arguments);
    return __real_open(path, flags, mode);
  }
  return __real_open(path, flags);
}

// The RK3588 toolchain defines _FILE_OFFSET_BITS=64, so SPIBus calls open64.
// Both entry points must route the synthetic /dev/spidev/tmp path to its file.
extern "C" int __wrap_open64(const char* path, int flags, ...) {
  if (flags & O_CREAT) {
    va_list arguments;
    va_start(arguments, flags);
    const mode_t mode = va_arg(arguments, int);
    va_end(arguments);
    return __wrap_open(path, flags, mode);
  }
  return __wrap_open(path, flags);
}

namespace {
bool UpdateAutomaticReply(int descriptor, comm_ut::TransferRecord& record,
    const uint8_t* sent, bool command) {
  comm_ut::ScriptHeader header;
  if (::pread(descriptor, &header, sizeof(header), 0) != sizeof(header)) return false;
  bool fail_write = false;
  const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  record.wire[5] = header.previous_sequence;
  if (header.previous_command[0] == SPI_RAW_CAN_CMD ||
      header.previous_command[0] == SPI_DAMIAO_MODE_CONFIG_CMD) {
    std::memcpy(record.wire.data() + comm_ut::kHeaderSize,
        header.previous_command.data(), header.previous_command.size());
  }
  const auto rejected_mode = [&](const DamiaoModeConfigPayload& config) {
    if (!header.reject_velocity_mode) return false;
    for (unsigned i = 0; i < config.count; ++i)
      if (config.entries[i].mode_id == 2) return true;
    return false;
  };
  if (header.previous_command[0] == SPI_DAMIAO_MODE_CONFIG_CMD) {
    DamiaoModeConfigPayload config{};
    std::memcpy(&config, header.previous_command.data(), sizeof(config));
    if (rejected_mode(config)) config.status = SPI_DAMIAO_MODE_STATUS_PARTIAL;
    std::memcpy(record.wire.data() + comm_ut::kHeaderSize, &config, sizeof(config));
  }
  SpiRawCanPayload previous{};
  std::memcpy(&previous, header.previous_command.data(), sizeof(previous));
  if (header.zero_reply_mode && previous.command == SPI_RAW_CAN_CMD && previous.can_id == 0x7FF &&
      previous.dlc == 4 && previous.can_data[2] == 0 && previous.can_data[3] == 3) {
    previous.can_data[2] = 1;
    previous.can_data[3] = header.zero_reply_mode == 2 && header.zero_write_count == 2 ? 0 : 3;
    if (header.zero_reply_mode == 3) previous.can_data[1] ^= 0x40;
    std::memcpy(record.wire.data() + comm_ut::kHeaderSize, &previous, sizeof(previous));
  }
  if (header.zero_reply_mode >= 4) {
    if (previous.command == SPI_RAW_CAN_CMD) {
      if ((previous.dlc == 8 && previous.can_data[7] == 0xFE && previous.can_data[0] == 0xFF) ||
          (previous.dlc == 5 && previous.can_data[0] == 0x53)) {
        const uint8_t opcode = previous.dlc == 8 ? 0xFE : 0x53;
        previous.dlc = 0;
        std::memset(previous.can_data, 0, 8);
        std::memcpy(previous.can_data, "ZERO", 4);
        previous.can_data[4] = opcode;
      } else if (previous.dlc == 8 && previous.can_data[1] == 0x1A) {
        previous.can_id += 0x100;
        previous.can_data[1] = 0x1B;
      } else if (previous.dlc == 1 && (previous.can_data[0] == 0x54 || previous.can_data[0] == 0x08)) {
        const int32_t value = previous.can_data[0] == 0x54
            ? header.taihu_offset + (header.zero_reply_mode == 5 && header.taihu_written ? 1 : 0)
            : header.zeroed[previous.can_index][previous.can_id] ? 0 : 1000;
        previous.dlc = 5;
        for (unsigned i = 0; i < 4; ++i) previous.can_data[i+1] = uint32_t(value) >> (8*i);
      }
      // Encos transformation above must be retained.
      std::memcpy(record.wire.data() + comm_ut::kHeaderSize, &previous, sizeof(previous));
    } else if (previous.command != SPI_NOP_CMD && previous.command != SPI_DAMIAO_MODE_CONFIG_CMD && header.zero_reply_mode != 6) {
      SPIReplyMessage payload;
      std::memcpy(&payload, record.wire.data() + comm_ut::kHeaderSize, sizeof(payload));
      const auto update = [&](auto& group, unsigned channel) {
        for (auto& motor : group.motors)
          if (header.zeroed[channel][motor.motor_id]) motor.pos = 0;
      };
      update(payload.motor_left, 0); update(payload.motor_right, 1);
      update(payload.motor_chassis, 2); update(payload.motor_head, 3); update(payload.motor_waist, 4);
      std::memcpy(record.wire.data() + comm_ut::kHeaderSize, &payload, sizeof(payload));
    }
  }
  if (previous.command == SPI_RAW_CAN_CMD && previous.can_id == 0x7FF &&
      header.zero_reply_mode >= 10 && uint64_t(now_ns) < header.zero_reply_ready_ns)
    std::memset(record.wire.data() + comm_ut::kHeaderSize, 0, sizeof(SPIReplyMessage));
  if (previous.command == SPI_NOP_CMD && header.zero_reply_expiry_ns) {
    // Model MCU's NOP response cache, including empty polls before delayed ACK.
    std::memset(record.wire.data() + comm_ut::kHeaderSize, 0, sizeof(SPIReplyMessage));
    if (uint64_t(now_ns) >= header.zero_reply_ready_ns && uint64_t(now_ns) < header.zero_reply_expiry_ns)
      std::memcpy(record.wire.data() + comm_ut::kHeaderSize, &header.cached_zero_reply,
          sizeof(header.cached_zero_reply));
  }
  if (command) {
    SpiRawCanPayload request{};
    std::memcpy(&request, sent + comm_ut::kHeaderSize, sizeof(request));
    if (request.command == SPI_RAW_CAN_CMD && request.can_id == 0x7FF && request.dlc == 4 &&
        request.can_data[2] == 0 && request.can_data[3] == 3) {
      ++header.zero_write_count;
      header.cached_zero_reply = request;
      if (header.zero_reply_mode) {
        header.cached_zero_reply.can_data[2] = 1;
        header.cached_zero_reply.can_data[3] =
            (header.zero_reply_mode == 2 && header.zero_write_count == 2) || header.zero_reply_mode == 13 ? 0 : 3;
        if (header.zero_reply_mode == 3 || header.zero_reply_mode == 12)
          header.cached_zero_reply.can_data[1] ^= 0x40;
      }
      header.zero_reply_ready_ns = now_ns + (header.zero_reply_mode >= 10 ? 146000000 : 0);
      if (header.zero_reply_mode == 14) header.zero_reply_ready_ns = now_ns + 350000000;
      header.zero_reply_expiry_ns = now_ns + 500000000;
      if (header.zero_reply_mode == 11) header.zero_reply_ready_ns = header.zero_reply_expiry_ns;
    }
    else if (header.zero_write_count && request.command != SPI_NOP_CMD &&
             request.command != SPI_RAW_CAN_CMD && request.command != SPI_MOTOR_DEBUG_CMD)
    {
        ++header.body_frames_after_zero;
        if (uint64_t(now_ns) < header.zero_reply_ready_ns) ++header.body_frames_waiting_for_zero;
    }
    if (request.command == SPI_RAW_CAN_CMD && request.can_id != 0x7FF)
      header.zero_reply_expiry_ns = 0;
    if (header.zero_reply_mode >= 4 && request.command == SPI_RAW_CAN_CMD && request.can_id < 256) {
      const bool dm = request.dlc == 8 && request.can_data[0] == 255 && request.can_data[7] == 254;
      const bool dy = request.dlc == 8 && request.can_data[1] == 0x1A && request.can_data[2] == 0x4B;
      const bool th = request.dlc == 5 && request.can_data[0] == 0x53;
      if (dm || dy || th) {
        ++header.zero_write_count;
        header.zeroed[request.can_index][request.can_id] = 1;
        if (th) {
          uint32_t raw = 0;
          for (unsigned i = 0; i < 4; ++i) raw |= uint32_t(request.can_data[i+1]) << (8*i);
          std::memcpy(&header.taihu_offset, &raw, sizeof(raw));
          header.taihu_written = true;
        }
      }
    }
    if (request.command == SPI_DAMIAO_MODE_CONFIG_CMD) {
      DamiaoModeConfigPayload config{};
      std::memcpy(&config, sent + comm_ut::kHeaderSize, sizeof(config));
      ++header.mode_config_writes;
      if (!rejected_mode(config)) {
        for (unsigned i = 0; i < config.count; ++i) {
          const auto& entry = config.entries[i];
          header.configured_modes[entry.can_id][entry.motor_id] = entry.mode_id + 1;
        }
      }
    } else if (request.command < 5) {
      SPIMessage frame{};
      std::memcpy(&frame, sent + comm_ut::kHeaderSize, sizeof(frame));
      ++header.body_frame_count;
      if (std::memcmp(&frame.motor_left, header.previous_command.data(), sizeof(frame.motor_left)) != 0)
        ++header.left_arm_command_changes;
      const auto check = [&](const auto& group) {
        for (const auto& motor : group.motors) {
          const bool dm = (group.can_id < 2 && motor.motor_id == 8) ||
              (group.can_id == 3 && (motor.motor_id == 1 || motor.motor_id == 2));
          if (dm && motor.mode_id != 9 && header.configured_modes[group.can_id][motor.motor_id] != motor.mode_id + 1)
            ++header.unconfigured_control_frames;
        }
      };
      check(frame.motor_left); check(frame.motor_right); check(frame.motor_head);
      if (header.zero_reply_mode == 7 || header.zero_reply_mode == 8) {
        for (const auto& motor : frame.motor_left.motors) {
          if (motor.motor_id != 3) continue;
          if (motor.mode_id == 4 && motor.kp == 0.0f) {
            if (header.zero_reply_mode == 7) --record.wire[5];
            else fail_write = true;
            ++header.injected_mode_mismatches;
          }
          if (header.injected_mode_mismatches && motor.mode_id == 2)
            ++header.unexpected_velocity_frames;
        }
      }
    }
    header.previous_sequence = sent[5];
    std::memcpy(header.previous_command.data(), sent + comm_ut::kHeaderSize,
        header.previous_command.size());
    if (::pwrite(descriptor, &header, sizeof(header), 0) != sizeof(header)) return false;
  }
  const auto crc = comm_ut::ReferenceCrc(record.wire.data(), comm_ut::kCrcOffset);
  record.wire[comm_ut::kCrcOffset] = crc & 0xff;
  record.wire[comm_ut::kCrcOffset + 1] = crc >> 8;
  record.result = fail_write ? -1 : comm_ut::kWireSize;
  if (fail_write) errno = EIO;
  return true;
}
int ConfigureDevice(int descriptor, unsigned long request) {
    uint64_t failed_setup = 0;
    if (::pread(descriptor, &failed_setup, sizeof(failed_setup), 0) != sizeof(failed_setup)) return -1;
    if (failed_setup == request) { errno = EIO; return -1; }
    if (request == SPI_IOC_WR_BITS_PER_WORD) ::lseek(descriptor, sizeof(comm_ut::ScriptHeader), SEEK_SET);
    return 0;
}

bool IsCommand(const uint8_t* sent) {
  return sent && sent[0] == 0xaa && sent[1] == 0x55 && sent[2] == 0x01 &&
      sent[3] == 0x84 && sent[4] == 0x02;
}

bool ValidTransfer(const spi_ioc_transfer& transfer, const uint8_t* sent) {
  const bool receive_only = sent && sent[0] == 0 && sent[1] == 0;
  return transfer.len == comm_ut::kWireSize && (receive_only || IsCommand(sent)) &&
      transfer.speed_hz == 10000000 && transfer.bits_per_word == 8;
}
}  // namespace

extern "C" int __wrap_ioctl(int descriptor, unsigned long request, ...) {
  va_list arguments;
  va_start(arguments, request);
  void* argument = va_arg(arguments, void*);
  va_end(arguments);
  if (request != SPI_IOC_MESSAGE(1)) return ConfigureDevice(descriptor, request);
  auto& transfer = *static_cast<spi_ioc_transfer*>(argument);
  const auto* sent = reinterpret_cast<const uint8_t*>(transfer.tx_buf);
  const bool command = IsCommand(sent);
  if (!ValidTransfer(transfer, sent)) {
    errno = EPROTO;
    return -1;
  }
  comm_ut::TransferRecord record;
  if (::read(descriptor, &record, sizeof(record)) != sizeof(record)) { errno = EIO; return -1; }
  if (record.result < 0) { errno = EIO; return -1; }
  if (record.result == comm_ut::kWireSize + 1) {
    if (!UpdateAutomaticReply(descriptor, record, sent, command)) return -1;
  }
  std::memcpy(reinterpret_cast<void*>(transfer.rx_buf), record.wire.data(), record.wire.size());
  return record.result;
}
