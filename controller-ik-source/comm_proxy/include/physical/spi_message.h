/**
 * @file spi_message.h
 * @brief SPI message definitions shared by comm_proxy and MCU firmware.
 */

#ifndef SPI_MESSAGE_H
#define SPI_MESSAGE_H

#include "data/motor_models.h"

#include <array>
#include <cstddef>
#include <cstdint>

#define SPI_MOTORS_PER_FRAME    8
#define SPI_MOTORS_HEAD_FRAME   2
#define SPI_MOTORS_WAIST_FRAME  3
#define SPI_FRAME_SIZE          644
#define SPI_REPLY_RESERVE_LEN   116
#define SPI_NOP_CMD             0x23
#define SPI_MOTOR_DEBUG_CMD     0x24
#define SPI_VERSION_QUERY_CMD   0x21
#define SPI_RAW_CAN_CMD         0x22
#define SPI_DAMIAO_MODE_CONFIG_CMD 0x25
#define SPI_CAN_DATA_LEN        8
#define SPI_STD_CAN_ID_MAX      0x7FFU
#define SPI_VERSION_TEXT_MAX_LEN 16
#define SPI_DAMIAO_MODE_CONFIG_VERSION 1
#define SPI_DAMIAO_MODE_CONFIG_MAX_ENTRIES 29

#define SPI_DAMIAO_MODE_STATUS_OK             0x00
#define SPI_DAMIAO_MODE_STATUS_INVALID_FORMAT 0x01
#define SPI_DAMIAO_MODE_STATUS_INVALID_COUNT  0x02
#define SPI_DAMIAO_MODE_STATUS_PARTIAL        0x03

#define SPI_DAMIAO_MODE_ENTRY_OK           0x00
#define SPI_DAMIAO_MODE_ENTRY_INVALID_MODE 0x01
#define SPI_DAMIAO_MODE_ENTRY_REJECTED     0x02

enum class MotorDebugMode : uint8_t {
    Normal = 0,
    RawOnly = 1,
    Mixed = 2,
};

enum class MotorDebugGroup : uint8_t {
    LeftArm = 1U << 0,
    RightArm = 1U << 1,
    Head = 1U << 2,
    Waist = 1U << 3,
    Chassis = 1U << 4,
};

struct MotorDebugState {
    MotorDebugMode mode = MotorDebugMode::Normal;
    uint8_t suppressed_groups = 0U;
};


struct SpiRawCanFrame {
    uint8_t can_index = 0;
    uint16_t can_id = 0;
    uint8_t dlc = 0;
    std::array<uint8_t, SPI_CAN_DATA_LEN> can_data{};
};

typedef struct SpiRawCanPayload {
    uint8_t command;
    uint8_t can_index;
    uint16_t can_id;
    uint8_t dlc;
    uint8_t can_data[SPI_CAN_DATA_LEN];
} __attribute__((packed)) SpiRawCanPayload;

typedef struct SpiMotorDebugPayload {
    uint8_t command;
    uint8_t mode;
    uint8_t suppressed_groups;
} __attribute__((packed)) SpiMotorDebugPayload;

typedef struct DamiaoModeConfigEntry {
    uint8_t can_id;
    uint8_t motor_id;
    uint8_t mode_id;
    uint8_t status;
} __attribute__((packed)) DamiaoModeConfigEntry;

typedef struct DamiaoModeConfigPayload {
    uint8_t command;
    uint8_t format_version;
    uint8_t count;
    uint8_t status;
    DamiaoModeConfigEntry entries[SPI_DAMIAO_MODE_CONFIG_MAX_ENTRIES];
    uint8_t padding[SPI_FRAME_SIZE - 4 -
                    (SPI_DAMIAO_MODE_CONFIG_MAX_ENTRIES * sizeof(DamiaoModeConfigEntry))];
} __attribute__((packed)) DamiaoModeConfigPayload;

typedef struct MotorCmd {
    uint8_t motor_id;
    uint8_t mode_id;
    float pos;
    float vel;
    float tor;
    float kp;
    float kd;
} __attribute__((packed)) MotorCmd;

typedef struct MotorFeedback {
    uint8_t motor_id;
    uint8_t errcode;
    float pos;
    float vel;
    float tor;
    float temp;
} __attribute__((packed)) MotorFeedback;

typedef struct MotorCmdLeft {
    uint8_t can_id;
    MotorCmd motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorCmdLeft;

typedef struct MotorCmdRight {
    uint8_t can_id;
    MotorCmd motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorCmdRight;

typedef struct MotorCmdChassis {
    uint8_t can_id;
    MotorCmd motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorCmdChassis;

typedef struct MotorCmdHead {
    uint8_t can_id;
    MotorCmd motors[SPI_MOTORS_HEAD_FRAME];
} __attribute__((packed)) MotorCmdHead;

typedef struct MotorCmdWaist {
    uint8_t can_id;
    MotorCmd motors[SPI_MOTORS_WAIST_FRAME];
} __attribute__((packed)) MotorCmdWaist;

typedef struct SPIMessage {
    MotorCmdLeft motor_left;
    MotorCmdRight motor_right;
    MotorCmdChassis motor_chassis;
    MotorCmdHead motor_head;
    MotorCmdWaist motor_waist;
    uint8_t msg_index;
} __attribute__((packed)) SPIMessage;

typedef struct MotorFeedbackLeft {
    uint8_t can_id;
    MotorFeedback motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorFeedbackLeft;

typedef struct MotorFeedbackRight {
    uint8_t can_id;
    MotorFeedback motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorFeedbackRight;

typedef struct MotorFeedbackChassis {
    uint8_t can_id;
    MotorFeedback motors[SPI_MOTORS_PER_FRAME];
} __attribute__((packed)) MotorFeedbackChassis;

typedef struct MotorFeedbackHead {
    uint8_t can_id;
    MotorFeedback motors[SPI_MOTORS_HEAD_FRAME];
} __attribute__((packed)) MotorFeedbackHead;

typedef struct MotorFeedbackWaist {
    uint8_t can_id;
    MotorFeedback motors[SPI_MOTORS_WAIST_FRAME];
} __attribute__((packed)) MotorFeedbackWaist;

typedef struct SPIReplyMessage {
    MotorFeedbackLeft motor_left;
    MotorFeedbackRight motor_right;
    MotorFeedbackChassis motor_chassis;
    MotorFeedbackHead motor_head;
    MotorFeedbackWaist motor_waist;
    uint8_t reserved[SPI_REPLY_RESERVE_LEN];
    uint8_t msg_index;
} __attribute__((packed)) SPIReplyMessage;

typedef struct McuVersionNumber {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
    char text[SPI_VERSION_TEXT_MAX_LEN];
    char build_date[SPI_VERSION_TEXT_MAX_LEN];
    char build_time[SPI_VERSION_TEXT_MAX_LEN];
} __attribute__((packed)) McuVersionNumber;

typedef struct McuVersionReply {
    uint8_t command;
    uint8_t status;
    uint16_t format_version;
    McuVersionNumber app;
    McuVersionNumber boot;
    uint8_t padding[SPI_FRAME_SIZE - 4 - (2 * sizeof(McuVersionNumber))];
} __attribute__((packed)) McuVersionReply;

enum class CanChannel : uint8_t {
    CAN0 = 0,
    CAN1 = 1,
    CAN2 = 2,
    CAN3 = 3,
    CAN4 = 4,
};

static_assert(sizeof(SpiRawCanPayload) == 13, "SpiRawCanPayload size must match MCU protocol");
static_assert(sizeof(SpiMotorDebugPayload) == 3, "SpiMotorDebugPayload size must match MCU protocol");
static_assert(sizeof(DamiaoModeConfigEntry) == 4, "Damiao mode entry size must match MCU protocol");
static_assert(sizeof(DamiaoModeConfigPayload) == SPI_FRAME_SIZE,
              "Damiao mode payload size must match SPI_FRAME_SIZE");
static_assert(sizeof(SPIMessage) == SPI_FRAME_SIZE, "SPIMessage size must match SPI_FRAME_SIZE");
static_assert(sizeof(SPIReplyMessage) == SPI_FRAME_SIZE, "SPIReplyMessage size must match SPI_FRAME_SIZE");
static_assert(sizeof(McuVersionNumber) == 60, "McuVersionNumber size must match MCU protocol");
static_assert(sizeof(McuVersionReply) == SPI_FRAME_SIZE, "McuVersionReply size must match SPI_FRAME_SIZE");

#endif  // SPI_MESSAGE_H
