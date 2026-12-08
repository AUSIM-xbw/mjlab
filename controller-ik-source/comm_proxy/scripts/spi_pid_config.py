#!/usr/bin/env python3
"""Send a short SPI PID config frame to the S32K312 SPI slave."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, replace

try:
    import fcntl
except ImportError:
    fcntl = None


SPI_IOC_MAGIC = ord("k")
SPI_MODE_0 = 0
SPI_BITS_PER_WORD = 8
SPI_DEFAULT_SPEED_HZ = 10_000_000
SPI_DEFAULT_DEVICE = "/dev/spidev0.0"
SPI_CONFIG_PAYLOAD_SIZE = 15
SPI_CONFIG_FRAME_SIZE = 23
SPI_WIRE_SOF = bytes((0xAA, 0x55))
SPI_WIRE_TYPE_SHORT_CMD = 0x02
SPI_WIRE_TYPE_SHORT_REPLY = 0x82
SPI_WIRE_HEADER_SIZE = 6
SPI_WIRE_CRC_SIZE = 2
SPI_READ_FLUSH_DELAY_MS = 70
SPI_READ_FLUSH_RETRIES = 3

SPI_SHORT_PID_OP_WRITE_POSITION = 0
SPI_SHORT_PID_OP_WRITE_SPEED = 1
SPI_SHORT_PID_OP_WRITE_CURRENT = 2
SPI_SHORT_PID_OP_READ_POSITION = 3
SPI_SHORT_PID_OP_READ_SPEED = 4
SPI_SHORT_PID_OP_READ_CURRENT = 5
SPI_SHORT_PID_OP_NOP = 6

SPI_SHORT_STATUS_OK = 0x00
SPI_SHORT_STATUS_INVALID_MODE = 0x01
SPI_SHORT_STATUS_MOTOR_NOT_FOUND = 0x02
SPI_SHORT_STATUS_DRIVER_NOT_READY = 0x03
SPI_SHORT_STATUS_UNSUPPORTED = 0x04
SPI_SHORT_STATUS_INVALID_PARAM = 0x05
SPI_SHORT_STATUS_SEND_FAILED = 0x06


def _IOC(direction: int, ioc_type: int, number: int, size: int) -> int:
    return (
        (direction << 30)
        | (ioc_type << 8)
        | (number << 0)
        | (size << 16)
    )


def _IOW(ioc_type: int, number: int, size: int) -> int:
    return _IOC(1, ioc_type, number, size)


def _SPI_IOC_MESSAGE(num_transfers: int) -> int:
    size = ctypes.sizeof(SpiIocTransfer) * num_transfers
    return _IOW(SPI_IOC_MAGIC, 0, size)


SPI_IOC_WR_MODE = _IOW(SPI_IOC_MAGIC, 1, ctypes.sizeof(ctypes.c_uint8))
SPI_IOC_WR_BITS_PER_WORD = _IOW(SPI_IOC_MAGIC, 3, ctypes.sizeof(ctypes.c_uint8))
SPI_IOC_WR_MAX_SPEED_HZ = _IOW(SPI_IOC_MAGIC, 4, ctypes.sizeof(ctypes.c_uint32))


ACTION_NAMES = ("read", "write")
PID_LOOP_NAME_TO_ID = {
    "position": 0,
    "speed": 1,
    "current": 2,
}

REQUEST_MODE_NAME_TO_ID = {
    ("write", "position"): SPI_SHORT_PID_OP_WRITE_POSITION,
    ("write", "speed"): SPI_SHORT_PID_OP_WRITE_SPEED,
    ("write", "current"): SPI_SHORT_PID_OP_WRITE_CURRENT,
    ("read", "position"): SPI_SHORT_PID_OP_READ_POSITION,
    ("read", "speed"): SPI_SHORT_PID_OP_READ_SPEED,
    ("read", "current"): SPI_SHORT_PID_OP_READ_CURRENT,
}

READ_REQUEST_MODES = {
    SPI_SHORT_PID_OP_READ_POSITION,
    SPI_SHORT_PID_OP_READ_SPEED,
    SPI_SHORT_PID_OP_READ_CURRENT,
}

REQUEST_MODE_ID_TO_NAME = {
    value: f"{action}:{loop}"
    for (action, loop), value in REQUEST_MODE_NAME_TO_ID.items()
}
REQUEST_MODE_ID_TO_NAME[SPI_SHORT_PID_OP_NOP] = "nop"

STATUS_ID_TO_NAME = {
    SPI_SHORT_STATUS_OK: "OK",
    SPI_SHORT_STATUS_INVALID_MODE: "INVALID_MODE",
    SPI_SHORT_STATUS_MOTOR_NOT_FOUND: "MOTOR_NOT_FOUND",
    SPI_SHORT_STATUS_DRIVER_NOT_READY: "DRIVER_NOT_READY",
    SPI_SHORT_STATUS_UNSUPPORTED: "UNSUPPORTED",
    SPI_SHORT_STATUS_INVALID_PARAM: "INVALID_PARAM",
    SPI_SHORT_STATUS_SEND_FAILED: "SEND_FAILED",
}


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for value in data:
        crc ^= value << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def pack_wire_frame(frame_type: int, seq: int, payload: bytes) -> bytes:
    if len(payload) != SPI_CONFIG_PAYLOAD_SIZE:
        raise ValueError(f"unexpected payload length: {len(payload)}")
    frame = (
        SPI_WIRE_SOF
        + struct.pack("<BH", frame_type, SPI_CONFIG_PAYLOAD_SIZE)
        + struct.pack("<B", seq)
        + payload
    )
    return frame + struct.pack("<H", crc16_ccitt_false(frame))


def unpack_wire_frame(raw: bytes, expected_type: int) -> tuple[int, bytes]:
    if len(raw) != SPI_CONFIG_FRAME_SIZE:
        raise ValueError(f"unexpected reply length: {len(raw)}")
    if raw[:2] != SPI_WIRE_SOF:
        raise ValueError(f"unexpected SOF: {raw[:2].hex()}")
    frame_type, payload_len = struct.unpack_from("<BH", raw, 2)
    if frame_type != expected_type:
        raise ValueError(f"unexpected frame type: 0x{frame_type:02X}")
    if payload_len != SPI_CONFIG_PAYLOAD_SIZE:
        raise ValueError(f"unexpected payload length: {payload_len}")
    seq = raw[5]
    payload_end = SPI_WIRE_HEADER_SIZE + payload_len
    (received_crc,) = struct.unpack_from("<H", raw, payload_end)
    expected_crc = crc16_ccitt_false(raw[:payload_end])
    if received_crc != expected_crc:
        raise ValueError(
            f"CRC mismatch: got 0x{received_crc:04X}, expected 0x{expected_crc:04X}"
        )
    return seq, raw[SPI_WIRE_HEADER_SIZE:payload_end]


class SpiIocTransfer(ctypes.Structure):
    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("word_delay_usecs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


@dataclass(frozen=True)
class SpiConfigFrame:
    can_id: int
    motor_id: int
    mode: int
    kp: float
    kd: float
    ki: float
    seq: int = 0

    def pack(self) -> bytes:
        payload = struct.pack(
            "<BBBfff",
            self.can_id,
            self.motor_id,
            self.mode,
            self.kp,
            self.kd,
            self.ki,
        )
        return pack_wire_frame(SPI_WIRE_TYPE_SHORT_CMD, self.seq, payload)


@dataclass(frozen=True)
class SpiConfigReply:
    can_id: int
    motor_id: int
    status: int
    kp: float
    kd: float
    ki: float
    seq: int

    @classmethod
    def unpack(cls, raw: bytes) -> "SpiConfigReply":
        seq, payload = unpack_wire_frame(raw, SPI_WIRE_TYPE_SHORT_REPLY)
        can_id, motor_id, status, kp, kd, ki = struct.unpack("<BBBfff", payload)
        return cls(can_id, motor_id, status, kp, kd, ki, seq)


@dataclass
class MenuState:
    device: str = SPI_DEFAULT_DEVICE
    speed_hz: int = SPI_DEFAULT_SPEED_HZ
    can_id: int = 0
    motor_id: int = 1
    action: str = "write"
    mode: str = "speed"
    kp: float = 10.0
    kd: float = 0.0
    ki: float = 0.5
    repeat: int = 1
    hex_dump: bool = False


class SpiDevice:
    def __init__(
        self,
        device: str,
        speed_hz: int = SPI_DEFAULT_SPEED_HZ,
        mode: int = SPI_MODE_0,
        bits_per_word: int = SPI_BITS_PER_WORD,
    ) -> None:
        self.device = device
        self.speed_hz = speed_hz
        self.mode = mode
        self.bits_per_word = bits_per_word
        self.fd: int | None = None

    def __enter__(self) -> "SpiDevice":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        if fcntl is None:
            raise RuntimeError("fcntl is unavailable; this script must run on Linux")
        self.fd = os.open(self.device, os.O_RDWR)
        self._ioctl_u8(SPI_IOC_WR_MODE, self.mode)
        self._ioctl_u8(SPI_IOC_WR_BITS_PER_WORD, self.bits_per_word)
        self._ioctl_u32(SPI_IOC_WR_MAX_SPEED_HZ, self.speed_hz)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def transfer(self, tx_data: bytes) -> bytes:
        if self.fd is None:
            raise RuntimeError("SPI device is not open")

        tx_buffer = ctypes.create_string_buffer(tx_data, len(tx_data))
        rx_buffer = ctypes.create_string_buffer(len(tx_data))

        transfer = SpiIocTransfer()
        transfer.tx_buf = ctypes.addressof(tx_buffer)
        transfer.rx_buf = ctypes.addressof(rx_buffer)
        transfer.len = len(tx_data)
        transfer.speed_hz = self.speed_hz
        transfer.delay_usecs = 0
        transfer.bits_per_word = self.bits_per_word
        transfer.cs_change = 0
        transfer.tx_nbits = 0
        transfer.rx_nbits = 0
        transfer.word_delay_usecs = 0
        transfer.pad = 0

        ret = fcntl.ioctl(self.fd, _SPI_IOC_MESSAGE(1), transfer)
        if ret != len(tx_data):
            raise OSError(f"SPI transfer incomplete: ret={ret}, expected={len(tx_data)}")

        return bytes(rx_buffer.raw[: len(tx_data)])

    def _ioctl_u8(self, request: int, value: int) -> None:
        buf = ctypes.c_uint8(value)
        fcntl.ioctl(self.fd, request, buf)

    def _ioctl_u32(self, request: int, value: int) -> None:
        buf = ctypes.c_uint32(value)
        fcntl.ioctl(self.fd, request, buf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a 23-byte SPI PID config wire frame to the S32K312 slave.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Example:\n"
            "  python3 scripts/spi_pid_config.py --can 0 --motor-id 1 "
            "--action write --mode speed --kp 10.0 --kd 0.0 --ki 0.5\n"
            "  python3 scripts/spi_pid_config.py --can 0 --motor-id 1 "
            "--action read --mode speed\n"
            "  python3 scripts/spi_pid_config.py --interactive"
        ),
    )
    parser.add_argument("--device", default=SPI_DEFAULT_DEVICE, help="SPI device node")
    parser.add_argument("--speed-hz", type=int, default=SPI_DEFAULT_SPEED_HZ, help="SPI clock")
    parser.add_argument("--can", dest="can_id", type=int, help="CAN bus id")
    parser.add_argument("--motor-id", type=int, help="Motor id")
    parser.add_argument(
        "--action",
        choices=sorted(ACTION_NAMES),
        help="PID operation: read or write",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(PID_LOOP_NAME_TO_ID),
        help="PID loop to access",
    )
    parser.add_argument("--kp", type=float, help="P gain")
    parser.add_argument("--kd", type=float, help="D gain")
    parser.add_argument("--ki", type=float, help="I gain")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Send the same frame multiple times",
    )
    parser.add_argument(
        "--flush-delay-ms",
        type=int,
        default=SPI_READ_FLUSH_DELAY_MS,
        help="Delay before auto flush for read requests",
    )
    parser.add_argument(
        "--flush-retries",
        type=int,
        default=SPI_READ_FLUSH_RETRIES,
        help="Maximum auto flush attempts for read requests",
    )
    parser.add_argument(
        "--hex",
        action="store_true",
        help="Print raw TX/RX bytes in hex",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open the menu UI",
    )
    parser.add_argument(
        "--menu",
        action="store_true",
        help="Open the menu UI",
    )
    return parser.parse_args()


def validate_values(
    can_id: int | None,
    motor_id: int | None,
    action: str | None,
    mode: str | None,
    kp: float | None,
    kd: float | None,
    ki: float | None,
    repeat: int,
) -> None:
    required_fields = {
        "can_id": can_id,
        "motor_id": motor_id,
        "action": action,
        "mode": mode,
    }
    if action == "write":
        required_fields.update({
            "kp": kp,
            "kd": kd,
            "ki": ki,
        })
    missing = [name for name, value in required_fields.items() if value is None]
    if missing:
        raise ValueError("missing required arguments: " + ", ".join(f"--{name.replace('_', '-')}" for name in missing))
    if not 0 <= can_id <= 255:
        raise ValueError("--can must be in [0, 255]")
    if not 0 <= motor_id <= 255:
        raise ValueError("--motor-id must be in [0, 255]")
    if action not in ACTION_NAMES:
        raise ValueError(f"--action must be one of: {', '.join(sorted(ACTION_NAMES))}")
    if mode not in PID_LOOP_NAME_TO_ID:
        raise ValueError(f"--mode must be one of: {', '.join(sorted(PID_LOOP_NAME_TO_ID))}")
    if repeat <= 0:
        raise ValueError("--repeat must be >= 1")
    for name, value in (("kp", kp), ("kd", kd), ("ki", ki)):
        if value is None:
            continue
        if not math.isfinite(value):
            raise ValueError(f"--{name} must be finite")


def format_hex(data: bytes) -> str:
    return " ".join(f"{byte:02X}" for byte in data)


def validate_args(args: argparse.Namespace) -> None:
    validate_values(args.can_id, args.motor_id, args.action, args.mode, args.kp, args.kd, args.ki, args.repeat)
    if args.flush_delay_ms < 0:
        raise ValueError("--flush-delay-ms must be >= 0")
    if args.flush_retries <= 0:
        raise ValueError("--flush-retries must be >= 1")


def prompt_with_default(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        value = input(f"{prompt}{suffix}: ").strip()
        if value:
            return value
        if default is not None:
            return default
        print("input is required")


def prompt_int(prompt: str, default: int | None = None, min_value: int = 0, max_value: int = 255) -> int:
    while True:
        raw = prompt_with_default(prompt, None if default is None else str(default))
        try:
            value = int(raw, 0)
        except ValueError:
            print("please enter a valid integer")
            continue
        if min_value <= value <= max_value:
            return value
        print(f"please enter a value in [{min_value}, {max_value}]")


def prompt_float(prompt: str, default: float | None = None) -> float:
    while True:
        raw = prompt_with_default(prompt, None if default is None else str(default))
        try:
            value = float(raw)
        except ValueError:
            print("please enter a valid float")
            continue
        if math.isfinite(value):
            return value
        print("please enter a finite float")


def prompt_mode(default: str | None = None) -> str:
    choices = "/".join(sorted(PID_LOOP_NAME_TO_ID))
    while True:
        value = prompt_with_default(f"mode ({choices})", default).lower()
        if value in PID_LOOP_NAME_TO_ID:
            return value
        print(f"please choose one of: {choices}")


def prompt_action(default: str | None = None) -> str:
    choices = "/".join(sorted(ACTION_NAMES))
    while True:
        value = prompt_with_default(f"action ({choices})", default).lower()
        if value in ACTION_NAMES:
            return value
        print(f"please choose one of: {choices}")


def prompt_bool(prompt: str, default: bool = False) -> bool:
    default_text = "y" if default else "n"
    while True:
        value = prompt_with_default(f"{prompt} [y/n]", default_text).lower()
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        print("please enter y or n")


def print_menu(state: MenuState) -> None:
    print()
    print("==== SPI PID Config Menu ====")
    print(f"1. SPI device      : {state.device}")
    print(f"2. SPI speed       : {state.speed_hz}")
    print(f"3. CAN id          : {state.can_id}")
    print(f"4. Motor id        : {state.motor_id}")
    print(f"5. Action          : {state.action}")
    print(f"6. Mode            : {state.mode}")
    print(f"7. kp              : {state.kp}")
    print(f"8. kd              : {state.kd}")
    print(f"9. ki              : {state.ki}")
    print(f"10. Repeat         : {state.repeat}")
    print(f"11. Hex dump       : {'on' if state.hex_dump else 'off'}")
    print("s. Send config")
    print("q. Quit")


def update_menu_state(state: MenuState, choice: str) -> bool:
    if choice == "1":
        state.device = prompt_with_default("SPI device", state.device)
    elif choice == "2":
        state.speed_hz = prompt_int("SPI speed (Hz)", state.speed_hz, min_value=1, max_value=100_000_000)
    elif choice == "3":
        state.can_id = prompt_int("CAN id", state.can_id)
    elif choice == "4":
        state.motor_id = prompt_int("Motor id", state.motor_id)
    elif choice == "5":
        state.action = prompt_action(state.action)
    elif choice == "6":
        state.mode = prompt_mode(state.mode)
    elif choice == "7":
        state.kp = prompt_float("kp", state.kp)
    elif choice == "8":
        state.kd = prompt_float("kd", state.kd)
    elif choice == "9":
        state.ki = prompt_float("ki", state.ki)
    elif choice == "10":
        state.repeat = prompt_int("repeat", state.repeat, min_value=1, max_value=65535)
    elif choice == "11":
        state.hex_dump = not state.hex_dump
        print(f"hex dump is now {'on' if state.hex_dump else 'off'}")
    elif choice == "s":
        return True
    elif choice == "q":
        raise KeyboardInterrupt
    else:
        print("invalid selection")
    return False


def build_frame_from_values(
    can_id: int,
    motor_id: int,
    action: str,
    mode: str,
    kp: float,
    kd: float,
    ki: float,
    seq: int = 0,
) -> SpiConfigFrame:
    validate_values(can_id, motor_id, action, mode, kp, kd, ki, 1)
    if action == "read":
        kp = 0.0
        kd = 0.0
        ki = 0.0
    return SpiConfigFrame(
        can_id=can_id,
        motor_id=motor_id,
        mode=REQUEST_MODE_NAME_TO_ID[(action, mode)],
        kp=kp,
        kd=kd,
        ki=ki,
        seq=seq,
    )


def build_nop_frame(can_id: int, motor_id: int, seq: int) -> SpiConfigFrame:
    return SpiConfigFrame(
        can_id=can_id,
        motor_id=motor_id,
        mode=SPI_SHORT_PID_OP_NOP,
        kp=0.0,
        kd=0.0,
        ki=0.0,
        seq=seq,
    )


def frame_requires_flush(frame: SpiConfigFrame) -> bool:
    return True


def reply_matches_request(reply: SpiConfigReply, frame: SpiConfigFrame) -> bool:
    if reply.can_id != frame.can_id:
        return False
    if reply.motor_id != frame.motor_id:
        return False
    if reply.seq != frame.seq:
        return False
    return reply.status in STATUS_ID_TO_NAME


def send_frame(
    frame: SpiConfigFrame,
    device: str,
    speed_hz: int,
    repeat: int,
    hex_dump: bool,
    flush_delay_ms: int,
    flush_retries: int,
) -> int:
    try:
        next_seq = frame.seq & 0xFF
        with SpiDevice(device=device, speed_hz=speed_hz) as spi:
            for index in range(repeat):
                request_frame = replace(frame, seq=next_seq)
                next_seq = (next_seq + 1) & 0xFF
                tx_payload = request_frame.pack()
                if len(tx_payload) != SPI_CONFIG_FRAME_SIZE:
                    print(
                        f"internal error: packed frame length is {len(tx_payload)}",
                        file=sys.stderr,
                    )
                    return 1

                requires_flush = frame_requires_flush(request_frame)
                flush_frame = build_nop_frame(
                    request_frame.can_id,
                    request_frame.motor_id,
                    next_seq,
                )
                flush_payload = flush_frame.pack()
                next_seq = (next_seq + 1) & 0xFF

                print_summary(request_frame, device, speed_hz, flush_delay_ms, flush_retries)

                if requires_flush:
                    request_rx_payload = spi.transfer(tx_payload)
                    reply = None
                    rx_payload = b""
                    flush_attempt = 0
                    time.sleep(flush_delay_ms / 1000.0)
                    while flush_attempt < flush_retries:
                        flush_attempt += 1
                        rx_payload = spi.transfer(flush_payload)
                        reply = SpiConfigReply.unpack(rx_payload)
                        if reply_matches_request(reply, request_frame):
                            break
                        if flush_attempt < flush_retries:
                            time.sleep(flush_delay_ms / 1000.0)
                    if reply is None:
                        reply = SpiConfigReply.unpack(rx_payload)
                else:
                    request_rx_payload = b""
                    rx_payload = spi.transfer(tx_payload)
                    reply = SpiConfigReply.unpack(rx_payload)

                if not reply_matches_request(reply, request_frame):
                    print(
                        f"reply seq mismatch after {flush_retries if requires_flush else 1} transfer(s): "
                        f"expected seq={request_frame.seq}, got seq={reply.seq}",
                        file=sys.stderr,
                    )
                    return 1

                print(f"transfer {index + 1}/{repeat}")
                if hex_dump:
                    if requires_flush:
                        print(f"  tx(read)  : {format_hex(tx_payload)}")
                        print(f"  rx(read)  : {format_hex(request_rx_payload)}")
                        print(f"  tx(flush) : {format_hex(flush_payload)}")
                        print(f"  rx(flush) : {format_hex(rx_payload)}")
                    else:
                        print(f"  tx: {format_hex(tx_payload)}")
                        print(f"  rx: {format_hex(rx_payload)}")
                if requires_flush:
                    print(f"  flushes   : {flush_attempt}/{flush_retries}")
                print_reply(reply)
    except FileNotFoundError:
        print(f"SPI device not found: {device}", file=sys.stderr)
        return 1
    except PermissionError:
        print(f"permission denied when opening SPI device: {device}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"runtime error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"SPI transfer failed: {exc}", file=sys.stderr)
        return 1
    except struct.error as exc:
        print(f"reply parse failed: {exc}", file=sys.stderr)
        return 1

    return 0


def build_menu_state(args: argparse.Namespace) -> MenuState:
    return MenuState(
        device=args.device,
        speed_hz=args.speed_hz,
        can_id=0 if args.can_id is None else args.can_id,
        motor_id=1 if args.motor_id is None else args.motor_id,
        action="write" if args.action is None else args.action,
        mode="speed" if args.mode is None else args.mode,
        kp=10.0 if args.kp is None else args.kp,
        kd=0.0 if args.kd is None else args.kd,
        ki=0.5 if args.ki is None else args.ki,
        repeat=args.repeat,
        hex_dump=args.hex,
    )


def run_menu(args: argparse.Namespace) -> int:
    if not sys.stdin.isatty():
        print("menu mode requires a TTY", file=sys.stderr)
        return 1

    state = build_menu_state(args)
    print("SPI PID config menu mode")

    while True:
        print_menu(state)
        choice = input("select: ").strip().lower()
        try:
            should_send = update_menu_state(state, choice)
        except KeyboardInterrupt:
            print("exit")
            return 0

        if not should_send:
            continue

        try:
            frame = build_frame_from_values(
                can_id=state.can_id,
                motor_id=state.motor_id,
                action=state.action,
                mode=state.mode,
                kp=state.kp,
                kd=state.kd,
                ki=state.ki,
            )
            validate_values(
                state.can_id,
                state.motor_id,
                state.action,
                state.mode,
                state.kp,
                state.kd,
                state.ki,
                state.repeat,
            )
        except ValueError as exc:
            print(f"config error: {exc}")
            continue

        result = send_frame(
            frame=frame,
            device=state.device,
            speed_hz=state.speed_hz,
            repeat=state.repeat,
            hex_dump=state.hex_dump,
            flush_delay_ms=SPI_READ_FLUSH_DELAY_MS,
            flush_retries=SPI_READ_FLUSH_RETRIES,
        )
        print(f"send result: {'success' if result == 0 else 'failed'}")


def print_summary(frame: SpiConfigFrame, device: str, speed_hz: int,
                  flush_delay_ms: int, flush_retries: int) -> None:
    mode_name = REQUEST_MODE_ID_TO_NAME.get(frame.mode, f"unknown({frame.mode})")
    print("SPI PID config request")
    print(f"  device   : {device}")
    print(f"  speed_hz : {speed_hz}")
    print(f"  can_id   : {frame.can_id}")
    print(f"  motor_id : {frame.motor_id}")
    print(f"  seq      : {frame.seq}")
    print(f"  request  : {mode_name}")
    if mode_name.startswith("read:"):
        print("  kp/kd/ki : <ignored for read>")
    else:
        print(f"  kp/kd/ki : {frame.kp} / {frame.kd} / {frame.ki}")
    print("  reply    : auto flush via nop")
    print(f"  flush    : delay={flush_delay_ms}ms retries={flush_retries}")


def print_reply(reply: SpiConfigReply) -> None:
    status_name = STATUS_ID_TO_NAME.get(reply.status, f"UNKNOWN(0x{reply.status:02X})")
    print("SPI PID config reply")
    print(f"  status   : 0x{reply.status:02X} ({status_name})")
    print(f"  can_id   : {reply.can_id}")
    print(f"  motor_id : {reply.motor_id}")
    print(f"  seq      : {reply.seq}")
    print(f"  kp/kd/ki : {reply.kp} / {reply.kd} / {reply.ki}")


def main() -> int:
    args = parse_args()
    no_payload_args = all(
        getattr(args, name) is None for name in ("can_id", "motor_id", "action", "mode", "kp", "kd", "ki")
    )
    if args.interactive or args.menu or (sys.stdin.isatty() and no_payload_args):
        return run_menu(args)

    try:
        validate_args(args)
    except ValueError as exc:
        print(f"argument error: {exc}", file=sys.stderr)
        return 2

    frame = build_frame_from_values(
        can_id=args.can_id,
        motor_id=args.motor_id,
        action=args.action,
        mode=args.mode,
        kp=args.kp,
        kd=args.kd,
        ki=args.ki,
    )
    return send_frame(
        frame=frame,
        device=args.device,
        speed_hz=args.speed_hz,
        repeat=args.repeat,
        hex_dump=args.hex,
        flush_delay_ms=args.flush_delay_ms,
        flush_retries=args.flush_retries,
    )


if __name__ == "__main__":
    raise SystemExit(main())
