#!/usr/bin/env python3
"""Send fixed SPI query frames and log parsed replies."""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None


SPI_IOC_MAGIC = ord("k")
SPI_MODE_0 = 0
SPI_BITS_PER_WORD = 8
SPI_DEFAULT_SPEED_HZ = 10_000_000
SPI_DEFAULT_DEVICE = "/dev/spidev0.0"
SPI_DEFAULT_LOOP_HZ = 50.0

SPI_MOTORS_PER_FRAME = 8
SPI_MOTORS_HEAD_FRAME = 2
SPI_MOTORS_WAIST_FRAME = 3
SPI_FRAME_SIZE = 620
SPI_REPLY_RESERVE_LEN = 92
SPI_QUERY_MODE_ID = 0x09

MOTOR_CMD_STRUCT = struct.Struct("<Bfffff")
MOTOR_FEEDBACK_STRUCT = struct.Struct("<BBffff")


@dataclass(frozen=True)
class GroupSpec:
    struct_name: str
    short_name: str
    can_id: int
    joint_names: tuple[str, ...]
    motor_ids: tuple[int, ...]


GROUP_SPECS = (
    GroupSpec(
        struct_name="motor_left",
        short_name="left",
        can_id=0,
        joint_names=(
            "Larm1_Joint",
            "Larm2_Joint",
            "Larm3_Joint",
            "Larm4_Joint",
            "Larm5_Joint",
            "Larm6_Joint",
            "Larm7_Joint",
            "Lgripper_Joint",
        ),
        motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
    ),
    GroupSpec(
        struct_name="motor_right",
        short_name="right",
        can_id=1,
        joint_names=(
            "Rarm1_Joint",
            "Rarm2_Joint",
            "Rarm3_Joint",
            "Rarm4_Joint",
            "Rarm5_Joint",
            "Rarm6_Joint",
            "Rarm7_Joint",
            "Rgripper_Joint",
        ),
        motor_ids=(11, 12, 13, 14, 15, 16, 17, 18),
    ),
    GroupSpec(
        struct_name="motor_chassis",
        short_name="chassis",
        can_id=2,
        joint_names=(
            "LFSteer_Joint",
            "LFHub_Joint",
            "RFSteer_Joint",
            "RFHub_Joint",
            "RRSteer_Joint",
            "RRHub_Joint",
            "LRSteer_Joint",
            "LRHub_Joint",
        ),
        motor_ids=(21, 22, 23, 24, 25, 26, 27, 28),
    ),
    GroupSpec(
        struct_name="motor_head",
        short_name="head",
        can_id=3,
        joint_names=("Head1_Joint", "Head2_Joint"),
        motor_ids=(31, 32),
    ),
    GroupSpec(
        struct_name="motor_waist",
        short_name="waist",
        can_id=4,
        joint_names=("Waist1_Joint", "Waist2_Joint", "Waist3_Joint"),
        motor_ids=(41, 42, 43),
    ),
)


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


def _ioc(direction: int, ioc_type: int, number: int, size: int) -> int:
    return (
        (direction << 30)
        | (ioc_type << 8)
        | (number << 0)
        | (size << 16)
    )


def _iow(ioc_type: int, number: int, size: int) -> int:
    return _ioc(1, ioc_type, number, size)


def _spi_ioc_message(num_transfers: int) -> int:
    size = ctypes.sizeof(SpiIocTransfer) * num_transfers
    return _iow(SPI_IOC_MAGIC, 0, size)


SPI_IOC_WR_MODE = _iow(SPI_IOC_MAGIC, 1, ctypes.sizeof(ctypes.c_uint8))
SPI_IOC_WR_BITS_PER_WORD = _iow(SPI_IOC_MAGIC, 3, ctypes.sizeof(ctypes.c_uint8))
SPI_IOC_WR_MAX_SPEED_HZ = _iow(SPI_IOC_MAGIC, 4, ctypes.sizeof(ctypes.c_uint32))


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

        ret = fcntl.ioctl(self.fd, _spi_ioc_message(1), transfer)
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
        description="Send 620-byte SPI QUERY frames at 50 Hz and log parsed replies.",
    )
    parser.add_argument("--device", default=SPI_DEFAULT_DEVICE, help="SPI device node")
    parser.add_argument("--speed-hz", type=int, default=SPI_DEFAULT_SPEED_HZ, help="SPI clock")
    parser.add_argument("--loop-hz", type=float, default=SPI_DEFAULT_LOOP_HZ, help="SPI polling frequency")
    parser.add_argument("--duration-sec", type=float, default=0.0, help="Stop after this many seconds; 0 means run until Ctrl+C")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many frames; 0 means unlimited")
    parser.add_argument("--log-file", default="", help="Path to save the structured text log")
    parser.add_argument("--hex", action="store_true", help="Dump TX/RX bytes for each frame")
    parser.add_argument("--start-msg-index", type=int, default=0, help="Initial uint8 msg_index value")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.speed_hz <= 0:
        raise ValueError("--speed-hz must be > 0")
    if args.loop_hz <= 0.0:
        raise ValueError("--loop-hz must be > 0")
    if args.duration_sec < 0.0:
        raise ValueError("--duration-sec must be >= 0")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")
    if not 0 <= args.start_msg_index <= 255:
        raise ValueError("--start-msg-index must be in [0, 255]")


def default_log_file() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    log_dir = repo_root / "log"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return log_dir / f"spi_query_{timestamp}.log"


def resolve_log_file(path_arg: str) -> Path:
    log_path = Path(path_arg).expanduser() if path_arg else default_log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return log_path


def format_hex(data: bytes) -> str:
    return " ".join(f"{byte:02X}" for byte in data)


def build_query_frame(msg_index: int) -> bytes:
    payload = bytearray()
    for spec in GROUP_SPECS:
        payload.extend(struct.pack("<BB", spec.can_id, SPI_QUERY_MODE_ID))
        for motor_id in spec.motor_ids:
            payload.extend(MOTOR_CMD_STRUCT.pack(motor_id, 0.0, 0.0, 0.0, 0.0, 0.0))
    payload.extend(struct.pack("<B", msg_index & 0xFF))

    if len(payload) != SPI_FRAME_SIZE:
        raise RuntimeError(f"unexpected SPI query frame length: {len(payload)}")
    return bytes(payload)


def parse_reply_frame(rx_data: bytes) -> dict[str, object]:
    if len(rx_data) != SPI_FRAME_SIZE:
        raise ValueError(f"unexpected reply length: {len(rx_data)}")

    offset = 0
    groups: dict[str, dict[str, object]] = {}
    for spec in GROUP_SPECS:
        can_id = rx_data[offset]
        offset += 1
        motors: list[dict[str, object]] = []
        for slot, (joint_name, expected_motor_id) in enumerate(zip(spec.joint_names, spec.motor_ids, strict=False)):
            motor_id, errcode, pos, vel, tor, temp = MOTOR_FEEDBACK_STRUCT.unpack_from(rx_data, offset)
            offset += MOTOR_FEEDBACK_STRUCT.size
            motors.append(
                {
                    "slot": slot,
                    "joint_name": joint_name,
                    "expected_motor_id": expected_motor_id,
                    "motor_id": motor_id,
                    "errcode": errcode,
                    "pos": pos,
                    "vel": vel,
                    "tor": tor,
                    "temp": temp,
                }
            )
        groups[spec.struct_name] = {
            "group": spec.short_name,
            "can_id": can_id,
            "motors": motors,
        }

    reserved_len = len(rx_data[offset : offset + SPI_REPLY_RESERVE_LEN])
    offset += SPI_REPLY_RESERVE_LEN
    reply_msg_index = rx_data[offset]
    offset += 1

    if offset != SPI_FRAME_SIZE:
        raise RuntimeError(f"reply parsing ended at {offset}, expected {SPI_FRAME_SIZE}")

    return {
        "msg_index": reply_msg_index,
        "reserved_len": reserved_len,
        "groups": groups,
    }


def format_frame_lines(
    parsed_reply: dict[str, object],
    wall_time: str,
    elapsed_sec: float,
    frame_index: int,
    tx_msg_index: int,
    tx_bytes: bytes,
    rx_bytes: bytes,
    include_hex: bool,
) -> list[str]:
    expected_rx_msg_index = (tx_msg_index - 1) & 0xFF
    lines = [
        (
            f"[FRAME] wall_time={wall_time} elapsed_sec={elapsed_sec:.6f} "
            f"frame_index={frame_index} tx_msg_index={tx_msg_index} "
            f"expected_rx_msg_index={expected_rx_msg_index}"
        ),
        (
            f"[RX SPI] msg_index={parsed_reply['msg_index']} "
            f"reserved_len={parsed_reply['reserved_len']}"
        ),
    ]

    if tx_msg_index != 0 and parsed_reply["msg_index"] != expected_rx_msg_index:
        lines.append(
            "[WARN] "
            f"reply_msg_index_mismatch expected={expected_rx_msg_index} "
            f"got={parsed_reply['msg_index']}"
        )

    if include_hex:
        lines.append(f"[HEX] tx={format_hex(tx_bytes)}")
        lines.append(f"[HEX] rx={format_hex(rx_bytes)}")

    groups = parsed_reply["groups"]
    for spec in GROUP_SPECS:
        group = groups[spec.struct_name]
        motors = group["motors"]
        lines.append(
            f"[RX SPI] {spec.struct_name}: can_id={group['can_id']} motor_count={len(motors)}"
        )
        for motor in motors:
            lines.append(
                "[RX SPI]   "
                f"{spec.struct_name}[{motor['slot']}] "
                f"joint_name={motor['joint_name']} "
                f"expected_motor_id={motor['expected_motor_id']} "
                f"motor_id={motor['motor_id']} "
                f"errcode=0x{motor['errcode']:02X} "
                f"pos={motor['pos']:.6f} "
                f"vel={motor['vel']:.6f} "
                f"tor={motor['tor']:.6f} "
                f"temp={motor['temp']:.6f}"
            )
    lines.append("[END_FRAME]")
    return lines


def print_lines(lines: list[str]) -> None:
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def write_lines(log_file, lines: list[str]) -> None:
    log_file.write("\n".join(lines))
    log_file.write("\n")
    log_file.flush()


def should_stop(frame_index: int, elapsed_sec: float, max_frames: int, duration_sec: float) -> bool:
    if max_frames > 0 and frame_index >= max_frames:
        return True
    if duration_sec > 0.0 and elapsed_sec >= duration_sec:
        return True
    return False


def run(args: argparse.Namespace) -> int:
    log_path = resolve_log_file(args.log_file)
    period_sec = 1.0 / args.loop_hz
    start_monotonic = time.monotonic()

    print("SPI query logger")
    print(f"  device     : {args.device}")
    print(f"  speed_hz   : {args.speed_hz}")
    print(f"  loop_hz    : {args.loop_hz}")
    print(f"  duration   : {args.duration_sec if args.duration_sec > 0.0 else 'unlimited'}")
    print(f"  max_frames : {args.max_frames if args.max_frames > 0 else 'unlimited'}")
    print(f"  log_file   : {log_path}")
    print(f"  hex_dump   : {'on' if args.hex else 'off'}")

    frame_index = 0
    try:
        with SpiDevice(device=args.device, speed_hz=args.speed_hz) as spi, open(
            log_path, "w", encoding="utf-8", buffering=1
        ) as log_file:
            while True:
                target_time = start_monotonic + frame_index * period_sec
                sleep_sec = target_time - time.monotonic()
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)

                elapsed_sec = time.monotonic() - start_monotonic
                if should_stop(frame_index, elapsed_sec, args.max_frames, args.duration_sec):
                    break

                tx_msg_index = (args.start_msg_index + frame_index) & 0xFF
                tx_bytes = build_query_frame(tx_msg_index)
                rx_bytes = spi.transfer(tx_bytes)
                parsed_reply = parse_reply_frame(rx_bytes)
                wall_time = datetime.now().astimezone().isoformat(timespec="milliseconds")
                lines = format_frame_lines(
                    parsed_reply=parsed_reply,
                    wall_time=wall_time,
                    elapsed_sec=elapsed_sec,
                    frame_index=frame_index,
                    tx_msg_index=tx_msg_index,
                    tx_bytes=tx_bytes,
                    rx_bytes=rx_bytes,
                    include_hex=args.hex,
                )
                print_lines(lines)
                write_lines(log_file, lines)
                frame_index += 1
    except KeyboardInterrupt:
        print("Stopped by user")
        return 0
    except FileNotFoundError:
        print(f"SPI device not found: {args.device}", file=sys.stderr)
        return 1
    except PermissionError:
        print(f"Permission denied when opening SPI device: {args.device}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"SPI transfer failed: {exc}", file=sys.stderr)
        return 1
    except (struct.error, ValueError) as exc:
        print(f"Reply parse failed: {exc}", file=sys.stderr)
        return 1

    return 0


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
