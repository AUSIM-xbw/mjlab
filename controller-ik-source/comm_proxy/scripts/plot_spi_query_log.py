#!/usr/bin/env python3
"""Parse SPI query logs and draw per-joint line charts."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path


FRAME_RE = re.compile(
    r"^\[FRAME\] "
    r"wall_time=(?P<wall_time>\S+) "
    r"elapsed_sec=(?P<elapsed_sec>[-+0-9.eE]+) "
    r"frame_index=(?P<frame_index>\d+) "
    r"tx_msg_index=(?P<tx_msg_index>\d+) "
    r"expected_rx_msg_index=(?P<expected_rx_msg_index>\d+)$"
)
RX_HEADER_RE = re.compile(
    r"^\[RX SPI\] msg_index=(?P<msg_index>\d+) reserved_len=(?P<reserved_len>\d+)$"
)
MOTOR_RE = re.compile(
    r"^\[RX SPI\]\s+"
    r"(?P<group>motor_[a-z_]+)\[(?P<slot>\d+)\] "
    r"joint_name=(?P<joint_name>\S+) "
    r"expected_motor_id=(?P<expected_motor_id>\d+) "
    r"motor_id=(?P<motor_id>\d+) "
    r"errcode=0x(?P<errcode>[0-9A-Fa-f]{2}) "
    r"pos=(?P<pos>[-+0-9.eE]+) "
    r"vel=(?P<vel>[-+0-9.eE]+) "
    r"tor=(?P<tor>[-+0-9.eE]+) "
    r"temp=(?P<temp>[-+0-9.eE]+)$"
)

GROUP_NAME_MAP = {
    "motor_left": "left",
    "motor_right": "right",
    "motor_chassis": "chassis",
    "motor_head": "head",
    "motor_waist": "waist",
}
VALID_METRICS = ("pos", "vel", "tor", "temp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse spi_query_logger.py logs and draw per-joint plots.",
    )
    parser.add_argument("--input", required=True, help="Path to the structured SPI text log")
    parser.add_argument("--output", default="", help="Output image path; defaults next to the log")
    parser.add_argument(
        "--group",
        action="append",
        choices=sorted(GROUP_NAME_MAP.values()),
        help="Only plot one group; repeat to keep multiple groups",
    )
    parser.add_argument(
        "--joints",
        nargs="+",
        default=[],
        help="Only plot these joints",
    )
    parser.add_argument(
        "--metrics",
        default="pos,vel,tor,temp",
        help="Comma-separated metrics to plot: pos,vel,tor,temp",
    )
    parser.add_argument(
        "--use-frame-index",
        action="store_true",
        help="Use frame_index instead of elapsed_sec as the x axis",
    )
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Keep points whose errcode is nonzero or whose motor_id mismatches expected_motor_id",
    )
    return parser.parse_args()


def validate_metrics(metric_arg: str) -> list[str]:
    metrics = [item.strip() for item in metric_arg.split(",") if item.strip()]
    if not metrics:
        raise ValueError("--metrics cannot be empty")
    invalid = [item for item in metrics if item not in VALID_METRICS]
    if invalid:
        raise ValueError(
            f"unsupported metrics: {', '.join(invalid)}; use only {', '.join(VALID_METRICS)}"
        )
    return metrics


def resolve_output_path(input_path: Path, output_arg: str) -> Path:
    if output_arg:
        return Path(output_arg).expanduser()
    return input_path.with_suffix(".png")


def load_samples(log_path: Path) -> tuple[list[dict[str, object]], int]:
    samples: list[dict[str, object]] = []
    frame_count = 0
    current_frame: dict[str, object] | None = None
    current_rx_msg_index: int | None = None

    with open(log_path, "r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line:
                continue

            frame_match = FRAME_RE.match(line)
            if frame_match:
                current_frame = {
                    "wall_time": frame_match.group("wall_time"),
                    "elapsed_sec": float(frame_match.group("elapsed_sec")),
                    "frame_index": int(frame_match.group("frame_index")),
                    "tx_msg_index": int(frame_match.group("tx_msg_index")),
                    "expected_rx_msg_index": int(frame_match.group("expected_rx_msg_index")),
                }
                current_rx_msg_index = None
                continue

            rx_header_match = RX_HEADER_RE.match(line)
            if rx_header_match:
                if current_frame is None:
                    raise ValueError(f"line {line_number}: RX header without a frame header")
                current_rx_msg_index = int(rx_header_match.group("msg_index"))
                continue

            motor_match = MOTOR_RE.match(line)
            if motor_match:
                if current_frame is None:
                    raise ValueError(f"line {line_number}: motor line without a frame header")
                struct_group = motor_match.group("group")
                samples.append(
                    {
                        **current_frame,
                        "rx_msg_index": current_rx_msg_index,
                        "group": GROUP_NAME_MAP[struct_group],
                        "struct_group": struct_group,
                        "slot": int(motor_match.group("slot")),
                        "joint_name": motor_match.group("joint_name"),
                        "expected_motor_id": int(motor_match.group("expected_motor_id")),
                        "motor_id": int(motor_match.group("motor_id")),
                        "errcode": int(motor_match.group("errcode"), 16),
                        "pos": float(motor_match.group("pos")),
                        "vel": float(motor_match.group("vel")),
                        "tor": float(motor_match.group("tor")),
                        "temp": float(motor_match.group("temp")),
                    }
                )
                continue

            if line == "[END_FRAME]":
                if current_frame is None:
                    raise ValueError(f"line {line_number}: END_FRAME without a frame header")
                frame_count += 1
                current_frame = None
                current_rx_msg_index = None
                continue

    return samples, frame_count


def filter_samples(
    samples: list[dict[str, object]],
    selected_groups: set[str],
    selected_joints: set[str],
    include_invalid: bool,
) -> list[dict[str, object]]:
    filtered: list[dict[str, object]] = []
    for sample in samples:
        if sample["group"] not in selected_groups:
            continue
        if selected_joints and sample["joint_name"] not in selected_joints:
            continue
        if not include_invalid:
            if sample["errcode"] != 0:
                continue
            if sample["motor_id"] != sample["expected_motor_id"]:
                continue
        filtered.append(sample)
    return filtered


def build_series(
    samples: list[dict[str, object]],
    metrics: list[str],
    use_frame_index: bool,
) -> dict[str, dict[str, list[float]]]:
    series: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"x": []})
    for joint_name in {sample["joint_name"] for sample in samples}:
        for metric in metrics:
            series[str(joint_name)][metric] = []

    for sample in samples:
        joint_name = str(sample["joint_name"])
        x_value = float(sample["frame_index"] if use_frame_index else sample["elapsed_sec"])
        series[joint_name]["x"].append(x_value)
        for metric in metrics:
            series[joint_name][metric].append(float(sample[metric]))
    return series


def plot_series(
    series: dict[str, dict[str, list[float]]],
    metrics: list[str],
    use_frame_index: bool,
    output_path: Path,
    title: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install python3-matplotlib first."
        ) from exc

    joint_names = sorted(series.keys())
    if not joint_names:
        raise ValueError("no data points left after filtering")

    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(15, max(4, 3.2 * len(metrics))),
        sharex=True,
    )
    if len(metrics) == 1:
        axes = [axes]

    for axis, metric in zip(axes, metrics, strict=False):
        for joint_name in joint_names:
            axis.plot(
                series[joint_name]["x"],
                series[joint_name][metric],
                linewidth=1.0,
                label=joint_name,
            )
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("frame_index" if use_frame_index else "elapsed_sec")
    axes[0].set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        fig.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))
    else:
        fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()

    try:
        metrics = validate_metrics(args.metrics)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    input_path = Path(args.input).expanduser()
    output_path = resolve_output_path(input_path, args.output)

    if not input_path.is_file():
        print(f"Input log file not found: {input_path}", file=sys.stderr)
        return 1

    try:
        samples, frame_count = load_samples(input_path)
        filtered = filter_samples(
            samples=samples,
            selected_groups=set(args.group) if args.group else set(GROUP_NAME_MAP.values()),
            selected_joints=set(args.joints),
            include_invalid=args.include_invalid,
        )
        series = build_series(
            samples=filtered,
            metrics=metrics,
            use_frame_index=args.use_frame_index,
        )
        title = f"{input_path.name} | frames={frame_count} | points={len(filtered)}"
        plot_series(
            series=series,
            metrics=metrics,
            use_frame_index=args.use_frame_index,
            output_path=output_path,
            title=title,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Failed to plot log: {exc}", file=sys.stderr)
        return 1

    print(f"Parsed frames : {frame_count}")
    print(f"Used samples  : {len(filtered)}")
    print(f"Output image  : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
