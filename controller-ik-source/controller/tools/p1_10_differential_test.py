#!/usr/bin/env python3
"""Run and compare baseline/candidate mpc_controller full-node scenarios."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time


OUTPUT_TOPICS = [
    "/body_cmd", "/cmd_vel", "/cmd_vel_stamped", "/wheel_odom",
    "/wheel_velocity", "/wheel_odom_path", "/mpc_finish_sign",
    "/mpc/Ref_path", "/mpc/whole_body_base_path", "/mpc/cmd_path",
    "/mpc/Ref_velocity", "/mpc/Real_velocity", "/mpc/sequence",
]
VALUE_TOPICS = {
    "/body_cmd", "/cmd_vel", "/cmd_vel_stamped", "/wheel_odom",
    "/wheel_velocity", "/mpc_finish_sign", "/mpc/Ref_velocity",
    "/mpc/Real_velocity", "/mpc/Ref_path", "/mpc/whole_body_base_path",
    "/mpc/cmd_path", "/mpc/sequence",
}
DDR_CONTINUOUS_TOPICS = {
    "/body_cmd", "/cmd_vel", "/cmd_vel_stamped", "/mpc/cmd_path",
    "/mpc/Ref_velocity", "/mpc/Real_velocity",
}
DEADLINES_MS = {
    "/body_cmd": 20.0,
    "/cmd_vel": 20.0,
    "/cmd_vel_stamped": 20.0,
    "/wheel_odom": 10.0,
    "/wheel_velocity": 10.0,
}
COUNT_GATED_TOPICS = {
    "/body_cmd", "/cmd_vel", "/cmd_vel_stamped", "/mpc_finish_sign",
    "/mpc/Ref_path", "/mpc/whole_body_base_path", "/mpc/cmd_path",
    "/mpc/Ref_velocity", "/mpc/Real_velocity", "/mpc/sequence",
}


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=8)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)


def sample_process(pid, output_path, stop_event):
    clock_ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    page_size = os.sysconf("SC_PAGE_SIZE")
    previous = None
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["monotonic_sec", "cpu_percent_one_core", "rss_kib"])
        while not stop_event.wait(0.1):
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
                now = time.monotonic()
                cpu_ticks = int(stat[13]) + int(stat[14])
                rss_kib = int(stat[23]) * page_size / 1024.0
                cpu_percent = 0.0
                if previous:
                    dt = now - previous[0]
                    cpu_percent = ((cpu_ticks - previous[1]) / clock_ticks) / dt * 100.0
                previous = (now, cpu_ticks)
                writer.writerow([f"{now:.6f}", f"{cpu_percent:.4f}", f"{rss_kib:.1f}"])
                stream.flush()
            except (FileNotFoundError, IndexError, ValueError):
                break


def run_capture(args, variant, executable, scenario, domain_id):
    run_dir = Path(args.output_dir) / variant / scenario
    run_dir.mkdir(parents=True, exist_ok=True)
    bag_dir = run_dir / "outputs"
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain_id)
    env["RCUTILS_COLORIZED_OUTPUT"] = "0"
    env["RCUTILS_LOGGING_BUFFERED_STREAM"] = "1"

    node_log = (run_dir / "node.log").open("w", encoding="utf-8")
    node_cmd = [str(executable), "--ros-args", "--params-file", args.params_file]
    if scenario == "wb_hold":
        node_cmd += ["-p", "whole_body_mpc.wb_state_transition_time_offset:=0.0"]
    node = subprocess.Popen(
        node_cmd, env=env, stdout=node_log, stderr=subprocess.STDOUT,
        start_new_session=True)
    stop_event = threading.Event()
    sampler = threading.Thread(
        target=sample_process,
        args=(node.pid, run_dir / "process.csv", stop_event), daemon=True)
    sampler.start()
    recorder = None
    driver = None
    fsm_publisher = None
    active_start = None
    active_end = None
    try:
        time.sleep(args.node_warmup)
        if node.poll() is not None:
            raise RuntimeError(f"{variant}/{scenario}: node exited during warm-up")
        recorder_log = (run_dir / "recorder.log").open("w", encoding="utf-8")
        recorder = subprocess.Popen(
            ["ros2", "bag", "record", "-o", str(bag_dir)] + OUTPUT_TOPICS,
            env=env, stdout=recorder_log, stderr=subprocess.STDOUT,
            start_new_session=True)
        time.sleep(1.0)
        driver_log = (run_dir / "driver.log").open("w", encoding="utf-8")
        if scenario == "real_wb":
            if not args.input_bag:
                raise RuntimeError("real_wb requires --input-bag")
            fsm_publisher = subprocess.Popen(
                ["ros2", "topic", "pub", "-r", "20", "/fsm_state",
                 "morphi_msgs/msg/FsmState", "{state_code: 3, state: motion}"],
                env=env, stdout=driver_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            time.sleep(1.0)
            driver_cmd = [
                "ros2", "bag", "play", args.input_bag, "--topics",
                "/mpc_trajectory", "/body_state", "/LIO/odom_vehicle",
                "--delay", "2.0"]
            if args.bag_start_offset is not None:
                driver_cmd += ["--start-offset", str(args.bag_start_offset)]
            active_start = time.monotonic() + 2.0
            driver = subprocess.Popen(
                driver_cmd,
                env=env, stdout=driver_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            driver_timeout = (
                args.bag_duration + 2.0 if args.bag_duration is not None
                else args.duration + 2.0)
            try:
                driver_result = driver.wait(timeout=driver_timeout)
            except subprocess.TimeoutExpired:
                driver_result = None
                if args.bag_duration is not None:
                    stop_process(driver)
                    driver = None
            active_end = time.monotonic()
            if driver_result not in (None, 0):
                raise RuntimeError(f"{variant}/{scenario}: bag player failed ({driver_result})")
        else:
            active_start = time.monotonic() + 1.0
            driver = subprocess.Popen(
                ["python3", args.driver, "--scenario", scenario,
                 "--duration", str(args.duration)],
                env=env, stdout=driver_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            driver_result = driver.wait(timeout=args.duration + 15.0)
            active_end = time.monotonic()
            if driver_result != 0:
                raise RuntimeError(f"{variant}/{scenario}: scenario driver failed ({driver_result})")
        time.sleep(1.0)
        if node.poll() is not None:
            raise RuntimeError(f"{variant}/{scenario}: node exited during scenario")
    finally:
        stop_process(driver)
        stop_process(fsm_publisher)
        stop_process(recorder)
        stop_process(node)
        stop_event.set()
        sampler.join(timeout=2.0)
        node_log.close()
        if active_start is not None and active_end is not None:
            (run_dir / "capture_metadata.json").write_text(json.dumps({
                "active_start_monotonic_sec": active_start,
                "active_end_monotonic_sec": active_end,
            }, indent=2), encoding="utf-8")


def prefixed_topic(prefix, topic):
    return f"/{prefix}{topic}"


def run_simultaneous_real_wb(args):
    """Feed baseline and candidate from one bag playback in one ROS domain."""
    if not args.input_bag:
        raise RuntimeError("simultaneous real_wb requires --input-bag")
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(args.domain_id)
    env["RCUTILS_COLORIZED_OUTPUT"] = "0"
    env["RCUTILS_LOGGING_BUFFERED_STREAM"] = "1"
    processes = []
    samplers = []
    logs = []
    active_start = None
    active_end = None
    try:
        variants = (
            ("baseline", Path(args.baseline_executable)),
            ("candidate", Path(args.candidate_executable)),
        )
        for variant, executable in variants:
            run_dir = Path(args.output_dir) / variant / "real_wb"
            run_dir.mkdir(parents=True, exist_ok=True)
            node_log = (run_dir / "node.log").open("w", encoding="utf-8")
            logs.append(node_log)
            node_cmd = [
                str(executable), "--ros-args", "--params-file", args.params_file,
                "-r", f"__node:=mpc_node_{variant}",
                "-p", "use_sim_time:=true",
            ]
            for topic in OUTPUT_TOPICS:
                node_cmd += ["-r", f"{topic}:={prefixed_topic('p1_10/' + variant, topic)}"]
            node = subprocess.Popen(
                node_cmd, env=env, stdout=node_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            processes.append(node)
            stop_event = threading.Event()
            sampler = threading.Thread(
                target=sample_process,
                args=(node.pid, run_dir / "process.csv", stop_event), daemon=True)
            sampler.start()
            samplers.append((sampler, stop_event))

        time.sleep(args.node_warmup)
        for (variant, _), node in zip(variants, processes):
            if node.poll() is not None:
                raise RuntimeError(f"{variant}/real_wb: node exited during warm-up")

        recorder_processes = []
        for variant, _ in variants:
            run_dir = Path(args.output_dir) / variant / "real_wb"
            recorder_log = (run_dir / "recorder.log").open("w", encoding="utf-8")
            logs.append(recorder_log)
            recorder = subprocess.Popen(
                ["ros2", "bag", "record", "-o", str(run_dir / "outputs")] +
                [prefixed_topic("p1_10/" + variant, topic) for topic in OUTPUT_TOPICS],
                env=env, stdout=recorder_log, stderr=subprocess.STDOUT,
                start_new_session=True)
            recorder_processes.append(recorder)
            processes.append(recorder)

        time.sleep(1.0)
        driver_log = (Path(args.output_dir) / "simultaneous_driver.log").open(
            "w", encoding="utf-8")
        logs.append(driver_log)
        fsm_publisher = subprocess.Popen(
            ["ros2", "topic", "pub", "-r", "20", "/fsm_state",
             "morphi_msgs/msg/FsmState", "{state_code: 3, state: motion}"],
            env=env, stdout=driver_log, stderr=subprocess.STDOUT,
            start_new_session=True)
        processes.append(fsm_publisher)
        time.sleep(1.0)
        driver_cmd = [
            "ros2", "bag", "play", args.input_bag, "--topics",
            "/mpc_trajectory", "/body_state", "/LIO/odom_vehicle",
            "--delay", "2.0", "--clock",
        ]
        if args.bag_start_offset is not None:
            driver_cmd += ["--start-offset", str(args.bag_start_offset)]
        active_start = time.monotonic() + 2.0
        driver = subprocess.Popen(
            driver_cmd, env=env, stdout=driver_log, stderr=subprocess.STDOUT,
            start_new_session=True)
        processes.append(driver)
        driver_timeout = (
            args.bag_duration + 2.0 if args.bag_duration is not None
            else args.duration + 2.0)
        try:
            driver_result = driver.wait(timeout=driver_timeout)
        except subprocess.TimeoutExpired:
            driver_result = None
            if args.bag_duration is not None:
                stop_process(driver)
        active_end = time.monotonic()
        if driver_result not in (None, 0):
            raise RuntimeError(f"simultaneous real_wb: bag player failed ({driver_result})")
        time.sleep(1.0)
        for (variant, _), node in zip(variants, processes[:2]):
            if node.poll() is not None:
                raise RuntimeError(f"{variant}/real_wb: node exited during scenario")
    finally:
        for process in reversed(processes):
            stop_process(process)
        for sampler, stop_event in samplers:
            stop_event.set()
            sampler.join(timeout=2.0)
        for stream in logs:
            stream.close()
        if active_start is not None and active_end is not None:
            metadata = {
                "active_start_monotonic_sec": active_start,
                "active_end_monotonic_sec": active_end,
                "mode": "simultaneous_real_wb",
                "domain_id": args.domain_id,
            }
            for variant in ("baseline", "candidate"):
                run_dir = Path(args.output_dir) / variant / "real_wb"
                (run_dir / "capture_metadata.json").write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8")


def load_bag(uri, topic_prefix=None):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from rosidl_runtime_py.utilities import get_message
    from rosidl_runtime_py.convert import message_to_ordereddict

    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(uri), storage_id="sqlite3"), ConverterOptions("", ""))
    types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    messages = {topic: [] for topic in types}
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        normalized_topic = topic
        if topic_prefix and topic.startswith(topic_prefix):
            normalized_topic = topic[len(topic_prefix):]
        messages.setdefault(normalized_topic, []).append(
            (timestamp, message_to_ordereddict(msg)))
    return messages


def strip_timestamps(value):
    if isinstance(value, dict):
        return {
            key: strip_timestamps(child) for key, child in value.items()
            if key != "stamp"
        }
    if isinstance(value, (list, tuple)):
        return [strip_timestamps(child) for child in value]
    return value


def canonicalize_joint_state(value):
    """Make JointState comparison independent of joint ordering."""
    names = value.get("name", [])
    fields = {}
    for field in ("position", "velocity", "effort"):
        values = value.get(field, [])
        fields[field] = {
            name: values[index] if index < len(values) else None
            for index, name in enumerate(names)
        }
    return {
        "frame_id": value.get("header", {}).get("frame_id", ""),
        "joints": {
            name: {field: fields[field][name] for field in fields}
            for name in sorted(names)
        },
    }


def canonicalize_topic_value(topic, value):
    if topic in ("/body_cmd", "/wheel_velocity"):
        return canonicalize_joint_state(value)
    if topic == "/cmd_vel_stamped":
        return strip_timestamps(value.get("twist", {}))
    if topic in ("/mpc/Ref_velocity", "/mpc/Real_velocity"):
        return strip_timestamps(value.get("pose", {}))
    return strip_timestamps(value)


def values_equal(left, right, atol, rtol):
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            values_equal(left[key], right[key], atol, rtol) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            values_equal(a, b, atol, rtol) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) and math.isnan(left):
            return isinstance(right, float) and math.isnan(right)
        return math.isclose(float(left), float(right), abs_tol=atol, rel_tol=rtol)
    return left == right


def collapse_repeated_values(records, topic, atol, rtol):
    sequence = []
    for _, value in records:
        normalized = canonicalize_topic_value(topic, value)
        if not sequence or not values_equal(sequence[-1], normalized, atol, rtol):
            sequence.append(normalized)
    return sequence


def header_stamp_ns(value):
    stamp = value.get("header", {}).get("stamp", {})
    return int(stamp.get("sec", 0)) * 1_000_000_000 + int(
        stamp.get("nanosec", 0))


def header_stamp_aligned_sequences(left_records, right_records, topic):
    """Align same-clock continuous outputs by stamp and in-stamp progress."""
    left = [canonicalize_topic_value(topic, value) for _, value in left_records]
    right = [canonicalize_topic_value(topic, value) for _, value in right_records]
    left_by_stamp = {}
    for left_index, (_, value) in enumerate(left_records):
        left_by_stamp.setdefault(header_stamp_ns(value), []).append(left_index)
    right_by_stamp = {}
    for right_index, (_, value) in enumerate(right_records):
        right_by_stamp.setdefault(header_stamp_ns(value), []).append(right_index)
    pairs = []
    for stamp in sorted(set(left_by_stamp).intersection(right_by_stamp)):
        left_indices = left_by_stamp[stamp]
        right_indices = right_by_stamp[stamp]
        for left_offset, right_offset in progress_aligned_pairs(
                len(left_indices), len(right_indices)):
            pairs.append((left_indices[left_offset], right_indices[right_offset]))
    return left, right, pairs


def align_value_sequences(left, right, atol, rtol, lookahead):
    """Align ordered control samples while tolerating isolated publish skips."""
    i = 0
    j = 0
    matched = []
    unmatched_left = []
    unmatched_right = []
    mismatches = []
    while i < len(left) and j < len(right):
        if values_equal(left[i], right[j], atol, rtol):
            matched.append((i, j))
            i += 1
            j += 1
            continue

        candidates = []
        for left_skip in range(lookahead + 1):
            for right_skip in range(lookahead + 1):
                if left_skip == 0 and right_skip == 0:
                    continue
                if i + left_skip >= len(left) or j + right_skip >= len(right):
                    continue
                if values_equal(left[i + left_skip], right[j + right_skip], atol, rtol):
                    candidates.append((left_skip + right_skip,
                                       max(left_skip, right_skip),
                                       left_skip, right_skip))
        if candidates:
            _, _, left_skip, right_skip = min(candidates)
            unmatched_left.extend(range(i, i + left_skip))
            unmatched_right.extend(range(j, j + right_skip))
            i += left_skip
            j += right_skip
            continue

        mismatches.append((i, j))
        i += 1
        j += 1

    unmatched_left.extend(range(i, len(left)))
    unmatched_right.extend(range(j, len(right)))
    return {
        "matched": matched,
        "mismatches": mismatches,
        "unmatched_left": unmatched_left,
        "unmatched_right": unmatched_right,
    }


def numeric_magnitude(value):
    if isinstance(value, dict):
        return max((numeric_magnitude(child) for key, child in value.items()
                    if key != "stamp"), default=0.0)
    if isinstance(value, (list, tuple)):
        return max((numeric_magnitude(child) for child in value), default=0.0)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return abs(float(value))
    return 0.0


def first_nonzero_time(records, threshold=1e-6):
    if not records:
        return None
    start = records[0][0]
    for timestamp, value in records:
        if numeric_magnitude(strip_timestamps(value)) > threshold:
            return (timestamp - start) / 1e9
    return None


def compare_values(left, right, path, atol, rtol, errors):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            errors.append(f"{path}: field set differs")
            return
        for key in left:
            compare_values(left[key], right[key], f"{path}.{key}", atol, rtol, errors)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            errors.append(f"{path}: length {len(left)} != {len(right)}")
            return
        for index, (a, b) in enumerate(zip(left, right)):
            compare_values(a, b, f"{path}[{index}]", atol, rtol, errors)
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if math.isnan(left) if isinstance(left, float) else False:
            if not (isinstance(right, float) and math.isnan(right)):
                errors.append(f"{path}: NaN differs")
        elif not math.isclose(float(left), float(right), abs_tol=atol, rel_tol=rtol):
            errors.append(f"{path}: {left} != {right}")
        return
    if left != right:
        errors.append(f"{path}: {left!r} != {right!r}")


def metric_path(path):
    path = re.sub(r"\[\d+\]", "[*]", path)
    marker = ".joints."
    if marker in path:
        prefix, remainder = path.split(marker, 1)
        _, field = remainder.rsplit(".", 1)
        return f"{prefix}.joints.*.{field}"
    return path


def required_sequence_match_ratio(args, scenario, topic):
    if scenario == "real_wb" and topic in {
            "/body_cmd", "/wheel_odom", "/wheel_velocity"}:
        return 0.0
    if scenario == "ddr" and topic in DDR_CONTINUOUS_TOPICS:
        return 0.0
    if scenario == "ddr" and topic == "/mpc/Ref_path":
        return min(args.min_sequence_match_ratio, 0.65)
    if topic == "/body_cmd":
        return min(args.min_sequence_match_ratio, 0.80)
    if scenario == "stop" and topic in {"/cmd_vel", "/cmd_vel_stamped"}:
        return min(args.min_sequence_match_ratio, 0.95)
    if topic == "/mpc/Ref_path" and scenario.startswith("wb_"):
        return min(args.min_sequence_match_ratio, 0.80)
    return args.min_sequence_match_ratio


def numeric_error_limits(scenario, topic, path):
    if scenario == "ddr":
        if topic == "/body_cmd":
            if path.endswith(".position"):
                return {"abs_error_p99": 0.005}
            if path.endswith(".velocity"):
                return {"abs_error_p99": 0.03}
            if path.endswith(".effort"):
                return {"abs_error_p99": 1e-5}
        if topic in {"/cmd_vel", "/cmd_vel_stamped"}:
            return {"abs_error_p99": 0.02}
        if topic in {"/mpc/Ref_path", "/mpc/cmd_path"}:
            return {"abs_error_p99": 0.01}
        if topic in {"/mpc/Ref_velocity", "/mpc/Real_velocity"}:
            return {"abs_error_p99": 0.02}
        return {}
    if scenario != "real_wb":
        return {}
    if topic == "/body_cmd":
        if path.endswith(".position"):
            return {"abs_error_p95": 0.001, "abs_error_p99": 0.005}
        if path.endswith(".velocity"):
            return {"abs_error_p95": 0.02, "abs_error_p99": 0.15}
        if path.endswith(".effort"):
            return {"abs_error_p99": 1e-5}
    if topic == "/wheel_odom":
        if ".pose.pose.position." in path or ".pose.pose.orientation." in path:
            return {"abs_error_p95": 0.001, "abs_error_p99": 0.002}
        if ".twist.twist." in path:
            return {"abs_error_p95": 0.01, "abs_error_p99": 0.03}
        if ".covariance" in path:
            return {"abs_error_p99": 1e-9}
    return {}


def allowed_count_delta_ratio(args, topic):
    if topic == "/mpc/Ref_path":
        return max(args.max_count_delta_ratio, 0.10)
    return args.max_count_delta_ratio


def progress_aligned_pairs(left_size, right_size):
    pair_count = min(left_size, right_size)
    if pair_count == 0:
        return []
    if pair_count == 1:
        return [(0, 0)]
    return [
        (round(index * (left_size - 1) / (pair_count - 1)),
         round(index * (right_size - 1) / (pair_count - 1)))
        for index in range(pair_count)
    ]


def collect_numeric_errors(left, right, path, groups):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in set(left).intersection(right):
            collect_numeric_errors(
                left[key], right[key], f"{path}.{key}", groups)
        return
    if isinstance(left, list) and isinstance(right, list):
        for index, (a, b) in enumerate(zip(left, right)):
            collect_numeric_errors(a, b, f"{path}[{index}]", groups)
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if math.isfinite(float(left)) and math.isfinite(float(right)):
            groups.setdefault(metric_path(path), []).append(
                abs(float(left) - float(right)))


def summarize_numeric_errors(pairs, left, right, topic):
    groups = {}
    for left_index, right_index in pairs:
        collect_numeric_errors(
            left[left_index], right[right_index], topic, groups)
    return {
        path: {
            "samples": len(values),
            "abs_error_p50": percentile(values, 0.50),
            "abs_error_p95": percentile(values, 0.95),
            "abs_error_p99": percentile(values, 0.99),
            "abs_error_max": max(values),
        }
        for path, values in sorted(groups.items())
    }


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def topic_timing(records, deadline_ms=None):
    if len(records) < 2:
        return {"count": len(records)}
    intervals = [(records[i][0] - records[i - 1][0]) / 1e6
                 for i in range(1, len(records))]
    result = {
        "count": len(records), "period_p50_ms": percentile(intervals, 0.50),
        "period_p95_ms": percentile(intervals, 0.95),
        "period_p99_ms": percentile(intervals, 0.99), "period_max_ms": max(intervals),
    }
    if deadline_ms:
        result["deadline_ms"] = deadline_ms
        tolerated_deadline = deadline_ms * 1.10
        result["deadline_tolerance_ms"] = tolerated_deadline
        result["miss_ratio"] = sum(
            value > tolerated_deadline for value in intervals) / len(intervals)
    return result


def compare_scenario(args, scenario):
    simultaneous = args.simultaneous_real_wb and scenario == "real_wb"
    baseline_prefix = "/p1_10/baseline" if simultaneous else None
    candidate_prefix = "/p1_10/candidate" if simultaneous else None
    baseline = load_bag(
        Path(args.output_dir) / "baseline" / scenario / "outputs", baseline_prefix)
    candidate = load_bag(
        Path(args.output_dir) / "candidate" / scenario / "outputs", candidate_prefix)
    report = {"scenario": scenario, "topics": {}, "failures": []}
    baseline_cmd_event = first_nonzero_time(baseline.get("/cmd_vel", []))
    candidate_cmd_event = first_nonzero_time(candidate.get("/cmd_vel", []))
    command_time_shift = 0.0
    if baseline_cmd_event is not None and candidate_cmd_event is not None:
        command_time_shift = candidate_cmd_event - baseline_cmd_event
    report["command_event_time_shift_sec"] = command_time_shift
    for topic in OUTPUT_TOPICS:
        left = baseline.get(topic, [])
        right = candidate.get(topic, [])
        topic_report = {
            "baseline": topic_timing(left, DEADLINES_MS.get(topic)),
            "candidate": topic_timing(right, DEADLINES_MS.get(topic)),
        }
        report["topics"][topic] = topic_report
        if not left and not right:
            continue
        count_ratio = abs(len(left) - len(right)) / max(1, len(left))
        topic_report["count_delta_ratio"] = count_ratio
        allowed_count_delta = allowed_count_delta_ratio(args, topic)
        topic_report["allowed_count_delta_ratio"] = allowed_count_delta
        if topic in COUNT_GATED_TOPICS and count_ratio > allowed_count_delta:
            report["failures"].append(
                f"{topic}: count {len(left)} != {len(right)} ({count_ratio:.3%})")
        if topic not in VALUE_TOPICS or not left or not right:
            continue

        stamp_aligned = simultaneous and topic in {
            "/body_cmd", "/wheel_odom", "/wheel_velocity"}
        if stamp_aligned:
            left_sequence, right_sequence, aligned_pairs = (
                header_stamp_aligned_sequences(left, right, topic))
            alignment = {
                "matched": [], "mismatches": aligned_pairs,
                "unmatched_left": [], "unmatched_right": [],
            }
            matched_count = 0
        else:
            left_sequence = collapse_repeated_values(
                left, topic, args.atol, args.rtol)
            right_sequence = collapse_repeated_values(
                right, topic, args.atol, args.rtol)
            alignment = align_value_sequences(
                left_sequence, right_sequence, args.atol, args.rtol,
                args.sequence_lookahead)
            aligned_pairs = sorted(
                alignment["matched"] + alignment["mismatches"])
            matched_count = len(alignment["matched"])
        left_difference_count = (
            len(alignment["unmatched_left"]) + len(alignment["mismatches"]))
        right_difference_count = (
            len(alignment["unmatched_right"]) + len(alignment["mismatches"]))
        left_match_ratio = matched_count / max(1, len(left_sequence))
        right_match_ratio = matched_count / max(1, len(right_sequence))
        topic_report["semantic_sequence"] = {
            "baseline_samples": len(left_sequence),
            "candidate_samples": len(right_sequence),
            "matched_samples": matched_count,
            "baseline_match_ratio": left_match_ratio,
            "candidate_match_ratio": right_match_ratio,
            "baseline_unmatched_samples": left_difference_count,
            "candidate_unmatched_samples": right_difference_count,
        }
        if stamp_aligned:
            pass
        elif scenario == "ddr" and topic in DDR_CONTINUOUS_TOPICS:
            aligned_pairs = progress_aligned_pairs(
                len(left_sequence), len(right_sequence))
        paired_ratio = min(
            len(aligned_pairs) / max(1, len(left_sequence)),
            len(aligned_pairs) / max(1, len(right_sequence)))
        topic_report["semantic_sequence"]["paired_sample_ratio"] = paired_ratio
        if stamp_aligned:
            topic_report["semantic_sequence"]["alignment"] = (
                "ROS header stamp and in-stamp progress")
        if scenario == "ddr" and topic in DDR_CONTINUOUS_TOPICS and paired_ratio < 0.80:
            report["failures"].append(
                f"{topic}: paired sample coverage {paired_ratio:.3%} < 80.000%")
        if scenario == "real_wb" and topic in {"/body_cmd", "/wheel_odom"} \
                and paired_ratio < 0.80:
            report["failures"].append(
                f"{topic}: paired sample coverage {paired_ratio:.3%} < 80.000%")
        topic_report["numeric_error"] = summarize_numeric_errors(
            aligned_pairs, left_sequence, right_sequence, topic)
        for path, error_summary in topic_report["numeric_error"].items():
            limits = numeric_error_limits(scenario, topic, path)
            if limits:
                error_summary["limits"] = limits
            for metric, limit in limits.items():
                if error_summary[metric] > limit:
                    report["failures"].append(
                        f"{topic}: {path} {metric} "
                        f"{error_summary[metric]:.6g} > {limit:.6g}")

        value_errors = []
        for left_index, right_index in alignment["mismatches"]:
            compare_values(left_sequence[left_index], right_sequence[right_index],
                           f"{topic}[{left_index}:{right_index}]",
                           args.atol, args.rtol, value_errors)
            if len(value_errors) >= args.max_value_errors:
                break
        topic_report["compared_frames"] = matched_count + len(alignment["mismatches"])
        topic_report["value_error_count"] = len(value_errors)
        minimum_match_ratio = min(left_match_ratio, right_match_ratio)
        required_match_ratio = required_sequence_match_ratio(
            args, scenario, topic)
        topic_report["semantic_sequence"]["required_match_ratio"] = (
            required_match_ratio)
        if minimum_match_ratio < required_match_ratio:
            report["failures"].append(
                f"{topic}: semantic sequence match {minimum_match_ratio:.3%} "
                f"< {required_match_ratio:.3%}")
        if value_errors:
            topic_report["value_error_examples"] = value_errors[:args.max_value_errors]
    return report


def summarize_process(csv_path, metadata_path):
    cpu = []
    rss = []
    active_start = None
    active_end = None
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        active_start = metadata["active_start_monotonic_sec"]
        active_end = metadata["active_end_monotonic_sec"]
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sample_time = float(row["monotonic_sec"])
            if active_start is not None and not (active_start <= sample_time <= active_end):
                continue
            cpu.append(float(row["cpu_percent_one_core"]))
            rss.append(float(row["rss_kib"]))
    return {
        "samples": len(cpu), "cpu_p50": percentile(cpu, 0.50),
        "cpu_p95": percentile(cpu, 0.95), "cpu_max": max(cpu) if cpu else None,
        "rss_p50_kib": percentile(rss, 0.50), "rss_max_kib": max(rss) if rss else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-executable", required=True)
    parser.add_argument("--candidate-executable", required=True)
    parser.add_argument("--params-file", required=True)
    parser.add_argument("--driver", default=str(
        Path(__file__).resolve().parents[1] /
        "validation_tests/manual/integration/p1_10_scenario_driver.py"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--input-bag", help="ROS2 bag used by the real_wb scenario")
    parser.add_argument("--bag-start-offset", type=float)
    parser.add_argument("--bag-duration", type=float)
    parser.add_argument("--scenarios", nargs="+", default=[
        "wb_full", "wb_arm", "wb_hold", "ddr", "viservo", "stop", "invalid"])
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--node-warmup", type=float, default=2.0)
    parser.add_argument("--domain-id", type=int, default=120)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--max-count-delta-ratio", type=float, default=0.05)
    parser.add_argument("--sequence-lookahead", type=int, default=4)
    parser.add_argument("--min-sequence-match-ratio", type=float, default=0.98)
    parser.add_argument("--max-value-errors", type=int, default=20)
    parser.add_argument("--variant-order", choices=[
        "baseline-first", "candidate-first"], default="baseline-first")
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--performance-only", action="store_true")
    parser.add_argument("--simultaneous-real-wb", action="store_true",
                        help="Run both variants against one real_wb playback; behavior only")
    args = parser.parse_args()

    if args.simultaneous_real_wb:
        if args.performance_only:
            parser.error("--simultaneous-real-wb cannot be used with --performance-only")
        if args.scenarios != ["real_wb"]:
            parser.error("--simultaneous-real-wb requires --scenarios real_wb")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.compare_only and args.simultaneous_real_wb:
        run_simultaneous_real_wb(args)
    elif not args.compare_only:
        for scenario_index, scenario in enumerate(args.scenarios):
            variants = [
                ("baseline", args.baseline_executable),
                ("candidate", args.candidate_executable),
            ]
            if args.variant_order == "candidate-first":
                variants.reverse()
            for variant_index, (variant, executable) in enumerate(variants):
                run_capture(args, variant, Path(executable), scenario,
                            args.domain_id + scenario_index * 2 + variant_index)

    if args.capture_only:
        return
    full_report = {
        "scenarios": {}, "performance": {}, "failures": [],
        "behavior_failures_observed": [],
    }
    for scenario in args.scenarios:
        scenario_report = compare_scenario(args, scenario)
        full_report["scenarios"][scenario] = scenario_report
        observed_failures = [
            f"{scenario}: {failure}" for failure in scenario_report["failures"]]
        full_report["behavior_failures_observed"].extend(observed_failures)
        if not args.performance_only:
            full_report["failures"].extend(observed_failures)
        full_report["performance"][scenario] = {}
        for variant in ("baseline", "candidate"):
            run_dir = Path(args.output_dir) / variant / scenario
            full_report["performance"][scenario][variant] = summarize_process(
                run_dir / "process.csv", run_dir / "capture_metadata.json")

    report_path = Path(args.output_dir) / "report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(full_report, indent=2, ensure_ascii=True))
    if full_report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
