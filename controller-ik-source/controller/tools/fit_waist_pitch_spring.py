#!/usr/bin/env python3
"""Fit the combined axial gas-spring force from a pitch-sweep capture.

Run offline in a ROS Python environment with numpy, pinocchio and PyYAML.
The bag is read without creating a ROS node.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as ET

from collect_waist_pitch_spring import (
    ARMS, BODY_TOPIC, JOINTS, PITCH, ROLL, YAW, controller_parameters, feedback_columns, stamp_ns,
)


class SpringGeometry:
    """The URDF closed-chain geometry used by completeParallelWaist, at roll=0."""

    def __init__(self, urdf, np, pin):
        self.np, self.pin = np, pin
        joints = {node.get("name"): node for node in ET.parse(urdf).getroot().findall("joint")}

        def vector(name, element="origin", attribute="xyz"):
            return np.fromstring(joints[name].find(element).get(attribute), sep=" ")

        self.pitch_origin = vector(PITCH)
        self.pitch_orientation = pin.rpy.rpyToMatrix(vector(PITCH, attribute="rpy"))
        self.pitch_axis = vector(PITCH, "axis")
        self.pitch_axis /= np.linalg.norm(self.pitch_axis)
        self.roll_origin = vector(ROLL)
        self.roll_orientation = pin.rpy.rpyToMatrix(vector(ROLL, attribute="rpy"))
        self.sides = []
        for side in ("left", "right"):
            prefix = f"waist_{side}_"
            slide = joints[prefix + "spring_slide_joint"].find("limit")
            self.sides.append((
                vector(prefix + "crank_joint"), vector(prefix + "rod_swing_x_joint"),
                vector(prefix + "rod_base_anchor_joint"), vector(prefix + "spring_upper_joint"),
                vector(prefix + "spring_slide_joint"), np.linalg.norm(vector(prefix + "rod_tip_joint")),
                (float(slide.get("lower")), float(slide.get("upper"))),
            ))

    def lengths(self, pitch):
        np = self.np
        pitch_rotation = self.pitch_orientation @ self.pin.exp3(self.pitch_axis * pitch)
        lengths = []
        for crank, swing, anchor, upper, original, rod_length, stroke in self.sides:
            torso_anchor = self.roll_orientation.T @ (
                pitch_rotation.T @ (anchor - self.pitch_origin) - self.roll_origin)
            delta = torso_anchor - crank
            cosine = delta[1] * swing[1] + delta[2] * swing[2]
            sine = -delta[1] * swing[2] + delta[2] * swing[1]
            radius = math.hypot(cosine, sine)
            rhs = (delta @ delta + swing @ swing - 2.0 * delta[0] * swing[0] - rod_length**2) / 2.0
            if radius < 1e-12 or abs(rhs) > radius + 1e-10:
                raise ValueError(f"parallel waist cannot close at pitch {pitch:.5f} rad and roll=0")
            phase = math.atan2(sine, cosine)
            angle = math.acos(float(np.clip(rhs / radius, -1.0, 1.0)))
            angles = [math.atan2(math.sin(a), math.cos(a)) for a in (phase + angle, phase - angle)]
            rotation = self.pin.exp3(np.array([min(angles, key=abs), 0.0, 0.0]))
            length = float(np.linalg.norm(crank + rotation @ (upper + original - crank) - upper))
            extension = length - np.linalg.norm(original)
            if not stroke[0] <= extension <= stroke[1]:
                raise ValueError(f"spring geometry is out of its URDF stroke range at pitch={pitch:.5f}")
            lengths.append(length)
        return np.asarray(lengths)

    def coefficient(self, pitch):
        step = 1e-5
        left, right = (self.lengths(pitch + step) - self.lengths(pitch - step)) / (2.0 * step)
        if abs(left - right) > 1e-5:
            raise ValueError(f"left/right pitch lever arms differ at {pitch:.5f}; aggregate force is not identifiable here")
        return float((left + right) / 2.0)


class Gravity:
    def __init__(self, urdf, params, np, pin):
        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf))
        calibration = params.get("forcectrl_processor", {}).get("dynamics_calibration", {})
        if calibration.get("enabled", False):
            inertias = calibration["inertial_parameters"]
            if set(inertias) != set(ARMS):
                raise ValueError("captured YAML must contain all 14 controller arm inertias")
            for name, values in inertias.items():
                values = np.asarray(values, dtype=float)
                if values.shape != (10,) or not np.isfinite(values).all():
                    raise ValueError(f"invalid arm inertia for {name}")
                self.model.inertias[self.model.getJointId(name)] = pin.Inertia.FromDynamicParameters(values)
        self.data = self.model.createData()
        self.neutral = pin.neutral(self.model)
        self.indices = {name: self.model.joints[self.model.getJointId(name)].idx_q for name in JOINTS}
        self.pitch_index = self.model.joints[self.model.getJointId(PITCH)].idx_v

    def pitch(self, positions):
        q = self.neutral.copy()
        for name, index in self.indices.items():
            q[index] = positions[name]
        return float(self.pin.computeGeneralizedGravity(self.model, self.data, q)[self.pitch_index])


def load_capture(folder):
    capture = json.loads((folder / "capture.json").read_text())
    if capture["schema"] != 1 or capture["status"] not in ("complete", "aborted"):
        raise ValueError("capture.json must be finalized and use schema 1")
    windows = capture["windows"]
    last_end = 0
    for window in windows:
        if not last_end < window["start_ns"] < window["end_ns"]:
            raise ValueError("capture windows are invalid or overlapping")
        last_end = window["end_ns"]
    if not windows:
        raise ValueError("no completed settled windows in this capture")
    for name in ("mpc_controller.yaml", "robot_description.urdf"):
        expected = capture["inputs"][name]["sha256"]
        actual = hashlib.sha256((folder / "configs" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"captured config digest mismatch: {name}")
    return capture


def read_body_states(path, topic):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import JointState

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("", ""))
    types = {entry.name: entry.type for entry in reader.get_all_topics_and_types()}
    if types.get(topic) != "sensor_msgs/msg/JointState":
        raise ValueError(f"bag does not contain {topic} as sensor_msgs/msg/JointState")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        _, raw, _ = reader.read_next()
        yield deserialize_message(raw, JointState)


def is_settled(positions, velocities, target, yaw, limits):
    return (abs(positions[PITCH] - target) <= limits["pitch_tol_rad"]
            and abs(positions[ROLL]) <= limits["roll_tol_rad"]
            and abs(positions[YAW] - yaw) <= limits["yaw_tol_rad"]
            and all(abs(positions[name]) <= limits["arm_tol_rad"] for name in ARMS)
            and max(map(abs, velocities.values())) <= limits["velocity_tol_rad_s"])


def summarize_windows(folder, capture, gravity, geometry, spring_threshold_rad=None):
    windows = capture["windows"]
    starts = [window["start_ns"] for window in windows]
    samples = [{} for _ in windows]
    limits = capture["static_checks"]
    window_limits = [dict(limits, pitch_tol_rad=window.get("pitch_tol_rad", limits["pitch_tol_rad"]))
                     for window in windows]
    for msg in read_body_states(folder / "bag", capture.get("body_topic", BODY_TOPIC)):
        stamp = stamp_ns(msg)
        index = bisect_right(starts, stamp) - 1
        if index < 0 or stamp > windows[index]["end_ns"]:
            continue
        try:
            positions, velocities, torque = feedback_columns(msg)
        except ValueError:
            continue
        if is_settled(positions, velocities, windows[index]["pitch_target_rad"], capture["fixed_yaw_rad"],
                      window_limits[index]):
            samples[index][stamp] = (positions, torque)

    rows = []
    for number, (window, frames) in enumerate(zip(windows, samples), start=1):
        row = {"window": number, **window, "bag_frames": len(frames)}
        rows.append(row)
        if (len(frames) < max(5, window["observed_frames"] // 2)
                or max(frames) - min(frames) < 0.8 * (window["end_ns"] - window["start_ns"])):
            row["rejected"] = "insufficient settled bag feedback"
            continue
        pitch = [q[PITCH] for q, _ in frames.values()]
        if max(pitch) - min(pitch) > window.get("pitch_span_rad", limits["pitch_span_rad"]):
            row["rejected"] = "pitch varied during the settled window"
            continue
        g = statistics.mean(gravity.pitch(q) for q, _ in frames.values())
        measured = statistics.mean(tau for _, tau in frames.values())
        q_mean = statistics.mean(pitch)
        if spring_threshold_rad is None:
            k = geometry.coefficient(q_mean)
        else:
            active_pitch = [q for q in pitch if q >= spring_threshold_rad]
            k = math.fsum(map(geometry.coefficient, active_pitch)) / len(pitch)
            row.update(pitch_min_rad=min(pitch), pitch_max_rad=max(pitch),
                       spring_active_frames=len(active_pitch), spring_active_fraction=len(active_pitch) / len(pitch))
        row.update(pitch_measured_rad=q_mean, gravity_pitch_nm=g, measured_pitch_nm=measured,
                   lever_arm_m_per_rad=k, spring_observed_nm=g - measured)
    return rows


def paired_angles(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not row.get("rejected") and row["direction"] in ("up", "down"):
            groups[row["pitch_target_rad"]][row["direction"]].append(row)
    pairs = []
    for angle, group in sorted(groups.items()):
        if not all(direction in group for direction in ("up", "down")):
            continue
        up, down = group["up"], group["down"]
        up_spring = statistics.mean(row["spring_observed_nm"] for row in up)
        down_spring = statistics.mean(row["spring_observed_nm"] for row in down)
        k = statistics.mean(statistics.mean(row["lever_arm_m_per_rad"] for row in part) for part in (up, down))
        if abs(k) <= 1e-5:
            continue
        spring = 0.5 * (up_spring + down_spring)
        pairs.append({"pitch_target_rad": angle, "up_windows": len(up), "down_windows": len(down),
                      "lever_arm_m_per_rad": k, "spring_observed_nm": spring,
                      "up_minus_down_nm": up_spring - down_spring,
                      "force_at_angle_n": spring / k})
    return pairs


def estimate_force(pairs):
    numerator = sum(row["lever_arm_m_per_rad"] * row["spring_observed_nm"] for row in pairs)
    denominator = sum(row["lever_arm_m_per_rad"]**2 for row in pairs)
    if denominator < 1e-10:
        raise ValueError("no usable up/down pitch pairs with nonzero lever arm")
    return numerator / denominator


def rmse(values):
    return math.sqrt(statistics.mean(value**2 for value in values))


def fit(folder, output, spring_threshold_rad=None):
    import numpy as np
    import pinocchio as pin

    capture = load_capture(folder)
    if spring_threshold_rad is None:
        spring_threshold_rad = capture.get("spring_fit_threshold_rad")
    if spring_threshold_rad is not None:
        if not math.isfinite(spring_threshold_rad) or spring_threshold_rad < 0.0:
            raise ValueError("spring threshold must be finite and nonnegative")
        zero = capture.get("guide", {}).get("zero_hold")
        if zero is not None:
            if not 0 < zero["start_ns"] < zero["end_ns"] < capture["windows"][0]["start_ns"]:
                raise ValueError("initial zero window is invalid or overlaps the sweep")
            capture = dict(capture, windows=[dict(zero, cycle=0, direction="guide", pitch_target_rad=0.0),
                                             *capture["windows"]])
    urdf = folder / "configs" / "robot_description.urdf"
    gravity = Gravity(urdf, controller_parameters(folder / "configs" / "mpc_controller.yaml"), np, pin)
    geometry = SpringGeometry(urdf, np, pin)
    rows = summarize_windows(folder, capture, gravity, geometry, spring_threshold_rad)
    pairs = paired_angles(rows)
    force = estimate_force(pairs)
    if not math.isfinite(force):
        raise ValueError("non-finite identification result")
    for row in rows:
        if not row.get("rejected"):
            k = row["lever_arm_m_per_rad"]
            row["spring_fit_nm"] = k * force
            row["predicted_pitch_hold_nm"] = row["gravity_pitch_nm"] - k * force
            row["hold_error_nm"] = row["predicted_pitch_hold_nm"] - row["measured_pitch_nm"]
    for pair in pairs:
        pair["spring_fit_nm"] = pair["lever_arm_m_per_rad"] * force
        pair["hold_error_nm"] = pair["spring_observed_nm"] - pair["spring_fit_nm"]

    loo_rmse = None
    if len(pairs) >= 2:
        loo_rmse = rmse(
            pair["spring_observed_nm"] - pair["lever_arm_m_per_rad"] * estimate_force(pairs[:index] + pairs[index+1:])
            for index, pair in enumerate(pairs)
        )
    summary = {
        "total_force_n": force, "capture_status": capture["status"], "paired_pitch_angles": len(pairs),
        "force_estimates_by_angle_n": [pair["force_at_angle_n"] for pair in pairs],
        "gravity_only_rmse_nm": rmse(pair["spring_observed_nm"] for pair in pairs),
        "spring_fit_rmse_nm": rmse(pair["hold_error_nm"] for pair in pairs),
        "leave_one_pitch_out_rmse_nm": loo_rmse,
        "status": "invalid_sign" if force <= 0 else "provisional" if len(pairs) < 2 or capture["status"] != "complete" else "fit",
        "paired_data": pairs, "model_inputs": capture["inputs"],
    }
    if spring_threshold_rad is not None:
        valid_rows = [row for row in rows if not row.get("rejected")]
        summary.update(spring_threshold_rad=spring_threshold_rad, valid_windows=len(valid_rows),
                       all_windows_fit_rmse_nm=rmse(row["hold_error_nm"] for row in valid_rows))
    output.mkdir(parents=True, exist_ok=False)
    (output / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "windows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"F_total: {force:.2f} N ({summary['status']}, {len(pairs)} paired pitch angles)")
    print(f"gravity-only RMSE: {summary['gravity_only_rmse_nm']:.3f} N m")
    print(f"spring fit RMSE: {summary['spring_fit_rmse_nm']:.3f} N m")
    print(output.resolve())
    return 1 if force <= 0 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="directory containing capture.json, configs/ and bag/")
    parser.add_argument("--output", type=Path, help="new result directory, default CAPTURE/fit")
    parser.add_argument("--spring-threshold-deg", type=float,
                        help="zero spring effort below this measured angle, default from capture.json")
    args = parser.parse_args()
    threshold_rad = None if args.spring_threshold_deg is None else math.radians(args.spring_threshold_deg)
    return fit(args.capture, args.output or args.capture / "fit", threshold_rad)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"FIT FAILED: {error}", file=sys.stderr)
        sys.exit(1)
