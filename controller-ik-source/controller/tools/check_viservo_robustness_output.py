#!/usr/bin/env python3
"""Check the deterministic VISERVO ddq/NaN/re-entry migration scenario."""

import argparse
import json
import math
from pathlib import Path

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState

from compare_mpc_offline_outputs import read_archive


DDQ_MAX = 0.5
FALLBACK_DT_SEC = 0.0333
EPSILON = 1e-9


def body_samples(path):
    result = []
    for offset_ns, _, payload in read_archive(path)["/body_cmd"]:
        message = deserialize_message(payload, JointState)
        values = {
            name: message.velocity[index]
            for index, name in enumerate(message.name)
            if index < len(message.velocity)
        }
        result.append((offset_ns / 1e9, values))
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1,
                       math.ceil(fraction * len(ordered)) - 1)] if ordered else 0.0


def window(samples, start, end):
    return [(stamp, values) for stamp, values in samples
            if start <= stamp <= end]


def validate_candidate(samples, failures):
    steady = window(samples, 1.10, 1.995)
    reentry = window(samples, 2.05, 2.50)
    inactive = window(samples, 2.00, 2.045)
    if not steady or not reentry or not inactive:
        failures.append("required time window is empty")
        return {}

    arm_values = [values.get("Larm1_Joint", math.nan)
                  for _, values in steady + reentry]
    if not all(math.isfinite(value) and abs(value - 0.6) <= EPSILON
               for value in arm_values):
        failures.append("Larm1 did not continue at 0.6 rad/s with gripper NaN")

    inactive_waist = [abs(values.get("Waist1_Joint", math.nan))
                      for _, values in inactive]
    if not all(math.isfinite(value) and value <= EPSILON
               for value in inactive_waist):
        failures.append("Waist1 was not stopped while VISERVO was inactive")

    reentry_waist = [values.get("Waist1_Joint", math.nan)
                     for _, values in reentry]
    if not all(math.isfinite(value) and value <= EPSILON
               for value in reentry_waist):
        failures.append("positive stale Waist1 velocity survived re-entry")
    if min(reentry_waist, default=0.0) > -0.099999:
        failures.append("negative re-entry command did not reach -0.1 rad/s")

    ddq_deltas = []
    for active in (steady, reentry):
        for (left_time, left), (right_time, right) in zip(active, active[1:]):
            delta = abs(right["Waist1_Joint"] - left["Waist1_Joint"])
            allowed_dt = max(right_time - left_time, FALLBACK_DT_SEC)
            limit = DDQ_MAX * allowed_dt + EPSILON
            ddq_deltas.append(delta)
            if delta > limit:
                failures.append(
                    f"Waist1 delta {delta:.9f} exceeds ddq bound {limit:.9f} "
                    f"at {right_time:.3f}s")
                break

    return {
        "steady_samples": len(steady),
        "inactive_samples": len(inactive),
        "reentry_samples": len(reentry),
        "max_candidate_delta_dq": max(ddq_deltas, default=0.0),
        "max_allowed_delta_dq_with_fallback": DDQ_MAX * FALLBACK_DT_SEC,
        "reentry_first_waist_velocity": reentry_waist[0],
        "reentry_min_waist_velocity": min(reentry_waist),
        "arm_velocity_during_gripper_nan": arm_values[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle")
    parser.add_argument("candidate")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    oracle = body_samples(args.oracle)
    candidate = body_samples(args.candidate)
    failures = []
    if len(oracle) != len(candidate):
        failures.append(f"body_cmd count {len(oracle)} != {len(candidate)}")

    assertions = validate_candidate(candidate, failures)
    errors = []
    for (oracle_time, oracle_values), (candidate_time, candidate_values) in zip(
            oracle, candidate):
        if 1.10 <= oracle_time <= 2.50 and abs(oracle_time - candidate_time) <= EPSILON:
            errors.append(abs(oracle_values["Waist1_Joint"] -
                              candidate_values["Waist1_Joint"]))
    oracle_limit = DDQ_MAX * FALLBACK_DT_SEC + EPSILON
    max_error = max(errors, default=0.0)
    if max_error > oracle_limit:
        failures.append(
            f"Waist1 oracle max error {max_error:.9f} > {oracle_limit:.9f}")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "oracle_body_cmd_count": len(oracle),
        "candidate_body_cmd_count": len(candidate),
        "assertions": assertions,
        "oracle_comparison": {
            "samples": len(errors),
            "p95_error": percentile(errors, 0.95),
            "p99_error": percentile(errors, 0.99),
            "max_error": max_error,
            "limit": oracle_limit,
            "note": "limit is one documented invalid-dt fallback increment",
        },
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
