#!/usr/bin/env python3
"""Aggregate repeated P1-10 performance reports and enforce regression gates."""

import argparse
import json
from pathlib import Path
import statistics


PERIOD_TOPICS = {
    "/body_cmd": 20.0,
    "/cmd_vel": 20.0,
    "/cmd_vel_stamped": 20.0,
    "/wheel_odom": 10.0,
    "/wheel_velocity": 10.0,
}


def median(values):
    return statistics.median(float(value) for value in values)


def aggregate_variant(reports, variant):
    process = [report["performance"]["real_wb"][variant] for report in reports]
    return {
        "sample_count": median(item["samples"] for item in process),
        "cpu_p50": median(item["cpu_p50"] for item in process),
        "cpu_p95": median(item["cpu_p95"] for item in process),
        "rss_p50_kib": median(item["rss_p50_kib"] for item in process),
        "rss_max_kib": median(item["rss_max_kib"] for item in process),
    }


def aggregate_topics(reports, variant):
    output = {}
    for topic in PERIOD_TOPICS:
        samples = [
            report["scenarios"]["real_wb"]["topics"][topic][variant]
            for report in reports
        ]
        output[topic] = {
            "period_p50_ms": median(item["period_p50_ms"] for item in samples),
            "period_p95_ms": median(item["period_p95_ms"] for item in samples),
            "period_p99_ms": median(item["period_p99_ms"] for item in samples),
            "period_max_ms": median(item["period_max_ms"] for item in samples),
            "miss_ratio": median(item["miss_ratio"] for item in samples),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-cpu-regression", type=float, default=0.05)
    parser.add_argument("--max-rss-regression", type=float, default=0.10)
    parser.add_argument("--deadline-tolerance", type=float, default=0.10)
    parser.add_argument("--max-miss-ratio", type=float, default=0.005)
    args = parser.parse_args()

    if len(args.reports) < 5:
        raise SystemExit("at least five repeated reports are required")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    baseline = aggregate_variant(reports, "baseline")
    candidate = aggregate_variant(reports, "candidate")
    baseline_topics = aggregate_topics(reports, "baseline")
    candidate_topics = aggregate_topics(reports, "candidate")
    failures = []

    for metric in ("cpu_p50", "cpu_p95"):
        limit = baseline[metric] * (1.0 + args.max_cpu_regression)
        if candidate[metric] > limit:
            failures.append(
                f"{metric}: candidate {candidate[metric]:.4f} > {limit:.4f}")
    for metric in ("rss_p50_kib", "rss_max_kib"):
        limit = baseline[metric] * (1.0 + args.max_rss_regression)
        if candidate[metric] > limit:
            failures.append(
                f"{metric}: candidate {candidate[metric]:.1f} > {limit:.1f}")
    for topic, deadline_ms in PERIOD_TOPICS.items():
        timing = candidate_topics[topic]
        period_limit = deadline_ms * (1.0 + args.deadline_tolerance)
        if timing["period_p95_ms"] > period_limit:
            failures.append(
                f"{topic}: p95 {timing['period_p95_ms']:.4f} ms > "
                f"{period_limit:.4f} ms")
        if timing["miss_ratio"] > args.max_miss_ratio:
            failures.append(
                f"{topic}: miss ratio {timing['miss_ratio']:.4%} > "
                f"{args.max_miss_ratio:.4%}")

    summary = {
        "report_count": len(reports),
        "baseline": {"process": baseline, "topics": baseline_topics},
        "candidate": {"process": candidate, "topics": candidate_topics},
        "gates": {
            "max_cpu_regression": args.max_cpu_regression,
            "max_rss_regression": args.max_rss_regression,
            "deadline_tolerance": args.deadline_tolerance,
            "max_miss_ratio": args.max_miss_ratio,
        },
        "failures": failures,
    }
    rendered = json.dumps(summary, indent=2, ensure_ascii=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
