#!/usr/bin/env python3
"""Summarize gcovr JSON by physical source line, unioning compiled contexts."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_report", type=Path, help="gcovr --json report")
    args = parser.parse_args()
    report = json.loads(args.json_report.read_text(encoding="utf-8"))
    covered = 0
    total = 0
    for source in report["files"]:
        physical_lines = {}
        for line in source["lines"]:
            number = line["line_number"]
            physical_lines[number] = physical_lines.get(number, False) or line["count"] > 0
        source_total = len(physical_lines)
        source_covered = sum(physical_lines.values())
        covered += source_covered
        total += source_total
        print(f"{source_covered:5}/{source_total:<5} {source['file']}")
    if total == 0:
        parser.error("report contains no executable lines")
    print(f"TOTAL {covered}/{total} ({100 * covered / total:.2f}%)")


if __name__ == "__main__":
    main()
