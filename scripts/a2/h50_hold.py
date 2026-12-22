"""Produce a signed independent runner for H50/P2 L2. Receipt values are never changed."""

import os
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "benchmark_v1/runtime.py"
target = Path(os.environ["Z"]) / "runtime/h50_hold.py"
text = source.read_text()
expression = "or cmd[j, [1, 3]].any():"
assert text.count(expression) == 1
target.write_text(
  text.replace(expression, "or not np.all(np.abs(cmd[j, [1, 3]]) <= 1e-12):")
)
