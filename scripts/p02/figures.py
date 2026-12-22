"""Static companion plots for the review. Values come exclusively from the saved rollups."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from benchmark_v1.common import read, rows
from matplotlib import font_manager

from .base import OUT, ROOT

TEAL = "#087f77"
BLUE = "#315a8a"
AMBER = "#d77d30"
RED = "#b04a46"


def write(fig, folder, name):
  fig.tight_layout(pad=1.4)
  p = folder / "figures" / (name + ".png")
  p.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(p, dpi=165, bbox_inches="tight")
  plt.close(fig)


def labels(ax, y, suffix="", fmt=".1f"):
  for i, x in enumerate(y):
    if np.isfinite(x):
      ax.annotate(
        format(x, fmt) + suffix,
        (i, x),
        ha="center",
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=9,
      )


def lines(ax, x, ys, names, ylabel):
  for name, y, col in zip(names, ys, [TEAL, BLUE, AMBER, RED], strict=False):
    ax.plot(x, y, label=name, marker="o", linewidth=2.5, color=col)
  ax.legend(loc="best", frameon=False)
  ax.set_xticks(x)
  ax.set_xlabel("累计基础源时长（h）")
  ax.set_ylabel(ylabel)
  ax.set_ylim(bottom=0)


def main(dev):
  d = ROOT / ("dev/dashboard" if dev else "dashboard")
  folder = d / "review" if dev else OUT
  m = read(d / "summary.json")
  reg = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  if reg.exists():
    font_manager.fontManager.addfont(reg)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(reg)).get_name()
  plt.rcParams.update(
    {
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.grid": True,
      "axes.axisbelow": True,
      "grid.color": "#e0e9eb",
      "axes.edgecolor": "#a4bdc6",
      "axes.labelcolor": "#435e6c",
      "text.color": "#153543",
      "axes.titlelocation": "left",
      "font.size": 10,
      "axes.unicode_minus": False,
    }
  )
  x = [40 * (i + 1) for i in range(len(m["stats"]))]
  fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
  for ax, (k, name) in zip(
    axes.ravel(),
    [
      ("h0_25", "左手 25 mm 网格"),
      ("h1_25", "右手 25 mm 网格"),
      ("both", "双手 100 mm 位置组合"),
      ("relative_rot", "双手相对姿态"),
    ],
    strict=True,
  ):
    ax.set_title(name)
    series = [
      [
        float(r["cumulative"])
        for r in m["growth"]
        if r["grid"] == k and r["layer"] == stage
      ]
      for stage in ("target", "accepted", "FK", "supervised")
    ]
    lines(ax, x, series, ["目标", "已接收", "实测 FK", "有效监督"], "命中格数")
  write(fig, folder, "coverage")
  stat = [
    r
    for r in m["native"]
    if r["batch"] == m["batches"][-1] + "+" and r["group_by"] == "kind"
  ]
  fig, axes = plt.subplots(1, 3, figsize=(13, 7), sharey=True)
  for ax, (k, name), color in zip(
    axes,
    [
      ("M2", "锁定时延后位置误差（mm）"),
      ("M3", "锁定时延后姿态误差（°）"),
      ("available", "可监督拍占比（%）"),
    ],
    [BLUE, TEAL, AMBER],
    strict=True,
  ):
    ax.set_title(name)
    y = [
      v[k] * (100 if k == "available" else 1) if v[k] is not None else np.nan
      for v in stat
    ]
    ax.barh([v["level"] for v in stat], y, color=color, height=0.65)
    ax.grid(axis="y", visible=False)
  write(fig, folder, "native")
  s = [
    r
    for r in m["forks"]
    if r["batch"] == m["batches"][-1] + "+" and r["group_by"] == "part"
  ]
  fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
  for ax, (k, title, fac), color in zip(
    axes.ravel(),
    [
      ("peak_mm", "净偏离峰值（mm）", 1),
      ("peak_deg", "净偏离峰值（°）", 1),
      ("unrecovered", "1 s 内未恢复占比（%）", 100),
      ("correction", "有效偏离且尚未稳定的监督拍占比（%）", 100),
    ],
    [TEAL, BLUE, RED, AMBER],
    strict=True,
  ):
    y = [v[k] * fac if v[k] is not None else np.nan for v in s]
    ax.bar([v["level"] for v in s], y, width=0.64, color=color)
    labels(ax, y)
    ax.set_ylim(0, max(1, max(y) * 1.24))
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
  write(fig, folder, "recovery")
  rows_ = rows(folder / "pairs/C6.csv.gz")
  fig, axes = plt.subplots(1, 2, figsize=(12, 5))
  for ax, kind in zip(axes, ("stop", "turn"), strict=True):
    for j, name in enumerate(
      ("preview", "reference", "request", "executed", "feedback")
    ):
      y = [
        (float(v[name]) - float(v["source"])) * 5
        for v in rows_
        if v["kind"] == kind and v[name] and v["source"]
      ]
      if y:
        ax.scatter(
          np.full(len(y), j) + np.linspace(-0.12, 0.12, len(y)),
          y,
          alpha=0.55,
          color=[BLUE, TEAL, AMBER, RED, "#7046a3"][j],
          s=14,
        )
    ax.set_xticks(range(5), ["预览", "MPC 参考", "请求", "采用", "反馈"])
    ax.set_title("继续与" + ("制动" if kind == "stop" else "换向") + "的首次可辨差")
    ax.set_ylabel("相对源分叉（ms）")
  write(fig, folder, "c6")
  print("FIGURES", folder)


if __name__ == "__main__":
  main("DEV" in sys.argv)
