"""Static aggregate plots. The CSVs retain raw values, denominators and masks."""

import numpy as np
from benchmark_v1.common import rows

from .common import GROUPS, REPORT, name

COLORS = ["#007970", "#da7433", "#4959ad", "#a13e72"]
INK = "#18293b"
OUT = REPORT / "figures"


def decorate(fig, axes, title, subtitle):
  fig.patch.set_facecolor("white")
  fig.text(
    0.065,
    0.95,
    "MZ2603   /   P01-B      •      A2  +  P2      /      SEED 42",
    fontsize=10,
    fontweight="bold",
    color="#007970",
  )
  fig.text(0.065, 0.887, title, fontsize=21, fontweight="bold", color=INK)
  fig.text(0.065, 0.839, subtitle, fontsize=11, color="#405571")
  for ax in axes.flat:
    ax.grid(axis="y", color="#dee6ed", lw=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#acbcc9")
    ax.tick_params(colors="#405571", length=0, pad=6)
    ax.xaxis.label.set_color("#405571")
    ax.yaxis.label.set_color("#405571")


def train(plt):
  data = rows(REPORT / "train/curves.csv")
  fig, axes = plt.subplots(2, 3, figsize=(13, 7))
  fig.subplots_adjust(
    top=0.71, wspace=0.28, hspace=0.36, left=0.09, right=0.97, bottom=0.105
  )
  decorate(
    fig,
    axes,
    "Supervised training  /  40,960 updates",
    "Each point averages 128 optimizer steps. Both continuations load their own group’s BC checkpoint at step 8,192.",
  )
  for k, a in enumerate(["BC", "BCplus", "DA"]):
    for j, metric in enumerate(["L0", "norm"]):
      ax = axes[j, k]
      for g, color in zip(GROUPS, COLORS, strict=True):
        sel = [x for x in data if x["group"] == g and x["arm"] == a]
        ax.plot(
          [int(x["end"]) for x in sel],
          [float(x[metric]) for x in sel],
          label=g,
          color=color,
          lw=1.8,
        )
      ax.set_yscale("log")
      ax.set_xticks([128, 2048, 4096, 6144, 8192] if k == 0 else [8320, 8704, 9216])
      if j == 0:
        ax.set_title(
          ["BC", "BC+", "DAgger"][k], color=INK, weight="bold", fontsize=13, pad=8
        )
      if j == 1:
        ax.axhline(1, color="#788a9c", lw=1, ls="--")
        ax.set_xlabel("Cumulative step")
      if k == 0:
        ax.set_ylabel(["Action loss L0", "Gradient norm, pre-clip"][j])
  fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    ncol=4,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.974),
    frameon=False,
  )
  fig.savefig(OUT / "updates.png", dpi=145)
  plt.close(fig)


def validation(plt):
  data = {
    (x["model"], x["level"]): float(x["rmse"])
    for x in rows(REPORT / "val/levels.csv")
    if x["rmse"]
  }
  fig, axes = plt.subplots(1, 3, figsize=(13, 6))
  fig.subplots_adjust(top=0.68, wspace=0.24, left=0.08, right=0.98, bottom=0.16)
  decorate(
    fig,
    axes,
    "Validation  /  acceleration requests",
    "The same 129,193 valid ticks and frozen Train scales apply to every model. Bar heights use each panel’s own vertical scale.",
  )
  for i, part in enumerate(["all", "regular", "compressed"]):
    ax = axes[i]
    for j, (g, c) in enumerate(zip(GROUPS, COLORS, strict=True)):
      x = np.arange(3) + (j - 1.5) * 0.19
      y = [
        data[name(g, a, n), part]
        for a, n in [("BC", 8192), ("BCplus", 9216), ("DA", 9216)]
      ]
      ax.bar(x, y, width=0.165, color=c, label=g)
    for model, line, style in [
      ("zero", "Zero", "--"),
      ("copy", "Previous applied", ":"),
    ]:
      ax.axhline(data[model, part], ls=style, lw=1.6, color="#39495a", label=line)
    ax.set_xticks([0, 1, 2], ["BC\n8,192", "BC+\n9,216", "DA\n9,216"])
    if i == 0:
      ax.set_ylabel("RMSE  (rad/s²)")
    ax.set_title(
      ["All valid ticks", "Excluding compressed", "Compressed  /  D4_027"][i],
      fontsize=12,
      color=INK,
      weight="bold",
      pad=12,
    )
  fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=6,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.825),
    frameon=False,
  )
  fig.savefig(OUT / "validation.png", dpi=145)
  plt.close(fig)


def main():
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  OUT.mkdir(exist_ok=True)
  train(plt)
  validation(plt)
  print("FIGURES COMPLETE")


if __name__ == "__main__":
  main()
