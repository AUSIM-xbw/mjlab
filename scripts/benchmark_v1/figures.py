"""Paired visual diagnostics. One stratum, hand and plane per heatmap page."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import HANDS, MODELS, episode, load, rows, wavepath
from .score import group

COLORS = {"A1": "#176ba0", "H50": "#d56a28"}


def finish(fig, dest, name):
  fig.savefig(dest / (name + ".png"), dpi=133, bbox_inches="tight", facecolor="white")
  plt.close(fig)


def page(title, n, m, shape):
  fig, ax = plt.subplots(n, m, figsize=shape, layout="constrained", squeeze=False)
  fig.suptitle(title, fontsize=15, color="#162e45", fontweight="bold")
  return fig, ax


def weighted(z, k):
  return np.average([float(x[k]) for x in z], weights=[int(x["n"]) for x in z])


def maps(data, dest):
  for (suite, status, plane), sub in group(
    data, "suite", "status_group", "plane"
  ).items():
    if status in ("pending", "boundary_candidate"):
      continue
    dx = 45 if plane == "rx_ry" else 200
    cell = group(sub, "hand", "controller", "x", "y")
    pix = {
      k: (weighted(z, "M2"), weighted(z, "M3"), sum(int(x["n"]) for x in z))
      for k, z in cell.items()
      if sum(int(x["n"]) for x in z) >= 100
    }
    if not pix:
      continue
    x0, x1, y0, y1 = [
      op(int(z[key]) for z in sub) for key in ("x", "y") for op in (min, max)
    ]
    title = {
      "xz": "X × Z (mm)",
      "xy": "X × Y (mm)",
      "rx_ry": "Rotation vector X × Y (deg)",
    }[plane]
    fig, axes = page(
      f"{suite}   /   {status}     ·     {title}     /     source at 200 Hz",
      4,
      3,
      (12.4, 10.2),
    )
    for j, metric in enumerate(
      ("Position error · mm", "Angular error · deg", "Samples")
    ):
      vmax = max(v[j] for v in pix.values())
      for i, (h, model) in enumerate((h, m) for h in HANDS for m in MODELS):
        z = np.full((y1 - y0 + 1, x1 - x0 + 1), np.nan)
        for (hand, key, x, y), v in pix.items():
          if (hand, key) == (h, model):
            z[int(y) - y0, int(x) - x0] = v[j]
        ax = axes[i, j]
        ax.set_facecolor("#f2f4f6")
        im = ax.imshow(
          z,
          origin="lower",
          extent=[x0 * dx, (x1 + 1) * dx, y0 * dx, (y1 + 1) * dx],
          aspect="auto",
          cmap=("magma_r", "viridis", "Blues")[j],
          vmin=0,
          vmax=max(vmax, 1.0e-4),
          interpolation="nearest",
        )
        if i == 0:
          ax.set_title(metric)
        if j == 0:
          ax.set_ylabel(f"{h.title()} · {model}", color=COLORS[model], weight="bold")
        ax.tick_params(labelsize=8)
      fig.colorbar(im, ax=axes[:, j], shrink=0.75)
    fig.supxlabel(
      "Grey = fewer than 100 common source ticks. Errors are frame-weighted within each cell.",
      fontsize=9,
    )
    finish(fig, dest, f"{suite}_{status}_{plane}")


def curves(tables, dest):
  data = rows(tables / "bins.csv.gz")
  for (suite, status), sub in group(data, "suite", "status_group").items():
    if status in ("pending", "boundary_candidate"):
      continue
    fig, axes = page(
      f"{suite}   /   {status}     ·     Error by target speed", 2, 2, (12, 6.1)
    )
    for i, (facet, labels) in enumerate(
      [
        ("speed", ["0", "5", "25", "50", "100", "200", "400", "800"]),
        ("spin", ["0", "1", "5", "15", "30", "60", "120", "240"]),
      ]
    ):
      for j, key in enumerate(("M2", "M3")):
        ax = axes[i, j]
        for model in MODELS:
          for h in HANDS:
            vals = []
            for k in range(len(labels)):
              z = [
                x
                for x in sub
                if x["controller"] == model
                and x["facet"] == facet
                and x["hand"] == h
                and int(x["bin"]) == k
              ]
              vals.append(
                weighted(z, key) if sum(int(x["n"]) for x in z) >= 100 else np.nan
              )
            ax.plot(
              vals,
              "o-" if h == "left" else "s--",
              ms=4,
              label=model + " · " + h,
              color=COLORS[model],
            )
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_xlabel(
          ("Linear · mm/s" if i == 0 else "Angular · deg/s")
          + "     /     bin lower edge"
        )
        ax.set_ylabel(("Position · mm", "Orientation · deg")[j])
        ax.grid(alpha=0.18)
        if i + j == 0:
          ax.legend(fontsize=8, ncol=2)
    finish(fig, dest, f"{suite}_{status}_speed")
  source = rows(tables / "Q4.csv") if (tables / "Q4.csv").exists() else []
  for channel, unit in [("p", "position"), ("r", "orientation")]:
    fig, axes = page(
      "B2   /   S03     ·     Pure " + unit + "     /     steady cycles", 2, 3, (12, 6)
    )
    for i, h in enumerate(HANDS):
      for j, key in enumerate(("gain", "phase_ms", "residual")):
        ax = axes[i, j]
        for model in MODELS:
          for axis, pattern in zip(
            ["X", "Y", "Z", "XYZ"], ["-", "--", ":", "-."], strict=True
          ):
            z = [
              x
              for x in source
              if x["controller"] == model
              and x["hand"] == h
              and x["id"].startswith(f"S03_{channel}_{axis}_")
              and x[key]
            ]
            z.sort(key=lambda x: float(x["hz"]))
            ax.plot(
              [float(x["hz"]) for x in z],
              [float(x[key]) for x in z],
              pattern,
              color=COLORS[model],
              label=model + " " + axis,
              marker=".",
              ms=6,
            )
        ax.set_xticks([0.25, 0.5, 1, 2])
        ax.grid(alpha=0.19)
        ax.set_xlabel("Hz")
        if j == 0:
          ax.axhline(1, color="grey", alpha=0.5)
          ax.set_ylabel(h.title())
        if i == 0:
          ax.set_title(
            (
              "Gain",
              "Signed phase lag · ms",
              "Residual · " + ("mm" if channel == "p" else "deg"),
            )[j]
          )
        if i == 0 and j == 2:
          ax.legend(fontsize=7, ncol=2)
    if any(x["channel"] == channel for x in source):
      finish(fig, dest, "B2_frequency_" + channel)
    else:
      plt.close(fig)


def actions(folder, dest, out, cases, models):
  for c in cases:
    if c["id"] not in ("S05_1.25Hz", "S02_p20", "S08_continuous100_L", "B4_far_R"):
      continue
    ep = episode(folder, c)
    fig, ax = page(
      c["id"] + "     /     Same-clock feedback and target", 3, 2, (11.5, 6.8)
    )
    for h, hand in enumerate(HANDS):
      n = c["samples"]
      p = ep.poses[:, h, :3] * 1000
      d = int(np.argmax(np.ptp(p, axis=0), axis=0))
      t = np.arange(n) / 200
      ax[0, h].plot(t, p[:, d], color="#223849", ls=":", lw=1.8, label="Target")
      ax[0, h].set_title(hand.title() + "   /   " + "XYZ"[d] + " · mm")
      for model in models:
        w = load(wavepath(dest, model, c))
        fk = w["body_state"][:n, 38:52].reshape(-1, 2, 7)[:, h, :3] * 1000
        ax[0, h].plot(t[: len(fk)], fk[:, d], color=COLORS[model], label=model, lw=1)
        ax[1, h].plot(
          t[1 : len(fk)], np.diff(fk[:, d]) * 200, color=COLORS[model], lw=1
        )
        sl = slice(2 + 7 * h, 9 + 7 * h)
        delta = w["receipt"][:n, 3, sl] - w["request"][:n, sl]
        ax[2, h].plot(
          t[: len(delta)],
          np.sqrt(np.mean(delta**2, axis=1)),
          color=COLORS[model],
          lw=0.85,
        )
      ax[0, h].legend(ncol=3, fontsize=8)
      ax[1, h].set_ylabel("mm/s")
      ax[2, h].set_ylabel("Correction · rad/s²")
      ax[2, h].set_xlabel("Source time · s")
      for a in ax[:, h]:
        a.grid(alpha=0.2)
    finish(fig, out, c["id"])


def figures(folder, dest, out, cases, models):
  plt.rcParams.update(
    {
      "font.size": 9,
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.labelcolor": "#233e53",
      "axes.edgecolor": "#96adba",
    }
  )
  out.mkdir(exist_ok=True)
  tables = out.parent / "tables"
  if len(models) == 2 and (tables / "workspace.csv.gz").exists():
    maps(rows(tables / "workspace.csv.gz"), out)
    curves(tables, out)
  actions(folder, dest, out, cases, models)
