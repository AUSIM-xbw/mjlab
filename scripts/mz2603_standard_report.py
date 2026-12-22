"""Synchronized raw excerpts and equal-case aggregation for the standard suite."""

from collections import Counter

import numpy as np
from matplotlib.figure import Figure

from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import (
  MS,
  angle,
  norm,
  rot,
  velocity,
)

COLORS = ["#167464", "#cd5f1c", "#5355bc"]
# Presentation only. No window here affects a detector or reward.
EXCERPTS = {
  "S01_neutral": (1, 1900, 2550, 1),
  "S01_reach": (1, 2500, 3150, 1),
  "S02_R20": (1, 1500, 1950, 1),
  "S02_L50": (0, 1750, 2200, 1),
  "S03_x_2Hz": (0, 2000, 3000, 0),
  "S03_roll_0.5Hz": (0, 2000, 4000, 0),
  "S04_fast": (1, 1400, 2100, 1),
  "S05_1.25Hz": (0, 1850, 2450, 1),
  "S05_0.5Hz": (1, 2200, 2800, 1),
  "S06_L": (1, 1300, 2200, 0),
  "S07_L": (1, 1600, 2800, 0),
  "S07_R": (0, 2950, 3600, 0),
  "S08_60mm": (0, 0, 1550, 1),
  "S08_100mm": (0, 0, 600, 1),
}


def curves(spec, ep, group, events, out, write, *, single=False):
  name = spec["id"]
  s = spec["scenario"]
  if name in EXCERPTS:
    h, start, end, axis = EXCERPTS[name]
  elif single:
    start = spec["windows"].get("active", (0, 0))[0] * MS
    end = min(start + 850, (spec["samples"] - 1) * MS)
    h = spec["moving"][0] if spec["moving"] else 0
    if s in ("S06", "S07"):
      h = 1 - h
    axis = 0 if s == "S03" else 1
  else:
    return None
  times = np.arange(start, end + MS, MS)
  ticks = times // MS
  if len(group) != 3 or any(len(r["fk"]) <= ticks[-1] for r in group.values()):
    return None
  hand = ("left", "right")[h]
  target = ep.poses[:, h]
  ref = target[ticks]
  unit = "xyz"[axis] + " (mm)"

  def value(x):
    if "roll" in name:
      return np.rad2deg((rot(x[:, 3:]) * rot(target[0, 3:]).inv()).as_rotvec()[:, 0])
    return x[:, axis] * 1000

  if "roll" in name:
    unit = "roll (deg)"
  fig = Figure(figsize=(10, 7.4), dpi=130, facecolor="#fafbfc")
  axs = fig.subplots(4, 1, sharex=True)
  fig.subplots_adjust(left=0.12, right=0.97, hspace=0.19, top=0.86, bottom=0.085)
  fig.text(
    0.12, 0.94, f"{name}   /   {hand} hand", weight="bold", size=16, color="#152f41"
  )
  note = "held wrist" if s in ("S06", "S07") else "wrist"
  fig.text(
    0.12, 0.902, f"{note} in base_link   •   200 Hz   •   raw feedback", color="#476171"
  )
  axs[0].plot(times, value(ref), ls="--", lw=1.7, c="#202c37", label="Target", zorder=5)
  projected = s == "S02"
  sign = 1 - 2 * h
  refv, _ = velocity(target)
  if projected:
    axs[1].plot(times, sign * refv[ticks - 1, axis], ls="--", lw=1.4, c="#202c37")
  markers = {t: [] for t in times}
  for window, (a, b) in spec["windows"].items():
    for i, kind in ((a, "start"), (b, "end")):
      if i * MS in markers:
        markers[i * MS].append(f"{window}_{kind}")
  for t in spec["parameters"].get("reversals", []):
    if t * MS in markers:
      markers[t * MS].append("reversal")
  for mark in events:
    if (
      mark["case"] != name or mark.get("group") != hand or "stall" not in mark["event"]
    ):
      continue
    for key in ("start_ms", "end_ms", "catchup_at_ms"):
      t = mark[key]
      if t in markers:
        markers[t].append(mark["controller"] + "_" + mark["event"] + "_" + key)
  for mark in events:
    if mark["case"] != name or mark.get("group") != hand:
      continue
    if mark["event"] in ("recover", "stop"):
      for key in (
        "first_in_band_ms",
        "first_dwell_ms",
        "settled_ms",
        "overshoot_at_ms",
      ):
        if mark.get(key) is not None:
          t = mark["start_ms"] + mark[key]
          if t in markers:
            markers[t].append(mark["controller"] + "_" + key)
    if mark["event"] == "re_exit" and mark["start_ms"] in markers:
      markers[mark["start_ms"]].append(mark["controller"] + "_re_exit")
  for t, labels in markers.items():
    if labels:
      for ax in axs:
        ax.axvline(t, color="#64748b", lw=0.75, alpha=0.6, ls=":", zorder=0)
  rows = []
  for color, tag in zip(COLORS, group, strict=True):
    rec = group[tag]
    p = rec["fk"][:, h]
    v, omega = velocity(p)
    score = rec["score"]
    pos = norm(p[ticks, :3] - ref[:, :3]) * 1000
    deg = angle(p[ticks, 3:], ref[:, 3:])
    tau = rec["w"]["waist_effort_nm"]
    j, bend = rec["signals"][2:]
    jaxis = JOINT_NAMES.index("Rarm4_Joint") if name == "S07_R" else 1
    axs[0].plot(times, value(p[ticks]), c=color, label=tag, lw=1.55)
    speed = sign * v[:, axis] if projected else norm(v)
    speed = np.r_[np.nan, speed]
    axs[1].plot(times, speed[ticks], c=color, lw=1.25)
    if s == "S05":
      aux = np.r_[np.nan, j[:, 1]][ticks]
      label = "Pitch J5 (rad/s³)"
    elif "roll" in name:
      aux = deg
      label = "Angle error (deg)"
    else:
      aux = rec["q"][ticks, 1]
      label = "Pitch (rad)"
    axs[2].plot(times, aux, c=color, lw=1.2)
    axs[3].plot(times, np.r_[np.nan, score["total"]][ticks], c=color, lw=1.2)
    for i, k in enumerate(ticks):
      row = dict(
        t_ms=times[i],
        controller=tag,
        hand=hand,
        event="|".join(markers[times[i]]),
        position_error_mm=pos[i],
        angle_error_deg=deg[i],
        yaw_rad=rec["q"][k, 0],
        pitch_rad=rec["q"][k, 1],
      )
      for key, vec in (("target", target[k]), ("fk", p[k])):
        for field, x in zip(
          ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"), vec, strict=True
        ):
          row[key + "_" + field] = x
      other = rec["fk"][k, 1 - h]
      row["other_hand_error_mm"] = norm(other[:3] - ep.poses[k, 1 - h, :3]) * 1000
      if k:
        row.update(
          speed_mm_s=norm(v[k - 1]),
          angular_deg_s=omega[k - 1],
          projected_mm_s=sign * v[k - 1, axis] if projected else None,
          yaw_nm=tau[k - 1, 0],
          pitch_nm=tau[k - 1, 1],
          left4_j5_rad_s3=j[k - 1, JOINT_NAMES.index("Larm4_Joint")]
          if k >= 2
          else None,
          right7_b30_rad_s=bend[k - 1, JOINT_NAMES.index("Rarm7_Joint")]
          if k >= 12
          else None,
          axis=JOINT_NAMES[jaxis],
          axis_v_rad_s=rec["signals"][0][k - 1, jaxis],
          j5_rad_s3=j[k - 1, jaxis] if k >= 2 else None,
          b30_rad_s=bend[k - 1, jaxis] if k >= 12 else None,
          jerk16_rms=np.sqrt(np.mean(j[k - 1] ** 2)) if k >= 2 else None,
          b0=score["total"][k - 1],
          **{term: x[k - 1] for term, x in score["weighted"].items()},
          **{"flag_" + f: int(x[k - 1]) for f, x in rec["flags"].items()},
        )
      rows.append(row)
  axs[0].legend(
    loc="lower right",
    bbox_to_anchor=(1, 1.07),
    ncol=4,
    frameon=False,
    borderaxespad=0,
    columnspacing=1.1,
    fontsize=9,
  )
  titles = [
    unit,
    "Projected (mm/s)" if projected else "Speed (mm/s)",
    label,
    "K00 / step",
  ]
  for ax, title in zip(axs, titles, strict=True):
    ax.set_ylabel(title, size=9, color="#22394d")
    ax.set_xlim(start, end)
    ax.tick_params(labelsize=9, colors="#42576b", length=0, pad=5)
    ax.grid(axis="y", lw=0.6, color="#e1e8ed")
    ax.spines[:].set_visible(False)
  axs[-1].set_xlabel("Source time (ms)", size=10)
  folder = out / "waves"
  folder.mkdir(exist_ok=True)
  fig.savefig(folder / f"{name}.png")
  write(folder / f"{name}.csv", rows)
  return dict(case=name, hand=hand, start_ms=start, end_ms=end, frames=len(times))


def aggregate(rows):
  """Average over cases only. Use common support for lag and aligned error."""
  all_cases = sorted({r["case"] for r in rows})
  for group in ["all", *sorted({r["scenario"] for r in rows})]:
    ids = [key for key in all_cases if group == "all" or key.startswith(group)]
    selected = [r for r in rows if r["case"] in ids]
    valid = [k for k in ids if all(r["complete"] for r in selected if r["case"] == k)]
    lag = [
      k
      for k in valid
      if all(r.get("case_lag_ms") is not None for r in selected if r["case"] == k)
    ]
    for tag in dict.fromkeys(r["controller"] for r in rows):
      group_rows = [r for r in selected if r["controller"] == tag]
      result = dict(
        scenario=group,
        controller=tag,
        expected=len(ids),
        cases=len(valid),
        identifiable_cases=len(lag),
        task_failures=sum(r["failed"] for r in group_rows),
      )
      for key in (
        "case_sync_mm",
        "case_sync_deg",
        "case_sync50_mm",
        "case_sync50_deg",
        "case_lag_ms",
        "case_aligned_mm",
        "case_aligned_deg",
        "case_reward",
        "reward",
        "common_reward",
        "j5",
        "b30",
      ):
        use = lag if key.startswith(("case_lag", "case_aligned")) else valid
        values = [r[key] for r in group_rows if r["case"] in use]
        result[key] = np.mean(values) if values else None
      yield result


def report(out, totals, summary, figures, comparisons):
  def number(value):
    return "NA" if value is None else f"{value:.3f}"

  lines = [
    "# MZ2603 标准运动复算",
    "",
    f"完整回放 {totals['completed']} / {totals['expected']}，任务未达标 {totals['task_failures']}。"
    "同步统计按整例双手等权，时延及对齐只比较三方均可辨识的同一批案例。"
    "旧 B0、reward_terms.csv 与 common8 使用历史 K00。B0 为各例主窗口每拍均值再等权平均。失败的有限反馈保留。",
    "",
    "|组|控制器|例数|同步 mm|同步 °|可辨例|时延 ms|对齐 mm|主窗 K00|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for r in summary:
    values = [
      r["scenario"],
      r["controller"],
      str(r["cases"]),
      number(r["case_sync_mm"]),
      number(r["case_sync_deg"]),
      str(r["identifiable_cases"]),
      number(r["case_lag_ms"]),
      number(r["case_aligned_mm"]),
      number(r["reward"]),
    ]
    lines.append("|" + "|".join(values) + "|")
  lines += [
    "",
    "## 同例配对",
    "",
    "|控制器对|一致|反向|权衡|平局|无激励|不可比|任务失败|",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for pair in dict.fromkeys((r["first"], r["second"]) for r in comparisons):
    counts = Counter(
      r["verdict"] for r in comparisons if (r["first"], r["second"]) == pair
    )
    fields = (
      "consistent",
      "opposite",
      "tradeoff",
      "tie",
      "unexcited",
      "incomparable",
      "failure",
    )
    lines.append(
      "|" + " / ".join(pair) + "|" + "|".join(str(counts[k]) for k in fields) + "|"
    )
  lines += [
    "",
    "## 三方同步原始时窗",
    "",
    "虚线标记窗口边界、换向或近停事件。表中每一行的动作与奖励对应到该状态时刻结束的 5 ms。"
    "t=0 仅有初始状态。图中未滤波。",
    "",
  ]
  for r in figures:
    name = r["case"]
    lines.extend(
      [
        f"### {name} · {r['hand']} · {r['start_ms']}–{r['end_ms']} ms",
        "",
        f"[逐拍数据](waves/{name}.csv)",
        "",
        f"![{name}](waves/{name}.png)",
        "",
      ]
    )
  (out / "summary.md").write_text("\n".join(lines).rstrip() + "\n")
