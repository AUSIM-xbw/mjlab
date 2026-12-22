"""Compact report from measured common support and uninterrupted step clocks."""

from collections import defaultdict

import matplotlib
import numpy as np
from benchmark_v1.common import read, rows, table

from .core import BC, ENDS, OUT, STEPS, TT, endpoints, full, name

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = "ABCD"
PALETTE = ("#234e73", "#b85023", "#007969", "#814995")
TR = OUT / "train"
VA = OUT / "val"
PA = OUT / "contrasts"
FIG = OUT / "figures"
METRICS = ("sync_mm", "sync_deg", "M2", "M3", "J5", "B30")
TITLES = ("同步 mm", "同步 °", "M2 mm", "M3 °", "J5", "B30")


def num(v):
  return float(v) if v not in ("", None) else np.nan


def fmt(v, n=3):
  x = num(v)
  return f"{x:.{n}f}" if np.isfinite(x) else "NA"


def md(headers, records):
  return "\n".join(
    "| " + " | ".join(map(str, x)) + " |"
    for x in [headers, ["---"] * len(headers), *records]
  )


def diffs(m):
  return [fmt(m[k], 4) for k in METRICS]


def support(m):
  return f"{m['common']}/{m['total']}"


def tracks():
  out = []
  by_tag = {}
  for g in GROUPS:
    blocks = rows(TR / f"{g}-blocks.csv.gz")
    fixed = {(m["endpoint"], m["subset"]): m for m in rows(VA / f"{g}-periodic.csv.gz")}
    for arm in ("BC", "DA", "BCplus"):
      parts = [x for x in blocks if x["arm"] == arm]
      for n in sorted({int(x["segment"]) for x in parts}):
        tag = name(g, arm, n)
        z = [x for x in parts if int(x["segment"]) == n]
        w = np.array([int(x["step"]) - int(x["start"]) + 1 for x in z])
        assert w.sum() == 4096
        m = dict(
          endpoint=tag,
          group=g,
          arm=arm,
          step=n,
          lr=z[-1]["lr"],
          clip=sum(int(x["clipped"]) for x in z) / 4096,
          seconds=z[-1]["segment_s"],
          sps=4096 / float(z[-1]["segment_s"]),
        )
        for k in [
          "total",
          "norm",
          "L0",
          "LJp",
          "LJw",
          *(k for k in z[0] if k.endswith("_share")),
        ]:
          m[k] = np.average([float(x[k]) for x in z], weights=w)
        for split in ("base", "recovery", "balanced", "D2", "D3", "D4"):
          for field in ("total", "rmse"):
            m[split + "_" + field] = float(fixed[tag, split][field])
        out.append(m)
        by_tag[tag] = m
  table(TR / "segments.csv", out)
  return by_tag


def paired():
  counts = defaultdict(list)
  for row in rows(PA / "changes.csv.gz"):
    if row["primary"] == "True" and row["sync_mm"]:
      counts[row["contrast"], row["scope"]].append(row)
  values = {}
  results = []
  for row in rows(PA / "measures_summary.csv.gz"):
    if row["by"] == "all" and row["kind"] in [
      "late_BC",
      "five_endpoints",
      "joint_finals",
      "student_minus_A2",
      "all_finals",
    ]:
      if row["model"].startswith("P02-"):
        values[row["kind"], row["scope"], row["model"]] = row
  changes = {}
  for row in rows(PA / "changes_summary.csv.gz"):
    if row["by"] != "all":
      continue
    key = row["contrast"], row["scope"]
    cases = sorted(counts[key], key=lambda x: float(x["sync_mm"]))
    r: dict = dict(
      row,
      better=sum(float(x["sync_mm"]) < 0 for x in cases),
      worse=sum(float(x["sync_mm"]) > 0 for x in cases),
    )
    for field, ix in (("min", 0), ("max", -1)):
      if cases:
        e = cases[ix]
        r[field] = f"{e['id']} {e['hand']} {float(e['sync_mm']):+.3f}"
    changes[key] = r
    results.append(r)
  table(PA / "primary.csv", results)
  return values, changes


def plots(curves, values, changes):
  fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
  for g, color in zip(GROUPS, PALETTE, strict=True):
    z = [x for x in curves.values() if x["group"] == g and x["arm"] == "BC"]
    for ax, (field, title) in zip(
      axes.ravel(),
      [
        ("total", "Training L1 loss"),
        ("base_total", "Fixed Val / native"),
        ("recovery_total", "Fixed Val / recovery"),
        ("clip", "Updates with gradient norm > 1"),
      ],
      strict=True,
    ):
      ax.plot(
        [d["step"] / 1024 for d in z],
        [d[field] for d in z],
        lw=1.8,
        label=g,
        color=color,
      )
      ax.set_title(title, loc="left")
      if field != "clip":
        ax.set_yscale("log")
      ax.set_xlabel("BC updates / 1,024")
      ax.grid(alpha=0.15)
      ax.spines[["right", "top"]].set_visible(False)
  axes[0, 0].legend(ncol=4, frameon=False)
  fig.suptitle("P02    |    Every 4,096 BC updates", fontsize=16)
  fig.savefig(FIG / "training.png", dpi=155)
  plt.close(fig)
  fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
  for i, (metric, unit) in enumerate(
    [("sync_mm", "position (mm)"), ("sync_deg", "orientation (deg)")]
  ):
    ax = axes[0, i]
    for g, color in zip(GROUPS, PALETTE, strict=True):
      vals = [
        num(values["late_BC", "quick", name(g, "BC", t)][metric]) for t in STEPS[-3:]
      ]
      ax.plot([128, 192, 256], vals, "o-", label=g, color=color)
    ax.set_xticks([128, 192, 256])
    ax.set_xlabel("BC updates / 1,024")
    ax.set_title("Quick 16   ·   " + unit, loc="left")
    ax = axes[1, i]
    for j, g in enumerate(GROUPS):
      parent = name(g, "BC", BC)
      x, y = [name(g, a, ENDS[-1]) for a in ("DA", "BCplus")]
      for u, (kind, a, b) in enumerate(
        [
          ("DA_minus_BC", x, parent),
          ("BCplus_minus_BC", y, parent),
          ("DA_minus_BCplus", x, y),
        ]
      ):
        diff = num(changes["__".join([kind, a, b]), "full"][metric])
        ax.bar(
          j + 0.245 * (u - 1),
          diff,
          width=0.22,
          color=PALETTE[u],
          label=["DA − BC", "BC+ − BC", "DA − BC+"][u] if j == 0 else None,
        )
    ax.set_xticks(range(4), list(GROUPS))
    ax.set_title("Full 162   ·   paired change in " + unit, loc="left")
    ax.axhline(0, lw=0.8, color="#222")
  axes[0, 0].legend(ncol=4, frameon=False)
  axes[1, 0].legend(ncol=3, frameon=False, fontsize=9)
  for ax in axes.ravel():
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
  fig.suptitle("P02    |    Synchronous error on common source ticks", fontsize=16)
  fig.savefig(FIG / "benchmark.png", dpi=155)
  plt.close(fig)


def global_deltas():
  fields = []
  for g in GROUPS:
    for tag in [
      name(g, "BC", BC),
      name(g, "DA", ENDS[-1]),
      name(g, "BCplus", ENDS[-1]),
    ]:
      data = rows(VA / tag / "summary.csv")
      for m in data:
        if m["dimension"] in ("all", "stratum"):
          fields.append(m)
  table(VA / "terminal.csv", fields)
  return {(x["endpoint"], x["pool"]): x for x in fields if x["dimension"] == "all"}


def opinion(g, curves, values):
  tags = [name(g, "BC", t) for t in STEPS[-3:]]
  m = [curves[tag] for tag in tags]
  tr = [x["total"] for x in m]
  fixed = [x["balanced_total"] for x in m]
  quick = [num(values["late_BC", "quick", tag]["sync_mm"]) for tag in tags]
  angle = [num(values["late_BC", "quick", tag]["sync_deg"]) for tag in tags]
  if not np.isfinite([*quick, *angle]).all():
    return "闭环共同支持不足，无法判断加长价值。"
  if tr[-1] < tr[0] and fixed[-1] > fixed[0]:
    return "训练损失下降但固定验证损失上升，泛化差距有扩大迹象。暂不支持加长。"
  if quick[-1] > quick[0] and angle[-1] > angle[0]:
    return "末段同步位置和姿态均回退。暂不支持加长。"
  if (
    fixed[-1] < fixed[1] < fixed[0]
    and quick[-1] < quick[1] < quick[0]
    and angle[-1] < angle[0]
  ):
    return "固定验证和同步位置连续改善，姿态末点也改善。后续可优先验证加长收益。"
  if abs(fixed[-1] / fixed[0] - 1) < 0.02 and abs(quick[-1] / quick[0] - 1) < 0.02:
    return "固定验证和同步位置净变化均小于 2%，接近平台，加长优先级低。"
  return "离线与闭环未同时持续改善，现有证据不足以优先加长。"


def change_row(label, row):
  return [label, *diffs(row), support(row), f"{row['better']}/{row['worse']}"]


def result_table(rows_):
  return md(["差值", *TITLES, "共同拍/计划拍", "位置降/升"], rows_)


def per_group(g, curves, values, changes, metrics, tests, rounds):
  tags = [name(g, "BC", BC), *[name(g, a, n) for a in ("DA", "BCplus") for n in ENDS]]
  bc, d1, d2, p1, p2 = tags
  names = ["BC", "DA-R1", "DA-R2", "BC+-R1", "BC+-R2"]
  late = []
  for step in STEPS[-3:]:
    tag = name(g, "BC", step)
    a = curves[tag]
    b = values["late_BC", "quick", tag]
    late.append(
      [
        step,
        fmt(a["total"], 6),
        fmt(a["base_total"], 6),
        fmt(a["recovery_total"], 6),
        fmt(a["balanced_total"], 6),
        fmt(100 * a["clip"], 2),
        fmt(b["sync_mm"]),
        fmt(b["sync_deg"]),
        support(b),
      ]
    )
  content = [
    f"## {g} 组",
    opinion(g, curves, values),
    md(
      [
        "BC 步",
        "训练",
        "基础探针",
        "纠偏探针",
        "均衡探针",
        "裁剪 %",
        "同步 mm",
        "同步 °",
        "快评共同拍/计划拍",
      ],
      late,
    ),
  ]
  for scope, kind, desc in [
    ("quick", "five_endpoints", "快速 16 的五端点共同支持"),
    ("full", "joint_finals", "完整 162 的三终点共同支持"),
  ]:
    records = []
    for tag, label in zip(tags, names, strict=True):
      if scope == "full" and tag not in [bc, d2, p2]:
        continue
      m = values[kind, scope, tag]
      r = tests[tag]
      records.append(
        [label, fmt(r["tau_ms"]), *diffs(m), support(m), m["lost"], r["terminal"]]
      )
    content.extend(
      [
        f"### {desc}",
        md(
          ["阶段", "标定 ms", *TITLES, "共同拍/计划拍", "损失拍", "整端点终止"], records
        ),
      ]
    )
    contrasts = [
      ("DA_minus_BC", d2, bc),
      ("BCplus_minus_BC", p2, bc),
      ("DA_minus_BCplus", d2, p2),
    ]
    if scope == "quick":
      contrasts += [
        ("DA_minus_BC", d1, bc),
        ("BCplus_minus_BC", p1, bc),
        ("DA_minus_BCplus", d1, p1),
        ("DA_R2_minus_R1", d2, d1),
        ("BCplus_R2_minus_R1", p2, p1),
      ]
    delta = []
    for label, a, b in contrasts:
      k = "__".join([label, a, b])
      delta.append(
        change_row(
          names[tags.index(a)] + " − " + names[tags.index(b)], changes[k, scope]
        )
      )
    content.append(result_table(delta))
  content.append(
    md(
      ["全量离线 RMSE", "V99 基础", "V99 纠偏", "P01 Val"],
      [
        [
          names[tags.index(t)],
          *[fmt(metrics[t, p]["rmse"], 4) for p in ("base", "fork", "regression")],
        ]
        for t in (bc, d2, p2)
      ],
    )
  )
  content.append(
    md(
      ["在线计划", "主拍", "尾拍", "有效拍", "轴", "回执", "重同步", "提前终止"],
      [
        [
          r,
          *[
            rounds[g, r][k]
            for k in ("main", "tail", "valid", "axes", "commits", "resync", "terminal")
          ],
        ]
        for r in ("1", "2")
      ],
    )
  )
  r = changes["__".join(["DA_minus_BCplus", d2, p2]), "full"]
  content.append(
    f"DA 与等预算 BC+ 的同步位置差在各任务手中的最小值为 {r.get('min', 'NA')} mm，最大值为 {r.get('max', 'NA')} mm。分组极值用于查看相反方向的例子。"
  )
  if g in "CD":
    content.append(
      "两条续训均停用人工纠偏。BC+ 与 BC 的 V99 纠偏差还包含新预算、学习率和重新混合基础数据的影响，不能单独归因于停用纠偏。"
    )
  return content


def calibration_table():
  result = []
  for scope in ("quick", "full"):
    records = rows(OUT / "benchmark" / (scope + "-lag-status.csv"))
    selected = [r for r in records if r["endpoint"].startswith("P02-")]
    for label, group in [
      (scope, selected),
      *((r["endpoint"], [r]) for r in records if not r["endpoint"].startswith("P02-")),
    ]:
      result.append(
        [
          label,
          len(group),
          sum(bool(r["tau_ms"]) for r in group),
          *[
            sum(int(r.get(k) or "0") for r in group)
            for k in (
              "identified",
              "edge_zero",
              "edge_150",
              "unexcited",
              "flat_or_multimodal",
              "no_support",
            )
          ],
        ]
      )
  return md(
    [
      "独立标定",
      "端点",
      "获得统一时延",
      "可辨通道",
      "0 ms 边界",
      "150 ms 边界",
      "激励不足",
      "平坦或多峰",
      "无支持",
    ],
    result,
  )


def main():
  curves = tracks()
  metrics = global_deltas()
  values, changes = paired()
  tests = {r["id"]: r for r in rows(OUT / "benchmark/endpoints.csv")}
  rounds = {(r["group"], r["round"]): r for r in rows(OUT / "online/rounds.csv")}
  job = read(OUT / "provenance/execution.json")
  b = job["benchmark"]
  updates = job["training"]
  live = job["online"]
  overview = []
  for g in GROUPS:
    t1, t2, t3 = name(g, "BC", BC), name(g, "DA", ENDS[-1]), name(g, "BCplus", ENDS[-1])
    summary = [values["joint_finals", "full", t] for t in (t1, t2, t3)]
    overview.append(
      [
        g,
        *[fmt(m["sync_mm"]) + " / " + fmt(m["sync_deg"]) for m in summary],
        opinion(g, curves, values),
      ]
    )
  text = [
    "# MZ2603 P02 · A2@P2 四组基模",
    "各组内在三终点共同支持上比较完整 162 项，单元格为同步位置 mm / 姿态 °。末段判断来自初始 BC 的三个晚期检查点。未追加训练。",
    md(["组", "BC", "DA", "BC+", "是否值得后续加长 BC"], overview),
    f"共 {updates['updates']:,} 次有效更新，{updates['positions']:,} 个样本位置。在线 {live['records']:,} 条，实际执行主段 {live['main']:,} 拍，提前终止 {live['terminal']} 条。固定评测 {b['endpoints']} 个端点，标定 {b['calibration']} 次，开发回放 {b['development']:,} 次，提前终止 {b['terminal']} 次。学生固定回放教师调用 {b['teacher_calls']} 次。",
    f"有 {len(b['tau_na'])} 个学生端点无法确定统一时延。以下各栏按 8 条标定任务 × 双手 × 位置及旋转统计，每个端点 32 条曲线。",
    calibration_table(),
    "从原始波形重新计算每个端点 151 个网格位置并核对判据。必须在两手的位置、姿态四类中各有可辨结果才合成统一时延。搜索边界不作为时延估计。NA 项仍保留同步误差和开发任务可辨的 M1。逐条曲线见 benchmark 下的 lag-grid 表。",
    "![训练与独立验证](figures/training.png)",
    "![共同支持的闭环轨迹](figures/benchmark.png)",
    "## 读表",
    "训练损失取截至该点的 4,096 步平均。固定验证每层 4,096 拍。晚期快评在三点的共同源拍上计算，五端点和三终点表分别另取共同支持。各差值表再按所列两者取交集，不能用上表独立均值代替。共同拍与计划拍按任务手计，损失拍为可用拍减共同拍。位置降/升为同步位置误差下降/上升的任务手数，相等或缺测另计。NA 保留缺失。",
    "加长判断只描述这次单种子曲线。均衡探针和快评位置从 131,072 至 262,144 的净变化均小于 2% 时作为平台参考，若训练与验证反向或同步位置与姿态均回退则先列风险。该规则未用于训练停止或模型选择。",
  ]
  for g in GROUPS:
    text.extend(per_group(g, curves, values, changes, metrics, tests, rounds))
  text.append("## 跨组比较")
  for a, c, desc in [
    ("B", "A", "扩大覆盖"),
    ("C", "B", "离线人工纠偏"),
    ("D", "C", "双分支编码"),
  ]:
    text.append(f"### {a} − {c} · {desc}")
    delta = []
    counter = []
    for arm, t in [("BC", BC), ("DA", ENDS[-1]), ("BCplus", ENDS[-1])]:
      k = "__".join([a + "_minus_" + c, name(a, arm, t), name(c, arm, t)])
      r = changes[k, "full"]
      delta.append(change_row(arm, r))
      counter.append(
        [arm, r.get("min", "NA"), r.get("max", "NA"), r["eligible"], r["case_hands"]]
      )
    text.extend(
      [
        result_table(delta),
        md(
          ["阶段", "位置最小差 mm", "位置最大差 mm", "有交集的任务手", "计划任务手"],
          counter,
        ),
      ]
    )
  text.append("### B、C 差距的变化")
  cb = []
  for arm in ["DA", "BCplus"]:
    for t in ENDS:
      scope = "full" if t == ENDS[-1] else "quick"
      key = "__".join(
        [
          "CB_change_" + arm,
          name("C", arm, t),
          name("B", arm, t),
          name("C", "BC", BC),
          name("B", "BC", BC),
        ]
      )
      cb.append(change_row(f"{arm} {t} {scope}", changes[key, scope]))
  text.extend(
    [
      "下表在四端点交集上计算续训的 C−B 减去初始 BC 的 C−B。负值表示差距向 C 更优的方向变化。",
      result_table(cb),
    ]
  )
  similar = changes[
    "__".join(["similar_pass_count", name("A", "BC", 65536), name("B", "BC", BC)]),
    "quick",
  ]
  text.extend(
    [
      "### 近似等遍数的补充比较",
      result_table([change_row("A 65,536 − B 262,144", similar)]),
      "A、B 初始 BC 每拍平均访问约 19.72、4.92 次，C、D 约 4.68 次基础与 2.33 次纠偏。A 的 65,536 与 B 的 262,144 仅接近等遍数，学习率阶段和更新预算不同。A 与 B 反映既定覆盖补采的综合效果。C、D 只在初始 BC 共用全部样本，在线访问状态随策略而变。DA 与 BC+ 的比较控制了额外更新和基础半批，仍包含实际访问分布变化。",
    ]
  )
  ref = []
  for g, arm, t in endpoints():
    if full(arm, t):
      tag = name(g, arm, t)
      for q in ["A2", "H50"]:
        row = changes["__".join(["student_minus_" + q, tag, q]), "full"]
        ref.append(change_row(tag + " − " + q, row))
  text.extend(
    [
      "## 参考控制器",
      result_table(ref),
      "以上为各自交集。全部快速、完整范围以及四方差分的分母、支持损失、任务手极值与反例见 contrasts/primary.csv、measures_summary.csv.gz 和 changes.csv.gz。接收与终止条件见 benchmark/exceptions.csv.gz 和各端点 tables。固定回放与独立验证分别反映学生闭环和给定状态下的动作拟合。",
      "## 复现与查看",
      f"运行根为 `{TT}`。从训练机执行以下命令可打开整机回放。可按 clips/index.csv 的链接定位到源拍，查看实际目标、学生、A2 和对照模型。",
      "    source " + str(TT / "env.sh") + "\n    pyt -m p02t.viewer 8767",
      "详见 [方法与恢复](METHODS.md)、[执行核对](verification.json) 与 [选片索引](clips/index.csv)。所有时间从源拍零点计，图表下方不推断未测的长预算效果。",
      "![整机叠加回放](figures/viewer.png)",
    ]
  )
  plots(curves, values, changes)
  (OUT / "HANDOFF.md").write_text("\n\n".join(text) + "\n")


if __name__ == "__main__":
  main()
