"""Generate reproducible paired tables and a small evidence package from closed runs."""

import argparse
import shutil
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

GROUPS = {"fixed": "固定验证", "new": "业务验证"}
MAIN = ("position_mm", "angle_deg", "delay_ms", "aligned_mm", "aligned_deg")
NAMES = ("原时刻 mm", "原时刻 °", "时延 ms", "对齐 mm", "对齐 °")
CONTACT = ("contact_gt1", "contact_gt5", "contact_runs_50ms")


def review(root: Path, selection: str, report: Path):
  summary = read(root / "reports" / (selection + ".json"))
  tag = summary["chosen"]
  best = summary["candidates"][tag]
  lines = [
    "# 原始评测的复核表",
    "",
    "以下数字由原始评分结果生成。两个验证集分别统计，未合并打分。"
    "逐侧和逐条数据见 evidence 目录。所有距离以毫米计，角度以度计。",
    "",
  ]

  if summary.get("report_only"):
    lines.extend(
      ["按后续确认的控制标准选型，接触只作记录。各组原始评分仍含接触门限。", ""]
    )

  def table(headers, rows):
    data = [headers, ["---"] * len(headers), *rows]
    for row in data:
      assert len(row) == len(headers)
      lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")

  def error(row):
    return [f"{row[k]:.3f}" for k in MAIN]

  def compare(rows, title):
    lines.extend(["### " + title, ""])
    table(
      ["模型", *NAMES, "接触 >1 mm 拍", ">5 mm 拍", "≥50 ms 段", "脱离"],
      [
        [name, *error(x["both"]), *[x["health"][k] for k in (*CONTACT, "detach")]]
        for name, x in rows
      ],
    )

  lines.extend(
    [
      "## 两组完整独立闭环",
      "",
      "按选型顺序列出。接触按整条仿真统计，姿态和位置按有效原始目标时刻统计。完整结果包括未入选的各组。",
      "",
    ]
  )
  for g, label in GROUPS.items():
    rows = [("Teacher", summary["teacher"][g])] + [
      (name, summary["candidates"][name]["metrics"][g]) for name in summary["rank"]
    ]
    compare(rows, label)
    lines.extend(["分手结果及两臂等权统计如下。", ""])
    table(
      ["模型", "手", *NAMES],
      [
        [name, side, *error(value)]
        for name, x in rows[:2]
        for side, value in x["hands"].items()
      ],
    )
    lines.extend(
      [
        "下表是选定模型减 Teacher 的差及按轨迹配对重采样的 95% 区间。"
        "区间用于描述当前样本，未对多次选择校正。",
        "",
      ]
    )
    pair = best["paired"][g]
    table(
      ["量", "差值", "2.5%", "97.5%"],
      [
        [
          n,
          f"{pair['delta'][k]:+.4f}",
          *[f"{v:+.4f}" for v in pair["paired_bootstrap_95"][k]],
        ]
        for n, k in zip(NAMES, MAIN, strict=True)
      ],
    )
    table(
      ["指标", "Teacher P95", f"{tag} P95", "Teacher P99", f"{tag} P99"],
      [
        [n, *[f"{x['both'][p + k]:.3f}" for p in ("p95_", "p99_") for _, x in rows[:2]]]
        for n, k in zip(NAMES, MAIN, strict=True)
        if k != "delay_ms"
      ],
    )
    lines.extend(["未通过项为 " + ("、".join(pair["failed"]) or "无") + "。", ""])
    table(
      [
        "模型",
        "总拍数",
        "速度越界",
        "加速度越界",
        "速度饱和",
        "加速度饱和",
        "指令跳变",
        "实测跳变",
      ],
      [
        [
          name,
          *[
            x["health"][k]
            for k in (
              "ticks",
              "speed_excess",
              "acceleration_excess",
              "speed_saturation",
              "accel_saturation",
              "command_jump_gt_0_1rad",
              "state_jump_gt_0_1rad",
            )
          ],
        ]
        for name, x in rows[:2]
      ],
    )
  lines.extend(
    [
      "## 按手部目标运动分段",
      "",
      "按左右手有效事件汇总。慢速要求线速度小于 0.1 m/s 且角速度小于 "
      "0.5 rad/s，快速为超过 1 m/s 或 3 rad/s，"
      "无法估速的事件单列。每段沿用整条轨迹该侧的时延。",
      "",
    ]
  )
  segments = read(root / "reports" / (tag + "-segments.json"))
  for g, label in GROUPS.items():
    lines.extend(["### " + label, ""])
    rows = []
    for kind, data in segments[g]["by_speed"].items():
      a, b = data["teacher"], data["student"]
      rows.append(
        [
          kind,
          a["n"],
          *[
            f"{x[k]:.3f}"
            for k in ("position_mm", "angle_deg", "aligned_mm", "aligned_deg")
            for x in (a, b)
          ],
        ]
      )
    table(
      [
        "目标运动",
        "点数",
        "T mm",
        "P mm",
        "T °",
        "P °",
        "T 对齐 mm",
        "P 对齐 mm",
        "T 对齐 °",
        "P 对齐 °",
      ],
      rows,
    )
    records = sorted(
      segments[g]["records"], key=lambda r: r["worst_aligned_mm"], reverse=True
    )
    lines.extend(
      [
        "按每只手一秒内的平均对齐位置误差增量排序，列出差距最大的三个片段。"
        "每个窗口至少 20 个有效点。",
        "",
      ]
    )
    table(
      ["记录", "手", "秒起点", "对齐增量 mm"],
      [
        [e["id"], e["side"], e["worst_second"], f"{e['worst_aligned_mm']:.3f}"]
        for e in records[:3]
      ],
    )

  lines.extend(
    [
      "## 早期筛选",
      "",
      "以下每组只有三条，配对控制相同。初筛和小规模试验均不进入完整选型。",
      "",
    ]
  )
  for test in ("screen", "pilot"):
    for g, label in GROUPS.items():
      x = read(root / "runs" / test / "scores" / (g + ".json"))
      assert x["n"] == 3
      compare(list(x["metrics"].items()), test + " " + label)
  lines.extend(
    [
      "## 原始到包压力测试",
      "",
      "这里不做 200 Hz 离线重采样，仍每 5 ms 决策。"
      "单独使用同样到包条件下的 Teacher。结果不参与选型。",
      "",
    ]
  )
  for g, label in GROUPS.items():
    src = root / "runs/rawPolicy/scores" / (g + ".json")
    if src.exists():
      x = read(src)
      assert x["full_cohort"] and tag in x["metrics"]
      compare([(key, x["metrics"][key]) for key in ("Teacher", tag)], label)
    else:
      lines.extend([label + "没有完整评分，见原始日志。", ""])
  lines.extend(
    [
      "## 训练证据",
      "",
      "每行对应一次已核验训练。单步抽样和多步窗口分列。"
      "去重计数按本轮采样池统计，不跨轮相加。"
      "多步训练另含锚点，最后两列取首段前 128 次与末段"
      "最后 128 次更新的动作 MAE，单位 rad/s²。",
      "",
    ]
  )
  runs = []
  audit_paths = sorted((root / "reports").glob("*-audit.json"))
  updates = 0
  checks = 0
  for file in audit_paths:
    a = read(file)
    name = file.stem.removesuffix("-audit")
    updates += a["updates"]
    checks += len(a["model"])
    samples = a["samples"]
    draws = sum(r.get("draws", r.get("anchor_draws", 0)) for r in samples)
    distinct = sum(r.get("distinct", 0) for r in samples)
    windows = sum(r.get("window_draws", 0) for r in samples)
    runs.append(
      [
        name,
        f"{a['model'][-1]['policy_parameters']:,}",
        a["updates"],
        len(a["model"]),
        f"{draws:,}",
        f"{distinct:,}" if distinct else "—",
        f"{windows:,}",
        f"{a['logs'][0]['first_128']['mae_rad_s2']:.4f}",
        f"{a['logs'][-1]['last_128']['mae_rad_s2']:.4f}",
      ]
    )
  table(
    [
      "实验",
      "参数",
      "更新",
      "检查点",
      "抽样拍",
      "不同拍",
      "窗口",
      "起始 MAE",
      "末尾 MAE",
    ],
    runs,
  )
  lines.extend(
    [
      f"共 {len(runs)} 组，{updates:,} 次更新，{checks} 个检查点。总数"
      "包括筛选和未入选的分支。探索性短探针和中断调试目录不计入总数。",
      "",
    ]
  )
  (report / "TABLES.md").write_text("\n".join(lines))
  evidence = report / "evidence"
  files = [root / "reports" / f"{selection}.{suffix}" for suffix in ("json", "csv")]
  files.extend(
    root / "reports" / f"{key}.json"
    for key in ("coverage", "arrival_status", tag + "-segments")
  )
  original = root / "reports/reduced_selection.json"
  if summary.get("report_only") and original.exists():
    frozen = read(original)
    assert frozen["runs"] == summary["runs"]
    assert frozen["teacher"] == summary["teacher"]
    for key, item in summary["candidates"].items():
      before = frozen["candidates"][key]
      assert item["model"] == before["model"] and item["metrics"] == before["metrics"]
      assert before["pass_all"] == all(
        v["original_passed"] for v in item["paired"].values()
      )
      for g, pair in item["paired"].items():
        assert pair["original_failed"] == before["failed"][g]
        assert pair["failed"] == [
          k for k in pair["original_failed"] if k not in summary["report_only"]
        ]
    files.append(original)
  files.extend(audit_paths)
  files.extend((root / "reports").glob("*-motion.json"))
  files.extend((root / "reports").glob("*-steady.json"))
  files.extend((root / "reports").glob("*-response.json"))
  files.extend(
    root / "freeze" / name
    for name in (
      "plan.yaml",
      "abi.json",
      "clearance.json",
      "steady.json",
      "hands.json",
      "nearby.json",
    )
  )
  for run in (*summary["runs"], "screen", "pilot", "rawPolicy"):
    for g in GROUPS:
      src = root / "runs" / run / "scores" / (g + ".json")
      if src.exists():
        files.append(src)
  files.extend(
    (
      root / "onnx/selected/check.json",
      root / "exports" / best["run"] / tag / "contract.json",
    )
  )
  inventory = {}
  for src in files:
    rel = src.relative_to(root)
    dest = evidence / rel
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(src, dest)
    assert sha(src) == sha(dest)
    inventory[str(rel)] = sha(dest)
  dump(evidence / "hashes.json", inventory)
  print(
    "audit runs",
    len(runs),
    "updates",
    updates,
    "checkpoints",
    checks,
    "evidence",
    len(files),
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("selection")
  parser.add_argument("--output", type=Path, default=Path("reports/mz2603_pure_mlp"))
  args = parser.parse_args()
  args.output.mkdir(exist_ok=True, parents=True)
  review(args.root, args.selection, args.output)
