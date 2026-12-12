"""Render paired Validation measurements without rerunning a controller."""

import argparse
import csv
from pathlib import Path

import numpy as np
from mz2603_audit_unified_e3_layers import intervals
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_r3_compare import PARENT, health_ok, primary
from mz2603_r3_score import HANDS, summary


def table(header, rows):
  def line(row):
    assert len(row) == len(header)
    return "| " + " | ".join(map(str, row)) + " |"

  return "\n".join(
    [line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows)]
  )


def fmt(value, digits=3):
  return "—" if value is None else f"{value:.{digits}f}"


def endpoint(name, s):
  def pair(field, key):
    return " / ".join(fmt(field[h][key]["mean"]) for h in ("left", "right"))

  now = s["endpoint"]["source_clock"]
  aligned = s["endpoint"].get("fitted", {})
  delay = (
    " / ".join(fmt(aligned[h].get("delay_ms_median"), 1) for h in ("left", "right"))
    if aligned
    else "—"
  )
  return [
    name,
    f"{s['completed']}/{len(s['ids'])}",
    fmt(primary(s)),
    pair(now, "position_mm"),
    pair(now, "orientation_deg"),
    delay,
    pair(aligned, "position_mm") if aligned else "—",
    pair(aligned, "orientation_deg") if aligned else "—",
  ]


def constraints(name, s):
  cnt = s["counts"]
  moments = s["moments"]

  def pair(key):
    return f"{cnt[key + '_gt1mrad_ticks']} / {fmt(1000 * moments[key + '_overrun_rad']['max'], 5)}"

  return [
    name,
    cnt["ticks"],
    pair("nominal"),
    pair("physical"),
    cnt["detached_axis_ticks"],
    f"{cnt['self_contact_ticks']} / {cnt['self_contact_gt1mm_ticks']} / {fmt(moments['contact_mm']['max'])}",
    f"{cnt['a_limit_exceeded_ticks']} / {cnt['v_limit_exceeded_ticks']}",
    f"{fmt(s['rates']['accel_saturation'] * 100)} / {fmt(s['rates']['speed_saturation'] * 100)}",
    fmt(s["rates"]["corrected"] * 100) if "corrected" in s["rates"] else "—",
    " / ".join(
      fmt(moments["correction_abs_a_when_changed"][k]) for k in ("mean", "max")
    )
    if "corrected" in s["rates"]
    else "—",
  ]


def raw(name, s):
  r = s["rates"]
  m = s["moments"]
  runs = s["runs"]["illegal"]
  over = m["peak_axis_overrun_when_illegal_mrad"]
  return [
    name,
    fmt(100 * r["tracking"]),
    fmt(100 * r["position_illegal"]),
    fmt(100 * r["shadow_reject"]),
    fmt(100 * r["raw_collision"]),
    f"{fmt(over['mean'])} / {fmt(over['max'])}",
    (runs["longest"] or {}).get("span_ms", 0),
    f"{runs['returned']} / {runs['runs']}",
    fmt(s["endpoint"]["illegal"]["position_mm"]),
    fmt(m["all_raw_ik_mae_mrad"]["mean"]),
    fmt(m["all_raw_fk_mm"]["mean"]),
    f"{fmt(m['illegal_reference_q_mae_mrad']['mean'])} / {fmt(m['illegal_reference_v_mae_rad_s']['mean'])}",
  ]


def section(title, rows):
  return "\n\n".join(
    [
      "## " + title,
      table(
        [
          "模型",
          "完成",
          "同时刻双手 mm",
          "同时刻左 / 右 mm",
          "同时刻左 / 右 °",
          "左 / 右 ms",
          "对齐左 / 右 mm",
          "对齐左 / 右 °",
        ],
        [endpoint(k, v) for k, v in rows.items()],
      ),
      table(
        [
          "模型",
          "跟踪 %",
          "IK 越限 %",
          "影子拒绝 %",
          "原始构型碰撞 %",
          "越限均 / 峰 mrad",
          "最长 ms",
          "返回 / 段",
          "越限期间 mm",
          "IK mrad",
          "IK FK mm",
          "越限时参考 q / v",
        ],
        [raw(k, v) for k, v in rows.items() if "position_illegal" in v["rates"]],
      ),
      table(
        [
          "模型",
          "拍数",
          "名义拍 / 峰",
          "实测拍 / 峰",
          "脱离轴拍",
          "接触拍 / >1 mm 拍 / 峰 mm",
          "a / v 超限拍",
          "a / v 饱和 %",
          "执行修正 %",
          "修正均 / 峰",
        ],
        [constraints(k, v) for k, v in rows.items()],
      ),
    ]
  )


def screens(study, sweep):
  base = read(study / "RUNTIME_COMPARISON.json")["before_D7"][PARENT]
  groups = {}
  for k, heading in (("diagnostic", "冻结诊断 8 条"), ("sentinel", "独立列示 0726")):
    groups[heading] = {"D6 128 R2": base[k]["R2"], "D6 128 R3": base[k]["R3"]} | {
      f"D7 {x['step']} R3": x[k] for x in sweep["candidates"].values()
    }
  return groups


def score_keys(suite, model):
  return {
    "Teacher": "teacher-baseline-" + suite,
    "D6_R2": "baseline-" + suite,
    "D6_R3": f"complete-{suite}-{PARENT}",
    "D7_R3": f"complete-{suite}-{model}",
  }


def recording_table(study, full, path):
  """One row per physical replay, preserving hand counts for weighted checks."""
  rows = []
  for suite, cohort in full["cohorts"].items():
    for mode, name in score_keys(suite, full["D7"]).items():
      source = read(study / "scored" / (name + ".json"))
      assert summary(source["records"]) == cohort["scores"][mode]
      for record in source["records"]:
        stats = summary([record])
        counts = stats["counts"]
        item = {
          "suite": suite,
          "id": record["id"],
          "mode": mode,
          "source_mm": primary(stats),
          "source_deg": stats["endpoint"]["source_clock"]["orientation_deg"],
        }
        for hand in HANDS:
          values = record["hands"][hand]
          current = values["source_clock"]
          aligned = values.get("fitted", {})
          item.update(
            {
              hand + "_samples": current["position_mm"]["n"],
              hand + "_mm": current["position_mm"]["mean"],
              hand + "_deg": current["orientation_deg"]["mean"],
              hand + "_delay_ms": aligned.get("delay_ms"),
              hand + "_aligned_mm": aligned.get("position_mm", {}).get("mean"),
              hand + "_aligned_deg": aligned.get("orientation_deg", {}).get("mean"),
            }
          )
        rows.append(
          item
          | {
            "completed": record["completed"],
            "ticks": counts["ticks"],
            "hold_ticks": counts.get("hold_ticks"),
            "events": counts.get("events"),
            "ik_illegal_events": counts.get("position_illegal"),
            "r2_reject_events": counts.get("shadow_reject"),
            "contact_gt1mm_ticks": counts["self_contact_gt1mm_ticks"],
            "peak_contact_mm": stats["moments"]["contact_mm"]["max"],
            "nominal_gt1mrad_ticks": counts["nominal_gt1mrad_ticks"],
            "physical_gt1mrad_ticks": counts["physical_gt1mrad_ticks"],
            "correction_ticks": counts.get("corrected_ticks"),
            "accel_saturated_ticks": counts["accel_saturation_ticks"],
            "speed_saturated_ticks": counts["speed_saturation_ticks"],
            "input_sha256": record["input_sha256"],
          }
        )
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def contact_intervals(study, mode, suite, model):
  name = score_keys(suite, model)[mode]
  score = read(study / "scored" / (name + ".json"))
  side = read(study / "shadow" / name.removeprefix("teacher-") / "index.json")
  source = Path(side["teacher_comparison" if mode == "Teacher" else "source"])
  rows = []
  for item in score["records"]:
    (path,) = source.glob(f"{item['id']:04d}_*/waveform.npz")
    with np.load(path) as w:
      pen = w["penetration_mm"]
    assert (pen > 1).sum() == item["counts"]["self_contact_gt1mm_ticks"]
    starts, ends = intervals(pen > 1)
    for begin, end in zip(starts, ends, strict=True):
      rows.append(
        {
          "id": item["id"],
          "start_tick": int(begin),
          "ticks": int(end - begin),
          "max_penetration_mm": float(pen[begin:end].max()),
        }
      )
  return {
    "count": len(rows),
    "longest_ticks": max((r["ticks"] for r in rows), default=0),
    "at_least_10_ticks": sum(r["ticks"] >= 10 for r in rows),
    "intervals": rows,
  }


def render(study, out):
  sweep = read(study / "CHECKPOINT_SWEEP.json")
  full = read(study / "FULL_EVALUATION.json")
  assert full["selection_sha256"] == digest(study / "CHECKPOINT_SWEEP.json")
  name = sweep["selected_D7"]
  groups = screens(study, sweep)
  for k, group in zip(("diagnostic", "sentinel"), groups.values(), strict=True):
    group[name + " R2"] = full["D7_R2_diagnostic"][k]["R2"]
  contacts = {}
  effects = []
  for cohort, title in (
    ("fixed", "固定 31 条 Validation"),
    ("new", "新增业务 29 条 Validation"),
  ):
    report = full["cohorts"][cohort]
    groups[title] = report["scores"]
    contacts[cohort] = {
      key: contact_intervals(study, key, cohort, name) for key in report["scores"]
    }
    for delta in ("runtime", "training", "combined"):
      pair = report["paired"][delta]

      def bounds(label, pair=pair):
        return " 至 ".join(map(fmt, pair[label]["recording_paired_ci95"]))

      effects.append(
        [
          title,
          delta,
          fmt(pair["position_mm"]["delta"]),
          bounds("position_mm"),
          pair["position_mm"]["improved_recordings"],
          fmt(pair["orientation_deg"]["delta"]),
          bounds("orientation_deg"),
        ]
      )
  write_json(study / "CONTACT_INTERVALS.json", contacts)
  recording_table(study, full, out.with_name("VALIDATION_RECORDINGS.csv"))
  lines = [
    "# 同时间戳独立闭环结果",
    "[逐录制、逐手结果和实际支持点数](VALIDATION_RECORDINGS.csv) · [全量汇总与配对差值](FULL_EVALUATION.json)",
    f"冻结入选 D7 为 {name}。所有 Student 独立控制。旧、新 Test 均未打开。早期诊断和完整评测批宽不同。Teacher 为独立原生历史参考，未切换至 Student 的约束执行器。",
    "各手源时刻位置为欧氏距离，姿态为相对旋转角。时延是有足够运动的轨迹各自拟合结果的中位数。对齐结果只用于解释，未参与选型。原始 IK 误差按独立 Teacher 的匹配有效关节计算，IK FK 对当拍有效目标。原始构型碰撞指中间构型胶囊间距为负，物理接触按仿真穿透统计。",
    "越限率分母为目标事件，跟踪率分母为全部控制拍。越限幅度按越限时最差轴汇总。返回为下个合法事件出现在断流、重置或录制结束前。越限期参考 q / v 为对 Teacher 的 MAE，单位 mrad 和 rad/s。越限期位置误差仍来自同时刻实测 FK。",
    "名义与实测列为超过 1 mrad 的拍数和最大超出量 mrad。脱离为持续严重脱离的轴拍。a、v 饱和指任一轴达到上限的 99.9%。执行修正为请求到实际回执变化超过 1e−8 rad/s² 的拍占比，修正幅度只统计被修改的轴，单位 rad/s²。横线表示不适用或没有相应样本。各项计数与分母见 JSON。",
    "## 配对差值及 95% 区间",
    "runtime 为 D6 R3 减 D6 R2，training 为 D7 R3 减 D6 R3，combined 为 D7 R3 减 D6 R2。负值表示改善。独立抽样单位为整条录制。改善数按每条录制的双手等权位置误差计算。",
    table(
      ["队列", "变化", "位置 mm", "区间 mm", "改善条数", "姿态 °", "区间 °"], effects
    ),
  ]
  lines.extend(section(title, rows) for title, rows in groups.items())
  lines.append("## 物理接触持续时间")
  lines.append(
    "统计连续超过 1 mm 的实际自接触。另列达到采集终止阈值的区间，正式 Validation 全程保留，不删严重片段。[逐段证据](CONTACT_INTERVALS.json)"
  )
  lines.append(
    table(
      ["队列", "模型", "区间数", "至少 10 拍", "最长 ms"],
      [
        [cohort, mode, obj["count"], obj["at_least_10_ticks"], obj["longest_ticks"] * 5]
        for cohort, models in contacts.items()
        for mode, obj in models.items()
      ],
    )
  )
  out.write_text("\n\n".join(lines) + "\n")
  for key, group in groups.items():
    print(key, [(n, round(primary(v), 3), health_ok(v)) for n, v in group.items()])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  render(args.study, args.out)
