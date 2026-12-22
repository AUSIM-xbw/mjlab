"""Make the local analysis bundle after the browser check, without duplicating raw arrays."""

import os
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from benchmark_v1.common import read, rows, sha, table

from .base import BATCHES, OUT, ROOT
from .inventory import CODE, each, inspect

NAME = "MZ2603-P02-Data-A2-P2-Analysis.zip"


def fmt(x):
  return "NA" if x is None or x == "" else f"{float(x):.4f}"


def pct(a, b):
  return f"{100 * a / b:.3f}%" if b else "NA"


def markdown(headers, items):
  return "\n".join(
    "| " + " | ".join(map(str, v)) + " |"
    for v in (headers, ["---"] * len(headers), *items)
  )


def grand(batches, field):
  result = Counter()
  for batch in batches:
    result.update(batch[field])
  return result


def caveats(batches, out, v):
  if not v["repeat_count"]:
    return ""
  details = [
    x
    for b in batches
    if b.get("prefix_repeat")
    for x in rows(out / f"manifests/{b['batch']}-same-input-replay.csv")
  ]
  peak = {
    name: max(float(row[name]) for row in details)
    for name in ["q", "v", "raw", "receipt"]
  }
  return f"""B01 最初没有在候选拍额外落物理快照。GPU 从相同初态重放时，即使提交相同的实际回执也可能出现反馈末位差异。对未能取得三份完全相同原前缀的 {len(details):,} 个锚点，保留了原基础波形，并在同一母 ID、同一拍号、同一输入下单独重跑原生前缀、留存完整物理快照。三支均从对应重跑状态分叉。首次基础回放至重跑前缀的最大关节角、速度偏差分别为 {peak["q"]:.6g} rad 和 {peak["v"]:.6g} rad/s，原始请求最大差 {peak["raw"]:.6g} rad/s²，回执各字段最大绝对差 {peak["receipt"]:.6g}。该差值表见 `manifests/B01-same-input-replay.csv`。这批重跑不另计时长，跨原生轨迹比较时可按 `history.csv.gz` 的 `repeat` 分层。B02 起原生基础运行直接保存候选拍的积分快照。"""


def terminations(out, failures):
  from benchmark_v1.runtime import DetachmentRule
  from p01.base import JOINTS

  from .base import AX
  from .records import load, wave

  events = []
  traces = []
  rule = DetachmentRule.from_config()
  for item in failures:
    uid = item["id"]
    if item["pool"] != "native":
      events.append(
        f"{uid} {item['sign']} 在第 {item['ticks']} 次推进后停止，原始原因 {item['reason']}。"
      )
      continue
    w = load(wave(dict(id=uid, batch_id=uid.split("-")[0])), check=True)
    q = w["receipt"][:, 0]
    v = w["receipt"][:, 1]
    feedback = w["body_state"][1:, AX]
    mask = rule.axis_mask(q, v, feedback)
    reason = item["reason"]
    info = f"{uid} 实际推进 {len(q)} 次，保留 {int(w['axis'].any(1).sum())} 拍有效监督，原因 {reason}。"
    if reason == "detachment":
      active = np.flatnonzero(rule.sustained(mask)[-1])
      assert len(active)
      for j in active:
        info += f" {JOINTS[j]} 连续 {rule.sustained_ticks} 拍满足脱离条件。最后一次命令位置 {q[-1, j]:.6f} rad，实测 {feedback[-1, j]:.6f} rad，命令速度 {v[-1, j]:.6f} rad/s。"
        for k in range(len(q)):
          traces.append(
            dict(
              id=uid,
              k=k,
              axis=JOINTS[j],
              q_cmd=q[k, j],
              v_cmd=v[k, j],
              q_meas=feedback[k, j],
              gap=q[k, j] - feedback[k, j],
              axis_trigger=mask[k, j],
              low=rule.lower[j],
              high=rule.upper[j],
              overshoot=rule.overshoot_rad,
              band=rule.boundary_band_rad,
              required=rule.sustained_ticks,
            )
          )
    events.append(info)
  if traces:
    table(out / "teacher/detachment.csv.gz", traces)
  return "\n\n".join(events)


def report(out, v, batches):
  first, last = v["batches"][0], v["batches"][-1]
  n, f = [v["denominators"][p] for p in ("native", "forks")]
  volume = markdown(
    [
      "来源",
      "条或窗",
      "计划拍",
      "实有主拍",
      "可监督拍",
      "可监督 h",
      "全轴有效拍",
      "部分有效拍",
      "有效轴拍",
      "有效手拍",
      "零标签条或窗",
      "最长空洞拍",
    ],
    [
      [
        k,
        r["records"],
        r["planned"],
        r["n"],
        r["valid"],
        f"{r['valid'] / 720000:.4f}",
        r["full"],
        r["partial"],
        r["axes"],
        r["hands"],
        r["zero"],
        r["longest_hole"],
      ]
      for k, r in (("A2 原生基础", n), ("正负恢复窗", f))
    ],
  )
  coverage = {
    (r["batch"], r["layer"], r["grid"]): r for r in rows(out / "coverage/growth.csv")
  }
  cr = []
  for name, k in [
    ("左 100 mm", "h0_100"),
    ("右 100 mm", "h1_100"),
    ("左 25 mm", "h0_25"),
    ("右 25 mm", "h1_25"),
    ("左方向与绕轴", "h0_rot"),
    ("右方向与绕轴", "h1_rot"),
    ("左 100 mm 与姿态", "h0_pose"),
    ("右 100 mm 与姿态", "h1_pose"),
    ("双手位置", "both"),
    ("相对位置", "relative"),
    ("相对姿态", "relative_rot"),
    ("腰姿", "waist"),
    ("双臂构型", "arms"),
  ]:
    start = coverage[first, "supervised", k]
    z = coverage[last, "supervised", k]
    t = coverage[last, "target", k]
    cr.append(
      [
        name,
        start["cumulative"],
        z["cumulative"],
        z["new_from_first"],
        z["independent3"],
        t["no_supervision"],
      ]
    )
  cover = markdown(
    ["格网", "首批有效格", "最终有效格", "新增有效格", "至少三族", "仅有目标的格"], cr
  )
  moves = {
    (r["batch"], r["hand"]): int(r["cells"])
    for r in rows(out / "coverage/combinations.csv")
    if r["layer"] == "supervised"
  }
  extra = [moves[last, h] - moves[first, h] for h in ("0", "1")]
  matrix = rows(out / "pairs/summary.csv")
  contrasts = []
  for name in ["G2", *[f"C{i}" for i in range(1, 7)]]:
    side = next(
      r
      for r in matrix
      if r["pair"] == name and r["window"] == "active" and r["hand"] == "left"
    )
    contrasts.append(
      [
        name,
        side["count"],
        side["valid_pairs"],
        side["raw_rms_n"],
        fmt(side["raw_rms_median"]),
        fmt(side["adopted_rms_median"]),
      ]
    )
  paired = markdown(
    [
      "族别",
      "结构对",
      "有效跟踪对",
      "有共同有效轴的对",
      "请求差 RMS 中位数",
      "采用差 RMS 中位数",
    ],
    contrasts,
  )
  c6 = rows(out / "pairs/C6.csv.gz")
  pure = sum(int(t["pure_n"]) for t in c6)
  response = sum(int(t["pure_response"]) for t in c6)
  with_pure = sum(int(t["pure_n"]) > 0 for t in c6)
  phase = grand(batches, "phases")
  st = grand(batches, "outcomes")
  grade = grand(batches, "grade")
  rden = f["records"]
  windows = Counter()
  requested = Counter()
  nominal = defaultdict(Counter)
  for row in each(out / "recovery/branches.csv.gz"):
    for flag in ("swallowed", "unchanged"):
      windows[flag] += row.get(flag) == "True"
    for name in ("drive_clip", "inject_modified", "modified", "protection", "bypass"):
      windows[name] += int(row.get(name) or "0")
    requested[row["prior"]] += 1
    nominal[row["prior"]][row["grade"]] += 1
  tab = []
  for name in ("small", "medium", "large", "none", "unknown"):
    tab.append([name, requested[name], grade[name], pct(grade[name], rden)])
  levels = markdown(["强度档", "计划幅比对应窗", "实测窗", "实测比例"], tab)
  table(
    out / "recovery/calibration_matrix.csv",
    [
      dict(prior=k, grade=g, n=qty)
      for k, vv in sorted(nominal.items())
      for g, qty in sorted(vv.items())
    ],
  )
  phases = rows(out / "recovery/phase_summary.csv")
  by_phase = markdown(
    [
      "阶段",
      "实有拍",
      "有效拍",
      "状态与动作均有差异的有效拍",
      "请求与零支 RMS",
      "请求与上一拍采用 RMS",
    ],
    [
      [
        r["stage"],
        r["ticks"],
        r["valid"],
        r["both_changed"],
        fmt(r["request_rms"]),
        fmt(r["copy_rms"]),
      ]
      for r in phases
    ],
  )
  dev = next(x for x in phases if x["stage"] == "deviated")
  p02 = Counter()
  for x in each(out / "teacher/cases.csv.gz"):
    for field in (
      "initial_reject",
      "not_received",
      "ik_failed",
      "corrected",
      "command_limit",
      "state_limit",
      "contact",
      "own",
      "braking",
      "bypass",
    ):
      p02[field] += int(x[field])
  metrics = [
    x
    for x in each(out / "teacher/strata.csv.gz")
    if x["batch"] == last + "+" and x["group_by"] in ("suite", "all")
  ]
  scenario = markdown(
    [
      "来源",
      "条数",
      "M2 可用条",
      "同步位置 mm",
      "同步姿态 °",
      "M2 mm",
      "M3 °",
      "有效拍",
      "命令越界拍",
      "实测越界拍",
    ],
    [
      [
        r["level"],
        r["n"],
        r["M2_n"],
        *[fmt(r[k]) for k in ("p_sync", "r_sync", "M2", "M3")],
        r["total_valid"],
        r["total_command_limit"],
        r["total_state_limit"],
      ]
      for r in metrics
    ],
  )
  limits = Counter()
  for r in each(out / "teacher/limits.csv.gz"):
    limits[(r["kind"], r["axis"])] += int(r["end"]) - int(r["start"])
  worst = (
    "，".join(f"{a} {j} 共 {t} 轴拍" for (a, j), t in limits.most_common(5))
    or "无越界轴"
  )
  tests = read(OUT / "provenance/limits_probe.json")
  total = n["n"] + f["n"]
  usable = n["valid"] + f["valid"]
  delta = n["planned"] + f["planned"] - total
  severity = read(OUT / "recovery/severity.json")
  message = caveats(batches, out, v)
  terminal = terminations(out, v["failures"])
  decisions = "需在训练前另定新 Val 规模与采样、四档数据预算、基础与纠偏比例、恢复阶段权重、各轴及 Jacobian 尺度、低覆盖与失效状态的采样口径，以及是否将同输入重跑的前缀单列。"
  body = f"""# MZ2603 P02 数据交接

{("本次四批生产和验收完成。" if v["complete"] else "仅独立开发样本。")}实有 {total:,} 主拍，共 {total / 720000:.4f} h。其中 {usable:,} 拍至少一轴有合法请求，折合 {usable / 720000:.4f} h。未执行后缀 {delta:,} 拍。独立的 A2@P2 固定开发参考复用 8 条标定和 162 条评测，锁定时延 {v["teacher_reference"]["tau_ms"]:.6f} ms。训练更新和学生网络调用均为 0。

{volume}

{terminal}

主拍按 200 Hz 折算。基础含尾拍的实推进量 {n["physical"]:,}，正负支含脉冲的实推进量 {f["physical"]:,}。其中注入 {v["pulse_ticks"]:,} 拍，另有零参照 {v["reference_ticks"]:,} 拍。全部排除在候选时长之外。运行终止记录 {len(v["failures"])} 条，见 `verification.json` 和 `manifests/denominators.csv`。按拍或按窗统计时，零标签独立保留。

## 1　有效覆盖随批次增加了多少

{cover}

组合统计把目标的工具轴方向、起点 pitch 档与臂型、平移及角速度档联合分格。相对首批，左手新增 {extra[0]:,} 格，右手新增 {extra[1]:,} 格。`coverage/growth.csv` 给出各级网格、四层分母、交集与库外命中。`coverage/holes.csv.gz` 列出粗位置与方向空洞，`coverage/*-motion-h*.csv.gz` 标出新增组合与没有监督的组合。候选库离散，缺格的可达性仍未知。

## 2　同起点和配对任务能否分辨

{paired}

对比取活跃段。动作差的单位为 rad/s²，采用共同有效的轴，两手表共用同一组全身动作。跟踪按匹配支持另计。C6 在 {len(c6)} 对中有 {with_pure} 对存在历史仍完全相同、预览已可辨且两边全轴有效的拍，共 {pure:,} 拍，其中 {response:,} 拍请求差超过 1e-5 rad/s²。历史或物理反馈先分叉的场合不能把动作差单独归因于预览。`pairs/C6_order.csv.gz` 和 `pairs/C6_ticks.csv.gz` 保留数值分叉、FP32 分叉、阈值、共同支持、请求、执行和反馈。表中测得的差异无法单独证明学生可学性。

## 3　恢复窗里有多少有效纠偏

{levels}

零支噪声与物理阈值只用开发样本标定。位置分界 {severity["mm"][0]:.4f} / {severity["mm"][1]:.4f} mm，转角分界 {severity["deg"][0]:.4f} / {severity["deg"][1]:.4f}°，取二者较高档。幅比、部位、响应和保护共同影响实测档位，`recovery/calibration_matrix.csv` 给出实际迁移。初设幅比档和实测物理档分别记录，未重分位。没有实际注入 {windows["swallowed"]:,} 窗，状态未变 {windows["unchanged"]:,} 窗。注入时超出静态上限 {windows["drive_clip"]:,} 拍，执行器施加约束 {windows["inject_modified"]:,} 拍。

双手稳定且未再脱离 {st["stable"]:,} 窗，再次脱离 {st["escaped"]:,} 窗，1 s 内未稳定 {st["unrecovered"]:,} 窗，无可辨激励 {st["none"]:,} 窗，提前结束 {st["early"]:,} 窗，有效窗不足 {st["short"]:,} 窗。有效偏离尚未稳定的监督量 {phase["deviated_valid"]:,} 拍，占恢复有效拍 {pct(phase["deviated_valid"], f["valid"])}。其中状态及 A2 请求均有可辨差异的比例为 {pct(int(dev["both_changed"]), int(dev["valid"]))}。

{by_phase}

上半表为互斥状态，下半表按恢复开始后的 ms 固定切片。两种口径不可相加。各拍比较均对齐同一物理时间，没有逐窗寻优时延。`recovery/zero.csv.gz` 单列零支与原生 A2 的差异。`branches`、`stability`、`instants` 按窗及手保留与目标的同步误差、相对零支偏离、恢复、脱离及端点。

## 4　A2 的可评测支持和执行保护

{scenario}

基础首帧未接收 {p02["initial_reject"]:,} 条，未接收 {p02["not_received"]:,} 拍，IK 失败 {p02["ik_failed"]:,} 拍，旁路 {p02["bypass"]:,} 拍，原生制动 {p02["braking"]:,} 拍，执行修正 {p02["corrected"]:,} 拍，协议可评测 {p02["own"]:,} 拍。命令越界 {p02["command_limit"]:,} 拍，反馈越界 {p02["state_limit"]:,} 拍，接触 {p02["contact"]:,} 拍。分轴累计较多的项包括 {worst}。逐事件轴名、边界、幅度及连续时长见 `teacher/limits.csv.gz`。不同原因允许发生在同一拍。

基础有效的合法近似解共 {n["approx"]:,} 轴拍，当前 IK 无解且仍有可追溯监督的旧参考共 {n["old_ref"]:,} 拍。入口、IK、动作与评测分母分开，不能按是否跑完进行筛样。学生真实加速度积分力控路径在零初速、行程中点做了 {tests["tests"]} 项校验，16 轴静态上限均为 ±120 rad/s²，速度、停车距离、边界恢复和回执限制继续生效。基础示范使用 A2 原生分轴上限。

## 可复核范围与后续决定

{message}

本机入口 `http://127.0.0.1:8766/`，运行根 `{ROOT}`。从开始至交接核对用时 {v["seconds"] / 3600:.3f} h，写包前数据根实际占用 {v["root_bytes"] / 2**30:.3f} GiB。详见 `METHODS.md`、`verification.json`、`provenance/performance.csv`、`provenance/storage.csv`。轻量包不含整段波形、网格资产和全量逐拍训练张量。

{decisions}本轮未训练、未选模、未晋级。报告中的稳定、激励和有效性均为诊断或监督资格口径，不能推出下一阶段闭环性能。
"""
  (out / "HANDOFF.md").write_text(body, encoding="utf8")


def methods(out, v):
  text = f"""# 复核与使用

## 本机只读入口

`http://127.0.0.1:8766/` 可切换累计批次、筛选、定位 ID，展示实际 STL 整机、目标轨迹、误差与逐拍请求和回执。服务停止时运行

```bash
source {ROOT}/env.sh && pyt -m p02.serve --port 8766
```

按需抽取，命令产生的新文件写入当前运行根的 `extract/`。先在解压目录检查包内 SHA-256。大文件清单以数据根为相对原点，扫描完整数据需要时间。

```bash
sha256sum --quiet -c SHA256SUMS
source {ROOT}/env.sh
pyt -m p02.extract B01-F0001-1 --start 0 --stop 100
pyt -m p02.extract B01-A0001 --sign minus --start 0 --stop 220
cd "$P02"
gzip -dc review/manifests/raw.SHA256SUMS.gz | sha256sum --quiet -c -
```

运行工作树为 `{CODE.parents[1]}`，交付版本 `{v["revision"]}`。`provenance/code.json` 含起点、文件摘要和工作树。`implementation.patch` 相对于起点。`accepted.patch` 是核验时原工作区的差异记录，仅用于追溯。`commands.log` 保留各阶段真实命令及并发参数。`local_versions.csv.gz` 标识各阶段本地源文件、版本快照、构建产物、检查日志及运行日志。未上传数值实验资产。仓库历史基线和本次全仓检查见 `provenance/*-check.txt` 及 `*-type.txt`。以同环境局部检查、独立核验和实际运行记录作为本次增量验证。

## 单位与时轴

- 每主拍 5 ms，每拍五个 1 ms 物理子步。左闭右开，拍号从 0 起。基础 4,000 主拍及独立的 60 尾拍。恢复起点为 `k+length`，正负各 200 拍。1,000 ms 只取末次推进后的反馈。动作前反馈在索引 `i`，执行后在 `i+1`。标记 NS 的字段为 ns。腰 yaw、pitch 及左右各 J1–J7 共 16 轴，roll 锁定。角度、速度、加速度各用 rad、rad/s、rad/s²，末端误差用 mm、°。基座系位姿按 XYZ 米和 XYZW 四元数保存。
- A2 预览只使用原 200 Hz Buffer 的 5 个点。名义时间起点 k−5、终点 k−4，反馈戳 k，sequence 为 k+1。教师原生上限 30、30，两臂各 60、60、60、120、60、80、80。学生使用 P01-B 的积分力控和停车距离保护，16 轴静态 120。接口用真实回执推进，无学生网络。`provenance/student_limits.csv` 是独立的静态执行器测量。
- `manifests/base.csv.gz` 与 `anchors.csv.gz` 是基础和锚点清单。`history.csv.gz` 为每个三支共用的历史、物理快照、脉冲之后的源拍映射和摘要。相同母族继承 split。原预留 Val 和开发集未参与尺度、选点或补覆盖，未来新 Val 只保留种子域。四批清单分别锁定。`manifests/*-selection.json` 给出候选过滤、复用、配额与分层。`formal/B*/families/` 保存确定性候补与失败原因。C3 共享目标，通过清单覆盖第二个 q0。
- 前缀完整重放原生 IK、参考、MPC、预览、控制回执和真实反馈。无物理快照时从头推进，分叉要求与所用原生历史逐拍一致。有快照时按原历史重建教师上下文，物理恢复范围见 `provenance/restore.json`，包括时间、全自由度、求解器 warm start、控制量、延迟历史、腰部保持值、动作及传感器历史。重建反馈与前缀末帧精确比较。固定底座，推进无随机扰动。每支都从自身状态重新查询，按 independent_student 逐拍提交恰好一份真实回执。所有重放及开发样本只作核验。
- `native/` 和 `forks/` 为 Zstandard 压缩的 NPZ。`physical/` 是按原始母轨迹存放的快照，`native_repeat/` 和 `physical_repeat/` 保留同输入原生重跑。`statistics/{"{native,forks,pairs}"}/` 内的 `done.json` 包含每个数值和表格分片的 ID 与 SHA-256。`manifests/shards.csv.gz` 为索引。收集时按完整轨迹写，统计时逐份读取并对照落盘摘要。导出总清单沿用已检查的摘要，其余索引文件现算。
- 按目标 162、反馈 62、名义命令 66、历史 224 重建 514 维向量。标签是动作前 `raw`，不使用 `drive` 或执行结果替换。`receipt` 四块分别是位置、速度、力矩、采用加速度。`axis` 是最终监督掩码，`hand` 是依赖轴全有效的 Jacobian 掩码。`valid` 仅表达教师可溯源资格，还需时段和就绪限制。`reason` 来自历史分类器，代码 0 为精确、12 为合法近似，两者均保留。IK 新解失败时按实际参考的来源判断。自然零、旁路与无监督的零分开。无效标签在抽取视图用 NaN 标明。
- `coverage/*-scales.json` 是各累计池的 9 组 RMS、任务空间 Jacobian、速度统计和分母。原始值见 `group_raw`、`task`、`speed_raw`。接口附带的下限值仅保留旧实现口径。没有锁定训练尺度。分轴绝对分位数使用直方图上边界。`teacher/hands.csv.gz` 给出 observed、own、运动与静止、平移保姿态、旋转保位置等支持。M1 和 M4 不可辨时留空，校准时延只来自 A2 Calibration8，M2 和 M3 用同一时延插值。固定 B1 主口径 50 Hz 原相位，保留 200 Hz 附表。各组 `strata` 的批号加号表示累计。主结果先按手再按条等权，额外的 tick_weighted 按有效时长加权。
- 100、50、25 mm 网格从基座零点向负无穷取整。XYZ 编号依次偏移 256，按 512 进制打包。工具 +Z 按高度六带、方位八格，极点方位取零。绕轴以方位切向和它与工具轴的叉积定基，分 12 格。左为 h0，右为 h1。双手 100 mm 联合编号见 `cells.encode`。相对位姿在左手系计算。腰 pitch 三档为负、[0,0.025)、其余。臂型分 12 个角度桶，12 为低置信度。目标侧使用初态构型，FK 侧使用实测构型。平移速率分界 5、20、100、300、800、1500 mm/s，角速率分界 5、15、30、90、180 °/s，零速单独列，首拍不可差分。`coverage/*-unique_targets.csv.gz` 去掉族内同目标的重复。无见证只说明未找到。补覆盖对每手以已覆盖独立族数 n 取 1/√(n+1)，上限 1，再结合边界预算和保留候选，不读取教师误差。
- G2 每族八支两两比较。C1–C6 各一对。C2 按对应相位比较，目标与反馈插值、动作取邻近拍。`pairs/matched.csv.gz` 分列各边、交集及残余差。C6 分列精确浮点、FP32 和按量纲阈值。配对支持按相同历史严格判别，第一处反馈差异后不再视为纯预览证据。
- 脉冲用 A2 逐轴上限乘幅比、方向和半正弦，零支经历同长度的零注入。位置与 SO(3) 偏离按同一物理时间相对零支计算。净激励取脉冲末到随后 100 ms 的峰值，两通道取较高档。稳定诊断在峰后按手与通道取峰值 10% 与噪声容差较大者，连续 20 拍达标，另列之后的再脱离。尚未稳定留空。`recovery/phase_summary.csv` 的请求差按有效轴求 RMS。`state_changed` 在 q 或 v 轴上超过固定噪声阈值，`action_changed` 在原生请求上判别，阈值见 `severity.json`。诊断不裁样。
- 选片按事件筛选后以指标和 ID 排序，普通取四分位、中位取二分位、最差取最大。事件单选保留命中数，缺失记 0。`clips/windows` 提供短窗同步表，含同族配对、零支和正负支。大规模云图和 3D 回放依赖本机原始数据。扫描目录与并发吞吐见 `provenance`，多工作进程累计时间不能当墙钟耗时。

## 从新目录复现

以下为当前版本的可执行命令。历史首批分两路续跑的具体参数及前缀重放以 `provenance/commands.log` 为准。当前版本新运行的四批均直接保存物理快照。

"""
  (out / "METHODS.md").write_text(
    text + (CODE / "README.md").read_text(), encoding="utf8"
  )


def bundle(out, final):
  files = sorted(f for f in out.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
  checksum = out / "SHA256SUMS"
  checksum.write_text("".join(f"{sha(f)}  {f.relative_to(out)}\n" for f in files))
  dest = ROOT / "delivery" / NAME if final else out.parent / "development.zip"
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp = dest.with_suffix(".zip.part")
  with zipfile.ZipFile(
    tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
  ) as z:
    for f in [*files, checksum]:
      z.write(
        f,
        str(f.relative_to(out)),
        compress_type=zipfile.ZIP_STORED
        if f.suffix in (".png", ".gz")
        else zipfile.ZIP_DEFLATED,
      )
  with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None and len(z.namelist()) == len(files) + 1
  tmp.replace(dest)
  stamp = sha(dest)
  sig = dest.with_suffix(".zip.sha256")
  sig.write_text(f"{stamp}  {dest.name}\n")
  if final:
    target = Path(os.environ["OUTBOX"]) / dest.name
    if target.exists() and sha(target) != stamp:
      raise FileExistsError(target)
    if not target.exists():
      part = target.with_suffix(".zip.part")
      shutil.copyfile(dest, part)
      assert sha(part) == stamp
      part.replace(target)
    shutil.copyfile(sig, target.with_suffix(".zip.sha256"))
    print("LOCAL COPY", target)
  print("BUNDLE", dest, len(files) + 1, dest.stat().st_size, stamp)


def main(dry):
  out = ROOT / "dev/dashboard/review" if dry else OUT
  v, batches = inspect(["DEV"] if dry else BATCHES, out)
  report(out, v, batches)
  methods(out, v)
  bundle(out, not dry)


if __name__ == "__main__":
  main("DEV" in sys.argv)
