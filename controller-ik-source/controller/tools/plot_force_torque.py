#!/usr/bin/env python3
"""Validate and plot final JointState effort from the real C++ force adapter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    root = args.data
    config = json.loads((root/"config.json").read_text())
    with (root/"body_cmd.csv").open() as f:
        raw = list(csv.DictReader(f))
    names = [f"{side}arm{i}_Joint" for side in "LR" for i in range(1, 8)]
    groups = {}
    for scenario in ["ideal", "lag_20ms"]:
        for name in names:
            rows = [r for r in raw if r["scenario"] == scenario and r["joint"] == name]
            assert len(rows) == 400, (scenario, name)
            groups[scenario, name] = {
                k: np.array([float(r[k]) for r in rows])
                for k in rows[0] if k not in ["scenario", "joint"]}
    model = Path(config["model"])
    limits = {j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()}
              for j in ET.parse(model).getroot().findall("joint") if j.find("limit") is not None}
    summary = {
        "urdf_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "yaml_sha256": hashlib.sha256(Path(config["yaml"]).read_bytes()).hexdigest(),
        "model": str(model), "calibrated_inertias": config["calibrated_inertias"],
        "frames_per_scenario": 400, "arm_joints": 14, "scenarios": {}}
    for scenario in ["ideal", "lag_20ms"]:
        summary["scenarios"][scenario] = {}
        for name in names:
            d = groups[scenario, name]
            assert all(np.isfinite(v).all() for v in d.values()), (scenario, name)
            gain = config["joints"][name]
            expected_a = d["a_target"] + gain["kp"]*(d["position"]-d["q_actual"]) + gain["kd"]*(d["velocity"]-d["v_actual"])
            assert np.allclose(d["a_unlimited"], expected_a, atol=1e-10, rtol=0)
            assert np.allclose(d["a_command"], np.clip(expected_a, -gain["max_command_acceleration"], gain["max_command_acceleration"]), atol=1e-10, rtol=0)
            assert np.allclose(d["effort"], np.clip(d["torque_unlimited"], -limits[name]["effort"], limits[name]["effort"]), atol=1e-10, rtol=0)
            assert np.max(np.abs(d["velocity"])) <= 6+1e-10
            assert np.max(np.abs(d["a_target"])) <= 20+1e-10
            assert np.min(d["position"]) >= limits[name]["lower"] and np.max(d["position"]) <= limits[name]["upper"]
            if scenario == "ideal":
                assert np.max(np.abs(d["position"]-d["q_actual"])) < 1e-10
                assert np.max(np.abs(d["velocity"]-d["v_actual"])) < 1e-10
            else:
                for k in ["position", "velocity", "a_target"]:
                    assert np.array_equal(d[k], groups["ideal", name][k]), (name, k)
            summary["scenarios"][scenario][name] = {
                "min_Nm": float(d["effort"].min()),
                "max_Nm": float(d["effort"].max()),
                "peak_abs_Nm": float(np.abs(d["effort"]).max()),
                "rms_Nm": float(np.sqrt(np.mean(d["effort"]**2))),
                "urdf_limit_Nm": limits[name]["effort"],
                "torque_clipped_frames": int(np.sum(np.abs(d["torque_unlimited"]-d["effort"]) > 1e-9)),
                "acceleration_clipped_frames": int(np.sum(np.abs(d["a_unlimited"]-d["a_command"]) > 1e-9)),
                "max_position_error_rad": float(np.abs(d["position"]-d["q_actual"]).max()),
                "max_abs_feedback_acceleration": float(np.abs(d["a_unlimited"]-d["a_target"]).max())}
    with (root/"timing.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary["timing_us"] = {}
    for key in ["trajectory_us", "force_us", "total_us"]:
        values = np.array([float(r[key]) for r in rows])
        summary["timing_us"][key] = dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)), maximum=float(values.max()))
    (root/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(14)
    for scenario, shift, color, label in [("ideal", -.18, "#2764a5", "理想跟踪反馈"),
                                        ("lag_20ms", .18, "#e77824", "人为设置 20 ms 运动跟踪滞后")]:
        peaks = [summary["scenarios"][scenario][n]["peak_abs_Nm"] for n in names]
        bars = ax.bar(x+shift, peaks, .34, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    ax.set_xticks(x, [n.replace("_Joint", "") for n in names])
    ax.set_ylabel("最终 /body_cmd.effort 峰值绝对值 / N·m")
    ax.set_title("MZ2501 V1.2：逐关节输出力矩\nMPC 限制 6 rad/s、20 rad/s²；kp=25、kd=10；固定基座、腰部静止")
    ax.legend(); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    ax.margins(y=.18)
    fig.tight_layout(); fig.savefig(root/"effort_peaks.png", dpi=170); plt.close(fig)

    selected = sorted(names, key=lambda n: summary["scenarios"]["ideal"][n]["peak_abs_Nm"], reverse=True)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, name in zip(axes.flat, selected):
        for scenario, color, label in [("ideal", "#2764a5", "理想反馈"), ("lag_20ms", "#e77824", "20 ms 滞后反馈")]:
            d = groups[scenario, name]
            ax.plot(d["time"], d["effort"], color=color, label=label, lw=1.5)
        ax.set_title(name);ax.set_ylabel("effort / N·m");ax.set_xlabel("回放时间 / s")
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle("峰值最大的四个关节：最终输出 effort\n输入为规定的反馈轨迹，本图不代表机器人动力学闭环仿真", fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(root/"effort_traces.png", dpi=170);plt.close(fig)

    lines = ["# 离线 /body_cmd effort 验证", "",
             "真实 C++ 轨迹处理器和力控处理器串联；没有发布 ROS 控制消息。模型、增益、输入姿态见 config.json。",
             "理想反馈采用同一时刻 MPC 参考 q/v；另一组人为规定运动状态滞后参考 20 ms。均非正向动力学闭环仿真。",
             "URDF 原始惯量由所选 controller YAML 中的双臂标定惯量覆盖；基座固定、腰部静止，其他未映射关节采用 neutral 状态。",
             "", "| 关节 | 理想反馈 effort 范围 / N·m | 20 ms 滞后 effort 范围 / N·m | URDF 上限 / N·m |",
             "|---|---:|---:|---:|"]
    for name in names:
        ideal = summary["scenarios"]["ideal"][name]
        lag = summary["scenarios"]["lag_20ms"][name]
        lines.append(f"| {name} | {ideal['min_Nm']:.3f} ～ {ideal['max_Nm']:.3f} | {lag['min_Nm']:.3f} ～ {lag['max_Nm']:.3f} | {ideal['urdf_limit_Nm']:g} |")
    lines += ["", "800 帧 × 14 个关节全部通过有限值、加速度反馈公式、加速度限幅、URDF 力矩限幅及目标关节位置限位检查。",
              "两组 q/v/a 目标逐元素一致；理想反馈下加速度误差修正项为零。逐帧数据见 body_cmd.csv。",
              "这里只给出双臂 14 关节的计算力矩；本处理器不改写腰部、夹爪、底盘的 effort。",
              "", "![各关节峰值](effort_peaks.png)", "", "![四个关节的力矩曲线](effort_traces.png)", ""]
    (root/"README.md").write_text("\n".join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
