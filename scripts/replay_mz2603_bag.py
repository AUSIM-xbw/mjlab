"""Open-loop MZ2603 rosbag replay and joint/FK accuracy report.

uv run --with rosbags --with matplotlib scripts/replay_mz2603_bag.py BAG --output DIR
Uses publisher timestamps, 1 ms physics, zero-order-held position/velocity/effort.
Only the first body_state initializes dynamics. No fitted time shift or DR.
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from mjlab.actuator.native_pid_actuator import NativePidActuator
from mjlab.asset_zoo.robots.mz2603 import (
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.actuators import (
  SMR_ENGAGEMENT_ALPHA,
  SMR_ENGAGEMENT_BETA,
  GasSpringActuatorCfg,
  ParallelWaistActuatorCfg,
)
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation

matplotlib.use("Agg")


def read_bag(path, *, require_finite: bool = True):
  store = get_typestore(Stores.ROS2_HUMBLE)
  result = {"/body_cmd": [], "/body_state": [], "/target_pose": []}
  with Reader(path) as reader:
    for connection, timestamp, raw in reader.messages():
      if connection.topic not in result:
        continue
      msg = store.deserialize_cdr(raw, connection.msgtype)
      header = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
      if connection.topic == "/target_pose":
        poses = [
          [
            p.position.x,
            p.position.y,
            p.position.z,
            p.orientation.w,
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
          ]
          for p in msg.poses
        ]
        result[connection.topic].append((header, msg.header.frame_id, poses))
      else:
        ids = [list(msg.name).index(n) for n in PUBLIC_JOINT_NAMES]
        result[connection.topic].append(
          (
            header,
            timestamp,
            np.array(msg.position)[ids],
            np.array(msg.velocity)[ids],
            np.array(msg.effort)[ids],
          )
        )
  streams = {}
  for topic in ("/body_cmd", "/body_state"):
    records = result[topic]
    streams[topic] = {
      "ns": np.array([r[0] for r in records], dtype=np.int64),
      "bag_ns": np.array([r[1] for r in records], dtype=np.int64),
      "q": np.stack([r[2] for r in records]),
      "v": np.stack([r[3] for r in records]),
      "ff": np.stack([r[4] for r in records]),
    }
    assert np.all(np.diff(streams[topic]["ns"]) > 0), "Nonmonotonic publisher clock"
    if require_finite:
      assert np.isfinite(streams[topic]["q"]).all()
      assert np.isfinite(streams[topic]["v"]).all()
      assert np.isfinite(streams[topic]["ff"]).all()
  return streams, result["/target_pose"]


def stats(error):
  return {
    "rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
    "mae": np.mean(np.abs(error), axis=0).tolist(),
    "bias": np.mean(error, axis=0).tolist(),
    "p95_abs": np.percentile(np.abs(error), 95, axis=0).tolist(),
    "max_abs": np.max(np.abs(error), axis=0).tolist(),
  }


def fk(q):
  model = get_spec().compile()
  data = mujoco.MjData(model)
  joints = [int(model.joint(n).qposadr[0]) for n in PUBLIC_JOINT_NAMES]
  bodies = [model.body(n).id for n in ("Larm09_link", "Rarm09_link")]
  result = []
  for row in q:
    data.qpos[joints] = row
    mujoco.mj_kinematics(model, data)
    result.append(np.concatenate((data.xpos[bodies], data.xquat[bodies]), axis=1))
  return np.array(result)


def endpoint_velocity(q, v):
  """Frame-origin linear/angular velocity in base_link via J(q) @ qdot."""
  model = get_spec().compile()
  data = mujoco.MjData(model)
  joints = [int(model.joint(n).qposadr[0]) for n in PUBLIC_JOINT_NAMES]
  dofs = [int(model.joint(n).dofadr[0]) for n in PUBLIC_JOINT_NAMES]
  bodies = [model.body(n).id for n in ("Larm09_link", "Rarm09_link")]
  result = np.empty((len(q), 2, 6))
  jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
  for i, (position, velocity) in enumerate(zip(q, v, strict=True)):
    data.qpos[joints] = position
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    for side, body in enumerate(bodies):
      mujoco.mj_jacBody(model, data, jp, jr, body)
      result[i, side, :3] = jp[:, dofs] @ velocity
      result[i, side, 3:] = jr[:, dofs] @ velocity
  return result


def pose_errors(a, b):
  distance = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) * 1000
  dot = np.abs((a[..., 3:] * b[..., 3:]).sum(-1))
  angle = np.rad2deg(2 * np.arccos(dot.clip(0, 1)))
  return distance, angle


def plot_joint_series(out, ts, series, metrics, quantity):
  unit = "deg" if quantity == "position" else "rad/s"
  fig, axs = plt.subplots(7, 3, figsize=(17, 20), sharex=True)
  for j, ax in enumerate(axs.flat):
    if j >= len(PUBLIC_JOINT_NAMES):
      ax.axis("off")
      continue
    for values, label, color in zip(
      series,
      ("command", "measured", "mjlab"),
      ("0.65", "#2563eb", "#ea580c"),
      strict=True,
    ):
      ax.plot(ts, values[:, j], color=color, lw=0.9, label=label)
    ax.set_title(
      f"{PUBLIC_JOINT_NAMES[j]} | sim-real RMSE {metrics['sim_minus_measured']['rmse'][j]:.3f} {unit}",
      fontsize=10,
    )
    ax.set_ylabel(unit)
    ax.grid(alpha=0.2)
  axs[0, 0].legend(fontsize=8)
  for ax in axs[-1]:
    ax.set_xlabel("Time (s)")
  fig.suptitle(
    f"41waist_effort | 1 ms mjlab open-loop replay | joint {quantity}", fontsize=14
  )
  fig.tight_layout(rect=(0, 0, 1, 0.98))
  filename = (
    "joint_tracking.png" if quantity == "position" else "joint_velocity_tracking.png"
  )
  fig.savefig(out / filename, dpi=150)
  plt.close(fig)


def evaluate(out, streams, t0, trace_t, trace_q, trace_v, metadata):
  command, state = streams["/body_cmd"], streams["/body_state"]
  ts, tc = (state["ns"] - t0) * 1e-9, (command["ns"] - t0) * 1e-9
  mask = (ts >= 0) & (ts <= trace_t[-1])
  ts = ts[mask]
  measured, velocity = state["q"][mask], state["v"][mask]
  predicted = np.column_stack(
    [np.interp(ts, trace_t, trace_q[:, j]) for j in range(19)]
  )
  predicted_v = np.column_stack(
    [np.interp(ts, trace_t, trace_v[:, j]) for j in range(19)]
  )
  packets = np.searchsorted(tc, ts, side="right") - 1
  desired, desired_v = command["q"][packets], command["v"][packets]
  comparisons = {
    "sim_minus_measured": np.rad2deg(predicted - measured),
    "sim_minus_command": np.rad2deg(predicted - desired),
    "measured_minus_command": np.rad2deg(measured - desired),
  }
  joint = {k: stats(v) for k, v in comparisons.items()}
  joint_velocity = {
    "sim_minus_measured": stats(predicted_v - velocity),
    "sim_minus_command": stats(predicted_v - desired_v),
    "measured_minus_command": stats(velocity - desired_v),
  }
  # Preserve the previously published JSON field for existing readers.
  joint["velocity_sim_minus_measured_rad_s"] = joint_velocity["sim_minus_measured"]
  endpoint = {}
  predicted_fk, measured_fk, desired_fk = fk(predicted), fk(measured), fk(desired)
  end_errors = {}
  for name, a, b in (
    ("sim_minus_measured_fk", predicted_fk, measured_fk),
    ("sim_minus_command_fk", predicted_fk, desired_fk),
    ("measured_minus_command_fk", measured_fk, desired_fk),
  ):
    distance, angle = pose_errors(a, b)
    endpoint[name] = {"position_mm": stats(distance), "orientation_deg": stats(angle)}
    end_errors[name] = (distance, angle)
  end_v = [
    endpoint_velocity(q, v)
    for q, v in ((predicted, predicted_v), (measured, velocity), (desired, desired_v))
  ]
  endpoint_velocity_metrics, end_velocity_errors = {}, {}
  for name, a, b in (
    ("sim_minus_measured_fk", end_v[0], end_v[1]),
    ("sim_minus_command_fk", end_v[0], end_v[2]),
    ("measured_minus_command_fk", end_v[1], end_v[2]),
  ):
    linear = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) * 1000
    angular = np.rad2deg(np.linalg.norm(a[..., 3:] - b[..., 3:], axis=-1))
    endpoint_velocity_metrics[name] = {
      "linear_mm_s": stats(linear),
      "angular_deg_s": stats(angular),
    }
    end_velocity_errors[name] = (linear, angular)
  report = {
    **metadata,
    "samples": len(ts),
    "joint_names": PUBLIC_JOINT_NAMES,
    "joint_position_units": "degrees",
    "joint_velocity_units": "rad/s",
    "joint_metrics": joint,
    "joint_velocity_metrics": joint_velocity,
    "endpoint_frames": ["Larm09_link", "Rarm09_link"],
    "endpoint_reference": "Same-model FK of body_state; not external Cartesian measurement",
    "endpoint_metrics": endpoint,
    "endpoint_velocity_metrics": endpoint_velocity_metrics,
    "velocity_method": "Recorded joint velocity fields; same timestamp alignment as position; endpoint twist J(q) @ qdot in base_link; vector-difference norms, no numerical differentiation or smoothing",
  }
  (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
  with (out / "joint_metrics.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
      [
        "joint",
        "sim_vs_measured_rmse_deg",
        "sim_vs_measured_p95_deg",
        "sim_vs_measured_max_deg",
        "sim_vs_command_rmse_deg",
        "measured_vs_command_rmse_deg",
      ]
    )
    for j, name in enumerate(PUBLIC_JOINT_NAMES):
      w.writerow(
        [
          name,
          joint["sim_minus_measured"]["rmse"][j],
          joint["sim_minus_measured"]["p95_abs"][j],
          joint["sim_minus_measured"]["max_abs"][j],
          joint["sim_minus_command"]["rmse"][j],
          joint["measured_minus_command"]["rmse"][j],
        ]
      )
  with (out / "joint_velocity_metrics.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
      [
        "joint",
        "sim_vs_measured_rmse_rad_s",
        "sim_vs_measured_p95_rad_s",
        "sim_vs_measured_max_rad_s",
        "sim_vs_command_rmse_rad_s",
        "measured_vs_command_rmse_rad_s",
      ]
    )
    for j, name in enumerate(PUBLIC_JOINT_NAMES):
      w.writerow(
        [
          name,
          *[
            joint_velocity["sim_minus_measured"][k][j]
            for k in ("rmse", "p95_abs", "max_abs")
          ],
          *[
            joint_velocity[k]["rmse"][j]
            for k in ("sim_minus_command", "measured_minus_command")
          ],
        ]
      )
  with (out / "joint_curves.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
      [
        "time_s",
        *[
          n + suffix
          for suffix in (
            "_cmd_rad",
            "_measured_rad",
            "_sim_rad",
            "_cmd_rad_s",
            "_measured_rad_s",
            "_sim_rad_s",
          )
          for n in PUBLIC_JOINT_NAMES
        ],
      ]
    )
    w.writerows(
      np.column_stack(
        (ts, desired, measured, predicted, desired_v, velocity, predicted_v)
      )
    )
  with (out / "endpoint_velocity_curves.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
      [
        "time_s",
        *[
          f"{source}_{side}_{axis}_{unit}"
          for source in ("sim", "measured_fk", "command_fk")
          for side in ("left", "right")
          for axis, unit in (
            ("vx", "m_s"),
            ("vy", "m_s"),
            ("vz", "m_s"),
            ("wx", "rad_s"),
            ("wy", "rad_s"),
            ("wz", "rad_s"),
          )
        ],
      ]
    )
    w.writerows(np.column_stack((ts, *[v.reshape(len(ts), -1) for v in end_v])))
  with (out / "endpoint_curves.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
      [
        "time_s",
        "left_sim_measured_mm",
        "right_sim_measured_mm",
        "left_sim_measured_deg",
        "right_sim_measured_deg",
      ]
    )
    w.writerows(np.column_stack((ts, *end_errors["sim_minus_measured_fk"])))
  plot_joint_series(
    out, ts, [np.rad2deg(q) for q in (desired, measured, predicted)], joint, "position"
  )
  plot_joint_series(
    out, ts, [desired_v, velocity, predicted_v], joint_velocity, "velocity"
  )
  fig, axs = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
  for j in range(3):
    for col, values in enumerate(
      ((desired, measured, predicted), (desired_v, velocity, predicted_v))
    ):
      unit = "deg" if col == 0 else "rad/s"
      for data, label, color in zip(
        values,
        ("command", "measured", "mjlab"),
        ("0.65", "#2563eb", "#ea580c"),
        strict=True,
      ):
        y = np.rad2deg(data[:, j]) if col == 0 else data[:, j]
        axs[j, col].plot(ts, y, label=label, color=color, lw=0.9)
      axs[j, col].set_title(
        f"{PUBLIC_JOINT_NAMES[j]} | {'position' if col == 0 else 'velocity'}"
      )
      axs[j, col].set_ylabel(unit)
      axs[j, col].grid(alpha=0.2)
  axs[0, 0].legend(fontsize=8)
  for ax in axs[-1]:
    ax.set_xlabel("Time (s)")
  fig.suptitle("Waist position and velocity | same open-loop trajectory, no smoothing")
  fig.tight_layout()
  fig.savefig(out / "waist_position_velocity.png", dpi=150)
  plt.close(fig)
  fig, axs = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
  for side, name in enumerate(("Left", "Right")):
    for key, label, color in (
      ("sim_minus_measured_fk", "sim - measured FK", "#ea580c"),
      ("sim_minus_command_fk", "sim - command FK", "#64748b"),
      ("measured_minus_command_fk", "measured - command FK", "#2563eb"),
    ):
      distance, angle = end_errors[key]
      axs[0, side].plot(ts, distance[:, side], color=color, lw=1, label=label)
      axs[1, side].plot(ts, angle[:, side], color=color, lw=1)
    axs[0, side].set_title(name + " end effector")
    axs[0, side].set_ylabel("Position error norm (mm)")
    axs[1, side].set_ylabel("Orientation error (deg)")
    axs[1, side].set_xlabel("Time (s)")
    for ax in axs[:, side]:
      ax.grid(alpha=0.2)
  axs[0, 0].legend(fontsize=8)
  fig.suptitle(
    "FK comparison in base_link | Larm09_link / Rarm09_link | no external pose ground truth"
  )
  fig.tight_layout()
  fig.savefig(out / "endpoint_tracking.png", dpi=160)
  plt.close(fig)
  fig, axs = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
  for side, name in enumerate(("Left", "Right")):
    for key, color in zip(
      end_velocity_errors, ("#ea580c", "#64748b", "#2563eb"), strict=True
    ):
      linear, angular = end_velocity_errors[key]
      axs[0, side].plot(ts, linear[:, side], color=color, lw=1, label=key)
      axs[1, side].plot(ts, angular[:, side], color=color, lw=1)
    axs[0, side].set_title(name + " end effector")
    axs[0, side].set_ylabel("Linear velocity error norm (mm/s)")
    axs[1, side].set_ylabel("Angular velocity error norm (deg/s)")
    axs[1, side].set_xlabel("Time (s)")
    for ax in axs[:, side]:
      ax.grid(alpha=0.2)
  axs[0, 0].legend(fontsize=8)
  fig.suptitle(
    "Endpoint velocity via J(q) @ qdot in base_link | no external velocity ground truth"
  )
  fig.tight_layout()
  fig.savefig(out / "endpoint_velocity_tracking.png", dpi=160)
  plt.close(fig)
  velocity_rank = np.argsort(joint_velocity["sim_minus_measured"]["rmse"][:17])[::-1][
    :3
  ]
  velocity_summary = "、".join(
    f"{PUBLIC_JOINT_NAMES[j]} {joint_velocity['sim_minus_measured']['rmse'][j]:.4f} rad/s"
    for j in velocity_rank
  )
  lines = [
    "# 41waist_effort：mjlab 开环回放",
    "",
    "仅起点使用 body_state 的位置和速度初始化；其后固定回放 body_cmd 的位置、速度、前馈力矩。保留电机 PID 内环，不使用后续实测反馈纠正仿真。",
    "",
    f"完成 {trace_t[-1]:.3f} s，{len(ts)} 个评分时刻。按 Header 时间对齐，指令零阶保持，仿真结果线性插值到实测时间；未拟合时间平移。",
    "",
    f"速度复现误差（Sim–实测 RMSE）最大的三个动态关节：{velocity_summary}。位置与速度使用同一次仿真轨迹，不能根据位置曲线接近就认为速度瞬态也已复现。",
    "",
    "## 关节位置误差",
    "",
    "单位：度。Sim–实测衡量模型复现误差；Sim–指令和实测–指令衡量各自跟踪误差。",
    "",
    "|关节|Sim–实测 RMSE|P95|最大|Sim–指令 RMSE|实测–指令 RMSE|",
    "|---|---:|---:|---:|---:|---:|",
  ]
  for j, n in enumerate(PUBLIC_JOINT_NAMES):
    vals = [joint["sim_minus_measured"][k][j] for k in ("rmse", "p95_abs", "max_abs")]
    vals += [
      joint[k]["rmse"][j] for k in ("sim_minus_command", "measured_minus_command")
    ]
    lines.append("|" + n + "|" + "|".join(f"{v:.4f}" for v in vals) + "|")
  lines += [
    "",
    "## 关节速度误差",
    "",
    "单位：rad/s。直接使用 body_cmd/body_state 的 velocity 字段；仿真速度插值到同一组实测时间戳。未对位置做差分，未额外平滑速度或拟合时间偏移。",
    "",
    "|关节|Sim–实测 RMSE|P95|最大|Sim–指令 RMSE|实测–指令 RMSE|",
    "|---|---:|---:|---:|---:|---:|",
  ]
  for j, n in enumerate(PUBLIC_JOINT_NAMES):
    vals = [
      joint_velocity["sim_minus_measured"][k][j] for k in ("rmse", "p95_abs", "max_abs")
    ]
    vals += [
      joint_velocity[k]["rmse"][j]
      for k in ("sim_minus_command", "measured_minus_command")
    ]
    lines.append("|" + n + "|" + "|".join(f"{v:.4f}" for v in vals) + "|")
  lines += [
    "",
    "## 末端误差",
    "",
    "使用相同机器人模型，将实测关节和仿真关节分别做 FK；末端坐标系为 Larm09_link / Rarm09_link，参考 base_link。包中没有独立末端测量，所以这些数值不等同于真实机械臂绝对定位精度。",
    "",
    "|比较|左位置 RMSE / P95 / 最大 mm|右位置 RMSE / P95 / 最大 mm|左姿态 RMSE °|右姿态 RMSE °|",
    "|---|---:|---:|---:|---:|",
  ]
  for key, value in endpoint.items():
    p, r = value["position_mm"], value["orientation_deg"]
    left = " / ".join(f"{p[k][0]:.3f}" for k in ("rmse", "p95_abs", "max_abs"))
    right = " / ".join(f"{p[k][1]:.3f}" for k in ("rmse", "p95_abs", "max_abs"))
    lines.append(f"|{key}|{left}|{right}|{r['rmse'][0]:.3f}|{r['rmse'][1]:.3f}|")
  lines += [
    "",
    "## 末端速度误差",
    "",
    "由各自的 q/v 通过 J(q)·q̇ 得到末端原点线速度与角速度，均表达在固定 base_link 坐标系。下表是速度向量之差的模长统计，不是两个速率标量之差；实测参考仍是同模型运动学推算，不是独立末端测速。",
    "",
    "|比较|左线速度 RMSE / P95 / 最大 mm/s|右线速度 RMSE / P95 / 最大 mm/s|左角速度 RMSE °/s|右角速度 RMSE °/s|",
    "|---|---:|---:|---:|---:|",
  ]
  for key, value in endpoint_velocity_metrics.items():
    p, r = value["linear_mm_s"], value["angular_deg_s"]
    left = " / ".join(f"{p[k][0]:.3f}" for k in ("rmse", "p95_abs", "max_abs"))
    right = " / ".join(f"{p[k][1]:.3f}" for k in ("rmse", "p95_abs", "max_abs"))
    lines.append(f"|{key}|{left}|{right}|{r['rmse'][0]:.3f}|{r['rmse'][1]:.3f}|")
  lines += [
    "",
    "## 模型与适用范围",
    "",
    f"- 当前配置：1 ms discrete、腰部目标每 5 子步更新、Kp/Kd 500/50、每电机 120 Nm、{metadata['gas_spring']['force_n_per_strut']} N/根气弹簧、{metadata['gas_spring']['engagement']} 参与曲线；双臂与 yaw 保留 XML 的 58 ms 原生延迟。",
    "- 本次启用并联腰部速度目标变换 J(q_target)·dq_target，以回放完整 MIT 指令。默认训练配置仍为零电机速度目标。",
    "- 默认气弹簧参数对齐保存的 SMR 实现：505.95 N/根，Beta CDF α=4.191686553598485、β=10.116712843697588，p0=0.0003817037133890293、pfull=0.025 rad。GPU 使用 8192 区间查表插值，CDF 绝对误差已验证小于 3e-7。",
    "- 录制前馈原样使用，不再加弹簧补偿，不调参拟合这包数据。本次对齐的是气弹簧；腰部电机限幅、200 Hz 目标保持及坐标转换仍为当前 mjlab 配置，不声称完整复现历史 SMR 控制链。",
    "- 头部指令几乎恒定，只验证保持行为；夹爪在此资产中没有动态关节，不提供虚构的夹爪仿真误差。",
    f"- 本包 roll 指令位置跨度为 {np.rad2deg(np.ptp(desired[:, 2])):.6f}°，指令速度绝对峰值为 {np.max(np.abs(desired_v[:, 2])):.6g} rad/s；应结合这两个激励量解读 roll 的误差，不能仅凭小 RMSE 推断大幅 roll 运动的跟踪精度。",
    "- 腰部 body_state 由原控制器的并联 FK/J 转换得到，不是独立测量的躯干姿态；坐标模型差异可能包含在误差里。",
    "- /target_pose 的 pose 顺序和 TCP 定义未在包内标明，因此不将它混入本表的指令 FK 指标。",
    "",
    "![关节跟踪](joint_tracking.png)",
    "",
    "![关节速度跟踪](joint_velocity_tracking.png)",
    "",
    "![腰部位置与速度对照](waist_position_velocity.png)",
    "",
    "![末端跟踪](endpoint_tracking.png)",
    "",
    "![末端速度误差](endpoint_velocity_tracking.png)",
    "",
    "详细数据：joint_metrics.csv、joint_velocity_metrics.csv、joint_curves.csv（位置与速度三路曲线）、endpoint_curves.csv、endpoint_velocity_curves.csv（末端三路线速度/角速度向量）、metrics.json。",
  ]
  (out / "REPORT.md").write_text("\n".join(lines) + "\n")
  return report


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("bag", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--duration", type=float)
  parser.add_argument(
    "--from-trace",
    type=Path,
    help="Re-score saved trace.npz with its adjacent metrics.json; retain original simulation settings",
  )
  parser.add_argument(
    "--spring-model", choices=("smr_beta", "linear"), default="smr_beta"
  )
  parser.add_argument("--spring-force", type=float, default=505.95)
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  streams, target_poses = read_bag(args.bag)
  command, state = streams["/body_cmd"], streams["/body_state"]
  t0 = int(state["ns"][0])
  if args.from_trace is not None:
    metadata = json.loads(args.from_trace.with_name("metrics.json").read_text())
    bag_hashes = {
      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.bag.glob("*.db3")
    }
    assert bag_hashes == metadata["bag_sha256"], "Trace and bag do not match"
    trace = np.load(args.from_trace)
    assert tuple(trace["joint_names"]) == PUBLIC_JOINT_NAMES, (
      "Trace joint order mismatch"
    )
    metadata["analysis_source_trace_sha256"] = hashlib.sha256(
      args.from_trace.read_bytes()
    ).hexdigest()
    evaluate(args.output, streams, t0, trace["t"], trace["q"], trace["v"], metadata)
    print("Updated position and velocity report from the unchanged simulation trace.")
    return
  stop = (min(int(state["ns"][-1]), int(command["ns"][-1])) - t0) * 1e-9
  if args.duration is not None:
    stop = min(stop, args.duration)
  dt = 0.001
  steps = int(np.floor(stop / dt))
  trace_t = np.arange(steps + 1) * dt
  packet_ids = (
    np.searchsorted(
      command["ns"] - t0, np.rint(trace_t * 1e9).astype(np.int64), side="right"
    )
    - 1
  )
  assert packet_ids.min() >= 0
  robot_cfg = get_mz2603_robot_cfg()
  assert robot_cfg.articulation is not None
  for act in robot_cfg.articulation.actuators:
    if isinstance(act, ParallelWaistActuatorCfg):
      act.use_velocity_target = True
    if isinstance(act, GasSpringActuatorCfg):
      act.engagement = args.spring_model
      act.force_n = args.spring_force
      spring_cfg = act
  device = "cuda:0"
  scene = Scene(SceneCfg(num_envs=1, entities={"robot": robot_cfg}), device=device)
  sim = Simulation(num_envs=1, cfg=get_mz2603_sim_cfg(), spec=scene.spec, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  public, _ = robot.find_joints(PUBLIC_JOINT_NAMES, preserve_order=True)
  joint_ids = torch.tensor(public, device=device)
  rows = torch.tensor([0], device=device)
  sim.reset(rows)
  scene.reset(rows)
  robot.write_joint_state_to_sim(
    torch.tensor(state["q"][:1], device=device, dtype=torch.float32),
    torch.tensor(state["v"][:1], device=device, dtype=torch.float32),
    joint_ids,
    rows,
  )
  scene.write_data_to_sim(rows)
  sim.forward()
  gpu_command = {
    k: torch.tensor(command[k], device=device, dtype=torch.float32)
    for k in ("q", "v", "ff")
  }
  trace_q = torch.empty((steps + 1, 19), device=device)
  trace_v = torch.empty_like(trace_q)
  started = time.monotonic()
  for step in range(steps + 1):
    trace_q[step] = robot.data.joint_pos[0, joint_ids]
    trace_v[step] = robot.data.joint_vel[0, joint_ids]
    if step == steps:
      break
    packet = packet_ids[step]
    robot.set_joint_position_target(gpu_command["q"][packet : packet + 1], joint_ids)
    robot.set_joint_velocity_target(gpu_command["v"][packet : packet + 1], joint_ids)
    robot.set_joint_effort_target(gpu_command["ff"][packet : packet + 1], joint_ids)
    scene.write_data_to_sim()
    if step == 0:
      for actuator in robot.actuators:
        if isinstance(actuator, NativePidActuator):
          actuator.seed_history(sim.data.ctrl[:, actuator.global_ctrl_ids], rows)
    sim.step()
    scene.update(dt)
    if step % 5000 == 0:
      print(
        f"Replay {step * dt:.1f}/{stop:.2f} s, wall {time.monotonic() - started:.1f} s",
        flush=True,
      )
  q, v = trace_q.cpu().numpy(), trace_v.cpu().numpy()
  assert np.isfinite(q).all() and np.isfinite(v).all(), "Nonfinite rollout"
  np.savez_compressed(
    args.output / "trace.npz", t=trace_t, q=q, v=v, joint_names=PUBLIC_JOINT_NAMES
  )
  metadata = {
    "bag": str(args.bag),
    "bag_sha256": {
      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.bag.glob("*.db3")
    },
    "duration_s": float(trace_t[-1]),
    "physics_timestep_s": dt,
    "gas_spring": {
      "force_n_per_strut": spring_cfg.force_n,
      "engagement": spring_cfg.engagement,
      "zero_pitch_rad": spring_cfg.zero_pitch_rad,
      "full_pitch_rad": spring_cfg.full_pitch_rad,
      "beta_alpha": SMR_ENGAGEMENT_ALPHA,
      "beta_beta": SMR_ENGAGEMENT_BETA,
      "cdf_interpolation_intervals": 8192,
    },
    "command_count": len(command["ns"]),
    "used_command_count": len(np.unique(packet_ids[:-1])),
    "mujoco": mujoco.__version__,
    "torch": torch.__version__,
    "wall_s": time.monotonic() - started,
    "target_pose_count": len(target_poses),
  }
  report = evaluate(args.output, streams, t0, trace_t, q, v, metadata)
  print(
    json.dumps(
      {
        "duration_s": report["duration_s"],
        "endpoint_metrics": report["endpoint_metrics"],
      },
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
