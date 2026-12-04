#!/usr/bin/env python3
"""
从 rosbag2 db3 文件提取 FourWISKinematics 集成测试数据。
使用 rosbags 库（纯 Python，无 ROS2 依赖）。

前置条件：
  conda activate ros2bag  # 或其他包含 rosbags 包的环境
  pip install rosbags  # 如果还没装

用法：
  python extract_integration_test_data.py [bag_dir] [out_dir] [max_frames]

默认值：
  bag_dir    : D:/projects/mpc_project/data/0807_wb_f_xxx4  （包含 .db3 + metadata.yaml 的目录）
  out_dir    : D:/projects/mpc_project/controller/test/integration/test_data
  max_frames : 300

输出：
  <out_dir>/four_wis_test_data.json           -- 人类可读的调试数据
  <out_dir>/four_wis_test_data_generated.h    -- 直接 #include 进 C++ 测试的头文件
"""

import json
import sys
from pathlib import Path

try:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
except ImportError:
    print("ERROR: 'rosbags' package not found.")
    print("Please install: pip install rosbags")
    print("Or use conda environment: conda activate ros2bag")
    sys.exit(1)


# 关节名（与 mpc_common.cpp 一致）顺序：FL, FR, RR, LR
STEER_JOINTS = ['LFSteer_Joint', 'RFSteer_Joint', 'RRSteer_Joint', 'LRSteer_Joint']
HUB_JOINTS   = ['LFHub_Joint',   'RFHub_Joint',   'RRHub_Joint',   'LRHub_Joint']


def extract_chassis(js: dict):
    """从 JointState 提取4舵轮 position 和4轮毂 velocity。"""
    name_to_idx = {n: i for i, n in enumerate(js['name'])}

    def get_pos(jn):
        idx = name_to_idx.get(jn)
        if idx is None or idx >= len(js['position']):
            return None
        return js['position'][idx]

    def get_vel(jn):
        idx = name_to_idx.get(jn)
        if idx is None or idx >= len(js['velocity']):
            return None
        return js['velocity'][idx]

    steer_pos = [get_pos(jn) for jn in STEER_JOINTS]
    hub_vel   = [get_vel(jn) for jn in HUB_JOINTS]
    return steer_pos, hub_vel


def binary_search_nearest(msgs: list, ts: int, tol_ns: int = 15_000_000):
    """二分查找最接近 ts 的条目（已排序）。"""
    if not msgs:
        return None
    lo, hi = 0, len(msgs) - 1
    best_idx = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if abs(msgs[mid]['ts'] - ts) < abs(msgs[best_idx]['ts'] - ts):
            best_idx = mid
        if msgs[mid]['ts'] < ts:
            lo = mid + 1
        else:
            hi = mid - 1
    if abs(msgs[best_idx]['ts'] - ts) <= tol_ns:
        return msgs[best_idx]
    return None


def main(bag_dir: str, out_dir: str, max_frames: int = 300):
    bag = Path(bag_dir)
    if not bag.exists():
        print(f"ERROR: bag directory not found: {bag}")
        sys.exit(1)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Opening bag: {bag}")

    cmd_vels = []
    body_cmds = []

    typestore = get_typestore(Stores.ROS2_IRON)

    with Reader(bag) as reader:
        connections = [c for c in reader.connections if c.topic in ('/cmd_vel', '/body_cmd')]
        print(f"Found connections: {[c.topic for c in connections]}")

        print("Reading messages...")
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            if connection.topic == '/cmd_vel':
                cmd_vels.append({
                    'ts': timestamp,
                    'vx': msg.linear.x,
                    'vy': msg.linear.y,
                    'omega_z': msg.angular.z,
                })
            elif connection.topic == '/body_cmd':
                body_cmds.append({
                    'ts': timestamp,
                    'name': list(msg.name),
                    'position': list(msg.position),
                    'velocity': list(msg.velocity),
                })

    print(f"  /cmd_vel:  {len(cmd_vels)} messages")
    print(f"  /body_cmd: {len(body_cmds)} messages")

    if not cmd_vels or not body_cmds:
        print("ERROR: missing required topics")
        sys.exit(1)

    # 验证解析结果
    print("\nSample /cmd_vel (first 3):")
    for cv in cmd_vels[:3]:
        print(f"  ts={cv['ts']}  vx={cv['vx']:.4f}  vy={cv['vy']:.4f}  omega_z={cv['omega_z']:.4f}")

    print("\nSample /body_cmd joints (first msg):")
    if body_cmds:
        bc0 = body_cmds[0]
        for jn in STEER_JOINTS + HUB_JOINTS:
            if jn in bc0['name']:
                idx = bc0['name'].index(jn)
                pos = bc0['position'][idx] if idx < len(bc0['position']) else float('nan')
                vel = bc0['velocity'][idx] if idx < len(bc0['velocity']) else float('nan')
                print(f"  {jn:20s}  pos={pos:.4f}  vel={vel:.4f}")

    print(f"\nBuilding up to {max_frames} frames...")
    frames = []
    prev_steer = [0.0, 0.0, 0.0, 0.0]
    skipped = 0

    for cv in cmd_vels:
        if len(frames) >= max_frames:
            break

        bc = binary_search_nearest(body_cmds, cv['ts'])
        if bc is None:
            skipped += 1
            continue

        steer_pos, hub_vel = extract_chassis(bc)
        if any(v is None for v in steer_pos) or any(v is None for v in hub_vel):
            skipped += 1
            continue

        frames.append({
            'timestamp_ns':       cv['ts'],
            'cmd_vel':            {'vx': cv['vx'], 'vy': cv['vy'], 'omega_z': cv['omega_z']},
            'prev_steer_rad':     list(prev_steer),
            'expected_steer_rad': [float(v) for v in steer_pos],
            'expected_hub_vel':   [float(v) for v in hub_vel],
        })
        prev_steer = [float(v) for v in steer_pos]

    print(f"  Built {len(frames)} frames, skipped {skipped}")

    # 写 JSON
    json_path = out / 'four_wis_test_data.json'
    with open(json_path, 'w') as f:
        json.dump({
            'source_bag':        bag.name,
            'steer_joint_names': STEER_JOINTS,
            'hub_joint_names':   HUB_JOINTS,
            'joint_order_note':  'FL, FR, RR, LR (matches kSteerJointNames in mpc_common.cpp)',
            'frame_count':       len(frames),
            'frames':            frames,
        }, f, indent=2)
    print(f"  JSON       -> {json_path}")

    # 写 C++ 头文件
    h_path = out / 'four_wis_test_data_generated.h'
    _write_cpp_header(h_path, frames, bag.name)
    print(f"  C++ header -> {h_path}")


def _write_cpp_header(path: Path, frames: list, source_bag: str):
    """生成 C++ constexpr 头文件。"""
    n = len(frames)

    def fmt_arr4(vals):
        return '{' + ', '.join(f'{v:.10f}' for v in vals) + '}'

    def fmt_arr3(vals):
        return '{' + ', '.join(f'{v:.10f}' for v in vals) + '}'

    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"""\
// AUTO-GENERATED by tools/extract_integration_test_data.py
// Source bag: {source_bag}
// DO NOT EDIT MANUALLY — re-run the script to regenerate.
//
// Joint order: FL, FR, RR, LR  (matches kSteerJointNames in mpc_common.cpp)
// prev_steer[i] = expected_steer[i-1]  (frame 0 uses {{0,0,0,0}})
//
// Config used (MZ2501_V1.0/controller.yaml, controller_stage2):
//   chassis_length = 0.320 m,  chassis_width = 0.250 m,  wheel_radius = 0.075 m
//   omega_z_direction_sign = 1,  hub_velocity_direction_signs = {{-1, 1, 1, -1}}
//   vx_limit = 1.5,  vy_limit = 1.5,  omega_z_limit = 2.5
//   steer_limits = {{{{-2.3, 2.3}}}} x4
#pragma once
#include <array>
#include <cstddef>

namespace four_wis_test_data {{

constexpr std::size_t kFrameCount = {n};

// cmd_vel[i] = {{vx, vy, omega_z}}  (m/s, m/s, rad/s)
constexpr std::array<std::array<double, 3>, kFrameCount> kCmdVel = {{{{
""")
        for i, fr in enumerate(frames):
            cv = fr['cmd_vel']
            comma = '' if i == n - 1 else ','
            f.write(f"    {fmt_arr3([cv['vx'], cv['vy'], cv['omega_z']])}{comma}\n")
        f.write("""\
}};

// prev_steer_rad[i] = {FL, FR, RR, LR}  (rad)
constexpr std::array<std::array<double, 4>, kFrameCount> kPrevSteer = {{
""")
        for i, fr in enumerate(frames):
            comma = '' if i == n - 1 else ','
            f.write(f"    {fmt_arr4(fr['prev_steer_rad'])}{comma}\n")
        f.write("""\
}};

// expected_steer_rad[i] = {FL, FR, RR, LR}  (rad, target angle from kinematics)
constexpr std::array<std::array<double, 4>, kFrameCount> kExpectedSteer = {{
""")
        for i, fr in enumerate(frames):
            comma = '' if i == n - 1 else ','
            f.write(f"    {fmt_arr4(fr['expected_steer_rad'])}{comma}\n")
        f.write("""\
}};

// expected_hub_vel[i] = {FL, FR, RR, LR}  (rad/s, already with hub_dir_sign applied)
constexpr std::array<std::array<double, 4>, kFrameCount> kExpectedHubVel = {{
""")
        for i, fr in enumerate(frames):
            comma = '' if i == n - 1 else ','
            f.write(f"    {fmt_arr4(fr['expected_hub_vel'])}{comma}\n")
        f.write("""\
}};

}  // namespace four_wis_test_data
""")


if __name__ == '__main__':
    DEFAULT_BAG_DIR = r'D:\projects\mpc_project\data\0807_wb_f_xxx4'
    DEFAULT_OUT = r'D:\projects\mpc_project\controller\test\integration\test_data'

    bag_dir    = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BAG_DIR
    out_dir    = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 300

    main(bag_dir, out_dir, max_frames)
