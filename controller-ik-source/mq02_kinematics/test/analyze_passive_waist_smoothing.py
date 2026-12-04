"""Analyze pre-generated kinematic CSVs with explicit per-binary provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def longest_span(time, active):
    start = None
    longest = 0.0
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(active) - 1):
            end = i if flag else i - 1
            longest = max(longest, float(time[end] - time[start]))
            start = None
    return longest


def stats(data):
    a = data[(data['t'] >= 5) & (data['t'] < 34)]
    time = a['t']
    dt = np.diff(time)
    valid = (dt > 0) & (dt < 0.03)
    q = np.array([a[f'q{j}'] for j in range(14)]).T
    delta = np.diff(q, axis=0)
    valid &= np.isfinite(delta).all(axis=1)
    speed = delta / dt[:, None]
    dv = np.diff(speed, axis=0)[valid[1:] & valid[:-1]]
    waist = np.array([a[k] for k in ['replay_pitch', 'replay_yaw']]).T
    dw = np.diff(waist, axis=0)
    reverse = []
    for axis in range(2):
        moving = dw[:, axis][abs(dw[:, axis]) > 1e-4]
        reverse.append(int(np.sum(moving[1:] * moving[:-1] < 0)))
    result = {
        'frames': len(a), 'finite_adjacent_intervals_under_30ms': int(valid.sum()),
        'exact_frames': int(a['exact'].sum()), 'frozen_frames': int(a['frozen'].sum()),
        'longest_freeze_span_sec': longest_span(time, a['frozen'] > 0),
        'longest_waist_hold_span_sec': longest_span(time, np.r_[False, abs(dw).max(axis=1) <= 1e-4]),
        'pitch_yaw_reversals': reverse,
        'pitch_yaw_total_variation_rad': abs(dw).sum(axis=0).tolist(),
        'max_waist_step_rad': float(abs(dw).max()),
        'max_arm_step_rad': float(abs(delta[valid]).max()),
        'p95_max_arm_step_rad': float(np.percentile(abs(delta[valid]).max(axis=1), 95)),
        'p95_max_velocity_change_rad_s': float(np.percentile(abs(dv).max(axis=1), 95)),
        'right_j4_steps_over_005': int(np.sum(abs(delta[valid, 10]) > 0.05)),
        'max_held_position_error_m': float(np.nanmax(a['replay_left_pos'])),
        'max_held_orientation_error_rad': float(np.nanmax(a['replay_left_angle'])),
        'max_operator_position_error_m': float(np.nanmax(a['replay_right_pos'])),
        'max_operator_orientation_error_rad': float(np.nanmax(a['replay_right_angle'])),
        'max_probes_including_center': int(a['samples'].max()),
        'budget_exhausted_frames': int(a['budget'].sum()),
        'refinement_probes': int(a['refinements'].sum()),
        'desktop_solve_us_p50_p95_p99': np.percentile(a['solve_us'], [50, 95, 99]).tolist(),
        'final_pitch_yaw_rad': waist[-1].tolist(),
    }
    for side, sl in [('left', slice(0, 7)), ('right', slice(7, 14))]:
        result[f'{side}_p95_step_rad'] = float(np.percentile(abs(delta[valid, sl]).max(axis=1), 95))
        result[f'{side}_total_variation_rad'] = float(abs(delta[valid, sl]).sum())
    return result


def main():
    # Historical outputs must carry their own provenance: the current checkout
    # identifies only this analyzer, not the binary that generated each CSV.
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--provenance-json', type=Path, required=True,
                        help='Per-series source_commit, binary/config/input/CSV SHA256; see replay documentation')
    args = parser.parse_args()
    directory = args.directory.resolve()
    repo = Path(__file__).resolve().parents[1]
    names = [name for name in ['baseline', 'delay', 'score', 'smooth']
             if (directory / f'{name}.csv').is_file()]
    if 'smooth' not in names:
        parser.error('smooth.csv is required; historical CSVs are optional and must be generated separately')
    sources = json.loads(args.provenance_json.read_text())
    input_hash = hashlib.sha256(args.input_csv.read_bytes()).hexdigest()
    historical_commits = {'002611ec71818d32ae9f37571d2aef7bc91f338f',
                          'e255baa49cc0f40fb2fcf9c017f9daad0a84c24f'}
    for name in names:
        source = sources.get(name, {})
        for key in ['source_commit', 'binary_sha256', 'config_sha256',
                    'input_csv_sha256', 'csv_sha256']:
            value = source.get(key, '')
            expected_length = 40 if key == 'source_commit' else 64
            if len(value) != expected_length or any(c not in '0123456789abcdef' for c in value):
                parser.error(f'{name}: missing or invalid {key} in provenance manifest')
        if source['input_csv_sha256'] != input_hash:
            parser.error(f'{name}: input CSV hash differs from --input-csv')
        if source['csv_sha256'] != hashlib.sha256((directory / f'{name}.csv').read_bytes()).hexdigest():
            parser.error(f'{name}: output CSV hash differs from provenance manifest')
        if name in ['baseline', 'delay'] and source['source_commit'] not in historical_commits:
            parser.error(f'{name}: old strategy requires a separately built pinned historical binary')
    data = {name: np.genfromtxt(directory / f'{name}.csv', delimiter=',', names=True) for name in names}
    result = {name: stats(data[name]) for name in names}
    provenance = {'analyzer_checkout_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                  'analyzer_checkout_branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo, text=True).strip(),
                  'series': {name: sources[name] for name in names}, 'analysis_checkout_sha256': {}}
    for relative in ['src/solver/analytic_ik/hotel/core/kinematic.cpp', 'src/solver/analytic_ik/hotel/core/kinematic.h', 'src/solver/analytic_ik/hotel/core/kinematic_solver_params.h',
                     'config/MZ2501_V1.2/analytic_ik_service_node.yaml',
                     'test/passive_waist_smoothing_replay.cpp', 'test/analyze_passive_waist_smoothing.py']:
        provenance['analysis_checkout_sha256'][relative] = hashlib.sha256((repo / relative).read_bytes()).hexdigest()
    provenance['input_csv_sha256'] = hashlib.sha256(args.input_csv.read_bytes()).hexdigest()
    provenance['csv_sha256'] = {name: hashlib.sha256((directory / f'{name}.csv').read_bytes()).hexdigest() for name in names}
    (directory / 'comparison.json').write_text(json.dumps({'metrics': result, 'provenance': provenance}, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    for name, color in [('baseline', '#999999'), ('smooth', '#0072b2')]:
        if name not in data:
            continue
        a = data[name]
        a = a[(a['t'] >= 5) & (a['t'] < 34)]
        for axis, key, label in zip(axes, ['replay_pitch', 'replay_yaw', 'q5', 'q10'],
                                    ['Waist pitch (rad)', 'Waist yaw (rad)', 'Held left J6 (rad)', 'Operator right J4 (rad)']):
            axis.plot(a['t'], a[key], color=color, lw=0.9, label=name)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel('Time from bag start (s) — free kinematic replay from 5 s')
    fig.tight_layout()
    fig.savefig(directory / 'comparison.png', dpi=160)
    labels = {'baseline': '历史旧策略 / 3 帧', 'delay': '历史旧策略 / 15 帧',
              'score': '联合评分 / 无细化', 'smooth': '联合评分 / 细化'}
    lines = ['# 1027 被动腰臂联合平滑：离线验证', '',
             '仅分析预先生成的 CSV；各组二进制、配置、输入与源码提交身份见 `comparison.json`。当前程序只有联合平滑策略，不能生成旧策略基线。',
             '输入来自 `waist_check_newik`，沿用已核对的 75 列解码/配对 CSV。5 秒前为录制指令校准，5～34 秒使用各版本自己的腰部、双臂和 seed 历史；反馈高度与 held 初始锚点仍来自录包。', '',
             '**这不是执行器动力学闭环仿真，原录包的反馈不能证明新指令的实际跟踪效果。** 末尾疑似 reset 段排除；15 帧版本仅为旧策略的确认时间对照，不是新策略 300 ms 的严格单变量消融。', '',
             '| 策略 | 精确/冻结帧 | pitch/yaw 反向 | 腰部最大步长 rad | 双臂步长 P95 rad | 右 J4 >0.05 rad |',
             '|---|---:|---:|---:|---:|---:|']
    for name in names:
        label = labels[name]
        m = result[name]
        lines.append(f"| {label} | {m['exact_frames']}/{m['frozen_frames']} | {m['pitch_yaw_reversals']} | {m['max_waist_step_rad']:.4f} | {m['p95_max_arm_step_rad']:.4f} | {m['right_j4_steps_over_005']} |")
    m = result['smooth']
    lines += ['', f"主区间 {m['frames']} 帧、{m['finite_adjacent_intervals_under_30ms']} 个有限且间隔小于 30 ms 的相邻帧。右 J4 次数仅属于当前提供的回放序列，不等同于原录包全右臂统计。",
              f"新策略 held 最大 FK 误差为 {m['max_held_position_error_m']:.3g} m / {m['max_held_orientation_error_rad']:.3g} rad，操作侧为 {m['max_operator_position_error_m']:.3g} m / {m['max_operator_orientation_error_rad']:.3g} rad。最长冻结 {m['longest_freeze_span_sec']:.3f} s；最长腰部保持帧跨度 {m['longest_waist_hold_span_sec']:.3f} s，保持期间手臂仍跟随。",
              f"片段末尾当前策略 pitch/yaw 为 {m['final_pitch_yaw_rad']} rad。平滑可能伴随回零更慢、不同的腰部/臂形路径，不能声称保证回零；不能用录包结束后的旧目标定时重发来补齐该指标。",
              f"最大手臂步长 {m['max_arm_step_rad']:.5f} rad；每帧最多 {m['max_probes_including_center']} 次探测（含中心，正式求解另计）。桌面求解 P50/P95/P99 为 {m['desktop_solve_us_p50_p95_p99']} us，仅本机测量，不是板端实时保证。",
              '', '![回放对照](comparison.png)', '', '完整逐臂运动量、增量变化、预算耗尽次数与源码/CSV 哈希见 `comparison.json`。', '',
              '此报告不执行构建或测试；测试通过情况、完整节点依赖与部署状态须另查对应运行日志，不能继承历史结论。未验证实机闭环。', '']
    (directory / 'report.md').write_text('\n'.join(lines))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
