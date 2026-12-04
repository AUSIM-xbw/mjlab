#!/usr/bin/env python3
"""
验证夹爪三段式权重配置的正确性

用法：
    python3 verify_staged_weights.py
"""

import yaml
import sys
from pathlib import Path

def verify_config(yaml_path):
    """验证YAML配置的完整性和合法性"""
    print(f"正在验证配置文件: {yaml_path}")

    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 导航到gripper配置
    try:
        gripper = config['/**']['ros__parameters']['whole_body_mpc']['gripper']
    except KeyError as e:
        print(f"❌ 配置路径错误: {e}")
        return False

    # 检查必需字段
    required_fields = ['enable_staged_weights', 'matrix_r', 'matrix_rd']
    for field in required_fields:
        if field not in gripper:
            print(f"❌ 缺少必需字段: {field}")
            return False

    enable_staged = gripper['enable_staged_weights']
    print(f"三段式开关: {enable_staged}")

    # 验证三段式配置
    if enable_staged:
        # 检查三段式字段
        staged_fields = ['stage_boundaries', 'matrix_q_stage_0',
                        'matrix_q_stage_1', 'matrix_q_stage_2']
        for field in staged_fields:
            if field not in gripper:
                print(f"❌ 三段式模式缺少字段: {field}")
                return False

        # 验证分段点
        boundaries = gripper['stage_boundaries']
        if len(boundaries) != 2:
            print(f"❌ stage_boundaries 必须是2个元素，当前: {len(boundaries)}")
            return False

        a, b = boundaries
        if not (0 < a < b):
            print(f"❌ 分段点必须满足 0 < a < b，当前: [{a}, {b}]")
            return False

        # 获取预测步数（默认30）
        wb_predict_steps = config['/**']['ros__parameters']['whole_body_mpc'].get('wb_predict_steps', 30)
        if b >= wb_predict_steps:
            print(f"❌ 分段点b={b} 必须 < wb_predict_steps={wb_predict_steps}")
            return False

        print(f"✅ 分段点: [{a}, {b}]，预测步数: {wb_predict_steps}")
        print(f"   第1段: 步骤 0~{a-1}")
        print(f"   第2段: 步骤 {a}~{b-1}")
        print(f"   第3段: 步骤 {b}~{wb_predict_steps-1}")

        # 验证权重
        q0 = gripper['matrix_q_stage_0']
        q1 = gripper['matrix_q_stage_1']
        q2 = gripper['matrix_q_stage_2']

        if not (isinstance(q0, list) and len(q0) == 1):
            print(f"❌ matrix_q_stage_0 必须是单元素列表，当前: {q0}")
            return False
        if not (isinstance(q1, list) and len(q1) == 1):
            print(f"❌ matrix_q_stage_1 必须是单元素列表，当前: {q1}")
            return False
        if not (isinstance(q2, list) and len(q2) == 1):
            print(f"❌ matrix_q_stage_2 必须是单元素列表，当前: {q2}")
            return False

        print(f"✅ 三段权重: [{q0[0]:.0f}, {q1[0]:.0f}, {q2[0]:.0f}]")

        # 检查权重比例
        ratio_01 = q1[0] / q0[0] if q0[0] > 0 else float('inf')
        ratio_12 = q2[0] / q1[0] if q1[0] > 0 else float('inf')
        print(f"   权重比例: 1:{ratio_01:.2f}:{ratio_12:.2f}")

        if q0[0] == q1[0] == q2[0]:
            print(f"⚠️  警告: 三段权重相同，等效于无分段")
            print(f"   建议调整为梯度递增，如: [500000, 1000000, 5000000]")

    else:
        # 验证两段式配置
        if 'matrix_q' not in gripper or 'matrix_q_terminal' not in gripper:
            print(f"❌ 两段式模式缺少 matrix_q 或 matrix_q_terminal")
            return False

        q = gripper['matrix_q']
        q_term = gripper['matrix_q_terminal']
        print(f"✅ 两段式权重: 中间={q[0]:.0f}, 终端={q_term[0]:.0f}")

    print(f"✅ 配置验证通过！")
    return True


def main():
    # 查找配置文件
    script_dir = Path(__file__).parent
    controller_dir = script_dir.parent
    config_path = controller_dir / "config" / "MZ2501_V1.0" / "controller.yaml"

    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        sys.exit(1)

    success = verify_config(config_path)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
