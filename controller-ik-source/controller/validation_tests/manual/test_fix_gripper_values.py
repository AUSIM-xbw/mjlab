#!/usr/bin/env python3
"""
测试 fixGripperVelocityAndEffort 函数的逻辑
"""

def test_fix_gripper_velocity_and_effort():
    """模拟 fixGripperVelocityAndEffort 函数的行为"""
    print("=" * 60)
    print("测试 fixGripperVelocityAndEffort 函数")
    print("=" * 60)

    # 测试用例 1：包含夹爪的完整 body_cmd
    print("\n【测试用例 1】包含夹爪的完整 body_cmd")
    body_cmd = {
        'name': ['Waist1_Joint', 'Larm1_Joint', 'Lgripper_Joint', 'Rgripper_Joint', 'Head1_Joint'],
        'position': [0.1, 0.2, 0.5, 0.6, 0.3],
        'velocity': [0.5, 0.8, 1.0, 1.5, 0.7],  # 原有值
        'effort': [10.0, 20.0, 5.0, 8.0, 15.0]  # 原有值
    }

    print(f"  原始数据:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 应用修正
    for i, name in enumerate(body_cmd['name']):
        is_gripper = name in ['Lgripper_Joint', 'Rgripper_Joint']
        if is_gripper:
            body_cmd['velocity'][i] = 2.0
            body_cmd['effort'][i] = 0.025
        else:
            body_cmd['effort'][i] = 0.0

    print(f"  修正后:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 验证
    assert body_cmd['velocity'][2] == 2.0, "Lgripper velocity 应为 2.0"
    assert body_cmd['velocity'][3] == 2.0, "Rgripper velocity 应为 2.0"
    assert body_cmd['effort'][0] == 0.0, "Waist1 effort 应为 0.0"
    assert body_cmd['effort'][1] == 0.0, "Larm1 effort 应为 0.0"
    assert body_cmd['effort'][2] == 0.025, "Lgripper effort 应为 0.025"
    assert body_cmd['effort'][3] == 0.025, "Rgripper effort 应为 0.025"
    assert body_cmd['effort'][4] == 0.0, "Head1 effort 应为 0.0"

    print("  ✅ 验证通过！")

    # 测试用例 2：velocity 和 effort 数组长度不足
    print("\n【测试用例 2】velocity 和 effort 数组长度不足")
    body_cmd = {
        'name': ['Waist1_Joint', 'Lgripper_Joint', 'Rgripper_Joint'],
        'position': [0.1, 0.5, 0.6],
        'velocity': [],  # 空数组
        'effort': [10.0]  # 长度不足
    }

    print(f"  原始数据:")
    print(f"    name: {body_cmd['name']}")
    print(f"    velocity: {body_cmd['velocity']} (长度={len(body_cmd['velocity'])})")
    print(f"    effort: {body_cmd['effort']} (长度={len(body_cmd['effort'])})")

    # 确保数组长度
    if len(body_cmd['velocity']) < len(body_cmd['name']):
        body_cmd['velocity'] = [0.0] * len(body_cmd['name'])
    if len(body_cmd['effort']) < len(body_cmd['name']):
        body_cmd['effort'] = [0.0] * len(body_cmd['name'])

    # 应用修正
    for i, name in enumerate(body_cmd['name']):
        is_gripper = name in ['Lgripper_Joint', 'Rgripper_Joint']
        if is_gripper:
            body_cmd['velocity'][i] = 2.0
            body_cmd['effort'][i] = 0.025
        else:
            body_cmd['effort'][i] = 0.0

    print(f"  修正后:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 验证
    assert len(body_cmd['velocity']) == len(body_cmd['name']), "velocity 数组长度应匹配"
    assert len(body_cmd['effort']) == len(body_cmd['name']), "effort 数组长度应匹配"
    assert body_cmd['velocity'][1] == 2.0, "Lgripper velocity 应为 2.0"
    assert body_cmd['velocity'][2] == 2.0, "Rgripper velocity 应为 2.0"
    assert body_cmd['effort'][0] == 0.0, "Waist1 effort 应为 0.0"
    assert body_cmd['effort'][1] == 0.025, "Lgripper effort 应为 0.025"
    assert body_cmd['effort'][2] == 0.025, "Rgripper effort 应为 0.025"

    print("  ✅ 验证通过！数组自动扩展正确")

    # 测试用例 3：只有一个夹爪
    print("\n【测试用例 3】只有一个夹爪")
    body_cmd = {
        'name': ['Waist1_Joint', 'Lgripper_Joint'],
        'position': [0.1, 0.5],
        'velocity': [0.5, 1.0],
        'effort': [10.0, 5.0]
    }

    print(f"  原始数据:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 应用修正
    for i, name in enumerate(body_cmd['name']):
        is_gripper = name in ['Lgripper_Joint', 'Rgripper_Joint']
        if is_gripper:
            body_cmd['velocity'][i] = 2.0
            body_cmd['effort'][i] = 0.025
        else:
            body_cmd['effort'][i] = 0.0

    print(f"  修正后:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 验证
    assert body_cmd['velocity'][0] == 0.5, "Waist1 velocity 应保持不变"
    assert body_cmd['velocity'][1] == 2.0, "Lgripper velocity 应为 2.0"
    assert body_cmd['effort'][0] == 0.0, "Waist1 effort 应为 0.0"
    assert body_cmd['effort'][1] == 0.025, "Lgripper effort 应为 0.025"

    print("  ✅ 验证通过！单个夹爪正确处理")

    # 测试用例 4：无夹爪
    print("\n【测试用例 4】无夹爪")
    body_cmd = {
        'name': ['Waist1_Joint', 'Larm1_Joint', 'Head1_Joint'],
        'position': [0.1, 0.2, 0.3],
        'velocity': [0.5, 0.8, 0.7],
        'effort': [10.0, 20.0, 15.0]
    }

    print(f"  原始数据:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 应用修正
    for i, name in enumerate(body_cmd['name']):
        is_gripper = name in ['Lgripper_Joint', 'Rgripper_Joint']
        if is_gripper:
            body_cmd['velocity'][i] = 2.0
            body_cmd['effort'][i] = 0.025
        else:
            body_cmd['effort'][i] = 0.0

    print(f"  修正后:")
    for i, name in enumerate(body_cmd['name']):
        print(f"    [{i}] {name}: vel={body_cmd['velocity'][i]}, eff={body_cmd['effort'][i]}")

    # 验证
    assert body_cmd['velocity'][0] == 0.5, "Waist1 velocity 应保持不变"
    assert body_cmd['velocity'][1] == 0.8, "Larm1 velocity 应保持不变"
    assert body_cmd['velocity'][2] == 0.7, "Head1 velocity 应保持不变"
    assert body_cmd['effort'][0] == 0.0, "Waist1 effort 应为 0.0"
    assert body_cmd['effort'][1] == 0.0, "Larm1 effort 应为 0.0"
    assert body_cmd['effort'][2] == 0.0, "Head1 effort 应为 0.0"

    print("  ✅ 验证通过！无夹爪场景正确处理")

    print("\n" + "=" * 60)
    print("🎉 所有测试通过！")
    print("=" * 60)
    print("\n总结:")
    print("  ✅ 夹爪 velocity 正确覆盖为 2.0")
    print("  ✅ 夹爪 effort 正确覆盖为 0.025")
    print("  ✅ 非夹爪 effort 正确覆盖为 0.0")
    print("  ✅ 非夹爪 velocity 保持不变")
    print("  ✅ 数组长度不足时自动扩展")
    print("  ✅ 单个夹爪和无夹爪场景正确处理")

if __name__ == "__main__":
    test_fix_gripper_velocity_and_effort()
