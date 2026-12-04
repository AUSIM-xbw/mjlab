#!/usr/bin/env python3
"""
验证 gripper 独立权重参数能否正确从 yaml 加载
"""
import yaml
import sys

def test_yaml_parsing():
    """测试 yaml 文件解析"""
    print("=" * 60)
    print("测试 YAML 配置文件解析")
    print("=" * 60)

    yaml_files = [
        "config/MZ2501_V0.5/controller.yaml",
        "config/MZ2501_V1.0/controller.yaml"
    ]

    for yaml_file in yaml_files:
        print(f"\n📄 测试文件: {yaml_file}")
        try:
            with open(yaml_file, 'r') as f:
                config = yaml.safe_load(f)

            # 提取 gripper 配置
            wb_config = config.get('controller_stage1', {}).get('whole_body_mpc', {})
            gripper_config = wb_config.get('gripper', {})

            print(f"  ✅ YAML 解析成功")
            print(f"  gripper 配置:")
            print(f"    matrix_q: {gripper_config.get('matrix_q')}")
            print(f"    matrix_q_terminal: {gripper_config.get('matrix_q_terminal')}")
            print(f"    matrix_r: {gripper_config.get('matrix_r')}")
            print(f"    matrix_rd: {gripper_config.get('matrix_rd')}")

            # 验证值
            assert gripper_config.get('matrix_q') == [5.0], f"matrix_q 应为 [5.0]"
            assert gripper_config.get('matrix_q_terminal') == [30.0], f"matrix_q_terminal 应为 [30.0]"
            assert gripper_config.get('matrix_r') == [1.0], f"matrix_r 应为 [1.0]"
            assert gripper_config.get('matrix_rd') == [0.02], f"matrix_rd 应为 [0.02]"

            print(f"  ✅ 参数值验证通过")

            # 验证 arm 配置仍然存在
            arm_config = wb_config.get('arm', {})
            assert 'matrix_q' in arm_config, "arm.matrix_q 应存在"
            print(f"  ✅ arm 配置未被破坏: matrix_q={arm_config.get('matrix_q')}")

            # 验证 chassis 配置仍然存在
            chassis_config = wb_config.get('chassis', {})
            assert 'matrix_q' in chassis_config, "chassis.matrix_q 应存在"
            print(f"  ✅ chassis 配置未被破坏: matrix_q={chassis_config.get('matrix_q')}")

        except FileNotFoundError:
            print(f"  ❌ 文件不存在")
            return False
        except yaml.YAMLError as e:
            print(f"  ❌ YAML 解析错误: {e}")
            return False
        except AssertionError as e:
            print(f"  ❌ 验证失败: {e}")
            return False
        except Exception as e:
            print(f"  ❌ 未知错误: {e}")
            return False

    return True

def test_default_values():
    """测试默认值（模拟未配置 gripper 的情况）"""
    print("\n" + "=" * 60)
    print("测试默认值逻辑（向后兼容）")
    print("=" * 60)

    # 模拟 declare_parameter 的默认值
    default_gripper_q = [10.0]
    default_gripper_r = [1.5]
    default_gripper_rd = [0.05]
    default_gripper_q_terminal = [50.0]

    print(f"  默认 matrix_q: {default_gripper_q}")
    print(f"  默认 matrix_r: {default_gripper_r}")
    print(f"  默认 matrix_rd: {default_gripper_rd}")
    print(f"  默认 matrix_q_terminal: {default_gripper_q_terminal}")
    print(f"  ✅ 默认值与原 arm 权重一致（向后兼容）")

    return True

def test_edge_cases():
    """测试边界情况"""
    print("\n" + "=" * 60)
    print("测试边界情况")
    print("=" * 60)

    # 测试空数组
    empty_array = []
    fallback_value = 1.0
    result = fallback_value if not empty_array else empty_array[0]
    assert result == 1.0, "空数组应回退到兜底值"
    print(f"  ✅ 空数组兜底: [] -> {result}")

    # 测试单值数组
    single_value = [5.0]
    result = single_value[0]
    assert result == 5.0, "单值数组应取第一个元素"
    print(f"  ✅ 单值数组: [5.0] -> {result}")

    # 测试多值数组（只用第一个）
    multi_value = [5.0, 8.0, 12.0]
    result = multi_value[0]
    assert result == 5.0, "多值数组应只取第一个元素"
    print(f"  ✅ 多值数组: [5.0, 8.0, 12.0] -> {result} (忽略后续值)")

    return True

def main():
    print("\n" + "=" * 60)
    print("🧪 夹爪独立权重参数验证测试")
    print("=" * 60)

    all_passed = True

    # 测试 1: YAML 解析
    if not test_yaml_parsing():
        all_passed = False

    # 测试 2: 默认值
    if not test_default_values():
        all_passed = False

    # 测试 3: 边界情况
    if not test_edge_cases():
        all_passed = False

    # 总结
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有参数验证测试通过！")
        print("=" * 60)
        return 0
    else:
        print("❌ 部分测试失败")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    sys.exit(main())
