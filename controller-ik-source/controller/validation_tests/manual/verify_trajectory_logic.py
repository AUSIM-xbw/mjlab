#!/usr/bin/env python3
"""
验证轨迹生成逻辑（不依赖ROS2）
"""

def create_dense_trajectory(key_points, dt=0.0333):
    """
    根据关键点生成密集轨迹

    Args:
        key_points: [(time_s, position), ...] 关键点列表
        dt: 时间步长

    Returns:
        [(time, position), ...] 密集轨迹点列表
    """
    points = []

    # 计算总时长和点数
    total_time = key_points[-1][0]
    num_points = int(total_time / dt) + 1

    # 生成密集时间序列
    times = [i * dt for i in range(num_points)]

    # 插值计算每个时间点的位置
    key_times = [t for t, p in key_points]
    key_positions = [p for t, p in key_points]

    for t in times:
        # 找到当前时间所在的区间
        if t <= key_times[0]:
            pos = key_positions[0]
        elif t >= key_times[-1]:
            pos = key_positions[-1]
        else:
            # 线性插值
            for i in range(len(key_times) - 1):
                if key_times[i] <= t <= key_times[i+1]:
                    t1, p1 = key_times[i], key_positions[i]
                    t2, p2 = key_times[i+1], key_positions[i+1]
                    if t2 > t1:
                        pos = p1 + (p2 - p1) * (t - t1) / (t2 - t1)
                    else:
                        pos = p1
                    break

        points.append((t, pos))

    return points


def test_step_signal():
    """测试阶跃信号"""
    print("=" * 60)
    print("测试阶跃信号（使用 dt/2 作为跳变间隔）")
    print("=" * 60)

    dt = 0.0333
    eps = dt / 2  # 半个dt

    # 定义关键点：使用 dt/2 作为跳变间隔
    key_points = [
        (0.0, 0.0),
        (0.5 - eps, 0.0),   # 跳变前保持（0.48335s）
        (0.5, 1.0),         # 阶跃到1.0
        (1.0 - eps, 1.0),   # 保持
        (1.0, 0.0),         # 下一个阶跃
    ]

    points = create_dense_trajectory(key_points, dt=dt)

    print(f"\n总点数: {len(points)}")
    print(f"预期点数: {int(1.0 / dt) + 1} = 31")
    print(f"跳变间隔 eps: {eps*1000:.1f}ms")

    # 检查关键时刻的值
    print("\n关键时刻验证:")
    for t, pos in points:
        if abs(t - 0.0) < 0.001:
            print(f"  t={t:.4f}s: pos={pos:.3f} (预期: 0.000) {'✅' if abs(pos - 0.0) < 0.05 else '❌'}")
        elif abs(t - 0.4) < 0.005:
            print(f"  t={t:.4f}s: pos={pos:.3f} (预期: 0.000) {'✅' if abs(pos - 0.0) < 0.05 else '❌'}")
        elif abs(t - 0.5) < 0.005:
            print(f"  t={t:.4f}s: pos={pos:.3f} (预期: ~1.000) {'✅' if abs(pos - 1.0) < 0.1 else '❌'}")
        elif abs(t - 0.9) < 0.005:
            print(f"  t={t:.4f}s: pos={pos:.3f} (预期: 1.000) {'✅' if abs(pos - 1.0) < 0.05 else '❌'}")
        elif abs(t - 1.0) < 0.005:
            print(f"  t={t:.4f}s: pos={pos:.3f} (预期: ~0.000) {'✅' if abs(pos - 0.0) < 0.1 else '❌'}")

    # 检查平台区域的平坦度
    print("\n平台区域平坦度检查:")

    # 检查 0.1-0.4s 区间（应该都是 0.0）
    region1 = [(t, pos) for t, pos in points if 0.1 <= t <= 0.4]
    positions1 = [pos for t, pos in region1]
    if positions1:
        max_dev1 = max(abs(p - 0.0) for p in positions1)
        print(f"  0.1-0.4s 区间: 最大偏差={max_dev1:.6f} {'✅' if max_dev1 < 0.01 else '❌'}")

    # 检查 0.6-0.9s 区间（应该都是 1.0）
    region2 = [(t, pos) for t, pos in points if 0.6 <= t <= 0.9]
    positions2 = [pos for t, pos in region2]
    if positions2:
        max_dev2 = max(abs(p - 1.0) for p in positions2)
        print(f"  0.6-0.9s 区间: 最大偏差={max_dev2:.6f} {'✅' if max_dev2 < 0.01 else '❌'}")

    # 输出跳变附近的点
    print("\n第一个阶跃附近 (0.45-0.55s):")
    transition1 = [(t, pos) for t, pos in points if 0.45 <= t <= 0.55]
    for t, pos in transition1:
        marker = " ← 跳变点" if abs(t - 0.5) < 0.005 else ""
        print(f"  t={t:.4f}s, pos={pos:.3f}{marker}")

    return len(points)


def test_ramp_signal():
    """测试斜坡信号"""
    print("\n" + "=" * 60)
    print("测试斜坡信号")
    print("=" * 60)

    # 定义关键点：斜坡从 0.0 到 1.0（100ms）
    key_points = [
        (0.0, 0.0),
        (0.0333, 0.5),
        (0.0666, 1.0),
        (0.5, 1.0),      # 保持
    ]

    points = create_dense_trajectory(key_points, dt=0.0333)

    print(f"\n总点数: {len(points)}")

    # 检查斜坡部分
    print("\n斜坡区域检查 (0.0-0.0666s):")
    ramp_points = [(t, pos) for t, pos in points if t <= 0.0666]
    for t, pos in ramp_points:
        print(f"  t={t:.4f}s, pos={pos:.3f}")

    # 检查平台区域
    print("\n平台区域检查 (0.1-0.5s):")
    platform = [(t, pos) for t, pos in points if 0.1 <= t <= 0.5]
    positions = [pos for t, pos in platform]
    if positions:
        max_dev = max(abs(p - 1.0) for p in positions)
        print(f"  最大偏差: {max_dev:.6f} {'✅' if max_dev < 0.01 else '❌'}")


def main():
    print("\n" + "=" * 60)
    print("轨迹生成逻辑验证")
    print("=" * 60)

    test_step_signal()
    test_ramp_signal()

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
