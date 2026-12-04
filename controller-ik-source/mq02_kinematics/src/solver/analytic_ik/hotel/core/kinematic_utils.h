//
// Created by robot on 2025/12/18.
//

#ifndef KINEMATIC_UTILS_H
#define KINEMATIC_UTILS_H

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// 将最终关节命令空间的位置转换为 IK 使用的 Waist1/2/3 运动学槽位。
// 与反馈除以 direction 的约定一致；output_sign 已在被动发布链抵消，不参与此处。
// 不修改输入；方向长度不匹配、零方向或非有限位置均抛 invalid_argument。
inline std::array<float, 3> waistCommandToKinematic(
    const std::array<float, 3>& command,
    const std::vector<int>& direction) {
    if (direction.size() != command.size()) {
        throw std::invalid_argument("waist_joint_direction must have three entries");
    }
    std::array<float, 3> kinematic{};
    for (std::size_t i = 0; i < command.size(); ++i) {
        if (direction[i] == 0 || !std::isfinite(command[i])) {
            throw std::invalid_argument(
                "waist position must be finite and waist_joint_direction nonzero");
        }
        kinematic[i] = command[i] / static_cast<float>(direction[i]);
    }
    return kinematic;
}

// 将被动腰部 IK 的运动学槽位转换成 publish_target_joint_cmd 接收的发布前槽位。
// 发布出口还会乘 waist_joint_output_sign；两者必须互为逆运算，才能让最终
// /ik_joint_cmd 与求解双臂时假设的腰部姿态一致。
inline bool passiveWaistKinematicToPublishInput(
    const std::array<float, 3>& kinematic,
    const std::vector<int>& waist_output_sign,
    std::array<float, 3>& publish_input) {
    if (waist_output_sign.size() < kinematic.size()) {
        return false;
    }
    for (std::size_t i = 0; i < kinematic.size(); ++i) {
        if (waist_output_sign[i] == 0) {
            return false;
        }
        publish_input[i] =
            kinematic[i] / static_cast<float>(waist_output_sign[i]);
    }
    return true;
}

// 角度归一化到 [0, 2*PI]
inline float normalizeAngleTo2PI(float angle) {
    while (angle >= 2.0f * M_PI) angle -= 2.0f * M_PI;
    while (angle < 0) angle += 2.0f * M_PI;
    return angle;
}

inline float minAngleDiff(float a, float b) {
    const float delta = normalizeAngleTo2PI(a) - normalizeAngleTo2PI(b);
    const float wrapped_delta = std::fmod(std::fabs(delta), 2.0f * static_cast<float>(M_PI));
    return std::min(wrapped_delta, 2.0f * static_cast<float>(M_PI) - wrapped_delta);
}

// 将 theta seed 投影到推荐臂形角区间。theta 是周期角，不能先统一归一化到
// [0, 2*pi) 再做普通 clamp；否则接近 0 左侧的角（例如 -0.01）会被表示成
// 6.27，并被错误夹到区间远端。这里先寻找落在区间内的等价角；若不存在，
// 再选择距离区间最近的等价表示并夹到最近边界。
inline float projectEquivalentAngleToRange(float angle, float lower, float upper) {
    if (!std::isfinite(angle) || !std::isfinite(lower) || !std::isfinite(upper)) {
        return angle;
    }
    if (lower > upper) {
        std::swap(lower, upper);
    }

    constexpr float kTwoPi = 2.0f * static_cast<float>(M_PI);
    constexpr float kEpsilon = 1e-6f;
    const int first_k = static_cast<int>(std::floor((lower - angle) / kTwoPi)) - 2;
    const int last_k = static_cast<int>(std::ceil((upper - angle) / kTwoPi)) + 2;

    bool has_inside = false;
    float best_inside = angle;
    float best_inside_shift = std::numeric_limits<float>::infinity();
    bool has_nearest = false;
    float nearest_equivalent = angle;
    float nearest_distance = std::numeric_limits<float>::infinity();

    for (int k = first_k; k <= last_k; ++k) {
        const float candidate = angle + static_cast<float>(k) * kTwoPi;
        const float clamped = std::clamp(candidate, lower, upper);
        const float distance = std::fabs(candidate - clamped);
        if (distance < nearest_distance) {
            nearest_distance = distance;
            nearest_equivalent = candidate;
            has_nearest = true;
        }
        if (candidate >= lower - kEpsilon && candidate <= upper + kEpsilon) {
            const float shift = std::fabs(candidate - angle);
            if (!has_inside || shift < best_inside_shift) {
                best_inside = std::clamp(candidate, lower, upper);
                best_inside_shift = shift;
                has_inside = true;
            }
        }
    }

    if (has_inside) {
        return best_inside;
    }
    return std::clamp(has_nearest ? nearest_equivalent : angle, lower, upper);
}

template<typename T>
class CenterExpandGenerator {
private:
    T lower;
    T upper;
    std::vector<T> value_list;
    size_t counter;

public:
    CenterExpandGenerator(T lower, T upper)
        : lower(lower), upper(upper), counter(0) {}

    void setStart(T start, T step) {
        value_list.clear();

        T normalizedStart = start;
        while (normalizedStart < lower) normalizedStart += 2.0 * M_PI;
        while (normalizedStart > upper) normalizedStart -= 2.0 * M_PI;
        value_list.push_back(normalizedStart);

        T distance = step;
        T range = upper - lower;
        int maxIterations = static_cast<int>(range / step) + 2;

        for (int i = 0; i < maxIterations; ++i) {
            T right_val = start + distance;
            T right_normalized = right_val;
            while (right_normalized > upper) right_normalized -= 2.0 * M_PI;
            while (right_normalized < lower) right_normalized += 2.0 * M_PI;

            if (right_normalized >= lower && right_normalized <= upper &&
                !containsValue(right_normalized, step * 0.5)) {
                value_list.push_back(right_normalized);
            }

            T left_val = start - distance;
            T left_normalized = left_val;
            while (left_normalized > upper) left_normalized -= 2.0 * M_PI;
            while (left_normalized < lower) left_normalized += 2.0 * M_PI;

            if (left_normalized >= lower && left_normalized <= upper &&
                !containsValue(left_normalized, step * 0.5)) {
                value_list.push_back(left_normalized);
            }

            distance += step;

            if (distance > range + step) {
                break;
            }
        }

        counter = 0;
    }

    bool next(T& out_value) {
        if (counter >= value_list.size()) {
            return false;
        }
        out_value = value_list[counter++];
        return true;
    }

    void reset() {
        counter = 0;
    }

    size_t size() const {
        return value_list.size();
    }

    bool hasNext() const {
        return counter < value_list.size();
    }

    const std::vector<T>& getValueList() const {
        return value_list;
    }

private:
    bool containsValue(T value, T tolerance) const {
        for (const auto& v : value_list) {
            if (std::fabs(v - value) < tolerance ||
                std::fabs(v - value - 2.0 * M_PI) < tolerance ||
                std::fabs(v - value + 2.0 * M_PI) < tolerance) {
                return true;
            }
        }
        return false;
    }
};

#endif //KINEMATIC_UTILS_H
