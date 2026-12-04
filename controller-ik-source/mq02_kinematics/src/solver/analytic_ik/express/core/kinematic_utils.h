// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <cmath>
#include <vector>

namespace ik::express_core {
//
// Created by robot on 2025/12/18.
//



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
}  // namespace ik::express_core
