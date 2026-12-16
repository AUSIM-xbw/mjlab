// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace ik::express_core {
namespace mq03 {

struct JointLimitRangeDeg {
  double lower_deg;
  double upper_deg;
};

struct JointLimitRangeRad {
  double lower_rad;
  double upper_rad;
};

inline JointLimitRangeDeg GetArm7BoundsFromArm6Deg(double q6_deg) {
  constexpr double kQ6MaxDeg = 45.0;
  constexpr double kQ7MaxDeg = 90.0;
  constexpr double kSafetyMarginDeg = 0.03;
  constexpr std::array<double, 46> kUpperDegByAbsQ6 = {{
      90.000000000, 90.000000000, 90.000000000, 90.000000000, 90.000000000,
      90.000000000, 90.000000000, 90.000000000, 90.000000000, 90.000000000,
      90.000000000, 90.000000000, 90.000000000, 90.000000000, 90.000000000,
      90.000000000, 87.950318070, 85.880780879, 83.912351695, 82.034066417,
      80.191950498, 78.430923667, 76.745800646, 75.131717533, 73.577793954,
      72.069149527, 70.580859900, 69.092449054, 67.657001136, 66.255208166,
      64.903301422, 63.598574408, 62.338483254, 61.120638154, 59.942794867,
      58.802846392, 57.698814878, 56.624750488, 55.576205374, 54.559622511,
      53.573490947, 52.616385379, 51.686960990, 50.783948558, 49.906149842,
      49.052433233,
  }};

  const double abs_q6_deg = std::clamp(std::abs(q6_deg), 0.0, kQ6MaxDeg);
  const std::size_t lower_index = static_cast<std::size_t>(std::floor(abs_q6_deg));
  const std::size_t upper_index = std::min(lower_index + 1, kUpperDegByAbsQ6.size() - 1);
  const double fraction = abs_q6_deg - static_cast<double>(lower_index);
  const double interpolated_deg =
      kUpperDegByAbsQ6[lower_index] +
      fraction * (kUpperDegByAbsQ6[upper_index] - kUpperDegByAbsQ6[lower_index]);
  const double safe_upper_deg = std::clamp(interpolated_deg - kSafetyMarginDeg, 0.0, kQ7MaxDeg);

  return JointLimitRangeDeg{-safe_upper_deg, safe_upper_deg};
}

inline JointLimitRangeRad GetArm7BoundsFromArm6Rad(double q6_rad) {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kDegPerRad = 180.0 / kPi;
  constexpr double kRadPerDeg = kPi / 180.0;

  const JointLimitRangeDeg range_deg = GetArm7BoundsFromArm6Deg(q6_rad * kDegPerRad);
  return JointLimitRangeRad{
      range_deg.lower_deg * kRadPerDeg,
      range_deg.upper_deg * kRadPerDeg,
  };
}

}  // namespace mq03
}  // namespace ik::express_core
