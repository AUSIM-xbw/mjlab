#include "runtime/chassis/retarget_chassis.h"

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using analytic_ik_service::RetargetChassisCommand;
using analytic_ik_service::RetargetChassisController;
using analytic_ik_service::RetargetChassisOptions;
using analytic_ik_service::RetargetChassisPose;
constexpr double kPi = 3.14159265358979323846;
constexpr double kDt = 0.01;
constexpr double kTolerance = 1e-10;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInfinity = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void requireSameCommand(const RetargetChassisCommand& actual,
                        const RetargetChassisCommand& expected)
{
    require(std::abs(actual.body_vx - expected.body_vx) <= kTolerance,
            "Unexpected forward command change");
    require(std::abs(actual.body_vy - expected.body_vy) <= kTolerance,
            "Unexpected lateral command change");
    require(std::abs(actual.body_wz - expected.body_wz) <= kTolerance,
            "Unexpected yaw command change");
}

void checkConfigurationRejection()
{
    RetargetChassisController controller;
    RetargetChassisOptions valid;
    constexpr double kYawCap = 0.08;
    valid.max_cmd_wz_radps = kYawCap;
    controller.configure(valid);
    RetargetChassisCommand command;
    require(controller.update({}, {}, kDt, command), "Initial latch failed");
    const std::array<std::function<void(RetargetChassisOptions&)>, 13> invalidators{{
        [](auto& options) { options.drift_correction_gain = 0.0; },
        [](auto& options) { options.drift_correction_gain = -1.0; },
        [](auto& options) { options.drift_correction_gain = kNaN; },
        [](auto& options) { options.drift_correction_gain = 1.01; },
        [](auto& options) { options.max_dt_sec = 0.0; },
        [](auto& options) { options.max_dt_sec = kInfinity; },
        [](auto& options) { options.max_cmd_wz_radps = 0.0; },
        [](auto& options) { options.max_cmd_wz_radps = kNaN; },
        [](auto& options) { options.lazy_base.natural_freq_hz = 4.0; },
        [](auto& options) { options.lazy_base.natural_freq_hz = kNaN; },
        [](auto& options) { options.lazy_base.xy_enter_m = 0.0; },
        [](auto& options) { options.lazy_base.yaw_enter_rad = 0.0; },
        [](auto& options) { options.lazy_base.max_output_vel_mps = -1.0; }
    }};
    for (const auto& invalidate : invalidators) {
        auto invalid = valid;
        invalidate(invalid);
        bool rejected = false;
        try {
            controller.configure(invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Invalid chassis configuration accepted");
        require(controller.latched(), "Rejected configuration cleared a valid latch");
        require(controller.options().max_cmd_wz_radps == kYawCap,
                "Rejected configuration changed active options");
    }
    controller.configure(valid);
    require(!controller.latched(), "Successful reconfiguration must clear latch");
}

void checkNoInitialSurge()
{
    constexpr std::array<RetargetChassisPose, 4> targets{{
        {}, {4.0, -3.0, kPi}, {-7.0, 2.0, -kPi}, {1.0, 2.0, 4.0 * kPi}
    }};
    constexpr RetargetChassisPose kMeasured{12.0, -8.0, -0.4};
    for (const auto& target : targets) {
        RetargetChassisController controller;
        controller.configure({});
        RetargetChassisCommand command{1.0, 1.0, 1.0};
        require(!controller.latched(), "New controller unexpectedly latched");
        require(controller.update(target, kMeasured, kDt, command), "Valid latch rejected");
        require(controller.latched(), "First valid sample did not latch");
        requireSameCommand(command, {});
        require(controller.update(target, kMeasured, kDt, command), "Stationary update rejected");
        requireSameCommand(command, {});
    }
}

void checkInvalidInputsPreserveState()
{
    constexpr std::array<RetargetChassisPose, 6> invalid_poses{{
        {kNaN, 0.0, 0.0}, {0.0, kNaN, 0.0}, {0.0, 0.0, kNaN},
        {kInfinity, 0.0, 0.0}, {0.0, -kInfinity, 0.0}, {0.0, 0.0, kInfinity}
    }};
    constexpr std::array<double, 4> invalid_steps{{0.0, -1.0, kNaN, kInfinity}};
    constexpr RetargetChassisCommand kSentinel{7.0, -9.0, 11.0};
    constexpr RetargetChassisPose kMovingTarget{0.4, 0.3, 0.5};
    for (const bool initialized : {false, true}) {
        RetargetChassisController controller, reference;
        controller.configure({});
        reference.configure({});
        RetargetChassisCommand command = kSentinel, expected;
        if (initialized) {
            require(controller.update({}, {}, kDt, command), "Initial latch failed");
            require(reference.update({}, {}, kDt, expected), "Reference latch failed");
            require(controller.update(kMovingTarget, {}, kDt, command), "Movement failed");
            require(reference.update(kMovingTarget, {}, kDt, expected), "Reference movement failed");
        }
        command = kSentinel;
        for (const auto& pose : invalid_poses) {
            require(!controller.update(pose, {}, kDt, command), "Invalid target accepted");
            requireSameCommand(command, kSentinel);
            require(!controller.update({}, pose, kDt, command), "Invalid odometry accepted");
            requireSameCommand(command, kSentinel);
        }
        for (const double dt : invalid_steps) {
            require(!controller.update({}, {}, dt, command), "Invalid time step accepted");
            requireSameCommand(command, kSentinel);
        }
        require(controller.latched() == initialized, "Invalid update changed latch");
        require(controller.update(kMovingTarget, {}, kDt, command), "Recovery update failed");
        require(reference.update(kMovingTarget, {}, kDt, expected), "Reference update failed");
        requireSameCommand(command, expected);
    }
}

void checkStallTimeClamp()
{
    RetargetChassisController stalled, bounded;
    RetargetChassisOptions options;
    constexpr double kMaxDt = 0.05;
    constexpr double kStallDt = 100.0;
    constexpr int kCycles = 30;
    options.max_dt_sec = kMaxDt;
    stalled.configure(options);
    bounded.configure(options);
    RetargetChassisCommand actual, expected;
    require(stalled.update({}, {}, kDt, actual), "Stall controller latch failed");
    require(bounded.update({}, {}, kDt, expected), "Bounded controller latch failed");
    for (int i = 0; i < kCycles; ++i) {
        require(stalled.update({1.0, -1.0, 0.6}, {}, kStallDt, actual), "Stall update failed");
        require(bounded.update({1.0, -1.0, 0.6}, {}, kMaxDt, expected), "Bounded update failed");
        requireSameCommand(actual, expected);
    }
}

void checkRotatedFrameAndOutputCaps()
{
    RetargetChassisController controller;
    RetargetChassisOptions options;
    constexpr double kLinearCap = 0.03;
    constexpr double kYawCap = 0.08;
    constexpr RetargetChassisPose kMeasured{3.0, -2.0, kPi / 2.0};
    constexpr int kCycles = 80;
    options.lazy_base.max_output_vel_mps = kLinearCap;
    options.max_cmd_wz_radps = kYawCap;
    controller.configure(options);
    RetargetChassisCommand command;
    require(controller.update({}, kMeasured, kDt, command), "Rotated frame latch failed");
    require(controller.update({1.0, 0.0, 0.0}, kMeasured, kDt, command), "Translation failed");
    require(command.body_vx > 0.0 && std::abs(command.body_vy) <= kTolerance,
            "Mapped target must move forward in the measured body frame");
    bool linear_limit_reached = false, yaw_limit_reached = false;
    for (int i = 0; i < kCycles; ++i) {
        require(controller.update({1.0, 1.0, 1.0}, kMeasured, kDt, command), "Bounded movement failed");
        const double speed = std::hypot(command.body_vx, command.body_vy);
        require(speed <= kLinearCap + kTolerance, "Production linear cap exceeded");
        require(std::abs(command.body_wz) <= kYawCap + kTolerance, "Production yaw cap exceeded");
        linear_limit_reached |= std::abs(speed - kLinearCap) <= kTolerance;
        yaw_limit_reached |= std::abs(command.body_wz - kYawCap) <= kTolerance;
    }
    require(linear_limit_reached && yaw_limit_reached, "Configured caps were not applied");
    controller.reset();
    require(!controller.latched(), "Reset retained old frame latch");
    require(controller.update({-10.0, 4.0, -kPi}, {9.0, 3.0, 0.5}, kDt, command),
            "Relatch after reset failed");
    requireSameCommand(command, {});
}

void checkYawWrapDirection()
{
    constexpr double kBoundaryOffset = 0.03;
    constexpr double kTurnOffset = 0.35;
    for (const double direction : {-1.0, 1.0}) {
        RetargetChassisController controller;
        controller.configure({});
        const RetargetChassisPose origin{0.0, 0.0, direction * (kPi - kBoundaryOffset)};
        const RetargetChassisPose target{0.0, 0.0, direction * (-kPi + kTurnOffset)};
        RetargetChassisCommand command;
        require(controller.update(origin, origin, kDt, command), "Yaw boundary latch failed");
        requireSameCommand(command, {});
        require(controller.update(target, origin, kDt, command), "Yaw boundary update failed");
        require(direction * command.body_wz > 0.0, "Yaw took the long direction across pi");
        require(std::hypot(command.body_vx, command.body_vy) <= kTolerance,
                "Pure yaw target introduced translation");
    }
}

void checkMeasuredPoseCorrection()
{
    RetargetChassisController matching, displaced;
    matching.configure({});
    displaced.configure({});
    RetargetChassisCommand quiet, corrected;
    require(matching.update({}, {}, kDt, quiet), "Reference latch failed");
    require(displaced.update({}, {}, kDt, corrected), "Drift controller latch failed");
    require(matching.update({}, {}, kDt, quiet), "Reference update failed");
    requireSameCommand(quiet, {});
    require(displaced.update({}, {0.4, 0.0, 0.5}, kDt, corrected), "Odometry correction failed");
    require(corrected.body_vx < 0.0 && corrected.body_wz < 0.0,
            "Odometry drift must correct toward the locked target");
}
bool near(double a, double b)
{
    return std::abs(a - b) < 1e-10;
}

bool same(const RetargetChassisCommand& a, const RetargetChassisCommand& b)
{
    return near(a.body_vx, b.body_vx) && near(a.body_vy, b.body_vy) &&
           near(a.body_wz, b.body_wz);
}

// Locking maps unrelated world frames to the same physical pose; after reset,
// the first sample must realign rather than command a jump to the old target.
void checkLatchAndReset()
{
    RetargetChassisController controller;
    controller.configure(RetargetChassisOptions{});
    RetargetChassisCommand out;
    require(controller.update({2.0, -1.0, 2.9}, {10.0, 5.0, -2.9}, 0.02, out),
            "initial update rejected");
    require(controller.latched() && same(out, {}), "first sample caused movement");
    controller.reset();
    require(!controller.latched(), "reset retained latch");
    require(controller.update({-4.0, 3.0, -3.1}, {1.0, 2.0, 3.1}, 0.02, out),
            "update after reset rejected");
    require(controller.latched() && same(out, {}), "reset did not realign frames");
}

// A rotated and translated odom frame must yield identical body-frame commands.
void checkFrameInvarianceAndDtClamp()
{
    RetargetChassisController a, b;
    RetargetChassisOptions options;
    options.max_cmd_wz_radps = 0.02;
    a.configure(options);
    b.configure(options);
    RetargetChassisCommand ca, cb;
    require(a.update({0, 0, 0}, {0, 0, 0}, 0.02, ca), "initial A failed");
    require(b.update({0, 0, 0}, {4, -2, M_PI / 2}, 0.02, cb), "initial B failed");
    require(a.update({1, 0, 1}, {0, 0, 0}, 2.0, ca), "moving A failed");
    require(b.update({1, 0, 1}, {4, -2, M_PI / 2}, options.max_dt_sec, cb),
            "moving B failed");
    require(same(ca, cb), "frame mapping or dt clamp changed body command");
    require(ca.body_vx > 0 && near(ca.body_wz, options.max_cmd_wz_radps),
            "translation or angular velocity limit not applied");
}

// Rejected samples must preserve both the caller's output and the latch state.
void checkInvalidInputs()
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    RetargetChassisController controller;
    controller.configure(RetargetChassisOptions{});
    RetargetChassisCommand out{7, 8, 9};
    const auto rejected = [&](RetargetChassisPose target, RetargetChassisPose odom, double dt) {
        require(!controller.update(target, odom, dt, out), "invalid input accepted");
        require(!controller.latched() && same(out, {7, 8, 9}),
                "invalid input modified output or latch");
    };
    rejected({nan, 0, 0}, {}, 0.1);
    rejected({0, inf, 0}, {}, 0.1);
    rejected({0, 0, nan}, {}, 0.1);
    rejected({}, {inf, 0, 0}, 0.1);
    rejected({}, {0, nan, 0}, 0.1);
    rejected({}, {0, 0, inf}, 0.1);
    rejected({}, {}, 0.0);
    rejected({}, {}, -0.1);
    rejected({}, {}, nan);
    rejected({}, {}, inf);
}

// Configuration failures must leave the last valid configuration and latch intact.
void checkConfiguration()
{
    RetargetChassisController controller;
    RetargetChassisOptions good;
    controller.configure(good);
    RetargetChassisCommand out;
    require(controller.update({}, {}, 0.02, out), "latch setup failed");
    const auto reject = [&](const RetargetChassisOptions& bad) {
        bool threw = false;
        try { controller.configure(bad); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "invalid configuration accepted");
        require(controller.latched() && near(controller.options().max_dt_sec, good.max_dt_sec),
                "failed configuration changed controller state");
    };
    RetargetChassisOptions bad = good;
    bad.drift_correction_gain = 0; reject(bad);
    bad.drift_correction_gain = 1.01; reject(bad);
    bad.drift_correction_gain = std::numeric_limits<double>::quiet_NaN(); reject(bad);
    bad = good; bad.max_dt_sec = 0; reject(bad);
    bad.max_dt_sec = std::numeric_limits<double>::infinity(); reject(bad);
    bad = good; bad.max_cmd_wz_radps = 0; reject(bad);
    bad.max_cmd_wz_radps = std::numeric_limits<double>::quiet_NaN(); reject(bad);
    bad = good; bad.lazy_base.natural_freq_hz = 4.0; reject(bad);
    bad = good; bad.lazy_base.xy_enter_m = -1; reject(bad);
    controller.configure(good);
    require(!controller.latched(), "successful reconfiguration did not reset latch");
}

}  // namespace

int main()
{
    try {
        checkLatchAndReset();
        checkFrameInvarianceAndDtClamp();
        checkInvalidInputs();
        checkConfiguration();
        checkConfigurationRejection();
        checkNoInitialSurge();
        checkInvalidInputsPreserveState();
        checkStallTimeClamp();
        checkRotatedFrameAndOutputCaps();
        checkYawWrapDirection();
        checkMeasuredPoseCorrection();
        std::cout << "Chassis frame, input, drift and velocity contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "retarget_chassis_contract_test: " << error.what() << '\n';
        return 1;
    }
}
