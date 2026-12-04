#include "postprocess/analytic/head_control.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>

namespace {
bool passed = true;

void check(bool condition, const char* message)
{
    if (!condition) std::fprintf(stderr, "%s\n", message);
    passed = passed && condition;
}

void near(double actual, double expected, const char* message)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-6) {
        std::fprintf(stderr, "%s: got %.9f expected %.9f\n", message, actual, expected);
        passed = false;
    }
}

void rejects(const std::function<void()>& operation, const char* message)
{
    bool rejected = false;
    try { operation(); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, message);
}

std::chrono::steady_clock::time_point at(int milliseconds)
{
    return std::chrono::steady_clock::time_point(std::chrono::milliseconds(1000 + milliseconds));
}

HeadFollowTarget target(int milliseconds, double left, double right,
                        bool left_valid = true, bool right_valid = true)
{
    return {{left, right}, {left_valid, right_valid}, at(milliseconds), false};
}

HeadController controller(bool compensate = false, double speed = 100.0,
                          HeadControlConfig control = HeadControlConfig())
{
    HeadFollowHandConfig following;
    following.negative_y_yaw_position = -0.325;
    following.positive_y_yaw_position = 0.325;
    following.yaw_max_velocity = speed;
    HeadController result;
    result.configure(compensate, true, control, following, 0.3);
    return result;
}

// Hold a region for the full confirmation interval. High test speed isolates
// discrete target values from the separate final-command slew limiter.
std::array<double, 2> mapped(HeadController& state, double y,
                             const std::array<double, 2>& waist = {0.0, 0.0})
{
    auto first = target(0, y, 0.0, true, false);
    state.positions(waist, &first, at(0));
    first.received_at = at(200);
    return state.positions(waist, &first, at(200));
}

// Exercise explicit YAML failures separately from legacy field fallback and
// verify both schemas produce the same shared joint-space constraints.
void checkConfiguration()
{
    rejects([] { loadGeneralConfig(YAML::Load("enable_head_follow_hand: null")); },
            "explicit null follow enable rejected before legacy fallback");
    rejects([] { loadGeneralConfig(YAML::Load("enable_head_follow_hand: banana")); },
            "non-boolean follow enable rejected before legacy fallback");
    rejects([] { loadGeneralConfig(YAML::Load("enable_head_compensation: null")); },
            "explicit null compensation enable rejected");
    const YAML::Node shared = YAML::Load(
        "head_control:\n"
        "  pitch_base_position: -0.2\n"
        "  yaw_base_position: 0.1\n"
        "  joint_lower_bound: [-0.6, -0.7]\n"
        "  joint_upper_bound: [0.15, 0.8]\n");
    const auto config = loadHeadControlConfig(shared, true);
    near(config.yaw_base_position, 0.1, "shared base loads");
    YAML::Node legacy;
    legacy["head_compensation"] = YAML::Clone(shared["head_control"]);
    near(loadHeadControlConfig(legacy, true).pitch_base_position, -0.2,
         "legacy-only config remains readable");
    legacy["head_control"] = YAML::Clone(shared["head_control"]);
    rejects([&] { loadHeadControlConfig(legacy); }, "ambiguous shared sections rejected");
    rejects([] { loadHeadControlConfig(YAML::Load("{}"), true); }, "enabled missing shared rejected");
    rejects([] { loadHeadControlConfig(YAML::Load("head_control: null")); }, "null shared rejected");
    rejects([] { loadHeadControlConfig(YAML::Load("head_compensation: null")); }, "null legacy rejected");
    near(loadHeadControlConfig(YAML::Load("{}")).pitch_base_position, 0.0,
         "disabled missing shared defaults");
    for (const char* value : {".nan", ".inf", "-0.8"}) {
        YAML::Node bad = YAML::Clone(shared);
        bad["head_control"]["pitch_base_position"] = YAML::Load(value);
        rejects([&] { loadHeadControlConfig(bad); }, "illegal shared base rejected");
    }
    YAML::Node bad_bounds = YAML::Clone(shared);
    bad_bounds["head_control"]["joint_lower_bound"] = YAML::Load("[0.1, -0.7]");
    rejects([&] { loadHeadControlConfig(bad_bounds); }, "shared limits must contain zero");

    const YAML::Node following = YAML::Load(
        "head_follow_hand:\n"
        "  center_y_range: [-0.15, 0.15]\n"
        "  negative_y_yaw_position: -0.42\n"
        "  positive_y_yaw_position: 0.56\n"
        "  switch_y_hysteresis: 0.03\n"
        "  switch_confirm_sec: 0.20\n"
        "  zone_y_hysteresis: 0.03\n"
        "  zone_confirm_sec: 0.20\n"
        "  yaw_max_velocity: 0.5\n");
    near(loadHeadFollowHandConfig(following, true).switch_confirm_sec, 0.2,
         "following parameters load");
    const auto explicit_positions = loadHeadFollowHandConfig(following, true);
    near(explicit_positions.negative_y_yaw_position, -0.42,
         "negative region yaw loads without deriving it from limits");
    near(explicit_positions.positive_y_yaw_position, 0.56,
         "positive region yaw loads without deriving it from limits");
    rejects([] { loadHeadFollowHandConfig(YAML::Load("{}"), true); }, "enabled missing following rejected");
    rejects([] { loadHeadFollowHandConfig(YAML::Load("head_follow_hand: null")); }, "null following rejected");
    for (const char* key : {"center_y_range", "negative_y_yaw_position",
                            "positive_y_yaw_position", "switch_y_hysteresis",
                            "switch_confirm_sec", "zone_y_hysteresis",
                            "zone_confirm_sec", "yaw_max_velocity"}) {
        YAML::Node missing = YAML::Clone(following);
        missing["head_follow_hand"].remove(key);
        rejects([&] { loadHeadFollowHandConfig(missing); }, "partial disabled following rejected");
    }
    for (const char* key : {"switch_y_hysteresis", "switch_confirm_sec",
                            "zone_y_hysteresis", "zone_confirm_sec", "yaw_max_velocity"}) {
        YAML::Node bad = YAML::Clone(following);
        bad["head_follow_hand"][key] = YAML::Load(".nan");
        rejects([&] { loadHeadFollowHandConfig(bad); }, "nonfinite following scalar rejected");
        bad["head_follow_hand"][key] = -0.1;
        rejects([&] { loadHeadFollowHandConfig(bad); }, "negative following scalar rejected");
    }
    for (const char* key : {"center_y_range"}) {
        YAML::Node bad = YAML::Clone(following);
        bad["head_follow_hand"][key] = YAML::Load("[-0.1, .inf]");
        rejects([&] { loadHeadFollowHandConfig(bad); }, "nonfinite following range rejected");
    }
    for (const char* key : {"negative_y_yaw_position", "positive_y_yaw_position"}) {
        for (const char* value : {".nan", ".inf", "-.inf", "banana", "null"}) {
            YAML::Node bad = YAML::Clone(following);
            bad["head_follow_hand"][key] = YAML::Load(value);
            rejects([&] { loadHeadFollowHandConfig(bad); },
                    "invalid region position rejected even while disabled");
        }
    }
    // Bounds are checked against the actual shared configuration at startup,
    // including disabled control, before replacing any existing controller state.
    for (bool negative_side : {false, true}) {
        for (double value : {-0.71, 0.81}) {
            auto out_of_bounds = explicit_positions;
            if (negative_side) out_of_bounds.negative_y_yaw_position = value;
            else out_of_bounds.positive_y_yaw_position = value;
            HeadController state;
            rejects([&] { state.configure(false, false, config, out_of_bounds, 0.3); },
                    "region position outside actual yaw limits rejected");
        }
    }
    auto at_bounds = explicit_positions;
    at_bounds.negative_y_yaw_position = config.joint_lower_bound[1];
    at_bounds.positive_y_yaw_position = config.joint_upper_bound[1];
    HeadController state;
    state.configure(false, true, config, at_bounds, 0.3);
    HeadFollowHandConfig bad;
    bad.center_y_range = {0.1, 0.2};
    rejects([&] { validateHeadFollowHandConfig(bad); }, "center must include zero");
    bad.center_y_range = {0.0, 0.0};
    rejects([&] { validateHeadFollowHandConfig(bad); }, "center must have positive width");
    bad = HeadFollowHandConfig();
    bad.switch_confirm_sec = 0.0;
    rejects([&] { validateHeadFollowHandConfig(bad); }, "zero confirmation rejected");
    bad = HeadFollowHandConfig();
    bad.yaw_max_velocity = 0.0;
    rejects([&] { validateHeadFollowHandConfig(bad); }, "zero speed rejected");
    bad = HeadFollowHandConfig();
    bad.zone_confirm_sec = 0.0;
    rejects([&] { validateHeadFollowHandConfig(bad); }, "zero region confirmation rejected");
    bad = HeadFollowHandConfig();
    bad.zone_y_hysteresis = (bad.center_y_range[1] - bad.center_y_range[0]) / 2.0;
    rejects([&] { validateHeadFollowHandConfig(bad); }, "overlapping region margins rejected");
    bad.zone_y_hysteresis = 0.0;
    validateHeadFollowHandConfig(bad);
    YAML::Node removed = YAML::Clone(following);
    removed["head_follow_hand"]["max_y_range"] = YAML::Load("[-0.45, 0.45]");
    rejects([&] { loadHeadFollowHandConfig(removed); },
            "removed maximum range must not be silently accepted");
}

// Large test-only slew isolates discrete zones, base accounting, and the final
// joint-space sum; production defaults remain unchanged.
void checkMappingAndCombination()
{
    for (const auto& sample : std::array<std::array<double, 2>, 7>{{
             {0.0, 0.0}, {0.15, 0.0}, {-0.15, 0.0}, {0.3, 0.325},
             {-0.3, -0.325}, {0.9, 0.325}, {-0.9, -0.325}}}) {
        auto state = controller();
        near(mapped(state, sample[0])[1], sample[1], "three-region target mapping");
    }
    HeadControlConfig shared;
    shared.yaw_base_position = 0.1f;
    shared.pitch_base_position = -0.2f;
    shared.joint_lower_bound = {-0.6f, -0.7f};
    shared.joint_upper_bound = {0.15f, 0.8f};
    HeadFollowHandConfig following;
    following.center_y_range = {-0.1, 0.2};
    following.negative_y_yaw_position = -0.42;
    following.positive_y_yaw_position = 0.56;
    following.yaw_max_velocity = 100.0;
    HeadController asymmetric;
    asymmetric.configure(false, true, shared, following, 0.3);
    near(mapped(asymmetric, 0.4)[1], 0.56,
         "positive target uses its configured position, not a midpoint");
    asymmetric.configure(false, true, shared, following, 0.3);
    near(mapped(asymmetric, -0.3)[1], -0.42,
         "negative target uses its configured position, not a midpoint");
    asymmetric.configure(false, true, shared, following, 0.3);
    near(mapped(asymmetric, 0.0)[1], 0.1, "center retains the shared nonzero base");
    auto wider_limits = shared;
    wider_limits.joint_lower_bound[1] = -0.9f;
    wider_limits.joint_upper_bound[1] = 0.95f;
    for (const auto& sample : std::array<std::array<double, 2>, 2>{{
             {-0.3, -0.42}, {0.4, 0.56}}}) {
        asymmetric.configure(false, true, wider_limits, following, 0.3);
        near(mapped(asymmetric, sample[0])[1], sample[1],
             "changing yaw limits cannot move configured region targets");
    }
    HeadController combined;
    combined.configure(true, true, shared, following, 0.3);
    const auto result = mapped(combined, 0.45, {0.1, 1.0});
    near(result[0], -0.3, "pitch compensation shares base");
    near(result[1], -0.44, "configured position minus waist without duplicate base");
    HeadController clipped;
    clipped.configure(true, true, shared, following, 0.3);
    near(mapped(clipped, 0.45, {0.0, -1.0})[1], 0.8, "combined target final limit");
    HeadController disabled;
    disabled.configure(false, false, shared, following, 0.3);
    near(disabled.positions({1.0, 1.0}, nullptr, at(0))[0], 0.0, "both disabled preserve old zero");
    disabled.configure(true, false, shared, following, 0.3);
    const auto old = disabled.positions({0.1, std::numeric_limits<double>::quiet_NaN()}, nullptr, at(0));
    near(old[0], -0.3, "compensation-only pitch unchanged");
    check(std::isnan(old[1]), "compensation-only unknown waist remains NaN");
}

// Script exact arrival times around the confirmation boundary and deliberately
// interrupt a challenge to distinguish continuous duration from cumulative time.
void checkSelection()
{
    auto state = controller();
    auto frame = target(0, 0.3, -0.2);
    state.positions({0.0, 0.0}, &frame, at(0));
    frame.received_at = at(200);
    state.positions({0.0, 0.0}, &frame, at(200));
    frame = target(220, 0.3, -0.32);
    near(state.positions({0.0, 0.0}, &frame, at(220))[1], 0.325,
         "sub-hysteresis challenge cannot switch");
    frame = target(240, 0.3, -0.4);
    state.positions({0.0, 0.0}, &frame, at(240));
    frame = target(439, 0.3, -0.4);
    near(state.positions({0.0, 0.0}, &frame, at(439))[1], 0.325,
         "199ms challenge remains pending");
    frame = target(440, 0.3, -0.4);
    near(state.positions({0.0, 0.0}, &frame, at(440))[1], 0.325,
         "hand confirmation does not bypass the region confirmation window");
    frame.received_at = at(639);
    near(state.positions({0.0, 0.0}, &frame, at(639))[1], 0.325,
         "new hand's region remains pending at 199ms");
    frame.received_at = at(640);
    near(state.positions({0.0, 0.0}, &frame, at(660))[1], -0.325,
         "confirmed hand and region select the new discrete target");

    state = controller();
    frame = target(0, 0.3, -0.2);
    state.positions({0.0, 0.0}, &frame, at(0));
    frame.received_at = at(200);
    state.positions({0.0, 0.0}, &frame, at(200));
    frame = target(220, 0.3, -0.4);
    state.positions({0.0, 0.0}, &frame, at(220));
    frame = target(300, 0.3, -0.31);
    state.positions({0.0, 0.0}, &frame, at(300));
    frame = target(320, 0.3, -0.4);
    state.positions({0.0, 0.0}, &frame, at(320));
    frame = target(420, 0.3, -0.4);
    near(state.positions({0.0, 0.0}, &frame, at(420))[1], 0.325,
         "interrupted challenge restarts confirmation");
    frame = target(440, 0.3, -0.4, false, true);
    state.positions({0.0, 0.0}, &frame, at(440));
    frame.received_at = at(640);
    near(state.positions({0.0, 0.0}, &frame, at(640))[1], -0.325,
         "lost dominant switches immediately, with only the region window remaining");

    auto tie = controller();
    frame = target(0, 0.3, -0.3);
    tie.positions({0.0, 0.0}, &frame, at(0));
    frame.received_at = at(200);
    check(tie.positions({0.0, 0.0}, &frame, at(200))[1] > 0.0,
          "initial tie consistently selects left");
}

// Simulate publication lifecycle without sleeps: inactive/invalid inputs hold
// prior commands, time gaps grant no motion, and discarded trials stay isolated.
void checkHoldSlewAndInterruption()
{
    auto state = controller(true, 0.5);
    auto frame = target(0, 0.45, 0.0, true, false);
    near(state.positions({0.1, 0.0}, &frame, at(0))[1], 0.0,
         "first frame grants no elapsed motion");
    frame.received_at = at(200);
    const auto moving = state.positions({0.1, 0.0}, &frame, at(200));
    near(moving[1], 0.1, "confirmed discrete target retains the final yaw slew bound");
    frame = target(220, 0.0, 0.0, false, false);
    auto held = state.positions({0.4, 0.4}, &frame, at(220));
    near(held[0], moving[0], "invalid hands freeze pitch despite moving waist");
    near(held[1], moving[1], "invalid hands freeze yaw despite moving waist");
    frame = target(320, -0.45, 0.0, true, false);
    const auto returned = state.positions({0.0, 0.0}, &frame, at(320));
    check(std::abs(returned[1] - held[1]) <= 0.050001,
          "returning hand remains bounded while its region is pending");
    frame.received_at = at(520);
    const auto reversed = state.positions({0.0, 0.0}, &frame, at(520));
    check(reversed[1] < returned[1], "confirmed reverse region begins a limited return");
    frame = target(900, 0.45, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(900))[1], reversed[1],
         "arrival gap grants no accumulated motion");
    frame = target(920, 0.45, 0.0, true, false);
    const auto after_gap = state.positions({0.0, 0.0}, &frame, at(920));
    check(std::abs(after_gap[1] - reversed[1]) <= 0.010001,
          "following restarts with bounded motion after gap");
    frame = target(940, -0.45, 0.0, true, false);
    frame.resync_required = true;
    near(state.positions({0.0, 0.0}, &frame, at(940))[1], after_gap[1],
         "sticky resync flag clears slew allowance");
    frame = target(960, -0.45, 0.0, true, false);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto invalid_waist = state.positions({0.2, nan}, &frame, at(960));
    near(invalid_waist[1], after_gap[1], "unknown waist yaw holds its history");
    near(invalid_waist[0], -0.2, "unknown waist yaw does not block pitch");
    frame = target(980, nan, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(980))[0], -0.2,
         "nonfinite Y is invalid even if validity flag is set");

    // Trial publication must be disposable: copying isolates command history,
    // dominant selection, and confirmation clocks, not just the final angles.
    auto original = controller();
    mapped(original, 0.3);
    auto trial = original;
    frame = target(220, 0.3, -0.45);
    trial.positions({0.0, 0.0}, &frame, at(220));
    frame = target(400, 0.3, -0.2);
    original.positions({0.0, 0.0}, &frame, at(400));
    frame = target(420, 0.3, -0.45);
    trial.positions({0.0, 0.0}, &frame, at(420));
    frame.received_at = at(620);
    check(trial.positions({0.0, 0.0}, &frame, at(620))[1] < 0.0,
          "trial can switch independently");
    near(original.positions({0.0, 0.0}, &frame, at(620))[1], 0.325,
         "discarded trial does not commit selection or output");
    frame = target(620, 0.1, -0.45);
    near(original.positions({0.0, 0.0}, &frame, at(640))[1], 0.325,
         "duplicate arrival cannot advance selection");
    frame.received_at = at(600);
    near(original.positions({0.0, 0.0}, &frame, at(660))[1], 0.325,
         "out-of-order arrival cannot advance selection");
    const auto reset = original.positions({0.0, 0.0}, nullptr, at(680));
    near(reset[1], 0.0, "reset clears follow contribution");
    frame = target(700, -0.45, 0.0, true, false);
    near(original.positions({0.0, 0.0}, &frame, at(700))[1], 0.0,
         "first post-reset frame grants no elapsed motion");
}
// A fixed interest region must produce a plateau, and crossing a boundary by
// noise or for less than 200 ms must not replace the last accepted region.
void checkDiscreteRegionRetention()
{
    auto state = controller(false, 1000.0);
    auto frame = target(0, 0.24, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(0))[1], 0.0,
         "new region starts with the center command");
    frame.received_at = at(199);
    near(state.positions({0.0, 0.0}, &frame, at(199))[1], 0.0,
         "region cannot switch before continuous confirmation");
    frame.received_at = at(200);
    near(state.positions({0.0, 0.0}, &frame, at(200))[1], 0.325,
         "positive region selects its configured yaw position");
    frame = target(220, 0.29, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(220))[1], 0.325,
         "motion within a region leaves the yaw target unchanged");
    frame = target(240, 0.14, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(240))[1], 0.325,
         "center-boundary jitter leaves the accepted side region unchanged");
    frame = target(260, 0.10, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(260));
    frame.received_at = at(459);
    near(state.positions({0.0, 0.0}, &frame, at(459))[1], 0.325,
         "return to center needs its own full confirmation window");
    frame.received_at = at(460);
    near(state.positions({0.0, 0.0}, &frame, at(460))[1], 0.0,
         "confirmed center region returns to the yaw base");
}

// Crossing both boundaries permits a direct confirmed side-to-side change.
// Position variations in one side region cannot restart its confirmation.
void checkZoneJumpsAndCandidateChanges()
{
    auto state = controller(false, 1000.0);
    mapped(state, -0.5);
    auto frame = target(220, 0.5, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(220));
    frame.received_at = at(420);
    near(state.positions({0.0, 0.0}, &frame, at(420))[1], 0.325,
         "confirmed negative-to-positive change skips an intermediate center command");
    frame = target(440, -0.5, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(440));
    frame.received_at = at(640);
    near(state.positions({0.0, 0.0}, &frame, at(640))[1], -0.325,
         "confirmed positive-to-negative change skips an intermediate center command");

    state = controller(false, 1000.0);
    frame = target(0, 0.29, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(0));
    frame = target(100, 0.31, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(100));
    frame = target(200, 0.29, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(200))[1], 0.325,
         "position variations within a side region do not reset its confirmation");

    state = controller(false, 1000.0);
    frame = target(0, 0.22, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(0));
    frame = target(100, 0.0, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(100));
    frame = target(199, 0.22, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(199));
    frame.received_at = at(398);
    near(state.positions({0.0, 0.0}, &frame, at(398))[1], 0.0,
         "changing candidate zone restarts its dwell window");
    frame.received_at = at(399);
    near(state.positions({0.0, 0.0}, &frame, at(399))[1], 0.325,
         "stable candidate zone eventually confirms");
}

// Confirmation belongs to one hand and one uninterrupted arrival sequence.
// Tracking resets preserve the accepted zone; actual reset commands clear it.
void checkZoneConfirmationLifecycle()
{
    auto state = controller(false, 1000.0);
    auto frame = target(0, 0.24, 0.24, true, false);
    state.positions({0.0, 0.0}, &frame, at(0));
    frame = target(199, 0.24, 0.24, false, true);
    state.positions({0.0, 0.0}, &frame, at(199));
    frame.received_at = at(200);
    near(state.positions({0.0, 0.0}, &frame, at(200))[1], 0.0,
         "a different hand cannot inherit the same-zone pending dwell");
    frame.received_at = at(398);
    near(state.positions({0.0, 0.0}, &frame, at(398))[1], 0.0,
         "new hand needs its own 199ms dwell");
    frame.received_at = at(399);
    near(state.positions({0.0, 0.0}, &frame, at(399))[1], 0.325,
         "new hand's same-zone dwell confirms after 200ms");

    for (bool duplicate : {false, true}) {
        state = controller(false, 1000.0);
        frame = target(0, 0.24, 0.0, true, false);
        state.positions({0.0, 0.0}, &frame, at(0));
        frame.received_at = at(199);
        state.positions({0.0, 0.0}, &frame, at(199));
        if (duplicate) {
            state.positions({0.0, 0.0}, &frame, at(199));
            frame.received_at = at(200);
        } else {
            frame.received_at = at(200);
            frame.resync_required = true;
        }
        near(state.positions({0.0, 0.0}, &frame, at(200))[1], 0.0,
             "duplicate/resync cannot complete a pending zone");
        frame.resync_required = false;
        frame.received_at = at(399);
        near(state.positions({0.0, 0.0}, &frame, at(399))[1], 0.0,
             "duplicate/resync restarts region confirmation");
        frame.received_at = at(400);
        near(state.positions({0.0, 0.0}, &frame, at(420))[1], 0.325,
             "fresh confirmation succeeds after duplicate/resync");
    }

    state = controller(false, 1000.0);
    mapped(state, 0.5);
    state.resetTracking();
    frame = target(220, 0.5, 0.0, true, false);
    near(state.positions({0.0, 0.0}, &frame, at(220))[1], 0.325,
         "tracking reset preserves the accepted side region and published position");
    state.positions({0.0, 0.0}, nullptr, at(240));
    frame = target(260, 0.5, 0.0, true, false);
    state.positions({0.0, 0.0}, &frame, at(260));
    frame.received_at = at(459);
    near(state.positions({0.0, 0.0}, &frame, at(459))[1], 0.0,
         "actual reset returns to center and requires fresh confirmation");
    frame.received_at = at(460);
    near(state.positions({0.0, 0.0}, &frame, at(480))[1], 0.325,
         "side region can reconfirm after actual reset");
}
// Each side region has one configured target: moving farther within a side
// cannot change its yaw or restore any interpolation from Y or joint limits.
void checkThreeRegionPlateaus()
{
    for (const auto& sample : std::array<std::array<double, 2>, 4>{{
             {0.24, 0.325}, {0.29, 0.325}, {-0.24, -0.325}, {-0.29, -0.325}}}) {
        auto state = controller();
        near(mapped(state, sample[0])[1], sample[1],
             "three-region follow remains constant within each side region");
    }
}
}  // namespace

int main()
{
    checkConfiguration();
    checkMappingAndCombination();
    checkSelection();
    checkHoldSlewAndInterruption();
    checkDiscreteRegionRetention();
    checkZoneJumpsAndCandidateChanges();
    checkZoneConfirmationLifecycle();
    checkThreeRegionPlateaus();
    return passed ? 0 : 1;
}
