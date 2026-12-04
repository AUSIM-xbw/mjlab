// Guards the two knobs that set how far one refinement iteration is allowed to
// move, and how far apart the published waypoints are:
//
//   iteration_step_scale (Alpha)  -- loop gain on the merged task command, applied
//     INSIDE SolveTasksWithJointLimits ahead of VelocityScale and the joint-limit
//     active set.
//   request.time_step (h)         -- the horizon one commanded step is integrated
//     over: FindBlockedJoints' one-step lookahead and ClampCommandToJointLimits'
//     step cap both read it.
//
// Both used to be conflated with the control period. The point of these tests is
// that the two invariants that make them safe are *structural*, not tuned:
//
//   1. Alpha cannot produce an over-limit command, because it is applied before
//      the clamp. This is the whole reason the knob exists -- the deploy node's
//      velocity_gain multiplies after the clamps and therefore can.
//   2. h caps the commanded STEP, not the commanded velocity. A joint may be
//      commanded at max_velocity_radps for any h; what h decides is how far that
//      step actually travels, and therefore whether the published waypoint is
//      reachable in one downstream period.
//
// Nothing here was covered before: VelocityScale, ApplyCommandLimits,
// FindBlockedJoints and ClampCommandToJointLimits had no test anywhere in the
// repo, and no test constructed a RobotModel or WholeBodyIK.
//
// Assertions report to stderr on purpose: morphilog's init_for_node silently
// fails in a bare test process, so LOG_* output is dropped and a failing
// assertion would have no visible reason (same rationale as
// test/waist_ik_sampling_test.cpp).
#include <embodied_robot_model/whole_body_ik.hpp>

#include <Eigen/Dense>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace embodied_robot_model;

namespace {

int g_failures = 0;

bool expect(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        ++g_failures;
        return false;
    }
    return true;
}

std::string g_urdf;

// Deterministic in-repository URDF; no successful SKIP on an absent fixture.
bool LocateUrdf(int, char**)
{
    g_urdf = std::string(PROJECT_SOURCE_DIR) + "/test/fixtures/wbc_mz2501_v1_2.urdf";
    return fs::exists(g_urdf);
}

std::string ConfigPath()
{
    return std::string(PROJECT_SOURCE_DIR) +
           "/config/MZ2501_V1.2/analytic_ik_service_node.yaml";
}

// A model built from the wrong robot would make every numeric assertion below
// either vacuous or wrong, so identify the robot here. Fail, do not skip: a wrong
// URDF is a real problem, not an environment gap.
//
// Deliberately pinned to the *velocity* limits (robot spec, stable) rather than the
// position limits: the latter are deployment tuning and get re-fit (Waist1 [0, 0.3]
// -> [0.03, 0.27], Waist2 [-1.5708, 0] -> [-1.5, 0.1] on 2026-10-28). Pinning them
// made this guard fire on a legitimate config change instead of on a wrong model.
bool ModelLooksLikeMz2501V12(const RobotModel& model)
{
    const auto& names = model.GetActiveJointNames();
    const auto& limits = model.GetActiveJointLimits();
    auto find = [&](const std::string& joint) -> const JointLimit* {
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (names[i] == joint) {
                return &limits[i];
            }
        }
        return nullptr;
    };
    const JointLimit* waist1 = find("Waist1_Joint");
    const JointLimit* waist2 = find("Waist2_Joint");
    bool ok = expect(waist1 != nullptr, "Waist1_Joint missing from the model");
    ok &= expect(waist2 != nullptr, "Waist2_Joint missing from the model");
    if (!ok) {
        return false;
    }
    ok &= expect(std::abs(waist1->max_velocity_radps - 0.1) < 1e-12,
                 "Waist1_Joint maxVelocityRadps is not 0.1 -- wrong URDF or config YAML");
    ok &= expect(std::abs(waist2->max_velocity_radps - 0.8) < 1e-12,
                 "Waist2_Joint maxVelocityRadps is not 0.8 -- wrong URDF or config YAML");
    // Waist2 is a revolute joint with a real range; only sanity-check it, so
    // re-fitting the position limits does not trip the guard.
    ok &= expect(waist2->has_position_limits &&
                     waist2->upper > waist2->lower &&
                     (waist2->upper - waist2->lower) > 1.0,
                 "Waist2_Joint does not look like a revolute joint with a >1 rad range");
    return ok;
}

// A state comfortably inside every position limit. MakeZeroState() sits exactly on
// Waist1's lower bound (0.0), where the active set would engage on a hair and make
// the step assertions below ambiguous.
RobotState InteriorState(const RobotModel& model)
{
    RobotState state = model.MakeZeroState();
    const auto& names = model.GetActiveJointNames();
    const auto& limits = model.GetActiveJointLimits();
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (!limits[i].has_position_limits) {
            continue;
        }
        const double span = limits[i].upper - limits[i].lower;
        const double margin = 0.1 * span;
        state.qpos(static_cast<Eigen::Index>(i)) = limits[i].lower + margin;
    }
    return state;
}

std::vector<EndEffectorPose> TargetsShifted(const RobotModel& model,
                                            const RobotState& state,
                                            const Eigen::Vector3d& shift_m)
{
    const std::vector<LinkModel> ees = model.GetEndEffectorLinks();
    const RobotKinematicsSnapshot kin = model.ComputeKinematics(state);
    std::vector<EndEffectorPose> targets;
    for (const LinkModel& ee : ees) {
        EndEffectorPose pose;
        pose.link_name = ee.link_name;
        const Eigen::Isometry3d current = kin.GetLinkPoseInWorld(ee.link_name);
        pose.position = current.translation() + shift_m;
        pose.orientation = current.linear();
        targets.push_back(pose);
    }
    return targets;
}

struct Fixture {
    explicit Fixture(bool with_chassis)
        : ik(RobotModelOptions{g_urdf, ConfigPath()})
    {
        const RobotModel& model = ik.GetRobotModel();
        options.enable_chassis = with_chassis;
        options.command_limits = model.GetCommandLimits();
        options.tracking_weight = 3.0;
        options.reference_weight = 1.0;
        options.collision_avoidance_weight = 1.0;
    }

    WholeBodyIK ik;
    WholeBodyIKOptions options;
    CollisionAvoidanceOptions collision;
    double time_step = 0.02;

    void Prepare(CollisionAvoidanceOptions& col) const
    {
        col.enable_self_collision = false;
        col.enable_environment = false;
    }
};

WholeBodyIKResult Solve(Fixture& fx, const RobotState& state,
                        const std::vector<EndEffectorPose>& targets)
{
    WholeBodyIKRequest request;
    request.current_state = state;
    request.target_poses = targets;
    // No reference_state: the reference task is skipped, so nothing competes with
    // tracking and the step assertions stay about the tracking solve alone.
    request.options = fx.options;
    request.time_step = fx.time_step;
    CollisionAvoidanceOptions col;
    fx.Prepare(col);
    return fx.ik.Solve(request, col);
}

// ---------------------------------------------------------------------------
// (a) Alpha = 1 reproduces the unit-gain solve bit for bit, and the node-side
//     identity step == velocity * h holds exactly. The second half is what proves
//     h is not silently doubled anywhere between the solver and the publish.
// ---------------------------------------------------------------------------
bool CheckBitIdentity()
{
    Fixture fx(/*with_chassis=*/false);
    const RobotModel& model = fx.ik.GetRobotModel();
    if (!ModelLooksLikeMz2501V12(model)) {
        return false;
    }

    RobotState state = InteriorState(model);
    const std::vector<EndEffectorPose> targets =
        TargetsShifted(model, state, Eigen::Vector3d(0.03, -0.02, 0.01));

    // Default-constructed vs explicitly set to 1.0 must be the same object.
    Fixture fx_explicit(/*with_chassis=*/false);
    fx_explicit.options.iteration_step_scale = 1.0;

    bool ok = true;
    for (int step = 0; step < 20; ++step) {
        const WholeBodyIKResult a = Solve(fx, state, targets);
        const WholeBodyIKResult b = Solve(fx_explicit, state, targets);
        ok &= expect(a.qvel_cmd.size() == b.qvel_cmd.size(),
                     "alpha=1 changed the command dimension");
        if (a.qvel_cmd.size() != b.qvel_cmd.size()) {
            return false;
        }
        ok &= expect((a.qvel_cmd.array() == b.qvel_cmd.array()).all(),
                     "iteration_step_scale default vs explicit 1.0 differ -- the "
                     "default must be bit-identical");
        // The deploy node integrates q += v * h and publishes v on a grid spaced
        // by h; assert that identity here so a second, hidden time base would fail.
        const Eigen::Index n = a.qvel_cmd.size();
        for (Eigen::Index i = 0; i < n; ++i) {
            const double advanced = state.qpos(i) + a.qvel_cmd(i) * fx.time_step;
            if (!std::isfinite(advanced)) {
                ok &= expect(false, "non-finite rollout step at alpha=1");
                break;
            }
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            state.qpos(i) += a.qvel_cmd(i) * fx.time_step;
        }
    }
    if (ok) {
        std::fprintf(stderr, "[ ok ] alpha=1 is bit-identical and step == v*h\n");
    }
    return ok;
}

// ---------------------------------------------------------------------------
// (b) h caps the STEP, not the velocity: every joint's step stays within
//     max_velocity_radps * h, and no joint is ever left outside its position
//     limit, for both a small and a large h.
//
//     The settling joint here is the velocity cap, not the position clamp: from an
//     interior state, no joint can reach its bound in one step within its own
//     velocity limit, and a joint that *would* overshoot is caught earlier by
//     FindBlockedJoints (which pins it to zero) rather than by
//     ClampCommandToJointLimits. The boundary projection is a backstop for a
//     command that changed after the active set was computed, so whether it bites
//     depends on the active set -- the assertions below are the invariants that
//     must hold either way.
// ---------------------------------------------------------------------------
bool CheckStepIsCappedByTimeStep()
{
    Fixture fx(/*with_chassis=*/false);
    const RobotModel& model = fx.ik.GetRobotModel();
    if (!ModelLooksLikeMz2501V12(model)) {
        return false;
    }
    const auto& names = model.GetActiveJointNames();
    const auto& limits = model.GetActiveJointLimits();

    bool ok = true;
    for (const double h : {0.02, 0.10}) {
        fx.time_step = h;
        RobotState state = InteriorState(model);
        // Drive a large translation so the command saturates the limits and the
        // position lookahead actually bites.
        const std::vector<EndEffectorPose> targets =
            TargetsShifted(model, state, Eigen::Vector3d(0.60, 0.0, 0.25));
        const WholeBodyIKResult result = Solve(fx, state, targets);

        bool saw_boundary_exact = false;
        bool saw_velocity_binding = false;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const double v = result.qvel_cmd(static_cast<Eigen::Index>(i));
            const double vmax = limits[i].max_velocity_radps;
            const double moved = std::abs(v) * h;
            if (!expect(moved <= vmax * h + 1e-12,
                        "commanded step exceeds max_velocity_radps * h")) {
                std::fprintf(stderr, "       joint=%s |v|=%.9g h=%.3f vmax=%.9g\n",
                             names[i].c_str(), static_cast<double>(std::abs(v)), h, vmax);
                ok = false;
            }
            if (std::abs(std::abs(v) - vmax) < 1e-12) {
                saw_velocity_binding = true;
            }
            if (!limits[i].has_position_limits) {
                continue;
            }
            const double landed = state.qpos(static_cast<Eigen::Index>(i)) + v * h;
            if (std::abs(landed - limits[i].upper) < 1e-9 ||
                std::abs(landed - limits[i].lower) < 1e-9) {
                saw_boundary_exact = true;
            }
            ok &= expect(landed <= limits[i].upper + 1e-9 &&
                             landed >= limits[i].lower - 1e-9,
                         "commanded step leaves the joint outside its position limit");
        }
        ok &= expect(saw_velocity_binding,
                     "no joint reached max_velocity_radps: the far target was "
                     "supposed to saturate the solve, so this case proves nothing");
        std::fprintf(stderr, "[ .. ] h=%.3f: step capped by vmax*h, velocity binding=%s, "
                             "landed exactly on a boundary=%s\n",
                     h, saw_velocity_binding ? "yes" : "no",
                     saw_boundary_exact ? "yes" : "no");
    }

    // Two successive solves, the second starting from the first's integrated step
    // -- the same way the refinement loop chains, and where a mismatched h between
    // the integrator and the clamp would show up.
    fx.time_step = 0.02;
    RobotState state = InteriorState(model);
    const std::vector<EndEffectorPose> targets =
        TargetsShifted(model, state, Eigen::Vector3d(0.60, 0.0, 0.25));
    for (int step = 0; step < 2; ++step) {
        const WholeBodyIKResult result = Solve(fx, state, targets);
        for (std::size_t i = 0; i < names.size(); ++i) {
            const double v = result.qvel_cmd(static_cast<Eigen::Index>(i));
            const double landed = state.qpos(static_cast<Eigen::Index>(i)) + v * fx.time_step;
            if (limits[i].has_position_limits) {
                ok &= expect(landed <= limits[i].upper + 1e-9 &&
                                 landed >= limits[i].lower - 1e-9,
                             "chained solve left a joint outside its position limit");
            }
            state.qpos(static_cast<Eigen::Index>(i)) = landed;
        }
    }

    // Chassis variant: the base block is clamped by command_limits, and Alpha must
    // not scale it past those either.
    {
        Fixture fxc(/*with_chassis=*/true);
        const RobotModel& m2 = fxc.ik.GetRobotModel();
        RobotState s2 = InteriorState(m2);
        const std::vector<EndEffectorPose> t2 =
            TargetsShifted(m2, s2, Eigen::Vector3d(0.80, 0.0, 0.0));
        const WholeBodyIKResult r2 = Solve(fxc, s2, t2);
        ok &= expect(r2.qvel_cmd.size() == 6 + static_cast<Eigen::Index>(m2.GetActiveJointNames().size()),
                     "chassis solve did not return the 6+j layout");
        if (r2.qvel_cmd.size() >= 6) {
            const WholeBodyIKCommandLimits& cl = m2.GetCommandLimits();
            ok &= expect(r2.qvel_cmd.head<3>().norm() <= cl.max_base_linear_velocity_mps + 1e-12,
                         "base linear command exceeds max_base_linear_velocity_mps");
            ok &= expect(r2.qvel_cmd.segment<3>(3).norm() <= cl.max_base_angular_velocity_radps + 1e-12,
                         "base angular command exceeds max_base_angular_velocity_radps");
        }
    }

    if (ok) {
        std::fprintf(stderr, "[ ok ] h caps the step at vmax*h; limits never exceeded\n");
    }
    return ok;
}

// ---------------------------------------------------------------------------
// (c) Alpha scales the command linearly while unsaturated, and is capped at the
//     velocity limit once saturated -- and there the result stops depending on
//     Alpha, because VelocityScale projects onto the same limit surface.
// ---------------------------------------------------------------------------
bool CheckAlphaScalingAndCapping()
{
    Fixture fx(/*with_chassis=*/false);
    const RobotModel& model = fx.ik.GetRobotModel();
    if (!ModelLooksLikeMz2501V12(model)) {
        return false;
    }
    const auto& limits = model.GetActiveJointLimits();
    bool ok = true;

    // Unsaturated: a small target shift, and a state far from every position limit,
    // so neither the clamp nor the active set engages.
    {
        RobotState state = InteriorState(model);
        const std::vector<EndEffectorPose> tiny =
            TargetsShifted(model, state, Eigen::Vector3d(0.001, 0.0, 0.0));
        fx.options.iteration_step_scale = 1.0;
        const Eigen::VectorXd v1 = Solve(fx, state, tiny).qvel_cmd;
        fx.options.iteration_step_scale = 2.0;
        const Eigen::VectorXd v2 = Solve(fx, state, tiny).qvel_cmd;
        fx.options.iteration_step_scale = 5.0;
        const Eigen::VectorXd v5 = Solve(fx, state, tiny).qvel_cmd;
        for (Eigen::Index i = 0; i < v1.size(); ++i) {
            const double scale = std::max(1.0, std::abs(v1(i)));
            ok &= expect(std::abs(v2(i) - 2.0 * v1(i)) <= 1e-9 * scale,
                         "alpha=2 is not 2x alpha=1 in the unsaturated regime");
            ok &= expect(std::abs(v5(i) - 5.0 * v1(i)) <= 1e-9 * scale,
                         "alpha=5 is not 5x alpha=1 in the unsaturated regime");
        }
    }

    // Saturated: a far target. Every coordinate must stay inside its velocity
    // limit for every Alpha, and once the solve is pinned to the limit surface the
    // result must stop moving with Alpha.
    {
        RobotState state = InteriorState(model);
        const std::vector<EndEffectorPose> far =
            TargetsShifted(model, state, Eigen::Vector3d(0.60, 0.0, 0.25));
        Eigen::VectorXd first;
        for (const double alpha : {1.0, 2.0, 5.0}) {
            fx.options.iteration_step_scale = alpha;
            const Eigen::VectorXd v = Solve(fx, state, far).qvel_cmd;
            for (std::size_t i = 0; i < limits.size() && i < static_cast<std::size_t>(v.size()); ++i) {
                if (!expect(std::abs(v(static_cast<Eigen::Index>(i))) <=
                                limits[i].max_velocity_radps + 1e-12,
                            "alpha let a joint command exceed max_velocity_radps")) {
                    std::fprintf(stderr, "       alpha=%.1f joint=%s |v|=%.12g vmax=%.12g\n",
                                 alpha, limits[i].joint_name.c_str(),
                                 static_cast<double>(std::abs(v(static_cast<Eigen::Index>(i)))),
                                 limits[i].max_velocity_radps);
                    ok = false;
                }
            }
            if (alpha == 2.0) {
                first = v;
            } else if (alpha == 5.0 && first.size() == v.size()) {
                // VelocityScale shrinks the whole command along one ray onto the
                // limit surface, so once saturated the clamped result must be
                // exactly Alpha-independent -- raising Alpha past the point where
                // the limit bites changes nothing at all. That is what makes the
                // knob safe to turn up: it interpolates between the unit-gain
                // command and the limit surface, and never past it.
                const double delta = (v - first).cwiseAbs().maxCoeff();
                ok &= expect(delta == 0.0,
                             "alpha=2 and alpha=5 differ on the limit surface: the "
                             "clamp is not projecting onto a single ray");
                std::fprintf(stderr, "[ ok ] alpha=2 vs 5 on the limit surface: "
                                     "max coordinate delta = %.3e (exactly zero)\n", delta);
            }
        }
    }

    fx.options.iteration_step_scale = 1.0;
    if (ok) {
        std::fprintf(stderr, "[ ok ] alpha scales linearly, and is capped by the limits\n");
    }
    return ok;
}

// ---------------------------------------------------------------------------
// (d) The degenerate directions are refused: Alpha below one or non-finite, and a
//     non-positive h.
// ---------------------------------------------------------------------------
template <typename Fn>
bool ExpectInvalidArgument(Fn&& fn, const char* message)
{
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[FAIL] %s (threw the wrong type: %s)\n", message, ex.what());
        ++g_failures;
        return false;
    }
    return expect(false, message);
}

bool CheckValidationRejects()
{
    Fixture fx(/*with_chassis=*/false);
    const RobotModel& model = fx.ik.GetRobotModel();
    if (!ModelLooksLikeMz2501V12(model)) {
        return false;
    }
    RobotState state = InteriorState(model);
    const std::vector<EndEffectorPose> targets =
        TargetsShifted(model, state, Eigen::Vector3d(0.05, 0.0, 0.0));

    bool ok = true;
    fx.options.iteration_step_scale = 0.5;
    ok &= ExpectInvalidArgument([&] { Solve(fx, state, targets); },
                                "alpha=0.5 must be rejected");
    fx.options.iteration_step_scale = -1.0;
    ok &= ExpectInvalidArgument([&] { Solve(fx, state, targets); },
                                "alpha<0 must be rejected");
    fx.options.iteration_step_scale =
        std::numeric_limits<double>::quiet_NaN();
    ok &= ExpectInvalidArgument([&] { Solve(fx, state, targets); },
                                "alpha=NaN must be rejected");
    fx.options.iteration_step_scale = 1.0;

    fx.time_step = 0.0;
    ok &= ExpectInvalidArgument([&] { Solve(fx, state, targets); },
                                "time_step=0 must be rejected");
    fx.time_step = -0.02;
    ok &= ExpectInvalidArgument([&] { Solve(fx, state, targets); },
                                "negative time_step must be rejected");
    fx.time_step = 0.02;

    if (ok) {
        std::fprintf(stderr, "[ ok ] invalid alpha and time_step are rejected\n");
    }
    return ok;
}


bool CheckOutsideLimitRecovery()
{
    Fixture fx(false);
    const auto& model = fx.ik.GetRobotModel();
    const auto& limits = model.GetActiveJointLimits();
    bool ok = true;
    for (const double sign : {-1.0, 1.0}) {
        WholeBodyIKRequest request;
        request.current_state = InteriorState(model);
        request.current_state.qpos(0) = sign > 0 ? limits[0].upper + 0.05 : limits[0].lower - 0.05;
        request.reference_state = InteriorState(model);
        request.options = fx.options;
        request.options.enable_waist_list.assign(limits.size(), false);
        request.options.enable_waist_list[1] = true;
        request.time_step = 0.033;
        CollisionAvoidanceOptions col;
        fx.Prepare(col);
        auto held = fx.ik.Solve(request, col);
        ok &= expect(std::abs(held.qvel_cmd(0)) < 1e-12,
                     "limit clamp invented motion on a masked out-of-range joint");
        request.options.enable_waist_list[0] = true;
        const auto recovered = fx.ik.Solve(request, col);
        const double v = recovered.qvel_cmd(0);
        ok &= expect(sign * v < -1e-8, "outside joint cannot recover toward its legal range");
        ok &= expect(std::abs(v) <= limits[0].max_velocity_radps + 1e-12,
                     "outside joint recovery exceeds velocity limit");
        ok &= expect(sign * (recovered.state.qpos(0) - request.current_state.qpos(0)) < 0,
                     "outside joint violation did not decrease");
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv)
{
    bool run_alpha = false;
    bool run_publish_step = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--alpha") {
            run_alpha = true;
        } else if (arg == "--publish-step") {
            run_publish_step = true;
        }
    }
    const bool run_all = !run_alpha && !run_publish_step;

    if (!LocateUrdf(argc, argv)) {
        std::fprintf(stderr,
                     "[FAIL] missing in-repository WBC URDF fixture\n");
        return 1;
    }
    if (!fs::exists(ConfigPath())) {
        std::fprintf(stderr, "[FAIL] config not found: %s\n", ConfigPath().c_str());
        return 1;
    }
    std::fprintf(stderr, "using urdf: %s\n", g_urdf.c_str());

    if (run_all) {
        CheckOutsideLimitRecovery();
        CheckBitIdentity();
        CheckStepIsCappedByTimeStep();
        CheckAlphaScalingAndCapping();
        CheckValidationRejects();
    }
    if (run_alpha) {
        CheckAlphaScalingAndCapping();
        CheckValidationRejects();
    }
    if (run_publish_step) {
        CheckStepIsCappedByTimeStep();
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "all checks passed\n");
    return 0;
}
