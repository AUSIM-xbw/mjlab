#include <gtest/gtest.h>

#include "traj_anal.h"
#include "rotation_reference_filter.h"

namespace
{
Piece<5, 2>::CoefficientMat makeCoeff(const double yaw_c0, const double s_c1)
{
    Piece<5, 2>::CoefficientMat coeff;
    coeff.setZero();
    // CoefficientMat columns are [c5, c4, c3, c2, c1, c0].
    coeff(0, 5) = yaw_c0;
    coeff(1, 4) = s_c1;
    return coeff;
}

Piece<5, 2>::CoefficientMat makeQuinticStep(const double yaw_start,
                                            const double yaw_delta,
                                            const double s_start,
                                            const double s_delta)
{
    Piece<5, 2>::CoefficientMat coeff;
    coeff.setZero();
    // q(t)=q0+d*(6t^5-15t^4+10t^3), t in [0,1].  It has zero velocity
    // and acceleration at both ends, exactly matching a neighbouring hold.
    coeff(0, 0) = 6.0 * yaw_delta;
    coeff(0, 1) = -15.0 * yaw_delta;
    coeff(0, 2) = 10.0 * yaw_delta;
    coeff(0, 5) = yaw_start;
    coeff(1, 0) = 6.0 * s_delta;
    coeff(1, 1) = -15.0 * s_delta;
    coeff(1, 2) = 10.0 * s_delta;
    coeff(1, 5) = s_start;
    return coeff;
}

Piece<5, 2>::CoefficientMat makeHold(const double yaw, const double s)
{
    Piece<5, 2>::CoefficientMat coeff;
    coeff.setZero();
    coeff(0, 5) = yaw;
    coeff(1, 5) = s;
    return coeff;
}
}

TEST(PiecewiseTrajAnal, PreservesPiecewisePolynomialWithoutResolvingMinco)
{
    Eigen::VectorXd durations(2);
    durations << 1.0, 2.0;
    std::vector<Piece<5, 2>::CoefficientMat> coeffs;
    coeffs.push_back(makeCoeff(0.2, 0.5));
    coeffs.push_back(makeCoeff(0.2, 0.25));

    TrajAnal analyser;
    analyser.setRes(0.1, 10.0);
    ASSERT_TRUE(analyser.setPiecewiseTrajectory(Eigen::Vector3d::Zero(), durations, coeffs));

    const Eigen::Vector2d v_first = analyser.getVstate(0.5);
    const Eigen::Vector2d v_second = analyser.getVstate(1.5);
    EXPECT_NEAR(v_first.x(), 0.0, 1e-12);
    EXPECT_NEAR(v_first.y(), 0.5, 1e-12);
    EXPECT_NEAR(v_second.x(), 0.0, 1e-12);
    EXPECT_NEAR(v_second.y(), 0.25, 1e-12);

    const Eigen::Vector3d pose = analyser.getPstate(1.5);
    // First piece moves 0.5 m; the second has moved 0.125 m at t=1.5.
    // getPstate() intentionally integrates the flat s trajectory with the
    // controller's fixed-resolution Simpson rule.  The polynomial itself is
    // checked exactly above through getVstate(); allow the expected numerical
    // integration error here rather than requiring an analytic integral.
    EXPECT_NEAR(pose.x(), 0.625 * std::cos(0.2), 1e-3);
    EXPECT_NEAR(pose.y(), 0.625 * std::sin(0.2), 1e-3);
    EXPECT_NEAR(pose.z(), 0.2, 1e-12);
}

TEST(PiecewiseTrajAnal, RejectsMalformedPiecewiseInput)
{
    TrajAnal analyser;
    analyser.setRes(0.1, 10.0);
    Eigen::VectorXd durations(1);
    durations << -1.0;
    std::vector<Piece<5, 2>::CoefficientMat> coeffs(1);
    coeffs.front().setZero();
    EXPECT_FALSE(analyser.setPiecewiseTrajectory(Eigen::Vector3d::Zero(), durations, coeffs));
}

TEST(PiecewiseTrajAnal, RestoresRotationSettlingHoldsWithoutMotion)
{
    // Same wire-level representation published by global planning for
    // [R1 | D1 | M | D2 | R2]. The two 0.5 s holds must remain strict after
    // the controller restores the piecewise coefficients.
    Eigen::VectorXd durations(5);
    durations << 1.0, 0.5, 1.0, 0.5, 1.0;
    std::vector<Piece<5, 2>::CoefficientMat> coeffs;
    coeffs.push_back(makeQuinticStep(0.0, 1.0, 0.0, 0.0));  // R1
    coeffs.push_back(makeHold(1.0, 0.0));                    // D1
    coeffs.push_back(makeQuinticStep(1.0, 0.0, 0.0, 1.0));  // M
    coeffs.push_back(makeHold(1.0, 1.0));                    // D2
    coeffs.push_back(makeQuinticStep(1.0, 0.5, 1.0, 0.0));  // R2

    TrajAnal analyser;
    analyser.setRes(0.01, 10.0);
    ASSERT_TRUE(analyser.setPiecewiseTrajectory(Eigen::Vector3d::Zero(), durations, coeffs));
    EXPECT_NEAR(analyser.get_traj_duration(), 4.0, 1e-12);

    for(const double t : {1.0, 1.25, 1.5, 2.5, 2.75, 3.0}){
        EXPECT_NEAR(analyser.getVstate(t).norm(), 0.0, 1e-12) << "t=" << t;
        EXPECT_NEAR(analyser.getAstate(t).norm(), 0.0, 1e-12) << "t=" << t;
    }

    const Eigen::Vector3d d1_begin = analyser.getPstate(1.0);
    const Eigen::Vector3d d1_middle = analyser.getPstate(1.25);
    const Eigen::Vector3d d1_end = analyser.getPstate(1.5);
    EXPECT_TRUE(d1_begin.isApprox(d1_middle, 1e-10));
    EXPECT_TRUE(d1_begin.isApprox(d1_end, 1e-10));
    EXPECT_NEAR(d1_middle.z(), 1.0, 1e-12);

    const Eigen::Vector3d d2_begin = analyser.getPstate(2.5);
    const Eigen::Vector3d d2_middle = analyser.getPstate(2.75);
    const Eigen::Vector3d d2_end = analyser.getPstate(3.0);
    EXPECT_TRUE(d2_begin.isApprox(d2_middle, 1e-10));
    EXPECT_TRUE(d2_begin.isApprox(d2_end, 1e-10));
    EXPECT_NEAR(d2_middle.z(), 1.0, 1e-12);

    EXPECT_GT(std::abs(analyser.getVstate(3.5).x()), 1e-3) << "R2 must start after D2";
    EXPECT_NEAR(analyser.getVstate(3.5).y(), 0.0, 1e-12);
}

TEST(PiecewiseTrajAnal, FiltersOnlyNewOutputsWhoseReferenceIsR2)
{
    // M + D2 + R2 share one MPC horizon.  Indexes 0/1 are historical delay
    // commands; only the newly solved R2-reference outputs must lose v.
    Eigen::MatrixXd output(2, 7);
    output << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
              0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7;
    const std::vector<bool> r2_mask{false, true, true, true, false};

    mpc_controller::filterRotationReferenceLinearVelocity(output, {}, r2_mask, 2);

    EXPECT_DOUBLE_EQ(output(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(output(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(output(0, 2), 3.0);
    EXPECT_DOUBLE_EQ(output(0, 3), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 4), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 5), 0.0);
    EXPECT_DOUBLE_EQ(output(0, 6), 7.0);
    for(int i = 0; i < output.cols(); ++i){
        EXPECT_DOUBLE_EQ(output(1, i), 0.1 * static_cast<double>(i + 1));
    }
}

// Regression for 0914_for_newnavigation_tsteer_1: mask indices describe new
// MPC outputs, so the delay buffer offset must be applied explicitly.
TEST(PiecewiseTrajAnal, RecordedR2EndBoundaryDoesNotLeakDelayedLinearVelocity)
{
    for(const int delay_num : {0, 1, 2, 4}){
      Eigen::MatrixXd output = Eigen::MatrixXd::Zero(2, 6 + delay_num);
      for(int i = 0; i < delay_num; ++i) output(0, i) = -0.0368;
      output(1, delay_num) = -0.30;
      const std::vector<bool> r2_mask{true, true, true, true, true, true};

      mpc_controller::filterRotationReferenceLinearVelocity(
          output, {}, r2_mask, delay_num);

      for(int i = 0; i < delay_num; ++i){
        EXPECT_DOUBLE_EQ(output(0, i), -0.0368);
      }
      for(int i = delay_num; i < output.cols(); ++i){
        EXPECT_DOUBLE_EQ(output(0, i), 0.0)
            << "delay_num=" << delay_num << " output=" << i;
      }
      EXPECT_NE(output(1, delay_num), 0.0)
        << "R2 angular command must not be filtered";
    }
}

TEST(PiecewiseTrajAnal, RotationFilterMapsMasksAcrossDelayOffsets)
{
    // Every column has a distinct value so an off-by-delay error is visible.
    for (const int delay_num : {0, 1, 2, 4, 7, 8}) {
      constexpr int kCols = 8;
      Eigen::MatrixXd output(2, kCols);
      for (int i = 0; i < kCols; ++i) {
        output(0, i) = 10.0 + i;
        output(1, i) = -20.0 - i;
      }
      const Eigen::MatrixXd original = output;

      // The masks describe only columns after delay_num.  Use different
      // lengths to verify that a missing R1 or R2 mask is treated as false.
      const std::vector<bool> r1_mask{false, true, false, true, true};
      const std::vector<bool> r2_mask{false, false, true};
      mpc_controller::filterRotationReferenceLinearVelocity(
          output, r1_mask, r2_mask, delay_num);

      for (int i = 0; i < kCols; ++i) {
        const bool in_new_horizon = i >= delay_num;
        const int mask_index = i - delay_num;
        const bool should_filter = in_new_horizon &&
            ((mask_index >= 0 && mask_index < static_cast<int>(r1_mask.size()) &&
              r1_mask[static_cast<size_t>(mask_index)]) ||
             (mask_index >= 0 && mask_index < static_cast<int>(r2_mask.size()) &&
              r2_mask[static_cast<size_t>(mask_index)]));
        EXPECT_DOUBLE_EQ(output(0, i), should_filter ? 0.0 : original(0, i))
            << "delay_num=" << delay_num << " column=" << i;
        EXPECT_DOUBLE_EQ(output(1, i), original(1, i))
            << "angular output changed at delay_num=" << delay_num
            << " column=" << i;
      }
    }
}

TEST(PiecewiseTrajAnal, R2FilterLeavesHistoryAndAngularCommandsUntouched)
{
    Eigen::MatrixXd output(2, 6);
    output.row(0) << -0.0368, -0.012, 0.25, 0.2, 0.1, 0.05;
    output.row(1) << -0.30, -0.29, -0.28, -0.27, -0.26, -0.25;
    const std::vector<bool> r2_mask{true, true, true, true};

    mpc_controller::filterRotationReferenceLinearVelocity(output, {}, r2_mask, 2);

    EXPECT_DOUBLE_EQ(output(0, 0), -0.0368);
    EXPECT_DOUBLE_EQ(output(0, 1), -0.012);
    for (int i = 2; i < output.cols(); ++i) {
      EXPECT_DOUBLE_EQ(output(0, i), 0.0);
    }
    for (int i = 0; i < output.cols(); ++i) {
      EXPECT_DOUBLE_EQ(output(1, i), -0.30 + 0.01 * i);
    }
}
