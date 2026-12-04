#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "piecewise_trajectory_decoder.h"
#include "traj_anal.h"

namespace {

Piece<5, 2>::CoefficientMat makeLinearPiece(
    const double yaw, const double path_velocity) {
    Piece<5, 2>::CoefficientMat coefficients;
    coefficients.setZero();
    coefficients(0, 5) = yaw;
    coefficients(1, 4) = path_velocity;
    return coefficients;
}

Piece<5, 2>::CoefficientMat makeQuinticStep(
    const double yaw_start, const double yaw_delta,
    const double path_start, const double path_delta) {
    Piece<5, 2>::CoefficientMat coefficients;
    coefficients.setZero();
    coefficients(0, 0) = 6.0 * yaw_delta;
    coefficients(0, 1) = -15.0 * yaw_delta;
    coefficients(0, 2) = 10.0 * yaw_delta;
    coefficients(0, 5) = yaw_start;
    coefficients(1, 0) = 6.0 * path_delta;
    coefficients(1, 1) = -15.0 * path_delta;
    coefficients(1, 2) = 10.0 * path_delta;
    coefficients(1, 5) = path_start;
    return coefficients;
}

Piece<5, 2>::CoefficientMat makeHold(const double yaw, const double path) {
    Piece<5, 2>::CoefficientMat coefficients;
    coefficients.setZero();
    coefficients(0, 5) = yaw;
    coefficients(1, 5) = path;
    return coefficients;
}

morphi_msgs::msg::NavPolyTraj makeWireMessage() {
    morphi_msgs::msg::NavPolyTraj message;
    message.use_piecewise_minco = true;
    message.piece_durations = {1.0, 2.0};
    message.piece_coefficients.resize(24);
    for (size_t index = 0; index < message.piece_coefficients.size(); ++index) {
        message.piece_coefficients[index] = static_cast<double>(index) * 0.125;
    }
    return message;
}

}  // namespace

TEST(PiecewiseTrajectoryDecoder, PreservesWireCoefficientLayout) {
    const auto message = makeWireMessage();
    mpc_controller::DecodedPiecewiseTrajectory decoded;
    std::string error;

    ASSERT_TRUE(mpc_controller::decodePiecewiseTrajectory(message, decoded, error)) << error;
    ASSERT_EQ(decoded.piece_times.size(), 2);
    ASSERT_EQ(decoded.coefficient_mats.size(), 2U);
    EXPECT_DOUBLE_EQ(decoded.piece_times(0), 1.0);
    EXPECT_DOUBLE_EQ(decoded.piece_times(1), 2.0);
    for (size_t piece = 0; piece < 2; ++piece) {
        for (size_t row = 0; row < 2; ++row) {
            for (size_t column = 0; column < 6; ++column) {
                const size_t flat = piece * 12 + row * 6 + column;
                EXPECT_DOUBLE_EQ(
                    decoded.coefficient_mats[piece](row, column),
                    message.piece_coefficients[flat]);
            }
        }
    }
}

TEST(PiecewiseTrajectoryDecoder, RejectsMalformedPayloadWithoutChangingOutput) {
    mpc_controller::DecodedPiecewiseTrajectory sentinel;
    sentinel.piece_times.resize(1);
    sentinel.piece_times(0) = 9.0;
    sentinel.coefficient_mats.push_back(makeHold(0.0, 0.0));
    std::string error;

    auto disabled = makeWireMessage();
    disabled.use_piecewise_minco = false;
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(disabled, sentinel, error));

    auto wrong_count = makeWireMessage();
    wrong_count.piece_coefficients.pop_back();
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(wrong_count, sentinel, error));

    auto empty = makeWireMessage();
    empty.piece_durations.clear();
    empty.piece_coefficients.clear();
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(empty, sentinel, error));

    auto bad_duration = makeWireMessage();
    bad_duration.piece_durations[0] = 0.0;
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(bad_duration, sentinel, error));

    bad_duration.piece_durations[0] =
        std::numeric_limits<double>::infinity();
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(bad_duration, sentinel, error));

    auto bad_coefficient = makeWireMessage();
    bad_coefficient.piece_coefficients[7] =
        std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(mpc_controller::decodePiecewiseTrajectory(bad_coefficient, sentinel, error));

    ASSERT_EQ(sentinel.piece_times.size(), 1);
    EXPECT_DOUBLE_EQ(sentinel.piece_times(0), 9.0);
    ASSERT_EQ(sentinel.coefficient_mats.size(), 1U);
}

TEST(PiecewiseTrajAnal, PreservesPolynomialWithoutResolvingMinco) {
    Eigen::VectorXd durations(2);
    durations << 1.0, 2.0;
    const std::vector<Piece<5, 2>::CoefficientMat> coefficients = {
        makeLinearPiece(0.2, 0.5), makeLinearPiece(0.2, 0.25)};

    TrajAnal trajectory;
    trajectory.setRes(0.1, 10.0);
    ASSERT_TRUE(trajectory.setPiecewiseTrajectory(
        Eigen::Vector3d::Zero(), durations, coefficients));

    const Eigen::Vector2d first_velocity = trajectory.getVstate(0.5);
    const Eigen::Vector2d second_velocity = trajectory.getVstate(1.5);
    EXPECT_NEAR(first_velocity.x(), 0.0, 1e-12);
    EXPECT_NEAR(first_velocity.y(), 0.5, 1e-12);
    EXPECT_NEAR(second_velocity.x(), 0.0, 1e-12);
    EXPECT_NEAR(second_velocity.y(), 0.25, 1e-12);

    const Eigen::Vector3d pose = trajectory.getPstate(1.5);
    EXPECT_NEAR(pose.x(), 0.625 * std::cos(0.2), 1e-3);
    EXPECT_NEAR(pose.y(), 0.625 * std::sin(0.2), 1e-3);
    EXPECT_NEAR(pose.z(), 0.2, 1e-12);
}

TEST(PiecewiseTrajAnal, RejectsReplacementWithoutCorruptingAcceptedTrajectory) {
    Eigen::VectorXd valid_durations(1);
    valid_durations << 1.0;
    const std::vector<Piece<5, 2>::CoefficientMat> valid_coefficients = {
        makeLinearPiece(0.1, 0.4)};

    TrajAnal trajectory;
    trajectory.setRes(0.1, 10.0);
    ASSERT_TRUE(trajectory.setPiecewiseTrajectory(
        Eigen::Vector3d::Zero(), valid_durations, valid_coefficients));
    const auto before = trajectory.getVstate(0.5);

    Eigen::VectorXd invalid_durations(1);
    invalid_durations << -1.0;
    EXPECT_FALSE(trajectory.setPiecewiseTrajectory(
        Eigen::Vector3d::Zero(), invalid_durations, valid_coefficients));
    EXPECT_TRUE(trajectory.getVstate(0.5).isApprox(before, 1e-12));
    EXPECT_NEAR(trajectory.get_traj_duration(), 1.0, 1e-12);
}

TEST(PiecewiseTrajAnal, RestoresRotationSettlingHoldsWithoutMotion) {
    Eigen::VectorXd durations(5);
    durations << 1.0, 0.5, 1.0, 0.5, 1.0;
    const std::vector<Piece<5, 2>::CoefficientMat> coefficients = {
        makeQuinticStep(0.0, 1.0, 0.0, 0.0),
        makeHold(1.0, 0.0),
        makeQuinticStep(1.0, 0.0, 0.0, 1.0),
        makeHold(1.0, 1.0),
        makeQuinticStep(1.0, 0.5, 1.0, 0.0)};

    TrajAnal trajectory;
    trajectory.setRes(0.01, 10.0);
    ASSERT_TRUE(trajectory.setPiecewiseTrajectory(
        Eigen::Vector3d::Zero(), durations, coefficients));
    EXPECT_NEAR(trajectory.get_traj_duration(), 4.0, 1e-12);

    for (const double time : {1.0, 1.25, 1.5, 2.5, 2.75, 3.0}) {
        EXPECT_NEAR(trajectory.getVstate(time).norm(), 0.0, 1e-12) << time;
        EXPECT_NEAR(trajectory.getAstate(time).norm(), 0.0, 1e-12) << time;
    }
    EXPECT_TRUE(trajectory.getPstate(1.0).isApprox(trajectory.getPstate(1.5), 1e-10));
    EXPECT_TRUE(trajectory.getPstate(2.5).isApprox(trajectory.getPstate(3.0), 1e-10));
    EXPECT_GT(std::abs(trajectory.getVstate(3.5).x()), 1e-3);
    EXPECT_NEAR(trajectory.getVstate(3.5).y(), 0.0, 1e-12);
}
