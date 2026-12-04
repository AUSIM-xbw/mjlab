#include "piecewise_trajectory_decoder.h"

#include <cmath>
#include <limits>
#include <utility>

namespace mpc_controller {

bool decodePiecewiseTrajectory(
    const morphi_msgs::msg::NavPolyTraj& message,
    DecodedPiecewiseTrajectory& output,
    std::string& error) {
    constexpr size_t kRows = 2;
    constexpr size_t kColumns = 6;
    constexpr size_t kCoefficientsPerPiece = kRows * kColumns;

    if (!message.use_piecewise_minco) {
        error = "piecewise payload is not enabled";
        return false;
    }

    const size_t piece_count = message.piece_durations.size();
    if (piece_count == 0) {
        error = "piece_durations is empty";
        return false;
    }
    if (piece_count > std::numeric_limits<size_t>::max() / kCoefficientsPerPiece ||
        message.piece_coefficients.size() != piece_count * kCoefficientsPerPiece) {
        error = "piece coefficient count must equal 12 * duration count";
        return false;
    }

    DecodedPiecewiseTrajectory candidate;
    candidate.piece_times.resize(static_cast<Eigen::Index>(piece_count));
    candidate.coefficient_mats.reserve(piece_count);

    for (size_t piece_index = 0; piece_index < piece_count; ++piece_index) {
        const double duration = message.piece_durations[piece_index];
        if (!std::isfinite(duration) || duration <= 0.0) {
            error = "piece duration must be finite and positive";
            return false;
        }
        candidate.piece_times(static_cast<Eigen::Index>(piece_index)) = duration;

        Piece<5, 2>::CoefficientMat coefficients;
        for (size_t row = 0; row < kRows; ++row) {
            for (size_t column = 0; column < kColumns; ++column) {
                const size_t flat_index =
                    piece_index * kCoefficientsPerPiece + row * kColumns + column;
                const double value = message.piece_coefficients[flat_index];
                if (!std::isfinite(value)) {
                    error = "piece coefficient must be finite";
                    return false;
                }
                coefficients(static_cast<Eigen::Index>(row),
                             static_cast<Eigen::Index>(column)) = value;
            }
        }
        candidate.coefficient_mats.push_back(coefficients);
    }

    output = std::move(candidate);
    error.clear();
    return true;
}

}  // namespace mpc_controller
