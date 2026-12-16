#ifndef IK_SOLVER_IO_DESCRIPTION_H
#define IK_SOLVER_IO_DESCRIPTION_H

#include <vector>
#include <cstdint>
#include <memory>

namespace ik {

// Owned value snapshots returned by init. No model pointers or callable geometry
// escape the backend; consumers may retain these after reset or reinitialization.
struct AnalyticFeedbackGeometry;
struct SolverModelDescription {
    virtual ~SolverModelDescription() = default;
};

struct WaistIoDescription : SolverModelDescription {
    std::shared_ptr<const AnalyticFeedbackGeometry> feedback_geometry;
    bool lift = true;
    std::int64_t pose_trajectory_offset_ns = 0;
    std::vector<int> direction;
    std::vector<int> output_sign;
};

}  // namespace ik
#endif
