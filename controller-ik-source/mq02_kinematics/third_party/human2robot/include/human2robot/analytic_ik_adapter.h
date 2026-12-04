#pragma once
#include "human2robot/retarget_types.h"

namespace human2robot {
class AnalyticIKAdapter {
public:
    AnalyticIKAdapter(Eigen::Matrix4d leftEE_T_analyticEE, Eigen::Matrix4d rightEE_T_analyticEE);
    // Right multiply each EE by its calibration; checked float conversion.
    AnalyticIKInput toInput(const RobotConstraints& constraints) const;
private:
    Eigen::Matrix4d leftEE_T_analyticEE_, rightEE_T_analyticEE_;
};
} // namespace human2robot
