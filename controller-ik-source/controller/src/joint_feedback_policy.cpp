#include "joint_feedback_policy.h"

#include <algorithm>

#include "mpc_common.h"

bool mayDropMissingUpperBodyFeedback(const std::string& joint_name) {
    return joint_name.find("Head") != std::string::npos;
}

bool mayDropNonfiniteUpperBodyFeedback(const std::string& joint_name) {
    if (mayDropMissingUpperBodyFeedback(joint_name)) return true;
    return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), joint_name) !=
           kGripperJointNames.end();
}
