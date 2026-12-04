#ifndef JOINT_FEEDBACK_POLICY_H
#define JOINT_FEEDBACK_POLICY_H

#include <string>

bool mayDropMissingUpperBodyFeedback(const std::string& joint_name);
bool mayDropNonfiniteUpperBodyFeedback(const std::string& joint_name);

#endif  // JOINT_FEEDBACK_POLICY_H
