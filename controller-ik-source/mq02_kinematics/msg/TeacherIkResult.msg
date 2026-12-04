# The original /target_pose timestamp, before any IK trajectory offset.
std_msgs/Header header
# The reference sent to the teacher MPC when success is true.
builtin_interfaces/Time trajectory_stamp
bool success
bool left_success
bool right_success
string reason
