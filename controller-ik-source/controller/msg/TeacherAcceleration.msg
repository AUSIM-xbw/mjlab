# Header carries the ROS timestamp of the MPC control decision.
std_msgs/Header header
uint64 epoch
uint64 sequence
builtin_interfaces/Time decision_stamp

uint8 INVALID=0
uint8 TRACKING=1
uint8 HOLD=2
uint8 BRAKING=3
uint8 REUSED=4

# All arrays follow joint_names. Only acceleration-controlled joints are listed.
string[] joint_names
float64[] acceleration
uint8[] status
builtin_interfaces/Time[] feedback_stamp
int64[] reference_time_ns
int64[] integration_start_ns
int64[] integration_period_ns
float64[] position_start
float64[] velocity_start
float64[] previous_acceleration
