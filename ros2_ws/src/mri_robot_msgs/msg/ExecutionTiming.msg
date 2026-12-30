# Timing of one execution of a stored plan.
#
# Every *_mono_raw_ns value is a reading of CLOCK_MONOTONIC_RAW in nanoseconds, taken in
# the bridge node. That clock is system-wide, so readings from different processes on the
# same machine can be compared. A value of 0 means "not recorded". Every duration is the
# difference of two such readings, in seconds.
#
# These are timings of a kinematic simulation on ros2_control mock hardware. They are not
# physical stopping times.

string plan_id

# Duration of the planned trajectory (its last time_from_start), seconds of ROS time.
float64 trajectory_duration_s

# When the trajectory was handed to MoveIt for execution, and when MoveIt reported the end.
int64 started_mono_raw_ns
int64 finished_mono_raw_ns
float64 duration_s

# Stop handling.
bool stop_requested
int64 stop_requested_mono_raw_ns
# When the trajectory execution action reported that it had terminated.
int64 stop_acknowledged_mono_raw_ns
# Stop requested to stop acknowledged.
float64 stop_latency_s
# When, after the acknowledgement, the joint states first showed the robot at rest, and
# the time from the stop request to that moment.
int64 motion_ceased_mono_raw_ns
float64 stop_to_rest_s

# Terminal status of the controller's FollowJointTrajectory goal as seen on its status
# topic (an action_msgs/GoalStatus value; 0 when not observed) and when it was seen.
int8 controller_goal_status
int64 controller_goal_terminal_mono_raw_ns
