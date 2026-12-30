# Periodic status of the MoveIt bridge node.

builtin_interfaces/Time stamp
# CLOCK_MONOTONIC_RAW reading in nanoseconds when this status was assembled.
int64 mono_raw_ns
# Random identifier chosen when the bridge node started.
string instance_id

# True when the bridge can plan and execute: the mock backend is verified, move_group and
# the controllers are available, and the robot state is known.
bool ready
string[] not_ready_reasons

# Hardware backend identity, read from the loaded robot description and from the
# controller manager's hardware component list.
bool backend_verified
bool backend_check_complete
string backend_plugin
string backend_detail

bool move_group_ready
bool controllers_ready
string[] active_controllers

# Robot state. Positions in radians, velocities in radians per second.
bool robot_state_known
# Age of the joint state when this status was assembled, seconds; -1 when none was received.
float64 joint_state_age_s
# CLOCK_MONOTONIC_RAW reading in nanoseconds when the joint state was received; 0 when none.
int64 joint_state_mono_raw_ns
string[] joint_names
float64[] joint_positions
float64[] joint_velocities

# Poses are T_base_frame_from_<link>, metres.
string base_frame
string tip_frame
geometry_msgs/Pose tip_pose
string[] link_names
geometry_msgs/Pose[] link_poses

# One of PLANNING, READY, EXECUTING, STOPPING, STOPPED, SUCCEEDED, ABORTED, UNKNOWN.
string execution_state
string active_plan_id
string last_plan_id
string last_error_code
string last_message

bool scene_loaded
string scene_revision
string[] scene_object_ids

string[] stored_plan_ids
# Planner configurations that a planning request may name.
string[] planner_ids

# Sequence number of the most recent BridgeEvent.
uint64 event_seq

# Timing of the current or most recent execution.
ExecutionTiming timing
