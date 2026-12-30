# One event from the MoveIt bridge node. Sequence numbers increase by one per event and
# restart when the node restarts (instance_id changes).

uint64 seq
string instance_id
builtin_interfaces/Time stamp
# CLOCK_MONOTONIC_RAW reading in nanoseconds when the event was created.
int64 mono_raw_ns

# STATE_CHANGED, PLAN_CREATED, PLAN_FAILED, PLANS_INVALIDATED, SCENE_APPLIED,
# EXECUTION_STARTED, EXECUTION_REFUSED, STOP_REQUESTED, STOP_ACKNOWLEDGED,
# EXECUTION_FINISHED, READINESS_CHANGED
string type

# Execution state after the event, and before it.
string state
string previous_state

string plan_id
string scene_revision
string error_code
string message

# Further details as a JSON object, or empty.
string data_json
