# Robot stack

The robot side of CortexNav is a UR5e with a pointer tool, simulated on ros2_control mock
hardware, planned and moved by MoveIt 2, and reached by the rest of the system through a
small HTTP interface on the loopback address. This page describes how it works, how to
build, start, stop and test it, and what its measurements do and do not mean.

It is a research simulator. Nothing here connects to a physical robot, and nothing here
says how a physical robot would behave.

## What runs

![A planned approach in RViz: a trail of arm positions above the phantom, with the table and the camera post](images/robot-plan.png)

`scripts/robot_up.sh` starts one launch file,
`ros2_ws/src/mri_robot_bringup/launch/robot.launch.py`, which starts these processes:

| Process | Package | Role |
|---|---|---|
| `raw_clock_publisher` | `mri_robot_bridge` | Publishes ROS time on `/clock` (see [ROS time](#ros-time)) |
| `ros2_control_node` | `controller_manager` | Loads the mock hardware and runs the controllers at 250 Hz |
| `joint_state_broadcaster`, `joint_trajectory_controller` | `ros2_controllers` | Joint states out, trajectories in |
| `robot_state_publisher` | `robot_state_publisher` | TF from the joint states |
| `move_group` | `moveit_ros_move_group` | Planning scene, OMPL planning, trajectory execution |
| `bridge_node` | `mri_robot_bridge` | C++ node using `MoveGroupInterface` and move_group's planning scene services |
| `http_adapter` | `mri_robot_bridge` | Python `rclpy` node serving HTTP on `127.0.0.1:8766` |
| `rviz2` (optional) | `rviz2` | Robot, planning scene, planned path, pointer ray |

The four packages:

- `mri_robot_description`: the robot description (`urdf/cortexnav_ur5e.urdf.xacro`), the
  pointer tool and its calibration file, the SRDF, and the MoveIt and controller
  configuration.
- `mri_robot_msgs`: the services, action and messages between the adapter and the bridge
  node (`PlanToPose`, `ExecutePlan`, `StopMotion`, `SetScene`, `GetState`, `BridgeStatus`,
  `BridgeEvent`, `ExecutionTiming`, `SceneObject`).
- `mri_robot_bridge`: the bridge node, the HTTP adapter, the clock publisher and the
  collision pair survey tool.
- `mri_robot_bringup`: the launch file, the bridge parameters and the RViz configuration.

Every planning and motion result comes from MoveIt. The adapter validates requests and
translates them; it does no kinematics, interpolation or planning of its own.

### The robot description

`cortexnav_ur5e.urdf.xacro` instantiates the UR5e through the `ur_robot` macro of
`ur_description`; no mesh or kinematic value is copied. The pointer tool
(`urdf/pointer_tool.xacro`) is a rigid body on `tool0` with collision geometry, built from
`config/pointer_tool.yaml`. That file is the versioned calibration record
(`pointer-tool-nominal`, version 1.0.0): `T_tool0_from_pointer_tip` is a translation of
0.12 m along `tool0 +z` with no rotation, and the pointing axis is `pointer_tip +z`.
`GET /v1/robot_model` returns the file's content and whether the loaded URDF agrees with it.

The default workcell is the table from `docs/architecture.md`, a 1.6 x 1.2 x 0.05 m box
whose top is the plane z = 0 of `base_link`. It has one description, the workcell manifest
`fixtures/manifests/workcell_default.json` that the navigation core also reads. The build
installs that file with `mri_robot_description`, and the launch file turns its table and
fixed obstacles into the scene the bridge applies at start
(`mri_robot_bridge/default_scene.py`). The revision of that scene is
`builtin-<workcell id>-r<workcell revision>`, at present `builtin-workcell-default-r2`. The
phantom, the marker plate and the camera are not part of it; they arrive at run time
through `PUT /v1/scene`.

The home configuration is `[0, -1.5708, 1.5708, -1.5708, -1.5708, 0]` rad
(`config/initial_positions.yaml`); the stack always starts there, with the pointer above
the table and pointing down.

### Planning

A plan request names a pose of `pointer_tip` in `base_link`. The bridge node:

1. takes the current joint state as the start state;
2. asks MoveIt for collision-aware inverse kinematics of the pose, seeded at the start
   state (`/compute_ik`);
3. if that gives a configuration, plans to it as a joint goal (`goal_strategy`
   `seeded_ik_joint_goal`); otherwise plans to the pose itself (`pose_constraint_goal`),
   which lets the planner sample other configurations;
4. on success, computes where the last trajectory point puts `pointer_tip` and refuses the
   plan if that is outside the requested tolerances (`failure_stage` `verification`);
5. stores the plan with its id, start state and scene revision.

A failure is MoveIt's failure. The response carries MoveIt's error code by name
(`GOAL_STATE_INVALID`, `PLANNING_FAILED`, ...) and a plain explanation assembled from
further questions to MoveIt: inverse kinematics without collision checking tells
"out of reach" from "reachable only in collision", and the state validity service names
the bodies in contact. The target is never moved into range and collision checking is
never relaxed.

Planning parameters are request fields with these defaults
(`mri_robot_bringup/config/bridge.yaml`), echoed in every response:

| Field | Default | Range |
|---|---|---|
| `planner_id` | `RRTConnectkConfigDefault` | one of `planner_ids` in the health document |
| `planning_time_s` | 2.0 | 0.05 to 60 |
| `planning_attempts` | 1 | 1 to 32 |
| `velocity_scaling` | 0.2 | 0.001 to 1 |
| `acceleration_scaling` | 0.2 | 0.001 to 1 |
| `position_tolerance_m` | 0.0001 | 0.00001 to 0.01 |
| `orientation_tolerance_rad` | 0.001 | 0.0001 to 0.1 |

What is repeatable and what is not:

- The goal configuration is repeatable. Inverse kinematics is seeded at the start state,
  and planning joint limits of +/-180 degrees leave one winding per joint. The tests send
  the same request three times and find the final joint values within 5e-6 rad of each
  other (the planner may end anywhere inside its joint goal tolerance of 1e-6 rad).
- The path is not guaranteed to repeat. OMPL's planners are randomised and MoveIt on
  Humble offers no request field for their seed. In open space RRTConnect joins start and
  goal directly and the result is the same straight joint-space motion each time; around
  obstacles two runs can return different paths.
- Timing values vary from run to run.

### Execution and stopping

`POST /v1/plans/{plan_id}/execute` starts the `ExecutePlan` action of the bridge node and
answers as soon as the execution has started or been refused. Before starting, the bridge
compares the current joints with the plan's start state (tolerance 0.005 rad) and the
current scene revision with the plan's. A difference refuses the plan with
`PLAN_INVALIDATED`. One execution runs at a time.

Execution states: `UNKNOWN` (not ready yet), `READY`, `PLANNING`, `EXECUTING`, then
`SUCCEEDED` or `ABORTED`; after a stop request `STOPPING`, then `STOPPED`.

- `SUCCEEDED` requires MoveIt to report success and the joint states to show the robot
  within 0.005 rad of the last trajectory point.
- `POST /v1/stop` sets `STOPPING` at once and asks MoveIt to stop. `STOPPED` is set only
  after the trajectory execution action has acknowledged its end and two successive joint
  states show the robot at rest. If the robot were still moving 2 s after the
  acknowledgement, the state would be `ABORTED`.
- A planning failure leaves the state at `READY`; `execution.last_error_code` and
  `last_message` say what failed, until the next action that succeeds.

### The collision scene

`PUT /v1/scene` replaces the whole scene: boxes, cylinders, spheres and triangle meshes,
each with an id and a pose `T_base_link_from_<id>`. The caller's `scene_revision` label is
stored, reported in the state and tied to every plan; changing it invalidates the stored
plans. The same revision with the same content changes nothing; the same revision with
different content is refused.

`allowed_base_contact: true` marks the surface the robot is mounted on. It records contact
between that object and the links fixed to the world (`base_link_inertia`) as allowed, and
no other contact. Measured with MoveIt's state validity service: the nominal table without
the flag makes the whole robot "in collision" (`base_link_inertia` and `table`, which touch
at z = 0); with the flag the state is valid; a pose that puts the pointer into the table is
refused in both cases. Planning tests the links that the planning group moves. The fixed
base is not among them, so the flag does not relax anything that planning checks.

The navigation core builds the scene with `mri_robot_core.workcell.build_collision_scene`
and sends `CollisionScene.to_bridge()` as the request body, unchanged. Its `scene_revision`
is the core's revision number written as text, derived from the content, so the rule above
(same revision, same content) holds by construction. The core's scene has six objects:
`table`, `phantom_body` (a mesh), `phantom_base_plate`, `phantom_marker_board`,
`camera_body` and `camera_mount`. `docs/navigation.md` says where the last three come from.

## HTTP interface

The complete contract is `interfaces/robot_bridge_v1.yaml` (OpenAPI 3.1) with a schema and
recorded examples for every request, response and error. The tests check the running
adapter against it. In brief:

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | Readiness, and the hardware backend that is loaded |
| `GET /v1/state` | Joints, `T_base_link_from_<link>` for every link, execution state and timing, scene revision |
| `GET /v1/robot_model` | Links, absolute mesh paths with `T_link_from_mesh`, joints, tool calibration, home |
| `PUT /v1/scene` | Replace the collision scene |
| `POST /v1/plans` | Plan to a pose of `pointer_tip` and store the plan |
| `POST /v1/plans/{plan_id}/execute` | Start executing a stored plan |
| `POST /v1/stop` | Stop the running execution |
| `GET /v1/events?after=&timeout_s=` | Events after a sequence number, with a long-poll |

Poses are 4x4 row-major matrices `T_<parent_frame>_from_<child_frame>` for column vectors,
in metres, each with its `parent_frame` and `child_frame`. Trajectories carry joint names
and points with positions, velocities, accelerations and `time_from_start`.

Errors have one shape: `{"error": {"code", "message", "affected", "recoverable",
"action"}}`.

| Code | Status | Meaning |
|---|---|---|
| `INVALID_INPUT` | 400 | A field is missing, unknown, of the wrong type, not finite, out of range, or a pose is not rigid |
| `NOT_FOUND` | 404 | Unknown path |
| `METHOD_NOT_ALLOWED` | 405 | The path does not support the method |
| `PAYLOAD_TOO_LARGE` | 413 | Body above 64 MiB |
| `ROBOT_NOT_READY` | 503 | The stack is not ready, or the hardware backend is not verified as mock |
| `BRIDGE_UNAVAILABLE` | 503 | The bridge node does not answer |
| `ROBOT_BUSY` | 409 | Planning, executing or stopping is under way |
| `SCENE_REVISION_MISMATCH` | 409 | The plan request named a scene revision that is not in force |
| `SCENE_REJECTED` | 502 | MoveIt did not confirm a scene update |
| `TARGET_UNREACHABLE` | 422 | MoveIt found no valid motion to the pose |
| `PLAN_NOT_FOUND` | 404 | No stored plan has the id |
| `PLAN_INVALIDATED` | 409 | The robot or the scene changed since the plan was made |
| `EXECUTION_FAILED` | 500 | An execution could not be carried out |
| `INTERNAL_ERROR` | 500 | Unexpected failure in the adapter |

The adapter binds to `127.0.0.1` only; the address is a constant, not a setting.

## Mock hardware only

The stack must never drive anything but the mock hardware. Four things enforce it.

1. The description cannot say otherwise. `ur_robot` is called with
   `generate_ros2_control_tag="false"`, and the only `ros2_control` block comes from
   `urdf/mock_ros2_control.xacro`, where the plugin `mock_components/GenericSystem` is a
   literal. No xacro or launch argument selects hardware, an address or a driver.
2. The launch file checks the processed description before it starts anything
   (`assert_mock_hardware`) and refuses to launch if any `ros2_control` block names another
   plugin or none.
3. The bridge node reads what was actually loaded: the `robot_description` parameter of
   the controller manager and the controller manager's list of hardware components. It
   reports ready only if both name the mock plugin and nothing else. A violation is
   latched until the node is restarted.
4. The HTTP adapter makes the same check independently. Until it has verified the backend,
   `GET /v1/health` reports `ready: false` with the reason, and scene, plan and execute
   requests are refused with `ROBOT_NOT_READY` (`affected: hardware_backend`).

The adapter keeps serving `GET /v1/health` in that situation so that the refusal can be
read; `scripts/robot_up.sh` waits for `ready` and fails with the reason if it does not come.

The tests prove points 2 and 4 with an altered description that names
`ur_robot_driver/URPositionHardwareInterface`: a second adapter pointed at it never becomes
ready and refuses every request, and the launch file's check rejects it. The altered
description is only ever held as text; nothing loads it.

## Build, start, stop, test

Requirements: Ubuntu 22.04 with ROS 2 Humble, MoveIt 2, `ros2_control`, `ros2_controllers`,
`ur_description`, `rmw_cyclonedds_cpp` and `xacro` from the ROS apt repository;
`xvfb`, `xdotool` and `imagemagick` for screenshots. `docker/robot/Dockerfile` lists the
exact packages and versions. The scripts read `CORTEXNAV_ROS_PREFIX` (build output) and
`CORTEXNAV_HOME` (run-time state) from the environment or from `.env.local`.

```bash
scripts/robot_build.sh              # colcon build, Release; --clean starts from scratch
scripts/robot/unit_tests.sh         # C++ unit tests of the bridge support library
python -m pytest tests/unit/robot_adapter -q   # the adapter's Python modules, without ROS

scripts/robot_up.sh                 # start on ROS domain 77, wait for readiness
scripts/robot_up.sh --rviz          # the same, with RViz on the current display
scripts/robot_up.sh --headless-display   # RViz on a private Xvfb display
scripts/robot_capture_rviz.sh out.png    # screenshot of that RViz window
scripts/robot_down.sh               # stop what robot_up started

python -m pytest tests/robot -q     # in the project's Python environment
```

- Build output goes to `$CORTEXNAV_ROS_PREFIX/{build,install,log}`, never into the
  source tree. ROS uses the system Python; the build script leaves any active virtual
  environment first.
- `robot_up.sh` records the process group, its start time, the domain, port, display and
  log file in `$CORTEXNAV_HOME/run/robot_stack.env`, and writes the log to
  `$CORTEXNAV_HOME/logs/robot_stack_<time>.log`. It refuses to start while its previous
  instance is running (exit code 3) or while the port is taken. Options: `--domain N`,
  `--port N`, `--timeout S`.
- `robot_down.sh` signals exactly the recorded process group (SIGINT, then SIGTERM, then
  SIGKILL, each only if needed) after checking that the group leader is the process it
  recorded. It does not look for ROS processes by name.
- Every process runs with `ROS_LOCALHOST_ONLY=1`. Domain 77 is for interactive use, 78 for
  the tests.

### Tests

`tests/robot` drives the real stack through HTTP; nothing in ROS is replaced. A session
fixture starts the stack on domain 78 and stops it afterwards, or reuses a ready stack that
is already on domain 78. The tests use only the Python standard library, NumPy, and for the
interface document PyYAML, `jsonschema` and `openapi-spec-validator`.

- `test_health_and_model.py`: mock backend reported, state known, model and tool
  calibration consistent.
- `test_scene.py`: table, box and mesh; revision stored and reported; invalid scenes.
- `test_reachable_poses.py`: five poses at the standoff distance above the phantom, straight
  down and oblique, aimed at a target inside it. Each is planned, executed, and the tip is
  checked within 1 mm and 1 degree by forward kinematics computed in the test from the
  URDF text and the reported joint angles (`urdf_fk.py`, NumPy only); the pose the bridge
  reports is cross-checked against the same computation.
- `test_refused_goals.py`: beyond reach, inside the table, inside the phantom mesh, an
  approach blocked by an obstacle, non-rigid and non-finite poses. Each returns a
  structured failure, the robot does not move and nothing is reported as succeeded.
- `test_execution_control.py`: stop in the middle of a long motion (`STOPPING` then
  `STOPPED`, joints at rest before the end of the trajectory), stale plans after a scene
  change and after the robot moved, unknown plan id, second execute while one runs.
- `test_backend_identity.py`: the mock-hardware checks described above.
- `test_http_contract.py`: paths, methods, malformed bodies, field validation, events.
- `test_openapi_contract.py`: the interface document is valid, its examples satisfy its
  schemas, and live responses satisfy the documented schema for their operation and status.
- `test_core_scene.py`: the navigation core's collision scene is sent exactly as the core
  writes it. The bridge reports the core's revision and the six object ids, the same body
  again changes nothing, and a goal inside the marker plate, the camera post or the phantom
  is refused with that object named.
- `test_core_approaches.py`: eight approach poses computed by the core (three phantom
  targets with the default direction rule, five chosen directions) are planned and executed
  with the marker plate and the camera in the scene, and all 24 targets of the phantom
  design are planned with the default rule. Endpoint and pointing error are measured with
  `robot_measurement.py`.
- `test_planner_scenarios.py`: the four cases of the workcell manifest that the planner
  must refuse (`target-beyond-reach`, `phantom-outside-workspace`, `approach-blocked`,
  `standoff-inside-table`), built by `build_scenario` and marked `failure_scenario`. Each
  returns `TARGET_UNREACHABLE` with the reason, and the robot does not move.
- `test_robot_measurement.py`: the measurement helper on a two-joint arm with hand-derived
  answers, and against the core's own error definitions. It needs no stack.

`tests/unit/robot_adapter` needs neither ROS nor a running stack. It loads the adapter's
Python package from the source tree and covers request validation (malformed bodies,
non-finite numbers, unknown members, millimetres where metres are expected), the body
length limit, the error envelope, the rigid-transform helpers, the start-up scene, the
hardware identity check and the robot model document. It also holds the core's
`to_bridge()` output against the request schema of the interface document and against the
adapter's own validator, and checks that every member of every schema in the interface
document is a schema keyword.

### Measuring an executed plan

`tests/robot/robot_measurement.py` is importable by anything that has `tests/robot` on its
`sys.path`:

```python
measure_execution(plan, final_state, kinematics, target_base_link_m) -> ExecutionMeasurement
```

`plan` is the body of a successful `POST /v1/plans` reply, `final_state` the body of
`GET /v1/state` read after the execution ended, `kinematics` a `urdf_fk.UrdfKinematics` of
the description the stack loaded, and `target_base_link_m` the internal target in
`base_link`. The achieved tip pose is computed from the reported joint angles alone. The
result holds `tcp_translation_error_m`, `tcp_rotation_error_rad`, `pointing_error_m`,
`final_joint_error_rad` (reported joints against the last trajectory point),
`bridge_vs_fk_translation_m` and `bridge_vs_fk_rotation_rad` (the pose the bridge reports
against forward kinematics) and the achieved `T_base_link_from_pointer_tip`. The error
definitions are the ones in `docs/navigation.md`.

Each test appends a row to a results file: plan outcome, endpoint position and orientation
error, pointing error, planning time, execution duration, stop timing. `CORTEXNAV_ROBOT_RESULTS` names the
file (`.csv` gives CSV, anything else JSON Lines); the default is
`$CORTEXNAV_HOME/results/robot_test_results.jsonl`.

## Clocks and measured timings

### Measurements

Every time and duration the stack reports is taken with `CLOCK_MONOTONIC_RAW`. Fields
ending in `_mono_raw_ns` are readings of that clock in nanoseconds; they are comparable
with readings of the same clock in any other process on the machine, which is how a client
computes ages. The one exception is named for what it is: `moveit_planning_time_s` is the
planning time MoveIt reports, measured by MoveIt.

### ROS time

Trajectory execution follows ROS time: the trajectory controller samples the trajectory at
"now". ROS time is normally the wall clock. On the development machine (WSL 2) the wall
clock runs slow and is stepped forward to catch up; steps of 2.1 s and 2.8 s were measured
within 75 s. A step in the middle of a trajectory made the simulated robot jump along it,
and the controller then aborted the goal: MoveIt reported `CONTROL_FAILED` and the
controller logged that the goal time tolerance was exceeded by 2.3 s. This made one
execution of a test run fail.

The nodes of the stack therefore run with `use_sim_time` and take ROS time from
`raw_clock_publisher`, which publishes `/clock` at 500 Hz as

    ROS time = wall clock when the stack started + CLOCK_MONOTONIC_RAW elapsed since then

ROS time then never steps and advances at the hardware rate. Consequences:

- A trajectory with a nominal duration of 1.7 s takes about 1.7 s of real time (measured
  values below). Without the clock publisher it would follow the machine's wall clock,
  slow rate and steps included.
- `ros_time_s` in responses is this stack's ROS time. It drifts away from the wall clock
  of a machine whose wall clock is not steady. Use it to read the stack's log, and
  `mono_raw_ns` for everything else.
- ROS time has a resolution of 2 ms, and the controllers run at 250 Hz.
- The HTTP adapter does not subscribe to `/clock`; it measures with the raw clock only.

### Measured values

Measured on the development machine (WSL 2, Ubuntu 22.04, no RViz running) through the
HTTP interface, with the table and the phantom mesh (624 triangles) in the scene and the
default planning parameters.

Planning, 15 requests to five poses above the phantom:

| Quantity | Min | Median | Max |
|---|---|---|---|
| `planning_duration_s` (whole request in the bridge) | 0.013 s | 0.022 s | 0.035 s |
| `moveit_planning_time_s` (MoveIt's own figure) | 0.006 s | 0.015 s | 0.027 s |
| `POST /v1/plans` round trip seen by the client | 0.018 s | 0.027 s | 0.040 s |

Execution of the same 15 plans, nominal trajectory durations 1.02 s to 1.74 s:

| Quantity | Min | Median | Max |
|---|---|---|---|
| Execution duration minus nominal duration | 0.011 s | 0.020 s | 0.032 s |
| Execution duration over nominal duration | 1.006 | 1.014 | 1.023 |

Stopping, 10 executions of slow trajectories (3.8 s to 14.0 s nominal), stopped 1.1 s to
4.7 s after their start:

| Quantity | Min | Median | Max |
|---|---|---|---|
| `stop_latency_s`: stop requested to stop acknowledged | 0.002 s | 0.016 s | 0.022 s |
| `stop_to_rest_s`: stop requested to joints at rest | 0.012 s | 0.023 s | 0.029 s |

These stop times are not physical stop times. They measure how long the software chain
takes: the stop request reaching MoveIt, MoveIt cancelling the controller's goal, the
controller acknowledging, and the mock hardware, which has no mass, reporting zero
velocity in its next cycles. A physical robot decelerates over a distance and a time that
depend on its speed, payload and safety configuration, none of which is simulated here.

## What the kinematic simulation shows

The mock hardware (`mock_components/GenericSystem`) copies each commanded joint position
to the joint state and derives velocity from successive positions. So the simulation shows:

- whether MoveIt finds a collision-free joint-space path to a pose in the given scene;
- the planned trajectory with its time parameterisation, and its execution through the
  real controller interface and the real action protocol, including cancellation;
- the joint states and frames that result, which the tests verify against an independent
  forward kinematics computation.

It does not show:

- dynamics: there is no mass, inertia, gravity, friction, torque limit or tracking error;
  the joints follow the command exactly;
- contact: a collision is something MoveIt predicts from geometry, never something that
  happens; nothing is pushed or deformed;
- sensing, calibration error, backlash or flexibility: the pointer tip is exactly where
  the kinematic model puts it, so the 1 mm and 1 degree checks say that the software is
  consistent with the model, not that a real pointer would be within 1 mm of a real
  target;
- protective stops, speed scaling or any behaviour of a UR controller.

## What was adapted from ur_moveit_config

The MoveIt configuration is based on `ur_moveit_config` and `ur_robot_driver` for Humble
(`ros-humble-ur` 2.17.0). Each adapted file says so in its header. The changes and reasons:

| File here | Based on | Change | Reason |
|---|---|---|---|
| `srdf/cortexnav_ur5e.srdf` | `srdf/ur_macro.srdf.xacro` | Planning group `ur_manipulator` is the chain `base_link` to `pointer_tip` | A pose goal is a pose of the pointer tip |
| | | `home` group state is the start configuration | One deterministic, reachable start |
| | | Disabled collision pairs recomputed with the pointer tool | The upstream list does not know the tool; see below |
| `config/kinematics.yaml` | `config/kinematics.yaml` | KDL kept; longer timeout than the upstream 5 ms | Single poses must be solved to a tight tolerance at the tool tip |
| `config/joint_limits.yaml` | `config/joint_limits.yaml` | Acceleration limits kept; position limits +/-180 degrees for planning | One winding per joint makes goals repeatable; the robot model is unchanged |
| `config/ompl_planning.yaml` | `config/ompl_planning.yaml` | Reduced to six planners; `FixStartStateCollision` and `FixStartStatePathConstraints` removed | A start state in collision must be reported, not nudged to a nearby state |
| `config/moveit_controllers.yaml` | `config/controllers.yaml` | Only `joint_trajectory_controller` | The UR scaled controller needs the speed-scaling interface of a physical robot |
| `config/ros2_controllers.yaml` | `ur_robot_driver/config/ur_controllers.yaml` | Only the joint state broadcaster and the trajectory controller; 250 Hz; trajectories must end at rest; ROS time from `/clock` | Everything else there needs a physical robot |
| `urdf/mock_ros2_control.xacro` | `ur_description/urdf/ur.ros2_control.xacro` | Own block with the mock plugin as a literal | No argument can select real hardware |

### Disabled collision pairs

MoveIt's setup tool for this (`collisions_updater`) did not finish on this robot, at any
sample count tried, so the pairs were computed with `collision_pair_survey`, a small tool
in `mri_robot_bridge` built on the same MoveIt collision checker. It samples joint
configurations uniformly inside the URDF limits and tests every pair of links:

```bash
scripts/robot/compute_disabled_collisions.sh --trials 500000 --seed 7 --output report.json
```

A pair is disabled as "Adjacent" when the links are joined with no collision geometry in
between, and as "Never" when no sampled configuration brought them into contact. With
500 000 configurations and seed 7 the result is seven adjacent pairs and four "never"
pairs (`forearm_link`/`wrist_2_link`, `wrist_1_link`/`wrist_3_link`,
`pointer_tool`/`wrist_1_link`, `pointer_tool`/`wrist_2_link`). Every other pair stays
checked. Compared with the upstream list: the three `pointer_tool` pairs and
`forearm_link`/`wrist_2_link` are new; the pairs of `base_link`, `tool0` and `smart_panel`
are dropped, because the first two have no collision geometry and the UR5e description
has no `smart_panel` link. "Never" is a statement about the samples, not a proof.

## Display notes for WSL

Two ways of running RViz were tested on Windows 11 with WSL 2 and Ubuntu 22.04:

- WSLg (`scripts/robot_up.sh --rviz`): RViz opens as a window on the Windows desktop on
  display `:0`. `scripts/robot_capture_rviz.sh` captured the window at 1440 x 900; RViz
  reported 28 frames per second with the robot, the scene and a planned path shown.
- Xvfb (`scripts/robot_up.sh --headless-display`): RViz draws on a private X display
  (`:97`, 1600 x 1000) with Mesa software rendering (`LIBGL_ALWAYS_SOFTWARE=1`,
  `QT_QPA_PLATFORM=xcb`). No window appears anywhere. The capture is 1440 x 900; RViz
  reported 6 to 7 frames per second with the robot, the scene and a planned path shown.

The capture script takes the pixels of the RViz window from the X server (`xdotool` to
find the window that belongs to the stack's process group, ImageMagick `import` to read
it) and refuses an image that is blank. Nothing else was tested: no other X server, no GPU
passthrough, no remote display.

Without `--rviz` or `--headless-display` the stack needs no display at all.

## Container

`docker/robot/` holds a Dockerfile for the stack on `ros:humble-ros-base` with the apt
packages pinned to the versions used here. `docker/robot/README.md` gives the build,
test and run commands and says what was tested.
