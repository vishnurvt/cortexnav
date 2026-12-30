# The live side of the service

This page describes the routes of the local service that deal with what happens now: the
camera, the navigation state and the robot. The routes for projects, jobs, events and
stored results are described in [service.md](service.md). The rules behind the navigation
state are in [navigation.md](navigation.md), the tracker in [tracking.md](tracking.md) and
the robot bridge in [robot.md](robot.md).

Everything here is a research simulator. The camera is a synthetic or replayed source, and
the robot is a kinematic simulation on ros2_control mock hardware. Stop times and motion
durations are times of that simulation.

All lengths are metres, all angles radians. Every transform is written
`T_<parent>_from_<child>` and carries its two frames. Ages and durations are measured on
the raw monotonic clock (`mri_robot_core.clock`); wall-clock times are for display only.
Errors have the structured form described in [service.md](service.md).

## Navigation setup

A project records which workcell, phantom design and tracking manifest its navigation
uses. The three files are copied into the project as artifacts, each with its SHA-256, so
a project keeps working when the original files move, and a file that was altered
afterwards is detected.

| Route | What it does |
|---|---|
| `GET /projects/{id}/navigation/setup` | The stored setup with ids, artifact ids and hashes, or `installed: false` with the reason in `problem`. |
| `PUT /projects/{id}/navigation/setup` | Installs or replaces the setup. Body: `workcell_path`, `phantom_path`, `tracking_manifest_path`, each an absolute path under a data root or `null` for the installation's default. |

The defaults are the manifests in `fixtures/manifests`. Byte-identical copies are packaged
in `mri_robot_service/live/defaults`, so an installed package finds them without the source
tree; a test holds the two sets against each other.

Starting tracking on a project without a setup installs the defaults. Installing the same
files again changes nothing (`changed: false`). A change of the tracking manifest stores
the camera and board calibration and their transforms as new versions, raises the project's
tracking revision, stops a running tracking session with the reason `setup_changed`, and
invalidates plans made with the previous calibration.

A manifest that does not parse, whose calibration fingerprint does not match its content,
or whose stored copy no longer matches its recorded hash is refused with
`CALIBRATION_INVALID`.

## Tracking

Each tracking session runs its camera source and the tracker in a process of its own,
never in a request handler. The camera loop has a deadline every frame, and inside the
service process a busy request handler would make frames late; in a process of its own it
keeps its pace whatever the service is asked. The numerical libraries of that process run
on one thread each: their thread pools make a frame faster on an idle machine and much
slower on a busy one, and a camera loop needs a frame time that changes little with the
load. The service receives the finished samples and, a few times a second, the run's
statistics, and asks that process for the newest image and its markers when a request
needs them. There is at most one session per project. Start and stop are idempotent.

The tracking process ends with its session. A stop waits for it for up to 5 s and
terminates it after that. It also ends by itself when the service is gone, so a service
that was killed leaves no tracking process behind. A tracking process that dies makes its
session `failed` with `TRACKING_UNAVAILABLE`; the service keeps running and tracking can be
started again. The first sample of a session arrives a second or more after the start,
when the process has loaded.

| Route | What it does |
|---|---|
| `POST /projects/{id}/tracking/start` | Starts a session and returns the status document. |
| `POST /projects/{id}/tracking/stop` | Stops the session and returns the status document. |
| `GET /projects/{id}/tracking` | The status document. |
| `GET /projects/{id}/tracking/samples` | The newest processed, accepted and rejected samples in full, with their matrices. |
| `GET /projects/{id}/tracking/frame` | The newest camera image as PNG. Headers: `X-Frame-Index`, `X-Acquisition-Monotonic-Ns`, `X-Acquisition-Utc`. |
| `GET /projects/{id}/tracking/frame/markers` | The marker corners detected in that image, in pixels. |
| `POST /projects/{id}/tracking/simulation` | Simulation control, for the synthetic source only. |

The start body names the source:

- `source: "synthetic"` renders the calibrated marker board on a phantom that can be moved
  while the camera runs. Options: `seed`, `conditions` (defocus, exposure, noise,
  illumination gradient, brightness), `phantom_pose` (`T_base_link_from_phantom`), `cover`
  (a region of the marker plate that is hidden) and `delivery_delay_s` (frames arrive late
  but keep their acquisition time).
- `source: "replay"` plays a recorded sequence. `sequence_directory` is the absolute path
  of the directory that holds `sequence.json`, under a configured data root; `loop` starts
  over at the end. A sequence recorded with another calibration is refused with
  `CALIBRATION_INVALID`, a damaged one with `ARTIFACT_CORRUPTED`.

The status document holds:

- `state`: `idle`, `running`, `ended` (the source delivered its last frame), `stopped` or
  `failed`, with `stop_reason` and `error`, and `worker_pid`, the id of the tracking
  process;
- `usable`, `age_s`, `max_age_s` and `reason`: whether a pose that is recent enough exists,
  judged by the navigation rules. Possible reasons are `TRACKING_UNAVAILABLE`,
  `TRACKING_STALE` and `TRACKING_AMBIGUOUS`;
- `latest` and `accepted`: the newest processed and the newest accepted sample with age,
  quality, reprojection error, predicted position uncertainty, visible marker count and
  the validity reason;
- `T_base_link_from_phantom` of the newest accepted sample;
- `calibration`: camera and board calibration ids, the calibration fingerprint and the
  tracking revision the session started with;
- `statistics`: counts, update rates and latency statistics of the runner;
- `simulation`: the state of the simulation controls, `null` for a replay.

A source that fails does not take the service down: the session becomes `failed` and the
error is kept in the status. When the source stops, the last pose ages and tracking turns
unusable with `TRACKING_STALE` once it is older than the limit of the workcell's policy.
A sample that speaks against the pose (a jump, an ambiguous view) is not accepted and is
shown as `rejected` until a newer accepted sample replaces it.

The simulation route moves the phantom (`phantom_pose`, `duration_s`), covers or uncovers
the marker plate (`cover`, `clear_cover`) and delays frames (`delivery_delay_s`). For a
replay it answers `INVALID_STATE`: a recording cannot be changed.

## Navigation state

`GET /projects/{id}/navigation?target_id=T03` evaluates the navigation rules now and
returns the result. Optional query parameters are `standoff_m` and three
`approach_direction` values, a unit vector in `phantom` from the target outward. The route
does not fail because the project is in a bad state: a missing setup, a missing
registration or stale tracking are reasons in the document. Only a request that is wrong in
itself, such as a direction that is not a unit vector, is refused.

The document holds:

- `valid` and `reasons`: every reason navigation is not valid, each a structured error;
- `chain`: one row per transform from `base_link` to the image, with `name`, `parent`,
  `child`, `source`, `version`, `age_s`, `valid` and `reason`;
- `tracking`: the tracking assessment that was used;
- `target`: the target in its image frame, in `phantom` and in `base_link`;
- `approach`: standoff, approach direction and how it was chosen, the approach pose in
  `base_link`, the pointer ray and a geometric workspace pre-check;
- `plan`: the newest plan for the target held against the present state, with
  `invalidations` (changes that end the plan) and `blocks` (conditions that prevent the
  execution now but can pass, such as stale tracking).

`GET /projects/{id}/navigation/display?mesh_max_deviation_m=0.0005` returns what a viewer
needs to draw the scene: the phantom surface as a mesh, the base plate, the marker plate,
the camera and its mount, the table and obstacles as boxes, and the pointer tool as a
segment. Each object is expressed in its own frame, and `frames` lists the transforms that
place those frames with their validity. A mesh encloses the true surface and lies outside
it by at most the tolerance asked for (0.1 mm to 10 mm, default 0.5 mm).

## Robot

| Route | What it does |
|---|---|
| `GET /projects/{id}/robot` | The robot as the bridge reports it now. |
| `POST /projects/{id}/robot/plans` | Queues a planning job; answers `202` with the job and the id the plan will have. |
| `GET /projects/{id}/robot/plans` | The stored plans, newest first. |
| `GET /projects/{id}/robot/plans/{plan_id}` | One plan with its execution record and its validity now. |
| `POST /projects/{id}/robot/plans/{plan_id}/execute` | Checks the plan once more and starts its supervised execution; answers `202`. |
| `POST /projects/{id}/robot/stop` | Forwards a stop request to the bridge. |

### State

The robot document holds the bridge's readiness with its reasons, the identity of the
hardware backend with the bridge's own statement that it is a simulation on mock hardware,
joint positions and velocities, `T_base_link_from_pointer_tip`, the scene revision, the
bridge's action state and the execution this service supervises. A bridge that does not
answer is a state of the robot: `available: false` with the reason in `problem`. It is not
an error of the service and does not change `/health`.

The bridge is asked when a request needs it. The service does not poll it in the
background, except while it supervises a motion or has an outcome to settle.

### Planning

The body names the `target_id` and optionally `standoff_m`, `approach_direction`,
`planner_id`, `planning_time_s`, `planning_attempts`, `velocity_scaling` and
`acceleration_scaling`.

The request is refused at once when navigation to the target is not valid (with the
reason's own code, for example `TRACKING_STALE`) or when the bridge does not answer
(`ROBOT_NOT_READY`). Otherwise a job of kind `robot_plan` runs in a worker process. It
checks navigation again, builds the collision scene for the phantom pose tracked at that
moment, sends the scene to the bridge, asks MoveIt for a plan and stores the result as a
plan with:

- the snapshot of everything it depended on: target, registrations, calibrations, chain
  transform versions, phantom pose, start joints and scene revision;
- the validity policy of the workcell;
- the trajectory as an artifact, together with the bridge's plan document, the scene and
  the timing (`planning_duration_s`, `moveit_planning_time_s`, `plan_request_duration_s`,
  `scene_put_duration_s`, `trajectory_duration_s`).

A planner that finds no motion fails the job with `TARGET_UNREACHABLE` or the bridge's
other refusal, and no plan is stored.

### Execution

Before anything is sent to the robot the plan is held against the present state. A change
of anything the plan depends on ends it: the phantom moved more than 2 mm or turned more
than 1 degree, the target was edited, a registration or calibration changed, the scene at
the bridge is another one, or the robot's joints left the planned start. The request is
then refused with `PLAN_INVALIDATED`; `details.reasons` lists every reason, and the plan is
marked invalid. A condition that can pass, such as stale tracking or a robot that is not
ready, refuses the request with its own code and leaves the plan as it is.

During the motion a monitor runs at the interval of the workcell's policy (50 ms in the
default workcell). It reads the newest tracking sample and the bridge's state and asks the
bridge to stop when tracking is lost, the phantom moves, or an input of the plan changes
in the project. A stop that does not reach the bridge is repeated on every tick.

The outcome is always the one the bridge reports. A plan is `STOPPED` when the bridge says
the execution action acknowledged the stop and the robot is at rest, not when the stop
request was sent. While the bridge does not answer, the plan is `UNKNOWN`: nothing is
assumed about the motion. When the bridge answers again its report settles the plan; a
bridge that no longer knows the action settles it as `ABORTED`.

The execution record is stored as an artifact of the plan and returned with it. It holds
the final state and whether the bridge confirmed it, `planning_time_s`,
`trajectory_duration_s`, `execution_duration_s` (the bridge's own duration),
`observed_duration_s`, the largest gap between two monitor ticks, the final joints and tip
pose, and for a stop:

- the cause (`tracking_lost`, `phantom_moved`, `user_request`, `input_changed` or
  `service_shutdown`) with the moment it arose and the moment it was detected;
- when the service sent the request, when the bridge registered it, when the action
  acknowledged it and when the robot was at rest;
- `reaction_s` (cause to request), `request_to_acknowledge_s` and `request_to_rest_s`.

A plan is executed once. A plan that was stopped, aborted or finished is not run again;
request a new one.

### Stop

`POST /projects/{id}/robot/stop` sends the request to the bridge at once and returns what
the bridge answered: whether it accepted (`accepted: false` when nothing was running), its
state and the times it has so far. The acknowledgement and at-rest times appear in the
plan's execution record when the bridge reports them. When the bridge does not answer, the
route answers `BRIDGE_UNAVAILABLE`; `details.stop_pending` is true when a supervised motion
exists, in which case the request is repeated until the bridge answers.

### Shutdown and restart

On a clean shutdown the service asks the bridge to stop a motion it supervises, waits up
to 2.5 s for the bridge to report the outcome, and stops every tracking session. The live
side stops within 10 s (`STOP_LIMIT_S` in `mri_robot_service/live/runtime.py`); its threads
are daemon threads and its tracking processes end with the service, so nothing of it can
keep the service process alive after that.

Nothing resumes after a restart. Before an execute request is sent, the plan is entered in
a small journal, `robot_executions.json` in the service's home directory, and stored as
`EXECUTING`. A service that starts and finds an entry there asks the bridge about that
plan:

- the bridge reports the end: the plan gets that state;
- the bridge is still running it: nobody watched the phantom meanwhile, so the service
  asks the bridge to stop and records the state the bridge then reports;
- the bridge does not answer: the plan is `UNKNOWN` until it does;
- the bridge no longer knows the plan: the plan is `ABORTED`.

The execution record written this way has `reconciled: true`. Tracking sessions are not
restarted either; after a restart tracking is `idle` until it is started again.

## Events

These events are published on the project's event stream (see [service.md](service.md)).

| Event | When |
|---|---|
| `navigation.setup_changed` | The navigation setup was installed or replaced. |
| `tracking.started`, `tracking.stopped` | A session started or ended, with the reason and any error. |
| `tracking.state_changed` | Tracking became usable or unusable, with the reason. |
| `tracking.sample` | A processed sample without its matrices, at most `sample_event_rate_hz` times a second (default 2, at most 10). |
| `tracking.simulation_changed` | The simulation controls were used. |
| `robot.plan_requested`, `robot.plan_ready`, `robot.plan_failed` | A planning job was queued, stored its plan, or failed. |
| `robot.plan_invalidated` | A plan was marked invalid, with the reasons. |
| `robot.execution_started` | The execute request was sent. |
| `robot.execution_state_changed` | The action state changed, with both states. |
| `robot.stop_requested` | A stop request reached the bridge, with the cause and the bridge's answer. |
| `robot.stop_acknowledged` | The bridge reported that the action acknowledged the stop. |
| `robot.execution_finished` | The execution record was stored, with its summary. |
| `robot.execution_reconciled` | A plan whose end was not watched was settled with the bridge. |

## Tests

`tests/integration/test_live_*.py` run with the default test suite and need no robot
stack. They start the real service process. The robot tests there use no bridge at all, or,
for a connection that is lost during an action, a local stand-in that serves the documents
recorded in `interfaces/robot_bridge_v1.yaml`.

The robot tests there and all system tests give their projects a workcell of their own:
the default one with a tracking age limit of 1 s instead of 0.25 s
(`bench_workcell` in `tests/integration/live_support.py`). On a machine with cores to
spare the synthetic camera delivers a pose about 15 ms after the frame; when other heavy
work saturates the processor a frame takes several times longer, and with the default
limit a plan or a motion is then refused or stopped for stale tracking. That is the
behaviour the rules ask for, and it would end tests that need a plan or a motion for
another reason. Distances, angles and every other threshold are the default ones, and what
those tests show about stale tracking is held against the declared limit.

`tests/system` needs the built robot workspace (see [robot.md](robot.md)). The tests start
the robot stack on ROS domain 78 with `scripts/robot_up.sh`, start the service process and
drive both over HTTP. Results are held against values the service never saw: the pose the
simulated phantom was placed at, the phantom design, and forward kinematics of the URDF
applied to the joints the bridge reports. Some tests stop or kill the robot stack and the
service; they need a stack the test session started itself, so stop a running stack with
`scripts/robot_down.sh` first.

```bash
python -m pytest tests/system -q
```
