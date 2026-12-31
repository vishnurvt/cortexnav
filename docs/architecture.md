# Architecture

CortexNav is three kinds of process that never share an interpreter, plus a headless library they all rest on. This document fixes the boundaries and the contracts between them. The coordinate rules are in [coordinate-conventions.md](coordinate-conventions.md).

```mermaid
flowchart TD
    U["Slicer module (Slicer's Python, stdlib only)"] -- "HTTP + SSE, loopback :8765" --> A["Service (FastAPI, SQLite)"]
    A --> C["mri_robot_core (headless library)"]
    A -- "child processes" --> W["Job workers and tracking worker"]
    W --> C
    A -- "HTTP, loopback :8766" --> B["Bridge adapter (rclpy)"]
    B -- "ROS 2 services and actions" --> M["MoveIt bridge node (C++ MoveGroupInterface)"]
    M --> S["UR5e, ros2_control mock hardware"]
    A --> E["Artifacts and reports"]
```

## Processes

| Process | Interpreter | Listens on | Started by |
|---|---|---|---|
| Service | Project virtual environment, Python 3.10 | `127.0.0.1:8765` | `make service-up`, `cortexnav serve` |
| Job worker (one per running job) | Same environment, child of the service | nothing | The service |
| Tracking worker | Same environment, child of the service | nothing | The service |
| Bridge adapter | ROS 2 Humble's Python 3.10 (`rclpy`), standard library HTTP | `127.0.0.1:8766` | `make robot-up` |
| MoveIt bridge node | C++ | ROS 2 only | `make robot-up` |
| `move_group`, `ros2_control_node`, controllers, `robot_state_publisher`, RViz | ROS 2 | ROS 2 only | `make robot-up` |
| Slicer module | Slicer's bundled Python | nothing | `make slicer-up` |

Every network listener binds to loopback. ROS 2 runs with `ROS_LOCALHOST_ONLY=1` and an isolated `ROS_DOMAIN_ID` (77 for interactive use and the demo, 78 for tests).

## Ownership rules

- `mri_robot_core` imports no Slicer, Qt, ROS or network code. Every registration and coordinate algorithm lives there or in `mri_robot_tracking`, never only in the Slicer module.
- The Slicer module holds no algorithm. It uses the Python standard library for HTTP so that it never depends on packages outside Slicer's own interpreter.
- The robot side never parses medical images and never chooses an affine. It receives poses in `base_link`, in metres.
- The tracking detector receives images and calibration only. Oracle poses are read by the evaluation code in `benchmarks/` and nowhere else.
- Oracle files are written under a separate `oracle/` directory by the fixture generators. Code under `src/` and `slicer/` must not open them; a test enforces this by scanning imports and file access.

## Python packages

One distribution, `cortexnav`, with a `src/` layout:

| Package | Depends on | Holds |
|---|---|---|
| `mri_robot_core` | NumPy, SciPy, SimpleITK, NiBabel, pydicom, Pydantic v2 | Models, coordinates, frame graph, image I/O, registration, geometry, project persistence, phantom generator, errors |
| `mri_robot_tracking` | core, OpenCV contrib | Synthetic camera renderer, ArUco detection, pose estimation, replay, quality and timing rules |
| `mri_robot_service` | core, tracking, FastAPI, Uvicorn, httpx | API, jobs, events, persistence, navigation state, robot bridge client |
| `mri_robot_cli` | all of the above | The `cortexnav` command |

The command-line entry point is `cortexnav`.

## Units and names at the boundaries

- Everything in the core, the API and the bridge is in metres and radians, in float64, with finite values only. The only exceptions are original image metadata fields whose names carry their unit.
- A transform is always named and serialised as `T_<parent>_from_<child>`, with `parent_frame`, `child_frame`, `convention: "column_vector_T_parent_from_child"`, `translation_unit: "m"` and a 4x4 `matrix`.
- Millimetres appear only in the Slicer adapter (MRML is RAS in mm) and the SimpleITK adapter (LPS in mm), and are converted at that boundary by the functions in `mri_robot_core.coordinates`.

## Structured errors

Every failure that crosses a boundary is a `CortexNavError` with: `code`, `message`, `affected` (the object or field), `recoverable`, `action` (what the user can do), and, once it reaches the API, `trace_id`. Codes are an enumeration in `mri_robot_core.errors`. The API returns them as JSON with a matching HTTP status. The bridge adapter uses the same shape.

## Storage

Runtime state lives under `CORTEXNAV_HOME` (default `~/.local/share/cortexnav`), never inside the source tree.

```
$CORTEXNAV_HOME/
  state.sqlite                  jobs, job transitions, events, project index (WAL mode)
  projects/<project_id>/
    manifest.json               versioned project manifest, written atomically
    artifacts/<aa>/<sha256>.<ext>   immutable, content-addressed files
    tmp/                        in-progress outputs; never referenced by the manifest
```

- An artifact is written to `tmp/`, hashed, then moved into `artifacts/` in one rename. The manifest refers to artifacts by hash and relative path, so a project directory can be copied to another machine.
- On open, every referenced artifact is checked for presence and hash. Missing or corrupted ones are reported individually.
- Imports are limited to configured data roots (`CORTEXNAV_DATA_ROOTS`). Paths are resolved and checked against those roots; nothing is passed through a shell.
- Every edit carries an expected revision. A mismatch is a conflict (HTTP 409).

## Jobs

States: `QUEUED`, `RUNNING`, `CANCEL_REQUESTED`, `CANCELLED`, `SUCCEEDED`, `FAILED`, `INTERRUPTED`. Transitions and events are written to SQLite in one transaction.

- Each scientific job runs in its own child process, so cancelling it terminates real work. The worker writes outputs to `tmp/`; only the parent commits them after a clean exit.
- On service start, any job found `QUEUED`, `RUNNING` or `CANCEL_REQUESTED` becomes `INTERRUPTED`, with a rerun action that reuses the stored inputs and configuration.
- Robot actions add their own states: `PLANNING`, `READY`, `EXECUTING`, `STOPPING`, `STOPPED`, `SUCCEEDED`, `ABORTED`, `UNKNOWN`. An execution whose end was not observed is `UNKNOWN` until the bridge confirms the robot's state. Movement is never resumed automatically.

## Events

The service keeps an append-only event table with a monotonic sequence number. `GET /projects/{id}/events` is a Server-Sent Events stream; a client reconnects with `Last-Event-ID` and receives everything after it. Events carry references to artifacts, never bulk data.

## Robot bridge contract (v1)

The service is the only client. The machine-readable contract is `interfaces/robot_bridge_v1.yaml` (OpenAPI 3); both sides are tested against it.

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | Liveness, ROS distro, backend identity (`mock_components/GenericSystem`), whether `move_group` and the controllers are ready |
| `GET /v1/state` | Stamp, joint names and positions, `T_base_link_from_pointer_tip`, per-link transforms for display, execution state, active plan id, scene revision |
| `GET /v1/robot_model` | Link names and local mesh files for display |
| `PUT /v1/scene` | Replace the workcell collision objects; body carries the scene revision; returns the applied revision |
| `POST /v1/plans` | Plan to a pointer-tip pose in `base_link`. Returns the MoveIt outcome, the trajectory, the start state, planning time and the scene revision used |
| `POST /v1/plans/{plan_id}/execute` | Execute a stored plan after checking the start state. Returns at once; progress is read from state and events |
| `POST /v1/stop` | Request a stop. Returns `STOPPING`; `STOPPED` appears only when the action acknowledges |
| `GET /v1/events?after=<seq>&timeout_s=<s>` | Long-poll for bridge events |

The adapter refuses to start unless the loaded hardware plugin is the mock one. It never discovers or connects to a physical robot.

The service decides whether planning or execution is allowed (valid target, registrations, calibration, fresh tracking, loaded scene, known robot state). The bridge decides only what MoveIt can decide: reachability, collisions, and whether the robot is where the plan starts.

## Navigation validity

A plan stores a snapshot: target revision, volume, both registration versions, calibration ids, tool calibration, scene revision, the robot start state, and `T_base_from_phantom` at planning time. Before execution the service compares the snapshot with the present. Any changed revision invalidates the plan. Tracking is compared by value: more than 2 mm or 1 degree from the snapshot invalidates it; a new sample number alone does not. During execution the same comparison runs every monitoring interval, and a violation or stale tracking (older than 250 ms) requests a stop.

These thresholds are research-demo configuration. They are not device safety specifications.

## Slicer module

`slicer/MRIRobotWorkbench/` is a scripted module titled CortexNav.

- A standard-library HTTP client runs requests on worker threads. Results are queued and applied to MRML on Slicer's main thread by a Qt timer.
- A second thread holds the event stream and reconnects with back-off.
- The adapter layer converts between the API's RAS metres and MRML's RAS millimetres, and between the core's IJK array order and Slicer's KJI arrays, using explicit functions with tests.
- Robot and tool geometry are drawn from the bridge's mesh files and link transforms.

## What runs where on a development machine

`make bootstrap` creates the virtual environment and the ROS build outside the source tree when asked to, through three variables read from an optional, untracked `.env.local`:

| Variable | Default | Purpose |
|---|---|---|
| `CORTEXNAV_VENV` | `~/.venvs/cortexnav` | Project virtual environment |
| `CORTEXNAV_ROS_PREFIX` | `~/.cache/cortexnav/ros` | Parent of colcon's `build/`, `install/` and `log/` |
| `SLICER_BIN` | found on `PATH` or under `~/opt` | The Slicer executable |
| `CORTEXNAV_HOME` | `~/.local/share/cortexnav` | Runtime state |

## Demonstration phantom and workcell

These nominal numbers are shared by the fixture generator, the tracking renderer, the navigation geometry and the robot scene. The authoritative copies are `fixtures/manifests/phantom_default.json` and `fixtures/manifests/workcell_default.json`; code reads those, not this table.

**Phantom frame.** Right-handed, metres. Origin at the centre of the ellipsoid body. `+x` is the phantom's right, `+y` its front, `+z` its top. The frame belongs to the physical object; it is not an anatomical frame and no anatomical flip is ever applied to it.

| Item | Nominal value |
|---|---|
| Body | Solid ellipsoid, semi-axes 0.075 m (x), 0.095 m (y), 0.085 m (z) |
| Base plate | Box 0.24 x 0.30 x 0.02 m, its top face 0.085 m below the origin |
| Registration fiducials | At least eight MRI-visible markers on or just under the surface, well spread and non-coplanar, left/right distinct |
| Evaluation targets | At least twenty points inside the body, never used for fitting |
| Internal structures | Asymmetric: different shapes, sizes and intensities on the left and the right |
| Marker board | ArUco grid board on a rigid plate fixed to the base plate, beside the body; `T_marker_board_from_phantom` is a versioned calibration |

**Workcell.** `base_link` is the UR5e base, on the table top (`z = 0` is the table surface).

| Item | Nominal value |
|---|---|
| Table | Box 1.6 x 1.2 x 0.05 m, top face at `z = 0`, centred at `x = 0.4`, `y = 0` |
| Phantom, reachable preset | Origin at `(0.45, 0.0, 0.105)` m in `base_link`, axes aligned with `base_link` |
| Pointer tool | Rigid pointer on `tool0`, tip frame `pointer_tip` 0.12 m along `tool0 +z`; the pointing axis is `pointer_tip +z` |
| Standoff | 0.05 m beyond the phantom surface, along the approach direction |
| Camera | Fixed above and beside the workcell, looking down at the marker board from roughly 0.6 to 0.8 m; `T_base_link_from_camera` is a versioned calibration |

The phantom body is sent to MoveIt as a triangle mesh, the base plate and table as boxes. Collision checking is never disabled to make a plan pass.
