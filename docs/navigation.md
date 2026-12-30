# Navigation

How an image target becomes an external pose for the pointer, and the rules that decide whether that pose may be planned and executed. The code is `mri_robot_core.geometry`, `mri_robot_core.workcell` and `mri_robot_core.navigation`. Coordinate rules are in [coordinate-conventions.md](coordinate-conventions.md), process boundaries in [architecture.md](architecture.md).

This is navigation and coordinate transfer for a simulation. It is not surgical trajectory generation: nothing here chooses a path through tissue, judges whether an approach is safe, or places an instrument inside the phantom.

## From target to standoff pose

```
      ●  pointer_tip (TCP): the commanded position, +z points at the target
      │
      │  standoff, 0.05 m
      │
  ────●────  surface intersection
      │
      │  phantom body
      │
      ✕  target: inside the body, never the commanded position
```

All three points lie on one straight line. The approach direction runs from the target outward, the pointing ray from the tip inward.

`compute_approach` works in the `phantom` frame and returns every step, so each can be shown separately:

1. The target must be inside the phantom body. Otherwise the result is `TARGET_OUTSIDE_PHANTOM`. The base plate and other attachments do not count as body.
2. An approach direction is chosen (below).
3. The ray from the target along that direction is intersected with the body's surface.
4. The pointer tip is placed a positive standoff beyond that point on the same line. The default is 0.05 m. Zero and negative values are refused.
5. The tip is oriented so that `pointer_tip +z` points at the target, with the roll fixed by a rule (below).

`transform_approach` then expresses the result in `base_link` with the tracked `T_base_link_from_phantom`. The new pose keeps the acquisition time and the validity of the tracking behind it.

### Approach direction

**Default.** The outward direction through the surface point nearest the target. If it rises less than 45 degrees above the phantom's x-y plane, it is lifted to 45 degrees with its heading kept. If it has no heading because it points straight down, it becomes `+z`. A default approach therefore always leaves through the upper surface. The result records whether the direction was lifted.

When two surface points are equally near, which happens on the symmetry planes deep inside the body, the one on the positive side is used.

**User's choice.** A unit vector in `phantom`, pointing from the target outward. It is refused with `INVALID_INPUT` when its length differs from 1 by more than 1e-6, when it points downward (towards the base plate), or when the line from the surface to the standoff position passes through an attachment such as the marker board. The last check also applies to the default direction.

### Roll

The pointing axis leaves the rotation about itself free. The tip's `+x` axis is the projection of phantom `+x` onto the plane perpendicular to the pointing axis.

When the pointing axis is within about 5.7 degrees of phantom `+x` or `-x`, that projection is too short to be stable, and phantom `+y` is used instead. The roll jumps at the edge of that cone and is smooth everywhere else. The result names the reference used.

### Surfaces and meshes

The body is an ellipsoid and the attachments are boxes, handled analytically. For collision checking the ellipsoid becomes a triangle mesh that **encloses** it: every face lies on or outside the true surface. The mesh states its largest outward deviation, 0.5 mm or less by default. A path that is free of the mesh is free of the body.

### Workspace pre-check

`check_workspace` compares a pose with bounds derived from the UR5e's link lengths. They apply to the wrist centre, 0.0996 m behind the flange:

| Bound | Value | From |
|---|---|---|
| Largest distance from the shoulder | 0.9266 m | Both arm links and the first wrist offset stretched (0.425 + 0.3922 + 0.0997 m), combined with the lateral offset of 0.1333 m |
| Smallest distance from the base axis | 0.1332 m | The lateral wrist offset, 0.1333 m, rounded outward |

Both are necessary conditions: a pose outside them has no joint solution, and a pose inside them may still be unreachable. The check also reports a tool below the table surface. It is a diagnostic. It never blocks planning, never replaces the planner's verdict, and never moves a target into range.

### Error measures

- **Endpoint error** (`tcp_endpoint_error`): translation in metres and rotation in radians between the achieved and the commanded tip pose.
- **Pointing error** (`pointing_error_m`): distance from the target to the ray that starts at the achieved tip and runs along its `+z`. For a target behind the tip it is the distance to the tip, so a pointer facing away cannot score well.

The achieved pose should come from an independent source, such as forward kinematics of the reported joints.

## The collision scene

`build_collision_scene` lists the table, the obstacles, the phantom body (mesh) and its attachments (boxes), all in `base_link`. Geometry ids are the same everywhere: `table`, `phantom_body`, `phantom_base_plate`, `phantom_marker_board`.

The scene revision is taken from the SHA-256 of the objects. Any change to a shape, an id or a pose changes it, and nothing else does. It is an integer in snapshots and the same number as text in the robot bridge's `scene_revision`.

Build a scene when a plan is requested, not for every tracking sample. The measured phantom pose differs slightly each time, and so would the revision.

`CollisionScene.to_bridge()` is the body of the robot bridge's `PUT /v1/scene`, to be sent unchanged. Tests hold it against the request schema in `interfaces/robot_bridge_v1.yaml` and send it to the running stack. Object ids are at most 64 characters, the bridge's limit.

### The marker plate and the camera

Tracking needs a marker plate on the phantom and a camera beside the table. The pointer must not pass through either, so both are collision objects. `tracking_geometry(workcell, tracking_manifest)` produces them from the two manifests:

| Object | Id | Frame | Where it comes from |
|---|---|---|---|
| Marker plate | `phantom_marker_board` | `phantom` | Footprint: the marker grid plus its white margin, from the board calibration (0.206 x 0.168 m). Pose: the inverse of `T_marker_board_from_phantom`. Thickness: declared, along `marker_board +z` |
| Camera body | `camera_body` | `base_link` | A declared box in the `camera` frame, placed with `T_base_link_from_camera` |
| Camera mount | `camera_mount` | `base_link` | A declared vertical post behind the camera, placed from the same transform |

The plate moves with the phantom and belongs to its attachments. The camera stands still and belongs to the workcell's obstacles. `tracking_geometry(...).install(workcell, phantom)` returns the workcell and the phantom with these parts added. Use that pair for every scene and every check, so that the scene and the geometry it is compared with are the same.

Nothing about the plate's footprint or the two poses is typed in twice: they are read from the tracking calibration. What the calibration does not hold is declared in `tracking_hardware` of the workcell manifest. These are chosen sizes of a rigid plate and of a bench camera on a post, not measurements of any device:

| Declared | Value | Reason |
|---|---|---|
| Plate thickness | 0.02 m | The printed sheet on its rigid carrier, as thick as the base plate it is fixed to, so that no path is planned under the plate |
| Camera body | 0.06 x 0.06 x 0.10 m, centred 0.03 m behind the optical centre | A bench camera with its lens, 100 mm long on the optical axis, with the optical centre 20 mm behind the front of the lens |
| Camera mount | 0.04 x 0.04 m post, 0.05 m behind the optical centre, from z = -0.05 m to 0.05 m above the optical centre | A post behind the lens from the level of the table's underside, so that it stays out of the image |

With the shipped manifests the plate lies beside the base plate, 1.4 mm above the table at its lowest corner, and the post stands at (0.621, 0.705) m in `base_link`, outside the table's edge and outside the camera image. A camera that looks straight down has no "behind", and the mount is then refused with `INVALID_INPUT`.

## What is checked before planning

`check_planning` returns every failing condition, not just the first. Each is a structured error with an explanation and a way to recover.

| Condition | Codes |
|---|---|
| A target is selected, its volume is loaded, and it lies inside the image | `NOT_FOUND`, `FRAME_MISMATCH`, `INVALID_INPUT` |
| The target is inside the phantom and its approach can be computed | `TARGET_OUTSIDE_PHANTOM`, `INVALID_INPUT` |
| Every link of the frame chain exists. A target in a moving image needs `T_image_reference_from_image_moving` | `FRAME_CHAIN_INCOMPLETE` |
| Registrations are valid and their inputs have not changed since | `REGISTRATION_QUALITY_FAILED`, `INVALID_TRANSFORM` |
| Camera and marker board calibrations are present and are the ones tracking uses | `CALIBRATION_MISSING`, `CALIBRATION_INVALID` |
| Tracking is usable (below) | `TRACKING_STALE`, `TRACKING_AMBIGUOUS`, `TRACKING_UNAVAILABLE` |
| The bridge answers; the robot is ready, idle, and its joints are known | `BRIDGE_UNAVAILABLE`, `ROBOT_NOT_READY` |
| The collision scene is loaded, matches the present geometry, and has the phantom where it is now | `SCENE_NOT_LOADED` |

Reachability and collisions are not decided here. That is the planner's job.

**Tracking is usable** while the newest accepted frame was *acquired* no more than 250 ms ago and no newer frame speaks against it. A frame in which the board was not seen (dropped, hidden, too few markers) lets the last accepted pose stand until it is too old. A frame whose pose was rejected (ambiguous, too uncertain, inconsistent, high reprojection error) blocks at once, and keeps blocking until a later acquisition is accepted; an unseen frame after it does not bring the earlier pose back. Pass the newest such frame as `last_rejected_tracking`. Reprocessing an old frame does not make it fresh.

## What is checked before execution

A plan stores a snapshot of everything it depended on. `evaluate_plan_validity` compares it with the present and separates two outcomes:

- **Invalidations** end the plan; a new one is needed. Each has the code `PLAN_INVALIDATED` and names what changed, from what, to what.
- **Blocks** prevent execution now but can pass, for example stale tracking. Every planning condition above applies again.

| Compared | Invalid when |
|---|---|
| Target, volume, point registration, image registration, camera, board and tool calibration | The id, revision or version differs |
| Every versioned transform in the chain | Its version differs, or it is no longer valid |
| Collision scene and workcell geometry | The revision differs, or the geometry was edited |
| Standoff and approach direction | They differ |
| Robot joints | Any joint is more than 0.005 rad from the planned start |
| `T_base_link_from_phantom` | It moved more than 2 mm or turned more than 1 degree |

A newer tracking sample does not invalidate a plan. Only the value of the pose counts. `begin_execution` repeats the whole check and raises instead of returning when the plan may not run.

## While the robot moves

`advance_execution` is called at least once per monitoring interval with the newest tracking sample and the bridge's action state.

```mermaid
stateDiagram-v2
    [*] --> EXECUTING
    EXECUTING --> STOPPING: tracking lost, phantom moved, or user stop
    EXECUTING --> UNKNOWN: bridge does not answer
    UNKNOWN --> EXECUTING: bridge reports it running
    UNKNOWN --> STOPPING: tracking lost, phantom moved, or user stop
    EXECUTING --> Finished: bridge reports the outcome
    UNKNOWN --> Finished: bridge reports the outcome
    STOPPING --> Finished: bridge acknowledges
    Finished: SUCCEEDED, STOPPED or ABORTED
```

- A stop is requested when tracking stops being usable or the phantom leaves the 2 mm and 1 degree limits. The request stays pending until it has been sent.
- `STOPPING` ends only when the bridge acknowledges. Nothing is reported as finished on the strength of a click or a timeout.
- If the action finished before the stop took effect, the outcome is recorded as it was, together with the violation.
- The monitor records when the violation began, when it was noticed and when the stop request was sent, all on the raw monotonic clock. For stale tracking the violation begins when the age limit was passed; for a moved phantom, when the frame that showed it had been processed. The difference is a measurement of this simulation's supervision loop, not a physical stopping time.

## What an edit invalidates

`DEPENDENCY_RULES` states what each stored result depends on, and `invalidated_by` follows it.

| Result | Depends directly on |
|---|---|
| Point registration | Fiducials, volume |
| Image registration | Both volumes |
| Robot plan | Target, volume, point registration, image registration (moving-image target), camera, board and tool calibration, scene, approach settings |

So editing a fiducial invalidates the point registration, and through it every plan that used it. Editing a target affects only plans to that target. Editing a moving volume does not affect a plan to a fixed-image target.

## After a restart

| Found in storage | Becomes |
|---|---|
| Finished job | Unchanged |
| Job queued, running or being cancelled | `INTERRUPTED`; a rerun is offered, except for a robot execution |
| Plan being made | `ABORTED`; nothing moved |
| Plan ready | Unchanged, and checked again before execution |
| Execution not seen to end, bridge silent or unsure | `UNKNOWN` |
| Execution the bridge has a result for | That result |
| Execution the bridge no longer knows | `ABORTED` |
| Execution still running | `EXECUTING`, and a stop is requested because nobody has supervised it |

Movement is never resumed.

## Thresholds

They are stored in `fixtures/manifests/workcell_default.json`. They are research-demonstration configuration. They are not device safety specifications.

| Threshold | Value |
|---|---|
| Phantom translation since planning | 2 mm |
| Phantom rotation since planning | 1 degree |
| Tracking age | 250 ms |
| Monitoring interval during execution | 50 ms |
| Joint difference from the planned start | 0.005 rad (the robot bridge applies the same limit) |
| Age of the last robot state report | 1 s |

## Scenarios

The workcell manifest also holds cases that must fail: a target beyond reach, a phantom outside the workspace, an approach blocked by an obstacle, a standoff pose inside the table, a target outside the phantom, and a direction through the base plate. Each states whether geometry or the planner must refuse it and with which code. `build_scenario` turns one into a collision scene and a pose request. The four cases left to the planner are run against the real planner in `tests/robot/test_planner_scenarios.py`: each is refused with `TARGET_UNREACHABLE`, the two out-of-reach cases because no joint configuration exists, the blocked approach because the pointer would be inside the obstacle, and the standoff pose under the table because the pointer would be inside the table.
