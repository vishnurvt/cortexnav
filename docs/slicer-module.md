# The CortexNav module for 3D Slicer

The desktop application is a scripted module for 3D Slicer 5.12. It shows the image, the
points, the phantom and the workcell, and it lets the user drive the workflow. It computes
nothing itself: every result comes from the local service described in
[service.md](service.md) and [service-live.md](service-live.md), which the module reaches
over HTTP on `127.0.0.1`.

Everything here is a research simulator. The robot is a kinematic simulation on mock
hardware, and the panel says so permanently.

## Where it lives

```
slicer/MRIRobotWorkbench/
  MRIRobotWorkbench.py          the module, its widget and its logic
  MRIRobotWorkbenchLib/
    clock.py                    the raw monotonic clock, as the service reads it
    units.py                    metres and radians to millimetres and degrees, and back
    formatting.py               numbers with fixed decimals, ages, matrices
    styles.py                   colours and spacing of the design, contrast checks
    api_client.py               the HTTP client and its structured errors
    event_stream.py             the reader of the project's event stream
    tasks.py                    worker threads and the queue to the main thread
    view_model.py               state, statuses, staleness, what a control may do
    controller.py               requests, events and periodic reads; no Qt, no scene
    scene.py                    the only code that touches the MRML scene
    widgets.py                  status labels, error boxes, readouts, tables
    panels.py                   the sections of the panel, Project to Results
```

The module's title in Slicer is CortexNav. It uses the Python standard library, NumPy, Qt
and VTK as Slicer ships them, and imports no package of this repository, so it runs in an
unmodified Slicer. `clock.py` to `controller.py` import neither Qt nor Slicer and are tested
outside Slicer.

## Starting it

Start the service, then Slicer with the module path:

```bash
python -m mri_robot_service
Slicer --additional-module-paths slicer/MRIRobotWorkbench
```

Choose CortexNav in the module list. The module connects to `http://127.0.0.1:8765`. Another
address can be entered in the Project section (it is remembered in Slicer's settings) or
given in the environment variable `CORTEXNAV_SERVICE_URL`. Only loopback addresses are
accepted.

## The panel

A status strip stays at the top of the panel. It holds four statuses, each as an icon, a
word and a colour: registration quality, tracking freshness, robot readiness and plan
validity. Below it is the connection to the service. The connection is the liveness of the
service only; the robot's readiness is its own status and is never derived from it.

The sections follow the workflow and collapse:

| Section | What it does |
|---|---|
| Project | Service address and dependency status, create, open and save a project, its files and integrity findings |
| Import | Import a NIfTI file or a DICOM series as a job, list the series of a folder, show a volume in the views |
| Register | Place targets and fiducials, edit their label and use, register fiducials and images, residuals and the transform |
| Track | Navigation setup, start and stop tracking, the camera image with marker outlines, the frame chain, the simulated camera's controls |
| Plan | The selected target in the phantom and robot frames, the standoff, the reasons navigation is not valid, plan an approach |
| Execute | The robot's state and joint readouts, execute the plan, stop the robot |
| Results | Registrations side by side, reports, jobs with progress, cancel and run again, the log |

Every section has an empty state that says what to do first. A control that cannot be used
is disabled and says why in its tooltip. Whether the installed service offers something is
read from the service: the routes of its OpenAPI description, the job kinds
`GET /capabilities` reports a handler for, and a route it answered as missing. A section
whose route the service does not have says so, with the route or job kind, and nothing is
drawn in its place.

An error is shown in the section it belongs to, with what happened, how to recover, the
error code and the trace identifier, as the service sent them. It stays until the user
dismisses it or the action succeeds.

## Units and frames

The service speaks metres and radians; Slicer and the panel show millimetres and degrees.
The conversion happens in `units.py` and `formatting.py` only. Slicer's world coordinates
are RAS millimetres and stand for the frame `image_reference`:

- a position the service gives in `image_reference` is the same point at
  `1000 * position_m` in the scene, with no flip and no further transform;
- a moving image is shown at its own coordinates until a usable image registration
  exists, and then under `T_image_reference_from_image_moving`;
- the workcell is drawn in `base_link`. The node `base_link` is placed in the scene by
  `T_image_reference_from_base_link`, the inverse of the product of the frame chain the
  service reports. While any link of the chain is missing or refused, `base_link` stays at
  the scene origin, its objects are left out of the slice views, and the Track section says
  that the workcell is not aligned with the image.

The detail of a selected point shows three things apart: its position in the image frame in
millimetres, its continuous voxel index, and, for a fiducial, its position in `phantom`.

Volumes are loaded from the voxel array the service stored (`.npy`, indexed `(i, j, k)`)
and handed to Slicer as a `(k, j, i)` array with the volume's affine. The phantom and the
workcell are built in code from the boxes, meshes and segments of
`GET /projects/{id}/navigation/display`; no mesh file is read, so no file reader's
coordinate convention is involved.

## Points

Targets and fiducials are Slicer markups, in four lists so that their use is visible:

| List | Colour | Glyph |
|---|---|---|
| Navigation targets | accent when selected, neutral otherwise | sphere |
| Evaluation targets | purple | diamond |
| Fiducials in the fit | yellow; grey when excluded | sphere |
| Fiducials for evaluation only | purple | cross |

Placing, moving, renaming and deleting a markup in the views is sent to the service with
the revision the edit was made against. A point that was just placed is replaced by what
the service stored. When the service refuses an edit because the object changed in the
meantime, the section says so, loads the current state and changes nothing. Edits of one
object are sent one after the other, each against the revision of the previous answer.

A new fiducial names a fiducial of the phantom design (`GET /phantom/design`) or carries
explicit phantom coordinates. With "Refine click to marker centre" the service moves the
click to the centre of the marker it finds there
(`POST /projects/{id}/fiducials/localize`); when it finds none, nothing is stored and its
answer is shown.

## Never blocking the interface

Requests and the event stream run on worker threads. Their answers are put into a queue
that a 20 ms Qt timer drains on the main thread; only the main thread touches widgets and
the scene. A request that changes something is never repeated by the module. The event
stream reconnects with `Last-Event-ID` and backs off; while it is down for more than three
seconds, statuses that rest on events read "unconfirmed".

While a project is open the module reads the tracking status four times a second and the
navigation state twice a second while tracking runs, and the robot twice a second. The
phantom pose arrives with the `tracking.sample` events, which the module asks for ten times
a second.

## Staleness

Ages are measured on the raw monotonic clock, the clock the service uses on the same
machine.

- Tracking is "current" while the service calls the pose usable and the newest accepted
  frame the module knows of is no older than the service's limit plus 0.25 s, the module's
  own report interval. The service applies its limit without that allowance, and it is the
  service that refuses a plan or an execution. A session that has not delivered a frame
  yet reads "no pose", a pose the service refuses reads "invalid" with its reason.
- The robot's state is "stale" when it was last read more than six seconds ago.
- A registration is "invalidated" when the project marks it, when the service reports it
  stale, or when the navigation state refuses it, with the service's reason.
- A plan is "invalidated" with the reason the service stored.

## Tests

```bash
python -m pytest tests/unit/slicer_lib -q
python -m pytest tests/slicer -q
```

`tests/unit/slicer_lib` runs without Slicer. The client, the event reader and the
controller are tested against the real service process, started by the test; the
view-model, the units and the formatting are tested as plain functions.

`tests/slicer/module` runs the module in the real Slicer under a virtual display, against
the real service process: the panel and its empty states, creating a project, placing and
editing points with the mouse, a revision conflict, the service stopped and restarted, a
server that accepts and never answers, a closed port, and one whole session from import to
report with the simulated camera. The layout is checked at the default and the narrow
panel width in the light and the dark theme. Set `CORTEXNAV_SCREENSHOT_DIR` to keep the
screenshots.

No robot stack runs in these tests. Planning, executing and stopping are tested as
refusals with the reason the service gives; the run against the robot stack belongs to the
system tests.
