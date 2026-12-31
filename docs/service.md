# The local service

The service is the one process that owns projects, jobs and events. The Slicer module, the
command line tools and the benchmark talk to it over HTTP on the loopback interface. It
keeps running state in a SQLite database and every project in a directory of its own.

It is a research simulator component. It has no authentication and is meant to be reached
from the same machine only.

## Running it

```bash
python -m mri_robot_service
```

The process logs one JSON object per line to standard error and to
`$CORTEXNAV_HOME/logs/service.log`. When it is ready it writes
`$CORTEXNAV_HOME/service.json` with its process id, host, port and URL, and removes the file
when it stops. With `CORTEXNAV_PORT=0` the operating system picks a free port; read it from
that file.

`Ctrl+C` or `SIGTERM` stops it cleanly (see [Shutdown and restart](#shutdown-and-restart)).

Exit codes: `0` after a clean stop, `2` when the configuration is not usable or another
service already runs on the same home directory (the reason is printed to standard error as
one JSON error object), `3` when the server could not start, for example because the port
is taken.

The OpenAPI document of the API is served at `/openapi.json`. The service serves no
documentation page of its own, because the stock pages load scripts from a public CDN; any
local OpenAPI viewer can read the document.

To embed the service, build the application yourself:

```python
from mri_robot_service.app import create_app
from mri_robot_service.config import Settings

app = create_app(Settings.build(home="/absolute/path/to/home"))
```

`create_app(settings, *, registry=None, invalidation_rule=None)` takes the job registry
(by default `mri_robot_service.jobs.default_registry()`) and the rule that decides which
stored results an edit invalidates (by default
`mri_robot_service.invalidation.dependency_invalidation_rule`, see
[Stale results](#stale-results)).

### The interface file

`interfaces/service_v1.json` is the OpenAPI document of the service, kept in the source
tree. Clients are written against it and against this page. It is exactly what the running
service serves at `/openapi.json`, written with sorted keys. After changing a route or a
schema, write it again:

```bash
python -m mri_robot_service.interface interfaces/service_v1.json
```

A test compares the file with the running service and fails when they differ. Another test
fails when a route of the service is missing from the [route table](#routes) below.

## Configuration

Settings are read from the environment once, at start-up. Nothing else in the service reads
environment variables. An unusable value stops the start with an error that names the
variable.

| Variable | Default | Meaning |
|---|---|---|
| `CORTEXNAV_HOME` | `~/.local/share/cortexnav` | State database, logs and, by default, projects. Absolute path. |
| `CORTEXNAV_DATA_ROOTS` | none | Directories that files may be imported from and existing projects opened in, separated by `:`. |
| `CORTEXNAV_HOST` | `127.0.0.1` | Address to listen on. Must be loopback unless the next variable is set. |
| `CORTEXNAV_ALLOW_NON_LOOPBACK` | `0` | `1` allows a non-loopback host. A warning is logged at start. |
| `CORTEXNAV_PORT` | `8765` | Port to listen on; `0` for any free port. |
| `CORTEXNAV_BRIDGE_URL` | `http://127.0.0.1:8766` | Robot bridge. Must be an http URL on loopback. |
| `CORTEXNAV_BRIDGE_CONNECT_TIMEOUT_S` | `0.5` | Longest wait for a connection to the bridge, seconds. |
| `CORTEXNAV_BRIDGE_TIMEOUT_S` | `5` | Longest wait for an answer of the bridge, seconds. Planning adds its planning budget. |
| `CORTEXNAV_MAX_WORKERS` | CPU count minus one, between 1 and 4 | Jobs that run at the same time. |
| `CORTEXNAV_CANCEL_GRACE_S` | `5` | Time a cancelled job has to stop by itself, seconds. |
| `CORTEXNAV_TERMINATE_GRACE_S` | `3` | Further time after `SIGTERM` before `SIGKILL`, seconds. |
| `CORTEXNAV_SHUTDOWN_GRACE_S` | `2` | Time running jobs have to stop by themselves at shutdown, seconds. |
| `CORTEXNAV_SSE_KEEPALIVE_S` | `15` | Silence on an event stream before a keep-alive comment, seconds. |
| `CORTEXNAV_ARTIFACT_INLINE_MAX_BYTES` | `16777216` | Largest artifact the download route serves. |
| `CORTEXNAV_VERIFY_ON_OPEN` | `hash` | `hash` checks every artifact's SHA-256 when a project is opened; `presence` checks existence and size only. |
| `CORTEXNAV_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |

The service sends no cross-origin headers, so a web page from another origin cannot read
its answers.

## Where things are stored

```text
$CORTEXNAV_HOME/
  state.sqlite            jobs, job state history, events, index of known projects (WAL mode)
  service.lock            held while a service runs on this home
  service.json            process id, host and port of the running service
  logs/service.log        service log, rotated at 5 MB, three old files kept
  logs/jobs/<job_id>.log  one log per job: handler messages, output and tracebacks
  projects/<project_id>/  projects created through the API

<project>/
  manifest.json           versioned manifest, replaced atomically on every save
  manifest.json.bak       the previous manifest generation
  artifacts/<aa>/<sha256>.<ext>   immutable files named by their content hash, read-only
  tmp/jobs/<job_id>/      outputs of a running job; never referenced by the manifest
```

A project directory holds relative paths only and can be copied or moved as it is. Open it
from its new place with `POST /projects/open`; the place must be inside the home's
`projects/` directory or one of the data roots.

The manifest holds the collections of a project (volumes, targets, fiducial pairs,
transforms, calibrations, registrations, robot plans, reports), the artifact references, a
revision counter for every collection and every object, the lineage of every stored result
(input ids and revisions, configuration, job) and the list of results marked invalid with
their reasons. It carries a schema version: a manifest of a newer version is refused, an
older one is migrated step by step.

Opening a project checks every referenced artifact. A missing or changed file is listed
with the objects that depend on it; the project still opens and those objects are reported
as unavailable (`GET /projects/{project_id}/integrity`).

One SQLite connection writes the state database, behind a lock. A job's state change, its
history row and the event that announces it are written in one transaction.

Logs hold identifiers, states, codes, counts and durations. Values from image metadata are
not logged.

## Editing with expected revisions

Every edit names the revision it was made against. Targets carry their own `revision`; the
fiducial set and the target collection carry a `collection_revision`. When the stored
revision differs, the edit is refused with `409 REVISION_CONFLICT` and the current revision
in `details`, and nothing changes. Read the object again, apply the edit to it, and send it
with the new revision.

A deleted object keeps its revision counter: an object created again under the same id
continues from the old revision, so a stale reference to the old object never matches.

## Volumes

`POST /projects/{project_id}/volumes/import` queues an import job (kind `volume_import`)
for a NIfTI file or a folder holding a DICOM series. The path must lie under one of
`CORTEXNAV_DATA_ROOTS`; symbolic links are resolved before the check.

| Field | Meaning |
|---|---|
| `path` | Absolute path of the `.nii` or `.nii.gz` file, or of the DICOM folder |
| `role` | `fixed`: the volume defines the frame `image_reference`; a project has one. `moving`: the volume gets its own frame `image_moving:<volume_id>` |
| `volume_id` | Optional; `vol_<8 hex>` is generated otherwise |
| `label` | Optional; the file or folder name otherwise |
| `data_origin` | Optional declaration: `synthetic_phantom`, `public_sample` or `imported` (see below) |
| `affine_selection` | `automatic` (default), `sform` or `qform`: which NIfTI affine to use |
| `unit_override` | `m`, `mm` or `um`, for a NIfTI header that declares no spatial unit |
| `settings` | Numeric importer tolerances by name; the names and defaults are in `/capabilities` |
| `series_key` | The series to import when the folder holds more than one |
| `expected_revision` | `0` (default) creates the volume; the current revision replaces it |

The job reads the image, converts it to the canonical form (voxel array indexed `(i, j, k)`,
affine to RAS metres) and stores two files with the volume:

| Role | File | Use |
|---|---|---|
| `voxels` | `.npy`, the canonical array | What registration and navigation read |
| `nifti` | `.nii.gz`, the same voxels with the same geometry in RAS millimetres | What 3D Slicer loads |

The job reads the NIfTI file back with a second library before it finishes and fails if the
header geometry differs from the stored affine by more than a micrometre at any corner of
the volume. The measured distance is in the job summary (`nifti_max_corner_distance_m`).

**Loading a volume in 3D Slicer.** `GET /projects/{project_id}/volumes/{volume_id}` returns
`nifti_path`, the absolute path of the `nifti` file on this machine. Load it with Slicer's
own volume reader. Slicer works in RAS millimetres, so a position the service gives in
metres in the volume's frame is the same point at `1000 * position_m` in Slicer, and a
markup placed in Slicer is sent as `position_mm / 1000` with `frame` set to the volume's
`frame`. No flip and no further transform is applied anywhere.

What is refused, and where:

| Situation | Where | Code |
|---|---|---|
| Path outside the data roots, also through a symbolic link | request, 403 | `PATH_NOT_ALLOWED` |
| Path does not exist | request, 404 | `NOT_FOUND` |
| A second fixed volume, or a replacement in the other role | request, 409 | `INVALID_STATE` |
| Volume not at `expected_revision` | request, 409 | `REVISION_CONFLICT` |
| Unknown or non-numeric importer setting, reserved id `series` | request, 422 | `INVALID_INPUT` |
| qform and sform disagree and none was chosen | job `FAILED` | `AMBIGUOUS_AFFINE` |
| No spatial unit declared and none given | job `FAILED` | `UNKNOWN_SPATIAL_UNITS` |
| Folder with several series and no `series_key` | job `FAILED` | `AMBIGUOUS_SERIES` |
| Series with a missing slice, mixed geometry or another unsupported header | job `FAILED` | `UNSUPPORTED_DICOM` |
| Compressed transfer syntax | job `FAILED` | `UNSUPPORTED_TRANSFER_SYNTAX` |
| Not an image the importer reads | job `FAILED` | `UNSUPPORTED_IMAGE` |
| Declared `data_origin` contradicts the evidence | job `FAILED` | `INVALID_INPUT` |
| The volume changed while the job waited | job `FAILED` | `REVISION_CONFLICT` |

A failed import stores nothing. The error of a failed job is in the job's `error`, with the
same fields as an HTTP error.

`GET /projects/{project_id}/volumes/series?path=<folder>` lists the DICOM series under a
folder, recursively, by technical attributes only (matrix, spacing, sequence, transfer
syntax). No name, date or identifier from the files is returned. `supported` says whether
the importer accepts the series, and `unsupported_code` and `unsupported_reason` why not.

Replacing a volume stores a new revision. The files of the old revision stay in the
project; results computed from the old revision are marked invalid.

### Where the data comes from

Every volume records a `data_origin`. The service establishes it from files next to the
data; the client's declaration is only checked against it.

| Origin | Evidence |
|---|---|
| `synthetic_phantom` | An image set manifest (`image_manifest.json`) in the folder or one of its parents, inside the data roots, lists the SHA-256 of the canonical voxels |
| `public_sample` | A `source.json` written when the sample was fetched lists the SHA-256 of the file |
| `imported` | Neither |

The evidence is stored with the volume: an entry with topic `data_origin` in
`import_decisions` and the manifest path and hash in `metadata.data_origin_evidence`. A
request that declares another origin than the one established fails the job with
`INVALID_INPUT` and the declared and established origins in `details`. A generated dataset
can therefore not be imported as a real image, and other data cannot be imported as
generated, by declaration.

The limit of this rule: a generated file that was copied away from its manifest carries no
evidence and is recorded as `imported`. The rule never records data as generated without
proof; it cannot recognise generated data whose proof was removed.

## Fiducials and the phantom design

`GET /phantom/design` returns the fiducials and evaluation targets of the phantom design in
the frame `phantom`, in metres, with the design's id, revision and hash. It is known before
any image exists and says nothing about where the phantom lies in an image.

A fiducial pair (`PUT /projects/{project_id}/fiducials`) joins an image point to a phantom
point:

* The phantom side is given either as `phantom_point` or as `phantom_fiducial_id`, the id
  of a design fiducial; the service then fills in the design position. Exactly one of the
  two is sent.
* `included` set to false leaves the pair out of everything.
* `evaluation_only` set to true keeps an included pair out of the fit and uses it to measure
  error at an independent point.

`POST /projects/{project_id}/fiducials/localize` refines an approximate click on a marker.
It answers at once and stores nothing.

```json
{"volume_id": "vol_t1", "position_m": [0.0312, -0.0127, 0.0405], "radius_m": 0.006}
```

The answer holds `localization` (the refined `point` in the volume's frame, `shift_m` from
the click, `contrast_to_noise`, `containment`, `quality` between 0 and 1, `converged`),
the volume's revision and `elapsed_s`. When no marker meets the detection limits the answer
is `422 FIDUCIAL_NOT_FOUND` with the measured values in `details`.

## Registrations

Both registrations run as jobs. A registration that ran but did not pass its checks is a
stored result with its status, not a failed job and never a valid registration:

* the job ends `SUCCEEDED` and its `job.summary` event carries `status`, `usable` and the
  structured `error` the status stands for;
* the stored registration has status `insufficient_data`, `degenerate_geometry`,
  `excessive_residual` or `failed_computation`, with its diagnostics;
* its transform is absent, or stored with `valid` false and the reason;
* `usable` is false in every answer. Only status `valid` with unchanged inputs is usable;
* `error_code` names the error the status stands for, in the list and in the detail.

| Status | `error_code` |
|---|---|
| `valid` | `null` |
| `insufficient_data` | `INSUFFICIENT_FIDUCIALS` |
| `degenerate_geometry` | `DEGENERATE_FIDUCIALS` |
| `excessive_residual` | `REGISTRATION_QUALITY_FAILED`, or `FIELD_OF_VIEW_TRUNCATED` for an image registration whose only failed check is a field of view that cuts the object |
| `failed_computation` | `REGISTRATION_FAILED` |

`FIELD_OF_VIEW_TRUNCATED` (quality check `field_of_view_cuts_object`) means that the
optimisation worked but one image lacks a part of the object the other shows. The remedy is
in the images, not in the settings; the measured shares per grid face are in the
registration's `diagnostics.field_of_view`.

Naming an existing `registration_id`, or running the job again, stores a new version of the
registration. A run with the same inputs and settings gives the same numbers.

### Point registration

`POST /projects/{project_id}/registrations/points` (kind `point_registration`) estimates
`T_phantom_from_image` from the fiducial pairs of one image frame.

| Field | Meaning |
|---|---|
| `registration_id` | Optional; `preg_<8 hex>` otherwise |
| `image_frame` | Optional when all pairs are in one frame |
| `method` | `weighted_least_squares` (default) or `ransac_weighted_refinement` |
| `min_pairs`, `max_fre_m` | Acceptance limits: fewest fitted pairs, largest RMS residual in metres |
| `ransac_threshold_m`, `ransac_iterations`, `ransac_seed` | The robust search |
| `bootstrap_samples`, `bootstrap_seed` | Dispersion of the project's targets under resampling of the pairs; `0` turns it off |
| `evaluate_targets` | Use the project's evaluation targets as independent points (default true) |
| `expected_fiducials_revision` | Optional guard: refuse when the fiducials have moved on |

The job's inputs are the fiducial set, the volume of the frame and, when they are used, the
targets. The transform depends on the first two only, so the stored result lists only those
as its input revisions: placing or editing a target later does not make a registration out of
date. The revision of the targets that were measured is kept in the lineage and in the
measurements file. The stored result holds the transform, the residual of every pair with
`used_in_fit`, the inliers and outliers, the diagnostics and the bootstrap dispersion.

Two errors are reported and kept apart. `fre_rms_m` is the residual of the fitted pairs. The
independent error is measured at points the fit never saw: the pairs marked
`evaluation_only`, and the project's targets with role `evaluation` whose id is a target of
the phantom design. Its `count`, `rms_m`, `median_m` and `max_m` are in the registration's
detail, with the ids of the points used, or with the reason why there is none.

### Image registration

`POST /projects/{project_id}/registrations/images` (kind `image_registration`) aligns a
moving volume with the fixed volume: rigid transform, Mattes mutual information,
regular-step gradient descent, multi-resolution.

| Field | Meaning |
|---|---|
| `moving_volume_id` | The volume to align |
| `fixed_volume_id` | Optional; the project's fixed volume |
| `registration_id` | Optional; `ireg_<8 hex>` otherwise |
| `shrink_factors`, `smoothing_sigmas_m`, `sampling_fraction`, `seed`, `max_iterations`, `interpolator` | Optional overrides of the defaults in `/capabilities` |
| `additional` | Further named settings of the registration library |
| `initial_T_image_moving_from_image_reference` | Optional 4x4 starting transform, metres |
| `overlay_tiles` | Tiles per axis of the checkerboards |
| `expected_fixed_revision`, `expected_moving_revision` | Optional guards |

Direction is explicit. `T_image_moving_from_image_reference` maps a point of the fixed image
into the moving image and is the transform that resamples the moving volume onto the fixed
grid. `T_image_reference_from_image_moving` is its exact inverse and carries an annotation
made in the moving image into the fixed image. Both are stored, or neither.

The job reports progress on every optimiser iteration, then while it checks the result
against the quality criteria, resamples and builds the overlays; each stage has its own
message. With the default settings the checks take several times longer than the
optimisation. Cancelling stops the optimiser at its next iteration; a cancelled or failed
run stores nothing.

The stored registration has these files. `GET
/projects/{project_id}/registrations/images/{registration_id}` returns them under
`artifacts`, by role, each with the absolute `path` of the file and `available`.

| Role | File | Content |
|---|---|---|
| `resampled_volume` | `.nii.gz` | The moving volume on the fixed grid, RAS millimetres |
| `checkerboard_before`, `checkerboard_after` | `.nii.gz` | Fixed and moving tiles alternating, before and after registration; display values 0 to 255 on the fixed grid |
| `difference_before`, `difference_after` | `.nii.gz` | Absolute difference of the normalised images, 0 to 255 on the fixed grid |
| `overlay_preview` | `.png` | The two checkerboards, three orthogonal slices each |
| `transform_file` | `.tfm` | ITK transform, fixed to moving, LPS millimetres |
| `processing_configuration` | `.json` | Every setting used, the library versions and the measured durations |

**Loading the overlays in 3D Slicer.** Load the `.nii.gz` files with Slicer's volume reader,
like a volume: they lie on the fixed grid in RAS millimetres and line up with the fixed
volume without a transform. Do not also apply the `.tfm` file to the resampled volume; the
resampling has already been done. The `.tfm` file is for moving the original moving volume
instead.

### Comparing registrations

`GET /projects/{project_id}/registrations` returns one row per stored registration. Point
rows: `status`, `usable`, `stale`, `error_code`, `method`, `fitted_pair_count`,
`inlier_count`, `outlier_count`, `fre_rms_m`, `independent_error`, the bootstrap dispersion,
`elapsed_s`. Image rows: `status`, `usable`, `stale`, `error_code`, the two volumes,
`iterations`, `final_metric`, `stop_reason`, `quality_flags`, `elapsed_s`. Lengths are
metres, durations seconds.

## Stale results

An edit marks every stored result that was computed from the edited object as invalid, in
the same save as the edit, with the reason. The rule follows
`mri_robot_core.navigation.DEPENDENCY_RULES` from the edited object to everything that
used it, directly or through another result.

| Edit | Marked invalid |
|---|---|
| A fiducial pair added, changed or removed | Every point registration, then the plans that used one |
| A volume replaced or removed | The registrations that used it, then the plans that used those or the volume |
| A target changed or removed | The plans to that target |
| A camera or marker board calibration replaced or removed | The plans that used it |
| The tool transform a plan named | That plan |
| A registration stored again or removed | The plans that used it |

When a registration is marked, the transforms it produced are stored with `valid` false. An
object stored by the edit itself is never marked by that edit, so a new version of a
registration is valid when it is stored. The reason names the chain, for example
`robot_plan:plan-1 is out of date because fiducials -> point_registration:preg-1 changed.`
A `results.invalidated` event lists the marked objects.

A marked result stays stored and readable; `usable` is false and `stale` is true in the
registration answers, and `invalidation` holds the reason. Running the registration again
stores a new, valid version. Reports are not marked: a report is a dated record of the
revisions it names (see [Reports](#reports)).

A job checks its inputs three times: when it is created, when its worker starts and when
its result is committed. An input that changed in between fails the job with
`REVISION_CONFLICT` and nothing is stored.

After a restart, everything committed is as it was: volumes, registrations with their
versions and input revisions, artifacts and invalid marks. A job that was unfinished is
`INTERRUPTED`, has no outputs, and can be run again with `POST /jobs/{job_id}/rerun`; the
rerun uses the stored parameters, so it computes the same result.

## Reports

`POST /projects/{project_id}/reports` (kind `report`, body `{"report_id": "..."}`, the id
optional) renders a report of the project's stored results with
`mri_robot_core.reporting`. Nothing is computed again and no figure is estimated.

* One table row per stored registration: status, failure code, fitted pairs, inliers,
  outliers, RMS fiducial registration error and measured duration.
* The independent-error columns are filled only for a point registration on a volume whose
  origin is `synthetic_phantom`. For imported images they stay empty and the report says
  that it gives no accuracy for imported images.
* Columns that compare with a true transform stay empty: a project holds none.
* Tracking and robot results are listed as not measured: a project stores no table of them.
* The report states whether the project's data is generated, imported or mixed.

The stored report has five files, returned under `artifacts` by `GET
/projects/{project_id}/reports/{report_id}` with their paths:

| Role | Media type | Content |
|---|---|---|
| `html` | `text/html` | One standalone page; it loads nothing from outside itself and prints cleanly |
| `markdown` | `text/markdown` | The portable summary |
| `registration_table` | `text/csv` | The registration rows, units in the column names |
| `gates` | `application/json` | The acceptance gates with their state |
| `environment` | `application/json` | Machine, software versions and the configuration of this report |

`report.input_revisions` are the revisions of the collections the report was rendered from
(volumes, fiducials, targets, both registration collections). `current` is false and
`changed_inputs` names the collections once any of them has changed. Naming an existing
`report_id` stores a new revision of the report. A project without a registration has
nothing to report; the request is refused with `409 INVALID_STATE`.

## Jobs

Long work runs as a job: one child process per job, started from the job description stored
in the database. The request that creates a job returns at once with the job; follow it
through `GET /jobs/{job_id}` or the event stream.

### States

A job is always in exactly one of seven states.

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> RUNNING: a worker slot is free
    QUEUED --> CANCELLED: cancelled before it started
    QUEUED --> FAILED: could not be started
    QUEUED --> INTERRUPTED: service stopped
    RUNNING --> SUCCEEDED: outputs committed
    RUNNING --> FAILED: handler error, worker died, commit refused
    RUNNING --> CANCEL_REQUESTED: cancel
    RUNNING --> INTERRUPTED: service stopped
    CANCEL_REQUESTED --> CANCELLED: worker gone, temporary files removed
    CANCEL_REQUESTED --> FAILED: temporary files could not be removed
    CANCEL_REQUESTED --> INTERRUPTED: service stopped
    SUCCEEDED --> [*]
    FAILED --> [*]
    CANCELLED --> [*]
    INTERRUPTED --> [*]
```

No other change is possible; the database layer refuses it. `SUCCEEDED`, `FAILED`,
`CANCELLED` and `INTERRUPTED` are final. `GET /jobs/{job_id}/transitions` returns the
history with the reason of each change.

The kinds this service runs are `volume_import`, `point_registration`, `image_registration`,
`report` and `robot_plan`. `GET /capabilities` lists every kind with whether this service
queues jobs of it. `robot_execution` is listed as not available as a job: a motion is
supervised by the service itself while it runs. The entry's `note` names the routes that run
and stop it, `POST .../robot/plans/{plan_id}/execute` and `POST .../robot/stop`.

### The job log

Each job has a log file, `$CORTEXNAV_HOME/logs/jobs/<job_id>.log`, with the lines the handler
logged, everything the worker printed and the traceback of a failure.
`GET /jobs/{job_id}/log?lines=200&max_bytes=262144` returns its end: `lines` (oldest first,
at most `lines` of them, read from the last `max_bytes` of the file), `truncated` (the file
holds more), `size_bytes`, `path` and `exists`. A job that has not started a worker has no
log yet: `exists` is false and `lines` is empty.

### What a job may touch

The worker process reads the project as it was when the worker started and writes only
below `tmp/jobs/<job_id>/`. It reports progress, messages and its result to the service
through a pipe. After the worker has exited cleanly, the service moves the output files into
`artifacts/`, lets the job kind's committer store the result objects, and writes all of it
in one manifest save. Either the artifacts and the objects appear together, or nothing does.
Only then does the job become `SUCCEEDED`.

A handler that raises a structured error fails the job with that error. Any other exception
fails it with code `INTERNAL` and the exception type; the traceback goes to the job log and
never into an API answer. A worker that dies fails the job with its exit code.

When a job is created, each input revision it names is compared with the project. A stale
revision is refused with `409 REVISION_CONFLICT` and no job is created.

At most `CORTEXNAV_MAX_WORKERS` jobs run at once. The others wait as `QUEUED` and start in
the order they were created.

### Cancellation

`POST /jobs/{job_id}/cancel` answers with the job in its new state.

* A queued job becomes `CANCELLED` at once and never starts.
* A running job becomes `CANCEL_REQUESTED`. The worker is asked to stop; a handler that
  checks for cancellation between steps stops within one step. After
  `CORTEXNAV_CANCEL_GRACE_S` the worker's whole process group is sent `SIGTERM`, and after a
  further `CORTEXNAV_TERMINATE_GRACE_S` `SIGKILL`.
* The job becomes `CANCELLED` only when the worker process is confirmed gone and its
  temporary directory has been removed. Nothing a cancelled job wrote is committed.
* Cancelling a job twice is harmless. Cancelling a finished job is refused with
  `409 INVALID_STATE`.

### Shutdown and restart

On `SIGINT` or `SIGTERM` the service stops accepting connections, stops every job, ends the
event streams and exits. Queued and running jobs become `INTERRUPTED`; their workers are
stopped with the same escalation as a cancellation, with `CORTEXNAV_SHUTDOWN_GRACE_S` for
the first step, and the service does not exit before they are gone.

When the service is killed, its workers are killed by the kernel with it. The next start on
the same home directory then

1. marks every job that was `QUEUED`, `RUNNING` or `CANCEL_REQUESTED` as `INTERRUPTED`,
2. kills a worker that is still alive, after checking that the process really is that
   job's worker,
3. removes the temporary directories of those jobs.

Everything that was committed before the stop is kept: projects, edits, finished jobs, their
artifacts and the whole event history. An interrupted job is never reported as successful
and has no outputs.

`POST /jobs/{job_id}/rerun` creates a new job from the stored kind, parameters and input
revisions of a finished job; the new job names the old one in `rerun_of_job_id`. When an
input has changed since, the rerun is refused with `409 REVISION_CONFLICT`; send
`{"use_current_inputs": true}` to run on the current revisions instead. The old job stays
as it is.

## Events

Everything that changes is recorded as an event in an append-only table: a sequence number
that only grows, a UTC timestamp, the project, the job where there is one, a dotted type, a
small JSON payload (at most 65536 bytes) and the trace identifier of the request that
caused it.

| Type | When |
|---|---|
| `project.created`, `project.opened`, `project.saved` | project lifecycle |
| `target.created`, `target.updated`, `target.deleted`, `fiducials.replaced` | edits |
| `results.invalidated` | an edit or a job made stored results invalid; the payload lists them with reasons |
| `job.state_changed` | every state change, with `from_state`, `to_state`, `reason` and, for a failure, the error |
| `job.started` | the handler has started in its worker; with the process id and the start latency |
| `job.progress` | fraction between 0 and 1 and a short message; reports of a job are merged to at most one event per 0.1 s, and the newest report is always delivered |
| `job.message` | a message of the handler (`source: job`) or about the job (`source: service`) |
| `job.summary` | the small result summary of a succeeded job |

`GET /projects/{project_id}/events` is a Server-Sent Events stream:

```text
retry: 2000
: connected

id: 41
event: job.progress
emitted-ns: 73420019331245
data: {"sequence":41,"timestamp_utc":"...","project_id":"...","job_id":"...","type":"job.progress","payload":{...},"trace_id":"..."}

: keep-alive
```

* `id` is the sequence number. `emitted-ns` is the service's raw monotonic clock reading at
  the moment of the commit; a client on the same machine can subtract it from its own
  reading to get the delivery latency. Replayed events of an earlier service run carry no
  `emitted-ns`.
* The stream first replays stored events, then continues live. Without a position it starts
  at the first event of the project.
* To continue after a disconnect, send the last sequence number received in the
  `Last-Event-ID` header (browsers do this by themselves) or as the query parameter
  `last_event_id`; the query parameter wins when both are present. The stream then starts
  with the next event. Nothing is lost and nothing is repeated, because the table is the
  source and the sequence numbers survive a restart.
* A comment line is sent after `CORTEXNAV_SSE_KEEPALIVE_S` of silence.
* At shutdown the stream delivers what is stored, sends the comment
  `: the service is shutting down; reconnect with Last-Event-ID`, and ends.
* Each client is served on its own from the table. A client that stops reading delays only
  itself.

## Errors

Every failure has the same body, whatever the route:

```json
{
  "error": {
    "code": "REVISION_CONFLICT",
    "message": "target:T-entry is at revision 3, but the edit was made against revision 2.",
    "affected": "target:T-entry",
    "recoverable": true,
    "action": "Reload the current state and apply the edit to the latest revision.",
    "details": {"expected_revision": 2, "current_revision": 3},
    "trace_id": "5b1c0e0f9a7e4c5e8d1f2a3b4c5d6e7f"
  }
}
```

`code` decides the HTTP status. `affected` names the object or the request field, such as
`body.position_m` or `target:T-entry`. `recoverable` says whether following `action` and
repeating the request can succeed.

| Situation | Status | Code |
|---|---|---|
| Unknown project, target, job, artifact or route | 404 | `NOT_FOUND` |
| Request body, query or header not valid | 422 | `INVALID_INPUT` |
| HTTP method not offered by the route (with an `Allow` header) | 405 | `INVALID_INPUT` |
| Edit against a stale revision | 409 | `REVISION_CONFLICT` |
| Operation not possible in the object's state | 409 | `INVALID_STATE` |
| Path outside the data roots | 403 | `PATH_NOT_ALLOWED` |
| No marker found near a click | 422 | `FIDUCIAL_NOT_FOUND` |
| A point or volume named in the wrong frame | 422 | `FRAME_MISMATCH` |
| A stored file is missing | 404 | `ARTIFACT_MISSING` |
| A stored file no longer matches its hash | 500 | `ARTIFACT_CORRUPTED` |
| Unexpected failure | 500 | `INTERNAL` |

An unexpected failure is logged with its traceback under the trace identifier; the answer
carries the identifier and no internals.

Every request may send an `X-Trace-Id` header (up to 64 characters of letters, digits, `-`,
`_` and `.`, starting with a letter or digit); otherwise the service makes one. The
identifier is returned in the same response header and attached to the log lines, the jobs
and the events the request caused.

## The robot bridge

`mri_robot_service.bridge_client.BridgeClient` is the typed client for the robot bridge's
HTTP interface, which is defined in `interfaces/robot_bridge_v1.yaml`. It has one method
per operation (`health`, `state`, `robot_model`, `put_scene`, `create_plan`, `execute_plan`,
`stop`, `events`) and one model per document, and it only talks to a loopback address.

* The bridge cannot be reached, does not answer in time, or answers with something that is
  not the interface: `BRIDGE_UNAVAILABLE`, with `details.reason` `connection_failed`,
  `no_answer` or `unexpected_response`.
* The bridge refuses a request: its code becomes a CortexNav code and its message, affected
  field, recoverable flag and action are kept. `details.bridge_code` holds the bridge's own
  code, and `details.bridge` what the bridge sent with the error, such as the plan document
  of a failed plan.

| Bridge code | CortexNav code |
|---|---|
| `INVALID_INPUT`, `PAYLOAD_TOO_LARGE` | `INVALID_INPUT` |
| `NOT_FOUND`, `PLAN_NOT_FOUND` | `NOT_FOUND` |
| `ROBOT_NOT_READY` | `ROBOT_NOT_READY` |
| `ROBOT_BUSY` | `INVALID_STATE` |
| `BRIDGE_UNAVAILABLE` | `BRIDGE_UNAVAILABLE` |
| `SCENE_REVISION_MISMATCH` | `REVISION_CONFLICT` |
| `SCENE_REJECTED` | `SCENE_NOT_LOADED` |
| `TARGET_UNREACHABLE` | `TARGET_UNREACHABLE` |
| `PLAN_INVALIDATED` | `PLAN_INVALIDATED` |
| `METHOD_NOT_ALLOWED`, `EXECUTION_FAILED`, `INTERNAL_ERROR` | `INTERNAL` |

Requests that change nothing in the bridge (health, state, robot model, events) are repeated
after a transport failure. Replacing the scene and stopping are repeated only when no
connection could be made, so the bridge never saw the request. Planning and executing are
never repeated: when such a request gets no answer, the error says that the bridge may have
received it, and the caller reads the robot state before deciding what to do.

`GET /health` asks the bridge for its health once, with a quarter of a second for the
connection and for the answer, and reports the result under `robot`: whether the bridge
answered, whether the robot stack is ready, what is missing, and the identity of the
hardware backend. The service's own `status` does not depend on it. `GET /capabilities`
reports the robot backend and its planners under `robot`, or `null` while the bridge does
not answer.

## Adding a job kind

A job kind is a handler that does the work in the worker process and, when the result is
more than files, a committer that stores it.

1. Add the kind to `JobKind` in `mri_robot_core.models` if it is new.
2. Write the handler. It receives a `JobContext` and returns a `JobResult`.

   ```python
   from mri_robot_service.jobs import JobContext, JobResult


   def run(context: JobContext) -> JobResult:
       volume = context.project.manifest.volumes[context.parameters["volume_id"]]
       out = context.temp_dir / "resampled.nii.gz"
       for step in range(steps):
           context.raise_if_cancelled()
           ...  # the computation
           context.report_progress((step + 1) / steps, f"level {step + 1} of {steps}")
       return JobResult(
           files=(
               context.output_file(
                   "resampled_volume",
                   "resampled.nii.gz",
                   media_type="application/gzip",
                   extension="nii.gz",
               ),
           ),
           data={"transform": ...},  # handed to the committer, any size
           summary={"final_metric": ...},  # small, sent with the job's last event
       )
   ```

   The handler reads the project through `context.project`, writes only below
   `context.temp_dir`, calls `context.raise_if_cancelled()` between steps, and raises
   `CortexNavError` for failures the user can act on.
3. Write the committer if the result has objects. It runs in the service, inside the
   manifest save that also commits the files.

   ```python
   from mri_robot_service.jobs import CommitContext


   def commit(context: CommitContext) -> dict[str, str]:
       artifact = context.artifacts["resampled_volume"]
       stored = context.editor.put(
           build_result(context.job, context.data, artifact), expected_revision=0
       )
       return {"image_registration": stored.id}
   ```

   It returns the role and id of each stored object; they become the job's `output_ids`.
   Raising a `CortexNavError` refuses the commit: the job fails and nothing is stored.
4. Register both by import path in `default_registry()` in `mri_robot_service/jobs.py`:

   ```python
   registry.register(
       JobKind.IMAGE_REGISTRATION,
       "mri_robot_service.handlers.image_registration:run",
       committer="mri_robot_service.handlers.image_registration:commit",
   )
   ```

   Import paths are used because the handler is loaded in the worker process, not in the
   service.
5. Add the route that creates the job. It validates the request and calls
   `services.engine.submit(project_id=..., kind=..., parameters=..., input_revisions=...,
   trace_id=...)`, which checks the input revisions and returns the queued job.
6. Test it through the running service: success with committed outputs, a structured
   failure, cancellation in the middle of the computation, and a rerun.

`GET /capabilities` lists every job kind with `available`, true when a handler is registered
for it, and `note`, which says how the work is done when it is not done by a job.

## Routes

Every route answers JSON unless the table says otherwise. Every error has the body described
under [Errors](#errors). Lengths are metres, durations seconds. Field lists name the main
fields; the complete schemas are in `interfaces/service_v1.json` under the names in
parentheses. A `?` marks an optional field.

### Service

| Method and path | Request | Response |
|---|---|---|
| `GET /health` | none | 200 (`Health`): `status`, `version`, `pid`, `uptime_s`, `database`, `jobs`, `robot`, `event_stream_clients` |
| `GET /capabilities` | none | 200 (`Capabilities`): `volume_formats`, `imaging`, `registration`, `reports`, `phantom_design`, `job_kinds`, `backend`, `runtime_versions`, `robot`, `clock`, `data_roots`, `limits` |
| `GET /phantom/design` | none | 200 (`PhantomDesignView`): `id`, `revision`, `sha256`, `frame`, `fiducials[{id, label, position_m}]`, `targets[...]` |

`/capabilities` holds, under `imaging`: the formats, the affine selections and unit
overrides, the importer settings with their defaults, the accepted DICOM SOP classes and
transfer syntaxes, the voxel types, the data origins and the stored files. Under
`registration`: the point methods and defaults, the image transform, metric, optimiser,
interpolators and defaults, the image backend with its version, the statuses, the quality
checks and the artifact roles. Under `reports`: the files of a report and the renderer.
`runtime_versions` names the version of every library the results depend on. A part is
`null` when no handler is registered for it.

### Projects

| Method and path | Request | Response |
|---|---|---|
| `GET /projects` | none | 200 (`ProjectList`): `projects[{id, name, path, ...}]` |
| `POST /projects` | `{name, project_id?}` | 201 (`ProjectDetail`) |
| `POST /projects/open` | `{path, verify?}` | 200 (`ProjectDetail`) |
| `GET /projects/{project_id}` | query `include_manifest?` | 200 (`ProjectDetail`): `id`, `name`, `path`, `generation`, `status`, `counts`, `collection_revisions`, `object_revisions`, `invalidations`, `integrity`, `latest_event_sequence`, `manifest` |
| `POST /projects/{project_id}/save` | none | 200 (`SaveReport`): `generation`, `manifest_sha256`, `duration_s` |
| `GET /projects/{project_id}/integrity` | query `mode?` (`hash` or `presence`) | 200 (`IntegrityReport`): `artifact_count`, `issues[]`, `unavailable_objects[]` |
| `GET /projects/{project_id}/lineage` | query `key` (an object key such as `volume:vol_t1`) | 200 (`LineageReport`): `revision`, `job_id`, `parameters`, `inputs[]`, `inputs_changed`, `artifact_ids`, `valid`, `invalid_reason`, `available` |

### Volumes

| Method and path | Request | Response |
|---|---|---|
| `POST /projects/{project_id}/volumes/import` | `{path, role, volume_id?, label?, data_origin?, affine_selection?, unit_override?, settings?, series_key?, expected_revision?}` | 202 (`Job`); on success `output_ids` holds `volume`, `voxels`, `nifti` |
| `GET /projects/{project_id}/volumes/series` | query `path` | 200 (`DicomSeriesList`): `path`, `series[{series_key, file_count, shape_ijk, spacing_m, supported, unsupported_code, unsupported_reason, ...}]` |
| `GET /projects/{project_id}/volumes` | none | 200 (`VolumeList`): `collection_revision`, `volumes[VolumeView]` |
| `GET /projects/{project_id}/volumes/{volume_id}` | none | 200 (`VolumeView`): `volume` (`id`, `revision`, `frame`, `shape_ijk`, `dtype`, `affine_ras_m_from_voxel`, `original_affine_from_voxel`, `original_convention`, `original_units`, `source_format`, `data_origin`, `import_policy`, `import_decisions`, `content_hash`, `metadata`), `role`, `spacing_m`, `valid`, `available`, `artifacts{voxels, nifti}`, `nifti_path`, `import_job_id` |

### Targets and fiducials

| Method and path | Request | Response |
|---|---|---|
| `GET /projects/{project_id}/targets` | none | 200 (`TargetList`): `collection_revision`, `targets[]` |
| `POST /projects/{project_id}/targets` | `{label, frame, position_m, source_volume_id, id?, role?, source_markup_id?}` | 201 (`TargetEnvelope`): `target`, `collection_revision`, `valid` |
| `GET /projects/{project_id}/targets/{target_id}` | none | 200 (`TargetEnvelope`) |
| `PUT /projects/{project_id}/targets/{target_id}` | `{expected_revision, label, frame, position_m, source_volume_id, role?, source_markup_id?}` | 200 (`TargetEnvelope`) |
| `DELETE /projects/{project_id}/targets/{target_id}` | query `expected_revision` | 200 (`TargetDeleted`): `deleted_id`, `last_revision`, `collection_revision` |
| `GET /projects/{project_id}/fiducials` | none | 200 (`FiducialSet`): `collection_revision`, `pairs[]` |
| `PUT /projects/{project_id}/fiducials` | `{expected_revision, pairs[{id, label, image_point{frame, position_m, provenance, source_volume_id?, source_markup_id?, covariance_m2?, included?}, phantom_point? (same fields) or phantom_fiducial_id?, included?, evaluation_only?, weight?, measurement?}]}` | 200 (`FiducialSet`) |
| `POST /projects/{project_id}/fiducials/localize` | `{volume_id, position_m, frame?, radius_m?, polarity?, id?, label?}` | 200 (`FiducialLocalizationView`): `localization`, `volume_id`, `volume_revision`, `elapsed_s` |

### Registrations and reports

| Method and path | Request | Response |
|---|---|---|
| `POST /projects/{project_id}/registrations/points` | `{registration_id?, image_frame?, method?, min_pairs?, max_fre_m?, ransac_threshold_m?, ransac_iterations?, ransac_seed?, bootstrap_samples?, bootstrap_seed?, additional?, evaluate_targets?, expected_fiducials_revision?}` | 202 (`Job`); on success `output_ids` holds `registration`, `measurements` and, with a transform, `T_phantom_from_image` |
| `POST /projects/{project_id}/registrations/images` | `{moving_volume_id, fixed_volume_id?, registration_id?, shrink_factors?, smoothing_sigmas_m?, sampling_fraction?, seed?, max_iterations?, interpolator?, additional?, initial_T_image_moving_from_image_reference?, overlay_tiles?, expected_fixed_revision?, expected_moving_revision?}` | 202 (`Job`); on success `output_ids` holds `registration`, the artifact roles and, with transforms, `T_image_moving_from_image_reference` and `T_image_reference_from_image_moving` |
| `GET /projects/{project_id}/registrations` | none | 200 (`RegistrationList`): `point_registrations[]`, `image_registrations[]` |
| `GET /projects/{project_id}/registrations/points/{registration_id}` | none | 200 (`PointRegistrationView`): `registration`, `usable`, `stale`, `error_code`, `invalidation`, `T_phantom_from_image`, `independent_error`, `independent_error_absent_reason`, `evaluation_pair_ids`, `evaluation_target_ids`, `phantom_design`, `elapsed_s`, `artifacts{measurements}` |
| `GET /projects/{project_id}/registrations/images/{registration_id}` | none | 200 (`ImageRegistrationView`): `registration`, `usable`, `stale`, `error_code`, `invalidation`, `T_image_moving_from_image_reference`, `T_image_reference_from_image_moving`, `elapsed_s`, `artifacts{role: {artifact, path, available}}` |
| `POST /projects/{project_id}/reports` | `{report_id?}` | 202 (`Job`); on success `output_ids` holds `report` and the five file roles |
| `GET /projects/{project_id}/reports` | none | 200 (`ReportList`): `reports[ReportView]`, newest first |
| `GET /projects/{project_id}/reports/{report_id}` | none | 200 (`ReportView`): `report` (`id`, `revision`, `title`, `kind`, `input_revisions`, `summary`, `job_id`, `created_utc`), `current`, `changed_inputs`, `artifacts{html, markdown, registration_table, gates, environment}` |

### Jobs, events and artifacts

| Method and path | Request | Response |
|---|---|---|
| `GET /projects/{project_id}/jobs` | query `state?`, `limit?` | 200 (`JobList`): `jobs[]`, newest first |
| `GET /jobs/{job_id}` | none | 200 (`Job`): `id`, `kind`, `state`, `progress`, `progress_message`, `parameters`, `input_revisions`, `output_ids`, `artifact_ids`, `error`, `rerun_of_job_id`, the timestamps |
| `GET /jobs/{job_id}/transitions` | none | 200 (`JobTransitions`): `transitions[{from_state, to_state, reason, ...}]` |
| `GET /jobs/{job_id}/log` | query `lines?`, `max_bytes?` | 200 (`JobLog`): `path`, `exists`, `size_bytes`, `truncated`, `lines[]` |
| `POST /jobs/{job_id}/cancel` | none | 202 (`Job`) in its new state |
| `POST /jobs/{job_id}/rerun` | `{use_current_inputs?}` or no body | 202 (`Job`), the new job |
| `GET /projects/{project_id}/events` | query `last_event_id?`, header `Last-Event-ID?` | 200 `text/event-stream` |
| `GET /projects/{project_id}/artifacts` | none | 200 (`ArtifactList`): `artifacts[ArtifactView]` |
| `GET /projects/{project_id}/artifacts/{artifact_id}` | none | 200 (`ArtifactView`): `artifact`, `path`, `available`, `problem`, `dependants`, `inline_download` |
| `GET /projects/{project_id}/artifacts/{artifact_id}/content` | none | 200, the file with its media type, checked against its hash |

A client on the same machine reads large files, such as volumes and overlays, from `path`.
The download route is for small files and refuses anything larger than
`CORTEXNAV_ARTIFACT_INLINE_MAX_BYTES`.

### Tracking, navigation and robot

These routes are served by the live side of the service. Their behaviour is described in
[tracking](tracking.md), [navigation](navigation.md) and [robot](robot.md).

| Method and path | Request | Response |
|---|---|---|
| `GET /projects/{project_id}/tracking` | none | 200 (`TrackingStatus`) |
| `POST /projects/{project_id}/tracking/start` | (`TrackingStart`) | 200 (`TrackingStatus`) |
| `POST /projects/{project_id}/tracking/stop` | none | 200 (`TrackingStatus`) |
| `POST /projects/{project_id}/tracking/simulation` | (`TrackingSimulation`) | 200 (`TrackingStatus`) |
| `GET /projects/{project_id}/tracking/samples` | none | 200 (`TrackingSamples`) |
| `GET /projects/{project_id}/tracking/frame` | none | 200 `image/png` |
| `GET /projects/{project_id}/tracking/frame/markers` | none | 200 (`TrackingFrameMarkers`) |
| `GET /projects/{project_id}/navigation` | query `target_id?`, `standoff_m?`, `approach_direction?` | 200 (`NavigationView`) |
| `GET /projects/{project_id}/navigation/display` | query `mesh_max_deviation_m?` | 200 (`NavigationDisplay`) |
| `GET /projects/{project_id}/navigation/setup` | none | 200 (`NavigationSetup`) |
| `PUT /projects/{project_id}/navigation/setup` | (`NavigationSetupRequest`) | 200 (`NavigationSetup`) |
| `GET /projects/{project_id}/robot` | none | 200 (`RobotView`) |
| `GET /projects/{project_id}/robot/plans` | none | 200 (`PlanList`) |
| `POST /projects/{project_id}/robot/plans` | (`PlanRequestBody`) | 202 (`PlanSubmitted`) |
| `GET /projects/{project_id}/robot/plans/{plan_id}` | none | 200 (`PlanView`) |
| `POST /projects/{project_id}/robot/plans/{plan_id}/execute` | none | 202 (`ExecutionStarted`) |
| `POST /projects/{project_id}/robot/stop` | (`StopRequestBody`) or no body | 200 (`StopView`) |

## Tests and measurements

```bash
python -m pytest tests/unit/project tests/integration -q
```

The integration tests start the real service process on a free loopback port with a
temporary home directory and drive it over HTTP; jobs run in real child processes. The
imaging tests generate the phantom dataset into a temporary data root and import it through
the service, from NIfTI and from DICOM; they read only the files an operator would have
(the images, the phantom design and the annotations). The engine tests register test-only
handlers that live in the test folder. The bridge client is tested against a local stand-in
server that answers with the documents recorded in the interface file.

The run ends with a "service measurements" section: job start latency, event delivery
latency, cancellation times, save and reopen times of a project with two volumes, and the
times from request to finished job for an import, a point registration, an image
registration and a report. The figures are those of the machine the tests ran on.
