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
stored results an edit invalidates.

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
| `job.progress` | fraction between 0 and 1 and a short message |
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
| Unexpected failure | 500 | `INTERNAL` |

An unexpected failure is logged with its traceback under the trace identifier; the answer
carries the identifier and no internals.

Every request may send an `X-Trace-Id` header (up to 64 characters of letters, digits, `-`,
`_` and `.`, starting with a letter or digit); otherwise the service makes one. The identifier is returned in the same
response header and attached to the log lines, the jobs and the events the request caused.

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
           files=(context.output_file("resampled_volume", "resampled.nii.gz",
                                      media_type="application/gzip", extension="nii.gz"),),
           data={"transform": ...},        # handed to the committer, any size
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
       stored = context.editor.put(build_result(context.job, context.data, artifact),
                                   expected_revision=0)
       return {"image_registration": stored.id}
   ```

   It returns the role and id of each stored object; they become the job's `output_ids`.
   Raising a `CortexNavError` refuses the commit: the job fails and nothing is stored.
4. Register both by import path in `default_registry()` in `mri_robot_service/jobs.py`:

   ```python
   registry.register(JobKind.IMAGE_REGISTRATION,
                     "mri_robot_service.handlers.image_registration:run",
                     committer="mri_robot_service.handlers.image_registration:commit")
   ```

   Import paths are used because the handler is loaded in the worker process, not in the
   service.
5. Add the route that creates the job. It validates the request and calls
   `services.engine.submit(project_id=..., kind=..., parameters=..., input_revisions=...,
   trace_id=...)`, which checks the input revisions and returns the queued job.
6. Test it through the running service: success with committed outputs, a structured
   failure, cancellation in the middle of the computation, and a rerun.

`GET /capabilities` lists every job kind and whether a handler is registered for it.

## Routes

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness of the process and its database; robot readiness in its own field |
| `GET /capabilities` | Formats, job kinds, backend identities, runtime versions, clock, limits |
| `GET /projects`, `POST /projects` | List known projects; create one |
| `POST /projects/open` | Open an existing project directory |
| `GET /projects/{project_id}` | Status, counts, revisions, integrity and, unless left out, the manifest |
| `POST /projects/{project_id}/save` | Write a checkpoint of the manifest |
| `GET /projects/{project_id}/integrity` | Check the artifacts by presence or by hash |
| `GET /projects/{project_id}/lineage` | Inputs, configuration and job of a stored object |
| `GET`, `POST /projects/{project_id}/targets` | List targets; create one |
| `GET`, `PUT`, `DELETE /projects/{project_id}/targets/{target_id}` | Read, replace, delete a target |
| `GET`, `PUT /projects/{project_id}/fiducials` | Read or replace the fiducial correspondences |
| `GET /projects/{project_id}/jobs` | List the jobs of a project, newest first, optionally by state |
| `GET /jobs/{job_id}`, `GET /jobs/{job_id}/transitions` | A job; its state history |
| `POST /jobs/{job_id}/cancel`, `POST /jobs/{job_id}/rerun` | Cancel; run again as a new job |
| `GET /projects/{project_id}/events` | Event stream |
| `GET /projects/{project_id}/artifacts` | Artifact metadata with availability and dependants |
| `GET /projects/{project_id}/artifacts/{artifact_id}` | Metadata of one artifact |
| `GET /projects/{project_id}/artifacts/{artifact_id}/content` | Download a small artifact, checked against its hash |

All lengths in requests and answers are metres.

## Tests and measurements

```bash
python -m pytest tests/unit/project tests/integration -q
```

The integration tests start the real service process on a free loopback port with a
temporary home directory and drive it over HTTP; jobs run in real child processes. The
handlers they register are test-only and live in the test folder. The bridge client is
tested against a local stand-in server that answers with the documents recorded in the
interface file.

The run ends with a "service measurements" section: job start latency, event delivery
latency, cancellation times, and save and reopen times of a project with two volumes. The
figures are those of the machine the tests ran on.
