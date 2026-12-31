# CortexNav design direction

Agreed with the project owner on 2026-12-30. This file is the source of truth for how the Slicer module and the HTML benchmark report look and read. `UI-RULES.md` gives the general rules; where the two differ for this product, this file wins. Do not overwrite it without the owner's say-so.

## Direction

- **Product**: a navigation workbench for researchers carrying an MRI target into robot space.
- **Character**: precise, instrumented, legible. An instrument console with the readability of clinical imaging software.
- **World**: navigation consoles, metrology readouts, lab bench instruments.
- **Moments**: the MRI slices and the 3D navigation scene (target, surface point, pointer ray, standoff pose); and the coordinate-frame chain table.
- **Signature**: every transform in the chain is a row with its source, its age where that applies, and its validity, so a broken link is visible at a glance.

## Slicer application

The module is built from native Slicer and Qt controls and follows whichever Slicer theme is active, light or dark. It never sets its own window colours.

**Focus**
- The slice views and the 3D view are the visual focus. The module panel supports them and does not compete with them.

**Workflow**
- Controls are grouped along the workflow, in this order: Import, Register, Track, Plan, Execute. Project sits before them and Results after.
- The spec's eight panels map onto that order: Project; Volumes (Import); Targets and fiducials, Registration (Register); Tracking (Track); Navigation (Plan); Robot (Execute); Results.

**Status strip**
- A compact status area stays visible above the workflow sections whatever section is open. It shows four things: registration quality, tracking freshness, robot readiness, plan validity.
- Each status is an icon, a word and a colour together. Colour is never the only signal.
- The states are: valid, stale, failed, unavailable, and working. "Unavailable" (no data yet, or a service not reachable) is visually distinct from "failed".

**Frame chain**
- The coordinate-frame chain is a table. One row per transform: name (`T_base_from_camera`), source, version, age where applicable, validity.
- A row that breaks the chain is marked, and the reason is given in words.

**Colour**
- Neutral surfaces come from Slicer's palette.
- One accent, cyan, used only for the selected target and the pointer ray, in the 3D and slice views and in the matching table row.
- Status colours are used only for validity.
- Scene colours for the other markups are fixed and listed in the module's style constants so the legend, the views and the report agree: fiducials, evaluation targets, the surface point, the standoff pose, the phantom, the robot.

**Numbers**
- Numeric readouts are monospaced, right-aligned on the decimal point, with explicit units in the header or beside the value.
- Ordinary labels stay in the native interface font.
- The interface shows millimetres and degrees for people (Slicer's convention); the API and files stay in metres. Every readout names its unit and its frame.
- Voxel indices, image physical coordinates and robot coordinates are never shown in the same column.

**Words**
- Controls describe the scientific task ("Register fiducials", "Plan approach"), not class names.
- A failure says what happened and how to recover, using the service's structured error: explanation, affected object, suggested action. The error code is shown small, for support.
- Every panel has an empty state that says what is needed next.
- No exclamation marks, greetings or hype words. Sentence case. No trailing full stops on labels and buttons.

**Detail on demand**
- Full matrices, processing configuration and verbose logs sit in collapsible sections, closed by default.

**Always labelled**
- Generated phantom data versus imported real images.
- Kinematic mock-hardware execution versus physical hardware. The Robot section carries the label "Kinematic simulation (mock hardware)" permanently.
- A fitted fiducial versus an independent evaluation target.
- A valid registration versus one invalidated by an edit.
- The target point versus the commanded TCP standoff.

**Behaviour**
- No slow work in GUI callbacks. Long actions show progress and a working Cancel.
- `STOPPING` is shown until the robot acknowledges. A lost connection shows as "unavailable" and never freezes the window.

## HTML benchmark report

- Light, publication-style, single column of readable width; prints cleanly on A4 and Letter.
- Leads with measured results, test conditions and failures. Failures are never folded away.
- Every plot and table carries units, sample counts and the fixture or seed set it came from. Per-case results are included.
- One neutral ramp, one accent for the series that matters in each chart, status colour only for pass, fail and blocked, each paired with a word.
- Raw configuration and detailed diagnostics are in expandable sections (`<details>`), which print expanded.
- Self-contained: no external fonts, scripts or network requests. System font stack; tabular numerals for all figures.
- Every number comes from the CSV and JSON results of an actual run. Nothing is typed in by hand.

## Tokens

| Token | Value | Use |
|---|---|---|
| Accent | `#16B8D4` on dark, `#0E7C91` on light | Selected target, pointer ray |
| Valid | `#2E9E6B` | With a check icon and the word |
| Stale | `#C98A1B` | With a clock icon and the word |
| Failed | `#D1453B` | With a cross icon and the word |
| Unavailable | theme's disabled text colour | With a dash icon and the word |
| Fiducial (included) | `#E8C547` | Markups |
| Fiducial (excluded) | `#8A8A8A` | Markups |
| Evaluation target | `#B07CD8` | Markups |
| Surface point | `#F2F2F2` on dark views | Markups |
| Standoff pose | `#F08A3C` | Markups and TCP glyph |
| Phantom surface | `#9AA7B1` at 30% opacity | Model |
| Robot | `#C9CED3` | Model |
| Other navigation target | `#DADFE4` on dark views | Markups; neutral, so that only the selected target carries the accent |
| Workcell | `#6E747C` at 35% opacity | Table, camera and mounts; context that must not compete with the phantom |
| 3D view background | `#1E2126` | The same as in RViz; the user's own background, box and axis labels come back when the module's scene is closed |
| Spacing | 4 px grid: 4, 8, 12, 16, 24 | Panel layout |
| Numeric font | The platform's monospace (`QFontDatabase.FixedFont`) | Readouts and tables |
| Report width | 960 px maximum | HTML report |

Contrast for every text colour is checked against both Slicer themes before a colour is used for text.
