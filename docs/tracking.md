# Camera tracking

`mri_robot_tracking` finds an ArUco board in camera images, estimates its pose, and decides at every moment whether that pose may be used. The images come from a synthetic camera that renders them from known phantom poses. The tracker receives images and calibration only; the true poses are written to a separate place and read only by tests and benchmarks.

All performance figures on this page are for synthetic images. They say nothing about a physical camera, board or room.

## Frames

**`camera`** is OpenCV's optical frame: origin at the optical centre, `+x` right in the image, `+y` down, `+z` forward. Image points are in pixels with the centre of the top-left pixel at `(0, 0)`. The anatomical LPS/RAS flip belongs to image volumes. It is never applied to camera, board, phantom or robot coordinates.

**`marker_board`** has its origin at the outer top-left corner of the first marker, as the printed face is read. `+x` runs along the first row, `+y` down the columns, and `+z` into the board, away from the viewer. Units are metres. Marker `n` sits in column `n mod 5`, row `n div 5`. Its four object points run top-left, top-right, bottom-right, bottom-left, the order in which ArUco reports image corners. This is the layout of `cv2.aruco.GridBoard`, and a test compares the two.

**The chain** to the robot, with every link named and inspectable:

```
T_base_link_from_phantom = T_base_link_from_camera        (camera extrinsic, versioned)
                         @ T_camera_from_marker_board     (tracking sample, transient)
                         @ T_marker_board_from_phantom    (board mount, versioned)
```

`calibration.base_link_from_phantom` resolves it through the frame graph and keeps the sample's acquisition time.

## Calibration

`fixtures/manifests/tracking_default.json` holds the camera intrinsics and distortion, the board, the two fixed transforms, the tracker's thresholds, the cadence and the visibility regime. Each calibration has an id and a version. Tracking samples refer to them by id and never contain them.

Loading refuses, with `CALIBRATION_INVALID`:

- a transform that is not rigid, has the wrong frames, or is longer than a bench allows (5 m for the camera, 1 m for the board mount), which catches millimetres passed as metres;
- non-positive focal lengths, a field of view outside 10 to 130 degrees, focal lengths that differ by more than 25%, a principal point more than a quarter of the image from its centre, or a distortion model that cannot be inverted over the whole image;
- a marker length outside 5 mm to 0.5 m, a separation outside 0.1 to 2 marker lengths, an unknown dictionary, an id the dictionary lacks, or a marker count that does not match the grid;
- content that does not match the recorded SHA-256.

The checksum matters because a uniformly wrong board size cannot be seen in an image: a board 10% larger and 10% farther away looks the same. A recorded sequence stores the same checksum and is refused if it is replayed with another calibration. After an intended change, give the calibration a new id or version and store the new value of `calibration.calibration_fingerprint`.

## The frozen fixture

| Item | Value |
|---|---|
| Image | 960 x 720 px, 8-bit grey |
| Intrinsics | fx 902.4, fy 899.1, cx 486.3, cy 352.8 px |
| Distortion (k1, k2, p1, p2, k3) | -0.12, 0.05, 0.0006, -0.0004, 0 |
| Board | `DICT_4X4_50`, 5 x 4 markers, ids 0 to 19, 30 mm markers, 8 mm apart, 12 mm white margin |
| Marker plate | 0.206 x 0.168 m: the 0.182 x 0.144 m grid plus the margin on every side. Pose below |
| Camera | At (0.604, 0.658, 0.597) m in `base_link`, looking down, 0.72 m from the board's centre. Pose below |
| Cadence | 20 Hz |
| Marker size in the image | Shortest side of a visible marker 24 to 29 px in the declared-visible frames |
| Viewing angle | 36 to 45 degrees between the board's normal and the line of sight in those frames |

Poses for anything that has to place the plate or the camera, such as a collision scene. Quaternions are `(x, y, z, w)`:

| Pose | Position, m | Quaternion |
|---|---|---|
| Centre of the plate's printed face in `phantom`, axes as `marker_board` | (0.012, 0.247, -0.082) | (0.99937, 0.03492, 0.00331, -0.00536) |
| Origin of `marker_board` in `phantom` | (-0.08380, 0.31247, -0.08188) | the same |
| `camera` in `base_link` (optical centre and optical axes) | (0.604, 0.658, 0.597) | (0.17512, 0.93042, -0.31804, -0.05014) |

The plate lies face up, turned 4 degrees about the vertical with tilts of 0.6 and -0.4 degrees. The 0.206 m side runs along the board's `+x`, the 0.168 m side along its `+y`. The board's `+z` points into the plate, so its thickness extends that way. The thickness and the size of the camera body are not part of this model; a collision scene has to declare its own.

A view is **declared visible** from the true geometry alone, whatever the detector does: at least 6 markers wholly inside the image by 4 px and uncovered, the shortest side at least 18 px, and a viewing angle of at most 65 degrees. The frame must also not be a dropped one.

The board, the camera and the sequences were fixed before the detector was first run on them. The sequences were also run during development: with OpenCV's own corner refiner, the defocused and combined ones failed the reprojection limit, which led to the refinement described below. The refinement was later revised to remove a remaining bias, as described there. It and the ambiguity thresholds were compared on separately seeded poses. No sequence and no frame was changed or left out afterwards.

## From image to pose

1. **Detection.** `cv2.aruco.ArucoDetector` with OpenCV's default parameters. Markers not on the board are ignored, and an id seen twice is discarded.
2. **Corner refinement.** Each marker side is measured at 12 places, a line is fitted with outliers weighted down, and corners are taken where neighbouring lines meet. The edge is placed between the marker's black and white levels, so a wrong black level shifts it. Blur brightens the narrow black border from both sides; the black level is therefore read where the printed pattern behind the border is black too. Reading it in the border itself shifted corners by up to 0.3 px on average in heavily blurred development images. It is now at most 0.1 px. A marker is left out when the white beside one of its sides is darker than beside the others, because something then covers its edge.
3. **Pose.** `solvePnPGeneric` with `SOLVEPNP_IPPE` gives both solutions of the planar problem. Each is refined to its own minimum of the reprojection error with the lens model included.
4. **Per-frame checks**, then the check against recent motion.

Every frame gives one `TrackingSample`. A rejected one has `valid=False`, a reason and an explanation, and keeps its pose for inspection if it had one.

| Reason | Rule | Why this value |
|---|---|---|
| `dropped_frame` | The camera reported a frame without an image | |
| `source_error` | The image has the wrong size or type, or the source failed | The calibration holds for one image size |
| `no_detection` | No board marker decoded | |
| `insufficient_markers` | Fewer than 4 markers (16 corners) | One marker is enough for a pose, but its tilt is poorly determined and one bad corner goes unnoticed |
| `non_finite_pose` | No finite solution | |
| `behind_camera` | Every solution has a point at or behind the optical centre | Physically impossible |
| `high_reprojection_error` | RMS above 1.0 px | About 0.8 mm at the working distance. Clean frames sit near 0.04 px; defocused and noisy ones near 0.22 px |
| `ambiguous_pose` | The second solution's RMS is under 2.0 times the first's, for solutions more than 1 degree apart. The first is raised to at least 0.1 px beforehand | Below a factor of two, noise can swap the order. The floor stops a tiny error from making a tiny gap look large |
| `ambiguous_pose` | The orientation's predicted standard deviation exceeds 0.5 degrees | See below |
| `uncertain_pose` | The predicted standard deviation of the phantom origin's position exceeds 0.5 mm | See "Uncertainty at the phantom" |
| `inconsistent_motion` | Faster than 0.4 m/s or 90 degrees/s since the last accepted frame, plus 3 mm and 2 degrees | Above the speed of someone sliding the phantom by hand. The margins absorb pose noise |

**Why ambiguity needs two rules.** Seen from an angle, the two planar solutions tilt in opposite directions and are told apart by perspective. Seen head-on from far away they can merge into one shallow minimum: there is no second solution left to compare with, yet the tilt is still unknown, and errors of 4 to 8 degrees were seen on development poses at 1.8 to 2.2 m. The second rule propagates the corner error through the projection's derivatives and rejects a view whose tilt is not determined. A test checks the prediction against a noise simulation.

### Uncertainty at the phantom

The pose is used at the phantom, whose origin is 0.26 m from the board's centre. A tilt error of 0.1 degrees moves it by 0.45 mm, so an error that is small on the board can matter there. Every pose therefore comes with a prediction of the error at the phantom origin:

1. The corner noise is estimated from the frame's own reprojection residuals, corrected for the six fitted parameters. It is never taken as less than 0.1 px RMS (0.07 px per coordinate), because a few corners can fit well by chance.
2. The derivatives of the corner positions with respect to the pose turn that noise into a 6x6 covariance of the pose.
3. The covariance is carried along `T_marker_board_from_phantom` to the phantom origin. The result is the root of the summed variances of the three axes, that is, the predicted RMS length of the position error in the camera frame.

The sample carries it as `phantom_position_std_m`. It is empty when there is no pose or the view does not bound the error at all.

**The limit is 0.5 mm** (`max_phantom_position_std_m`). A plan is invalidated when the phantom has moved 2 mm. That compares two tracked poses, the one at planning and the current one, so two poses at the limit differ by 0.7 mm RMS without any movement, about a third of the 2 mm. The rest is left for real movement, registration and the robot. The number follows from the 2 mm limit and was set before the sequences were run with it.

**Is the prediction honest?** All 667 frames of the sequences that gave a pose, including the rejected ones, sorted by predicted value:

| Predicted, mm | Frames | Predicted RMS, mm | Actual RMS error, mm | Within twice the prediction | Largest error, mm |
|---|---|---|---|---|---|
| under 0.1 | 439 | 0.08 | 0.04 | 100% | 0.09 |
| 0.1 to 0.2 | 87 | 0.14 | 0.08 | 100% | 0.34 |
| 0.2 to 0.3 | 99 | 0.24 | 0.21 | 99% | 0.45 |
| 0.3 to 0.5 | 33 | 0.36 | 0.25 | 100% | 0.60 |
| over 0.5 | 9 | 0.63 | 0.61 | 100% | 1.04 |

The prediction is cautious where the floor applies and close elsewhere. A test holds each bin to an actual error of at most 1.3 times the predicted one. On 791 separately seeded poses with harsher covers, 96.5% of errors were within twice the prediction and 99.4% within three times. Of the 645 poses under the limit, one was off by more than 1 mm (1.16 mm).

The prediction covers corner noise only. It does not know about errors in the calibration, a bent board, or a disturbance that shifts many corners together without raising the residuals. The bias in the black level was of that kind: before it was removed, actual errors were typically about twice the predicted ones.

**After a jump**, frames are rejected until 3 in a row agree with one another, and the last of them is accepted. One outlier does not break the track: if the next pose is where the old track could have been, it continues. The allowance for that return does not grow with time, so a jump cannot turn into a slow move by waiting. Accepted poses older than 1 s no longer constrain anything.

**Quality** (0 to 1) is the smallest of four margins: share of markers seen, and the distances to the reprojection, ambiguity and phantom uncertainty limits. It is for display and nothing is gated on it.

**Smoothing** is off by default. When it is on, the sample carries both the raw and the filtered pose, and all checks use the raw one. The filter is first-order with a time constant. With 100 ms at 20 Hz, measured in the tests, it reduces jitter to about half (theory: 0.49) and trails steady motion by 77 ms. On `clean-drift` that lag raises the median position error from 0.02 mm to 1.6 mm, which is most of the 2 mm movement limit for plans, so filtered poses should not be used for that comparison.

## Time and validity

Each frame is stamped once, by its source, with `mri_robot_core.clock.monotonic_ns()`. Waiting in a queue or being processed again never changes the stamp. UTC times are for display.

`TrackingState` holds the newest sample, the newest accepted one and the newest rejected pose. Whether tracking is usable is decided by `mri_robot_core.navigation.assess_tracking`, the same rule that navigation uses, at the moment of asking. `status()` returns its `TrackingAssessment`; `require_valid()` returns the accepted sample or raises the assessment's reason.

- **Age.** The newest accepted **acquisition** must be at most 250 ms old.
- **Not observed.** `no_detection`, `insufficient_markers`, `dropped_frame` and `source_error` say nothing about where the phantom is. The last accepted pose stays usable until it is 250 ms old.
- **Rejected pose.** Any other reason, such as `ambiguous_pose`, `uncertain_pose` or `inconsistent_motion`, ends validity at once. It returns with the next accepted frame.

A rejection stays in force until a later acquisition is accepted. If a rejected pose is followed by a frame in which the board is not seen, the accepted pose from before both does not become usable again: the last thing the camera saw contradicted it. `TrackingState.latest_rejected` is the sample that holds the rejection, and callers that keep their own samples pass it to `assess_tracking` as `last_rejected`.

When frames stop altogether, validity lapses without any message.

At 20 Hz the period is 50 ms, so tracking stays valid through three lost frames in a row. With four, it lapses for the few milliseconds the next frame needs to be processed; with five or more it is plainly stale. The manifest refuses a cadence at which a single lost frame would do that.

## Sources and runner

- `ReplaySource` replays a recorded sequence at its recorded cadence. Every frame has an absolute deadline on the raw monotonic clock and is stamped with it.
- `SyntheticSource` renders frames as they are needed, ahead of their deadlines. With a `LivePhantom`, the phantom can be moved while the camera runs.
- `CaptureSource` opens a camera index, video file or URI through OpenCV. It stamps a frame when the grab returns. It is for trying real cameras and no figure here comes from it.

`TrackingRunner.run()` reads the source on one thread and processes on the calling thread, with room for one waiting frame between them. A newer frame replaces a waiting one, and the loss is counted, so results never fall behind. Frames a source could not deliver in time are counted separately.

## The synthetic camera

For every pixel, nine rays are cast through the lens model and intersected with the board plane, the printed texture is looked up there, and the nine values are averaged. No corner is drawn. A test projects the true corners and finds the detected ones within 0.1 px (median) and with no common offset.

It models lens distortion, perspective, area sampling, defocus, motion during the exposure, uneven light, pixel noise, 8-bit rounding, a cover over part of the plate, dropped frames, and the board leaving the view.

It does not model reflections and glare, shadows, rolling shutter, compression, colour, autofocus, vignetting, a bent or badly printed board, errors in the calibration itself, or the phantom, robot and table as objects in the picture. The backdrop is fixed. The robot therefore never hides the board.

### Sequences on disk

`fixtures/manifests/tracking_sequences.json` declares twelve seeded sequences. `synthetic.write_sequence` writes each one as:

```
<root>/observations/<sequence_id>/sequence.json            cadence, frame times, file hashes, calibration ids
<root>/observations/<sequence_id>/frames/frame_000000.png
<root>/oracle/<sequence_id>/trajectory.json                specification and true pose per frame
```

Frame times are offsets from the start of the recording. A dropped frame has an entry without a file. The oracle's `frames` are `evaluation.PoseTruth` records. The package writes that file and has no function to read it: `evaluation.evaluate_sequence` takes the records as an argument. Tests check the source for this and watch the files opened during tracking.

The same specification and OpenCV version give identical bytes.

## Measured performance

![Tracking error and accepted, rejected and dropped frames for each of twelve sequences](images/chart-tracking.svg)

*From the full benchmark. Left: position error of the accepted frames. Right: what became of each frame.*

Synthetic images, WSL2 on an Intel Core i7-11800H, OpenCV 5.1.0. Errors are of accepted frames, as median / 95th percentile / maximum. "Position" is the board's origin in the camera frame, "phantom" the phantom's origin, 0.26 m from the board's centre. "Missed" counts declared-visible frames that were not accepted. "Not valid" counts frames at which the tracking state was not valid.

| Sequence | Frames | Visible | Accepted | Missed | Position, mm | Orientation, degrees | Phantom, mm | Rejected | Not valid |
|---|---|---|---|---|---|---|---|---|---|
| clean-static | 30 | 30 | 30 | 0 | 0.01 / 0.04 / 0.05 | <0.01 / 0.01 / 0.01 | 0.03 / 0.05 / 0.06 | none | 0 |
| clean-drift | 60 | 60 | 60 | 0 | 0.02 / 0.05 / 0.07 | <0.01 / 0.01 / 0.01 | 0.03 / 0.05 / 0.06 | none | 0 |
| clean-turned | 60 | 60 | 60 | 0 | 0.04 / 0.07 / 0.08 | <0.01 / 0.01 / 0.01 | 0.05 / 0.08 / 0.09 | none | 0 |
| clean-traverse | 80 | 80 | 80 | 0 | 0.02 / 0.05 / 0.06 | <0.01 / 0.01 / 0.01 | 0.03 / 0.06 / 0.07 | none | 0 |
| **All clean** | 230 | 230 | 230 | 0 | **0.02** / 0.06 / 0.08 | **<0.01** / 0.01 / 0.01 | 0.03 / 0.06 / 0.09 | none | 0 |
| step-move | 50 | 50 | 48 | 2 | 0.02 / 0.05 / 0.05 | <0.01 / 0.01 / 0.01 | 0.04 / 0.05 / 0.06 | 2 inconsistent motion | 2 |
| sweep-out-of-view | 120 | 69 | 73 | 0 | 0.02 / 0.07 / 0.12 | <0.01 / 0.02 / 0.05 | 0.02 / 0.05 / 0.11 | 45 no detection, 2 insufficient markers | 43 |
| occlusion | 80 | 52 | 64 | 0 | 0.03 / 0.23 / 0.36 | 0.01 / 0.03 / 0.04 | 0.03 / 0.13 / 0.20 | 16 no detection | 12 |
| dropped-frames | 80 | 60 | 60 | 0 | 0.02 / 0.04 / 0.04 | <0.01 / 0.01 / 0.01 | 0.04 / 0.06 / 0.07 | 20 dropped | 6 |
| defocus-noise | 60 | 60 | 60 | 0 | 0.29 / 0.66 / 0.75 | 0.05 / 0.10 / 0.14 | 0.21 / 0.41 / 0.49 | none | 0 |
| motion-blur | 60 | 60 | 60 | 0 | 0.02 / 0.04 / 0.06 | <0.01 / 0.01 / 0.01 | 0.04 / 0.06 / 0.09 | none | 0 |
| combined-stress | 80 | 70 | 61 | 9 | 0.17 / 0.65 / 1.07 | 0.03 / 0.11 / 0.15 | 0.18 / 0.41 / 0.60 | 10 dropped, 9 uncertain | 9 |
| hidden-throughout | 20 | 0 | 0 | 0 | none | none | none | 20 no detection | 20 |

The acceptance gate is a median below 2 mm and 1 degree on the clean sequences.

An earlier version, without the revised corner refinement and the uncertainty limit, accepted all 70 delivered frames of `combined-stress` with errors up to 4.97 mm at the board and 2.70 mm at the phantom. The refinement alone brings those to 2.17 and 1.04 mm. The uncertainty limit then rejects 9 frames with 4 to 8 usable markers, whose errors at the phantom were 0.16 to 1.04 mm: it removes views that cannot vouch for the pose, not only those that turned out wrong.

Acquisition to finished sample, replayed in real time at 20 Hz: 9.2 ms median and 12.1 ms at the 95th percentile on `clean-drift`, 19.4 and 22.8 ms on `combined-stress`, where noise produces more marker candidates. All frames were processed at 20.0 Hz with none lost to overload. Run without pacing on recorded images, the tracker processed about 120 frames per second.
