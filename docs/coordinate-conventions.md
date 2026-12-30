# Coordinate conventions

This is the reference for every coordinate, unit and transform in CortexNav. The code that implements it is `mri_robot_core.coordinates` (algebra), `mri_robot_core.models` (typed records) and `mri_robot_core.frames` (the frame graph). The process boundaries are described in [architecture.md](architecture.md).

## The naming rule

A transform is always written `T_A_from_B`. It maps a point expressed in frame B into frame A:

```
p_A = T_A_from_B @ p_B
```

- Points are homogeneous column vectors `(x, y, z, 1)`. Matrices multiply on the left.
- Chains read right to left, and the inner names cancel: `T_A_from_C = T_A_from_B @ T_B_from_C`.
- The inverse swaps the names: `inverse(T_A_from_B) = T_B_from_A`.
- A voxel affine is written `A_image_from_voxel`. It is a transform in the same sense, but it carries voxel spacing, so it is not rigid.

A variable named only `transform`, `matrix` or `T` is a defect. So is a bare three-element list passed between subsystems: every point is a `Point` with a `frame`, and every transform is a `Transform` with a `parent_frame` and a `child_frame`.

A stored transform record looks like this:

```json
{
  "id": "point-registration-3",
  "parent_frame": "phantom",
  "child_frame": "image_reference",
  "convention": "column_vector_T_parent_from_child",
  "translation_unit": "m",
  "kind": "rigid",
  "matrix": [[0.36, 0.48, -0.8, 0.12], [-0.8, 0.6, 0.0, -0.045], [0.48, 0.64, 0.6, 0.3], [0.0, 0.0, 0.0, 1.0]],
  "version": 3,
  "source": "fiducial_registration"
}
```

`convention` and `translation_unit` have exactly one allowed value each. They are stored so that a record read outside this code base still says what it means. Fields left out here take their defaults: `lifetime` is `versioned` and `valid` is `true`.

## Frames

All physical frames are right-handed and measured in metres.

| Frame | Attached to | Notes |
|---|---|---|
| `image_reference` | The fixed image | Canonical anatomical coordinates, RAS: +x right, +y anterior, +z superior |
| `image_moving:<volume_id>` | An additional image sequence | RAS, like the fixed image, but a different frame until image registration links them |
| `phantom` | The rigid phantom body | The phantom's own geometry and fiducial frame. Not an anatomical frame |
| `marker_board` | The marker board fixed to the phantom | Defined by the board's marker layout |
| `camera` | The camera's optical centre | OpenCV axes, see below |
| `base_link` | The robot base | From the robot model |
| `tool0` | The robot flange | From the robot model |
| `pointer_tip` | The tip of the virtual pointer | Fixed to `tool0`; its +z axis is the pointing axis |

Frame names are exact and case-sensitive. `<volume_id>` is 1 to 64 letters, digits, `_`, `.` or `-`, starting with a letter or digit.

One more kind of name exists: `voxel:<volume_id>` is the index space of a volume. Its coordinates are dimensionless voxel indices `(i, j, k)`, not metres, so a `Point` can never be expressed in it. It is connected to its image frame by exactly one affine.

### Camera axes

The `camera` frame follows the OpenCV convention: the origin is the optical centre, +x points right in the image, +y points down, and +z points forward along the optical axis. A point in front of the camera has positive z.

The camera is related to the robot and the phantom only through calibrated transforms (`T_base_link_from_camera`, `T_camera_from_marker_board`). The anatomical axis change between LPS and RAS is never applied to camera, robot or phantom coordinates. It belongs to image coordinates and to nothing else.

## Units at each boundary

Inside the core, the service API and the robot bridge, lengths are metres and angles are radians, in float64, and every value is finite. Other units exist only at three adapter boundaries, and each is converted there by a named function.

| Boundary | Its convention | Converted with |
|---|---|---|
| SimpleITK, DICOM | LPS, millimetres | `affine_lps_mm_to_ras_m`, `rigid_lps_mm_to_ras_m`, `points_lps_to_ras` + `points_mm_to_m`, and their inverses |
| NIfTI (NiBabel affines) | RAS; the length unit is declared in the file header and is brought to millimetres first | `affine_ras_mm_to_ras_m` |
| 3D Slicer (MRML) | RAS, millimetres | `rigid_ras_mm_to_ras_m`, `affine_ras_mm_to_ras_m`, `points_mm_to_m`, and their inverses |
| ROS 2, MoveIt | Metres, frames by name | No conversion; poses are sent in `base_link` |
| OpenCV | Metres for board geometry and poses, pixels for image points | No conversion; pixel quantities are named `_px` |

Field names carry their unit: `_m`, `_m2`, `_rad`, `_s`, `_ns`, `_px`. Two kinds of field use other units. Original image metadata states its own unit and axes (`original_units`, `original_convention`). A cycle report gives its rotation error in degrees as well as radians (`rotation_error_deg`), for reading by a person.

## The three conversions

Two constant matrices define them:

```
S_MM_TO_M    = diag(0.001, 0.001, 0.001, 1)
C_LPS_TO_RAS = diag(-1, -1, 1, 1)
```

`S_M_TO_MM` is the inverse of the first. The second is its own inverse.

The worked examples share one rotation, chosen because its entries are exact fractions and it is aligned with no axis:

```
        1 | 1  -8   4 |
R  =   -- | 4   4   7 |        a quarter turn about the axis (-1, 2, 2) / 3
        9 |-8   1   4 |
```

### 1. A voxel affine from LPS millimetres to RAS metres

```
A_ras_m_from_voxel = S_MM_TO_M @ C_LPS_TO_RAS @ A_lps_mm_from_voxel
```

Only the output side changes. The input stays a voxel index.

Example: direction cosines `R`, voxel spacing `(0.9, 1.8, 2.7)` mm along `(i, j, k)`, origin `(-86.5, 112.25, -40.0)` mm in LPS. Each column of the affine is the spacing times a column of `R`:

```
                      |  0.1  -1.6   1.2   -86.5  |
A_lps_mm_from_voxel = |  0.4   0.8   2.1   112.25 |
                      | -0.8   0.2   1.2   -40.0  |
                      |  0     0     0       1    |
```

Negate the first two rows (LPS to RAS), then multiply the first three rows by 0.001 (millimetres to metres):

```
                     | -0.0001   0.0016  -0.0012   0.0865  |
A_ras_m_from_voxel = | -0.0004  -0.0008  -0.0021  -0.11225 |
                     | -0.0008   0.0002   0.0012  -0.04    |
                     |  0        0        0        1       |
```

Check with voxel `(10, 20, 30)`. In LPS millimetres it is `(1 - 32 + 36 - 86.5, 4 + 16 + 63 + 112.25, -8 + 4 + 36 - 40) = (-81.5, 195.25, -8.0)`. In RAS metres the second matrix gives `(0.0815, -0.19525, -0.008)`, which is the same point with x and y negated and everything divided by 1000.

### 2. A rigid transform from millimetres to metres

```
T_m = S_MM_TO_M @ T_mm @ inverse(S_MM_TO_M)
```

Both the input and the output frame change units, so the matrix is conjugated. The effect is that the rotation is unchanged and the translation is multiplied by 0.001.

This is not a multiplication of the whole matrix by 0.001. That would shrink the rotation and turn the bottom-right element into 0.001. `require_homogeneous` rejects such a matrix because its bottom row is no longer `[0, 0, 0, 1]`.

Example: `T_mm = [R | (120, -45, 300)]`.

```
T_m = [R | (0.12, -0.045, 0.3)]
```

Check with the point `(9, 18, -27)` mm. `R @ (9, 18, -27) = (-27, -9, -18)`, so `T_mm` maps it to `(93, -54, 282)` mm. The same point in metres is `(0.009, 0.018, -0.027)`; `T_m` maps it to `(-0.027 + 0.12, -0.009 - 0.045, -0.018 + 0.3) = (0.093, -0.054, 0.282)` m. The two results are the same physical point.

### 3. A rigid transform from LPS axes to RAS axes

```
T_ras = C_LPS_TO_RAS @ T_lps @ inverse(C_LPS_TO_RAS)
```

Again both sides change, so the matrix is conjugated. Rotation entries that couple z with x or y change sign, and the x and y components of the translation change sign.

Example: `T_lps = [R | (120, -45, 300)]`.

```
            1 | 1  -8  -4 |
R_ras  =   -- | 4   4  -7 |        t_ras = (-120, 45, 300)
            9 | 8  -1   4 |
```

Check with the same point. In LPS, `(9, 18, -27)` maps to `(93, -54, 282)`. In RAS the point is `(-9, -18, -27)`, and `R_ras @ (-9, -18, -27) + t_ras = (27, 9, -18) + (-120, 45, 300) = (-93, 54, 282)`, which is `(93, -54, 282)` with x and y negated.

Use this only for transforms between anatomical image frames, such as an image registration result from SimpleITK. A SimpleITK rigid transform in LPS millimetres needs both steps; `rigid_lps_mm_to_ras_m` applies them in one call.

## Rigid transforms and affines

Two kinds of 4x4 matrix exist and they are validated differently.

| Kind | Example | Must satisfy | Checked by |
|---|---|---|---|
| Rigid | Registration, calibration, tracking pose, tool offset | Shape 4x4, finite, bottom row `[0, 0, 0, 1]`, orthonormal rotation, determinant +1. No scale, shear or reflection | `require_rigid` |
| Affine | `A_image_from_voxel` | Shape 4x4, finite, bottom row `[0, 0, 0, 1]`, invertible | `require_affine` |

A voxel affine contains the voxel spacing and is never validated as rigid. A rigid transform that contains scale is never repaired by estimating the scale away; it is rejected, because the usual cause is a millimetre value where metres were expected.

The tolerances are constants in `mri_robot_core.coordinates`, each with its reason:

| Constant | Value | Meaning |
|---|---|---|
| `HOMOGENEOUS_ROW_ATOL` | 1e-12 | Allowed deviation of the bottom row |
| `ROTATION_ORTHOGONALITY_ATOL` | 1e-6 | Allowed `max |R^T R - I|`; admits single-precision rotations, rejects a scale error of one part per million |
| `ROTATION_DETERMINANT_ATOL` | 2e-6 | Allowed `|det R - 1|`; the check that catches reflections |
| `AFFINE_MAX_CONDITION_NUMBER` | 1e8 | Largest condition number of an affine's linear part; independent of the length unit |
| `ORTHONORMALIZE_MAX_DRIFT` | 1e-4 | Largest orthogonality error `orthonormalize_rotation` will repair as numerical drift |

`rigidity_report` measures a matrix without raising: orthogonality error, determinant, per-axis scale factors, singular values and shear. For a voxel affine in metres the scale factors are the voxel spacings.

## The transform chain

```mermaid
flowchart RL
    VF["voxel:&lt;fixed id&gt;<br/>indices i, j, k"] -- "A_image_reference_from_voxel<br/>image geometry" --> IR["image_reference<br/>RAS, m"]
    VM["voxel:&lt;moving id&gt;<br/>indices i, j, k"] -- "A_image_moving_from_voxel<br/>image geometry" --> IM["image_moving:&lt;moving id&gt;<br/>RAS, m"]
    IM -- "T_image_reference_from_image_moving<br/>image registration" --> IR
    IR -- "T_phantom_from_image_reference<br/>point registration" --> PH["phantom"]
    PH -- "T_marker_board_from_phantom<br/>board calibration" --> MB["marker_board"]
    MB -- "T_camera_from_marker_board<br/>tracking sample" --> CA["camera"]
    CA -- "T_base_link_from_camera<br/>camera calibration" --> BL["base_link"]
    PT["pointer_tip"] -- "T_tool0_from_pointer_tip<br/>tool definition" --> T0["tool0"]
    T0 -- "T_base_link_from_tool0<br/>robot state" --> BL
```

Each arrow points from the child frame to the parent frame of the stored transform, which is the direction a point travels.

For a target annotated in the fixed image:

```
p_base = T_base_link_from_camera
       @ T_camera_from_marker_board
       @ T_marker_board_from_phantom
       @ T_phantom_from_image_reference
       @ A_image_reference_from_voxel
       @ p_voxel
```

The middle three are the tracked phantom pose:

```
T_base_link_from_phantom = T_base_link_from_camera @ T_camera_from_marker_board @ T_marker_board_from_phantom
```

For a target annotated in a moving image, the image registration comes first:

```
p_base = T_base_link_from_phantom
       @ T_phantom_from_image_reference
       @ T_image_reference_from_image_moving
       @ A_image_moving_from_voxel
       @ p_voxel
```

The image registration cannot be left out by accident. `image_moving:<id>` is a different frame from `image_reference`, so the frame graph has no path from a moving image to the phantom until `T_image_reference_from_image_moving` is present, and `build_standard_chain` refuses to build a moving-image chain without it.

Image registration stores both directions under their own names: `T_image_moving_from_image_reference` (maps fixed-image points into the moving image; used to resample the moving image onto the fixed grid) and `T_image_reference_from_image_moving` (maps moving-image annotations into the fixed image).

### What the frame graph enforces

- Every transform names its two frames. A bare matrix cannot be added.
- Between two frames there is one primary path. A second transform that would create another path is refused (`AMBIGUOUS_FRAME_PATH`).
- A transform can be registered as a redundant calibration path instead. It is never used to resolve a chain. It closes a cycle, and the cycle must agree with the primary path within a stated tolerance (by default 1e-6 m and 1e-6 rad). A disagreement is reported in metres and degrees (`FRAME_CYCLE_INCONSISTENT`).
- Versioned transforms (calibration, registration, image geometry) and transient samples (tracking, robot state) are kept apart. One cannot replace the other, and an older sample cannot replace a newer one.
- A resolved chain lists every link with its id, source, version, timestamp and validity. If any link is invalid, the chain is invalid and says which link and why.
- A missing link is reported by naming the two groups of frames that are not connected (`FRAME_CHAIN_INCOMPLETE`).

### Time on transforms

A transient transform carries two times. `acquisition_monotonic_ns` is a monotonic clock reading and is the only time used to decide whether the sample is fresh. `timestamp_utc` is a UTC ISO-8601 string for display. A composed chain takes the acquisition time of its oldest transient link, so composition never makes old data look new.

## Array index order: IJK and KJI

The core stores a volume as `data_ijk`, a NumPy array whose first axis is `i`:

```
value = data_ijk[i, j, k]
```

SimpleITK (`GetArrayFromImage`) and 3D Slicer (`arrayFromVolume`) expose the same voxels as an array indexed in the opposite order:

```
value = data_kji[k, j, i]
```

`ijk_to_kji_array` and `kji_to_ijk_array` convert between the two. They reverse the axes and return a new C-contiguous array.

The affine does not change with the array order. `A_image_from_voxel` always takes an index vector in `(i, j, k)` order. An index read from a KJI array as `(k, j, i)` must be reversed before the affine is applied. Equivalently:

```
A_image_from_kji = A_image_from_ijk @ P_IJK_FROM_KJI
```

where `P_IJK_FROM_KJI` is the permutation that swaps the first and third index components.

## Mistakes the tests guard against

Each of these is detected by a unit test with an asymmetric fixture: unequal voxel spacing, an oblique orientation, a translation with three different components, and landmarks on distinct left and right sides. Identity matrices and symmetric shapes cannot detect them.

| Mistake | How it is caught |
|---|---|
| Left/right flip: LPS used as RAS | The left landmark lands at +58 mm instead of -58 mm; a mirrored matrix fails `require_rigid` with "reflection"; a registration left in LPS axes fails the frame-cycle check |
| Factor 1000: millimetres used as metres | Landmarks land 1000 times too far; a rotation block scaled by 1000 fails `require_rigid` with "scale"; a translation left in millimetres fails the frame-cycle check |
| Whole-matrix unit scaling | The bottom row is no longer `[0, 0, 0, 1]`; `require_homogeneous` rejects it |
| A non-rigid matrix used as a calibration | Scale, shear and reflection are each rejected by `require_rigid`, with the measured amount |
| A voxel affine used as a rigid transform | Rejected by `require_rigid`; the message shows the voxel spacing as scale factors |
| NaN or infinity | Rejected everywhere, with the index of the first bad value |
| Transforms composed in the wrong order | The composition test compares against step-by-step application; the wrong order misses by more than a millimetre |
| A transform used in the wrong direction | Names are checked: `build_standard_chain` refuses a reversed part and suggests its inverse |
| A KJI index fed to the affine | The oblique anisotropic grid sends it more than a centimetre away |
| Image registration skipped for a moving-image target | The frame graph has no such path; the standard chain cannot be built |
| Two transforms for the same pair of frames | Refused as an ambiguous path unless registered as a checked redundant path |
| Stale tracking composed into a fresh-looking pose | The chain keeps the oldest acquisition time and the invalid flag of every link |
| Hiding a scale error by re-orthonormalising | `orthonormalize_rotation` refuses anything beyond numerical drift |

The numerical gate for this layer is that forward/inverse and composition errors stay below 1e-9 m in float64 on well-conditioned cases. It is tested against random rigid chains and against exact rational arithmetic.
