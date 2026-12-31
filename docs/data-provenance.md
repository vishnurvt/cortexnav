# Data provenance

This page says where every image used by CortexNav comes from, what the generated fixtures contain, which image formats are read and which are refused, and what is on record about the one public sample.

## No patient data in the repository

The repository contains no medical images and no patient data. Git ignores `*.nii`, `*.nii.gz`, `*.dcm`, `*.nrrd` and the folders `fixtures/generated/` and `data/`.

What the repository does contain is the description from which images are generated:

| File | Content |
|---|---|
| `fixtures/manifests/phantom_default.json` | The design of the demonstration phantom |
| `fixtures/manifests/image_phantom_default.json` | The configuration of the default generated image pair |

All images used by the tests and the benchmarks are generated from these two files. They are synthetic. They are not patient images, and results obtained on them describe the software on a synthetic phantom, not performance on real scans.

## The phantom design

`fixtures/manifests/phantom_default.json` is loaded and validated by `mri_robot_core.phantom_spec`. It describes a physical object in its own frame (`phantom`: right-handed, metres, origin at the centre of the body, +x right, +y front, +z top).

| Part | Values |
|---|---|
| Body | Solid ellipsoid, semi-axes 0.075, 0.095 and 0.085 m |
| Base plate | Box 0.24 x 0.30 x 0.02 m, top face 0.085 m below the origin; gives no MRI signal |
| Registration fiducials | 12 spherical MRI-visible markers, radius 4 mm, centres 8 mm below the surface, six on each side |
| Evaluation targets | 24 spherical beads, radius 2.5 mm, at least 16 mm inside the body and at least 22 mm apart, twelve on each side |
| Internal structures | Five: a tilted ellipsoid and a small sphere on the left, a tilted rod and a tilted block on the right, a flattened ellipsoid near the top |

Every material has a relative signal in a T1-like and in a T2-like contrast. Several structures are brighter than the body in one contrast and darker in the other.

The loader rejects a design whose fiducials are too few, too deep, outside the body, close to one plane, concentrated on one side, or close to left/right symmetric. The limits are constants in `phantom_spec.py`. With the default design, mirroring the fiducials left to right and fitting them rigidly back onto the design leaves a residual of more than 5 mm RMS, so a flipped image cannot pass as a correct one.

The design is knowledge about the object, like the drawing of a real phantom. It contains nothing about where the phantom is in any image.

## Generated images

`mri_robot_core.phantom.generate_phantom_dataset(output_dir)` renders the phantom as two volumes. It needs no network. The same configuration, design and generation version give byte-identical files; a test regenerates the default set and compares the hashes of every file.

The conventional location for the default set is `fixtures/generated/phantom_default/`, which Git ignores.

### The default image pair

| | Fixed volume | Moving volume |
|---|---|---|
| Volume id | `phantom_t1` | `phantom_t2` |
| Frame | `image_reference` | `image_moving:phantom_t2` |
| Contrast | T1-like | T2-like |
| Grid | 108 x 116 x 88 voxels | 108 x 112 x 72 voxels |
| Voxel size | 1.6 x 1.8 x 2.2 mm | 1.9 x 1.7 x 2.5 mm |
| Slice direction before tilt | Axial (`i` left, `j` posterior, `k` superior) | Sagittal (`i` posterior, `j` inferior, `k` right) |
| Tilt of the grid | 5, -4 and 7 degrees about x, y, z | -6, 9 and 4 degrees about x, y, z |
| Rician noise, relative to full signal | 0.02 | 0.025 |
| Bias field, largest log-deviation | 0.12 | 0.15 |
| Stored type | `int16`, full signal at 1000 | `int16`, full signal at 1000 |

Both grids are anisotropic and oblique. A fiducial marker is 8 mm across, which is 3.2 to 5 voxels depending on the axis. A target bead is 5 mm across, 2 to 3.1 voxels. The internal structures are 14 to 60 mm across.

The phantom sits in the fixed image at a rigid pose `T_image_reference_from_phantom`, and is displaced by a second rigid transform before the moving image. Both are part of the configuration, seed 20261230, generation version 1.

### How a voxel gets its value

1. Each shape is tested against each voxel. A voxel wholly inside or outside a shape gets coverage 1 or 0 exactly. A voxel crossed by a boundary is sampled at 5 x 5 x 5 regularly spaced points.
2. The voxel's signal is the coverage-weighted mix of the materials in it, painted in the order body, structures, target beads, fiducial markers.
3. The signal is multiplied by a smooth bias field, the exponential of a seeded second-order polynomial.
4. Rician noise is added: the magnitude of the signal plus complex Gaussian noise.
5. The result is scaled, rounded and stored as `int16`.

Checked by tests on the default grids, without noise: the rendered volume of every marker and bead is within 2 % of the sphere's volume, and the coverage-weighted centroid lies within 0.05 mm of the designed centre for fiducial markers and within 0.1 mm for target beads. The second bound is looser because a centroid taken from voxel centres has a sampling error of its own that grows as the sphere shrinks towards the voxel size. On the default set with noise and bias, a centroid started from the simulated annotation lands within 0.3 mm of the true centre of every fiducial marker; the largest errors measured were 0.06 mm in the fixed volume and 0.16 mm in the moving volume.

### What is written

```
<output_dir>/
  observation/
    image_manifest.json            seed, generation version, units, conventions, hashes
    phantom_design.json            the design that was rendered
    images/phantom_t1.nii.gz       NIfTI-1, int16, millimetres, sform and qform equal
    images/phantom_t2.nii.gz
    images/dicom/phantom_t1/IM0001.dcm ... IM0088.dcm
    images/dicom/phantom_t2/IM0001.dcm ... IM0072.dcm
    annotations/phantom_t1.json    simulated annotations
    annotations/phantom_t2.json
  oracle/
    truth.json                     ground truth, for evaluation only
```

The NIfTI file and the DICOM series of a volume hold the same voxels and the same geometry. Imported, they have the same content hash, and they place any voxel within 1e-6 m of each other and of the analytic grid definition. This is an acceptance gate in the tests.

The DICOM files are classic MR Image Storage objects, uncompressed (Explicit VR Little Endian), one slice per file. Their identity is fixed in the writer and cannot be changed by a caller: patient name `PHANTOM^SYNTHETIC`, patient ID `SYNTHETIC-PHANTOM-0000`, empty dates, and an image comment saying the image is synthetic and not patient data. Unique identifiers are derived by hashing the configuration, under the `2.25` root, so they claim no organisation.

### Observation and oracle

The two folders exist so that the application can never see the answer it is asked to find.

| Folder | Content | Who reads it |
|---|---|---|
| `observation/` | Images, the phantom design, the image manifest, simulated annotations | The application, the Slicer module, tests, benchmarks |
| `oracle/` | True transforms, true image-space position of every fiducial and target, the error added to each annotation, the bias coefficients, the full generation configuration | Tests and `benchmarks/` only |

The annotations in `observation/` are labelled as simulated. Each is the true marker centre plus Gaussian error with a standard deviation of 0.25 mm per axis, drawn from the seed. They stand in for a user marking points; no person placed them and they were not measured from the image.

`oracle/truth.json` (schema `cortexnav.phantom_oracle`) holds five rigid transforms as transform records, among them `T_image_reference_from_phantom` and `T_image_reference_from_image_moving`, and for each volume the true positions and annotation errors keyed by fiducial and target id.

The generator writes the oracle and never reads it. No other module under `src/` or `slicer/` may refer to the oracle folder, to `truth.json` or to the generation configuration, which also holds the true poses. Tests enforce both points: one scans the source for those names, others check that no document or image header in `observation/` contains a true transform, a true position or an annotation error. Benchmarks read `oracle/truth.json` directly as JSON; the reader used by the tests is in `tests/unit/image_io/conftest.py`.

## What the importers read

Every import returns the voxels as `data_ijk[i, j, k]`, an affine from voxel indices to RAS metres, the original geometry with its convention and unit, the list of decisions taken, technical metadata, and a content hash. Orientation is never guessed and no axis is flipped or reordered.

The content hash is the SHA-256 of the line `cortexnav.volume.v1|<dtype>|<ni>,<nj>,<nk>` followed by the voxel values as little-endian bytes in C order of `data_ijk`. It covers voxels only, so the NIfTI and DICOM forms of one volume have the same hash. Geometry is compared numerically.

### NIfTI

Supported: single-file NIfTI-1 and NIfTI-2 (`.nii`, `.nii.gz`), three-dimensional, real-valued scalar voxels, any orientation including oblique, unequal voxel sizes, right- or left-handed index order.

| Situation | Result |
|---|---|
| Only the sform or only the qform is valid | That one is used; the decision is recorded |
| Both valid and within 0.01 mm of each other at every corner | The sform is used |
| Both valid and further apart | `AMBIGUOUS_AFFINE`, unless the import policy names one; the choice is stored with the volume |
| Neither valid | `UNSUPPORTED_IMAGE` |
| Spatial unit not declared | `UNKNOWN_SPATIAL_UNITS`, unless the policy gives a unit; the override is stored |
| Voxel size outside 0.01 mm to 50 mm after unit conversion | `UNIT_MISMATCH` (the usual sign of a factor-1000 unit error) |
| 4D, vector, RGB or complex data | `UNSUPPORTED_IMAGE`, with what to do instead |
| Sheared axes | `UNSUPPORTED_IMAGE` |
| NaN or infinite voxels | `NON_FINITE_VALUE`, with their count and the index of the first |
| Intensity scaling in the header | Applied: `stored * slope + intercept`, as `float64`. Without scaling the stored type is kept |

### DICOM

This is a declared subset, not general DICOM support.

Supported: classic single-frame MR Image Storage, one series per import, constant orientation, pixel spacing and matrix size, regular slice spacing, monochrome integer pixels of 8, 16 or 32 bits, and the transfer syntaxes Implicit VR Little Endian, Explicit VR Little Endian, Deflated Explicit VR Little Endian and RLE Lossless.

How a series is read:

- Files are grouped by `SeriesInstanceUID`. Series are never merged. A folder with several series gives `AMBIGUOUS_SERIES` until one is selected by its series key.
- Slices are ordered by the projection of `ImagePositionPatient` on the slice normal. File names and `InstanceNumber` play no part.
- Slice spacing is derived from the positions and checked. `SliceThickness` and `SpacingBetweenSlices` are recorded but not used when positions exist.
- `i` is the column index, `j` the row index, `k` the sorted slice index. `PixelSpacing[0]` is the spacing between rows and `PixelSpacing[1]` between columns.
- `RescaleSlope` and `RescaleIntercept` are applied slice by slice.
- Every header check runs before any pixel is decoded, so a refused series produces no partial volume.

Refused:

| Situation | Error |
|---|---|
| JPEG, JPEG-LS, JPEG 2000 and every other transfer syntax | `UNSUPPORTED_TRANSFER_SYNTAX` |
| Enhanced multiframe MRI, any multiframe object, non-MRI objects | `UNSUPPORTED_DICOM` |
| Duplicate slice positions, a missing slice, irregular spacing | `UNSUPPORTED_DICOM` |
| A gantry-tilted or sheared stack, inconsistent orientation, spacing or matrix size | `UNSUPPORTED_DICOM` |
| Missing or unreadable required attributes, colour pixels | `UNSUPPORTED_DICOM` |

Compressed transfer syntaxes other than RLE Lossless are refused because no decoder for them is a declared dependency of the project. RLE Lossless is decoded by pydicom itself.

### Personal identifiers

The DICOM importer asks the file reader for a fixed list of technical attributes only: geometry, pixel encoding, modality, and a few acquisition parameters. Patient, physician, institution, date and free-text attributes are never loaded. A series is referred to by a series key, the first 16 hexadecimal digits of the SHA-256 of its `SeriesInstanceUID`; the identifier itself, file names and paths do not appear in results, errors or metadata, and files are named in errors by `InstanceNumber`. Tests import a series loaded with invented identifiers and check that none of them reaches a result, an error or a log.

## The public sample

One real image can be fetched on request, to look at the import and display path with real data. It is optional. Everything else works without it and without a network.

| | |
|---|---|
| Name | `MRHead` |
| What it is | A head MRI of a real person, not a phantom |
| Source | The Sample Data module of 3D Slicer |
| Address | `https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93` |
| File | `MR-head.nrrd`, 6,607,313 bytes |
| SHA-256 | `cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93` |
| Content | 256 x 256 x 130 voxels, `int16`, 1.0 x 1.0 x 1.3 mm |
| Terms | The Sample Data module of 3D Slicer states that the data set was donated to the 3D Slicer project by the person visible in the images, to be used without any restrictions |
| Attribution | 3D Slicer project, Sample Data module (https://www.slicer.org) |

The address, file name and checksum were read from the Sample Data module of an installed 3D Slicer 5.12.4 (`SampleData.py`, entry `MRHead`, and the testing-data address in `slicer.util`). The terms are the acknowledgement text of the same module. One download was made on 2026-12-30 to confirm them: the file had the size and checksum above, its NRRD header and the image library agreed on its geometry exactly, and the converted file imported as a 256 x 256 x 130 `int16` volume.

`mri_robot_core.sample_data.fetch_sample(cache_dir)` does the following:

1. It checks that the address is the documented 3D Slicer testing-data address for the checksum.
2. It reuses a cached file whose checksum matches, or downloads the file over HTTPS, following redirects only to GitHub hosts, and discards it if the checksum does not match.
3. It converts the NRRD file to NIfTI, because NIfTI is what the importer reads. The geometry reported by SimpleITK is checked against the NRRD header; a difference stops the conversion.
4. It writes `source.json` beside the files, with the address, checksum, terms, attribution and the hashes of what was derived.

The sample is kept in a cache folder chosen by the caller, outside version control. It has no ground truth, so no registration or navigation accuracy is measured or claimed with it.
