# Registration

This document describes how CortexNav estimates the two kinds of registration it needs, what every threshold is and why it has its value, what the reported error figures mean, and what was measured on synthetic data. The code is the package `mri_robot_core.registration`. Coordinates, units and the naming rule for transforms are defined in [coordinate-conventions.md](coordinate-conventions.md).

| Task | Entry point | Module |
|---|---|---|
| Image to phantom, from paired fiducials | `register_points` | `points.py`, with `rigid.py`, `robust.py`, `pairing.py` |
| Spread of target estimates under resampling | `bootstrap_target_dispersion`, `measure_bootstrap_coverage` | `uncertainty.py`, `coverage.py` |
| Error at independent points | `evaluate_target_registration_error`, `evaluate_landmark_error` | `evaluation.py` |
| Fiducial centre from an approximate click | `localize_fiducial` | `localizer.py` |
| Moving volume to reference volume | `register_images_rigid` | `images.py`, with `sitk_adapter.py`, `overlays.py`, `field_of_view.py` |

Everything works in RAS metres. SimpleITK's LPS millimetres and `[k, j, i]` array order exist only inside `sitk_adapter.py`. Nothing in the package reads or writes project files, and nothing reads ground truth: reference positions for error measurement are passed in by the caller.

## What is raised and what is returned

Two kinds of problem are kept apart.

- **Input that does not describe a registration problem raises `CortexNavError`.** Examples: duplicate identifiers, points in the wrong frame, NaN or infinite coordinates, an unknown or out-of-range setting, a sheared voxel grid. These are mistakes in the call and there is nothing to diagnose.
- **A problem with the data returns an outcome with an explicit status and diagnostics.** Examples: too few fiducials, collinear fiducials, a residual above the limit, an image registration that failed a quality check. The measured values that led to the status are always in `result.diagnostics`, and `result.status_detail` says what happened in a sentence.

| Status | Meaning | Transform returned | Error from `raise_for_status()` |
|---|---|---|---|
| `valid` | No declared check failed | Yes, `valid=True` | none |
| `insufficient_data` | Fewer included pairs, or fewer agreeing pairs, than `min_pairs` | No | `INSUFFICIENT_FIDUCIALS` |
| `degenerate_geometry` | Coincident, duplicate, collinear, coplanar or too-thin fiducials | No | `DEGENERATE_FIDUCIALS` |
| `excessive_residual` | The fit exists but failed its quality limit | Yes, marked `valid=False` with the reason, for inspection only | `REGISTRATION_QUALITY_FAILED`; `UNIT_MISMATCH` for a suspected unit error; `FIELD_OF_VIEW_TRUNCATED` for an image registration whose only fault is a field of view that cuts the object |
| `failed_computation` | The numerical routine did not complete | No | `REGISTRATION_FAILED` |

A status other than `valid` never comes with an identity matrix or any other stand-in. Where no transform could be estimated the outcome holds `None`. Where one was estimated but failed a check, the `Transform` record itself carries `valid=False` and the reason, so it cannot be used as a result by a caller that looks only at the transform.

## Point registration

`register_points` estimates `T_phantom_from_image` from `FiducialPair` records. Each pair holds an image-frame fiducial and its phantom-frame counterpart, a weight, and a flag saying whether it is included.

### Pairing

Correspondence is explicit. `build_fiducial_pairs` makes pairs from two fiducial lists either by matching labels or from a caller-supplied map of image id to phantom id. It raises when a label is used twice within one list, when an image fiducial has no partner, when a phantom fiducial is claimed twice, and (unless told otherwise) when a phantom fiducial is left without a partner. The order of the lists is never used to match points.

### The fit

For image points `a_i`, phantom points `b_i` and positive weights `w_i`, the fit minimises

```
sum_i  w_i * | b_i - (R a_i + t) |^2
```

over rotations `R` and translations `t`. With the weighted centroids `a_bar`, `b_bar` and the cross-covariance `H = sum_i w_i (a_i - a_bar)(b_i - b_bar)^T = U S V^T`, the solution is `R = V diag(1, 1, d) U^T` with `d = sign(det(V U^T))`, and `t = b_bar - R a_bar`.

- The factor `d` keeps `R` a proper rotation with determinant +1. When the best orthogonal match would be a mirror image, the mirror is refused. The best rotation is returned instead, which leaves a large residual, and the diagnostics record `reflection_corrected: true`.
- Scale is never estimated. A similarity scale is computed for the diagnostics (`similarity_scale_estimate_not_applied`) and never applied.

### Weights and covariance

The rule is implemented in `pair_weights` and is the following, in full.

1. Each pair starts from its own dimensionless `weight` (default 1), which must be positive and finite.
2. A fiducial may carry a 3x3 measurement covariance in the axes of its own frame. The error of a pair is the difference of its two measurements, with covariance `C_phantom + R C_image R^T`. The trace of that matrix does not depend on the unknown rotation, so the pair's **isotropic variance** is `(trace(C_image) + trace(C_phantom)) / 3`: the mean variance per axis. A covariance missing on one side counts as zero.
3. When every included pair has a covariance on at least one side, its weight is `weight / max(variance, 1e-12 m^2)`. The floor of (1 micrometre)^2 keeps one fiducial with a near-zero covariance from taking over the fit.
4. When only some pairs have a covariance, variances and plain weights are not comparable. All covariances are then ignored and only the pair weights are used.
5. The weights are scaled to a mean of one. This does not change the fit; it makes the stored weights comparable between runs.

This is the **isotropic reduction** of the covariance. The anisotropy (for example a fiducial that is localised worse along the slice direction) is not used, because the closed-form solution needs scalar weights. Using it would need an iterative anisotropic solver, which this package does not contain.

The mode that was applied is recorded in `diagnostics.weighting.mode` as `pair_weight_only`, `pair_weight_over_isotropic_variance`, `covariance_ignored_incomplete` or `covariance_disabled`, together with the weight of every pair.

### Checks and their thresholds

The checks run in this order. The first one that fails decides the status.

| Check | Criterion | Default | Result | Why this value |
|---|---|---|---|---|
| Identifiers | No pair id, image point id or phantom point id occurs twice | | raises `INVALID_INPUT` | A repeated id makes residuals and exclusions ambiguous |
| Frames | All image points in one image frame, all phantom points in `phantom` | | raises `FRAME_MISMATCH` | A registration between mixed frames has no meaning |
| Finite values | No NaN or infinity in a position | | raises `NON_FINITE_VALUE` | |
| Enough pairs | Included pairs >= `min_pairs` | 4 | `insufficient_data` | Three non-collinear pairs fix a rigid transform exactly and leave no residual to judge it by. Four is the smallest number that can be non-coplanar and leaves redundancy |
| Coincident | RMS spread of either point set > 0 | | `degenerate_geometry` | |
| Unit error | Ratio of the RMS spreads of the two sets within a factor 3 of 1000 or of 1/1000 | | `excessive_residual`, error code `UNIT_MISMATCH` | See below |
| Duplicate points | Closest two fiducials of either set at least `min_point_separation_m` apart | 1 mm | `degenerate_geometry` | Two fiducials closer than a typical voxel are one marker entered twice; counted twice it would dominate the fit |
| Collinear | `s2 / s1 >= min_singular_ratio_collinear` | 0.10 | `degenerate_geometry` | See below |
| Coplanar | `s3 / s1 >= min_singular_ratio_coplanar` | 0.05 | `degenerate_geometry` | See below |
| Thin | `s3 >= mirror_detection_margin / 2 * max_fre_m` | 2 mm | `degenerate_geometry` | See below |
| Residual | RMS fiducial registration error <= `max_fre_m` | 2 mm | `excessive_residual` | See below |

**The conditioning criterion.** A point set is measured by the RMS extents `s1 >= s2 >= s3` of its centred points along their principal axes: the singular values of the centred coordinates divided by `sqrt(N)`, in metres. Both the image set and the phantom set are measured, and the three extents, the two ratios, the RMS spread and the closest pair of each are stored in `diagnostics.geometry` whether or not a check fails.

- `s2 / s1 < 0.10` is a needle. Rotation about the needle's long axis is held only by the short lever arms across it, so its uncertainty is at least ten times that of the other two rotations and grows without bound as the ratio goes to zero.
- `s3 / s1 < 0.05` is a thin sheet. A sheet still fixes a rotation, but positions away from it are poorly constrained and a mirror image through the sheet fits almost as well as the truth.
- `s3` below the residual limit is too thin in absolute terms. A mirrored copy of a point set fits the original with an RMS residual of exactly `2 * s3`. Requiring `s3 >= max_fre_m` therefore guarantees that a left/right error leaves at least twice the allowed residual and cannot pass.

These are research-demo values. They reject configurations in which one rotation is at least ten to twenty times worse determined than the others; they do not certify that an accepted configuration is good enough for a particular target.

**The residual limit.** With localisation noise of 0.25 mm per axis in one of the two frames and eight fiducials the expected FRE is about 0.38 mm (`sqrt(1 - 2/N)` times the RMS localisation error of 0.43 mm; Fitzpatrick, West and Maurer, IEEE Trans. Med. Imaging 17, 1998). The default limit of 2 mm is roughly five times that. Noise passes; a mislabelled or misplaced fiducial, a mirrored set or a unit error does not. The limit is a gross-error detector, not an accuracy claim: see the section on FRE below.

### Unit errors, mirrored sets and swapped identities

These three mistakes are detected and reported. None is ever corrected silently.

- **Unit error.** A rigid transform keeps the size of a point set, so the two RMS spreads must agree. A ratio within a factor of 3 of 1000 (between 333 and 3000) or of 1/1000 is the pattern of millimetres taken for metres. Noise and a few gross outliers change the ratio by far less than a factor of three, and no other plausible mistake lands in that band. The outcome is `excessive_residual` with error code `UNIT_MISMATCH`, and the message states the measured ratio, the two spreads and that the residual pattern looks like a unit error. Any other ratio beyond 1.2 from one is mentioned as a size mismatch when the residual check fails.
- **Mirrored set.** After the fit, the image points are mirrored through a plane and fitted again with a proper rotation. That measures the best mirror-image fit without ever returning one. When the mirrored fit has at most half the residual, the message says that a mirror image would fit and names the likely cause, a left/right or LPS/RAS mistake. The registration fails on its residual.
- **Swapped identities.** For each two pairs among the 32 with the largest residuals, the fit is repeated with their phantom points exchanged. When the exchange lowers the FRE to at most `swap_fre_ratio` (default 0.5) of its value, the two pair ids are reported in `diagnostics.suspected_swaps` and named in the message with both residuals. The data are left as given. A swap of two fiducials barely changes the least-squares transform, because the cross-covariance stays nearly symmetric, while the residuals of the two pairs become as large as the distance between them; so the swap is found from the residuals and not from the transform.

### Robust fit

With `method = ransac_weighted_refinement` the fit first looks for the largest set of pairs that agree with one rigid transform.

1. A NumPy `default_rng` seeded with `ransac_seed` draws `ransac_iterations` samples of `ransac_sample_size` distinct pairs (default 500 samples of 3). With 30 % outliers a three-pair sample is clean with probability 0.34, so 500 draws miss every clean sample with probability below 1e-90.
2. A sample that is collinear in either frame is skipped and counted.
3. Each remaining sample is fitted and scored by `sum(min(r_i^2, threshold^2))` over all included pairs, with `ransac_threshold_m` (default 2 mm) as the threshold. The lowest score wins; on a tie the earlier sample is kept. Every iteration is always run, so the sample sequence depends on the seed alone.
4. The pairs within the threshold of the winning hypothesis form the consensus set. It is refitted with the weights and every pair is classified again, for at most `ransac_refinement_rounds` rounds (default 10) or until the set stops changing.
5. The final transform is the weighted least-squares fit to exactly the consensus set.

The consensus set must still hold at least `min_pairs` pairs and pass the same conditioning criterion as the full set. Otherwise the status is `insufficient_data` or `degenerate_geometry`: a fit to a coplanar handful of inliers is rejected, not accepted because its residual is small.

The diagnostics record the seed, threshold, iteration count, sample size, the number of skipped samples, the winning sample, the consensus ids, and a SHA-256 digest of the whole sample sequence, which makes "same seed, same sampling" checkable.

### Output

`register_points` returns a `PointRegistrationOutcome` with

- `T_phantom_from_image`, a `Transform` with parent frame `phantom` and the image frame as child, or `None`;
- `result`, a `PointRegistrationResult` with the status and its explanation, a residual vector and length for every pair (included or not, with `used_in_fit` and `inlier` flags), the RMS FRE of the fitted pairs, the inlier and outlier ids, the parameters, the input revisions and the diagnostics;
- `result.bootstrap` when a bootstrap was requested and targets were supplied;
- `elapsed_s`, measured with the monotonic clock.

## FRE, TRE and the bootstrap

Three different quantities are reported by three different functions. They are not interchangeable.

### Fiducial registration error

FRE is the RMS distance between the fitted fiducials after registration. It measures how well a rigid model fits the points it was fitted to.

- It is useful for catching gross mistakes: a wrong correspondence, a unit error, a mirrored set.
- It is **not** the error at a target. A registration can have a small FRE and a large target error, for example when all fiducials share a bias or lie far from the target, and the reverse can also happen. For a given fiducial layout the two are uncorrelated to first order (Fitzpatrick, "Fiducial registration error and target registration error are uncorrelated", Proc. SPIE 7261, 2009).
- No function in this package derives a target error from FRE.

### Target registration error

TRE is the distance between where the registration puts a point and where that point really is, at points that took no part in the fit. `evaluate_target_registration_error` computes it from evaluation points in the image frame and reference positions in `phantom` supplied by the caller.

It refuses to run (`INVALID_INPUT`) when an evaluation point is a fitted fiducial. A point counts as fitted when its id equals the id of an included pair or of either point of such a pair, or when its position lies within 1 micrometre (`INDEPENDENCE_DISTANCE_M`) of a fitted image fiducial. An included pair counts as fitted whether it ended as an inlier or as a rejected outlier, since it took part in the estimate. An excluded pair is independent.

TRE can therefore be reported only where an independent reference exists: synthetic data, or a phantom with independently measured check points. For real patient images there is no such reference and no TRE is stated.

`evaluate_landmark_error` is the same measurement for any transform and any two point lists with matching ids. It is what the image-registration tests use.

### Bootstrap dispersion

`bootstrap_target_dispersion` resamples the fitted pairs with replacement, repeats the weighted fit on each resample, and maps every target through each refitted transform. For each target it reports the mean position, the 3x3 covariance, the RMS distance from the mean and the 95th percentile of that distance, in `phantom`.

- The resampling uses a NumPy `default_rng` with the given seed; the same seed, pairs and targets give the same summary.
- A resample that fails the conditioning criterion (for example one that drew only coplanar fiducials) is skipped and counted. `samples_used` is then lower than `samples_requested`, and the difference is in the diagnostics.
- After a robust fit only the inliers are resampled. The outlier rejection is not repeated.

This is a **model-dependent dispersion**. It is not a validated confidence interval and it is not TRE.

- With few fiducials the resamples repeat pairs, so the spread is usually narrower than the true sampling variability of the estimate.
- It sees only what the fiducial residuals show. A bias shared by all fiducials, such as a wrong phantom model or a systematic localisation offset, is invisible to it.
- It describes the estimate, not the truth: the radius is centred on the bootstrap mean.

`measure_bootstrap_coverage` measures how far the radius is from an interval. It simulates registrations with known fiducials in a random pose with Gaussian localisation noise, and counts how often the true target position lies within the reported radius of the bootstrap mean. Measured with `tests/unit/registration/registration_measurements.py` (20 targets, 300 simulated registrations, 500 resamples each):

| Fiducials | Noise per axis | True position inside the 95th-percentile radius | Inside the RMS radius | Mean 95th-percentile radius | RMS true error |
|---|---|---|---|---|---|
| 10 | 0.25 mm | 91.8 % of 6000 | 55.5 % | 0.266 mm | 0.164 mm |
| 10 | 0.50 mm | 91.8 % of 6000 | 55.5 % | 0.531 mm | 0.328 mm |
| 6 | 0.25 mm | 84.4 % of 6000 | 47.7 % | 0.335 mm | 0.221 mm |

The first two rows use the same random draws scaled by two, which is why their fractions agree: the method is linear in the noise. With ten fiducials the radius held the truth about 92 % of the time against a nominal 95 %, and with six about 84 %.

The 95th-percentile radius is not a 95 % interval. The fractions above hold for these layouts and noise levels only.

## Fiducial localiser

`localize_fiducial` turns an approximate click on a marker into the marker's centre, measured from the image. It takes a 3D array indexed `[i, j, k]`, the voxel affine in RAS metres, and a `Point` in an image frame.

All distances are physical. Voxel centres are mapped to metres through the affine, so anisotropic and oblique grids need no resampling.

1. Around the current centre (first the click) the **window** is every voxel centre within `radius_m`, and the **shell** is every voxel centre between `radius_m` and 1.6 times `radius_m`.
2. The background is the median of the shell. The noise is 1.4826 times the median absolute deviation of the shell.
3. Each window voxel gets the weight `max(s - max(threshold_fraction * peak, 3 * noise), 0)`, where `s` is its intensity above the background (below it for `polarity="dark"`) and `peak` is the largest `s` in the window.
4. The new centre is the weighted mean of the voxel positions. Steps 1 to 4 repeat until the centre moves less than `tolerance_m`, so the window ends centred on the marker and does not cut it unevenly.

| Setting | Default | Why |
|---|---|---|
| `radius_m` | 6 mm | A few millimetres of click error around a marker of a few millimetres |
| Shell outer radius | 1.6 x radius | The shell then has about three times the volume of the window, enough voxels for a stable median |
| `threshold_fraction` | 0.5 | Half the peak keeps neighbouring tissue of moderate intensity out of the centroid |
| Noise floor | 3 noise deviations | Voxels that could be noise never carry weight |
| `min_contrast_to_noise` | 8 | The largest of several hundred noise voxels in a window reaches 3 to 4 deviations; 8 leaves a margin of two |
| `min_relative_contrast` | 0.05 of the image's intensity range | In a noiseless region any ripple has infinite contrast-to-noise; this keeps it from counting as a marker |
| Supporting voxels | at least 4 | The centre of a single bright voxel cannot be measured below the voxel size |
| `min_containment` | 0.9 | Share of the weight within 80 % of the radius. A compact marker gives 1, a rod through the window about 0.8 and a sheet about 0.64 |
| `max_iterations`, `tolerance_m` | 30, 0.1 micrometre | |

`FIDUCIAL_NOT_FOUND` is raised, with the measured values in the error details, when nothing in the window stands out, the contrast is too low, too few voxels stand out, the structure reaches the edge of the window, or the centre moves further than `radius_m` from the click. It is `INVALID_INPUT` when the window around the click or around the refined centre does not lie inside the volume (a marker cut by the edge of the volume has no measurable centre), or when the radius holds too few voxels for the grid.

The result carries the refined `Point`, the shift from the click, the background, noise, peak contrast, contrast-to-noise, number of supporting voxels, containment, and a `quality` between 0 and 1 equal to `containment * min(1, contrast_to_noise / (2 * min_contrast_to_noise))`. Quality is a ranking aid for the operator. It is not a probability and not an error estimate.

Measured in the tests: for 3 mm-radius spherical markers on an oblique grid of 1 x 1.2 x 2.5 mm voxels with noise, and clicks displaced by 1.2 mm per axis (standard deviation), the error over 24 clicks was 0.049 mm median and 0.118 mm maximum.

Limits: the centroid assumes a compact marker on a locally uniform background. A strong intensity gradient across the window, a second bright structure inside it, or a marker larger than the window biases or fails the measurement. The method does not model the shape of the marker.

## Image registration

`register_images_rigid` aligns a moving volume with the fixed reference volume. It takes two `GridImage` values (an array indexed `[i, j, k]`, a voxel affine in RAS metres, and a volume id) and never opens a file.

### Transform direction

SimpleITK returns the transform that maps **fixed-image points to moving-image points**. It is the transform a resampler needs to pull the moving image onto the fixed grid, and it is the opposite of the direction in which the picture appears to move.

| Name | Maps | Parent frame | Child frame | Use |
|---|---|---|---|---|
| `T_image_moving_from_image_reference` | reference-image points to moving-image points | `image_moving:<volume_id>` | `image_reference` | Resampling the moving image onto the reference grid. This is what SimpleITK returns |
| `T_image_reference_from_image_moving` | moving-image points to reference-image points | `image_reference` | `image_moving:<volume_id>` | Carrying an annotation made in the moving image into reference coordinates |

Both are returned as `Transform` records in RAS metres, and each is the exact inverse of the other. The conversion from SimpleITK's LPS millimetres happens once, in `sitk_adapter.py`. No variable in the package is named only `transform`, and no direction is inferred from a file name.

The direction is proved by tests on asymmetric volumes, not assumed: a known landmark is mapped both ways and lands within 2 mm of its true position, and each transform used the wrong way round misses by more than one and a half times the displacement. A further test looks up the brightest structure of the fixed image in the moving image through the transform, by voxel value.

A supplied initial transform must be `T_image_moving_from_image_reference`; the opposite direction is refused with `FRAME_MISMATCH`.

### Method and settings

| Aspect | Choice | Default | Why |
|---|---|---|---|
| Similarity | Mattes mutual information, `histogram_bins` | 32 bins | Depends only on the statistical relation between the two intensities, so it works across contrasts |
| Transform | Rigid: three rotations, three translations, about the centre of the fixed image | | |
| Optimiser | Regular-step gradient descent, `max_step_m`, `min_step_m`, `relaxation_factor` | 2 mm, 0.1 micrometre, 0.5 | The first step is about half a voxel of these volumes. The step halves each time the gradient reverses and the run stops when it falls below the minimum |
| Optimiser scales | Estimated from physical shifts | | A step then means the same displacement, in millimetres, for a rotation and for a translation |
| Multi-resolution | `shrink_factors`, `smoothing_sigmas_m` | 4, 2, 1 and 4 mm, 2 mm, 0 | Coarse levels widen the capture range; the final level uses the unsmoothed image |
| Iterations | `max_iterations` per level | 300 | |
| Sampling | Seeded random subset of fixed-image voxels, `sampling_fraction`, `min_samples_per_level` | 0.01, 30 000 | Each level uses `max(sampling_fraction, min_samples_per_level / voxels on that level)`, capped at 1, so the coarse levels of a small volume do not starve the histogram |
| Seed | `seed` | 0 | See reproducibility below |
| Interpolation | Linear, during optimisation and for the output | `linear` | `bspline` is also accepted. Nearest-neighbour is refused: it makes the similarity piecewise constant |
| Initialisation | `initializer` | `moments` | Aligns the centres of mass of the two images. `geometry` aligns the grid centres, `none` starts from identity, and a supplied transform overrides all three |

Only this metric and this optimiser are implemented. A parameter record that names another is refused instead of being run with something else. Settings beyond the fields of `ImageRegistrationParameters` are passed in its `additional` map; an unknown key or an out-of-range value raises `INVALID_INPUT`.

### Output

`register_images_rigid` returns an `ImageRegistrationOutcome` holding

- both transforms, as above;
- `resampled_moving`: the moving image resampled onto exactly the fixed grid (same shape and affine, 32-bit float), with `default_pixel_value` where the moving image has no data;
- `result`: an `ImageRegistrationResult` with the status, the metric value of every iteration tagged with its resolution level, the optimiser's stop reason, the final metric, the parameters and the diagnostics. `diagnostics.levels` lists the iterations, first and last metric and stop reason of each level;
- `transform_file_text`: the fixed-to-moving transform as an ITK transform file (`.tfm` text, LPS millimetres), written by SimpleITK's own writer. This is the form ITK tools and 3D Slicer read. In Slicer's terms it is the transform "from parent", and applying it to the moving volume displays that volume aligned with the reference;
- `processing_configuration`: the complete settings actually used, the sampling fraction of each level, the initialisation, the grids of both images, the library versions and a sentence stating the transform direction, as JSON-ready data;
- `elapsed_s`.

`build_inspection_overlays` produces the before-and-after inspection data on the fixed grid: both images scaled to 0..1 by their 1st and 99th percentiles, checkerboards of the fixed and the moving image before and after registration, and absolute-difference arrays with their means. The difference arrays are meaningful only for images of the same contrast; the checkerboards work for any pair.

Nothing is written to disk. The caller stores the outputs after a clean return, so a cancelled or failed run cannot leave partial output that looks complete.

### Progress and cancellation

`progress` is called once per optimiser iteration with the stage, level, iteration, metric and an overall fraction that never decreases; then once for the checking stage and once for resampling. `should_cancel` is polled before the start, at every iteration (of the main run and of the capture probe) and before each later stage. When it returns true the optimiser is stopped at once and `CortexNavError(JOB_CANCELLED)` is raised. No result object is returned. An exception raised inside either callback stops the run and is raised unchanged.

Measured in the tests: a registration that takes about 3 s when left alone stopped about 50 ms after the request.

### Quality checks

Without ground truth the accuracy of an image registration cannot be measured, and none is reported. The result carries diagnostics and a status. `valid` means only that none of the following checks fired. Each fired check is listed in `diagnostics.quality_flags`; the status is then `excessive_residual` and both transforms are marked `valid=False`.

| Flag | Criterion | Default | Why |
|---|---|---|---|
| `metric_worse_than_start` | Final similarity worse than the similarity at the starting transform by more than `metric_rtol` (relative), both evaluated on the full-resolution images with the same voxel sample | 0.001 | An optimiser that made things worse has failed |
| `not_converged` | The finest level ended at the iteration limit **and** some corner of the fixed image moved more than `convergence_shift_m` over the last `convergence_window` iterations | 0.1 mm over 20 iterations | A regular-step optimiser often circles its optimum with a small fixed step until the limit. That is harmless. Steady travel at the limit means the search was cut short |
| `outside_plausible_range` | Rotation from the starting transform above `max_plausible_rotation_rad`, or displacement of the fixed image's centre above `max_plausible_shift_m` | 0.6 rad (34 degrees), 50 mm | The largest departures for which the study below found no wrong result reported valid: rotations were run up to 34 degrees and beyond, and shifts from an identity start up to 60 mm. The departure is measured from the start, after initialisation |
| `low_overlap` | Share of fixed-image voxels that map inside the moving image below `min_overlap_fraction` | 0.3 | Mutual information can improve while two images slide apart until only background overlaps |
| `better_alignment_from_another_start` | The capture probe found a clearly better similarity from a rotated start | margin 5 % | See below |
| `field_of_view_cuts_object` | More than `max_face_foreground_share` of any boundary face of either grid is foreground, or more than `max_foreground_beyond_face` of one image's foreground lies beyond a face of the other grid under the result | 1 %, 1 % | See the next section |

The error code of a non-valid result is stored in `diagnostics.error_code` and raised by `raise_for_status()`. It is `FIELD_OF_VIEW_TRUNCATED` when `field_of_view_cuts_object` is the only flag: the optimisation worked and the remedy lies in the images. With any other flag it is `REGISTRATION_QUALITY_FAILED`.

A SimpleITK failure, for example no overlap between the images at the start, gives `failed_computation` with the library's message in the diagnostics and no transform.

### Capture probe

A local optimiser cannot tell whether it converged to the right optimum or to a wrong one. The probe looks for evidence of a wrong one.

1. The result is rotated about each of the three axes of the fixed image, through its centre, by plus and minus `probe_rotation_deg` (45 degrees) and, with `probe_flips`, by plus and minus 90 and by 180 degrees. That is 15 alternative starts. The quarter and half turns are where a result lands when the two images disagree about an axis convention.
2. Each start is optimised on the coarsest level only, for at most `probe_iterations` (60) iterations, and its similarity is evaluated on the full-resolution images with the same voxel sample as the result.
3. When the best alternative comes within `probe_margin` (5 %) of the result, it is refined on the remaining levels and evaluated again.
4. An alternative that ends more than 5 % better than the result sets the flag.

The probe never replaces the result. The best alternative and its transform are reported in `diagnostics.capture_probe` for the operator to inspect, since choosing between two optima is a decision, not a computation. The probe cannot prove that a result is the global optimum. It catches alternatives near its starts and nothing else. Setting `probe_rotation_deg` to zero turns it off. On the test volumes the probe adds 0.8 to 1.1 s to a run of 0.5 to 2.2 s.

### Field of view

Mutual information is computed where the two images overlap. When a grid cuts the object, the similarity is computed on a cut object, and its optimum can lie a few millimetres from the true alignment while the optimiser converges cleanly and every other check passes. The share of all voxels that overlap does not show this: it counts background, and it is one number for six faces. In the study below, runs that were wrong by 2 to 3 mm had the same overlap (0.58 to 0.69) as correct ones.

`measure_field_of_view` therefore measures the object and reports each of the six faces of each grid (`i_low`, `i_high`, `j_low`, `j_high`, `k_low`, `k_high`: the first and last index along each array axis).

- **Foreground rule.** A voxel is foreground when its intensity is above Otsu's threshold of its own image, found on a 256-bin histogram from the minimum to the 99.5th percentile. Brighter voxels are counted in the last bin, so a few very bright voxels cannot lift the threshold above the tissue. The rule assumes a dark background. An image with a single intensity has no foreground.
- **Each image on its own.** For every face of the grid, the share of that face's voxels that are foreground. It is zero when the object lies inside the grid.
- **Under the result.** For every face of the other grid, the share of this image's foreground that the transform puts beyond it, in both directions. It is zero when each image shows everything the other shows.

A result is not `valid` when any face share exceeds `max_face_foreground_share` or any share beyond a face exceeds `max_foreground_beyond_face`. Both default to 1 %.

- Both measures are exactly zero for an object inside both fields of view, so the limit is a tolerance and not a tuned boundary. One percent of a face is about 20 voxels on the test grids: more than noise speckle or a soft edge grazing the face, less than any real cut.
- The limit was not fitted to the wrong cases. The first wrong result in the study has 31 % of a face in foreground and 10.9 % of the foreground unmatched. The check also rejects cut cases that were recovered correctly, and that is intended: a result on a cut object lies outside the range in which validity was demonstrated.
- **Both measures are needed.** Two scans that are cut at the same place leave almost nothing unmatched, and they still go wrong under rotation: in the cut scene of the study, two same-contrast runs at 20 degrees were wrong by 3.0 and 3.2 mm with 0.3 and 0.6 % of the foreground unmatched and no other check fired. Only the face measure rejected them. The measure under the result still works when the cut end of the object is too faint in one image to count as foreground there.

All measured values, the two limits and the worst face of each kind are stored in `diagnostics.field_of_view`. The status detail names the face, for example "36 % of face j_high of the moving image's grid is foreground", and says what to do: use images whose field of view holds the whole object with a margin.

A scan that ends inside the object, such as a head scan that stops at the neck, is cut by definition and is never `valid` with the default limits. The limits are settings. Raising `max_face_foreground_share` accepts a known cut, and the result is then outside the demonstrated range; the cut scene below shows what errors to expect there.

### Measured capture range

Measured with `tests/unit/registration/capture_range_study.py` on the synthetic volumes of the test fixtures, with default settings. The fixed volume is 44 x 52 x 40 voxels of 3.6 x 3.2 x 4.0 mm on an oblique grid; the moving volume has voxels of 4.0 x 3.5 x 3.6 mm on a different oblique grid. The object is a body of about 105 x 130 x 115 mm with five internal structures and no plane of symmetry. "Other contrast" applies a non-monotonic intensity remapping, Gaussian noise of 0.02 (about 2 % of the intensity range) and a smooth multiplicative bias field of amplitude 0.15 to the moving image.

Each row covers four directions: the three axes and one oblique direction. "Recovered" means a median error below 2 mm at twelve independent landmarks. "Wrong but valid" counts cases at or above 2 mm that were nevertheless reported `valid`.

The study has three scenes.

- **Standard**: a moving grid of 40 x 46 x 44 voxels that leaves 10 to 28 mm around the object. Larger translations push the object out of it.
- **Wide**: a moving grid of 62 x 78 x 72 voxels that still holds the object after a 60 mm translation.
- **Cut**: both grids displaced so that they cut the object at the same place, at one of three ends.

#### Summary by state

| Scene | Runs | Reported valid | Largest error among valid runs | Rejected for the field of view only (of which recovered) | Rejected by another check (of which recovered) | Valid with an error of 2 mm or more |
|---|---|---|---|---|---|---|
| Standard, `moments` start | 160 | 67 | 1.47 mm | 35 (32) | 58 (11) | 0 |
| Wide, `moments` start | 80 | 75 | 1.26 mm | 0 | 5 (2) | 0 |
| Wide, identity start | 80 | 61 | 1.25 mm | 0 | 19 (17) | 0 |
| Cut, `moments` start | 120 | 0 | none valid | 80 (78) | 40 (30) | 0 |
| All | 440 | 203 | 1.47 mm | 115 (110) | 122 (60) | 0 |

No run was reported valid with a median landmark error of 2 mm or more. Without the field-of-view check, three standard runs would be: translations of 40, 50 and 60 mm along y with the other contrast, wrong by 2.03, 2.75 and 2.89 mm. A test lifts the two limits and shows the 50 mm run accepted and wrong.

#### Rotation, standard scene

Rotation about the object centre. No field of view cuts the object in any of these runs.

| Rotation (deg) | Images | Recovered | Reported valid | Wrong but valid | Median landmark error per direction (mm) |
|---|---|---|---|---|---|
| 5 | same contrast | 4/4 | 4/4 | 0 | 0.24, 0.09, 0.02, 0.15 |
| 5 | other contrast, noise, bias | 4/4 | 4/4 | 0 | 1.24, 1.17, 1.04, 1.03 |
| 10 | same contrast | 4/4 | 4/4 | 0 | 0.19, 0.09, 0.02, 0.17 |
| 10 | other contrast, noise, bias | 4/4 | 4/4 | 0 | 1.04, 1.18, 1.25, 1.04 |
| 15 | same contrast | 4/4 | 4/4 | 0 | 0.22, 0.22, 0.05, 0.16 |
| 15 | other contrast, noise, bias | 4/4 | 4/4 | 0 | 1.18, 1.28, 1.18, 1.07 |
| 20 | same contrast | 4/4 | 4/4 | 0 | 0.25, 0.24, 0.07, 0.26 |
| 20 | other contrast, noise, bias | 4/4 | 2/4 | 0 | 1.02, 1.63, 1.29, 1.27 |
| 25 | same contrast | 4/4 | 4/4 | 0 | 0.22, 0.23, 0.05, 0.23 |
| 25 | other contrast, noise, bias | 2/4 | 2/4 | 0 | 1.06, 3.56, 1.24, 2.72 |
| 30 | same contrast | 4/4 | 4/4 | 0 | 0.22, 0.24, 0.10, 0.41 |
| 30 | other contrast, noise, bias | 2/4 | 1/4 | 0 | 0.84, 6.00, 1.23, 4.46 |
| 34 | same contrast | 4/4 | 4/4 | 0 | 0.15, 0.25, 0.06, 0.21 |
| 34 | other contrast, noise, bias | 2/4 | 1/4 | 0 | 0.94, 5.03, 1.47, 6.09 |
| 40 | same contrast | 3/4 | 0/4 | 0 | 0.18, 0.80, 0.09, 2.23 |
| 40 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 3.30, 8.13, 4.70, 5.21 |
| 50 | same contrast | 3/4 | 0/4 | 0 | 1.21, 5.00, 0.12, 1.42 |
| 50 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 19.43, 15.31, 5.07, 14.61 |
| 60 | same contrast | 1/4 | 0/4 | 0 | 17.83, 9.12, 0.06, 4.08 |
| 60 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 25.80, 24.38, 10.94, 19.47 |
| 90 | same contrast | 0/4 | 0/4 | 0 | 43.26, 49.12, 38.35, 33.15 |
| 90 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 53.36, 44.56, 60.63, 38.18 |
| 135 | same contrast | 0/4 | 0/4 | 0 | 75.11, 68.28, 76.76, 73.87 |
| 135 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 74.88, 64.17, 76.56, 66.66 |
| 180 | same contrast | 0/4 | 0/4 | 0 | 75.05, 68.61, 76.67, 73.59 |
| 180 | other contrast, noise, bias | 0/4 | 0/4 | 0 | 75.47, 68.17, 76.90, 71.39 |

#### Translation, standard scene

The last two columns are the two field-of-view measures per direction: the largest foreground share of a grid face, and the largest share of one image's foreground beyond a face of the other grid.

| Translation (mm) | Images | Recovered | Reported valid | Wrong but valid | Median landmark error per direction (mm) | Face share (%) | Foreground beyond a face (%) |
|---|---|---|---|---|---|---|---|
| 5 | same contrast | 4/4 | 4/4 | 0 | 0.04, 0.05, 0.04, 0.08 | 0, 0, 0, 0 | 0.0, 0.0, 0.0, 0.0 |
| 5 | other contrast, noise, bias | 4/4 | 4/4 | 0 | 0.97, 1.05, 1.11, 0.98 | 0, 0, 0, 0 | 0.0, 0.0, 0.0, 0.0 |
| 10 | same contrast | 4/4 | 4/4 | 0 | 0.05, 0.05, 0.05, 0.04 | 0, 1, 0, 0 | 0.0, 0.0, 0.0, 0.0 |
| 10 | other contrast, noise, bias | 4/4 | 3/4 | 0 | 0.98, 1.16, 1.13, 0.91 | 0, 5, 0, 0 | 0.0, 0.0, 0.0, 0.0 |
| 20 | same contrast | 4/4 | 3/4 | 0 | 0.05, 0.07, 0.04, 0.06 | 0, 11, 0, 0 | 0.0, 1.3, 0.0, 0.0 |
| 20 | other contrast, noise, bias | 4/4 | 2/4 | 0 | 1.05, 1.19, 1.09, 0.94 | 0, 16, 3, 0 | 0.0, 1.1, 0.0, 0.0 |
| 30 | same contrast | 4/4 | 1/4 | 0 | 0.04, 0.10, 0.06, 0.04 | 1, 20, 11, 0 | 0.0, 5.6, 0.7, 0.0 |
| 30 | other contrast, noise, bias | 4/4 | 0/4 | 0 | 0.93, 1.41, 0.94, 1.14 | 7, 25, 17, 4 | 0.0, 4.9, 0.7, 0.0 |
| 40 | same contrast | 4/4 | 0/4 | 0 | 0.04, 0.11, 0.09, 0.05 | 18, 26, 22, 7 | 1.9, 12.4, 5.5, 0.1 |
| 40 | other contrast, noise, bias | 3/4 | 0/4 | 0 | 1.02, 2.03, 1.24, 0.99 | 23, 31, 28, 12 | 2.2, 10.9, 5.4, 0.1 |
| 50 | same contrast | 4/4 | 0/4 | 0 | 0.05, 0.16, 0.08, 0.08 | 30, 32, 30, 14 | 8.6, 21.0, 13.5, 2.0 |
| 50 | other contrast, noise, bias | 3/4 | 0/4 | 0 | 0.75, 2.75, 1.53, 0.79 | 36, 36, 36, 20 | 8.8, 18.6, 12.8, 2.0 |
| 60 | same contrast | 4/4 | 0/4 | 0 | 0.09, 0.20, 0.19, 0.16 | 39, 35, 36, 22 | 18.7, 31.0, 23.1, 5.2 |
| 60 | other contrast, noise, bias | 3/4 | 0/4 | 0 | 0.90, 2.89, 1.59, 1.10 | 46, 39, 42, 27 | 18.3, 28.0, 21.7, 4.9 |

Every run that is not valid in this table was rejected by the field-of-view check alone.

#### Translation, wide scene

The same translations with a moving grid that holds the object, once from the default `moments` start and once from an identity start (`initializer: none`), where the optimiser has to cover the whole distance. No field of view cuts the object.

| Translation (mm) | Images | Recovered, `moments` | Valid, `moments` | Error per direction, `moments` (mm) | Recovered, identity | Valid, identity | Error per direction, identity (mm) |
|---|---|---|---|---|---|---|---|
| 5 | same contrast | 4/4 | 4/4 | 0.03, 0.04, 0.04, 0.08 | 4/4 | 4/4 | 0.03, 0.06, 0.04, 0.07 |
| 5 | other contrast, noise, bias | 4/4 | 4/4 | 0.98, 0.98, 1.17, 1.02 | 4/4 | 4/4 | 1.01, 0.99, 1.17, 1.02 |
| 10 | same contrast | 4/4 | 4/4 | 0.04, 0.05, 0.05, 0.04 | 4/4 | 4/4 | 0.04, 0.05, 0.05, 0.03 |
| 10 | other contrast, noise, bias | 4/4 | 4/4 | 0.97, 0.98, 1.06, 0.97 | 4/4 | 4/4 | 0.97, 0.99, 1.04, 0.96 |
| 20 | same contrast | 4/4 | 4/4 | 0.05, 0.09, 0.04, 0.06 | 4/4 | 4/4 | 0.05, 0.08, 0.04, 0.06 |
| 20 | other contrast, noise, bias | 4/4 | 4/4 | 1.09, 1.07, 1.10, 0.91 | 4/4 | 4/4 | 1.09, 1.08, 1.10, 0.92 |
| 30 | same contrast | 4/4 | 4/4 | 0.05, 0.05, 0.03, 0.04 | 4/4 | 4/4 | 0.05, 0.04, 0.03, 0.04 |
| 30 | other contrast, noise, bias | 4/4 | 4/4 | 0.94, 0.97, 1.04, 1.11 | 4/4 | 4/4 | 0.94, 0.98, 1.05, 1.11 |
| 40 | same contrast | 4/4 | 4/4 | 0.05, 0.02, 0.02, 0.03 | 4/4 | 4/4 | 0.04, 0.02, 0.11, 0.05 |
| 40 | other contrast, noise, bias | 4/4 | 4/4 | 1.05, 0.95, 1.09, 1.10 | 4/4 | 4/4 | 1.03, 0.96, 1.09, 1.10 |
| 50 | same contrast | 4/4 | 4/4 | 0.05, 0.04, 0.03, 0.03 | 4/4 | 2/4 | 0.05, 0.04, 0.08, 0.06 |
| 50 | other contrast, noise, bias | 4/4 | 4/4 | 1.03, 1.14, 1.25, 1.05 | 4/4 | 1/4 | 1.03, 1.13, 1.13, 1.06 |
| 60 | same contrast | 4/4 | 4/4 | 0.04, 0.05, 0.05, 0.03 | 4/4 | 0/4 | 0.04, 0.05, 0.05, 0.11 |
| 60 | other contrast, noise, bias | 4/4 | 4/4 | 1.09, 1.04, 1.06, 0.99 | 4/4 | 0/4 | 1.09, 1.07, 1.05, 0.98 |

From an identity start the runs at 50 and 60 mm that are not valid were flagged `outside_plausible_range`: their shift from the start exceeds the declared 50 mm. All of them were recovered.

Rotations of 10, 20 and 30 degrees in the wide scene, from either start, gave the same picture as in the standard scene: no wrong result was reported valid.

#### Cut scene

Both grids are displaced by 30 to 40 mm so that the same end of the object lies outside both, and the moving grid follows the object's displacement but not its rotation.

| Cut | Perturbation (deg or mm) | Images | Recovered | Reported valid | Median landmark error per direction (mm) | Face share (%) | Foreground beyond a face (%) |
|---|---|---|---|---|---|---|---|
| cut at -x | rotation 5 | same contrast | 4/4 | 0/4 | 0.09, 0.84, 0.13, 0.08 | 13, 12, 12, 12 | 0.6, 0.5, 0.7, 0.6 |
| cut at -x | rotation 5 | other contrast, noise, bias | 4/4 | 0/4 | 1.09, 1.12, 1.33, 1.22 | 18, 18, 18, 18 | 0.4, 0.4, 0.4, 0.4 |
| cut at -x | rotation 10 | same contrast | 4/4 | 0/4 | 0.05, 0.50, 0.12, 0.69 | 13, 12, 12, 12 | 0.6, 0.5, 0.7, 0.7 |
| cut at -x | rotation 10 | other contrast, noise, bias | 3/4 | 0/4 | 0.92, 1.62, 1.43, 2.42 | 18, 17, 18, 18 | 0.4, 0.3, 0.5, 0.4 |
| cut at -x | rotation 20 | same contrast | 2/4 | 0/4 | 0.06, 3.00, 1.33, 3.20 | 13, 10, 11, 11 | 0.6, 0.3, 0.7, 0.6 |
| cut at -x | rotation 20 | other contrast, noise, bias | 2/4 | 0/4 | 0.98, 5.12, 1.60, 5.65 | 18, 16, 17, 17 | 0.4, 0.4, 0.8, 0.6 |
| cut at -x | translation 10 | same contrast | 4/4 | 0/4 | 0.12, 0.12, 0.12, 0.12 | 13, 13, 13, 13 | 0.6, 0.6, 0.6, 0.6 |
| cut at -x | translation 10 | other contrast, noise, bias | 4/4 | 0/4 | 1.05, 1.03, 1.04, 1.04 | 18, 18, 18, 18 | 0.4, 0.4, 0.4, 0.4 |
| cut at -x | translation 20 | same contrast | 4/4 | 0/4 | 0.12, 0.12, 0.12, 0.12 | 13, 13, 13, 13 | 0.6, 0.6, 0.6, 0.6 |
| cut at -x | translation 20 | other contrast, noise, bias | 4/4 | 0/4 | 1.02, 1.06, 1.06, 1.04 | 18, 18, 18, 18 | 0.4, 0.4, 0.4, 0.4 |
| cut at -y | rotation 5 | same contrast | 4/4 | 0/4 | 0.02, 0.21, 0.22, 0.06 | 19, 19, 19, 19 | 0.9, 0.9, 1.4, 1.2 |
| cut at -y | rotation 5 | other contrast, noise, bias | 4/4 | 0/4 | 0.88, 0.65, 0.80, 0.75 | 23, 23, 22, 22 | 1.1, 1.1, 1.6, 1.4 |
| cut at -y | rotation 10 | same contrast | 4/4 | 0/4 | 1.23, 0.34, 0.31, 0.10 | 19, 19, 19, 19 | 1.0, 0.9, 1.9, 1.5 |
| cut at -y | rotation 10 | other contrast, noise, bias | 4/4 | 0/4 | 0.80, 0.71, 0.75, 0.72 | 23, 23, 22, 22 | 1.3, 1.1, 2.3, 1.8 |
| cut at -y | rotation 20 | same contrast | 4/4 | 0/4 | 1.95, 0.44, 0.25, 0.50 | 19, 19, 19, 19 | 1.8, 0.8, 3.1, 2.3 |
| cut at -y | rotation 20 | other contrast, noise, bias | 2/4 | 0/4 | 2.09, 0.80, 0.78, 2.91 | 22, 23, 20, 21 | 2.3, 1.0, 3.7, 2.7 |
| cut at -y | translation 10 | same contrast | 4/4 | 0/4 | 0.14, 0.14, 0.14, 0.14 | 19, 19, 19, 19 | 0.9, 0.9, 0.9, 0.9 |
| cut at -y | translation 10 | other contrast, noise, bias | 4/4 | 0/4 | 0.84, 0.85, 1.02, 0.94 | 23, 23, 23, 23 | 1.1, 1.1, 1.1, 1.1 |
| cut at -y | translation 20 | same contrast | 4/4 | 0/4 | 0.14, 0.14, 0.14, 0.14 | 19, 19, 19, 19 | 0.9, 0.9, 0.9, 0.9 |
| cut at -y | translation 20 | other contrast, noise, bias | 4/4 | 0/4 | 0.85, 0.84, 1.07, 1.00 | 23, 23, 23, 23 | 1.1, 1.1, 1.2, 1.1 |
| cut at +z | rotation 5 | same contrast | 4/4 | 0/4 | 0.22, 0.07, 0.09, 0.25 | 23, 23, 23, 23 | 0.9, 1.2, 1.0, 1.0 |
| cut at +z | rotation 5 | other contrast, noise, bias | 4/4 | 0/4 | 1.09, 1.84, 1.60, 1.31 | 28, 27, 28, 28 | 1.4, 2.0, 1.8, 1.5 |
| cut at +z | rotation 10 | same contrast | 4/4 | 0/4 | 0.35, 0.18, 0.07, 0.28 | 23, 23, 23, 23 | 1.4, 1.8, 0.9, 1.3 |
| cut at +z | rotation 10 | other contrast, noise, bias | 4/4 | 0/4 | 1.55, 1.51, 1.62, 1.45 | 28, 27, 28, 28 | 1.8, 2.2, 2.1, 1.8 |
| cut at +z | rotation 20 | same contrast | 2/4 | 0/4 | 2.88, 0.68, 0.07, 2.37 | 23, 23, 23, 23 | 2.3, 3.3, 0.8, 1.9 |
| cut at +z | rotation 20 | other contrast, noise, bias | 1/4 | 0/4 | 4.94, 4.16, 1.71, 3.90 | 27, 24, 28, 27 | 2.9, 3.8, 2.8, 2.4 |
| cut at +z | translation 10 | same contrast | 4/4 | 0/4 | 0.08, 0.08, 0.08, 0.08 | 23, 23, 23, 23 | 1.0, 1.0, 1.0, 1.0 |
| cut at +z | translation 10 | other contrast, noise, bias | 4/4 | 0/4 | 1.36, 1.36, 1.22, 1.28 | 28, 28, 28, 28 | 1.7, 1.7, 1.5, 1.6 |
| cut at +z | translation 20 | same contrast | 4/4 | 0/4 | 0.08, 0.08, 0.08, 0.08 | 23, 23, 23, 23 | 1.0, 1.0, 1.0, 1.0 |
| cut at +z | translation 20 | other contrast, noise, bias | 4/4 | 0/4 | 1.35, 1.36, 1.23, 1.19 | 28, 28, 28, 28 | 1.7, 1.7, 1.4, 1.5 |

With translations alone a cut pair was always recovered, with errors of 0.08 to 1.36 mm. With rotations of 10 and 20 degrees, 12 of 48 runs were wrong, by up to 5.65 mm. None of the 120 runs is valid.

#### What the numbers say

- **Rotation, same contrast.** Every case from 5 to 34 degrees was recovered, with errors of 0.02 to 0.41 mm, and reported valid. At 40 and 50 degrees three of four were still recovered, and all were flagged because they exceed the plausible range. Nothing at or above 90 degrees was recovered.
- **Rotation, other contrast with noise and bias.** Every case up to 20 degrees was recovered, with errors of 1.0 to 1.6 mm. At 20 degrees two of the four recovered cases were flagged `not_converged`. From 25 to 34 degrees two of four failed at each angle, with errors of 2.7 to 6.1 mm, and every failure was flagged. Nothing at or above 40 degrees was recovered.
- **Rotation is unaffected by the field-of-view check.** The object stays inside both grids when it turns about its centre, and both measures are zero in all 104 standard rotation runs. Half turns and quarter turns, where the similarity has a strong false optimum, were all caught by the capture probe.
- **Translation is limited by the field of view, not by the optimiser.** With a grid that holds the object, every translation up to 60 mm was recovered for both contrasts, with errors of at most 1.25 mm, from either start. In the standard scene the object reaches a face of the tight moving grid from 10 mm along y, 20 mm along z and 30 mm along x and the oblique direction, and the result is rejected from there on.
- **A cut object is outside the validated range**, whether one image is cut or both.

The validated range, in which every run of the study that was reported valid was correct, is therefore:

- the object inside both fields of view (both measures at or below 1 %);
- rotation from the start up to 34 degrees. For images of the same contrast every case in that range was valid and recovered. For another contrast with noise and bias every case up to 15 degrees was, and from 20 degrees some results are rejected as not converged;
- shift from the start up to 50 mm. With the `moments` start, which removes the translation first, translations up to 60 mm were valid and recovered.

Outside it a result is rejected, with the reason. Supply an initial transform for larger rotations and use images that hold the whole object.

### Reproducibility

- The sampling seed fixes the voxel subset. SimpleITK treats a seed of 0 as "use the clock", so the seed handed to it is `seed + 1`; every value of `ImageRegistrationParameters.seed`, including 0, is then reproducible. The stored configuration records both, the second as `sampling_seed_given_to_simpleitk`.
- `number_of_threads` defaults to 1. With one thread a run repeats bit for bit: the tests compare the matrices and the full metric trace of two runs for equality. With more threads the sums are accumulated in a varying order and results can differ in the last digits. The process-wide SimpleITK thread setting is restored after every run.

## Measured performance

![Error of the robust and the ordinary fit at held-out targets, for 20 seeds with gross outliers](images/chart-robust-registration.svg)

*From the full benchmark: 20 % of the fiducials are gross outliers. The robust fit is better for every seed.*

Measured with `tests/unit/registration/registration_measurements.py`; durations are each outcome's `elapsed_s`.

| Operation | Measured |
|---|---|
| Point registration, weighted least squares, 10 pairs | median 3.9 ms, maximum 6.7 ms over 200 runs |
| Point registration, robust fit with 500 samples, 10 pairs | median 72 ms, maximum 89 ms over 50 runs |
| The same with a bootstrap of 1000 resamples of 20 targets | median 85 ms, maximum 100 ms over 20 runs |
| Image registration, same contrast, no noise | 1.51 s with the capture probe, 0.45 s without; 346 iterations |
| Image registration, other contrast, noise and bias | 3.00 s with the capture probe, 2.16 s without; 612 iterations |
| Fiducial localisation, one click | 1 to 2 ms |

Conditions: Python 3.10.12, NumPy 2.2.6, SimpleITK 2.6.0, one SimpleITK thread, a 16-thread x86-64 desktop processor under WSL 2. The image volumes are 44 x 52 x 40 and 40 x 46 x 44 voxels. Larger volumes cost more per iteration only through the number of sampled voxels, which is `max(1 % of the level, 30 000)` at each level. Most of the point-registration time is validation and record building, not the fit.

Accuracy on synthetic data, from the gate tests in `tests/unit/registration`:

| Condition | Measured |
|---|---|
| Point registration without noise, 10 fiducials, 20 held-out targets | RMS target error below 1e-6 m (the fit reproduces the true transform to rounding) |
| 0.25 mm noise per axis, 10 fiducials, 30 seeds, 20 held-out targets each | Per-seed RMS target error: median 0.153 mm, 95th percentile 0.256 mm, maximum 0.280 mm. Single targets: 95th percentile 0.268 mm, maximum 0.360 mm |
| The same with 2 of 10 fiducials displaced by 15 to 30 mm, 30 seeds | Ordinary fit: median 3.48 mm. Robust fit: median 0.153 mm, 95th percentile 0.284 mm, maximum 0.293 mm |
| Image registration, 12 cases: rotations up to 23 degrees, translations up to 17 mm, six of each contrast, with and without noise and bias | Median landmark error per case 0.04 to 1.06 mm; median over the cases 0.28 mm. 11 of the 12 are reported valid. In the twelfth the displaced object reaches a face of the tight moving grid and the result (0.91 mm) is rejected for its field of view; on a moving grid with a margin the same case is valid |

These figures describe the synthetic fixtures. They are not a claim about any real image, tracker or phantom.

## Limits

- **Rigid only.** Neither registration models scale, shear or deformation. Geometric distortion of an MR image, tissue shift and a phantom that differs from its model all end up as residual or as unseen bias.
- **Isotropic weighting.** Anisotropic fiducial localisation error is reduced to one variance per pair.
- **FRE is not accuracy.** A `valid` point registration has passed gross-error checks. Its accuracy at a target is known only where independent check points were measured.
- **The bootstrap is a dispersion.** Its measured coverage is below nominal and it cannot see shared bias.
- **Image registration quality is not measured on real data.** `valid` means that no declared check fired: the optimisation converged and improved the similarity, the motion and the overlap are plausible, no better optimum was found from a rotated start, and no field of view cuts the object. In the study no such result was wrong by 2 mm or more. That is evidence about synthetic volumes, not a measurement on the image at hand.
- **The capture range is specific to the data.** It was measured on small synthetic volumes with 3 to 4 mm voxels. It depends on the object's shape, the contrast and the noise. The plausible-range limits are defaults derived from that measurement and should be set again for other data.
- **Cut objects are rejected, not handled.** A scan that ends inside the object is never `valid` with the default limits, although many such registrations are correct. Nothing here models or compensates a cut.
- **The foreground rule assumes a bright object on a dark background.** An object darker than its surroundings, or a background as bright as the object, defeats it; both field-of-view measures are then meaningless and usually zero.
- **Mutual information assumes a consistent intensity relation.** A strong bias field, contrast enhancement in one image only, or large missing regions weaken it.
- **Research use.** The thresholds are engineering defaults for a simulator. None has been validated for clinical use.

## Reproducing the measurements

```
python -m pytest tests/unit/registration -q -s
python tests/unit/registration/capture_range_study.py
python tests/unit/registration/capture_range_study.py --scene wide --rotations 10 20 30
python tests/unit/registration/capture_range_study.py --scene wide --initializer none --rotations 10 20 30
python tests/unit/registration/capture_range_study.py --scene cut
python tests/unit/registration/registration_measurements.py
```

The first command runs the tests and prints the measured figures of the gates. The four study commands print the capture-range tables of the standard, wide and cut scenes; each takes five to fifteen minutes. The last prints the timings and takes about one minute.
