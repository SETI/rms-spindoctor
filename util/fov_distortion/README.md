# FOV distortion and camera-twist analysis

Measures, per instrument and directly from star fields, the two components of the
camera-pointing error that survive the geometry oops already applies:

- **Rotational error (FOV twist)** -- a single rigid rotation about the optical
  center. A twist that is the same on every frame of an instrument is a static
  camera-frame alignment error correctable in a pointing kernel; a twist that
  scatters frame to frame is genuine per-frame attitude error that navigation
  must fit per frame. The analysis produces a per-instrument verdict and a
  `fit_camera_rotation` recommendation.
- **Lateral residual distortion** -- the field-position-dependent displacement
  left after the known distortion model is removed, fitted to the same low-order
  radial model the simulator plants so the coefficients feed the simulator
  distortion stage.

## Layout

| Module | Role |
| --- | --- |
| `decompose.py` | Pure-numpy decomposition of a per-star residual field into a rigid twist plus a radial distortion model. No spindoctor imports. |
| `aggregate.py` | Per-instrument twist-consistency verdict and rotation-fitting recommendation. No spindoctor imports. |
| `measure.py` | Per-frame measurement: load, navigate for the translation prior, centroid every predictable star, decompose. |
| `results.py` | Per-instrument aggregation over frames, including the pooled radial model. |
| `plots.py` | Per-frame residual-field figure and per-instrument twist, radial, and 2-D non-rotational distortion-map figures. |
| `config.py` / `configs/` | Per-instrument-and-camera cohort definitions (frame lists + detection parameters). |
| `run.py` | Campaign driver. |
| `tests/` | Unit tests on synthetic point clouds and images (no holdings needed). |

## Running

After `source /seti/newnav/setup.sh`, from the repository root:

```bash
python util/fov_distortion/run.py util/fov_distortion/configs/coiss_nac.yaml --workers 6
python util/fov_distortion/run.py util/fov_distortion/configs/*.yaml --workers 8
```

Artifacts default to `_work/fov_distortion/<cohort>/`:

- `<cohort>_frames.csv` -- one row per frame (twist, radial coefficients, RMS residuals).
- `<cohort>_summary.json` -- the instrument summary and recommendation.
- `figures/` -- the twist, radial, non-rotational distortion-map, and
  representative sample figures.

Pass `--report-figures` to also write the twist, radial, and sample figures into
`docs/fov_distortion_report/_figures/` for the documentation report. Pass
`--limit N` for a quick run over the first N frames of each cohort.

## Method

For each frame the tool runs star-only navigation to recover the translation
prior, then PSF-centroids every predictable catalog star and hands the
predicted / detected pairs to the decomposition. Each predicted position is
shifted by the navigation offset, so the radial term is fitted at the stars'
positions on the detector. The rotation fit is done on the
collected pairs independent of the navigation `fit_camera_rotation` setting, so
an instrument that ships with rotation fitting off is measured as well. The
twist and the radial term are decoupled by alternating their fits. The twist's
uncertainty comes from the stars' lever arms about their own weighted centroid,
because the fit's translation is free: a compact star field gets the same
uncertainty wherever it sits on the detector.

The radial term is fitted on the powers 3 and 5 of the normalized field radius,
the displacement drawn by the simulator warp. The fitted displacement is positive
outward: a positive coefficient puts a detected star farther from the center
than its prediction. The simulator's distortion warp reads each output pixel
from a source position, so a positive `k1` there draws a star inward. The `k1`
and `k2` reported by the tool (the `radial_k1` and `radial_k2` columns and
`k_sim` in the summary) are the warp coefficients whose drawn displacement
matches the fitted one out to the farthest fitted star (`rho_max_n` in the
summary), ready for a simulator `distortion_residual` block. Beyond that star the fit is an
extrapolation, and matching it there could reverse the drawn displacement at the
measured radii. To first order the warp coefficients are the negated
displacement coefficients, and `coeffs_px` in the summary holds the displacement
fit itself.

One cohort holds one binning mode: the summary pools every frame's stars in one
pixel grid and refuses frames of two image shapes.

A frame contributes to the instrument summary only if navigation locks and
enough stars survive the centroid and residual gates. The per-frame CSV records
the status of every attempted frame.

## Tests

```bash
python -m pytest util/fov_distortion/tests/
```

The tests run on synthetic point clouds and images and need no holdings,
kernels, or star catalogs.
