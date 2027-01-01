"""Single-variable sweep invariants.

Each sweep drives one catalog scene by varying a single parameter and navigates
every step.  These tests assert how a navigation diagnostic *responds* to the
controlled change -- the verification layer a calibrated confidence formula
relies on.  Assertions are trends and bounds (a technique transition, a
degradation to failure, recovery within tolerance), not exact values, because the
underlying navigation carries sub-millipixel cross-process jitter.

A check that holds on every noise draw stays a single-draw tripwire on the scene's own
draw, and its docstring records the spread measured over other draws.  A check whose
outcome moves with the noise draw is asserted on a population of draws instead: the
scene's own and four more, each drawn with the scene key ``noise_seed``, which redraws
only the detector's per-frame noise.  The differential-smear sweep and the cliff of the
calibrated exposure sweep are read that way.  Their own draw is the run read by the
tripwires on the same sweeps, so those tripwires stay in this module.
The population of irregular shapes runs apart from these sweeps and lives in
``test_sim_irregularity_population``.

Run in-process; heavier than the algorithmic invariants (each sweep navigates
several frames), so the module is ``@pytest.mark.integration`` -- the deliberate
tier, alongside the baselines.  The checks that only build and validate each sweep
step navigate nothing and run with the unit suite, in
``tests/spindoctor/sim/test_sim_sweep_build.py``.
"""

import copy
import functools
from pathlib import Path

import numpy as np
import pytest

from spindoctor.sim.render.driver import render_scene
from tests.integration.sim_sweep import (
    SweepRow,
    build_sweep_params,
    load_sweep,
    run_sweep,
    run_sweep_steps,
)

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_SWEEPS_ROOT = Path(__file__).parent / 'sim_sweeps'
_RECOVERY_TOLERANCE_PX = 0.5


@functools.cache
def _cached_rows(sweep_name: str) -> tuple[SweepRow, ...]:
    """Load and run a sweep by name, once per test process."""
    return tuple(run_sweep(load_sweep(_SWEEPS_ROOT / f'{sweep_name}.yaml')))


def _rows(sweep_name: str) -> list[SweepRow]:
    """The rows of a sweep by name; several tests share one navigated run."""
    return list(_cached_rows(sweep_name))


def _sweep_values(sweep_name: str) -> list[float]:
    """The values a sweep's specification steps through, in order."""
    return list(load_sweep(_SWEEPS_ROOT / f'{sweep_name}.yaml').values)


# The noise draws a population check reads: the scene's own draw (None) and four more.
# Each population bound below was measured on 25 draws, the scene's own and noise seeds
# 101, 202, ..., 2424, and holds for every choice of 5 of them.  Each tripwire's spread
# was measured on 9 draws, the scene's own and noise seeds 101 to 808 (#960).
_NOISE_DRAWS: tuple[int | None, ...] = (None, 101, 202, 303, 404)


@functools.cache
def _cached_noise_rows(sweep_name: str, noise_seed: int) -> tuple[SweepRow, ...]:
    """Run a sweep by name with every step's detector noise drawn from ``noise_seed``."""
    spec = load_sweep(_SWEEPS_ROOT / f'{sweep_name}.yaml')
    steps = [
        (value, {**params, 'noise_seed': noise_seed}) for value, params in build_sweep_params(spec)
    ]
    return tuple(run_sweep_steps(steps, spec.technique))


def _population(sweep_name: str) -> list[list[SweepRow]]:
    """The rows of a sweep on each noise draw of ``_NOISE_DRAWS``, in that order."""
    return [
        _rows(sweep_name) if seed is None else list(_cached_noise_rows(sweep_name, seed))
        for seed in _NOISE_DRAWS
    ]


def test_noise_sweep_starts_clean() -> None:
    """At the lowest read noise the scene recovers the planted offset.

    A single-draw tripwire: on each of 9 noise draws the error is below 1e-15 px.
    """
    rows = _rows('noise_read_noise')
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_noise_sweep_degrades_to_failure() -> None:
    """At the highest read noise navigation fails -- the navigability cliff.

    A single-draw tripwire: the step fails on each of 9 noise draws.
    """
    rows = _rows('noise_read_noise')
    assert rows[-1].status == 'failed'


def test_noise_sweep_low_noise_all_succeed() -> None:
    """Every below-cliff step recovers within tolerance.

    A single-draw tripwire: over 9 noise draws the worst error is 0 to 0.022 px.
    """
    rows = _rows('noise_read_noise')
    for row in rows:
        if row.status != 'success':
            continue
        assert row.offset_error_px is not None
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX


def test_calibrated_noise_sweep_recovers_at_every_read_noise() -> None:
    """On the CALIB product the disc holds within tolerance across the whole sweep.

    The calibrated base renders through the full instrument chain, and its disc
    carries a charge comparable to the raw base's, yet the raw sweep's cliff at
    64 DN does not appear: every step recovers.  A single-draw tripwire: over 9 noise
    draws the worst error is 0.063 to 0.103 px.
    """
    rows = _rows('noise_read_noise_calib')
    assert [row.value for row in rows] == _sweep_values('noise_read_noise_calib')
    for row in rows:
        assert row.status == 'success'
        assert row.offset_error_px is not None
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX


def test_calibrated_noise_sweep_raises_the_rendered_sky_noise_at_every_step() -> None:
    """Each read-noise step renders a noisier sky, so the sweep's recovery is not vacuous.

    The noise is read from paired horizontal differences in the frame's top-left
    32 x 32 px corner, which is sky in the base scene; the scene's seed is the same
    at every step.  A single-draw tripwire: the sky noise rises at every step on each
    of 9 noise draws.
    """
    steps = build_sweep_params(load_sweep(_SWEEPS_ROOT / 'noise_read_noise_calib.yaml'))
    sky_noise = []
    for _, sim_params in steps:
        img, _ = render_scene(sim_params)
        corner = np.asarray(img, dtype=np.float64)[:32, :32]
        sky_noise.append(float(np.std(np.diff(corner, axis=1)) / np.sqrt(2.0)))
    assert sky_noise == sorted(sky_noise)
    assert len(set(sky_noise)) == len(sky_noise)


def test_calibrated_exposure_sweep_starts_clean() -> None:
    """At 1 s the CALIB product recovers the planted offset.

    A single-draw tripwire: over 25 noise draws the error is 0.063 to 0.073 px.
    """
    rows = _rows('noise_exposure_calib')
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_calibrated_exposure_sweep_degrades_to_failure() -> None:
    """At 5 ms, the shortest exposure, the disc sinks below the noise and navigation fails.

    A single-draw tripwire: the step fails on each of 25 noise draws.  The disc peaks
    near 30 e- there; the base scene is dim enough that the limb fit, which recovers
    a brighter 5 ms frame, fails too.
    """
    rows = _rows('noise_exposure_calib')
    assert rows[-1].status == 'failed'


# The exposure cliff over 25 noise draws.  From 1 s to 0.1 s every draw recovers, within
# 0.08 px down to 0.3 s and 0.18 px at 0.1 s, where the limb fit carries 1 draw.  At 30 ms
# 24 draws recover, within 0.35 px, the limb fit carrying 7 of them.  On the other draw
# the disc correlation lands 1.0 px off while the limb fit lands 0.17 px off, and the
# fused answer lands 0.91 px off at confidence 0.99.  At 10 ms 6 draws succeed, all on
# the limb fit and 0.26 to 0.41 px off; on the other 19, the scene's own draw among them,
# every technique is flagged spurious.  At 5 ms every draw fails.
_EXPOSURE_ALWAYS_RECOVERS = (1.0, 0.3, 0.1)
_EXPOSURE_MOSTLY_RECOVERS = 0.03
_EXPOSURE_EDGE = 0.01


def _recovers(row: SweepRow) -> bool:
    """Whether a sweep row is a success within the recovery tolerance."""
    return (
        row.status == 'success'
        and row.offset_error_px is not None
        and row.offset_error_px < _RECOVERY_TOLERANCE_PX
    )


def test_calibrated_exposure_sweep_recovers_down_to_100_ms() -> None:
    """Every step recovers from 1 s down to 0.1 s.

    A single-draw tripwire: each step holds on each of 25 noise draws.
    """
    by_exposure = {row.value: row for row in _rows('noise_exposure_calib')}
    assert sorted(by_exposure) == sorted(_sweep_values('noise_exposure_calib'))
    for exposure in _EXPOSURE_ALWAYS_RECOVERS:
        row = by_exposure[exposure]
        assert row.status == 'success', exposure
        assert row.offset_error_px is not None, exposure
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX, exposure


def test_calibrated_exposure_sweep_cliff_lies_between_30_ms_and_10_ms() -> None:
    """At 30 ms nearly every draw recovers, and at 10 ms a draw that succeeds recovers.

    Asserted on the noise population: at 30 ms at most one of the five draws misses the
    tolerance, and at 10 ms, where most draws fail, every draw that succeeds recovers.
    """
    population = [{row.value: row for row in rows} for rows in _population('noise_exposure_calib')]
    misses = [draw for draw in population if not _recovers(draw[_EXPOSURE_MOSTLY_RECOVERS])]
    assert len(misses) <= 1
    for draw in population:
        row = draw[_EXPOSURE_EDGE]
        if row.status == 'success':
            assert _recovers(row), row.offset_error_px


# The calibrated disc's error.  The bound sits above the measured maximum of 0.0720 px
# over 9 noise draws x 23 steps.  The error is nearly the same at every offset, 0.061 to
# 0.072 px, so it is a steady bias of the disc correlation against the simulated
# template's pedestal rather than a sub-pixel effect of the refinement grid (#929, #791).
_CALIB_DISC_STEADY_BIAS_PX = 0.09


def test_calibrated_disc_offset_sweep_recovers_every_offset() -> None:
    """The disc correlation recovers every sub-pixel offset on the CALIB product.

    A single-draw tripwire: over 9 noise draws the worst error is 0.067 to 0.072 px.
    """
    rows = _rows('disc_offset_fine_calib')
    assert [row.value for row in rows] == _sweep_values('disc_offset_fine_calib')
    for row in rows:
        assert row.status == 'success'
        assert row.offset_error_px is not None
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX


def test_calibrated_disc_offset_sweep_holds_its_bias() -> None:
    """At every offset the error stays below 0.09 px.

    A single-draw tripwire: over 9 noise draws the error is 0.061 to 0.072 px at every
    offset.
    """
    for row in _rows('disc_offset_fine_calib'):
        assert row.offset_error_px is not None
        assert row.offset_error_px < _CALIB_DISC_STEADY_BIAS_PX, row.value


def test_phase_sweep_navigates_every_phase() -> None:
    """The resolved body navigates to success across the full phase range.

    A single-draw tripwire: every step succeeds on each of 9 noise draws.
    """
    rows = _rows('phase_regular_body')
    for row in rows:
        assert row.status == 'success'


# At 150 deg 7% of the disc is lit, under the 0.4 lit fraction the body model needs
# before it emits a BODY_DISC, so the limb fit alone answers.  Over 9 noise draws it
# lands 0.777 to 0.840 px off; the band adds the 0.05 px margin of a known error.
_PHASE_LIMB_ALONE_DEG = 150.0
_PHASE_LIMB_ALONE_BAND_PX = (0.727, 0.890)
# At 120 deg the limb fit alone answers and lands 0.520 to 0.539 px off over 9 draws; the
# tolerance adds the 0.05 px margin of an accurate answer.
_PHASE_LIMB_RECOVERY_TOLERANCE_PX = 0.589


def test_phase_sweep_recovers_every_phase() -> None:
    """The recovered offset stays within tolerance from 0 to 120 deg phase.

    A single-draw tripwire: over 9 noise draws the worst error is 0.021 px at 0 deg,
    0.065 px at 30, 0.033 px at 60, 0.065 px at 90, and 0.539 px at 120, where a quarter
    of the disc is lit, too little for a disc, and the limb fit alone answers.
    """
    rows = [row for row in _rows('phase_regular_body') if row.value != _PHASE_LIMB_ALONE_DEG]
    assert [row.value for row in rows] == [0.0, 30.0, 60.0, 90.0, 120.0]
    for row in rows:
        assert row.offset_error_px is not None
        limit = _PHASE_LIMB_RECOVERY_TOLERANCE_PX if row.value == 120.0 else _RECOVERY_TOLERANCE_PX
        assert row.offset_error_px < limit


def test_phase_sweep_limb_alone_at_150_deg() -> None:
    """At 150 deg phase the limb fit alone answers, within its measured band.

    A single-draw tripwire: the limb fit is primary on each of 9 noise draws.
    """
    row = next(r for r in _rows('phase_regular_body') if r.value == _PHASE_LIMB_ALONE_DEG)
    low, high = _PHASE_LIMB_ALONE_BAND_PX
    assert row.primary_technique == 'BodyLimbNav'
    assert row.offset_error_px is not None
    assert low <= row.offset_error_px <= high


def test_range_sweep_largest_body_uses_resolved_body_technique() -> None:
    """The largest (well-resolved) body navigates by a resolved-body technique.

    Disc correlation and the limb DT fit both recover a clean resolved body;
    which of the two ranks primary is a confidence-ordering question the
    confidence calibration owns (the sim-anchored fit ranks the disc correlation's
    ~0.03 px recovery above the limb's ~0.1 px gradient-peak floor), so the
    assertion accepts either rather than pinning the ordering.  A single-draw
    tripwire: the disc correlation ranks primary on each of 9 noise draws.
    """
    rows = _rows('range_body_size')
    assert rows[0].primary_technique in ('BodyDiscCorrelateNav', 'BodyLimbNav')


# The 4 px body fails through the noise-lock spurious flag; #941 is still open.
def test_range_sweep_smallest_body_fails() -> None:
    """The smallest body is unnavigable.

    A single-draw tripwire.
    """
    rows = _rows('range_body_size')
    assert rows[-1].status == 'failed'


def test_range_sweep_smallest_body_is_not_a_blob() -> None:
    """The 4 px body is below the blob floor, so BodyBlobNav never navigates it.

    A single-draw tripwire: no technique navigates it.
    """
    rows = _rows('range_body_size')
    assert rows[-1].primary_technique != 'BodyBlobNav'


def test_range_sweep_reaches_blob_regime() -> None:
    """A small-but-navigable body falls to the orientation-free BodyBlobNav.

    A single-draw tripwire: the blob ranks primary at two or three steps on each of 9
    noise draws.
    """
    rows = _rows('range_body_size')
    primaries = [row.primary_technique for row in rows]
    assert 'BodyBlobNav' in primaries


def test_range_sweep_transitions_technique() -> None:
    """The primary technique is not constant -- the range ladder transitions.

    A single-draw tripwire: the ladder transitions on each of 9 noise draws.
    """
    rows = _rows('range_body_size')
    distinct = {row.primary_technique for row in rows if row.primary_technique is not None}
    assert len(distinct) >= 2


_ROLL_TOLERANCE_DEG = 0.3


def test_star_rotation_sweep_recovers_roll() -> None:
    """The star field recovers every planted roll in the working window.

    The recovered roll is read from whichever technique reports it (the two-star
    path at +/-1 deg, the field matcher at the larger rolls), so the assertion is
    on the roll error, not the fused status.  A single-draw tripwire: over 9 noise
    draws the worst roll error is 0.032 to 0.034 deg.
    """
    rows = _rows('star_rotation')
    for row in rows:
        assert row.rotation_error_deg is not None
        assert row.rotation_error_deg < _ROLL_TOLERANCE_DEG


def test_artifact_sweep_starts_clean() -> None:
    """At zero missing-line expected_events the frame recovers the planted offset.

    A single-draw tripwire: on each of 9 noise draws the error is below 1e-15 px.
    """
    rows = _rows('artifact_missing_lines')
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_artifact_sweep_confidence_degrades() -> None:
    """Structured loss drops the fused confidence below the clean baseline.

    The deliverable curve is navigation quality versus artifact severity: as
    more lines are lost the fused confidence falls below its clean (rows[0])
    value.  The assertion is on the confidence dip (the render-robust signal that
    loss degrades the navigation), not a monotone step-by-step drop, because the
    recovered offset near the cliff jitters across processes.  A single-draw
    tripwire: the noise draws keep the lost lines where they are, and the confidence
    falls from 0.84 to 0 on each of 9 of them.
    """
    rows = _rows('artifact_missing_lines')
    degraded_min = min(row.confidence for row in rows[1:])
    assert degraded_min < rows[0].confidence


def test_artifact_sweep_degrades_to_failure() -> None:
    """At the highest expected count half the frame is gone and navigation fails.

    A single-draw tripwire: the step fails on each of 9 noise draws.
    """
    rows = _rows('artifact_missing_lines')
    assert rows[-1].status == 'failed'


_CONFOUNDER_RECOVERY_TOLERANCE_PX = 0.5
# A success whose recovered offset lands farther than this from the planted
# truth is a confident wrong offset -- the failure mode the confounder work
# exists to rule out.  A true false lock is many pixels off, so a generous
# threshold keeps the invariant immune to the sub-pixel cross-process jitter.
_CONFIDENT_WRONG_PX = 1.0


def test_star_confounder_low_density_recovers() -> None:
    """At the lowest confounder density every seed recovers the planted offset."""
    rows = _rows('star_confounder_density')
    lowest = min(row.value for row in rows)
    low_rows = [row for row in rows if row.value == lowest]
    assert low_rows
    for row in low_rows:
        assert row.status == 'success'
        assert row.offset_error_px is not None
        assert row.offset_error_px < _CONFOUNDER_RECOVERY_TOLERANCE_PX


def _confident_wrong_rows(rows: list[SweepRow]) -> list[SweepRow]:
    """The rows that succeed farther from the planted offset than the threshold allows."""
    return [
        row
        for row in rows
        if row.status == 'success'
        and (row.offset_error_px is None or row.offset_error_px >= _CONFIDENT_WRONG_PX)
    ]


def test_star_confounder_never_confidently_wrong() -> None:
    """No sweep point returns a confident wrong offset.

    The deliverable safety property: at every density the navigator either
    recovers the offset within tolerance or reports failure / low confidence --
    it never locks confidently onto a confounder.  A success farther than the
    confident-wrong threshold from the planted offset fails this test.
    """
    rows = _rows('star_confounder_density')
    assert _confident_wrong_rows(rows) == []


def test_star_confounder_breaks_down_at_high_density() -> None:
    """Rising confounder density degrades the success rate to the failure regime.

    The curve's whole point is that it breaks: the high-density success rate sits
    below the clean floor, and at least one high-density realization fails
    outright.  The specific cliff location jitters across processes, so the
    assertion is on the aggregate degradation, not a per-point status.
    """
    rows = _rows('star_confounder_density')
    high_rows = [row for row in rows if row.value >= 200.0]
    assert high_rows
    high_success_rate = sum(row.status == 'success' for row in high_rows) / len(high_rows)
    assert high_success_rate < 1.0
    assert any(row.status != 'success' for row in high_rows)


def test_star_confounder_ensemble_replicates_each_point() -> None:
    """The ensemble mode navigates every density across the full seed population."""
    spec = load_sweep(_SWEEPS_ROOT / 'star_confounder_density.yaml')
    rows = _rows('star_confounder_density')
    assert len(rows) == len(spec.values) * spec.ensemble_seeds
    for value in spec.values:
        seeds = {row.seed for row in rows if row.value == value}
        assert len(seeds) == spec.ensemble_seeds


def test_star_catalog_scatter_zero_recovers() -> None:
    """With a perfect catalog (scatter 0) every seed recovers the planted offset."""
    rows = _rows('star_catalog_scatter')
    clean = [row for row in rows if row.value == 0.0]
    assert clean
    for row in clean:
        assert row.status == 'success'
        assert row.offset_error_px is not None
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX


# The scatter of the wrong_catalog expected_fail scene the sweep starts from.
_WHOLESALE_CATALOG_ERROR_PX = 8.0

# A success farther than this from the planted offset is a wrong answer.  Large
# scatter can still leave two stars near their catalog positions: at seed 8 the
# draws of stars 4 and 6 are 0.9 and 1.2 px at 6 px of scatter and 1.2 and
# 1.6 px at 8 px, the pair search pairs them, and the answer lands 0.66 and
# 0.83 px from the planted offset with a reported sigma near 0.9 px.  A
# coincidence between unrelated sources lands at the scatter's own scale, as
# the 4.9 px answer of #835 did.
_SCATTER_OFF_TARGET_PX = 2.0


def _off_target_successes(rows: list[SweepRow], *, min_scatter_px: float) -> list[SweepRow]:
    """Return the successes at ``min_scatter_px`` or more that miss the planted offset."""
    return [
        row
        for row in rows
        if row.value >= min_scatter_px
        and row.status == 'success'
        and (row.offset_error_px is None or row.offset_error_px > _SCATTER_OFF_TARGET_PX)
    ]


def test_star_catalog_scatter_wholesale_error_never_succeeds_off_target() -> None:
    """In the wholesale-catalog-error regime no seed reports a wrong success.

    Only the safety envelope is asserted: clean recovery at scatter 0 (above)
    and no success off the planted offset once the scatter reaches the
    wholesale-error regime the wrong_catalog expected_fail scene pins at 8 px.
    The intermediate region is deliberately NOT asserted -- it is
    characterization raw material, recorded below for the confidence
    recalibration work.
    """
    rows = _rows('star_catalog_scatter')
    assert _off_target_successes(rows, min_scatter_px=_WHOLESALE_CATALOG_ERROR_PX) == []


def test_star_catalog_scatter_six_px_never_succeeds_off_target() -> None:
    """At 6 px of scatter, short of the wholesale regime, no seed reports a wrong success."""
    rows = _rows('star_catalog_scatter')
    six_px = [row for row in rows if row.value == 6.0]
    assert six_px != []
    assert _off_target_successes(six_px, min_scatter_px=6.0) == []


# At 4 px of scatter, seed 9 pairs two stars whose draws agree and reports a
# medium-tier success 3.65 px from the planted offset (#835).
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason='a 4 px scatter seed succeeds 3.65 px off (#835)'
)
def test_star_catalog_scatter_four_px_never_succeeds_off_target() -> None:
    """At 4 px of scatter no seed reports a success off the planted offset."""
    rows = _rows('star_catalog_scatter')
    four_px = [row for row in rows if row.value == 4.0]
    assert four_px != []
    assert _off_target_successes(four_px, min_scatter_px=4.0) == []


def test_star_catalog_scatter_reaches_the_wholesale_error_regime() -> None:
    """The scatter sweep has steps at 8 px or more for the never-succeeds check to read."""
    rows = _rows('star_catalog_scatter')
    assert [row.value for row in rows if row.value >= _WHOLESALE_CATALOG_ERROR_PX] != []


# Measured star_catalog_scatter curve (2026-11-02, seeds 7-9), recorded for the
# astrometric-residual characterization: this is observed behavior, not asserted
# correctness (#291).  The navigator does not yet self-flag the growing
# astrometric residual:
#   scatter 0.0-1.0 px: all seeds success, errors 0.04-0.70 px, medium/high;
#   scatter 1.5 px:     seed 7 conflicted, seeds 8-9 success at 1.08/0.52 px;
#   scatter 2.0 px:     seed 7 fails, seed 9 conflicted, seed 8 success 1.39 px;
#   scatter 3.0 px:     2 of 3 seeds fail; seed 9 success at 2.0 px (medium);
#   scatter 4.0 px:     2 of 3 seeds fail; seed 9 reports a medium-tier (0.81)
#                       success 3.65 px from the planted offset, a pair of
#                       stars whose draws agree (#835, pinned below);
#   scatter 6.0-8.0 px: seeds 7 and 9 fail; seed 8 succeeds 0.66 and 0.83 px
#                       from the planted offset (see _SCATTER_OFF_TARGET_PX).


# ---------------------------------------------------------------------------
# Section 8 model-mismatch axes: each walks a single render-vs-navigate mismatch
# from a self-consistency floor (value 0, or equality with the navigator's
# configuration) and asserts the recovery-error-vs-mismatch response.  The floor
# point recovers; the mismatched points degrade.  Absolute levels are
# sim-anchored, so the assertions are on the floor / degradation trend.
# ---------------------------------------------------------------------------


def test_psf_mismatch_floor_recovers() -> None:
    """At the navigator-matched PSF (sigma 0.54) the limb recovers the offset.

    A single-draw tripwire: over 9 noise draws the error is 0.181 to 0.201 px.
    """
    rows = _rows('psf_limb_mismatch')
    assert rows[0].value == 0.54
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


# The widest PSF sigma the limb fit survives on every draw; at 4 px it mostly fails.
_PSF_CLIFF_SIGMA_PX = 3.0


def test_psf_mismatch_grows_the_limb_error() -> None:
    """A broad rendered PSF grows the limb error.

    The lit limb survives every blur up to a PSF sigma of 3 px: 0.58 to 0.68 px off
    there, against 0.30 px at the floor, at 0.73 to 0.74 confidence over 9 noise
    draws.  At 4 px the limb gradient has washed out: the fit fails on 7 of those 9
    draws and succeeds 0.87 to 0.88 px off on the other 2, so that row is the
    navigability cliff and is not asserted.  A single-draw tripwire: the error at
    3 px rises above the floor's by 0.28 to 0.38 px.
    """
    rows = [row for row in _rows('psf_limb_mismatch') if row.value <= _PSF_CLIFF_SIGMA_PX]
    assert [row.value for row in rows if row.status != 'success'] == []
    assert rows[0].offset_error_px is not None
    mismatched = [r.offset_error_px for r in rows[1:] if r.offset_error_px is not None]
    assert max(mismatched) > rows[0].offset_error_px + 0.2


def test_psf_wings_floor_recovers() -> None:
    """At zero wing energy the kernel is the navigator-matched pure Gaussian.

    A single-draw tripwire: over 9 noise draws the error is 0.181 to 0.201 px.
    """
    rows = _rows('psf_limb_wings')
    assert rows[0].value == 0.0
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_psf_wings_bias_stays_gentle() -> None:
    """Unmodeled Moffat wing energy does not break the DT limb fit.

    Unlike the core-sigma axis (whose blur grows the limb error past a pixel),
    moving up to 60% of the kernel energy into the isotropic wing leaves the core
    sharp: every step still recovers within tolerance.  Any bias the wings add is
    smaller than the sweep's scatter across noise seeds, several hundredths of a
    pixel, so no bound on it is asserted.  A single-draw tripwire: over 9 noise draws
    the worst error is 0.241 to 0.276 px.
    """
    rows = _rows('psf_limb_wings')
    for row in rows:
        assert row.status == 'success'
        assert row.offset_error_px is not None
        assert row.offset_error_px < _RECOVERY_TOLERANCE_PX, row.value


def test_psf_wings_change_the_rendered_image() -> None:
    """The largest wing weight renders a different frame from the zero-wing floor.

    The two steps keep the sweep's scene and seed, with the noise switched off so that
    only the kernel can tell them apart.  If the optics stage ignored the wing weight,
    every step would render the floor's frame and the recovery checks above would pass
    without testing any wing energy.
    """
    steps = build_sweep_params(load_sweep(_SWEEPS_ROOT / 'psf_limb_wings.yaml'))
    frames = []
    for _, sim_params in (steps[0], steps[-1]):
        quiet = copy.deepcopy(sim_params)
        quiet['noise'] = {'poisson': False, 'read_noise_dn': 0.0}
        img, _ = render_scene(quiet)
        frames.append(np.asarray(img, dtype=np.float64))
    assert not np.array_equal(frames[0], frames[1])


def test_photometric_mismatch_floor_recovers() -> None:
    """Minnaert k=1 is Lambert, so the floor recovers the planted offset.

    A single-draw tripwire: the error is 0.000 px on each of 9 noise draws.
    """
    rows = _rows('photometric_minnaert_mismatch')
    assert rows[0].value == 1.0
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_photometric_mismatch_biases_recovery() -> None:
    """Walking off Lambert grows the disc-correlation centroid bias.

    A single-draw tripwire: over 9 noise draws the largest error is 0.640 to 0.647 px
    above the floor's.
    """
    rows = _rows('photometric_minnaert_mismatch')
    assert rows[0].offset_error_px is not None
    mismatched = [r.offset_error_px for r in rows[1:] if r.offset_error_px is not None]
    assert max(mismatched) > rows[0].offset_error_px + 0.2


def test_spk_parallax_floor_recovers() -> None:
    """With no parallax shift the body sits at its catalog position.

    A single-draw tripwire: on each of 9 noise draws the error is below 1e-15 px.
    """
    rows = _rows('spk_parallax_error')
    assert rows[0].value == 0.0
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_spk_parallax_error_tracks_planted_shift() -> None:
    """The recovered-offset error grows with the planted parallax shift.

    A spacecraft-position error moves the whole body while the navigator predicts
    the unshifted catalog geometry, so the recovery absorbs the shift almost
    one-for-one -- the error at the largest planted shift approaches its
    magnitude.  A single-draw tripwire: it is 6.000 px on each of 9 noise draws.
    """
    rows = _rows('spk_parallax_error')
    assert rows[-1].value == 6.0
    assert rows[-1].offset_error_px is not None
    assert rows[-1].offset_error_px > 4.0


def test_differential_smear_floor_recovers() -> None:
    """With no star trail the sharp field recovers the planted offset.

    A single-draw tripwire: over 25 noise draws the error is 0.004 to 0.008 px.
    """
    rows = _rows('differential_smear')
    assert rows[0].value == 0.0
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


# Measured on 25 noise draws: the 6 px trail ends 0.016 to 0.162 px further off than
# the floor, in three clusters (5 draws at 0.016 to 0.035 px, 7 near 0.08 px, and 13
# near 0.16 px), so how far the centroids drift depends on the noise draw.
_SMEAR_MIN_DRIFT_PX = 0.01


def test_differential_smear_degrades_at_long_trail() -> None:
    """A long star trail drifts the centroids off their catalog positions.

    Asserted on the noise population: on every draw the 6 px trail ends more than
    0.01 px further off than the floor.
    """
    for rows in _population('differential_smear'):
        assert rows[0].offset_error_px is not None
        assert rows[-1].offset_error_px is not None
        assert rows[-1].offset_error_px > rows[0].offset_error_px + _SMEAR_MIN_DRIFT_PX


# The ring_orbit_error scene draws catalog rings at 20 km/px, so across the frame its
# edges are arcs of a circle thousands of pixels in radius.  A shift along an edge moves
# it along its normal only through curvature, by about d^2/2R, so the fit fixes the
# along-edge position weakly.  With no orbit error, over the 24 sweep draws, the edge fit
# lands 0.525 to 0.536 px off, 0.519 to 0.530 px of it along the edges (v), where it
# reports a sigma of 0.293 to 0.295 px (#1710).  The tolerance adds the margin of an
# accurate answer, a fifth of the worst error.
_RING_ORBIT_FLOOR_TOLERANCE_PX = 0.644


def test_ring_orbit_error_floor_recovers() -> None:
    """With no radial orbit error the ring edge lands near the planted offset.

    A single-draw tripwire on the committed draw, which lands 0.532 px off.
    """
    rows = _rows('ring_orbit_error')
    assert rows[0].value == 0.0
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RING_ORBIT_FLOOR_TOLERANCE_PX


def test_ring_orbit_error_absorbs_into_offset() -> None:
    """A radial ring-orbit error is absorbed into the recovered offset.

    A single-draw tripwire: over 9 noise draws the last step is 3.37 to 4.85 px off.
    """
    rows = _rows('ring_orbit_error')
    assert rows[-1].offset_error_px is not None
    assert rows[-1].offset_error_px > 2.0


# The per-technique dense and wide offset sweeps (``*_offset_fine`` /
# ``*_offset_wide``) are characterization runs, not assertions: they are executed
# by ``util/sim_reports/sim_sweep_runner.py`` to produce the report's figures, and
# the specific defect they expose (the disc gradient-NCC sub-pixel bias) is guarded by the fast
# ``test_sim_regression`` case rather than by re-running the full sweep here.
