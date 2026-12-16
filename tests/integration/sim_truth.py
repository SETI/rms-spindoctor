"""Truth checks for the simulator's validation scenes, with tolerances measured per scene.

A validation scene plants a known pointing offset, so the navigator's answer can be
compared with the truth.  This module holds the limit for each comparison.  The tables are
keyed by ``(scene_name, technique)``, where ``technique`` is :data:`FUSED` for the
orchestrator's fused answer or a technique name for one technique's answer.  Every check
measures the error as a distance in two dimensions, ``hypot(dv_error, du_error)``, never
one axis at a time.

The measurement.  Each scene was rendered and navigated on its committed
``random_seed`` and on 15 more (101, 202, ..., 1515), so that each check covers the
spread over noise draws rather than one draw.  A scene that fails on some seeds is
measured over the seeds where it succeeds.  Where a scene's ``random_seed`` also draws
part of the scene, the seeds varied that part too: the spokes of ``spoked_sheet``, the
confounder stars of ``lock_single_dense``, the catalog scatter of ``wrong_catalog``, and
the placement of the lost lines in ``star_field_structured_loss_adversarial``.
``textured_moon_offset`` and ``relief_psf_stray_light`` were measured on 16 draws of the
detector noise alone instead: the committed draw and the scene key ``noise_seed`` at 101,
202, ..., 1515.  Those draws keep the albedo texture and the limb relief the test
renders, which a new ``random_seed`` would redraw.  Every check also holds on 8 draws of
the detector noise alone, ``noise_seed`` at 2101, 2202, ..., 2808.  These seeds do not
overlap the ``random_seed`` values: on a scene whose only random content is the detector
noise, ``noise_seed`` N renders the same frame as ``random_seed`` N, so noise seeds
drawn from 101..808 would repeat eight of the random draws.  With the disjoint range every
scene is measured on 24 distinct draws.  The bands were first measured with the noise
seeds at 101..808 and extended by the 2101..2808 draws, so on a scene with random content
they also hold on the 101..808 noise draws.

The two rules.

* **An accurate answer** is held to a tolerance: the largest error over the seeds plus a
  margin of max(0.05 px, a fifth of that largest error), rounded up to 0.01 px.  The
  0.05 px floor covers the drift a baseline already allows (0.02 px per axis) and the
  jitter between machines; the proportional part covers seeds the measurement did not
  sample.  An entry in :data:`TRUTH_TOLERANCES` records the error on the committed seed,
  the largest error, the spread (largest minus smallest), and the margin.
* **A known wrong answer** is wrong for a reason explained by an issue, or by design,
  where the scene plants an error the technique cannot see, such as a wrong body
  ephemeris.
  It is held to a band around its known error, so a fix, or a scene that loses its
  planted error, shows up as a deliberate change.  A known error is a
  bias, and its spread over the seeds is its noise, so the margin scales with the spread.
  The margin is max(0.05 px, a fifth of the spread).  The band runs from the smallest
  error minus the margin to the largest error plus the margin, with each end rounded
  outward to 0.001 px.  Bands on one technique's answer or on one component live here
  (:data:`KNOWN_ERRORS`, :data:`RANK1_NORMAL_ERROR`).  A fused band on a scene outside
  ``algorithmic_invariants`` lives in the scene's ``expected`` block, as
  ``known_offset_error_px`` and ``known_offset_error_tol_px``, and
  :mod:`tests.integration.sim_expected` asserts it.

A draw that lands far from all the others for a reason explained by an issue would,
measured with them, set the limit for every draw.  A row may therefore list such draws as
outliers (:data:`OUTLIER_DRAWS`).  Its tolerance or band is then measured over the
other draws, and each outlier draw is held to a band of its own, measured on that draw
with the 0.05 px margin, and navigated by its own check, so a fix shows as a change.

The fused answer is also checked against the sigma it reports: the error measured in
units of the reported covariance must not exceed :data:`SIGMA_MULTIPLE`.  For a round
covariance that measure is the error divided by the per-axis sigma.  Over the seeds,
every accurate validation scene sits at or below 1.9 times its reported sigma.  A limit
of 3 leaves room above that and still fails an answer that is confidently wrong.  A scene
that sits above 3 for a known reason is held to a band on that measure
(:data:`SIGMA_BANDS`) with a margin of max(0.1, a fifth of its spread), so a fix leaves
the band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spindoctor.nav_orchestrator.ensemble_observability import mixed_scale_pinvh
from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.sim.scene.io import iter_scene_paths, load_sim_scene, scene_class_for_path

FUSED = '*'
"""The technique key for the orchestrator's fused answer."""


def _technique_key(technique: str) -> str:
    """The key a scene's technique name has in every truth table."""
    return FUSED if technique == 'fused' else technique


SIGMA_MULTIPLE = 3.0
"""The largest fused error a validation scene may show, in sigmas of its covariance."""

VALIDATION_CLASSES: frozenset[str] = frozenset(
    {
        'algorithmic_invariants',
        'artifact_sweep',
        'atmosphere',
        'camera_roll',
        'dense_rings',
        'expected_fail',
        'full_frame_cameras',
        'mixed_content',
        'mixed_defects',
        'multi_body_geometry',
        'mutual_event',
        'regression',
        'ring_system',
        'star_confounder',
    }
)
"""The scene classes that check accuracy on a frame.  The remaining classes are sweeps."""

OWN_MODULE_CLASSES: frozenset[str] = frozenset(
    {
        'camera_roll',
        'dense_rings',
        'full_frame_cameras',
        'mixed_content',
        'mixed_defects',
        'ring_system',
    }
)
"""The validation classes that a test module of their own navigates.

These classes hold full-frame scenes.  Each class's module, ``test_sim_<class>.py``,
builds its tests with :func:`~tests.integration.sim_scene_checks.scene_class_tests`,
which navigates every scene once and applies all of the scene's checks to that one
result.  ``test_sim_truth_checks``, ``test_sim_expected``, and ``test_sim_baselines``
leave these classes out of their navigation and keep their checks that need none.
"""


@dataclass(frozen=True)
class TruthTolerance:
    """A measured error and the tolerance derived from it.

    Parameters:
        error_px: The error on the scene's committed seed.
        worst_px: The largest error over the seeds measured.
        spread_px: The largest minus the smallest error over the seeds measured.
        margin_px: The margin added to ``worst_px``.
    """

    error_px: float
    worst_px: float
    spread_px: float
    margin_px: float

    @property
    def tolerance_px(self) -> float:
        """The largest error that passes: the worst measured error plus the margin."""
        return self.worst_px + self.margin_px


@dataclass(frozen=True)
class KnownErrorBand:
    """A known error's measured range over the seeds and the band that holds it.

    The values are in pixels for an offset error and in sigmas for a band on the error
    measured in units of the reported covariance.

    Parameters:
        smallest: The smallest value measured over the seeds.
        largest: The largest value measured over the seeds.
        margin: The margin outside the measured range on each side.
        low: The band's lower end, ``smallest - margin`` rounded down.
        high: The band's upper end, ``largest + margin`` rounded up.
    """

    smallest: float
    largest: float
    margin: float
    low: float
    high: float

    def contains(self, value: float) -> bool:
        """Return True when ``value`` lies inside the band."""
        return self.low <= value <= self.high


def _tolerance(raw: dict[str, Any]) -> TruthTolerance:
    """Return the :class:`TruthTolerance` a scene's ``tolerance`` mapping holds."""
    return TruthTolerance(
        error_px=raw['error_px'],
        worst_px=raw['worst_px'],
        spread_px=raw['spread_px'],
        margin_px=raw['margin_px'],
    )


def _band(raw: dict[str, Any]) -> KnownErrorBand:
    """Return the :class:`KnownErrorBand` a scene's band mapping holds."""
    return KnownErrorBand(
        smallest=raw['smallest'],
        largest=raw['largest'],
        margin=raw['margin'],
        low=raw['low'],
        high=raw['high'],
    )


def load_truth_tables(
    root: Path,
) -> tuple[
    dict[tuple[str, str], TruthTolerance],
    dict[tuple[str, str], KnownErrorBand],
    dict[str, KnownErrorBand],
    dict[str, KnownErrorBand],
    dict[str, KnownErrorBand],
]:
    """Gather the truth tables from the ``expected`` blocks of the scenes under ``root``.

    A scene's ``expected.techniques`` block holds one entry per technique, keyed by the
    technique's name, or by ``fused`` for the fused answer, which the tables key by
    :data:`FUSED`.  An entry's ``tolerance`` is a row of the first table, its
    ``known_error`` a row of the second, and its ``sigma_band`` a row of the third, keyed by
    the scene's name.  A scene's ``expected.rank1_normal_error`` is a row of the fourth,
    keyed by the scene's name.  The fused entry's ``rotation_band`` is a row of the fifth,
    keyed by the scene's name.

    Parameters:
        root: The directory that holds the scene files.

    Returns:
        The truth tolerances, the known errors, the sigma bands, the rank-1 normal
        errors, and the rotation bands, in that order.
    """
    tolerances: dict[tuple[str, str], TruthTolerance] = {}
    known: dict[tuple[str, str], KnownErrorBand] = {}
    sigma: dict[str, KnownErrorBand] = {}
    rotation: dict[str, KnownErrorBand] = {}
    rank1: dict[str, KnownErrorBand] = {}
    for path in iter_scene_paths(root):
        scene = load_sim_scene(path)
        name = scene['scene_name']
        expected = scene.get('expected') or {}
        for technique, entry in (expected.get('techniques') or {}).items():
            key = (name, _technique_key(technique))
            if 'tolerance' in entry:
                tolerances[key] = _tolerance(entry['tolerance'])
            if 'known_error' in entry:
                known[key] = _band(entry['known_error'])
            if 'sigma_band' in entry:
                sigma[name] = _band(entry['sigma_band'])
            if 'rotation_band' in entry:
                rotation[name] = _band(entry['rotation_band'])
        if 'rank1_normal_error' in expected:
            rank1[name] = _band(expected['rank1_normal_error'])
    return tolerances, known, sigma, rank1, rotation


@dataclass(frozen=True)
class OutlierDraw:
    """One measured draw left out of its row's band and held to a band of its own.

    Parameters:
        seed_key: The seed replaced by the draw, ``'random_seed'`` or ``'noise_seed'``.
        seed: The seed's value.
        band: The band around the draw's error, in pixels.
    """

    seed_key: str
    seed: int
    band: KnownErrorBand

    @property
    def label(self) -> str:
        """The draw's name in a test id or message, such as ``noise_seed=2202``."""
        return f'{self.seed_key}={self.seed}'

    def draw(self, scene: dict[str, Any]) -> dict[str, Any]:
        """Return ``scene`` with this draw's seed in place of the scene's own.

        The ``expected`` block is left out: it describes the scene's own draw, and the
        scene schema refuses an outlier on the scene's own seeds.
        """
        rendered = {key: value for key, value in scene.items() if key != 'expected'}
        return {**rendered, self.seed_key: self.seed}


def load_outlier_draws(root: Path) -> dict[tuple[str, str], tuple[OutlierDraw, ...]]:
    """Gather the named outlier draws from the scenes under ``root``.

    A technique entry's ``outliers`` lists the measured draws that its ``tolerance`` or
    ``known_error`` leaves out.  The table is keyed like :data:`TRUTH_TOLERANCES`.

    Parameters:
        root: The directory that holds the scene files.

    Returns:
        The outlier draws of each row that lists any.
    """
    outliers: dict[tuple[str, str], tuple[OutlierDraw, ...]] = {}
    for path in iter_scene_paths(root):
        scene = load_sim_scene(path)
        expected = scene.get('expected') or {}
        for technique, entry in (expected.get('techniques') or {}).items():
            draws = tuple(
                OutlierDraw(
                    seed_key='random_seed' if 'random_seed' in raw else 'noise_seed',
                    seed=raw.get('random_seed', raw.get('noise_seed')),
                    band=_band(raw['known_error']),
                )
                for raw in entry.get('outliers') or ()
            )
            if draws:
                key = (scene['scene_name'], _technique_key(technique))
                outliers[key] = draws
    return outliers


def load_flagged_spurious(root: Path) -> frozenset[tuple[str, str]]:
    """Gather the technique rows that the scenes under ``root`` mark ``spurious``.

    Parameters:
        root: The directory that holds the scene files.

    Returns:
        The ``(scene name, technique)`` keys of the rows whose known wrong answer the
        navigator flags spurious.
    """
    flagged: set[tuple[str, str]] = set()
    for path in iter_scene_paths(root):
        scene = load_sim_scene(path)
        expected = scene.get('expected') or {}
        for technique, entry in (expected.get('techniques') or {}).items():
            if entry.get('spurious'):
                flagged.add((scene['scene_name'], _technique_key(technique)))
    return frozenset(flagged)


# Columns of a ``tolerance``: the error on the committed seed, the worst error over the
# seeds, the spread over the seeds, and the margin, all in pixels; the tolerance is worst
# plus margin.  Columns of a ``known_error``: the smallest and largest error over the
# seeds, the margin, the band's low end, and its high end, all in pixels.
# test_sim_algorithmic_invariants checks a FUSED key.  test_sim_truth_checks checks a
# technique key against that technique's result in the fused run.  It also asserts that
# the answer is not flagged spurious, so a change that flags it fails too.  A
# ``sigma_band`` has the columns of a ``known_error`` in sigmas: the fused error in units
# of the reported covariance, for the scenes that sit above SIGMA_MULTIPLE for a known
# reason.  RANK1_NORMAL_ERROR is the band on the rank-1 flat-ring scene's error along the
# one observable axis, the edge normal.  A ``rotation_band`` has the columns of a
# ``known_error`` in degrees: the fused camera-rotation error of a scene whose fit recovers
# only part of its planted roll.  Its margin is max(0.01 deg, a fifth of the spread).
TRUTH_TOLERANCES: dict[tuple[str, str], TruthTolerance]
KNOWN_ERRORS: dict[tuple[str, str], KnownErrorBand]
SIGMA_BANDS: dict[str, KnownErrorBand]
ROTATION_BANDS: dict[str, KnownErrorBand]
TRUTH_TOLERANCES, KNOWN_ERRORS, SIGMA_BANDS, _RANK1_BANDS, ROTATION_BANDS = load_truth_tables(
    Path(__file__).parent / 'sim_scenes'
)
RANK1_NORMAL_ERROR: KnownErrorBand = _RANK1_BANDS['planted_rank1_ring_flat']
# FLAGGED_SPURIOUS holds the technique rows whose known wrong answer the navigator flags
# spurious, so that the check asserts the flag in place of its absence.
FLAGGED_SPURIOUS: frozenset[tuple[str, str]] = load_flagged_spurious(
    Path(__file__).parent / 'sim_scenes'
)
# OUTLIER_DRAWS holds each row's named outlier draws.  The row's tolerance or band was
# measured over the other draws; each outlier draw has a band of its own, with the columns
# of a ``known_error`` measured on that one draw.
OUTLIER_DRAWS: dict[tuple[str, str], tuple[OutlierDraw, ...]] = load_outlier_draws(
    Path(__file__).parent / 'sim_scenes'
)

# The planted roll is recovered within 0.00054 deg over the seeds, rounded up to 0.001
# deg here; the margin is the larger of 0.01 deg and a fifth of the worst error.
ROLL_WORST_ERROR_DEG = 0.001
ROLL_MARGIN_DEG = 0.01
ROLL_TOLERANCE_DEG = ROLL_WORST_ERROR_DEG + ROLL_MARGIN_DEG


def angle_difference_deg(fitted_deg: float, planted_deg: float) -> float:
    """Return the shortest absolute angle between two rotations, in degrees.

    Parameters:
        fitted_deg: The fitted rotation, in degrees.
        planted_deg: The planted rotation, in degrees, which may lie outside one turn.

    Returns:
        The distance in ``[0, 180]`` between the two orientations.
    """
    return abs((fitted_deg - planted_deg + 180.0) % 360.0 - 180.0)


def rotation_error_deg(result: NavResult, scene: dict[str, Any]) -> float:
    """Return the fused camera-rotation error, in degrees.

    Parameters:
        result: A fused result from a run that fits the camera rotation.
        scene: The validated scene mapping, which holds the planted ``offset_rotation_deg``.

    Returns:
        The shortest angle between the fitted rotation and the planted roll.
    """
    assert result.rotation_rad is not None
    return angle_difference_deg(
        math.degrees(result.rotation_rad), float(scene.get('offset_rotation_deg', 0.0))
    )


def offset_error_px(offset_px: tuple[float, float], scene: dict[str, Any]) -> float:
    """Return the distance between an offset and the scene's planted offset, in pixels."""
    return math.hypot(
        offset_px[0] - float(scene.get('offset_v', 0.0)),
        offset_px[1] - float(scene.get('offset_u', 0.0)),
    )


def assert_matches_truth(
    offset_px: tuple[float, float] | None, scene: dict[str, Any], technique: str
) -> None:
    """Assert an offset meets the scene's truth check for ``technique``.

    The check is the scene's tolerance when :data:`TRUTH_TOLERANCES` holds one, and its
    known-error band when :data:`KNOWN_ERRORS` does.  The scene schema refuses a
    technique that declares both, so one rule sets each check.

    Parameters:
        offset_px: The navigated ``(dv, du)``, or None when navigation gave no offset.
        scene: The validated scene mapping, which holds the planted offset.
        technique: :data:`FUSED` or the technique name the offset came from.

    Raises:
        AssertionError: When the offset is missing, outside the tolerance, or outside
            the band, or when the scene has no truth check for ``technique``.
    """
    name = scene['scene_name']
    key = (name, technique)
    assert offset_px is not None, f'{name} ({technique}): navigation gave no offset'
    error = offset_error_px(offset_px, scene)
    if key in KNOWN_ERRORS:
        band = KNOWN_ERRORS[key]
        assert band.contains(error), (
            f'{name} ({technique}): offset error {error:.3f} px left the known-error band '
            f'[{band.low}, {band.high}] px (measured {band.smallest} to {band.largest} px)'
        )
        return
    assert key in TRUTH_TOLERANCES, f'{name}: no truth check for {technique}'
    tolerance = TRUTH_TOLERANCES[key]
    assert error <= tolerance.tolerance_px, (
        f'{name} ({technique}): offset error {error:.3f} px exceeds the tolerance '
        f'{tolerance.tolerance_px:.3f} px (worst measured {tolerance.worst_px:.3f} px '
        f'plus margin {tolerance.margin_px:.2f} px)'
    )


def assert_outlier_holds(
    offset_px: tuple[float, float] | None,
    scene: dict[str, Any],
    technique: str,
    outlier: OutlierDraw,
) -> None:
    """Assert an outlier draw's offset stays inside the band recorded for that draw.

    Parameters:
        offset_px: The ``(dv, du)`` navigated on the outlier draw, or None when
            navigation gave no offset.
        scene: The validated scene mapping, which holds the planted offset.
        technique: :data:`FUSED` or the technique name the offset came from.
        outlier: The named outlier draw.

    Raises:
        AssertionError: When the offset is missing or outside the draw's band.
    """
    name = f'{scene["scene_name"]} ({technique}, {outlier.label})'
    assert offset_px is not None, f'{name}: navigation gave no offset'
    error = offset_error_px(offset_px, scene)
    band = outlier.band
    assert band.contains(error), (
        f'{name}: offset error {error:.3f} px left the band recorded for this outlier draw '
        f'[{band.low}, {band.high}] px (measured {band.smallest} px)'
    )


def error_in_sigmas(result: NavResult, scene: dict[str, Any]) -> float:
    """Return the fused error measured in units of the reported covariance.

    This is the Mahalanobis distance ``sqrt(e^T C^+ e)`` of the error ``e`` under the
    fused 2-by-2 covariance ``C``.  The pseudo-inverse measures a rank-1 covariance
    along its one observable axis.  It is the one the combine step uses.  That
    pseudo-inverse inverts a sentinel-sized variance on an unobservable axis separately,
    so the variance cannot raise the eigenvalue cutoff above the observable axis and
    hide a miss along that axis.

    Parameters:
        result: A fused result that carries an offset.
        scene: The validated scene mapping, which holds the planted offset.
    """
    assert result.offset_px is not None
    error = np.array(
        [
            result.offset_px[0] - float(scene.get('offset_v', 0.0)),
            result.offset_px[1] - float(scene.get('offset_u', 0.0)),
        ]
    )
    cov = np.asarray(result.covariance_px2, dtype=np.float64)[:2, :2]
    return float(math.sqrt(max(0.0, float(error @ mixed_scale_pinvh(cov, rcond=1e-9) @ error))))


def validation_scene_paths(root: Path) -> list[Path]:
    """Return every catalog scene under ``root`` whose class is a validation class."""
    return [p for p in iter_scene_paths(root) if scene_class_for_path(p) in VALIDATION_CLASSES]
