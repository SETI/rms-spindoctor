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
confounder stars of ``lock_single_dense``, and the catalog scatter of ``wrong_catalog``.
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
* **A known wrong answer** is wrong for a reason an issue explains, or by design, where
  the scene plants an error the technique cannot see, such as a wrong body ephemeris.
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
from spindoctor.sim.scene.io import iter_scene_paths, scene_class_for_path

FUSED = '*'
"""The technique key for the orchestrator's fused answer."""

SEEDS_MEASURED = 16
"""The number of noise seeds each check covers: the committed seed and 15 others."""

SIGMA_MULTIPLE = 3.0
"""The largest fused error a validation scene may show, in sigmas of its covariance."""

VALIDATION_CLASSES: frozenset[str] = frozenset(
    {
        'algorithmic_invariants',
        'artifact_sweep',
        'atmosphere',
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
    {'dense_rings', 'full_frame_cameras', 'mixed_content', 'mixed_defects'}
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


def _t(error_px: float, worst_px: float, spread_px: float, margin_px: float) -> TruthTolerance:
    """Return a :class:`TruthTolerance` from one table row, positionally for brevity."""
    return TruthTolerance(
        error_px=error_px, worst_px=worst_px, spread_px=spread_px, margin_px=margin_px
    )


def _b(smallest: float, largest: float, margin: float, low: float, high: float) -> KnownErrorBand:
    """Return a :class:`KnownErrorBand` from one table row, positionally for brevity."""
    return KnownErrorBand(smallest=smallest, largest=largest, margin=margin, low=low, high=high)


# Columns: error on the committed seed, worst error over the seeds, spread over the
# seeds, margin.  All in pixels; the tolerance is worst + margin.
TRUTH_TOLERANCES: dict[tuple[str, str], TruthTolerance] = {
    # algorithmic_invariants, fused answer (disc and star scenes).  The ellipsoid disc
    # and limb scenes carry a known error instead (see KNOWN_ERRORS).
    ('planted_offset_irregular', FUSED): _t(0.011, 0.055, 0.048, 0.05),
    ('planted_offset_limb_mesh', FUSED): _t(0.123, 0.128, 0.006, 0.05),
    # The prediction is the smooth limit of the rendered lumpy mesh.  This error is the
    # cost of that mismatch.  The high-pass disc refinement weighs the mismatched limb
    # more than the raw one did, so the error grew from 0.657 to 0.792 px (#791).
    ('planted_offset_shapemismatch', FUSED): _t(0.794, 0.851, 0.061, 0.18),
    ('planted_offset_star_field', FUSED): _t(0.001, 0.001, 0.001, 0.05),
    ('planted_offset_star_field_bright', FUSED): _t(0.001, 0.002, 0.001, 0.05),
    # algorithmic_invariants, one technique navigated alone.  StarRefineNav is read from
    # the fused run, because it needs the pass-1 prior.  The ellipsoid full-disc blob and
    # limb scenes, and the 120 deg crescents, carry a known error instead (see
    # KNOWN_ERRORS).
    ('planted_offset_limb_mesh', 'BodyLimbNav'): _t(0.422, 0.430, 0.014, 0.09),
    ('planted_offset_ring', 'RingEdgeNav'): _t(0.030, 0.032, 0.002, 0.05),
    ('planted_unique_star_single', 'StarUniqueMatchNav'): _t(0.001, 0.004, 0.004, 0.05),
    ('planted_refine_star_field', 'StarRefineNav'): _t(0.001, 0.002, 0.001, 0.05),
    # artifact_sweep.  The scene seed also places the lost lines, so the 16 seeds would
    # render 16 different losses.  These rows keep the lost lines where the committed
    # seed puts them and vary only the noise draw.  The telemetry stages derive their own
    # sub-seeds from the scene seed, and the measurement fixed those at the committed
    # value.  disc_structured_loss and its adversarial twin carry a known error in their
    # expected blocks instead (#1110).
    ('star_field_structured_loss', FUSED): _t(0.000, 0.001, 0.001, 0.05),
    ('star_field_structured_loss_adversarial', FUSED): _t(0.119, 0.121, 0.002, 0.05),
    # atmosphere.  titan_haze's haze-symmetry fit lands 0.49 to 0.54 px off along the
    # sun axis, toward the night side; the error grows with the rendered scale height.
    # titan_haze_limb (#1190), titan_crescent_horns, and its noiseless twin (#1050)
    # carry a known error in their expected blocks.
    ('titan_haze', FUSED): _t(1.009, 1.017, 0.068, 0.21),
    # full_frame_cameras.  On these scenes a noise_seed draw gives the same answer as the
    # random_seed of the same value: random_seed reaches the noise and, apart from that,
    # only the fixed-pattern and sky streams, which change a few pixels of the render.  The
    # noise seeds are 2101 to 2808, so the 24 draws are distinct.
    # The unfit twist sets the larger errors on the LORRI star fields and the Galileo
    # disc, since a translation follows the turned stars or disc it measures.  The roll turns
    # the scene about the boresight, the frame center after the offset.  The Galileo
    # and LORRI star-field rows are measured on all 24 draws, with the simulator's star
    # zero points measured on real frames and the navigator's star limits and star
    # widths measured on real frames too (#1153, #1213).  The Cassini star-field rows
    # are measured on all 24 draws too, with the Cassini zero points measured on real
    # frames (#1294).  coiss_nac_star_field renders through the real frame's CL1+IR3;
    # it fails on random seed 909 and on noise seeds 2505 and 2606, where
    # the star-field and single-star techniques both return spurious (#1146).  In
    # nhlorri_star_field the navigator measures all 18 stars, whose mean position lies
    # about 120 px from the boresight, and the +0.19 deg twist moves it about 0.4 px;
    # at 1 s it also measures all 18, and the answer lands 0.41 to 0.43 px off.  In the
    # two Galileo star fields, rendered with the camera's PSF measured on real stars
    # (#1258), the navigator measures 11 stars and lands 0.03 to 0.04 px off, and 0.025
    # and 0.038 px off on the committed draw without the twist.  The three disc scenes
    # shade lunar-Lambert and carry a known error in their expected blocks (#1110).
    # The large-offset scene fails as its expected block declares (#785).
    ('coiss_calib_wac_star_field', FUSED): _t(0.017, 0.022, 0.010, 0.05),
    ('coiss_nac_star_field', FUSED): _t(0.022, 0.263, 0.255, 0.06),
    ('gossi_star_field', FUSED): _t(0.034, 0.046, 0.012, 0.05),
    ('gossi_star_field_short_exposure', FUSED): _t(0.038, 0.046, 0.012, 0.05),
    ('nhlorri_star_field', FUSED): _t(0.416, 0.418, 0.008, 0.09),
    ('nhlorri_star_field_short_exposure', FUSED): _t(0.409, 0.428, 0.023, 0.09),
    # full_frame_cameras, Voyager.  These rows are measured on all 24 draws, the 16
    # random_seed draws and the 8 noise_seed draws, which are distinct here.  In
    # vgiss_2_wac_star_field the +0.358 deg twist moves the mean position of the stars
    # it measures by 1.6 px, and the answer lands 1.0 to 1.4 px off; without the twist
    # it lands 0.16 px off, so a lost twist passes this tolerance and fails the
    # baseline.  The other three twists move their answers by 0.08 px at most.
    # vgiss_1_wac_saturn's error is the disc correlation's own: the navigator's
    # Lambert prediction finds the scene's Minnaert disc 0.17 to 0.68 px off.
    # vgiss_1_nac_disc shades lunar-Lambert and carries a known error in its expected
    # block (#1110).
    ('vgiss_1_wac_saturn', FUSED): _t(0.343, 0.678, 0.510, 0.14),
    ('vgiss_2_nac_star_field', FUSED): _t(0.184, 0.256, 0.234, 0.06),
    ('vgiss_2_wac_star_field', FUSED): _t(1.316, 1.387, 0.407, 0.28),
    # mixed_content.  In stars_body_ephemeris_error the body sits 1.81 px from where the
    # stars put it, and the fused answer lies between the two, 0.10 to 0.13 px from the
    # truth toward the body; the tolerance stays well below the body techniques' own
    # 3.3 to 3.5 px errors.  In crescent_stars the fused answer follows the stars, a
    # little off the disc's 0.01 px.  moon_over_ring_sheet is expected to conflict (#755).
    # saturn_rings_wac follows its ring edges.
    ('crescent_stars', FUSED): _t(0.033, 0.037, 0.022, 0.05),
    ('saturn_rings_wac', FUSED): _t(0.096, 0.096, 0.079, 0.05),
    ('stars_body_ephemeris_error', FUSED): _t(0.098, 0.143, 0.052, 0.05),
    # mixed_content, one technique read from the fused run.  StarRefineNav starts from
    # the body's pass-1 answer, which carries the planted 1.81 px error, and still lands
    # within 0.05 px of the truth, with the same answer on the committed draw as with the
    # planted error removed.  This row holds the star side of the scene: a refinement that
    # followed its start would land near 1.8 px off and fail here, while the fused
    # tolerance alone would pass one that followed it part way.
    ('stars_body_ephemeris_error', 'StarRefineNav'): _t(0.024, 0.063, 0.047, 0.05),
    # mixed_defects.  The seed also places the lost lines and blocks, so the 16 seeds
    # cover 16 placements of the damage; every noise_seed draw also lies inside each
    # tolerance.  coiss_nac_lossy_moon, gossi_ict_moon, and nhlorri_moon_raw shade
    # lunar-Lambert and carry a known error in their expected blocks (#1110).  On the
    # gibbous Iapetus of coiss_nac_stars_moon_lost_lines, rendered through the real
    # frame's CL1+UV3 at its gain state, the fused answer follows the star refinement on
    # every draw; the worst, a noise draw of the first measurement (noise_seed 101),
    # lands 0.361 px off.  On the committed seed
    # four groups cross the disc, and the disc correlation, which correlates the lost
    # lines as zeros (#1164), lands 0.163 px off against 0.074 px without them; the
    # stars hold the fused answer at 0.141 px with the groups and 0.143 px without them.
    ('coiss_nac_stars_moon_lost_lines', FUSED): _t(0.141, 0.361, 0.330, 0.08),
    # multi_body_geometry.  two_moons carries a known error in its expected block
    # (#1110).
    # mutual_event.  All three scenes carry a known error in their expected blocks
    # instead.  In mutual_deep the far body's crescent, which the disc template leaves
    # out, pulls the disc correlation off (#1050).  In mutual_grazing and mutual_half
    # the composite disc template keeps a dark outline at the near body's limb, which
    # the image does not have (#1099).  Both bodies also shade lunar-Lambert, and the
    # Lambert template's bias (#1110) adds to those pulls: the fused answers land
    # 0.45 px, 0.33 px, and 0.35 px off, toward the Sun.
    # regression, fused answer.  banded_planet_transit, disc_subpixel_offset,
    # low_phase_limb_misconverge, and relief_psf_stray_light carry a known error in
    # their expected blocks instead (#1110, and #1050 for the relief).
    ('star_equal_brightness', FUSED): _t(0.001, 0.002, 0.001, 0.05),
    ('star_zero_offset', FUSED): _t(0.001, 0.001, 0.001, 0.05),
    # Measured on the 16 noise draws, which keep the albedo texture: 0.165 to 0.174 px.
    # The Lambert template's pull toward the Sun (#1110) partly offsets the texture's
    # pull, which left 0.362 to 0.370 px on a Lambert surface at the same albedo.
    ('textured_moon_offset', FUSED): _t(0.066, 0.066, 0.004, 0.05),
    # regression, one technique navigated alone.  disc_subpixel_offset's disc
    # correlation carries a known error instead (see KNOWN_ERRORS).
    ('star_equal_brightness', 'StarFieldFromCatalogNav'): _t(0.001, 0.002, 0.002, 0.05),
    ('star_zero_offset', 'StarFieldFromCatalogNav'): _t(0.001, 0.001, 0.001, 0.05),
    # ring_system.  orbit_error_ringlet carries a known error in its expected block.
    ('edge_wave_gap', FUSED): _t(0.009, 0.011, 0.003, 0.05),
    ('mmode_ringlet', FUSED): _t(0.024, 0.025, 0.002, 0.05),
    ('moonlet_propeller', FUSED): _t(0.013, 0.014, 0.002, 0.05),
    ('spoked_sheet', FUSED): _t(0.025, 0.025, 0.002, 0.05),
    # star_confounder.  double_star's error is what is left of the unresolved companion's
    # pull on the photocenter: 0.05 px at the camera's read noise, where a 4 DN read
    # noise left 0.39 px.  lock_single_dense fails on 7 of the 24 draws; its numbers
    # come from the 17 where it succeeds.
    ('double_star', FUSED): _t(0.052, 0.056, 0.006, 0.05),
    ('lock_pair', FUSED): _t(0.003, 0.004, 0.004, 0.05),
    ('lock_single', FUSED): _t(0.002, 0.005, 0.004, 0.05),
    ('lock_single_dense', FUSED): _t(0.001, 0.024, 0.024, 0.05),
    ('lock_triangle', FUSED): _t(0.002, 0.003, 0.002, 0.05),
    ('saturated_star', FUSED): _t(0.038, 0.039, 0.001, 0.05),
}

# Columns: smallest and largest error over the seeds, margin, band low, and band high,
# all in pixels.  test_sim_algorithmic_invariants checks a FUSED key.
# test_sim_truth_checks checks a technique key against that technique's result in the
# fused run.  It also asserts that the answer is not flagged spurious, so a change that
# flags it fails too.
KNOWN_ERRORS: dict[tuple[str, str], KnownErrorBand] = {
    # The ellipsoid invariant scenes shade with the default lunar-Lambert law, and the
    # navigator's Lambert template biases its body techniques on them (#1110).  The
    # disc correlation, which carries the fused answer, and the limb fit land toward
    # the Sun; the blob centroid lands away from it.
    ('planted_offset_disc', FUSED): _b(0.386, 0.386, 0.05, 0.335, 0.436),
    ('planted_offset_disc_if', FUSED): _b(0.378, 0.381, 0.05, 0.328, 0.432),
    ('planted_offset_small', FUSED): _b(0.386, 0.386, 0.05, 0.335, 0.436),
    ('planted_offset_limb', FUSED): _b(0.340, 0.346, 0.05, 0.290, 0.397),
    ('planted_offset_limb', 'BodyLimbNav'): _b(0.226, 0.235, 0.05, 0.175, 0.285),
    ('planted_offset_blob', 'BodyBlobNav'): _b(0.129, 0.135, 0.05, 0.079, 0.185),
    # The 120 deg crescents fail as a frame (#1382): the blob centroid is pulled toward the
    # disc center by the template's pedestal, so the blob lands about 9.2 px off.
    ('planted_offset_blob_crescent', 'BodyBlobNav'): _b(9.217, 9.229, 0.05, 9.166, 9.279),
    ('planted_offset_blob_crescent_displaced', 'BodyBlobNav'): _b(9.218, 9.226, 0.05, 9.168, 9.277),
    # The mesh crescent's fused answer still comes from the disc correlation, 0.01 to
    # 0.02 px off; the blob alone lands 20.8 px off for the same reason (#1382).
    ('planted_offset_blob_mesh_crescent', 'BodyBlobNav'): _b(20.801, 20.816, 0.05, 20.751, 20.866),
    # The same bias on the regression scene's whole-pixel offset (#1110).
    ('disc_subpixel_offset', 'BodyDiscCorrelateNav'): _b(0.367, 0.367, 0.05, 0.316, 0.417),
    # BodyBlobNav answers far from the truth and does not flag these answers spurious
    # (#975).
    ('two_moons', 'BodyBlobNav'): _b(37.208, 37.689, 0.0963, 37.111, 37.786),
    ('mutual_deep', 'BodyBlobNav'): _b(6.022, 6.043, 0.05, 5.972, 6.093),
    ('mutual_half', 'BodyBlobNav'): _b(10.195, 12.293, 0.4196, 9.775, 12.713),
    ('mutual_grazing', 'BodyBlobNav'): _b(3.110, 3.339, 0.05, 3.060, 3.390),
    ('titan_crescent_horns', 'BodyBlobNav'): _b(53.700, 53.709, 0.05, 53.649, 53.760),
    # The two crescent scenes' blob centroid is pulled to the disc center by the
    # template's pedestal (#1382); the noiseless frame's blob lands 53.709 px from the truth.
    ('titan_crescent_horns_noiseless', 'BodyBlobNav'): _b(53.709, 53.709, 0.05, 53.658, 53.759),
    ('titan_haze_limb', 'BodyBlobNav'): _b(0.193, 0.198, 0.05, 0.142, 0.248),
    # On moon_over_ring_sheet the blob lands 0.36 px off on 6 of the 24 draws and 2.08
    # to 2.09 px off on the rest, so the band reaches down to 0.01 px.
    ('moon_over_ring_sheet', 'BodyBlobNav'): _b(0.355, 2.094, 0.348, 0.006, 2.443),
    ('saturn_rings_wac', 'BodyBlobNav'): _b(7.221, 7.233, 0.05, 7.171, 7.283),
    # These two are measured on the 16 noise draws, which keep the albedo texture and
    # the limb relief.  The spreads are 0.009 px and 0.013 px.
    ('textured_moon_offset', 'BodyBlobNav'): _b(1.313, 1.321, 0.05, 1.262, 1.371),
    ('relief_psf_stray_light', 'BodyBlobNav'): _b(1.322, 1.551, 0.05, 1.272, 1.601),
    # The annulus correlation lands 0.48 to 0.49 px off on the saturated B ring, unflagged; the
    # saturated edge (#1145) and the unfit twist (#1143) share the edge fit's error.
    ('b_ring_saturated_plateau', 'RingAnnulusNav'): _b(0.478, 0.493, 0.05, 0.428, 0.544),
    # The edge fit follows a ringlet drawn eccentric while the navigator's orbit is
    # circular, 6.8 px off at a sigma near 0.06 px (#1144).  The annulus correlation,
    # pulled by the same ringlet, lands 11.8 px off and does not flag it, so the
    # two disagree and the frame conflicts.
    ('maxwell_hidden_eccentricity', 'RingEdgeNav'): _b(6.800, 6.820, 0.05, 6.750, 6.871),
    ('maxwell_hidden_eccentricity', 'RingAnnulusNav'): _b(11.804, 11.804, 0.05, 11.753, 11.854),
    # coiss_nac_stars_moon_lost_lines has no BodyBlobNav band.  Its committed seed loses
    # line groups across the disc, and the blob drops a body whose lost lines would move
    # its centroid by more than 1% of the radius, so it answers spurious there (#1207).
    # Measured on all 24 draws.  On nhlorri_moon_raw the frame-transfer smear pulls the
    # blob 6.0 to 6.34 px off; without the smear it lands 0.16 to 0.19 px off (#975).  The
    # simulated smear is a step at each column's centroid, where the real smear builds
    # up across the disc (#920), so part of the pull may be the simulator's.  Two draws,
    # noise_seed 808 and random_seed 606, land 6.0 px off; every other draw lies within
    # 6.31 to 6.34 px.
    ('nhlorri_moon_raw', 'BodyBlobNav'): _b(6.007, 6.331, 0.0649, 5.942, 6.397),
    # RingEdgeNav lands 51.8 px off along the straight edge, the unobservable axis
    # (#755).
    ('planted_rank1_ring_flat', 'RingEdgeNav'): _b(51.754, 51.760, 0.05, 51.703, 51.810),
    # RingEdgeNav slides 8.6 to 9.5 px along gently curved arcs, with a sigma along them
    # near 0.1 px (#755).
    ('moon_over_ring_sheet', 'RingEdgeNav'): _b(8.560, 9.467, 0.1814, 8.378, 9.649),
    # These two are wrong by design.  The scene plants a spacecraft-ephemeris error
    # (spk_error) that moves the body 1.81 px from where the pointing puts it, and the
    # body techniques answer the pointing plus that error.  Through the real frame's
    # P60+GRN the disc saturates, and the Lambert template pulls toward the Sun on the
    # lunar-Lambert body (#1110); both add their own error.  Without the planted error
    # the disc correlation lands 2.44 px off on the committed draw, outside its band,
    # and the limb fit flags its answer, so the scene still fails if the planted error
    # stops reaching the body techniques.
    ('stars_body_ephemeris_error', 'BodyDiscCorrelateNav'): _b(3.039, 3.039, 0.05, 2.988, 3.089),
    ('stars_body_ephemeris_error', 'BodyLimbNav'): _b(3.077, 3.089, 0.05, 3.027, 3.140),
    # The roll is fitted about the extended field of view's corner, so the star
    # techniques' translations carry about 5 px of error (#434).
    ('planted_rotation_star_field', 'StarUniqueMatchNav'): _b(5.035, 5.046, 0.05, 4.985, 5.096),
    ('planted_rotation_star_field', 'StarRefineNav'): _b(5.010, 5.060, 0.05, 4.960, 5.111),
}

# The rank-1 flat-ring scene misses its planted shift along the one observable axis, the
# edge normal, by about 0.46 px (#873).  The render puts both edges on their radii.  The
# predicted edges' vertices sit at border-pixel centers (#1092), and along these straight
# edges, which run parallel to the v axis, the in-frame vertices the fit uses, 220 on
# each edge, sit 0.460 px toward lower u on average; the fit inherits that.  The band
# holds that component's magnitude.
RANK1_NORMAL_ERROR = _b(0.4591, 0.4615, 0.05, 0.409, 0.512)

# Columns as in KNOWN_ERRORS, but in sigmas: the fused error in units of the reported
# covariance.  These are the scenes that sit above SIGMA_MULTIPLE for a known reason.
SIGMA_BANDS: dict[str, KnownErrorBand] = {
    # The observable component misses by 0.46 px against a 0.095 px sigma (#873).
    'planted_rank1_ring_flat': _b(4.823, 4.879, 0.1, 4.722, 4.980),
    # The translation is fitted about the extended field of view's corner (#434).
    'planted_rotation_star_field': _b(15.356, 16.784, 0.2857, 15.070, 17.070),
    # dense_rings.  RingEdgeNav lands about 3.4 px off along nearly straight edges at a
    # sigma of 0.036 to 0.127 px (#755).
    'keeler_gap_unlit_ansa': _b(27.186, 38.989, 2.3606, 24.825, 41.350),
    # The saturated edge reads farther out than the same edge unsaturated, and the
    # reported sigma does not cover it (#1145).
    'b_ring_saturated_plateau': _b(4.450, 4.481, 0.1, 4.349, 4.581),
    # At a ring opening of 2.5 degrees the Keeler gap is resolved only near the ansa,
    # and fitting its two edges puts the answer 0.84 px off at a sigma of 0.023 to
    # 0.051 px (#1152).
    'a_ring_low_opening': _b(15.877, 17.969, 0.4185, 15.458, 18.388),
    # atmosphere.  A haze-blind navigator reads the edge of an unmodeled thick haze as
    # the limb and lands 7.02 to 7.43 px off, 3.8 to 4.9 sigmas (#1190).
    'titan_haze_limb': _b(3.844, 4.925, 0.2162, 3.627, 5.142),
    # The disc correlation's hard-limbed template leaves the ring of light out and locks
    # onto it, 9.30 px toward the sun at a sigma of 1.43 px (#1050).
    'titan_crescent_horns': _b(6.493, 6.517, 0.1, 6.392, 6.618),
    'titan_crescent_horns_noiseless': _b(6.493, 6.493, 0.1, 6.392, 6.593),
}

# The planted roll is recovered within 0.00054 deg over the seeds, rounded up to 0.001
# deg here; the margin is the larger of 0.01 deg and a fifth of the worst error.
ROLL_WORST_ERROR_DEG = 0.001
ROLL_MARGIN_DEG = 0.01
ROLL_TOLERANCE_DEG = ROLL_WORST_ERROR_DEG + ROLL_MARGIN_DEG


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
    known-error band when :data:`KNOWN_ERRORS` does.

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
