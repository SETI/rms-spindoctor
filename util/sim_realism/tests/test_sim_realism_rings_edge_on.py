"""Tests of the edge-on ring line measurement on synthetic lines of known brightness.

The profiles and frames are built in memory.  CI runs the file.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import util.sim_realism.sim_realism_rings_edge_on as edge_on
from util.sim_realism.sim_realism_rings_edge_on import (
    F_RING_THICKNESS_KM,
    RealFrame,
    _one_ansa,
    _px_on_main_rings,
    _px_outside_frame,
    build_scene,
    measure_frame,
    pinhole_uv,
    render_resolved,
    saturn_normal_albedo,
    scene_line,
    scene_sun,
    summarize_real_frame,
)
from util.sim_realism.sim_realism_rings_edge_on_profile import (
    PEAK_WINDOW_PX,
    WING_PX,
    BinStats,
    LineGeometry,
    LineStats,
    NoUsableProfileError,
    _column,
    main_ring_extent_km,
    measure_line,
    profile_stats,
    ring_feature_at,
    summarize_bins,
)

from spindoctor.sim.render.rings.shadows import (
    ring_frame,
    ring_sun,
    sun_direction,
    sun_for_ring_elevation,
)
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.fields import body_albedo_row
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.types import NDArrayFloatType

_PEAK = 0.5
_SIGMA = 2.0
_BACKGROUND = 0.01
_OFFSET = 3
_KM_PER_PX = 10.0
_FWHM_PX = 2 * math.sqrt(2 * math.log(2)) * _SIGMA
_Z_KM = _PEAK * _SIGMA * math.sqrt(2 * math.pi) * _KM_PER_PX
_OFFSETS = np.arange(-60, 61, dtype=float)
# The Sun's direction in the ring frame for the frame built by _frame: at the frame's
# elevation and phase angle, on one of the two sides of the observer's plane.
_SUN_ILLUMINATION_DEG, _SUN_PHASE_DEG = sun_for_ring_elevation(
    opening_deg_obs=0.0054, opening_deg_sun=-18.75, node_deg=290.0, phase_angle_deg=112.8
)
_RING_SUN = ring_sun(
    sun_direction(illumination_angle_deg=_SUN_ILLUMINATION_DEG, phase_angle_deg=_SUN_PHASE_DEG),
    ring_frame(RingProjection(0.0054, 290.0)),
)
_SUN_RING = (_RING_SUN.x, _RING_SUN.y, _RING_SUN.z)


def _gaussian(x: NDArrayFloatType, center: float = 0.0) -> NDArrayFloatType:
    """Return the net profile of the synthetic line."""
    return _PEAK * np.exp(-0.5 * ((x - center) / _SIGMA) ** 2)


@pytest.fixture
def stats() -> LineStats:
    """The measurement of a Gaussian line with a known peak, width, and integral."""
    profile = _BACKGROUND + _gaussian(_OFFSETS, _OFFSET)
    measured = profile_stats(profile, _OFFSETS, _KM_PER_PX)
    assert measured is not None
    return measured


def test_profile_stats_peak(stats: LineStats) -> None:
    """The peak is the Gaussian's amplitude."""
    assert stats.peak == pytest.approx(_PEAK, rel=1e-6)


def test_profile_stats_offset(stats: LineStats) -> None:
    """The peak's offset is where the Gaussian was centered."""
    assert stats.offset_px == _OFFSET


def test_profile_stats_background(stats: LineStats) -> None:
    """The background is the level that the Gaussian sits on."""
    assert stats.background == pytest.approx(_BACKGROUND, abs=1e-6)


def test_profile_stats_fwhm_px(stats: LineStats) -> None:
    """The width in pixels is the Gaussian's, to the error of linear interpolation."""
    assert stats.fwhm_px == pytest.approx(_FWHM_PX, rel=0.03)


def test_profile_stats_fwhm_km(stats: LineStats) -> None:
    """The width in km is the width in pixels times the scale."""
    assert stats.fwhm_km == pytest.approx(stats.fwhm_px * _KM_PER_PX)


def test_profile_stats_integral(stats: LineStats) -> None:
    """Z is the Gaussian's integral in km."""
    assert stats.z_km == pytest.approx(_Z_KM, rel=1e-3)


def test_profile_stats_integral_follows_scale() -> None:
    """Doubling the scale doubles Z and the width in km but not the width in pixels."""
    profile = _BACKGROUND + _gaussian(_OFFSETS)
    one = profile_stats(profile, _OFFSETS, 1.0)
    two = profile_stats(profile, _OFFSETS, 2.0)
    assert one is not None
    assert two is not None
    assert two.z_km == pytest.approx(2 * one.z_km)
    assert two.fwhm_px == pytest.approx(one.fwhm_px)


def test_profile_stats_refuses_a_line_below_its_wings() -> None:
    """A profile whose highest sample is the wings' median is refused."""
    assert profile_stats(np.full(_OFFSETS.shape, 0.2), _OFFSETS, _KM_PER_PX) is None


def test_profile_stats_refuses_missing_wings() -> None:
    """A profile with too few finite wing samples is refused."""
    profile = _gaussian(_OFFSETS)
    profile[np.abs(_OFFSETS) > 31] = np.nan
    assert profile_stats(profile, _OFFSETS, _KM_PER_PX) is None


def test_ring_feature_inside_a_ring() -> None:
    """A radius inside the A ring is on the A ring, at distance 0."""
    assert ring_feature_at(130000.0) == ('A_RING', 0.0)


def test_ring_feature_between_rings() -> None:
    """A radius between the A ring and the F ring is nearest the F ring."""
    name, gap = ring_feature_at(139000.0)
    assert name == 'F_RING'
    assert gap == pytest.approx(1200.0)


def _ridge_image(angle_deg: float) -> tuple[NDArrayFloatType, LineGeometry]:
    """Return an image of a Gaussian ridge at an angle to the rows, and its geometry."""
    size = 400
    center = (50.0, 200.0)
    angle = math.radians(angle_deg)
    direction = (math.cos(angle), -math.sin(angle))
    v, u = np.mgrid[0:size, 0:size].astype(float)
    cross = (u - center[0]) * -direction[1] + (v - center[1]) * direction[0]
    image = _BACKGROUND + _gaussian(cross)
    geometry = LineGeometry(
        center_uv=center,
        direction_uv=direction,
        s_range=(0.0, 300.0),
        radius_of_s=lambda s: 100000.0 + s * _KM_PER_PX,
        km_per_px=_KM_PER_PX,
    )
    return image, geometry


def test_a_line_in_corner_coordinates_is_sampled_on_its_own_row() -> None:
    """A one-row line centered at corner coordinate 40.5 is array row 40, not between rows."""
    image = np.zeros((80, 80))
    image[40, :] = 1.0
    geometry = LineGeometry(
        center_uv=(40.5, 40.5),
        direction_uv=(1.0, 0.0),
        s_range=(-20.0, 20.0),
        radius_of_s=lambda s: 70000.0 + s * _KM_PER_PX,
        km_per_px=_KM_PER_PX,
    )
    column = _column(image, geometry, 0.0, np.array([0.0]))
    assert float(column[0]) == pytest.approx(1.0)


def test_the_real_line_keeps_the_ansa_with_more_points_in_the_window() -> None:
    """Where the window holds points of both ansae, only the more populated one is kept."""
    near = np.array([True, True, True, True, True, False])
    sides = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    assert _one_ansa(near, sides).tolist() == [True, True, True, False, False, False]


def test_measure_line_on_a_straight_ridge_recovers_z() -> None:
    """Straightening a ridge along the rows gives its Z in every bin."""
    image, geometry = _ridge_image(0.0)
    bins = measure_line(image, geometry)
    assert [b.stats.z_km for b in bins] == pytest.approx([_Z_KM] * len(bins), rel=2e-3)


def test_measure_line_on_a_tilted_ridge_recovers_z() -> None:
    """Straightening a ridge at 20 degrees gives the same Z as one along the rows."""
    image, geometry = _ridge_image(20.0)
    bins = measure_line(image, geometry)
    assert bins[len(bins) // 2].stats.z_km == pytest.approx(_Z_KM, rel=0.03)


def test_a_bins_radius_is_read_at_the_middle_of_its_columns() -> None:
    """A bin of eight columns from 0 reads the radius at 3.5, the middle of columns 0 to 7."""
    image, geometry = _ridge_image(0.0)
    short = dataclasses.replace(geometry, s_range=(0.0, 7.0))
    bins = measure_line(image, short)
    assert bins[0].radius_km == pytest.approx(100000.0 + 3.5 * _KM_PER_PX)


def test_a_ratio_over_a_zero_real_value_is_undefined_and_does_not_stop_the_record() -> None:
    """A real profile whose integrated brightness is zero gives NaN, not ZeroDivisionError."""
    assert math.isnan(edge_on._ratio(0.5, 0.0))


def test_measure_line_keeps_a_single_complete_bin() -> None:
    """A line of exactly one bin width, ending at its last coordinate, gives that bin."""
    image, geometry = _ridge_image(0.0)
    short = dataclasses.replace(geometry, s_range=(0.0, 7.0))
    assert len(measure_line(image, short)) == 1


def test_measure_line_keeps_every_complete_bin() -> None:
    """A line of two bin widths gives two bins."""
    image, geometry = _ridge_image(0.0)
    short = dataclasses.replace(geometry, s_range=(0.0, 15.0))
    assert len(measure_line(image, short)) == 2


def test_measure_line_radius_grows_along_the_line() -> None:
    """The bins are in order along the line.  Their radii follow the geometry."""
    image, geometry = _ridge_image(0.0)
    radii = [b.radius_km for b in measure_line(image, geometry)]
    assert radii == sorted(radii)
    assert radii[0] > 100000.0


def _bin(radius_km: float, peak: float, noise: float = 0.001) -> BinStats:
    """Return a bin with the given radius and peak."""
    return BinStats(
        radius_km=radius_km,
        stats=LineStats(
            peak=peak,
            offset_px=0.0,
            fwhm_px=2.0,
            fwhm_km=20.0,
            z_km=peak * 20.0,
            background=0.0,
            noise=noise,
        ),
    )


def test_summarize_bins_takes_medians() -> None:
    """The summary's peak is the median of the bins' peaks."""
    summary = summarize_bins([_bin(100000.0, 0.1), _bin(101000.0, 0.2), _bin(102000.0, 0.9)])
    assert summary.peak == pytest.approx(0.2)


def test_summarize_bins_drops_faint_bins() -> None:
    """A bin whose peak is under the minimum multiple of its noise is left out."""
    bins = [_bin(100000.0, 0.1), _bin(101000.0, 0.2, noise=0.1), _bin(102000.0, 0.3)]
    assert summarize_bins(bins, min_snr=5.0).n_used == 2


def test_summarize_bins_takes_the_radial_intervals_of_the_line_it_is_like() -> None:
    """A perfect twin of a frame with noisy wings has the real peak, not the median of all bins."""
    peaks = [0.1, 0.001, 0.001, 0.001, 0.1]
    radii = [100000.0 + 1000.0 * i for i in range(5)]
    real = summarize_bins([_bin(r, p) for r, p in zip(radii, peaks, strict=True)], min_snr=5.0)
    sim = summarize_bins(
        [_bin(r, p, noise=0.0) for r, p in zip(radii, peaks, strict=True)], like=real
    )
    assert sim.peak == pytest.approx(real.peak)


def test_summarize_bins_keeps_a_radius_range() -> None:
    """Only the bins inside the radius range are in the medians."""
    bins = [_bin(100000.0, 0.1), _bin(125000.0, 0.2), _bin(140000.0, 0.9)]
    summary = summarize_bins(bins, radius_range_km=(120000.0, 130000.0))
    assert summary.peak == pytest.approx(0.2)


def test_summarize_bins_refuses_a_range_that_holds_no_bin() -> None:
    """A radius range that excludes every bin leaves the medians without a bin, and raises."""
    with pytest.raises(NoUsableProfileError, match='no bin of the line gave a usable profile'):
        summarize_bins([_bin(100000.0, 0.1)], radius_range_km=(1.0, 2.0))


def test_summarize_bins_on_the_main_rings_leaves_out_the_planets_disc() -> None:
    """A bin at the scan's inner end, inside the planet, is not a ring profile."""
    summary = summarize_bins(
        [_bin(60000.0, 0.9), _bin(100000.0, 0.1)], radius_range_km=main_ring_extent_km()
    )
    assert summary.n_used == 1
    assert summary.peak == pytest.approx(0.1)


def test_summarize_bins_names_the_ring_of_the_brightest_bin() -> None:
    """The peak feature is the ring on which the brightest bin falls."""
    bins = [_bin(100000.0, 0.1), _bin(140200.0, 0.9)]
    assert summarize_bins(bins).peak_feature == 'F_RING'


def test_summarize_bins_counts_bins_by_ring() -> None:
    """Each used bin is counted for its nearest ring."""
    bins = [_bin(100000.0, 0.1), _bin(101000.0, 0.1), _bin(130000.0, 0.1)]
    assert summarize_bins(bins).bins_by_feature == {'B_RING': 2, 'A_RING': 1}


def test_summarize_bins_keeps_bins_of_unknown_radius() -> None:
    """Bins whose radius is unknown stay in the medians."""
    summary = summarize_bins([_bin(math.nan, 0.1), _bin(math.nan, 0.3)])
    assert summary.peak == pytest.approx(0.2)


def test_summarize_bins_marks_an_unknown_radius_range() -> None:
    """When no bin has a radius, the radius range is NaN twice."""
    summary = summarize_bins([_bin(math.nan, 0.1), _bin(math.nan, 0.3)])
    assert all(math.isnan(r) for r in summary.radius_range_km)


def test_summarize_bins_gives_no_ring_to_a_brightest_bin_of_unknown_radius() -> None:
    """A brightest bin without a radius has the empty ring name and a NaN distance."""
    summary = summarize_bins([_bin(100000.0, 0.1), _bin(math.nan, 0.9)])
    assert summary.peak_feature == ''
    assert math.isnan(summary.peak_feature_offset_km)


def test_summarize_bins_keeps_a_bin_with_zero_wing_noise() -> None:
    """A bin with a positive peak over wings of zero noise passes the signal-to-noise cut."""
    summary = summarize_bins([_bin(100000.0, 0.1, noise=0.0)], min_snr=5.0)
    assert summary.n_used == 1


def test_summarize_bins_refuses_an_empty_line() -> None:
    """A line without a usable bin raises."""
    with pytest.raises(NoUsableProfileError, match='no bin of the line'):
        summarize_bins([])


def test_main_ring_extent_runs_from_the_c_ring_to_the_f_ring() -> None:
    """The main rings run from the C ring's inner edge to the F ring's outer edge."""
    assert main_ring_extent_km() == pytest.approx((74500.0, 140240.0))


def test_px_outside_frame_measures_the_gap_to_the_frame() -> None:
    """A line that runs 100 pixels left of the frame is 100 pixels outside it."""
    line = np.array([[-100.0, 200.0], [-100.0, 600.0]])
    assert _px_outside_frame([line], (1024, 1024)) == pytest.approx(100.0)


def test_px_outside_frame_is_zero_for_a_line_through_the_frame() -> None:
    """A line whose two samples are outside the frame crosses it between them."""
    line = np.array([[-500.0, 300.0], [1500.0, 300.0]])
    assert _px_outside_frame([line], (1024, 1024)) == 0.0


def test_px_on_main_rings_counts_the_pixels_at_ring_radii() -> None:
    """Only the whole coordinates whose radius lies in the main rings are counted."""
    assert _px_on_main_rings((0.0, 99.0), lambda s: 70000.0 + 1000.0 * s) == 66


def test_px_on_main_rings_is_zero_over_an_unknown_radius() -> None:
    """A line whose radius is NaN everywhere crosses zero pixels of the rings."""
    assert _px_on_main_rings((0.0, 99.0), lambda s: math.nan) == 0


def _frame(
    *,
    saturn_uv: tuple[float, float],
    radius_in_frame_km: tuple[float, float],
    pinhole_uv: tuple[float, float] = (-1800.0, -2600.0),
    filter_name: str | None = 'CL1+CL2',
    frame_id: str = 'N1517574799_1',
    sun_ring: tuple[float, float, float] = _SUN_RING,
    obs_elev_deg: float = 0.0054,
) -> RealFrame:
    """Return a real frame with the geometry of a distant NAC frame."""
    line = LineGeometry(
        center_uv=(500.0, 500.0),
        direction_uv=(1.0, 0.0),
        s_range=(0.0, 1023.0),
        radius_of_s=lambda s: math.nan,
        km_per_px=24.0,
    )
    return RealFrame(
        frame_id=frame_id,
        obs=SimpleNamespace(texp=0.68),
        image=np.zeros((1024, 1024)),
        line=line,
        range_km=4.0e6,
        km_per_px=24.0,
        obs_elev_deg=obs_elev_deg,
        sun_elev_deg=-18.75,
        sun_ring=sun_ring,
        phase_deg=112.8,
        node_deg=290.0,
        saturn_uv=saturn_uv,
        pinhole_uv=pinhole_uv,
        ansa_side=1.0,
        radius_in_frame_km=radius_in_frame_km,
        filter_name=filter_name,
    )


def _features(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a scene's ring features by name."""
    return {f['name']: f for f in scene['ring_system']['features']}


def test_build_scene_validates() -> None:
    """The scene is one that the renderer accepts."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    assert validate_sim_params(scene)['instrument'] == 'coiss_calib_nac'


def test_build_scene_gives_the_sun_the_real_direction() -> None:
    """The scene's Sun has the real Sun's components along the ring frame's axes."""
    frame = _frame(saturn_uv=(500.0, 500.0), radius_in_frame_km=(90000.0, 118000.0))
    sun = scene_sun(build_scene(frame))
    assert (sun.x, sun.y, sun.z) == pytest.approx(frame.sun_ring, abs=1e-9)


def test_build_scene_keeps_the_real_suns_phase_angle() -> None:
    """The scene's phase angle is the angle between the real Sun and the observer."""
    frame = _frame(saturn_uv=(500.0, 500.0), radius_in_frame_km=(90000.0, 118000.0))
    assert build_scene(frame)['sun']['phase_angle'] == pytest.approx(_SUN_PHASE_DEG, abs=1e-6)


def _saturn_curve() -> Any:
    """Return Saturn's measured Minnaert curve from the albedo table."""
    entry = body_albedo_row('SATURN')
    assert entry is not None
    assert entry.minnaert_curve is not None
    return entry.minnaert_curve


def _bin_value_at(phase_deg: float) -> float:
    """Return the coefficient of the curve's bin that holds a phase, read from the row."""
    return float(
        next(
            item.normal_albedo
            for item in _saturn_curve().bins
            if item.phase_min_deg <= phase_deg <= item.phase_max_deg
        )
    )


def test_build_scene_leaves_saturns_albedo_to_the_measured_curve() -> None:
    """At a phase inside the curve's measured range, Saturn does not state a normal albedo."""
    scene = build_scene(_frame(saturn_uv=(500.0, 500.0), radius_in_frame_km=(90000.0, 118000.0)))
    assert 'normal_albedo' not in scene['bodies'][0]


def test_build_scene_holds_saturns_albedo_at_the_end_of_the_measured_range() -> None:
    """At 175 degrees, past the measured range, Saturn takes the coefficient at its end."""
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=0.0054, opening_deg_sun=-2.0, node_deg=290.0, phase_angle_deg=175.0
    )
    sun = ring_sun(
        sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase),
        ring_frame(RingProjection(0.0054, 290.0)),
    )
    frame = _frame(
        saturn_uv=(500.0, 500.0),
        radius_in_frame_km=(90000.0, 118000.0),
        sun_ring=(sun.x, sun.y, sun.z),
    )
    expected = _bin_value_at(_saturn_curve().measured_phase_max_deg)
    assert build_scene(frame)['bodies'][0]['normal_albedo'] == pytest.approx(expected)


def test_saturn_albedo_below_the_measured_range_is_held_at_its_start() -> None:
    """Below the measured range, Saturn takes the coefficient at the range's start."""
    curve = _saturn_curve()
    expected = _bin_value_at(curve.measured_phase_min_deg)
    assert saturn_normal_albedo(0.5 * curve.measured_phase_min_deg) == pytest.approx(expected)


def test_build_scene_mirror_sun_has_another_longitude() -> None:
    """The mirror image of the real Sun puts the Sun at another ring longitude."""
    kept = _frame(saturn_uv=(500.0, 500.0), radius_in_frame_km=(90000.0, 118000.0))
    x, y, z = kept.sun_ring
    mirror = dataclasses.replace(kept, sun_ring=(x, -y, z))
    assert scene_sun(build_scene(mirror)).longitude == pytest.approx(
        -scene_sun(build_scene(kept)).longitude, abs=1e-9
    )


def test_build_scene_orbit_is_the_inner_edge() -> None:
    """A feature's a_px is its inner edge and not its center."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)))
    assert _features(scene)['A_RING']['orbit']['a_px'] == pytest.approx(122200.0 / 24.0)


def test_build_scene_keeps_the_rings_the_line_crosses() -> None:
    """The scene has only the rings whose radii overlap the line."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)))
    assert sorted(_features(scene)) == ['A_RING', 'CASSINI_DIVISION', 'F_RING']


def test_build_scene_keeps_the_f_ring_when_the_radius_range_stops_short() -> None:
    """The F ring lies along the whole line.  A range that ends inside it holds it."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    assert 'F_RING' in _features(scene)


def test_build_scene_keeps_outer_rings_whose_arms_cross_a_nearly_edge_on_line() -> None:
    """At 0.0054 degrees the A ring's arms lie 0.2 px from the line, so the twin has the ring."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    assert 'A_RING' in _features(scene)


def test_build_scene_drops_outer_rings_whose_arms_miss_the_line() -> None:
    """At 5 degrees the A ring's arms lie 190 px from the line, beyond the profile's wings."""
    scene = build_scene(
        _frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0), obs_elev_deg=5.0)
    )
    assert 'A_RING' not in _features(scene)


def test_build_scene_drops_the_f_ring_when_the_line_lies_beyond_it() -> None:
    """A line that begins past the F ring's outer edge does not cross it."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(141000.0, 150000.0)))
    assert 'F_RING' not in _features(scene)


def test_build_scene_sets_the_detector_filter() -> None:
    """The detector filter is the frame's own."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    assert scene['detector']['filter'] == 'CL1+CL2'


def test_build_scene_sets_the_plate_scale_from_the_frame() -> None:
    """The scene's plate scale and range give the frame's km per pixel."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    arcsec = scene['detector']['sky_pixel_scale_arcsec']
    assert scene['ring_system']['range_km'] * math.radians(arcsec / 3600.0) == pytest.approx(24.0)


def test_build_scene_leaves_the_filter_out_when_it_is_unknown() -> None:
    """A frame whose filter is missing from the catalog gets a detector block without a filter."""
    frame = _frame(
        saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0), filter_name=None
    )
    assert 'filter' not in build_scene(frame)['detector']


def test_build_scene_always_draws_saturn_at_the_ring_center() -> None:
    """Saturn lights the rings.  The scene has it at the ring center, in view or not."""
    near = build_scene(_frame(saturn_uv=(-500.0, -2200.0), radius_in_frame_km=(60000.0, 88000.0)))
    far = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    for scene in (near, far):
        body = scene['bodies'][0]
        geometry = scene['ring_system']['geometry']
        assert body['name'] == 'SATURN'
        assert (body['center_v'], body['center_u']) == (geometry['center_v'], geometry['center_u'])
        assert scene['ring_system']['planet'] == 'SATURN'


def test_build_scene_of_a_summed_frame_sets_the_binning_and_the_native_scale() -> None:
    """A 512 px NAC frame is a 2 by 2 summed readout: the scene bins and scales per native pixel."""
    frame = dataclasses.replace(
        _frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)),
        image=np.zeros((512, 512)),
    )
    scene = build_scene(frame)
    assert scene['detector']['binning'] == 2
    assert scene_line(scene).km_per_px == pytest.approx(frame.km_per_px)


def test_build_scene_puts_the_ring_center_at_the_pinhole_center() -> None:
    """The ring center is the pinhole projection of Saturn, not the distorted prediction."""
    scene = build_scene(
        _frame(
            saturn_uv=(-500.0, -2200.0),
            pinhole_uv=(-480.0, -2210.0),
            radius_in_frame_km=(60000.0, 88000.0),
        )
    )
    geometry = scene['ring_system']['geometry']
    assert geometry['center_u'] == -480.0
    assert geometry['center_v'] == -2210.0


def test_build_scene_does_not_shift_a_far_ring_center_to_an_anchor() -> None:
    """A Saturn far out of view keeps the pinhole center whatever radius the line has."""
    scene = build_scene(
        _frame(
            saturn_uv=(2500.0, 6100.0),
            pinhole_uv=(1900.0, 5200.0),
            radius_in_frame_km=(90900.0, 93800.0),
        )
    )
    geometry = scene['ring_system']['geometry']
    assert (geometry['center_u'], geometry['center_v']) == (1900.0, 5200.0)


def test_scene_line_radius_is_the_tangent_radius_of_the_line_of_sight() -> None:
    """With the ring center on the axis, a line of sight at angle a has radius range sin(a)."""
    scene = build_scene(
        _frame(
            saturn_uv=(512.0, 512.0),
            pinhole_uv=(512.0, 512.0),
            radius_in_frame_km=(74000.0, 110000.0),
        )
    )
    line = scene_line(scene)
    focal = 1.0 / math.radians(float(scene['detector']['sky_pixel_scale_arcsec']) / 3600.0)
    along = 3500.0
    expected = focal * line.km_per_px * math.sin(math.atan(along / focal))
    assert line.radius_of_s(along) == pytest.approx(expected, rel=1e-9)


def test_scene_line_radius_off_axis_follows_the_angle_to_the_ring_center() -> None:
    """Off axis, the radius is the range times the sine of the angle between two rays."""
    scene = build_scene(
        _frame(
            saturn_uv=(2500.0, 6100.0),
            pinhole_uv=(-30000.0, -20000.0),
            radius_in_frame_km=(74000.0, 110000.0),
        )
    )
    line = scene_line(scene)
    focal = 1.0 / math.radians(float(scene['detector']['sky_pixel_scale_arcsec']) / 3600.0)
    along = 3500.0
    u, v = (c + along * d for c, d in zip(line.center_uv, line.direction_uv, strict=True))
    seen = (u - 512.0, v - 512.0, focal)
    toward = (line.center_uv[0] - 512.0, line.center_uv[1] - 512.0, focal)
    cosine = sum(a * b for a, b in zip(seen, toward, strict=True)) / (
        math.hypot(*seen) * math.hypot(*toward)
    )
    expected = focal * line.km_per_px * math.sin(math.acos(cosine))
    assert line.radius_of_s(along) == pytest.approx(expected, rel=1e-6)


def test_scene_line_radius_differs_from_the_orthographic_one() -> None:
    """Off axis, the radius at a pixel is not its distance from the ring center times the scale."""
    scene = build_scene(
        _frame(
            saturn_uv=(2500.0, 6100.0),
            pinhole_uv=(-30000.0, -20000.0),
            radius_in_frame_km=(74000.0, 110000.0),
        )
    )
    line = scene_line(scene)
    along = 3500.0
    assert line.radius_of_s(along) != pytest.approx(along * line.km_per_px, rel=1e-3)


def test_scene_line_keeps_one_ansa() -> None:
    """The side of the line that is asked for is the half at its sign of the coordinate."""
    scene = build_scene(
        _frame(
            saturn_uv=(2500.0, 6100.0),
            pinhole_uv=(500.0, 500.0),
            radius_in_frame_km=(74000.0, 110000.0),
        )
    )
    whole = scene_line(scene).s_range
    positive = scene_line(scene, ansa_side=1.0).s_range
    negative = scene_line(scene, ansa_side=-1.0).s_range
    assert whole[0] < 0.0 < whole[1]
    assert positive == (0.0, whole[1])
    assert negative == (whole[0], 0.0)


def _fake_oops(monkeypatch: pytest.MonkeyPatch, rotation: NDArrayFloatType) -> None:
    """Replace the camera frame's rotation to J2000 with a given matrix."""
    transform = SimpleNamespace(matrix=SimpleNamespace(vals=rotation))
    frame = SimpleNamespace(
        wrt=lambda _name: SimpleNamespace(transform_at_time=lambda _time: transform)
    )
    monkeypatch.setattr(
        edge_on, 'oops', SimpleNamespace(Frame=SimpleNamespace(as_frame=lambda _name: frame))
    )


def _fake_obs() -> Any:
    """Return an observation with a 1000-pixel frame whose pixels are 1e-5 radian."""
    return SimpleNamespace(
        data=np.zeros((1000, 1000)),
        frame='CASSINI_ISS_NAC',
        midtime=0.0,
        fov=SimpleNamespace(
            uv_scale=SimpleNamespace(vals=np.array([1e-5, 2e-5])),
            xy_from_uv=lambda _uv: SimpleNamespace(vals=np.array([0.001, -0.002])),
        ),
    )


def test_pinhole_uv_is_the_tangent_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direction 0.3 off the axis lies 30000 pixels from it, as a tangent and not an angle."""
    _fake_oops(monkeypatch, np.eye(3))
    u, v = pinhole_uv(_fake_obs(), np.array([0.3, -0.2, 1.0]))
    assert u == pytest.approx(500.0 + (0.3 - 0.001) / 1e-5)
    assert v == pytest.approx(500.0 + (-0.2 + 0.002) / 2e-5)


def test_pinhole_uv_follows_the_camera_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The J2000 direction is rotated into the camera frame before it is projected."""
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    _fake_oops(monkeypatch, turn)
    u, _v = pinhole_uv(_fake_obs(), np.array([0.0, 0.1, 1.0]))
    assert u == pytest.approx(500.0 + (0.1 - 0.001) / 1e-5)


def test_the_twins_node_angle_comes_from_the_pinhole_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The line of nodes is measured where the twin places Saturn, not by the distorted camera."""
    _fake_oops(monkeypatch, np.eye(3))
    obs = _fake_obs()

    def distorted(_ra: float, _dec: float) -> Any:
        """Stand in for a distortion model that is not valid so far from the frame."""
        raise AssertionError('the distorted projection must not be used')

    obs.uv_from_ra_and_dec = distorted
    observer_unit = np.array([0.0, 0.0, -1.0])
    pole = np.array([0.0, 1.0, 0.0])
    assert edge_on._line_of_nodes_deg(obs, observer_unit, pole) == pytest.approx(180.0)


def test_build_scene_draws_the_f_ring_dusty() -> None:
    """The F ring is a dusty feature."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)))
    assert _features(scene)['F_RING']['dusty'] is True


def test_build_scene_gives_the_f_ring_its_published_thickness() -> None:
    """The F ring has the height of Poulet et al. (2000), 21 km."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)))
    assert _features(scene)['F_RING']['thickness_km'] == F_RING_THICKNESS_KM == 21.0


def test_build_scene_leaves_the_a_ring_thin_and_not_dusty() -> None:
    """A ring other than the F ring leaves out both the thickness and the dust."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)))
    assert {'thickness_km', 'dusty'} & set(_features(scene)['A_RING']) == set()


def test_measure_frame_keeps_the_real_numbers_when_the_sim_line_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rendered frame without a ridge is recorded with a status and the real peak only."""
    rng = np.random.default_rng(3)
    v, _u = np.mgrid[0:1024, 0:1024].astype(float)
    real_image = _BACKGROUND + _gaussian(v - 500.0) + rng.normal(0.0, 1e-4, (1024, 1024))
    line = LineGeometry(
        center_uv=(500.5, 500.5),
        direction_uv=(1.0, 0.0),
        s_range=(0.0, 1023.0),
        radius_of_s=lambda s: 125000.0 + s,
        km_per_px=24.0,
    )
    frame = dataclasses.replace(
        _frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)),
        image=real_image,
        line=line,
    )
    monkeypatch.setattr(edge_on, 'read_real_frame', lambda frame_id: frame)
    monkeypatch.setattr(edge_on, 'render_scene', lambda scene: (np.zeros((1024, 1024)), {}))
    record = measure_frame('N1517574799_1')
    assert record['status'] == 'no usable profile in the simulated line'
    assert record['real']['peak'] == pytest.approx(_PEAK, rel=0.02)
    assert record['sim'] is None
    assert record['sim_over_real'] is None
    assert record['geometry']['phase_deg'] == pytest.approx(112.8)


def _ridge_frame() -> RealFrame:
    """Return a real frame whose line is a bright horizontal ridge over a flat background."""
    v, _u = np.mgrid[0:1024, 0:1024].astype(float)
    line = LineGeometry(
        center_uv=(500.5, 500.5),
        direction_uv=(1.0, 0.0),
        s_range=(0.0, 1023.0),
        radius_of_s=lambda s: 125000.0 + s,
        km_per_px=24.0,
    )
    return dataclasses.replace(
        _frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(120000.0, 141000.0)),
        image=_BACKGROUND + _gaussian(v - 500.0),
        line=line,
    )


def test_the_real_summary_takes_the_radial_intervals_of_the_sim_summary() -> None:
    """A real frame summarized like a shorter simulated line uses only the shared bins."""
    frame = _ridge_frame()
    full = summarize_real_frame(frame)
    bins = measure_line(frame.image, frame.line)
    half = summarize_bins(bins[: len(bins) // 2])
    shared = summarize_real_frame(frame, like=half)
    assert shared.n_used == half.n_used
    assert shared.n_used < full.n_used


def test_measure_frame_matches_the_real_bins_to_the_simulated_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real median covers the bins of the simulated line, not the real frame's others."""
    frame = _ridge_frame()
    half_image = frame.image.copy()
    half_image[:, 800:] = _BACKGROUND
    monkeypatch.setattr(edge_on, 'read_real_frame', lambda frame_id: frame)
    monkeypatch.setattr(edge_on, 'render_resolved', lambda scene, line=None: (half_image, 1.0))
    monkeypatch.setattr(edge_on, 'scene_line', lambda scene, *, ansa_side: frame.line)
    record = measure_frame('N1517574799_1')
    assert record['real']['n_used'] == record['sim']['n_used']


def test_measure_frame_keeps_the_simulated_bins_on_the_main_rings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated bin inside the main rings' inner edge is out of the medians, as a real one is.

    The real frame holds no ridge, so the simulated line is not matched to real bins.  It
    starts at 73000 km, and its bins before 74500 km are not ring profiles.
    """
    ridge = _ridge_frame()
    line = dataclasses.replace(ridge.line, radius_of_s=lambda s: 73000.0 + 5.0 * s)
    frame = dataclasses.replace(ridge, image=np.full_like(ridge.image, _BACKGROUND), line=line)
    monkeypatch.setattr(edge_on, 'read_real_frame', lambda frame_id: frame)
    monkeypatch.setattr(edge_on, 'render_resolved', lambda scene, line=None: (ridge.image, 1.0))
    monkeypatch.setattr(edge_on, 'scene_line', lambda scene, *, ansa_side: line)
    record = measure_frame('N1517574799_1')
    assert record['sim']['radius_range_km'][0] >= main_ring_extent_km()[0]


def test_measure_frame_keeps_the_real_numbers_when_the_sim_clips_at_every_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame whose line clips at every exposure is recorded, not raised."""

    def clipped(scene: dict[str, Any], line: Any = None) -> Any:
        """Raise as the exposure search does when every exposure clips."""
        raise NoUsableProfileError('the line clips at every exposure that was tried')

    frame = _ridge_frame()
    monkeypatch.setattr(edge_on, 'read_real_frame', lambda frame_id: frame)
    monkeypatch.setattr(edge_on, 'render_resolved', clipped)
    record = measure_frame('N1517574799_1')
    assert record['status'] == 'no usable profile in the simulated line'
    assert record['real']['peak'] == pytest.approx(_PEAK, rel=0.02)
    assert record['sim_over_real'] is None


def test_an_unresolved_line_has_no_peak_whatever_else_the_image_holds() -> None:
    """A line at the sky floor has a brightest value of 0, not the planet's."""
    image, geometry = _ridge_image(0.0)
    image[:] = _BACKGROUND
    image[:20, :20] = 100.0
    assert edge_on._line_top(image, geometry) == 0.0


def _quantizing_render(true_line: float, count_step_at_unit_exposure: float, clip_if: float) -> Any:
    """Return a stand-in for the renderer that quantizes and clips like the detector."""

    def render(scene: dict[str, Any]) -> tuple[NDArrayFloatType, dict[str, Any]]:
        """Return the quantized and clipped image of the scene, without metadata."""
        step = count_step_at_unit_exposure / float(scene['exposure_sec'])
        image = true_line * np.linspace(0.5, 1.0, 256).reshape(16, 16)
        image = np.rint(image / step) * step
        image = np.minimum(image, clip_if / float(scene['exposure_sec']))
        return image, {}

    return render


def _install_quantizer(
    patch: pytest.MonkeyPatch, true_line: float, count_step_at_unit_exposure: float, clip_if: float
) -> None:
    """Replace the renderer and the count step with those of a quantizing detector."""
    patch.setattr(
        edge_on,
        'render_scene',
        _quantizing_render(true_line, count_step_at_unit_exposure, clip_if),
    )
    patch.setattr(
        edge_on,
        '_count_step',
        lambda scene, line: count_step_at_unit_exposure / float(scene['exposure_sec']),
    )


def test_render_resolved_recovers_a_line_below_one_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """A line of half a count at the frame's exposure is measured at a longer exposure."""
    _install_quantizer(monkeypatch, 0.004, 0.0085, 1e9)
    true_peak = 0.004
    image, scale = render_resolved({'exposure_sec': 1.0})
    assert scale == 4096.0
    assert float(image.max()) == pytest.approx(true_peak, rel=1e-3)


def test_render_resolved_does_not_read_one_count_of_rounding_as_clipping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line of 0.76 counts that rounds up to one is not clipped at the next exposure."""
    _install_quantizer(monkeypatch, 0.0065, 0.0085, 1e9)
    image, scale = render_resolved({'exposure_sec': 1.0})
    assert scale == 4096.0
    assert float(image.max()) == pytest.approx(0.0065, rel=1e-3)


def test_the_brightness_of_a_line_is_not_the_brightness_of_a_disc_beside_it() -> None:
    """A disc far brighter than the line does not set the line's brightest value."""
    image, geometry = _ridge_image(0.0)
    line_top = edge_on._line_top(image, geometry)
    image[:20, :20] = 100.0
    assert float(image.max()) == 100.0
    assert edge_on._line_top(image, geometry) == pytest.approx(line_top)


def test_the_brightness_of_a_line_leaves_out_the_bins_inside_the_main_rings_radii() -> None:
    """A bright bin at a radius inside the planet's disc does not set the line's brightness."""
    image, geometry = _ridge_image(0.0)
    on_rings = edge_on._line_top(image, geometry)
    image[:, 250:] += 100.0
    inside_disc = dataclasses.replace(
        geometry, radius_of_s=lambda s: 100000.0 if s < 150.0 else 50000.0
    )
    assert edge_on._line_top(image, inside_disc) == pytest.approx(on_rings)


def test_render_resolved_steps_down_from_a_clipped_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line that clips at a long exposure is rendered at the longest one that does not."""
    _install_quantizer(monkeypatch, 0.5, 1e-6, 100.0)
    _image, scale = render_resolved({'exposure_sec': 1.0})
    assert scale == 64.0


def test_render_resolved_shortens_the_exposure_of_a_line_that_clips_at_its_own() -> None:
    """A line that the frame's own exposure clips is rendered at a shorter one."""
    with pytest.MonkeyPatch.context() as patch:
        _install_quantizer(patch, 0.5, 1e-6, 0.3)
        image, scale = render_resolved({'exposure_sec': 1.0})
    assert scale == 0.125
    assert float(image.max()) == pytest.approx(0.5, rel=1e-3)


def test_render_resolved_keeps_the_own_exposure_of_a_line_that_does_not_clip() -> None:
    """A line that clips only at a longer exposure stays at the frame's own."""
    with pytest.MonkeyPatch.context() as patch:
        _install_quantizer(patch, 0.5, 1e-6, 0.6)
        _image, scale = render_resolved({'exposure_sec': 1.0})
    assert scale == 1.0


def test_render_resolved_reports_a_line_that_clips_at_every_exposure() -> None:
    """A line that no tried exposure resolves is reported, not returned clipped."""
    with pytest.MonkeyPatch.context() as patch:
        _install_quantizer(patch, 0.5, 1e-9, 1e-4)
        with pytest.raises(NoUsableProfileError, match='clips at every exposure'):
            render_resolved({'exposure_sec': 1.0})


def test_a_bin_of_unknown_radius_is_removed_by_the_radius_range() -> None:
    """A bin whose radius is NaN lies outside every radius range, so the range removes it."""
    with pytest.raises(NoUsableProfileError, match='no bin of the line'):
        summarize_bins([_bin(math.nan, 0.9)], radius_range_km=main_ring_extent_km())


def test_the_count_step_is_one_count_at_the_calibration_of_the_line() -> None:
    """A camera with a shutter offset has the count of its longest-offset column."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    dp = resolve_render_settings(parse_scene(scene)).detector
    offset = dp.shutter_offset_sec(int(scene['size_u']))
    assert offset is not None
    expected = 1.0 / (
        dp.calibration_scale_dn_per_s_per_if * (float(scene['exposure_sec']) - float(offset.max()))
    )
    assert edge_on._count_step(scene, None) == pytest.approx(expected, rel=1e-12)


def test_the_count_step_is_not_the_calibration_without_the_offset() -> None:
    """The offset shortens the collecting time, so a count is more than 1 / (scale * exposure)."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    dp = resolve_render_settings(parse_scene(scene)).detector
    without_offset = 1.0 / (dp.calibration_scale_dn_per_s_per_if * float(scene['exposure_sec']))
    assert edge_on._count_step(scene, None) > without_offset


def test_the_count_step_covers_the_columns_that_the_profile_samples_beside_the_line() -> None:
    """A vertical line's count is that of the columns within the profile's wings of it."""
    scene = build_scene(_frame(saturn_uv=(2500.0, 6100.0), radius_in_frame_km=(74000.0, 110000.0)))
    dp = resolve_render_settings(parse_scene(scene)).detector
    offset = dp.shutter_offset_sec(int(scene['size_u']))
    assert offset is not None
    column = 500
    line = LineGeometry(
        center_uv=(column + 0.5, 500.0),
        direction_uv=(0.0, 1.0),
        s_range=(0.0, 1023.0),
        radius_of_s=lambda s: math.nan,
        km_per_px=24.0,
    )
    reach = WING_PX + 1
    peak_reach = PEAK_WINDOW_PX + 1
    wide = float(offset[column - reach : column + reach + 1].max())
    peak = float(offset[column - peak_reach : column + peak_reach + 1].max())
    assert wide > peak
    expected = 1.0 / (dp.calibration_scale_dn_per_s_per_if * (float(scene['exposure_sec']) - wide))
    assert edge_on._count_step(scene, line) == pytest.approx(expected, rel=1e-12)
