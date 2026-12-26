"""Ring azimuthal clutter and embedded moonlets: truth-side structure.

The azimuthal block (brightness modulation, planet-shadow wedge, seeded
spokes) scales the emitted intensity and leaves tau -- and so the
transmission screen -- untouched; moonlets are opaque discs at the ring's
depth that emit, extinguish the background, and composite even inside an
empty gap; propellers disturb the local tau.  Spokes draw from the
'scene_radiance/ring_system/spokes' stream, so a scene re-renders
bit-identically and reseeds with the scene seed.
"""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    render_ring_mapping,
    ring_frame_scene,
    ring_system_block,
    star_entry,
    typed_ring_feature,
)

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.rings.placement import feature_structure
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.scene.declare import set_mapping
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.ring_drawn import drawn_orbit
from spindoctor.sim.scene.truth_ring import drawn_ring_system
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.ring import RingKink, RingOrbit, compute_orbit_radii, ring_orbit

_SIZE = 96
_CENTER = 48.5


def _sheet(tau: float = 1.0) -> dict[str, Any]:
    """A broad face-on sheet covering radii 5..40."""
    return {'kind': 'ringlet', 'tau': tau, 'width_km': 35.0, 'orbit': {'a_km': 5.0}}


def _render(system_extra: dict[str, Any], *, spokes_seed: int = 0) -> RingSystemMaps:
    system = ring_system_block(_CENTER, _CENTER, [_sheet()])
    system.update(system_extra)
    return render_ring_mapping(
        (_SIZE, _SIZE),
        system,
        center_v=_CENTER,
        center_u=_CENTER,
        node_deg=0.0,
        spokes_seed=spokes_seed,
    )


# Face-on with node = 0: lam = atan2(y, x) with x = du and y = -dv, so the
# +u axis is lam = 0 and the -v axis is lam = 90 degrees.
_PIXEL_LAM_0 = (48, 68)  # 20 px along +u
_PIXEL_LAM_90 = (28, 48)  # 20 px along -v


def test_modulation_scales_intensity_by_the_cosine() -> None:
    """1 + amplitude * cos(m * (lam - phase)) at two probe longitudes."""
    base = _render({})
    modulated = _render(
        {
            'azimuthal': {
                'modulation': {'amplitude': 0.25, 'm': 2, 'brightness_peak_longitude_deg': 0.0}
            }
        }
    )
    # m = 2, phase 0: factor 1.25 at lam = 0, 0.75 at lam = 90.
    assert modulated.intensity[_PIXEL_LAM_0] == pytest.approx(
        1.25 * base.intensity[_PIXEL_LAM_0], rel=1e-12
    )
    assert modulated.intensity[_PIXEL_LAM_90] == pytest.approx(
        0.75 * base.intensity[_PIXEL_LAM_90], rel=1e-12
    )


def _spoked(seed: int) -> RingSystemMaps:
    return _render(
        {
            'azimuthal': {
                'spokes': {
                    'count': 5,
                    'r_inner_km': 10.0,
                    'r_outer_km': 35.0,
                    'contrast': -0.6,
                    'width_deg': 15.0,
                }
            }
        },
        spokes_seed=seed,
    )


def test_spokes_darken_the_sheet_inside_their_band() -> None:
    """Dark spokes lower intensity somewhere in the radial band."""
    base = _render({})
    spoked = _spoked(7)
    assert bool((spoked.intensity < base.intensity - 1e-9).any())
    np.testing.assert_array_equal(spoked.transmission, base.transmission)


def test_spokes_are_deterministic_per_seed() -> None:
    """The same seed renders the same spoke field bit for bit."""
    np.testing.assert_array_equal(_spoked(7).intensity, _spoked(7).intensity)


def test_spokes_reseed_with_the_stream_seed() -> None:
    """A different stream seed draws a different spoke field."""
    assert bool((_spoked(7).intensity != _spoked(8).intensity).any())


def test_spoke_field_respects_its_radial_band() -> None:
    """Outside r_inner_km..r_outer_km the sheet is untouched."""
    base = _render({})
    spoked = _render(
        {
            'azimuthal': {
                'spokes': {
                    'count': 8,
                    'r_inner_km': 20.0,
                    'r_outer_km': 30.0,
                    'contrast': -0.9,
                    'width_deg': 30.0,
                }
            }
        },
        spokes_seed=3,
    )
    # 8 px along +u sits at ring radius 8, well inside r_inner_km.
    assert spoked.intensity[48, 56] == pytest.approx(base.intensity[48, 56], rel=1e-12)


def test_moonlet_disc_emits_and_occults() -> None:
    """The disc replaces ring emission with its own and zeroes the screen."""
    moonlet = {'a_km': 20.0, 'lam_deg': 0.0, 'radius_km': 2.0, 'amplitude': 0.9}
    maps = _render({'moonlets': [moonlet]})
    assert maps.intensity[_PIXEL_LAM_0] == pytest.approx(0.9, rel=1e-12)
    assert maps.transmission[_PIXEL_LAM_0] == 0.0
    assert bool(maps.mask[_PIXEL_LAM_0])


def test_moonlet_in_an_empty_gap_still_composites() -> None:
    """A moonlet with no tau under it joins the mask (it must composite)."""
    moonlet = {'a_km': 20.0, 'lam_deg': 0.0, 'radius_km': 2.0, 'amplitude': 0.9}
    maps = _render({'features': [], 'moonlets': [moonlet]})
    assert bool(maps.mask[_PIXEL_LAM_0])
    assert maps.intensity[_PIXEL_LAM_0] == pytest.approx(0.9, rel=1e-12)
    # Away from the disc nothing renders.
    assert not bool(maps.mask[_PIXEL_LAM_90])


def test_moonlet_extinguishes_a_background_star() -> None:
    """Through the full render path, a star behind the disc vanishes.

    The scene renders with and without the star; a dark (amplitude 0)
    moonlet disc in front leaves the two images identical -- the star's
    flux never reaches the detector.
    """

    def _scene(stars: list[dict[str, Any]]) -> dict[str, Any]:
        return validate_sim_params(
            ring_frame_scene(
                size=_SIZE,
                seed=3,
                stars=stars,
                ring_system=ring_system_block(
                    _CENTER,
                    _CENTER,
                    [],
                    moonlets=[{'a_km': 20.0, 'lam_deg': 0.0, 'radius_km': 3.0, 'amplitude': 0.0}],
                ),
            )
        )

    with_star, _m0 = render_scene(_scene([star_entry(48.5, 68.5, 6.0)]))
    without_star, _m1 = render_scene(_scene([]))
    np.testing.assert_array_equal(with_star, without_star)


def test_propeller_carves_local_tau_dips() -> None:
    """Negative contrast opens partial gaps straddling the moonlet."""
    moonlet = {
        'a_km': 20.0,
        'lam_deg': 90.0,
        'radius_km': 1.0,
        'amplitude': 0.2,
        'propeller': {'length_deg': 30.0, 'width_km': 3.0, 'contrast': -0.9},
    }
    base = _render({})
    with_prop = _render({'moonlets': [moonlet]})
    # Lobe centers: (a + 3 px, lam + 15 deg) and (a - 3 px, lam - 15 deg).
    lobe1_v = 48 - round(23.0 * math.sin(math.radians(105.0)))
    lobe1_u = 48 + round(23.0 * math.cos(math.radians(105.0)))
    assert with_prop.transmission[lobe1_v, lobe1_u] > base.transmission[lobe1_v, lobe1_u]
    # Far from the propeller the sheet's tau is untouched.
    assert with_prop.transmission[_PIXEL_LAM_0] == pytest.approx(
        base.transmission[_PIXEL_LAM_0], rel=1e-9
    )


def test_full_scene_with_spokes_renders_deterministically() -> None:
    """Two renders of a spoked scene are bit-identical (seeded stream)."""
    scene = validate_sim_params(
        ring_frame_scene(
            size=_SIZE,
            seed=11,
            ring_system=ring_system_block(
                _CENTER,
                _CENTER,
                [_sheet()],
                azimuthal={
                    'spokes': {
                        'count': 4,
                        'r_inner_km': 10.0,
                        'r_outer_km': 35.0,
                        'contrast': -0.5,
                        'width_deg': 12.0,
                    }
                },
            ),
        )
    )
    img_a, _m0 = render_scene(scene)
    img_b, _m1 = render_scene(scene)
    np.testing.assert_array_equal(img_a, img_b)


# ---------------------------------------------------------------------------
# Structure around a single feature: arcs, clumps, kinks, and its own brightness
# ---------------------------------------------------------------------------


def _probe(lam_deg: float, radius: float = 20.0) -> tuple[int, int]:
    """The pixel at ring-plane longitude ``lam_deg`` and ``radius``, face-on."""
    return (
        48 - round(radius * math.sin(math.radians(lam_deg))),
        48 + round(radius * math.cos(math.radians(lam_deg))),
    )


def _feature(kind: str = 'ringlet', **extra: Any) -> dict[str, Any]:
    """A feature that covers ring-plane radii 15 to 25, so radius 20 is inside it."""
    feature: dict[str, Any] = {
        'kind': kind,
        'tau': 1.0,
        'orbit': {'a_km': 15.0},
        'width_km': 10.0,
    }
    feature.update(extra)
    return feature


def _render_features(features: list[dict[str, Any]]) -> RingSystemMaps:
    """Render ``features`` face-on in the 96-pixel frame."""
    return render_ring_mapping(
        (_SIZE, _SIZE),
        ring_system_block(_CENTER, _CENTER, features),
        center_v=_CENTER,
        center_u=_CENTER,
        node_deg=0.0,
    )


def _with_structure(structure: dict[str, Any], kind: str = 'ringlet') -> RingSystemMaps:
    """Render one feature of ``kind`` with ``structure``."""
    return _render_features([_feature(kind, structure=structure)])


_ARC = {'lon_start_deg': 20.0, 'lon_end_deg': 100.0}


def test_an_arc_draws_no_material_before_its_start() -> None:
    """A pixel just before the arc's start has zero optical depth."""
    assert not bool(_with_structure(_ARC).mask[_probe(5.0)])


def test_an_arc_draws_no_material_after_its_end() -> None:
    """A pixel just after the arc's end has zero optical depth."""
    assert not bool(_with_structure(_ARC).mask[_probe(115.0)])


def test_an_arc_draws_no_material_on_the_far_side_of_the_ring() -> None:
    """A pixel opposite the arc has full transmission."""
    assert _with_structure(_ARC).transmission[_probe(250.0)] == 1.0


def test_an_arc_draws_the_feature_inside_its_range() -> None:
    """Inside the arc the feature is the same as one without a structure."""
    plain = _render_features([_feature()])
    arc = _with_structure(_ARC)
    assert arc.intensity[_probe(60.0)] == plain.intensity[_probe(60.0)]


def test_an_arc_wraps_through_360_degrees() -> None:
    """An arc from 300 to 60 degrees holds the pixel at 0 degrees."""
    wrapped = _with_structure({'lon_start_deg': 300.0, 'lon_end_deg': 60.0})
    assert bool(wrapped.mask[_probe(0.0)])


def test_a_wrapped_arc_draws_no_material_opposite_its_middle() -> None:
    """An arc from 300 to 60 degrees leaves the pixel at 180 degrees empty."""
    wrapped = _with_structure({'lon_start_deg': 300.0, 'lon_end_deg': 60.0})
    assert not bool(wrapped.mask[_probe(180.0)])


def test_an_arc_taper_thins_the_optical_depth_inside_the_arc() -> None:
    """Inside a taper the arc lets more light through than at its full depth."""
    tapered = _with_structure({**_ARC, 'lon_taper_deg': 40.0})
    assert tapered.transmission[_probe(30.0)] > tapered.transmission[_probe(60.0)]


def test_an_arc_taper_leaves_the_middle_at_full_depth() -> None:
    """The middle of a tapered arc is the feature drawn without structure."""
    plain = _render_features([_feature()])
    tapered = _with_structure({**_ARC, 'lon_taper_deg': 20.0})
    assert tapered.transmission[_probe(60.0)] == plain.transmission[_probe(60.0)]


def test_a_gap_with_an_arc_cuts_the_sheet_only_inside_the_arc() -> None:
    """A gap on a sheet empties the arc and leaves the rest of the sheet."""
    sheet = _feature(width_km=30.0, orbit={'a_km': 8.0})
    gap = _feature('gap', structure=_ARC)
    maps = _render_features([sheet, gap])
    assert bool(maps.mask[_probe(250.0)])


def test_a_gap_with_an_arc_empties_the_sheet_inside_the_arc() -> None:
    """A gap on a sheet with a gap arc has full transmission in the arc."""
    sheet = _feature(width_km=30.0, orbit={'a_km': 8.0})
    gap = _feature('gap', structure=_ARC)
    assert _render_features([sheet, gap]).transmission[_probe(60.0)] == 1.0


def test_an_envelope_with_an_arc_draws_nothing_outside_the_arc() -> None:
    """A smooth envelope with an arc has zero optical depth outside it."""
    envelope = _feature('envelope', fwhm_km=8.0, orbit={'a_km': 20.0}, structure=_ARC)
    del envelope['width_km']
    assert not bool(_render_features([envelope]).mask[_probe(250.0)])


def _clump_pair() -> tuple[RingSystemMaps, RingSystemMaps]:
    """The feature drawn without structure and with one clump at 90 degrees."""
    clump = {'lam_deg': 90.0, 'fwhm_deg': 20.0, 'tau_gain': 1.0}
    return _render_features([_feature()]), _with_structure({'clumps': [clump]})


def test_a_clump_raises_the_optical_depth_at_its_longitude() -> None:
    """The pixel at the clump's longitude is more opaque than without the clump."""
    plain, clumped = _clump_pair()
    assert clumped.transmission[_probe(90.0)] < plain.transmission[_probe(90.0)]


def test_a_clump_leaves_the_intensity_far_from_it_unchanged() -> None:
    """Far from the clump, the intensity is bit for bit the plain feature's."""
    plain, clumped = _clump_pair()
    assert clumped.intensity[_probe(270.0)] == plain.intensity[_probe(270.0)]


def test_a_clump_leaves_the_transmission_far_from_it_unchanged() -> None:
    """Far from the clump, the transmission is bit for bit the plain feature's."""
    plain, clumped = _clump_pair()
    assert clumped.transmission[_probe(270.0)] == plain.transmission[_probe(270.0)]


def test_a_clump_changes_nothing_beyond_its_reach() -> None:
    """A clump 20 degrees wide matches the plain feature over 90 degrees from its center."""
    plain, clumped = _clump_pair()
    far = np.array([_probe(lam) for lam in range(190, 350, 10)])
    assert np.array_equal(
        clumped.transmission[far[:, 0], far[:, 1]], plain.transmission[far[:, 0], far[:, 1]]
    )


def test_a_negative_clump_gain_thins_the_feature_at_its_longitude() -> None:
    """A gain of -1 empties the clump's center."""
    clump = {'lam_deg': 90.0, 'fwhm_deg': 20.0, 'tau_gain': -1.0}
    assert _with_structure({'clumps': [clump]}).transmission[_probe(90.0)] > 0.99


def test_a_kink_moves_the_radius_at_its_longitude_by_its_amplitude() -> None:
    """The orbit radius at the kink's center grows by the kink's amplitude."""
    base = RingOrbit(a=20.0, ae=0.0, long_peri=0.0, rate_peri=0.0)
    kinked = replace(base, kinks=(RingKink(lam=math.pi / 2.0, sigma=0.2, amp=3.0),))
    lam = np.array([math.pi / 2.0])
    moved = compute_orbit_radii(lam, kinked, epoch=0.0, time=0.0)
    assert moved[0] == pytest.approx(23.0, rel=1e-12)


def test_a_kink_moves_the_radius_nowhere_far_from_it() -> None:
    """Far from a kink the orbit radius is the unkinked radius, to the last bit."""
    base = RingOrbit(a=20.0, ae=0.0, long_peri=0.0, rate_peri=0.0)
    kinked = replace(base, kinks=(RingKink(lam=math.pi / 2.0, sigma=0.05, amp=3.0),))
    lam = np.array([math.pi + 0.5, 3.0 * math.pi / 2.0])
    far = compute_orbit_radii(lam, kinked, epoch=0.0, time=0.0)
    assert bool(np.all(far == 20.0))


def _narrow_pair(kink: dict[str, Any]) -> tuple[RingSystemMaps, RingSystemMaps]:
    """A band from 20 to 24 drawn without structure and with ``kink``."""
    band = _feature(width_km=4.0, orbit={'a_km': 20.0})
    kinked = {**band, 'structure': {'kinks': [kink]}}
    return _render_features([band]), _render_features([kinked])


def test_a_kink_moves_the_drawn_band_at_its_longitude() -> None:
    """A kink of 3 px at 90 degrees empties the pixel at radius 21 there."""
    plain, kinked = _narrow_pair({'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': 3.0})
    assert bool(plain.mask[_probe(90.0, 21.0)])
    assert not bool(kinked.mask[_probe(90.0, 21.0)])


def test_a_kink_moves_the_band_outer_edge_too() -> None:
    """The same kink fills the pixel at radius 26, outside the plain band."""
    plain, kinked = _narrow_pair({'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': 3.0})
    assert not bool(plain.mask[_probe(90.0, 26.0)])
    assert bool(kinked.mask[_probe(90.0, 26.0)])


def test_a_kink_leaves_the_band_unchanged_far_from_it() -> None:
    """Opposite the kink the intensity is bit for bit the plain band's."""
    plain, kinked = _narrow_pair({'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': 3.0})
    assert kinked.intensity[_probe(270.0, 21.0)] == plain.intensity[_probe(270.0, 21.0)]


def test_a_kink_in_km_is_scaled_by_the_ring_system() -> None:
    """A kink of 3000 km at 1000 km per pixel draws the same frame as a kink of 3 km at 1 km."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0}
    band = _feature(width_km=4000.0, orbit={'a_km': 20000.0})
    system = ring_system_block(
        _CENTER,
        _CENTER,
        [{**band, 'structure': {'kinks': [{**kink, 'amp_km': 3000.0}]}}],
        range_km=1.0e6,
    )
    maps = render_ring_mapping(
        (_SIZE, _SIZE),
        system,
        center_v=_CENTER,
        center_u=_CENTER,
        node_deg=0.0,
        km_per_pixel=1000.0,
    )
    _, in_pixels = _narrow_pair({**kink, 'amp_km': 3.0})
    assert not bool(maps.mask[_probe(90.0, 21.0)])
    assert bool(maps.mask[_probe(90.0, 26.0)])
    np.testing.assert_allclose(maps.intensity, in_pixels.intensity, rtol=1e-12, atol=0.0)


def _two_bands(structure: dict[str, Any]) -> tuple[RingSystemMaps, RingSystemMaps]:
    """Two bands, 12 to 18 and 24 to 30, with ``structure`` on the first only."""
    inner = _feature(width_km=6.0, orbit={'a_km': 12.0})
    outer = _feature(width_km=6.0, orbit={'a_km': 24.0})
    return (
        _render_features([inner, outer]),
        _render_features([{**inner, 'structure': structure}, outer]),
    )


_FEATURE_MODULATION = {
    'azimuthal': {'modulation': {'amplitude': 0.4, 'm': 1, 'brightness_peak_longitude_deg': 0.0}}
}
_FEATURE_SPOKES = {
    'azimuthal': {
        'spokes': {
            'count': 6,
            'r_inner_km': 10.0,
            'r_outer_km': 32.0,
            'contrast': -0.8,
            'width_deg': 40.0,
        }
    }
}


def test_a_feature_modulation_changes_the_brightness_of_its_feature() -> None:
    """A modulation on the inner band scales the inner band's light by its cosine."""
    plain, modulated = _two_bands(_FEATURE_MODULATION)
    assert modulated.intensity[_probe(0.0, 15.0)] == pytest.approx(
        1.4 * plain.intensity[_probe(0.0, 15.0)], rel=1e-12
    )


def test_a_feature_modulation_leaves_the_other_feature_unchanged() -> None:
    """A modulation on the inner band leaves the outer band's light bit for bit."""
    plain, modulated = _two_bands(_FEATURE_MODULATION)
    assert modulated.intensity[_probe(0.0, 27.0)] == plain.intensity[_probe(0.0, 27.0)]


def test_a_feature_modulation_leaves_the_transmission_unchanged() -> None:
    """A modulation scales the light, not the optical depth."""
    plain, modulated = _two_bands(_FEATURE_MODULATION)
    np.testing.assert_array_equal(modulated.transmission, plain.transmission)


def test_feature_spokes_change_the_brightness_of_their_feature() -> None:
    """Spokes on the inner band darken it somewhere."""
    plain, spoked = _two_bands(_FEATURE_SPOKES)
    assert bool((spoked.intensity < plain.intensity - 1e-9).any())


def test_feature_spokes_leave_the_other_feature_unchanged() -> None:
    """Spokes on the inner band leave the outer band identical to the plain render."""
    plain, spoked = _two_bands(_FEATURE_SPOKES)
    outside = np.array([[v, u] for v in range(_SIZE) for u in range(_SIZE)])
    radius = np.hypot(outside[:, 0] - 48.0, outside[:, 1] - 48.0)
    far = outside[radius > 21.0]
    assert np.array_equal(
        spoked.intensity[far[:, 0], far[:, 1]], plain.intensity[far[:, 0], far[:, 1]]
    )


def test_feature_spokes_leave_the_transmission_unchanged() -> None:
    """Spokes scale the light, not the optical depth."""
    plain, spoked = _two_bands(_FEATURE_SPOKES)
    np.testing.assert_array_equal(spoked.transmission, plain.transmission)


def test_two_features_draw_their_spokes_at_different_longitudes() -> None:
    """Each feature's spokes come from its own stream; swapping the two bands changes both."""
    inner = _feature(width_km=6.0, orbit={'a_km': 12.0}, structure=_FEATURE_SPOKES)
    outer = _feature(width_km=6.0, orbit={'a_km': 24.0}, structure=_FEATURE_SPOKES)
    first = _render_features([inner, outer])
    swapped = _render_features([outer, inner])
    row, col = np.indices(first.intensity.shape)
    radius = np.hypot(row - 48.0, col - 48.0)
    for low, high in ((12.0, 18.0), (24.0, 30.0)):
        band = (radius > low + 1.0) & (radius < high - 1.0)
        assert not np.array_equal(first.intensity[band], swapped.intensity[band])


def test_a_feature_without_spokes_renders_with_a_negative_spokes_seed() -> None:
    """A ringlet without spokes never derives a seed, so a spokes seed of -1 renders it."""
    system = ring_system_block(_CENTER, _CENTER, [_feature()])
    maps = render_ring_mapping(
        (_SIZE, _SIZE), system, center_v=_CENTER, center_u=_CENTER, node_deg=0.0, spokes_seed=-1
    )
    assert bool(maps.mask[_probe(0.0)])


def test_a_zero_tau_neighbor_leaves_a_features_spoke_brightness_unchanged() -> None:
    """A zero-tau ringlet whose edge cuts a pixel leaves the spokes' radial envelope in place."""
    spoked = _feature(
        width_km=6.0,
        orbit={'a_km': 20.0},
        structure={
            'azimuthal': {
                'spokes': {
                    'count': 3,
                    'r_inner_km': 22.0,
                    'r_outer_km': 23.0,
                    'contrast': -0.8,
                    'width_deg': 120.0,
                }
            }
        },
    )
    neighbor = _feature(tau=0.0, width_km=1.0, orbit={'a_km': 22.3})
    alone = _render_features([spoked])
    with_neighbor = _render_features([spoked, neighbor])
    np.testing.assert_allclose(with_neighbor.intensity, alone.intensity, rtol=1e-12, atol=0.0)


def test_appending_a_feature_keeps_the_spokes_of_the_features_before_it() -> None:
    """A spoked band draws the same pixels when a second band is appended after it."""
    inner = _feature(width_km=6.0, orbit={'a_km': 12.0}, structure=_FEATURE_SPOKES)
    outer = _feature(width_km=6.0, orbit={'a_km': 24.0})
    alone = _render_features([inner])
    appended = _render_features([inner, outer])
    row, col = np.indices(alone.intensity.shape)
    near = np.hypot(row - 48.0, col - 48.0) < 21.0
    assert np.array_equal(alone.intensity[near], appended.intensity[near])


def test_a_feature_modulation_works_on_an_edge() -> None:
    """An edge takes a brightness modulation, which scales its light."""
    edge = _feature('edge', side='in', orbit={'a_km': 30.0})
    del edge['width_km']
    plain = _render_features([edge])
    modulated = _render_features([{**edge, 'structure': _FEATURE_MODULATION}])
    assert modulated.intensity[_probe(0.0, 20.0)] == pytest.approx(
        1.4 * plain.intensity[_probe(0.0, 20.0)], rel=1e-12
    )


def test_a_kink_works_on_an_edge() -> None:
    """A kink moves an edge's radius at its longitude."""
    edge = _feature('edge', side='in', orbit={'a_km': 20.0})
    del edge['width_km']
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': 3.0}
    kinked = _render_features([{**edge, 'structure': {'kinks': [kink]}}])
    assert bool(kinked.mask[_probe(90.0, 22.0)])


def _kinked_envelope_pair() -> tuple[RingSystemMaps, RingSystemMaps]:
    """A Gaussian envelope centered at radius 20, plain and with a 4 px outward kink."""
    envelope = _feature('envelope', fwhm_km=3.0, orbit={'a_km': 20.0})
    del envelope['width_km']
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_km': 4.0}
    kinked = {**envelope, 'structure': {'kinks': [kink]}}
    return _render_features([envelope]), _render_features([kinked])


def test_a_kink_moves_an_envelope_center_off_its_radius() -> None:
    """The kinked envelope's center, radius 20 plain, has full transmission at 90 degrees."""
    plain, kinked = _kinked_envelope_pair()
    assert plain.transmission[_probe(90.0, 20.0)] < 0.5
    assert kinked.transmission[_probe(90.0, 20.0)] > 0.99


def test_a_kink_moves_an_envelope_center_to_the_displaced_radius() -> None:
    """The kinked envelope's center lies at radius 24 at 90 degrees."""
    plain, kinked = _kinked_envelope_pair()
    assert plain.transmission[_probe(90.0, 24.0)] > 0.99
    assert kinked.transmission[_probe(90.0, 24.0)] < 0.5


def test_a_kink_leaves_an_envelope_unchanged_far_from_it() -> None:
    """Opposite the kink the envelope's transmission is bit for bit the plain one's."""
    plain, kinked = _kinked_envelope_pair()
    assert kinked.transmission[_probe(270.0, 20.0)] == plain.transmission[_probe(270.0, 20.0)]


def _ramp(**extra: Any) -> dict[str, Any]:
    """An outward ramp whose optical depth rises from radius 15 to 25 and ends at 25."""
    ramp = _feature('ramp', side='out', width_km=10.0, **extra)
    return ramp


def test_a_ramp_arc_draws_no_material_outside_its_range() -> None:
    """A ramp with an arc has zero optical depth opposite the arc."""
    maps = _render_features([_ramp(structure=_ARC)])
    assert not bool(maps.mask[_probe(250.0, 24.0)])


def test_a_ramp_arc_draws_the_ramp_inside_its_range() -> None:
    """Inside the arc a ramp is the plain ramp, to the last bit."""
    plain = _render_features([_ramp()])
    arc = _render_features([_ramp(structure=_ARC)])
    assert arc.transmission[_probe(60.0, 20.0)] == plain.transmission[_probe(60.0, 20.0)]


def test_a_ramp_clump_scales_the_ramps_slope_at_its_longitude() -> None:
    """A clump on a ramp makes the ramp more opaque at the clump."""
    clump = {'lam_deg': 90.0, 'fwhm_deg': 20.0, 'tau_gain': 1.0}
    plain = _render_features([_ramp()])
    clumped = _render_features([_ramp(structure={'clumps': [clump]})])
    assert clumped.transmission[_probe(90.0, 22.0)] < plain.transmission[_probe(90.0, 22.0)]


def test_a_ramp_clump_leaves_the_ramp_unchanged_far_from_it() -> None:
    """Far from the clump the ramp's transmission is the plain ramp's."""
    clump = {'lam_deg': 90.0, 'fwhm_deg': 20.0, 'tau_gain': 1.0}
    plain = _render_features([_ramp()])
    clumped = _render_features([_ramp(structure={'clumps': [clump]})])
    assert clumped.transmission[_probe(270.0, 22.0)] == plain.transmission[_probe(270.0, 22.0)]


def test_a_ramp_feature_modulation_changes_only_the_ramps_brightness() -> None:
    """A modulation on a ramp scales its light and leaves its transmission alone."""
    plain = _render_features([_ramp()])
    modulated = _render_features([_ramp(structure=_FEATURE_MODULATION)])
    np.testing.assert_array_equal(modulated.transmission, plain.transmission)


def test_a_ramp_feature_modulation_scales_the_ramps_intensity() -> None:
    """At the modulation's peak the ramp's light is the factor times the plain ramp's."""
    plain = _render_features([_ramp()])
    modulated = _render_features([_ramp(structure=_FEATURE_MODULATION)])
    probe = _probe(0.0, 20.0)
    assert plain.intensity[probe] > 0.0
    assert modulated.intensity[probe] == pytest.approx(1.4 * plain.intensity[probe], rel=1e-12)


def test_a_ramp_feature_modulation_scales_the_ramps_cut_pixel() -> None:
    """At the ramp's inner boundary, a pixel integrated by cells takes the factor too."""
    plain = _render_features([_ramp()])
    modulated = _render_features([_ramp(structure=_FEATURE_MODULATION)])
    probe = _probe(0.0, 15.0)
    assert plain.intensity[probe] > 0.0
    assert modulated.intensity[probe] == pytest.approx(1.4 * plain.intensity[probe], rel=1e-3)


def test_an_empty_structure_renders_the_feature_it_decorates() -> None:
    """An empty structure draws the same maps as an omitted one."""
    plain = _render_features([_feature()])
    empty = _with_structure({})
    np.testing.assert_array_equal(empty.intensity, plain.intensity)


def test_the_frame_truth_records_a_features_planted_structure() -> None:
    """A feature's recorded truth holds every key set in its structure."""
    structure = {
        'lon_start_deg': 20.0,
        'lon_end_deg': 100.0,
        'clumps': [{'lam_deg': 60.0, 'fwhm_deg': 10.0, 'tau_gain': 0.5}],
    }
    scene = validate_sim_params(
        ring_frame_scene(
            size=_SIZE,
            seed=3,
            ring_system=ring_system_block(_CENTER, _CENTER, [_feature(structure=structure)]),
        )
    )
    _img, truth = render_scene(scene)
    assert truth['ring_features'][0]['structure'] == structure


# ---------------------------------------------------------------------------
# Drawn populations of clumps and kinks
# ---------------------------------------------------------------------------

_CLUMP_POPULATION: dict[str, Any] = {
    'count': 25,
    'fwhm_deg': [2.0, 6.0],
    'tau_gain': [-0.5, 2.0],
    'lon_range_deg': [300.0, 60.0],
}
_KINK_POPULATION: dict[str, Any] = {
    'count': 12,
    'fwhm_deg': [3.0, 9.0],
    'amp_km': [-2.0, 2.0],
}


def _drawn_features(features: list[dict[str, Any]], *, seed: int = 3) -> tuple[Any, ...]:
    """The features of the scene's ring system after its populations are drawn."""
    scene = parse_scene(
        ring_frame_scene(
            size=_SIZE, seed=seed, ring_system=ring_system_block(_CENTER, _CENTER, features)
        )
    )
    assert scene.ring_system is not None
    return drawn_ring_system(scene.ring_system, random_seed=seed).features or ()


def _populated(**extra: Any) -> dict[str, Any]:
    """A feature with both populations and whatever else ``extra`` sets in its structure."""
    structure = {
        'clump_population': _CLUMP_POPULATION,
        'kink_population': _KINK_POPULATION,
        **extra,
    }
    return _feature(structure=structure)


def test_a_scene_draws_the_same_population_each_time() -> None:
    """The same scene draws identical clumps and kinks on every call."""
    first = _drawn_features([_populated()])[0].structure
    second = _drawn_features([_populated()])[0].structure
    assert first.clumps == second.clumps
    assert first.kinks == second.kinks


def test_drawn_clumps_fall_in_their_ranges() -> None:
    """Each drawn clump has its longitude, width, and gain inside the population's ranges."""
    clumps = _drawn_features([_populated()])[0].structure.clumps
    assert len(clumps) == 25
    assert all((c.lam_deg - 300.0) % 360.0 <= 120.0 for c in clumps)
    assert all(2.0 <= c.fwhm_deg <= 6.0 for c in clumps)
    assert all(-0.5 <= c.tau_gain <= 2.0 for c in clumps)


def test_drawn_kinks_fall_in_their_ranges() -> None:
    """Each drawn kink has its width and amplitude inside the population's ranges."""
    kinks = _drawn_features([_populated()])[0].structure.kinks
    assert len(kinks) == 12
    assert all(3.0 <= k.fwhm_deg <= 9.0 for k in kinks)
    assert all(-2.0 <= k.amp_km <= 2.0 for k in kinks)


def test_drawn_entries_follow_the_listed_ones() -> None:
    """A feature with a listed clump and a population holds the listed clump first."""
    listed = {'lam_deg': 10.0, 'fwhm_deg': 5.0, 'tau_gain': 1.0}
    clumps = _drawn_features([_populated(clumps=[listed])])[0].structure.clumps
    assert len(clumps) == 26
    assert clumps[0].lam_deg == 10.0


def test_a_features_position_changes_its_draws() -> None:
    """The same feature one place later in the list draws other clumps."""
    first = _drawn_features([_populated()])[0].structure.clumps
    later = _drawn_features([_feature(), _populated()])[1].structure.clumps
    assert first != later


def test_the_scene_seed_changes_the_draws() -> None:
    """Another random_seed draws other clumps."""
    first = _drawn_features([_populated()], seed=3)[0].structure.clumps
    other = _drawn_features([_populated()], seed=4)[0].structure.clumps
    assert first != other


def test_adding_spokes_leaves_the_draws_as_they_are() -> None:
    """Spokes draw from their own stream, so the clumps and kinks do not move."""
    spokes = {
        'azimuthal': {
            'spokes': {
                'count': 2,
                'r_inner_km': 15.0,
                'r_outer_km': 25.0,
                'contrast': 0.4,
                'width_deg': 10.0,
            }
        }
    }
    plain = _drawn_features([_populated()])[0].structure
    spoked = _drawn_features([_populated(**spokes)])[0].structure
    assert spoked.clumps == plain.clumps
    assert spoked.kinks == plain.kinks


def test_the_renderer_refuses_a_ring_system_with_an_unresolved_population() -> None:
    """A direct render of a population that no draw resolved is refused, with the fix named."""
    feature = _feature(structure={'kink_population': _KINK_POPULATION})
    with pytest.raises(ValueError, match='call drawn_ring_system first'):
        _render_features([feature])


def test_a_longitude_range_start_beyond_360_draws_the_same_clumps_as_its_reduction() -> None:
    """A range of [660, 780] degrees draws the clumps of [300, 60] degrees."""
    population = {**_CLUMP_POPULATION, 'count': 6}
    big = {**population, 'lon_range_deg': [660.0, 780.0]}
    reduced = {**population, 'lon_range_deg': [300.0, 60.0]}
    drawn_big = _drawn_features([_feature(structure={'clump_population': big})])[0]
    drawn_reduced = _drawn_features([_feature(structure={'clump_population': reduced})])[0]
    assert drawn_big.structure.clumps == drawn_reduced.structure.clumps


def test_an_arc_start_beyond_360_degrees_is_the_reduced_start() -> None:
    """An arc from 380 to 100 degrees begins at 20 degrees, in radians."""
    feature = typed_ring_feature(_feature(structure={'lon_start_deg': 380.0, 'lon_end_deg': 100.0}))
    assert feature.structure is not None
    assert feature_structure(feature.structure).arc_start == math.radians(20.0)


def test_the_frame_truth_lists_every_drawn_entry() -> None:
    """The recorded structure lists every drawn clump and kink and drops the population keys."""
    scene = validate_sim_params(
        ring_frame_scene(
            size=_SIZE,
            seed=3,
            ring_system=ring_system_block(_CENTER, _CENTER, [_populated()]),
        )
    )
    _img, truth = render_scene(scene)
    recorded = truth['ring_features'][0]['structure']
    drawn = _drawn_features([_populated()])[0].structure
    assert recorded['clumps'] == [set_mapping(clump) for clump in drawn.clumps]
    assert recorded['kinks'] == [set_mapping(kink) for kink in drawn.kinks]
    assert len(recorded['clumps']) == 25
    assert len(recorded['kinks']) == 12
    assert 'clump_population' not in recorded
    assert 'kink_population' not in recorded


@pytest.mark.parametrize(
    ('key', 'bad', 'message'),
    [
        ('clump_population', {**_CLUMP_POPULATION, 'count': 0}, 'a positive integer'),
        ('clump_population', {**_CLUMP_POPULATION, 'fwhm_deg': [6.0, 2.0]}, 'smaller value first'),
        ('clump_population', {**_CLUMP_POPULATION, 'fwhm_deg': [0.0, 2.0]}, 'a positive number'),
        ('clump_population', {**_CLUMP_POPULATION, 'tau_gain': [-1.5, 2.0]}, 'tau_gain'),
        ('kink_population', {**_KINK_POPULATION, 'amp_km': [2.0, -2.0]}, 'smaller value first'),
        (
            'kink_population',
            {**_KINK_POPULATION, 'amp_km': [-1.0e308, 1.0e308]},
            'amp_km: gives the range .* too large to draw from',
        ),
        (
            'kink_population',
            {**_KINK_POPULATION, 'lon_range_deg': [0.0, -1.0e-15]},
            'lon_range_deg: gives a range of 360 degrees',
        ),
        (
            'clump_population',
            {**_CLUMP_POPULATION, 'lon_range_deg': [0.0, -1.0e-15]},
            'lon_range_deg: gives a range of 360 degrees',
        ),
    ],
)
def test_a_bad_population_is_refused(key: str, bad: dict[str, Any], message: str) -> None:
    """A count, range, or amplitude key that breaks its rule is refused with what to set."""
    scene = ring_frame_scene(
        size=_SIZE,
        seed=3,
        ring_system=ring_system_block(_CENTER, _CENTER, [_feature(structure={key: bad})]),
    )
    with pytest.raises(SimSceneValidationError, match=message):
        validate_sim_params(scene)


def test_drawn_kinks_that_reach_a_zero_radius_are_refused() -> None:
    """Forty kinks of -30 to -29 px across the ring put the orbit at a radius below 0."""
    population = {'count': 40, 'fwhm_deg': [30.0, 40.0], 'amp_km': [-30.0, -29.0]}
    scene = ring_frame_scene(
        size=_SIZE,
        seed=3,
        ring_system=ring_system_block(
            _CENTER, _CENTER, [_feature(structure={'kink_population': population})]
        ),
    )
    with pytest.raises(SimSceneValidationError, match='narrow its amplitude range'):
        validate_sim_params(scene)


def _validate_features(features: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a scene whose ring system holds ``features``, and return it."""
    return validate_sim_params(
        ring_frame_scene(
            size=_SIZE, seed=3, ring_system=ring_system_block(_CENTER, _CENTER, features)
        )
    )


def test_a_clump_longitude_is_reduced_before_it_becomes_radians() -> None:
    """A clump at 3.6e20 degrees is centered at the reduced longitude of 0 radians."""
    clump = {'lam_deg': 3.6e20, 'fwhm_deg': 20.0, 'tau_gain': 1.0}
    feature = typed_ring_feature(_feature(structure={'clumps': [clump]}))
    assert feature.structure is not None
    assert feature_structure(feature.structure).clumps[0].lam == 0.0


def test_a_kink_longitude_is_reduced_before_it_becomes_radians() -> None:
    """A kink at -1e308 degrees is centered at 64 degrees, in radians."""
    kink = {'lam_deg': -1.0e308, 'fwhm_deg': 1.0, 'amp_km': 1.0}
    feature = typed_ring_feature(_feature(structure={'kinks': [kink]}))
    orbit = drawn_orbit(ring_orbit(feature.orbit, km_per_pixel=1.0), feature, km_per_pixel=1.0)
    assert orbit.kinks[0].lam == math.radians(64.0)


def test_an_edge_wave_whose_radius_is_not_finite_is_refused() -> None:
    """A wavelength of 1e-308 px with a kink gives a radius that is not finite: refused."""
    wave = {'amp_km': 1.0, 'wavelength_km': 1.0e-308, 'edge_wave_damping_deg': 30.0}
    kink = {'lam_deg': 0.0, 'fwhm_deg': 10.0, 'amp_km': 1.0}
    feature = _feature(orbit={'a_km': 20.0, 'edge_wave': wave}, structure={'kinks': [kink]})
    with pytest.raises(SimSceneValidationError, match='not a finite number'):
        _validate_features([feature])


def test_a_kink_width_whose_spacing_underflows_is_accepted() -> None:
    """A kink of 1e-321 degrees validates: its sample count uses dimensionless spacing."""
    kink = {'lam_deg': 0.0, 'fwhm_deg': 1.0e-321, 'amp_km': 1.0}
    assert _validate_features([_feature(structure={'kinks': [kink]})])['random_seed'] == 3


def test_a_band_outer_orbit_that_reaches_a_zero_radius_is_refused() -> None:
    """A mode of 30 px on a 24 px outer orbit reaches -6 px, though the inner orbit stays at 20."""
    feature = {
        'kind': 'ringlet',
        'tau': 1.0,
        'orbit': {'a_km': 20.0},
        'outer_orbit': {'a_km': 24.0, 'modes': [{'m': 1, 'amp_km': 30.0, 'peri_deg': 0.0}]},
        'structure': {'kinks': [{'lam_deg': 0.0, 'fwhm_deg': 10.0, 'amp_km': 0.0}]},
    }
    with pytest.raises(SimSceneValidationError, match='radius of -6 km'):
        _validate_features([feature])


def test_a_zero_radius_from_a_population_alone_is_placed_on_the_population() -> None:
    """A radius error from only a kink population points at kink_population."""
    population = {'count': 40, 'fwhm_deg': [30.0, 40.0], 'amp_km': [-30.0, -29.0]}
    with pytest.raises(SimSceneValidationError, match=r'structure\.kink_population: moves'):
        _validate_features([_feature(structure={'kink_population': population})])


def test_a_zero_radius_from_a_listed_kink_alone_is_placed_on_the_kinks() -> None:
    """A radius error from only a listed kink points at kinks."""
    kink = {'lam_deg': 0.0, 'fwhm_deg': 30.0, 'amp_km': -30.0}
    with pytest.raises(SimSceneValidationError, match=r'structure\.kinks: moves'):
        _validate_features([_feature(structure={'kinks': [kink]})])
