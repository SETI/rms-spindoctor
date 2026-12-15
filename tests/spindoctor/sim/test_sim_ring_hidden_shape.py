"""Shapes of a ring feature that the frame draws and the catalog lacks.

A feature's ``orbit_error`` adds radial modes to its orbit and replaces its edge wave, and
its ``shape_error`` changes its optical depth, its band or Gaussian width, and its tabulated
profile.  The renderer draws all of it, and the navigator's view of the scene and the
catalog orbit hold none of it.  These tests pin what each key draws, which units it takes,
which drawn shapes are refused, and that a feature without the keys renders as before.
"""

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    render_ring_mapping,
    ring_frame_scene,
    ring_system_block,
    typed_ring_feature,
    typed_ring_system,
)

from spindoctor.schema import RuleError
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.ring_drawn import check_drawn_orbits, drawn_feature, drawn_orbit
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.ring import RingOrbit, ring_orbit

_SIZE = 96
_CENTER = 48.5
# The committed ring scene plants its orbit error on the second feature, the ENCKE gap.
_PLANTED = 1
_SCENES = Path(__file__).resolve().parents[2] / 'integration' / 'sim_scenes'


def _probe(lam_deg: float, radius: float) -> tuple[int, int]:
    """The pixel at ring-plane longitude ``lam_deg`` and ``radius``, face-on."""
    return (
        48 - round(radius * math.sin(math.radians(lam_deg))),
        48 + round(radius * math.cos(math.radians(lam_deg))),
    )


def _band(**extra: Any) -> dict[str, Any]:
    """A ringlet covering radii 20 to 24 face-on."""
    feature: dict[str, Any] = {
        'kind': 'ringlet',
        'tau': 1.0,
        'width_px': 4.0,
        'orbit': {'a_px': 20.0},
    }
    feature.update(extra)
    return feature


def _envelope(**extra: Any) -> dict[str, Any]:
    """A tabulated envelope centered on radius 20, from 16 to 24."""
    feature: dict[str, Any] = {
        'kind': 'envelope',
        'tau': 1.0,
        'orbit': {'a_px': 20.0},
        'profile': [
            {'offset_px': -4.0, 'level': 0.0},
            {'offset_px': 0.0, 'level': 1.0},
            {'offset_px': 4.0, 'level': 0.0},
        ],
    }
    feature.update(extra)
    return feature


def _render(feature: dict[str, Any]) -> RingSystemMaps:
    """Render one feature face-on in the 96-pixel frame."""
    return render_ring_mapping(
        (_SIZE, _SIZE),
        ring_system_block(_CENTER, _CENTER, [feature]),
        center_v=_CENTER,
        center_u=_CENTER,
        node_deg=0.0,
    )


def _hidden_mode(**extra: Any) -> dict[str, Any]:
    """An m = 7 mode whose pericenter is at 180 degrees, so it adds 3 px of radius at 0 degrees."""
    mode = {'m': 7, 'amp_px': 3.0, 'peri_deg': 180.0}
    mode.update(extra)
    return {'extra_modes': [mode]}


def test_a_hidden_m7_mode_changes_the_image() -> None:
    """A planted m = 7 mode draws a different frame from the same feature without it."""
    plain = _render(_band())
    hidden = _render(_band(orbit_error=_hidden_mode()))
    assert not np.array_equal(hidden.intensity, plain.intensity)


def test_a_hidden_mode_moves_the_inner_edge_at_its_lobe() -> None:
    """At the lobe the inner edge moves from 20 to 23, so radius 21 leaves the band."""
    plain = _render(_band())
    hidden = _render(_band(orbit_error=_hidden_mode()))
    assert bool(plain.mask[_probe(0.0, 21.0)])
    assert not bool(hidden.mask[_probe(0.0, 21.0)])


def test_a_hidden_mode_moves_the_outer_edge_at_its_lobe() -> None:
    """At the lobe the outer edge moves from 24 to 27, so radius 26 joins the band."""
    plain = _render(_band())
    hidden = _render(_band(orbit_error=_hidden_mode()))
    assert not bool(plain.mask[_probe(0.0, 26.0)])
    assert bool(hidden.mask[_probe(0.0, 26.0)])


def test_a_hidden_mode_moves_the_explicit_outer_orbit_too() -> None:
    """A band with its own outer orbit takes the mode on that edge as well."""
    band = _band(outer_orbit={'a_px': 24.0})
    del band['width_px']
    plain = _render(band)
    hidden = _render({**band, 'orbit_error': _hidden_mode()})
    assert not bool(plain.mask[_probe(0.0, 26.0)])
    assert bool(hidden.mask[_probe(0.0, 26.0)])


def test_a_hidden_mode_adds_to_the_catalog_modes() -> None:
    """The drawn orbit holds the catalog's mode and then the planted one."""
    feature = typed_ring_feature(
        _band(
            orbit={'a_px': 20.0, 'modes': [{'m': 2, 'amp_px': 1.0}]},
            orbit_error=_hidden_mode(),
        )
    )
    drawn = drawn_orbit(ring_orbit(feature.orbit, km_per_pixel=1.0), feature, km_per_pixel=1.0)
    assert [mode.m for mode in drawn.modes] == [2, 7]


def test_a_hidden_mode_leaves_the_catalog_orbit_as_it_is() -> None:
    """The catalog orbit the navigator parses holds only the catalog's modes."""
    feature = typed_ring_feature(_band(orbit_error=_hidden_mode()))
    assert ring_orbit(feature.orbit, km_per_pixel=1.0).modes == ()


def test_a_hidden_edge_wave_replaces_the_catalog_wave_in_the_drawn_orbit() -> None:
    """The drawn orbit's wave is the planted one, with its amplitude and launch longitude."""
    catalog_wave = {'amp_px': 0.5, 'wavelength_px': 9.0, 'edge_wave_damping_deg': 40.0}
    planted_wave = {
        'amp_px': 2.0,
        'wavelength_px': 5.0,
        'edge_wave_damping_deg': 60.0,
        'lam0_deg': 30.0,
    }
    feature = typed_ring_feature(
        _band(
            orbit={'a_px': 20.0, 'edge_wave': catalog_wave},
            orbit_error={'edge_wave': planted_wave},
        )
    )
    drawn = drawn_orbit(ring_orbit(feature.orbit, km_per_pixel=1.0), feature, km_per_pixel=1.0)
    assert drawn.edge_wave is not None
    assert (drawn.edge_wave.amp, drawn.edge_wave.wavelength, drawn.edge_wave.lam0) == (
        2.0,
        5.0,
        30.0,
    )


def test_a_hidden_edge_wave_leaves_the_catalog_wave_in_the_parsed_orbit() -> None:
    """The orbit the navigator parses keeps its own wave."""
    catalog_wave = {'amp_px': 0.5, 'wavelength_px': 9.0, 'edge_wave_damping_deg': 40.0}
    feature = typed_ring_feature(
        _band(
            orbit={'a_px': 20.0, 'edge_wave': catalog_wave},
            orbit_error={
                'edge_wave': {'amp_px': 2.0, 'wavelength_px': 5.0, 'edge_wave_damping_deg': 60.0}
            },
        )
    )
    parsed = ring_orbit(feature.orbit, km_per_pixel=1.0)
    assert parsed.edge_wave is not None
    assert parsed.edge_wave.amp == 0.5


def test_a_hidden_edge_wave_changes_the_image() -> None:
    """A wave on an otherwise circular edge draws a different frame."""
    plain = _render(_band())
    wave = {'amp_px': 1.5, 'wavelength_px': 12.0, 'edge_wave_damping_deg': 100.0}
    hidden = _render(_band(orbit_error={'edge_wave': wave}))
    assert not np.array_equal(hidden.intensity, plain.intensity)


def test_a_hidden_width_moves_the_drawn_outer_edge() -> None:
    """A planted 3 px of width fills radius 26, which the 4 px band leaves empty."""
    plain = _render(_band())
    hidden = _render(_band(shape_error={'delta_width_px': 3.0}))
    assert not bool(plain.mask[_probe(0.0, 26.0)])
    assert bool(hidden.mask[_probe(0.0, 26.0)])


def test_a_hidden_width_leaves_the_catalog_width_as_it_is() -> None:
    """The feature as the navigator reads it still has its catalog width."""
    feature = typed_ring_feature(_band(shape_error={'delta_width_px': 3.0}))
    assert feature.width_px == 4.0  # type: ignore[union-attr]


def test_the_drawn_feature_carries_the_error_in_its_width() -> None:
    """The drawn copy of a feature has the catalog width plus the planted error."""
    drawn = drawn_feature(typed_ring_feature(_band(shape_error={'delta_width_px': 3.0})))
    assert drawn.width_px == 7.0  # type: ignore[union-attr]


def test_a_hidden_width_in_km_is_scaled_by_the_ring_system() -> None:
    """A width error of 3000 km at 1000 km per pixel draws the frame a 3 px error draws."""
    in_km = {
        'kind': 'ringlet',
        'tau': 1.0,
        'width_km': 4000.0,
        'orbit': {'a_km': 20000.0},
        'shape_error': {'delta_width_km': 3000.0},
    }
    blocks = [
        ring_system_block(_CENTER, _CENTER, [feature], range_km=1.0e9)
        for feature in (_band(shape_error={'delta_width_px': 3.0}), in_km)
    ]
    maps = [
        render_ring_mapping(
            (_SIZE, _SIZE),
            block,
            center_v=_CENTER,
            center_u=_CENTER,
            node_deg=0.0,
            km_per_pixel=1000.0,
        )
        for block in blocks
    ]
    np.testing.assert_array_equal(maps[0].intensity, maps[1].intensity)


def test_a_hidden_optical_depth_changes_the_transmission() -> None:
    """A planted +1 of optical depth makes the band more opaque."""
    plain = _render(_band())
    hidden = _render(_band(shape_error={'delta_tau': 1.0}))
    assert hidden.transmission[_probe(0.0, 22.0)] < plain.transmission[_probe(0.0, 22.0)]


def test_a_hidden_fwhm_widens_a_gaussian_envelope() -> None:
    """A Gaussian envelope with a planted wider FWHM has more optical depth at its wing."""
    envelope = {'kind': 'envelope', 'tau': 1.0, 'orbit': {'a_px': 20.0}, 'fwhm_px': 4.0}
    plain = _render(envelope)
    hidden = _render({**envelope, 'shape_error': {'delta_fwhm_px': 4.0}})
    assert hidden.transmission[_probe(0.0, 26.0)] < plain.transmission[_probe(0.0, 26.0)]


def test_a_hidden_profile_level_changes_the_drawn_envelope() -> None:
    """A planted level of 1 at the outer sample makes radius 22 deeper than the catalog's."""
    plain = _render(_envelope())
    errors = [{}, {}, {'delta_level': 1.0}]
    hidden = _render(_envelope(shape_error={'profile_errors': errors}))
    assert hidden.transmission[_probe(0.0, 22.0)] < plain.transmission[_probe(0.0, 22.0)]


def test_a_hidden_profile_offset_moves_the_drawn_envelope() -> None:
    """Moving the outer sample 4 px outward makes radius 26 reach into the envelope."""
    plain = _render(_envelope())
    errors = [{}, {}, {'delta_offset_px': 4.0, 'delta_level': 1.0}]
    hidden = _render(_envelope(shape_error={'profile_errors': errors}))
    assert plain.transmission[_probe(0.0, 26.0)] == 1.0
    assert hidden.transmission[_probe(0.0, 26.0)] < 1.0


def test_a_hidden_profile_leaves_the_catalog_profile_as_it_is() -> None:
    """The feature as the navigator reads it keeps the catalog's samples."""
    errors = [{}, {}, {'delta_level': 1.0}]
    feature = typed_ring_feature(_envelope(shape_error={'profile_errors': errors}))
    assert [point.level for point in feature.profile] == [0.0, 1.0, 0.0]  # type: ignore[union-attr]


def _refused(feature: dict[str, Any], message: str, **geometry: Any) -> None:
    """Assert validation refuses a scene whose one feature is ``feature``."""
    system = ring_system_block(_CENTER, _CENTER, [feature], **geometry)
    scene = ring_frame_scene(size=_SIZE, seed=1, ring_system=system)
    with pytest.raises(SimSceneValidationError, match=message):
        validate_sim_params(scene)


def test_a_drawn_width_of_zero_is_refused() -> None:
    """A planted error that cancels the width is refused."""
    _refused(_band(shape_error={'delta_width_px': -4.0}), 'the drawn width stays above zero')


def test_a_drawn_width_below_zero_is_refused_with_the_drawn_value() -> None:
    """The message gives the drawn width a planted error of -5 px leaves."""
    _refused(_band(shape_error={'delta_width_px': -5.0}), r'pushes the drawn width to -1\.0 px')


def test_a_drawn_fwhm_at_or_below_zero_is_refused() -> None:
    """A planted error that cancels a Gaussian width is refused."""
    envelope = {'kind': 'envelope', 'tau': 1.0, 'orbit': {'a_px': 20.0}, 'fwhm_px': 4.0}
    _refused({**envelope, 'shape_error': {'delta_fwhm_px': -4.0}}, 'the drawn width stays above')


def _outer_band(**extra: Any) -> dict[str, Any]:
    """A ringlet from radius 20 to an explicit outer orbit at 24."""
    band = _band(outer_orbit={'a_px': 24.0}, **extra)
    del band['width_px']
    return band


def test_a_hidden_width_moves_the_drawn_explicit_outer_orbit() -> None:
    """A planted 3 px of width fills radius 26, which the band to the outer orbit leaves empty."""
    plain = _render(_outer_band())
    hidden = _render(_outer_band(shape_error={'delta_width_px': 3.0}))
    assert not bool(plain.mask[_probe(0.0, 26.0)])
    assert bool(hidden.mask[_probe(0.0, 26.0)])


def test_a_hidden_width_shifts_the_drawn_outer_orbit_by_the_error() -> None:
    """The drawn outer orbit is the catalog's plus the planted error."""
    feature = typed_ring_feature(_outer_band(shape_error={'delta_width_px': 3.0}))
    catalog = ring_orbit(feature.outer_orbit, km_per_pixel=1.0)  # type: ignore[union-attr,arg-type]
    assert drawn_orbit(catalog, feature, km_per_pixel=1.0, outer=True).a == 27.0


def test_a_hidden_width_leaves_the_catalog_outer_orbit_as_it_is() -> None:
    """The feature as the navigator reads it keeps its catalog outer orbit."""
    feature = typed_ring_feature(_outer_band(shape_error={'delta_width_px': 3.0}))
    assert feature.outer_orbit.a_px == 24.0  # type: ignore[union-attr]


def test_a_width_error_that_cancels_an_outer_orbit_band_is_refused() -> None:
    """A band from 20 to an outer orbit at 24 is 4 px wide, and an error of -4 px empties it."""
    _refused(_outer_band(shape_error={'delta_width_px': -4.0}), r'pushes the drawn width to 0\.0')


def test_a_width_error_that_keeps_an_eccentric_outer_orbit_outside_is_drawn() -> None:
    """The drawn copy validates the outer orbit together with its width error.

    The outer orbit alone reaches radius 39, inside the inner orbit at 40. The 2 px width
    error lifts it to 41.
    """
    feature = typed_ring_feature(
        {
            'kind': 'ringlet',
            'tau': 1.0,
            'orbit': {'a_px': 40.0},
            'outer_orbit': {'a_px': 45.0, 'ae_px': 6.0},
            'shape_error': {'delta_width_px': 2.0},
        }
    )
    assert drawn_feature(feature).outer_orbit.a_px == 45.0  # type: ignore[union-attr]


def test_a_width_error_that_lifts_an_eccentric_outer_orbit_is_drawn_and_rendered() -> None:
    """The outer orbit at 24 with amplitude 8 dips to 16, inside the inner orbit at 20.

    The 6 px width error lifts the drawn outer edge to at least 22, so the band renders.
    """
    feature = {
        'kind': 'ringlet',
        'tau': 1.0,
        'orbit': {'a_px': 20.0},
        'outer_orbit': {'a_px': 24.0, 'ae_px': 8.0},
        'shape_error': {'delta_width_px': 6.0},
    }
    assert bool(_render(feature).mask[_probe(0.0, 21.0)])


def test_a_width_and_orbit_error_that_are_valid_together_draw_a_band() -> None:
    """The outer orbit's catalog ellipse is never validated half-corrected.

    Shifting the outer orbit's semimajor axis from 30 to 14 alone would leave an amplitude of 15
    above it, but the orbit error removes the amplitude, so the drawn edges are circles at
    radii 10 and 14.
    """
    feature = {
        'kind': 'ringlet',
        'tau': 1.0,
        'orbit': {'a_px': 10.0},
        'outer_orbit': {'a_px': 30.0, 'ae_px': 15.0},
        'orbit_error': {'delta_ae_px': -15.0},
        'shape_error': {'delta_width_px': -16.0},
    }
    assert bool(_render(feature).mask[_probe(0.0, 12.0)])


def test_a_width_error_in_km_on_an_outer_orbit_in_pixels_is_refused() -> None:
    """The error takes the unit of the outer orbit."""
    _refused(_outer_band(shape_error={'delta_width_km': 1.0}), 'set delta_width_px instead')


def test_a_width_error_on_an_edge_is_refused() -> None:
    """An edge has no width key, and the message says so."""
    edge = {'kind': 'edge', 'tau': 1.0, 'orbit': {'a_px': 20.0}}
    _refused({**edge, 'shape_error': {'delta_width_px': 1.0}}, 'the edge kind has no width key')


def test_a_width_error_on_a_wave_is_refused() -> None:
    """A wave has no width key, and the message says so."""
    wave = {
        'kind': 'wave',
        'tau': 1.0,
        'orbit': {'a_px': 20.0},
        'wavelength_px': 4.0,
        'density_wave_damping_px': 10.0,
    }
    _refused({**wave, 'shape_error': {'delta_width_px': 1.0}}, 'the wave kind has no width key')


def test_a_drawn_optical_depth_below_zero_is_refused() -> None:
    """A planted error that takes the optical depth below zero is refused."""
    _refused(_band(shape_error={'delta_tau': -1.5}), 'the drawn optical depth stays at least zero')


def test_a_drawn_optical_depth_of_zero_is_accepted() -> None:
    """A planted error that cancels the optical depth draws an empty feature."""
    feature = typed_ring_feature(_band(shape_error={'delta_tau': -1.0}))
    assert drawn_feature(feature).tau == 0.0


def test_a_width_error_in_km_on_a_width_in_pixels_is_refused() -> None:
    """The error is in the unit in which the feature gives its width."""
    _refused(_band(shape_error={'delta_width_km': 1.0}), 'set delta_width_px instead')


def test_a_width_error_in_pixels_on_a_width_in_km_is_refused() -> None:
    """The error is in the unit in which the feature gives its width."""
    band = {'kind': 'ringlet', 'tau': 1.0, 'width_km': 4.0, 'orbit': {'a_km': 20.0}}
    _refused(
        {**band, 'shape_error': {'delta_width_px': 1.0}},
        'set delta_width_km instead',
        km_per_pixel=1.0,
        range_km=1.0e6,
    )


def test_a_fwhm_error_in_the_other_unit_is_refused() -> None:
    """A Gaussian width in pixels takes an error in pixels."""
    envelope = {'kind': 'envelope', 'tau': 1.0, 'orbit': {'a_px': 20.0}, 'fwhm_px': 4.0}
    _refused({**envelope, 'shape_error': {'delta_fwhm_km': 1.0}}, 'set delta_fwhm_px instead')


def test_a_profile_offset_error_in_the_other_unit_is_refused() -> None:
    """A profile in pixels takes offset errors in pixels."""
    errors = [{}, {'delta_offset_km': 1.0}, {}]
    _refused(_envelope(shape_error={'profile_errors': errors}), 'set delta_offset_px instead')


def test_an_extra_mode_in_the_other_unit_is_refused() -> None:
    """An orbit in pixels takes extra modes in pixels."""
    _refused(_band(orbit_error={'extra_modes': [{'m': 7, 'amp_km': 1.0}]}), 'set amp_px instead')


def test_an_extra_mode_in_km_on_an_orbit_in_km_is_accepted() -> None:
    """An orbit in km takes extra modes in km."""
    band = {'kind': 'ringlet', 'tau': 1.0, 'width_km': 4.0, 'orbit': {'a_km': 20.0}}
    feature = {**band, 'orbit_error': {'extra_modes': [{'m': 7, 'amp_km': 1.0}]}}
    system = ring_system_block(_CENTER, _CENTER, [feature], range_km=1.0e6)
    scene = ring_frame_scene(size=_SIZE, seed=1, ring_system=system)
    assert validate_sim_params(scene) is scene


def test_profile_errors_on_an_empty_profile_leave_the_refusal_to_the_envelope() -> None:
    """An empty profile with an empty error list is refused for its length."""
    _refused(_envelope(profile=[], shape_error={'profile_errors': []}), r'needs at least 2 samples')


def test_profile_errors_on_mixed_offset_units_leave_the_refusal_to_the_envelope() -> None:
    """A profile with one offset in pixels and one in km is refused for its units."""
    profile = [{'offset_px': 0.0, 'level': 1.0}, {'offset_km': 1.0, 'level': 0.0}]
    _refused(
        _envelope(profile=profile, shape_error={'profile_errors': [{}, {}]}),
        'give its offset the same way',
    )


def test_profile_errors_that_do_not_match_the_profile_are_refused() -> None:
    """One error is needed for each sample."""
    _refused(_envelope(shape_error={'profile_errors': [{}, {}]}), 'give one error per sample')


def test_profile_errors_on_a_gaussian_envelope_are_refused() -> None:
    """Profile errors on a Gaussian envelope are refused."""
    envelope = {'kind': 'envelope', 'tau': 1.0, 'orbit': {'a_px': 20.0}, 'fwhm_px': 4.0}
    _refused({**envelope, 'shape_error': {'profile_errors': [{}]}}, 'does not set a profile')


def test_profile_errors_that_cross_the_offsets_are_refused() -> None:
    """A planted offset that passes the next sample leaves offsets that do not increase."""
    errors = [{}, {'delta_offset_px': 5.0}, {}]
    _refused(_envelope(shape_error={'profile_errors': errors}), 'offsets do not increase')


def test_profile_errors_that_leave_a_negative_level_are_refused() -> None:
    """A drawn level below zero is refused."""
    errors = [{'delta_level': -1.0}, {}, {}]
    _refused(_envelope(shape_error={'profile_errors': errors}), 'every drawn level is at least')


def test_a_hidden_mode_that_takes_the_orbit_to_zero_radius_is_refused() -> None:
    """A mode as large as the semimajor axis draws a radius of zero where it peaks."""
    _refused(
        _band(orbit={'a_px': 3.0}, orbit_error={'extra_modes': [{'m': 7, 'amp_px': 3.5}]}),
        'moves the orbit to a radius',
    )


def test_a_committed_scene_renders_the_same_with_empty_hidden_blocks() -> None:
    """A feature with empty error blocks takes the path of a feature without them.

    The committed ring scene is rendered as it is and again with an empty ``shape_error``
    and empty ``extra_modes`` on its planted feature, the ENCKE gap.
    """
    scene = load_sim_scene(_SCENES / 'ring_system' / 'orbit_error_ringlet.yaml')
    plain, _ = render_scene(validate_sim_params(copy.deepcopy(scene)))
    blocks = copy.deepcopy(scene)
    feature = blocks['ring_system']['features'][_PLANTED]
    feature['shape_error'] = {}
    feature['orbit_error']['extra_modes'] = []
    empty, _ = render_scene(validate_sim_params(blocks))
    np.testing.assert_array_equal(np.asarray(empty), np.asarray(plain))


def test_the_orbit_of_a_drawn_feature_is_the_catalog_orbit_without_errors() -> None:
    """A feature without an orbit error draws the parsed catalog orbit unchanged."""
    feature = typed_ring_feature(_band())
    catalog = ring_orbit(feature.orbit, km_per_pixel=1.0)
    assert drawn_orbit(catalog, feature, km_per_pixel=1.0) == RingOrbit(
        a=20.0, ae=0.0, long_peri=0.0, rate_peri=0.0
    )


def test_a_high_mode_that_reaches_zero_radius_between_whole_degrees_is_refused() -> None:
    """An m = 90 lobe 0.5 degrees from a whole degree still draws a radius below zero."""
    band = _band(
        orbit={'a_px': 10.0},
        orbit_error={'extra_modes': [{'m': 90, 'amp_px': 11.0, 'peri_deg': 0.5}]},
    )
    _refused(band, 'moves the orbit to a radius')


def test_a_nonfinite_radius_from_planted_modes_points_at_the_orbit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no kinks, the refusal names orbit_error and what to change there."""
    system = typed_ring_system(
        {
            'geometry': {'opening_deg_obs': 45.0},
            'features': [_band(orbit_error=_hidden_mode())],
        }
    )
    monkeypatch.setattr(
        'spindoctor.sim.scene.ring_drawn.compute_orbit_radii',
        lambda lam, orbit, *, epoch, time: np.full_like(lam, np.nan),
    )
    with pytest.raises(RuleError, match='lower the amplitude') as caught:
        check_drawn_orbits(system, listed=system, km_per_pixel=1.0, epoch=0.0, time=0.0)
    assert caught.value.at == ('features', 0, 'orbit_error')


def test_the_truth_of_a_scene_with_every_hidden_key_serializes_to_json() -> None:
    """The ring-feature truth carries the shape error, extra modes, and edge wave as plain data."""
    scene = load_sim_scene(_SCENES / 'ring_system' / 'orbit_error_ringlet.yaml')
    feature = scene['ring_system']['features'][_PLANTED]
    feature['orbit_error']['extra_modes'] = [{'m': 3, 'amp_km': 1300.0}]
    feature['orbit_error']['edge_wave'] = {
        'amp_px': 0.5,
        'wavelength_px': 30.0,
        'edge_wave_damping_deg': 30.0,
    }
    feature['shape_error'] = {'delta_tau': 0.1}
    _, truth = render_scene(validate_sim_params(scene))
    decoded = json.loads(json.dumps(truth['ring_features']))[_PLANTED]
    assert decoded['shape_error'] == {'delta_tau': 0.1}
    assert decoded['orbit_error']['extra_modes'][0]['m'] == 3
    assert decoded['orbit_error']['edge_wave']['wavelength_px'] == 30.0
