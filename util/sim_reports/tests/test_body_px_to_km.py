"""Tests of the converter that rewrites a scene's body pixel lengths as km."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from util.sim_reports.body_px_to_km import convert_mapping, convert_text, main, semi_axes_to_km

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px

_NAC = resolve_frame_rad_per_px('coiss_nac', 1)
_TABLE = DEFAULT_CONFIG.sky.bodies.shape

_SCENE = """\
instrument: coiss_nac
bodies:
  # The moon.
  - name: MOON
    range_km: 1.0e6
    center_v: 5.0
    center_u: 5.0
    semi_a_px: 30.0  # a trailing comment
    semi_b_px: 20.0
    albedo_texture:
      rms: 0.1
      corr_px: 4.0
    transits:
      - moon: {dv_px: 3.0, du_px: 1.0, radius_px: 5.0}
        shadow: {dv_px: 1.0, radius_px: 6.0}
    atmosphere:
      scale_height_px: 2.0
      tau_ref: 0.5
      ref_altitude_px: 1.0
      detached_px: 9.0
      cloud_blobs:
        - {center_vu: [1.0, 2.0], sigma_px: 3.0, amplitude: 0.2}
    nav_override:
      semi_a_px: 31.0
"""


def _radii(name: str) -> tuple[float, float, float]:
    """The body-shape table's radii for a name."""
    radii = _TABLE[name].radii_km
    assert radii is not None
    return radii


def _parsed(text: str) -> dict[str, Any]:
    """The mapping a scene's text holds."""
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def _body(text: str, index: int = 0) -> dict[str, Any]:
    """One converted body of a scene text."""
    body: dict[str, Any] = _parsed(convert_text(text)[0])['bodies'][index]
    return body


def _scene(*bodies: str, head: str = 'instrument: coiss_nac\n') -> str:
    """A scene text of the given flow-mapping bodies."""
    return head + 'bodies:\n' + ''.join(f'  - {body}\n' for body in bodies)


def _kmpp(range_km: float, *, binning: int = 1) -> float:
    """The km per pixel at a range on the coiss_nac frame."""
    return range_km * resolve_frame_rad_per_px('coiss_nac', binning)


def test_stated_range_scales_the_radii_by_the_km_per_pixel() -> None:
    """A stated range times the frame's angle is the factor."""
    body = _body(_SCENE)
    assert body['semi_a_km'] == pytest.approx(30.0 * _kmpp(1.0e6), rel=1e-14)


def test_stated_range_is_left_as_it_is() -> None:
    """A body that states its range keeps the text of it."""
    assert 'range_km: 1.0e6' in convert_text(_SCENE)[0]


def test_derived_range_for_a_table_body_spans_the_table_mean() -> None:
    """A named body without a range sits where its mean radius spans the table's mean."""
    text = _scene('{name: RHEA, semi_a_px: 40.0, semi_b_px: 40.0, semi_c_px: 40.0}')
    expected = sum(_radii('RHEA')) / 3.0 / (40.0 * _NAC)
    assert _body(text)['range_km'] == pytest.approx(expected, rel=1e-14)


def test_derived_range_for_an_unnamed_body_steps_by_position() -> None:
    """An unnamed body sits at 10 km per pixel, 0.1% farther for each earlier entry."""
    text = _scene(
        '{name: AAA, semi_a_px: 5.0, semi_b_px: 5.0}',
        '{name: BBB, semi_a_px: 5.0, semi_b_px: 5.0}',
    )
    assert _body(text, 1)['range_km'] == pytest.approx(10.0 / _NAC * 1.001, rel=1e-14)


def test_derived_range_for_the_ring_planet_is_the_ring_range() -> None:
    """The ring planet sits at the ring system's range."""
    text = _scene(
        '{name: SATURN, semi_a_px: 5.0, semi_b_px: 5.0}',
        head='instrument: coiss_nac\nring_system: {range_km: 2.5e6, planet: saturn}\n',
    )
    assert _body(text)['range_km'] == 2.5e6


def test_binned_frame_doubles_the_km_per_pixel() -> None:
    """A 2x2 binned frame's pixel spans twice the angle."""
    text = _scene(
        '{name: MOON, range_km: 1.0e6, semi_a_px: 7.0, semi_b_px: 7.0}',
        head='instrument: coiss_nac\ndetector: {binning: 2}\n',
    )
    assert _body(text)['semi_a_km'] == pytest.approx(7.0 * _kmpp(1.0e6, binning=2), rel=1e-14)


def test_plate_scale_override_sets_the_km_per_pixel() -> None:
    """A scene's sky_pixel_scale_arcsec replaces the camera's."""
    text = _scene(
        '{name: MOON, range_km: 1.0e6, semi_a_px: 7.0, semi_b_px: 7.0}',
        head='instrument: coiss_nac\ndetector: {sky_pixel_scale_arcsec: 2.0}\n',
    )
    expected = 7.0 * 1.0e6 * resolve_frame_rad_per_px('coiss_nac', 1, 2.0)
    assert _body(text)['semi_a_km'] == pytest.approx(expected, rel=1e-14)


def test_semi_c_defaults_to_the_smaller_axis_in_the_derived_range() -> None:
    """An unstated semi-axis c is min(a, b) in the mean that sets a derived range."""
    text = _scene('{name: RHEA, semi_a_px: 50.0, semi_b_px: 30.0}')
    expected = sum(_radii('RHEA')) / 3.0 / ((50.0 + 30.0 + 30.0) / 3.0 * _NAC)
    assert _body(text)['range_km'] == pytest.approx(expected, rel=1e-14)


def test_semi_c_defaults_to_the_smaller_axis_in_the_table_comparison() -> None:
    """An unstated semi-axis c is min(a, b) in the mean radius compared with the table."""
    text = _scene('{name: RHEA, range_km: 1.0e6, semi_a_px: 50.0, semi_b_px: 30.0}')
    ratio = convert_text(text)[1][0].mean_ratio
    assert ratio == pytest.approx(
        (50.0 + 30.0 + 30.0) / 3.0 * _kmpp(1.0e6) / (sum(_radii('RHEA')) / 3.0), rel=1e-12
    )


def test_semi_c_is_not_written_when_the_body_leaves_it_out() -> None:
    """A kept radius set without semi_c has none in km either, so its default holds."""
    text = _scene('{name: ODD, range_km: 1.0e6, semi_a_px: 9.0, semi_b_px: 5.0}')
    assert 'semi_c_km' not in _body(text)


def test_radii_are_dropped_for_a_table_match() -> None:
    """A named body whose converted radii match the table takes them by name."""
    text = _scene('{name: RHEA, semi_a_px: 40.0, semi_b_px: 40.0, semi_c_px: 40.0}')
    body = _body(text)
    assert not [key for key in body if key.startswith('semi_')]


def test_radii_are_kept_for_a_mismatch_with_the_warning() -> None:
    """A named body drawn at another scale keeps its radii and reports the ratio."""
    text = _scene('{name: RHEA, range_km: 1.0e6, semi_a_px: 40.0, semi_b_px: 40.0}')
    new, reports = convert_text(text)
    assert 'semi_a_km' in _parsed(new)['bodies'][0]
    assert 'mixed scale' in reports[0].warnings[0]


def test_axis_ratios_that_disagree_with_the_table_keep_the_radii() -> None:
    """A sphere named Mimas matches the table's mean but not its axes, so it keeps radii."""
    mean = sum(_radii('MIMAS')) / 3.0
    px = 30.0
    range_km = mean / (px * _NAC)
    text = _scene(
        f'{{name: MIMAS, range_km: {range_km!r}, '
        f'semi_a_px: {px}, semi_b_px: {px}, semi_c_px: {px}}}'
    )
    assert 'semi_a_km' in _body(text)


def test_axis_mapping_sends_table_a_to_semi_b() -> None:
    """A body drawn with the table's radii under the axis mapping drops them."""
    a, b, c = _radii('MIMAS')
    scale = 1.0e6 * _NAC
    text = _scene(
        f'{{name: MIMAS, range_km: 1.0e6, semi_a_px: {c / scale!r}, '
        f'semi_b_px: {a / scale!r}, semi_c_px: {b / scale!r}}}'
    )
    assert 'semi_a_km' not in _body(text)


def test_axis_mapping_does_not_drop_the_unmapped_order() -> None:
    """The table's own order a, b, c is not the scene's, so a triaxial body keeps radii."""
    a, b, c = _radii('MIMAS')
    scale = 1.0e6 * _NAC
    text = _scene(
        f'{{name: MIMAS, range_km: 1.0e6, semi_a_px: {a / scale!r}, '
        f'semi_b_px: {b / scale!r}, semi_c_px: {c / scale!r}}}'
    )
    assert 'semi_a_km' in _body(text)


def test_albedo_texture_correlation_becomes_km() -> None:
    """corr_px is a surface length and converts."""
    assert _body(_SCENE)['albedo_texture']['corr_km'] == pytest.approx(4.0 * _kmpp(1.0e6))


def test_transit_moon_radius_becomes_km() -> None:
    """A transit moon's radius converts."""
    moon = _body(_SCENE)['transits'][0]['moon']
    assert moon['radius_km'] == pytest.approx(5.0 * _kmpp(1.0e6))


def test_transit_shadow_radius_becomes_km() -> None:
    """A transit shadow's radius converts."""
    shadow = _body(_SCENE)['transits'][0]['shadow']
    assert shadow['radius_km'] == pytest.approx(6.0 * _kmpp(1.0e6))


def test_transit_offset_stays_in_pixels() -> None:
    """A transit's position is a detector position."""
    assert _body(_SCENE)['transits'][0]['moon']['dv_px'] == 3.0


def test_atmosphere_heights_become_km() -> None:
    """The scale height, reference altitude, and detached shell altitude convert."""
    atmosphere = _body(_SCENE)['atmosphere']
    assert atmosphere['scale_height_km'] == pytest.approx(2.0 * _kmpp(1.0e6))
    assert atmosphere['ref_altitude_km'] == pytest.approx(1.0 * _kmpp(1.0e6))
    assert atmosphere['detached_km'] == pytest.approx(9.0 * _kmpp(1.0e6))


def test_cloud_sigma_becomes_km_and_its_center_stays() -> None:
    """A cloud's sigma converts and its center offset stays in pixels."""
    cloud = _body(_SCENE)['atmosphere']['cloud_blobs'][0]
    assert cloud['sigma_km'] == pytest.approx(3.0 * _kmpp(1.0e6))
    assert cloud['center_vu'] == [1.0, 2.0]


def test_body_center_stays_in_pixels() -> None:
    """A body's center is a position."""
    assert _body(_SCENE)['center_v'] == 5.0


def test_nav_override_converts_with_the_bodys_range() -> None:
    """A nav_override without a range uses the body's."""
    assert _body(_SCENE)['nav_override']['semi_a_km'] == pytest.approx(31.0 * _kmpp(1.0e6))


def test_nav_override_uses_its_own_range_when_it_has_one() -> None:
    """A nav_override that states a range scales by it."""
    text = _SCENE.replace(
        '      semi_a_px: 31.0\n', '      semi_a_px: 31.0\n      range_km: 2.0e6\n'
    )
    assert _body(text)['nav_override']['semi_a_km'] == pytest.approx(31.0 * _kmpp(2.0e6))


def test_comments_are_kept() -> None:
    """The rewrite edits keys and numbers only."""
    text, _ = convert_text(_SCENE)
    assert '# The moon.' in text
    assert '# a trailing comment' in text


def test_no_px_key_remains() -> None:
    """The converted body holds none of the convertible keys."""
    text, _ = convert_text(_SCENE)
    assert '_px: ' not in text.replace('dv_px', '').replace('du_px', '')


def test_is_idempotent() -> None:
    """A second run finds nothing to convert and returns the text it was given."""
    once, _ = convert_text(_SCENE)
    assert convert_text(once) == (once, [])


def test_derived_range_is_written_before_the_kept_radii_in_block_style() -> None:
    """A block body without a range gets one on its own line, at the keys' indent."""
    text = (
        'instrument: coiss_nac\nbodies:\n  - name: ODD\n'
        '    semi_a_px: 9.0  # note\n    semi_b_px: 5.0\n'
    )
    new, _ = convert_text(text)
    assert '    range_km: ' in new
    assert 'semi_a_km: ' in new
    assert '# note' in new


def test_dropped_radii_leave_a_valid_block_body() -> None:
    """Dropping the radii of a block body whose first key is the radius leaves it valid."""
    text = (
        'instrument: coiss_nac\nbodies:\n  - semi_a_px: 40.0\n    semi_b_px: 40.0\n'
        '    name: RHEA\n    center_v: 1.0\n'
    )
    new, _ = convert_text(text)
    body = _parsed(new)['bodies'][0]
    assert sorted(body) == ['center_v', 'name', 'range_km']


def test_dropped_radii_leave_a_valid_flow_body() -> None:
    """Dropping the radii that end a flow body takes the commas with them."""
    text = _scene('{name: RHEA, center_v: 1.0, semi_a_px: 40.0, semi_b_px: 40.0}')
    assert sorted(_body(text)) == ['center_v', 'name', 'range_km']


def test_refuses_an_alias() -> None:
    """A node shared through an anchor and an alias would be edited twice."""
    text = _scene('&b {name: MOON, range_km: 1.0e6, semi_a_px: 3.0, semi_b_px: 3.0}', '*b')
    with pytest.raises(ValueError, match='anchors or aliases'):
        convert_text(text)


def test_refuses_an_anchored_key() -> None:
    """A key shared through an anchor is refused too."""
    text = _scene('{&k name: MOON, range_km: 1.0e6, semi_a_px: 3.0, semi_b_px: 3.0}')
    with pytest.raises(ValueError, match='anchors or aliases'):
        convert_text(text)


def test_keeps_a_quoted_key_quoted() -> None:
    """A quoted pixel key is renamed inside its quotes."""
    text = _scene('{name: MOON, range_km: 1.0e6, "semi_a_px": 3.0, semi_b_px: 3.0}')
    assert '"semi_a_km"' in convert_text(text)[0]


def test_refuses_an_escaped_key() -> None:
    """A pixel key spelled with an escape cannot be renamed in place."""
    text = _scene('{name: MOON, range_km: 1.0e6, "semi\\u005fa_px": 3.0, semi_b_px: 3.0}')
    with pytest.raises(ValueError, match='escape'):
        convert_text(text)


@pytest.mark.parametrize(
    ('spelling', 'pixels'),
    [('1.0e1', 10.0), ('010', 10.0), ('0x10', 16.0)],
    ids=['exponent', 'leading-zero', 'hexadecimal'],
)
def test_reads_a_number_as_the_scene_loader_does(spelling: str, pixels: float) -> None:
    """A number is read by YAML 1.2 rules: 1.0e1 is a number, 010 is ten, 0x10 is 16."""
    text = _scene(f'{{name: MOON, range_km: 1.0e6, semi_a_px: {spelling}, semi_b_px: 3.0}}')
    assert _body(text)['semi_a_km'] == pytest.approx(pixels * _kmpp(1.0e6), rel=1e-14)


def test_main_keeps_the_line_endings(tmp_path: Path) -> None:
    """A scene written with CRLF line endings keeps them."""
    path = tmp_path / 'scene.yaml'
    path.write_bytes(_SCENE.replace('\n', '\r\n').encode())
    main([str(path)])
    assert path.read_bytes().count(b'\r\n') == _SCENE.count('\n')


def test_main_check_writes_nothing(tmp_path: Path) -> None:
    """--check reports a file that would change and leaves it as it was."""
    path = tmp_path / 'scene.yaml'
    path.write_text(_SCENE)
    assert main(['--check', str(path)]) == 1
    assert path.read_text() == _SCENE


def test_main_refuses_a_sweep_of_a_body_pixel_length(tmp_path: Path) -> None:
    """A sweep that varies semi_a_px needs a hand rewrite as a range sweep."""
    path = tmp_path / 'sweep.yaml'
    path.write_text('base_scene: a.yaml\nparameters: [bodies.0.semi_a_px]\nvalues: [1.0, 2.0]\n')
    assert main(['--check', str(path)]) == 1


def test_mapping_agrees_with_text() -> None:
    """The mapping form gives the scene the text form gives, for a derived range too."""
    text = _SCENE.replace('    range_km: 1.0e6\n', '')
    assert convert_mapping(_parsed(text)) == _parsed(convert_text(text)[0])


def test_a_generator_scene_has_its_feature_lengths_in_km_at_the_body_range() -> None:
    """The generator helper converts a body's feature lengths with its semi-axes."""
    body = {
        'range_km': 1.0e6,
        'semi_a_px': 10.0,
        'albedo_texture': {'corr_px': 4.0},
        'atmosphere': {'cloud_blobs': [{'sigma_px': 2.0}]},
    }
    km_per_pixel = 1.0e6 * resolve_frame_rad_per_px('coiss_nac', 1)
    scene = semi_axes_to_km({'instrument': 'coiss_nac', 'bodies': [body]})
    out = scene['bodies'][0]
    assert out['semi_a_km'] == pytest.approx(10.0 * km_per_pixel)
    assert out['albedo_texture']['corr_km'] == pytest.approx(4.0 * km_per_pixel)
    assert out['atmosphere']['cloud_blobs'][0]['sigma_km'] == pytest.approx(2.0 * km_per_pixel)
