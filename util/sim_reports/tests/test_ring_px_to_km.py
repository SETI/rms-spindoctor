"""Tests of the converter that rewrites a scene's ring pixel keys as km."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from util.sim_reports.ring_px_to_km import convert_mapping, convert_text, main

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px

_RANGE_KM = 1.0e6
_KM_PER_PX = _RANGE_KM * resolve_frame_rad_per_px('coiss_nac', 1)

_SCENE = f"""\
instrument: coiss_nac
bodies:
  - {{name: MOON, center_v: 5.0, center_u: 5.0, semi_a_px: 3.0, semi_b_px: 3.0}}
ring_system:
  range_km: {_RANGE_KM}
  geometry: {{opening_deg_obs: 90.0}}
  features:
    # A band 4 px wide.
    - name: BAND
      kind: ringlet
      tau: 1.0
      width_px: 4.0
      orbit: {{a_px: 20.0, ae_px: 0.5}}
  moonlets:
    - {{a_px: 22.0, lam_deg: 10.0, radius_px: 2.0}}
"""


def _parsed(text: str) -> dict[str, Any]:
    """The mapping a scene's text holds."""
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def test_convert_text_scales_a_ring_length_by_the_km_per_pixel() -> None:
    """A band 4 px wide becomes 4 pixels' worth of km."""
    text, _ = convert_text(_SCENE)
    band = _parsed(text)['ring_system']['features'][0]
    assert band['width_km'] == pytest.approx(4.0 * _KM_PER_PX, rel=1e-14)


def test_convert_text_counts_each_key_it_rewrites() -> None:
    """The band's width, a, and ae and the moonlet's a and radius are five keys."""
    assert convert_text(_SCENE)[1] == 5


def test_convert_text_leaves_no_ring_pixel_key() -> None:
    """The converted ring system holds no key ending in _px."""
    text, _ = convert_text(_SCENE)
    ring_text = text[text.index('ring_system:') :]
    assert '_px' not in ring_text


def test_convert_text_leaves_a_body_pixel_key_alone() -> None:
    """A body's semi_a_px is a body length, not a ring length, and is not converted."""
    text, _ = convert_text(_SCENE)
    assert _parsed(text)['bodies'][0]['semi_a_px'] == 3.0


def test_convert_text_keeps_a_comment() -> None:
    """The rewrite edits keys and numbers only, so a comment stays."""
    text, _ = convert_text(_SCENE)
    assert '# A band 4 px wide.' in text


def test_convert_text_is_idempotent() -> None:
    """A second run finds no pixel key and returns the text it was given."""
    once, _ = convert_text(_SCENE)
    assert convert_text(once) == (once, 0)


def test_convert_text_refuses_a_pixel_key_without_a_range() -> None:
    """A ring pixel key needs ring_system.range_km to convert."""
    text = _SCENE.replace(f'  range_km: {_RANGE_KM}\n', '')
    with pytest.raises(ValueError, match=r'needs ring_system\.range_km'):
        convert_text(text)


def test_convert_mapping_matches_convert_text() -> None:
    """The mapping form gives a band width that the text form gives."""
    from_text = _parsed(convert_text(_SCENE)[0])['ring_system']['features'][0]['width_km']
    from_mapping = convert_mapping(_parsed(_SCENE))['ring_system']['features'][0]['width_km']
    assert from_mapping == pytest.approx(from_text, rel=1e-14)


@pytest.mark.parametrize(
    ('spelling', 'pixels'),
    [('1.0e1', 10.0), ('010', 10.0), ('0x10', 16.0)],
    ids=['exponent', 'leading-zero', 'hexadecimal'],
)
def test_convert_text_reads_a_number_as_the_scene_loader_does(spelling: str, pixels: float) -> None:
    """A number is read by YAML 1.2 rules: 1.0e1 is a number, 010 is ten, 0x10 is 16."""
    text, _ = convert_text(_SCENE.replace('width_px: 4.0', f'width_px: {spelling}'))
    band = _parsed(text)['ring_system']['features'][0]
    assert band['width_km'] == pytest.approx(pixels * _KM_PER_PX, rel=1e-14)


def test_convert_text_keeps_a_quoted_key_quoted() -> None:
    """A quoted pixel key in a flow mapping is renamed inside its quotes."""
    scene = _SCENE.replace('orbit: {a_px: 20.0, ae_px: 0.5}', 'orbit: {"a_px":20.0, ae_px: 0.5}')
    text, _ = convert_text(scene)
    orbit = _parsed(text)['ring_system']['features'][0]['orbit']
    assert orbit['a_km'] == pytest.approx(20.0 * _KM_PER_PX, rel=1e-14)


def test_convert_text_refuses_an_escaped_key() -> None:
    """A pixel key spelled with an escape cannot be renamed in place, so it is refused."""
    scene = _SCENE.replace('orbit: {a_px: 20.0, ae_px: 0.5}', 'orbit: {"a\\u005fpx": 20.0}')
    with pytest.raises(ValueError, match='escape'):
        convert_text(scene)


def test_main_keeps_the_line_endings(tmp_path: Path) -> None:
    """A scene written with CRLF line endings keeps them."""
    path = tmp_path / 'scene.yaml'
    path.write_bytes(_SCENE.replace('\n', '\r\n').encode())
    main([str(path)])
    assert path.read_bytes().count(b'\r\n') == _SCENE.count('\n')


def test_convert_text_refuses_an_alias() -> None:
    """A node shared through an anchor and an alias would be edited twice, so it is refused."""
    scene = _SCENE.replace('orbit: {a_px: 20.0, ae_px: 0.5}', 'orbit: &o {a_px: 20.0, ae_px: 0.5}')
    twin = '    - {name: TWIN, kind: ringlet, tau: 1.0, width_px: 4.0, orbit: *o}\n'
    scene = scene.replace('  moonlets:', twin + '  moonlets:')
    with pytest.raises(ValueError, match='anchors or aliases'):
        convert_text(scene)


def test_convert_text_refuses_an_anchored_key() -> None:
    """A key shared through an anchor and an alias is refused too."""
    scene = _SCENE.replace('orbit: {a_px: 20.0, ae_px: 0.5}', 'orbit: {&k a_px: 20.0, ae_px: 0.5}')
    with pytest.raises(ValueError, match='anchors or aliases'):
        convert_text(scene)
