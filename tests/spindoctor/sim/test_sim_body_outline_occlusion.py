"""A body occludes by its solid outline, never by how bright it renders.

A star or a farther body behind any part of a body's outline is hidden: behind
the unlit side of a crescent, and behind a pixel a surface stage renders black,
such as a transit's full umbra.  The body's mask, which drives the truth maps,
covers those pixels too.
"""

from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from tests.spindoctor.sim.scenes import frame_scene, pixels_to_km, star_entry

from spindoctor.sim.render.driver import render_scene

_SIZE = 128
_CENTER = 64.0


def _body(**extra: Any) -> dict[str, Any]:
    """A 60 px sphere at the frame center, nearer than any other body."""
    return {
        'name': 'NEAR',
        'center_v': _CENTER,
        'center_u': _CENTER,
        'semi_a_km': pixels_to_km(30.0, 1.0e6),
        'semi_b_km': pixels_to_km(30.0, 1.0e6),
        'semi_c_km': pixels_to_km(30.0, 1.0e6),
        'range_km': 1.0e6,
        **extra,
    }


def _umbra_body() -> dict[str, Any]:
    """The sphere with a fully dark transit shadow over its center."""
    return _body(
        transits=[{'shadow': {'dv_px': 0.0, 'du_px': 0.0, 'radius_px': 8.0, 'darkness': 1.0}}]
    )


def _scene(*bodies: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """A noiseless coiss_nac frame holding ``bodies``."""
    return frame_scene(size=_SIZE, exposure_sec=1.0, bodies=list(bodies), **extra)


def _star_light(scene: dict[str, Any], v: float, u: float) -> float:
    """The most light a bright star at ``(v, u)`` adds to ``scene``'s render."""
    without, _meta = render_scene(scene)
    with_star, _meta = render_scene({**scene, 'stars': [star_entry(v, u, 2.0)]})
    return float(np.max(with_star - without))


def test_a_full_umbra_renders_black_inside_the_body() -> None:
    """The fixture's umbra really is black, so the tests below probe a zero pixel."""
    image, _meta = render_scene(_scene(_umbra_body()))
    sky, _meta = render_scene(_scene())
    assert image[64, 64] == sky[64, 64]


def test_the_body_mask_covers_a_full_umbra() -> None:
    """A black umbra pixel still belongs to the body's mask."""
    _image, meta = render_scene(_scene(_umbra_body()))
    assert bool(meta['body_masks'][0][64, 64])


def test_a_star_behind_a_full_umbra_is_hidden() -> None:
    """A star stated behind the umbra adds no light to the frame."""
    assert _star_light(_scene(_umbra_body()), 64.5, 64.5) == 0.0


def test_a_farther_body_behind_a_full_umbra_is_hidden() -> None:
    """A larger, farther body behind the umbra doesn't show through it."""
    far = {**_body(name='FAR', semi_a_km=50.0, semi_b_km=50.0, semi_c_km=50.0), 'range_km': 5.0e6}
    alone, _meta = render_scene(_scene(_umbra_body()))
    stacked, _meta = render_scene(_scene(_umbra_body(), far))
    assert stacked[64, 64] == alone[64, 64]


@pytest.mark.parametrize(
    'extra',
    [{}, {'photometric_law': 'minnaert'}, {'limb_relief_rms': 0.03}],
    ids=['lambert', 'minnaert', 'relief'],
)
def test_a_star_behind_a_crescents_unlit_side_is_hidden(extra: dict[str, Any]) -> None:
    """A star behind the dark side of a 150 degree crescent adds no light."""
    crescent = _body(**extra)
    sun = {'illumination_angle': 0.0, 'phase_angle': 150.0}
    scene = _scene(crescent, sun=sun)
    image, meta = render_scene(scene)
    sky, _meta = render_scene(_scene(sun=sun))
    assert bool(meta['body_masks'][0][76, 64])
    assert image[76, 64] == sky[76, 64]
    assert _star_light(scene, 76.5, 64.5) == 0.0


def _relief_outline_pixel(kind: str) -> tuple[int, int]:
    """A pixel where the relief outline departs from the sphere's 30 px ellipse.

    A ``notch`` lies more than half a pixel inside the ellipse but outside the
    relief outline; a ``bump`` lies more than half a pixel outside the ellipse
    and so far inside the outline that its eight neighbors belong to the body too,
    so the outline covers it wholly.
    """
    _image, meta = render_scene(_scene(_body(limb_relief_rms=0.03)))
    mask = meta['body_masks'][0]
    offsets = np.arange(_SIZE) + 0.5 - _CENTER
    radius = np.sqrt(offsets[:, None] ** 2 + offsets[None, :] ** 2)
    found = np.argwhere(
        ~mask & (radius < 29.5)
        if kind == 'notch'
        else mask & (radius > 30.5) & ndimage.binary_erosion(mask, np.ones((3, 3), dtype=bool))
    )
    assert len(found) > 0
    return int(found[0][0]), int(found[0][1])


@pytest.mark.parametrize(('kind', 'visible'), [('notch', True), ('bump', False)])
def test_relief_moves_the_occluding_outline_off_the_ellipse(kind: str, visible: bool) -> None:
    """A star in a relief notch shows, and one behind a relief bump is hidden."""
    scene = _scene(_body(limb_relief_rms=0.03))
    v, u = _relief_outline_pixel(kind)
    without, _meta = render_scene(scene)
    with_star, _meta = render_scene(
        {
            **scene,
            'stars': [star_entry(v + 0.5, u + 0.5, 2.0)],
        }
    )
    assert bool(with_star[v, u] > without[v, u]) == visible
