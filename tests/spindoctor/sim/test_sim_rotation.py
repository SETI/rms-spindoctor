"""Camera-roll rendering and the per-scene ``fit_camera_rotation`` override.

A planted camera roll rotates the rendered scene about the boresight, the frame's
uv center after the planted offset has moved the camera; the simulated star
NavModel predicts the unrolled geometry, so a star technique recovers the roll.
These tests cover the renderer geometry (a star lands at its analytically rotated
position; a ring system's rendered pattern turns with the roll, measured against a
quarter turn of the array itself; a star, a ring and a body placed alike turn about
one point; under a roll and an offset each lands where a turn about the boresight
puts it) and the scene-level ``fit_camera_rotation`` override that lets a scene
exercise the 3-DoF path on any emulated camera, independent of that camera's real
rotation-fitting flag.
"""

import copy
import math
from collections.abc import Callable

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    frame_scene,
    quiet_noise,
    ring_system_block,
    star_entry,
    with_ring_planet,
    zero_bias,
)

from spindoctor.nav_orchestrator.instrument_config import instrument_settings_from_obs
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.driver import render_scene

_SIZE = 128


def _noiseless_params(**overrides: object) -> dict[str, object]:
    """coiss_nac sim params with detector noise suppressed for exact geometry.

    A ring system in the overrides gains the small planet it circles.
    """
    params = frame_scene(
        size=_SIZE,
        seed=7,
        exposure_sec=1.0,
        offset_v=0.0,
        offset_u=0.0,
        bodies=[],
        noise=quiet_noise(),
        detector=zero_bias(),
    )
    params.update(overrides)
    return with_ring_planet(params)


def _centroid(img: np.ndarray) -> tuple[float, float]:
    """Brightness-weighted centroid of a single-source image."""
    ys, xs = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    weights = np.clip(img - np.median(img), 0.0, None)
    total = float(weights.sum())
    return float((ys * weights).sum() / total), float((xs * weights).sum() / total)


def test_roll_rotates_star_about_boresight() -> None:
    """A 90 deg roll lands a star at its analytically rotated position.

    A scene states a position as a pixel corner, so the star at ``(40.5, 90.5)``
    is ``(-23.5, 26.5)`` from the frame's uv center ``(64, 64)``; a +90 deg roll
    (matrix ``[[0, -1], [1, 0]]`` in ``(v, u)``) maps that to ``(-26.5, -23.5)``,
    putting the star at uv ``(37.5, 40.5)`` -- the center of pixel ``(37, 40)``,
    which is where the rendered centroid must land.
    """
    params = _noiseless_params(
        offset_rotation_deg=90.0,
        stars=[star_entry(40.5, 90.5, 2.0)],
    )
    img, _meta = render_scene(params)
    centroid_v, centroid_u = _centroid(img)
    assert abs(centroid_v - 37.0) < 0.05
    assert abs(centroid_u - 40.0) < 0.05


def test_zero_roll_leaves_star_in_place() -> None:
    """A zero roll renders the star at its catalog position (no displacement)."""
    params = _noiseless_params(
        offset_rotation_deg=0.0,
        stars=[star_entry(40.5, 90.5, 2.0)],
    )
    img, _meta = render_scene(params)
    centroid_v, centroid_u = _centroid(img)
    assert abs(centroid_v - 40.0) < 0.05
    assert abs(centroid_u - 90.0) < 0.05


def test_star_record_keeps_unrolled_position() -> None:
    """The emitted star record carries the unrolled catalog ``(v, u)``.

    The roll is applied to the rendered image only; the NavModel must predict the
    unrolled geometry so a technique recovers the roll rather than canceling it.
    The record states the position in the scene's own pixel corner coordinates.
    """
    params = _noiseless_params(
        offset_rotation_deg=30.0,
        stars=[star_entry(40.5, 90.5, 2.0)],
    )
    _img, meta = render_scene(params)
    star = meta['stars'][0]
    assert star.v == 40.5
    assert star.u == 90.5


_CHIRAL_RING_SYSTEM = ring_system_block(
    44.0,
    76.0,
    [
        {
            'kind': 'ringlet',
            'tau': 1.0,
            'width_km': 6.0,
            'orbit': {
                'a_km': 25.0,
                'ae_km': 1.0,
                'long_peri_deg': 15.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
    ],
    opening_deg_obs=35.0,
    node_deg=20.0,
)


def test_roll_turns_the_whole_ring_pattern_a_quarter_turn() -> None:
    """A +90 deg roll of a ring system reproduces a quarter turn of the rendered array.

    ``np.rot90`` turns an array a quarter turn about its own center, the pixel
    centric coordinate ``(size - 1) / 2``.  That is the same point in the frame
    as the geometry layer's pixel corner frame center ``size / 2``, because both
    the pivot and every rotated position carry the same half pixel between the
    two coordinate systems and a pivot rotation is unchanged by translating
    pivot and point alike.  So the anchor is numpy's own array rotation rather
    than any arithmetic the renderer owns: a +90 deg roll must land the rendered
    ring on the quarter turned unrolled render, bit for bit.

    The equality is exact because the detector emits whole DN and a quarter turn
    maps the pixel lattice onto itself.  It pins the sense of the rotation (the
    other quarter turn is ``np.rot90(..., 3)``), the pivot (moving it half a
    pixel displaces the pattern a whole pixel at this angle), and that the roll
    turns the ring's node angle along with its center -- rotating the center
    alone leaves the pattern's orientation behind and the arrays part company.
    The ringlet is inclined and eccentric so that the fixture is chiral, which
    the second assertion states outright: a pattern equal to its own half turn
    would satisfy the first assertion under either sense of the roll.
    """
    # The generic camera's shutter has no offset, so every column is exposed alike and
    # the quarter turn has no column-to-column exposure difference to carry along.
    rolled, _rolled_meta = render_scene(
        _noiseless_params(
            instrument='generic', offset_rotation_deg=90.0, ring_system=_CHIRAL_RING_SYSTEM
        )
    )
    unrolled, _unrolled_meta = render_scene(
        _noiseless_params(
            instrument='generic', offset_rotation_deg=0.0, ring_system=_CHIRAL_RING_SYSTEM
        )
    )
    assert not np.array_equal(unrolled, np.rot90(unrolled, 2))
    np.testing.assert_array_equal(rolled, np.rot90(unrolled, 1))


def _perspective(ring_system: dict[str, object]) -> dict[str, object]:
    """The ring system seen in perspective from 200 ring-plane pixels away.

    The frame's plate scale is set (see :func:`_perspective_params`) so that one pixel
    spans 1/200 radian, and the range of 200 km then gives 1 km per ring-plane pixel.
    At that distance the 25 px ringlet's near side is drawn about a quarter wider than its
    far side, and the system's center sits off the optical axis.
    """
    system = copy.deepcopy(ring_system)
    system['range_km'] = 200.0
    return system


def _perspective_params(**overrides: object) -> dict[str, object]:
    """Noiseless params whose plate scale is 1/200 radian per pixel (see ``_perspective``)."""
    detector = zero_bias()
    detector['sky_pixel_scale_arcsec'] = math.degrees(1.0 / 200.0) * 3600.0
    return _noiseless_params(detector=detector, **overrides)


def test_roll_turns_a_perspective_ring_pattern_a_quarter_turn() -> None:
    """A +90 deg roll turns a perspective ring system's render a quarter turn, bit for bit.

    The roll turns the camera about its optical axis, so the line of sight to the ring
    center turns with the center and the perspective pattern turns as a whole.  Leaving
    the line of sight behind redraws the off-axis system from another direction.
    """
    system = _perspective(_CHIRAL_RING_SYSTEM)
    rolled, _rolled_meta = render_scene(
        _perspective_params(instrument='generic', offset_rotation_deg=90.0, ring_system=system)
    )
    unrolled, _unrolled_meta = render_scene(
        _perspective_params(instrument='generic', offset_rotation_deg=0.0, ring_system=system)
    )
    np.testing.assert_array_equal(rolled, np.rot90(unrolled, 1))


def test_offset_moves_a_perspective_ring_pattern_as_a_whole() -> None:
    """A whole-pixel planted offset moves a perspective ring system's render unchanged.

    The navigator models a pointing error as a translation, so the planted offset moves
    the perspective pattern without redrawing it, as it moves every other object.
    """
    system = _perspective(_CHIRAL_RING_SYSTEM)
    moved, _moved_meta = render_scene(
        _perspective_params(instrument='generic', offset_v=4.0, offset_u=-3.0, ring_system=system)
    )
    still, _still_meta = render_scene(_perspective_params(instrument='generic', ring_system=system))
    np.testing.assert_array_equal(moved[4:, :-3], still[:-4, 3:])


def _ring_system_at(center_v: float, center_u: float) -> dict[str, object]:
    """A face-on circular ringlet centered on ``(center_v, center_u)``."""
    feature = {'kind': 'ringlet', 'tau': 1.0, 'width_km': 4.0, 'orbit': {'a_km': 20.0}}
    return ring_system_block(center_v, center_u, [feature])


def _sphere_at(center_v: float, center_u: float) -> dict[str, object]:
    """A head-on lit sphere centered on ``(center_v, center_u)``."""
    return {
        'center_v': center_v,
        'center_u': center_u,
        'semi_a_km': 10.0,
        'range_km': 166000.0,
        'semi_b_km': 10.0,
        'semi_c_km': 10.0,
    }


_PIVOT_PROBE_V = 40.5
_PIVOT_PROBE_U = 90.5
# A +90 deg roll is the sharpest probe of the pivot: it maps the pixel lattice
# onto itself, so the rasterized ring and sphere centroids carry no
# discretization bias to confuse the comparison, and it turns a half-pixel split
# between two pivots into a full pixel of disagreement.
_PIVOT_PROBE_ROLL_DEG = 90.0
_PIVOT_TOLERANCE_PX = 0.01

_GEOMETRY_FACTORIES: dict[str, Callable[[], dict[str, object]]] = {
    'ring': lambda: {'ring_system': _ring_system_at(_PIVOT_PROBE_V, _PIVOT_PROBE_U)},
    'body': lambda: {'bodies': [_sphere_at(_PIVOT_PROBE_V, _PIVOT_PROBE_U)]},
}


@pytest.mark.parametrize(
    'make_geometry', list(_GEOMETRY_FACTORIES.values()), ids=list(_GEOMETRY_FACTORIES)
)
def test_roll_turns_stars_and_geometry_about_one_point(
    make_geometry: Callable[[], dict[str, object]],
) -> None:
    """A rolled star and a rolled ring / sphere placed alike land on one another.

    Each source is placed at the same scene position and rolled by the same angle
    in its own scene, so the two rendered centroids coincide only if both paths
    turn about the same point.  Reading ``size / 2`` as a pixel centric
    coordinate for the star field while the geometry reads it as a pixel corner
    pivots the star field half a detector pixel away from the geometry, which at
    this roll angle separates the two centroids by a full pixel.

    Parameters:
        make_geometry: Builds the scene keys placing the ring or sphere.
    """
    star_img, _star_meta = render_scene(
        _noiseless_params(
            offset_rotation_deg=_PIVOT_PROBE_ROLL_DEG,
            stars=[star_entry(_PIVOT_PROBE_V, _PIVOT_PROBE_U, 2.0)],
        )
    )
    star_v, star_u = _centroid(star_img)
    geometry_img, _geometry_meta = render_scene(
        _noiseless_params(offset_rotation_deg=_PIVOT_PROBE_ROLL_DEG, **make_geometry())
    )
    geometry_v, geometry_u = _centroid(geometry_img)
    assert abs(geometry_v - star_v) < _PIVOT_TOLERANCE_PX
    assert abs(geometry_u - star_u) < _PIVOT_TOLERANCE_PX


# A roll and an offset large enough that a turn about the frame center before the
# offset lands every object 2 * |d| * sin(roll / 2), about 14.8 px, from where a turn
# about the boresight puts it.
_BORESIGHT_ROLL_DEG = 25.0
_BORESIGHT_OFFSET_V = 17.3
_BORESIGHT_OFFSET_U = -29.6
_BORESIGHT_PROBE_V = 52.5
_BORESIGHT_PROBE_U = 80.5
_BORESIGHT_TOLERANCE_PX = 0.05
# A star off a pixel center deposits on a 2 x 2 patch, whose whole-DN centroid sits
# up to 0.3 px off; a PSF spreads every object enough to centroid within 0.003 px.
_BORESIGHT_OPTICS = {'psf': {'sigma_v': 1.5, 'sigma_u': 1.5, 'w': 0.0}}


def _turned_about_the_boresight(v: float, u: float) -> tuple[float, float]:
    """The pixel the roll and offset put a scene position ``(v, u)`` at the center of.

    Measured from the frame center, a position ``x`` lands at ``R (x + d)``, ``R``
    the roll and ``d`` the offset.  A scene position is a pixel corner, so the
    pixel centric centroid sits half a pixel lower.
    """
    center = _SIZE / 2.0
    rel_v = v - center + _BORESIGHT_OFFSET_V
    rel_u = u - center + _BORESIGHT_OFFSET_U
    roll = math.radians(_BORESIGHT_ROLL_DEG)
    turned_v = math.cos(roll) * rel_v - math.sin(roll) * rel_u
    turned_u = math.sin(roll) * rel_v + math.cos(roll) * rel_u
    return center + turned_v - 0.5, center + turned_u - 0.5


_BORESIGHT_FACTORIES: dict[str, Callable[[], dict[str, object]]] = {
    'star': lambda: {'stars': [star_entry(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U, 2.0)]},
    'body': lambda: {'bodies': [_sphere_at(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U)]},
    'ring': lambda: {'ring_system': _ring_system_at(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U)},
    # A smear that applies to stars only, and no stars: the body goes through the
    # per-class layer path instead of the plain composite.
    'body_in_a_layer': lambda: {
        'bodies': [_sphere_at(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U)],
        'optics': {
            **_BORESIGHT_OPTICS,
            'smear': [{'dv_px': 3.0, 'du_px': 8.0, 'object_class': 'stars'}],
        },
    },
    # A smear that applies to bodies only, and no bodies: the separately rendered
    # star layer replaces the composite's star plane.
    'star_in_a_layer': lambda: {
        'stars': [star_entry(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U, 2.0)],
        'optics': {
            **_BORESIGHT_OPTICS,
            'smear': [{'dv_px': 3.0, 'du_px': 8.0, 'object_class': 'bodies'}],
        },
    },
}


@pytest.mark.parametrize(
    'make_object', list(_BORESIGHT_FACTORIES.values()), ids=list(_BORESIGHT_FACTORIES)
)
def test_roll_turns_about_the_boresight_after_the_offset(
    make_object: Callable[[], dict[str, object]],
) -> None:
    """Under a roll and a large offset, each object lands at ``R (x + d)``.

    The boresight is the frame center after the offset has moved the camera, so the
    roll turns a position ``x`` from the frame center to ``R (x + d)``.  Turning
    about the frame center and then adding the offset, ``R x + d``, puts each object
    about 14.8 px away.

    Parameters:
        make_object: Builds the scene keys placing the star, sphere, or ring, and
            any optics the case needs in place of the default.
    """
    img, _meta = render_scene(
        _noiseless_params(
            offset_v=_BORESIGHT_OFFSET_V,
            offset_u=_BORESIGHT_OFFSET_U,
            offset_rotation_deg=_BORESIGHT_ROLL_DEG,
            **{'optics': _BORESIGHT_OPTICS, **make_object()},
        )
    )
    centroid_v, centroid_u = _centroid(img)
    expected_v, expected_u = _turned_about_the_boresight(_BORESIGHT_PROBE_V, _BORESIGHT_PROBE_U)
    assert abs(centroid_v - expected_v) < _BORESIGHT_TOLERANCE_PX
    assert abs(centroid_u - expected_u) < _BORESIGHT_TOLERANCE_PX


def test_fit_camera_rotation_override_enables_3dof() -> None:
    """The scene override turns on rotation fitting for an emulated coiss_nac."""
    obs = ObsSim.from_file(
        '/tmp/rot_override.json',
        sim_params=_noiseless_params(fit_camera_rotation=True),
    )
    assert instrument_settings_from_obs(obs).fit_camera_rotation is True


def test_fit_camera_rotation_defaults_to_instrument() -> None:
    """Without the override the obs uses the instrument's own flag (coiss: off)."""
    obs = ObsSim.from_file('/tmp/rot_default.json', sim_params=_noiseless_params())
    assert instrument_settings_from_obs(obs).fit_camera_rotation is False
