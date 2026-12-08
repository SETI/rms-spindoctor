"""The ellipsoid path's shape cache and its limb roughness.

Each body's drawing is cached at the reference center until the cache is cleared.  A
rough body's limb is the average of its drawings over the roughness's outline heights.
"""

import hashlib
import math
from typing import Any

import numpy as np
import pytest
from scipy.special import erfc

from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import default_limb_roughness_rms
from spindoctor.sim.scene.validate import parse_body
from spindoctor.support.types import NDArrayFloatType

# A flat-lit sphere of radius 100 px whose limb crosses the middle row at u = 228.
_LIMB_U = 228.0


def _middle_row(
    roughness_rms: float | None, *, name: str = 'b', radius_px: float = 100.0
) -> NDArrayFloatType:
    """The middle row of a fully lit Lommel-Seeliger sphere, which renders flat at 0 phase.

    Parameters:
        roughness_rms: The body's ``limb_roughness_rms``, or None to leave the key out.
        name: The body's name.
        radius_px: The body's radius, in pixels.
    """
    params: dict[str, object] = {
        'name': name,
        'center_v': 64.0,
        'center_u': radius_px + 28.0,
        'semi_a_px': radius_px,
        'semi_b_px': radius_px,
        'semi_c_px': radius_px,
        'phase_angle': 0.0,
        'photometric_law': 'lommel_seeliger',
    }
    if roughness_rms is not None:
        params['limb_roughness_rms'] = roughness_rms
    img = np.zeros((128, int(2 * radius_px + 56)))
    body_render.render_single_body(
        img, parse_body(params), 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape)
    )
    row: NDArrayFloatType = img[64]
    return row


def _rise_width(row: NDArrayFloatType) -> float:
    """The distance over which the row falls from 90% to 10% of the disc's level."""
    level = row[128]
    u = np.arange(row.size) + 0.5
    falling = slice(150, 250)
    # The row falls monotonically past the disc, so interpolate on the reversed run.
    inner = float(np.interp(0.9, row[falling][::-1] / level, u[falling][::-1]))
    outer = float(np.interp(0.1, row[falling][::-1] / level, u[falling][::-1]))
    return outer - inner


def test_roughness_nodes_weights_sum_to_one() -> None:
    """The heights' weights add up to 1."""
    _heights, weights = body_render.roughness_nodes(1.0)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)


def test_roughness_nodes_spacing_is_half_a_pixel() -> None:
    """A 1 px roughness is drawn at heights half a pixel apart."""
    heights, _weights = body_render.roughness_nodes(1.0)
    assert float(np.diff(heights)[0]) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize('sigma_px', [0.05, 0.1, 0.17, 0.3, 1.0, 5.0, 50.0])
def test_roughness_nodes_rms_matches_the_commanded_rms(sigma_px: float) -> None:
    """The weighted RMS of the heights is within 5 percent of one RMS across the range."""
    heights, weights = body_render.roughness_nodes(sigma_px)
    assert float(np.sqrt(np.sum(weights * heights**2))) == pytest.approx(1.0, rel=0.05)


def test_roughness_nodes_tiny_roughness_draws_once() -> None:
    """A roughness under a twentieth of a pixel draws the body once, at height 0."""
    heights, _weights = body_render.roughness_nodes(0.04)
    assert heights.tolist() == [0.0]


def test_roughness_nodes_cap_the_drawings() -> None:
    """A roughness too large for half-pixel steps is drawn at the most heights allowed."""
    heights, _weights = body_render.roughness_nodes(200.0)
    assert heights.size == body_render.ROUGHNESS_MAX_NODES


def test_rough_limb_stays_smooth_above_the_old_node_cap() -> None:
    """A 6 px roughness, past a 25-node cap, still ramps as a smooth Gaussian."""
    row = _middle_row(0.01, radius_px=600.0)
    limb_u = 2 * 600.0 + 28.0
    u = np.arange(row.size) + 0.5
    expected = 0.5 * erfc((u - limb_u) / (6.0 * math.sqrt(2.0)))
    window = slice(int(limb_u) - 40, int(limb_u) + 40)
    assert float(np.max(np.abs(row[window] / row[628] - expected[window]))) < 0.005


def test_rough_limb_lifts_light_past_the_smooth_limb() -> None:
    """The pixel just past the smooth limb is dark on a smooth body and lit on a rough one."""
    smooth = _middle_row(0.0)
    rough = _middle_row(0.01)
    assert smooth[int(_LIMB_U) + 1] == 0.0
    assert rough[int(_LIMB_U) + 1] > 0.05 * rough[128]


def test_rough_limb_widens_by_the_roughness() -> None:
    """A 1 px roughness widens the 90-10% fall to about 2.56 px, its Gaussian width."""
    width = _rise_width(_middle_row(0.01))
    assert width == pytest.approx(2.563, rel=0.1)


def test_rough_limb_keeps_the_disc_center() -> None:
    """The disc's center renders the same with and without roughness."""
    assert _middle_row(0.01)[128] == pytest.approx(_middle_row(0.0)[128], rel=1e-12)


def test_rough_limb_keeps_the_light() -> None:
    """The roughness moves light across the limb without adding or removing it."""
    assert float(_middle_row(0.01).sum()) == pytest.approx(float(_middle_row(0.0).sum()), rel=1e-3)


def _render_body() -> None:
    """Render one smooth body, index 3, at oversample 2 onto a 64 x 96 frame."""
    params = {'name': 'b', 'semi_a_px': 20.0, 'semi_b_px': 18.0, 'semi_c_px': 16.0}
    img = np.zeros((64, 96))
    body_render.render_single_body(
        img,
        parse_body(params),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        body_index=3,
        grid=RenderGrid((img.shape[0] // 2, img.shape[1] // 2), 2),
    )


def test_named_body_takes_its_published_roughness() -> None:
    """A body named for a body in the published table renders with that roughness."""
    published = default_limb_roughness_rms('IAPETUS')
    np.testing.assert_array_equal(_middle_row(None, name='Iapetus'), _middle_row(published))


def test_named_body_published_roughness_is_not_zero() -> None:
    """The published default of the named body does soften the limb."""
    assert not np.array_equal(_middle_row(None, name='Iapetus'), _middle_row(0.0))


def test_named_body_explicit_roughness_overrides_the_published_one() -> None:
    """A scene's own ``limb_roughness_rms`` replaces the named body's published value."""
    np.testing.assert_array_equal(_middle_row(0.0, name='Iapetus'), _middle_row(0.0))


def test_unlisted_body_stays_smooth() -> None:
    """A body whose name has no published roughness renders as a smooth one."""
    np.testing.assert_array_equal(_middle_row(None, name='Hyperion'), _middle_row(0.0))


def test_clear_ellipsoid_shape_caches_empties_the_shape_cache() -> None:
    """After a body is drawn, clearing leaves the ellipsoid shape cache empty."""
    _render_body()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize > 0
    body_render.clear_ellipsoid_shape_caches()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize == 0


def _large_body_digest(params: dict[str, Any], *, margin: int) -> str:
    """The SHA-256 of the image a body of 14 px or more draws on a 96 px frame.

    Parameters:
        params: The body's keys, besides its name and photometry.
        margin: How many pixels the image extends past the frame on each side.
    """
    body = {'name': 'B', 'phase_angle': 40.0, **params}
    if params.get('shape_model') != 'polyhedral_mesh':
        body['photometric_law'] = 'lommel_seeliger'
    grid = RenderGrid((96, 96))
    img = np.full((96 + 2 * margin, 96 + 2 * margin), 0.01)
    body_render.render_single_body(
        img, parse_body(body), 0.0, shift_u=0.0, body_streams_seed=7, grid=grid, margin=margin
    )
    return hashlib.sha256(img.tobytes()).hexdigest()


# Each digest is that of the image the renderer on main draws, so a body that is not small
# draws the same bytes as it did.
_LARGE_BODY_DIGESTS: dict[str, tuple[dict[str, Any], int, str]] = {
    'sphere': (
        {
            'center_v': 40.3,
            'center_u': 44.7,
            'semi_a_px': 20.0,
            'semi_b_px': 20.0,
            'semi_c_px': 20.0,
        },
        0,
        'baaa035227d9bb934c42a5c11874edc697de242e081d931acd3299ec9b163471',
    ),
    'cratered_rolled_ellipsoid': (
        {
            'center_v': 30.3,
            'center_u': 50.7,
            'semi_a_px': 25.0,
            'semi_b_px': 12.0,
            'semi_c_px': 12.0,
            'rotation_z': 33.0,
            'crater_fill': 0.3,
        },
        6,
        'b6c76a9c06c469b3fa10fd7ff4def2d583feca1065602110e279eb8cf755039b',
    ),
    'hazy_body': (
        {
            'center_v': 45.0,
            'center_u': 45.0,
            'semi_a_px': 14.0,
            'semi_b_px': 14.0,
            'semi_c_px': 14.0,
            'atmosphere': {'scale_height_px': 3.0, 'tau_ref': 1.5, 'g': 0.6},
        },
        0,
        'ee82754ca75ba997a3f8f877049e4997658d9c03dba2902625a4085fb83b7a25',
    ),
    'body_past_the_frame': (
        {
            'center_v': -10.3,
            'center_u': 50.7,
            'semi_a_px': 60.0,
            'semi_b_px': 60.0,
            'semi_c_px': 60.0,
        },
        0,
        '1df451b82da7a8c6a2854f7673ab353df64d6a5d7d87f8ff98bb3c1a640fb683',
    ),
    'mesh': (
        {
            'center_v': 40.3,
            'center_u': 40.7,
            'semi_a_px': 16.0,
            'semi_b_px': 12.0,
            'semi_c_px': 10.0,
            'shape_model': 'polyhedral_mesh',
        },
        0,
        'acd141060e7a38ab68e206683def59699b192e9dca138974b21b4c198b323d29',
    ),
}


@pytest.mark.parametrize('case', sorted(_LARGE_BODY_DIGESTS))
def test_a_body_that_is_not_small_draws_the_bytes_it_always_drew(case: str) -> None:
    """A body of 14 px or more, whose factor is 1, is drawn exactly as it was on main."""
    params, margin, digest = _LARGE_BODY_DIGESTS[case]
    assert _large_body_digest(params, margin=margin) == digest
