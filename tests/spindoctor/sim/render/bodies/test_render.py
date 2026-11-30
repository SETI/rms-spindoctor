"""The ellipsoid path's shape cache and its limb roughness.

Each body's drawing is cached at the reference center until the cache is cleared.  A
rough body's limb is the average of its drawings over the roughness's outline heights.
"""

import numpy as np
import pytest

from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.scene.validate import parse_body
from spindoctor.support.types import NDArrayFloatType

# A flat-lit sphere of radius 100 px whose limb crosses the middle row at u = 228.
_LIMB_U = 228.0


def _middle_row(roughness_rms: float) -> NDArrayFloatType:
    """The middle row of a fully lit Lommel-Seeliger sphere, which renders flat at 0 phase."""
    params = {
        'name': 'b',
        'center_v': 64.0,
        'center_u': 128.0,
        'semi_a_px': 100.0,
        'semi_b_px': 100.0,
        'semi_c_px': 100.0,
        'phase_angle': 0.0,
        'photometric_law': 'lommel_seeliger',
        'limb_roughness_rms': roughness_rms,
    }
    img = np.zeros((128, 256))
    body_render.render_single_body(img, parse_body(params), 0.0, shift_u=0.0, body_streams_seed=7)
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
    heights, _weights = body_render.roughness_nodes(50.0)
    assert heights.size == body_render.ROUGHNESS_MAX_NODES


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
        oversample=2,
    )


def test_clear_ellipsoid_shape_caches_empties_the_shape_cache() -> None:
    """After a body is drawn, clearing leaves the ellipsoid shape cache empty."""
    _render_body()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize > 0
    body_render.clear_ellipsoid_shape_caches()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize == 0
