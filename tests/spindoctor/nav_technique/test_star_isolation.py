"""Tests for the isolation rule the star techniques share, and a saturated star's bleed."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import DrawGaussianStarFactory

from spindoctor.nav_technique._star_helpers import search_window_bounds
from spindoctor.nav_technique._star_isolation import (
    is_isolated_point_source,
    isolated_response,
    isolation_lookup,
)


def _half_invalid_response() -> np.ndarray:
    """Return a response of zeros, invalid left of column 20, with a peak of 5 at (20, 20)."""
    response = np.zeros((41, 41))
    response[:, :20] = -np.inf
    response[20, 20] = 5.0
    return response


def test_a_peak_with_too_little_of_its_annulus_valid_is_not_isolated() -> None:
    """A peak with about half of its annulus valid fails a 0.9 valid-fraction requirement."""
    isolated = isolated_response(
        _half_invalid_response(), inner_px=4, outer_px=6, max_ratio=0.5, min_valid_fraction=0.9
    )
    assert not isolated[20, 20]


def test_a_peak_with_enough_of_its_annulus_valid_is_isolated_on_the_valid_part() -> None:
    """The same peak passes a 0.3 requirement, judged on the valid pixels of its annulus."""
    isolated = isolated_response(
        _half_invalid_response(), inner_px=4, outer_px=6, max_ratio=0.5, min_valid_fraction=0.3
    )
    assert isolated[20, 20]


def _bleeding_star(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a star clipped over a 3 x 3 core, a seven-pixel bleed either side, and its mask."""
    image = np.zeros((120, 120), dtype=np.float64)
    draw_gaussian_star(image, (60.0, 60.0), peak_dn=6000.0, sigma=1.0)
    image[53:68, 60] = 3000.0
    image[53:68, 59] = 2500.0
    image = np.minimum(image, 2000.0)
    return image, image >= 2000.0


def _star_beside_a_ridge(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the bleeding star with a saturated row across its annulus, and its mask."""
    image, _ = _bleeding_star(draw_gaussian_star)
    image[64, 45:76] = 2000.0
    return image, image >= 2000.0


def _star_on_a_saturated_row(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a clipped star on a saturated row through its peak, and its mask."""
    image = np.zeros((120, 120), dtype=np.float64)
    draw_gaussian_star(image, (60.0, 60.0), peak_dn=3000.0, sigma=1.0)
    image[60, 30:90] = 3000.0
    image = np.minimum(image, 2000.0)
    return image, image >= 2000.0


def _star_on_an_unsaturated_track(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a star on a bright column with nothing saturated, and the empty mask."""
    image = np.zeros((120, 120), dtype=np.float64)
    draw_gaussian_star(image, (60.0, 60.0), peak_dn=100.0, sigma=1.0)
    image[50:71, 60] = 100.0
    return image, np.zeros(image.shape, dtype=bool)


def _isolated_at_star(image: np.ndarray, saturated: np.ndarray | None) -> bool:
    """Return :func:`is_isolated_point_source` for the star of :func:`_bleeding_star`."""
    return is_isolated_point_source(
        image,
        (60.0, 60.0),
        sigma_px=1.0,
        kernel_half_px=3,
        inner_px=4,
        outer_px=6,
        max_ratio=0.5,
        missing_mask_ext=None,
        saturated_mask_ext=saturated,
        min_energy_fraction=0.75,
        min_valid_fraction=0.5,
    )


def test_saturated_star_with_a_bleed_is_refused_without_the_saturation_mask(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The bleed's light crosses the annulus, so a star that is not known saturated fails."""
    image, _saturated = _bleeding_star(draw_gaussian_star)
    assert _isolated_at_star(image, None) is False


def test_saturated_star_is_isolated_once_its_own_bleed_is_left_out(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The saturated column through the core is the star's own light, not another source."""
    image, saturated = _bleeding_star(draw_gaussian_star)
    assert _isolated_at_star(image, saturated) is True


def test_saturated_star_beside_a_saturated_ridge_is_still_refused(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A saturated ridge across the annulus away from the star's column is not its bleed."""
    image, saturated = _star_beside_a_ridge(draw_gaussian_star)
    assert _isolated_at_star(image, saturated) is False


@pytest.mark.parametrize(
    ('peak_dn', 'neighbor_vu'), [(300.0, (63.0, 63.0)), (3000.0, (65.0, 62.0))]
)
def test_compactly_saturated_star_beside_a_neighbor_is_still_refused(
    draw_gaussian_star: DrawGaussianStarFactory,
    peak_dn: float,
    neighbor_vu: tuple[float, float],
) -> None:
    """A star saturated at one pixel or over a round core has no bleed, so a neighbor refuses it."""
    image = np.zeros((120, 120), dtype=np.float64)
    draw_gaussian_star(image, (60.0, 60.0), peak_dn=peak_dn, sigma=1.0)
    draw_gaussian_star(image, neighbor_vu, peak_dn=200.0, sigma=1.0)
    image = np.minimum(image, 255.0)
    assert _isolated_at_star(image, image >= 255.0) is False


def test_saturated_row_through_a_peak_is_not_its_own_bleed(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A bleed runs along a column, so a saturated row through a peak is not one."""
    image, saturated = _star_on_a_saturated_row(draw_gaussian_star)
    assert _isolated_at_star(image, saturated) is False


def test_unsaturated_track_through_a_star_stays_refused_with_a_saturation_mask(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A bright column no pixel of which is saturated is not a bleed, mask or no mask."""
    image, saturated = _star_on_an_unsaturated_track(draw_gaussian_star)
    assert _isolated_at_star(image, saturated) is False


def test_isolation_lookup_leaves_out_a_saturated_stars_bleed(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The window-wide test agrees with the one-detection test on a bleeding star."""
    image, saturated = _bleeding_star(draw_gaussian_star)
    assert _lookup_at_star(image, saturated) is True


@pytest.mark.parametrize(
    'scene', [_star_beside_a_ridge, _star_on_a_saturated_row, _star_on_an_unsaturated_track]
)
def test_isolation_lookup_refuses_light_that_is_not_the_stars_own_bleed(
    draw_gaussian_star: DrawGaussianStarFactory,
    scene: Callable[[DrawGaussianStarFactory], tuple[np.ndarray, np.ndarray]],
) -> None:
    """The window-wide test refuses what the one-detection test refuses."""
    image, saturated = scene(draw_gaussian_star)
    assert _lookup_at_star(image, saturated) is False


def _lookup_at_star(image: np.ndarray, saturated: np.ndarray) -> bool:
    """Return :func:`isolation_lookup` over a window about (60, 60), at (60, 60)."""
    bounds = search_window_bounds((60.0, 60.0), (20.0, 20.0), image.shape)
    assert bounds is not None
    lookup = isolation_lookup(
        image,
        bounds,
        sigma_px=1.0,
        kernel_half_px=3,
        inner_px=4,
        outer_px=6,
        max_ratio=0.5,
        missing_mask_ext=None,
        saturated_mask_ext=saturated,
        min_energy_fraction=0.75,
        min_valid_fraction=0.5,
    )
    return lookup((60.0, 60.0))
