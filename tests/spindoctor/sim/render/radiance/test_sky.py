"""The background sky drawn across the margin around the frame.

The render draws the scene past the frame edge, as far as the optics carry light into
the frame.  These tests check that the sky's stars there do not depend on how wide
that margin is, that the frame's own stars do not depend on it either, that the draw
repeats, and that a rolled sky is the unrolled sky turned with the frame, margin and
all.  They also check that clearing the sky's cache empties it.
"""

from typing import Any

import numpy as np
import pytest

from spindoctor.sim.render.radiance import sky as sky_module
from spindoctor.sim.render.radiance.sky import clear_sky_caches, render_sky_counts
from spindoctor.sim.render.radiance.stars import CoreBroadening
from spindoctor.sim.render.stages import RenderGrid

# A frame this size holds a few hundred sky stars at the density below.
_SIZE = 48

# A dense sky: about 250 stars per square degree at 60 arcsec per pixel.
_SKY: dict[str, float] = {
    'a': -1.0,
    'b': 0.34,
    'density_factor': 1.0,
    'pixel_scale_arcsec': 60.0,
    'faint_cutoff_mag': 10.0,
    'zero_point': 1000.0,
    'exposure_sec': 1.0,
    'diffuse_flux_per_px': 0.0,
}

# A flat count law: every star at the cutoff, about 100 stars per square degree.
_FLAT: dict[str, float] = {'a': 2.0, 'b': 0.0}


def _sky_plane(
    margin: int,
    *,
    rotation_deg: float = 0.0,
    bright_limit_mag: float | None = None,
    law: dict[str, float] | None = None,
) -> np.ndarray:
    """The sky field on a frame with a margin, at oversample 1.

    Parameters:
        margin: How many pixels the plane extends past the frame on each side.
        rotation_deg: The camera roll in degrees.
        bright_limit_mag: The brightest magnitude drawn, or None for no limit.
        law: Count-law values that replace the defaults, or None for the defaults.

    Returns:
        The point-source plane, the frame and its margin.
    """
    clear_sky_caches()
    plane = np.zeros((_SIZE + 2 * margin, _SIZE + 2 * margin), dtype=np.float64)
    sky: dict[str, Any] = dict(_SKY)
    sky.update(law or {})
    render_sky_counts(
        plane,
        seed=7,
        grid=RenderGrid((_SIZE, _SIZE)),
        psf_sigma=0.0,
        bright_limit_mag=bright_limit_mag,
        rotation_deg=rotation_deg,
        margin=margin,
        **sky,
    )
    return plane


def test_clear_sky_caches_empties_the_sky_cache() -> None:
    """After a render fills it, clearing leaves the sky-count cache empty."""
    _sky_plane(0)
    assert sky_module._render_sky_counts_cached.cache_info().currsize > 0
    clear_sky_caches()
    assert sky_module._render_sky_counts_cached.cache_info().currsize == 0


def test_margin_stars_do_not_depend_on_the_margin_width() -> None:
    """A margin one pixel wider adds stars in that pixel and changes no other star.

    A star just outside the narrow plane still puts part of its light on the plane's
    outermost pixels, so the narrow plane is the wide one cut down, edge pixels
    included.
    """
    narrow = _sky_plane(8)
    wide = _sky_plane(9)
    assert np.array_equal(narrow, wide[1:-1, 1:-1])


def test_rolled_margin_stars_do_not_depend_on_the_margin_width() -> None:
    """A rolled sky with a wider margin holds the narrower rolled sky, edges included."""
    narrow = _sky_plane(8, rotation_deg=30.0)
    wide = _sky_plane(9, rotation_deg=30.0)
    assert np.array_equal(narrow, wide[1:-1, 1:-1])


def test_margin_holds_sky_stars() -> None:
    """The margin gets its own sky stars, beyond the reach of the frame stars' light.

    A frame star's bilinear share reaches one pixel past the frame, so the rows
    farther out hold only the margin's own stars.
    """
    assert float(_sky_plane(8)[:6, :].sum()) > 0.0


def test_frame_stars_do_not_depend_on_the_margin() -> None:
    """The frame's sky is the one a frame without a margin draws, edge pixels included.

    A star less than a pixel outside the frame lights the frame's outermost pixels
    whether or not the plane has a margin.
    """
    framed = _sky_plane(8)[8:-8, 8:-8]
    plain = _sky_plane(0)
    assert np.array_equal(framed, plain)


def test_margin_sky_repeats() -> None:
    """The same scene draws the same margin sky every time."""
    assert np.array_equal(_sky_plane(8), _sky_plane(8))


def test_rolled_sky_is_the_unrolled_sky_turned_margin_included() -> None:
    """A quarter-turn roll renders the unrolled sky, margin and all, turned a quarter turn."""
    unrolled = _sky_plane(8)
    rolled = _sky_plane(8, rotation_deg=90.0)
    difference = np.abs(rolled - np.rot90(unrolled, 1)).max()
    assert difference / unrolled.max() < 1e-9


def test_the_sampler_draws_between_the_bright_limit_and_the_faint_cutoff() -> None:
    """Every sampled magnitude lies in the range of the bright limit and the faint cutoff."""
    rng = np.random.default_rng(3)
    mags, _, _ = sky_module._draw_sky_stars(
        rng, 5000, (0.0, 10.0), (0.0, 10.0), b=0.34, bright_mag=8.0, faint_cutoff_mag=10.0
    )
    assert mags.min() >= 8.0
    assert mags.max() <= 10.0


def test_a_bright_limit_at_the_faint_cutoff_draws_no_star() -> None:
    """With no magnitude range left between the limit and the cutoff, the sky is empty."""
    assert float(_sky_plane(0, bright_limit_mag=_SKY['faint_cutoff_mag']).sum()) == 0.0


def test_a_bright_limit_removes_the_bright_stars_from_the_field() -> None:
    """The stars brighter than the limit carry most of the flux, so the field's total falls."""
    assert _sky_plane(0, bright_limit_mag=9.5).sum() < 0.5 * _sky_plane(0).sum()


def test_a_flat_law_keeps_its_stars_under_a_brighter_bright_limit() -> None:
    """Every star of a flat law sits at the cutoff, fainter than the limit, so all stay."""
    flat = _sky_plane(0, law=_FLAT)
    assert flat.sum() > 0.0
    assert _sky_plane(0, law=_FLAT, bright_limit_mag=8.0).sum() == flat.sum()


def test_a_flat_law_loses_its_stars_to_a_limit_at_the_cutoff() -> None:
    """A bright limit at the cutoff leaves a flat law's equal-magnitude stars out."""
    plane = _sky_plane(0, law=_FLAT, bright_limit_mag=_SKY['faint_cutoff_mag'])
    assert float(plane.sum()) == 0.0


# A broadening whose onset lies well below the peak of a magnitude-0 star at the test zero
# point.  Its variance for that star is 19.6 px squared, a sigma of 4.4 px.
_BROADENING = CoreBroadening(peak_dn_per_flux=1.0, onset_peak_dn=20.0, slope_px2_per_dn=0.02)
_LIGHT = (_BROADENING, 1000.0, 1.0)


def _beyond_the_frame(
    mags: list[float], v: float, *, light: Any, density: float = 0.0
) -> tuple[Any, ...]:
    """The stars kept by the sky beyond the frame, from frame stars placed above the plane."""
    stars = (np.array(mags), np.full(len(mags), v), np.full(len(mags), 20.0))
    return sky_module._sky_beyond_the_frame(
        stars,
        (_SIZE, _SIZE),
        seed=7,
        star_density=density,
        b=0.34,
        bright_mag=-2.0,
        faint_cutoff_mag=10.0,
        rotation_deg=0.0,
        grid=RenderGrid((_SIZE, _SIZE)),
        psf_sigma=0.0,
        margin=0,
        shift=(0.0, 0.0),
        light=light,
    )


def test_a_bright_star_just_outside_the_plane_contributes_its_broadened_light() -> None:
    """A star whose broadening reaches the plane is kept, and a faint one at its place is not."""
    kept_mags, _kept_v, _kept_u = _beyond_the_frame([0.0, 10.0], -8.0, light=_LIGHT)
    assert kept_mags.tolist() == [0.0]


def test_a_bare_deposit_does_not_reach_a_star_that_far_outside_the_plane() -> None:
    """Without the camera's broadening the same star is outside the deposit's reach."""
    kept_mags, _kept_v, _kept_u = _beyond_the_frame([0.0, 10.0], -8.0, light=(None, 1000.0, 1.0))
    assert kept_mags.size == 0


def test_the_tiles_drawn_reach_as_far_as_the_brightest_star_is_broadened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tile range grows by the reach of the broadening at the bright magnitude."""
    reaches: list[tuple[tuple[float, float], tuple[float, float]]] = []
    real = sky_module._tile_stars

    def spy(size: Any, reach_v: Any, reach_u: Any, **kwargs: Any) -> Any:
        """Record the range to be covered by the tiles."""
        reaches.append((reach_v, reach_u))
        return real(size, reach_v, reach_u, **kwargs)

    monkeypatch.setattr(sky_module, '_tile_stars', spy)
    _beyond_the_frame([], -8.0, light=(None, 1000.0, 1.0), density=0.1)
    _beyond_the_frame([], -8.0, light=_LIGHT, density=0.1)
    bare, wide = reaches
    # A magnitude -2 star deposits 6.3 times the flux of a magnitude 0 one: its broadening
    # variance is 0.02 * (6310 - 20), which carries its light 4 * 11.2 + 1 pixels further.
    assert bare[0][0] - wide[0][0] == pytest.approx(46.0)
    assert wide[0][1] - bare[0][1] == pytest.approx(46.0)
