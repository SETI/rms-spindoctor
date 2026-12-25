"""Acceptance checks for the planet disc texture (bands/storms) and transits.

The contract: bands are aligned with body-polar latitude and rotate with the
body's in-plane pose, storms land where commanded, a transit shadow darkens
the textured disc by its commanded factor, a transiting moon disc occludes
the texture (rendering from the smooth-law shading), and none of it moves
the silhouette.
"""

import dataclasses
import math

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import lit_body

from spindoctor.sim.render.bodies.ellipsoid import EllipsoidBodySpec, create_ellipsoid_body
from spindoctor.sim.render.bodies.render import render_single_body
from spindoctor.sim.render.bodies.texture import (
    DiscTextureSpec,
    TransitSpec,
    transit_specs_from_block,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_body import BodyTransit, BodyTransitMoon, BodyTransitShadow
from spindoctor.support.types import NDArrayFloatType

_SIZE = 200
_GRID = RenderGrid((_SIZE, _SIZE))
_CENTER = _SIZE / 2.0
_RADIUS = 80.0
# Moderate phase keeps the shading well below the ceiling so multiplied
# texture never clips and ratio probes stay exact.
_PHASE = 1.0

_BANDS = DiscTextureSpec(band_amplitude=0.3, band_wavenumber=8.0, band_phase_deg=0.0)


def _spec(
    disc_texture: DiscTextureSpec | None,
    *,
    transits: tuple[TransitSpec, ...] = (),
    rotation_z: float = 0.0,
) -> EllipsoidBodySpec:
    """A sphere at moderate phase with optional disc texture and transits.

    The opposition surge (amplitude 1 at phase ~57 deg) halves the whole
    disc's shading.  Nothing caps the shading, so every ratio probe below is
    exact.
    """
    return EllipsoidBodySpec(
        semi_a_px=_RADIUS,
        semi_b_px=_RADIUS,
        semi_c_px=_RADIUS,
        rotation_z=rotation_z,
        phase_angle=_PHASE,
        surge_amplitude=1.0,
        disc_texture=disc_texture,
        transits=transits,
    )


def _render(spec: EllipsoidBodySpec) -> NDArrayFloatType:
    return create_ellipsoid_body((_SIZE, _SIZE), (_CENTER, _CENTER), spec, _GRID)


def _texture_ratio(spec: EllipsoidBodySpec) -> NDArrayFloatType:
    """The textured/smooth ratio (1 outside the disc)."""
    smooth = _render(dataclasses.replace(spec, disc_texture=None, transits=()))
    textured = _render(spec)
    return np.divide(textured, smooth, out=np.ones_like(smooth), where=smooth > 0)


def _lit_texture_ratio(spec: EllipsoidBodySpec) -> NDArrayFloatType:
    """The textured/smooth ratio on the lit disc, NaN where the smooth body is black."""
    smooth = _render(dataclasses.replace(spec, disc_texture=None, transits=()))
    return np.where(smooth > 0, _texture_ratio(spec), np.nan)


def test_bands_are_latitude_aligned_at_zero_rotation() -> None:
    """With the pole along +v, the band pattern is constant along each row."""
    ratio = _lit_texture_ratio(_spec(_BANDS))
    # Central disc window, comfortably inside the limb.  Its lowest rows reach the
    # black night side, which carries no texture.
    window = ratio[60:140, 60:140]
    within_row_spread = float(np.nanstd(window, axis=1).max())
    across_rows_spread = float(np.nanstd(np.nanmean(window, axis=1)))
    assert within_row_spread < 0.02
    assert across_rows_spread > 0.1


def test_bands_rotate_with_the_pose() -> None:
    """At rotation_z = 90 deg the bands run along columns instead of rows."""
    ratio = _lit_texture_ratio(_spec(_BANDS, rotation_z=math.pi / 2.0))
    window = ratio[60:140, 60:140]
    within_col_spread = float(np.nanstd(window, axis=0).max())
    across_cols_spread = float(np.nanstd(np.nanmean(window, axis=0)))
    assert within_col_spread < 0.02
    assert across_cols_spread > 0.1


def test_storm_lands_at_commanded_position() -> None:
    """A storm at (lat 0, lon 90) brightens exactly the sub-observer point."""
    storms = DiscTextureSpec(storms=((0.0, 90.0, 8.0, 1.4),))
    ratio = _texture_ratio(_spec(storms))
    center = int(_CENTER)
    assert ratio[center, center] == pytest.approx(1.4, abs=1e-9)
    # Well away from the storm the disc is untouched.
    assert ratio[center + 60, center] == pytest.approx(1.0, abs=1e-12)


def test_transit_shadow_darkens_the_texture() -> None:
    """The shadow multiplies the banded texture by 1 - darkness."""
    shadow = TransitSpec(shadow=(0.0, 20.0, 8.0, 0.8))
    banded = _render(_spec(_BANDS))
    shadowed = _render(_spec(_BANDS, transits=(shadow,)))
    v, u = int(_CENTER), int(_CENTER + 20)
    assert shadowed[v, u] == pytest.approx(banded[v, u] * 0.2, abs=1e-12)
    # The shadow is darker than every textured pixel in its neighborhood ring.
    ring = banded[v - 12 : v + 12, u - 12 : u + 12]
    assert shadowed[v, u] < float(ring.min())


def test_moon_disc_occludes_the_texture() -> None:
    """The transiting moon renders from the smooth-law shading, not the bands."""
    moon = TransitSpec(moon=(0.0, -20.0, 8.0, 1.0))
    spec = _spec(_BANDS, transits=(moon,))
    smooth = _render(dataclasses.replace(spec, disc_texture=None, transits=()))
    banded = _render(_spec(_BANDS))
    transit = _render(spec)
    v, u = int(_CENTER), int(_CENTER - 20)
    # The bands were visibly present at the moon's location...
    assert abs(banded[v, u] - smooth[v, u]) > 0.01
    # ...and the moon disc removed them (albedo_factor 1 = smooth shading).
    assert transit[v, u] == pytest.approx(smooth[v, u], abs=1e-12)


def test_moon_disc_covers_its_own_shadow() -> None:
    """A moon disc placed over a shadow wins: moons render after shadows."""
    entry = TransitSpec(moon=(0.0, 10.0, 6.0, 1.2), shadow=(0.0, 10.0, 6.0, 0.9))
    spec = _spec(_BANDS, transits=(entry,))
    smooth = _render(dataclasses.replace(spec, disc_texture=None, transits=()))
    transit = _render(spec)
    v, u = int(_CENTER), int(_CENTER + 10)
    assert transit[v, u] == pytest.approx(smooth[v, u] * 1.2, abs=1e-12)


def test_transits_render_only_on_the_parent_disc() -> None:
    """A transit disc hanging over the limb affects no off-body pixel."""
    moon = TransitSpec(moon=(0.0, _RADIUS - 2.0, 10.0, 1.5))
    smooth = _render(_spec(None))
    transit = _render(_spec(None, transits=(moon,)))
    off_disc = smooth == 0.0
    assert np.array_equal(transit[off_disc], smooth[off_disc])


def test_a_transit_shadow_reaches_the_relief_outline() -> None:
    """With limb relief, a limb shadow darkens the terrain past the smooth limb too.

    The shadow sits on the sunward limb, where the terrain past the smooth limb is lit.
    """
    shadow = TransitSpec(shadow=(-_RADIUS, 0.0, 10.0, 0.8))
    relief = dataclasses.replace(
        _spec(None), anti_aliasing=0.0, limb_relief_rms=0.03, limb_relief_corr_deg=15.0
    )
    lit = _render(relief)
    shadowed = _render(dataclasses.replace(relief, transits=(shadow,)))
    v, u = np.mgrid[0:_SIZE, 0:_SIZE] + 0.5
    past_limb = (v - _CENTER) ** 2 + (u - _CENTER) ** 2 > _RADIUS**2
    under = (v - _CENTER + _RADIUS) ** 2 + (u - _CENTER) ** 2 <= 8.0**2
    probe = past_limb & under & (lit > 0.0)
    assert int(probe.sum()) > 0
    np.testing.assert_allclose(shadowed[probe], 0.2 * lit[probe], rtol=1e-12)


def test_silhouette_is_untouched_by_disc_texture_and_transits() -> None:
    """Texture and transits never move the silhouette."""
    spec = _spec(
        _BANDS,
        transits=(TransitSpec(moon=(5.0, 5.0, 10.0, 0.4), shadow=(-8.0, 0.0, 6.0, 0.9)),),
    )
    smooth = _render(dataclasses.replace(spec, disc_texture=None, transits=()))
    textured = _render(spec)
    assert np.array_equal(textured > 0.0, smooth > 0.0)


def _transit_radius_px(entry: BodyTransit, *, range_km: float) -> float:
    """The radius, in pixels, of the entry's moon (or else its shadow) at a range."""
    spec = transit_specs_from_block((entry,), km_per_pixel=range_km * 6.0e-6)[0]
    disc = spec.moon if spec.moon is not None else spec.shadow
    assert disc is not None
    return disc[2]


def test_a_transit_moon_radius_falls_in_proportion_to_the_range() -> None:
    """The same moon ``radius_km`` at twice the range spans half the pixels."""
    entry = BodyTransit(moon=BodyTransitMoon(radius_km=40.0))
    near = _transit_radius_px(entry, range_km=1.0e6)
    far = _transit_radius_px(entry, range_km=2.0e6)
    assert far == pytest.approx(near / 2.0, rel=1e-12)


def test_a_transit_shadow_radius_falls_in_proportion_to_the_range() -> None:
    """The same shadow ``radius_km`` at twice the range spans half the pixels."""
    entry = BodyTransit(shadow=BodyTransitShadow(radius_km=40.0))
    near = _transit_radius_px(entry, range_km=1.0e6)
    far = _transit_radius_px(entry, range_km=2.0e6)
    assert far == pytest.approx(near / 2.0, rel=1e-12)


def _shadow_mark(factor: int) -> tuple[float, float, float]:
    """The detector-grid area and center (v, u) of a transit shadow drawn at ``factor``.

    The body is a 40 km sphere centered in a 96 by 96 detector frame whose pixels span 1 km,
    drawn on a render grid ``factor`` times finer.  The mark is the light that the shadow
    takes away, averaged back to detector pixels.

    Parameters:
        factor: The render grid's factor.

    Returns:
        The mark's total darkening, and its center of darkening's row and column.
    """
    grid = RenderGrid((96, 96), factor)
    raw: dict[str, object] = {
        'name': 'B',
        'photometric_law': 'lambert',
        'center_v': 48.0 * factor,
        'center_u': 48.0 * factor,
        'semi_a_km': 40.0,
        'semi_b_km': 40.0,
        'semi_c_km': 40.0,
    }
    shadow = {'dv_px': -10.0, 'du_px': 15.0, 'radius_km': 8.0, 'darkness': 1.0}
    images = []
    for extra in ({}, {'transits': [{'shadow': shadow}]}):
        img = np.zeros(grid.shape)
        body = lit_body(
            {**raw, **extra}, illumination_angle=30.0, phase_angle=40.0, km_per_pixel=1.0 / factor
        )
        render_single_body(img, body, 0.0, shift_u=0.0, body_streams_seed=7, grid=grid)
        images.append(img.reshape(96, factor, 96, factor).mean(axis=(1, 3)))
    mark = images[0] - images[1]
    vv, uu = np.mgrid[0:96, 0:96]
    total = float(mark.sum())
    return total, float((mark * vv).sum()) / total, float((mark * uu).sum()) / total


def test_a_transit_shadow_lands_at_the_same_place_on_a_finer_render_grid() -> None:
    """The shadow's size and center on the detector do not depend on the render grid."""
    coarse_total, coarse_v, coarse_u = _shadow_mark(1)
    fine_total, fine_v, fine_u = _shadow_mark(2)
    assert fine_total == pytest.approx(coarse_total, rel=0.03)
    assert fine_v == pytest.approx(coarse_v, abs=0.15)
    assert fine_u == pytest.approx(coarse_u, abs=0.15)
