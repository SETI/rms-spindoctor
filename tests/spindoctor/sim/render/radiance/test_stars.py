"""The star stage: its cache, and the broadening of a bright star's core.

The star field is cached on its parameters, and
:func:`~spindoctor.sim.render.radiance.stars.clear_star_caches` drops it, so a
determinism test can render it again from scratch.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, stage_frame, star_entry, typed_scene

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import (
    resolve_integration_sec,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.render.radiance import compose, stars
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.radiance.stars import CoreBroadening, clear_star_caches, render_stars
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth import Star
from spindoctor.sim.scene.validate import validate_sim_params


def test_clear_star_caches_empties_the_star_cache() -> None:
    """After a render fills it, clearing leaves the star cache empty."""
    render_stars(
        np.zeros((32, 32)),
        [Star(v=16.0, u=16.0, vmag=8.0)],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((32, 32)),
    )
    assert stars._render_stars_cached.cache_info().currsize > 0
    clear_star_caches()
    assert stars._render_stars_cached.cache_info().currsize == 0


# The broadening of a bright star's core: the added variance is ``slope * max(x - onset, 0)`` for
# the star's linear predicted peak ``x`` (here the flux itself), drawn with the flux kept.
_BROADENING = CoreBroadening(peak_dn_per_flux=1.0, onset_peak_dn=20.0, slope_px2_per_dn=0.02)
_BROADENING_SIZE = 64


def _one_star(
    flux: float,
    *,
    broadening: CoreBroadening | None,
    factor: int = 1,
    size: int = _BROADENING_SIZE,
) -> Any:
    """The point-source plane of one star of ``flux`` at the middle of a square frame."""
    grid = RenderGrid((size, size), factor=factor)
    plane = np.zeros(grid.shape)
    clear_star_caches()
    render_stars(
        plane,
        [Star(v=32.3, u=31.6, vmag=0.0)],
        0.0,
        shift_u=0.0,
        zero_point=flux,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=grid,
        broadening=broadening,
    )
    return plane


def _variance_along(plane: Any, axis: int) -> float:
    """The variance of a plane's light along one axis, in pixels squared."""
    marginal = plane.sum(axis=1 - axis)
    index = np.arange(marginal.size)
    center = (marginal * index).sum() / marginal.sum()
    return float((marginal * (index - center) ** 2).sum() / marginal.sum())


def test_a_broadened_star_keeps_its_flux() -> None:
    """A star above the onset deposits the flux it would deposit without broadening."""
    flux = 220.0
    plane = _one_star(flux, broadening=_BROADENING, factor=2)
    assert plane.sum() / RenderGrid((_BROADENING_SIZE, _BROADENING_SIZE), factor=2).block_size == (
        pytest.approx(flux, rel=1e-12)
    )


@pytest.mark.parametrize(('flux', 'added'), [(120.0, 2.0), (220.0, 4.0)])
def test_a_broadened_star_adds_the_variance_of_the_width_law(flux: float, added: float) -> None:
    """A star adds ``slope * (x - onset)`` of variance along each axis, at two brightnesses."""
    bare = _one_star(flux, broadening=None)
    wide = _one_star(flux, broadening=_BROADENING)
    for axis in (0, 1):
        assert _variance_along(wide, axis) - _variance_along(bare, axis) == pytest.approx(
            added, rel=0.02
        )


def test_a_star_below_the_onset_is_not_broadened() -> None:
    """A star whose linear predicted peak is below the onset deposits exactly the bare star."""
    bare = _one_star(15.0, broadening=None)
    wide = _one_star(15.0, broadening=_BROADENING)
    assert np.array_equal(wide, bare)


def test_an_extended_source_is_not_broadened(monkeypatch: pytest.MonkeyPatch) -> None:
    """The signal plane of a disc is the same with and without the camera's broadening."""
    scene = validate_sim_params(
        frame_scene(
            instrument='vgiss_2_nac',
            size=64,
            seed=3,
            bodies=[disc_body(32.0, 32.0, 12.0, name='B', range_km=1.0e6)],
            stars=[star_entry(10.0, 10.0, 3.0)],
        )
    )
    drawn = stage_frame(scene)
    compose_scene_radiance(drawn)
    monkeypatch.setattr(compose, '_star_broadening', lambda _scene: None)
    bare = stage_frame(scene)
    compose_scene_radiance(bare)
    assert np.array_equal(drawn.signal, bare.signal)
    assert not np.array_equal(drawn.point_e, bare.point_e)


@pytest.mark.parametrize('instrument', ['vgiss_1_nac', 'vgiss_1_wac'])
def test_a_voyager_1_camera_draws_no_broadening(instrument: str) -> None:
    """A Voyager 1 camera's response is unmeasured, and its stars keep the kernel's width."""
    scene = typed_scene(frame_scene(instrument=instrument, size=64, seed=3))
    assert compose._star_broadening(scene) is None


@pytest.mark.parametrize('instrument', ['vgiss_2_nac', 'vgiss_2_wac'])
def test_a_voyager_2_camera_draws_its_broadening(instrument: str) -> None:
    """A Voyager 2 camera's stars are broadened by the law stated by its entry."""
    scene = typed_scene(frame_scene(instrument=instrument, size=64, seed=3))
    broadening = compose._star_broadening(scene)
    entry = instrument_entry(instrument).detector.vidicon
    assert entry is not None
    assert entry.star_broadening is not None
    assert broadening is not None
    zero_point, _domain = resolve_star_flux_zero_point(instrument)
    assert broadening.peak_dn_per_flux * zero_point == pytest.approx(
        entry.star_broadening.linear_peak_dn_per_s_vmag0
    )
    assert broadening.slope_px2_per_dn == entry.star_broadening.slope_px2_per_dn


@pytest.mark.parametrize('instrument', ['vgiss_2_nac', 'vgiss_2_wac'])
@pytest.mark.parametrize('factor', [1, 4])
@pytest.mark.parametrize('peak_dn', [20.0, 100.0, 1000.0])
def test_a_shipped_law_delivers_the_variance_it_requests(
    instrument: str, factor: int, peak_dn: float
) -> None:
    """A star adds the law's variance along each axis, at every sampling and brightness."""
    scene = typed_scene(frame_scene(instrument=instrument, size=64, seed=3))
    broadening = compose._star_broadening(scene)
    assert broadening is not None
    flux = peak_dn / broadening.peak_dn_per_flux
    requested = broadening.variance_px2(flux)
    bare = _one_star(flux, broadening=None, factor=factor, size=96)
    wide = _one_star(flux, broadening=broadening, factor=factor, size=96)
    for axis in (0, 1):
        added = (_variance_along(wide, axis) - _variance_along(bare, axis)) / factor**2
        assert added == pytest.approx(requested, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize('variance', [0.01, 0.4, 2.0 / 3.0, 0.7, 3.0, 50.0])
def test_the_broadening_kernel_has_the_requested_second_moment(variance: float) -> None:
    """The taps sum to 1 and their second moment is the variance, at every size."""
    taps = stars.broadening_kernel(variance)
    offsets = np.arange(len(taps)) - (len(taps) - 1) // 2
    assert float(taps.sum()) == pytest.approx(1.0, abs=1e-12)
    assert float((taps * offsets**2).sum()) == pytest.approx(variance, rel=1e-9)


def _bright_star_scene(*, star_v: float, star_u: float) -> tuple[Any, float]:
    """A Voyager 2 scene of an opaque disc and one star bright enough to be broadened.

    Returns:
        The validated scene and the star's flux.
    """

    def params(vmag: float) -> dict[str, Any]:
        """The scene's parameters, with the star at a magnitude."""
        return frame_scene(
            instrument='vgiss_2_nac',
            size=96,
            seed=3,
            bodies=[disc_body(48.0, 48.0, 12.0, name='B', range_km=1.0e6)],
            stars=[star_entry(star_v, star_u, vmag)],
        )

    typed = typed_scene(params(0.0))
    broadening = compose._star_broadening(typed)
    assert broadening is not None
    zero_point, _domain = compose._star_zero_point(typed)
    exposure = resolve_integration_sec(typed)
    # A star of a linear predicted peak of 2000 DN, which adds a few pixels squared.
    flux = 2000.0 / broadening.peak_dn_per_flux
    vmag = -2.5 * float(np.log10(flux / (zero_point * exposure)))
    return validate_sim_params(params(vmag)), flux


def _distance_from_disc(frame: Any, *, center: float) -> Any:
    """Each plane pixel's distance from the disc's center, in detector pixels."""
    vv, uu = np.indices(frame.point_e.shape)
    factor = frame.grid.factor
    return np.hypot(vv - center * factor - frame.margin, uu - center * factor - frame.margin) / (
        factor
    )


def test_a_star_behind_an_opaque_body_lights_nothing_beyond_its_limb() -> None:
    """The broadening spreads the light left after the body, so none falls outside the limb."""
    scene, _flux = _bright_star_scene(star_v=48.0, star_u=48.0)
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    outside = _distance_from_disc(frame, center=48.0) > 12.0 + 3.0
    assert float(np.abs(frame.point_e[outside]).max()) == 0.0


def test_a_star_beside_a_body_keeps_its_delivered_flux() -> None:
    """A star in the open spreads all its light, some of it over the body's disc."""
    scene, flux = _bright_star_scene(star_v=48.0, star_u=66.0)
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    assert frame.point_e.sum() / frame.grid.block_size == pytest.approx(flux, rel=1e-9)
