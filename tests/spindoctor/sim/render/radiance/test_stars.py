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
from spindoctor.sim.instruments.resolvers import resolve_star_flux_zero_point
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


def _one_star(flux: float, *, broadening: CoreBroadening | None, factor: int = 1) -> Any:
    """The point-source plane of one star of ``flux`` at the middle of a 64 px frame."""
    grid = RenderGrid((_BROADENING_SIZE, _BROADENING_SIZE), factor=factor)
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
