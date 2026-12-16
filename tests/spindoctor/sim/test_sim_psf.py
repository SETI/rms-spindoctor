"""Whole-scene PSF shaping of the simulator's point-source stars.

Stars deposit as point masses; the scene optics PSF is their only convolution,
so the rendered star spread scales with the PSF sigma.  The navigator-matched
floor form (``optics.psf: {match_navigator: true}``) resolves to the emulated
instrument's configured ``star_psf_sigma``, so a coiss frame renders tighter
stars than a gossi frame.  A faint magnitude keeps the star unsaturated so the
moment measurement sees the whole profile.
"""

from typing import Any

import numpy as np
from tests.spindoctor.sim.scenes import (
    frame_scene,
    quiet_noise,
    settings_for,
    star_entry,
    zero_bias,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.instruments.passbands import filter_psf_kernel
from spindoctor.sim.instruments.resolvers import resolve_psf_kernel
from spindoctor.sim.instruments.schema import MoffatWing, PsfKernel
from spindoctor.sim.render.driver import render_scene


def _rms_spread(image: np.ndarray) -> float:
    """Intensity-weighted RMS radius of a single star patch."""
    vv, uu = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    total = float(image.sum())
    cv = float((image * vv).sum()) / total
    cu = float((image * uu).sum()) / total
    var = float((image * ((vv - cv) ** 2 + (uu - cu) ** 2)).sum()) / total
    return float(np.sqrt(var))


def _render_one_star(sigma: float) -> np.ndarray:
    """Render a single centered faint star through a scene PSF of the given sigma."""
    scene = frame_scene(
        size=41,
        exposure_sec=1.0,
        noise=quiet_noise(),
        detector=zero_bias(),
        optics={'psf': {'sigma_v': sigma, 'sigma_u': sigma, 'w': 0.0, 'r0': 2.0, 'n': 3.0}},
        stars=[star_entry(20.0, 20.0, 8.0, name='s')],
    )
    img, _ = render_scene(scene)
    return img


def test_spread_increases_with_sigma() -> None:
    """A larger scene PSF sigma yields a broader rendered star."""
    narrow = _rms_spread(_render_one_star(0.6))
    wide = _rms_spread(_render_one_star(3.0))
    assert wide > narrow


def test_spread_monotonic_across_sigmas() -> None:
    """Rendered star spread rises monotonically with the scene PSF sigma."""
    spreads = [_rms_spread(_render_one_star(s)) for s in (0.6, 1.0, 2.0, 3.0)]
    assert all(spreads[i + 1] > spreads[i] for i in range(len(spreads) - 1))


def test_coiss_and_gossi_psf_sigmas_differ() -> None:
    """The two instruments declare different star PSF sigmas (test premise)."""
    coiss = resolve_sim_inst_config(DEFAULT_CONFIG, 'coiss_nac').star_psf_sigma
    gossi = resolve_sim_inst_config(DEFAULT_CONFIG, 'gossi').star_psf_sigma
    assert coiss < gossi


def _match_navigator_star_scene(instrument: str, *, size: int = 41) -> dict[str, Any]:
    """A single faint star through the instrument's navigator-matched PSF."""
    return frame_scene(
        instrument=instrument,
        size=size,
        exposure_sec=1.0,
        noise=quiet_noise(),
        detector=zero_bias(),
        optics={'psf': {'match_navigator': True}},
        # Bright enough to survive gossi's coarse gain, faint enough to stay
        # below the coiss_nac full well: both frames keep an unclipped profile.
        stars=[star_entry(size / 2, size / 2, 5.5, name='s')],
    )


def test_render_uses_instrument_psf_sigma() -> None:
    """A coiss frame renders tighter stars than a gossi frame end-to-end."""
    coiss_img, _ = render_scene(_match_navigator_star_scene('coiss_nac'))
    gossi_img, _ = render_scene(_match_navigator_star_scene('gossi'))
    assert _rms_spread(coiss_img) < _rms_spread(gossi_img)


def _optics_scene(detector: dict[str, Any] | None, **extra: Any) -> dict[str, Any]:
    """A small coiss_nac scene with the camera's optics group on, through ``detector``."""
    scene: dict[str, Any] = {
        'random_seed': 1,
        'size_v': 16,
        'size_u': 16,
        'instrument': 'coiss_nac',
        'artifacts': {'instrument_defaults': ['optics']},
        **extra,
    }
    if detector is not None:
        scene['detector'] = detector
    return scene


def test_a_scene_without_a_filter_renders_the_cameras_kernel() -> None:
    """With no filter the optics group applies the catalog kernel, unchanged."""
    assert settings_for(_optics_scene(None)).psf == resolve_psf_kernel('coiss_nac')


def test_a_scene_filter_renders_that_filters_kernel() -> None:
    """The optics group applies the kernel of the scene's filter."""
    psf = settings_for(_optics_scene({'filter': 'CL1+IR3'})).psf
    assert psf == filter_psf_kernel('coiss_nac', 'CL1+IR3')


def test_an_explicit_psf_wins_over_the_filter() -> None:
    """A scene's own ``optics.psf`` is the kernel whatever the filter, as it is without one."""
    explicit = {'sigma_v': 0.9, 'sigma_u': 0.9, 'w': 0.1, 'r0': 2.0, 'n': 3.0}
    through_filter = settings_for(
        _optics_scene({'filter': 'CL1+IR3'}, optics={'psf': explicit})
    ).psf
    expected = PsfKernel(
        sigma_v=0.9,
        sigma_u=0.9,
        w=0.1,
        wing=MoffatWing(form='moffat', r0=2.0, n=3.0),
    )
    assert through_filter == expected
    assert settings_for(_optics_scene(None, optics={'psf': explicit})).psf == expected
