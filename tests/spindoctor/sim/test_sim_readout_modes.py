"""Binned and summed readout modes: ``detector.binning`` and its catalog.

A scene selects a camera's readout mode with ``detector.binning``; each frame pixel then
sums a ``b`` by ``b`` block of native pixels.  The mode's published gain and read noise
replace the native ones, an extended source, the dark current, and the cosmic-ray rate
deposit ``b**2`` times the native charge, a binned pixel holds ``b**2`` native wells, a
star's total charge stays the same, the hot pixels are the native map summed into binned
pixels, the instrument PSF kernel shrinks by ``b``, and an uncataloged mode is a
validation error.
"""

import copy
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    give_bodies_a_range,
    settings_for,
    star_entry,
)

from spindoctor.sim.instruments.resolvers import (
    binning_for_frame_size,
    cataloged_binnings,
    resolve_psf_kernel,
)
from spindoctor.sim.instruments.schema import MoffatWing, PowerLawWing, PsfKernel
from spindoctor.sim.render.detector.detector_maps import detector_hot_pixel_map
from spindoctor.sim.render.driver import clear_render_caches, render_scene
from spindoctor.sim.render.optics.psf import binned_psf_kernel
from spindoctor.sim.render.radiance import compose as scene_radiance
from spindoctor.sim.render.radiance.compose import _nominal_read_noise
from spindoctor.sim.render.radiance.sky import faint_sky_cutoff_mag
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params


def _scene(instrument: str, binning: int | None = None, **extra: Any) -> dict[str, Any]:
    """A minimal scene on ``instrument``, binned by ``binning`` when given."""
    scene = frame_scene(instrument=instrument, exposure_sec=1.0)
    scene.update(copy.deepcopy(extra))
    if binning is not None:
        scene['detector'] = {'binning': binning}
    give_bodies_a_range(scene)
    return scene


@pytest.mark.parametrize(
    ('instrument', 'expected'),
    [
        ('coiss_nac', (1, 2, 4)),
        ('coiss_calib_wac', (1, 2, 4)),
        ('gossi', (1, 2)),
        ('nhlorri', (1, 4)),
        ('vgiss_1_nac', (1,)),
        (None, (1,)),
    ],
)
def test_each_camera_catalogs_its_readout_modes(
    instrument: str | None, expected: tuple[int, ...]
) -> None:
    """The cataloged binnings are each camera's published modes."""
    assert cataloged_binnings(instrument) == expected


@pytest.mark.parametrize(
    ('instrument', 'size', 'binning'),
    [
        ('coiss_calib_nac', 1024, 1),
        ('coiss_calib_nac', 512, 2),
        ('nhlorri', 256, 4),
        ('gossi', 800, 1),
        ('vgiss_1_nac', 1000, 1),
    ],
)
def test_a_full_frame_names_its_binning(instrument: str, size: int, binning: int) -> None:
    """A full frame's size over the camera's native size is its binning."""
    assert binning_for_frame_size(instrument, (size, size)) == binning


def test_a_subframe_names_no_binning() -> None:
    """A frame that isn't a full frame in any cataloged mode fails loudly."""
    with pytest.raises(ValueError, match='not a full'):
        binning_for_frame_size('nhlorri', (512, 512))


def test_an_uncataloged_binning_fails_validation() -> None:
    """A LORRI scene asking for 2x2 binning is refused with the cataloged modes."""
    with pytest.raises(SimSceneValidationError, match=r'detector\.binning 2.*\[1, 4\]'):
        validate_sim_params(_scene('nhlorri', 2))


def test_a_cataloged_binning_validates() -> None:
    """A LORRI scene asking for 4x4 binning validates and keeps the key."""
    assert validate_sim_params(_scene('nhlorri', 4))['detector']['binning'] == 4


@pytest.mark.parametrize(
    ('instrument', 'binning', 'expected'),
    [
        ('coiss_nac', None, 17.0),
        ('coiss_nac', 2, 118.0),
        ('coiss_nac', 4, 149.0),
        ('coiss_wac', None, 72.0),
        ('coiss_wac', 2, 133.0),
        ('coiss_wac', 4, 149.0),
    ],
)
def test_the_cassini_bias_follows_the_summation_mode(
    instrument: str, binning: int | None, expected: float
) -> None:
    """The default gain state's bias is the median of the real frames summed that way."""
    assert settings_for(_scene(instrument, binning)).detector.bias_dn == expected


@pytest.mark.parametrize(
    ('gain_state', 'binning', 'expected'),
    [
        (1, 1, 51.0),
        (1, 2, 62.0),
        (1, 4, 65.0),
        (3, 1, 61.0),
        (3, 2, 242.0),
        (3, 4, 292.0),
    ],
)
def test_the_wac_bias_follows_the_gain_state_and_summation_mode(
    gain_state: int, binning: int, expected: float
) -> None:
    """WAC states 1 and 3 read the medians of the real frames at that state and mode."""
    scene = _scene('coiss_wac')
    scene['detector'] = {'gain_state': gain_state, 'binning': binning}
    assert settings_for(scene).detector.bias_dn == expected


def test_a_gain_state_no_real_frame_used_unbinned_fails_validation() -> None:
    """NAC state 0 has no unbinned frame, so the refusal names the combination."""
    scene = _scene('coiss_nac')
    scene['detector'] = {'gain_state': 0}
    with pytest.raises(
        SimSceneValidationError, match=r'gain state 0 at binning 1\. Real frames never used'
    ):
        validate_sim_params(scene)


def test_a_gain_state_that_summed_frames_used_validates() -> None:
    """NAC state 0 has frames summed 2x2, so the same state validates there."""
    scene = _scene('coiss_nac', 2)
    scene['detector']['gain_state'] = 0
    assert validate_sim_params(scene)['detector']['gain_state'] == 0


def test_a_scene_bias_replaces_the_missing_catalog_entry() -> None:
    """A scene that states its own bias can select a state the catalog lacks."""
    scene = _scene('coiss_nac')
    scene['detector'] = {'gain_state': 0, 'bias_dn': 20.0}
    assert validate_sim_params(scene)['detector']['bias_dn'] == 20.0


def test_a_measured_ls8b_frame_reads_the_ls8b_bias() -> None:
    """NAC state 2 unbinned has 161 8LSB frames, so ls8b reads 12 DN, not the 17 DN of 12 bits."""
    scene = _scene('coiss_nac')
    scene['detector'] = {'quantization': 'ls8b'}
    assert settings_for(scene).detector.bias_dn == 12.0


def test_an_ls8b_frame_follows_the_summation_mode() -> None:
    """NAC state 2 summed 2x2 reads the 115 DN of its own 8LSB frames."""
    scene = _scene('coiss_nac', 2)
    scene['detector']['quantization'] = 'ls8b'
    assert settings_for(scene).detector.bias_dn == 115.0


def test_an_unmeasured_ls8b_frame_without_a_bias_is_refused() -> None:
    """NAC state 1 has no 8LSB frame, so ls8b there is refused, naming the missing level."""
    scene = _scene('coiss_nac')
    scene['detector'] = {'gain_state': 1, 'quantization': 'ls8b'}
    with pytest.raises(SimSceneValidationError, match=r'gain state 1 at binning 1 with the ls8b'):
        validate_sim_params(scene)


def test_an_unmeasured_ls8b_frame_with_a_bias_keeps_it() -> None:
    """A scene that states its own bias can select ls8b at a state with no 8LSB frame."""
    scene = _scene('coiss_nac')
    scene['detector'] = {'gain_state': 1, 'quantization': 'ls8b', 'bias_dn': 30.0}
    assert settings_for(scene).detector.bias_dn == 30.0


def _vidicon_scene() -> dict[str, Any]:
    """A summed NAC scene that asks for the vidicon detector model."""
    scene = _scene('coiss_nac', 2)
    scene['detector']['detector_model'] = 'vidicon'
    return scene


def test_a_binned_vidicon_scene_fails_validation() -> None:
    """The vidicon detector model has no binned readout, so validation refuses the pair."""
    with pytest.raises(SimSceneValidationError, match=r'binning 2 .*vidicon'):
        validate_sim_params(_vidicon_scene())


def test_a_binned_lorri_frame_reads_its_published_gain() -> None:
    """LORRI's 4x4 mode reads 19.4 e-/DN against the native 21."""
    assert settings_for(_scene('nhlorri', 4)).detector.gain_e_per_dn == 19.4


def test_a_summed_galileo_frame_reads_its_published_read_noise() -> None:
    """Galileo's 2x2 summation mode reads 44 e- under the instrument chain."""
    scene = _scene('gossi', 2, artifacts={'instrument_defaults': True})
    assert settings_for(scene).detector.read_noise_e == 44.0


def test_the_sky_cutoff_reads_the_summed_mode_read_noise() -> None:
    """The faint-sky cutoff uses the readout mode's noise floor: 44 e- for Galileo 2x2."""
    assert _nominal_read_noise('gossi', 'electrons', binning=2) == 44.0


def test_a_summed_sky_scene_passes_its_mode_read_noise_to_the_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendering a Galileo 2x2 sky asks the cutoff about the 44 e- floor."""
    seen: list[float] = []

    def spy(**kwargs: float) -> float:
        seen.append(kwargs['read_noise'])
        return faint_sky_cutoff_mag(**kwargs)

    monkeypatch.setattr(scene_radiance, 'faint_sky_cutoff_mag', spy)
    clear_render_caches()
    render_scene(_scene('gossi', 2, sky_counts={'density_factor': 1.0}))
    assert seen == [44.0]


def test_binning_scales_the_native_dark_current() -> None:
    """A 2x2 pixel collects four native pixels' dark charge."""
    extra: dict[str, Any] = {'artifacts': {'instrument_defaults': True}}
    native = settings_for(_scene('coiss_nac', **extra)).detector
    binned = settings_for(_scene('coiss_nac', 2, **extra)).detector
    assert binned.dark_current_e_per_sec == 4.0 * native.dark_current_e_per_sec


_LIT_BODY: dict[str, Any] = {
    'bodies': [disc_body(32.0, 32.0, 20.0)],
    'noise': {'poisson': False},
    # Short enough that four native pixels' charge stays below the ADC clip.
    'exposure_sec': 0.0085,
}


def test_a_binned_pixel_collects_the_extended_signal_of_its_block() -> None:
    """A lit disc renders four times the native DN above bias at 2x2."""
    native, _meta = render_scene(_scene('coiss_nac', **_LIT_BODY))
    binned, _meta = render_scene(_scene('coiss_nac', 2, **_LIT_BODY))
    native_bias = float(settings_for(_scene('coiss_nac')).detector.bias_dn)
    binned_bias = float(settings_for(_scene('coiss_nac', 2)).detector.bias_dn)
    ratio = (float(binned[32, 32]) - binned_bias) / (float(native[32, 32]) - native_bias)
    assert ratio == pytest.approx(4.0, rel=0.01)


def test_a_star_keeps_its_total_charge_when_binned() -> None:
    """Binning concentrates a star into fewer pixels without changing its total."""
    star = {'stars': [star_entry(32.5, 32.5, 9.2)]}
    totals = []
    for binning in (None, 2):
        image, _meta = render_scene(_scene('coiss_nac', binning, **star))
        totals.append(float(np.sum(image - np.median(image))))
    assert totals[1] == pytest.approx(totals[0], rel=0.02)


def test_the_binned_hot_pixel_map_is_the_native_map_summed() -> None:
    """Each binned hot pixel holds the summed amplitudes of its block's native hot pixels."""
    native_v, native_u, native_amps = detector_hot_pixel_map(
        (256, 256), fraction=0.002, detector_id='coiss_nac'
    )
    binned_v, binned_u, binned_amps = detector_hot_pixel_map(
        (64, 64), fraction=0.002, detector_id='coiss_nac', binning=4
    )
    expected = np.zeros((64, 64))
    np.add.at(expected, (native_v // 4, native_u // 4), native_amps)
    observed = np.zeros((64, 64))
    observed[binned_v, binned_u] = binned_amps
    np.testing.assert_allclose(observed, expected, rtol=1e-12)


def test_the_instrument_psf_shrinks_with_the_binning() -> None:
    """The instrument chain's PSF in 4x4 pixels is the native kernel over 4."""
    scene = _scene('nhlorri', 4, artifacts={'instrument_defaults': True})
    native = resolve_psf_kernel('nhlorri')
    assert native is not None
    assert settings_for(scene).psf == binned_psf_kernel(native, 4)


def test_binned_psf_kernel_scales_only_the_moffat_radii() -> None:
    """The radii divide by the binning; the wing fraction and index don't change."""
    kernel = PsfKernel(
        sigma_v=1.2, sigma_u=0.8, w=0.1, wing=MoffatWing(form='moffat', r0=3.0, n=4.0)
    )
    assert binned_psf_kernel(kernel, 2) == PsfKernel(
        sigma_v=0.6, sigma_u=0.4, w=0.1, wing=MoffatWing(form='moffat', r0=1.5, n=4.0)
    )


def test_binned_psf_kernel_scales_only_the_power_law_radii() -> None:
    """The power-law wing's two radii divide by the binning; its index doesn't change."""
    wing = PowerLawWing(form='power_law', index=2.5, r_inner=0.5, r_outer=18.0)
    kernel = PsfKernel(sigma_v=1.2, sigma_u=0.8, w=0.1, wing=wing)
    binned = PowerLawWing(form='power_law', index=2.5, r_inner=0.25, r_outer=9.0)
    assert binned_psf_kernel(kernel, 2).wing == binned


def test_a_calibrated_frame_keeps_its_i_over_f_when_summed() -> None:
    """Summing collects four times the charge and calibrates back to the same I/F."""
    lit = {**_LIT_BODY, 'exposure_sec': 0.02}
    native, _meta = render_scene(_scene('coiss_calib_nac', **lit))
    summed, _meta = render_scene(_scene('coiss_calib_nac', 2, **lit))
    assert float(summed[32, 32]) == pytest.approx(float(native[32, 32]), rel=1e-3)


def test_a_summed_pixel_saturates_at_its_blocks_well() -> None:
    """A summed pixel holds four native wells, so a bright disc keeps its I/F.

    At the full exposure four native pixels of the disc hold 1.47 times one native
    well; the lowest gain state keeps that charge below the ADC clip.  The
    tolerance is one DN of the native frame's 236 DN disc.
    """
    bright: dict[str, Any] = {**_LIT_BODY, 'exposure_sec': 0.0426}
    native_scene = _scene('coiss_calib_nac', **bright)
    # The bias is the scene's own: no real frame used state 0 unbinned, so the
    # catalog lists no bias for the native frame.
    native_scene['detector'] = {'gain_state': 0, 'bias_dn': 20.0}
    summed_scene = _scene('coiss_calib_nac', 2, **bright)
    summed_scene['detector'].update({'gain_state': 0, 'bias_dn': 20.0})
    native, _meta = render_scene(native_scene)
    summed, _meta = render_scene(summed_scene)
    assert float(summed[32, 32]) == pytest.approx(float(native[32, 32]), rel=1.0 / 236.0)


@pytest.mark.parametrize(('state', 'gain'), [(1, 95.1), (3, 11.73)])
def test_a_wac_frame_reads_dn_in_inverse_proportion_to_its_gain_state(
    state: int, gain: float
) -> None:
    """The DN above bias of a lit disc scales as the state 2 gain over the state's gain."""
    # The wide angle camera's surface rate is about ten times the narrow angle camera's.
    # The exposure is shorter, and longer than its shutter offset.
    lit = {**_LIT_BODY, 'exposure_sec': 0.004}
    reference = _scene('coiss_wac', **lit)
    selected = _scene('coiss_wac', **lit)
    selected['detector'] = {'gain_state': state}
    base, _meta = render_scene(reference)
    image, _meta = render_scene(selected)
    base_bias = float(settings_for(reference).detector.bias_dn)
    bias = float(settings_for(selected).detector.bias_dn)
    ratio = (float(image[32, 32]) - bias) / (float(base[32, 32]) - base_bias)
    assert ratio == pytest.approx(27.68 / gain, rel=0.02)
