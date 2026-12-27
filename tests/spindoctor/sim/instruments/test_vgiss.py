"""The Voyager ISS entries of the simulated-instrument catalog.

The four cameras are separate instruments that each state every optical key, and each
Voyager 2 camera's kernel is its recorded fit to real stars.
"""

from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML
from tests.spindoctor.sim.fictional_camera import catalog_dir_with
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.schema import SchemaError
from spindoctor.sim.instruments.catalog import (
    INSTRUMENT_CONFIG_DIR,
    load_instrument_catalog,
)
from spindoctor.sim.instruments.resolvers import (
    resolve_psf_kernel,
)
from spindoctor.sim.instruments.schema import MoffatWing
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params


def test_vgiss_states_why_it_has_no_fixed_pattern() -> None:
    """A vgiss scene that sets fixed_pattern fails with the reason the vgiss entry states."""
    scene = frame_scene(
        instrument='vgiss_1_nac', size=32, artifacts={'fixed_pattern': {'probability': 1.0}}
    )
    with pytest.raises(
        SimSceneValidationError, match=r'vidicon DN chain has no fixed-pattern stage'
    ):
        validate_sim_params(scene)


_VOYAGER_CAMERAS = ('vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac')


def test_each_voyager_camera_is_an_instrument() -> None:
    """The four Voyager cameras are in the catalog, each with its own entry."""
    names = set(load_instrument_catalog().instrument_names())
    assert set(_VOYAGER_CAMERAS) <= names


@pytest.mark.parametrize(
    ('name', 'detector'),
    [
        ('vgiss_1_nac', 'vgiss_1_nac'),
        ('vgiss_1_wac', 'vgiss_1_wac'),
        ('vgiss_2_nac', 'vgiss_2_nac'),
        ('vgiss_2_wac', 'vgiss_2_wac'),
    ],
)
def test_each_voyager_camera_emulates_its_own_navigator_block(name: str, detector: str) -> None:
    """Every Voyager camera points at the voyager_iss block of its own camera."""
    navigator = load_instrument_catalog().entry(name).navigator
    assert navigator.section == 'voyager_iss'
    assert navigator.detector == detector


# The optical keys of a Voyager camera, as paths into its own entry: the PSF, the residual
# distortion, the plate scale, the star zero point, and the vidicon values.
_VOYAGER_OPTICAL_KEYS = (
    ('psf', 'kernel'),
    ('psf', 'truncation_px'),
    ('distortion_residual',),
    ('sky_pixel_scale_arcsec',),
    ('star_flux', 'dn_per_s_vmag0'),
    ('detector', 'vidicon', 'read_noise_line_dn'),
    ('detector', 'vidicon', 'read_noise_pixel_dn'),
    ('detector', 'exposure_ref_sec'),
    ('detector', 'bias_dn'),
    ('detector', 'saturation_dn'),
    ('detector', 'full_well_dn'),
    ('detector', 'vidicon', 'dn_per_s_per_if'),
    ('detector', 'vidicon', 'reference_sun_distance_au'),
    ('detector', 'quantization'),
    ('detector', 'vidicon', 'calibrated_sky_dn'),
    ('artifact_modes', 'shape_defaults', 'banding'),
    ('artifact_modes', 'shape_defaults', 'beam_bend'),
    ('artifact_modes', 'shape_defaults', 'residual_image'),
    ('artifact_modes', 'shape_defaults', 'readout_dark'),
    ('artifact_modes', 'shape_defaults', 'reseau_scars'),
)


@pytest.mark.parametrize('name', _VOYAGER_CAMERAS)
def test_each_voyager_camera_states_every_optical_key_itself(name: str) -> None:
    """A Voyager entry inherits nothing: it has no base and states each optical key."""
    raw = YAML(typ='safe').load((INSTRUMENT_CONFIG_DIR / 'vgiss.yaml').read_text())
    entry = raw[name]
    assert 'base' not in entry
    missing = []
    for path in _VOYAGER_OPTICAL_KEYS:
        node: Any = entry
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            missing.append('.'.join(path))
    assert missing == []


def test_the_bare_vgiss_name_is_not_an_instrument() -> None:
    """A scene that writes the family name instead of a camera fails."""
    with pytest.raises(ValueError, match=r'vgiss'):
        load_instrument_catalog().entry('vgiss')


# Each Voyager 2 camera's kernel is its fit to real stars on RAW frames, stretched to GEOMED
# pixels at the frame's median stretch, without the archive's resample (the chain's raw grid
# resamples): the core's two sigmas and angle (#1319) and the wing fraction with their
# errors, and the wing's r0 and n.  The narrow angle wing is the fit to 12 images of 6 stars
# (#1259), with r0 and n held, and the wing measured on 15 stars (#1490) does not replace it;
# the wide angle wing is the earlier raw fit's, and the stacked profile of 82 stars
# (#1490) does not replace it.  The core's errors are the frame bootstrap's, scaled by the stretch.
_VGISS_2_NAC_FIT_SIGMA_PX = {'sigma_u': (0.896, 0.03), 'sigma_v': (0.619, 0.06)}
_VGISS_2_NAC_FIT_ANGLE_DEG, _VGISS_2_NAC_FIT_ANGLE_ERR_DEG = -14.2, 2.9
_VGISS_2_NAC_FIT_W, _VGISS_2_NAC_FIT_W_ERR = 0.093, 0.019
_VGISS_2_NAC_FIT_R0_PX, _VGISS_2_NAC_FIT_N = 2.350, 3.0
_VGISS_2_WAC_FIT_SIGMA_PX = {'sigma_u': (0.877, 0.04), 'sigma_v': (0.414, 0.04)}
_VGISS_2_WAC_FIT_ANGLE_DEG, _VGISS_2_WAC_FIT_ANGLE_ERR_DEG = -34.7, 2.2
_VGISS_2_WAC_FIT_W, _VGISS_2_WAC_FIT_W_ERR = 0.604, 0.061
_VGISS_2_WAC_FIT_R0_PX, _VGISS_2_WAC_FIT_N = 2.359, 5.0


def test_the_voyager_2_narrow_angle_kernel_is_its_fit_to_real_stars() -> None:
    """The Voyager 2 narrow angle kernel is its fit to real stars, within the errors."""
    kernel = resolve_psf_kernel('vgiss_2_nac')
    assert kernel is not None
    for key, (value, err) in _VGISS_2_NAC_FIT_SIGMA_PX.items():
        assert getattr(kernel, key) == pytest.approx(value, abs=err)
    assert kernel.angle_deg == pytest.approx(
        _VGISS_2_NAC_FIT_ANGLE_DEG, abs=_VGISS_2_NAC_FIT_ANGLE_ERR_DEG
    )
    assert kernel.w == pytest.approx(_VGISS_2_NAC_FIT_W, abs=_VGISS_2_NAC_FIT_W_ERR)
    assert kernel.wing == MoffatWing(form='moffat', r0=_VGISS_2_NAC_FIT_R0_PX, n=_VGISS_2_NAC_FIT_N)


def test_the_voyager_2_wide_angle_kernel_is_its_fit_to_real_stars() -> None:
    """The Voyager 2 wide angle kernel is its fit to real stars, within the errors."""
    kernel = resolve_psf_kernel('vgiss_2_wac')
    assert kernel is not None
    for key, (value, err) in _VGISS_2_WAC_FIT_SIGMA_PX.items():
        assert getattr(kernel, key) == pytest.approx(value, abs=err)
    assert kernel.angle_deg == pytest.approx(
        _VGISS_2_WAC_FIT_ANGLE_DEG, abs=_VGISS_2_WAC_FIT_ANGLE_ERR_DEG
    )
    assert kernel.w == pytest.approx(_VGISS_2_WAC_FIT_W, abs=_VGISS_2_WAC_FIT_W_ERR)
    assert kernel.wing == MoffatWing(form='moffat', r0=_VGISS_2_WAC_FIT_R0_PX, n=_VGISS_2_WAC_FIT_N)


@pytest.mark.parametrize('name', ['vgiss_2_nac', 'vgiss_2_wac'])
def test_each_voyager_2_core_is_longer_than_wide_along_its_own_angle(name: str) -> None:
    """The measured stars of each Voyager 2 camera are elongated, so the core's sigmas differ."""
    kernel = resolve_psf_kernel(name)
    assert kernel is not None
    assert kernel.sigma_u > kernel.sigma_v


@pytest.mark.parametrize('name', ['vgiss_1_nac', 'vgiss_1_wac'])
def test_each_voyager_1_core_is_round_until_its_stars_are_measured(name: str) -> None:
    """No Voyager 1 star frame measures an elongation, so the core stays round."""
    kernel = resolve_psf_kernel(name)
    assert kernel is not None
    assert kernel.sigma_u == kernel.sigma_v
    assert kernel.angle_deg == 0.0


@pytest.mark.parametrize('name', ['vgiss_1_nac', 'vgiss_1_wac'])
def test_each_voyager_1_kernel_has_a_moffat_wing(name: str) -> None:
    """The Voyager 1 entries state a Moffat wing until their own stars are measured."""
    kernel = resolve_psf_kernel(name)
    assert kernel is not None
    assert kernel.wing == MoffatWing(form='moffat', r0=2.0, n=3.0)


def test_a_star_broadening_slope_that_is_not_positive_is_refused(tmp_path: Path) -> None:
    """The broadening's slope is a positive number, as the schema states it."""
    text = (INSTRUMENT_CONFIG_DIR / 'vgiss.yaml').read_text()
    bad = text.replace('slope_px2_per_dn: 1.29e-3', 'slope_px2_per_dn: -1.0', 1)
    assert bad != text
    with pytest.raises(SchemaError, match=r'vidicon.star_broadening.slope_px2_per_dn'):
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, {'vgiss.yaml': bad}))


@pytest.mark.parametrize('name', ['vgiss_1_nac', 'vgiss_1_wac'])
def test_a_voyager_1_entry_states_no_star_broadening(name: str) -> None:
    """Voyager 1's point-source response is unmeasured, so its entries have no broadening."""
    vidicon = load_instrument_catalog().entry(name).detector.vidicon
    assert vidicon is not None
    assert vidicon.star_broadening is None
