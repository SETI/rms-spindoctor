"""The navigator's star values for the simulated cameras.

A navigator block that has no star photometry states its own DN zero point, and the value
agrees with the simulator's camera within the digits the navigator's config file writes it
with.

A scene's ``instrument_config.noise`` overrides must be a mapping.  The scene validator
checks every value a scene sets that the faint-star limit reads: a read noise is a finite
number of at least 0, a zero point and the PSF width are finite and positive, and none
of them is null.  A camera whose navigator block has star photometry gives its limit
from the photometry, so a scene for one sets these values nowhere; the generic camera's
limit reads them.  A scene has no table of noise values by binning, so that key is unknown.

Each instrument entry spells every readout mode and gain state that it catalogs as its
navigator block's star photometry spells them, and a spelled gain state counts the
electrons per DN that the simulator's camera counts in that state.
"""

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.nodes import MappingNode, Node
from tests.spindoctor.sim.scenes import frame_scene, settings_for

import spindoctor
from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.config.sections_camera import StarPhotometry
from spindoctor.sim.instruments.catalog import (
    GENERIC_INSTRUMENT,
    instrument_entry,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.instruments.navigator_link import (
    resolve_sim_inst_config,
    scene_body_shape_config,
)
from spindoctor.sim.instruments.resolvers import (
    cataloged_binnings,
    resolve_data_units,
    resolve_detector_defaults,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import NavigatorScene
from spindoctor.sim.scene.validate import validate_scene, validate_sim_params

_CONFIG_FILES_DIR = Path(spindoctor.__file__).parent / 'config_files'


def _star_limit_noise_instruments() -> list[str]:
    """The entries whose navigator block gives the star limit from noise values.

    The navigator's star limit (``ObsSim.star_max_usable_vmag``) reads
    ``star_flux_dn_per_s_vmag0`` exactly when the block is raw DN and has no star
    photometry; any other block gives the limit from its photometry.  It reads each
    entry's own units instead of resolving its navigator block, so a block without units
    fails its own test instead of breaking collection of this file.
    """
    return [
        name
        for name in (*sim_instrument_names(), GENERIC_INSTRUMENT)
        if resolve_data_units(name) == 'raw_dn'
        and resolve_sim_inst_config(DEFAULT_CONFIG, name).star_photometry is None
    ]


def _child(node: Node, key: str) -> Node | None:
    """The value node under ``key`` in a mapping node, or None when there is none."""
    if not isinstance(node, MappingNode):
        return None
    return next((value for name, value in node.value if name.value == key), None)


def _written_step(instrument: str, *keys: str | int) -> float:
    """The place value of the last digit a navigator value is written with.

    The parsed number can't tell ``0.400`` from ``0.4``, so this reads the text of the
    value in the packaged config file that sets it last, under the instrument's
    navigator section and detector: ``3.61e7`` gives 1e5, and ``0.400`` gives 1e-3.

    Parameters:
        instrument: The simulated instrument whose navigator block holds the value.
        *keys: The value's key path inside the block.

    Returns:
        The place value of the value's last written digit.
    """
    navigator = load_instrument_catalog().entry(instrument).navigator
    path = ['instruments', navigator.section, navigator.detector, *keys]
    text = None
    for config_file in sorted(_CONFIG_FILES_DIR.glob('*.yaml')):
        node: Node | None = YAML().compose(config_file.read_text(encoding='utf-8'))
        for key in path:
            if key is not None and node is not None:
                node = _child(node, str(key))
        if node is not None:
            text = node.value
    assert isinstance(text, str), f'no config file sets {path}'
    exponent = Decimal(text).as_tuple().exponent
    assert isinstance(exponent, int)
    return float(Decimal(1).scaleb(exponent))


@pytest.mark.parametrize('instrument', _star_limit_noise_instruments())
def test_the_navigator_zero_point_matches_the_simulators(instrument: str) -> None:
    """The navigator's DN zero point is the simulator's, within its own rounding.

    The navigator states its value separately, so the information boundary holds;
    this test detects the two drifting apart by more than half the place value of the
    last digit the navigator's config file writes, so a difference the navigator's
    rounding explains passes.  A CCD's zero point is in electrons, converted through
    the gain that a scene with no detector settings renders with; a vidicon's is
    already DN.
    """
    zero_point, domain = resolve_star_flux_zero_point(instrument)
    if domain == 'electrons':
        zero_point /= settings_for(
            {'instrument': instrument, 'random_seed': 42}
        ).detector.gain_e_per_dn
    # The block's own schema requires the key, so it is set here.
    stated = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).noise.star_flux_dn_per_s_vmag0
    step = _written_step(instrument, 'noise', 'star_flux_dn_per_s_vmag0')
    assert zero_point == pytest.approx(stated, rel=0.0, abs=step / 2.0)


def _scene(
    instrument_config: Any, *, instrument: str = 'coiss_nac', binning: int = 2
) -> dict[str, Any]:
    """A scene with the given ``instrument_config`` overrides, summed 2x2 by default."""
    scene = frame_scene(instrument=instrument, size=32, instrument_config=instrument_config)
    if binning != 1:
        scene['detector'] = {'binning': binning}
    return scene


def test_a_scene_that_writes_by_binning_is_refused_as_an_unknown_key() -> None:
    """A scene has no binned-mode table of noise values, so the key is unknown."""
    table = {2: {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0e6}}
    with pytest.raises(
        SimSceneValidationError,
        match=r"instrument_config\.noise: unknown keys: \['by_binning'\]$",
    ):
        validate_scene(_scene({'noise': {'by_binning': table}}), source='by_binning_probe')


def test_an_unbinned_negative_read_noise_is_refused() -> None:
    """A negative read noise is refused."""
    scene = _scene({'noise': {'read_noise_dn': -1.0}}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.read_noise_dn: expected a non-negative number, got '
        r'-1\.0$',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_an_unbinned_zero_point_of_zero_is_refused() -> None:
    """A zero point of 0 leaves no star above the noise, so it must be positive."""
    scene = _scene({'noise': {'star_flux_dn_per_s_vmag0': 0.0}}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.star_flux_dn_per_s_vmag0: expected a positive '
        r'number, got 0\.0$',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_a_star_psf_sigma_of_zero_is_refused() -> None:
    """The PSF width must be positive, since the faint-star limit divides by it."""
    scene = _scene({'star_psf_sigma': 0.0}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.star_psf_sigma: expected a positive number, got 0\.0$',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_a_noise_override_that_is_not_a_mapping_is_refused() -> None:
    """``instrument_config.noise`` must be a mapping, or the frame's star limit can't read it."""
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise: expected a mapping, got list \[2\]$',
    ):
        validate_sim_params(_scene({'noise': [2]}), source='by_binning_probe')


@pytest.mark.parametrize('key', ['read_noise_dn', 'star_flux_dn_per_s_vmag0'])
def test_an_unbinned_noise_value_on_a_camera_with_star_photometry_is_refused(key: str) -> None:
    """A camera with star photometry gives its star limit from it, so both values go unread."""
    scene = _scene({'noise': {key: 5.0}}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=rf"instrument_config\.noise\.{key} is never read\. Instrument 'coiss_nac' takes "
        r'its star limit from the star_photometry of its navigator block\. Leave the key '
        r'out\.$',
    ):
        validate_sim_params(scene, source='by_binning_probe')


@pytest.mark.parametrize('key', ['read_noise_dn', 'star_flux_dn_per_s_vmag0'])
def test_an_unbinned_noise_value_on_the_generic_camera_is_accepted(key: str) -> None:
    """The generic camera's star limit reads both values, so a scene may set them."""
    params = _scene({'noise': {key: 5.0}}, instrument=GENERIC_INSTRUMENT, binning=1)
    assert validate_sim_params(params, source='by_binning_probe') is params


def _photometry(instrument: str) -> StarPhotometry:
    """The star photometry of an instrument's navigator block, which must have one."""
    photometry = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).star_photometry
    assert photometry is not None
    return photometry


def _photometry_cases() -> list[tuple[str, int, int]]:
    """Each instrument whose navigator block has star photometry, with each binning and
    gain state that it catalogs."""
    cases: list[tuple[str, int, int]] = []
    for instrument in sim_instrument_names():
        if resolve_sim_inst_config(DEFAULT_CONFIG, instrument).star_photometry is None:
            continue
        for binning in cataloged_binnings(instrument):
            defaults = resolve_detector_defaults(instrument, binning)
            states = defaults.gain_e_per_dn_by_state or {defaults.default_gain_state or 0: 0.0}
            cases.extend((instrument, binning, state) for state in states)
    return cases


@pytest.mark.parametrize(('instrument', 'binning', 'gain_state'), _photometry_cases())
def test_each_readout_state_is_spelled_as_the_star_photometry_spells_it(
    instrument: str, binning: int, gain_state: int
) -> None:
    """Each binning and gain state of a camera reads its own entries of the photometry.

    The entry's ``navigator.star_photometry_states`` gives the readout mode and the gain
    state under keys that the navigator block's ``min_detectable_dn`` and ``gain`` tables
    hold, so the star limit of every frame that the camera renders can be read.
    """
    photometry = _photometry(instrument)
    states = instrument_entry(instrument).navigator.star_photometry_states
    assert states is not None
    spelled = states[binning]
    threshold = photometry.min_detectable_dn[spelled.mode]
    if isinstance(threshold, dict):
        assert spelled.gain_states[gain_state] in threshold
    assert spelled.gain_states[gain_state] in photometry.gain


@pytest.mark.parametrize(
    ('instrument', 'binning', 'gain_state'),
    [case for case in _photometry_cases() if _photometry(case[0]).flux_unit == 'electrons'],
)
def test_each_spelled_gain_state_is_the_cameras_gain(
    instrument: str, binning: int, gain_state: int
) -> None:
    """A spelled gain state's electrons per DN in the photometry is within 10% of the
    simulator's for that gain state."""
    photometry = _photometry(instrument)
    states = instrument_entry(instrument).navigator.star_photometry_states
    assert states is not None
    key = states[binning].gain_states[gain_state]
    table = resolve_detector_defaults(instrument, binning).gain_e_per_dn_by_state
    assert table is not None
    assert photometry.gain[key] == pytest.approx(table[gain_state], rel=0.1)


def test_the_body_shape_configuration_keeps_the_layers_of_its_source(tmp_path: Path) -> None:
    """A file merged by update_config, and its path, survive into the scene's configuration."""
    override = tmp_path / 'override.yaml'
    override.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.123\n',
        encoding='utf-8',
    )
    source = Config()
    source.update_config(override)
    body = SimpleNamespace(
        name='mimas',
        ellipsoid_rms_residual_km=None,
        crater_scale_km=2.0,
        albedo_variation=None,
        shape_class_hint=None,
    )
    nav_params = cast(NavigatorScene, SimpleNamespace(bodies=[body]))
    config = scene_body_shape_config(source, nav_params)
    assert config is not source
    assert config.override_paths == (str(override),)
    assert config.navigation.orchestrator.ensemble.min_confidence == 0.123
    assert config.sky.bodies.shape['MIMAS'].crater_scale_km == 2.0
