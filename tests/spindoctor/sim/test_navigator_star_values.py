"""The navigator's star values for the simulated cameras.

Each raw-DN navigator block states its own DN zero point and, for every binned mode its
camera offers, the mode's read noise and zero point.  Each value agrees with the
simulator's camera within the digits the navigator's config file writes it with.

A scene's ``instrument_config.noise`` overrides must be a mapping, and their binned-mode
table holds no null.  The scene validator checks every value a scene sets that the
faint-star limit reads, unbinned and binned, at every binning: a read noise is a finite
number of at least 0, a zero point and the PSF width are finite and positive, and none
of them is null.  A camera whose navigator block has star photometry gives its limit
from the photometry, so a scene for one sets these values nowhere; the generic camera's
limit reads them.  The table is keyed by binning factors of at least 2, holds only
entries that a frame of the instrument reads, and each of its entries is a mapping that sets
only a read noise and a zero point.

Each instrument entry spells every readout mode and gain state that it catalogs as its
navigator block's star photometry spells them, and a spelled gain state counts the
electrons per DN that the simulator's camera counts in that state.
"""

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.nodes import MappingNode, Node
from tests.spindoctor.sim.scenes import frame_scene, settings_for

import spindoctor
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_camera import BinnedNoise, StarPhotometry
from spindoctor.sim.instruments.catalog import (
    GENERIC_INSTRUMENT,
    instrument_entry,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.instruments.navigator_link import (
    resolve_sim_inst_config,
    scene_camera_block,
)
from spindoctor.sim.instruments.resolvers import (
    cataloged_binnings,
    resolve_data_units,
    resolve_detector_defaults,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_scene, validate_sim_params

_CONFIG_FILES_DIR = Path(spindoctor.__file__).parent / 'config_files'


def _raw_dn_navigator_instruments() -> list[str]:
    """The entries whose navigator block reads raw DN, so it uses a DN star zero point.

    The navigator's star limit (``ObsSim.star_max_usable_vmag``) reads
    ``star_flux_dn_per_s_vmag0`` exactly when the block's ``data_units`` is
    ``raw_dn``; a calibrated block never consults it.  It reads each entry's own units
    instead of resolving its navigator block, so a block without units fails its own
    test instead of breaking collection of this file.
    """
    return [
        name
        for name in (*sim_instrument_names(), GENERIC_INSTRUMENT)
        if resolve_data_units(name) == 'raw_dn'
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


@pytest.mark.parametrize('instrument', _raw_dn_navigator_instruments())
def test_the_navigator_states_a_zero_point_for_a_raw_dn_block(instrument: str) -> None:
    """A raw-DN navigator block states its own DN zero point.

    Without one the navigator falls back to the generic block's value silently.
    """
    navigator = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).noise
    assert navigator.star_flux_dn_per_s_vmag0 is not None


@pytest.mark.parametrize('instrument', _raw_dn_navigator_instruments())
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
    # A block without the key fails here and in the test above, which says why.
    stated = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).noise.star_flux_dn_per_s_vmag0
    step = _written_step(instrument, 'noise', 'star_flux_dn_per_s_vmag0')
    assert zero_point == pytest.approx(stated, rel=0.0, abs=step / 2.0)


@pytest.mark.parametrize('instrument', _raw_dn_navigator_instruments())
def test_the_navigator_states_values_for_each_binned_mode(instrument: str) -> None:
    """A raw-DN navigator block has a ``by_binning`` entry for each binned mode offered.

    Without one the star limit of a frame in that mode reads the unbinned values.
    """
    navigator = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).noise
    offered = {binning for binning in cataloged_binnings(instrument) if binning != 1}
    assert set(navigator.by_binning or {}) == offered


_BINNED_RAW_DN_MODES = [
    (instrument, binning)
    for instrument in _raw_dn_navigator_instruments()
    for binning in cataloged_binnings(instrument)
    if binning != 1
]


def _binned_mode(instrument: str, binning: int) -> BinnedNoise:
    """The navigator block's values for one binned readout mode of an instrument."""
    table = resolve_sim_inst_config(DEFAULT_CONFIG, instrument).noise.by_binning
    assert table is not None
    return table[binning]


def _binned_mode_detector(instrument: str, binning: int) -> Any:
    """The detector parameters a scene in this mode renders with, catalog values on."""
    scene = {
        'instrument': instrument,
        'size_v': 32,
        'size_u': 32,
        'random_seed': 42,
        'detector': {'binning': binning},
        'artifacts': {'instrument_defaults': True},
    }
    return settings_for(scene).detector


@pytest.mark.parametrize(('instrument', 'binning'), _BINNED_RAW_DN_MODES)
def test_the_navigator_binned_zero_point_matches_the_simulators(
    instrument: str, binning: int
) -> None:
    """A binned mode's DN zero point is the simulator's, within the navigator's rounding.

    The simulator's electron zero point is converted through the mode's gain.
    """
    zero_point, domain = resolve_star_flux_zero_point(instrument)
    assert domain == 'electrons'
    zero_point /= _binned_mode_detector(instrument, binning).gain_e_per_dn
    mode = _binned_mode(instrument, binning)
    step = _written_step(instrument, 'noise', 'by_binning', binning, 'star_flux_dn_per_s_vmag0')
    assert zero_point == pytest.approx(mode.star_flux_dn_per_s_vmag0, rel=0.0, abs=step / 2.0)


@pytest.mark.parametrize(('instrument', 'binning'), _BINNED_RAW_DN_MODES)
def test_the_navigator_binned_read_noise_matches_the_simulators(
    instrument: str, binning: int
) -> None:
    """A binned mode's read noise in DN is the simulator's, within the navigator's rounding.

    The simulator's read noise for the mode, in electrons, is converted through the
    mode's gain.
    """
    detector = _binned_mode_detector(instrument, binning)
    read_noise_dn = detector.read_noise_e / detector.gain_e_per_dn
    mode = _binned_mode(instrument, binning)
    step = _written_step(instrument, 'noise', 'by_binning', binning, 'read_noise_dn')
    assert read_noise_dn == pytest.approx(mode.read_noise_dn, rel=0.0, abs=step / 2.0)


def _scene(
    instrument_config: Any, *, instrument: str = 'coiss_nac', binning: int = 2
) -> dict[str, Any]:
    """A scene with the given ``instrument_config`` overrides, summed 2x2 by default."""
    scene = frame_scene(instrument=instrument, size=32, instrument_config=instrument_config)
    if binning != 1:
        scene['detector'] = {'binning': binning}
    return scene


@pytest.mark.parametrize(
    ('table', 'message'),
    [
        ([2], r'instrument_config\.noise\.by_binning: expected a mapping, got list \[2\]$'),
        (
            {2: {'star_flux_dn_per_s_vmag0': -3.33e5}},
            r'instrument_config\.noise\.by_binning\.2\.star_flux_dn_per_s_vmag0: expected a '
            r'positive number, got -333000\.0$',
        ),
        (
            {'x2': {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0}},
            r'instrument_config\.noise\.by_binning\.x2: expected an integer as the key, got '
            r"str 'x2'$",
        ),
        (
            {2: {'gain_e_per_dn': 28.0}},
            r"instrument_config\.noise\.by_binning\.2: unknown keys: \['gain_e_per_dn'\]$",
        ),
        (
            {2: 5.0},
            r'instrument_config\.noise\.by_binning\.2: expected a mapping, got float 5\.0$',
        ),
    ],
    ids=[
        'not_a_mapping',
        'negative_zero_point',
        'not_a_binning',
        'unknown_value',
        'entry_not_a_mapping',
    ],
)
def test_a_scene_with_a_malformed_by_binning_override_is_refused(table: Any, message: str) -> None:
    """A scene's binned-mode table must map binning factors to the two usable values."""
    scene = _scene({'noise': {'by_binning': table}})
    with pytest.raises(SimSceneValidationError, match=message):
        validate_scene(scene, source='by_binning_probe')


def test_an_unbinned_scene_with_a_malformed_by_binning_override_is_refused() -> None:
    """An unbinned frame never reads the table, but the table is checked all the same.

    The entry's negative read noise is refused under the rule for an unbinned one.
    """
    scene = _scene({'noise': {'by_binning': {2: {'read_noise_dn': -1.0}}}}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.by_binning\.2\.read_noise_dn: expected a '
        r'non-negative number, got -1\.0$',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_an_unbinned_negative_read_noise_is_refused() -> None:
    """The unbinned read noise follows the same rule as a binned mode's."""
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


def test_a_null_binned_noise_value_is_refused() -> None:
    """A null star-limit value inside a binned mode's noise table is refused."""
    scene = _scene({'noise': {'by_binning': {2: {'read_noise_dn': None}}}})
    path = r'instrument_config\.noise\.by_binning\.2\.read_noise_dn'
    with pytest.raises(
        SimSceneValidationError,
        match=rf'{path} is null; leave the key out to take its default',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_a_binning_key_written_as_digits_names_that_mode() -> None:
    """A scene that writes a binned mode's key as ``'2'`` overrides mode 2.

    A scene read through JSON carries every key as a string, so both spellings must
    reach the same entry.
    """
    overrides = {'noise': {'by_binning': {'2': {'read_noise_dn': 3.0}}}}
    scene = {'instrument': 'coiss_nac', 'instrument_config': overrides}
    by_binning = scene_camera_block(DEFAULT_CONFIG, scene).noise.by_binning
    assert by_binning is not None
    assert by_binning[2].read_noise_dn == 3.0


def test_a_binning_key_written_as_a_float_is_refused() -> None:
    """A key ``2.0`` is refused as written: a scene file's keys are strings or integers.

    ``2.0`` equals and hashes as the packaged table's key ``2``, so it must be refused
    before the scene's table is merged over the packaged one.
    """
    table = {2.0: {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0e6}}
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.by_binning: expected a string or integer key, got '
        r'float 2\.0$',
    ):
        validate_sim_params(_scene({'noise': {'by_binning': table}}), source='by_binning_probe')


def test_a_binning_key_below_2_is_refused() -> None:
    """A binned mode's key is a binning factor of at least 2."""
    table = {1: {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0e6}}
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.by_binning\.1: expected a number of at least 2 as '
        r'the key, got 1$',
    ):
        validate_sim_params(_scene({'noise': {'by_binning': table}}), source='by_binning_probe')


def test_an_entry_for_a_binning_the_instrument_does_not_offer_is_refused() -> None:
    """No frame of the instrument reads an entry for a binning its readout modes lack."""
    table = {2: {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0e6}}
    scene = _scene({'noise': {'by_binning': table}}, instrument=GENERIC_INSTRUMENT, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=r"instrument_config\.noise\.by_binning\.2 is never read: instrument 'generic' "
        r'offers binnings 1\. Leave the entry out\.',
    ):
        validate_sim_params(scene, source='by_binning_probe')


def test_a_by_binning_override_on_a_camera_with_star_photometry_is_refused() -> None:
    """A camera with star photometry gives its star limit from it, at every binning.

    The camera offers 2x2 summing, but no frame's limit reads the table.
    """
    table = {2: {'read_noise_dn': 1.0, 'star_flux_dn_per_s_vmag0': 1.0e6}}
    scene = _scene({'noise': {'by_binning': table}})
    with pytest.raises(
        SimSceneValidationError,
        match=r'instrument_config\.noise\.by_binning is never read: instrument '
        r"'coiss_nac' has a star limit that reads the star_photometry of its navigator "
        r'block\. Leave the table out\.',
    ):
        validate_sim_params(scene, source='by_binning_probe')


@pytest.mark.parametrize('key', ['read_noise_dn', 'star_flux_dn_per_s_vmag0'])
def test_an_unbinned_noise_value_on_a_camera_with_star_photometry_is_refused(key: str) -> None:
    """A camera with star photometry gives its star limit from it, so both values go unread."""
    scene = _scene({'noise': {key: 5.0}}, binning=1)
    with pytest.raises(
        SimSceneValidationError,
        match=rf"instrument_config\.noise\.{key} is never read: instrument 'coiss_nac' has a "
        r'star limit that reads the star_photometry of its navigator block\. Leave the key '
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
