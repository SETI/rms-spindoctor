"""The simulated-instrument catalog's loader: what it accepts.

The refused configurations are in ``test_catalog_refusals``.  Inheritance between
entries, an entry's survival through pickling, and a readout mode's typing of the
detector keys are checked here too.
"""

import pickle
from pathlib import Path
from typing import get_type_hints

import pytest
from ruamel.yaml import YAML
from tests.spindoctor.sim.fictional_camera import (
    CAMERA_ENTRY,
    OFFERED,
    VIDICON_BLOCK,
    camera_config,
    camera_with,
    catalog_dir_with,
    generic_without,
    keyed,
)

from spindoctor.schema import SchemaError
from spindoctor.sim.instruments.catalog import (
    INSTRUMENT_CONFIG_DIR,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.instruments.schema_detector import Detector, ReadoutMode


def test_the_packaged_catalog_holds_every_top_level_key() -> None:
    """Every top-level key of a packaged file, other than the generic entry, is a camera."""
    yaml = YAML(typ='safe')
    keys = [key for path in INSTRUMENT_CONFIG_DIR.glob('*.yaml') for key in yaml.load(path)]
    assert [*sim_instrument_names(), 'generic'] == sorted(keys, key=lambda s: (s == 'generic', s))


def test_a_null_removes_an_inherited_key(tmp_path: Path) -> None:
    """An entry that sets an inherited readout mode to null drops it."""
    directory = catalog_dir_with(
        tmp_path, {'cam.yaml': camera_config('base: coiss_nac\nreadout_modes: {4: null}\n')}
    )
    entry = load_instrument_catalog(config_dir=directory).entry('cam')
    assert sorted(entry.readout_modes) == [1, 2]


def test_a_base_does_not_pass_on_its_realism_cohort(tmp_path: Path) -> None:
    """If an entry's base claims a realism cohort, the entry itself claims none."""
    directory = catalog_dir_with(tmp_path, {'cam.yaml': camera_config('base: coiss_calib_nac\n')})
    entry = load_instrument_catalog(config_dir=directory).entry('cam')
    assert entry.realism_cohort == []


def test_a_problem_two_entries_inherit_is_reported_once(tmp_path: Path) -> None:
    """A bad value in a base is one line, though both entries that inherit it fail."""
    files = {
        'generic.yaml': generic_without('    bias_dn: 20.0\n').replace(
            '    quantization: exact\n', '    quantization: exact\n    bias_dn: -1.0\n'
        ),
        'cam.yaml': camera_config('base: generic\n'),
    }
    line = (
        'generic.yaml: generic: detector.bias_dn: '
        'expected a non-negative number or a mapping, got -1.0'
    )
    with pytest.raises(SchemaError) as caught:
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, files))
    assert str(caught.value).splitlines() == [line]


def test_a_readout_mode_bias_state_outside_the_gain_table_is_reported(tmp_path: Path) -> None:
    """A readout mode's bias table lists only states the gain table has."""
    text = (INSTRUMENT_CONFIG_DIR / 'coiss.yaml').read_text()
    bad = text.replace('    2: {bias_dn: {0: 32.0,', '    2: {bias_dn: {4: 1.0, 0: 32.0,', 1)
    assert bad != text
    line = (
        'coiss.yaml: coiss_nac: readout_modes.2.bias_dn: the bias states [0, 1, 2, 3, 4] are not '
        'all among the gain states [0, 1, 2, 3]'
    )
    with pytest.raises(SchemaError) as caught:
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, {'coiss.yaml': bad}))
    assert str(caught.value).splitlines() == [line]


def test_a_readout_mode_bias_without_its_ls8b_bias_is_reported(tmp_path: Path) -> None:
    """A mode that states its bias_dn also states bias_ls8b_dn, as the unbinned table is not its."""
    text = (INSTRUMENT_CONFIG_DIR / 'coiss.yaml').read_text()
    old = ', bias_ls8b_dn: {2: 145.0}}\n'
    bad = text.replace(old, '}\n', 1)
    assert bad != text
    with pytest.raises(SchemaError, match=r'readout_modes.4.bias_ls8b_dn: the mode states its own'):
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, {'coiss.yaml': bad}))


def test_a_vidicon_readout_mode_states_a_bias_for_its_implicit_state(tmp_path: Path) -> None:
    """A camera without a gain table offers state 0, so its readout mode may bias it."""
    config = camera_config('base: vgiss_1_nac\nreadout_modes: {1: {bias_dn: {0: 21.0}}}\n')
    directory = catalog_dir_with(tmp_path, {'cam.yaml': config})
    entry = load_instrument_catalog(config_dir=directory).entry('cam')
    assert entry.readout_modes[1].bias_dn == {0: 21.0}


def test_a_rule_two_entries_break_by_inheriting_is_reported_once(tmp_path: Path) -> None:
    """A rule a base breaks between two of its own keys is one line, for the base alone."""
    text = (INSTRUMENT_CONFIG_DIR / 'coiss.yaml').read_text()
    bad = text.replace(
        '    2: {bias_dn: {0: 32.0, 1: 101.0, 2: 118.0, 3: 355.0}, '
        'bias_ls8b_dn: {2: 115.0, 3: 97.0}}\n',
        '    2: {gain_e_per_dn_by_state: {0: 1.0}}\n',
        1,
    )
    assert bad != text
    line = (
        'coiss.yaml: coiss_nac: readout_modes.2.gain_e_per_dn_by_state: the states [0] differ '
        'from detector.gain_e_per_dn_by_state [0, 1, 2, 3]'
    )
    with pytest.raises(SchemaError) as caught:
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, {'coiss.yaml': bad}))
    assert str(caught.value).splitlines() == [line]


# An entry that turns an inherited CCD into a vidicon, with its binned modes, its
# shutter offset, and its signal fraction dropped.
_AS_VIDICON = (
    'base: coiss_nac\nreadout_modes: {2: null, 4: null}\ndetector:\n  detector_model: vidicon\n'
    '  exposure_ref_sec: 1.0\n  shutter_offset_sec: null\n  signal_full_scale_frac: null\n'
    + VIDICON_BLOCK
)


_AS_VIDICON_STARS = _AS_VIDICON + 'star_flux: {e_per_s_vmag0: null, dn_per_s_vmag0: 1.0e+5}\n'


# A base whose rules hold, for the entries that break one by changing one of its keys.
_BASE = keyed(
    'base_cam',
    camera_with('{0: 2.0}', '{0: 2.0, 1: 1.0}').replace(
        '  1: {}', '  1: {}\n  2: {default_gain_state: 1}'
    )
    + 'filters:\n  throughput_e_per_s_per_if: {CLR: 1.0}\n  clear: CLR\n',
).replace(
    'offered: [missing_lines]', 'offered: [missing_lines]\n    unavailable_reasons: {bloom: x}'
)


@pytest.mark.parametrize(
    ('entry', 'path'),
    [
        ('base: coiss_calib_nac\ndata_units: raw_dn\n', 'detector.dark_sky_ceiling_if'),
        (_AS_VIDICON.replace('2: null, ', ''), 'readout_modes.2'),
        (_AS_VIDICON, 'star_flux'),
        (_AS_VIDICON_STARS, 'filters'),
        (
            _AS_VIDICON_STARS
            + 'filters: null\nmethane_band_filters: []\n'
            + 'psf: {filter_kernels: null, filter_law: null}\n',
            'artifact_modes.offered',
        ),
        (
            'base: vgiss_1_nac\n'
            + CAMERA_ENTRY[CAMERA_ENTRY.index('detector:') : CAMERA_ENTRY.index('readout_modes:')],
            'detector.vidicon',
        ),
        (
            'base: vgiss_1_nac\ndetector: {calibrated_sky_if: 1.0e-3}\n',
            'detector.calibrated_sky_if',
        ),
        (
            'base: nhlorri\ndetector: {gain_e_per_dn_by_state: {1: 20.0}}\n',
            'readout_modes.4.gain_e_per_dn_by_state',
        ),
        (
            'base: base_cam\ndetector: {gain_e_per_dn_by_state: {1: null}}\n',
            'readout_modes.2.default_gain_state',
        ),
        (
            'base: gossi\ndetector: {gain_e_per_dn_by_state: {2: null, 3: null}}\n',
            'detector.default_gain_state',
        ),
        (
            'base: coiss_nac\ndownlink_tables:\n'
            + '  tables: {table_12_to_8: null, main: {decoded_dn: [0.0, 1.0]}}\n',
            'downlink_tables.default',
        ),
        (
            'base: coiss_nac\nfilters: {throughput_e_per_s_per_if: {CL1+CL2: null}}\n',
            'filters.clear',
        ),
        (
            'base: nhlorri\nartifact_modes: {offered: [missing_lines], shape_defaults: null}\n',
            'artifact_modes.instrument_defaults.banding',
        ),
        (
            'base: base_cam\nartifact_modes: {offered: [missing_lines, bloom]}\n',
            'artifact_modes.unavailable_reasons.bloom',
        ),
        ('base: coiss_nac\ndetector: {exposure_ref_sec: 1.0}\n', 'detector.exposure_ref_sec'),
        ('base: nhlorri\ndetector: {exposure_ref_sec: null}\n', 'detector'),
        (
            'base: coiss_nac\ndetector: {signal_full_scale_e: 5.0e+4}\n',
            'detector.signal_full_scale_e',
        ),
    ],
    ids=[
        'dark-sky-ceiling',
        'binned-vidicon',
        'star-zero-point-unit',
        'filters-on-a-vidicon',
        'mode-chain',
        'vidicon-chain-on-a-ccd',
        'sky-in-if-on-a-vidicon-chain',
        'readout-gain-states',
        'readout-default-gain-state',
        'default-gain-state',
        'default-downlink-table',
        'clear-filter',
        'default-mode-not-offered',
        'unavailable-mode-offered',
        'sun-scaled-exposure-ref',
        'unscaled-exposure-ref-removed',
        'sun-scaled-signal-scale',
    ],
)
def test_the_entry_that_breaks_a_rule_with_its_base_is_the_one_reported(
    tmp_path: Path, entry: str, path: str
) -> None:
    """When an entry's key and an inherited key don't fit, the line gives the entry alone."""
    files = {'base.yaml': _BASE, 'cam.yaml': camera_config(entry)}
    with pytest.raises(SchemaError) as caught:
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, files))
    assert [(issue.source, issue.path) for issue in caught.value.issues] == [
        ('cam.yaml: cam', path)
    ]


def test_an_offered_mode_that_is_not_registered_is_one_line(tmp_path: Path) -> None:
    """A bad item of the offered list is reported once, not again for the 'all' choice."""
    text = camera_config(camera_with(OFFERED, 'offered: [missing_lines, bogus]'))
    with pytest.raises(SchemaError) as caught:
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, {'cam.yaml': text}))
    assert len(caught.value.issues) == 1


def test_an_entry_survives_pickling() -> None:
    """Every packaged entry pickles, its artifact-mode tables included."""
    entries = dict(load_instrument_catalog().entries)
    assert pickle.loads(pickle.dumps(entries)) == entries


def test_a_readout_mode_types_each_detector_key_as_the_detector_does() -> None:
    """A readout mode's fields are the detector's, with the same types, all optional."""
    detector = get_type_hints(Detector, include_extras=True)
    expected = {name: hint | None for name, hint in detector.items()}
    assert get_type_hints(ReadoutMode, include_extras=True) == expected


def test_a_readout_mode_bias_table_may_leave_a_gain_state_out(tmp_path: Path) -> None:
    """A bias table with a gap among the gain states loads; the gap has no entry."""
    text = (INSTRUMENT_CONFIG_DIR / 'coiss.yaml').read_text()
    old = '    2: {bias_dn: {0: 32.0, 1: 101.0, 2: 118.0, 3: 355.0}, bias_ls8b_dn'
    gapped = text.replace(old, '    2: {bias_dn: {0: 32.0, 2: 118.0, 3: 355.0}, bias_ls8b_dn', 1)
    assert gapped != text
    directory = catalog_dir_with(tmp_path, {'coiss.yaml': gapped})
    entry = load_instrument_catalog(config_dir=directory).entry('coiss_nac')
    assert entry.readout_modes[2].bias_dn == {0: 32.0, 2: 118.0, 3: 355.0}
