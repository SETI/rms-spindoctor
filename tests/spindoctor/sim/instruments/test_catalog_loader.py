"""The simulated-instrument catalog's loader: what it accepts and what it refuses.

Each violation the loader refuses is one case, with the file, the entry, and the key
path in its message.  Inheritance between entries, an entry's survival through
pickling, and a readout mode's typing of the detector keys are checked here too.
"""

import pickle
from pathlib import Path
from typing import get_type_hints

import pytest
from ruamel.yaml import YAML
from tests.spindoctor.sim.fictional_camera import (
    CAMERA_ENTRY,
    camera_config,
    camera_with,
    catalog_dir_with,
    keyed,
)

from spindoctor.schema import SchemaError
from spindoctor.sim.instruments.catalog import (
    INSTRUMENT_CONFIG_DIR,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.instruments.schema_detector import Detector, ReadoutMode

_OFFERED = 'offered: [missing_lines]'


_VIDICON_BLOCK = '  vidicon: {read_noise_line_dn: 1.0, read_noise_pixel_dn: 1.0}\n'


def _generic_without(line: str) -> str:
    """The packaged generic entry with one line removed."""
    text = (INSTRUMENT_CONFIG_DIR / 'generic.yaml').read_text()
    assert text.count(line) == 1
    return text.replace(line, '')


# Each case: the files written over the packaged directory, the expected message, and
# the case's id.  A message that starts with ^ starts a line, so its file is the only one.
def _kernel_with_wing(wing: str | None) -> str:
    """An entry on the generic base whose 16 px PSF window holds a kernel with ``wing``.

    Parameters:
        wing: The wing mapping in YAML flow style, or None to leave the key out.
    """
    wing_key = '' if wing is None else f', wing: {wing}'
    kernel = f'{{sigma_v: 0.7, sigma_u: 0.7, w: 0.1{wing_key}}}'
    return f'base: generic\npsf: {{truncation_px: 16, kernel: {kernel}}}\n'


def _power_law(**keys: float) -> str:
    """A power-law wing of index 2.5 with ``keys`` beside its form and index, in flow style."""
    extra = ''.join(f', {key}: {value}' for key, value in keys.items())
    return f'{{form: power_law, index: 2.5{extra}}}'


def _filter_psf(psf_keys: str, *, wing: str | None = None, passbands: bool = True) -> str:
    """An entry on the generic base with a PSF per filter, over two cataloged filters.

    Parameters:
        psf_keys: The ``psf`` keys that state the per-filter kernels or law, in flow style.
        wing: The wing of the clear kernel; a power law by default.
        passbands: Whether the filter table names a passband table.
    """
    wing = _power_law(r_inner=0.5, r_outer=10.0) if wing is None else wing
    kernel = f'{{sigma_v: 0.7, sigma_u: 0.7, w: 0.1, wing: {wing}}}'
    return (
        f'base: generic\npsf: {{truncation_px: 16, kernel: {kernel}, {psf_keys}}}\n'
        'filters:\n  throughput_e_per_s_per_if: {CL1+CL2: 1.0, CL1+GRN: 2.0}\n'
        '  clear: CL1+CL2\n' + ('  passbands: coiss_nac\n' if passbands else '')
    )


_REFUSED: list[tuple[dict[str, str], str, str]] = [
    (
        {'cam.yaml': camera_config(CAMERA_ENTRY + 'sensor: {}\n')},
        r"^cam\.yaml: cam: unknown keys: \['sensor'\]",
        'unknown-key',
    ),
    (
        {'cam.yaml': camera_config(camera_with('sky_pixel_scale_arcsec: 2.5\n', ''))},
        r"^cam\.yaml: cam: missing required keys: \['sky_pixel_scale_arcsec'\]",
        'missing-required-key',
    ),
    (
        {'cam.yaml': camera_config(camera_with('data_units: raw_dn', 'data_units: reflectance'))},
        r"^cam\.yaml: cam: data_units: 'reflectance' is not one of \['calibrated_if', 'raw_dn'\]",
        'unknown-data-units',
    ),
    (
        {'generic.yaml': _generic_without('  data_units: raw_dn\n')},
        r"^generic\.yaml: generic: missing required keys: \['data_units'\]",
        'generic-without-data-units',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('default_gain_state: 0', 'default_gain_state: 0.5')
            )
        },
        r'^cam\.yaml: cam: detector\.default_gain_state: expected an integer, got float 0\.5',
        'wrong-type',
    ),
    (
        {'cam.yaml': camera_config(camera_with('full_well_e: 5000.0', 'full_well_e: .5e4'))},
        r"detector\.full_well_e: expected a number, got str '\.5e4' \(a number written",
        'number-read-as-a-string',
    ),
    (
        {'cam.yaml': camera_config(camera_with('full_well_e: 5000.0', 'full_well_e: .nan'))},
        r'^cam\.yaml: cam: detector\.full_well_e: expected a finite number, got float nan',
        'non-finite-number',
    ),
    (
        {'cam.yaml': camera_config(camera_with('{0: 2.0}', '{0: 0.0}'))},
        r'^cam\.yaml: cam: detector\.gain_e_per_dn_by_state\.0: expected a positive number, '
        r'got 0\.0',
        'non-positive-gain',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact', '  quantization: exact\n  dark_sky_ceiling_if: 0.0'
                )
            )
        },
        r'^cam\.yaml: cam: detector\.dark_sky_ceiling_if: expected a positive number, got 0\.0',
        'non-positive-dark-sky-ceiling',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact', '  quantization: exact\n  dark_sky_ceiling_if: 2.5e-3'
                )
            )
        },
        r'^cam\.yaml: cam: detector\.dark_sky_ceiling_if: the dark-sky ceiling applies only to '
        r"calibrated_if products, and this entry's data_units is raw_dn",
        'dark-sky-ceiling-on-raw-dn',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(_OFFERED, 'offered: [readout_dark]')
                + '  shape_defaults:\n    readout_dark: {rbi_column_factor: 5.0}\n'
            )
        },
        r'^cam\.yaml: cam: artifact_modes\.shape_defaults\.readout_dark\.rbi_column_factor: '
        r'expected a number in \[0, 1\], got 5\.0',
        'fraction-above-one',
    ),
    (
        {'cam.yaml': camera_config(camera_with('  1: {}', '  1: {}\n  0: {}'))},
        r'^cam\.yaml: cam: readout_modes\.0: expected a positive integer as the key, got 0',
        'binning-below-one',
    ),
    (
        {'cam.yaml': camera_config('navigator: {section: sim\n')},
        r'^cam\.yaml: not valid YAML',
        'yaml-syntax-error',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('read_noise_e: 3.0', 'read_noise_e: 3.0\n  read_noise_e: 9.0')
            )
        },
        r'^cam\.yaml: not valid YAML: (?s:.*)duplicate key',
        'duplicate-key',
    ),
    (
        {'cam.yml': CAMERA_ENTRY},
        r"\['cam\.yml'\] are not instrument config files",
        'file-not-named-yaml',
    ),
    (
        {'cam.yaml': camera_config(camera_with('read_noise_e: 3.0', 'read_noise_e: null'))},
        r'^cam\.yaml: cam: detector\.read_noise_e: null removes the value an earlier layer sets, '
        r'and no earlier layer sets this key',
        'null-without-a-base',
    ),
    (
        {'cam.yaml': camera_config('base: generic\ndistortion_residual: null\n')},
        r'^cam\.yaml: cam: distortion_residual: null removes the value an earlier layer sets, and '
        r'no earlier layer sets this key',
        'null-for-a-key-the-base-lacks',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\nsky_pixel_scale_arcsec: null\n')},
        r"^cam\.yaml: cam: missing required keys: \['sky_pixel_scale_arcsec'\]",
        'null-removing-a-required-key',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\npsf: {truncation_px: null}\n')},
        r"^cam\.yaml: cam: psf: missing required keys: \['truncation_px'\]",
        'null-removing-a-nested-required-key',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\ndetector: {read_noise_e: null}\n')},
        r"^cam\.yaml: cam: detector: a ccd detector requires the keys \['read_noise_e'\]",
        'null-removing-a-ccd-key',
    ),
    (
        {'cam.yaml': camera_config(_kernel_with_wing('{form: airy, r0: 2.0, n: 3.0}'))},
        r"^cam\.yaml: cam: psf\.kernel\.wing\.form: 'airy' is not one of \['moffat', 'power_law'\]",
        'psf-wing-of-an-unknown-form',
    ),
    (
        {'cam.yaml': camera_config(_kernel_with_wing('{r0: 2.0, n: 3.0}'))},
        r"^cam\.yaml: cam: psf\.kernel\.wing: missing required keys: \['form'\]",
        'psf-wing-without-a-form',
    ),
    (
        {'cam.yaml': camera_config(_kernel_with_wing(None))},
        r"^cam\.yaml: cam: psf\.kernel: missing required keys: \['wing'\]",
        'psf-kernel-without-a-wing',
    ),
    (
        {'cam.yaml': camera_config(_kernel_with_wing(_power_law(r_inner=4.0, r_outer=4.0)))},
        r'^cam\.yaml: cam: psf\.kernel\.wing\.r_outer: r_outer \(4\.0\) must be greater than '
        r'r_inner \(4\.0\)',
        'psf-power-law-outer-radius-inside-the-inner',
    ),
    (
        {'cam.yaml': camera_config(_kernel_with_wing(_power_law(r_inner=0.5, r_outer=20.0)))},
        r'^cam\.yaml: cam: psf\.kernel\.wing\.r_outer: r_outer \(20\.0\) must not exceed '
        r'truncation_px \(16\)',
        'psf-power-law-past-the-window',
    ),
    (
        {
            'cam.yaml': camera_config(
                _kernel_with_wing(_power_law(r_inner=0.5, r_outer=10.0, n=3.0))
            )
        },
        r"^cam\.yaml: cam: psf\.kernel\.wing: unknown keys: \['n'\]",
        'psf-power-law-with-a-moffat-key',
    ),
    (
        {
            'cam.yaml': camera_config(
                _filter_psf(
                    'filter_kernels: {CL1+IR3: {sigma_v: 1.0, sigma_u: 1.0, w: 0.1, '
                    'wing: ' + _power_law(r_inner=0.5, r_outer=10.0) + '}}'
                )
            )
        },
        r"^cam\.yaml: cam: psf\.filter_kernels\.CL1\+IR3: 'CL1\+IR3' is not in "
        r'throughput_e_per_s_per_if',
        'psf-filter-kernel-for-an-uncataloged-filter',
    ),
    (
        {
            'cam.yaml': camera_config(
                _filter_psf(
                    'filter_kernels: {CL1+CL2: {sigma_v: 1.0, sigma_u: 1.0, w: 0.1, '
                    'wing: ' + _power_law(r_inner=0.5, r_outer=10.0) + '}}'
                )
            )
        },
        r"^cam\.yaml: cam: psf\.filter_kernels\.CL1\+CL2: the clear combination 'CL1\+CL2' "
        r'takes the camera kernel',
        'psf-filter-kernel-differing-for-the-clear-combination',
    ),
    (
        {
            'cam.yaml': camera_config(
                _filter_psf('filter_law: {diffraction_fraction: 0.7}', passbands=False)
            )
        },
        r'^cam\.yaml: cam: psf\.filter_law: filter_law reads each combination.s effective '
        r'wavelength, so the entry states filters\.passbands',
        'psf-filter-law-without-passbands',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: generic\npsf: {truncation_px: 16, filter_law: {diffraction_fraction: 0.7}}\n'
            )
        },
        r'^cam\.yaml: cam: psf\.filter_law: filter_law needs a kernel to start from',
        'psf-filter-law-without-a-kernel',
    ),
    (
        {
            'cam.yaml': camera_config(
                _filter_psf(
                    'filter_kernels: {CL1+GRN: {sigma_v: 1.0, sigma_u: 1.0, w: 0.1, '
                    'wing: ' + _power_law(r_inner=0.5, r_outer=20.0) + '}}'
                )
            )
        },
        r'^cam\.yaml: cam: psf\.filter_kernels\.CL1\+GRN\.wing\.r_outer: r_outer \(20\.0\) '
        r'must not exceed truncation_px \(16\)',
        'psf-filter-kernel-past-the-window',
    ),
    (
        {
            'cam.yaml': camera_config(
                _filter_psf(
                    'filter_law: {diffraction_fraction: 0.7}',
                    wing='{form: moffat, r0: 3.0, n: 4.0}',
                )
            )
        },
        r'^cam\.yaml: cam: psf\.filter_law: filter_law scales the inner radius of a power-law '
        r'wing',
        'psf-filter-law-on-a-moffat-wing',
    ),
    (
        {'cam.yaml': camera_config('base: vgiss_1_nac\ndetector: {vidicon: null}\n')},
        r"^cam\.yaml: cam: detector: a vidicon detector requires the keys \['vidicon'\]",
        'null-removing-the-vidicon-chain',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\nreadout_modes: {1: null}\n')},
        r'^cam\.yaml: cam: readout_modes: binning 1 \(the unbinned readout\) is not defined',
        'null-removing-the-unbinned-readout',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\nnative_frame_size_px: 1022\n')},
        r'^cam\.yaml: cam: readout_modes\.4: binning 4 does not divide native_frame_size_px 1022',
        'binning-not-dividing-the-native-size',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + '  shape_defaults:\n    missing_lines: {expected_events: 5.0}\n'
            )
        },
        r'^cam\.yaml: cam: artifact_modes\.shape_defaults\.missing_lines\.expected_events: '
        r"'expected_events' turns the mode on",
        'activation-key-in-shape-defaults',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(_OFFERED, 'offered: [dead_pixels]')
                + '  shape_defaults:\n    dead_pixels: {count: 3}\n'
            )
        },
        r"^cam\.yaml: cam: artifact_modes\.shape_defaults\.dead_pixels\.count: 'count' turns "
        r'the mode on',
        'count-in-shape-defaults',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(_OFFERED, 'offered: [edited_frame]')
                + '  shape_defaults:\n    edited_frame: {band_width_px: 0}\n'
            )
        },
        r'shape_defaults\.edited_frame\.band_width_px: expected a positive integer, got 0',
        'shape-default-out-of-range',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(_OFFERED, 'offered: [frame_transfer_smear]')
                + '  instrument_defaults:\n    frame_transfer_smear: {t_scrub_sec: 0.01}\n'
            )
        },
        r'instrument_defaults\.frame_transfer_smear: an instrument_defaults entry turns the '
        r"mode on, so it sets a positive 'probability'",
        'instrument-default-without-activation',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + '  instrument_defaults:\n    missing_lines: {expected_events: 1.0}\n'
            )
        },
        r'^cam\.yaml: cam: artifact_modes\.instrument_defaults\.missing_lines: '
        r"'missing_lines' is not a detector-stage mode",
        'instrument-default-not-a-detector-stage',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + '  shape_defaults:\n    bloom: {bloom_length: 2}\n'
            )
        },
        r"^cam\.yaml: cam: artifact_modes\.shape_defaults\.bloom: 'bloom' is not in "
        r'artifact_modes\.offered',
        'mode-not-offered',
    ),
    (
        {'cam.yaml': camera_config(camera_with(_OFFERED, 'offered: [missing_lines, bogus]'))},
        r"^cam\.yaml: cam: artifact_modes\.offered\[1\]: 'bogus' is not a registered artifact "
        r'mode',
        'offered-mode-not-registered',
    ),
    (
        {'cam.yaml': camera_config(CAMERA_ENTRY + '  unavailable_reasons: {bogus: not offered}\n')},
        r"^cam\.yaml: cam: artifact_modes\.unavailable_reasons\.bogus: 'bogus' is not a "
        r'registered artifact mode',
        'unavailable-mode-not-registered',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + '  unavailable_reasons: {missing_lines: not offered}\n'
            )
        },
        r"^cam\.yaml: cam: artifact_modes\.unavailable_reasons\.missing_lines: 'missing_lines' "
        r'is offered, so it has no unavailability reason',
        'unavailable-mode-offered',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + 'filters:\n  throughput_e_per_s_per_if: {CLR: 1.0}\n  clear: CL1\n'
            )
        },
        r"^cam\.yaml: cam: filters\.clear: 'CL1' is not in throughput_e_per_s_per_if",
        'filter-not-cataloged',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'filters:\n  throughput_e_per_s_per_if: {P60+GRN: 1.0, CL1+GRN: 3.0}\n'
                + '  clear: CL1+GRN\n  polarizer_clear: {p60: CL1}\n'
            )
        },
        r"^cam\.yaml: cam: filters\.polarizer_clear: 'p60' is not a single filter element",
        'polarizer-key-not-canonical',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'filters:\n  throughput_e_per_s_per_if: {P60+GRN: 1.0, CL1+CL2: 3.0}\n'
                + '  clear: CL1+CL2\n  polarizer_clear: {P60: CL1}\n'
            )
        },
        r"^cam\.yaml: cam: filters\.polarizer_clear: 'P60\+GRN' has clear counterpart "
        r"'CL1\+GRN', which is not in throughput_e_per_s_per_if",
        'polarizer-counterpart-missing',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + 'filters:\n  throughput_e_per_s_per_if: {Red: 1.0}\n  clear: Red\n'
            )
        },
        r"filters\.throughput_e_per_s_per_if\.Red: 'Red' is not in canonical form; write 'RED'",
        'filter-not-canonical',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + 'filters:\n  throughput_e_per_s_per_if: {CLR+: 1.0}\n  clear: CLR+\n'
            )
        },
        r"filters\.throughput_e_per_s_per_if\.CLR\+: 'CLR\+' has an empty filter element",
        'filter-with-an-empty-element',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: vgiss_1_nac\nfilters:\n  throughput_e_per_s_per_if: {CLEAR: 1.0}\n'
                + '  clear: CLEAR\n'
            )
        },
        r'^cam\.yaml: cam: filters: a filter sets the CCD signal scale; the vidicon DN chain has '
        r'no reference exposure',
        'filters-on-a-vidicon',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  e_per_s_vmag0: 1.0e+5', '  e_per_s_vmag0: 1.0e+5\n  dn_per_s_vmag0: 1.0e+5'
                )
            )
        },
        r'^cam\.yaml: cam: star_flux: state exactly one of e_per_s_vmag0 and dn_per_s_vmag0',
        'star-zero-point-in-both-units',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: vgiss_1_nac\nstar_flux: {dn_per_s_vmag0: null, e_per_s_vmag0: 1.0e+5}\n'
            )
        },
        r'^cam\.yaml: cam: star_flux: a vidicon detector states dn_per_s_vmag0',
        'vidicon-star-zero-point-in-electrons',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  e_per_s_vmag0: 1.0e+5', '  dn_per_s_vmag0: 1.0e+5')
            )
        },
        r'^cam\.yaml: cam: star_flux: a ccd detector states e_per_s_vmag0',
        'ccd-star-zero-point-in-dn',
    ),
    (
        {'cam.yaml': camera_config(camera_with('default_gain_state: 0', 'default_gain_state: 3'))},
        r'^cam\.yaml: cam: detector\.default_gain_state: state 3 is not in '
        r'gain_e_per_dn_by_state \[0\]',
        'gain-state-not-cataloged',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  bias_dn: 10.0', '  bias_dn: {0: 10.0, 1: 12.0}')
            )
        },
        r'^cam\.yaml: cam: detector\.bias_dn: the bias states \[0, 1\] are not all among '
        r'the gain states \[0\]',
        'bias-state-not-a-gain-state',
    ),
    (
        {'cam.yaml': camera_config(camera_with('{0: 2.0}', '{-1: 4.0, 0: 2.0}'))},
        r'^cam\.yaml: cam: detector\.gain_e_per_dn_by_state\.-1: expected a non-negative integer '
        r'as the key, got -1',
        'gain-state-below-zero',
    ),
    (
        {'cam.yaml': camera_config(camera_with('{0: 2.0}', '{0: 2.0, 2: 1.0}'))},
        r'detector\.gain_e_per_dn_by_state: the gain states \[0, 2\] must be contiguous '
        r'integers from 0',
        'gain-states-not-contiguous',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  quantization: exact\n', '  quantization: exact\n' + _VIDICON_BLOCK)
            )
        },
        r'^cam\.yaml: cam: detector\.vidicon: a ccd detector has no vidicon chain to configure',
        'vidicon-chain-on-a-ccd',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {detector_model: vidicon}')
            )
        },
        r'^cam\.yaml: cam: readout_modes\.2\.detector_model: a readout mode bins the same '
        r'detector, so it cannot change detector\.detector_model',
        'readout-mode-changing-the-model',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {dark_sky_ceiling_if: 2.5e-3}')
            )
        },
        r'^cam\.yaml: cam: readout_modes\.2\.dark_sky_ceiling_if: the realism comparison reads '
        r'the dark-sky ceiling from the detector block',
        'readout-mode-setting-the-dark-sky-ceiling',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact',
                    '  quantization: exact\n  extra_integration_sec: 0.705',
                )
            )
        },
        r'^cam\.yaml: cam: detector\.extra_integration_sec: expected a number of seconds in '
        r'\[0, 0\.1\), got 0\.705',
        'extra-integration-in-milliseconds',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {extra_integration_sec: 1.0e-3}')
            )
        },
        r'^cam\.yaml: cam: readout_modes\.2\.extra_integration_sec: a readout mode bins the '
        r'same detector, so it cannot change detector\.extra_integration_sec',
        'readout-mode-changing-the-extra-integration',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: vgiss_1_nac\ndetector: {extra_integration_sec: 1.0e-3}\n'
            )
        },
        r'^cam\.yaml: cam: detector\.extra_integration_sec: a vidicon detector does not scale '
        r'its signal by the exposure, so it cannot take an extra integration time',
        'extra-integration-on-a-vidicon',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact', '  quantization: exact\n  shutter_offset_sec: [2.75]'
                )
            )
        },
        r'^cam\.yaml: cam: detector\.shutter_offset_sec: expected coefficients of an offset in '
        r'\[0, 0\.1\) seconds across the detector',
        'shutter-offset-in-milliseconds',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact', '  quantization: exact\n  shutter_offset_sec: []'
                )
            )
        },
        r'^cam\.yaml: cam: detector\.shutter_offset_sec: expected at least one coefficient',
        'shutter-offset-without-coefficients',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {shutter_offset_sec: [1.0e-3]}')
            )
        },
        r'^cam\.yaml: cam: readout_modes\.2\.shutter_offset_sec: a readout mode bins the '
        r'same detector, so it cannot change detector\.shutter_offset_sec',
        'readout-mode-changing-the-shutter-offset',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: vgiss_1_nac\ndetector: {shutter_offset_sec: [1.0e-3]}\n'
            )
        },
        r'^cam\.yaml: cam: detector\.shutter_offset_sec: a vidicon detector does not scale '
        r'its signal by the exposure, so it cannot take a shutter offset',
        'shutter-offset-on-a-vidicon',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with(
                    '  quantization: exact', '  quantization: exact\n  shutter_offset_sec: [1.0e-3]'
                )
            )
        },
        r'^cam\.yaml: cam: detector\.shutter_offset_sec: a shutter offset varies across the '
        r'native frame, so the entry states native_frame_size_px',
        'shutter-offset-without-a-native-size',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {gain_e_per_dn_by_state: {0: 2.0, 1: 1.0}}')
            )
        },
        r'readout_modes\.2\.gain_e_per_dn_by_state: the states \[0, 1\] differ',
        'readout-mode-changing-the-gain-states',
    ),
    (
        {
            'cam.yaml': camera_config(
                camera_with('  1: {}', '  1: {}\n  2: {default_gain_state: 5}')
            )
        },
        r'^cam\.yaml: cam: readout_modes\.2\.default_gain_state: state 5 is not in '
        r'gain_e_per_dn_by_state \[0\]',
        'readout-mode-gain-state-not-cataloged',
    ),
    (
        {'cam.yaml': camera_config('base: vgiss_1_nac\nreadout_modes: {2: {}}\n')},
        r'^cam\.yaml: cam: readout_modes\.2: the vidicon DN chain has no binned readout',
        'binned-vidicon',
    ),
    (
        {'cam.yaml': camera_config(camera_with('  1: {}', '  2: {}'))},
        r'^cam\.yaml: cam: readout_modes: binning 1 \(the unbinned readout\) is not defined',
        'unbinned-readout-missing',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: other\n  tables:\n'
                + '    main: {decoded_dn: [0.0, 1.0]}\n'
            )
        },
        r"^cam\.yaml: cam: downlink_tables\.default: 'other' is not one of the tables \['main'\]",
        'downlink-default-not-listed',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {decoded_dn: [0.0, 1.0], codes: 2}\n'
            )
        },
        r'downlink_tables\.tables\.main: state either decoded_dn alone',
        'downlink-table-mixing-forms',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {codes: 1, linear_dn: 1.0, quadratic_dn: 0.0, whole_dn: true}\n'
            )
        },
        r'downlink_tables\.tables\.main\.codes: a downlink table sends at least 2 codes, got 1',
        'downlink-table-with-one-code',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {decoded_dn: [5.0, 5.0, 5.0]}\n'
            )
        },
        r'downlink_tables\.tables\.main\.decoded_dn: a downlink table decodes to at least 2 '
        r'distinct values, got 1',
        'downlink-table-with-one-distinct-value',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {decoded_dn: [0.0, .inf]}\n'
            )
        },
        r'downlink_tables\.tables\.main\.decoded_dn\[1\]: expected a finite number, got float inf',
        'downlink-table-with-a-non-finite-value',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {decoded_dn: [-1.0, 1.0]}\n'
            )
        },
        r'downlink_tables\.tables\.main\.decoded_dn\[0\]: expected a non-negative number, '
        r'got -1\.0',
        'downlink-table-with-a-negative-value',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {codes: 4, linear_dn: 0.1, quadratic_dn: 0.0, whole_dn: true}\n'
            )
        },
        r'downlink_tables\.tables\.main: a downlink table decodes to at least 2 distinct '
        r'values, got 1',
        'parametric-table-rounding-to-one-value',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY
                + 'downlink_tables:\n  default: main\n  tables:\n'
                + '    main: {codes: 4, linear_dn: -1.0, quadratic_dn: 0.0, whole_dn: false}\n'
            )
        },
        r'downlink_tables\.tables\.main: a downlink table decodes to no negative DN, got -3',
        'parametric-table-decoding-negative',
    ),
    (
        {'generic.yaml': _generic_without('    calibrated_sky_if: 4.0e-5\n')},
        r'^generic\.yaml: generic: detector\.calibrated_sky_if: the generic entry states the '
        r'calibrated sky residual',
        'generic-without-a-calibrated-sky',
    ),
    (
        {'cam.yaml': camera_config(camera_with(_OFFERED, 'offered: [beam_bend]'))},
        r"^cam\.yaml: cam: artifact_modes\.offered: 'beam_bend' renders only in the vidicon "
        r'detector chain; a ccd detector never applies it',
        'offered-mode-the-chain-never-applies',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: generic\nartifact_modes:\n  instrument_defaults:\n'
                + '    residual_image: {probability: 1.0}\n'
            )
        },
        r'^cam\.yaml: cam: artifact_modes\.instrument_defaults\.residual_image: '
        r"'residual_image' renders only in the vidicon detector chain",
        'default-mode-the-chain-never-applies',
    ),
    (
        {'cam.yaml': camera_config('base: coiss_nac\naliases: [x, null]\n')},
        r'^cam\.yaml: cam: aliases\[1\]: a list item cannot be null',
        'null-list-item',
    ),
    (
        {
            'cam.yaml': camera_config(
                'base: generic\nfilters:\n'
                + '  throughput_e_per_s_per_if: {CLEAR: 1.0}\n'
                + '  clear: CLEAR\n'
                + '  passbands: null\n'
            )
        },
        r'^cam\.yaml: cam: filters\.passbands: null removes the value an earlier layer '
        r'sets, and no earlier layer sets this key',
        'null-under-a-key-the-base-lacks',
    ),
    (
        {'cam.yaml': camera_config('base: nothing\n')},
        r"^cam\.yaml: cam: base: 'nothing' is not an entry",
        'unknown-base',
    ),
    (
        {
            'cam_a.yaml': keyed('cam_a', 'base: cam_b\n'),
            'cam_b.yaml': keyed('cam_b', 'base: cam_a\n'),
        },
        r'^cam_a\.yaml: cam_a: base: inheritance loops \(cam_a -> cam_b -> cam_a\)',
        'cyclic-base',
    ),
    (
        {
            'cam.yaml': camera_config(
                CAMERA_ENTRY + 'realism_cohort:\n  - {mission: COISS, camera: NAC}\n'
            )
        },
        r"^coiss\.yaml: coiss_calib_nac: realism_cohort\[0\]: \('COISS', None, 'NAC'\) is already "
        r'claimed by cam\.yaml: cam \(realism_cohort\[0\]\)',
        'realism-cohort-claimed-twice',
    ),
    (
        {'cam.yaml': camera_config(CAMERA_ENTRY), 'more.yaml': camera_config(CAMERA_ENTRY)},
        r'^more\.yaml: cam: the instrument is already defined in cam\.yaml',
        'instrument-defined-in-two-files',
    ),
    (
        {'cam.yaml': 'cam: 5\n'},
        r'^cam\.yaml: cam: expected a mapping, got int 5',
        'entry-not-a-mapping',
    ),
    (
        {'cam.yaml': camera_config('base: generic\naliases: [gossi]\n')},
        r"^cam\.yaml: cam: aliases: 'gossi' is already an instrument, defined in gossi\.yaml",
        'alias-in-use-as-a-name',
    ),
    (
        {'cam.yaml': camera_config('base: generic\naliases: [sim]\n')},
        r"^generic\.yaml: generic: aliases: 'sim' is already an alias of 'cam' in cam\.yaml",
        'alias-in-use-as-an-alias',
    ),
    (
        {'cam.yaml': '- x\n'},
        r"^cam\.yaml: expected a mapping at the top level, got list \['x'\]",
        'file-not-a-mapping',
    ),
    (
        {'cam.yaml': '# No entry.\n'},
        r'^cam\.yaml: the file holds no instrument entry',
        'empty-file',
    ),
    (
        {'cam.yaml': '123:\n  base: generic\n'},
        r'^cam\.yaml: the entry name 123 must be a string',
        'instrument-name-not-a-string',
    ),
    (
        {'generic.yaml': keyed('cam', 'base: gossi\n')},
        r"no 'generic' entry \(the instrument-agnostic entry\)",
        'no-generic-entry',
    ),
]


def test_the_packaged_catalog_holds_every_top_level_key() -> None:
    """Every top-level key of a packaged file, other than the generic entry, is a camera."""
    yaml = YAML(typ='safe')
    keys = [key for path in INSTRUMENT_CONFIG_DIR.glob('*.yaml') for key in yaml.load(path)]
    assert [*sim_instrument_names(), 'generic'] == sorted(keys, key=lambda s: (s == 'generic', s))


@pytest.mark.parametrize(
    ('files', 'message'),
    [(files, message) for files, message, _ in _REFUSED],
    ids=[case_id for _, _, case_id in _REFUSED],
)
def test_the_loader_refuses_a_bad_config(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    """Each violation fails at load, with the file and the key path in the message."""
    with pytest.raises(SchemaError, match=f'(?m){message}'):
        load_instrument_catalog(config_dir=catalog_dir_with(tmp_path, files))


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
        'generic.yaml': _generic_without('    bias_dn: 20.0\n').replace(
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


# An entry that turns an inherited CCD into a vidicon, with its binned modes and its
# shutter offset dropped.
_AS_VIDICON = (
    'base: coiss_nac\nreadout_modes: {2: null, 4: null}\ndetector:\n  detector_model: vidicon\n'
    '  shutter_offset_sec: null\n' + _VIDICON_BLOCK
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
            _AS_VIDICON_STARS + 'filters: null\npsf: {filter_kernels: null, filter_law: null}\n',
            'artifact_modes.offered',
        ),
        (
            'base: vgiss_1_nac\n'
            + CAMERA_ENTRY[CAMERA_ENTRY.index('detector:') : CAMERA_ENTRY.index('readout_modes:')],
            'detector.vidicon',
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
    ],
    ids=[
        'dark-sky-ceiling',
        'binned-vidicon',
        'star-zero-point-unit',
        'filters-on-a-vidicon',
        'mode-chain',
        'vidicon-chain-on-a-ccd',
        'readout-gain-states',
        'readout-default-gain-state',
        'default-gain-state',
        'default-downlink-table',
        'clear-filter',
        'default-mode-not-offered',
        'unavailable-mode-offered',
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
    text = camera_config(camera_with(_OFFERED, 'offered: [missing_lines, bogus]'))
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
