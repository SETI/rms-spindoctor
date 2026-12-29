"""Test camera entries, added as one instrument entry in a copy of the catalog.

``CAMERA_ENTRY`` is a complete entry the catalog tests change one passage of at a time
(``camera_config``, ``camera_with``).  The fictional camera serves the tests that show a
camera needs nothing but its instrument entry.  It has a filter table with a clear
filter, a binned readout mode beside a native frame size, two downlink tables (one
parametric, one tabulated), three gain states, and an artifact mode it does not offer,
with the reason.
"""

import shutil
import textwrap
from pathlib import Path

from spindoctor.sim.instruments.catalog import INSTRUMENT_CONFIG_DIR

__all__ = [
    'CAMERA_ENTRY',
    'FICTIONAL_CAMERA',
    'FICTIONAL_CAMERA_NAME',
    'OFFERED',
    'VIDICON_BLOCK',
    'camera_config',
    'camera_with',
    'catalog_dir_with',
    'generic_without',
    'keyed',
]

# The fictional camera's instrument name, which is its entry's top-level key.
FICTIONAL_CAMERA_NAME = 'fictional_cam'


# The message tail that names the one offered mode of the fictional camera's tests.
OFFERED = 'offered: [missing_lines]'

# A detector's vidicon block, for the entries that model a vidicon.
VIDICON_BLOCK = (
    '  vidicon: {dn_per_s_per_if: {CLEAR: 100.0, RED: 50.0}, reference_sun_distance_au: 10.0, '
    'calibrated_sky_dn: 1.5, calibrated_sky_scatter_dn: 0.5, sky_pattern: {line_dn: 0.5, '
    'sample_dn: 0.2, line_squared_dn: 0.2, sample_squared_dn: 0.2, line_sample_dn: 0.2}, '
    'read_noise_line_dn: 1.0, read_noise_pixel_dn: 1.0}\n'
)


def generic_without(line: str) -> str:
    """The packaged generic entry with one line removed."""
    text = (INSTRUMENT_CONFIG_DIR / 'generic.yaml').read_text()
    assert text.count(line) == 1
    return text.replace(line, '')


def keyed(name: str, entry: str) -> str:
    """The text of a config file holding one entry under the top-level key ``name``.

    Parameters:
        name: The instrument name.
        entry: The entry's YAML text, unindented.

    Returns:
        The file text, with the entry indented under its key.
    """
    return f'{name}:\n' + textwrap.indent(entry, '  ')


# A complete camera entry, written out so each case changes one thing in it.
CAMERA_ENTRY = """\
data_units: raw_dn
navigator:
  section: sim
detector:
  detector_model: ccd
  full_well_e: 5000.0
  signal_full_scale_e: 2500.0
  exposure_ref_sec: 1.0
  gain_e_per_dn_by_state: {0: 2.0}
  default_gain_state: 0
  read_noise_e: 3.0
  bias_dn: 10.0
  saturation_dn: 4095.0
  full_well_dn: 4095.0
  signal_full_scale_frac: 0.5
  missing_data_rate: 0.0
  dark_current_e_per_sec: 0.0
  cosmic_ray_events_per_pixel_per_sec: 0.0
  quantization: exact
readout_modes:
  1: {}
star_flux:
  e_per_s_vmag0: 1.0e+5
sky_pixel_scale_arcsec: 2.5
psf:
  truncation_px: 16
artifact_modes:
  offered: [missing_lines]
"""


def camera_config(entry: str) -> str:
    """A config file holding ``entry`` as the instrument ``cam``."""
    return keyed('cam', entry)


def camera_with(old: str, new: str) -> str:
    """The test camera with one passage replaced."""
    assert old in CAMERA_ENTRY
    return CAMERA_ENTRY.replace(old, new)


# The fictional camera's config file, holding its one entry.
FICTIONAL_CAMERA = keyed(
    FICTIONAL_CAMERA_NAME,
    """\
data_units: raw_dn
navigator:
  section: sim
native_frame_size_px: 64
detector:
  detector_model: ccd
  full_well_e: 20000.0
  signal_full_scale_e: 5000.0
  exposure_ref_sec: 1.0
  gain_e_per_dn_by_state: {0: 8.0, 1: 4.0, 2: 2.0}
  default_gain_state: 1
  read_noise_e: 3.0
  bias_dn: 10.0
  saturation_dn: 5000.0
  full_well_dn: 4500.0
  signal_full_scale_frac: 0.25
  missing_data_rate: 0.125
  dark_current_e_per_sec: 0.0
  cosmic_ray_events_per_pixel_per_sec: 0.0
  quantization: exact
readout_modes:
  1: {}
  2: {read_noise_e: 4.0}
star_flux:
  e_per_s_vmag0: 1.0e+5
sky_pixel_scale_arcsec: 2.5
psf:
  truncation_px: 16
downlink_tables:
  default: coarse
  tables:
    coarse: {codes: 64, linear_dn: 4.0, quadratic_dn: 0.5, whole_dn: true}
    stepped: {decoded_dn: [0.0, 10.0, 30.0, 70.0, 150.0, 310.0, 630.0, 1270.0, 4095.0]}
filters:
  throughput_e_per_s_per_if: {CLEAR: 2.0e+4, RED: 5.0e+3}
  clear: CLEAR
artifact_modes:
  offered: [missing_lines]
  unavailable_reasons:
    hot_pixels: not offered, since the fictional camera has none
""",
)


def catalog_dir_with(tmp_path: Path, files: dict[str, str]) -> Path:
    """A copy of the packaged config directory with ``files`` written into it.

    Parameters:
        tmp_path: A scratch directory to hold the copy.
        files: Each file name mapped to the text to write.

    Returns:
        The copy's path.
    """
    directory = tmp_path / 'configs'
    shutil.copytree(INSTRUMENT_CONFIG_DIR, directory)
    for name, text in files.items():
        (directory / name).write_text(text)
    return directory
