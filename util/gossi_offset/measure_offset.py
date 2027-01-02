"""Measure the zero-exposure offset of Galileo SSI and compare twins with real frames.

Usage::

    /seti/newnav/capped-run.sh python -m util.gossi_offset.measure_offset [--out-dir DIR]

The background of a short raw SSI frame of empty sky is the camera's zero-exposure
offset: the bias and the charge collected by each line while it waits to be read.  This
script measures that offset on the calibration volume's dark files and on the 1990
Earth-flyby frames of GO_0003, taken at several exposures and gain states.  It also
compares the simulated twins of the image library's five frames of that sequence with the
real frames.

Dark files.  The full-frame dark files of the 60 2/3 s frame mode on GO_0001
(``DARK/<gain>F60[X]_DC0<n>.DAT``, :data:`DARK_FILES`), and the summation-mode files of
the 15 1/6 s mode (:data:`SUMMATION_FILES`).  Each is a sum of zero-exposure frames scaled
by its VICAR label's ``PICSCALE``, which the script divides out to get DN.  The VICAR
``GAIN`` code (1 is 400K, 4 is 10K) is one more than the simulator's gain state, whose
electrons per DN come from the ``gossi`` entry of the instrument catalog.

Line profile.  A frame's profile is each line's mean over samples 20 to 779 after the
lowest and highest :data:`TRIM_PX` values are left out, so a star or a hot pixel does not
move it.  The last 12 samples read 0 DN in every file, so a profile stops at sample 779.
A line of which more than half the samples read 0 DN was lost in transmission and is left
out.  Line 0 reads higher than the lines after it, so the fits start at line 1, and they
end at line 789.  The line ramp is the mean of lines 700 to 788 less the mean of lines 1
to 89.

Readout dark.  A profile in electrons is fitted with ``c + A x**p``, where ``x`` runs from
0 at the first line to 1 at the last.  ``A`` and ``p`` are the ``amplitude`` and
``nonlinear`` of the simulator's ``readout_dark`` mode, and ``c`` is a constant level,
which the bias and the rest of the offset supply.  The joint fit shares ``A`` and ``p``
across the 10K and 40K files of :data:`JOINT_FILES`, each with its own ``c``.

Column structure.  The frame less its line profile, averaged in blocks of
:data:`BLOCK_PX` pixels with a sigma-clipped mean, gives the structure left out by a line
profile.  The column slope is the least-squares slope of the trimmed column means over
samples 20 to 779, in DN across that span.

Earth-flyby frames.  The OPNAV01A and OPNAV01B frames of GO_0003 (the PDS3 index's
``OBSERVATION_ID``) repeat 200, 133.33, 100, and 50 ms at the 10K gain state and 100 ms at
100K at each pointing.  The script reports each frame's line ramp and the mean of its
block map.  It also reports the rms of the difference between the frame's block map and
that of the 10K dark file ``4F60_DC01``, about the difference's median.  The results are
given by gain and exposure.

Twins.  For each library frame, the angles of the Earth and the Moon from the optical axis
are given, from the frame's SPICE geometry.  Each library frame's twin scene is built with
:func:`~spindoctor.sim.twin.build_twin_scene` at zero offset and rendered as the navigator
reads it (:func:`~spindoctor.obs.sim_real_frame.render_navigated_frame`).  Two statistics
compare the twin's background with the real frame's: the rms over lines 1 to 789 of the
difference of their line profiles, and the rms over the block maps of the difference of
their block maps, each difference about its median.  The tolerance of each is set from
the real data alone:

* Line profile: the joint readout-dark model's rms about ``4F60_DC01``'s profile, added in
  quadrature to the largest rms of a library frame's profile about ``4F60_DC01``'s.
* Block map: the rms of ``4F60_DC01``'s block map after its line profile is taken out,
  which is the structure left undrawn by the simulator.

The levels are compared separately, as the frames' and the twins' median DN.

Outputs, in ``--out-dir`` (default ``util/gossi_offset/results``): ``offset.json``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pdsparser
import vicar
from oops import Body, Event, Vector3
from pdstable import PdsTable
from scipy.optimize import curve_fit

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import load_real_frame, render_navigated_frame
from spindoctor.sim.instruments.catalog import load_instrument_catalog
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin import build_twin_scene

#: The dark files of the 60 2/3 s full-frame mode, by gain code and clock range.
DARK_FILES = (
    '4F60_DC01',
    '4F60_DC02',
    '4F60_DC04',
    '4F60X_DC01',
    '3F60_DC01',
    '3F60_DC02',
    '3F60_DC04',
    '3F60X_DC01',
    '2F60_DC01',
    '2F60_DC02',
)

#: The dark files of the 15 1/6 s summation mode, 400 lines of 2 by 2 summed pixels.
SUMMATION_FILES = ('4S15_DC01', '3S15_DC01')

#: The dark files of the joint readout-dark fit: the 10K and 40K normal-exposure files of
#: the first two clock ranges.
JOINT_FILES = ('4F60_DC01', '4F60_DC02', '3F60_DC01', '3F60_DC02')

#: The dark file compared with the Earth-flyby frames and the twins.
REFERENCE_DARK = '4F60_DC01'

#: The image library's frames of the Earth-flyby sequence.
LIBRARY_FRAMES = ('C0059893300R', 'C0059894800R', 'C0059895800R', 'C0059897400R', 'C0059899900R')

#: The observations of GO_0003 whose frames repeat a cycle of exposures and gain states.
FLYBY_OBSERVATIONS = ('OPNAV01A_LCAL', 'OPNAV01B_LCAL')

#: The values left out at each end of a line or a column before its mean is taken.
TRIM_PX = 60

#: The samples averaged in a line profile.  They leave out the frame's edges.
FIRST_SAMPLE, END_SAMPLE = 20, 780

#: The lines used by the readout-dark fits and the profile comparisons.
FIRST_LINE, END_LINE = 1, 790

#: The side of a block of the block map, in pixels.
BLOCK_PX = 50

#: The lines whose means give the line ramp: the last block less the first.
RAMP_FIRST, RAMP_LAST = slice(1, 90), slice(700, 789)


def gain_e_per_dn(gain_code: int) -> float:
    """The electrons per DN of a VICAR ``GAIN`` code, from the ``gossi`` catalog entry.

    Parameters:
        gain_code: The VICAR label's ``GAIN``, 1 (400K) to 4 (10K).

    Returns:
        The electrons per DN of the simulator's gain state ``gain_code - 1``.
    """
    table = load_instrument_catalog().entry('gossi').detector.gain_e_per_dn_by_state or {}
    return float(table[gain_code - 1])


def read_dark(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """A dark file in DN, with its gain code, scale, clock count, and exposure mode.

    Parameters:
        path: The dark file's ``.DAT`` path.

    Returns:
        The image in DN, and the VICAR label's ``GAIN`` and ``PICSCALE`` with the PDS3
        label's clock count, light-flood flag, and exposure type.
    """
    image = vicar.VicarImage(path)
    scale = float(str(image['PICSCALE'])) if 'PICSCALE' in image else 1.0
    label = pdsparser.PdsLabel.from_file(path.with_suffix('.LBL'))
    info = {
        'gain': int(str(image['GAIN'])),
        'picscale': scale,
        'clock': str(label['SPACECRAFT_CLOCK_START_COUNT']),
        'light_flood': str(label['LIGHT_FLOOD_STATE_FLAG']),
        'exposure_type': str(label['EXPOSURE_TYPE']),
    }
    data: np.ndarray = np.asarray(image.array, dtype=float)[0]
    return data / scale, info


def read_frame(path: Path) -> np.ndarray:
    """A raw frame's DN.

    Parameters:
        path: The frame's ``.IMG`` path.

    Returns:
        The image in DN.
    """
    data: np.ndarray = np.asarray(vicar.VicarImage(path).array, dtype=float)[0]
    return data


def trimmed_mean(values: np.ndarray, trim: int = TRIM_PX) -> float:
    """The mean of the values after the lowest and highest ``trim`` are left out."""
    ordered = np.sort(values)
    return float(np.mean(ordered[trim : ordered.size - trim]))


def line_profile(image: np.ndarray, *, trim: int = TRIM_PX) -> np.ndarray:
    """Each line's trimmed mean over the profile's samples, NaN for a lost line.

    A line of which more than half the samples read 0 DN was lost in transmission.

    Parameters:
        image: The frame.
        trim: The values left out at each end of a line.

    Returns:
        One mean per line.
    """
    cut = image[:, FIRST_SAMPLE : min(END_SAMPLE, image.shape[1])]
    return np.array(
        [math.nan if np.mean(row == 0) > 0.5 else trimmed_mean(row, trim) for row in cut]
    )


def column_slope(image: np.ndarray, *, trim: int = TRIM_PX) -> float:
    """The slope of the trimmed column means across samples 20 to 779, in DN.

    The slope is given as the change across that span.
    """
    cut = image[FIRST_SAMPLE:END_SAMPLE, FIRST_SAMPLE:END_SAMPLE]
    means = np.array([trimmed_mean(column, trim) for column in cut.T])
    samples = np.arange(cut.shape[1], dtype=float)
    return float(np.polyfit(samples, means, 1)[0] * cut.shape[1])


def line_ramp(profile: np.ndarray) -> float:
    """The mean of lines 700 to 788 less the mean of lines 1 to 89.

    Each mean is taken over the lines kept.
    """
    return float(np.nanmean(profile[RAMP_LAST]) - np.nanmean(profile[RAMP_FIRST]))


def block_map(image: np.ndarray, *, block: int = BLOCK_PX) -> np.ndarray:
    """The sigma-clipped mean of each block, NaN where under half its pixels are kept.

    Parameters:
        image: The frame.
        block: The side of a block, in pixels.

    Returns:
        One mean per whole block.
    """
    rows, cols = image.shape[0] // block, image.shape[1] // block
    out = np.full((rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            values = image[i * block : (i + 1) * block, j * block : (j + 1) * block].ravel()
            center = float(np.median(values))
            sigma = 1.4826 * float(np.median(np.abs(values - center))) + 0.5
            kept = values
            for _ in range(5):
                kept = values[np.abs(values - center) <= 3.0 * sigma]
                center, sigma = float(kept.mean()), max(float(kept.std()), 0.3)
            if kept.size > values.size / 2:
                out[i, j] = center
    return out


def centered_rms(values: np.ndarray) -> float:
    """The rms of the finite values about their median."""
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean((finite - np.median(finite)) ** 2)))


def _power(x: np.ndarray, level: float, amplitude: float, exponent: float) -> np.ndarray:
    """The readout-dark profile ``level + amplitude * x**exponent``."""
    return np.asarray(level + amplitude * x**exponent)


def line_fraction(lines: int) -> np.ndarray:
    """Each line's position from 0 at the first line to 1 at the last."""
    return np.arange(lines, dtype=float) / (lines - 1)


def fit_readout_dark(profile_e: np.ndarray) -> dict[str, float]:
    """Fit one profile in electrons with ``c + A x**p`` over lines 1 to 789.

    Parameters:
        profile_e: The line profile, in electrons.

    Returns:
        ``level_e`` (c), ``amplitude_e`` (A), ``nonlinear`` (p), and the fit's ``rms_e``.
    """
    x = line_fraction(profile_e.size)[FIRST_LINE:END_LINE]
    y = profile_e[FIRST_LINE:END_LINE]
    start = (float(y[0]), float(y[-1] - y[0]), 0.5)
    (level, amplitude, exponent), _ = curve_fit(_power, x, y, p0=start, maxfev=20000)
    rms = float(np.std(y - _power(x, level, amplitude, exponent)))
    return {'level_e': level, 'amplitude_e': amplitude, 'nonlinear': exponent, 'rms_e': rms}


def fit_joint_readout_dark(profiles_e: list[np.ndarray]) -> dict[str, Any]:
    """Fit profiles in electrons with one ``A`` and ``p`` and a level of their own.

    Parameters:
        profiles_e: The line profiles, in electrons, each of the same number of lines.

    Returns:
        ``amplitude_e``, ``nonlinear``, their formal errors, each profile's ``level_e``,
        and the rms of each profile about the fit.
    """
    x = line_fraction(profiles_e[0].size)[FIRST_LINE:END_LINE]
    count = len(profiles_e)

    def model(_: Any, amplitude: float, exponent: float, *levels: float) -> np.ndarray:
        return np.concatenate([levels[i] + amplitude * x**exponent for i in range(count)])

    y = np.concatenate([p[FIRST_LINE:END_LINE] for p in profiles_e])
    start = [float(y[-1] - y[0]), 0.5, *[float(p[FIRST_LINE]) for p in profiles_e]]
    params, cov = curve_fit(model, None, y, p0=start, maxfev=20000)
    residuals = np.split(y - model(None, *params), count)
    return {
        'amplitude_e': float(params[0]),
        'amplitude_error_e': float(math.sqrt(cov[0, 0])),
        'nonlinear': float(params[1]),
        'nonlinear_error': float(math.sqrt(cov[1, 1])),
        'level_e': [float(level) for level in params[2:]],
        'rms_e': [float(np.std(r)) for r in residuals],
    }


def measure_darks(dark_dir: Path) -> dict[str, Any]:
    """Measure each dark file's level, line ramp, column slope, and readout-dark fit."""
    files: dict[str, Any] = {}
    profiles: dict[str, np.ndarray] = {}
    for name in DARK_FILES + SUMMATION_FILES:
        dark, info = read_dark(dark_dir / f'{name}.DAT')
        gain = gain_e_per_dn(info['gain'])
        profile = line_profile(dark, trim=TRIM_PX // 2 if dark.shape[0] < 800 else TRIM_PX)
        entry: dict[str, Any] = {
            **info,
            'gain_e_per_dn': gain,
            'lines': dark.shape[0],
            'median_dn': float(np.median(dark[:, FIRST_SAMPLE:END_SAMPLE])),
            'line_ramp_dn': line_ramp(profile) if dark.shape[0] == 800 else None,
        }
        if dark.shape[0] == 800:
            profiles[name] = profile * gain
            entry['line_ramp_e'] = entry['line_ramp_dn'] * gain
            entry['column_slope_dn'] = column_slope(dark)
            # An extended-exposure file's profile is flat, which the power law cannot fit.
            if info['exposure_type'] == 'NORMAL':
                entry['fit'] = fit_readout_dark(profiles[name])
        else:
            x = line_fraction(dark.shape[0])[1:-1]
            (level, amplitude, exponent), _ = curve_fit(
                _power, x, profile[1:-1] * gain, p0=(profile[1] * gain, 100.0, 0.5), maxfev=20000
            )
            entry['fit'] = {'level_e': level, 'amplitude_e': amplitude, 'nonlinear': exponent}
        files[name] = entry
    joint = fit_joint_readout_dark([profiles[name] for name in JOINT_FILES])
    reference, _ = read_dark(dark_dir / f'{REFERENCE_DARK}.DAT')
    reference_profile = line_profile(reference)
    structure = block_map(reference[:, :END_SAMPLE] - reference_profile[:, None])
    return {
        'files': files,
        'joint': {'files': list(JOINT_FILES), **joint},
        'reference': REFERENCE_DARK,
        'reference_structure_rms_dn': centered_rms(structure),
    }


def flyby_frames(volume: Path) -> list[tuple[str, Path]]:
    """The OPNAV01A and OPNAV01B frames of GO_0003, from its PDS3 index."""
    table = PdsTable(str(volume / 'INDEX' / 'IMGINDEX.LBL'))
    frames = []
    for row in table.dicts_by_row():
        if str(row['OBSERVATION_ID']).strip() in FLYBY_OBSERVATIONS:
            spec = str(row['FILE_SPECIFICATION_NAME']).strip()
            frames.append((Path(spec).stem, volume / spec))
    return frames


def measure_flyby(volume: Path, dark_dir: Path) -> dict[str, Any]:
    """Each flyby frame's line ramp, mean level, and rms about the reference dark file."""
    reference, _ = read_dark(dark_dir / f'{REFERENCE_DARK}.DAT')
    reference_blocks = block_map(reference[:, :END_SAMPLE])
    reference_profile = line_profile(reference)
    frames: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, path in flyby_frames(volume):
        label = pdsparser.PdsLabel.from_file(path.with_suffix('.LBL'))
        frame = read_frame(path)
        blocks = block_map(frame[:, :END_SAMPLE])
        profile = line_profile(frame)
        difference = profile[FIRST_LINE:END_LINE] - reference_profile[FIRST_LINE:END_LINE]
        entry = {
            'exposure_ms': float(label['EXPOSURE_DURATION']),
            'gain': str(label['GAIN_MODE_ID']),
            'median_dn': float(np.median(frame[:, FIRST_SAMPLE:END_SAMPLE])),
            'mean_level_dn': float(np.nanmean(blocks)),
            'line_ramp_dn': line_ramp(profile),
            'column_slope_dn': column_slope(frame),
            'blocks_rms_about_dark_dn': centered_rms(blocks - reference_blocks),
            'profile_rms_about_dark_dn': centered_rms(difference),
        }
        frames[name] = entry
        groups[f'{entry["gain"]} {entry["exposure_ms"]:g} ms'].append(entry)
    summary = {}
    for key, entries in sorted(groups.items()):
        summary[key] = {
            'frames': len(entries),
            **{
                stat: [min(e[stat] for e in entries), max(e[stat] for e in entries)]
                for stat in ('mean_level_dn', 'line_ramp_dn', 'blocks_rms_about_dark_dn')
            },
        }
    return {'frames': frames, 'by_setting': summary}


def axis_angle_deg(obs: ObsSnapshotInst, body: str) -> float:
    """The angle between the optical axis and a body's apparent center, in degrees.

    Parameters:
        obs: The real observation.
        body: The body's name.

    Returns:
        The angle from the camera frame's ``+z`` axis to the body's apparent direction,
        with light time and aberration.
    """
    event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    _, arrival = Body.as_body(body).path.photon_to_event(event)
    direction = arrival.neg_arr_ap
    assert direction is not None
    unit = np.asarray(direction.unit().vals, dtype=float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(unit[2])))))


def compare_twins(darks: dict[str, Any], flyby: dict[str, Any], dark_dir: Path) -> dict[str, Any]:
    """Render each library frame's twin and compare its background with the real one's."""
    joint = darks['joint']
    reference, info = read_dark(dark_dir / f'{REFERENCE_DARK}.DAT')
    gain = gain_e_per_dn(info['gain'])
    profile = line_profile(reference)
    x = line_fraction(profile.size)[FIRST_LINE:END_LINE]
    model = joint['amplitude_e'] * x ** joint['nonlinear'] / gain
    form = profile[FIRST_LINE:END_LINE] - model
    form_rms = float(np.std(form - np.mean(form)))
    frame_rms = max(flyby['frames'][name]['profile_rms_about_dark_dn'] for name in LIBRARY_FRAMES)
    tolerance_line = math.hypot(form_rms, frame_rms)
    tolerance_blocks = darks['reference_structure_rms_dn']
    twins: dict[str, Any] = {}
    for name in LIBRARY_FRAMES:
        real_frame = RealFrame(dataset='gossi', image=name)
        obs = load_real_frame(real_frame, config=DEFAULT_CONFIG)
        scene = build_twin_scene(obs, real_frame, config=DEFAULT_CONFIG).scene
        image, _ = render_navigated_frame(scene, obs)
        twin = np.asarray(image, dtype=float)
        real = np.asarray(obs.data, dtype=float)
        twin_profile, real_profile = line_profile(twin), line_profile(real)
        line_rms = centered_rms(
            twin_profile[FIRST_LINE:END_LINE] - real_profile[FIRST_LINE:END_LINE]
        )
        blocks_rms = centered_rms(block_map(twin[:, :END_SAMPLE]) - block_map(real[:, :END_SAMPLE]))
        twins[name] = {
            'earth_axis_deg': axis_angle_deg(obs, 'EARTH'),
            'moon_axis_deg': axis_angle_deg(obs, 'MOON'),
            'line_profile_rms_dn': line_rms,
            'line_profile_within_tolerance': line_rms <= tolerance_line,
            'block_map_rms_dn': blocks_rms,
            'block_map_within_tolerance': blocks_rms <= tolerance_blocks,
            'twin_line_ramp_dn': line_ramp(twin_profile),
            'real_line_ramp_dn': line_ramp(real_profile),
            'twin_column_slope_dn': column_slope(twin),
            'real_column_slope_dn': column_slope(real),
            'twin_median_dn': float(np.median(twin[:, FIRST_SAMPLE:END_SAMPLE])),
            'real_median_dn': float(np.median(real[:, FIRST_SAMPLE:END_SAMPLE])),
        }
    return {
        'model_form_rms_dn': form_rms,
        'largest_frame_profile_rms_about_dark_dn': frame_rms,
        'tolerance_line_profile_dn': tolerance_line,
        'tolerance_block_map_dn': tolerance_blocks,
        'twins': twins,
    }


def _json_ready(value: Any) -> Any:
    """Turn NumPy scalars into Python values and non-finite floats into None."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    """Measure the dark files and flyby frames, compare the twins, and write results."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR']) / 'volumes' / 'GO_0xxx'
    dark_dir = holdings / 'GO_0001' / 'DARK'
    darks = measure_darks(dark_dir)
    flyby = measure_flyby(holdings / 'GO_0003', dark_dir)
    twins = compare_twins(darks, flyby, dark_dir)
    result = {
        'unit_notes': (
            'DN are raw 8-bit DN; electrons use the gossi catalog gain of the frame or file. '
            'Line ramps are the mean of lines 700-788 less that of lines 1-89.'
        ),
        'darks': darks,
        'flyby': flyby,
        'twins': twins,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_ready(result), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (args.out_dir / 'offset.json').write_text(text)
    print(json.dumps(_json_ready({'joint': darks['joint'], 'twins': twins}), indent=1))


if __name__ == '__main__':
    main()
