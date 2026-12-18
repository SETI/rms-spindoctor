"""Unit tests for the per-filter photometry measurement, on synthetic discs."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from filecache import FCPath
from scipy import ndimage
from util.sim_realism.filter_photometry import (
    _MAX_BAND_PIXELS,
    BandRow,
    DiscRow,
    edge_image,
    fit_band_contrast,
    fit_filter_offsets,
    locate_offset,
    summarize_by_filter,
)
from util.sim_realism.sim_realism_filter_survey import (
    _FILTER_PATTERN,
    _pick_moons,
    _pointing_moon,
    _spread_in_time,
    _summary_candidates,
    merge_cohort,
)


def _sphere(
    radius: int, phase_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pixels of a lit sphere: the disc mask, the two cosines, and the latitude.

    The observer lies along +z and the pole along +y.
    """
    axis = np.arange(-radius, radius + 1, dtype=np.float64) / radius
    x, y = np.meshgrid(axis, axis)
    inside = x**2 + y**2 < 1.0
    z = np.sqrt(np.clip(1.0 - x**2 - y**2, 0.0, None))
    phase = math.radians(phase_deg)
    mu0 = x * math.sin(phase) + z * math.cos(phase)
    return inside, mu0, z, np.arcsin(np.clip(y, -1.0, 1.0)), x


def _disc(
    k: float, amplitude: float, wavenumber: float, *, phase_deg: float = 40.0, radius: int = 220
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A sphere's counted pixels, shaded by Minnaert's law times a band factor."""
    inside, mu0, mu, lat, _x = _sphere(radius, phase_deg)
    keep = inside & (mu0 > 0.25) & (mu > 0.25)
    mu0, mu, lat = mu0[keep], mu[keep], lat[keep]
    band = 1.0 + amplitude * np.cos(wavenumber * lat + math.radians(30.0))
    return 0.5 * mu0**k * mu ** (k - 1.0) * band, mu0, mu, lat


def _basis_disc(
    amplitude: float, wavenumber: float, band_phase_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A sphere whose shading lies exactly in the fit's quadratic basis, times bands."""
    inside, mu0, mu, lat, _x = _sphere(220, 40.0)
    keep = inside & (mu0 > 0.25) & (mu > 0.25)
    mu0, mu, lat = mu0[keep], mu[keep], lat[keep]
    shading = 0.1 + 0.5 * mu0 + 0.2 * mu + 0.3 * mu0 * mu - 0.1 * mu0**2 + 0.05 * mu**2
    band = 1.0 + amplitude * np.cos(wavenumber * lat + math.radians(band_phase_deg))
    return shading * band, mu0, mu, lat


_BAND_CASES = [(w, ph) for w in (1.0, 2.0, 4.0, 8.0, 16.0, 24.0) for ph in (0.0, 60.0, 120.0)]


@pytest.mark.parametrize(('wavenumber', 'phase_deg'), _BAND_CASES)
def test_in_basis_bands_give_their_amplitude_at_every_wavenumber(
    wavenumber: float, phase_deg: float
) -> None:
    """A noiseless disc shaded inside the basis fits its amplitude, to the solver's tolerance.

    The solver stops at a relative change of 1e-10, so a noiseless fit is exact to well
    inside 1e-8 in the amplitude.
    """
    intensity, mu0, mu, lat = _basis_disc(0.1, wavenumber, phase_deg)
    fit = fit_band_contrast(intensity, mu0, mu, lat, wavenumbers=(wavenumber,))
    assert fit is not None
    assert fit.amplitude == pytest.approx(0.1, abs=1e-8)


@pytest.mark.parametrize(('wavenumber', 'phase_deg'), _BAND_CASES)
def test_in_basis_bands_give_their_phase_at_every_wavenumber(
    wavenumber: float, phase_deg: float
) -> None:
    """A noiseless disc shaded inside the basis fits its phase, to the solver's tolerance."""
    intensity, mu0, mu, lat = _basis_disc(0.1, wavenumber, phase_deg)
    fit = fit_band_contrast(intensity, mu0, mu, lat, wavenumbers=(wavenumber,))
    assert fit is not None
    assert fit.phase_deg == pytest.approx(phase_deg, abs=1e-6)


def test_locate_offset_recovers_a_fractional_shift() -> None:
    """A model disc moved by a fractional shift is found at that shift."""
    inside, mu0, mu, _lat, _x = _sphere(60, 30.0)
    model = np.zeros((300, 300))
    model[100 : 100 + inside.shape[0], 100 : 100 + inside.shape[1]] = np.where(
        inside & (mu0 > 0), mu0 * mu, 0.0
    )
    moved = ndimage.shift(model, (6.4, -5.6), order=3)
    dv, du, peak = locate_offset(moved, model, max_shift_px=20.0)
    assert dv == pytest.approx(6.4, abs=0.15)
    assert du == pytest.approx(-5.6, abs=0.15)
    assert peak > 0.9


def test_locate_offset_refines_inside_a_fractional_limit() -> None:
    """A 0.6 px shift lies inside a 0.75 px search and is found there."""
    inside, mu0, mu, _lat, _x = _sphere(60, 30.0)
    model = np.zeros((300, 300))
    model[100 : 100 + inside.shape[0], 100 : 100 + inside.shape[1]] = np.where(
        inside & (mu0 > 0), mu0 * mu, 0.0
    )
    moved = ndimage.shift(model, (0.6, 0.0), order=3)
    dv, du, _peak = locate_offset(moved, model, max_shift_px=0.75)
    assert dv == pytest.approx(0.6, abs=0.1)
    assert du == pytest.approx(0.0, abs=0.1)


def test_locate_offset_holds_a_zero_limit_at_zero() -> None:
    """A search limit of zero gives a shift of zero."""
    inside, mu0, mu, _lat, _x = _sphere(60, 30.0)
    model = np.zeros((300, 300))
    model[100 : 100 + inside.shape[0], 100 : 100 + inside.shape[1]] = np.where(
        inside & (mu0 > 0), mu0 * mu, 0.0
    )
    moved = ndimage.shift(model, (0.6, 0.0), order=3)
    assert locate_offset(moved, model, max_shift_px=0.0)[:2] == (0.0, 0.0)


def test_a_sphere_with_known_bands_gives_its_amplitude() -> None:
    """A Minnaert sphere with a 0.2 band factor at wavenumber 8 fits 0.2 at 8."""
    intensity, mu0, mu, lat = _disc(0.8, 0.2, 8.0)
    fit = fit_band_contrast(intensity, mu0, mu, lat)
    assert fit is not None
    assert fit.amplitude == pytest.approx(0.2, abs=0.01)
    assert fit.wavenumber == pytest.approx(8.0, abs=0.5)


def test_a_sphere_with_no_bands_gives_a_small_amplitude() -> None:
    """A smooth Minnaert sphere fits an amplitude near zero."""
    intensity, mu0, mu, lat = _disc(0.8, 0.0, 8.0)
    fit = fit_band_contrast(intensity, mu0, mu, lat)
    assert fit is not None
    assert fit.amplitude < 0.01


def test_the_default_wavenumber_amplitude_is_reported() -> None:
    """The amplitude held at wavenumber 8 matches a band pattern drawn at 8."""
    intensity, mu0, mu, lat = _disc(0.6, 0.15, 8.0)
    fit = fit_band_contrast(intensity, mu0, mu, lat)
    assert fit is not None
    assert fit.amplitude_at_default == pytest.approx(0.15, abs=0.01)


def test_the_default_amplitude_differs_when_another_wavenumber_wins() -> None:
    """A pattern drawn at wavenumber 3 wins at 3, and its amplitude at 8 is a different fit."""
    intensity, mu0, mu, lat = _disc(0.6, 0.15, 3.0)
    fit = fit_band_contrast(intensity, mu0, mu, lat)
    held = fit_band_contrast(intensity, mu0, mu, lat, wavenumbers=(8.0,))
    assert fit is not None
    assert held is not None
    assert fit.wavenumber == pytest.approx(3.0)
    assert fit.amplitude_at_default is not None
    assert fit.amplitude_at_default == pytest.approx(held.amplitude)
    assert abs(fit.amplitude - held.amplitude) > 0.05


def _clamped_disc() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A disc whose band factor, at amplitude 3, is clamped to zero as the renderer does."""
    inside, mu0, mu, lat, _x = _sphere(220, 40.0)
    keep = inside & (mu0 > 0.25) & (mu > 0.25)
    mu0, mu, lat = mu0[keep], mu[keep], lat[keep]
    band = np.maximum(1.0 + 3.0 * np.cos(8.0 * lat + 0.5), 0.0)
    return 0.5 * mu0 * band, mu0, mu, lat


def test_a_fit_whose_band_factor_goes_negative_is_skipped() -> None:
    """A fit is refused at a wavenumber whose best band factor is not positive on the disc."""
    intensity, mu0, mu, lat = _clamped_disc()
    assert fit_band_contrast(intensity, mu0, mu, lat, wavenumbers=(8.0,)) is None


def test_a_skipped_default_trial_leaves_the_default_amplitude_absent() -> None:
    """Another wavenumber's valid fit is kept when the default trial is skipped."""
    intensity, mu0, mu, lat = _clamped_disc()
    fit = fit_band_contrast(intensity, mu0, mu, lat)
    assert fit is not None
    assert fit.amplitude_at_default is None


def test_a_large_disc_is_thinned_to_the_pixel_maximum() -> None:
    """A disc of 1.5 to 2 times the maximum is thinned so the fit counts no more than it."""
    intensity, mu0, mu, lat = _disc(0.8, 0.2, 8.0, radius=330)
    assert _MAX_BAND_PIXELS < intensity.size < 2 * _MAX_BAND_PIXELS
    fit = fit_band_contrast(intensity, mu0, mu, lat, wavenumbers=(8.0,))
    assert fit is not None
    assert fit.n_pixels <= _MAX_BAND_PIXELS


def test_a_disc_with_too_few_pixels_gives_no_fit() -> None:
    """Fewer than 1000 pixels are not fitted."""
    intensity, mu0, mu, lat = _disc(0.8, 0.2, 8.0)
    assert fit_band_contrast(intensity[:500], mu0[:500], mu[:500], lat[:500]) is None


def _rows(
    filter_name: str,
    offset: float,
    n_frames: int,
    *,
    bodies: tuple[str, ...] = ('DIONE', 'RHEA'),
    seed: int = 0,
) -> list[DiscRow]:
    """Discs of ``n_frames`` frames in one filter, from a known exponent model."""
    rng = np.random.default_rng(seed)
    levels = {'DIONE': 0.60, 'RHEA': 0.50, 'TETHYS': 0.55}
    rows = []
    for frame in range(n_frames):
        phase = 20.0 + 25.0 * frame
        for body in bodies:
            noise = rng.normal(0.0, 0.004)
            k = levels[body] + 0.0025 * phase + offset + noise
            rows.append(DiscRow(f'{filter_name}-{frame}', body, filter_name, phase, k))
    return rows


def test_a_filter_offset_is_recovered_with_its_error() -> None:
    """A filter whose exponents sit 0.08 above the reference fits 0.08."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('BL1+CL2', 0.08, 4, seed=2)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=200)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'BL1+CL2')
    assert entry.offset == pytest.approx(0.08, abs=0.01)
    assert entry.error is not None
    assert 0.0 < entry.error < 0.02


def test_the_shared_slope_is_recovered() -> None:
    """The slope in phase of the synthetic model is recovered."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('BL1+CL2', 0.08, 4, seed=2)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=200)
    assert fit is not None
    assert fit.slope_per_deg == pytest.approx(0.0025, abs=0.0005)


def _with_unanchored_frames() -> list[DiscRow]:
    """A filter with one frame of anchored bodies and two frames of an unanchored body."""
    extra = [DiscRow(f'ONLY-{i}', 'TETHYS', 'CL1+IR3', 30.0 + 20.0 * i, 0.7) for i in range(2)]
    one = [replace(row, frame='MIXED') for row in _rows('CL1+IR3', 0.1, 1, seed=3)]
    return _rows('CL1+CL2', 0.0, 6, seed=1) + one + extra


def test_frames_of_unanchored_bodies_do_not_make_a_filter_measurable() -> None:
    """One frame of anchored bodies and two of an unanchored body give no offset."""
    fit = fit_filter_offsets(_with_unanchored_frames(), reference='CL1+CL2', n_boot=50)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'CL1+IR3')
    assert entry.offset is None


def test_a_filter_reports_the_frames_that_carry_an_anchored_body() -> None:
    """The frame count of a filter leaves out the frames of an unanchored body."""
    fit = fit_filter_offsets(_with_unanchored_frames(), reference='CL1+CL2', n_boot=50)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'CL1+IR3')
    assert entry.n_frames == 1


def test_the_fit_reports_the_discs_and_frames_it_used() -> None:
    """The fitted counts leave out the unanchored body and the unmeasurable filter."""
    fit = fit_filter_offsets(_with_unanchored_frames(), reference='CL1+CL2', n_boot=50)
    assert fit is not None
    assert (fit.n_discs, fit.n_frames) == (12, 6)


def test_the_fit_reports_the_discs_and_frames_it_was_given() -> None:
    """The input counts include every disc and frame given."""
    fit = fit_filter_offsets(_with_unanchored_frames(), reference='CL1+CL2', n_boot=50)
    assert fit is not None
    assert (fit.n_input_discs, fit.n_input_frames) == (12 + 2 + 2, 6 + 1 + 2)


def test_a_single_resample_gives_no_error() -> None:
    """One resample gives one estimate, which cannot show a scatter."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('BL1+CL2', 0.08, 4, seed=2)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=1)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'BL1+CL2')
    assert entry.offset is not None
    assert entry.error is None


def test_a_filter_with_two_frames_gives_no_offset() -> None:
    """A filter with two frames, under the threshold, is left without an offset."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('CL1+IR3', 0.1, 2, seed=3)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=50)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'CL1+IR3')
    assert entry.offset is None


def test_a_filter_seen_on_one_body_gives_no_offset() -> None:
    """Three frames of one body are below the body threshold."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('CL1+GRN', 0.1, 3, bodies=('DIONE',), seed=3)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=50)
    assert fit is not None
    entry = next(item for item in fit.offsets if item.filter_name == 'CL1+GRN')
    assert entry.offset is None


def test_a_body_without_a_reference_disc_is_listed_as_unused() -> None:
    """A body seen only through another filter is left out of the fit."""
    rows = _rows('CL1+CL2', 0.0, 6, seed=1) + _rows('BL1+CL2', 0.08, 4, bodies=('TETHYS',), seed=2)
    fit = fit_filter_offsets(rows, reference='CL1+CL2', n_boot=50)
    assert fit is not None
    assert fit.unused == ['TETHYS']


def test_no_reference_discs_give_no_fit() -> None:
    """Without a disc in the reference filter the model is not determined."""
    rows = _rows('BL1+CL2', 0.08, 4, seed=2)
    assert fit_filter_offsets(rows, reference='CL1+CL2', n_boot=50) is None


def test_band_summary_reports_a_filter_with_enough_frames() -> None:
    """Three frames give a median amplitude and an error."""
    rows = [BandRow(f'f{i}', 'CL1+MT2', 0.1 + 0.01 * i, 0.09) for i in range(3)]
    summary = summarize_by_filter(rows, n_boot=100)
    assert summary[0].amplitude == pytest.approx(0.11)
    assert summary[0].error is not None


def test_band_summary_gives_only_the_count_below_the_threshold() -> None:
    """Two frames give the frame count and no amplitude."""
    rows = [BandRow(f'f{i}', 'CL1+MT2', 0.1, 0.1) for i in range(2)]
    summary = summarize_by_filter(rows, n_boot=100)
    assert summary[0].n_frames == 2
    assert summary[0].amplitude is None


def test_edge_image_peaks_at_a_step() -> None:
    """The edge image of a step is largest at the step."""
    image = np.zeros((40, 40))
    image[:, 20:] = 1.0
    edges = edge_image(image)
    assert int(np.argmax(edges[20])) in (19, 20)


def _moon_frames(counts: dict[str, int]) -> list[dict[str, object]]:
    """Moon frames of one filter, with the given number of frames for each body."""
    return [
        {'target': body, 'phase_deg': 10.0 + 5.0 * i, 'image_id': f'{body}{i}'}
        for body, count in counts.items()
        for i in range(count)
    ]


def test_pick_moons_gives_unused_slots_to_the_other_bodies() -> None:
    """A body with one frame leaves its slots to a body with many, up to the count."""
    picked = _pick_moons(_moon_frames({'A': 1, 'B': 10}), 6)
    assert len(picked) == 6
    assert sum(1 for x in picked if x['target'] == 'A') == 1


def test_pick_moons_takes_every_frame_when_there_are_too_few() -> None:
    """Fewer frames than the count are all picked."""
    assert len(_pick_moons(_moon_frames({'A': 1, 'B': 2}), 6)) == 3


def test_filter_pattern_reads_filter_names_of_any_length() -> None:
    """The polarizer filters, whose names are two and four characters, are read."""
    line = '"COISS_2001 ","OFF ",  14.8,"P0  ","P120",  -0.4,"ISSNA","FULL"'
    match = _FILTER_PATTERN.search(line)
    assert match is not None
    assert (match.group(1), match.group(2)) == ('P0', 'P120')


def test_pick_moons_spreads_phase_over_single_slot_moons() -> None:
    """Six moons with one slot each do not all take their lowest phase."""
    items = _moon_frames(dict.fromkeys('ABCDEF', 6))
    phases = sorted(x['phase_deg'] for x in _pick_moons(items, 6))
    assert phases[-1] - phases[0] > 15.0


def test_spread_in_time_takes_the_frames_nearest_to_even_times() -> None:
    """Frames at times 0 to 4 and 100 to 102 give the frames nearest to times 0, 51, and 102."""
    times = [0, 1, 2, 3, 4, 100, 101, 102]
    items = [{'image_id': f'N{1000000000 + t}_1'} for t in times]
    picked = [int(x['image_id'][1:11]) - 1000000000 for x in _spread_in_time(items, 3)]
    assert picked == [0, 4, 102]


def test_merge_cohort_does_not_repeat_a_planet_frame_as_a_moon() -> None:
    """A cohort frame selected as a planet frame gives its pointing to the planet entry."""
    cohort = [{'image_id': 'N1', 'verified_offset_vu': [1.0, 2.0], 'kind': 'moon'}]
    chosen = {'moons': [], 'planets': [{'image_id': 'N1', 'kind': 'planet'}]}
    merged = merge_cohort(chosen, cohort)
    assert merged['moons'] == []
    assert merged['planets'][0]['verified_offset_vu'] == [1.0, 2.0]


def test_pointing_moon_is_the_selected_moon_over_a_larger_one_outside() -> None:
    """The selected moon leads when a larger moon lies outside the frame."""
    reach = [
        ('TITAN', {'u_pixel_size': 900, 'v_pixel_size': 900}),
        ('DIONE', {'u_pixel_size': 200, 'v_pixel_size': 200}),
    ]
    assert _pointing_moon('DIONE', reach, {'DIONE'}) == 'DIONE'


def test_pointing_moon_of_a_cohort_frame_is_its_largest_moon_in_the_frame() -> None:
    """A cohort frame takes its largest moon inside the frame."""
    reach = [
        ('TITAN', {'u_pixel_size': 900, 'v_pixel_size': 900}),
        ('DIONE', {'u_pixel_size': 200, 'v_pixel_size': 200}),
        ('RHEA', {'u_pixel_size': 300, 'v_pixel_size': 300}),
    ]
    assert _pointing_moon('cohort', reach, {'DIONE', 'RHEA'}) == 'RHEA'


_SUMMARY_FIELDS = (
    ('FILE_SPECIFICATION_NAME', 'CHARACTER', 40),
    ('TARGET_NAME', 'CHARACTER', 10),
    ('CENTER_RESOLUTION', 'ASCII_REAL', 10),
    ('CENTER_PHASE_ANGLE', 'ASCII_REAL', 10),
    ('MINIMUM_INCIDENCE_ANGLE', 'ASCII_REAL', 10),
    ('MAXIMUM_INCIDENCE_ANGLE', 'ASCII_REAL', 10),
)


def _write_summary(
    directory: Path, kind: str, rows: list[tuple[str, str, float, float, float, float]]
) -> None:
    """Write a PDS3 geometry summary table and its label for volume COISS_9999."""
    lines = []
    starts = []
    for spec, target, resolution, phase, lowest, highest in rows:
        cells = [
            f'"{spec:<40}"',
            f'"{target:<10}"',
            f'{resolution:10.3f}',
            f'{phase:10.3f}',
            f'{lowest:10.3f}',
            f'{highest:10.3f}',
        ]
        lines.append(','.join(cells) + '\r\n')
        offsets = [0]
        for cell in cells[:-1]:
            offsets.append(offsets[-1] + len(cell) + 1)
        starts = [
            offset + (2 if cell.startswith('"') else 1)
            for offset, cell in zip(offsets, cells, strict=True)
        ]
    (directory / f'COISS_9999_{kind}_summary.tab').write_text(''.join(lines))
    columns = []
    for number, ((name, data_type, width), start) in enumerate(
        zip(_SUMMARY_FIELDS, starts, strict=True), start=1
    ):
        null = '    NULL_CONSTANT = -999.\n' if data_type == 'ASCII_REAL' else ''
        columns.append(
            f'  OBJECT = COLUMN\n    COLUMN_NUMBER = {number}\n    NAME = {name}\n'
            f'    DATA_TYPE = {data_type}\n    START_BYTE = {start}\n    BYTES = {width}\n'
            f'{null}  END_OBJECT = COLUMN\n'
        )
    row_bytes = len(lines[0])
    label = (
        'PDS_VERSION_ID = PDS3\nRECORD_TYPE = FIXED_LENGTH\n'
        f'RECORD_BYTES = {row_bytes}\nFILE_RECORDS = {len(lines)}\n'
        f'^PLANET_GEOMETRY_TABLE = "COISS_9999_{kind}_summary.tab"\n'
        'OBJECT = PLANET_GEOMETRY_TABLE\n  INTERCHANGE_FORMAT = ASCII\n'
        f'  ROWS = {len(lines)}\n  ROW_BYTES = {row_bytes}\n  COLUMNS = {len(_SUMMARY_FIELDS)}\n'
        + ''.join(columns)
        + 'END_OBJECT = PLANET_GEOMETRY_TABLE\nEND\n'
    )
    (directory / f'COISS_9999_{kind}_summary.lbl').write_text(label)


def test_summary_candidates_keep_a_planet_frame_that_covers_a_lit_disc(tmp_path: Path) -> None:
    """A Saturn frame with incidence from 3 to 88 degrees is kept, with its size and phase."""
    _write_summary(
        tmp_path,
        'saturn',
        [('data/1_2/N1_1.LBL', 'SATURN', 120.0, 40.0, 3.0, 88.0)],
    )
    found = _summary_candidates(FCPath(tmp_path), 'COISS_9999')
    assert found['N1_1']['kind'] == 'planet'
    assert found['N1_1']['size_px'] == 502.2
    assert found['N1_1']['phase_deg'] == 40.0


@pytest.mark.parametrize(
    ('lowest', 'highest'),
    [(35.0, 88.0), (3.0, 55.0), (-999.0, -999.0)],
    ids=['no_sub_solar_region', 'no_terminator_region', 'planet_not_in_frame'],
)
def test_summary_candidates_leave_out_a_planet_frame_that_misses_part_of_the_range(
    tmp_path: Path, lowest: float, highest: float
) -> None:
    """A Saturn frame whose incidence range stops short of a lit disc's is left out."""
    _write_summary(
        tmp_path,
        'saturn',
        [('data/1_2/N1_1.LBL', 'SATURN', 120.0, 40.0, lowest, highest)],
    )
    assert _summary_candidates(FCPath(tmp_path), 'COISS_9999') == {}


def test_summary_candidates_do_not_test_a_moon_frame_for_incidence(tmp_path: Path) -> None:
    """A Rhea frame that shows only part of the disc is kept."""
    _write_summary(
        tmp_path,
        'moon',
        [('data/1_2/N2_1.LBL', 'RHEA', 5.0, 60.0, 50.0, 85.0)],
    )
    found = _summary_candidates(FCPath(tmp_path), 'COISS_9999')
    assert found['N2_1']['kind'] == 'moon'
