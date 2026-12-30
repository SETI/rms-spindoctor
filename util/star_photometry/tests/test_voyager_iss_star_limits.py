"""Unit tests for cutting Voyager ISS stars out of the raw frames."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from util.star_photometry import voyager_iss_star_limits
from util.star_photometry.frame_measure import FrameInput
from util.star_photometry.star_field import KernelStarFit, fit_kernel_star, kernel_star_image
from util.star_photometry.voyager_iss_star_limits import (
    RAW_CENTER,
    _in_spice_window,
    _priority,
    _raw_cutouts_guarded,
    cleaned_cores,
    extract_raw_cutouts,
    fit_frame_twist,
    geomed_stretch,
    main,
    raw_star_cutouts,
    stack_cutouts,
)

FloatArray = NDArray[np.float64]

# GEOMED pixels per raw pixel of the synthetic frames.
STRETCH = 1.25

# The raw position of the synthetic star, and the planted translation and twist.
STAR_RAW_VU = (400.3, 380.6)
SHIFT_V, SHIFT_U, TWIST_RAD = 0.6, -0.4, math.radians(0.2)


def _to_raw(points: FloatArray) -> FloatArray:
    """Map GEOMED positions to raw ones by a uniform stretch about the origin.

    Parameters:
        points: GEOMED ``(v, u)``, one row per point.

    Returns:
        Raw ``(v, u)``.
    """
    return points / STRETCH


def _frame() -> tuple[FloatArray, FloatArray, list[dict[str, Any]]]:
    """Return a raw frame holding one star on a flat sky, its GEOMED frame, and its star.

    Returns:
        ``(raw, geomed, stars)``.
    """
    kernel = {'sigma_v': 0.7, 'sigma_u': 0.7, 'w': 0.0, 'r0': 2.0, 'n': 3.0}
    raw = np.full((800, 800), 20.0)
    v, u = STAR_RAW_VU
    raw[380:421, 360:401] += np.round(
        800.0 * kernel_star_image(kernel, 41, v - 380, u - 360, truncation_px=8)
    )
    star = {'v': v * STRETCH, 'u': u * STRETCH, 'vmag': 5.0, 'detected': True}
    return raw, np.full((1000, 1000), 20.0), [star]


def _twisted(predicted: FloatArray) -> FloatArray:
    """Return predicted positions moved by the planted translation and twist.

    Parameters:
        predicted: ``(v, u)``, one row per star.

    Returns:
        The moved positions.
    """
    dv, du = predicted[:, 0] - RAW_CENTER, predicted[:, 1] - RAW_CENTER
    return np.column_stack(
        [
            dv + SHIFT_V - TWIST_RAD * du + RAW_CENTER,
            du + SHIFT_U + TWIST_RAD * dv + RAW_CENTER,
        ]
    )


PREDICTED = np.array(
    [[100.0, 120.0], [650.0, 200.0], [400.0, 700.0], [210.0, 580.0], [720.0, 640.0], [380.0, 90.0]]
)


def test_a_frame_twist_is_recovered_from_its_stars() -> None:
    """Six stars moved by a translation and twist give back the twist."""
    twist = fit_frame_twist(PREDICTED, _twisted(PREDICTED), center=RAW_CENTER)
    assert twist.twist_rad == pytest.approx(TWIST_RAD, abs=1e-9)


def test_a_star_off_the_frame_twist_is_left_out() -> None:
    """A star 3 pixels from where the other stars put it is left out of the fit."""
    measured = _twisted(PREDICTED)
    measured[1, 0] += 3.0
    twist = fit_frame_twist(PREDICTED, measured, center=RAW_CENTER)
    assert twist.used.tolist() == [True, False, True, True, True, True]


def test_a_twist_fit_stopped_by_the_iteration_limit_is_not_converged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit still rejecting a star when the iterations run out says it did not converge."""
    monkeypatch.setattr(voyager_iss_star_limits, 'TWIST_ITERATIONS', 1)
    measured = _twisted(PREDICTED)
    measured[1, 0] += 3.0
    twist = fit_frame_twist(PREDICTED, measured, center=RAW_CENTER)
    assert not twist.converged


def test_a_twist_fit_that_settles_is_converged() -> None:
    """A fit whose rejected stars stop changing is converged."""
    measured = _twisted(PREDICTED)
    measured[1, 0] += 3.0
    twist = fit_frame_twist(PREDICTED, measured, center=RAW_CENTER)
    assert twist.converged


def test_a_twist_fit_that_rejects_every_star_is_not_converged() -> None:
    """Two stars each 1.3 px from their mean shift are both left out, so nothing converged."""
    measured = PREDICTED[:2] + np.array([[0.0, 0.0], [1.8, 1.8]])
    twist = fit_frame_twist(PREDICTED[:2], measured, center=RAW_CENTER)
    assert not twist.converged


def test_no_star_still_gives_each_cutout_array_its_axes() -> None:
    """With no star cut out, the saved arrays keep the shapes a reader indexes by star."""
    stacked = stack_cutouts({'cut': [], 'valid': [], 'geo_cut': [], 'geo_rawmap': []})
    assert {key: value.shape for key, value in stacked.items()} == {
        'cut': (0, 27, 27),
        'valid': (0, 27, 27),
        'geo_cut': (0, 29, 29),
        'geo_rawmap': (0, 29, 29, 2),
    }


def test_no_star_still_gives_the_valid_array_its_type() -> None:
    """The empty stack of usable pixels is boolean, as a stack of stars' would be."""
    stacked = stack_cutouts({'cut': [], 'valid': [], 'geo_cut': [], 'geo_rawmap': []})
    assert stacked['valid'].dtype == np.bool_


def _missing_frame(tmp_path: Path) -> dict[str, Any]:
    """Return a star-limit record whose products are not on disk.

    Parameters:
        tmp_path: The directory the missing products would be in.

    Returns:
        The record.
    """
    return {
        'frame': {'image_id': 'C0000000', 'path': str(tmp_path / 'C0000000_GEOMED.IMG')},
        'fix': {'accepted': True},
        'stars': [],
    }


def test_a_failed_frame_returns_its_full_traceback(tmp_path: Path) -> None:
    """The failure message names the operation that failed, not only the exception."""
    _, result = _raw_cutouts_guarded(_missing_frame(tmp_path))
    assert isinstance(result, str)
    assert 'Traceback (most recent call last)' in result
    assert 'frame_raw_cutouts' in result


def test_an_archive_is_kept_when_every_frame_fails(tmp_path: Path) -> None:
    """A run whose frames all fail raises and leaves the earlier archive in place."""
    records = tmp_path / 'records.jsonl'
    records.write_text(json.dumps(_missing_frame(tmp_path)) + '\n')
    archive = tmp_path / 'cutouts.npz'
    archive.write_bytes(b'earlier')
    with pytest.raises(RuntimeError, match='all 1 frames failed'):
        extract_raw_cutouts(records, archive, workers=1)
    assert archive.read_bytes() == b'earlier'


def test_an_archive_is_kept_when_its_replacement_fails_to_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A write that fails partway leaves the earlier archive in place and no partial file."""

    def fail_partway(file: Any, **arrays: Any) -> None:
        if hasattr(file, 'write'):
            file.write(b'partial')
        else:
            Path(file).write_bytes(b'partial')
        raise OSError('the disk is full')

    monkeypatch.setattr(np, 'savez_compressed', fail_partway)
    records = tmp_path / 'records.jsonl'
    records.write_text('')
    archive = tmp_path / 'cutouts.npz'
    archive.write_bytes(b'earlier')
    with pytest.raises(OSError, match='the disk is full'):
        extract_raw_cutouts(records, archive, workers=1)
    assert archive.read_bytes() == b'earlier'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['cutouts.npz', 'records.jsonl']


def test_an_archive_named_without_its_suffix_gets_it(tmp_path: Path) -> None:
    """An archive path without ``.npz`` is written with it, as numpy names it."""
    records = tmp_path / 'records.jsonl'
    records.write_text('')
    extract_raw_cutouts(records, tmp_path / 'cutouts', workers=1)
    assert (tmp_path / 'cutouts.npz').is_file()


def test_listing_with_raw_cutouts_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A listing request cannot be combined with the extraction that writes an archive."""
    archive = tmp_path / 'cutouts.npz'
    monkeypatch.setattr(
        sys, 'argv', ['prog', str(archive), '--raw-cutouts-from', 'in.jsonl', '--list']
    )
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 2
    assert not archive.exists()


def test_two_stars_fit_only_a_translation() -> None:
    """With fewer than three stars the frame takes a translation and no twist."""
    twist = fit_frame_twist(PREDICTED[:2], _twisted(PREDICTED[:2]), center=RAW_CENTER)
    assert twist.model == 'translation'


def test_the_stretch_is_geomed_pixels_per_raw_pixel() -> None:
    """A map shrinking GEOMED positions by 1.25 has a stretch of 1.25."""
    assert geomed_stretch(_to_raw, 500.0, 500.0) == pytest.approx(STRETCH)


def _despiked_cutout() -> dict[str, Any]:
    """Return the star's cutout when despike changed one core pixel and one sky pixel.

    Returns:
        The star's record.
    """
    raw, geomed, stars = _frame()
    cleaned = raw.copy()
    cleaned[400, 381] -= 30.0
    cleaned[400, 388] += 9.0
    (cutout,) = raw_star_cutouts(raw, cleaned, geomed, _to_raw, stars, np.zeros((0, 2)))
    return cutout


def test_a_despiked_core_pixel_keeps_its_raw_value() -> None:
    """A core pixel the despike step changed stays usable, since it is the star's own."""
    cutout = _despiked_cutout()
    assert cutout['valid'][400 - cutout['v0'], 381 - cutout['u0']]
    assert cutout['cut'][400 - cutout['v0'], 381 - cutout['u0']] == _frame()[0][400, 381]


def test_a_despiked_sky_pixel_is_left_out() -> None:
    """A pixel the despike step changed outside the core held a spike, so it goes."""
    cutout = _despiked_cutout()
    assert not cutout['valid'][400 - cutout['v0'], 388 - cutout['u0']]


def test_the_despiked_core_pixels_are_counted() -> None:
    """The record counts the core pixels the despike step changed."""
    assert _despiked_cutout()['core_changed'] == 1


def _off_prediction_cutout(spike_u: int) -> dict[str, Any]:
    """Return the star's cutout when its predicted position is 1.8 raw pixels off in u.

    The despike step changed the pixel on the star's line at ``spike_u``.

    Parameters:
        spike_u: The changed pixel's sample.

    Returns:
        The star's record.
    """
    raw, geomed, stars = _frame()
    stars[0]['u'] -= 1.8 * STRETCH
    cleaned = raw.copy()
    cleaned[400, spike_u] -= 30.0
    (cutout,) = raw_star_cutouts(raw, cleaned, geomed, _to_raw, stars, np.zeros((0, 2)))
    return cutout


def test_a_despiked_pixel_in_the_fitted_core_stays_usable() -> None:
    """A changed pixel 1.4 px from the star, 3.2 px from its prediction, is the star's."""
    cutout = _off_prediction_cutout(382)
    assert cutout['valid'][400 - cutout['v0'], 382 - cutout['u0']]
    assert cutout['core_changed'] == 1


def test_a_despiked_pixel_outside_the_fitted_core_is_left_out() -> None:
    """A changed pixel 1.8 px from the prediction but 3.6 px from the star held a spike."""
    cutout = _off_prediction_cutout(377)
    assert not cutout['valid'][400 - cutout['v0'], 377 - cutout['u0']]
    assert cutout['core_changed'] == 0


def test_a_star_beside_a_reseau_mark_is_not_cut_out() -> None:
    """A star 4 raw pixels from a reseau mark is not cut out."""
    raw, geomed, stars = _frame()
    reseau = np.array([[STAR_RAW_VU[0] + 4.0, STAR_RAW_VU[1]]])
    assert raw_star_cutouts(raw, raw.copy(), geomed, _to_raw, stars, reseau) == []


def _masked_core_pixel_cutout() -> dict[str, Any]:
    """Return the star's cutout when a reseau mark's mask reaches into its fitted core.

    The predicted position is 1.8 raw pixels off in u and the mark 6.1 px beyond it, so
    the star is cut out, but the mark's mask covers the pixel at (400, 382), 1.4 px from
    the star, which holds a planted 5000 DN.

    Returns:
        The star's record.
    """
    raw, geomed, stars = _frame()
    stars[0]['u'] -= 1.8 * STRETCH
    raw[400, 382] = 5000.0
    reseau = np.array([[STAR_RAW_VU[0], STAR_RAW_VU[1] - 1.8 + 6.1]])
    (cutout,) = raw_star_cutouts(raw, raw.copy(), geomed, _to_raw, stars, reseau)
    return cutout


def test_the_brightest_core_pixel_is_read_over_the_usable_pixels() -> None:
    """A core pixel under a reseau mark's mask does not set the core's brightest pixel."""
    assert _masked_core_pixel_cutout()['max_dn'] == _frame()[0][400, 381]


def test_the_core_peak_is_read_over_the_usable_pixels() -> None:
    """A core pixel under a reseau mark's mask does not set the core's peak."""
    cutout = _masked_core_pixel_cutout()
    assert cutout['peak_dn'] == pytest.approx(_frame()[0][400, 381] - cutout['sky'])


def test_a_star_whose_located_fit_stops_is_not_cut_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A star whose second provisional fit stops at its evaluation limit is dropped."""
    real = fit_kernel_star
    calls = []

    def second_stalls(*args: Any, **kwargs: Any) -> KernelStarFit:
        calls.append(1)
        fit = real(*args, **kwargs)
        return dataclasses.replace(fit, converged=len(calls) != 2)

    monkeypatch.setattr(voyager_iss_star_limits, 'fit_kernel_star', second_stalls)
    raw, geomed, stars = _frame()
    assert raw_star_cutouts(raw, raw.copy(), geomed, _to_raw, stars, np.zeros((0, 2))) == []


def test_a_star_with_no_usable_core_pixel_is_not_cut_out() -> None:
    """A star whose every core pixel reads zero has no peak, so it is not cut out."""
    raw, geomed, stars = _frame()
    gv, gu = np.mgrid[:800, :800]
    raw[np.hypot(gv - STAR_RAW_VU[0], gu - STAR_RAW_VU[1]) < 3.0] = 0.0
    assert raw_star_cutouts(raw, raw.copy(), geomed, _to_raw, stars, np.zeros((0, 2))) == []


def _cleaned_flags(spike_vu: tuple[int, int], star_vu: tuple[float, float]) -> list[bool]:
    """Return :func:`cleaned_cores` for one star when the archive cleaning changed one pixel.

    Parameters:
        spike_vu: The changed pixel.
        star_vu: The star's raw position.

    Returns:
        The star's flag, in a list.
    """
    raw = np.full((40, 40), 20.0)
    cleaned = raw.copy()
    cleaned[spike_vu] = 12.0
    return [bool(flag) for flag in cleaned_cores(raw, cleaned, np.array([star_vu]))]


def test_a_star_with_a_cleaned_core_pixel_is_flagged() -> None:
    """A changed pixel 2.2 raw px from the star lies in its core."""
    assert _cleaned_flags((22, 20), (20.0, 19.0)) == [True]


def test_a_star_with_a_cleaned_pixel_beyond_its_core_is_not_flagged() -> None:
    """A changed pixel 2.8 raw px from the star lies beyond its core."""
    assert _cleaned_flags((22, 22), (20.0, 20.0)) == [False]


def test_a_star_off_the_tiepoint_mesh_is_not_flagged() -> None:
    """A star whose raw position is NaN has no core in the frame."""
    assert _cleaned_flags((20, 20), (math.nan, math.nan)) == [False]


def _target_frame(image_id: str, target: str, texp: float) -> FrameInput:
    """Return a frame of a target and exposure.

    Parameters:
        image_id: The frame's ID.
        target: The index's target name.
        texp: Exposure in seconds.

    Returns:
        The frame.
    """
    return FrameInput(
        image_id=image_id,
        path=f'{image_id}.IMG',
        camera='NAC',
        filter_name='CLEAR',
        gain_state='LOW',
        mode='1:1',
        texp=texp,
        extra={'target': target},
    )


def test_a_sky_frame_is_measured_before_a_body_target_frame() -> None:
    frames = [_target_frame('A', 'IO', 9.0), _target_frame('B', 'SKY', 1.0)]
    assert [f.image_id for f in sorted(frames, key=_priority)] == ['B', 'A']


def test_a_longer_exposure_is_measured_first() -> None:
    frames = [_target_frame('A', 'SKY', 1.0), _target_frame('B', 'SKY', 5.0)]
    assert [f.image_id for f in sorted(frames, key=_priority)] == ['B', 'A']


def test_a_width_star_with_a_fit_is_checked_at_its_fitted_center() -> None:
    star = {'v': 10.0, 'u': 20.0, 'psf': {'center_v': 12.0, 'center_u': 21.0}}
    positions = voyager_iss_star_limits._core_positions([star], width_stars=True)
    assert positions.tolist() == [[12.0, 21.0]]


def test_a_width_star_without_a_fit_is_checked_at_its_prediction() -> None:
    star: dict[str, Any] = {'v': 10.0, 'u': 20.0}
    positions = voyager_iss_star_limits._core_positions([star], width_stars=True)
    assert positions.tolist() == [[10.0, 20.0]]


def test_a_strict_fix_star_is_checked_at_its_prediction() -> None:
    star = {'v': 10.0, 'u': 20.0, 'psf': {'center_v': 12.0, 'center_u': 21.0}}
    positions = voyager_iss_star_limits._core_positions([star], width_stars=False)
    assert positions.tolist() == [[10.0, 20.0]]


def test_the_last_day_with_pointing_for_the_neptune_encounter_is_in_the_spice_window() -> None:
    """The window ends on 1989 September 18, the last day on which all the frames load."""
    assert _in_spice_window('1989-09-18T23:59:59')


def test_the_first_day_without_pointing_for_the_neptune_encounter_is_out_of_the_spice_window() -> (
    None
):
    """The frames of 1989 September 19 mostly fail on missing pointing."""
    assert not _in_spice_window('1989-09-19T00:00:00')


def test_a_time_between_the_jupiter_and_saturn_encounters_is_out_of_the_spice_window() -> None:
    """The archive has no frame between 1979 July 16 and 1980 August 23."""
    assert not _in_spice_window('1979-08-01T00:00:00')
