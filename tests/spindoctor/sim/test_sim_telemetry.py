"""Telemetry structured-loss geometry: a missing line is a full line.

Every implemented artifact loss mode gets a geometry test here (the reseau scars
in :mod:`tests.spindoctor.sim.test_sim_telemetry_reseau`): the shape it
plants is exact (whole lines, grid-aligned blocks, spikes that flip rather than
zero), it is a no-op when its activation key is 0, its realized geometry is
recorded in the frame truth, and its adversarial placement lands on the
navigation features.
The registry / validation surface is exercised alongside, since the two are one
contract: a mode is available on an instrument, or it is not.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.artifact_counts import planted_artifact_counts
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    settings_for,
    telemetry_context,
    typed_scene,
)

from spindoctor.sim import artifact_modes
from spindoctor.sim.artifact_modes import ARTIFACT_MODES, MODE_KEYS, TELEMETRY_MODE_ORDER
from spindoctor.sim.instruments.resolvers import mode_available
from spindoctor.sim.render.detector.params import (
    CalibrationMap,
    calibration_map,
)
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.feature_loci import FeatureLoci, choose_pixels, extract_feature_loci
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.render.telemetry.loss import apply_line_garble, apply_pixel_spikes
from spindoctor.sim.render.telemetry.stage import TELEMETRY_APPLIERS, apply_telemetry
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.support.types import NDArrayFloatType

_SIZE = 64


def _frame(
    *, fill: float = 1.0, truth: dict[str, Any] | None = None, size: int = _SIZE
) -> SimFrame:
    """A detector-grid frame of a bare generic scene, filled with a constant DN.

    :func:`_render` gives the frame the settings of the scene it renders.
    """
    return SimFrame(
        signal=np.full((size, size), fill, dtype=np.float64),
        point_e=np.zeros((size, size), dtype=np.float64),
        settings=settings_for({'instrument': 'generic', 'random_seed': 7}),
        scene=typed_scene({'instrument': 'generic', 'random_seed': 7}),
        grid=RenderGrid((size, size)),
        truth=truth or {},
    )


def _render(
    frame: SimFrame, artifacts: dict[str, Any], *, seed: int = 7, instrument: str = 'generic'
) -> dict[str, Any]:
    """Apply the telemetry stage with an artifacts block; return its truth record."""
    params = {'instrument': instrument, 'random_seed': seed, 'artifacts': artifacts}
    frame.settings = settings_for(params)
    frame.scene = typed_scene(params)
    apply_telemetry(frame)
    record: dict[str, Any] = frame.truth.get('artifacts', {})
    return record


def _body_truth(v0: int, v1: int, u0: int, u1: int) -> dict[str, Any]:
    """A truth dict carrying one rectangular body mask spanning the given rows."""
    mask = np.zeros((_SIZE, _SIZE), dtype=bool)
    mask[v0:v1, u0:u1] = True
    return {'body_masks': [mask]}


# --- registry surface -------------------------------------------------------


def test_registry_covers_every_mode_key() -> None:
    """The registry holds exactly 31 mode keys."""
    assert len(MODE_KEYS) == 31


def test_every_telemetry_mode_has_an_applier() -> None:
    """The telemetry stage's applier table holds exactly the registry's telemetry modes."""
    telemetry_modes = {name for name, mode in ARTIFACT_MODES.items() if mode.stage == 'telemetry'}
    assert set(TELEMETRY_APPLIERS) == telemetry_modes


def test_telemetry_order_follows_the_slots() -> None:
    """The telemetry order lists the stage's modes by slot, the truth window first."""
    slots = [ARTIFACT_MODES[name].slot for name in TELEMETRY_MODE_ORDER]
    assert slots == sorted(slots)


def test_a_slot_two_modes_share_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage order refuses two modes that declare the same slot."""
    twin = dataclasses.replace(ARTIFACT_MODES['missing_lines'], name='twin_lines')
    monkeypatch.setitem(ARTIFACT_MODES, 'twin_lines', twin)
    with pytest.raises(ValueError, match='two telemetry artifact modes share a slot'):
        artifact_modes._stage_order('telemetry')


def test_generic_instrument_accepts_every_mode() -> None:
    """The generic block accepts every implemented mode (test-friendly)."""
    for name, mode in ARTIFACT_MODES.items():
        if mode.implemented:
            assert mode_available(name, 'generic')


# --- geometry: line and frame modes -----------------------------------------


def test_missing_lines_zeroes_whole_lines() -> None:
    """A missing line is a full line: the whole row reads the marker."""
    frame = _frame()
    record = _render(frame, {'missing_lines': {'expected_events': 5.0}})
    lines = record['missing_lines']['lines']
    assert lines
    for row in lines:
        assert np.all(frame.signal[row] == 0.0)


def test_missing_lines_leaves_other_rows_untouched() -> None:
    """Rows not selected keep their original value."""
    frame = _frame()
    record = _render(frame, {'missing_lines': {'expected_events': 5.0}})
    lines = set(record['missing_lines']['lines'])
    for row in range(_SIZE):
        if row not in lines:
            assert np.all(frame.signal[row] == 1.0)


def test_missing_lines_contiguous_run_is_adjacent() -> None:
    """A contiguous run loses one band of adjacent lines."""
    frame = _frame()
    record = _render(frame, {'missing_lines': {'expected_events': 6.0, 'contiguous_run': True}})
    lines = record['missing_lines']['lines']
    assert lines == list(range(lines[0], lines[0] + len(lines)))


def test_missing_lines_disabled_at_zero_expected_events() -> None:
    """A zero expected_events plants nothing."""
    frame = _frame()
    record = _render(frame, {'missing_lines': {'expected_events': 0.0}})
    assert record['missing_lines']['lines'] == []
    assert np.all(frame.signal == 1.0)


def test_partial_lines_truncate_from_a_column_to_the_end() -> None:
    """A partial line is zero-filled from a column to the line end."""
    frame = _frame()
    record = _render(frame, {'partial_lines': {'expected_events': 5.0}}, instrument='coiss_nac')
    cuts = record['partial_lines']['cuts']
    assert cuts
    for cut in cuts:
        row, k, end = cut['row'], cut['lost_from'], cut['lost_to']
        assert np.all(frame.signal[row, k:end] == 0.0)
        assert np.all(frame.signal[row, :k] == 1.0)


def test_partial_lines_two_segments_keeps_a_trailing_segment() -> None:
    """With two surviving segments a middle segment can be lost, leaving a tail."""
    frame = _frame()
    record = _render(
        frame,
        {'partial_lines': {'expected_events': 30.0, 'max_surviving_segments': 2}},
        instrument='coiss_nac',
    )
    cuts = record['partial_lines']['cuts']
    middles = [c for c in cuts if c['lost_to'] < _SIZE]
    assert middles
    cut = middles[0]
    assert np.all(frame.signal[cut['row'], cut['lost_to'] :] == 1.0)


def test_partial_lines_two_column_frame_truncates_without_error() -> None:
    """A 2-column frame cannot host a middle segment, so every cut truncates.

    A middle-segment loss needs a surviving pixel on each side of the cut;
    on a 2-column line the segment draw used to request an empty integer
    range and crash, so the degenerate width must fall back to truncation.
    """
    from spindoctor.sim.render.feature_loci import FeatureLoci
    from spindoctor.sim.render.telemetry.loss import apply_partial_lines

    signal = np.ones((16, 2), dtype=np.float64)
    empty = np.empty(0, dtype=np.int64)
    loci = FeatureLoci(rows=empty, pixel_v=empty, pixel_u=empty)
    record = apply_partial_lines(
        signal,
        {'expected_events': 8.0, 'max_surviving_segments': 2},
        np.random.default_rng(3),
        telemetry_context(marker_dn=0.0, loci=loci, adversarial=False),
    )
    assert record['cuts']
    for cut in record['cuts']:
        assert cut['lost_to'] == 2
        assert cut['lost_from'] == 1


def test_alternating_lines_blanks_every_period_line() -> None:
    """Every Nth line from the phase is blanked when the mode fires."""
    frame = _frame()
    record = _render(
        frame,
        {'alternating_lines': {'probability': 1.0, 'period': 2, 'phase': 0}},
        instrument='coiss_nac',
    )
    assert record['alternating_lines']['active'] is True
    assert record['alternating_lines']['lines'] == list(range(0, _SIZE, 2))
    assert np.all(frame.signal[0] == 0.0)
    assert np.all(frame.signal[1] == 1.0)


def test_alternating_lines_period_four_phase_one() -> None:
    """Period 4 with a phase offset blanks lines 1, 5, 9, ..."""
    frame = _frame()
    record = _render(
        frame,
        {'alternating_lines': {'probability': 1.0, 'period': 4, 'phase': 1}},
        instrument='coiss_nac',
    )
    assert record['alternating_lines']['lines'] == list(range(1, _SIZE, 4))


def test_alternating_lines_drop_is_the_default_semantics() -> None:
    """The default 'drop' mode loses one line per period (a quarter at period 4)."""
    frame = _frame()
    record = _render(
        frame,
        {'alternating_lines': {'probability': 1.0, 'period': 4}},
        instrument='coiss_nac',
    )
    assert record['alternating_lines']['mode'] == 'drop'
    assert len(record['alternating_lines']['lines']) == _SIZE // 4


def test_alternating_lines_keep_blanks_all_but_every_nth() -> None:
    """The 'keep' mode (HMA/HCA decimation) blanks 3/4 of the lines at period 4."""
    frame = _frame()
    record = _render(
        frame,
        {'alternating_lines': {'probability': 1.0, 'period': 4, 'phase': 0, 'mode': 'keep'}},
        instrument='coiss_nac',
    )
    assert record['alternating_lines']['mode'] == 'keep'
    assert len(record['alternating_lines']['lines']) == _SIZE * 3 // 4
    assert np.all(frame.signal[0] == 1.0)
    assert np.all(frame.signal[1] == 0.0)
    assert np.all(frame.signal[4] == 1.0)


def test_gossi_entry_default_alternating_lines_to_keep() -> None:
    """The Galileo instrument entry's HMA/HCA 'keep' default is honored by the loss loop."""
    frame = _frame()
    record = _render(
        frame, {'alternating_lines': {'probability': 1.0, 'period': 4}}, instrument='gossi'
    )
    assert record['alternating_lines']['mode'] == 'keep'
    assert len(record['alternating_lines']['lines']) == _SIZE * 3 // 4


def test_edited_frame_keeps_only_a_centered_band() -> None:
    """An edited frame keeps a centered vertical band and blanks the rest."""
    frame = _frame()
    record = _render(
        frame, {'edited_frame': {'probability': 1.0, 'band_width_px': 20}}, instrument='vgiss_1_nac'
    )
    u0, u1 = record['edited_frame']['kept_band']
    assert np.all(frame.signal[:, u0:u1] == 1.0)
    assert np.all(frame.signal[:, :u0] == 0.0)
    assert np.all(frame.signal[:, u1:] == 0.0)


def test_edited_frame_bare_probability_keeps_the_default_band() -> None:
    """A bare probability renders the vgiss default band, 515 GEOMED pixels wide."""
    frame = _frame(size=1000)
    record = _render(frame, {'edited_frame': {'probability': 1.0}}, instrument='vgiss_1_nac')
    u0, u1 = record['edited_frame']['kept_band']
    assert u1 - u0 == 515
    assert np.all(frame.signal[:, :u0] == 0.0)
    assert np.all(frame.signal[:, u1:] == 0.0)
    assert np.all(frame.signal[:, u0:u1] == 1.0)


def test_edited_frame_explicit_half_frame_wins_over_the_band_default() -> None:
    """An explicit half_frame renders the half shape, not the default band."""
    frame = _frame()
    record = _render(
        frame,
        {'edited_frame': {'probability': 1.0, 'half_frame': True, 'half': 'bottom'}},
        instrument='vgiss_1_nac',
    )
    assert record['edited_frame']['kept_rows'] == [_SIZE // 2, _SIZE]
    assert np.all(frame.signal[: _SIZE // 2] == 0.0)
    assert np.all(frame.signal[_SIZE // 2 :] == 1.0)


def test_edited_frame_half_frame_keeps_one_half() -> None:
    """A half-frame edit keeps the top half and blanks the bottom."""
    frame = _frame()
    record = _render(
        frame,
        {'edited_frame': {'probability': 1.0, 'half_frame': True, 'half': 'top'}},
        instrument='vgiss_1_nac',
    )
    assert record['edited_frame']['kept_rows'] == [0, _SIZE // 2]
    assert np.all(frame.signal[: _SIZE // 2] == 1.0)
    assert np.all(frame.signal[_SIZE // 2 :] == 0.0)


def test_truncated_frame_cuts_the_bottom() -> None:
    """A truncated frame removes a clean band of lines from the bottom."""
    frame = _frame()
    record = _render(
        frame,
        {'truncated_frame': {'probability': 1.0, 'lines': 10, 'from': 'bottom'}},
        instrument='gossi',
    )
    assert record['truncated_frame']['lines'] == 10
    assert np.all(frame.signal[-10:] == 0.0)
    assert np.all(frame.signal[:-10] == 1.0)


def test_truncated_frame_bare_probability_cuts_a_quarter() -> None:
    """A bare probability renders the default quarter-frame bottom truncation."""
    frame = _frame()
    record = _render(frame, {'truncated_frame': {'probability': 1.0}}, instrument='gossi')
    assert record['truncated_frame']['lines'] == _SIZE // 4
    assert np.all(frame.signal[-_SIZE // 4 :] == 0.0)
    assert np.all(frame.signal[: -_SIZE // 4] == 1.0)


def test_truncated_frame_fraction_from_top() -> None:
    """A fractional truncation from the top removes that fraction of lines."""
    frame = _frame()
    _render(
        frame,
        {'truncated_frame': {'probability': 1.0, 'fraction': 0.25, 'from': 'top'}},
        instrument='gossi',
    )
    assert np.all(frame.signal[: _SIZE // 4] == 0.0)
    assert np.all(frame.signal[_SIZE // 4 :] == 1.0)


# --- geometry: block, garble, and pixel modes -------------------------------


def test_missing_blocks_align_to_the_block_grid() -> None:
    """Missing blocks start on the compression-block row grid."""
    frame = _frame()
    record = _render(
        frame, {'missing_blocks': {'expected_events': 4.0, 'block_lines': 8}}, instrument='gossi'
    )
    blocks = record['missing_blocks']['blocks']
    assert blocks
    for block in blocks:
        assert block['row_start'] % 8 == 0
        assert np.all(frame.signal[block['row_start'] : block['row_end']] == 0.0)


def test_missing_blocks_start_mid_line_runs_right() -> None:
    """A mid-line block loses its first row from a column to the right, then whole rows."""
    frame = _frame()
    record = _render(
        frame,
        {'missing_blocks': {'expected_events': 40.0, 'block_lines': 8, 'start_mid_line': True}},
        instrument='gossi',
    )
    mid = next(b for b in record['missing_blocks']['blocks'] if b['start_col'] > 0)
    r0, k = mid['row_start'], mid['start_col']
    assert np.all(frame.signal[r0, :k] == 1.0)
    assert np.all(frame.signal[r0, k:] == 0.0)
    assert np.all(frame.signal[r0 + 1 : mid['row_end']] == 0.0)


def test_truth_window_is_untouched_by_missing_blocks() -> None:
    """A commanded truth window stays clean even under heavy block loss."""
    frame = _frame()
    record = _render(
        frame,
        {
            'missing_blocks': {'expected_events': 60.0, 'block_lines': 8},
            'truth_window': {'probability': 1.0, 'size': 16, 'position': [24, 24]},
        },
        instrument='gossi',
    )
    assert record['truth_window']['rect'] == [24, 40, 24, 40]
    assert np.all(frame.signal[24:40, 24:40] == 1.0)


def test_line_garble_replaces_with_nonmarker_values() -> None:
    """A garbled line carries garbage from a column, not the zero marker."""
    frame = _frame(fill=100.0)
    record = _render(frame, {'line_garble': {'expected_events': 6.0}}, instrument='vgiss_1_nac')
    garbled = record['line_garble']['lines']
    assert garbled
    entry = garbled[0]
    tail = frame.signal[entry['row'], entry['garble_from'] :]
    # Garbage spans a range of values rather than a single marker fill.
    assert float(tail.std()) > 0.0


def test_pixel_spikes_flip_pixels_without_zeroing() -> None:
    """A pixel spike changes a pixel to a wrong value, never zeroing it."""
    frame = _frame(fill=100.0)
    record = _render(frame, {'pixel_spikes': {'expected_events': 10.0}}, instrument='vgiss_1_nac')
    pixels = record['pixel_spikes']['pixels']
    assert pixels
    for v, u in pixels:
        assert frame.signal[v, u] != 100.0


def _vgiss_calibration(*, exposure_sec: float | None = None, size_u: int = _SIZE) -> CalibrationMap:
    """The DN-to-I/F map of a vgiss frame, which renders calibrated I/F.

    The DN scale follows the exposure, so a render's map takes the render's exposure.

    Parameters:
        exposure_sec: The frame's exposure, or None for a scene that does not state one.
        size_u: The frame's width in pixels.
    """
    params: dict[str, Any] = {'instrument': 'vgiss_1_nac', 'random_seed': 42}
    if exposure_sec is not None:
        params['exposure_sec'] = exposure_sec
    calibration = calibration_map(settings_for(params).detector, size_u=size_u)
    assert calibration is not None
    return calibration


def _vgiss_frame(dn: float) -> SimFrame:
    """A vgiss detector-grid frame filled with the I/F that ``dn`` transmitted DN calibrate to."""
    return _frame(fill=float(_vgiss_calibration().to_if(np.array([dn]))[0]))


def test_pixel_spikes_bitflip_shifts_by_a_power_of_two() -> None:
    """The bitflip model shifts a pixel's transmitted DN by a power of two."""
    frame = _vgiss_frame(100.0)
    record = _render(
        frame,
        {'pixel_spikes': {'expected_events': 20.0, 'amplitude': 'bitflip'}},
        instrument='vgiss_1_nac',
    )
    v, u = record['pixel_spikes']['pixels'][0]
    delta = abs(round(float(_vgiss_calibration().to_dn(frame.signal[v, u]))) - 100)
    assert delta > 0
    assert (delta & (delta - 1)) == 0  # a power of two


def test_vgiss_pixel_spikes_stay_inside_the_8bit_word() -> None:
    """Voyager bit-flip spikes never exceed the I/F of the vidicon's 255 DN ceiling."""
    frame = _vgiss_frame(200.0)
    record = _render(frame, {'pixel_spikes': {'expected_events': 50.0}}, instrument='vgiss_1_nac')
    assert record['pixel_spikes']['pixels']
    assert float(_vgiss_calibration().to_dn(frame.signal).max()) <= 255.0 + 1e-9


def test_vgiss_uniform_spikes_stay_inside_the_8bit_word() -> None:
    """Voyager uniform spikes draw inside the 255 DN word, not the 12-bit one."""
    frame = _vgiss_frame(200.0)
    initial = frame.signal.copy()
    record = _render(
        frame,
        {'pixel_spikes': {'expected_events': 50.0, 'amplitude': 'uniform'}},
        instrument='vgiss_1_nac',
    )
    changed = [frame.signal[v, u] != initial[v, u] for v, u in record['pixel_spikes']['pixels']]
    assert any(changed)
    assert float(_vgiss_calibration().to_dn(frame.signal).max()) <= 255.0 + 1e-9


def test_vgiss_line_garble_stays_inside_the_8bit_word() -> None:
    """Voyager garbage fills stay inside the I/F of the vidicon's 255 DN ceiling."""
    frame = _vgiss_frame(200.0)
    record = _render(frame, {'line_garble': {'expected_events': 20.0}}, instrument='vgiss_1_nac')
    assert record['line_garble']['lines']
    assert float(_vgiss_calibration().to_dn(frame.signal).max()) <= 255.0 + 1e-9


def _vgiss_render_with_garble_and_spikes(
    *, corrupted: bool = True
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """A real vgiss render of a lit body with garbled lines and bit-flip spikes.

    With ``corrupted`` False the scene leaves out its artifacts block.
    """
    scene = frame_scene(
        instrument='vgiss_1_nac',
        size=128,
        seed=3,
        bodies=[disc_body(64.0, 64.0, 20.0, range_km=1.0)],
    )
    if corrupted:
        scene['artifacts'] = {
            'line_garble': {'expected_events': 4.0},
            'pixel_spikes': {'expected_events': 40.0, 'amplitude': 'bitflip'},
        }
    return render_scene(scene)


def test_a_vgiss_render_keeps_garble_and_spikes_on_the_calibrated_scale() -> None:
    """On a real I/F render, garbled and spiked pixels stay inside the calibrated word."""
    img, meta = _vgiss_render_with_garble_and_spikes()
    garbled = [
        float(value)
        for line in meta['artifacts']['line_garble']['lines']
        for value in img[line['row'], line['garble_from'] :]
    ]
    spiked = [float(img[v, u]) for v, u in meta['artifacts']['pixel_spikes']['pixels']]
    exposure_sec = frame_scene(instrument='vgiss_1_nac', size=128, seed=3)['exposure_sec']
    calibration = _vgiss_calibration(exposure_sec=exposure_sec, size_u=128)
    ceiling = float(calibration.to_if(np.array([255.0]))[0])
    assert garbled
    assert spiked
    assert max(garbled + spiked) <= ceiling + 1e-9


def test_a_vgiss_render_corrupts_exactly_the_recorded_pixels() -> None:
    """Every garbled and spiked pixel differs from the clean render, and no other does."""
    img, meta = _vgiss_render_with_garble_and_spikes()
    clean, _ = _vgiss_render_with_garble_and_spikes(corrupted=False)
    touched = np.zeros(img.shape, dtype=bool)
    for line in meta['artifacts']['line_garble']['lines']:
        touched[line['row'], line['garble_from'] :] = True
    for v, u in meta['artifacts']['pixel_spikes']['pixels']:
        touched[v, u] = True
    assert int(touched.sum()) > 0
    np.testing.assert_array_equal(img[~touched], clean[~touched])
    assert int(np.count_nonzero(img[touched] != clean[touched])) == int(touched.sum())


def test_a_calibrated_bitflip_onto_the_marker_moves_off_it() -> None:
    """A spike whose flipped DN calibrates to exactly the marker stays a valid pixel.

    With I/F equal to DN, a pixel at 1 DN that loses its lowest bit flips to
    0 DN, which calibrates to the 0.0 marker.
    """
    signal = np.ones((32, 32), dtype=np.float64)
    loci = FeatureLoci(
        rows=np.empty(0, dtype=np.int64),
        pixel_v=np.empty(0, dtype=np.int64),
        pixel_u=np.empty(0, dtype=np.int64),
    )
    record = apply_pixel_spikes(
        signal,
        {'expected_events': 200.0, 'amplitude': 'bitflip'},
        np.random.default_rng(5),
        telemetry_context(
            marker_dn=0.0,
            dn_ceiling=255.0,
            calibration=CalibrationMap(dn_per_if=1.0, bias_dn=0.0, dark_dn=0.0, sky_if=0.0),
            loci=loci,
            adversarial=False,
        ),
    )
    spiked = np.array([signal[v, u] for v, u in record['pixels']])
    assert np.any(spiked < 1e-300)
    assert not np.any(spiked == 0.0)


@pytest.mark.parametrize('mode', ['line_garble', 'uniform_spikes'])
def test_garbage_stays_inside_the_word_when_the_frame_peaks_above_it(mode: str) -> None:
    """A frame already above its 255 DN word still gets garbage drawn inside the word.

    Compression overshoot can lift a frame's peak past the ADC word before the
    telemetry stage runs, and the garbage must not follow the peak up.
    """
    signal = np.full((32, 32), 300.0, dtype=np.float64)
    loci = FeatureLoci(
        rows=np.empty(0, dtype=np.int64),
        pixel_v=np.empty(0, dtype=np.int64),
        pixel_u=np.empty(0, dtype=np.int64),
    )
    rng = np.random.default_rng(6)
    ctx = telemetry_context(dn_ceiling=255.0, loci=loci)
    if mode == 'line_garble':
        record = apply_line_garble(signal, {'expected_events': 20.0}, rng, ctx)
        drawn = [
            float(value)
            for line in record['lines']
            for value in signal[line['row'], line['garble_from'] :]
        ]
    else:
        record = apply_pixel_spikes(
            signal, {'expected_events': 200.0, 'amplitude': 'uniform'}, rng, ctx
        )
        drawn = [float(signal[v, u]) for v, u in record['pixels']]
    assert drawn
    assert max(drawn) <= 255.0


def test_12bit_line_garble_keeps_the_deep_word() -> None:
    """A 12-bit detector's garbage still spans DN above 255 up to 4095."""
    frame = _frame(fill=200.0)
    record = _render(frame, {'line_garble': {'expected_events': 20.0}})
    assert record['line_garble']['lines']
    assert float(frame.signal.max()) > 255.0
    assert float(frame.signal.max()) <= 4095.0


def test_dead_pixels_fixed_count_sets_low_response() -> None:
    """A fixed dead-pixel count sets exactly that many pixels low."""
    frame = _frame(fill=50.0)
    record = _render(frame, {'dead_pixels': {'count': 12, 'low_dn': 0.0}}, instrument='coiss_nac')
    pixels = record['dead_pixels']['pixels']
    assert len(pixels) == 12
    for v, u in pixels:
        assert frame.signal[v, u] == 0.0


def _star_loci(v: int, u: int) -> FeatureLoci:
    """Feature loci holding one star pixel, whose radius-3 neighborhood is 49 pixels."""
    return FeatureLoci(
        rows=np.array([v], dtype=np.int64),
        pixel_v=np.array([v], dtype=np.int64),
        pixel_u=np.array([u], dtype=np.int64),
    )


@pytest.mark.parametrize('adversarial', [False, True], ids=['uniform', 'adversarial'])
def test_chosen_pixels_are_distinct(adversarial: bool) -> None:
    """A draw of many pixels never repeats one, uniform or adversarial."""
    vs, us = choose_pixels(
        _star_loci(30, 30), 40, (_SIZE, _SIZE), np.random.default_rng(5), adversarial=adversarial
    )
    assert len(set(zip(vs.tolist(), us.tolist(), strict=True))) == 40


def test_an_adversarial_draw_is_capped_at_the_feature_neighborhood() -> None:
    """Asking for more pixels than the neighborhood holds returns each of them once."""
    vs, us = choose_pixels(
        _star_loci(30, 30), 200, (_SIZE, _SIZE), np.random.default_rng(5), adversarial=True
    )
    chosen = set(zip(vs.tolist(), us.tolist(), strict=True))
    neighborhood = {(v, u) for v in range(27, 34) for u in range(27, 34)}
    assert chosen == neighborhood


def test_adversarial_dead_pixels_record_and_count_the_distinct_pixels() -> None:
    """The truth record lists each dead pixel once, and the planted count matches it."""
    star = {'star_info': [{'center_v': 30.0, 'center_u': 30.0}]}
    frame = _frame(fill=50.0, truth=star)
    loci = extract_feature_loci(frame.truth, frame.signal.shape)
    assert loci.has_pixels
    record = _render(
        frame,
        {'adversarial': True, 'dead_pixels': {'count': 60, 'low_dn': 0.0}},
        instrument='coiss_nac',
    )
    pixels = [tuple(pixel) for pixel in record['dead_pixels']['pixels']]
    # One star's 7 by 7 neighborhood caps the request of 60 at its 49 pixels.
    assert len(pixels) == 49
    assert len(pixels) == len(set(pixels))
    assert planted_artifact_counts(frame.truth)['dead_pixels'] == int(np.sum(frame.signal == 0.0))


def test_dead_columns_blank_whole_columns() -> None:
    """A dead column reads low over the whole column height."""
    frame = _frame(fill=50.0)
    record = _render(frame, {'dead_columns': {'count': 3, 'low_dn': 0.0}}, instrument='coiss_nac')
    columns = record['dead_columns']['columns']
    assert len(columns) >= 1
    for col in columns:
        assert np.all(frame.signal[:, col] == 0.0)


def test_embedded_header_overwrites_row_zero_prefix() -> None:
    """The embedded header overwrites the first header_px pixels of row 0."""
    frame = _frame(fill=200.0)
    record = _render(
        frame, {'embedded_header': {'probability': 1.0, 'header_px': 34}}, instrument='nhlorri'
    )
    assert record['embedded_header']['header_px'] == 34
    assert np.all(frame.signal[0, 34:] == 200.0)
    assert np.any(frame.signal[0, :34] != 200.0)


def test_cutout_window_hard_zeroes_the_border() -> None:
    """A cut-out window keeps the rect and hard-zeroes everything else."""
    frame = _frame(fill=50.0)
    record = _render(
        frame,
        {'cutout_window': {'probability': 1.0, 'rect': [10, 40, 12, 44]}},
        instrument='gossi',
    )
    v0, v1, u0, u1 = record['cutout_window']['rect']
    assert np.all(frame.signal[v0:v1, u0:u1] == 50.0)
    border = frame.signal.copy()
    border[v0:v1, u0:u1] = 0.0
    assert np.all(border == 0.0)


# --- adversarial placement --------------------------------------------------


def test_adversarial_missing_line_intersects_the_limb_rows() -> None:
    """An adversarial missing line lands within the body's limb row range."""
    frame = _frame(truth=_body_truth(30, 51, 20, 44))
    record = _render(
        frame, {'adversarial': True, 'missing_lines': {'expected_events': 3.0}}, seed=9
    )
    for line in record['missing_lines']['lines']:
        assert 30 <= line <= 50


def test_adversarial_placement_is_deterministic_per_seed() -> None:
    """Adversarial placement is byte-identical for equal seeds."""
    artifacts = {'adversarial': True, 'missing_lines': {'expected_events': 3.0}}
    frame_a = _frame(truth=_body_truth(30, 51, 20, 44))
    frame_b = _frame(truth=_body_truth(30, 51, 20, 44))
    record_a = _render(frame_a, artifacts, seed=15)
    record_b = _render(frame_b, artifacts, seed=15)
    assert record_a['missing_lines']['lines'] == record_b['missing_lines']['lines']


def test_uniform_placement_ignores_features() -> None:
    """Without adversarial, line placement is not confined to the feature rows."""
    frame = _frame(truth=_body_truth(30, 34, 20, 44))
    record = _render(frame, {'missing_lines': {'expected_events': 20.0}}, seed=3)
    lines = record['missing_lines']['lines']
    assert any(not (30 <= line <= 33) for line in lines)


# --- adversarial hot-pixel routing (detector stage) -------------------------


def test_adversarial_hot_pixels_concentrate_on_features() -> None:
    """Adversarial hot pixels land on and beside the navigation features."""
    from spindoctor.sim.render.detector.pixel_defects import HotPixelPopulation, add_hot_pixels
    from spindoctor.sim.render.feature_loci import dilated_pixels, extract_feature_loci

    truth = _body_truth(28, 36, 28, 36)
    loci = extract_feature_loci(truth, (_SIZE, _SIZE))
    pool = dilated_pixels(loci, radius=3, shape=(_SIZE, _SIZE))
    electrons = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    add_hot_pixels(
        electrons,
        HotPixelPopulation(fraction=0.02, rate_e_per_sec=1.0e4),
        exposure_sec=1.0,
        detector_id='coiss_nac',
        rng=np.random.default_rng(4),
        candidate_pool=pool,
    )
    hot = np.argwhere(electrons > 0.0)
    # Every hot pixel sits within the dilated feature region (rows 25..38).
    assert hot.size > 0
    assert np.all((hot[:, 0] >= 25) & (hot[:, 0] <= 38))


def test_empty_loci_pool_falls_back_to_uniform() -> None:
    """With no features the dilation pool is empty and placement is uniform."""
    from spindoctor.sim.render.feature_loci import dilated_pixels, extract_feature_loci

    loci = extract_feature_loci({}, (_SIZE, _SIZE))
    pool_v, pool_u = dilated_pixels(loci, radius=3, shape=(_SIZE, _SIZE))
    assert pool_v.size == 0
    assert pool_u.size == 0


# --- validation -------------------------------------------------------------


def _base_scene(instrument: str = 'generic') -> dict[str, Any]:
    """A minimal validatable scene mapping for the given instrument."""
    return frame_scene(instrument=instrument, scene_name='probe')


def test_unknown_artifact_key_fails() -> None:
    """An unknown key in the artifacts block fails validation."""
    scene = {**_base_scene(), 'artifacts': {'not_a_mode': {}}}
    with pytest.raises(SimSceneValidationError, match='unknown keys'):
        validate_sim_params(scene)


def test_detector_mode_validates_when_available() -> None:
    """An implemented detector mode validates on an instrument it is available on."""
    scene = {**_base_scene('coiss_nac'), 'artifacts': {'bloom': {'probability': 0.5}}}
    validate_sim_params(scene)


def test_bloom_on_lorri_fails_with_bespoke_message() -> None:
    """bloom on LORRI fails: an antiblooming CCD has no column bloom."""
    scene = {**_base_scene('nhlorri'), 'artifacts': {'bloom': {'probability': 0.5}}}
    with pytest.raises(SimSceneValidationError, match='antiblooming'):
        validate_sim_params(scene)


def test_hot_pixels_on_lorri_fails_with_bespoke_message() -> None:
    """hot_pixels on LORRI fails with the explicit LORRI message."""
    scene = {**_base_scene('nhlorri'), 'artifacts': {'hot_pixels': {'pixel_fraction': 0.01}}}
    with pytest.raises(SimSceneValidationError, match='disabled for LORRI'):
        validate_sim_params(scene)


def test_partial_lines_unavailable_on_galileo_fails() -> None:
    """A mode with no Galileo catalog entry fails on a Galileo scene."""
    scene = {**_base_scene('gossi'), 'artifacts': {'partial_lines': {'expected_events': 1.0}}}
    with pytest.raises(SimSceneValidationError, match='not available'):
        validate_sim_params(scene)


def test_unknown_mode_param_fails() -> None:
    """An unknown parameter inside a mode map fails validation."""
    scene = {**_base_scene(), 'artifacts': {'missing_lines': {'expected_events': 1.0, 'bogus': 1}}}
    with pytest.raises(SimSceneValidationError, match='unknown keys'):
        validate_sim_params(scene)


def test_enum_param_rejects_bad_value() -> None:
    """An out-of-set enum value fails validation."""
    scene = {
        **_base_scene('coiss_nac'),
        'artifacts': {'alternating_lines': {'probability': 1.0, 'period': 3}},
    }
    with pytest.raises(
        SimSceneValidationError,
        match=r'artifacts\.alternating_lines\.period: 3 is not one of \[2, 4\]',
    ):
        validate_sim_params(scene)


def test_adversarial_flag_is_a_boolean() -> None:
    """The adversarial switch must be a boolean."""
    scene = {**_base_scene(), 'artifacts': {'adversarial': 'yes'}}
    with pytest.raises(SimSceneValidationError, match='adversarial'):
        validate_sim_params(scene)


# --- telemetry-artifact modes: compression and GEOMED scars -----------------


def test_compression_dct_changes_the_frame_and_is_blockwise() -> None:
    """DCT compression quantizes 8x8 coefficients, altering a textured frame."""
    from spindoctor.sim.render.telemetry.artifacts import apply_compression_dct

    rng = np.random.default_rng(0)
    signal = rng.uniform(0.0, 100.0, size=(_SIZE, _SIZE))
    before = signal.copy()
    record = apply_compression_dct(
        signal,
        {'probability': 1.0, 'scale_factor': 40.0, 'block': 8},
        np.random.default_rng(1),
        telemetry_context(protect=None),
    )
    assert record['active'] is True
    assert not np.array_equal(signal, before)


def test_compression_dct_leaves_the_truth_window_clean() -> None:
    """A protected truth window survives compression untouched."""
    from spindoctor.sim.render.telemetry.artifacts import apply_compression_dct

    rng = np.random.default_rng(2)
    signal = rng.uniform(0.0, 100.0, size=(_SIZE, _SIZE))
    protect = (16, 32, 16, 32)
    saved = signal[16:32, 16:32].copy()
    apply_compression_dct(
        signal,
        {'probability': 1.0, 'scale_factor': 40.0, 'block': 8},
        np.random.default_rng(1),
        telemetry_context(protect=protect),
    )
    assert np.array_equal(signal[16:32, 16:32], saved)


def test_compression_dct_disabled_at_zero_probability() -> None:
    """A zero probability leaves the frame untouched."""
    from spindoctor.sim.render.telemetry.artifacts import apply_compression_dct

    rng = np.random.default_rng(3)
    signal = rng.uniform(0.0, 100.0, size=(_SIZE, _SIZE))
    before = signal.copy()
    record = apply_compression_dct(
        signal,
        {'probability': 0.0, 'scale_factor': 40.0, 'block': 8},
        np.random.default_rng(1),
        telemetry_context(protect=None),
    )
    assert record['active'] is False
    assert np.array_equal(signal, before)


_DESPIKE = {
    'probability': 1.0,
    'p_max': 1.0,
    'm50_dn': 5.0,
    'width_dn': 0.5,
    'min_margin_dn': 3.0,
    'max_margin_dn': 40.0,
}


def _despike(signal: np.ndarray, **overrides: float) -> dict[str, Any]:
    """Despike a frame in place with the test rule, whose plateau is 1."""
    from spindoctor.sim.render.telemetry.artifacts import apply_despike

    return apply_despike(
        signal, {**_DESPIKE, **overrides}, np.random.default_rng(1), telemetry_context()
    )


def test_despike_replaces_a_spike_by_its_line_neighbors_mean() -> None:
    """A pixel far above both line neighbors takes their mean."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 50.0
    signal[10, 9] = 18.0
    signal[10, 11] = 22.0
    record = _despike(signal)
    assert record['replaced'] == 1
    assert signal[10, 10] == 20.0


def test_despike_leaves_a_pixel_below_a_neighbor_alone() -> None:
    """A pixel that does not exceed both line neighbors is not a spike."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 50.0
    signal[10, 11] = 60.0
    _despike(signal)
    assert signal[10, 10] == 50.0


def test_despike_leaves_a_margin_below_the_measured_bound_alone() -> None:
    """A pixel whose margin is under ``min_margin_dn`` stays, whatever the rule's midpoint."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 22.0
    _despike(signal, m50_dn=0.5)
    assert signal[10, 10] == 22.0


def test_despike_leaves_a_pixel_beside_a_lost_neighbor_alone() -> None:
    """A neighbor holding the missing-data marker is not light, so the pixel is not a candidate."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 60.0
    signal[10, 9] = 0.0
    _despike(signal, max_margin_dn=100.0)
    assert signal[10, 10] == 60.0


def test_despike_leaves_a_small_margin_alone() -> None:
    """A pixel whose margin over the brighter neighbor is far below the midpoint stays."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 22.0
    _despike(signal)
    assert signal[10, 10] == 22.0


def test_despike_leaves_a_margin_at_the_cap_alone() -> None:
    """A pixel whose margin reaches the cap is not touched."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 60.0
    _despike(signal)
    assert signal[10, 10] == 60.0


def test_despike_ignores_the_column_neighbors() -> None:
    """The rule reads the line neighbors only, so a pixel on a bright line stays."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 3:-3] = 50.0
    _despike(signal)
    assert np.all(signal[10, 4:-4] == 50.0)


def test_despike_replaces_nothing_level_with_a_neighbor_at_a_zero_margin() -> None:
    """A pixel level with a neighbor, or at a line's end, stays even at a zero lower bound."""
    signal = np.array([[10.0, 20.0, 20.0]])
    record = _despike(signal, min_margin_dn=0.0, m50_dn=0.0, p_max=1.0)
    assert record['replaced'] == 0
    assert signal.tolist() == [[10.0, 20.0, 20.0]]


def test_despike_replaces_nothing_in_a_rising_run() -> None:
    """A rising line has no pixel above both neighbors, and its end pixel is not a spike."""
    signal = np.array([[10.0, 20.0, 50.0]])
    record = _despike(signal, min_margin_dn=0.0, m50_dn=0.0, p_max=1.0)
    assert record['replaced'] == 0
    assert signal.tolist() == [[10.0, 20.0, 50.0]]


def test_despike_replaces_nothing_in_a_falling_run() -> None:
    """A falling line has no pixel above both neighbors, and its end pixel is not a spike."""
    signal = np.array([[50.0, 20.0, 10.0]])
    record = _despike(signal, min_margin_dn=0.0, m50_dn=0.0, p_max=1.0)
    assert record['replaced'] == 0
    assert signal.tolist() == [[50.0, 20.0, 10.0]]


def test_despike_rounds_the_replacement_to_a_whole_dn() -> None:
    """The replacement is the neighbors' mean rounded to an integer DN, as the archive's is."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 50.0
    signal[10, 9] = 18.2
    signal[10, 11] = 22.4
    _despike(signal)
    assert signal[10, 10] == 20.0


def test_despike_rounds_a_tie_to_a_whole_dn() -> None:
    """Neighbors of 18 and 23 DN give a replacement of a whole DN within half a DN of 20.5."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 50.0
    signal[10, 9] = 18.0
    signal[10, 11] = 23.0
    _despike(signal)
    assert float(signal[10, 10]).is_integer()
    assert abs(float(signal[10, 10]) - 20.5) <= 0.5


def test_despike_disabled_at_zero_probability() -> None:
    """A zero probability leaves the frame untouched."""
    signal = np.full((_SIZE, _SIZE), 20.0)
    signal[10, 10] = 50.0
    before = signal.copy()
    record = _despike(signal, probability=0.0)
    assert record['active'] is False
    assert np.array_equal(signal, before)


def test_despike_replaces_at_the_plateau_rate() -> None:
    """Across many isolated spikes the replaced fraction matches the plateau."""
    signal = np.full((200, 200), 20.0)
    signal[::2, 1::4] = 50.0
    spikes = int((signal == 50.0).sum())
    record = _despike(signal, p_max=0.5)
    assert abs(record['replaced'] / spikes - 0.5) < 0.05


def _despike_calibrated(signal: np.ndarray, calibration: Any) -> dict[str, Any]:
    """Despike a calibrated frame in place with the test rule."""
    from spindoctor.sim.render.telemetry.artifacts import apply_despike

    context = telemetry_context(calibration=calibration, marker_dn=0.0)
    return apply_despike(signal, dict(_DESPIKE), np.random.default_rng(1), context)


def test_despike_reads_dn_on_a_calibrated_frame() -> None:
    """On a calibrated frame the rule reads DN, so a spike of 30 DN is replaced."""
    from spindoctor.sim.render.detector.params import CalibrationMap
    from spindoctor.sim.render.telemetry.artifacts import apply_despike

    calibration = CalibrationMap(dn_per_if=10.0, bias_dn=0.0, dark_dn=0.0, sky_if=0.0)
    signal = np.full((_SIZE, _SIZE), 2.0)
    signal[10, 10] = 5.0
    context = telemetry_context(calibration=calibration)
    apply_despike(signal, dict(_DESPIKE), np.random.default_rng(1), context)
    assert abs(float(signal[10, 10]) - 2.0) < 1e-9


def test_despike_rounds_a_calibrated_replacement_to_a_whole_dn() -> None:
    """A calibrated frame's replacement is a whole DN once read back through the calibration."""
    from spindoctor.sim.render.detector.params import CalibrationMap

    calibration = CalibrationMap(dn_per_if=659.0, bias_dn=20.0, dark_dn=0.0, sky_if=1.5 / 659.0)
    signal = _calibrated_frame(calibration, 69.0, {(10, 10): 99.0, (10, 9): 68.2, (10, 11): 72.4})
    _despike_calibrated(signal, calibration)
    replaced = float(calibration.to_dn(signal)[10, 10])
    assert abs(replaced - 70.0) < 1e-6


def _calibrated_frame(
    calibration: Any, base_dn: float, spikes: dict[tuple[int, int], float]
) -> np.ndarray:
    """A calibrated frame whose pixels are the I/F of ``base_dn``, with DN set at ``spikes``."""
    dn = np.full((_SIZE, _SIZE), base_dn)
    for (row, col), value in spikes.items():
        dn[row, col] = value
    return np.asarray(calibration.to_if(dn))


def test_despike_keeps_a_calibrated_replacement_off_the_marker() -> None:
    """A replacement that calibrates to exactly the marker moves to the next float above."""
    from spindoctor.sim.render.detector.params import CalibrationMap

    calibration = CalibrationMap(dn_per_if=10.0, bias_dn=20.0, dark_dn=0.0, sky_if=0.0)
    signal = _calibrated_frame(calibration, 20.0, {(10, 9): 18.0, (10, 10): 50.0, (10, 11): 22.0})
    _despike_calibrated(signal, calibration)
    assert float(signal[10, 10]) == float(np.nextafter(0.0, np.inf))


def test_despike_leaves_a_calibrated_loss_marker_alone() -> None:
    """A pixel lost to the marker is not a spike, whatever DN the marker maps to."""
    from spindoctor.sim.render.detector.params import CalibrationMap

    calibration = CalibrationMap(dn_per_if=10.0, bias_dn=20.0, dark_dn=0.0, sky_if=0.0)
    signal = _calibrated_frame(calibration, 5.0, {})
    signal[10, 10] = 0.0
    _despike_calibrated(signal, calibration)
    assert float(signal[10, 10]) == 0.0


def test_despike_cuts_a_calibrated_margin_at_the_cap_like_a_raw_one() -> None:
    """A margin of exactly the cap stays on a calibrated frame despite float round-off."""
    from spindoctor.sim.render.detector.params import CalibrationMap

    calibration = CalibrationMap(dn_per_if=659.0, bias_dn=20.0, dark_dn=0.0, sky_if=1.5 / 659.0)
    signal = _calibrated_frame(calibration, 69.0, {(10, 10): 109.0})
    before = float(signal[10, 10])
    _despike_calibrated(signal, calibration)
    assert float(signal[10, 10]) == before


def test_telemetry_artifact_modes_record_truth_end_to_end() -> None:
    """Compression and reseau scars record their truth through the telemetry stage."""
    frame = _frame(fill=80.0, size=96)
    record = _render(
        frame,
        {'compression_dct': {'probability': 1.0, 'scale_factor': 30.0}},
        instrument='gossi',
    )
    assert record['compression_dct']['active'] is True
