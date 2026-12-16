"""The sweep figures are drawn only from complete sweep results."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from tests.integration.sim_sweep import SweepRow
from util.sim_reports import sim_sweep_plots


@pytest.fixture
def plot_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point the plots at empty result and figure directories."""
    results = tmp_path / 'results'
    figures = tmp_path / 'figures'
    results.mkdir()
    monkeypatch.setattr(sim_sweep_plots, '_RESULTS_ROOT', results)
    monkeypatch.setattr(sim_sweep_plots, '_FIGURES_ROOT', figures)
    return results, figures


def _write_result(results: Path, name: str) -> None:
    """Write a two-step sweep result with a recovered offset at each step."""
    rows: list[dict[str, Any]] = [
        {'value': value, 'offset_error_px': 0.1, 'confidence': 0.9} for value in (0.0, 1.0)
    ]
    (results / f'{name}.json').write_text(json.dumps({'sweep_name': name, 'rows': rows}))


def test_a_partial_run_leaves_the_mismatch_figure_alone(plot_dirs: tuple[Path, Path]) -> None:
    """With one mismatch axis's result, the mismatch figure isn't drawn."""
    results, _figures = plot_dirs
    _write_result(results, 'atmosphere_haze_albedo')
    assert sim_sweep_plots.generate_plots() == []


def test_the_mismatch_figure_is_drawn_once_every_axis_ran(plot_dirs: tuple[Path, Path]) -> None:
    """With every mismatch axis's result, the mismatch figure alone is drawn."""
    results, figures = plot_dirs
    for axis in sim_sweep_plots._MISMATCH_AXES:
        _write_result(results, axis.name)
    assert sim_sweep_plots.generate_plots() == [figures / 'mismatch_axes.png']


def _mismatch_axis(name: str) -> sim_sweep_plots._MismatchAxis:
    """The mismatch figure's axis for one sweep."""
    return next(axis for axis in sim_sweep_plots._MISMATCH_AXES if axis.name == name)


def test_a_floor_axis_marks_its_recovered_first_step() -> None:
    """An axis starting from a self-consistency floor marks its first step there."""
    rows: list[dict[str, Any]] = [
        {'value': 0.0, 'offset_error_px': 0.02},
        {'value': 1.0, 'offset_error_px': 0.5},
    ]
    assert sim_sweep_plots._floor_point(_mismatch_axis('psf_limb_mismatch'), rows) == (0.0, 0.02)


def test_a_floor_axis_marks_no_floor_when_its_first_step_failed() -> None:
    """A floor axis whose first step recovered no offset marks no floor."""
    rows: list[dict[str, Any]] = [
        {'value': 0.0, 'offset_error_px': None},
        {'value': 1.0, 'offset_error_px': 0.5},
    ]
    assert sim_sweep_plots._floor_point(_mismatch_axis('psf_limb_mismatch'), rows) is None


def test_the_haze_brightness_axis_marks_no_floor() -> None:
    """A recovered offset on the haze brightness sweep's blank first step is no floor."""
    rows: list[dict[str, Any]] = [
        {'value': 0.0, 'offset_error_px': 52.0},
        {'value': 0.6, 'offset_error_px': 0.5},
    ]
    assert sim_sweep_plots._floor_point(_mismatch_axis('atmosphere_haze_albedo'), rows) is None


@pytest.mark.parametrize('which', ['fine', 'wide'])
def test_an_offset_figure_waits_for_every_technique(
    plot_dirs: tuple[Path, Path], which: str
) -> None:
    """One technique's offset sweep short of the set leaves its offset figure undrawn."""
    results, _figures = plot_dirs
    for _key, fine, wide, _marker, _label in sim_sweep_plots._OFFSET_TECHNIQUES[1:]:
        _write_result(results, fine if which == 'fine' else wide)
    assert sim_sweep_plots.generate_plots() == []


def test_the_saved_sweep_row_keeps_each_technique_answer() -> None:
    """The row dictionary written to the sweep JSON carries ``per_technique``."""
    row = SweepRow(
        value=1.0,
        status='success',
        status_reason='',
        offset_error_px=0.1,
        rotation_error_deg=None,
        confidence=0.9,
        primary_technique='RingEdgeNav',
        seed=0,
        per_technique={'RingEdgeNav': {'offset_error_px': 0.1, 'confidence': 0.9}},
    )
    assert asdict(row)['per_technique']['RingEdgeNav']['offset_error_px'] == 0.1


def test_the_ring_opening_angle_figure_reads_a_result_without_technique_answers(
    plot_dirs: tuple[Path, Path],
) -> None:
    """A sweep result saved without ``per_technique`` draws the figure without an error."""
    results, figures = plot_dirs
    figures.mkdir()
    rows = [{'value': 1.0, 'status': 'success', 'offset_error_px': 0.1, 'confidence': 0.9}]
    (results / 'ring_opening_angle.json').write_text(json.dumps({'rows': rows}))
    sim_sweep_plots._ring_opening_angle_figure()
    assert (figures / 'ring_opening_angle.png').is_file()


def test_the_ring_opening_angle_figure_plots_each_technique_answer(
    plot_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Errors, confidences and marker fills follow the per-technique rows."""
    results, figures = plot_dirs
    figures.mkdir()
    rows = [
        {
            'value': 1.0,
            'status': 'success',
            'per_technique': {
                'RingEdgeNav': {'offset_error_px': 0.5, 'confidence': 0.8},
                'RingAnnulusNav': {'offset_error_px': 0.2, 'confidence': 0.7},
            },
        },
        {
            'value': 2.0,
            'status': 'failed',
            'per_technique': {
                'RingEdgeNav': {'offset_error_px': 3.0, 'confidence': 0.4},
                'RingAnnulusNav': {'offset_error_px': None, 'confidence': 0.1},
            },
        },
    ]
    (results / 'ring_opening_angle.json').write_text(json.dumps({'rows': rows}))
    drawn: list[Any] = []
    monkeypatch.setattr(plt, 'close', drawn.append)
    sim_sweep_plots._ring_opening_angle_figure()
    ax_err, ax_conf = drawn[0].axes
    # Collections per panel: edge success, edge failed, annulus success, annulus failed.
    err = [c.get_offsets().tolist() for c in ax_err.collections]
    conf = [c.get_offsets().tolist() for c in ax_conf.collections]
    assert err == [[[1.0, 0.5]], [[2.0, 3.0]], [[1.0, 0.2]], []]
    assert conf == [[[1.0, 0.8]], [[2.0, 0.4]], [[1.0, 0.7]], [[2.0, 0.1]]]
    assert ax_err.collections[0].get_facecolor().tolist() == [list(to_rgba('tab:blue'))]
    assert ax_err.collections[1].get_facecolor().shape[0] == 0
    assert ax_conf.collections[3].get_facecolor().shape[0] == 0
    assert ax_conf.collections[2].get_facecolor().tolist() == [list(to_rgba('tab:orange'))]


def test_an_offset_figure_leaves_out_a_failed_step(
    plot_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step whose navigation failed is not plotted as a recovered offset."""
    results, figures = plot_dirs
    figures.mkdir()
    rows = [
        {'value': 1.0, 'status': 'success', 'offset_error_px': 0.1},
        {'value': 2.0, 'status': 'failed', 'offset_error_px': 5.6},
        {'value': 3.0, 'status': 'failed', 'offset_error_px': None},
    ]
    for _key, _fine, wide, _marker, _label in sim_sweep_plots._OFFSET_TECHNIQUES:
        (results / f'{wide}.json').write_text(json.dumps({'rows': rows}))
    drawn: list[list[float]] = []
    real_plot = Axes.plot

    def record(self: Axes, xs: list[float], *args: Any, **kwargs: Any) -> Any:
        drawn.append(list(xs))
        return real_plot(self, xs, *args, **kwargs)

    monkeypatch.setattr(Axes, 'plot', record)
    sim_sweep_plots._offset_figure('wide', 'probe', 'probe.png')
    assert drawn[0] == [1.0]
