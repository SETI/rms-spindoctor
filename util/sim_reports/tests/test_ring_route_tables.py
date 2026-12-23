"""Tests of the band tables of the ring route study."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from util.sim_reports import ring_route_tables as tables


def _technique(
    error: float, *, spurious: bool = False, sigmas: float = 1.0, obs: float | None = None
) -> dict[str, Any]:
    """One technique's entry of a record, with an observed-axis error that defaults to the error."""
    return {
        'error_px': error,
        'error_obs_px': error if obs is None else obs,
        'rank': 2,
        'sigma_px': 0.1,
        'error_sigmas': sigmas,
        'spurious': spurious,
        'confidence': 0.5,
    }


def _record(route: str, resolution: float | None, **fields: Any) -> dict[str, Any]:
    """A frame-and-route record at a resolution."""
    return {
        'key': 'k',
        'route_forced': route,
        'mean_resolution_km_px': resolution,
        'look': 'ansa',
        **fields,
    }


def test_band_of_places_a_resolution_in_its_band() -> None:
    """A resolution lies in the band that holds it, the lower limit included."""
    assert tables.band_of(1.0) == 0
    assert tables.band_of(2.0) == 1
    assert tables.band_of(24.9) == 3
    assert tables.band_of(25.0) == 4
    assert tables.band_of(5000.0) == len(tables.BANDS_KM_PER_PX) - 1


def test_band_of_without_a_resolution_is_none() -> None:
    """A frame the ring model did not measure has no band."""
    assert tables.band_of(None) is None


def test_route_taken_reads_the_emitted_features() -> None:
    """The route is named by the feature types the ring model emitted."""
    assert tables.route_taken({'emitted': {'RING_EDGE': 2}}) == 'edge'
    assert tables.route_taken({'emitted': {'RING_ANNULUS': 1}}) == 'annulus'
    assert tables.route_taken({'emitted': {'RING_EDGE': 1, 'RING_ANNULUS': 1}}) == 'both'
    assert tables.route_taken({'emitted': {}}) == 'none'


def test_technique_for_route_names_the_technique() -> None:
    """Each forced route feeds one technique."""
    assert tables.technique_for_route('edge') == 'RingEdgeNav'
    assert tables.technique_for_route('annulus') == 'RingAnnulusNav'


def test_percentile_of_nothing_is_none() -> None:
    """No values give no percentile."""
    assert tables.percentile([], 50.0) is None


def test_percentile_of_values() -> None:
    """The percentile interpolates between values."""
    assert tables.percentile([1.0, 2.0, 3.0], 50.0) == pytest.approx(2.0)


def test_technique_row_counts_wrong_accepted_answers() -> None:
    """An accepted answer past the wrong radius counts wrong, and a spurious one is not accepted."""
    records = [
        _record('edge', 10.0, RingEdgeNav=_technique(0.1)),
        _record('edge', 10.0, RingEdgeNav=_technique(2.0)),
        _record('edge', 10.0, RingEdgeNav=_technique(9.0, spurious=True)),
        _record('edge', 10.0, RingEdgeNav=None),
    ]
    row = tables.technique_row(records, 'RingEdgeNav')
    assert row['frames'] == 4
    assert row['answered'] == 2
    assert row['share_wrong'] == pytest.approx(0.5)


def test_technique_row_judges_by_the_observed_axes() -> None:
    """A large error along an unobserved axis does not make an answer wrong."""
    entry = {**_technique(49.0, obs=0.2), 'rank': 1}
    row = tables.technique_row([_record('edge', 10.0, RingEdgeNav=entry)], 'RingEdgeNav')
    assert row['share_wrong'] == 0.0
    assert row['share_wrong_2d'] == 1.0
    assert row['share_rank1'] == 1.0


def test_technique_row_routed_reads_the_chosen_technique() -> None:
    """The routed technique is the one the production route chose."""
    records = [
        _record('production', 10.0, route_chosen='annulus', RingAnnulusNav=_technique(0.1)),
    ]
    assert tables.technique_row(records, tables.ROUTED)['answered'] == 1


def test_technique_row_of_no_answers_has_no_error() -> None:
    """A band with no accepted answer reports no error and no wrong share."""
    row = tables.technique_row([_record('edge', 10.0, RingEdgeNav=None)], 'RingEdgeNav')
    assert row['share_answered'] == 0.0
    assert row['median_obs_px'] is None
    assert row['share_wrong'] is None


def test_fused_row_accepts_only_success() -> None:
    """A fused answer counts when the status is success."""
    records = [
        _record(
            'edge',
            10.0,
            status='success',
            fused_error_px=0.2,
            fused_error_obs_px=0.2,
            fused_rank=2,
            fused_error_sigmas=1.0,
        ),
        _record('edge', 10.0, status='conflicted', fused_error_px=5.0, fused_error_sigmas=9.0),
        _record('edge', 10.0, status='failed', fused_error_px=None),
    ]
    row = tables.fused_row(records)
    assert row['answered'] == 1
    assert row['share_wrong'] == 0.0


def test_band_table_groups_by_band_and_route() -> None:
    """Records fall in the band of their resolution, and other routes drop out."""
    records = [
        _record('edge', 1.0, RingEdgeNav=_technique(0.1)),
        _record('edge', 30.0, RingEdgeNav=_technique(3.0)),
        _record('annulus', 30.0, RingAnnulusNav=_technique(0.1)),
    ]
    rows = tables.band_table(records, 'edge', technique='RingEdgeNav')
    assert [row['low'] for row in rows] == [0.0, 25.0]
    assert rows[1]['share_wrong'] == 1.0


def test_band_table_skips_failed_records_and_applies_the_filter() -> None:
    """A record that raised drops out, and so does one that fails the filter."""
    records = [
        _record('edge', 1.0, RingEdgeNav=_technique(0.1)),
        _record('edge', 1.0, RingEdgeNav=_technique(0.1), error='boom'),
        {**_record('edge', 1.0, RingEdgeNav=_technique(0.1)), 'look': 'off_ansa'},
    ]
    rows = tables.band_table(records, 'edge', technique='RingEdgeNav', where={'look': 'ansa'})
    assert rows[0]['frames'] == 1


def test_band_table_of_the_fused_result() -> None:
    """With no technique the table summarizes the fused answer."""
    records = [
        _record(
            'edge',
            1.0,
            status='success',
            fused_error_px=0.3,
            fused_error_obs_px=0.3,
            fused_rank=2,
            fused_error_sigmas=1.0,
        )
    ]
    rows = tables.band_table(records, 'edge', technique=None)
    assert rows[0]['median_obs_px'] == pytest.approx(0.3)


def test_format_table_has_a_line_per_band() -> None:
    """The text table has a header and one line per row, with a dash for a missing value."""
    rows = tables.band_table(
        [_record('edge', 1.0, RingEdgeNav=None)], 'edge', technique='RingEdgeNav'
    )
    lines = tables.format_table(rows).splitlines()
    assert len(lines) == 2
    assert ' -' in lines[1]


def test_bands_cover_every_resolution() -> None:
    """The bands are contiguous from zero to infinity."""
    assert tables.BANDS_KM_PER_PX[0][0] == 0.0
    assert math.isinf(tables.BANDS_KM_PER_PX[-1][1])
    for (_, high), (low, _) in zip(
        tables.BANDS_KM_PER_PX, tables.BANDS_KM_PER_PX[1:], strict=False
    ):
        assert high == low


def _pair(resolution: float, *, edge_error: float, annulus_error: float) -> list[dict[str, Any]]:
    """The edge-route and annulus-route records of one frame."""
    return [
        _record('edge', resolution, RingEdgeNav=_technique(edge_error), key='f'),
        _record('annulus', resolution, RingAnnulusNav=_technique(annulus_error), key='f'),
    ]


def test_with_production_takes_the_edge_route_below_the_threshold() -> None:
    """A frame finer than the threshold takes the edge route's record."""
    records, matched, differed = tables.with_production(
        _pair(10.0, edge_error=0.1, annulus_error=5.0), threshold=25.0
    )
    chosen = [r for r in records if r['route_forced'] == 'production']
    assert [r['route_chosen'] for r in chosen] == ['edge']
    assert (matched, differed) == (0, 0)


def test_with_production_takes_the_annulus_route_at_the_threshold() -> None:
    """A frame at the threshold takes the annulus route's record."""
    records, _, _ = tables.with_production(
        _pair(25.0, edge_error=0.1, annulus_error=5.0), threshold=25.0
    )
    chosen = [r for r in records if r['route_forced'] == 'production']
    assert [r['route_chosen'] for r in chosen] == ['annulus']


def test_with_production_compares_a_navigated_production_record() -> None:
    """A navigated production record that agrees with the derived one counts as a match."""
    pair = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    pair[0].update(status='success', fused_error_px=0.1)
    production = {**pair[0], 'route_forced': 'production'}
    _, matched, differed = tables.with_production([*pair, production], threshold=25.0)
    assert (matched, differed) == (1, 0)


def test_with_production_counts_a_navigated_record_that_differs() -> None:
    """A navigated production record with another status counts as a difference."""
    pair = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    pair[0].update(status='success', fused_error_px=0.1)
    production = {**pair[0], 'route_forced': 'production', 'status': 'failed'}
    _, matched, differed = tables.with_production([*pair, production], threshold=25.0)
    assert (matched, differed) == (0, 1)


def test_with_production_skips_a_frame_whose_route_raised() -> None:
    """A frame whose edge navigation raised gets no production record."""
    pair = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    pair[0]['error'] = 'boom'
    records, _, _ = tables.with_production(pair, threshold=25.0)
    assert all(r['route_forced'] != 'production' for r in records)


def test_splits_lists_the_looks_and_the_openings_present() -> None:
    """The subsets are all frames, each look point, and each opening that has a record."""
    names = [name for name, _ in tables.splits([{'opening': 12.0}])]
    assert names == ['all frames', 'look ansa', 'look off_ansa', 'opening 12 deg']


def test_build_report_tabulates_every_route() -> None:
    """The report has a table for the production, edge, and annulus routes."""
    records = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    text, tabulated = tables.build_report(records, threshold=25.0)
    assert 'route production, technique answer, all frames' in tabulated
    assert 'route edge, technique answer, all frames' in tabulated
    assert 'route annulus, technique answer, all frames' in tabulated
    assert '2 records, 0 that raised' in text


def test_plot_bands_writes_a_png(tmp_path: Any) -> None:
    """The figure is written for the two forced routes."""
    records = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    _, tabulated = tables.build_report(records, threshold=25.0)
    path = tmp_path / 'bands.png'
    tables.plot_bands(tabulated, path, threshold=25.0)
    assert path.stat().st_size > 0


def test_threshold_position_falls_between_the_bands_it_separates() -> None:
    """The threshold sits between the last band below it and the first above it."""
    positions = {(10.0, 25.0): 0, (25.0, 50.0): 1, (50.0, 100.0): 2}
    assert tables.threshold_position(positions, 25.0) == 0.5
    assert tables.threshold_position(positions, 5.0) is None


def test_with_production_keeps_a_navigated_production_record_when_a_forced_route_raised() -> None:
    """A production navigation survives a frame whose forced navigation raised."""
    pair = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    pair[0]['error'] = 'boom'
    production = _record('production', 10.0, RingEdgeNav=_technique(0.1), key='f')
    production['emitted'] = {'RING_EDGE': 3}
    records, _, _ = tables.with_production([*pair, production], threshold=25.0)
    kept = [r for r in records if r['route_forced'] == 'production']
    assert len(kept) == 1
    assert kept[0]['route_chosen'] == 'edge'
    assert kept[0]['RingEdgeNav'] == production['RingEdgeNav']


def test_build_report_tabulates_a_run_of_the_production_route_alone() -> None:
    """A run with only the production route gives the production table."""
    production = _record('production', 10.0, RingEdgeNav=_technique(0.1), key='f')
    production['emitted'] = {'RING_EDGE': 3}
    _, tabulated = tables.build_report([production], threshold=25.0)
    assert 'route production, technique answer, all frames' in tabulated


def test_build_report_counts_a_duplicated_record_once() -> None:
    """A frame and route that a rerun appended twice count as one frame."""
    records = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    _, tabulated = tables.build_report([*records, *records], threshold=25.0)
    rows = tabulated['route edge, technique answer, all frames']
    assert [row['frames'] for row in rows] == [1]


def test_tables_json_is_strict_and_writes_the_open_band_limit_as_null() -> None:
    """The open-ended band's upper limit is null, so the file parses as strict JSON."""

    def refuse(token: str) -> None:
        raise ValueError(token)

    rows = [{'low': 1000.0, 'high': math.inf, 'frames': 1}]
    text = tables.tables_json({'t': rows})
    assert json.loads(text, parse_constant=refuse) == {
        't': [{'low': 1000.0, 'high': None, 'frames': 1}]
    }


def test_band_positions_share_one_axis_between_the_routes() -> None:
    """A band that one route lacks has the same position for the other route."""

    def rows(*bands: int) -> list[dict[str, Any]]:
        return [
            {'low': tables.BANDS_KM_PER_PX[i][0], 'high': tables.BANDS_KM_PER_PX[i][1]}
            for i in bands
        ]

    positions = tables.band_positions(
        {
            'route edge, technique answer, all frames': rows(0, 1, 2),
            'route annulus, technique answer, all frames': rows(0, 2),
        }
    )
    assert list(positions.values()) == [0, 1, 2]
    assert positions[tables.BANDS_KM_PER_PX[2]] == 2


def test_with_production_takes_the_resolution_from_the_usable_forced_record() -> None:
    """A frame whose edge navigation raised gets the annulus record its resolution picks."""
    pair = _pair(50.0, edge_error=0.1, annulus_error=5.0)
    pair[0]['error'] = 'boom'
    records, _, _ = tables.with_production(pair, threshold=25.0)
    chosen = [r for r in records if r['route_forced'] == 'production']
    assert [r['route_chosen'] for r in chosen] == ['annulus']


def test_technique_row_gives_the_share_of_frames_on_which_the_other_technique_ran() -> None:
    """On the edge route the annulus technique ran on one frame of two, and answered on none."""
    ran = _record('edge', 10.0, RingEdgeNav=_technique(0.1), RingAnnulusNav=_technique(2.0))
    ran['RingAnnulusNav']['spurious'] = True
    alone = _record('edge', 10.0, RingEdgeNav=_technique(0.1), RingAnnulusNav=None)
    row = tables.technique_row([ran, alone], 'RingEdgeNav')
    assert row['share_other_ran'] == pytest.approx(0.5)
    assert row['share_other_answered'] == pytest.approx(0.0)


def test_band_of_a_zero_resolution_is_none() -> None:
    """A resolution of 0.0 is the ring model's mark for none measured, and it is in no band."""
    assert tables.band_of(0.0) is None
    assert tables.band_of(math.nan) is None


def test_build_report_counts_the_records_left_out_of_every_band() -> None:
    """A frame with no resolution is in no band, and the report says how many were left out."""
    records = _pair(10.0, edge_error=0.1, annulus_error=5.0)
    unmeasured = _pair(0.0, edge_error=0.1, annulus_error=5.0)
    for record in unmeasured:
        record['key'] = 'g'
    text, tabulated = tables.build_report([*records, *unmeasured], threshold=25.0)
    assert '2 records are left out of every band' in text
    assert [row['frames'] for row in tabulated['route edge, technique answer, all frames']] == [1]


def test_with_production_routes_a_navigated_record_that_emitted_both_by_resolution() -> None:
    """A production record that emitted both feature types takes the route its resolution picks."""
    threshold = tables.production_threshold_km_per_px()
    fine = _record('production', threshold / 2, key='f')
    coarse = _record('production', threshold * 2, key='g')
    for record in (fine, coarse):
        record['emitted'] = {'RING_EDGE': 2, 'RING_ANNULUS': 1}
    records, _, _ = tables.with_production([fine, coarse], threshold=threshold)
    assert [r['route_chosen'] for r in records] == ['edge', 'annulus']


def test_main_refuses_a_missing_results_file_and_writes_nothing(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mistyped results path is an error that leaves the output directory untouched."""
    out = tmp_path / 'out'
    with pytest.raises(SystemExit):
        tables.main(['--results', str(tmp_path / 'typo.jsonl'), '--out', str(out)])
    assert 'typo.jsonl is not a file' in capsys.readouterr().err
    assert not out.exists()
