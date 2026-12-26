"""Unit tests for the New Horizons LORRI star PSF wing measurement."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from oops.host import HostError
from util.star_photometry.newhorizons_lorri_star_limits import SATURATION_DN
from util.star_photometry.newhorizons_lorri_star_psf import (
    CUTS,
    _cuts,
    _frame_cutouts,
    _frame_stars,
    _gain_e_per_dn,
    _main_fit,
    _main_select,
    _star_reason,
    _usable_frame,
    edge_margin_px,
    has_unusable_pixel,
    select_stars,
    snr_column,
)
from util.star_photometry.star_wing import HALF_PX, MIN_BOOTSTRAP
from util.star_photometry.star_wing_fit import OUTER_ISOLATION_PX

from spindoctor.obs import ObsNewHorizonsLORRI

EDGE_MARGIN_PX = edge_margin_px('1x1')


def _star(v: float, u: float, **fields: Any) -> dict[str, Any]:
    """Return a clean star record, bright and isolated, with fields overridden."""
    star: dict[str, Any] = {
        'index': 0,
        'vmag': 9.0,
        'v': v,
        'u': u,
        'blended': False,
        'conflict': '',
        'smeared': False,
        'saturated': False,
        'flux_big': 5000.0,
        'flux_big_sigma': 5000.0 / 500.0,
        'max_dn': 1000.0,
        'sky': 10.0,
        '_snr2r': 500.0,
        'smear_px': 0.1,
    }
    star.update(fields)
    return star


@pytest.mark.parametrize('key', ['flux_big', 'max_dn', 'flux_big_sigma'])
def test_non_finite_photometry_is_unmeasured(key: str) -> None:
    """A NaN in the photometry leaves the star out as unmeasured, never as usable."""
    record = {'stars': [_star(500.0, 500.0, **{key: float('nan')})]}
    (star,) = _frame_stars(record)
    assert _star_reason(star, [star], 1024, '1x1', CUTS) == 'unmeasured'


@pytest.mark.parametrize(
    ('fields', 'reason'),
    [
        ({'_snr2r': CUTS.min_snr - 1.0}, 'low_snr'),
        ({'smear_px': CUTS.max_smear_px + 0.1}, 'smear_over_limit'),
        ({'max_dn': 10.0 + CUTS.max_peak_fraction * SATURATION_DN}, 'near_saturation'),
        ({'v': EDGE_MARGIN_PX - 1.0}, 'near_edge'),
        ({'blended': True}, 'blended'),
        ({'smeared': True}, 'smeared'),
        ({'saturated': True}, 'saturated'),
        ({'conflict': 'RING'}, 'conflict_or_off_data'),
        ({'flux_big': None}, 'unmeasured'),
        ({}, ''),
    ],
)
def test_star_reasons(fields: dict[str, Any], reason: str) -> None:
    """Each cut leaves a star out with its own reason."""
    star = _star(500.0, 500.0)
    star.update(fields)
    assert _star_reason(star, [star], 1024, '1x1', CUTS) == reason


def test_a_peak_below_the_fraction_of_saturation_is_kept() -> None:
    """A brightest pixel, less the sky, just under the fraction of saturation is used."""
    star = _star(500.0, 500.0, max_dn=10.0 + CUTS.max_peak_fraction * SATURATION_DN - 1.0)
    assert _star_reason(star, [star], 1024, '1x1', CUTS) == ''


def test_a_bright_neighbor_leaves_a_star_out() -> None:
    """A neighbor within the isolation radius and under the magnitude margin counts."""
    star = _star(500.0, 500.0)
    other = _star(
        500.0, 500.0 + CUTS.isolation_px - 1.0, index=1, vmag=9.0 + CUTS.isolation_dmag - 0.1
    )
    assert _star_reason(star, [star, other], 1024, '1x1', CUTS) == 'neighbor'


def test_a_bright_outer_neighbor_leaves_a_star_out() -> None:
    """A neighbor inside the sky annulus, under the outer magnitude margin, counts."""
    star = _star(500.0, 500.0)
    distance = OUTER_ISOLATION_PX - 1.0
    other = _star(500.0, 500.0 + distance, index=1, vmag=9.0 + CUTS.outer_isolation_dmag - 0.1)
    assert _star_reason(star, [star, other], 1024, '1x1', CUTS) == 'outer_neighbor'


def test_a_faint_neighbor_is_ignored() -> None:
    """A neighbor at the magnitude margin leaves the star in."""
    star = _star(500.0, 500.0)
    other = _star(500.0, 500.0 + CUTS.isolation_px - 1.0, index=1, vmag=9.0 + CUTS.isolation_dmag)
    assert _star_reason(star, [star, other], 1024, '1x1', CUTS) == ''


def test_the_binned_mode_has_a_smaller_border() -> None:
    """The binned mode's frame measurement ignores a narrower border than the full mode's."""
    assert edge_margin_px('4x4') < edge_margin_px('1x1')


def test_the_margin_covers_the_cutout_and_the_isolation_circle() -> None:
    """A star's margin is at least the cutout half-size and the outer isolation radius."""
    assert edge_margin_px('1x1') >= HALF_PX
    assert edge_margin_px('1x1') > OUTER_ISOLATION_PX


def _record(
    mode: str = '1x1',
    image_id: str = 'L1',
    compression: str = 'LOSSLESS',
    stars: list[dict[str, Any]] | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Return a full-frame record with an accepted fix."""
    record: dict[str, Any] = {
        'frame': {
            'image_id': image_id,
            'texp': 0.5,
            'mode': mode,
            'extra': {'target': 'PLUTO', 'compression': compression},
        },
        'shape': [1024, 1024],
        'budget_reached': False,
        'galactic_latitude': 30.0,
        'fix': {'accepted': True, 'n_agree': 10, 'spread_px': 0.1},
        'stars': [_star(500.0, 300.0)] if stars is None else stars,
    }
    record.update(fields)
    return record


def test_a_lossless_frame_with_an_accepted_fix_is_usable() -> None:
    """A lossless frame with a tight fix and round stars has no reason to be left out."""
    record = _record()
    assert _usable_frame(record, record['stars']) == ''


def test_a_lossy_frame_is_left_out() -> None:
    """A frame sent down through the lossy table is left out, with its reason."""
    record = _record(compression='LOSSY')
    assert _usable_frame(record, record['stars']) == 'frame_lossy_compression'


def test_a_loose_fix_is_left_out_before_the_compression_is_read() -> None:
    """The shared fix rules come first: a refused fix on a lossy frame reads as refused."""
    record = _record(compression='LOSSY', fix={'accepted': False, 'n_agree': 0, 'spread_px': 0.0})
    assert _usable_frame(record, record['stars']) == 'frame_fix_refused'


def test_a_frame_of_elongated_stars_is_left_out() -> None:
    """A frame whose fitted stars are elongated is left out."""
    psf = {'sigma_major': 2.0, 'sigma_minor': 1.0}
    stars = [_star(500.0, 100.0 * (k + 1), index=k, psf=psf) for k in range(4)]
    record = _record(stars=stars)
    assert _usable_frame(record, stars) == 'frame_elongated'


def test_a_frame_of_the_other_mode_is_left_out() -> None:
    """A binned frame in a full-resolution selection is left out, with its reason."""
    chosen, frame_rows, _ = select_stars([_record(mode='4x4', image_id='L2')], mode='1x1')
    assert chosen == []
    assert frame_rows[0]['reason'] == 'frame_not_mode'


def test_a_frame_that_failed_is_left_out() -> None:
    """A frame record that holds an error is left out, with its reason."""
    record = _record(error='boom')
    _, frame_rows, _ = select_stars([record])
    assert frame_rows[0]['reason'] == 'frame_error'


def test_a_frame_without_a_fix_is_left_out() -> None:
    """A frame lacking star measurements, its fix refused, is left out."""
    record = _record()
    del record['stars']
    _, frame_rows, _ = select_stars([record])
    assert frame_rows[0]['reason'] == 'frame_fix_refused'


def test_a_frame_with_no_star_used_is_left_out() -> None:
    """A usable frame none of whose stars pass the cuts reads frame_no_star_used."""
    record = _record(stars=[_star(500.0, 300.0, blended=True)])
    _, frame_rows, _ = select_stars([record])
    assert frame_rows[0]['reason'] == 'frame_no_star_used'


def test_a_used_star_is_counted_and_listed() -> None:
    """A star that passes every cut is chosen, counted, and listed."""
    chosen, frame_rows, star_rows = select_stars([_record()])
    assert [star['index'] for _, star in chosen] == [0]
    assert frame_rows[0]['n_used'] == 1
    assert [row['index'] for row in star_rows] == [0]


def test_the_star_table_lists_used_and_clean_stars_only() -> None:
    """A used star and a clean faint one get rows, and a bright blended star does not."""
    stars = [
        _star(500.0, 300.0, index=0),
        _star(500.0, 500.0, index=1, blended=True),
        _star(500.0, 700.0, index=2, _snr2r=50.0),
    ]
    _, _, star_rows = select_stars([_record(stars=stars)])
    assert [row['index'] for row in star_rows] == [0, 2]


def test_a_cuts_override_replaces_the_entry_for_one_call() -> None:
    """A signal-to-noise floor passed to the selection leaves the module's entry as it was."""
    star = _star(500.0, 500.0, _snr2r=CUTS.min_snr + 10.0)
    raised = dataclasses.replace(CUTS, min_snr=CUTS.min_snr + 20.0)
    assert _star_reason(star, [star], 1024, '1x1', raised) == 'low_snr'
    assert _star_reason(star, [star], 1024, '1x1', CUTS) == ''


def test_the_command_line_replaces_the_least_snr() -> None:
    """``--min-snr`` replaces the least flux SNR."""
    cuts = _cuts(argparse.Namespace(min_snr=7.0))
    assert cuts.min_snr == 7.0
    assert cuts.isolation_px == CUTS.isolation_px


def test_no_command_line_snr_keeps_the_entry() -> None:
    """Without ``--min-snr`` the cuts are the module's."""
    assert _cuts(argparse.Namespace(min_snr=None)) == CUTS


def test_a_cutout_with_a_non_finite_pixel_is_unusable() -> None:
    """A NaN in a cutout makes it unusable, and a finite one is usable."""
    cutout = np.ones((5, 5))
    assert not has_unusable_pixel(cutout)
    cutout[2, 2] = np.nan
    assert has_unusable_pixel(cutout)


def test_the_gain_follows_the_frames_readout_mode() -> None:
    """The navigator's table gives 21.0 e-/DN unbinned and 19.4 binned."""
    assert _gain_e_per_dn({'frame': {'mode': '1x1'}}) == 21.0
    assert _gain_e_per_dn({'frame': {'mode': '4x4'}}) == 19.4


def test_an_unreadable_frame_gives_no_cutouts(tmp_path: Path) -> None:
    """A product that cannot be opened returns None instead of stopping the pool."""
    assert _frame_cutouts((str(tmp_path / 'missing.fit'), [(100.0, 100.0)])) is None


@pytest.mark.parametrize('error', [RuntimeError('SPICE(NOFRAMECONNECT)'), HostError('no label')])
def test_a_load_failure_of_the_navigator_gives_no_cutouts(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SPICE or host failure while loading a frame returns None instead of stopping the pool."""

    def fail(path: str) -> None:
        raise error

    monkeypatch.setattr(ObsNewHorizonsLORRI, 'from_file', fail)
    assert _frame_cutouts(('frame.fit', [(100.0, 100.0)])) is None


def test_a_failed_fit_removes_the_earlier_summary_and_plot(tmp_path: Path) -> None:
    """A run whose stars all fail the cuts keeps its new tables and drops the old plots."""
    records = tmp_path / 'records.jsonl'
    record = _record(stars=[_star(500.0, 300.0, blended=True)])
    records.write_text(json.dumps(record) + '\n')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'summary.json').write_text('{}')
    (out / 'wing.png').write_bytes(b'old')
    args = argparse.Namespace(
        records=records, out_dir=out, min_snr=None, workers=1, bootstrap=MIN_BOOTSTRAP
    )
    with pytest.raises(ValueError, match='no star qualifies for the wing measurement'):
        _main_fit(args)
    assert not (out / 'summary.json').exists()
    assert not (out / 'wing.png').exists()
    assert (out / 'frames.csv').exists()
    assert (out / 'stars.csv').exists()


def test_the_selection_counts_the_stars_of_a_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``select`` prints the frames and stars it keeps in a mode and writes the tables."""
    records = tmp_path / 'records.jsonl'
    lines = [_record(), _record(mode='4x4', image_id='L2')]
    records.write_text(''.join(json.dumps(r) + '\n' for r in lines))
    args = argparse.Namespace(records=records, out_dir=tmp_path / 'out', mode='1x1', min_snr=None)
    _main_select(args)
    counts = json.loads(capsys.readouterr().out)
    assert counts == {'mode': '1x1', 'frames_in_mode': 1, 'frames_used': 1, 'stars_used': 1}
    assert (tmp_path / 'out' / 'frames.csv').exists()


def test_the_selection_does_not_count_a_failed_frame_of_another_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 4x4 frame that failed is not counted as a frame of the 1x1 mode."""
    records = tmp_path / 'records.jsonl'
    lines = [_record(), _record(mode='4x4', image_id='L2', error='boom')]
    records.write_text(''.join(json.dumps(r) + '\n' for r in lines))
    args = argparse.Namespace(records=records, out_dir=tmp_path / 'out', mode='1x1', min_snr=None)
    _main_select(args)
    assert json.loads(capsys.readouterr().out)['frames_in_mode'] == 1


def test_the_full_resolution_snr_column_is_named_for_8_px() -> None:
    """The 1x1 mode's big aperture is 8 px."""
    assert snr_column('1x1') == 'snr_8px'


def test_the_binned_snr_column_is_named_for_4_px(tmp_path: Path) -> None:
    """The 4x4 selection writes its SNR column under the name of its 4 px aperture."""
    records = tmp_path / 'records.jsonl'
    records.write_text(json.dumps(_record(mode='4x4')) + '\n')
    args = argparse.Namespace(records=records, out_dir=tmp_path / 'out', mode='4x4', min_snr=None)
    _main_select(args)
    header = (tmp_path / 'out' / 'stars.csv').read_text().splitlines()[0]
    assert 'snr_4px' in header.split(',')
