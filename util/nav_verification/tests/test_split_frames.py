"""Unit tests for placing the benchmark candidates in cells and splitting them."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from util.nav_verification.benchmark_truth import Candidate
from util.nav_verification.split_frames import (
    CELL_PLANS,
    FIT_FRAME,
    HELD_OUT,
    RESERVE,
    TUNING,
    Cell,
    CellPlan,
    Placed,
    build,
    burn,
    dataset_image_name,
    draw_split,
    image_key,
    list_files,
    main,
    mark_exclusions,
    names_in_text,
    place,
    read_exclusions,
    read_frames,
    scan_exclusions,
    text_of,
    write_exclusions,
    write_frames,
    write_parts,
)


def candidate(image: str, observation: str, **content: Any) -> Candidate:
    """A Cassini NAC candidate with the given content.

    Parameters:
        image: The image name.
        observation: Its observation.
        content: Fields of the candidate to set.
    """
    values: dict[str, Any] = {
        'image': image,
        'camera': 'Cassini NAC',
        'instrument': 'coiss',
        'detector': 'NAC',
        'volume': 'COISS_2001',
        'observation': observation,
        'holdings_path': f'/h/COISS_2001/data/{image}_1_CALIB.IMG',
        'truth_ra_deg': 10.0,
        'truth_dec_deg': 20.0,
        'plate_scale_urad': 6.0,
        'axis_map': '-u,-v',
        'truth_source': 'star_fix',
        'n_stars': 20,
        'ring_edges': 0,
        'ring_annulus': False,
    }
    values.update(content)
    return Candidate(**values)


ONE_CELL = CellPlan(cells=(Cell('any', 2, 2, lambda c: True),), max_per_observation=None)


def placed(*observations: tuple[str, int]) -> list[Placed]:
    """Placed candidates, so many frames per observation, all in one cell.

    Parameters:
        observations: Each observation's name and frame count.
    """
    return [
        Placed(candidate(f'N{1000000000 + 10 * i + j}', name), 'any')
        for i, (name, count) in enumerate(observations)
        for j in range(count)
    ]


def test_image_key_drops_the_cassini_suffix() -> None:
    """A Cassini file name is known by its image number."""
    assert image_key('N1492068741_1_CALIB') == 'N1492068741'


def test_image_key_drops_the_lorri_suffix() -> None:
    """A LORRI image is known by its spacecraft clock."""
    assert image_key('lor_0019314691_0x630_sci') == 'lor_0019314691'


def test_image_key_keeps_the_galileo_name() -> None:
    """A Galileo name is not read as a shorter Voyager one."""
    assert image_key('C0059876545R') == 'C0059876545R'


def test_image_key_of_text_without_a_name_is_none() -> None:
    """Prose without an image name has no key."""
    assert image_key('no frame here') is None


def test_text_of_a_json_document_undoes_its_escapes(tmp_path: Path) -> None:
    """A frame at the start of a line in a JSON string is still found."""
    path = tmp_path / 'pr.json'
    path.write_text(json.dumps({'body': 'see\nN1492059380 and more'}))
    assert 'N1492059380' in text_of(path).split()


def test_text_of_a_json_lines_file_decodes_each_record(tmp_path: Path) -> None:
    """A frame at the start of a line in a JSON Lines string is still found."""
    path = tmp_path / 'pr.jsonl'
    path.write_text(json.dumps({'body': 'see\nN1492059380'}) + '\n')
    assert 'N1492059380' in text_of(path).split()


def test_list_files_skips_a_code_copy(tmp_path: Path) -> None:
    """A directory holding a checkout mentions frames without listing them."""
    (tmp_path / 'copy').mkdir()
    (tmp_path / 'copy' / 'pyproject.toml').write_text('')
    (tmp_path / 'copy' / 'notes.md').write_text('N1492059380')
    assert list_files(tmp_path) == []


def test_list_files_skips_a_results_tree(tmp_path: Path) -> None:
    """A run's results are not a list."""
    (tmp_path / 'results').mkdir()
    (tmp_path / 'results' / 'frames.txt').write_text('N1492059380')
    assert list_files(tmp_path) == []


def test_a_run_list_does_not_exclude(tmp_path: Path) -> None:
    """A list longer than the cap is a run's frame list."""
    (tmp_path / 'run.txt').write_text('N1000000001 N1000000002 N1000000003')
    assert scan_exclusions([], [tmp_path], max_list_names=2) == {}


def test_a_named_frame_excludes_whatever_the_text_length(tmp_path: Path) -> None:
    """Pull request text has no cap."""
    (tmp_path / 'pr.md').write_text('N1000000001 N1000000002 N1000000003')
    found = scan_exclusions([tmp_path], [], max_list_names=2)
    assert found['N1000000003'] == f'named:{tmp_path.name}/pr.md'


def test_place_takes_the_first_cell_that_matches() -> None:
    """A smeared frame with ring edges is a smear frame."""
    cell, _ = place(candidate('N1', 'O', smear_px=5.0, ring_edges=3), CELL_PLANS['Cassini NAC'])
    assert cell == 'smear'


def test_place_tags_every_cell_that_matches() -> None:
    """The tags keep the cells precedence did not choose."""
    _, tags = place(candidate('N1', 'O', smear_px=5.0, ring_edges=3), CELL_PLANS['Cassini NAC'])
    assert tags == ['smear', 'mixed', 'fine_ring_edges', 'stars_on_ring_texture']


def test_a_frame_matching_no_cell_is_unplaced() -> None:
    """A dense star field without rings is in no Cassini NAC cell."""
    cell, _ = place(candidate('N1', 'O'), CELL_PLANS['Cassini NAC'])
    assert cell is None


def test_a_listed_frame_excludes_its_observation() -> None:
    """Every frame of a listed frame's movie is tuned on."""
    frames = placed(('A', 2))
    mark_exclusions(frames, {'N1000000000': 'listed:x'}, observation_of={'N1000000000': 'A'})
    assert frames[1].excluded_by == 'observation of N1000000000 (listed:x)'


def test_an_excluded_frame_outside_the_candidates_excludes_its_observation() -> None:
    """A ring-navigated frame of the same movie still taints it."""
    frames = placed(('A', 1))
    mark_exclusions(frames, {'N1999999999': 'listed:x'}, observation_of={'N1999999999': 'A'})
    assert frames[0].excluded_by.startswith('observation of N1999999999')


def test_a_fit_frame_excludes_only_itself() -> None:
    """The rest of a fit frame's observation may still be held out."""
    frames = placed(('A', 2))
    frames[0].candidate.fit_frame = True
    mark_exclusions(frames, {}, observation_of={})
    assert [p.excluded_by for p in frames] == [FIT_FRAME, '']


def test_an_observation_is_never_on_two_sides() -> None:
    """Frames of one movie land together."""
    frames = placed(('A', 3), ('B', 3), ('C', 3), ('D', 3))
    draw_split(frames, ONE_CELL, seed=1)
    sides = {(p.candidate.observation, p.side) for p in frames if p.side}
    assert len(sides) == len({o for o, _ in sides})


def test_the_held_out_target_is_met() -> None:
    """With enough clean observations the held-out cell is full."""
    frames = placed(('A', 1), ('B', 1), ('C', 1), ('D', 1), ('E', 1), ('F', 1))
    draw_split(frames, ONE_CELL, seed=1)
    assert sum(p.side == HELD_OUT for p in frames) == 2


def test_an_excluded_observation_goes_to_tuning_only() -> None:
    """A tainted observation is never held out or reserved."""
    frames = placed(('A', 2))
    frames[0].excluded_by = 'listed:x'
    draw_split(frames, ONE_CELL, seed=1)
    assert {p.side for p in frames} == {TUNING}


def test_a_fit_frame_of_a_held_out_observation_is_left_unused() -> None:
    """The fit frame stays out while its observation is held out."""
    frames = placed(('A', 2))
    frames[0].excluded_by = FIT_FRAME
    draw_split(frames, ONE_CELL, seed=1)
    assert (frames[0].side, frames[1].side) == ('', HELD_OUT)


def test_the_draw_follows_the_seed() -> None:
    """The same seed draws the same split."""
    sides = []
    for _ in range(2):
        frames = placed(('A', 1), ('B', 1), ('C', 1), ('D', 1), ('E', 1), ('F', 1))
        draw_split(frames, ONE_CELL, seed=7)
        sides.append([p.side for p in frames])
    assert sides[0] == sides[1]


def test_burn_moves_the_observation_to_tuning() -> None:
    """A frame examined one by one takes its movie out of the held-out set."""
    frames = placed(('A', 2), ('B', 1))
    frames[0].side = frames[1].side = HELD_OUT
    frames[2].side = RESERVE
    burn(frames, [frames[0].candidate.image], seed=1, note='test')
    assert frames[1].side == TUNING


def test_burn_promotes_the_reserve() -> None:
    """The reserve replaces what the burn removed."""
    frames = placed(('A', 1), ('B', 1))
    frames[0].side, frames[1].side = HELD_OUT, RESERVE
    burn(frames, [frames[0].candidate.image], seed=1, note='test')
    assert frames[1].side == HELD_OUT


def test_burn_promotion_fills_every_cell_it_touches() -> None:
    """One promoted observation settles the deficits of both its cells."""
    frames = [
        Placed(candidate(f'N{1000000000 + i}', name), cell)
        for i, (name, cell) in enumerate(
            [('A', 'x'), ('A', 'y'), ('B', 'x'), ('B', 'y'), ('C', 'x'), ('C', 'y')]
        )
    ]
    frames[0].side = frames[1].side = HELD_OUT
    for p in frames[2:]:
        p.side = RESERVE
    burn(frames, [frames[0].candidate.image], seed=1, note='test')
    assert sum(p.side == HELD_OUT for p in frames) == 2


def test_names_in_text_lowers_a_lorri_key() -> None:
    """A LORRI name in a list matches a candidate's lower-case key."""
    assert names_in_text('LOR_0019314691 and N1492068741') == {'lor_0019314691', 'N1492068741'}


def test_burn_refuses_a_frame_not_held_out() -> None:
    """Only a held-out frame can be burned."""
    frames = placed(('A', 1))
    frames[0].side = TUNING
    with pytest.raises(ValueError, match='is not a held-out frame'):
        burn(frames, [frames[0].candidate.image], seed=1, note='test')


def test_parts_deal_the_frames_round_robin(tmp_path: Path) -> None:
    """Each worker's list holds every n-th frame's name."""
    frames = placed(('A', 3))
    for p in frames:
        p.side = HELD_OUT
    write_parts(frames, side=HELD_OUT, workers=2, out_dir=tmp_path)
    assert (tmp_path / 'coiss_part_1.txt').read_text() == f'{frames[1].candidate.image}\n'


def test_parts_refuse_a_nonpositive_worker_count(tmp_path: Path) -> None:
    """No lists would be written for zero workers."""
    with pytest.raises(ValueError, match='workers must be at least 1'):
        write_parts(placed(('A', 1)), side=HELD_OUT, workers=0, out_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_burn_adds_the_frame_to_the_exclusion_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A rebuild reads the exclusions, so a retired frame has to be in them."""
    frames = placed(('A', 1), ('B', 1))
    frames[0].side, frames[1].side = HELD_OUT, RESERVE
    write_frames(tmp_path / 'frames.csv', frames)
    exclusions = tmp_path / 'exclusions.csv'
    write_exclusions(exclusions, {})
    argv = ['x', 'burn', '--frames', str(tmp_path / 'frames.csv'), '--images']
    argv += [frames[0].candidate.image, '--seed', '1', '--note', 'why']
    monkeypatch.setattr(sys, 'argv', [*argv, '--exclusions', str(exclusions)])
    main()
    assert read_exclusions(exclusions) == {image_key(frames[0].candidate.image): 'burned: why'}


def test_burn_with_a_missing_exclusion_list_leaves_the_split_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The split stays retryable when the exclusion list cannot be read."""
    frames = placed(('A', 1), ('B', 1))
    frames[0].side, frames[1].side = HELD_OUT, RESERVE
    write_frames(tmp_path / 'frames.csv', frames)
    before = (tmp_path / 'frames.csv').read_text()
    argv = ['x', 'burn', '--frames', str(tmp_path / 'frames.csv'), '--images']
    argv += [frames[0].candidate.image, '--seed', '1', '--note', 'why']
    monkeypatch.setattr(sys, 'argv', [*argv, '--exclusions', str(tmp_path / 'none.csv')])
    with pytest.raises(FileNotFoundError):
        main()
    assert (tmp_path / 'frames.csv').read_text() == before


def test_a_lorri_frame_is_listed_by_its_clock_name() -> None:
    """The LORRI dataset takes the upper-case clock name."""
    lorri = candidate('lor_0019314691_0x630_sci', 'O', instrument='nhlorri')
    assert dataset_image_name(lorri) == 'LOR_0019314691'


def test_frames_survive_a_round_trip(tmp_path: Path) -> None:
    """What is written is read back unchanged."""
    frames = placed(('A', 1))
    frames[0].side, frames[0].tags = HELD_OUT, ['any', 'other']
    write_frames(tmp_path / 'f.csv', frames)
    assert read_frames(tmp_path / 'f.csv') == frames


def test_image_key_reads_an_upper_case_lorri_name_as_the_lower_case_key() -> None:
    """The LORRI dataset's own spelling names the same frame."""
    assert image_key('LOR_0019314691') == 'lor_0019314691'


def test_a_walk_that_cannot_list_a_directory_stops(tmp_path: Path) -> None:
    """A partial scan must not become an exclusion list."""
    with pytest.raises(OSError, match='No such file'):
        list_files(tmp_path / 'missing')


def test_a_named_frame_in_no_cell_still_excludes_its_observation() -> None:
    """An unplaced frame identifies the observation it taints."""
    unplaced = candidate('N1000000001', 'A')
    smeared = candidate('N1000000002', 'A', smear_px=5.0)
    chosen, _ = build([unplaced, smeared], {'N1000000001': 'listed:x'}, observation_of={}, seed=1)
    assert [p.excluded_by for p in chosen] == ['observation of N1000000001 (listed:x)']


def test_an_observation_keeps_one_side_across_cameras() -> None:
    """Another camera's draw of the same observation joins the side already taken."""
    claimed: dict[str, str] = {}
    draw_split(placed(('A', 1)), ONE_CELL, seed=1, claimed=claimed)
    for seed in range(5):
        again = placed(('A', 1), ('B', 1), ('C', 1), ('D', 1))
        draw_split(again, ONE_CELL, seed=seed, claimed=dict(claimed))
        side_of_a = next(p.side for p in again if p.candidate.observation == 'A')
        assert side_of_a in ('', claimed['A'])


def test_burn_changes_nothing_when_a_later_frame_is_not_held_out() -> None:
    """A bad target is found before any frame moves."""
    frames = placed(('A', 1), ('B', 1))
    frames[0].side, frames[1].side = HELD_OUT, TUNING
    images = [frames[0].candidate.image, frames[1].candidate.image]
    with pytest.raises(ValueError, match='is not a held-out frame'):
        burn(frames, images, seed=1, note='test')
    assert frames[0].side == HELD_OUT


def test_burn_takes_two_frames_of_one_observation_once() -> None:
    """The second frame of a movie already burned is not an error."""
    frames = placed(('A', 2))
    frames[0].side = frames[1].side = HELD_OUT
    changes = burn(frames, [p.candidate.image for p in frames], seed=1, note='test')
    assert sum('held_out -> tuning' in c for c in changes) == 2
