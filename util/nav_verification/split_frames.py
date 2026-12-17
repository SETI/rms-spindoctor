"""Place the benchmark's candidate frames in cells and split them into held-out and tuning.

The cross-mission navigation benchmark judges a change on frames it was not tuned on.  This
program takes the candidates ``benchmark_truth`` gathered, decides which may be held out,
places each in one cell of its camera's table by what is in view, and assigns whole
observations to the held-out set, its reserve, or the tuning set.  The result is a CSV file
committed beside this program, together with the exclusion list it used and a JSON file
recording the seed and every parameter.

Which frames may be held out
    A frame named in a frozen pull request or in the issues it addresses, or listed in a
    study, case, or adjudication list, has been looked at while a rule was tuned, and so has
    every frame of its observation.  These go to the tuning set only.  A frame that helped
    fit the star limits or the star photometry the navigator uses is a tuning frame as
    well, though the rest of its observation is not.  A list naming more than
    ``MAX_LIST_NAMES`` frames is a run's frame list, which names frames that a pass merely
    navigated, and does not count.

How a frame is placed
    By content alone, never by how any branch navigates it: each camera's cells are tested
    in a fixed order of precedence, the first that matches is the frame's cell, and every
    cell that matches is recorded as a tag.  ``CELL_PLANS`` holds the tables.

How the split is drawn
    Observations are visited in an order drawn from the seed.  An observation that may be
    held out goes to the first of held-out, reserve, and tuning that still needs frames of
    the cells it holds; any other goes to tuning if tuning needs them.  A fit frame of an
    observation drawn for held-out or reserve is left unused.  It contributes only
    as many frames as the side still needs, drawn from the seed, and never more than the
    camera's per-observation cap, so that no cell is one movie.  Frames of one observation
    are never on two sides.

The burn rule
    A held-out frame examined one by one is no longer held out.  ``burn`` moves its whole
    observation to tuning and promotes reserve observations of the same camera and cell to
    replace it.

Run after ``source /seti/newnav/setup.sh``, from the repository root::

    python util/nav_verification/split_frames.py exclusions --named FROZEN_TEXT_DIR \\
        --listed /data/fring-bundle-nav --output benchmark/benchmark_exclusions.csv
    python util/nav_verification/split_frames.py build --candidates bundle.csv voyager.csv \\
        --exclusions benchmark/benchmark_exclusions.csv --frames-tsv RUN/frames.tsv \\
        --output-dir util/nav_verification/benchmark
    python util/nav_verification/split_frames.py parts --frames benchmark/benchmark_frames.csv \\
        --workers 5 --out-dir RUN/logs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from util.nav_verification.benchmark_truth import (  # noqa: E402
    CANDIDATE_FIELDS,
    Candidate,
    read_candidates,
)

# The seed the committed split was drawn with.
DEFAULT_SEED = 1033

# The sides of the split.
HELD_OUT = 'held_out'
RESERVE = 'reserve'
TUNING = 'tuning'
SIDES = (HELD_OUT, RESERVE, TUNING)

# The reserve holds this fraction of each cell's held-out count, rounded up, to replace
# held-out frames the burn rule retires.
RESERVE_FRACTION = 0.15

# Split by observation: every frame of one observation lands on one side.  False splits
# frame by frame, treating each frame as its own observation.
SPLIT_BY_OBSERVATION = True

# A list file naming more frames than this is a run's frame list rather than a study, case,
# or adjudication list, and its frames do not count as tuned.  The F ring bundle's frames all
# appear in full-run lists, which a frame merely navigated in a full run is not tuned by.
MAX_LIST_NAMES = 20

# Exclude the whole observation of a named or listed frame, not just the frame.
EXCLUDE_WHOLE_OBSERVATION = True

# Star smear at or beyond this many pixels places a frame in a smear cell.
SMEAR_MIN_PX = 4.5

# A ring plane radial resolution coarser than this many km per pixel is a coarse ring.
COARSE_RING_KM_PX = 25.0

# A star field with at least this many catalog stars in view can navigate on its own, which
# with ring edges or a limb beside it makes a frame mixed; fewer is sparse.
FEASIBLE_STARS = 6

# A limb seen at this phase angle or higher, in degrees, is a high-phase limb.
HIGH_PHASE_DEG = 90.0

# Why a frame that helped fit the star limits or the star photometry may not be held out.
FIT_FRAME = 'fit frame: helped fit the star limits or star photometry'

# The file names a build writes into its output directory.
FRAMES_CSV = 'benchmark_frames.csv'
EXCLUSIONS_CSV = 'benchmark_exclusions.csv'
SPLIT_JSON = 'benchmark_split.json'

# Image names as they appear in lists, logs, and prose: Cassini ISS, Voyager ISS, Galileo
# SSI, and New Horizons LORRI.  The match is the frame's key, without version or suffix.
_IMAGE_KEY = re.compile(
    r'(?<![A-Za-z0-9])([NW]1\d{9}|C\d{10}R|C\d{7}|(?i:lor)_\d{10})(?!\d)',
)

# Files a study list can be in, and paths that hold copies of code, built documents, or a
# run's own results and logs rather than lists.
_LIST_SUFFIXES = frozenset({'.csv', '.tsv', '.txt', '.md', '.jsonl', '.json'})
_SKIPPED_PARTS = frozenset(
    {'results', 'logs', '.git', 'src', 'tests', 'docs', 'venv', '.venv', 'site-packages'}
)
_SKIPPED_PATTERN = re.compile(r'docs_build|sphinx_build|_build|_sources')


def _normalized_key(key: str) -> str:
    """A matched key in the spelling lists and candidates share.

    Parameters:
        key: A key as matched in text.

    Returns:
        The key, lower case for a LORRI frame and unchanged for every other frame.
    """
    return key.lower() if key[:3].lower() == 'lor' else key


def image_key(name: str) -> str | None:
    """The key a frame is known by in lists, without version or processing suffix.

    Parameters:
        name: An image name or file name.

    Returns:
        The key, for example ``N1492068741`` for ``N1492068741_1_CALIB``, or None when the
        text holds no image name.
    """
    match = _IMAGE_KEY.search(name)
    if not match:
        return None
    return _normalized_key(match.group(1))


# --------------------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """One cell of a camera's table.

    Parameters:
        name: The cell's name.
        held_out: How many held-out frames it should have.
        tuning: How many tuning frames it should have.
        test: Whether a candidate's content belongs in it.
    """

    name: str
    held_out: int
    tuning: int
    test: Callable[[Candidate], bool]


@dataclass(frozen=True)
class CellPlan:
    """A camera's cells, in order of precedence, and how many frames one observation gives.

    Parameters:
        cells: The cells; a frame's cell is the first whose test it passes.
        max_per_observation: The most frames one observation contributes to one cell, or
            None for no limit, which a camera with few frames needs.
    """

    cells: tuple[Cell, ...]
    max_per_observation: int | None


def _limbs(c: Candidate) -> list[str]:
    """The bodies with a limb in view.

    Parameters:
        c: The candidate.

    Returns:
        Their names.
    """
    return [b for b in c.limb_bodies.split(';') if b]


def _stars(c: Candidate) -> int:
    """How many catalog stars are in view.

    Parameters:
        c: The candidate.

    Returns:
        The count, zero when not measured.
    """
    return c.n_stars or 0


def _smeared(c: Candidate) -> bool:
    """Whether the stars smear far enough to place the frame in a smear cell.

    Parameters:
        c: The candidate.

    Returns:
        True at ``SMEAR_MIN_PX`` or beyond.
    """
    return (c.smear_px or 0.0) >= SMEAR_MIN_PX


def _ring_in_view(c: Candidate) -> bool:
    """Whether the ring model put any ring in view.

    Parameters:
        c: The candidate.

    Returns:
        True for a ring edge or an unresolved ring band.
    """
    return bool(c.ring_edges) or bool(c.ring_annulus)


def _coarse(c: Candidate) -> bool:
    """Whether the ring in view is coarser than ``COARSE_RING_KM_PX``.

    Parameters:
        c: The candidate.

    Returns:
        True for a coarse ring.
    """
    return _ring_in_view(c) and (c.ring_km_px or 0.0) > COARSE_RING_KM_PX


def _bodies(c: Candidate) -> bool:
    """Whether any body is in the field of view.

    Parameters:
        c: The candidate.

    Returns:
        True when one is.
    """
    return bool(c.bodies_in_fov) or bool(_limbs(c))


CELL_PLANS: dict[str, CellPlan] = {
    'Cassini NAC': CellPlan(
        cells=(
            Cell('smear', 50, 30, _smeared),
            Cell('saturn_limb', 40, 30, lambda c: 'SATURN' in _limbs(c)),
            Cell('coarse_ring', 40, 30, _coarse),
            Cell(
                'mixed',
                60,
                40,
                lambda c: _stars(c) >= FEASIBLE_STARS and (bool(c.ring_edges) or bool(_limbs(c))),
            ),
            Cell('fine_ring_edges', 60, 40, lambda c: bool(c.ring_edges)),
            Cell(
                'stars_on_ring_texture',
                40,
                30,
                lambda c: _stars(c) > 0 and (_ring_in_view(c) or c.ring_km_px is not None),
            ),
            Cell('sparse_stars', 60, 40, lambda c: 0 < _stars(c) < FEASIBLE_STARS),
        ),
        max_per_observation=None,
    ),
    'Cassini WAC': CellPlan(
        cells=(
            Cell('smear', 30, 20, _smeared),
            Cell(
                'high_phase_limb',
                40,
                30,
                lambda c: bool(_limbs(c)) and (c.limb_phase_deg or 0.0) >= HIGH_PHASE_DEG,
            ),
            Cell(
                'mixed',
                40,
                30,
                lambda c: _stars(c) >= FEASIBLE_STARS and (bool(c.ring_edges) or bool(_limbs(c))),
            ),
            Cell(
                'faint_stars_on_texture',
                50,
                30,
                lambda c: _stars(c) >= FEASIBLE_STARS and _ring_in_view(c),
            ),
            Cell('ring_annulus', 40, 30, lambda c: bool(c.ring_annulus)),
        ),
        max_per_observation=None,
    ),
    'Voyager': CellPlan(
        cells=(
            Cell('rings', 12, 9, lambda c: 'RING' in c.target.upper()),
            Cell('body_stars', 35, 24, _bodies),
            Cell('sky', 3, 1, lambda c: True),
        ),
        max_per_observation=None,
    ),
    'Galileo SSI': CellPlan(
        cells=(
            Cell('body', 5, 4, _bodies),
            Cell('sky_stars', 55, 34, lambda c: True),
        ),
        max_per_observation=None,
    ),
    'LORRI': CellPlan(
        cells=(
            Cell('body', 60, 40, _bodies),
            Cell('sky', 50, 30, lambda c: True),
        ),
        max_per_observation=None,
    ),
}


def place(candidate: Candidate, plan: CellPlan) -> tuple[str | None, list[str]]:
    """Place a candidate in its camera's table.

    Parameters:
        candidate: The candidate.
        plan: Its camera's cells.

    Returns:
        The first cell it belongs in, or None when it belongs in none, and every cell it
        belongs in, in order of precedence.
    """
    tags = [cell.name for cell in plan.cells if cell.test(candidate)]
    return (tags[0] if tags else None), tags


# --------------------------------------------------------------------------------------
# Exclusions
# --------------------------------------------------------------------------------------


def names_in_text(text: str) -> set[str]:
    """Every frame key a text mentions.

    Parameters:
        text: The text.

    Returns:
        The keys.
    """
    return {_normalized_key(m.group(1)) for m in _IMAGE_KEY.finditer(text)}


def _strings(value: Any) -> Iterable[str]:
    """Every string inside a decoded JSON value.

    Parameters:
        value: The value.

    Yields:
        Each string, keys included.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def text_of(path: Path) -> str:
    """The text a list file holds, with a JSON document's escapes undone.

    In JSON a frame named at the start of a line follows the two characters of an escaped
    newline, which would hide it from the name pattern, so a JSON document is decoded and
    its strings joined instead.  A JSON Lines file is decoded one line at a time.

    Parameters:
        path: The file.

    Returns:
        Its text.
    """
    text = path.read_text(errors='replace')
    if path.suffix == '.jsonl':
        strings: list[str] = []
        for line in text.splitlines():
            try:
                strings.extend(_strings(json.loads(line)))
            except json.JSONDecodeError:
                strings.append(line)
        return '\n'.join(strings)
    if path.suffix == '.json':
        try:
            return '\n'.join(_strings(json.loads(text)))
        except json.JSONDecodeError:
            return text
    return text


def _raise_walk_error(error: OSError) -> None:
    """Stop a directory walk at a directory that cannot be listed.

    Parameters:
        error: The error ``os.walk`` met.

    Raises:
        OSError: Always, so that no exclusion list is written from a partial scan.
    """
    raise error


def list_files(root: Path) -> list[Path]:
    """The files under a directory that can be study lists.

    Code copies (a directory holding ``pyproject.toml``), built documents, and a run's
    results and logs are left out, because they mention frames without listing them.

    Parameters:
        root: A file or a directory.

    Returns:
        The files, sorted.
    """
    if root.is_file():
        return [root]
    found: list[Path] = []
    for directory, subdirs, files in os.walk(root, onerror=_raise_walk_error):
        if 'pyproject.toml' in files:
            subdirs[:] = []
            continue
        subdirs[:] = [
            d for d in subdirs if d not in _SKIPPED_PARTS and not _SKIPPED_PATTERN.search(d)
        ]
        found.extend(Path(directory) / f for f in files if Path(f).suffix in _LIST_SUFFIXES)
    return sorted(found)


def scan_exclusions(
    named: Iterable[Path], listed: Iterable[Path], *, max_list_names: int = MAX_LIST_NAMES
) -> dict[str, str]:
    """Find every frame named in the frozen pull requests or listed in a study list.

    Parameters:
        named: Files or directories of pull request and issue text; every frame they
            mention counts.
        listed: Files or directories of study, case, and adjudication lists; a file naming
            more than ``max_list_names`` frames is a run's list and does not count.
        max_list_names: The largest list that counts.

    Returns:
        Each excluded frame key and the first file that put it there, as ``named:`` or
        ``listed:`` followed by the path from the directory holding the root it was found
        under, so that the record does not depend on where the roots were mounted.
    """
    found: dict[str, str] = {}
    for kind, roots, cap in (('named', named, None), ('listed', listed, max_list_names)):
        for root in roots:
            base = Path(root).parent
            for path in list_files(Path(root)):
                keys = names_in_text(text_of(path))
                if cap is not None and len(keys) > cap:
                    continue
                for key in sorted(keys):
                    found.setdefault(key, f'{kind}:{path.relative_to(base)}')
    return found


def write_exclusions(path: Path, found: dict[str, str]) -> None:
    """Write an exclusion list.

    Parameters:
        path: The CSV file.
        found: Each frame key and why it is excluded.
    """
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image_key', 'source'))
        for key in sorted(found):
            writer.writerow((key, found[key]))


def read_exclusions(path: Path) -> dict[str, str]:
    """Read an exclusion list.

    Parameters:
        path: The CSV file.

    Returns:
        Each frame key and why it is excluded.
    """
    with path.open(newline='') as stream:
        return {row['image_key']: row['source'] for row in csv.DictReader(stream)}


# --------------------------------------------------------------------------------------
# The split
# --------------------------------------------------------------------------------------


@dataclass
class Placed:
    """A candidate with its cell, its eligibility, and its side.

    Parameters:
        candidate: The candidate.
        cell: Its cell.
        tags: Every cell it belongs in.
        excluded_by: Why it may not be held out, or empty when it may.
        side: The side it was drawn for, or empty when it was not drawn.
        note: What has happened to it since the split, such as a burn.
    """

    candidate: Candidate
    cell: str
    tags: list[str] = field(default_factory=list)
    excluded_by: str = ''
    side: str = ''
    note: str = ''


FRAME_FIELDS = (*CANDIDATE_FIELDS, 'cell', 'tags', 'excluded_by', 'side', 'note')


def mark_exclusions(
    placed: list[Placed],
    exclusions: dict[str, str],
    *,
    observation_of: dict[str, str],
    whole_observation: bool = EXCLUDE_WHOLE_OBSERVATION,
) -> None:
    """Record on each candidate why it may not be held out.

    A named or listed frame excludes its whole observation.  A fit frame excludes only
    itself: fit frames were drawn frame by frame, so nearly every observation holds some,
    and the rest of its observation may still be held out without it.

    Parameters:
        placed: The placed candidates, changed in place.
        exclusions: The excluded frame keys and their sources.
        observation_of: The observation of every frame key known, candidate or not, so
            that an excluded frame that is not a candidate still excludes its observation.
        whole_observation: Whether a named or listed frame excludes its observation.
    """
    tainted: dict[str, str] = {}
    if whole_observation:
        for key, source in sorted(exclusions.items()):
            observation = observation_of.get(key)
            if observation is not None:
                tainted.setdefault(observation, f'observation of {key} ({source})')
    for p in placed:
        key = image_key(p.candidate.image) or p.candidate.image
        if key in exclusions:
            p.excluded_by = exclusions[key]
        elif p.candidate.observation in tainted:
            p.excluded_by = tainted[p.candidate.observation]
        elif p.candidate.fit_frame:
            p.excluded_by = FIT_FRAME


def observation_excluded(group: list[Placed]) -> bool:
    """Whether an observation must go wholly to tuning.

    Parameters:
        group: The observation's placed candidates.

    Returns:
        True when any of them is excluded for a reason other than being a fit frame.
    """
    return any(p.excluded_by and p.excluded_by != FIT_FRAME for p in group)


def targets(
    plan: CellPlan, *, reserve_fraction: float = RESERVE_FRACTION
) -> dict[str, Counter[str]]:
    """How many frames each side of each cell should have.

    Parameters:
        plan: The camera's cells.
        reserve_fraction: The reserve's share of the held-out count.

    Returns:
        Per side, the count per cell.
    """
    return {
        HELD_OUT: Counter({c.name: c.held_out for c in plan.cells}),
        RESERVE: Counter({c.name: math.ceil(c.held_out * reserve_fraction) for c in plan.cells}),
        TUNING: Counter({c.name: c.tuning for c in plan.cells}),
    }


def draw_split(
    placed: list[Placed],
    plan: CellPlan,
    *,
    seed: int,
    reserve_fraction: float = RESERVE_FRACTION,
    by_observation: bool = SPLIT_BY_OBSERVATION,
    claimed: dict[str, str] | None = None,
) -> dict[str, Counter[str]]:
    """Draw one camera's split, setting ``side`` on the frames drawn.

    Parameters:
        placed: The camera's placed candidates, changed in place.
        plan: The camera's cells.
        seed: The seed of the draw.
        reserve_fraction: The reserve's share of the held-out count.
        by_observation: Whether frames of one observation stay together.
        claimed: The side each observation already went to in another camera's draw, which an
            observation of this camera joins; changed in place with the sides drawn here.

    Returns:
        Per side, how many frames each cell still lacks.
    """
    rng = random.Random(seed)
    need = targets(plan, reserve_fraction=reserve_fraction)
    groups: dict[str, list[Placed]] = defaultdict(list)
    for p in sorted(placed, key=lambda p: p.candidate.image):
        groups[p.candidate.observation if by_observation else p.candidate.image].append(p)
    order = sorted(groups)
    rng.shuffle(order)
    for name in order:
        group = groups[name]
        rng.shuffle(group)
        sides = (TUNING,) if observation_excluded(group) else SIDES
        if claimed is not None and by_observation and name and name in claimed:
            sides = (claimed[name],)
        for side in sides:
            by_cell: dict[str, list[Placed]] = defaultdict(list)
            for p in group:
                if side != TUNING and p.excluded_by:
                    continue
                cap = plan.max_per_observation
                if cap is None or len(by_cell[p.cell]) < cap:
                    by_cell[p.cell].append(p)
            if any(need[side][cell] > 0 for cell in by_cell):
                break
        else:
            continue
        if claimed is not None and by_observation and name:
            claimed[name] = side
        for cell, members in by_cell.items():
            take = min(len(members), need[side][cell])
            for p in members[:take]:
                p.side = side
            need[side][cell] -= take
    return {side: +need[side] for side in SIDES}


def build(
    candidates: list[Candidate],
    exclusions: dict[str, str],
    *,
    observation_of: dict[str, str],
    seed: int = DEFAULT_SEED,
) -> tuple[list[Placed], dict[str, Any]]:
    """Place, mark, and split every candidate.

    Parameters:
        candidates: The candidates.
        exclusions: The excluded frame keys and their sources.
        observation_of: The observation of every frame key known.
        seed: The seed of the draw.

    Returns:
        The frames drawn for a side, sorted by camera, side, cell, and image, and a summary
        of the counts and shortfalls per camera.
    """
    placed: list[Placed] = []
    unplaced: Counter[str] = Counter()
    for candidate in candidates:
        cell, tags = place(candidate, CELL_PLANS[candidate.camera])
        if cell is None:
            unplaced[candidate.camera] += 1
            continue
        placed.append(Placed(candidate, cell, tags))
    known = dict(observation_of)
    for candidate in candidates:
        known.setdefault(image_key(candidate.image) or candidate.image, candidate.observation)
    mark_exclusions(placed, exclusions, observation_of=known)
    summary: dict[str, Any] = {}
    claimed: dict[str, str] = {}
    for offset, (camera, plan) in enumerate(sorted(CELL_PLANS.items())):
        members = [p for p in placed if p.candidate.camera == camera]
        short = draw_split(members, plan, seed=seed + offset, claimed=claimed)
        drawn = Counter((p.side, p.cell) for p in members if p.side)
        summary[camera] = {
            'candidates': len(members) + unplaced[camera],
            'unplaced': unplaced[camera],
            'may_be_held_out': sum(1 for p in members if not p.excluded_by),
            'observations': len({p.candidate.observation for p in members}),
            'drawn': {side: {c.name: drawn[(side, c.name)] for c in plan.cells} for side in SIDES},
            'short': {side: dict(short[side]) for side in SIDES},
        }
    side_order = {side: i for i, side in enumerate(SIDES)}
    chosen = sorted(
        (p for p in placed if p.side),
        key=lambda p: (p.candidate.camera, side_order[p.side], p.cell, p.candidate.image),
    )
    return chosen, summary


def write_frames(path: Path, frames: Iterable[Placed]) -> None:
    """Write the split.

    Parameters:
        path: The CSV file.
        frames: The frames drawn.
    """
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        for p in frames:
            row = {k: '' if v is None else v for k, v in asdict(p.candidate).items()}
            row.update(
                cell=p.cell,
                tags=';'.join(p.tags),
                excluded_by=p.excluded_by,
                side=p.side,
                note=p.note,
            )
            writer.writerow(row)


def read_frames(path: Path) -> list[Placed]:
    """Read a split written by ``write_frames``.

    Parameters:
        path: The CSV file.

    Returns:
        The frames, in file order.
    """
    candidates = read_candidates(path)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return [
        Placed(
            candidate,
            row['cell'],
            [t for t in row['tags'].split(';') if t],
            row['excluded_by'],
            row['side'],
            row['note'],
        )
        for candidate, row in zip(candidates, rows, strict=True)
    ]


def burn(frames: list[Placed], images: Iterable[str], *, seed: int, note: str) -> list[str]:
    """Retire held-out frames that were examined one by one, and replace them from the reserve.

    The whole observation of each named frame moves to tuning.  For every frame that moved,
    reserve observations of the same camera holding that cell are promoted, whole, in an
    order drawn from the seed, until the cell has as many held-out frames as before.

    Parameters:
        frames: The split, changed in place.
        images: The held-out frames examined.
        seed: The seed of the draw of replacements.
        note: What to record on every frame that moves, such as the date and the reason.

    Returns:
        One line per change made.

    Raises:
        ValueError: If a named frame is not held out.
    """
    rng = random.Random(seed)
    by_image = {p.candidate.image: p for p in frames}
    targets: dict[str, Placed] = {}
    for image in images:
        target = by_image.get(image)
        if target is None or target.side != HELD_OUT:
            raise ValueError(f'{image} is not a held-out frame of this split')
        targets.setdefault(target.candidate.observation, target)
    changes = []
    lost: Counter[tuple[str, str]] = Counter()
    for target in targets.values():
        for p in frames:
            if p.candidate.observation == target.candidate.observation and p.side == HELD_OUT:
                p.side, p.note = TUNING, f'burned: {note}'
                lost[(p.candidate.camera, p.cell)] += 1
                changes.append(f'{p.candidate.image} held_out -> tuning')
    for camera, cell in sorted(lost):
        reserve = sorted(
            {
                p.candidate.observation
                for p in frames
                if p.side == RESERVE and p.candidate.camera == camera and p.cell == cell
            }
        )
        rng.shuffle(reserve)
        while lost[(camera, cell)] > 0 and reserve:
            observation = reserve.pop()
            for p in frames:
                if p.candidate.observation == observation and p.side == RESERVE:
                    p.side, p.note = HELD_OUT, f'promoted from the reserve: {note}'
                    changes.append(f'{p.candidate.image} reserve -> held_out')
                    if lost[(p.candidate.camera, p.cell)] > 0:
                        lost[(p.candidate.camera, p.cell)] -= 1
        if lost[(camera, cell)] > 0:
            changes.append(
                f'{camera} {cell}: the reserve is empty, {lost[(camera, cell)]} frames short'
            )
    return changes


def dataset_image_name(candidate: Candidate) -> str:
    """The name ``sd_offset --image-file-list`` selects a candidate's frame by.

    Parameters:
        candidate: The candidate.

    Returns:
        The name: a LORRI frame by its upper-case clock name, every other frame by the name
        it was gathered under.
    """
    if candidate.instrument == 'nhlorri':
        return (image_key(candidate.image) or candidate.image).upper()
    return candidate.image


def write_parts(frames: list[Placed], *, side: str, workers: int, out_dir: Path) -> dict[str, int]:
    """Write the per-worker image lists a batch run of one side reads.

    Each instrument's frames are dealt round-robin into ``workers`` lists:
    ``<instrument>_part_<i>.txt`` holds the name the dataset selects each frame by, one per
    line, and
    ``<instrument>_vols_<i>.txt`` the volumes they are in, joined by commas, which is what
    ``sd_offset --image-file-list`` and ``--volumes`` take.

    Parameters:
        frames: The split.
        side: The side to run.
        workers: How many lists per instrument.
        out_dir: Where to write them.

    Returns:
        How many frames each instrument has on that side.

    Raises:
        ValueError: If ``workers`` is less than 1.
    """
    if workers < 1:
        raise ValueError(f'workers must be at least 1, not {workers}')
    by_instrument: dict[str, list[Placed]] = defaultdict(list)
    for p in frames:
        if p.side == side:
            by_instrument[p.candidate.instrument].append(p)
    out_dir.mkdir(parents=True, exist_ok=True)
    for instrument, members in sorted(by_instrument.items()):
        for i in range(workers):
            part = members[i::workers]
            (out_dir / f'{instrument}_part_{i}.txt').write_text(
                ''.join(f'{dataset_image_name(p.candidate)}\n' for p in part)
            )
            (out_dir / f'{instrument}_vols_{i}.txt').write_text(
                ','.join(sorted({p.candidate.volume for p in part}))
            )
    return {k: len(v) for k, v in sorted(by_instrument.items())}


def observations_from_frames_tsv(path: Path) -> dict[str, str]:
    """The observation of every frame of a run's ``frames.tsv``.

    Parameters:
        path: The file, with ``image`` and ``observation`` columns.

    Returns:
        Each frame key and its observation, in upper case as the candidates have it.
    """
    with path.open(newline='') as stream:
        return {
            row['image']: row['observation'].upper()
            for row in csv.DictReader(stream, delimiter='\t')
        }


def parameters() -> dict[str, Any]:
    """Every parameter a build reads, for the record it writes.

    Returns:
        The parameters by name.
    """
    return {
        'reserve_fraction': RESERVE_FRACTION,
        'split_by_observation': SPLIT_BY_OBSERVATION,
        'max_list_names': MAX_LIST_NAMES,
        'exclude_whole_observation': EXCLUDE_WHOLE_OBSERVATION,
        'smear_min_px': SMEAR_MIN_PX,
        'coarse_ring_km_px': COARSE_RING_KM_PX,
        'feasible_stars': FEASIBLE_STARS,
        'high_phase_deg': HIGH_PHASE_DEG,
        'cells': {
            camera: {
                'order': [c.name for c in plan.cells],
                'held_out': {c.name: c.held_out for c in plan.cells},
                'tuning': {c.name: c.tuning for c in plan.cells},
                'max_per_observation': plan.max_per_observation,
            }
            for camera, plan in sorted(CELL_PLANS.items())
        },
    }


def main() -> None:
    """Scan exclusions, build the split, write run lists, or burn frames."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)

    scan = sub.add_parser('exclusions', help='find the frames that may not be held out')
    scan.add_argument('--named', type=Path, nargs='*', default=[], help='PR and issue text')
    scan.add_argument('--listed', type=Path, nargs='*', default=[], help='study list roots')
    scan.add_argument('--max-list-names', type=int, default=MAX_LIST_NAMES)
    scan.add_argument('--output', type=Path, required=True)

    make = sub.add_parser('build', help='place and split the candidates')
    make.add_argument('--candidates', type=Path, nargs='+', required=True)
    make.add_argument('--exclusions', type=Path, required=True)
    make.add_argument('--frames-tsv', type=Path, nargs='*', default=[], help='observation maps')
    make.add_argument('--seed', type=int, default=DEFAULT_SEED)
    make.add_argument('--output-dir', type=Path, required=True)
    make.add_argument(
        '--provenance', nargs='*', default=[], help='where each candidates file came from'
    )

    parts = sub.add_parser('parts', help='write the per-worker lists of a batch run')
    parts.add_argument('--frames', type=Path, required=True)
    parts.add_argument('--side', choices=SIDES, default=HELD_OUT)
    parts.add_argument('--workers', type=int, required=True)
    parts.add_argument('--out-dir', type=Path, required=True)

    retire = sub.add_parser('burn', help='retire examined held-out frames')
    retire.add_argument('--frames', type=Path, required=True)
    retire.add_argument('--images', nargs='+', required=True)
    retire.add_argument('--seed', type=int, required=True)
    retire.add_argument('--note', required=True, help='the date and the reason')
    retire.add_argument(
        '--exclusions',
        type=Path,
        default=None,
        help='the exclusion list a rebuild reads; the retired frames are added to it so that a '
        'rebuild keeps their observations out of the held-out set',
    )
    args = parser.parse_args()

    if args.command == 'exclusions':
        found = scan_exclusions(args.named, args.listed, max_list_names=args.max_list_names)
        write_exclusions(args.output, found)
        print(f'{len(found)} frames excluded, written to {args.output}')
    elif args.command == 'build':
        observation_of: dict[str, str] = {}
        for path in args.frames_tsv:
            observation_of.update(observations_from_frames_tsv(path))
        candidates = [c for path in args.candidates for c in read_candidates(path)]
        chosen, summary = build(
            candidates,
            read_exclusions(args.exclusions),
            observation_of=observation_of,
            seed=args.seed,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_frames(args.output_dir / FRAMES_CSV, chosen)
        record = {
            'seed': args.seed,
            'candidates': [str(p) for p in args.candidates],
            'provenance': args.provenance,
            'exclusions': str(args.exclusions),
            'frames_tsv': [str(p) for p in args.frames_tsv],
            'parameters': parameters(),
            'cameras': summary,
        }
        (args.output_dir / SPLIT_JSON).write_text(json.dumps(record, indent=1) + '\n')
        print(json.dumps(summary, indent=1))
    elif args.command == 'parts':
        counts = write_parts(
            read_frames(args.frames), side=args.side, workers=args.workers, out_dir=args.out_dir
        )
        print(json.dumps(counts))
    else:
        frames = read_frames(args.frames)
        excluded = read_exclusions(args.exclusions) if args.exclusions is not None else None
        for line in burn(frames, args.images, seed=args.seed, note=args.note):
            print(line)
        write_frames(args.frames, frames)
        if excluded is not None:
            for image in args.images:
                excluded.setdefault(image_key(image) or image, f'burned: {args.note}')
            write_exclusions(args.exclusions, excluded)


if __name__ == '__main__':
    main()
