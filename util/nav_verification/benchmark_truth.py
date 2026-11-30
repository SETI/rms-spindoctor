"""Gather the benchmark's candidate frames: where each truly pointed, and what it shows.

The cross-mission navigation benchmark scores a run against pointing that none of the
techniques under test produced.  Two sources supply it, both fixed on catalog stars:

- The Cassini F ring bundle's frames that the bundle navigated on stars.  The bundle quotes
  each frame's C-matrix, and ``bundle_cassini_fring`` reads it in the frame the standard
  kernels define, restoring the old wide angle frame offset where it applies.
- Multi-star pointing fixes from the star photometry measurements in
  ``util/star_photometry``: one JSON-lines record per frame, holding the offset from the
  SPICE pointing at which the catalog stars sit on the image.  An accepted fix is turned into
  an attitude through the navigator's own offset-to-attitude conversion, which needs the
  frame's SPICE kernels and its file in the holdings.

Either way the truth is written as an absolute boresight (right ascension and declination in
J2000), never as an offset, so it means the same thing whatever kernels a later run
furnishes.

Beside the truth each candidate carries what is in its field of view, which is what places
it in a benchmark cell: how many stars, which ring edges at what radial resolution, how far
the stars smear, and which bodies show a limb.  For the bundle frames that comes from the
model inventory and image logs of an earlier full run of every bundle frame; for the star
fixes, from the observation's own body inventory.  None of it depends on whether a technique
found the right answer.

Run after ``source /seti/newnav/setup.sh``, from the repository root::

    python util/nav_verification/benchmark_truth.py bundle \\
        --run-root /data/fring-bundle-nav/full_2026-10-27 --output bundle.csv
    python util/nav_verification/benchmark_truth.py star-fixes --instrument vgiss \\
        --records /data/star-limits-130/voyager.jsonl --output voyager.csv --workers 4

The star-fix step reads every frame from the holdings, so keep ``--workers`` at 4 or fewer.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))

import numpy as np  # noqa: E402
import oops  # noqa: E402
from filecache import FCPath  # noqa: E402
from util.nav_verification.boresight import (  # noqa: E402
    boresight_from_cmatrix,
    offset_in_camera_px,
)
from util.nav_verification.bundle_cassini_fring import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    plate_scale_urad,
    read_bundle_pointing,
    suppl_path,
)
from util.star_photometry.star_limit_fit import is_held_out  # noqa: E402

from spindoctor.nav_model.nav_model_body import bodies_in_extfov  # noqa: E402
from spindoctor.obs import ObsSnapshotInst, inst_name_to_obs_class  # noqa: E402
from spindoctor.support.cmatrix import compute_pointing  # noqa: E402

# The truth sources a candidate can come from.
TRUTH_FRING_BUNDLE = 'fring_bundle_stars'
TRUTH_STAR_FIX = 'star_fix'

# The bundle's own label for a frame it navigated on catalog stars.  Its other labels
# (ring and satellite models, manual) are not truth.
BUNDLE_STARS_LABEL = 'Stars'

# The benchmark camera of each instrument and detector.  Voyager's two cameras share a cell
# table because its fixes are too few to split by camera.
CAMERAS = {
    ('coiss', 'NAC'): 'Cassini NAC',
    ('coiss', 'WAC'): 'Cassini WAC',
    ('vgiss', 'NAC'): 'Voyager',
    ('vgiss', 'WAC'): 'Voyager',
    ('gossi', 'SSI'): 'Galileo SSI',
    ('nhlorri', 'LORRI'): 'LORRI',
}

# How the camera axes that ``offset_in_camera_px`` resolves onto relate to a navigated
# ``(dv, du)`` offset on every Cassini ISS frame: moving the answer by ``du`` moves the truth
# by ``-du`` along the camera's first axis, and ``dv`` moves it by ``-dv`` along the second.
# Measured on the 2026-10-27 full F ring run as a least-squares fit over every answered
# frame, which came out as this signed permutation to within 0.02 percent.  The star-fix
# frames measure their own map from the observation instead of using a constant.
CASSINI_AXIS_MAP = '-u,-v'

# Two consecutive star-fix frames of one camera and target belong to one observation unless
# this many seconds separate them.  The star-fix records carry no observation identifier,
# and frames of one movie are near-duplicates that must land on one side of the split.
OBSERVATION_GAP_S = 3600.0

# An axis map entry must be within this fraction of one pixel per pixel, or the observation's
# plate scale and its frame disagree and the frame is refused.
AXIS_MAP_TOLERANCE = 0.05

# A star counts as in view when it can be seen: on a bundle frame, when the star model's
# predicted-signal reliability for it is at least this (the model's full reliability); on a
# star-fix frame, when the star photometry measurement detected it in the image.
STAR_DETECTABLE_RELIABILITY = 1.0

# A body in view at least this many pixels across shows a limb; a smaller one is a blob.
LIMB_MIN_PX = 10.0

_SMEAR = re.compile(r'\|smear\| = ([-\d.]+)')
_RING = re.compile(r'Planet = (\w+), surviving features = \d+, km/px radial = ([-\d.]+)')
_BODY_MODEL = re.compile(r'CREATE BODY MODEL FOR: (\S+)')
_PHASE = re.compile(r'phase = ([-\d.]+) deg')


@dataclass
class Candidate:
    """One frame the benchmark may use, with its truth and its content.

    Parameters:
        image: The name the dataset selects the image by.
        camera: The benchmark camera, which chooses the cell table.
        instrument: The instrument name, which is also the dataset ``sd_offset`` reads.
        detector: The camera of the instrument that took the frame.
        volume: The holdings volume the frame is in.
        observation: The observation the frame belongs to; frames of one observation
            always land on the same side of the split.
        holdings_path: The frame's file in the holdings.
        truth_ra_deg: Right ascension of the true boresight, J2000, degrees.
        truth_dec_deg: Declination of the true boresight, J2000, degrees.
        plate_scale_urad: Microradians per pixel of this frame, summing included.
        axis_map: How the camera axes relate to a navigated offset, as two signed image
            axes: ``'-u,-v'`` means the camera's first axis runs along ``-u`` and its
            second along ``-v``.
        truth_source: Where the truth came from.
        truth_spread_px: The scatter of the stars about the fix, or None when the source
            does not say.
        truth_stars: How many stars agreed on the fix, or None likewise.
        fit_frame: Whether the frame helped fit the star limits or star photometry the
            navigator now uses, which makes it a tuning frame.
        target: The target the label names.
        midtime_et: The exposure midtime, or None when it was not read.
        n_stars: How many catalog stars are in view, or None when not measured.
        ring_edges: How many ring edges the ring model put in view.
        ring_annulus: Whether the ring model put an unresolved ring band in view.
        ring_km_px: The ring plane's radial resolution, km per pixel, or None without one.
        smear_px: How far a star smears during the exposure, pixels, or None.
        limb_bodies: The bodies with a limb or terminator in view, joined by ``;``.
        limb_phase_deg: The largest phase angle of those bodies, or None without one.
        bodies_in_fov: Every body in the field of view, joined by ``;``.
    """

    image: str
    camera: str
    instrument: str
    detector: str
    volume: str
    observation: str
    holdings_path: str
    truth_ra_deg: float
    truth_dec_deg: float
    plate_scale_urad: float
    axis_map: str
    truth_source: str
    truth_spread_px: float | None = None
    truth_stars: int | None = None
    fit_frame: bool = False
    target: str = ''
    midtime_et: float | None = None
    n_stars: int | None = None
    ring_edges: int | None = None
    ring_annulus: bool | None = None
    ring_km_px: float | None = None
    smear_px: float | None = None
    limb_bodies: str = ''
    limb_phase_deg: float | None = None
    bodies_in_fov: str = ''


CANDIDATE_FIELDS = tuple(f.name for f in fields(Candidate))


def ra_dec_from_vector(vector: np.ndarray) -> tuple[float, float]:
    """The right ascension and declination of a J2000 direction.

    Parameters:
        vector: The direction, of any length.

    Returns:
        Right ascension in [0, 360) and declination, both in degrees.
    """
    x, y, z = (float(c) for c in np.asarray(vector, dtype=float) / np.linalg.norm(vector))
    return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.atan2(z, math.hypot(x, y)))


def axis_map_from_matrix(matrix: np.ndarray, *, tolerance: float = AXIS_MAP_TOLERANCE) -> str:
    """Name the signed permutation a measured offset-to-camera matrix is.

    Parameters:
        matrix: Two rows (camera first and second axis) by two columns (``dv`` then
            ``du``): how far the truth moves along each camera axis per pixel of offset.
        tolerance: How far an entry may be from 0 or 1 in size.

    Returns:
        The map, for example ``'-u,-v'``.

    Raises:
        ValueError: If the matrix is not a signed permutation within the tolerance.
    """
    names = ('v', 'u')
    out = []
    for row in np.asarray(matrix, dtype=float):
        big = int(np.argmax(np.abs(row)))
        if abs(abs(row[big]) - 1.0) > tolerance or abs(row[1 - big]) > tolerance:
            raise ValueError(f'not a signed permutation of the image axes: {matrix.tolist()}')
        out.append(('-' if row[big] < 0 else '') + names[big])
    if out[0][-1] == out[1][-1]:
        raise ValueError(f'both camera axes follow one image axis: {matrix.tolist()}')
    return ','.join(out)


def write_candidates(path: Path, candidates: Iterable[Candidate]) -> int:
    """Write candidates to a CSV file.

    Parameters:
        path: The file to write.
        candidates: The candidates.

    Returns:
        How many were written.
    """
    count = 0
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({k: '' if v is None else v for k, v in asdict(candidate).items()})
            count += 1
    return count


def _optional(kind: type, text: str) -> Any:
    """Read a CSV cell that may be empty.

    Parameters:
        kind: The type to read it as.
        text: The cell.

    Returns:
        The value, or None for an empty cell.
    """
    if text == '':
        return None
    if kind is bool:
        return text == 'True'
    return kind(text)


def read_candidates(path: Path) -> list[Candidate]:
    """Read candidates written by ``write_candidates``.

    Parameters:
        path: The CSV file.

    Returns:
        The candidates, in file order.
    """
    kinds = {
        'truth_ra_deg': float,
        'truth_dec_deg': float,
        'plate_scale_urad': float,
        'truth_spread_px': float,
        'truth_stars': int,
        'fit_frame': bool,
        'midtime_et': float,
        'n_stars': int,
        'ring_edges': int,
        'ring_annulus': bool,
        'ring_km_px': float,
        'smear_px': float,
        'limb_phase_deg': float,
    }
    out = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            values: dict[str, Any] = {}
            for name in CANDIDATE_FIELDS:
                text = row[name]
                values[name] = _optional(kinds[name], text) if name in kinds else text
            if values['fit_frame'] is None:
                values['fit_frame'] = False
            out.append(Candidate(**values))
    return out


# --------------------------------------------------------------------------------------
# The F ring bundle's star-navigated frames
# --------------------------------------------------------------------------------------


def content_from_log(lines: Iterable[str]) -> dict[str, Any]:
    """Read a frame's star smear, ring resolution and body phases from its image log.

    Parameters:
        lines: The log's lines.

    Returns:
        ``smear_px`` and ``ring_km_px`` (None when the log has no such line) and
        ``phase_by_body``, the phase angle of every body the log built a model for.
    """
    smear = ring = None
    phases: dict[str, float] = {}
    body = None
    for line in lines:
        if smear is None and (m := _SMEAR.search(line)):
            smear = float(m.group(1))
        if ring is None and (m := _RING.search(line)):
            ring = float(m.group(2))
        if m := _BODY_MODEL.search(line):
            body = m.group(1)
        elif body is not None and body not in phases and (m := _PHASE.search(line)):
            phases[body] = float(m.group(1))
    return {'smear_px': smear, 'ring_km_px': ring, 'phase_by_body': phases}


def content_from_inventory(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    """Count what a record's model inventory put in view.

    Parameters:
        inventory: The record's ``feature_inventory``.

    Returns:
        ``n_stars`` (the stars the model expects to detect), ``ring_edges``,
        ``ring_annulus`` and ``limb_bodies`` (sorted names of
        the bodies with a limb or terminator arc).
    """
    kinds = [f['feature_type'] for f in inventory]
    limbs = sorted(
        {
            f['feature_id'].split(':')[1]
            for f in inventory
            if f['feature_type'] in ('LIMB_ARC', 'TERMINATOR_ARC')
        }
    )
    return {
        'n_stars': sum(
            1
            for f in inventory
            if f['feature_type'] == 'STAR'
            and (f.get('reliability_reasons') or {}).get('predicted_snr', 0.0)
            >= STAR_DETECTABLE_RELIABILITY
        ),
        'ring_edges': kinds.count('RING_EDGE'),
        'ring_annulus': 'RING_ANNULUS' in kinds,
        'limb_bodies': limbs,
    }


def _bundle_candidate(row: dict[str, str], run_root: Path, bundle_dir: Any) -> Candidate | None:
    """Build one bundle frame's candidate, or None when the frame cannot be one.

    Parameters:
        row: The frame's row of the run's ``frames.tsv``.
        run_root: The run directory.
        bundle_dir: The bundle collection.

    Returns:
        The candidate, or None when the bundle holds no supplementary file or no answer at
        full precision for the frame, or the run left no record of it.
    """
    path = suppl_path(row['image'], observation_id=row['observation'], bundle_dir=bundle_dir)
    try:
        pointing = read_bundle_pointing(path)
    except FileNotFoundError:
        return None
    if pointing is None or not pointing.from_cmatrix:
        return None
    relative = row['holdings_path'].split('/calibrated/')[1].split('/', 1)[1]
    stem = relative.removesuffix('.IMG')
    metadata = run_root / 'results' / f'{stem}_metadata.json'
    if not metadata.exists():
        return None
    record = json.loads(metadata.read_text())
    observation = record['observation']
    logs = sorted((run_root / 'results' / 'logs' / 'nav').glob(f'{stem}_*.log'))
    from_log = content_from_log(logs[-1].read_text().splitlines()) if logs else {}
    navigation = record.get('navigation_result') or {}
    content = content_from_inventory(navigation.get('feature_inventory') or [])
    phases = [from_log.get('phase_by_body', {}).get(b) for b in content['limb_bodies']]
    known = [p for p in phases if p is not None]
    ra, dec = ra_dec_from_vector(pointing.boresight)
    camera = row['camera']
    return Candidate(
        image=row['image'],
        camera=CAMERAS[('coiss', camera)],
        instrument='coiss',
        detector=camera,
        volume=row['volume'],
        observation=row['observation'].upper(),
        holdings_path=row['holdings_path'],
        truth_ra_deg=ra,
        truth_dec_deg=dec,
        plate_scale_urad=plate_scale_urad(camera, int(observation['image_shape'][1])),
        axis_map=CASSINI_AXIS_MAP,
        truth_source=TRUTH_FRING_BUNDLE,
        target=str((observation.get('label_metadata') or {}).get('cassini:pds3_target_name') or ''),
        midtime_et=observation.get('midtime_et'),
        n_stars=content['n_stars'],
        ring_edges=content['ring_edges'],
        ring_annulus=content['ring_annulus'],
        ring_km_px=from_log.get('ring_km_px'),
        smear_px=from_log.get('smear_px'),
        limb_bodies=';'.join(content['limb_bodies']),
        limb_phase_deg=max(known) if known else None,
    )


def bundle_candidates(
    run_root: Path, *, bundle_dir: Any = DEFAULT_BUNDLE_DIR, workers: int = 8
) -> Iterator[Candidate]:
    """Yield a candidate for every bundle frame navigated on stars that the run recorded.

    Parameters:
        run_root: A full run of the bundle frames: ``frames.tsv`` naming them, and
            ``results/`` holding the run's records and image logs.
        bundle_dir: The bundle collection.
        workers: Processes reading the run's files, which are local.

    Yields:
        The candidates, in the order of ``frames.tsv``.
    """
    with (run_root / 'frames.tsv').open(newline='') as stream:
        rows = [
            r
            for r in csv.DictReader(stream, delimiter='\t')
            if r['bundle_navigation'] == BUNDLE_STARS_LABEL
        ]
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_bundle_candidate, r, run_root, bundle_dir) for r in rows]
        for future in futures:
            candidate = future.result()
            if candidate is not None:
                yield candidate


# --------------------------------------------------------------------------------------
# Multi-star fixes
# --------------------------------------------------------------------------------------


def accepted_fixes(records: Path) -> Iterator[dict[str, Any]]:
    """Yield the records of a star photometry run whose pointing fix was accepted.

    Parameters:
        records: The JSON-lines file.

    Yields:
        Each accepted record.
    """
    with records.open() as stream:
        for line in stream:
            record = json.loads(line)
            if (record.get('fix') or {}).get('accepted'):
                yield record


def group_observations(candidates: list[Candidate], *, gap_s: float = OBSERVATION_GAP_S) -> None:
    """Give star-fix candidates without an observation one, from their timing.

    Frames of one camera and target closer together than ``gap_s`` form one observation,
    named after its first frame.  A candidate that already has one keeps it.

    Parameters:
        candidates: The candidates, changed in place.
        gap_s: The gap that separates two observations.
    """
    pending = sorted(
        (c for c in candidates if not c.observation and c.midtime_et is not None),
        key=lambda c: (c.camera, c.target, c.midtime_et),
    )
    previous: Candidate | None = None
    name = ''
    for candidate in pending:
        assert candidate.midtime_et is not None
        if (
            previous is None
            or (previous.camera, previous.target) != (candidate.camera, candidate.target)
            or previous.midtime_et is None
            or candidate.midtime_et - previous.midtime_et > gap_s
        ):
            name = f'{candidate.camera}:{candidate.target}:{candidate.image}'
        candidate.observation = name
        previous = candidate


def _star_fix_candidate(record: dict[str, Any], instrument: str) -> Candidate:
    """Turn one accepted star fix into a candidate.

    Parameters:
        record: The star photometry record.
        instrument: The instrument name.

    Returns:
        The candidate.

    The fix rotates the predicted star positions about the field center and then shifts
    them, so the shift alone says where the field center pointed, and the rotation, which
    turns the field about that point, leaves the boresight where it is.

    Raises:
        ValueError: If the observation's axes are not a signed permutation of the image's.
    """
    frame = record['frame']
    fix = record['fix']
    obs = cast(ObsSnapshotInst, inst_name_to_obs_class(instrument).from_file(frame['path']))
    offset = (float(fix['offset_v']), float(fix['offset_u']))

    def cmatrix(dv: float, du: float) -> list[list[float]]:
        solution = compute_pointing(obs, offset_px=(dv, du), rotation_fitted=False)
        assert solution is not None
        return cast(list[list[float]], np.asarray(solution.cmatrix, dtype=np.float64).tolist())

    truth = boresight_from_cmatrix(cmatrix(*offset))
    # The oops FOV stubs do not declare uv_scale, the radians per pixel along u and v.
    uv_scale = obs.fov.uv_scale.vals  # type: ignore[attr-defined]
    scale = float(np.mean(np.abs(np.asarray(uv_scale, dtype=np.float64)))) * 1e6
    columns = [
        offset_in_camera_px(cmatrix(offset[0] + dv, offset[1] + du), truth, plate_scale_urad=scale)
        for dv, du in ((1.0, 0.0), (0.0, 1.0))
    ]
    axis_map = axis_map_from_matrix(np.array(columns, dtype=float).T)
    entries = [(n, e) for n, e in bodies_in_extfov(obs) if obs.inventory_body_in_fov(e)]
    in_fov = sorted(n for n, _ in entries)
    limbs = sorted(
        n
        for n, e in entries
        if max(float(e.get('u_pixel_size', 0.0)), float(e.get('v_pixel_size', 0.0))) >= LIMB_MIN_PX
    )
    backplane = oops.backplane.Backplane(obs)
    phases = [math.degrees(float(backplane.center_phase_angle(n).vals)) for n in limbs]
    detector = str(frame['camera'])
    extra = frame.get('extra') or {}
    ra, dec = ra_dec_from_vector(truth)
    image = str(frame['image_id'])
    return Candidate(
        image=image,
        camera=CAMERAS[(instrument, detector)],
        instrument=instrument,
        detector=detector,
        volume=str(extra.get('volume') or ''),
        observation=str(extra.get('observation_id') or ''),
        holdings_path=str(frame['path']),
        truth_ra_deg=ra,
        truth_dec_deg=dec,
        plate_scale_urad=scale,
        axis_map=axis_map,
        truth_source=TRUTH_STAR_FIX,
        truth_spread_px=float(fix['spread_px']),
        truth_stars=int(fix['n_agree']),
        fit_frame=not is_held_out(image),
        target=str(extra.get('target') or ''),
        midtime_et=float(obs.midtime),
        n_stars=sum(1 for star in record.get('stars') or [] if star.get('detected')),
        limb_bodies=';'.join(limbs),
        limb_phase_deg=max(phases) if phases else None,
        bodies_in_fov=';'.join(in_fov),
    )


def _star_fix_or_error(record: dict[str, Any], instrument: str) -> Candidate | str:
    """Run ``_star_fix_candidate`` in a worker, returning a failure as text.

    Parameters:
        record: The star photometry record.
        instrument: The instrument name.

    Returns:
        The candidate, or a line saying which frame failed and why.
    """
    try:
        return _star_fix_candidate(record, instrument)
    except Exception as error:  # one frame's failure must not stop the rest
        return f'{record["frame"]["image_id"]}: {type(error).__name__}: {error}'


def star_fix_candidates(
    records: Path, *, instrument: str, workers: int, limit: int | None = None
) -> tuple[list[Candidate], list[str]]:
    """Turn every accepted fix of a star photometry run into a candidate.

    Parameters:
        records: The JSON-lines file.
        instrument: The instrument the records are of.
        workers: Processes reading the holdings; 4 at most on a network share.
        limit: Stop after this many records, for a trial.

    Returns:
        The candidates, with observations assigned, and one line per frame that failed.
    """
    if limit is not None and limit < 0:
        raise ValueError(f'limit must not be negative, not {limit}')
    fixes = accepted_fixes(records)
    accepted = list(fixes if limit is None else itertools.islice(fixes, limit))
    candidates: list[Candidate] = []
    failures: list[str] = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(_star_fix_or_error, accepted, [instrument] * len(accepted)):
            if isinstance(result, str):
                failures.append(result)
            else:
                candidates.append(result)
    group_observations(candidates)
    return candidates, failures


def main() -> None:
    """Gather candidates from one source and write them to a CSV file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='source', required=True)
    bundle = sub.add_parser('bundle', help='the F ring bundle frames navigated on stars')
    bundle.add_argument('--run-root', type=Path, required=True, help='a full run of them')
    bundle.add_argument('--workers', type=int, default=8, help='processes (default 8)')
    bundle.add_argument(
        '--bundle-dir',
        type=FCPath,
        default=DEFAULT_BUNDLE_DIR,
        help=f'the bundle collection (default {DEFAULT_BUNDLE_DIR})',
    )
    fixes = sub.add_parser('star-fixes', help='accepted multi-star fixes')
    fixes.add_argument('--records', type=Path, required=True, help='a star photometry JSONL')
    fixes.add_argument('--instrument', required=True, choices=sorted({i for i, _ in CAMERAS}))
    fixes.add_argument('--workers', type=int, default=4, help='processes, 4 at most (default 4)')
    fixes.add_argument('--limit', type=int, default=None, help='stop after this many records')
    for each in (bundle, fixes):
        each.add_argument('--output', type=Path, required=True, help='the CSV file to write')
    args = parser.parse_args()

    if args.source == 'bundle':
        found = bundle_candidates(args.run_root, bundle_dir=args.bundle_dir, workers=args.workers)
        count = write_candidates(args.output, found)
        print(f'{count} candidates written to {args.output}')
        return
    if args.workers > 4:
        parser.error('the holdings share takes at most 4 workers')
    candidates, failures = star_fix_candidates(
        args.records, instrument=args.instrument, workers=args.workers, limit=args.limit
    )
    write_candidates(args.output, candidates)
    print(f'{len(candidates)} candidates written to {args.output}; {len(failures)} failed')
    for line in failures:
        print(f'  {line}')


if __name__ == '__main__':
    main()
