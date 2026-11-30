"""Score a run on the benchmark frames, final answer and every technique, and compare two runs.

``score`` reads a results root that a batch run of the benchmark frames wrote and, for every
frame of one side of the split, measures the final answer and each technique's own answer
against the frame's truth.  It writes one CSV row per frame and answer, and a report per
camera and cell.  ``compare`` joins two such CSV files, a base and a candidate, into
transition tables per cell and applies the benchmark's pass rules.

The scoring
    Error is the distance from the truth in pixels of the frame.  The final answer is
    measured from its own C-matrix.  A technique records only its offset, so its error is
    the truth's place in the uncorrected attitude moved by that offset along the camera
    axes the frame list names, which is the same thing to well under a hundredth of a pixel
    for any offset a technique proposes.  Within ``RIGHT_PX`` an answer is right, within
    ``WRONG_PX`` marginal, beyond it wrong; a frame with no answer is refused.  A wrong final
    answer at a confidence tier in ``CONFIDENT_TIERS`` is confident wrong.  ``z`` is the
    error along each camera axis over the reported sigma along it.

The pass rules (``compare``)
    1. No new confident wrong frame in any cell.  A frame the star adjudication found the
       truth wrong on leaves both runs and is listed.
    2. Not worse in any cell: the frames that moved to a worse verdict less those that moved
       to a better one may not exceed the churn of a run of the base against itself.
    3. Better where the change says it would be: in each target cell, a one-sided paired
       sign test on right answers or on the error must give p below ``SIGN_TEST_P``.
    4. Calibration holds: no tier's wrong rate rises, and every frame newly answered at a
       confident tier is right.
    5. No new library failures, which the library test reports; ``compare`` takes the count.

The held-out cap
    A held-out scoring of a pull request is recorded in a ledger, and a pull request is
    scored on the held-out set at most ``MAX_HELD_OUT_SCORINGS`` times.  The base the
    candidates are compared against is not capped.

Run after ``source /seti/newnav/setup.sh``, from the repository root::

    python util/nav_verification/pertech.py score --run-root /data/nav-benchmark/main_68f7215c \\
        --frames util/nav_verification/benchmark/benchmark_frames.csv --label main
    python util/nav_verification/pertech.py compare \\
        --base /data/nav-benchmark/main_68f7215c/per_frame.csv \\
        --candidate /data/nav-benchmark/pr766_1a2b3c4d/per_frame.csv \\
        --control /data/nav-benchmark/main2_68f7215c/per_frame.csv --targets 'Cassini NAC:mixed'
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import fcntl
import math
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))

import numpy as np  # noqa: E402
from util.nav_verification.boresight import (  # noqa: E402
    boresight_from_cmatrix,
    offset_in_camera_px,
    separation_px,
    vector_from_ra_dec,
)
from util.nav_verification.compare_pointing import record_file_stem  # noqa: E402
from util.nav_verification.split_frames import (  # noqa: E402
    HELD_OUT,
    SIDES,
    Placed,
    read_frames,
)

from spindoctor.config import DEFAULT_CONFIG  # noqa: E402
from spindoctor.nav_records import (  # noqa: E402
    NavRecord,
    Selection,
    TreeRecordSource,
    UnreadableFile,
)

# Within this many pixels an answer is right; beyond WRONG_PX it is wrong; between, marginal.
RIGHT_PX = 1.0
WRONG_PX = 2.0

# The confidence tiers at which a wrong final answer is confident wrong.
CONFIDENT_TIERS = frozenset({'medium', 'high'})

# The verdicts, best first.  A refusal ranks above a wrong answer: declining to answer is
# better than answering wrong.
VERDICTS = ('right', 'marginal', 'refused', 'wrong')
_RANK = {v: i for i, v in enumerate(VERDICTS)}

# The answer a frame's final row is labeled with; technique rows carry the technique name.
FINAL = 'final'

# A target cell must improve with a one-sided sign test below this.
SIGN_TEST_P = 0.05

# How many confident wrong frames a candidate may add in a cell after adjudication.
MAX_NEW_CONFIDENT_WRONG = 0

# How many held-out scorings a pull request gets, and the label that is never capped.
MAX_HELD_OUT_SCORINGS = 2
BASE_LABEL = 'main'

# The files a scoring writes into the run root.
PER_FRAME_CSV = 'per_frame.csv'
PER_CELL_REPORT = 'per_cell_report.txt'


@dataclass
class Score:
    """One answer to one frame, measured against the frame's truth.

    Parameters:
        image: The frame.
        camera: Its benchmark camera.
        cell: Its cell.
        side: Its side of the split.
        answer: ``final`` or the technique's name.
        status: The record's status, for the final answer; empty for a technique.
        tier: The confidence tier of the final answer; empty for a technique.
        confidence: The answer's confidence.
        offset_dv: The answer's line offset, or None without an answer.
        offset_du: Its sample offset.
        error_px: Distance from the truth, pixels, or None without an answer.
        error_x_px: That along the camera's first axis, signed.
        error_y_px: That along its second axis.
        z_x: The first-axis error over the sigma along that axis, or None without one.
        z_y: The same along the second axis.
        verdict: ``right``, ``marginal``, ``wrong``, or ``refused``.
        confident_wrong: A wrong final answer at a confident tier.
        spurious: Whether the run called a technique's answer spurious.
        excluded: Whether the ensemble left a technique's answer out.
    """

    image: str
    camera: str
    cell: str
    side: str
    answer: str
    status: str = ''
    tier: str = ''
    confidence: float | None = None
    offset_dv: float | None = None
    offset_du: float | None = None
    error_px: float | None = None
    error_x_px: float | None = None
    error_y_px: float | None = None
    z_x: float | None = None
    z_y: float | None = None
    verdict: str = 'refused'
    confident_wrong: bool = False
    spurious: bool = False
    excluded: bool = False


SCORE_FIELDS = tuple(f.name for f in fields(Score))


def verdict_of(error_px: float | None) -> str:
    """The verdict an error earns.

    Parameters:
        error_px: The error, or None for no answer.

    Returns:
        The verdict.
    """
    if error_px is None or not math.isfinite(error_px):
        return 'refused'
    if error_px <= RIGHT_PX:
        return 'right'
    if error_px <= WRONG_PX:
        return 'marginal'
    return 'wrong'


def axis_matrix(axis_map: str) -> np.ndarray:
    """The matrix an axis map names: camera axes by ``(dv, du)``.

    Parameters:
        axis_map: Two signed image axes, such as ``'-u,-v'``.

    Returns:
        The two-by-two matrix.

    Raises:
        ValueError: If the map does not name each image axis once.
    """
    matrix = np.zeros((2, 2))
    for row, entry in enumerate(axis_map.split(',')):
        sign = -1.0 if entry.startswith('-') else 1.0
        column = {'v': 0, 'u': 1}.get(entry.lstrip('-'))
        if column is None:
            raise ValueError(f'not an axis map: {axis_map!r}')
        matrix[row, column] = sign
    if not np.allclose(np.abs(matrix).sum(axis=0), 1.0):
        raise ValueError(f'an axis map names each image axis once: {axis_map!r}')
    return matrix


def camera_sigmas(sigma_vu: list[float] | None, axis_map: str) -> tuple[float, float] | None:
    """The reported sigmas along the camera axes.

    Parameters:
        sigma_vu: The record's ``sigma_px``, line then sample, or None.
        axis_map: The frame's axis map.

    Returns:
        The sigma along each camera axis, or None without sigmas.
    """
    if not sigma_vu:
        return None
    matrix = np.abs(axis_matrix(axis_map))
    sigmas = matrix @ np.asarray(sigma_vu, dtype=float)
    return float(sigmas[0]), float(sigmas[1])


def _z(error: float | None, sigma: float | None) -> float | None:
    """An error over its sigma.

    Parameters:
        error: The error, or None.
        sigma: The sigma, or None.

    Returns:
        The absolute ratio, or None when either is missing or the sigma is not positive.
    """
    if error is None or sigma is None or sigma <= 0.0:
        return None
    return round(abs(error) / sigma, 3)


def score_record(record: NavRecord, frame: Placed) -> list[Score]:
    """Score one record's final answer and every technique's answer.

    Parameters:
        record: The run's record of the frame.
        frame: The frame, with its truth.

    Returns:
        The final answer's score first, then one per technique that returned a result.
    """
    c = frame.candidate
    truth = vector_from_ra_dec(c.truth_ra_deg, c.truth_dec_deg)
    scale = c.plate_scale_urad
    navigation = record.metadata.get('navigation_result') or {}
    pointing = navigation.get('pointing') or {}
    sigmas = camera_sigmas(navigation.get('sigma_px'), c.axis_map)
    offset = navigation.get('offset_px')
    final = Score(
        c.image,
        c.camera,
        frame.cell,
        frame.side,
        FINAL,
        status=str(record.metadata.get('status') or ''),
        tier=str(navigation.get('confidence_rank') or ''),
        confidence=navigation.get('confidence'),
    )
    cmatrix = pointing.get('cmatrix')
    final_error: float | None = None
    if record.metadata.get('status') == 'success' and cmatrix and offset:
        final.offset_dv, final.offset_du = (float(x) for x in offset)
        final_error = separation_px(boresight_from_cmatrix(cmatrix), truth, plate_scale_urad=scale)
        final.error_px = round(final_error, 4)
        with contextlib.suppress(ValueError):
            x, y = offset_in_camera_px(cmatrix, truth, plate_scale_urad=scale)
            final.error_x_px, final.error_y_px = round(x, 4), round(y, 4)
            if sigmas is not None:
                final.z_x, final.z_y = _z(x, sigmas[0]), _z(y, sigmas[1])
    final.verdict = verdict_of(final_error)
    final.confident_wrong = final.verdict == 'wrong' and final.tier in CONFIDENT_TIERS
    scores = [final]

    original = pointing.get('cmatrix_original')
    truth_xy = None
    if original:
        with contextlib.suppress(ValueError):
            truth_xy = np.array(offset_in_camera_px(original, truth, plate_scale_urad=scale))
    matrix = axis_matrix(c.axis_map)
    excluded = set(navigation.get('excluded_from_consensus') or [])
    for technique in navigation.get('per_technique') or []:
        score = Score(
            c.image,
            c.camera,
            frame.cell,
            frame.side,
            str(technique.get('technique_name')),
            confidence=technique.get('confidence'),
            spurious=bool(technique.get('spurious')),
            excluded=technique.get('technique_name') in excluded,
        )
        proposed = technique.get('offset_px')
        exact_error = None
        if proposed and truth_xy is not None:
            score.offset_dv, score.offset_du = (float(x) for x in proposed)
            error = truth_xy + matrix @ np.asarray(proposed, dtype=float)
            score.error_x_px, score.error_y_px = (
                round(float(error[0]), 4),
                round(float(error[1]), 4),
            )
            exact_error = float(np.hypot(*error))
            score.error_px = round(exact_error, 4)
            if technique.get('covariance_px2'):
                variances = np.abs(matrix) @ np.diag(np.asarray(technique['covariance_px2']))
                score.z_x = _z(score.error_x_px, math.sqrt(max(float(variances[0]), 0.0)))
                score.z_y = _z(score.error_y_px, math.sqrt(max(float(variances[1]), 0.0)))
        score.verdict = verdict_of(exact_error)
        scores.append(score)
    return scores


def score_run(run_root: Path, frames: list[Placed], *, side: str) -> tuple[list[Score], list[str]]:
    """Score every frame of one side of the split that the run recorded.

    Parameters:
        run_root: The run's results root, or the run directory holding ``results/``.
        frames: The split.
        side: The side to score.

    Returns:
        The scores, sorted by camera, cell, image, and answer with the final answer first,
        and one line per frame of the side that the run left no single record of.  Such a
        frame is scored as refused, so that a run cannot improve by skipping frames.
    """
    wanted = {Path(f.candidate.holdings_path).stem: f for f in frames if f.side == side}
    root = run_root / 'results' if (run_root / 'results').is_dir() else run_root
    found: dict[str, NavRecord] = {}
    duplicated: set[str] = set()
    with TreeRecordSource([root], tuning=DEFAULT_CONFIG.deployment.results_tree) as source:
        for record in source.records(Selection()):
            if isinstance(record, UnreadableFile):
                continue
            stem = record_file_stem(record)
            if stem not in wanted:
                continue
            if stem in found or stem in duplicated:
                duplicated.add(stem)
                found.pop(stem, None)
                continue
            found[stem] = record
    scores: list[Score] = []
    missing = []
    for stem, frame in wanted.items():
        if stem in found:
            scores.extend(score_record(found[stem], frame))
            continue
        why = 'more than one record' if stem in duplicated else 'no record'
        missing.append(f'{frame.candidate.image}: {why}')
        c = frame.candidate
        scores.append(Score(c.image, c.camera, frame.cell, frame.side, FINAL, status=why))
    scores.sort(key=lambda s: (s.camera, s.cell, s.image, s.answer != FINAL, s.answer))
    return scores, sorted(missing)


def write_scores(path: Path, scores: Iterable[Score]) -> None:
    """Write scores to a CSV file.

    Parameters:
        path: The file.
        scores: The scores.
    """
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        for score in scores:
            writer.writerow({k: '' if v is None else v for k, v in asdict(score).items()})


def read_scores(path: Path) -> list[Score]:
    """Read scores written by ``write_scores``.

    Parameters:
        path: The file.

    Returns:
        The scores.
    """
    floats = {
        'confidence',
        'offset_dv',
        'offset_du',
        'error_px',
        'error_x_px',
        'error_y_px',
        'z_x',
        'z_y',
    }
    out = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            values: dict[str, Any] = dict(row)
            for name in floats:
                values[name] = float(row[name]) if row[name] else None
            for name in ('confident_wrong', 'spurious', 'excluded'):
                values[name] = row[name] == 'True'
            out.append(Score(**values))
    return out


def cell_report(scores: list[Score]) -> list[str]:
    """The per-camera, per-cell tables of a scoring.

    Parameters:
        scores: The scores.

    Returns:
        The report's lines: for each camera, the final answers' verdicts per cell, then
        each technique's, then the final answers' calibration per tier.
    """
    lines = []
    for camera in sorted({s.camera for s in scores}):
        own = [s for s in scores if s.camera == camera]
        lines.append(f'=== {camera} ===')
        header = f'  {"cell / answer":38s} {"n":>4s} ' + ' '.join(f'{v:>8s}' for v in VERDICTS)
        lines.append(header + f' {"conf.wrong":>10s} {"median px":>9s}')
        for cell in sorted({s.cell for s in own}):
            groups: dict[str, list[Score]] = defaultdict(list)
            for s in own:
                if s.cell == cell:
                    groups[s.answer].append(s)
            for answer in [FINAL, *sorted(a for a in groups if a != FINAL)]:
                if answer not in groups:
                    continue
                group = groups[answer]
                counts = Counter(s.verdict for s in group)
                errors = [s.error_px for s in group if s.error_px is not None]
                median = f'{statistics.median(errors):9.2f}' if errors else ' ' * 8 + '-'
                label = cell if answer == FINAL else f'  {answer}'
                lines.append(
                    f'  {label:38s} {len(group):4d} '
                    + ' '.join(f'{counts[v]:8d}' for v in VERDICTS)
                    + f' {sum(s.confident_wrong for s in group):10d} {median}'
                )
        lines.append('  calibration of the final answers:')
        finals = [s for s in own if s.answer == FINAL and s.verdict != 'refused']
        for tier in sorted({s.tier for s in finals}):
            group = [s for s in finals if s.tier == tier]
            z = [max(s.z_x, s.z_y) for s in group if s.z_x is not None and s.z_y is not None]
            wrong = sum(s.verdict == 'wrong' for s in group)
            share1 = f'{sum(v < 1 for v in z) / len(z):.2f}' if z else '-'
            share2 = f'{sum(v < 2 for v in z) / len(z):.2f}' if z else '-'
            lines.append(
                f'    {tier or "(none)":8s} answered {len(group):4d}  wrong rate '
                f'{wrong / len(group):.3f}  z<1 {share1}  z<2 {share2}'
            )
        lines.append('')
    return lines


def record_scoring(ledger: Path, label: str, run_root: Path) -> None:
    """Add a held-out scoring to the ledger, refusing one past the cap.

    Parameters:
        ledger: The ledger CSV, created when missing.
        label: The pull request or branch scored.
        run_root: The run scored.

    Raises:
        ValueError: If the label already has ``MAX_HELD_OUT_SCORINGS`` held-out scorings
            and is not ``BASE_LABEL``.
    """
    ledger.parent.mkdir(parents=True, exist_ok=True)
    # The count and the append are one step under an exclusive lock, so that two scorings
    # started together cannot both pass the cap or drop each other's row.
    with ledger.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        if label != BASE_LABEL and sum(r['label'] == label for r in rows) >= MAX_HELD_OUT_SCORINGS:
            raise ValueError(
                f'{label} has had {MAX_HELD_OUT_SCORINGS} held-out scorings; '
                'score it on the tuning set'
            )
        writer = csv.DictWriter(stream, fieldnames=('label', 'run_root', 'utc'))
        if not rows:
            stream.seek(0)
            stream.truncate()
            writer.writeheader()
        writer.writerow(
            {
                'label': label,
                'run_root': str(run_root),
                'utc': datetime.datetime.now(datetime.UTC).isoformat(),
            }
        )


# --------------------------------------------------------------------------------------
# Comparing two runs
# --------------------------------------------------------------------------------------


def _error_or_inf(score: Score) -> float:
    """An answer's error, with no answer as infinitely far.

    Parameters:
        score: The score.

    Returns:
        The error in pixels.
    """
    return score.error_px if score.error_px is not None else math.inf


def sign_test_p(better: int, worse: int) -> float:
    """The one-sided sign test: how likely this many better pairs are by chance.

    Parameters:
        better: Pairs that improved.
        worse: Pairs that got worse.  Ties are left out before calling.

    Returns:
        The probability of at least ``better`` improvements among ``better + worse``
        pairs when each is equally likely to go either way; 1 when there are no pairs.
    """
    n = better + worse
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(better, n + 1)) / 2.0**n


def _finals(scores: Iterable[Score], *, answer: str = FINAL) -> dict[str, Score]:
    """The scores of one answer, by image.

    Parameters:
        scores: The scores.
        answer: The answer to keep.

    Returns:
        The kept scores by image.
    """
    return {s.image: s for s in scores if s.answer == answer}


def _worse_better(
    base: dict[str, Score], other: dict[str, Score], images: Iterable[str]
) -> tuple[int, int]:
    """Count the frames whose verdict got worse and better.

    Parameters:
        base: The base run's scores by image.
        other: The other run's.
        images: The frames to count over.

    Returns:
        How many got worse and how many better.
    """
    worse = better = 0
    for image in images:
        b, o = _RANK[base[image].verdict], _RANK[other[image].verdict]
        worse += o > b
        better += o < b
    return worse, better


@dataclass
class Verdict:
    """What ``compare`` found.

    Parameters:
        passed: Whether every rule held.
        lines: The report, transition tables and rule outcomes.
    """

    passed: bool
    lines: list[str]


def compare_runs(
    base_scores: list[Score],
    candidate_scores: list[Score],
    *,
    control_scores: list[Score] | None,
    targets: Iterable[str],
    truth_wrong: Iterable[str] = (),
    library_new_failures: int | None = None,
    answer: str = FINAL,
) -> Verdict:
    """Compare a candidate run against its base on the same frames and apply the pass rules.

    Parameters:
        base_scores: The base run's scores.
        candidate_scores: The candidate's.
        control_scores: A second run of the base, whose disagreement with the first is the
            churn the candidate is allowed, or None to allow none.
        targets: The cells the change says it improves, as ``camera:cell``.
        truth_wrong: Frames whose truth the star adjudication found wrong; they leave both
            runs.
        library_new_failures: How many library frames newly fail, or None when not run.
        answer: The answer to compare, the final answer by default or a technique's name.

    Returns:
        The verdict and its report.
    """
    dropped = set(truth_wrong)
    base = {k: v for k, v in _finals(base_scores, answer=answer).items() if k not in dropped}
    cand = {k: v for k, v in _finals(candidate_scores, answer=answer).items() if k not in dropped}
    control = _finals(control_scores, answer=answer) if control_scores is not None else None
    common = sorted(set(base) & set(cand))
    missing = sorted(set(base) - set(cand))
    lines = [
        f'compared {len(common)} frames on the {answer} answer; '
        f'{len(dropped)} left out after adjudication'
    ]
    for image in sorted(dropped):
        lines.append(f'  left out, truth found wrong: {image}')
    passed = not missing
    if not common:
        passed = False
        lines.append('  FAIL: the two runs have no frame in common to compare')
    for image in missing:
        lines.append(f'  FAIL: the candidate has no score for the base frame {image}')
    cells = sorted({(base[i].camera, base[i].cell) for i in common})
    target_set = set(targets)
    for target in sorted(target_set - {f'{camera}:{cell}' for camera, cell in cells}):
        passed = False
        lines.append(f'  FAIL: target {target} has no comparable frames')
    for camera, cell in cells:
        images = [i for i in common if (base[i].camera, base[i].cell) == (camera, cell)]
        table = Counter((base[i].verdict, cand[i].verdict) for i in images)
        lines.append(f'=== {camera} / {cell}: {len(images)} frames ===')
        lines.append('  base \\ candidate ' + ' '.join(f'{v:>8s}' for v in VERDICTS))
        for b in VERDICTS:
            lines.append(f'  {b:17s} ' + ' '.join(f'{table[(b, c)]:8d}' for c in VERDICTS))

        new_cw = [i for i in images if cand[i].confident_wrong and not base[i].confident_wrong]
        ok1 = len(new_cw) <= MAX_NEW_CONFIDENT_WRONG
        lines.append(
            f'  1 new confident wrong: {len(new_cw)} {"ok" if ok1 else "FAIL"} {" ".join(new_cw)}'
        )

        worse, better = _worse_better(base, cand, images)
        churn = 0
        if control is not None:
            churn = sum(1 for i in images if i in control and control[i].verdict != base[i].verdict)
        ok2 = worse - better <= churn
        lines.append(
            f'  2 worse {worse} - better {better} = {worse - better} against control churn '
            f'{churn}: {"ok" if ok2 else "FAIL"}'
        )

        ok3 = True
        if f'{camera}:{cell}' in target_set:
            into = sum(cand[i].verdict == 'right' and base[i].verdict != 'right' for i in images)
            out = sum(base[i].verdict == 'right' and cand[i].verdict != 'right' for i in images)
            p_right = sign_test_p(into, out)
            smaller = larger = 0
            for i in images:
                b_err = _error_or_inf(base[i])
                c_err = _error_or_inf(cand[i])
                smaller += c_err < b_err
                larger += c_err > b_err
            p_error = sign_test_p(smaller, larger)
            ok3 = min(p_right, p_error) < SIGN_TEST_P
            lines.append(
                f'  3 target cell: right {into} in / {out} out p={p_right:.4f}; error smaller '
                f'{smaller} / larger {larger} p={p_error:.4f}: {"ok" if ok3 else "FAIL"}'
            )
        passed = passed and ok1 and ok2 and ok3

    lines.append('=== calibration ===')
    if answer == FINAL:
        for camera in sorted({c for c, _ in cells}):
            images = [i for i in common if base[i].camera == camera]
            for tier in sorted(
                ({base[i].tier for i in images} | {cand[i].tier for i in images}) - {''}
            ):
                rates = []
                for run in (base, cand):
                    answered = [
                        i for i in images if run[i].tier == tier and run[i].verdict != 'refused'
                    ]
                    wrong = sum(run[i].verdict == 'wrong' for i in answered)
                    rates.append(wrong / len(answered) if answered else 0.0)
                ok4 = rates[1] <= rates[0]
                passed = passed and ok4
                lines.append(
                    f'  4 {camera} {tier or "(none)"}: wrong rate {rates[0]:.3f} -> {rates[1]:.3f} '
                    f'{"ok" if ok4 else "FAIL"}'
                )
        newly = [
            i
            for i in common
            if base[i].verdict == 'refused'
            and cand[i].verdict != 'refused'
            and cand[i].tier in CONFIDENT_TIERS
            and cand[i].verdict != 'right'
        ]
        passed = passed and not newly
        lines.append(
            f'  4 newly answered at a confident tier and not right: {len(newly)} {" ".join(newly)}'
        )
    if library_new_failures is None:
        lines.append('  5 library: not given; run the library tier and pass --library-new-failures')
        passed = False
    else:
        ok5 = library_new_failures == 0
        passed = passed and ok5
        lines.append(f'  5 library new failures: {library_new_failures} {"ok" if ok5 else "FAIL"}')
    lines.append(f'PASS: {passed}')
    return Verdict(passed, lines)


def main() -> None:
    """Score a run, or compare two scorings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    score = sub.add_parser('score', help='score a run on one side of the split')
    score.add_argument('--run-root', type=Path, required=True)
    score.add_argument('--frames', type=Path, required=True, help='the benchmark frame list')
    score.add_argument('--side', choices=SIDES, default=HELD_OUT)
    score.add_argument('--label', required=True, help='the pull request or branch scored')
    score.add_argument(
        '--ledger',
        type=Path,
        default=Path('/data/nav-benchmark/held_out_scorings.csv'),
        help='where held-out scorings are counted',
    )
    cmp = sub.add_parser('compare', help='compare a candidate scoring against its base')
    cmp.add_argument('--base', type=Path, required=True)
    cmp.add_argument('--candidate', type=Path, required=True)
    cmp.add_argument('--control', type=Path, default=None, help='a second run of the base')
    cmp.add_argument('--targets', nargs='*', default=[], help="cells as 'camera:cell'")
    cmp.add_argument('--truth-wrong', type=Path, default=None, help='adjudication CSV')
    cmp.add_argument('--library-new-failures', type=int, default=None)
    cmp.add_argument('--answer', default=FINAL, help='a technique name to compare instead')
    cmp.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    if args.command == 'score':
        frames = read_frames(args.frames)
        if args.side == HELD_OUT:
            record_scoring(args.ledger, args.label, args.run_root)
        scores, missing = score_run(args.run_root, frames, side=args.side)
        write_scores(args.run_root / PER_FRAME_CSV, scores)
        lines = (
            cell_report(scores)
            + [f'{len(missing)} frames scored as refused:']
            + [f'  {m}' for m in missing]
        )
        (args.run_root / PER_CELL_REPORT).write_text('\n'.join(lines) + '\n')
        print('\n'.join(lines))
        return
    truth_wrong: list[str] = []
    if args.truth_wrong is not None:
        with args.truth_wrong.open(newline='') as stream:
            truth_wrong = [
                r['image'] for r in csv.DictReader(stream) if r['verdict'] == 'truth wrong'
            ]
    verdict = compare_runs(
        read_scores(args.base),
        read_scores(args.candidate),
        control_scores=read_scores(args.control) if args.control else None,
        targets=args.targets,
        truth_wrong=truth_wrong,
        library_new_failures=args.library_new_failures,
        answer=args.answer,
    )
    text = '\n'.join(verdict.lines) + '\n'
    if args.output is not None:
        args.output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
