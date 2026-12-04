"""Let the image stars settle a disagreement between a run's answer and the benchmark truth.

When a run's final answer and a frame's truth disagree, either can be the wrong one.  The
check is symmetric: for every catalog star the run predicted in the frame, it looks for the
star's peak in a window around where the run's answer puts the star and in one around where
the truth puts it, and credits each peak to the answer it lies closer to.  A star counts when
it is not on a ring, its peak has a signal-to-noise ratio of at least ``MIN_SNR``, and at
least ``MIN_PIXELS_OVER_5_SIGMA`` pixels of the 5 by 5 box around the peak are over five sigma
(so a single hot pixel does not count), and it lies within ``AGREE_PX`` of the answer it is
credited to.  With at least ``MIN_STARS`` stars for one answer and fewer for the other, the
other is wrong; otherwise the frame is not adjudicable.

Looking near both answers is the point.  A check that looked only near the run's answer could
never find a star where the truth puts it once the two are more than a window apart.

The star positions come from the run's image log, which lists every catalog star the star
model kept with its predicted position under the uncorrected pointing.  The truth is turned
into an offset from that pointing through the frame's axis map, the image is read through the
navigator's own reader, and the run's answer is the record's offset.

Run after ``source /seti/newnav/setup.sh``, from the repository root, on the frames a scoring
called wrong::

    python util/nav_verification/adjudicate.py --run-root /data/nav-benchmark/pr766_1a2b3c4d \\
        --frames util/nav_verification/benchmark/benchmark_frames.csv \\
        --scores /data/nav-benchmark/pr766_1a2b3c4d/per_frame.csv --output adjudication.csv

The output names each frame with its verdict, which ``pertech.py compare --truth-wrong``
reads.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))

import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from util.nav_verification.boresight import offset_in_camera_px, vector_from_ra_dec  # noqa: E402
from util.nav_verification.pertech import axis_matrix, read_scores  # noqa: E402
from util.nav_verification.split_frames import Placed, read_frames  # noqa: E402

from spindoctor.obs import ObsSnapshotInst, inst_name_to_obs_class  # noqa: E402

# How close, in pixels, a star's peak must be to the answer it is credited to.
AGREE_PX = 0.5

# A star's peak needs at least this signal-to-noise ratio ...
MIN_SNR = 5.0

# ... and at least this many pixels of its 5 by 5 box over five sigma.
MIN_PIXELS_OVER_5_SIGMA = 2

# One answer needs at least this many stars, and more than the other, to win.
MIN_STARS = 2

# The half-width, in pixels, of the window a star's peak is looked for in.
WINDOW_PX = 6

# The size of the median filter that takes the background out before peaks are measured.
BACKGROUND_FILTER_PX = 15

# The verdicts.
TRUTH_WRONG = 'truth wrong'
ANSWER_WRONG = 'answer wrong'
NOT_ADJUDICABLE = 'not adjudicable'

_STAR = re.compile(
    r'Star\s+(?:ucac4|tycho2|ybsc)/\s*(\d+) U\s+([-\d.]+)\+/-\s*[\d.]+ V\s+([-\d.]+)\+/-\s*[\d.]+'
    r' VMAG\s+([-\d.]+)(.*)$'
)


@dataclass(frozen=True)
class Star:
    """A catalog star the run predicted in the frame.

    Parameters:
        name: The catalog number.
        v: Predicted line under the uncorrected pointing, navigator pixel coordinates.
        u: Predicted sample likewise.
        vmag: Catalog V magnitude.
        on_ring: Whether the star model flagged it as over a ring.
    """

    name: str
    v: float
    u: float
    vmag: float
    on_ring: bool


@dataclass(frozen=True)
class Peak:
    """A star's peak, measured in a window.

    Parameters:
        v: Centroid line, navigator pixel coordinates.
        u: Centroid sample likewise.
        snr: Peak over the image noise.
        pixels_over_5_sigma: How many pixels of the 5 by 5 box are over five sigma.
    """

    v: float
    u: float
    snr: float
    pixels_over_5_sigma: int


def stars_from_log(lines: Iterable[str]) -> list[Star]:
    """Read the catalog stars a run's image log lists.

    Parameters:
        lines: The log's lines.

    Returns:
        Each star once, in the order first listed.
    """
    stars: dict[str, Star] = {}
    for line in lines:
        if 'Final star list' in line:
            continue
        match = _STAR.search(line)
        if match and match.group(1) not in stars:
            stars[match.group(1)] = Star(
                name=match.group(1),
                v=float(match.group(3)),
                u=float(match.group(2)),
                vmag=float(match.group(4)),
                on_ring='RING' in match.group(5),
            )
    return list(stars.values())


def highpass(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Take the background out of an image and measure its noise.

    Parameters:
        image: The image.

    Returns:
        The image less its median-filtered background, and the noise as a scaled median
        absolute deviation.
    """
    data = np.asarray(image, dtype=float)
    hp = data - median_filter(data, size=BACKGROUND_FILTER_PX)
    noise = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    return hp, noise


def measure_peak(hp: np.ndarray, noise: float, v: float, u: float) -> Peak | None:
    """Find and measure the brightest peak within a window around a position.

    Parameters:
        hp: The background-free image.
        noise: Its noise.
        v: The window's center line, navigator pixel coordinates.
        u: Its center sample.

    Returns:
        The peak, or None when the window does not fit in the image or the noise is zero.
    """
    r = WINDOW_PX
    iv, iu = round(v - 0.5), round(u - 0.5)
    if noise <= 0.0 or not (
        r + 2 <= iv < hp.shape[0] - r - 2 and r + 2 <= iu < hp.shape[1] - r - 2
    ):
        return None
    window = hp[iv - r : iv + r + 1, iu - r : iu + r + 1]
    jv, ju = np.unravel_index(int(np.argmax(window)), window.shape)
    cv, cu = iv - r + int(jv), iu - r + int(ju)
    box = hp[cv - 2 : cv + 3, cu - 2 : cu + 3]
    weights = np.clip(box, 0.0, None)
    total = float(weights.sum())
    if total <= 0.0:
        return None
    gv, gu = np.mgrid[cv - 2 : cv + 3, cu - 2 : cu + 3]
    # Array index i is the center of the navigator's pixel [i, i + 1).
    return Peak(
        v=float((weights * gv).sum()) / total + 0.5,
        u=float((weights * gu).sum()) / total + 0.5,
        snr=float(hp[cv, cu]) / noise,
        pixels_over_5_sigma=int((box > 5.0 * noise).sum()),
    )


def credit(
    stars: list[Star],
    peaks_at_answer: list[Peak | None],
    peaks_at_truth: list[Peak | None],
    *,
    answer: tuple[float, float],
    truth: tuple[float, float],
) -> tuple[int, int]:
    """Count the stars that agree with each answer.

    Parameters:
        stars: The predicted stars.
        peaks_at_answer: Each star's peak in the window at the run's answer.
        peaks_at_truth: Each star's peak in the window at the truth.
        answer: The run's offset.
        truth: The truth's offset from the same uncorrected pointing.

    Returns:
        How many stars agree with the run's answer, and how many with the truth.
    """
    n_answer = n_truth = 0
    for star, at_answer, at_truth in zip(stars, peaks_at_answer, peaks_at_truth, strict=True):
        if star.on_ring:
            continue
        for peak, toward_answer in ((at_answer, True), (at_truth, False)):
            if (
                peak is None
                or peak.snr < MIN_SNR
                or peak.pixels_over_5_sigma < MIN_PIXELS_OVER_5_SIGMA
            ):
                continue
            measured = np.array([peak.v - star.v, peak.u - star.u])
            d_answer = float(np.hypot(*(measured - answer)))
            d_truth = float(np.hypot(*(measured - truth)))
            if toward_answer and d_answer <= AGREE_PX and d_answer < d_truth:
                n_answer += 1
            if not toward_answer and d_truth <= AGREE_PX and d_truth < d_answer:
                n_truth += 1
    return n_answer, n_truth


def verdict(n_answer: int, n_truth: int) -> str:
    """The verdict two star counts give.

    Parameters:
        n_answer: Stars agreeing with the run's answer.
        n_truth: Stars agreeing with the truth.

    Returns:
        ``TRUTH_WRONG``, ``ANSWER_WRONG``, or ``NOT_ADJUDICABLE``.
    """
    if n_answer >= MIN_STARS and n_answer > n_truth:
        return TRUTH_WRONG
    if n_truth >= MIN_STARS and n_truth > n_answer:
        return ANSWER_WRONG
    return NOT_ADJUDICABLE


def truth_offset(cmatrix_original: list[float], frame: Placed) -> tuple[float, float]:
    """The offset from the uncorrected pointing at which the truth puts the frame.

    Parameters:
        cmatrix_original: The record's uncorrected attitude.
        frame: The frame, with its truth and axis map.

    Returns:
        The ``(dv, du)`` offset.
    """
    c = frame.candidate
    where = offset_in_camera_px(
        cmatrix_original,
        vector_from_ra_dec(c.truth_ra_deg, c.truth_dec_deg),
        plate_scale_urad=c.plate_scale_urad,
    )
    dv, du = np.linalg.solve(axis_matrix(c.axis_map), -np.asarray(where, dtype=float))
    return float(dv), float(du)


def adjudicate_frame(frame: Placed, metadata: Path, log: Path) -> tuple[str, int, int]:
    """Adjudicate one frame from its record and image log.

    Parameters:
        frame: The frame.
        metadata: The run's record of it.
        log: The run's image log of it.

    Returns:
        The verdict and the two star counts.
    """
    record = json.loads(metadata.read_text())
    navigation = record.get('navigation_result') or {}
    original = (navigation.get('pointing') or {}).get('cmatrix_original')
    offset = navigation.get('offset_px')
    if not original or not offset:
        return NOT_ADJUDICABLE, 0, 0
    truth = truth_offset(original, frame)
    answer = (float(offset[0]), float(offset[1]))
    stars = stars_from_log(log.read_text(errors='replace').splitlines())
    obs = cast(
        ObsSnapshotInst,
        inst_name_to_obs_class(frame.candidate.instrument).from_file(
            record['observation']['image_path']
        ),
    )
    hp, noise = highpass(obs.data)
    at_answer = [measure_peak(hp, noise, s.v + answer[0], s.u + answer[1]) for s in stars]
    at_truth = [measure_peak(hp, noise, s.v + truth[0], s.u + truth[1]) for s in stars]
    n_answer, n_truth = credit(stars, at_answer, at_truth, answer=answer, truth=truth)
    return verdict(n_answer, n_truth), n_answer, n_truth


def run_files(results: Path, stem: str) -> tuple[Path, Path] | None:
    """Find the metadata document and the log one run left for a frame.

    Parameters:
        results: The run's results directory.
        stem: The frame's image file stem.

    Returns:
        The metadata document and the log, or None unless the run holds exactly one of each:
        with several, nothing says which log belongs to the document.
    """
    metadata = sorted(results.rglob(f'{stem}_metadata.json'))
    logs = sorted((results / 'logs').rglob(f'{stem}_*.log'))
    if len(metadata) != 1 or len(logs) != 1:
        return None
    return metadata[0], logs[0]


def main() -> None:
    """Adjudicate the frames a scoring called wrong, or the frames named."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--frames', type=Path, required=True, help='the benchmark frame list')
    parser.add_argument('--scores', type=Path, default=None, help="a scoring's per-frame CSV")
    parser.add_argument('--images', nargs='*', default=[], help='frames to adjudicate')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    images = set(args.images)
    if args.scores is not None:
        images |= {
            s.image
            for s in read_scores(args.scores)
            if s.answer == 'final' and s.verdict == 'wrong'
        }
    frames = {f.candidate.image: f for f in read_frames(args.frames) if f.candidate.image in images}
    results = args.run_root / 'results' if (args.run_root / 'results').is_dir() else args.run_root
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image', 'verdict', 'stars_for_answer', 'stars_for_truth'))
        for image, frame in sorted(frames.items()):
            stem = Path(frame.candidate.holdings_path).stem
            files = run_files(results, stem)
            if files is None:
                writer.writerow((image, NOT_ADJUDICABLE, 0, 0))
                continue
            outcome = adjudicate_frame(frame, *files)
            writer.writerow((image, *outcome))
            print(image, *outcome)


if __name__ == '__main__':
    main()
