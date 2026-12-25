"""Measure the archive's DESPIKE step on RAW against CLEANED products of Voyager 2 star frames.

Usage::

    python -m util.vgiss_dn_scale.measure_despike [--out-dir DIR]

The archive's processing document (``DOCUMENT/PROCESSING.TXT``, section DESPIKE) says the step
"erases spikes from the data" by "identifying pixels that differ by too much from their
neighbors" and replacing each with "the average of the nearest neighbors", and gives no
threshold or neighborhood.  This tool measures both from the RAW and CLEANED products of the
frames behind the Voyager 2 star measurements (``util/star_photometry/voyager_2_*_psf``).

**Candidates.**  A pixel is a candidate when it exceeds both of its horizontal neighbors (the
pixels before and after it on its line) in the RAW product; its margin ``m`` is its DN less the
larger of the two.  The horizontal neighbors are the ones the cleaning responds to: the margin
over the vertical neighbors predicts a change far less well (:func:`feature_auc`).  A pixel
within :data:`RESEAU_MASK_PX` of a reseau mark (``*_RESLOC.TAB``), a pixel that reads 0, and a
pixel the cleaning changes in at least :data:`BLEMISH_FRACTION` of a camera's frames (a standard
blemish, removed by an earlier step) are left out.  The cleaning changed a pixel when its CLEANED
value is more than :data:`CHANGE_DN` below its RAW value, which leaves out the one-DN edits of
other steps.

**Rule.**  Over the camera's frames, the fraction of candidates the cleaning changed is
tabulated by ``m`` and fitted by ``Pmax / (1 + exp(-(m - m50) / width))``
(:func:`fit_logistic`).  The fraction of changed pixels whose CLEANED value is the rounded mean
of their two RAW horizontal neighbors measures the replacement.  No threshold in DN separates
the changed pixels from the unchanged: the fraction changed rises with ``m`` to a plateau well
below 1, and a pixel lower than its neighbors is left alone.

**Frames.**  The Voyager 2 cameras take the frames of their star measurements.  A Voyager 1
camera has no such frames, so its rule is measured on :data:`FRAMES_PER_VOYAGER_1_CAMERA` of the
frames of its DN-scale measurement (``results/frames.csv``), spread over its filters and
exposures; its stars are not measured.

**Stars.**  Each isolated star of the camera's ``stars.csv`` is looked up in RAW and CLEANED
(its position is the star's raw line and sample): whether any pixel within 2.5 px changed, and
the peak and 6 px aperture sum above the sky in each product (the measures of
``util.star_photometry.voyager_iss_star_psf.response_star``).  The result is tabulated by the
star's RAW peak.  A star's change is also predicted by applying the fitted rule to the RAW
pixels within 2.5 px, so that the rule is checked against the damage it is meant to explain.

Outputs in ``--out-dir``: ``despike.json`` and ``despike_stars.csv``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize
from util.star_photometry.voyager_iss_star_psf import response_star
from util.vgiss_dn_scale.measure_dn_scale import _read

#: The cameras, with the directory of the star ``fit`` run of each that has one.
CAMERAS = {
    'vgiss_1_nac': None,
    'vgiss_1_wac': None,
    'vgiss_2_nac': 'voyager_2_nac_psf',
    'vgiss_2_wac': 'voyager_2_wac_psf',
}

#: Reasons of a star that is isolated and measured whatever its peak.
STAR_REASONS = ('', 'peak_out_of_range')

#: A pixel this close to a reseau mark is left out (the reseau removal edits it).
RESEAU_MASK_PX = 8

#: A pixel changed in at least this fraction of a camera's frames is a standard blemish.
BLEMISH_FRACTION = 0.6

#: The fewest frames a camera needs for its blemish pixels to be told apart.
MIN_FRAMES_FOR_BLEMISH = 8

#: The radius, in raw pixels, within which a changed pixel counts as damage to a star.
STAR_CORE_PX = 2.5

#: A pixel the cleaning lowers by more than this many DN is changed by it, which leaves out the
#: one-DN edits of other steps.
CHANGE_DN = 1.5

#: Edges of the bins of a star's RAW peak above the sky, in DN.
PEAK_EDGES_DN = (0.0, 15.0, 30.0, 60.0, 100.0, 150.0, 300.0)

#: Candidates with a margin below this are not tabulated or fitted.
MIN_MARGIN_DN = 3.0

#: The largest margin that enters the fit and the table.
MAX_MARGIN_DN = 40.0

#: The frames a camera without star measurements takes from the DN-scale measurement.
FRAMES_PER_VOYAGER_1_CAMERA = 16

#: The frame size.
SIZE = 800


def frame_path(holdings: Path, image_id: str) -> Path:
    """The directory of a frame's products."""
    return next(holdings.glob(f'volumes/VGISS_*xxx/VGISS_*/DATA/{image_id[:6]}XX/'))


def reseau_mask(directory: Path, image_id: str) -> np.ndarray:
    """The pixels within ``RESEAU_MASK_PX`` of a reseau mark of the frame."""
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    with open(directory / f'{image_id}_RESLOC.TAB') as handle:
        for row in csv.reader(handle):
            if len(row) < 3:
                continue
            v, u = float(row[1]), float(row[2])
            if math.isfinite(v) and math.isfinite(u):
                iv, iu = round(v), round(u)
                mask[
                    max(iv - RESEAU_MASK_PX, 0) : iv + RESEAU_MASK_PX + 1,
                    max(iu - RESEAU_MASK_PX, 0) : iu + RESEAU_MASK_PX + 1,
                ] = True
    return mask


def line_neighbors(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pixel before and after every pixel on its line, edge-padded."""
    pad = np.pad(image, ((0, 0), (1, 1)), mode='edge')
    return pad[:, :-2], pad[:, 2:]


def margin(raw: np.ndarray) -> np.ndarray:
    """Every pixel's DN less the larger of its two horizontal neighbors."""
    before, after = line_neighbors(raw)
    return raw - np.maximum(before, after)


def changed_pixels(raw: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """The pixels the cleaning lowered by more than ``CHANGE_DN``."""
    return raw - cleaned > CHANGE_DN


def fit_logistic(m: np.ndarray, changed: np.ndarray) -> dict[str, float]:
    """Fit ``Pmax / (1 + exp(-(m - m50) / width))`` to candidates by maximum likelihood.

    Parameters:
        m: The candidates' margins over the larger horizontal neighbor.
        changed: Whether the cleaning changed each.

    Returns:
        ``p_max``, ``m50_dn`` (the margin changed half as often as the plateau), and ``width_dn``.
    """

    def negative_log_likelihood(params: np.ndarray) -> float:
        p_max, m50, width = params
        if not 0.0 < p_max < 1.0:
            return 1e30
        z = np.clip((m - m50) / max(abs(width), 0.05), -50.0, 50.0)
        p = np.clip(p_max / (1.0 + np.exp(-z)), 1e-9, 1.0 - 1e-9)
        return float(-np.sum(np.where(changed, np.log(p), np.log1p(-p))))

    best = optimize.minimize(negative_log_likelihood, x0=[0.6, 6.5, 1.0], method='Nelder-Mead')
    return {
        'p_max': float(best.x[0]),
        'm50_dn': float(best.x[1]),
        'width_dn': float(abs(best.x[2])),
    }


def rule_probability(m: np.ndarray, rule: dict[str, float]) -> np.ndarray:
    """The fitted probability that the cleaning changes a candidate of margin ``m``."""
    z = np.clip((m - rule['m50_dn']) / rule['width_dn'], -50.0, 50.0)
    return np.asarray(rule['p_max'] / (1.0 + np.exp(-z)))


def feature_auc(feature: np.ndarray, changed: np.ndarray) -> float:
    """The probability that a changed candidate has a larger feature than an unchanged one."""
    rank = np.argsort(np.argsort(feature))
    n_changed = int(changed.sum())
    n_other = changed.size - n_changed
    return float((rank[changed].sum() - n_changed * (n_changed - 1) / 2) / (n_changed * n_other))


def _star_rows(
    out_dir: Path,
    camera: str,
    frames: dict[str, tuple[np.ndarray, np.ndarray]],
    rule: dict[str, float],
) -> list[dict[str, Any]]:
    """Measure each isolated star of the camera on RAW and CLEANED, and predict its damage."""
    with open(out_dir / 'frames.csv', newline='') as handle:
        clear = {r['image_id'] for r in csv.DictReader(handle) if r['filter'] == 'CLEAR'}
    with open(out_dir / 'stars.csv', newline='') as handle:
        stars = [
            r
            for r in csv.DictReader(handle)
            if r['reason'] in STAR_REASONS and r['image_id'] in clear
        ]
    probability: dict[str, np.ndarray] = {}
    gv, gu = np.indices((SIZE, SIZE))
    rows = []
    for star in stars:
        raw, cleaned = frames[star['image_id']]
        v, u = float(star['raw_v']), float(star['raw_u'])
        before = response_star(raw, v, u)
        after = response_star(cleaned, v, u)
        if before is None or after is None:
            continue
        core = np.hypot(gv - v, gu - u) <= STAR_CORE_PX
        if star['image_id'] not in probability:
            m = margin(raw)
            probability[star['image_id']] = np.where(m > 0.0, rule_probability(m, rule), 0.0)
        no_change = float(np.prod(1.0 - probability[star['image_id']][core]))
        rows.append(
            {
                'camera': camera,
                'image_id': star['image_id'],
                'vmag': float(star['vmag']),
                'peak_dn': before['peak_dn'],
                'peak_cleaned': after['peak_dn'],
                'ap6_raw': before['ap6_dn'],
                'ap6_cleaned': after['ap6_dn'],
                'changed': int(changed_pixels(raw, cleaned)[core].any()),
                'predicted_change_probability': 1.0 - no_change,
            }
        )
    return rows


def summarize_stars(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per bin of RAW peak: stars, fraction changed, predicted fraction, and the light kept."""
    bins = []
    for low, high in itertools.pairwise(PEAK_EDGES_DN):
        use = [r for r in rows if low <= r['peak_dn'] < high]
        entry: dict[str, Any] = {'low_dn': low, 'high_dn': high, 'stars': len(use)}
        if use:
            changed = [r for r in use if r['changed']]
            entry['fraction_changed'] = len(changed) / len(use)
            entry['fraction_changed_predicted'] = float(
                np.mean([r['predicted_change_probability'] for r in use])
            )
            entry['median_peak_kept_of_changed'] = (
                float(np.median([r['peak_cleaned'] / r['peak_dn'] for r in changed]))
                if changed
                else None
            )
            entry['median_ap6_kept_of_changed'] = (
                float(np.median([r['ap6_cleaned'] / r['ap6_raw'] for r in changed]))
                if changed
                else None
            )
            entry['median_ap6_kept_of_all'] = float(
                np.median([r['ap6_cleaned'] / r['ap6_raw'] for r in use if r['ap6_raw'] > 0])
            )
        bins.append(entry)
    return bins


def _frame_ids(star_dir: Path | None, camera: str) -> list[str]:
    """The frames of a camera: its star frames, or a spread of its DN-scale frames."""
    if star_dir is not None:
        with open(star_dir / 'stars.csv', newline='') as handle:
            return sorted(
                {r['image_id'] for r in csv.DictReader(handle) if r['reason'] in STAR_REASONS}
            )
    with open(Path(__file__).parent / 'results' / 'frames.csv', newline='') as handle:
        kept = sorted(
            (r for r in csv.DictReader(handle) if r['camera'] == camera and r['status'] == 'ok'),
            key=lambda r: (r['filter'], float(r['exposure_sec'])),
        )
    step = max(len(kept) // FRAMES_PER_VOYAGER_1_CAMERA, 1)
    return [r['frame'] for r in kept[::step][:FRAMES_PER_VOYAGER_1_CAMERA]]


def _camera_summary(
    star_dir: Path | None, holdings: Path, camera: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The rule and the star damage of one camera."""
    ids = _frame_ids(star_dir, camera)
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    masks: dict[str, np.ndarray] = {}
    for image_id in ids:
        folder = frame_path(holdings, image_id)
        frames[image_id] = (
            _read(folder, image_id, 'RAW').astype(float),
            _read(folder, image_id, 'CLEANED').astype(float),
        )
        masks[image_id] = reseau_mask(folder, image_id)
    count = sum(changed_pixels(raw, cleaned).astype(int) for raw, cleaned in frames.values())
    blemish = (
        count >= BLEMISH_FRACTION * len(frames)
        if len(frames) >= MIN_FRAMES_FOR_BLEMISH
        else np.zeros((SIZE, SIZE), dtype=bool)
    )
    margins, changed, replaced, both = [], [], [], []
    for image_id, (raw, cleaned) in frames.items():
        m = margin(raw)
        before, after = line_neighbors(raw)
        keep = (m >= MIN_MARGIN_DN) & (m < MAX_MARGIN_DN) & ~masks[image_id] & ~blemish & (raw > 0)
        keep[:3] = keep[-3:] = False
        keep[:, :3] = keep[:, -3:] = False
        moved = changed_pixels(raw, cleaned)
        margins.append(m[keep])
        changed.append(moved[keep])
        replaced.append(np.abs(cleaned - (before + after) / 2.0)[keep & moved] <= 0.5)
        around = np.pad(raw, 1, mode='edge')
        vertical = np.maximum(around[:-2, 1:-1], around[2:, 1:-1])
        both.append(np.stack([m[keep], (raw - vertical)[keep]]))
    m_all = np.concatenate(margins)
    changed_all = np.concatenate(changed)
    rule = fit_logistic(m_all, changed_all)
    table = []
    for low in np.arange(MIN_MARGIN_DN, 20.0, 1.0):
        use = (m_all >= low) & (m_all < low + 1.0)
        if use.sum() >= 10:
            table.append(
                {
                    'margin_dn': float(low),
                    'candidates': int(use.sum()),
                    'fraction_changed': float(changed_all[use].mean()),
                }
            )
    features = np.concatenate(both, axis=1)
    rows = _star_rows(star_dir, camera, frames, rule) if star_dir is not None else []
    summary = {
        'frames': len(frames),
        'blemish_pixels': int(blemish.sum()),
        'candidates': int(m_all.size),
        'changed': int(changed_all.sum()),
        'logistic': rule,
        'replaced_by_mean_of_line_neighbors_fraction': float(np.mean(np.concatenate(replaced))),
        'auc_horizontal_margin': feature_auc(features[0], changed_all),
        'auc_vertical_margin': feature_auc(features[1], changed_all),
        'fraction_changed_by_margin': table,
        'stars': summarize_stars(rows),
    }
    return summary, rows


def main() -> None:
    """Measure the rule and the star damage of each camera and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR'])
    star_root = Path(__file__).resolve().parents[1] / 'star_photometry'
    summary: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for camera, directory in CAMERAS.items():
        star_dir = star_root / directory if directory else None
        summary[camera], rows = _camera_summary(star_dir, holdings, camera)
        all_rows += rows
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'despike.json').write_text(json.dumps(summary, indent=1) + '\n')
    with open(args.out_dir / 'despike_stars.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
