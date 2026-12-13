"""The background-star count study: the simulator's star-count law against the catalogs.

A simulated scene with a ``sky_counts`` block draws faint background stars from a
cumulative count law, ``log10 N(<V) = a + b V`` stars per square degree.  This program
measures that law on the star catalogs the navigator reads, and checks it against the
stars detected in the image library's star frames.

**The catalog counts** (``catalog``).  The program reads a seeded random sample of sky
patches, each ``--side`` degrees in declination and as wide in right ascension as makes
it square on the sky, spread uniformly over the sphere.  In each patch it counts the
stars in half-magnitude bins of Johnson V: from Tycho-2 below :data:`UCAC4_MIN_V`, where
UCAC4 is incomplete, and from UCAC4 from there to :data:`FIT_MAX_V`, past which UCAC4 is
incomplete.  A UCAC4 star's Johnson V is the navigator's own
(:func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.ucac4_johnson_photometry`).
Galaxies are left out, and doubles and stars without a proper motion are kept.  The
patches are pooled in bins of galactic latitude, and the pooled cumulative densities
from :data:`FIT_MIN_V` to :data:`FIT_MAX_V`, the range where UCAC4 is complete, are
fitted with the latitude law of :func:`~spindoctor.sim.scene.truth_sky.sky_counts_law`:
``a`` and ``b`` each grow linearly with ``log10(1 / sin |lat|)``, which stops growing at
a cap latitude near the plane.  The fit is a least-squares fit of log10 of the density,
so every fitted magnitude weighs the same, and each latitude bin's model is the
area-weighted mean of the law over that bin's own patches.  The table printed after the
fit sets the observed densities beside the law's from V 6 to V 16, so the Tycho-2
columns brighter than V 10, and the YBSC count of stars brighter than V 6, show how far
the law holds past the bright end of the fit.

**The real frames** (``frames``).  For each image-library star frame, the program measures
every catalog star at an independent pointing fix
(:func:`util.star_photometry.frame_measure.measure_frame`, the measurement of the star
limit fit), and divides the number of stars predicted by the law by the number of catalog
stars detected in the frame.  The prediction is the law at the frame's galactic latitude,
integrated to the frame's depth, times the part of the frame's field of view that is not
behind a body or a ring.  The frame's depth is the magnitude at which its detection
probability reaches one half, from a logistic of fixed width (:data:`DEPTH_WIDTH_MAG`)
fitted to its own catalog stars.  The visible part of the field is the fraction of its
catalog stars that are clear of bodies and rings.  A frame whose pointing fix is not
accepted, or whose catalog query stopped at the star budget, is left out, and so are the
Voyager frames, because the simulator's Voyager plate scale is under review.  The
agreement criterion is fixed before the comparison (:data:`AGREEMENT_MEDIAN_FACTOR`,
:data:`AGREEMENT_FRAME_FACTOR`, :data:`AGREEMENT_FRAME_SHARE`).

Usage::

    python -m util.sim_realism.sim_realism_sky_counts catalog OUT.json [--patches 1500]
        [--side 1.0] [--seed 921]
    python -m util.sim_realism.sim_realism_sky_counts frames RECORDS.jsonl [--workers 4]

``catalog`` writes the patch counts and the fit to ``OUT.json`` and prints the fitted
constants and a table of observed against fitted densities.  ``frames`` measures the
library frames into ``RECORDS.jsonl`` (appending, so an interrupted run resumes) and
prints the comparison.  Both read the catalogs from ``UCAC4_PATH``, ``YBSC_PATH``, and
the SPICE star kernels, and ``frames`` reads the holdings at ``PDS3_HOLDINGS_DIR``.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
from astropy import units
from astropy.coordinates import SkyCoord
from filecache import FCPath
from numpy.typing import NDArray
from starcat import UCAC4Star, UCAC4StarCatalog
from tests.integration.sidecar import load_sidecar
from util.star_photometry import cassini_iss_star_limits, newhorizons_lorri_star_limits
from util.star_photometry.frame_measure import (
    FrameInput,
    deep_config,
    measure_frame,
    run_frames,
)

from spindoctor.nav_model.stars.catalog.catalog_helpers import ucac4_johnson_photometry
from spindoctor.obs import ObsCassiniISS, ObsNewHorizonsLORRI, ObsSnapshotInst
from spindoctor.sim.scene.truth_sky import (
    SKY_COUNTS_LATITUDE_LAW,
    SkyCountsLatitudeLaw,
    sky_counts_law,
)
from spindoctor.support.star_catalogs import get_tycho2_catalog, get_ybsc_catalog

__all__ = [
    'AGREEMENT_FRAME_FACTOR',
    'AGREEMENT_FRAME_SHARE',
    'AGREEMENT_MEDIAN_FACTOR',
    'DEPTH_WIDTH_MAG',
    'FIT_MAX_V',
    'FIT_MIN_LATITUDE_BINS',
    'FIT_MIN_V',
    'LATITUDE_BIN_EDGES_DEG',
    'MAG_BIN_EDGES',
    'UCAC4_MIN_V',
    'FrameComparison',
    'SkyPatch',
    'compare_frame',
    'fit_latitude_law',
    'frame_depth_mag',
    'law_density',
    'main',
    'pooled_cumulative',
]

FloatArray = NDArray[np.float64]

#: Edges of the magnitude bins the patches are counted in (Johnson V).
MAG_BIN_EDGES: tuple[float, ...] = tuple(float(m) for m in np.arange(5.0, 16.01, 0.5))

#: The faintest-starting bin counted from Tycho-2 ends here; from here on, UCAC4 counts.
UCAC4_MIN_V = 10.0

#: The brightest cumulative magnitude fitted, about where UCAC4 becomes complete.
FIT_MIN_V = 10.0

#: The faintest cumulative magnitude fitted, about where UCAC4 stops being complete.
FIT_MAX_V = 16.0

#: Edges of the galactic-latitude bins the patches are pooled in (absolute degrees).
LATITUDE_BIN_EDGES_DEG: tuple[float, ...] = (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90)

#: A pooled cell with fewer stars than this is left out of the fit.
FIT_MIN_STARS = 5

#: The fewest latitude bins with patches that the fit accepts.  Each bin measures one
#: ``a`` and one ``b``, and the law has five constants.
FIT_MIN_LATITUDE_BINS = 4

#: The width of the logistic that gives a real frame's depth, in magnitudes.
DEPTH_WIDTH_MAG = 0.3

#: The real-frame check passes when the median predicted-to-detected ratio is within
#: this factor of 1 ...
AGREEMENT_MEDIAN_FACTOR = 1.5

#: ... and at least :data:`AGREEMENT_FRAME_SHARE` of the frames have a ratio within this
#: factor of 1.
AGREEMENT_FRAME_FACTOR = 2.0

#: The share of frames that must agree within :data:`AGREEMENT_FRAME_FACTOR`.
AGREEMENT_FRAME_SHARE = 2.0 / 3.0

#: The image-library classes whose frames are star fields.
LIBRARY_STAR_CLASSES = ('star_dominated', 'stars_plus_body', 'two_bright_stars_no_body')

#: The library's directory of frame sidecars.
LIBRARY_DIR = Path('tests/integration/image_library/images')


@dataclass(frozen=True)
class SkyPatch:
    """One sampled sky patch and its star counts.

    Parameters:
        ra_deg: Right ascension of the patch center.
        dec_deg: Declination of the patch center.
        glat_deg: Galactic latitude of the patch center.
        area_deg2: The patch's solid angle in square degrees.
        counts: Stars in each bin of :data:`MAG_BIN_EDGES`.
        ybsc_bright: YBSC stars brighter than V 6 in the patch.
    """

    ra_deg: float
    dec_deg: float
    glat_deg: float
    area_deg2: float
    counts: tuple[int, ...]
    ybsc_bright: int


def law_density(law: SkyCountsLatitudeLaw, vmag: float, glat_deg: FloatArray) -> FloatArray:
    """Return the law's cumulative density at one magnitude and many latitudes.

    Parameters:
        law: The latitude law.
        vmag: The magnitude.
        glat_deg: Galactic latitudes in degrees.

    Returns:
        Stars per square degree brighter than ``vmag``.
    """
    pairs = [sky_counts_law(float(lat), law=law) for lat in np.atleast_1d(glat_deg)]
    return np.array([10.0 ** (a + b * vmag) for a, b in pairs])


def pooled_cumulative(
    patches: Sequence[SkyPatch], fit_mags: Sequence[float]
) -> list[tuple[list[SkyPatch], FloatArray, FloatArray]]:
    """Pool patches by galactic latitude into cumulative counts.

    Parameters:
        patches: The sampled patches.
        fit_mags: Cumulative magnitudes, each a bin edge of :data:`MAG_BIN_EDGES`.

    Returns:
        One entry per bin of :data:`LATITUDE_BIN_EDGES_DEG` holding patches: the bin's
        patches, the stars brighter than each of ``fit_mags``, and the bin's area in
        square degrees (one value).
    """
    edges = np.array(MAG_BIN_EDGES)
    out = []
    for lo, hi in itertools.pairwise(LATITUDE_BIN_EDGES_DEG):
        # The last bin holds the poles.
        last = hi == LATITUDE_BIN_EDGES_DEG[-1]
        members = [
            p for p in patches if lo <= abs(p.glat_deg) < hi or (last and abs(p.glat_deg) == hi)
        ]
        if not members:
            continue
        counts = np.sum([p.counts for p in members], axis=0)
        cum = np.array([counts[: int(np.argmin(np.abs(edges - m)))].sum() for m in fit_mags])
        area = np.array([sum(p.area_deg2 for p in members)])
        out.append((members, cum.astype(np.float64), area))
    return out


def fit_latitude_law(
    patches: Sequence[SkyPatch], fit_mags: Sequence[float]
) -> tuple[SkyCountsLatitudeLaw, float]:
    """Fit the latitude law to pooled patch counts.

    Parameters:
        patches: The sampled patches.
        fit_mags: Cumulative magnitudes fitted, each a bin edge of :data:`MAG_BIN_EDGES`.

    Returns:
        The fitted law and the RMS residual of log10 of the density.

    Raises:
        ValueError: If fewer than :data:`FIT_MIN_LATITUDE_BINS` latitude bins hold a
            fitted cell with at least :data:`FIT_MIN_STARS` stars, too few to separate the
            law's five constants.
    """
    pools = pooled_cumulative(patches, fit_mags)
    # A bin counts only when the fit keeps at least one of its cells.
    filled = sum(1 for _, cum, _ in pools if cum.max() >= FIT_MIN_STARS)
    if filled < FIT_MIN_LATITUDE_BINS:
        raise ValueError(
            f'the fit needs counts in at least {FIT_MIN_LATITUDE_BINS} latitude bins, '
            f'and these fill {filled}'
        )
    mags = np.array(fit_mags)

    def residuals(p: FloatArray) -> FloatArray:
        law = SkyCountsLatitudeLaw(
            a_pole=p[0], a_per_dex=p[1], b_pole=p[2], b_per_dex=p[3], cap_deg=p[4]
        )
        res = []
        for members, cum, area in pools:
            lat = np.array([m.glat_deg for m in members])
            weight = np.array([m.area_deg2 for m in members])
            for k, mag in enumerate(mags):
                if cum[k] < FIT_MIN_STARS:
                    continue
                model = float(np.sum(weight * law_density(law, float(mag), lat)) / area[0])
                res.append(math.log10(cum[k] / area[0]) - math.log10(model))
        return np.array(res)

    start = np.array([-1.2, -1.2, 0.23, 0.17, 9.0])
    result = scipy.optimize.least_squares(
        residuals, start, bounds=([-10, -10, 0, -1, 0.5], [10, 10, 1, 1, 45])
    )
    p = result.x
    law = SkyCountsLatitudeLaw(
        a_pole=float(p[0]),
        a_per_dex=float(p[1]),
        b_pole=float(p[2]),
        b_per_dex=float(p[3]),
        cap_deg=float(p[4]),
    )
    return law, float(np.sqrt(np.mean(result.fun**2)))


def _count_patch(ra_deg: float, dec_deg: float, side_deg: float) -> tuple[list[int], int, float]:
    """Count one patch's stars from Tycho-2, UCAC4, and YBSC.

    Parameters:
        ra_deg: Right ascension of the patch's west edge.
        dec_deg: Declination of the patch center.
        side_deg: The patch's side in declination.

    Returns:
        The counts in each bin of :data:`MAG_BIN_EDGES`, the YBSC count brighter than V 6,
        and the patch's width in right ascension in degrees.
    """
    width = side_deg / math.cos(math.radians(dec_deg))
    box = (
        math.radians(ra_deg),
        math.radians(ra_deg + width),
        math.radians(dec_deg - side_deg / 2),
        math.radians(dec_deg + side_deg / 2),
    )
    tycho = [
        float(s.vmag)
        for s in get_tycho2_catalog().find_stars(*box, allow_double=True, allow_galaxy=False)
        if s.vmag is not None and s.vmag < UCAC4_MIN_V
    ]
    ucac4 = []
    for s in UCAC4StarCatalog().find_stars(
        *box, allow_double=True, allow_galaxy=False, require_clean=False, require_pm=False
    ):
        if not isinstance(s, UCAC4Star) or s.vmag is None:
            continue
        v = ucac4_johnson_photometry(s)[0]
        if v >= UCAC4_MIN_V:
            ucac4.append(v)
    # A star brighter than the first edge counts in the first bin, so cumulative counts
    # hold every star.
    vmags = np.maximum(np.array(tycho + ucac4), MAG_BIN_EDGES[0])
    counts, _ = np.histogram(vmags, bins=np.array(MAG_BIN_EDGES))
    ybsc = sum(
        1 for s in get_ybsc_catalog().find_stars(*box) if s.vmag is not None and s.vmag < 6.0
    )
    return [int(c) for c in counts], ybsc, width


def sample_patches(n_patches: int, side_deg: float, seed: int) -> list[SkyPatch]:
    """Count stars in a seeded random sample of sky patches.

    Parameters:
        n_patches: How many patches.
        side_deg: The side of each patch in declination, in degrees.
        seed: The sample's random seed.

    Returns:
        The patches.
    """
    rng = np.random.default_rng(seed)
    patches = []
    for _ in range(n_patches):
        dec = math.degrees(math.asin(rng.uniform(-1.0, 1.0)))
        dec = min(max(dec, -89.0 + side_deg), 89.0 - side_deg)
        ra_west = float(rng.uniform(0.0, 360.0))
        counts, ybsc, width = _count_patch(ra_west, dec, side_deg)
        width = min(width, 360.0 - ra_west)
        area = (
            math.radians(width)
            * (
                math.sin(math.radians(dec + side_deg / 2))
                - math.sin(math.radians(dec - side_deg / 2))
            )
            * (180.0 / math.pi) ** 2
        )
        center = SkyCoord(ra=(ra_west + width / 2) * units.deg, dec=dec * units.deg, frame='icrs')
        patches.append(
            SkyPatch(
                ra_deg=ra_west + width / 2,
                dec_deg=dec,
                glat_deg=float(center.galactic.b.deg),
                area_deg2=area,
                counts=tuple(counts),
                ybsc_bright=ybsc,
            )
        )
    return patches


def frame_depth_mag(vmags: Sequence[float], detected: Sequence[bool]) -> float | None:
    """Return the magnitude at which a frame's detection probability reaches one half.

    The probability is a logistic in magnitude of width :data:`DEPTH_WIDTH_MAG`, and its
    midpoint is the maximum-likelihood fit to the frame's catalog stars.

    Parameters:
        vmags: The catalog magnitudes of the frame's stars.
        detected: Whether each star was detected.

    Returns:
        The depth, or None unless the frame has at least one detected and one undetected
        star.
    """
    m = np.asarray(vmags, dtype=np.float64)
    d = np.asarray(detected, dtype=bool)
    if not d.any() or d.all():
        return None

    def nll(m50: float) -> float:
        p = 1.0 / (1.0 + np.exp((m - m50) / DEPTH_WIDTH_MAG))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.sum(np.where(d, np.log(p), np.log(1 - p))))

    result = scipy.optimize.minimize_scalar(
        nll, bounds=(float(m.min()) - 3, float(m.max()) + 3), method='bounded'
    )
    return float(result.x)


@dataclass(frozen=True)
class FrameComparison:
    """One library frame's detected and predicted star counts.

    Parameters:
        image_id: The frame.
        glat_deg: The galactic latitude of its center.
        depth_mag: Its depth (see :func:`frame_depth_mag`).
        visible_deg2: The part of its field of view not behind a body or ring.
        detected: Distinct peaks detected at the frame's catalog stars.
        predicted: Stars brighter than the depth in the visible field, as predicted by the law.
    """

    image_id: str
    glat_deg: float
    depth_mag: float
    visible_deg2: float
    detected: int
    predicted: float

    @property
    def ratio(self) -> float:
        """Return the predicted-to-detected ratio."""
        return self.predicted / self.detected if self.detected else math.inf


def compare_frame(
    record: dict[str, Any], *, law: SkyCountsLatitudeLaw = SKY_COUNTS_LATITUDE_LAW
) -> FrameComparison | None:
    """Compare one measured frame's detected stars with the law.

    Parameters:
        record: The frame's measurement record, with ``pixel_area_deg2`` added.
        law: The latitude law.

    Returns:
        The comparison, or None when the frame's fix was not accepted, its catalog query
        stopped at the star budget, or its depth is undefined.
    """
    stars = record.get('stars')
    # A catalog query that stopped at the star budget lists too few stars for the counts.
    if not stars or record['budget_reached']:
        return None
    clear = [s for s in stars if not s['occluded']]
    measured = sorted(
        (s for s in clear if 'detected' in s and s['vmag'] is not None), key=lambda s: s['vmag']
    )
    # Two blended catalog stars can both find one peak.  The peak goes to the brighter
    # star, and the fainter one counts as undetected, in the depth fit and in the count.
    claimed: set[tuple[float, float]] = set()
    detected = []
    for s in measured:
        peak = (s.get('peak_v'), s.get('peak_u'))
        detected.append(bool(s['detected']) and peak not in claimed)
        if detected[-1]:
            claimed.add(peak)
    depth = frame_depth_mag([s['vmag'] for s in measured], detected)
    if depth is None:
        return None
    edge = int(record['edge_px'])
    size_v, size_u = record['shape']
    field = (size_v - 2 * edge) * (size_u - 2 * edge) * float(record['pixel_area_deg2'])
    visible = field * len(clear) / len(stars)
    a, b = sky_counts_law(float(record['galactic_latitude']), law=law)
    return FrameComparison(
        image_id=str(record['frame']['image_id']),
        glat_deg=float(record['galactic_latitude']),
        depth_mag=depth,
        visible_deg2=visible,
        detected=len(claimed),
        predicted=visible * 10.0 ** (a + b * depth),
    )


def library_frames() -> list[FrameInput]:
    """Return the image library's Cassini ISS and LORRI star frames.

    Returns:
        One frame per sidecar of :data:`LIBRARY_STAR_CLASSES`, with the mission in
        ``extra``; the readout mode and the exposure are filled in by the measurement.
    """
    # FCPath keeps a remote holdings root (an https URL) intact.
    holdings = FCPath(os.environ['PDS3_HOLDINGS_DIR'])
    frames = []
    for cls in LIBRARY_STAR_CLASSES:
        for path in sorted((LIBRARY_DIR / cls).glob('*.yaml')):
            sidecar = load_sidecar(path)
            if sidecar.mission not in ('COISS', 'NHLORRI'):
                continue
            frames.append(
                FrameInput(
                    image_id=sidecar.image_id,
                    path=(holdings / sidecar.image_url.removeprefix('pds3://')).as_posix(),
                    camera=sidecar.camera,
                    filter_name=sidecar.filter_combo,
                    gain_state='',
                    mode='',
                    texp=0.0,
                    extra={'mission': sidecar.mission},
                )
            )
    return frames


def measure_library_frame(frame: FrameInput) -> dict[str, Any]:
    """Measure one library frame (the pool worker).

    Parameters:
        frame: The frame (see :func:`library_frames`).

    Returns:
        The measurement record, with the frame's pixel solid angle (``pixel_area_deg2``)
        and the measurement's edge margin (``edge_px``).
    """
    obs: ObsSnapshotInst
    if frame.extra['mission'] == 'COISS':
        config = deep_config(cassini_iss_star_limits.DEEP_MAX_STARS)
        obs = ObsCassiniISS.from_file(frame.path, config=config)
        mode = {1024: 'FULL', 512: 'SUM2', 256: 'SUM4'}[int(np.asarray(obs.data).shape[0])]
        params = cassini_iss_star_limits.PARAMS[(frame.camera, mode)]
    else:
        config = deep_config(newhorizons_lorri_star_limits.DEEP_MAX_STARS)
        obs = ObsNewHorizonsLORRI.from_file(frame.path, config=config)
        mode = '1x1' if int(np.asarray(obs.data).shape[0]) == 1024 else '4x4'
        params = newhorizons_lorri_star_limits.PARAMS_BY_BINNING[mode]
    frame = dataclasses.replace(frame, mode=mode, texp=float(obs.texp))
    record = measure_frame(obs, frame, params, config=config)
    # Every FOV built by the camera readers is a FlatFOV or a subclass, which carries uv_scale.
    scale = obs.fov.uv_scale.vals  # type: ignore[attr-defined]
    record['pixel_area_deg2'] = float(abs(scale[0] * scale[1])) * (180.0 / math.pi) ** 2
    record['edge_px'] = params.edge_px
    return record


def _print_fit(patches: Sequence[SkyPatch], law: SkyCountsLatitudeLaw, rms: float) -> None:
    """Print the fitted constants and the observed against fitted densities.

    Parameters:
        patches: The sampled patches.
        law: The fitted law.
        rms: The fit's RMS residual in dex.
    """
    print(json.dumps(asdict(law), indent=2))
    print(f'RMS residual: {rms:.3f} dex over V {FIT_MIN_V:g} to {FIT_MAX_V:g}')
    mags = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    print(
        '|lat| bin  patches  '
        + '  '.join(f'V<{m:<4g} obs/law' for m in mags)
        + '  YBSC V<6 obs/law'
    )
    for members, cum, area in pooled_cumulative(patches, mags):
        lat = np.array([m.glat_deg for m in members])
        weight = np.array([m.area_deg2 for m in members])
        cells = []
        for k, mag in enumerate(mags):
            model = float(np.sum(weight * law_density(law, mag, lat)) / area[0])
            cells.append(f'{cum[k] / area[0]:7.2f}/{model:<7.2f}')
        ybsc = sum(m.ybsc_bright for m in members) / area[0]
        model6 = float(np.sum(weight * law_density(law, 6.0, lat)) / area[0])
        lo = min(abs(m.glat_deg) for m in members)
        hi = max(abs(m.glat_deg) for m in members)
        print(
            f'{lo:4.1f}-{hi:4.1f}  {len(members):6d}  '
            + '  '.join(cells)
            + f'  {ybsc:6.3f}/{model6:.3f}'
        )


def _print_frames(rows: Iterable[FrameComparison]) -> None:
    """Print the real-frame comparison and its verdict against the preset criterion.

    Parameters:
        rows: The frames compared.
    """
    rows = list(rows)
    print('image_id                      |lat|  depth  visible_deg2  detected  predicted  ratio')
    for r in rows:
        print(
            f'{r.image_id:28s} {abs(r.glat_deg):5.1f}  {r.depth_mag:5.2f}  {r.visible_deg2:12.5f}'
            f'  {r.detected:8d}  {r.predicted:9.1f}  {r.ratio:5.2f}'
        )
    ratios = np.array([r.ratio for r in rows])
    median = float(np.median(ratios))
    share = float(
        np.mean((ratios <= AGREEMENT_FRAME_FACTOR) & (ratios >= 1 / AGREEMENT_FRAME_FACTOR))
    )
    passed = (1 / AGREEMENT_MEDIAN_FACTOR <= median <= AGREEMENT_MEDIAN_FACTOR) and (
        share >= AGREEMENT_FRAME_SHARE
    )
    print(
        f'{len(rows)} frames: median ratio {median:.2f} (criterion within '
        f'{AGREEMENT_MEDIAN_FACTOR:g}x), {share:.0%} within {AGREEMENT_FRAME_FACTOR:g}x '
        f'(criterion {AGREEMENT_FRAME_SHARE:.0%}): {"PASS" if passed else "FAIL"}'
    )


def main() -> None:
    """Run the catalog fit or the real-frame check."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    cat = sub.add_parser('catalog', help='Count catalog stars and fit the law')
    cat.add_argument('out', type=Path)
    cat.add_argument('--patches', type=int, default=1500)
    cat.add_argument('--side', type=float, default=1.0)
    cat.add_argument('--seed', type=int, default=921)
    frames = sub.add_parser('frames', help='Compare the law with the library star frames')
    frames.add_argument('records', type=Path)
    frames.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    fit_mags = [m for m in MAG_BIN_EDGES if FIT_MIN_V <= m <= FIT_MAX_V]
    if args.command == 'catalog':
        patches = sample_patches(args.patches, args.side, args.seed)
        law, rms = fit_latitude_law(patches, fit_mags)
        args.out.write_text(
            json.dumps(
                {'law': asdict(law), 'rms_dex': rms, 'patches': [asdict(p) for p in patches]}
            )
        )
        _print_fit(patches, law, rms)
        return
    run_frames(library_frames(), measure_library_frame, args.records, workers=args.workers)
    records = [json.loads(line) for line in args.records.read_text().splitlines() if line]
    rows = [c for c in (compare_frame(r) for r in records if 'error' not in r) if c is not None]
    _print_frames(rows)


if __name__ == '__main__':
    main()
