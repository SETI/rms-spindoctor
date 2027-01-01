"""Realism-match runner: sim vs real, per instrument, FOMs 1-7.

Compares the image-library cohort against matched simulated frames on the
seven figures of merit:

1. Sky-region noise statistics (paired-difference sigma, noise vs signal,
   sky power spectrum), with the sky patches restricted to those on dark sky
   in both the real and the matched frame
   (:func:`~util.sim_realism.sim_realism_sky.pair_sky`).
2. Star-cutout radial profiles / encircled energy where the cohort has
   star frames.
3. Normalized limb profiles, 10-90% rise widths, and gradient-peak offsets
   from the silhouette, binned by resolution and phase.
   Every resolved moon of a calibrated frame also enters the photometric-law
   study, which renders twins of its disc under every law and compares how the
   brightness falls across it (:mod:`util.sim_realism.sim_realism_laws`).
4. Ring-edge profiles and rise widths (Cassini).
5. Exposure-stratified dynamic-range statistics (never unstratified).
6. Artifact rates vs the catalog defaults.
7. Technique-diagnostic values on matched scene/frame pairs -- READ-ONLY:
   reported for the record and never a tuning target, because FOM 7 is
   built from the navigator's own outputs and tuning against it would
   re-admit circularity through parameter fitting.

Every real frame gets one matched sim frame (same instrument chain, same
exposure, same content class; see :mod:`util.sim_realism.sim_realism_scenes`),
and both sides run identical extraction (:mod:`util.sim_realism.sim_realism_support`).
The scalar divergence per figure of merit is the Wasserstein-1 distance (W1,
quantile-clipped, real-IQR-normalized); curve kinds (sky PSD, star / limb / ring
profiles) get the density-W1 between the frame-averaged curves.  Where a cohort cannot
support a statistic, the summary labels it rather than reporting a fake
distribution.

Run it on demand, from the root of the checkout.  Nothing in the test suite or in CI
runs it::

    python -m util.sim_realism.sim_realism [--instrument coiss_calib_nac]
        [--max-frames N] [--skip-fom7] [--skip-law-study]

Requires ``PDS3_HOLDINGS_DIR`` (and star-catalog env vars for the star
frames).  Full-cohort runtime is dominated by the navigator's feature
extraction on the real frames; see the dev guide's realism section for the
measured figure.  Figures land in ``docs/simulator_report/_figures/`` and
the JSON summary in ``util/sim_realism/realism_results/``.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from tests.integration.checkout_guard import require_checkout_package
from tests.integration.sidecar import LibraryRoot, Sidecar, load_sidecar
from util.sim_realism.artifact_rates import (
    ArtifactRates,
    split_stationary_spikes,
)
from util.sim_realism.divergence import (
    W1Result,
    cohort_support,
    w1_between_densities,
    w1_divergence,
)
from util.sim_realism.dynamic_range import stratify_by_exposure
from util.sim_realism.sim_realism_body import offset_backplane, real_body, saturation_level
from util.sim_realism.sim_realism_laws import (
    LawStudy,
    LawStudyInputs,
    StudyFrame,
    run_law_study,
)
from util.sim_realism.sim_realism_laws_discs import FrameBodies, collect_real_discs
from util.sim_realism.sim_realism_limb_peak import (
    LimbPeakBin,
    LimbSelection,
    compare_limb_peaks,
    limb_peak_refusals,
    matched_orientation,
    matched_silhouette_offsets,
    pair_limb_peaks,
    real_silhouette_offsets,
)
from util.sim_realism.sim_realism_scenes import (
    RING_CLASSES,
    STAR_CLASSES,
    RingPlacementError,
    matched_scene,
    matched_subject_bodies,
)
from util.sim_realism.sim_realism_sky import SkyPair, code_step_model, pair_sky, twins_have_sky
from util.sim_realism.sim_realism_support import (
    FrameSamples,
    diagnostic_rows,
    extract_feature_samples,
    extract_pixel_samples,
    frame_settings_reader,
    mean_curve_density,
    prepare_frame_features,
    twin_body_model,
)
from util.sim_realism.sim_realism_twin_stars import catalog_twin_stars

from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import LimbPolyline
from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs import ObsSnapshotInst
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.catalog import instrument_entry, realism_cohort_instruments
from spindoctor.sim.instruments.resolvers import (
    resolve_calibration_polarizer_factor,
    resolve_data_units,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.image_class import missing_data_marker
from spindoctor.support.memory import release_transient_memory

__all__ = [
    'FrameRecord',
    'InstrumentComparison',
    'RealismResults',
    'pool_frame_pairs',
    'run_realism_match',
    'sample_twins',
]

# (mission, spacecraft or None, camera) -> sim instrument whose signal chain and units match the
# cohort's products: each instrument config entry's realism_cohort.
INSTRUMENT_FOR: dict[tuple[str, str | None, str], str] = realism_cohort_instruments()


# Scene classes -> NavModel globs for the feature FOMs.  Classes
# absent here contribute pixel statistics only.  body_irregular and
# below_resolution_body are deliberately excluded from FOM 3: an ellipsoid
# model's limb against an irregular body measures shape-model error, not
# forward-model fidelity.
_STAR_MODELS = ['stars']
_BODY_MODELS = ['body:*']
_RING_MODELS = ['rings:*']
# The features the production ring model emits.
_RING_FEATURE_TYPES = frozenset({NavFeatureType.RING_EDGE, NavFeatureType.RING_ANNULUS})
_TITAN_MODELS = ['titan:*']
MODELS_FOR_CLASS: dict[str, list[str]] = {
    'star_dominated': _STAR_MODELS,
    'stars_plus_body': _STAR_MODELS,
    'faint_stars': _STAR_MODELS,
    'one_bright_star_no_body': _STAR_MODELS,
    'two_bright_stars_no_body': _STAR_MODELS,
    'body_full_fov': _BODY_MODELS,
    'body_partial_overflow': _BODY_MODELS,
    'high_phase_terminator': _BODY_MODELS,
    'multi_body': _BODY_MODELS,
    'ring_only_flat': _RING_MODELS,
    'ring_only_curved': _RING_MODELS,
    'ring_plus_body': _RING_MODELS + _BODY_MODELS,
    # Titan frames: the haze model's own envelope, so the limb FOM measures
    # forward-model fidelity on a hazy body rather than on a hard limb the
    # body model would predict for it.
    'titan_haze': _TITAN_MODELS,
}

# FOM 7 matched pairs: one frame per class per instrument, capped so the
# runner's navigation cost stays a handful of frames per instrument.
FOM7_CLASSES: tuple[str, ...] = ('star_dominated', 'body_full_fov', 'ring_only_flat')
FOM7_MAX_PAIRS_PER_INSTRUMENT = 3

# Which sample-kind and curve-kind prefixes belong to which figure of merit (for
# support labeling and reporting).
FOM_KIND_PREFIXES: dict[str, tuple[str, ...]] = {
    'fom1_noise': ('sky_sigma', 'sky_mean_minus_floor', 'signal_sigma', 'sky_psd'),
    'fom2_psf': ('star_ee50', 'star_ee80', 'star_profile'),
    'fom3_limb': ('limb_width', 'limb_profile', 'limb_peak'),
    'fom4_ring': ('ring_edge_width', 'ring_radial_profile'),
    'fom5_dynrange': ('frac_saturated', 'frac_near_floor', 'signal_p95', 'signal_p99'),
    'fom6_artifacts': ('artifact_',),
}


@dataclass
class FrameRecord:
    """One cohort frame's matching metadata.

    Parameters:
        image_id: Sidecar image_id.
        scene_class: Sidecar primary scene tag.
        instrument: Matched sim instrument name.
        exposure_sec: Frame exposure (sidecar, falling back to the label).
        stratum: Exposure-stratum label.
        offset_vu: Operator-verified ground-truth offset ``(dv, du)``.
        diameter_px: Largest body's predicted apparent diameter (limb
            frames; default where no body model was built).
        phase_angle_deg: That body's phase angle.
        normal_albedo: That body's normal albedo, measured from the disc of a
            calibrated frame whose disc is not clipped, else None.
        limb_emitted: Whether the navigator placed that body's limb in the real
            frame; the matched frame's limb is measured only when it did.
        body_name: That body, as SPICE knows it, or None without one.
        frame_shape_vu: The frame's (v, u) shape.
        filter_name: The frame's filter combination (``'CL1+CL2'``) on a
            camera the sim's filter catalog covers, else None.
        gain_state: The frame's gain state when its mission's label reader
            reads one, else None.
        quantization: ``'sqrt_lut'`` for a frame downlinked through a
            companding table, modeled by the camera's default downlink table,
            else None.
        sun_distance_au: The frame's distance from the Sun in AU when its mission's
            label reader gives one, for the matched scene to state; else None.
        bias_dn: The frame's bias in raw DN when its mission's reader gives one, for the
            matched scene to state; else None.
        calibrated_sky_dn: The frame's far-sky level in raw DN when its mission's reader
            gives one, for the matched scene to state as its sky level; else None.
        lossy_compression: Whether the frame was downlinked with lossy compression,
            which the sim does not draw.  Its sky is left out of the pairing.
        stars: For a star frame, its catalog stars as the twin's scene star
            entries, at the frame's verified offset; else None.
        sky_counts: For a star frame, the twin's ``sky_counts`` block of the stars fainter
            than the catalog's limit; None when the twin has none.
        limb_directions_deg: When the real frame's limb gave a gradient peak, the
            directions of the vertices its fit kept, which the matched frame's limb is
            measured over; else None.
        limb_width_directions_deg: The directions of the real limb's vertices that gave
            rise widths, which the matched frame's widths are taken near; empty when the
            real frame gave none.
        light_deg: The in-image direction the light comes from on the real body, in
            degrees (0 from the top of the image, 90 from the right), which the matched body
            is lit from; None when the real frame has no body in view.
        body_center_vu: The real body's center in the image as a pixel-corner position,
            moved by the verified offset.  The matched body is placed there.  None when the
            real frame has no body in view.
        saturation_measured: Whether the real frame's saturated fraction is measured, which
            it is not on a calibrated product or a bias-subtracted one whose bias is
            unrecorded; the matched frame's is then left out too.
    """

    image_id: str
    scene_class: str
    instrument: str
    exposure_sec: float
    stratum: str
    offset_vu: tuple[float, float]
    diameter_px: float = 150.0
    phase_angle_deg: float = 45.0
    normal_albedo: float | None = None
    limb_emitted: bool = True
    body_name: str | None = None
    frame_shape_vu: tuple[int, int] = (512, 512)
    filter_name: str | None = None
    gain_state: int | None = None
    quantization: str | None = None
    lossy_compression: bool = False
    sun_distance_au: float | None = None
    bias_dn: float | None = None
    calibrated_sky_dn: float | None = None
    stars: list[dict[str, Any]] | None = None
    sky_counts: dict[str, Any] | None = None
    limb_directions_deg: tuple[float, ...] | None = None
    limb_width_directions_deg: tuple[float, ...] = ()
    light_deg: float | None = None
    body_center_vu: tuple[float, float] | None = None
    saturation_measured: bool = True


@dataclass
class InstrumentComparison:
    """Pooled real and sim samples plus divergences for one instrument.

    Parameters:
        instrument: Sim instrument name.
        records: The cohort frames compared.
        real: Pooled real-side samples and curves.
        sim: Pooled sim-side samples and curves.
        divergences: Per-sample-kind W1 results.
        curve_divergences: Per-curve-kind density-W1 results between the
            frame-averaged real and sim curves (sky PSD, star profile,
            limb / ring profiles).
        limb_bins_real_only: FOM 3 strata populated only on the real side
            (no sim counterpart; excluded from the pooled statistic and
            disclosed in the report).
        limb_bins_sim_only: FOM 3 strata populated only on the sim side.
        frame_kinds: Per side (``'real'``, ``'sim'``), each frame's sample and
            curve kinds once its sky has been paired, in the records' order.
        fom_frames: Per side, the number of frames contributing to each figure
            of merit.
        fom_support: Cohort-support label per figure of merit, from the side
            with fewer contributing frames.
        kind_frames: Per side, the number of frames contributing to each sample
            and curve kind.
        kind_support: Cohort-support label per sample and curve kind, from the
            side with fewer contributing frames.
        fom7_rows: Read-only technique-diagnostic rows from the matched
            navigation pairs.
        sky_pairs: Per frame, how its FOM 1 sky patches compared with the
            matched frame's.
        limb_peaks: Per FOM 3 stratum, the limb gradient-peak comparison.
        limb_peak_refusals: Why each frame whose limb was measured gave no gradient
            peak (:func:`~util.sim_realism.sim_realism_limb_peak.limb_peak_refusals`).
        twins_without_rings: The image_ids of the ring frames whose twin could not be
            placed or gave no ring feature to the production ring model.  Each pair is left
            out of both sides.
    """

    instrument: str
    records: list[FrameRecord] = field(default_factory=list)
    real: FrameSamples = field(default_factory=FrameSamples)
    sim: FrameSamples = field(default_factory=FrameSamples)
    divergences: dict[str, W1Result] = field(default_factory=dict)
    curve_divergences: dict[str, W1Result] = field(default_factory=dict)
    limb_bins_real_only: list[str] = field(default_factory=list)
    limb_bins_sim_only: list[str] = field(default_factory=list)
    frame_kinds: dict[str, list[frozenset[str]]] = field(
        default_factory=lambda: {'real': [], 'sim': []}
    )
    fom_frames: dict[str, dict[str, int]] = field(default_factory=dict)
    fom_support: dict[str, str] = field(default_factory=dict)
    kind_frames: dict[str, dict[str, int]] = field(default_factory=dict)
    kind_support: dict[str, str] = field(default_factory=dict)
    fom7_rows: list[dict[str, Any]] = field(default_factory=list)
    sky_pairs: list[SkyPair] = field(default_factory=list)
    limb_peaks: dict[str, LimbPeakBin] = field(default_factory=dict)
    limb_peak_refusals: list[dict[str, str]] = field(default_factory=list)
    twins_without_rings: list[str] = field(default_factory=list)
    real_rates: list[ArtifactRates] = field(default_factory=list)
    sim_rates: list[ArtifactRates] = field(default_factory=list)
    spike_split_real: tuple[float, float] = (float('nan'), float('nan'))
    spike_split_sim: tuple[float, float] = (float('nan'), float('nan'))


@dataclass
class RealismResults:
    """The full realism-match output across instruments.

    Parameters:
        comparisons: Per-instrument comparison, keyed by instrument name.
        runtime_sec: Wall-clock runtime of the match.
        law_study: The photometric-law study, or None when it did not run or found
            no disc (:mod:`util.sim_realism.sim_realism_laws`).
    """

    comparisons: dict[str, InstrumentComparison]
    runtime_sec: float
    law_study: LawStudy | None = None


def _resolve_image_url(url: str) -> Any:
    """Resolve a sidecar's opaque pds3:// URL against the holdings root."""
    from filecache import FCPath

    if url.startswith('pds3://'):
        holdings_root = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
        return FCPath(f'{holdings_root}/{url[len("pds3://") :]}')
    return FCPath(url)


def _load_real_obs(sidecar: Sidecar) -> ObsSnapshotInst:
    """Load the real observation behind one sidecar."""
    from tests.integration.test_autonomous_nav import _MISSION_TO_OBS_CLASS

    obs_class = _MISSION_TO_OBS_CLASS[sidecar.mission]
    return cast(ObsSnapshotInst, obs_class.from_file(_resolve_image_url(sidecar.image_url)))


def discover_cohort() -> dict[str, list[Sidecar]]:
    """Group the sidecars of the library and its realism-only set by matched sim instrument.

    A frame tagged ``titan`` is left out: the matched scene draws a hard-limbed body, and
    the production body model leaves Titan out, so the match has no haze-aware scene to
    compare it with.
    """
    cohort: dict[str, list[Sidecar]] = {}
    for path in LibraryRoot().discover_all_sidecar_paths():
        sidecar = load_sidecar(path)
        if 'titan' in sidecar.scene_tags:
            continue
        instrument = INSTRUMENT_FOR.get((sidecar.mission, sidecar.spacecraft, sidecar.camera))
        if instrument is not None:
            cohort.setdefault(instrument, []).append(sidecar)
    for sidecars in cohort.values():
        sidecars.sort(key=lambda s: s.image_id)
    return cohort


def _stratum_label(exposure_sec: float | None) -> str:
    """The exposure-stratum label for one frame."""
    strata = stratify_by_exposure([exposure_sec])
    return next(iter(strata))


def _frame_samples_real(
    sidecar: Sidecar, instrument: str, *, study: LawStudyInputs | None = None
) -> tuple[FrameSamples, FrameRecord, ArtifactRates] | None:
    """Extract every sample the FOMs need from one real frame.

    A frame whose reader gives a reason to leave it out warns with the reason and
    returns None, so no pair is matched in a different filter.

    A calibrated frame's moons are also measured for the photometric-law study when
    ``study`` is given.
    """
    obs = _load_real_obs(sidecar)
    exposure = sidecar.exposure_time_sec
    if exposure is None:
        exposure = float(getattr(obs, 'texp', 1.0))
    stratum = _stratum_label(exposure)
    scene_class = sidecar.primary_scene_tag
    offset = (sidecar.ground_truth.offset_dv_px, sidecar.ground_truth.offset_du_px)
    record = FrameRecord(
        image_id=sidecar.image_id,
        scene_class=scene_class,
        instrument=instrument,
        exposure_sec=float(exposure),
        stratum=stratum,
        offset_vu=offset,
        frame_shape_vu=(int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1])),
    )
    data = np.asarray(obs.data, dtype=np.float64)
    saturation = saturation_level(instrument)
    clipped = data >= saturation if np.isfinite(saturation) else None
    reader = frame_settings_reader(sidecar.mission)
    silhouette_radii_km: Mapping[str, tuple[float, float, float]] = {}
    sky_if: float | None = None
    if reader is not None:
        # Matching content, not tuning: the sim renders the frame's own filter
        # throughput, gain state, and downlink table, so its DN-to-I/F scale
        # and quantization step are the real product's.
        settings = reader(
            obs,
            image_id=sidecar.image_id,
            instrument=instrument,
            image_path=_resolve_image_url(sidecar.image_url),
        )
        if settings.excluded_reason is not None:
            warnings.warn(f'left out of the match: {settings.excluded_reason}', stacklevel=2)
            return None
        record.filter_name = settings.filter_name
        record.gain_state = settings.gain_state
        record.quantization = settings.quantization
        record.lossy_compression = settings.lossy_compression
        record.sun_distance_au = settings.sun_distance_au
        record.bias_dn = settings.bias_dn
        record.calibrated_sky_dn = settings.calibrated_sky_dn
        sky_if = settings.calibrated_sky_if
        silhouette_radii_km = settings.silhouette_radii_km
        # A bias-subtracted product clips at the camera's full scale less that bias.
        saturation = saturation_level(instrument, bias_subtracted_dn=settings.bias_subtracted_dn)
        clipped = data >= saturation if np.isfinite(saturation) else None
        if clipped is None:
            clipped = settings.clipped
    calibrated = resolve_data_units(instrument) == 'calibrated_if'
    only_models = MODELS_FOR_CLASS.get(scene_class)
    # The law study and the largest body both read the geometry at the image's pixel
    # centers, moved by the verified offset, so one backplane serves both.
    backplane = (
        offset_backplane(obs, offset)
        if only_models is not None or (study is not None and calibrated)
        else None
    )
    if study is not None and calibrated:
        frame = StudyFrame(
            sidecar.image_id,
            instrument,
            offset,
            record.exposure_sec,
            record.frame_shape_vu,
            filter_name=record.filter_name,
            gain_state=record.gain_state,
            quantization=record.quantization,
            sun_distance_au=record.sun_distance_au,
            bias_dn=record.bias_dn,
            calibrated_sky_dn=record.calibrated_sky_dn,
            calibrated_sky_if=sky_if,
        )
        collect_real_discs(study, obs, frame, backplane=backplane, clipped=clipped)
    if scene_class in STAR_CLASSES:
        record.stars, record.sky_counts = catalog_twin_stars(
            obs, instrument=instrument, exposure_sec=float(exposure), offset_vu=offset
        )
    record.saturation_measured = bool(np.isfinite(saturation))
    samples, rates = extract_pixel_samples(
        data,
        exposure_stratum=stratum,
        saturation_level=saturation,
        marker_value=_border_marker(obs, instrument),
    )
    if only_models is not None:
        image, features, model_metadata = prepare_frame_features(obs, only_models=only_models)
        bodies = FrameBodies.of(obs, backplane, offset)
        body = real_body(
            obs,
            features,
            model_metadata,
            backplane=backplane,
            calibrated=calibrated,
            clipped=clipped,
            hidden=bodies.hidden,
            sky_if=0.0 if sky_if is None else sky_if,
            calibration_factor=resolve_calibration_polarizer_factor(instrument, record.filter_name),
        )
        if body is not None:
            record.diameter_px = body.diameter_px
            record.phase_angle_deg = body.phase_angle_deg
            record.normal_albedo = body.normal_albedo
            record.limb_emitted = body.limb_emitted
            record.body_name = body.name
        selection = None if body is None else bodies.limb_selection(body.name)
        # A clipped disc is left out of the limb statistics.  Its matched frame's limb is left
        # out too, because the matched frame's widths are taken only near the directions of
        # the real widths.
        limb_model = None if body is None else body.limb_model
        if selection is not None:
            record.light_deg = selection.orientation.light_deg
            center_v, center_u = selection.orientation.center_vu
            record.body_center_vu = (
                center_v + PIXEL_CENTER_TO_CORNER_PX,
                center_u + PIXEL_CENTER_TO_CORNER_PX,
            )
        features_real = extract_feature_samples(
            image,
            features,
            model_metadata,
            offset_vu=offset,
            extfov_margin_vu=obs.extfov_margin_vu,
            saturation_level=saturation,
            matched_model=limb_model,
            silhouette_offsets=real_silhouette_offsets(obs, radii_km=silhouette_radii_km),
            limb_peak_model=limb_model,
            limb_selection=selection,
        )
        samples.merge(features_real)
        samples.limb_peak = features_real.limb_peak
        record.limb_width_directions_deg = features_real.limb_width_directions_deg
        if samples.limb_peak is not None and samples.limb_peak.offset_px is not None:
            record.limb_directions_deg = samples.limb_peak.used_deg
    return samples, record, rates


def _matched_scene_for_record(record: FrameRecord) -> dict[str, Any]:
    """The matched scene of one cohort record."""
    return matched_scene(
        record.image_id,
        record.scene_class,
        record.instrument,
        record.exposure_sec,
        size_vu=record.frame_shape_vu,
        diameter_px=record.diameter_px,
        phase_angle_deg=record.phase_angle_deg,
        normal_albedo=record.normal_albedo,
        illumination_deg=0.0 if record.light_deg is None else record.light_deg,
        body_center_vu=record.body_center_vu,
        body_name=record.body_name,
        filter_name=record.filter_name,
        gain_state=record.gain_state,
        quantization=record.quantization,
        sun_distance_au=record.sun_distance_au,
        bias_dn=record.bias_dn,
        calibrated_sky_dn=record.calibrated_sky_dn,
        stars=record.stars,
        sky_counts=record.sky_counts,
    )


def _sim_obs_for_record(record: FrameRecord) -> tuple[ObsSim, dict[str, Any]]:
    """Render the matched sim frame for one cohort record."""
    scene = _matched_scene_for_record(record)
    obs = ObsSim.from_file(f'/tmp/sim_realism_{record.image_id}.yaml', sim_params=scene)
    return obs, scene


def twin_saturation_level(record: FrameRecord) -> float:
    """Return the full-scale level the matched frame's saturated fraction is read at.

    Parameters:
        record: The real frame's record.

    Returns:
        The instrument's level, or NaN when the real frame's saturated fraction is not
        measured, so that both pools leave the same frames out.
    """
    if not record.saturation_measured:
        return math.nan
    return saturation_level(record.instrument)


def _border_marker(obs: ObsSnapshotInst, instrument: str | None) -> float | None:
    """The marker whose edge-touching region is a frame's resample border, if it has one.

    A real frame and its twin share the matched sim instrument, so the two sides are
    judged alike.  The product has a border when the camera is read out on a raw grid
    resampled by the archive.  The camera states that raw grid in its vidicon chain (the
    simulator's raw-grid map), and the real frame is that archive product.

    Parameters:
        obs: The observation, whose camera block states the missing-data marker.
        instrument: The matched sim instrument name.

    Returns:
        The camera's marker for a calibrated product resampled from a raw grid.  None
        for a product without a resample border: raw counts, where a pixel at the marker
        value is a valid reading, and a calibrated frame not resampled by the archive.
    """
    if resolve_data_units(instrument) != 'calibrated_if':
        return None
    vidicon = instrument_entry(instrument).detector.vidicon
    if vidicon is None or vidicon.raw_grid is None:
        return None
    return missing_data_marker(obs.inst_config)


def _frame_samples_sim(record: FrameRecord) -> tuple[FrameSamples, ArtifactRates] | None:
    """Extract the matched sim frame's samples (same machinery as real).

    The generator checks a ring frame by geometry alone, so the production ring model may
    emit no ring feature from a frame it accepts.  Such a twin cannot stand for its real
    frame's rings.

    Parameters:
        record: The real frame's record.

    Returns:
        The twin's samples and artifact rates, or None when its class has rings and the
        production ring model emits no ring feature from it.
    """
    obs, scene = _sim_obs_for_record(record)
    saturation = twin_saturation_level(record)
    samples, rates = extract_pixel_samples(
        np.asarray(obs.data, dtype=np.float64),
        exposure_stratum=record.stratum,
        saturation_level=saturation,
        marker_value=_border_marker(obs, record.instrument),
    )
    only_models = MODELS_FOR_CLASS.get(record.scene_class)
    if only_models is not None:
        image, features, model_metadata = prepare_frame_features(obs, only_models=only_models)
        if record.scene_class in RING_CLASSES and not any(
            feature.feature_type in _RING_FEATURE_TYPES for feature in features
        ):
            return None
        if not record.limb_emitted:
            # The real frame has no limb of this body, so neither does its twin.
            features = [f for f in features if not isinstance(f.geometry, LimbPolyline)]
        bodies = matched_subject_bodies(scene)
        body_model = twin_body_model(model_metadata, bodies[0]['name']) if bodies else None
        # The twin's limb peak is measured over the directions the real fit kept, and its
        # widths near the directions of the real widths.
        used = record.limb_directions_deg if bodies else None
        features_sim = extract_feature_samples(
            image,
            features,
            model_metadata,
            offset_vu=(0.0, 0.0),  # matched scenes plant zero offset
            extfov_margin_vu=obs.extfov_margin_vu,
            saturation_level=saturation,
            matched_model=body_model,
            silhouette_offsets=None if used is None else matched_silhouette_offsets(scene, obs),
            limb_peak_model=body_model,
            limb_selection=(
                LimbSelection(
                    matched_orientation(scene),
                    peak_deg=used,
                    width_deg=record.limb_width_directions_deg,
                )
                if bodies
                else None
            ),
        )
        samples.merge(features_sim)
        samples.limb_peak = features_sim.limb_peak
    return samples, rates


def _run_fom7(
    records: list[FrameRecord], sidecars_by_id: dict[str, Sidecar]
) -> list[dict[str, Any]]:
    """Navigate a handful of matched pairs and collect diagnostics (read-only)."""
    rows: list[dict[str, Any]] = []
    chosen: list[FrameRecord] = []
    for scene_class in FOM7_CLASSES:
        for record in records:
            if record.scene_class == scene_class:
                chosen.append(record)
                break
        if len(chosen) >= FOM7_MAX_PAIRS_PER_INSTRUMENT:
            break
    for record in chosen:
        real_obs = _load_real_obs(sidecars_by_id[record.image_id])
        real_result = NavOrchestrator(build_models_for_obs(real_obs)).navigate(real_obs)
        rows.extend(diagnostic_rows(record.instrument, record.image_id, 'real', real_result))
        sim_obs, _scene = _sim_obs_for_record(record)
        sim_result = NavOrchestrator(build_models_for_obs(sim_obs)).navigate(sim_obs)
        rows.extend(diagnostic_rows(record.instrument, record.image_id, 'sim', sim_result))
    return rows


def _fom_for_kind(kind: str) -> str | None:
    """Which figure of merit a sample kind belongs to."""
    for fom, prefixes in FOM_KIND_PREFIXES.items():
        if any(kind.startswith(prefix) for prefix in prefixes):
            return fom
    return None


def _pool_copopulated_limb_bins(comparison: InstrumentComparison) -> list[str]:
    """Build the FOM 3 pooled sample from strata populated on both sides.

    A raw pool over every stratum compares different scene mixtures
    whenever a stratum is empty on one side (the cohort or the sim
    emission path may leave one empty), and the pooled W1 then measures
    the mixture difference rather than the width difference.  Only
    co-populated strata pool into ``limb_width_copop``; one-sided strata
    are recorded on the comparison for disclosure.  Returns the co-populated
    strata's kinds.
    """
    bin_kinds = sorted(
        k
        for k in set(comparison.real.samples) | set(comparison.sim.samples)
        if k.startswith('limb_width_p')
    )
    copopulated = [
        k for k in bin_kinds if comparison.real.samples.get(k) and comparison.sim.samples.get(k)
    ]
    comparison.limb_bins_real_only = [
        k for k in bin_kinds if comparison.real.samples.get(k) and not comparison.sim.samples.get(k)
    ]
    comparison.limb_bins_sim_only = [
        k for k in bin_kinds if comparison.sim.samples.get(k) and not comparison.real.samples.get(k)
    ]
    if copopulated:
        comparison.real.samples['limb_width_copop'] = [
            x for k in copopulated for x in comparison.real.samples[k]
        ]
        comparison.sim.samples['limb_width_copop'] = [
            x for k in copopulated for x in comparison.sim.samples[k]
        ]
    return copopulated


def _count_frames(comparison: InstrumentComparison, copopulated_limb_bins: list[str]) -> None:
    """Count each side's contributing frames per kind and per figure of merit.

    A frame contributes to a kind when it added samples or a curve of that kind, and
    to ``limb_width_copop`` when it added samples to a co-populated limb stratum.  A
    frame contributes to a figure of merit when it contributes to any of its kinds.
    """
    copop = frozenset(copopulated_limb_bins)
    for side, kinds_per_frame in comparison.frame_kinds.items():
        kind_counts: dict[str, int] = {}
        fom_counts: dict[str, int] = {}
        for kinds in kinds_per_frame:
            frame_kinds = set(kinds)
            if kinds & copop:
                frame_kinds.add('limb_width_copop')
            for kind in frame_kinds:
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
            foms = {fom for fom in map(_fom_for_kind, frame_kinds) if fom is not None}
            for fom in foms:
                fom_counts[fom] = fom_counts.get(fom, 0) + 1
        comparison.kind_frames[side] = kind_counts
        comparison.fom_frames[side] = fom_counts


def _two_sided_support(counts: dict[str, dict[str, int]], key: str) -> str:
    """The support label for ``key`` from the side with fewer contributing frames."""
    n_real = counts.get('real', {}).get(key, 0)
    n_sim = counts.get('sim', {}).get(key, 0)
    return cohort_support(min(n_real, n_sim)).value


def _aggregate(comparison: InstrumentComparison) -> None:
    """Compute divergences and support labels from the pooled samples.

    A statistic's support counts the frames on both sides and takes the smaller
    count.  So a statistic that lacks simulated samples is labeled unsupported,
    however many real frames it has.
    """
    copopulated = _pool_copopulated_limb_bins(comparison)
    _count_frames(comparison, copopulated)
    for kind, real_values in sorted(comparison.real.samples.items()):
        sim_values = comparison.sim.samples.get(kind, [])
        comparison.divergences[kind] = w1_divergence(
            np.asarray(real_values), np.asarray(sim_values)
        )
    # Curve kinds get the density-W1: the frame-averaged curve on each side
    # is treated as a density over its axis (frequency or distance), and the
    # W1 scalar is how far mass must move along that axis to turn one
    # shape into the other, normalized by the real density's IQR.
    for kind in sorted(set(comparison.real.curves) | set(comparison.sim.curves)):
        real_curves = comparison.real.curves.get(kind, [])
        sim_curves = comparison.sim.curves.get(kind, [])
        if not real_curves or not sim_curves:
            continue
        comparison.curve_divergences[kind] = w1_between_densities(
            real_curves[0][0],
            mean_curve_density(real_curves),
            mean_curve_density(sim_curves),
        )
    for fom in FOM_KIND_PREFIXES:
        comparison.fom_support[fom] = _two_sided_support(comparison.fom_frames, fom)
    for kind in sorted(set(comparison.divergences) | set(comparison.curve_divergences)):
        comparison.kind_support[kind] = _two_sided_support(comparison.kind_frames, kind)
    # FOM 7 support: pairs actually navigated.
    n_pairs = len({row['image_id'] for row in comparison.fom7_rows})
    comparison.fom_support['fom7_diagnostics'] = cohort_support(
        n_pairs, supported_min=3, limited_min=1
    ).value
    # FOM 6 cross-frame split: real and sim hot pixels alike recur at fixed
    # detector positions (the sim's map is keyed on the emulated detector), so
    # the stationary fractions compare directly.
    comparison.spike_split_real = split_stationary_spikes(comparison.real_rates)
    comparison.spike_split_sim = split_stationary_spikes(comparison.sim_rates)
    comparison.limb_peaks = compare_limb_peaks(comparison.real.samples, comparison.sim.samples)


def _kinds_of(frame: FrameSamples) -> frozenset[str]:
    """The sample and curve kinds one frame added."""
    return frozenset(frame.samples) | frozenset(frame.curves)


def sample_twins(
    comparison: InstrumentComparison, real_frames: list[FrameSamples]
) -> tuple[list[FrameSamples], list[FrameSamples]]:
    """Sample each record's matched frame, leaving out a ring pair whose twin shows no rings.

    A ring frame whose twin cannot be placed, or gives the production ring model no ring
    feature, leaves both sides, so the two sides keep one scene mixture.  Its image_id joins
    the comparison's ``twins_without_rings``.

    Parameters:
        comparison: The instrument's comparison, with one record and one real artifact rate
            per frame.  It keeps the records and real rates of the pairs that remain, and
            receives the matched frames' rates.
        real_frames: The real frames' samples, in the records' order.

    Returns:
        The real and matched frames' samples of the pairs that remain, in the records' order.
    """
    kept_real: list[FrameSamples] = []
    sim_frames: list[FrameSamples] = []
    records: list[FrameRecord] = []
    real_rates: list[ArtifactRates] = []
    for record, real_samples, rates in zip(
        comparison.records, real_frames, comparison.real_rates, strict=True
    ):
        try:
            twin = _frame_samples_sim(record)
        except RingPlacementError:
            twin = None
        release_transient_memory()
        if twin is None:
            comparison.twins_without_rings.append(record.image_id)
            continue
        records.append(record)
        real_rates.append(rates)
        kept_real.append(real_samples)
        sim_frames.append(twin[0])
        comparison.sim_rates.append(twin[1])
    comparison.records = records
    comparison.real_rates = real_rates
    return kept_real, sim_frames


def pool_frame_pairs(
    comparison: InstrumentComparison,
    real_frames: list[FrameSamples],
    sim_frames: list[FrameSamples],
) -> None:
    """Pair each frame's sky and limb peak with its matched frame's, then pool both sides.

    Each pair's sky samples are added to its frames before the frames are merged
    into the pools, so the pools hold only the sky samples that the pairing kept.
    A pair's limb gradient peaks enter the pools only when both frames measured
    one (:func:`~util.sim_realism.sim_realism_limb_peak.pair_limb_peaks`).

    Parameters:
        comparison: The instrument's comparison, which holds one record per
            frame.  It receives the sky pairs, the pooled samples, and, for each
            side, the kinds of statistic each frame added.
        real_frames: The real frames' samples, in the records' order.
        sim_frames: The matched frames' samples, in the same order.
    """
    with_sky = twins_have_sky(sim_frames)
    for record, real_samples, sim_samples in zip(
        comparison.records, real_frames, sim_frames, strict=True
    ):
        code_steps = (
            code_step_model(_matched_scene_for_record(record))
            if record.quantization == 'sqrt_lut'
            else None
        )
        comparison.sky_pairs.append(
            pair_sky(
                record, real_samples, sim_samples, twins_with_sky=with_sky, code_steps=code_steps
            )
        )
        comparison.limb_peak_refusals.extend(
            limb_peak_refusals(
                record.image_id, record.body_name, real_samples.limb_peak, sim_samples.limb_peak
            )
        )
        pair_limb_peaks(real_samples.samples, sim_samples.samples)
        comparison.real.merge(real_samples)
        comparison.sim.merge(sim_samples)
        comparison.frame_kinds['real'].append(_kinds_of(real_samples))
        comparison.frame_kinds['sim'].append(_kinds_of(sim_samples))


def run_realism_match(
    *,
    instruments: list[str] | None = None,
    max_frames_per_instrument: int | None = None,
    skip_fom7: bool = False,
    skip_law_study: bool = False,
) -> RealismResults:
    """Run the full realism match and return the per-instrument comparisons.

    A ring frame whose twin cannot be placed, or gives the production ring model no ring
    feature, is left out of both sides (see :func:`sample_twins`).

    Parameters:
        instruments: Restrict to these sim instrument names (None = all).
        max_frames_per_instrument: Cap the cohort per instrument (for smoke
            runs); None processes every frame.
        skip_fom7: Skip the matched-pair navigation runs.
        skip_law_study: Skip the photometric-law study.

    Returns:
        The aggregated results.
    """
    start = time.monotonic()
    cohort = discover_cohort()
    comparisons: dict[str, InstrumentComparison] = {}
    study = None if skip_law_study else LawStudyInputs()
    for instrument, sidecars in sorted(cohort.items()):
        if instruments is not None and instrument not in instruments:
            continue
        if max_frames_per_instrument is not None:
            sidecars = sidecars[:max_frames_per_instrument]
        comparison = InstrumentComparison(instrument=instrument)
        sidecars_by_id = {s.image_id: s for s in sidecars}
        real_frames: list[FrameSamples] = []
        for sidecar in sidecars:
            real = _frame_samples_real(sidecar, instrument, study=study)
            if real is None:
                continue
            frame_samples, record, rates = real
            # The study takes every real limb peak, before pairing drops those whose
            # matched frame measured none.
            if study is not None:
                study.add_limb_peak(
                    record.image_id,
                    record.body_name,
                    frame_samples.samples,
                    directions_deg=record.limb_directions_deg or (),
                )
            # Each frame's backplanes and feature extraction leave cycles and freed arenas
            # behind; without this the resident size grows by gigabytes over a cohort.
            release_transient_memory()
            comparison.records.append(record)
            real_frames.append(frame_samples)
            comparison.real_rates.append(rates)
        real_frames, sim_frames = sample_twins(comparison, real_frames)
        pool_frame_pairs(comparison, real_frames, sim_frames)
        if not skip_fom7:
            comparison.fom7_rows = _run_fom7(comparison.records, sidecars_by_id)
        _aggregate(comparison)
        comparisons[instrument] = comparison
    law_study = run_law_study(study) if study is not None and study.discs else None
    return RealismResults(
        comparisons=comparisons, runtime_sec=time.monotonic() - start, law_study=law_study
    )


def main() -> None:
    """CLI entry: run the match, write figures and the JSON summary."""
    from util.sim_realism.sim_realism_report import (
        require_code_provenance,
        write_figures,
        write_summary,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--instrument',
        action='append',
        help='restrict to a sim instrument (repeatable); default all',
    )
    parser.add_argument(
        '--max-frames', type=int, default=None, help='cap cohort frames per instrument'
    )
    parser.add_argument('--skip-fom7', action='store_true', help='skip the navigation pairs')
    parser.add_argument(
        '--skip-law-study', action='store_true', help='skip the photometric-law study'
    )
    args = parser.parse_args()
    try:
        provenance = require_code_provenance()
    except RuntimeError as exc:
        parser.error(str(exc))
    results = run_realism_match(
        instruments=args.instrument,
        max_frames_per_instrument=args.max_frames,
        skip_fom7=args.skip_fom7,
        skip_law_study=args.skip_law_study,
    )
    write_figures(results)
    summary_path = write_summary(results, provenance)
    print(f'realism match complete in {results.runtime_sec:.1f} s; summary: {summary_path}')


if __name__ == '__main__':
    require_checkout_package(__file__)
    # Run the copy of this module imported under its package name.  The report module
    # imports this module by that name, so a run of this ``__main__`` copy would build
    # its frame pairs from one copy of the classes while the report counts them against
    # the other's, and every identity check between the two would fail.
    from util.sim_realism.sim_realism import main as _package_main

    _package_main()
