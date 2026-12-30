"""Every typed read of an instrument entry.

Every value here comes from a simulated camera's instrument entry (see
:mod:`spindoctor.sim.instruments.catalog`): the units a frame is written in, the
detector chain an ``instrument_defaults`` scene turns on, the readout modes, the star
zero point, the plate scale the background-sky star count uses, the whole-scene PSF
kernel and its truncation radius, the residual geometric distortion, the downlink
tables, the filter throughputs, and the artifact modes the camera offers with their
shape defaults.  The rest of the simulator reads the catalog through these resolvers,
which return the entry's typed parts (:mod:`spindoctor.sim.instruments.schema`).  The
catalog is shared by every caller, so a resolver whose result holds a list or a dict
returns a fresh copy of it.
Each takes a sim instrument name, an alias, or ``None`` for the generic entry, and
raises :class:`ValueError` if the catalog doesn't hold the name.

**Filters.**  A scene's optional ``detector.filter`` key sets the filter
combination the frame was shot through, written as the product label writes it,
with the elements joined by ``+`` (for example ``'CL1+CL2'`` for a two-wheel
camera).  Each instrument's entry catalogs its combinations under ``filters``,
along with the clear combination its star zero point refers to; a combination that
holds a polarizer is cataloged under its own key, at its transmission for
unpolarized light.  The catalog value is the electrons per second
one native pixel collects from a surface at I/F 1.0, so the detector chain renders
a signal of 1.0 at that rate and the calibrated products divide by the same scale.
A camera whose calibration divides a polarizer frame by its clear counterpart's
efficiency pairs each polarizer with the clear element, and its calibrated frames
carry the throughput ratio (:func:`resolve_calibration_polarizer_factor`).
A camera whose table states a reference Sun distance
(``filters.reference_sun_distance_au``) collects the catalog value at that distance
and the value times the inverse square of the ratio at another (:func:`resolve_surface_rate`).
A scene that sets no filter takes the camera's clear combination there.  A camera without
a reference distance keeps the nominal scale its detector entry declares
(``signal_full_scale_e / exposure_ref_sec``) when a scene leaves out a filter.  A camera whose
protective optics cover was closed on some frames states each combination's rate with the
cover on over the rate with it off (``filters.optics_cover_factor``), and a scene that sets
``detector.optics_cover`` multiplies both the surface rate and the stars' zero point by
it.  The throughput is
the only filter-dependent quantity the simulator models: haze, body photometry,
star color, and the PSF render the same for every filter.
"""

import copy
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.instruments.catalog import (
    GENERIC_INSTRUMENT,
    instrument_entry,
    load_instrument_catalog,
)
from spindoctor.sim.instruments.schema import (
    DistortionResidual,
    DownlinkTable,
    Filters,
    PsfKernel,
    mode_table_maps,
)
from spindoctor.sim.instruments.schema_detector import (
    VIDICON_CLEAR_FILTER,
    Detector,
    ReadoutMode,
    canonical_filter_elements,
)
from spindoctor.sim.scene.declare import declared_value
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    from spindoctor.sim.scene.truth import Scene

__all__ = [
    'FilterCatalogError',
    'binning_for_frame_size',
    'canonical_filter',
    'cataloged_binnings',
    'cataloged_filters',
    'default_downlink_table_name',
    'default_sun_distance_body',
    'default_sun_distance_body_or_none',
    'downlink_table_names',
    'filter_star_flux_scale',
    'has_optics_cover',
    'has_surface_scale',
    'instrument_default_modes',
    'mode_available',
    'mode_unavailable_message',
    'resolve_calibrated_sky_if',
    'resolve_calibration_polarizer_factor',
    'resolve_dark_sky_ceiling_if',
    'resolve_data_units',
    'resolve_detector_defaults',
    'resolve_detector_defaults_native',
    'resolve_detector_id',
    'resolve_detector_model',
    'resolve_distortion_residual',
    'resolve_downlink_table',
    'resolve_filter_throughput',
    'resolve_frame_rad_per_px',
    'resolve_integration_sec',
    'resolve_mode_with_catalog',
    'resolve_native_frame_size_px',
    'resolve_optics_cover_factor',
    'resolve_psf_kernel',
    'resolve_psf_truncation_px',
    'resolve_readout_mode',
    'resolve_scene_filter',
    'resolve_shutter_offset_sec',
    'resolve_sky_pixel_scale_arcsec',
    'resolve_star_flux_zero_point',
    'resolve_surface_rate',
    'resolve_vidicon_dn_scale',
    'shutter_offset_profile',
]

# The *missing-data* loss modes default to 0 under every group of
# ``instrument_defaults`` --
# choosing an instrument selects a signal chain and plants no transmission defects --
# so they are planted only by scenes that configure them explicitly.  Cosmic rays
# are different: radiation on the detector is environment physics, so each CCD
# instrument's detector entry carries a ``cosmic_ray_events_per_pixel_per_sec``
# that is either cohort-measured or an explicit retained zero with its reason, which
# the ``cosmic_rays`` group turns on.


def resolve_data_units(instrument: str | None) -> str:
    """Return the units an instrument's frames are written in.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The entry's ``data_units``: ``'raw_dn'`` for detector counts, or
        ``'calibrated_if'`` for calibrated I/F.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).data_units


def resolve_star_flux_zero_point(instrument: str | None) -> tuple[float, str]:
    """Return the star photometric zero point and its unit domain.

    A star's total signal is ``zero_point * 10**(-0.4 * vmag) * exposure_sec`` --
    flux normalization, not a peak-normalized profile (the optics PSF then dictates
    the shape and the peak).

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        A ``(zero_point, domain)`` pair.  ``domain`` is ``'dn'`` for an instrument
        whose config states ``star_flux.dn_per_s_vmag0`` (a vidicon, whose point
        sources are DN) and ``'electrons'`` for one stating
        ``star_flux.e_per_s_vmag0``.  ``zero_point`` is the flux a magnitude-0 star
        deposits per second of exposure in that domain.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    star_flux = instrument_entry(instrument).star_flux
    if star_flux.dn_per_s_vmag0 is not None:
        return star_flux.dn_per_s_vmag0, 'dn'
    # The schema states exactly one of the two zero points.
    assert star_flux.e_per_s_vmag0 is not None
    return star_flux.e_per_s_vmag0, 'electrons'


def resolve_sky_pixel_scale_arcsec(instrument: str | None) -> float:
    """Return the angular pixel scale (arcsec / pixel) for the sky-count FOV area.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The plate scale in arcsec per native detector pixel.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).sky_pixel_scale_arcsec


def resolve_frame_rad_per_px(
    instrument: str | None, binning: int, plate_scale_arcsec: float | None = None
) -> float:
    """Return the angle one pixel of the frame spans, in radians.

    This is the one place the frame's angular scale is computed: the plate scale times
    the readout binning.  The plate scale is the scene's ``detector`` override of the
    instrument entry's ``sky_pixel_scale_arcsec`` when the scene sets one, else the entry's
    value.  Either is per native pixel.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        binning: The readout binning.
        plate_scale_arcsec: The scene's plate scale in arcsec per native pixel, or None
            for the instrument's.

    Returns:
        The angle one frame pixel spans, in radians.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    arcsec = (
        resolve_sky_pixel_scale_arcsec(instrument)
        if plate_scale_arcsec is None
        else float(plate_scale_arcsec)
    )
    return math.radians(arcsec * float(binning) / 3600.0)


def resolve_psf_kernel(instrument: str | None) -> PsfKernel | None:
    """Return the instrument's native whole-scene PSF kernel, if it has one.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The kernel, radii in native detector pixels and ``w`` the wing energy
        fraction; None for an instrument whose config states no ``psf.kernel``.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).psf.kernel


def resolve_psf_truncation_px(instrument: str | None) -> int:
    """Return the PSF truncation radius (detector px) for an instrument.

    The truncation radius is the window past which the Gaussian core and Moffat
    wing are cut and the kernel renormalized; the far halo beyond it is
    stray-light scope, not kernel scope.

    Parameters:
        instrument: The sim instrument name, an alias, or None for the generic
            entry.

    Returns:
        The instrument entry's ``psf.truncation_px``.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).psf.truncation_px


def resolve_distortion_residual(instrument: str | None) -> DistortionResidual | None:
    """Return the instrument's residual geometric distortion, if it has one.

    The residual is what remains after the navigator applies the instrument's own
    distortion model: a radial polynomial in the normalized field radius (``k1`` on
    rho^2, ``k2`` on rho^4) plus a non-radial wander RMS in native pixels.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The residual; None for an instrument whose config states no
        ``distortion_residual``.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).distortion_residual


def resolve_detector_id(instrument: str | None) -> str:
    """Return the physical detector that an instrument's frames come from.

    Two instruments that are products of one camera (a raw and a calibrated
    product) share a detector, so they share its fixed hot-pixel map.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The entry's ``detector_id``, else the instrument's own catalog name
        (``generic`` for ``None`` and the generic aliases).

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    catalog = load_instrument_catalog()
    name = catalog.canonical_name(instrument)
    detector_id = catalog.entry(name).detector_id
    return name if detector_id is None else detector_id


def resolve_calibrated_sky_if(instrument: str | None) -> float:
    """Return the calibrated sky residual, in I/F, of a calibrated frame.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The instrument's ``detector.calibrated_sky_if``, else the generic entry's.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    own = instrument_entry(instrument).detector.calibrated_sky_if
    if own is not None:
        return own
    generic = instrument_entry(GENERIC_INSTRUMENT).detector.calibrated_sky_if
    # The catalog refuses a generic entry without a calibrated sky residual.
    assert generic is not None
    return generic


def resolve_dark_sky_ceiling_if(instrument: str | None) -> float | None:
    """Return an instrument's dark-sky ceiling for the realism comparison, in I/F.

    The realism comparison counts a sky patch as dark sky when its mean is at most
    the calibrated sky residual plus this ceiling.  Only an entry for calibrated
    products may set one.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The instrument's ``detector.dark_sky_ceiling_if``, or None when the entry
        doesn't set one.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).detector.dark_sky_ceiling_if


#: The directory of the per-camera reseau position tables.
RESEAU_DIR = Path(__file__).resolve().parent / 'reseau'


def reseau_table_names() -> tuple[str, ...]:
    """The reseau position tables the package ships, sorted.

    Returns:
        The name of each ``<name>.csv`` in :data:`RESEAU_DIR`.
    """
    return tuple(sorted(path.stem for path in RESEAU_DIR.glob('*.csv')))


def downlink_table_names(instrument: str | None) -> tuple[str, ...]:
    """The downlink tables an instrument lists, sorted.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The table names its entry's ``downlink_tables`` lists; empty for an
        instrument that lists none.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    tables = instrument_entry(instrument).downlink_tables
    return () if tables is None else tuple(sorted(tables.tables))


def default_downlink_table_name(instrument: str | None) -> str | None:
    """The table the ``sqrt_lut`` quantization decodes through when a scene picks none.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The default table's name; None for an instrument that lists no tables.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    tables = instrument_entry(instrument).downlink_tables
    return None if tables is None else tables.default


def resolve_downlink_table(instrument: str | None, name: str | None) -> DownlinkTable | None:
    """The downlink table the ``sqrt_lut`` quantization decodes a frame through.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        name: The table a scene's ``detector.downlink_table`` selects, or ``None`` for
            the instrument's default table.

    Returns:
        A fresh copy of the table; None for an instrument that lists no tables, which
        decodes through the plain square-root curve.

    Raises:
        ValueError: If the instrument is not in the catalog, or ``name`` is not a
            table it lists.
    """
    tables = instrument_entry(instrument).downlink_tables
    if tables is None:
        if name is None:
            return None
        raise ValueError(f'sim instrument {instrument!r} lists no downlink tables; got {name!r}')
    chosen = default_downlink_table_name(instrument) if name is None else name
    if chosen not in tables.tables:
        raise ValueError(
            f'downlink table {chosen!r} is not listed for sim instrument {instrument!r}; '
            f'available tables: {sorted(tables.tables)}'
        )
    return copy.deepcopy(tables.tables[chosen])


def mode_available(mode_name: str, instrument: str | None) -> bool:
    """Whether ``mode_name`` is available on ``instrument``.

    Parameters:
        mode_name: A registered mode name.
        instrument: A sim instrument name, an alias, or ``None``.

    Returns:
        True if the instrument's ``artifact_modes.offered`` is ``'all'`` (the
        generic entry) or lists the mode.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).artifact_modes.offers(mode_name)


def mode_unavailable_message(mode_name: str, instrument: str | None) -> str:
    """A validation message explaining why a mode is unavailable on an instrument.

    Parameters:
        mode_name: A registered mode name.
        instrument: A sim instrument name, an alias, or ``None``.

    Returns:
        The instrument's own reason from ``artifact_modes.unavailable_reasons`` when
        it states one, else a message listing the instruments that offer the mode.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    reasons = instrument_entry(instrument).artifact_modes.unavailable_reasons
    if mode_name in reasons:
        return f'artifact mode {mode_name!r} is {reasons[mode_name]}'
    catalog = load_instrument_catalog()
    available = [
        name
        for name in catalog.instrument_names()
        if catalog.entry(name).artifact_modes.offers(mode_name)
    ]
    return (
        f'artifact mode {mode_name!r} is not available for instrument {instrument!r}. '
        f'It is available on: {available}.'
    )


def instrument_default_modes(instrument: str | None) -> dict[str, dict[str, Any]]:
    """The detector-stage modes the ``detector_artifacts`` group turns on for a camera.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        Each mode the entry's ``artifact_modes.instrument_defaults`` sets, with its
        map as a scene writes it.  A scene that sets a key of the mode replaces that
        key alone (see :func:`resolve_mode_with_catalog`).  Empty for an instrument
        that turns no mode on.  The dicts, and the lists in them, are fresh.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return mode_table_maps(instrument_entry(instrument).artifact_modes.instrument_defaults)


def cataloged_binnings(instrument: str | None) -> tuple[int, ...]:
    """The binning factors a camera's readout modes offer, ascending.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The factors the entry's ``readout_modes`` lists; ``(1,)`` for a camera
        without binned modes.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return tuple(sorted(instrument_entry(instrument).readout_modes))


def resolve_readout_mode(instrument: str | None, binning: int) -> ReadoutMode:
    """The detector-key overrides of one cataloged readout mode.

    A b-by-b block of native pixels reads out as one pixel; the mode overrides the
    detector keys its published characterization changes, and the keys it leaves
    out keep the 1x1 values.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        binning: A binning factor from :func:`cataloged_binnings`.

    Returns:
        A fresh copy of the mode; a mode that keeps every 1x1 value for an uncataloged
        binning (the resolver refuses those).

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    modes = instrument_entry(instrument).readout_modes
    return copy.deepcopy(modes.get(int(binning), ReadoutMode()))


def resolve_native_frame_size_px(instrument: str | None) -> int | None:
    """The native full-frame size, in pixels on a side, of a camera.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.

    Returns:
        The entry's ``native_frame_size_px``, or None for a camera that states
        none.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return instrument_entry(instrument).native_frame_size_px


def binning_for_frame_size(instrument: str | None, size_vu: tuple[int, int]) -> int:
    """The binning factor of a full frame of ``size_vu`` on ``instrument``.

    Parameters:
        instrument: The sim instrument name.
        size_vu: The frame's ``(v, u)`` shape.

    Returns:
        ``native size / frame size`` when the frame is square and that ratio
        is a cataloged factor; 1 for a camera without a native size.

    Raises:
        ValueError: If the camera has a native size and the frame isn't a
            full frame in any cataloged mode.
    """
    native = resolve_native_frame_size_px(instrument)
    if native is None:
        return 1
    size_v, size_u = (int(size_vu[0]), int(size_vu[1]))
    for binning in cataloged_binnings(instrument):
        if size_v == size_u == native // binning:
            return binning
    raise ValueError(
        f'a {size_v}x{size_u} frame is not a full {instrument!r} frame in any cataloged '
        f'readout mode (native {native} px, binnings {list(cataloged_binnings(instrument))})'
    )


def resolve_detector_defaults_native(instrument: str | None) -> Detector:
    """Return a sim instrument's native detector values, before a readout mode is merged.

    :func:`resolve_detector_defaults` merges a readout mode over these values.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None`` for the generic
            entry.

    Returns:
        A fresh copy of the instrument entry's ``detector`` block.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    return copy.deepcopy(instrument_entry(instrument).detector)


def resolve_detector_defaults(instrument: str | None, binning: int) -> Detector:
    """Return a sim instrument's detector defaults in one readout mode.

    Where the readout mode sets a key, its value replaces the native one; the keys
    it leaves out keep the native values.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None`` for the generic
            entry.
        binning: A binning factor from :func:`cataloged_binnings`.

    Returns:
        :func:`resolve_detector_defaults_native` with :func:`resolve_readout_mode`
        merged over it.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    native = resolve_detector_defaults_native(instrument)
    return native.with_readout_mode(resolve_readout_mode(instrument, binning))


def resolve_integration_sec(scene: 'Scene') -> float:
    """Return how long a scene's frame collects light.

    A CCD collects for the commanded ``exposure_sec`` plus its entry's
    ``extra_integration_sec``, which is zero for a detector that states none and
    the same in every readout mode.  The light, the dark current, and the radiation
    hits all follow this time, and the frame-transfer smear's share of each column
    falls as it grows.  A calibration divides by the commanded exposure, the only
    one a frame's label gives.  A camera with a shutter offset
    (:func:`resolve_shutter_offset_sec`) takes it off each column's light and off
    the exposure its calibration divides by.  A scene rendered through the vidicon
    chain collects for its exposure alone, since that chain has no extra
    integration time and no shutter offset.

    Parameters:
        scene: The typed scene, whose ``instrument``, ``exposure_sec`` (1 s when absent),
            and ``detector`` block it reads.

    Returns:
        The integration time, in seconds.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    instrument = scene.instrument
    exposure_sec = float(declared_value(scene, 'exposure_sec'))
    detector = scene.detector
    if detector is not None and detector.detector_model is not None:
        model = str(detector.detector_model)
    else:
        binning = 1 if detector is None or detector.binning is None else detector.binning
        model = resolve_detector_defaults(instrument, binning).detector_model
    if model != 'ccd':
        return exposure_sec
    return exposure_sec + instrument_entry(instrument).detector.extra_integration_sec


def shutter_offset_profile(
    coefficients: Sequence[float], *, size_u: int, binning: int, native_size_px: int
) -> NDArrayFloatType:
    """The shutter offset of each column of a frame, in seconds.

    The offset is a polynomial in a native sample's position across the detector,
    ``sample / (native_size_px - 1)``, with ``coefficients`` in ascending powers.  A
    frame column takes the offset at the center of the ``binning`` native samples it
    sums.  A frame narrower than the detector sits at its center, and a column past
    the detector's edge takes the edge's offset.

    Parameters:
        coefficients: The polynomial's coefficients, in seconds, in ascending powers.
        size_u: The frame's width in frame pixels.
        binning: The native pixels a frame pixel spans on a side.
        native_size_px: The detector's width in native pixels.

    Returns:
        The offset of each column, of length ``size_u``.
    """
    first = (native_size_px - size_u * binning) / 2.0
    centers = first + (np.arange(size_u) + 0.5) * binning - 0.5
    position = np.clip(centers / (native_size_px - 1), 0.0, 1.0)
    profile: NDArrayFloatType = np.polynomial.polynomial.polyval(position, coefficients)
    return profile


def resolve_shutter_offset_sec(
    instrument: str | None, *, size_u: int, binning: int
) -> NDArrayFloatType | None:
    """Return the shutter offset of each column of a frame on a camera.

    A camera whose entry states ``detector.shutter_offset_sec`` opens its shutter for
    less than the commanded exposure, by an offset that varies across the detector
    (:func:`shutter_offset_profile`).  Each column's light collects for the exposure
    less its offset, and a calibrated frame divides by the exposure less it.  A
    readout mode cannot change the offset.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        size_u: The frame's width in frame pixels.
        binning: The frame's binning factor.

    Returns:
        The offset of each column, in seconds, or None for a camera that states none.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    entry = instrument_entry(instrument)
    coefficients = entry.detector.shutter_offset_sec
    if coefficients is None:
        return None
    # The catalog refuses a shutter offset on an entry that does not state a native size.
    assert entry.native_frame_size_px is not None
    return shutter_offset_profile(
        coefficients, size_u=size_u, binning=binning, native_size_px=entry.native_frame_size_px
    )


def resolve_detector_model(instrument: str | None, detector: Mapping[str, Any] | None) -> str:
    """The detector model a scene renders with, read as the detector resolver reads it.

    The scene's own ``detector.detector_model`` wins; otherwise the camera's
    default in the scene's readout mode (the mode's values over the native ones).

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        detector: The scene ``detector`` block, or None when the scene has none.

    Returns:
        The detector model, one of
        :data:`~spindoctor.sim.artifact_modes.params.DETECTOR_MODELS`.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    block = detector or {}
    model = block.get('detector_model')
    if model is not None:
        return str(model)
    binning = block.get('binning')
    detector_defaults = resolve_detector_defaults(instrument, 1 if binning is None else binning)
    return detector_defaults.detector_model


def resolve_mode_with_catalog(
    mode_name: str,
    scene_cfg: Mapping[str, Any],
    instrument: str | None,
    *,
    detector_artifacts: bool = False,
) -> dict[str, Any]:
    """Resolve an artifact mode's parameters with the per-instrument catalog.

    Each parameter takes the scene's value if the scene sets one.  Otherwise it takes,
    in this order, the value in the instrument's ``artifact_modes.instrument_defaults``
    map for the mode when the scene's ``instrument_defaults`` turns on the
    ``detector_artifacts`` group, the instrument's shape default
    (``artifact_modes.shape_defaults``), or the registry default.  A mode's activation
    key (``expected_events``, ``expected_events_per_sec``, ``probability``, or
    ``pixel_fraction``) and the fixed-count alternative ``count`` are never read from
    the shape defaults, and the catalog refuses a shape default that sets either.  A
    mode is therefore active only when the scene sets its activation key, or when the
    group is on and the instrument lists the mode.

    Parameters:
        mode_name: A registered artifact-mode name.
        scene_cfg: The scene's map for the mode (already validated), empty when the
            scene does not set the mode.
        instrument: The sim instrument name, for the catalog lookup.
        detector_artifacts: Whether the scene turns on the camera's
            ``detector_artifacts`` group.

    Returns:
        A fresh dict carrying every parameter at its resolved value.
    """
    catalog = dict(instrument_entry(instrument).shape_default_map(mode_name))
    if detector_artifacts:
        catalog.update(instrument_default_modes(instrument).get(mode_name, {}))
    resolved: dict[str, Any] = {}
    for param in ARTIFACT_MODES[mode_name].params:
        name = param.name
        if name in scene_cfg:
            resolved[name] = scene_cfg[name]
        elif name in catalog:
            resolved[name] = catalog[name]
        else:
            resolved[name] = param.default
    return resolved


class FilterCatalogError(ValueError):
    """A scene sets a filter its camera does not catalog."""


def _require_filters(instrument: str | None) -> Filters:
    """The ``filters`` section of an instrument's config, refusing one without it."""
    filters = instrument_entry(instrument).filters
    if filters is None:
        catalog = load_instrument_catalog()
        cataloged = [
            name for name in catalog.instrument_names() if catalog.entry(name).filters is not None
        ]
        raise FilterCatalogError(
            f'sim instrument {instrument!r} has no filter table; instruments with one: {cataloged}'
        )
    return filters


def canonical_filter(instrument: str | None, filter_name: str) -> str:
    """Return a filter combination in its cataloged spelling.

    Each ``+``-separated element is stripped of surrounding whitespace and
    upper-cased, so ``' p120 + grn '`` reads as ``'P120+GRN'``.  The catalog refuses
    a filter table key spelled any other way, since no scene spelling could reach it.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The filter combination as the scene writes it.

    Returns:
        The combination as the catalog keys it.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    instrument_entry(instrument)
    return '+'.join(canonical_filter_elements(filter_name))


def resolve_scene_filter(instrument: str | None, filter_name: str | None) -> str:
    """Return the filter combination a scene's frame is taken through, as the catalog keys it.

    A scene that leaves out the filter takes the camera's clear combination: the one the
    filter table states, or ``CLEAR`` for a camera without a filter table.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or None for the clear combination.

    Returns:
        The combination in its cataloged spelling.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    if filter_name is not None:
        return canonical_filter(instrument, filter_name)
    filters = instrument_entry(instrument).filters
    return VIDICON_CLEAR_FILTER if filters is None else filters.clear


def cataloged_filters(instrument: str | None) -> tuple[str, ...]:
    """The filter combinations an instrument catalogs, sorted.

    Parameters:
        instrument: The sim instrument name.

    Returns:
        The combinations, as the catalog keys them; empty for an instrument
        without a filter table.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    entry = instrument_entry(instrument)
    if entry.filters is not None:
        return tuple(sorted(entry.filters.throughput_e_per_s_per_if))
    chain = entry.detector.vidicon
    return () if chain is None else tuple(sorted(chain.dn_per_s_per_if))


def resolve_filter_throughput(instrument: str | None, filter_name: str) -> float:
    """Return a filter combination's throughput in e-/s per native pixel at I/F 1.0.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The filter combination, in any spelling
            :func:`canonical_filter` folds onto a catalog key.

    Returns:
        The throughput.

    Raises:
        FilterCatalogError: If the instrument has no filter table, or the
            combination is not in it.
        ValueError: If the instrument is not in the catalog.
    """
    table = _require_filters(instrument).throughput_e_per_s_per_if
    canonical = canonical_filter(instrument, filter_name)
    if canonical not in table:
        raise FilterCatalogError(
            f'filter {filter_name!r} is not cataloged for sim instrument {instrument!r}; '
            f'available filters: {sorted(table)}'
        )
    return table[canonical]


def resolve_vidicon_dn_scale(instrument: str | None, filter_name: str | None) -> float:
    """Return a filter's raw DN per second per unit I/F on a vidicon camera.

    The value holds at the reference Sun distance of the camera's vidicon chain.  A filter
    that was not measured has no value, and a scene that selects it is refused.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The filter name in any spelling :func:`canonical_filter` folds onto a
            table key, or None for the clear filter.

    Returns:
        The DN per second per unit I/F of the filter.

    Raises:
        FilterCatalogError: If the instrument has no vidicon DN scale table, or the filter
            is not in it.
        ValueError: If the instrument is not in the catalog.
    """
    chain = instrument_entry(instrument).detector.vidicon
    if chain is None:
        raise FilterCatalogError(
            f'sim instrument {instrument!r} has no vidicon DN scale table to select a filter in'
        )
    table = chain.dn_per_s_per_if
    canonical = (
        VIDICON_CLEAR_FILTER if filter_name is None else canonical_filter(instrument, filter_name)
    )
    if canonical not in table:
        raise FilterCatalogError(
            f'filter {filter_name!r} has no measured DN scale for sim instrument '
            f'{instrument!r}; measured filters: {sorted(table)}'
        )
    return table[canonical]


def has_surface_scale(instrument: str | None, *, detector_model: str | None = None) -> bool:
    """Whether a frame's surface scale follows the Sun distance.

    Two kinds of frame do.  A CCD frame of a camera whose filter table states a reference
    Sun distance collects light in proportion to its filter's rate and the inverse square
    of the distance.  A vidicon frame of a camera whose ``vidicon`` chain states a DN scale
    deposits DN in proportion to the exposure and the inverse square of the distance.  Both
    take the scene's ``sun.distance_au`` or ``sun.distance_body`` (see
    :mod:`spindoctor.sim.instruments.sun_distance`).

    Parameters:
        instrument: The sim instrument name.
        detector_model: The detector model used to render the frame, or None for the
            model of the camera's entry.

    Returns:
        True when the frame renders with the CCD chain and the camera's filter table states
        a reference Sun distance, or renders with the vidicon chain and the camera's entry
        states the DN scale of its vidicon chain.  False for a camera whose surface scale
        is its detector's unitless pair, or a frame that overrides the chain with one the
        camera has no scale for.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    entry = instrument_entry(instrument)
    model = detector_model or entry.detector.detector_model
    if model == 'vidicon':
        return entry.detector.vidicon is not None
    filters = entry.filters
    if filters is None or filters.reference_sun_distance_au is None:
        return False
    return model == 'ccd'


def default_sun_distance_body_or_none(instrument: str | None) -> str | None:
    """Return the body whose Sun distance the camera uses by default, or None.

    A camera whose filter table states a default body takes that body's distance.  A camera
    without one, such as a vidicon, takes the reference Sun distance of its scale
    instead.

    Parameters:
        instrument: The sim instrument name.

    Returns:
        The body's SPICE name, or None when the camera has no filter table or its table
        does not state a default body.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    filters = instrument_entry(instrument).filters
    return None if filters is None else filters.default_sun_distance_body


def default_sun_distance_body(instrument: str | None) -> str:
    """Return the body whose Sun distance a scene takes when it does not state one.

    Parameters:
        instrument: The sim instrument name.

    Returns:
        The body's SPICE name.

    Raises:
        FilterCatalogError: If the camera's entry lacks a filter table.
        ValueError: If the instrument is not in the catalog, or its filter table lacks a
            default body.
    """
    body = _require_filters(instrument).default_sun_distance_body
    if body is None:
        raise ValueError(
            f'sim instrument {instrument!r} does not state a default Sun-distance body'
        )
    return body


def has_optics_cover(instrument: str | None) -> bool:
    """Whether the camera's entry states the effect of its protective optics cover.

    Parameters:
        instrument: The sim instrument name.

    Returns:
        True when the entry's ``filters.optics_cover_factor`` is set.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    filters = instrument_entry(instrument).filters
    return filters is not None and filters.optics_cover_factor is not None


def resolve_optics_cover_factor(instrument: str | None, filter_name: str | None) -> float:
    """Return the factor the closed optics cover applies to a filter's rate.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The filter combination, or None for the camera's clear combination.

    Returns:
        The rate through the combination with the cover on over its rate with the cover off.

    Raises:
        FilterCatalogError: If the camera's entry does not state an optics cover, or the combination
            is not in its table.
        ValueError: If the instrument is not in the catalog.
    """
    filters = _require_filters(instrument)
    if filters.optics_cover_factor is None:
        raise FilterCatalogError(f'sim instrument {instrument!r} has no optics cover')
    name = canonical_filter(instrument, filters.clear if filter_name is None else filter_name)
    if name not in filters.optics_cover_factor:
        raise FilterCatalogError(
            f'filter {filter_name!r} is not cataloged for sim instrument {instrument!r}; '
            f'available filters: {sorted(filters.optics_cover_factor)}'
        )
    return filters.optics_cover_factor[name]


def resolve_surface_rate(
    instrument: str | None,
    filter_name: str | None,
    *,
    sun_distance_au: float,
    optics_cover: bool = False,
) -> float:
    """Return the electrons per second a native pixel collects from an I/F 1.0 surface.

    The filter table holds each combination's rate at the table's reference Sun
    distance, and the sunlight on a surface falls with the square of its distance.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The filter combination, or None for the camera's clear combination.
        sun_distance_au: The surface's distance from the Sun, in AU.
        optics_cover: Whether the frame was taken with the camera's optics cover closed,
            which multiplies the rate by :func:`resolve_optics_cover_factor`.

    Returns:
        The rate, in electrons per second.

    Raises:
        FilterCatalogError: As :func:`resolve_filter_throughput`, or as
            :func:`resolve_optics_cover_factor` for a frame with the cover closed.
        ValueError: If the camera's filter table lacks a reference Sun distance, or the
            instrument is not in the catalog.
    """
    filters = _require_filters(instrument)
    reference = filters.reference_sun_distance_au
    if reference is None:
        raise ValueError(
            f'the filter table of sim instrument {instrument!r} does not state a Sun distance'
        )
    name = filters.clear if filter_name is None else filter_name
    rate = resolve_filter_throughput(instrument, name) * (reference / sun_distance_au) ** 2
    if optics_cover:
        rate *= resolve_optics_cover_factor(instrument, name)
    return rate


def resolve_calibration_polarizer_factor(instrument: str | None, filter_name: str | None) -> float:
    """Return the factor a camera's calibration leaves on a polarizer frame's I/F.

    A camera whose entry sets ``filters.polarizer_clear`` divides a polarizer frame by
    the efficiency of the combination with the clear element in the polarizer's place.
    The frame's electrons follow the polarizer combination's own throughput, so its
    calibrated I/F is the surface's I/F times the ratio of the two throughputs.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or ``None``.

    Returns:
        1.0 when the scene leaves the filter unset, the camera is a vidicon (whose filter
        sets the DN scale divided back out by its calibration), the combination lacks a
        polarizer, or the camera calibrates every frame by its own combination; else the
        throughput ratio.

    Raises:
        FilterCatalogError: As :func:`resolve_filter_throughput`.
    """
    if filter_name is None or instrument_entry(instrument).detector.vidicon is not None:
        return 1.0
    filters = _require_filters(instrument)
    throughput = resolve_filter_throughput(instrument, filter_name)
    clear = filters.clear_counterpart(canonical_filter(instrument, filter_name))
    return throughput / resolve_filter_throughput(instrument, clear)


def filter_star_flux_scale(
    instrument: str | None, filter_name: str | None, *, optics_cover: bool = False
) -> float:
    """Return the factor a filter applies to the camera's star zero point.

    The zero point refers to the camera's clear filter, so a scene's filter scales it by
    that filter's surface throughput over the clear one: the ``filters`` table of a CCD
    camera, or the DN scale table of a vidicon camera.  Every camera dims its stars this
    way; the ratio is exact for a star of the Sun's color.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or ``None``.
        optics_cover: Whether the frame was taken with the camera's optics cover closed,
            which dims the stars by :func:`resolve_optics_cover_factor` as well.

    Returns:
        1.0 when the scene leaves out the filter and the cover, else the throughput ratio
        times the cover's factor.

    Raises:
        FilterCatalogError: As :func:`resolve_filter_throughput`, as
            :func:`resolve_vidicon_dn_scale` on a vidicon camera, or as
            :func:`resolve_optics_cover_factor` for a frame with the cover closed.
    """
    cover = resolve_optics_cover_factor(instrument, filter_name) if optics_cover else 1.0
    if filter_name is None:
        return cover
    if instrument_entry(instrument).detector.vidicon is not None:
        return resolve_vidicon_dn_scale(instrument, filter_name) / resolve_vidicon_dn_scale(
            instrument, None
        )
    throughput = resolve_filter_throughput(instrument, filter_name)
    clear = _require_filters(instrument).clear
    return cover * throughput / resolve_filter_throughput(instrument, clear)
