"""The rules that check a scene's camera, and its ``detector`` and ``artifacts`` blocks.

The typed scene checks every key on its own and the rules inside one block
(:mod:`spindoctor.sim.scene.truth_detector` and
:mod:`spindoctor.sim.scene.truth_artifacts`).  The rules here read the instrument
catalog as well: the scene's camera must be cataloged, and so must the gain state,
readout mode, filter, and downlink table its ``detector`` block selects.  A key that the
frame's quantization never reads is refused, and so is a downlink table that decodes
above the frame's ADC ceiling.  So is an exposure that does not exceed the camera's
shutter offset, which would leave part of the frame without light.  So is a sky level in DN
(``detector.calibrated_sky_dn``) on a camera whose sky level is not stated in DN.  Each
artifact mode the scene sets must be offered by the camera and rendered by the frame's
detector chain, and so must each mode the ``detector_artifacts`` group of
``instrument_defaults`` turns on.

:func:`spindoctor.sim.scene.validate.parse_scene` runs :func:`check_scene_camera`
after the typed scene is built.
"""

from __future__ import annotations

from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.artifact_modes.params import ArtifactMode, mode_scene_map
from spindoctor.sim.instruments.catalog import instrument_entry, load_instrument_catalog
from spindoctor.sim.instruments.resolvers import (
    FilterCatalogError,
    cataloged_binnings,
    default_sun_distance_body_or_none,
    downlink_table_names,
    has_optics_cover,
    has_surface_scale,
    instrument_default_modes,
    mode_available,
    mode_unavailable_message,
    reseau_table_names,
    resolve_detector_defaults,
    resolve_downlink_table,
    resolve_filter_throughput,
    resolve_mode_with_catalog,
    resolve_shutter_offset_sec,
    resolve_vidicon_dn_scale,
)
from spindoctor.sim.instruments.schema_detector import Detector
from spindoctor.sim.instruments.sun_distance import resolve_sun_distance_au
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import DEFAULT_BINNING
from spindoctor.sim.scene.idealized import DEFAULT_EXPOSURE_SEC
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_artifacts import artifacts_mode_maps, instrument_default_groups
from spindoctor.sim.scene.truth_detector import QUANTIZATION_READERS, DetectorOverride

__all__ = ['EIGHT_BIT_QUANTIZATIONS', 'check_distance_body', 'check_scene_camera']

#: The quantization modes that downlink 8-bit words.  The lossless compressor's pair
#: budget was measured on 12-bit frames only, so compression truncation refuses these.
EIGHT_BIT_QUANTIZATIONS: frozenset[str] = frozenset({'8bit', 'ls8b', 'sqrt_lut', 'contour_8bit'})


def check_scene_camera(scene: Scene, *, source: str) -> None:
    """Check a scene's camera, and its ``detector`` and ``artifacts`` blocks.

    Parameters:
        scene: The typed scene.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: If the catalog has no such camera; if the
            ``detector`` block selects a gain state, readout mode, filter, or
            downlink table the camera does not catalog, or sets a key that the
            frame's quantization never reads; if the frame's downlink table
            decodes above its ADC ceiling; if the exposure is no longer than the
            camera's shutter offset in some column of the frame; or if the scene sets, or
            the ``detector_artifacts`` group of ``instrument_defaults`` turns on, an
            artifact mode the camera does not offer or the frame's detector chain never
            renders.
    """
    instrument = scene.instrument
    allowed = load_instrument_catalog().allowed_names()
    if instrument not in allowed:
        raise SimSceneValidationError.for_key(
            source,
            f'instrument {instrument!r} is not one of {sorted(allowed)}',
            at='instrument',
            reads=['instrument'],
        )
    detector = scene.detector or DetectorOverride()
    _check_chain_fits_camera(detector, instrument=instrument, source=source)
    _check_cataloged(detector, instrument=instrument, source=source)
    defaults = resolve_detector_defaults(instrument, detector.binning or DEFAULT_BINNING)
    _check_gain_state(detector, defaults, instrument=instrument, source=source)
    _check_bias_cataloged(detector, defaults, instrument=instrument, source=source)
    _check_quantization_keys_used(detector, defaults, source=source)
    _check_downlink_table_ceiling(detector, defaults, instrument=instrument, source=source)
    _check_exposure_outlasts_shutter_offset(scene, detector, defaults, source=source)
    _check_surface_scale_keys(scene, detector, defaults, source=source)
    _check_optics_cover(scene, detector, defaults, source=source)
    _check_calibrated_sky_dn(scene, detector, defaults, source=source)
    if scene.artifacts is not None:
        _check_artifacts(scene, detector, defaults, source=source)


def _check_surface_scale_keys(
    scene: Scene, detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse the scale and Sun-distance keys that a frame's surface scale does not take.

    A frame whose camera's filter table states a reference Sun distance, and whose
    detector chain is the CCD chain, sets its surface scale from that table, the filter,
    and the scene's Sun distance.  So does a frame whose camera's entry states the DN
    scale of its vidicon chain, from that scale, the exposure, and the scene's Sun
    distance.  A scene cannot state the reference exposure or the signal fraction for
    either.  A frame without such a scale, because its camera lacks a reference distance
    or its scene selects a chain without a camera scale, lacks a Sun-scaled surface.
    A scene cannot state a Sun distance for it.

    Parameters:
        scene: The typed scene.
        detector: The scene's ``detector`` block, or an empty one.
        defaults: The camera's detector values in the selected readout mode.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: On the first such key.
    """
    model = detector.detector_model or defaults.detector_model
    reads = ['instrument', 'detector.detector_model']
    if has_surface_scale(scene.instrument, detector_model=model):
        follows = (
            'exposure and the Sun distance'
            if model == 'vidicon'
            else 'filter table and the Sun distance'
        )
        instead = (
            'sun.distance_au or sun.distance_body'
            if model == 'vidicon'
            else 'detector.filter and sun.distance_au or sun.distance_body'
        )
        for key in ('exposure_ref_sec', 'signal_full_scale_frac'):
            if getattr(detector, key) is not None:
                raise SimSceneValidationError.for_key(
                    source,
                    f'detector.{key} is refused on instrument {scene.instrument!r}, '
                    f'whose surface scale follows its {follows}. Set {instead} instead.',
                    at=f'detector.{key}',
                    reads=[f'detector.{key}', *reads],
                )
        check_distance_body(scene, source=source)
        return
    sun = scene.sun
    for key in ('distance_au', 'distance_body'):
        if sun is not None and getattr(sun, key) is not None:
            raise SimSceneValidationError.for_key(
                source,
                f'sun.{key} is refused on instrument {scene.instrument!r} with the {model} '
                f'detector model, whose surface scale does not follow the Sun distance',
                at=f'sun.{key}',
                reads=[f'sun.{key}', *reads],
            )


def _check_optics_cover(
    scene: Scene, detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse ``detector.optics_cover`` on a camera or chain that has no cover to close.

    Parameters:
        scene: The typed scene.
        detector: The scene's ``detector`` block, or an empty one.
        defaults: The camera's detector values in the selected readout mode.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: If the scene sets the cover key, open or closed, on a
            camera whose entry states none, or renders through a chain that is not scaled
            by the cover.
    """
    if detector.optics_cover is None:
        return
    model = detector.detector_model or defaults.detector_model
    reads = ['detector.optics_cover', 'instrument', 'detector.detector_model']
    if not has_optics_cover(scene.instrument):
        raise SimSceneValidationError.for_key(
            source,
            f'detector.optics_cover is refused on instrument {scene.instrument!r}, whose '
            'entry does not state an optics cover',
            at='detector.optics_cover',
            reads=reads,
        )
    if model != 'ccd':
        raise SimSceneValidationError.for_key(
            source,
            f'detector.optics_cover is refused with the {model} detector model, whose '
            'surface scale does not follow the filter table',
            at='detector.optics_cover',
            reads=reads,
        )


def _check_calibrated_sky_dn(
    scene: Scene, detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse ``detector.calibrated_sky_dn`` on a frame whose sky level is not in DN.

    Parameters:
        scene: The typed scene.
        detector: The scene's ``detector`` block, or an empty one.
        defaults: The camera's detector values in the selected readout mode.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: If the scene sets the key on a camera whose entry has no
            vidicon chain, or renders through the CCD chain.
    """
    if detector.calibrated_sky_dn is None:
        return
    model = detector.detector_model or defaults.detector_model
    if defaults.vidicon is None or model != 'vidicon':
        raise SimSceneValidationError.for_key(
            source,
            f'detector.calibrated_sky_dn is refused on instrument {scene.instrument!r} with '
            f'the {model} detector model, whose sky level is not stated in DN',
            at='detector.calibrated_sky_dn',
            reads=['detector.calibrated_sky_dn', 'instrument', 'detector.detector_model'],
        )


def check_distance_body(scene: Scene, *, source: str) -> None:
    """Refuse a Sun-distance body whose heliocentric distance cannot be found.

    The body is the scene's ``sun.distance_body``, else the camera's default body.  The
    distance comes from SPICE at the scene's ``time`` when oops has the body. Otherwise it
    comes from the committed table.  A camera with no default body (a vidicon) takes the
    reference distance of its scale when the scene does not state a body, so no distance needs
    checking.

    Parameters:
        scene: The typed scene.  A scene without a body is checked only when its
            camera has a Sun-scaled surface and a default body.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: If the body is empty, or has neither a SPICE distance nor
            a row in the table.
    """
    sun = scene.sun
    if sun is not None and sun.distance_au is not None:
        return
    distance_body = None if sun is None else sun.distance_body
    model = None if scene.detector is None else scene.detector.detector_model
    if distance_body is None and (
        not has_surface_scale(scene.instrument, detector_model=model)
        or default_sun_distance_body_or_none(scene.instrument) is None
    ):
        return
    reads = ['sun.distance_body', 'sun.distance_au', 'time', 'instrument']
    if distance_body is not None and not distance_body.strip():
        raise SimSceneValidationError.for_key(
            source,
            'sun.distance_body is empty. Give a SPICE body name, or leave the key out.',
            at='sun.distance_body',
            reads=reads,
        )
    try:
        resolve_sun_distance_au(
            scene.instrument,
            distance_au=None,
            distance_body=distance_body,
            time_tdb=scene.time_tdb,
            warn=False,
        )
    except ValueError as error:
        raise SimSceneValidationError.for_key(
            source, f'sun.distance_body: {error}', at='sun.distance_body', reads=reads
        ) from error


def _check_artifacts(
    scene: Scene, detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse an artifact mode the camera does not offer or the frame never renders.

    A mode the scene sets must be offered by the camera, which the camera's entry says,
    and rendered by the frame's detector chain, the block's ``detector_model`` else the
    camera's.  So must each mode the ``detector_artifacts`` group of
    ``instrument_defaults`` turns on, since a scene that overrides ``detector_model`` can
    select a chain without that mode's stage.  The lossless compressor's cuts need a
    frame of 12-bit words.

    Parameters:
        scene: The typed scene, which sets ``artifacts``.
        detector: The scene's ``detector`` block, or an empty one.
        defaults: The camera's detector values in the selected readout mode.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: On the first such mode.
    """
    instrument = scene.instrument
    model = detector.detector_model or defaults.detector_model
    modes = artifacts_mode_maps(scene.artifacts)
    for name in modes:
        if not mode_available(name, instrument):
            raise SimSceneValidationError.for_key(
                source,
                mode_unavailable_message(name, instrument),
                at=f'artifacts.{name}',
                reads=[f'artifacts.{name}', 'instrument'],
            )
        mode = ARTIFACT_MODES[name]
        if model not in mode.detector_models:
            raise SimSceneValidationError.for_key(
                source,
                f'artifact mode {name!r} renders only with the {_chain_names(mode)} '
                f'detector model. This scene uses detector_model {model}.',
                at=f'artifacts.{name}',
                reads=[f'artifacts.{name}', 'detector.detector_model', 'instrument'],
            )
    groups = instrument_default_groups(getattr(scene.artifacts, 'instrument_defaults', None))
    if 'reseau_scars' in modes:
        _check_reseau_positions(
            modes['reseau_scars'],
            instrument=instrument,
            detector_artifacts='detector_artifacts' in groups,
            source=source,
        )
    if 'detector_artifacts' in groups:
        for name in sorted(instrument_default_modes(instrument)):
            mode = ARTIFACT_MODES[name]
            if model not in mode.detector_models:
                raise SimSceneValidationError.for_key(
                    source,
                    f'the detector_artifacts group of '
                    f'artifacts.instrument_defaults turns on artifact mode {name!r}. '
                    f'That mode renders only with the {_chain_names(mode)} detector model. '
                    f'This scene uses detector_model {model}. Drop the group or the '
                    f'detector_model override.',
                    at='artifacts.instrument_defaults',
                    reads=[
                        'artifacts.instrument_defaults',
                        'detector.detector_model',
                        'instrument',
                    ],
                )
    quantization = detector.quantization or defaults.quantization
    if 'compression_truncated_lines' in modes and quantization in EIGHT_BIT_QUANTIZATIONS:
        # The compressor's budget of one uncompressed line per pair was measured on 12-bit
        # frames, packed in 16-bit words; no measurement gives an 8-bit frame's budget.
        raise SimSceneValidationError.for_key(
            source,
            f'artifacts.compression_truncated_lines models a compressor with a '
            f'budget measured on 12-bit frames. This scene quantizes with '
            f'{quantization!r}. That quantization downlinks 8-bit words. Drop the mode or '
            f'quantize with exact.',
            at='artifacts.compression_truncated_lines',
            reads=['artifacts.compression_truncated_lines', 'detector.quantization', 'instrument'],
        )


def _check_reseau_positions(
    values: object, *, instrument: str, detector_artifacts: bool, source: str
) -> None:
    """Refuse an active reseau_scars mode that has no positions table, or one not shipped.

    A mode whose resolved probability is 0 does not draw a scar, so it does not need a table.

    Parameters:
        values: The scene's ``reseau_scars`` parameter instance.
        instrument: The sim instrument name.
        detector_artifacts: Whether the scene turns on the camera's ``detector_artifacts``
            group.
        source: The label that begins each error message.

    Raises:
        SimSceneValidationError: If the scene and the camera both leave the table unset, or the
            table is not shipped with the package.
    """
    resolved = resolve_mode_with_catalog(
        'reseau_scars',
        mode_scene_map(values),
        instrument,
        detector_artifacts=detector_artifacts,
    )
    if not float(resolved['probability']) > 0.0:
        return
    positions = resolved['positions']
    available = reseau_table_names()
    reads = ['artifacts.reseau_scars.positions', 'instrument']
    if positions is None:
        message = (
            f'artifacts.reseau_scars does not set a positions table, and instrument {instrument!r} '
            f'does not state one. Set positions to one of {list(available)}.'
        )
    elif positions not in available:
        message = (
            f'artifacts.reseau_scars.positions {positions!r} is not a shipped reseau table. '
            f'Available tables: {list(available)}.'
        )
    else:
        return
    raise SimSceneValidationError.for_key(
        source, message, at='artifacts.reseau_scars.positions', reads=reads
    )


def _chain_names(mode: ArtifactMode) -> str:
    """The detector chains that render ``mode``, joined for a message."""
    return ' and '.join(sorted(mode.detector_models))


def _check_chain_fits_camera(detector: DetectorOverride, *, instrument: str, source: str) -> None:
    """Refuse a CCD chain on a camera whose entry is a vidicon.

    A vidicon entry does not state an electron scale, signal fraction, or full well in
    electrons, so a CCD override would resolve a signal scale of zero and would not render an
    extended source.
    """
    if detector.detector_model == 'ccd' and instrument_entry(instrument).detector.vidicon:
        raise SimSceneValidationError.for_key(
            source,
            f'detector.detector_model ccd is not available for instrument {instrument!r}, '
            'a vidicon camera. Leave detector_model out, or set it to vidicon.',
            at='detector.detector_model',
            reads=['detector.detector_model', 'instrument'],
        )


def _check_cataloged(detector: DetectorOverride, *, instrument: str, source: str) -> None:
    """Refuse a readout mode, filter, or downlink table the camera lacks."""
    if detector.binning is not None:
        available = cataloged_binnings(instrument)
        if detector.binning not in available:
            raise SimSceneValidationError.for_key(
                source,
                f'detector.binning {detector.binning} is not a readout '
                f'mode listed for instrument {instrument!r}. '
                f'Available binnings: {list(available)}.',
                at='detector.binning',
                reads=['detector.binning', 'instrument'],
            )
    if detector.filter is not None:
        entry = instrument_entry(instrument).detector
        try:
            if entry.vidicon is not None:
                resolve_vidicon_dn_scale(instrument, detector.filter)
            elif (detector.detector_model or entry.detector_model) == 'vidicon':
                raise FilterCatalogError(
                    'filter sets the CCD signal scale. The vidicon detector model does not '
                    'use a reference exposure.'
                )
            else:
                resolve_filter_throughput(instrument, detector.filter)
        except FilterCatalogError as exc:
            raise SimSceneValidationError.for_key(
                source,
                f'detector.filter: {exc}',
                at='detector.filter',
                reads=['detector.filter', 'instrument'],
            ) from exc
    if detector.downlink_table is not None:
        tables = downlink_table_names(instrument)
        if detector.downlink_table not in tables:
            raise SimSceneValidationError.for_key(
                source,
                f'detector.downlink_table {detector.downlink_table!r} is not listed '
                f'for instrument {instrument!r}. Available tables: {list(tables)}.',
                at='detector.downlink_table',
                reads=['detector.downlink_table', 'instrument'],
            )


def _check_gain_state(
    detector: DetectorOverride, defaults: Detector, *, instrument: str, source: str
) -> None:
    """Refuse a gain state that the selected readout mode does not catalog.

    A readout mode may state its own gain table, and the renderer reads the selected
    mode's, so the state is checked against the table ``defaults`` holds.
    """
    if detector.gain_state is None:
        return
    table = defaults.gain_table
    if detector.gain_state not in table:
        raise SimSceneValidationError.for_key(
            source,
            f'detector.gain_state {detector.gain_state} is not listed for '
            f'instrument {instrument!r}. Available states: {sorted(table)}.',
            at='detector.gain_state',
            reads=['detector.gain_state', 'detector.binning', 'instrument'],
        )


def _check_bias_cataloged(
    detector: DetectorOverride, defaults: Detector, *, instrument: str, source: str
) -> None:
    """Refuse a gain state and readout mode that no real frame used.

    The camera's bias table lists the states a real frame read out with, in each
    readout mode, and a second table lists those measured with the ``ls8b``
    quantization.  A scene that states its own ``bias_dn`` needs no table entry.
    """
    if detector.bias_dn is not None:
        return
    state = detector.gain_state
    if state is None:
        state = defaults.default_gain_state or 0
    quantization = detector.quantization or defaults.quantization
    if not defaults.has_bias_for_state(state, quantization):
        binning = detector.binning or DEFAULT_BINNING
        level = ' with the ls8b quantization' if quantization == 'ls8b' else ''
        raise SimSceneValidationError.for_key(
            source,
            f'instrument {instrument!r} does not list a bias for gain state '
            f'{state} at binning {binning}{level}. Real frames never used that combination. '
            f'Choose another gain state or readout mode, or set detector.bias_dn.',
            at='detector.gain_state',
            reads=[
                'detector.gain_state',
                'detector.binning',
                'detector.quantization',
                'detector.bias_dn',
                'instrument',
            ],
        )


def _check_quantization_keys_used(
    detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse a detector key that the frame's quantization never reads.

    Only the ``sqrt_lut`` quantization decodes through ``downlink_table``, and only
    ``contour_8bit`` posterizes to ``contour_step``.  The frame's quantization is the
    block's own, else the camera's for the selected readout mode, which ``defaults``
    holds.
    """
    quantization = detector.quantization or defaults.quantization
    for key, reader in QUANTIZATION_READERS.items():
        value = getattr(detector, key)
        if value is not None and quantization != reader:
            raise SimSceneValidationError.for_key(
                source,
                f'detector.{key} {value!r} is ignored. Only the {reader} '
                f'quantization reads it. This scene quantizes with {quantization!r}. Set '
                f'detector.quantization: {reader}, or drop the key.',
                at=f'detector.{key}',
                reads=[
                    f'detector.{key}',
                    'detector.quantization',
                    'detector.binning',
                    'instrument',
                ],
            )


def _check_downlink_table_ceiling(
    detector: DetectorOverride, defaults: Detector, *, instrument: str, source: str
) -> None:
    """Refuse a companded frame whose downlink table decodes above the ADC ceiling.

    The rule is the table's own, which the detector stage applies too:
    :meth:`~spindoctor.sim.instruments.schema.DownlinkTable.check_ceiling`.  The
    ceiling is the block's ``saturation_dn``, else the camera's.  Only the ``sqrt_lut``
    quantization decodes through a table.  ``defaults`` holds the camera's values in the
    selected readout mode.
    """
    if (detector.quantization or defaults.quantization) != 'sqrt_lut':
        return
    table = resolve_downlink_table(instrument, detector.downlink_table)
    if table is None:
        return
    saturation_dn = detector.saturation_dn or defaults.saturation_dn
    try:
        table.check_ceiling(saturation_dn)
    except ValueError as exc:
        raise SimSceneValidationError.for_key(
            source,
            f'detector.saturation_dn {saturation_dn:g}: {exc}. Raise the ceiling '
            f'or choose another downlink table.',
            at='detector.downlink_table',
            reads=[
                'detector.saturation_dn',
                'detector.downlink_table',
                'detector.quantization',
                'instrument',
            ],
        ) from exc


def _check_exposure_outlasts_shutter_offset(
    scene: Scene, detector: DetectorOverride, defaults: Detector, *, source: str
) -> None:
    """Refuse a frame the shutter offset cannot describe.

    A frame wider than the detector has columns past its edge, which the offset cannot
    place.  An exposure no longer than the offset in some column means that column's
    shutter would never open, so it would collect no light, and its calibrated value
    would divide by a time that is not positive.  The vidicon chain does not take an
    offset.  ``defaults`` holds the camera's values in the selected readout mode.
    """
    if (detector.detector_model or defaults.detector_model) != 'ccd':
        return
    binning = detector.binning or DEFAULT_BINNING
    offset = resolve_shutter_offset_sec(scene.instrument, size_u=scene.size_u, binning=binning)
    if offset is None:
        return
    native_size_px = instrument_entry(scene.instrument).native_frame_size_px
    if native_size_px is not None and scene.size_u * binning > native_size_px:
        raise SimSceneValidationError.for_key(
            source,
            f'size_u {scene.size_u} at binning {binning} spans '
            f'{scene.size_u * binning} native pixels. That is wider than the '
            f'{native_size_px} native pixels of instrument {scene.instrument!r}. '
            f"The instrument's shutter offset is known only across its detector.",
            at='size_u',
            reads=['size_u', 'detector.binning', 'detector.detector_model', 'instrument'],
        )
    exposure_sec = DEFAULT_EXPOSURE_SEC if scene.exposure_sec is None else scene.exposure_sec
    longest = float(offset.max())
    if exposure_sec <= longest:
        raise SimSceneValidationError.for_key(
            source,
            f'exposure_sec {exposure_sec:g} is not longer than the shutter offset '
            f'of instrument {scene.instrument!r}. The offset reaches {longest:.6f} s on this '
            f'frame. Part of the frame would not collect any light.',
            at='exposure_sec',
            reads=[
                'exposure_sec',
                'size_u',
                'detector.binning',
                'detector.detector_model',
                'instrument',
            ],
        )
