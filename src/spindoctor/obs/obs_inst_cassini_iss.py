import math
import re
import sys
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, cast

import host_cassini
import numpy as np
import vicar
from filecache import FCPath
from oops.host import is_pds3_null

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.support.sclk import exposure_counts, fractional_count
from spindoctor.support.time import et_to_utc
from spindoctor.support.types import NDArrayAnyType, NDArrayBoolType, NDArrayFloatType, PathLike

from .obs_snapshot_inst import HostLabel, ObsSnapshotInst, TwinFrameSettings, _is_absence

# SCLK01_MODULI_82 and SCLK01_OFFSETS_82 of the Cassini spacecraft clock kernel,
# $OOPS_RESOURCES/SPICE/Cassini/SCLK/cas00172.tsc: whole seconds, then 1/256-second ticks.
_SCLK_MODULI = (4294967296, 256)
_SCLK_OFFSETS = (0, 0)

_GAIN_STATES = ('215', '95', '29', '12')
"""The gain states as the ``star_photometry`` tables spell them, indexed by the host's gain
mode (0 to 3): the nominal electrons per DN the label's ``GAIN_MODE_ID`` gives."""

_READOUT_MODES = frozenset({'FULL', 'SUM2', 'SUM4'})
"""The readout modes the label's ``INSTRUMENT_MODE_ID`` gives: a full frame, or one summed
2x2 or 4x4 on the chip."""

_RAW_CONVERSIONS = frozenset({'12BIT', 'TABLE'})
"""The label's ``DATA_CONVERSION_TYPE`` values whose raw products give every pixel's 12-bit
DN: as stored (``12BIT``), or through the 12-to-8-bit table (``TABLE``).  An ``8LSB`` frame
kept only the low 8 bits."""

LUT_PATH = 'volumes/COISS_0xxx/COISS_0011/calib/lut/lut.tab'
"""The calibration volume's inverse 12-to-8-bit table, as a path from the holdings root.

It comes from Appendix F1 of the ISS ground calibration report."""

_SCLK_TICK_DIGITS = 3
"""Digits in the tick field of a spacecraft clock count as an image label writes it."""

_METADATA_PREFIX = 'cassini:'
"""The namespace prefix every published attribute carries."""

_LABEL_METADATA: tuple[tuple[str, str | None, int | None], ...] = (
    ('mission_phase_name', 'MISSION_PHASE_NAME', None),
    ('spacecraft_clock_count_partition', 'SPACECRAFT_CLOCK_CNT_PARTITION', None),
    ('spacecraft_clock_start_count', 'SPACECRAFT_CLOCK_START_COUNT', None),
    ('spacecraft_clock_stop_count', 'SPACECRAFT_CLOCK_STOP_COUNT', None),
    ('limitations', 'DESCRIPTION', None),
    ('antiblooming_state_flag', 'ANTIBLOOMING_STATE_FLAG', None),
    ('bias_strip_mean', 'BIAS_STRIP_MEAN', None),
    ('calibration_lamp_state_flag', 'CALIBRATION_LAMP_STATE_FLAG', None),
    ('command_file_name', 'COMMAND_FILE_NAME', None),
    ('command_sequence_number', 'COMMAND_SEQUENCE_NUMBER', None),
    ('dark_strip_mean', 'DARK_STRIP_MEAN', None),
    ('data_conversion_type', 'DATA_CONVERSION_TYPE', None),
    ('delayed_readout_flag', 'DELAYED_READOUT_FLAG', None),
    ('detector_temperature', 'DETECTOR_TEMPERATURE', None),
    ('electronics_bias', 'ELECTRONICS_BIAS', None),
    ('earth_received_start_time', 'EARTH_RECEIVED_START_TIME', None),
    ('earth_received_stop_time', 'EARTH_RECEIVED_STOP_TIME', None),
    ('expected_maximum_full_well', 'EXPECTED_MAXIMUM', 0),
    ('expected_maximum_DN_sat', 'EXPECTED_MAXIMUM', 1),
    ('expected_packets', 'EXPECTED_PACKETS', None),
    ('exposure_duration', 'EXPOSURE_DURATION', None),
    ('filter_name_1', 'FILTER_NAME', 0),
    ('filter_name_2', 'FILTER_NAME', 1),
    ('filter_temperature', 'FILTER_TEMPERATURE', None),
    ('flight_software_version_id', 'FLIGHT_SOFTWARE_VERSION_ID', None),
    ('gain_mode_id', 'GAIN_MODE_ID', None),
    ('ground_software_version_id', 'SOFTWARE_VERSION_ID', None),
    ('image_mid_time', 'IMAGE_MID_TIME', None),
    ('image_number', 'IMAGE_NUMBER', None),
    ('image_time', 'IMAGE_TIME', None),
    ('image_observation_type', 'IMAGE_OBSERVATION_TYPE', None),
    ('instrument_data_rate', 'INSTRUMENT_DATA_RATE', None),
    ('instrument_mode_id', 'INSTRUMENT_MODE_ID', None),
    ('inst_cmprs_type', 'INST_CMPRS_TYPE', None),
    ('inst_cmprs_param_malgo', 'INST_CMPRS_PARAM', 0),
    ('inst_cmprs_param_tb', 'INST_CMPRS_PARAM', 1),
    ('inst_cmprs_param_blocks', 'INST_CMPRS_PARAM', 2),
    ('inst_cmprs_param_quant', 'INST_CMPRS_PARAM', 3),
    ('inst_cmprs_rate_expected_bits', 'INST_CMPRS_RATE', 0),
    ('inst_cmprs_rate_actual_bits', 'INST_CMPRS_RATE', 1),
    ('inst_cmprs_ratio', 'INST_CMPRS_RATIO', None),
    ('light_flood_state_flag', 'LIGHT_FLOOD_STATE_FLAG', None),
    ('method_description', 'METHOD_DESC', None),
    ('missing_lines', 'MISSING_LINES', None),
    ('missing_packet_flag', 'MISSING_PACKET_FLAG', None),
    ('observation_id', 'OBSERVATION_ID', None),
    ('optics_temperature_front', 'OPTICS_TEMPERATURE', 0),
    ('optics_temperature_back', 'OPTICS_TEMPERATURE', 1),
    ('order_number', 'ORDER_NUMBER', None),
    ('parallel_clock_voltage_index', 'PARALLEL_CLOCK_VOLTAGE_INDEX', None),
    ('pds3_product_creation_time', 'PRODUCT_CREATION_TIME', None),
    ('pds3_product_version_type', 'PRODUCT_VERSION_TYPE', None),
    ('pds3_target_desc', 'TARGET_DESC', None),
    ('pds3_target_list', 'TARGET_LIST', None),
    ('pds3_target_name', 'TARGET_NAME', None),
    ('pre-pds_version_number', None, None),
    ('prepare_cycle_index', 'PREPARE_CYCLE_INDEX', None),
    ('readout_cycle_index', 'READOUT_CYCLE_INDEX', None),
    ('received_packets', 'RECEIVED_PACKETS', None),
    ('sensor_head_electronics_temperature', 'SENSOR_HEAD_ELEC_TEMPERATURE', None),
    ('sequence_id', 'SEQUENCE_ID', None),
    ('sequence_number', 'SEQUENCE_NUMBER', None),
    ('sequence_title', 'SEQUENCE_TITLE', None),
    ('shutter_mode_id', 'SHUTTER_MODE_ID', None),
    ('shutter_state_id', 'SHUTTER_STATE_ID', None),
    ('start_time_doy', 'START_TIME', None),
    ('stop_time_doy', 'STOP_TIME', None),
    ('telemetry_format_id', 'TELEMETRY_FORMAT_ID', None),
    ('valid_maximum_full_well', 'VALID_MAXIMUM', 0),
    ('valid_maximum_DN_sat', 'VALID_MAXIMUM', 1),
)
"""What the host publishes about a Cassini ISS image, and where each value comes from.

Each entry is an attribute of the Cassini data dictionary's ``ISS_Specific_Attributes``,
the PDS3 label keyword that states it, and, for a keyword holding several values, which
of them.  The attributes are the dictionary's whole set, in the order the dictionary
declares them, and each is published under that name behind ``_METADATA_PREFIX``.

The names are the dictionary's rather than the label's so that one navigation document
says the same thing whether it was built from a PDS3 volume or from a PDS4 source
bundle, and whether the image file was raw or calibrated.

The values are read from the host's ``dict``, which merges the PDS3 label and the VICAR
header under the PDS3 names, except the two raw-product keywords of
``_RAW_PRODUCT_KEYWORDS``, which are read from the header.  The host gives each value the
type given by the label parser, except a time, which it gives as the text written in its
source.  A set is the one value that cannot be held in a metadata document, and it is
written as a list (see :func:`_document_value`).  A keyword filling several attributes is
then split by position: ``EXPECTED_MAXIMUM``, ``FILTER_NAME``, ``INST_CMPRS_PARAM``,
``INST_CMPRS_RATE``, ``OPTICS_TEMPERATURE`` and ``VALID_MAXIMUM`` give their values in the
label's own order, and each is published as the host gives it.  A keyword given as one
value fills the first of its attributes and leaves the rest None (see :func:`_element`).
Everything else keeps the form given by the host: a number stays a number and text stays
text.

``pre-pds_version_number`` is stated by no keyword, which is what its ``None`` keyword
records; the image's file name states it instead (see :func:`_version_number`).  Every
other attribute is a keyword stated in the archive's PDS3 labels.  The host leaves out a
value that no label gives, or that a label writes as a placeholder for a missing value,
such as ``N/A``, or ``-999`` for a temperature.  Such an attribute is published as None,
so that the published set is the same for every image.
"""

_RAW_PRODUCT_KEYWORDS = frozenset({'DESCRIPTION', 'PRODUCT_CREATION_TIME'})
"""The keywords whose attributes describe the raw image product, read from its header.

The data dictionary's ``limitations`` and ``pds3_product_creation_time`` are the raw
product's.  The VICAR header of a calibrated image keeps the raw product's values, while
its PDS3 label gives the calibrated product's own: the calibration's history and the
date it ran, such as 2019-06-09.  The host's merged ``dict`` takes the label's, so these
two are read from ``header_dict``, which the host keeps verbatim.
"""

_IMAGE_NAME_VERSION = re.compile(r'^[NW]\d{10}_(\d+)(?:_|\.|$)', re.IGNORECASE)
"""The version number in an image's file name: the segment after the image number.

``N1521598221_1.IMG`` and ``N1521598221_1_CALIB.IMG`` both state ``1``, so a raw file and
its calibrated counterpart publish the same version.
"""


def read_lut(path: PathLike) -> NDArrayFloatType:
    """Return the inverse lookup table of table-encoded images: 12-bit DN per 8-bit DN.

    Parameters:
        path: The calibration volume's ``lut.tab`` (:data:`LUT_PATH`).

    Returns:
        The 256 12-bit values, indexed by the 8-bit value.

    Raises:
        ValueError: If the table does not hold 256 values.
    """
    text = FCPath(path).read_text().split('\\begindata', 1)[1]
    values = np.array([float(v) for v in re.findall(r'\d+', text)])
    if values.size != 256:
        raise ValueError(f'{path} holds {values.size} values, not 256')
    return values


def decode_raw(data: NDArrayAnyType, conversion: str, lut: NDArrayFloatType) -> NDArrayFloatType:
    """Return a raw image's 12-bit DN.

    Parameters:
        data: The raw image as stored.
        conversion: The label's ``DATA_CONVERSION_TYPE``: ``TABLE`` or ``12BIT``.
        lut: The inverse lookup table (see :func:`read_lut`).

    Returns:
        The image in 12-bit DN, with a missing pixel (stored as 0) kept at 0.

    Raises:
        ValueError: If the conversion type is not ``TABLE`` or ``12BIT``.
    """
    values = np.asarray(data)
    if conversion == '12BIT':
        decoded_12bit: NDArrayFloatType = values.astype(np.float64)
        return decoded_12bit
    if conversion != 'TABLE':
        raise ValueError(f'unsupported DATA_CONVERSION_TYPE {conversion!r}')
    codes = np.clip(values.astype(np.int64), 0, 255)
    decoded: NDArrayFloatType = lut[codes]
    decoded[codes == 0] = 0.0
    return decoded


def cassini_clipped_pixels(
    image_path: Any, conversion: str | None, *, saturation_dn: float
) -> NDArrayBoolType | None:
    """Which pixels of a calibrated Cassini ISS frame are saturated in its raw product.

    The raw product lies under ``volumes/``, and the calibrated one under ``calibrated/``.
    The raw product's name is the calibrated name without ``_CALIB``.  A pixel is saturated
    when its 12-bit DN reaches ``saturation_dn``.  A frame sent through the 12-to-8-bit
    table is decoded through the inverse table first, read from :data:`LUT_PATH` under the
    holdings root that holds the raw product's ``volumes/`` tree.

    Parameters:
        image_path: The calibrated product's path (``..._CALIB.IMG``), as an
            :class:`~filecache.FCPath` or a string.
        conversion: The frame's ``DATA_CONVERSION_TYPE``.
        saturation_dn: The saturation level of the raw camera block (``cassini_iss``) for
            the frame's readout mode and gain state, in 12-bit DN
            (:meth:`ObsCassiniISS.raw_saturation_level`).

    Returns:
        A mask in the frame's shape, or None when the product is not a calibrated one
        or its conversion type does not give 12-bit DN.

    Raises:
        FileNotFoundError: If the raw product, or the inverse table of a table frame,
            cannot be retrieved.
        ValueError: If a table frame's raw product does not lie under a ``volumes/``
            directory, so the inverse table cannot be found.
    """
    raw_path = _raw_product_path(image_path, conversion)
    if raw_path is None:
        return None
    raw = np.asarray(vicar.VicarImage(raw_path).data_2d)
    return _saturated_pixels(raw, raw_path, cast(str, conversion), saturation_dn=saturation_dn)


def _raw_product_path(image_path: Any, conversion: str | None) -> FCPath | None:
    """The raw product of a calibrated Cassini ISS frame whose conversion gives 12-bit DN.

    Parameters:
        image_path: The calibrated product's path, as an :class:`~filecache.FCPath` or a
            string.
        conversion: The frame's ``DATA_CONVERSION_TYPE``.

    Returns:
        The raw product's path, or None when the product is not a calibrated one or its
        conversion type does not give 12-bit DN.
    """
    path = FCPath(image_path)
    if '_CALIB' not in path.name or conversion not in _RAW_CONVERSIONS:
        return None
    # Built from the path's own parents so the raw path keeps its file cache and URL
    # translators.  The topmost calibrated/ directory becomes volumes/.
    raw_dir = path.parent
    calibrated = [p for p in path.parent.parents if p.name == 'calibrated']
    if calibrated:
        raw_dir = calibrated[-1].parent / 'volumes' / path.parent.relative_to(calibrated[-1])
    return raw_dir / path.name.replace('_CALIB', '')


def _saturated_pixels(
    raw: NDArrayAnyType, raw_path: FCPath, conversion: str, *, saturation_dn: float
) -> NDArrayBoolType:
    """Which pixels of a raw Cassini ISS product reach a level in 12-bit DN.

    Parameters:
        raw: The raw product's image as stored.
        raw_path: The raw product's path, under whose ``volumes/`` tree a table frame's
            inverse table lies.
        conversion: The frame's ``DATA_CONVERSION_TYPE``, ``TABLE`` or ``12BIT``.
        saturation_dn: The level, in 12-bit DN.

    Returns:
        A mask in the image's shape.

    Raises:
        FileNotFoundError: If a table frame's inverse table cannot be retrieved.
        ValueError: If a table frame's raw product does not lie under a ``volumes/``
            directory.
    """
    if conversion == 'TABLE':
        raw = _decode_table(raw, raw_path)
    return np.asarray(raw >= saturation_dn, dtype=bool)


def _decode_table(raw: NDArrayAnyType, raw_path: FCPath) -> NDArrayFloatType:
    """A raw Cassini ISS product sent through the 12-to-8-bit table, in 12-bit DN.

    Parameters:
        raw: The raw product's image as stored, in 8-bit codes.
        raw_path: The raw product's path, under whose ``volumes/`` tree the inverse table
            lies (:data:`LUT_PATH`).

    Returns:
        The image in 12-bit DN, with a missing pixel kept at 0.

    Raises:
        FileNotFoundError: If the inverse table cannot be retrieved.
        ValueError: If the raw product does not lie under a ``volumes/`` directory.
    """
    volumes = [p for p in raw_path.parents if p.name == 'volumes']
    if not volumes:
        raise ValueError(
            f'{raw_path} does not lie under a volumes/ directory, so its 12-to-8-bit table '
            'cannot be found'
        )
    return decode_raw(raw, 'TABLE', read_lut(volumes[-1].parent / LUT_PATH))


def _version_number(image_name: str) -> int | None:
    """Return the internal version number an image's file name states.

    The PDS3 file name carries it and no label keyword does, which is why it is read
    from the name.  A name that does not carry one states no version.

    Parameters:
        image_name: Basename of the image file, such as ``N1521598221_1_CALIB.IMG``.

    Returns:
        The version number, or None when the name does not state one.
    """
    match = _IMAGE_NAME_VERSION.match(image_name)
    return None if match is None else int(match.group(1))


def _element(value: Any, index: int) -> Any:
    """Return the value one position of a label keyword states.

    A keyword stating several values fills the attribute at each position from the value
    written there.  A keyword stating a single value fills the first attribute with it
    and leaves the later ones None, because one value is a reading the label has and the
    later positions are readings it does not: ``OPTICS_TEMPERATURE`` given as one number
    is a front optics temperature and no rear one, which is what the two-value form says
    as well when its rear reading is missing, as for a camera with no rear sensor.

    Parameters:
        value: What the host gives for the keyword, or None when it gives nothing.
        index: Which position to take, counting from zero.

    Returns:
        The value at that position, as the host gives it, or None when nothing reaches
        that position.
    """
    if not isinstance(value, list | tuple):
        return value if index == 0 else None
    return value[index] if index < len(value) else None


def _document_value(label: Mapping[str, Any], keyword: str) -> Any:
    """Return a keyword's value from the host's metadata in a form a document can hold.

    The host gives a time as the text written in its source, so a time is returned as it
    is: in the PDS3 label's form, or, for a time taken by the host from the VICAR header
    alone, in the header's form, ``YYYY-DDDTHH:MM:SS.sssZ``.  A set has no form in a
    metadata document, so it is written as a list in the label's order, which the label
    parser keeps under the keyword with ``_list`` appended.  A set taken by the host from
    the VICAR header has no such list, because the label parser did not read the header,
    and is written as a sorted list.  Every other value is returned as it is.

    Parameters:
        label: The image's metadata, the host's ``dict``.
        keyword: The keyword to read.

    Returns:
        The value, or None when the metadata does not give the keyword.
    """
    value = label.get(keyword, None)
    if isinstance(value, set | frozenset):
        return label.get(f'{keyword}_list', sorted(value))
    return value


def _label_metadata(
    label: Mapping[str, Any], image_name: str, *, header: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return the dictionary attributes an image states, under their own names.

    Every attribute listed in ``_LABEL_METADATA`` is published, so the block has the same
    keys for every image; one whose keyword is missing from the metadata is None.  When
    the host read the VICAR header, the keywords of ``_RAW_PRODUCT_KEYWORDS`` are read
    from it alone (see there), and are None where it lacks them; every other keyword comes
    from the merged metadata.

    Parameters:
        label: The image's metadata, the host's ``dict``.
        image_name: Basename of the image file, which states the version number.
        header: The image's VICAR header, the host's ``header_dict``, or None when the
            host did not read it.

    Returns:
        The value of each attribute, keyed by that attribute behind
        ``_METADATA_PREFIX``, in the dictionary's own order.
    """
    metadata: dict[str, Any] = {}
    for attribute, keyword, element in _LABEL_METADATA:
        if keyword is None:
            value = _version_number(image_name)
        elif keyword in _RAW_PRODUCT_KEYWORDS and header is not None:
            # Never the merged value, which is the calibrated label's own.  header_dict is
            # verbatim, so it keeps the placeholders left out by the host.
            raw = header.get(keyword)
            value = None if is_pds3_null(raw) else raw
        elif element is None:
            value = _document_value(label, keyword)
        else:
            value = _element(_document_value(label, keyword), element)
        metadata[f'{_METADATA_PREFIX}{attribute}'] = value
    return metadata


def _sclk_count(count: str) -> Fraction:
    """Return a Cassini spacecraft clock count as seconds, with its ticks as a fraction.

    A count is ``SECONDS.TICKS``: whole seconds, then the 1/256-second ticks past them,
    written as three digits, so ``1459229915.075`` is ``1459229915 + 75 / 256``, or
    ``1459229915.29296875``.  A tick field with fewer digits has lost its trailing zeros,
    as an index table's copy of a count can, and is padded back on the right:
    ``1347929382.11`` is ``1347929382.110``.

    Parameters:
        count: The count as text.

    Returns:
        The count in seconds of the clock, exactly.
    """
    seconds, _, ticks = count.strip().partition('.')
    return fractional_count(
        (int(seconds), int(ticks.ljust(_SCLK_TICK_DIGITS, '0'))), _SCLK_MODULI, _SCLK_OFFSETS
    )


def _published_sclk(start: str | None, stop: str | None) -> dict[str, float | None]:
    """Return the spacecraft clock counts Cassini ISS publishes for one exposure.

    A Cassini ISS label's two counts mark the start and the end of the exposure, so the
    count halfway between them is its middle.

    Parameters:
        start: The label's ``SPACECRAFT_CLOCK_START_COUNT``, or None when it carries none.
        stop: The label's ``SPACECRAFT_CLOCK_STOP_COUNT``, or None when it carries none.

    Returns:
        ``start_time_sclk`` and ``end_time_sclk``, the two counts in seconds of the
        clock, and ``midtime_sclk``, their exact mean; a count the label does not carry
        is None, and so is the mean when either count is.
    """
    return exposure_counts(
        None if start is None else _sclk_count(start),
        None if stop is None else _sclk_count(stop),
        bracketed=True,
    )


class ObsCassiniISS(ObsSnapshotInst, HostLabel):
    """Implements an observation of a Cassini ISS image.

    This class provides specialized functionality for accessing and analyzing Cassini
    ISS image data.
    """

    detector: str
    """The camera, ``'NAC'`` or ``'WAC'``."""

    filter1: str
    """The filter in the first filter wheel, as the label gives it.

    Absent, like ``filter2``, unless the labels give both filters.
    """

    filter2: str
    """The filter in the second filter wheel, as the label names it."""

    gain_mode: int
    """The gain state, 0 to 3 for 215, 95, 29 and 12 electrons per DN; absent if unknown."""

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the PDS3 label beside a Cassini ISS image file.

        A PDS3 volume of Cassini ISS images gives each image file, raw
        (``N1454725799_1.IMG``) or calibrated (``N1454725799_1_CALIB.IMG``), a detached
        label beside it with the same name and the suffix ``.LBL``.

        Parameters:
            image: The image file.

        Returns:
            The label file, whether or not it exists.
        """
        return (image.with_suffix('.LBL'),)

    @staticmethod
    @logged_section('obs', 'LOAD IMAGE')
    def from_file(
        path: PathLike,
        *,
        config: Config | None = None,
        extfov_margin_vu: tuple[int, int] | None = None,
        label: PathLike | None = None,
        **kwargs: Any,
    ) -> 'ObsCassiniISS':
        """Creates an ObsCassiniISS from a Cassini ISS image file.

        The host reads the image's PDS3 label together with the image file (see
        :meth:`label_files`).

        Parameters:
            path: Path to the Cassini ISS image file.
            config: Configuration object to use. If None, uses the default configuration.
            extfov_margin_vu: Optional tuple that overrides the extended field of view margins
                found in the config.
            label: The image's PDS3 label, if known; otherwise the label beside the image.
            **kwargs: Additional keyword arguments:

                - fast_distortion: Whether to use a fast distortion model.

                - return_all_planets: Whether the host lists the kernels of every planet,
                  not only Jupiter or Saturn.

        Returns:
            An ObsCassiniISS object containing the image data and metadata.

        Raises:
            OSError, RuntimeError: If the SPICE kernels lack data the image needs, such as
                its pointing, which cspyce reports when the observation is first used.
            oops.host.HostError: If the host cannot read the image or its label.
            ValueError: If the configuration has no section for the image's camera.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        fast_distortion = kwargs.get('fast_distortion', True)
        return_all_planets = kwargs.get('return_all_planets', True)

        logger.debug(f'Reading Cassini ISS image {path}')
        logger.debug(f'  Fast distortion: {fast_distortion}')
        logger.debug(f'  Return all planets: {return_all_planets}')
        obs = host_cassini.CassiniISS.from_file(
            ObsCassiniISS.host_file(path, label=label),
            fast_distortion=fast_distortion,
            return_all_planets=return_all_planets,
        )
        # The host inserts the camera and the image as subfields, which the Snapshot it
        # returns does not declare.
        detector = str(obs.subfields['detector']).lower()
        data: NDArrayAnyType = obs.subfields['data']
        fc_path = FCPath(path)
        # Cassini ISS CALIB products carry pixels in I/F units; the RAW
        # and CALIB pipelines have different blank / saturation /
        # noisy thresholds.  ``_CALIB.IMG`` in the filename selects the
        # ``cassini_iss_calib`` config block instead of ``cassini_iss``.
        is_calibrated = '_CALIB' in fc_path.name.upper()
        inst_section = 'cassini_iss_calib' if is_calibrated else 'cassini_iss'
        camera = config.camera_block(inst_section, detector)
        if extfov_margin_vu is None:
            extfov_margin_vu = camera.extfov_margin_for(data.shape[0])
        logger.debug(f'  Data shape: {data.shape}')
        logger.debug(f'  Extfov margin vu: {extfov_margin_vu}')
        # TODO This is slow when debug turned off
        logger.debug(f'  Data min: {np.min(data)}, max: {np.max(data)}')

        new_obs = ObsCassiniISS(obs, config=config, extfov_margin_vu=extfov_margin_vu)
        new_obs._camera_block = camera
        return new_obs

    def star_min_usable_vmag(self) -> float:
        """Returns the minimum usable magnitude for stars in this observation.

        Returns:
            The minimum usable magnitude for stars in this observation.
        """

        if self.detector == 'WAC':
            return 0.0

        return 0.0

    @property
    def _star_photometry_path(self) -> str:
        """The key path of this camera's star photometry, which a message gives."""
        section = (
            'cassini_iss_calib' if self.inst_config.data_units == 'calibrated_if' else 'cassini_iss'
        )
        return f'{section}.{str(self.detector).lower()}.star_photometry'

    @property
    def readout_mode(self) -> str:
        """The readout mode this observation was read out in.

        Returns:
            The label's ``INSTRUMENT_MODE_ID``: ``'FULL'``, or ``'SUM2'`` or ``'SUM4'`` for a
            frame summed 2x2 or 4x4 on the chip.

        Raises:
            ValueError: If the label does not give a readout mode the camera has.
        """
        mode = self.dict.get('INSTRUMENT_MODE_ID', None)
        if mode not in _READOUT_MODES:
            raise ValueError(
                f'ISS label does not give a known readout mode: INSTRUMENT_MODE_ID is {mode!r}'
            )
        return str(mode)

    @property
    def _gain_state(self) -> str:
        """The gain state of this frame, as the config tables spell it.

        Returns:
            ``'215'``, ``'95'``, ``'29'``, or ``'12'``: the nominal electrons per DN of
            :attr:`gain_mode`.

        Raises:
            ValueError: If the label does not give a known gain state.
        """
        gain_mode = getattr(self, 'gain_mode', None)
        if gain_mode is None or not 0 <= gain_mode < len(_GAIN_STATES):
            raise ValueError(f'ISS label does not give a known gain state: {gain_mode!r}')
        return _GAIN_STATES[gain_mode]

    def saturation_level(self) -> float | None:
        """Return the DN at and above which a pixel of this frame is saturated.

        The level is the frame's own camera block's saturation level for its readout mode
        and gain state (:meth:`_saturation_level_in`).

        Returns:
            The level in DN, or None for a camera block that has no saturation level.

        Raises:
            ValueError: If the label does not give a readout mode the camera has.
        """
        return self._saturation_level_in(self.inst_config)

    def raw_saturation_level(self) -> float | None:
        """Return the 12-bit DN at and above which this frame's raw product saturates.

        The level is the raw camera block's (``cassini_iss``) saturation level for the
        frame's camera, readout mode, and gain state (:meth:`_saturation_level_in`).  For
        a raw frame it equals :meth:`saturation_level`.  A calibrated frame's own block
        has no level, but its raw product saturated at this one.

        Returns:
            The level in DN, or None for a camera block that has no saturation level.

        Raises:
            ValueError: If the label does not give a readout mode the camera has.
        """
        block = self.config.camera_block('cassini_iss', str(self.detector).lower())
        return self._saturation_level_in(block)

    def _saturation_level_in(self, block: CameraBlock) -> float | None:
        """Return a camera block's saturation level for this frame, in DN.

        The level is the block's ``noise.saturation_by_state`` entry for the frame's readout
        mode and gain state, and the ADC ceiling ``noise.saturation_dn`` where the table has
        none.

        A label that does not give a gain state leaves the frame without a table entry, so
        it saturates at ``noise.saturation_dn`` and one warning says so.

        Parameters:
            block: The camera block whose saturation levels apply.

        Returns:
            The level in DN, or None for a camera block that has no saturation level.

        Raises:
            ValueError: If the label does not give a readout mode the camera has.
        """
        mode = self.readout_mode
        gain_mode = getattr(self, 'gain_mode', None)
        if gain_mode is None or not 0 <= gain_mode < len(_GAIN_STATES):
            IMAGE_LOGGER.warning(
                f'ISS label does not give a known gain state ({gain_mode!r}); '
                'using the camera saturation level'
            )
            return block.noise.saturation_dn
        return block.noise.saturation_for(mode, self._gain_state)

    def extfov_data_sensor_mask(self) -> NDArrayBoolType:
        """Return the mask of the frame's reliable pixels, over ``extdata``.

        The camera block's ``unreliable_edge_columns`` gives how many columns at each side
        of the frame the navigator does not read in the frame's readout mode.  Those columns
        are False in the mask, as the margin around the frame is.

        Returns:
            Boolean array with the shape of ``extdata``.

        Raises:
            ValueError: If the block gives edge columns and the label does not give a
                readout mode the camera has.
        """
        mask = super().extfov_data_sensor_mask()
        edge_columns = self.inst_config.unreliable_edge_columns
        if edge_columns is None:
            return mask
        count = edge_columns.get(self.readout_mode, 0)
        if count:
            margin_u = self.extfov_margin_u
            width = self._data_shape_vu[1]
            mask[:, margin_u : margin_u + count] = False
            mask[:, margin_u + width - count : margin_u + width] = False
        return mask

    def clipped_pixels(self) -> NDArrayBoolType | None:
        """The pixels of a calibrated frame that are saturated in its raw product.

        The level is the saturation level of the raw camera block (``cassini_iss``) for
        the frame's readout mode and gain state (:meth:`raw_saturation_level`).  A full
        frame at 95 e-/DN fills its full well below the ADC ceiling, so its raw product
        saturates at the full well.

        Holdings can carry the calibrated tree without the raw one.  When the storage
        confirms that the raw product is not there, one warning gives its path and no mask is
        returned, so a caller falls back to its own clip level.  A failed retrieval that
        leaves the product's absence unconfirmed, such as a timeout, a server error, or a
        denied access, is raised, as is any other failure to read the raw product.  Only the
        raw product's absence falls back.  A table frame whose raw product is there but
        whose calibration volume's inverse table cannot be retrieved raises the error.

        A simulated twin (:attr:`is_sim_twin`) holds the renderer's pixels, which the
        renderer clips at its own level, so the raw product's mask does not apply to it.

        Returns:
            The mask of the pixels whose raw 12-bit DN reaches that level, or None for a
            raw product, a calibrated one whose raw product is missing, a camera block
            without a level, or a twin.

        Raises:
            FileNotFoundError: If retrieving the raw product failed without confirming
                that it is absent, or if a table frame's inverse table cannot be retrieved.
            ValueError: If the label does not give a readout mode the camera has, or if a
                table frame's raw product does not lie under a ``volumes/`` directory.
        """
        level = self.raw_saturation_level()
        if level is None or self.is_sim_twin:
            return None
        conversion = self.dict.get('DATA_CONVERSION_TYPE')
        raw_path = _raw_product_path(self.image_url, conversion)
        if raw_path is None:
            return None
        handled = sys.exception()
        try:
            raw = np.asarray(vicar.VicarImage(raw_path).data_2d)
        except FileNotFoundError as error:
            if not _is_absence(error, handled=handled):
                raise
            IMAGE_LOGGER.warning(
                f'The raw product of {self.image_url} is missing ({error}); '
                'its clipped pixels are not known'
            )
            return None
        return _saturated_pixels(raw, raw_path, cast(str, conversion), saturation_dn=level)

    def linear_data(self) -> NDArrayFloatType:
        """The frame's pixels in 12-bit DN, or in I/F for a calibrated frame.

        A raw frame sent through the 12-to-8-bit table (``DATA_CONVERSION_TYPE`` of
        ``TABLE``) holds 8-bit codes, which are decoded through the inverse table read
        from :data:`LUT_PATH` under the holdings root that holds the frame's ``volumes/``
        tree.  A calibrated frame was decoded by its calibration.  A frame of the
        ``8LSB`` conversion kept only the low 8 bits of each pixel's 12-bit DN, so a
        pixel above 255 DN wrapped around in the raw frame and in its calibration alike.
        A simulated twin (:attr:`is_sim_twin`) keeps the real frame's label, but its
        pixels are the renderer's 12-bit DN or I/F, which are read as they are.

        Returns:
            The pixels.

        Raises:
            FileNotFoundError: If a raw table frame's inverse table cannot be retrieved.
            ValueError: If the frame is of the ``8LSB`` conversion, or a raw table frame
                does not lie under a ``volumes/`` directory.
        """
        if self.is_sim_twin:
            return super().linear_data()
        conversion = self.dict.get('DATA_CONVERSION_TYPE')
        if conversion == '8LSB':
            raise ValueError(
                'the frame kept only the low 8 bits of each pixel (DATA_CONVERSION_TYPE '
                '8LSB), so a pixel above 255 DN wrapped around'
            )
        if conversion != 'TABLE' or self.inst_config.data_units == 'calibrated_if':
            return super().linear_data()
        return _decode_table(np.asarray(self.data), FCPath(self.image_url))

    def twin_frame_settings(self) -> TwinFrameSettings:
        """The frame's filter pair, joined by ``+``, and its gain state number.

        Returns:
            The settings, as the simulated Cassini cameras' entries spell and number them;
            the gain state is None for a frame whose label does not give a gain.
        """
        gain_mode = getattr(self, 'gain_mode', None)
        return TwinFrameSettings(
            filter_name=f'{self.filter1}+{self.filter2}',
            gain_state=None if gain_mode is None else int(gain_mode),
        )

    def star_max_usable_vmag(self) -> float:
        """Returns the faintest camera magnitude of a catalog star the star model uses.

        The limit is photometric, from the camera block's ``star_photometry`` (see
        :class:`~spindoctor.config.sections_camera.StarPhotometry`), whose rate counts
        electrons.  The filter is the frame's filter pair, the two filters joined by ``+``
        (``CL1+CL2``), the gain state the nominal electrons per DN of :attr:`gain_mode`
        (``215``, ``95``, ``29``, or ``12``), and the readout mode :attr:`readout_mode`.

        Returns:
            The limiting magnitude, or ``-inf`` for a frame whose exposure is not
            positive.

        Raises:
            ValueError: If the label does not give a gain state or readout mode the camera
                has, or the block has no ``star_photometry``, or its tables leave out the
                frame's readout mode, filter pair, or gain state.
        """
        if self.texp <= 0.0:
            return -math.inf
        return self._photometric_star_limit(
            texp=self.texp,
            where=self._star_photometry_path,
            gain_state=self._gain_state,
            mode=self.readout_mode,
            filter_name=f'{self.filter1}+{self.filter2}',
        )

    def star_psf_sigma(self) -> float:
        """Returns the Gaussian sigma, in pixels, of a star in this observation.

        Returns:
            The camera block's ``star_photometry.psf_sigma`` for the frame's readout mode.

        Raises:
            ValueError: If the label does not give a readout mode the camera has, or the
                block has no ``star_photometry``, or its ``psf_sigma`` leaves out the
                frame's readout mode.
        """
        return self._photometric_star_sigma(
            where=self._star_photometry_path, mode=self.readout_mode
        )

    def star_color_term(self) -> float:
        """Returns how a star's color changes its magnitude in this camera's band.

        Returns:
            The camera block's ``star_photometry.color_term``, zero when the block leaves it
            out.

        Raises:
            ValueError: If the block has no ``star_photometry``.
        """
        return self._star_photometry(self._star_photometry_path).color_term

    @property
    def camera(self) -> str:
        """The camera that took this observation.

        Returns:
            The oops detector name: ``'NAC'`` or ``'WAC'``.
        """
        return str(self.detector)

    @property
    def shutter_mode(self) -> str | None:
        """The shutter mode this observation was taken in.

        Cassini ISS can expose both cameras at once; the label records that
        as ``'BOTSIM'``, against ``'NACONLY'`` or ``'WACONLY'`` for a single
        camera.  Two BOTSIM frames share one spacecraft attitude, so a
        consumer correcting that attitude can honor only one of them.

        Returns:
            The ``SHUTTER_MODE_ID`` label value, or None when no label gives one.

        Raises:
            ValueError: if the label value is not text.  ``str()`` would
                serialize any object without complaint, and the result would
                pass downstream as a legible shutter mode.
        """
        if 'SHUTTER_MODE_ID' not in self.dict:
            return None
        value = self.dict['SHUTTER_MODE_ID']
        if not isinstance(value, str):
            raise ValueError(f'SHUTTER_MODE_ID is not text: {value!r}')
        return value

    def get_public_metadata(self) -> dict[str, Any]:
        """Returns the public metadata for Cassini ISS.

        The spacecraft clock counts are the host's ``spacecraft_clock_start_count`` and
        ``spacecraft_clock_stop_count``, in seconds of the clock with the ticks as a
        fraction, and their exact mean; each is None when no label gives the counts.  The
        filters are the host's ``filter1`` and ``filter2``, or none when the labels do not
        give them.

        ``label_metadata`` holds what the image's labels state about the exposure, under
        the names the Cassini data dictionary gives those quantities, so that the block
        reads the same whether the document was built from a PDS3 volume or a PDS4
        source bundle.  Every attribute is present on every image, and one the labels
        do not state is None.  ``_LABEL_METADATA`` lists them.

        Returns:
            A dictionary containing the public metadata for Cassini ISS.

        Raises:
            ValueError: If the detector is neither ``NAC`` nor ``WAC``.
        """

        # The instrument identifier encodes the camera as iss{n,w}a; guard against
        # an unexpected detector so a malformed identifier is never published.
        if self.detector not in ('NAC', 'WAC'):
            raise ValueError(
                f"unexpected Cassini ISS detector {self.detector!r}; expected 'NAC' or 'WAC'"
            )

        image_name = self.image_name
        return {
            'image_path': self.image_url,
            'image_name': image_name,
            'instrument_host_lid': 'urn:nasa:pds:context:instrument_host:spacecraft.co',
            'instrument_lid': f'urn:nasa:pds:context:instrument:iss{self.detector[0].lower()}a.co',
            'start_time_utc': et_to_utc(self.time[0]),
            'midtime_utc': et_to_utc(self.midtime),
            'end_time_utc': et_to_utc(self.time[1]),
            'start_time_et': self.time[0],
            'midtime_et': self.midtime,
            'end_time_et': self.time[1],
            **_published_sclk(
                self.subfields.get('spacecraft_clock_start_count'),
                self.subfields.get('spacecraft_clock_stop_count'),
            ),
            'image_shape_xy': self.data_shape_uv,
            'camera': self.camera,
            'exposure_time': self.texp,
            'filters': (
                [self.subfields['filter1'], self.subfields['filter2']]
                if 'filter1' in self.subfields
                else []
            ),
            'label_metadata': _label_metadata(
                self.dict, image_name, header=self.subfields.get('header_dict')
            ),
        }
