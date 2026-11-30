import math
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import host_cassini
import numpy as np
from filecache import FCPath

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.support.sclk import exposure_counts, fractional_count
from spindoctor.support.time import et_to_utc
from spindoctor.support.types import NDArrayAnyType, NDArrayBoolType, PathLike

from .obs_snapshot_inst import HostLabel, ObsSnapshotInst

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

A keyword filling several attributes is split by position, which is the only
transformation made: ``EXPECTED_MAXIMUM``, ``FILTER_NAME``, ``INST_CMPRS_PARAM``,
``INST_CMPRS_RATE``, ``OPTICS_TEMPERATURE`` and ``VALID_MAXIMUM`` state their values in
the label's own order, and each is published as the label states it.  A label stating
one value for such a keyword fills the first of its attributes and leaves the rest None
(see :func:`_element`).  Everything else keeps the label's own form: a number stays a
number, text stays text, and a time stays the label's own text.

``pre-pds_version_number`` is stated by no keyword, which is what its ``None`` keyword
records; the image's file name states it instead (see :func:`_version_number`).  Every
other attribute is a keyword the archive's PDS3 labels state, and the label inside a
calibrated image carries all of them for a tour-era image.  An earlier image's label may
carry fewer, and an attribute whose keyword such a label does not state is published as
None, so that the published set is the same for every image.
"""

_IMAGE_NAME_VERSION = re.compile(r'^[NW]\d{10}_(\d+)(?:_|\.|$)', re.IGNORECASE)
"""The version number in an image's file name: the segment after the image number.

``N1521598221_1.IMG`` and ``N1521598221_1_CALIB.IMG`` both state ``1``, so a raw file and
its calibrated counterpart publish the same version.
"""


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
    later positions are readings it does not: a label stating ``OPTICS_TEMPERATURE`` as
    one number states a front optics temperature and no rear one, which is what the
    two-value form says as well when the rear reading is the ``-999.0`` of a camera with
    no rear sensor.

    Parameters:
        value: What the label states for the keyword, or None when it states nothing.
        index: Which position to take, counting from zero.

    Returns:
        The value at that position, as the label states it, or None when the label
        states nothing reaching it.
    """
    if not isinstance(value, list | tuple):
        return value if index == 0 else None
    return value[index] if index < len(value) else None


def _label_metadata(label: Mapping[str, Any], image_name: str) -> dict[str, Any]:
    """Return the dictionary attributes an image states, under their own names.

    Every attribute ``_LABEL_METADATA`` names is published, so the block has the same
    shape for every image; one whose keyword the label does not state is None.

    Parameters:
        label: The image's VICAR label items.
        image_name: Basename of the image file, which states the version number.

    Returns:
        The value of each attribute, keyed by that attribute behind
        ``_METADATA_PREFIX``, in the dictionary's own order.
    """
    metadata: dict[str, Any] = {}
    for attribute, keyword, element in _LABEL_METADATA:
        if keyword is None:
            value = _version_number(image_name)
        elif element is None:
            value = label.get(keyword, None)
        else:
            value = _element(label.get(keyword, None), element)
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

    model_source = 'spice'

    detector: str
    """The camera, ``'NAC'`` or ``'WAC'``."""

    filter1: str
    """The filter in the first filter wheel, as the label names it."""

    filter2: str
    """The filter in the second filter wheel, as the label names it."""

    gain_mode: int | None
    """The gain state, 0 to 3 for 215, 95, 29 and 12 electrons per DN, or None if unknown."""

    @staticmethod
    @logged_section('obs', 'LOAD IMAGE')
    def from_file(
        path: PathLike,
        *,
        config: Config | None = None,
        extfov_margin_vu: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> 'ObsCassiniISS':
        """Creates an ObsCassiniISS from a Cassini ISS image file.

        Parameters:
            path: Path to the Cassini ISS image file.
            config: Configuration object to use. If None, uses the default configuration.
            extfov_margin_vu: Optional tuple that overrides the extended field of view margins
                found in the config.
            **kwargs: Additional keyword arguments:

                - fast_distortion: Whether to use a fast distortion model.

                - return_all_planets: Whether the host lists the kernels of every planet,
                  not only Jupiter or Saturn.

        Returns:
            An ObsCassiniISS object containing the image data and metadata.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        fast_distortion = kwargs.get('fast_distortion', True)
        return_all_planets = kwargs.get('return_all_planets', True)

        logger.debug(f'Reading Cassini ISS image {path}')
        logger.debug(f'  Fast distortion: {fast_distortion}')
        logger.debug(f'  Return all planets: {return_all_planets}')
        obs = host_cassini.CassiniISS.from_file(
            path, fast_distortion=fast_distortion, return_all_planets=return_all_planets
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
        if self.gain_mode is None or not 0 <= self.gain_mode < len(_GAIN_STATES):
            raise ValueError(f'ISS label does not give a known gain state: {self.gain_mode!r}')
        return _GAIN_STATES[self.gain_mode]

    def saturation_level(self) -> float | None:
        """Return the DN at and above which a pixel of this frame is saturated.

        The level is the camera block's ``noise.saturation_by_state`` entry for the frame's
        readout mode and gain state, and the ADC ceiling ``noise.saturation_dn`` where the
        table has none.

        A label that does not give a gain state leaves the frame without a table entry, so
        it saturates at ``noise.saturation_dn`` and one warning says so.

        Returns:
            The level in DN, or None for a camera block that has no saturation level.

        Raises:
            ValueError: If the label does not give a readout mode the camera has.
        """
        mode = self.readout_mode
        if self.gain_mode is None or not 0 <= self.gain_mode < len(_GAIN_STATES):
            IMAGE_LOGGER.warning(
                f'ISS label does not give a known gain state ({self.gain_mode!r}); '
                'using the camera saturation level'
            )
            return self.inst_config.noise.saturation_dn
        return self.inst_config.noise.saturation_for(mode, self._gain_state)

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
            The ``SHUTTER_MODE_ID`` label value, or None when the label
            carries none or carries a null.

        Raises:
            ValueError: if the label value is not text.  ``str()`` would
                serialize any object without complaint, and the result would
                pass downstream as a legible shutter mode.
        """
        if 'SHUTTER_MODE_ID' not in self.dict:
            return None
        value = self.dict['SHUTTER_MODE_ID']
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f'SHUTTER_MODE_ID is not text: {value!r}')
        return value

    def get_public_metadata(self) -> dict[str, Any]:
        """Returns the public metadata for Cassini ISS.

        The spacecraft clock counts are the label's start and stop counts, in seconds of
        the clock with the ticks as a fraction, and their exact mean; each is None when
        the label carries no counts.

        ``label_metadata`` holds what the image itself states about the exposure, under
        the names the Cassini data dictionary gives those quantities, so that the block
        reads the same whether the document was built from a PDS3 volume or a PDS4
        source bundle.  Every attribute is present on every image, and one the image
        does not state is None.  ``_LABEL_METADATA`` lists them.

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
                self.dict.get('SPACECRAFT_CLOCK_START_COUNT', None),
                self.dict.get('SPACECRAFT_CLOCK_STOP_COUNT', None),
            ),
            'image_shape_xy': self.data_shape_uv,
            'camera': self.camera,
            'exposure_time': self.texp,
            'filters': [self.filter1, self.filter2],
            'label_metadata': _label_metadata(self.dict, image_name),
        }
