"""Tests for ``spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS``."""

import dataclasses
import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import host_cassini
import numpy as np
import pytest
import vicar
from filecache import FCPath
from tests.config import (
    REQUIRES_EXTERNAL_DATA,
    URL_CASSINI_ISS_CRUISE_01,
    URL_CASSINI_ISS_RHEA_01,
)
from tests.packaged_sections import packaged_camera
from tests.spindoctor.host_stand_ins import HostCall, host_snapshot, place_planets_without_kernels
from tests.spindoctor.inst.conftest import (
    VicarLabelStandIn,
    bare_observation,
    published_clock_counts,
)
from tests.spindoctor.public_metadata_cassini_iss import CASSINI_ISS_PUBLIC_METADATA

import spindoctor.obs.obs_inst_cassini_iss as obstcoiss
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_cassini_iss import (
    _LABEL_METADATA,
    ObsCassiniISS,
    _label_metadata,
    _sclk_count,
)

# The marker is applied per test rather than module-wide: the shutter-mode
# label tests build a bare observation and fetch nothing, so they run even
# where the external trees are absent.

_UNREAD_KEYWORDS = (
    'DATA_SET_ID',
    'INSTRUMENT_HOST_NAME',
    'INSTRUMENT_ID',
    'INSTRUMENT_NAME',
    'MISSION_NAME',
    'PRODUCT_ID',
)
"""The label keywords no published attribute holds.

Each states the archive, the spacecraft, the camera or the raw product rather than the
exposure, and the Cassini data dictionary gives the same facts elsewhere in a label: the
camera in the instrument LID the block already states, the rest in the bundle's own
identification.  A tour-era label states these six beyond the keywords the attributes
read, and nothing else.
"""


def _obs_with_label(label: dict[str, Any]) -> ObsCassiniISS:
    """Build a bare ObsCassiniISS carrying only the given label dict.

    ``shutter_mode`` is a pure function of ``self.dict``, so a fully
    constructed observation (and an external image fetch) is unnecessary for
    testing it.
    """
    obs = object.__new__(ObsCassiniISS)
    obs.dict = label
    return obs


def _subfields(label: Mapping[str, Any], filter1: str, filter2: str) -> dict[str, Any]:
    """Return the subfields given by the host for an image with this label and filters.

    The host gives the label's clock counts as subfields as well as in ``dict``.

    Parameters:
        label: The image's label items.
        filter1: The filter in the first wheel.
        filter2: The filter in the second wheel.

    Returns:
        The ``filter1``, ``filter2``, and clock count subfields.
    """
    subfields = {'filter1': filter1, 'filter2': filter2}
    for keyword in ('SPACECRAFT_CLOCK_START_COUNT', 'SPACECRAFT_CLOCK_STOP_COUNT'):
        if keyword in label:
            subfields[keyword.lower()] = label[keyword]
    return subfields


def _cassini_observation(
    label: VicarLabelStandIn, *, image_name: str = 'image_0001.img'
) -> ObsCassiniISS:
    """Build a bare narrow-angle observation whose public metadata can be read.

    Parameters:
        label: The image's label items.
        image_name: Basename of the image file, which is where the version number is
            stated.  The default states none.

    Returns:
        The observation.
    """
    return bare_observation(
        ObsCassiniISS,
        label,
        detector='NAC',
        subfields=_subfields(label, 'CL1', 'CL2'),
        image_url=f'/holdings/{image_name}',
    )


def _wide_angle_observation(label: VicarLabelStandIn) -> ObsCassiniISS:
    """Build a bare wide angle observation, taken and named as W1573251410_1_CALIB was.

    Parameters:
        label: The image's label items.

    Returns:
        The observation.
    """
    return bare_observation(
        ObsCassiniISS,
        label,
        detector='WAC',
        subfields=_subfields(label, 'CL1', 'GRN'),
        image_url='/holdings/W1573251410_1_CALIB.IMG',
    )


def _is_marker(key: Any, name: str) -> bool:
    """Return whether a VICAR label key is one occurrence of a repeated marker.

    A label carrying several such sections has each marker keyed by its name and its
    occurrence number.  One carrying a single section, as the earliest cruise labels do,
    keys it by its name alone, so both forms have to be recognized.

    Parameters:
        key: One key of the label.
        name: The marker's name, such as ``PROPERTY``.

    Returns:
        True when the key is that marker, in either form.
    """
    return key == name or (isinstance(key, tuple) and key[0] == name)


def _property_block_keywords(label: Mapping[str, Any]) -> list[str]:
    """Return the keywords a VICAR label states in its property blocks.

    A label's items run in three parts: the file layout, then one group per ``PROPERTY``
    marker, then the history the calibration wrote behind its first ``TASK`` marker.  The
    property blocks' keywords are the plainly keyed items between the first marker of each
    kind, the markers themselves excluded.

    Parameters:
        label: The image's VICAR label items.

    Returns:
        The keywords, in the label's own order, or an empty list for a label that marks no
        property block at all.
    """
    keys = list(label.keys())
    properties = [i for i, key in enumerate(keys) if _is_marker(key, 'PROPERTY')]
    if not properties:
        return []
    tasks = [i for i, key in enumerate(keys) if _is_marker(key, 'TASK')]
    end = tasks[0] if tasks else len(keys)
    return [
        key
        for key in keys[properties[0] : end]
        if isinstance(key, str) and not _is_marker(key, 'PROPERTY')
    ]


def _read_keywords() -> set[str]:
    """Return every label keyword a published attribute reads."""
    return {keyword for _attribute, keyword, _element in _LABEL_METADATA if keyword is not None}


def _w1573251410_label() -> VicarLabelStandIn:
    """Return the label items the host reads from W1573251410_1_CALIB (COISS_2039).

    They are the VICAR label's, as rms-vicar reads them.  The frame is a lossy wide angle
    one, so its compression parameters are numbers and its missing-line count is the text
    ``N/A`` a lossy label writes.

    Returns:
        The label items.
    """
    return VicarLabelStandIn(
        ANTIBLOOMING_STATE_FLAG='ON',
        BIAS_STRIP_MEAN=22.0,
        CALIBRATION_LAMP_STATE_FLAG='OFF',
        COMMAND_FILE_NAME='trigger_7192_2.ioi',
        COMMAND_SEQUENCE_NUMBER=7192,
        DARK_STRIP_MEAN=19.5,
        DATA_CONVERSION_TYPE='TABLE',
        DATA_SET_ID='CO-S-ISSNA/ISSWA-2-EDR-V1.0',
        DELAYED_READOUT_FLAG='YES',
        DESCRIPTION='N/A',
        DETECTOR_TEMPERATURE=-87.8952,
        EARTH_RECEIVED_START_TIME='2007-313T14:43:33.041Z',
        EARTH_RECEIVED_STOP_TIME='2007-313T14:43:36.276Z',
        ELECTRONICS_BIAS=112,
        EXPECTED_MAXIMUM=[56.0227, 61.7658],
        EXPECTED_PACKETS=28,
        EXPOSURE_DURATION=25.0,
        FILTER_NAME=['CL1', 'GRN'],
        FILTER_TEMPERATURE=3.19298,
        FLIGHT_SOFTWARE_VERSION_ID='1.4',
        GAIN_MODE_ID='29 ELECTRONS PER DN',
        IMAGE_MID_TIME='2007-312T21:41:14.934Z',
        IMAGE_NUMBER=1573251410,
        IMAGE_OBSERVATION_TYPE='SCIENCE',
        IMAGE_TIME='2007-312T21:41:14.946Z',
        INSTRUMENT_DATA_RATE=182.784,
        INSTRUMENT_HOST_NAME='CASSINI ORBITER',
        INSTRUMENT_ID='ISSWA',
        INSTRUMENT_MODE_ID='FULL',
        INSTRUMENT_NAME='IMAGING SCIENCE SUBSYSTEM WIDE ANGLE',
        INST_CMPRS_PARAM=[1, 1, 41, 0],
        INST_CMPRS_RATE=[0.194248, 0.360077],
        INST_CMPRS_RATIO=22.2175,
        INST_CMPRS_TYPE='LOSSY',
        LIGHT_FLOOD_STATE_FLAG='ON',
        METHOD_DESC='ISSPT2.6.5;Saturn;ISS_052SA_STRMOVIA001_PRIME_2',
        MISSING_LINES='N/A',
        MISSING_PACKET_FLAG='NO',
        MISSION_NAME='CASSINI-HUYGENS',
        MISSION_PHASE_NAME='TOUR',
        OBSERVATION_ID='ISS_052SA_STRMOVIA001_PRIME',
        OPTICS_TEMPERATURE=[6.93953, -999.0],
        ORDER_NUMBER=2,
        PARALLEL_CLOCK_VOLTAGE_INDEX=9,
        PREPARE_CYCLE_INDEX=3,
        PRODUCT_CREATION_TIME='2007-313T17:04:33.000',
        PRODUCT_ID='1_W1573251410.122',
        PRODUCT_VERSION_TYPE='FINAL',
        READOUT_CYCLE_INDEX=15,
        RECEIVED_PACKETS=51,
        SENSOR_HEAD_ELEC_TEMPERATURE=2.98847,
        SEQUENCE_ID='S35',
        SEQUENCE_NUMBER=148,
        SEQUENCE_TITLE='ISS_052SA_STRMOVIA001_PRIME_2',
        SHUTTER_MODE_ID='BOTSIM',
        SHUTTER_STATE_ID='ENABLED',
        SOFTWARE_VERSION_ID='ISS 11.00 05-24-2006',
        SPACECRAFT_CLOCK_CNT_PARTITION=1,
        SPACECRAFT_CLOCK_START_COUNT='1573251410.115',
        SPACECRAFT_CLOCK_STOP_COUNT='1573251410.122',
        START_TIME='2007-312T21:41:14.921Z',
        STOP_TIME='2007-312T21:41:14.946Z',
        TARGET_DESC='Saturn',
        TARGET_LIST='N/A',
        TARGET_NAME='SATURN',
        TELEMETRY_FORMAT_ID='S&ER3',
        VALID_MAXIMUM=[4095, 4095],
    )


_W1573251410_METADATA: dict[str, Any] = {
    'cassini:mission_phase_name': 'TOUR',
    'cassini:spacecraft_clock_count_partition': 1,
    'cassini:spacecraft_clock_start_count': '1573251410.115',
    'cassini:spacecraft_clock_stop_count': '1573251410.122',
    'cassini:limitations': 'N/A',
    'cassini:antiblooming_state_flag': 'ON',
    'cassini:bias_strip_mean': 22.0,
    'cassini:calibration_lamp_state_flag': 'OFF',
    'cassini:command_file_name': 'trigger_7192_2.ioi',
    'cassini:command_sequence_number': 7192,
    'cassini:dark_strip_mean': 19.5,
    'cassini:data_conversion_type': 'TABLE',
    'cassini:delayed_readout_flag': 'YES',
    'cassini:detector_temperature': -87.8952,
    'cassini:electronics_bias': 112,
    'cassini:earth_received_start_time': '2007-313T14:43:33.041Z',
    'cassini:earth_received_stop_time': '2007-313T14:43:36.276Z',
    'cassini:expected_maximum_full_well': 56.0227,
    'cassini:expected_maximum_DN_sat': 61.7658,
    'cassini:expected_packets': 28,
    'cassini:exposure_duration': 25.0,
    'cassini:filter_name_1': 'CL1',
    'cassini:filter_name_2': 'GRN',
    'cassini:filter_temperature': 3.19298,
    'cassini:flight_software_version_id': '1.4',
    'cassini:gain_mode_id': '29 ELECTRONS PER DN',
    'cassini:ground_software_version_id': 'ISS 11.00 05-24-2006',
    'cassini:image_mid_time': '2007-312T21:41:14.934Z',
    'cassini:image_number': 1573251410,
    'cassini:image_time': '2007-312T21:41:14.946Z',
    'cassini:image_observation_type': 'SCIENCE',
    'cassini:instrument_data_rate': 182.784,
    'cassini:instrument_mode_id': 'FULL',
    'cassini:inst_cmprs_type': 'LOSSY',
    'cassini:inst_cmprs_param_malgo': 1,
    'cassini:inst_cmprs_param_tb': 1,
    'cassini:inst_cmprs_param_blocks': 41,
    'cassini:inst_cmprs_param_quant': 0,
    'cassini:inst_cmprs_rate_expected_bits': 0.194248,
    'cassini:inst_cmprs_rate_actual_bits': 0.360077,
    'cassini:inst_cmprs_ratio': 22.2175,
    'cassini:light_flood_state_flag': 'ON',
    'cassini:method_description': 'ISSPT2.6.5;Saturn;ISS_052SA_STRMOVIA001_PRIME_2',
    'cassini:missing_lines': 'N/A',
    'cassini:missing_packet_flag': 'NO',
    'cassini:observation_id': 'ISS_052SA_STRMOVIA001_PRIME',
    'cassini:optics_temperature_front': 6.93953,
    'cassini:optics_temperature_back': -999.0,
    'cassini:order_number': 2,
    'cassini:parallel_clock_voltage_index': 9,
    'cassini:pds3_product_creation_time': '2007-313T17:04:33.000',
    'cassini:pds3_product_version_type': 'FINAL',
    'cassini:pds3_target_desc': 'Saturn',
    'cassini:pds3_target_list': 'N/A',
    'cassini:pds3_target_name': 'SATURN',
    'cassini:pre-pds_version_number': 1,
    'cassini:prepare_cycle_index': 3,
    'cassini:readout_cycle_index': 15,
    'cassini:received_packets': 51,
    'cassini:sensor_head_electronics_temperature': 2.98847,
    'cassini:sequence_id': 'S35',
    'cassini:sequence_number': 148,
    'cassini:sequence_title': 'ISS_052SA_STRMOVIA001_PRIME_2',
    'cassini:shutter_mode_id': 'BOTSIM',
    'cassini:shutter_state_id': 'ENABLED',
    'cassini:start_time_doy': '2007-312T21:41:14.921Z',
    'cassini:stop_time_doy': '2007-312T21:41:14.946Z',
    'cassini:telemetry_format_id': 'S&ER3',
    'cassini:valid_maximum_full_well': 4095,
    'cassini:valid_maximum_DN_sat': 4095,
}
"""What W1573251410_1_CALIB publishes: its label's values, under the dictionary's names.

The frame's file name states version 1, and its label states every keyword the attributes
read.
"""


def _n1454725799_label() -> VicarLabelStandIn:
    """Return the label items the host reads from N1454725799_1_CALIB (COISS_2001).

    They are the VICAR label's, as rms-vicar reads them.  The frame's mission phase is
    written with an underscore, ``APPROACH_SCIENCE``, and its antiblooming was off while
    its light flood was on.  Its product creation time ends in ``Z``, which the archive's
    Pacific local time is written with on some labels and not on others.

    Returns:
        The label items.
    """
    return VicarLabelStandIn(
        ANTIBLOOMING_STATE_FLAG='OFF',
        LIGHT_FLOOD_STATE_FLAG='ON',
        MISSION_PHASE_NAME='APPROACH_SCIENCE',
        PRODUCT_CREATION_TIME='2004-038T19:26:35.000Z',
        SEQUENCE_TITLE='--',
        SPACECRAFT_CLOCK_START_COUNT='1454725799.102',
        SPACECRAFT_CLOCK_STOP_COUNT='1454725799.122',
        IMAGE_NUMBER=1454725799,
        TELEMETRY_FORMAT_ID='UNK',
    )


def _n1737255524_label() -> VicarLabelStandIn:
    """Return the label items the host reads from N1737255524_1_CALIB (COISS_2080).

    They are the VICAR label's, as rms-vicar reads them.  The exposure spans a second: its
    counts run from 1737255523.232 to 1737255524.122, and its image number is the stop
    count's seconds.  The frame was lossy compressed, so its compression parameters are
    the numbers a lossy label states rather than the ``N/A`` of a label with none.

    Returns:
        The label items.
    """
    return VicarLabelStandIn(
        IMAGE_NUMBER=1737255524,
        INST_CMPRS_PARAM=[0, 0, 1, 0],
        MISSION_PHASE_NAME='EXTENDED-EXTENDED MISSION',
        SPACECRAFT_CLOCK_START_COUNT='1737255523.232',
        SPACECRAFT_CLOCK_STOP_COUNT='1737255524.122',
    )


def _sequence_label() -> VicarLabelStandIn:
    """Return a label whose sequence keywords state a different value in each position.

    A real label repeats a value inside a sequence -- W1573251410's compression
    parameters are ``[1, 1, 41, 0]`` -- which would hide a swap of two positions holding
    the same value.

    Returns:
        The label items.
    """
    return VicarLabelStandIn(
        EXPECTED_MAXIMUM=[11.0, 12.0],
        FILTER_NAME=['F1', 'F2'],
        INST_CMPRS_PARAM=[21, 22, 23, 24],
        INST_CMPRS_RATE=[31.0, 32.0],
        OPTICS_TEMPERATURE=[41.0, 42.0],
        VALID_MAXIMUM=[51, 52],
    )


_SEQUENCE_ELEMENTS: tuple[tuple[str, Any], ...] = (
    ('cassini:expected_maximum_full_well', 11.0),
    ('cassini:expected_maximum_DN_sat', 12.0),
    ('cassini:filter_name_1', 'F1'),
    ('cassini:filter_name_2', 'F2'),
    ('cassini:inst_cmprs_param_malgo', 21),
    ('cassini:inst_cmprs_param_tb', 22),
    ('cassini:inst_cmprs_param_blocks', 23),
    ('cassini:inst_cmprs_param_quant', 24),
    ('cassini:inst_cmprs_rate_expected_bits', 31.0),
    ('cassini:inst_cmprs_rate_actual_bits', 32.0),
    ('cassini:optics_temperature_front', 41.0),
    ('cassini:optics_temperature_back', 42.0),
    ('cassini:valid_maximum_full_well', 51),
    ('cassini:valid_maximum_DN_sat', 52),
)
"""Each element of :func:`_sequence_label`'s sequences, and the attribute holding it."""


@REQUIRES_EXTERNAL_DATA
def test_cassini_iss_basic() -> None:
    obs = obstcoiss.ObsCassiniISS.from_file(URL_CASSINI_ISS_RHEA_01)
    assert obs.midtime == 196177280.54761


@REQUIRES_EXTERNAL_DATA
def test_cassini_iss_calib_filename_selects_calib_inst_config() -> None:
    """A ``_CALIB.IMG`` filename selects the calibrated_if config block.

    Regression: CALIB I/F products were previously loaded with the raw_dn
    config block, causing the image-quality classifier to flag every
    CALIB image as ``blank`` (max I/F < 1.0 against the 5.0 DN floor).
    """
    obs = obstcoiss.ObsCassiniISS.from_file(URL_CASSINI_ISS_RHEA_01)
    assert obs.inst_config == DEFAULT_CONFIG.camera_block('cassini_iss_calib', 'wac')


@REQUIRES_EXTERNAL_DATA
def test_cassini_iss_reports_shutter_mode() -> None:
    """The shutter mode is read from the image label.

    The Rhea test frame was taken with both cameras exposed at once, so it
    reports the simultaneous mode rather than a single-camera one.
    """
    obs = obstcoiss.ObsCassiniISS.from_file(URL_CASSINI_ISS_RHEA_01)
    assert obs.shutter_mode == 'BOTSIM'


def test_shutter_mode_absent_from_the_label_reads_as_none() -> None:
    """A label carrying no SHUTTER_MODE_ID reports no shutter mode."""
    assert _obs_with_label({}).shutter_mode is None


def test_shutter_mode_non_text_label_value_is_refused() -> None:
    """A non-string SHUTTER_MODE_ID raises rather than serializing the object.

    ``str()`` would render any object without complaint, and the result would
    pass downstream as a legible shutter mode.
    """
    with pytest.raises(ValueError, match='SHUTTER_MODE_ID is not text'):
        _ = _obs_with_label({'SHUTTER_MODE_ID': 42}).shutter_mode


def test_the_published_counts_are_fractional_seconds_and_their_exact_mean() -> None:
    """The label's counts are published as clock seconds, and their mean as the midtime.

    N1459552248_1_CALIB's exposure crosses a second: its label counts, 1459552247.012
    and 1459552248.137, are 1459552247 + 12/256 and 1459552248 + 137/256 seconds, and
    the midtime count is exactly halfway between them.  Each count is a whole number of
    1/512-second steps, which a float holds exactly, so each is compared exactly.
    """
    label = VicarLabelStandIn(
        SPACECRAFT_CLOCK_START_COUNT='1459552247.012',
        SPACECRAFT_CLOCK_STOP_COUNT='1459552248.137',
    )
    start, midtime, end = published_clock_counts(_cassini_observation(label))
    assert start == 1459552247.046875
    assert midtime == 1459552247.791015625
    assert end == 1459552248.53515625


def test_a_tick_field_that_lost_its_trailing_zeros_is_padded_back() -> None:
    """A count whose tick field lost its trailing zeros is read with them restored.

    The COISS index writes N1347929382_3's start count, 1347929382.110, as
    1347929382.11.
    """
    assert _sclk_count('1347929382.11') == 1347929382 + 110 / 256


def test_a_label_without_clock_counts_publishes_null_counts() -> None:
    """A label carrying no clock counts publishes all three as null.

    Some labels, W1294561143_1_CALIB's among them, carry neither
    SPACECRAFT_CLOCK_START_COUNT nor SPACECRAFT_CLOCK_STOP_COUNT.
    """
    start, midtime, end = published_clock_counts(_cassini_observation(VicarLabelStandIn()))
    assert start is None
    assert midtime is None
    assert end is None


def test_every_attribute_is_published_with_the_value_its_keyword_states() -> None:
    """A label stating every keyword publishes all of the attributes, with its values.

    W1573251410_1_CALIB's numbers stay numbers, its times are its own day-of-year
    spellings with their trailing Z, its gain mode is its text, its missing-line count is
    the text N/A, and each of its sequence keywords is split into the attributes its
    elements hold.
    """
    public = _wide_angle_observation(_w1573251410_label()).get_public_metadata()
    assert public['label_metadata'] == _W1573251410_METADATA


def test_a_label_stating_none_of_the_keywords_publishes_every_attribute_as_null() -> None:
    """A label carrying none of them publishes the same attributes, each null.

    That is what makes the block one shape for every image: a reader finds the attribute
    whether or not the image states it, and a null says the image does not state it.
    """
    block = _cassini_observation(VicarLabelStandIn()).get_public_metadata()['label_metadata']
    assert list(block) == list(_W1573251410_METADATA)
    assert set(block.values()) == {None}


@pytest.mark.parametrize(('attribute', 'value'), _SEQUENCE_ELEMENTS)
def test_each_sequence_keyword_lands_in_its_elements_by_position(
    attribute: str, value: Any
) -> None:
    """Each element of a sequence keyword reaches the attribute its position names.

    The label's own order is what is followed.  The COISS index table writes the four
    compression parameters in another order -- blocks per group, algorithm, quantization
    factor, block type, against the label's algorithm, block type, blocks per group,
    quantization factor -- so a reader taking them from an index row would publish them
    shuffled.

    Parameters:
        attribute: The attribute one element is published under.
        value: The element the label states for it.
    """
    block = _cassini_observation(_sequence_label()).get_public_metadata()['label_metadata']
    assert block[attribute] == value


def test_a_keyword_stating_one_value_fills_the_first_of_its_attributes() -> None:
    """A single value fills the first attribute of its keyword and nulls the later ones.

    Some labels state ``OPTICS_TEMPERATURE`` as one reading rather than two. The reading
    they state is the front one and they carry no rear one, which is what the two-value
    form says as well when the rear reading is the ``-999.0`` of a camera with no rear
    sensor. Reading a single value as no sequence at all would publish the front reading
    the label does state as null.
    """
    label = VicarLabelStandIn(OPTICS_TEMPERATURE=0.71)
    block = _cassini_observation(label).get_public_metadata()['label_metadata']
    assert block['cassini:optics_temperature_front'] == 0.71
    assert block['cassini:optics_temperature_back'] is None


def test_the_keywords_the_block_once_stated_itself_are_published_as_attributes() -> None:
    """The four items the block used to state under names of its own are attributes now.

    Each is published once, in the block below, under the dictionary's name for it.
    """
    label = VicarLabelStandIn(
        DESCRIPTION='Saturn and its rings.',
        INSTRUMENT_MODE_ID='SUM2',
        OBSERVATION_ID='ISS_052SA_STRMOVIA001_PRIME',
        SHUTTER_MODE_ID='BOTSIM',
    )
    block = _cassini_observation(label).get_public_metadata()['label_metadata']
    assert block['cassini:limitations'] == 'Saturn and its rings.'
    assert block['cassini:instrument_mode_id'] == 'SUM2'
    assert block['cassini:observation_id'] == 'ISS_052SA_STRMOVIA001_PRIME'
    assert block['cassini:shutter_mode_id'] == 'BOTSIM'


def test_the_items_published_twice_are_gone_from_the_top_level() -> None:
    """Each of the four is stated once, in the block, and no longer beside it.

    A program wanting the summing mode reads the image size; the label's own mode is
    ``cassini:instrument_mode_id``.
    """
    public = _wide_angle_observation(_w1573251410_label()).get_public_metadata()
    assert 'sampling' not in public
    assert 'gain_mode' not in public
    assert 'description' not in public
    assert 'observation_id' not in public


def test_the_filters_stay_beside_the_block() -> None:
    """``filters`` is published at the top level as well, as every host publishes it."""
    public = _wide_angle_observation(_w1573251410_label()).get_public_metadata()
    assert public['filters'] == ['CL1', 'GRN']


def test_an_image_without_both_filters_publishes_no_filters() -> None:
    """The host gives the filters only when the labels give both, and none is published."""
    obs = bare_observation(ObsCassiniISS, {}, detector='NAC', subfields={})
    assert obs.get_public_metadata()['filters'] == []


@pytest.mark.parametrize(
    'image_name',
    ['N1521598221_1.IMG', 'N1521598221_1_CALIB.IMG'],
    ids=['raw', 'calibrated'],
)
def test_the_version_number_is_read_from_the_image_file_name(image_name: str) -> None:
    """No keyword states the version number; the file name does, and both names agree.

    It is the segment after the image number, which the calibrated file keeps, so a raw
    file and the calibrated product made from it publish the same version.

    Parameters:
        image_name: Basename of the image file.
    """
    obs = _cassini_observation(VicarLabelStandIn(), image_name=image_name)
    block = obs.get_public_metadata()['label_metadata']
    assert block['cassini:pre-pds_version_number'] == 1


def test_a_file_name_stating_no_version_number_publishes_null() -> None:
    """A name the version rule does not fit states no version, like any unstated value."""
    obs = _cassini_observation(VicarLabelStandIn(), image_name='N1521598221.IMG')
    block = obs.get_public_metadata()['label_metadata']
    assert block['cassini:pre-pds_version_number'] is None


def test_the_mission_phase_keeps_the_spelling_its_label_uses() -> None:
    """N1454725799_1_CALIB's phase keeps its underscore, and its two flags stay apart.

    The value published is the label's own, not a tidied one, and a flag is published
    from its own keyword rather than from another flag's.
    """
    block = _cassini_observation(_n1454725799_label()).get_public_metadata()['label_metadata']
    assert block['cassini:mission_phase_name'] == 'APPROACH_SCIENCE'
    assert block['cassini:antiblooming_state_flag'] == 'OFF'
    assert block['cassini:light_flood_state_flag'] == 'ON'


def test_the_image_number_is_the_label_value_not_the_start_count() -> None:
    """N1737255524_1_CALIB's exposure spans a second, so the two differ.

    The dictionary derives this number from the start count; the archive takes it from
    the clock at shutter close, and the label's own value is what is published.
    """
    block = _cassini_observation(_n1737255524_label()).get_public_metadata()['label_metadata']
    assert block['cassini:image_number'] == 1737255524
    assert block['cassini:spacecraft_clock_start_count'] == '1737255523.232'


def test_a_lossy_label_states_its_compression_parameters_as_numbers() -> None:
    """N1737255524_1_CALIB was lossy compressed, so its four parameters are numbers.

    A label with no lossy compression states ``N/A`` in all four instead. Both forms are
    published as the label states them, so the four attributes are not numbers by type.
    """
    block = _cassini_observation(_n1737255524_label()).get_public_metadata()['label_metadata']
    assert block['cassini:inst_cmprs_param_malgo'] == 0
    assert block['cassini:inst_cmprs_param_tb'] == 0
    assert block['cassini:inst_cmprs_param_blocks'] == 1
    assert block['cassini:inst_cmprs_param_quant'] == 0


def test_the_product_creation_time_keeps_the_trailing_z_its_label_writes() -> None:
    """The creation time is published exactly as the label writes it, ``Z`` and all.

    The archive states this time in Pacific local time rather than UTC, and writes it
    with a trailing ``Z`` on some labels and without one on others. Neither is corrected,
    so a reader sees which form its own image carries.
    """
    block = _cassini_observation(_n1454725799_label()).get_public_metadata()['label_metadata']
    assert block['cassini:pds3_product_creation_time'] == '2004-038T19:26:35.000Z'


def test_the_raw_product_keywords_come_from_the_vicar_header() -> None:
    """The description and creation time are the raw product's, from the VICAR header.

    A calibrated image's PDS3 label gives the calibration's history and date instead, and
    the merged metadata carries the label's.  Every other keyword stays the merged one.
    """
    merged = {
        'DESCRIPTION': 'Calibrated using CISSCAL 4.0beta',
        'PRODUCT_CREATION_TIME': '2019-06-09T12:39:25',
        'SEQUENCE_ID': 'S06',
    }
    header = {
        'DESCRIPTION': 'Incomplete product finalized due to truncated lines.',
        'PRODUCT_CREATION_TIME': '2004-345T03:30:36.000Z',
        'SEQUENCE_ID': 'S99',
    }
    block = _label_metadata(merged, 'N1481269570_1_CALIB.IMG', header=header)
    assert block['cassini:limitations'] == header['DESCRIPTION']
    assert block['cassini:pds3_product_creation_time'] == header['PRODUCT_CREATION_TIME']
    assert block['cassini:sequence_id'] == 'S06'


def test_a_raw_product_keyword_the_header_lacks_is_null() -> None:
    """A header without a description publishes none, never the calibrated label's."""
    merged = {'DESCRIPTION': 'Calibrated using CISSCAL 4.0beta'}
    block = _label_metadata(merged, 'N1481269570_1_CALIB.IMG', header={})
    assert block['cassini:limitations'] is None


def test_a_placeholder_raw_product_description_is_null() -> None:
    """The header is verbatim, so its N/A description is recorded as null."""
    block = _label_metadata({}, 'N1481269570_1_CALIB.IMG', header={'DESCRIPTION': 'N/A'})
    assert block['cassini:limitations'] is None


def test_the_metadata_fixture_holds_the_keys_the_host_publishes() -> None:
    """The metadata chapter's Cassini fixture holds the host's keys, in the host's order.

    The chapter's staleness guard takes the Cassini metadata from that fixture, so an
    attribute the host gains has to reach the fixture, and through it the chapter, rather
    than pass unexamined.
    """
    public = _wide_angle_observation(_w1573251410_label()).get_public_metadata()
    assert list(public) == list(CASSINI_ISS_PUBLIC_METADATA)
    assert list(public['label_metadata']) == list(CASSINI_ISS_PUBLIC_METADATA['label_metadata'])


def _w1521598221_metadata() -> dict[str, Any]:
    """Return merged metadata modeled on the host's for W1521598221_1_CALIB (COISS_2021).

    The values have the types given by the host when it reads the PDS3 label with the
    image: a time is the text written in the label; a set is a set, with the label's order
    beside it under ``_list``; and a value given in the labels as a placeholder, such as
    the -999.0 of the wide angle camera's missing rear optics sensor or the N/A of an
    uncompressed frame's compression parameters, is missing.  The set's label order is
    not sorted, so it does not match what the reader writes when the label's order is
    absent.

    Returns:
        The merged metadata.
    """
    return {
        'IMAGE_TIME': '2006-080T01:40:16.112',
        'IMAGE_OBSERVATION_TYPE': {'SCIENCE', 'OPNAV'},
        'IMAGE_OBSERVATION_TYPE_list': ['SCIENCE', 'OPNAV'],
        'GAIN_MODE_ID': '29 ELECTRONS PER DN',
        'EXPOSURE_DURATION': 1500.0,
        'FILTER_NAME': ['CL1', 'VIO'],
        'OPTICS_TEMPERATURE': [6.93953, None],
    }


def test_the_hosts_metadata_is_published_in_the_documents_form() -> None:
    """The merged metadata reaches the block, a time as the label writes it, a set as a list.

    Each item of a two-element keyword reaches the attribute for its position, a missing
    value is null, and W1521598221_1_CALIB.IMG's own name states its version.
    """
    block = _label_metadata(_w1521598221_metadata(), 'W1521598221_1_CALIB.IMG')
    assert {
        key: block[key]
        for key in (
            'cassini:image_time',
            'cassini:image_observation_type',
            'cassini:gain_mode_id',
            'cassini:exposure_duration',
            'cassini:filter_name_1',
            'cassini:filter_name_2',
            'cassini:optics_temperature_front',
            'cassini:optics_temperature_back',
            'cassini:inst_cmprs_param_malgo',
            'cassini:pre-pds_version_number',
        )
    } == {
        'cassini:image_time': '2006-080T01:40:16.112',
        'cassini:image_observation_type': ['SCIENCE', 'OPNAV'],
        'cassini:gain_mode_id': '29 ELECTRONS PER DN',
        'cassini:exposure_duration': 1500.0,
        'cassini:filter_name_1': 'CL1',
        'cassini:filter_name_2': 'VIO',
        'cassini:optics_temperature_front': 6.93953,
        'cassini:optics_temperature_back': None,
        'cassini:inst_cmprs_param_malgo': None,
        'cassini:pre-pds_version_number': 1,
    }


def test_a_time_only_the_header_gives_is_written_as_the_header_writes_it() -> None:
    """A time taken by the host from the VICAR header alone is written as in the header.

    The host gives the header's text, trailing ``Z`` included, and the block keeps it.
    """
    metadata = {'IMAGE_TIME': '1999-009T07:24:50.052Z'}
    block = _label_metadata(metadata, 'W1294561143_1.IMG')
    assert block['cassini:image_time'] == '1999-009T07:24:50.052Z'


def test_a_set_only_the_header_gives_is_written_as_a_sorted_list() -> None:
    """A set with no label order beside it is written as a sorted list."""
    metadata = {'IMAGE_OBSERVATION_TYPE': {'SCIENCE', 'OPNAV'}}
    block = _label_metadata(metadata, 'W1294561143_1.IMG')
    assert block['cassini:image_observation_type'] == ['OPNAV', 'SCIENCE']


def test_a_label_marking_no_property_block_reports_no_keywords() -> None:
    """A label that marks no property block reports none rather than raising.

    The walk reads from the first property marker, and a label with none has no section
    to read; taking the first of no markers would raise instead of reporting.
    """
    assert _property_block_keywords({'LBLSIZE': 1024, 'FORMAT': 'BYTE'}) == []


def test_a_plain_property_marker_delimits_the_block_without_the_marker() -> None:
    """A marker written as an ordinary keyword names the section without being in it.

    The earliest cruise labels write ``PROPERTY`` as a plain keyword naming the section
    rather than in the numbered form.  A walk that looked only for the numbered form would
    report no keywords at all on such a label, and one that kept the marker would report
    it as a keyword the label states.
    """
    label = {
        'LBLSIZE': 1024,
        'PROPERTY': 'CASSINI-ISS2',
        'FILTER1_NAME': 'CL1',
        'TASK': 'CISSCAL',
        'GAIN_CORRECTION': 1.0,
    }
    assert _property_block_keywords(label) == ['FILTER1_NAME']


@REQUIRES_EXTERNAL_DATA
def test_a_tour_era_label_states_every_keyword_the_attributes_read() -> None:
    """A tour-era label states every keyword an attribute reads, and six beyond them.

    The attributes are written out rather than read from the label, so a tour-era label
    carrying a keyword no attribute holds would drop it in silence.  This is what says so
    instead: the six are the ones that do not describe the exposure, and a seventh would
    fail here.  The keywords are read from the host's ``header_dict``, the VICAR label
    as the file writes it, nulls included.
    """
    obs = obstcoiss.ObsCassiniISS.from_file(URL_CASSINI_ISS_RHEA_01)
    stated = set(_property_block_keywords(obs.subfields['header_dict']))
    read = _read_keywords()
    assert sorted(read - stated) == []
    assert sorted(stated - read) == sorted(_UNREAD_KEYWORDS)


@REQUIRES_EXTERNAL_DATA
def test_a_cruise_era_label_publishes_the_same_attributes_and_nulls_the_rest() -> None:
    """An earlier label states fewer of the keywords, and items of its own besides.

    N1294562651_1_CALIB, of the earliest cruise volume, marks its property section with a
    plain ``PROPERTY`` keyword rather than the numbered form, states only some of the
    keywords the attributes read, and carries items no attribute reads, among them
    differently named equivalents such as ``FILTER1_NAME`` and ``SENSOR_HEAD_ELEC_TEMP``.
    Its label is read directly rather than through the host, because a cruise epoch has no
    camera frame in the local kernel set and loading the image would raise.  The block it
    publishes is the same shape as a tour image's all the same.

    This label states ``OPTICS_TEMPERATURE`` as one number rather than two, so the split
    attributes are checked here and not only the plainly mapped ones: reading a single
    value as no sequence would publish the front reading this label does state as null.
    """
    path = cast(Path, FCPath(URL_CASSINI_ISS_CRUISE_01).retrieve())
    image = vicar.VicarImage.from_file(path, strict=False)
    assert isinstance(image, vicar.VicarImage), (
        'a read that asks for no extraneous bytes hands back the image alone'
    )
    # The attributes read a label by key, the way they read ``obs.dict``; a VicarLabel
    # answers that way without being a Mapping, so it is handed over as the one they take.
    label = cast(Mapping[str, Any], image.label)
    published = _label_metadata(label, 'N1294562651_1_CALIB.IMG')
    section = _property_block_keywords(label)
    absent = [
        (attribute, keyword)
        for attribute, keyword, _element in _LABEL_METADATA
        if keyword is not None and keyword not in section
    ]
    outside = [keyword for keyword in section if keyword not in _read_keywords()]
    optics = label.get('OPTICS_TEMPERATURE', None)
    assert list(published) == list(_W1573251410_METADATA)
    assert absent != [], 'this label is expected to state fewer than the keywords read'
    assert outside != [], 'this label is expected to carry items no attribute reads'
    assert optics is not None, 'this label is expected to state an optics reading'
    assert not isinstance(optics, list | tuple), (
        'this label is expected to state one optics reading'
    )
    assert published['cassini:optics_temperature_front'] == optics
    assert published['cassini:optics_temperature_back'] is None
    assert {
        f'cassini:{attribute}': published[f'cassini:{attribute}'] for attribute, _ in absent
    } == dict.fromkeys(f'cassini:{attribute}' for attribute, _ in absent)
    assert {
        f'cassini:{attribute}': published[f'cassini:{attribute}']
        for attribute, keyword, element in _LABEL_METADATA
        if keyword is not None and keyword in section and element is None
    } == {
        f'cassini:{attribute}': label.get(keyword, None)
        for attribute, keyword, element in _LABEL_METADATA
        if keyword is not None and keyword in section and element is None
    }


def test_the_reader_hands_the_host_the_label_and_its_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader hands the host the label, the fast distortion, and every planet."""
    place_planets_without_kernels(monkeypatch)
    host = HostCall(host_snapshot(np.zeros((1024, 1024)), detector='NAC'))
    monkeypatch.setattr(host_cassini.CassiniISS, 'from_file', host)
    label = tmp_path / 'N1635282917_1_CALIB.LBL'
    ObsCassiniISS.from_file(tmp_path / 'N1635282917_1_CALIB.IMG', label=label)
    assert (host.args, host.kwargs) == (
        (FCPath(label),),
        {'fast_distortion': True, 'return_all_planets': True},
    )


def _star_obs(
    *,
    filter2: str = 'CL2',
    texp: float = 1.0,
    gain_mode: int | None = 2,
    mode: str = 'FULL',
    section: str = 'cassini_iss',
    **block_changes: Any,
) -> ObsCassiniISS:
    """Build a bare narrow angle observation carrying what the star limit reads.

    The host's gain mode 2 is the 29 e/DN gain state.  The observation carries the packaged
    camera block of ``section``, with any fields given in ``block_changes`` changed.
    """
    return bare_observation(
        ObsCassiniISS,
        VicarLabelStandIn(INSTRUMENT_MODE_ID=mode),
        detector='NAC',
        filter1='CL1',
        filter2=filter2,
        gain_mode=gain_mode,
        texp=texp,
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera(section, 'nac', **block_changes),
    )


@pytest.mark.parametrize(('mode', 'expected'), [('FULL', 13.826), ('SUM2', 12.948)])
def test_clear_one_second_limit_is_each_readout_modes_calibrated_value(
    mode: str, expected: float
) -> None:
    """At 1 s through CL1+CL2 at 29 e/DN each readout mode reaches its own limit.

    1.393e8 e-/s over 30.27 e-/DN puts 4.60e6 DN/s in the image for a star of camera
    magnitude 0, so the dimmest visible star of a full frame, 34.0 DN, is at camera
    magnitude 12.83, and of a 2x2 summed frame, 76.3 DN, at 11.95.  The shutter offset of
    2.6946 ms leaves the star 0.9973 s of light, which lowers each limit by 0.003.
    """
    assert _star_obs(mode=mode).star_max_usable_vmag() == pytest.approx(expected, abs=0.001)


def test_the_calibrated_image_reads_its_own_blocks_star_photometry() -> None:
    """A calibrated image's limit comes from the calibrated block, which is refused without it."""
    with pytest.raises(ValueError, match=r'cassini_iss_calib\.nac\.star_photometry is not set'):
        _star_obs(section='cassini_iss_calib', star_photometry=None).star_max_usable_vmag()


def test_the_cassini_color_term_is_the_camera_blocks() -> None:
    """The camera's color term is its block's measured -0.44."""
    assert _star_obs().star_color_term() == pytest.approx(-0.44)


def test_the_gain_mode_selects_the_gain_state() -> None:
    """Gain mode 3 is the 12 e/DN state: 13.27 e-/DN and a dimmest visible star of 76.7 DN."""
    shift = _star_obs(gain_mode=3).star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert shift == pytest.approx(2.5 * math.log10((30.27 / 13.27) * (34.0 / 76.7)), abs=1e-9)


def test_a_filter_pair_brightens_the_limit_by_its_magnitude_offset() -> None:
    """CL1+GRN passes less sunlight than CL1+CL2; its offset brightens the limit."""
    shift = _star_obs(filter2='GRN').star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert shift == pytest.approx(-1.33, abs=1e-9)


def test_a_short_exposure_collects_light_for_the_exposure_less_the_shutter_offset() -> None:
    """At 5 ms the limit is 2.5 log10(5 / 2.3054) mag, 0.84 mag lower than without an offset."""
    photometry = packaged_camera('cassini_iss', 'nac').star_photometry
    assert photometry is not None
    bare = dataclasses.replace(photometry, shutter_offset_sec=0.0)
    shift = (
        _star_obs(texp=0.005).star_max_usable_vmag()
        - _star_obs(texp=0.005, star_photometry=bare).star_max_usable_vmag()
    )
    assert shift == pytest.approx(2.5 * math.log10((0.005 - 0.0026946) / 0.005), abs=1e-9)


def test_an_exposure_within_the_shutter_offset_admits_no_cassini_star() -> None:
    """An exposure of 2.6 ms, shorter than the 2.6946 ms offset, gets a limit of -inf."""
    assert _star_obs(texp=0.0026).star_max_usable_vmag() == -math.inf


def test_a_non_positive_exposure_admits_no_cassini_star() -> None:
    """A zero-length exposure gets a limit of -inf."""
    assert _star_obs(texp=0.0).star_max_usable_vmag() == -math.inf


def test_a_label_without_a_known_readout_mode_is_refused() -> None:
    """An INSTRUMENT_MODE_ID outside FULL, SUM2, and SUM4 appears in the error."""
    with pytest.raises(
        ValueError,
        match="ISS label does not give a known readout mode: INSTRUMENT_MODE_ID is 'SUM8'",
    ):
        _star_obs(mode='SUM8').star_max_usable_vmag()


def test_an_unknown_gain_mode_is_refused() -> None:
    """A gain mode the host could not read appears in the error."""
    with pytest.raises(ValueError, match='ISS label does not give a known gain state: None'):
        _star_obs(gain_mode=None).star_max_usable_vmag()


def test_an_unknown_gain_state_saturates_at_the_adc_ceiling_and_warns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A label without a gain state gives the camera's one level and logs a warning."""
    assert _star_obs(gain_mode=None).saturation_level() == 4095.0
    assert 'gain state' in capsys.readouterr().out


def test_a_gain_mode_the_host_omitted_is_refused() -> None:
    """A host that leaves out ``gain_mode`` gives the same error as an unknown one."""
    obs = _star_obs()
    del obs.gain_mode
    with pytest.raises(ValueError, match='ISS label does not give a known gain state: None'):
        obs.star_max_usable_vmag()


def test_a_gain_mode_the_host_omitted_saturates_at_the_adc_ceiling_and_warns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A host that leaves out ``gain_mode`` gives the camera's one level and logs a warning."""
    obs = _star_obs()
    del obs.gain_mode
    assert obs.saturation_level() == 4095.0
    assert 'gain state' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('mode', 'gain_mode', 'expected'),
    [
        ('FULL', 1, 1500.0),
        ('FULL', 2, 4095.0),
        ('FULL', 0, 4095.0),
        ('SUM2', 1, 4095.0),
        ('SUM4', 0, 4095.0),
    ],
)
def test_only_the_full_frame_at_95_electrons_per_dn_saturates_below_the_adc(
    mode: str, gain_mode: int, expected: float
) -> None:
    """A full frame at 95 e-/DN clips at 1500 DN; every other state at the 4095 DN ceiling."""
    assert _star_obs(mode=mode, gain_mode=gain_mode).saturation_level() == expected


def test_the_wide_angle_full_frame_at_95_electrons_per_dn_has_its_own_level() -> None:
    """The wide angle camera's full well is lower than the narrow angle camera's."""
    obs = _star_obs(mode='FULL', gain_mode=1)
    obs.detector = 'WAC'
    obs._camera_block = packaged_camera('cassini_iss', 'wac')
    assert obs.saturation_level() == 1150.0


def _edge_obs(mode: str) -> ObsCassiniISS:
    """Build a bare observation of a 6 x 8 frame inside a margin of 1 row and 2 columns."""
    obs = _star_obs(mode=mode)
    obs._extdata = np.zeros((8, 12))
    obs._extfov_margin_vu = (1, 2)
    obs._data_shape_vu = (6, 8)
    return obs


@pytest.mark.parametrize('mode', ['SUM2', 'SUM4'])
def test_the_first_and_last_columns_of_a_summed_frame_are_not_sensor_data(mode: str) -> None:
    """A summed frame's edge columns are False in the mask; the rest of the frame is True."""
    mask = _edge_obs(mode).extfov_data_sensor_mask()
    assert mask.sum() == 6 * 6
    assert not mask[:, 2].any()
    assert not mask[:, 9].any()


def test_a_full_frame_keeps_every_column() -> None:
    """A full frame's mask covers the whole frame."""
    assert _edge_obs('FULL').extfov_data_sensor_mask().sum() == 6 * 8


@pytest.mark.parametrize(('mode', 'expected'), [('FULL', 0.54), ('SUM2', 0.39), ('SUM4', 0.32)])
def test_the_cassini_star_width_is_each_readout_modes_own(mode: str, expected: float) -> None:
    """The star PSF has the sigma of the frame's readout mode, in its own pixels."""
    assert _star_obs(mode=mode).star_psf_sigma() == pytest.approx(expected, abs=1e-12)


def test_a_cassini_iss_label_is_beside_its_image_with_the_suffix_lbl() -> None:
    """A Cassini ISS image file's label has the image's name and the suffix .LBL."""
    image = FCPath('volume/data/N1454725799_1_CALIB.IMG')
    assert ObsCassiniISS.label_files(image) == (FCPath('volume/data/N1454725799_1_CALIB.LBL'),)


def test_a_cassini_twin_states_the_frames_filter_pair_and_gain_mode() -> None:
    """The twin's settings are the filter pair joined by ``+`` and the gain mode number."""
    settings = _star_obs(filter2='IRP0', gain_mode=1).twin_frame_settings()
    assert settings.filter_name == 'CL1+IRP0'
    assert settings.gain_state == 1


def test_a_cassini_frame_reporting_no_gain_gives_a_twin_no_gain_state() -> None:
    """An observation whose label does not give a gain leaves the twin's gain state unstated."""
    settings = _star_obs(gain_mode=None).twin_frame_settings()
    assert settings.filter_name == 'CL1+CL2'
    assert settings.gain_state is None


_CALIB = '/holdings/calibrated/COISS_2xxx/COISS_2009/data/1486900812/N1486991973_1_CALIB.IMG'
_RAW = '/holdings/volumes/COISS_2xxx/COISS_2009/data/1486900812/N1486991973_1.IMG'
_LUT = '/holdings/volumes/COISS_0xxx/COISS_0011/calib/lut/lut.tab'

#: A stand-in inverse 12-to-8-bit table: code 254 decodes to 4079 DN and code 255 to 4095.
_STAND_IN_LUT = 16.0 * np.arange(256, dtype=np.float64) + 15.0


@pytest.fixture
def opened_raw(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The paths of the raw products and tables opened; the raw product reads 254 to 4095 DN.

    The stand-in raw product returns 254, 255, 1500, and 4095.  A table frame's decoding
    clips them to codes 254, 255, 255, and 255.  The inverse table is
    :data:`_STAND_IN_LUT`.
    """
    paths: list[str] = []

    def vicar_image(path: Any) -> Any:
        paths.append(str(path))
        return SimpleNamespace(data_2d=np.array([[254, 255], [1500, 4095]]))

    def read_lut(path: Any) -> np.ndarray[Any, Any]:
        paths.append(str(path))
        return _STAND_IN_LUT

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    monkeypatch.setattr(obstcoiss, 'read_lut', read_lut)
    return paths


def _calibrated_obs(*, conversion: str = '12BIT', gain_mode: int = 2) -> ObsCassiniISS:
    """A bare calibrated narrow angle full frame, at the 29 e/DN gain state by default."""
    return bare_observation(
        ObsCassiniISS,
        {'DATA_CONVERSION_TYPE': conversion, 'INSTRUMENT_MODE_ID': 'FULL'},
        image_url=_CALIB,
        detector='NAC',
        gain_mode=gain_mode,
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera('cassini_iss_calib', 'nac'),
    )


def test_the_raw_product_lies_beside_the_calibrated_one(opened_raw: list[str]) -> None:
    """The raw product is under volumes/, with _CALIB dropped from its name."""
    obstcoiss.cassini_clipped_pixels(_CALIB, '12BIT', saturation_dn=4095.0)
    assert opened_raw == [_RAW]


def test_a_table_frame_reads_the_inverse_table_of_its_holdings(opened_raw: list[str]) -> None:
    """The inverse table is the calibration volume's, under the raw product's holdings root."""
    obstcoiss.cassini_clipped_pixels(_CALIB, 'TABLE', saturation_dn=4095.0)
    assert opened_raw == [_RAW, _LUT]


@pytest.mark.parametrize(
    ('conversion', 'clipped'),
    [('TABLE', [[False, True], [True, True]]), ('12BIT', [[False, False], [False, True]])],
    ids=['table', '12-bit'],
)
def test_a_raw_product_saturates_at_the_adc_ceiling_through_its_conversion(
    opened_raw: list[str], conversion: str, clipped: list[list[bool]]
) -> None:
    """At 4095 DN, a table frame's code 255 and a 12-bit frame's DN 4095 are saturated."""
    mask = obstcoiss.cassini_clipped_pixels(_CALIB, conversion, saturation_dn=4095.0)
    assert mask is not None
    np.testing.assert_array_equal(mask, np.array(clipped))


def test_a_table_frame_saturates_where_its_decoded_dn_reaches_the_level(
    opened_raw: list[str],
) -> None:
    """At 4079 DN the code 254 decodes to the level, so the table frame's first pixel clips."""
    mask = obstcoiss.cassini_clipped_pixels(_CALIB, 'TABLE', saturation_dn=4079.0)
    assert mask is not None
    np.testing.assert_array_equal(mask, np.array([[True, True], [True, True]]))


def test_a_calibrated_frame_takes_its_clipped_pixels_from_its_raw_product(
    opened_raw: list[str],
) -> None:
    """A 12-bit frame at 29 e/DN is saturated where its raw product reaches 4095 DN."""
    mask = _calibrated_obs().clipped_pixels()
    assert mask is not None
    np.testing.assert_array_equal(mask, np.array([[False, False], [False, True]]))


def test_a_full_frame_at_95_electrons_per_dn_saturates_at_its_raw_full_well(
    opened_raw: list[str],
) -> None:
    """The raw camera's level at 95 e/DN, 1500 DN, marks the pixel at 1500 DN saturated."""
    mask = _calibrated_obs(gain_mode=1).clipped_pixels()
    assert mask is not None
    np.testing.assert_array_equal(mask, np.array([[False, False], [True, True]]))


def test_a_calibrated_frame_has_the_raw_cameras_level_and_none_of_its_own() -> None:
    """The calibrated camera block has no saturation level.

    The raw camera block's level at 95 e/DN is 1500 DN.
    """
    obs = _calibrated_obs(gain_mode=1)
    assert obs.saturation_level() is None
    assert obs.raw_saturation_level() == 1500.0


def test_a_calibrated_frame_without_its_raw_product_has_no_clipped_pixels_and_warns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the raw tree in the holdings, the mask is None and one warning is logged."""

    def vicar_image(path: Any) -> Any:
        raise FileNotFoundError(f'File does not exist: {path}')

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    assert _calibrated_obs().clipped_pixels() is None
    assert 'raw product' in capsys.readouterr().out


def test_a_table_frame_whose_inverse_table_is_missing_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The raw product is there and the calibration volume's table is not, so the
    FileNotFoundError reaches the caller."""

    def vicar_image(path: Any) -> Any:
        return SimpleNamespace(data_2d=np.array([[254, 255]]))

    def read_lut(path: Any) -> np.ndarray[Any, Any]:
        raise FileNotFoundError(f'File does not exist: {path}')

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    monkeypatch.setattr(obstcoiss, 'read_lut', read_lut)
    with pytest.raises(FileNotFoundError, match=r'lut\.tab'):
        _calibrated_obs(conversion='TABLE').clipped_pixels()


def test_a_raw_product_whose_retrieval_timed_out_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out retrieval leaves the product's absence unconfirmed, so it raises."""

    def vicar_image(path: Any) -> Any:
        raise FileNotFoundError(f'File does not exist: {path}') from TimeoutError('timed out')

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    with pytest.raises(FileNotFoundError, match='File does not exist'):
        _calibrated_obs().clipped_pixels()


def test_a_raw_product_the_server_reports_missing_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retrieval refused with HTTP status 404 confirms the absence, so no mask is given."""
    not_found = OSError('Not Found')
    not_found.response = SimpleNamespace(status_code=404)  # type: ignore[attr-defined]

    def vicar_image(path: Any) -> Any:
        raise FileNotFoundError(f'File does not exist: {path}') from not_found

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    assert _calibrated_obs().clipped_pixels() is None


def test_a_raw_product_that_cannot_be_read_for_another_reason_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a missing raw product falls back; any other error reaches the caller."""

    def vicar_image(path: Any) -> Any:
        raise PermissionError(f'Permission denied: {path}')

    monkeypatch.setattr(vicar, 'VicarImage', vicar_image)
    with pytest.raises(PermissionError, match='Permission denied'):
        _calibrated_obs().clipped_pixels()


def test_a_raw_frame_has_no_clipped_pixels_from_another_product(opened_raw: list[str]) -> None:
    """A raw product records its own clipping, so no other product is read."""
    obs = _calibrated_obs()
    obs.image_url = _RAW
    assert obs.clipped_pixels() is None
    assert opened_raw == []


def _raw_obs(conversion: str, data: np.ndarray[Any, Any]) -> ObsCassiniISS:
    """A bare raw narrow angle full frame of a conversion type, holding the pixels given."""
    return bare_observation(
        ObsCassiniISS,
        {'DATA_CONVERSION_TYPE': conversion, 'INSTRUMENT_MODE_ID': 'FULL'},
        image_url=_RAW,
        detector='NAC',
        gain_mode=2,
        data=data,
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera('cassini_iss', 'nac'),
    )


def test_a_raw_table_frame_is_read_in_twelve_bit_dn(opened_raw: list[str]) -> None:
    """Codes 254 and 255 decode through the holdings' inverse table to 4079 and 4095 DN."""
    obs = _raw_obs('TABLE', np.array([[254, 255]], dtype=np.uint8))
    np.testing.assert_array_equal(obs.linear_data(), np.array([[4079.0, 4095.0]]))
    assert opened_raw == [_LUT]


def test_a_raw_twelve_bit_frame_is_read_as_it_is(opened_raw: list[str]) -> None:
    """A 12-bit frame's DN are its pixels, and no table is read."""
    obs = _raw_obs('12BIT', np.array([[254, 4095]], dtype=np.uint16))
    np.testing.assert_array_equal(obs.linear_data(), np.array([[254.0, 4095.0]]))
    assert opened_raw == []


def test_a_calibrated_table_frame_is_read_as_it_is(opened_raw: list[str]) -> None:
    """A calibrated frame was decoded by its calibration, so its I/F is read as it is."""
    obs = _calibrated_obs(conversion='TABLE')
    obs.data = np.array([[0.25, 0.5]])
    np.testing.assert_array_equal(obs.linear_data(), np.array([[0.25, 0.5]]))
    assert opened_raw == []


def test_a_twin_of_a_raw_table_frame_is_read_as_it_is(opened_raw: list[str]) -> None:
    """A twin keeps the table frame's label, but its pixels are rendered DN, read as they are."""
    obs = _raw_obs('TABLE', np.array([[1500.0, 4095.0]]))
    obs.is_sim_twin = True
    np.testing.assert_array_equal(obs.linear_data(), np.array([[1500.0, 4095.0]]))
    assert opened_raw == []


def test_a_twin_of_a_calibrated_frame_has_no_clipped_pixels_from_the_raw_product(
    opened_raw: list[str],
) -> None:
    """A twin's pixels are the renderer's, so the raw product's clipping is not read."""
    obs = _calibrated_obs()
    obs.is_sim_twin = True
    assert obs.clipped_pixels() is None
    assert opened_raw == []


def test_an_eight_bit_truncated_frame_cannot_be_read_on_a_linear_scale() -> None:
    """An 8LSB frame kept only the low 8 bits of each pixel, so its pixels are refused."""
    obs = _raw_obs('8LSB', np.array([[3, 200]], dtype=np.uint8))
    with pytest.raises(ValueError, match='low 8 bits of each pixel'):
        obs.linear_data()


#: A stand-in inverse lookup table: 12-bit DN 10 times the 8-bit DN, plus one.
_LUT_TABLE: np.ndarray[Any, Any] = 10.0 * np.arange(256, dtype=np.float64) + 1.0


def test_a_table_encoded_image_is_decoded_through_the_lookup_table() -> None:
    """Each 8-bit value is replaced by its table entry."""
    decoded = obstcoiss.decode_raw(np.array([[3, 255]], dtype=np.uint8), 'TABLE', _LUT_TABLE)
    assert decoded.tolist() == [[31.0, 2551.0]]


def test_a_missing_pixel_of_a_table_encoded_image_stays_zero() -> None:
    """A stored 0 marks a missing pixel, which decodes to 0 in place of the table's first entry."""
    decoded = obstcoiss.decode_raw(np.array([[0, 1]], dtype=np.uint8), 'TABLE', _LUT_TABLE)
    assert decoded.tolist() == [[0.0, 11.0]]


def test_a_twelve_bit_image_is_read_as_it_is() -> None:
    """A 12BIT image's values are 12-bit DN as stored."""
    decoded = obstcoiss.decode_raw(np.array([[0, 4095]], dtype=np.uint16), '12BIT', _LUT_TABLE)
    assert decoded.tolist() == [[0.0, 4095.0]]


def test_an_eight_bit_truncated_image_is_refused() -> None:
    """An 8LSB image kept only the low 8 bits, so it cannot be decoded."""
    with pytest.raises(ValueError, match="unsupported DATA_CONVERSION_TYPE '8LSB'"):
        obstcoiss.decode_raw(np.zeros((1, 1)), '8LSB', _LUT_TABLE)


def test_the_lookup_table_is_read_through_a_file_cache_path(tmp_path: Path) -> None:
    """The table is read from an ``FCPath``, which also stands for a URL."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n' + '\n'.join(str(i) for i in range(256)) + '\n')
    values = obstcoiss.read_lut(FCPath(table))
    assert values.tolist() == [float(i) for i in range(256)]


def test_the_lookup_table_is_read_from_a_string_path(tmp_path: Path) -> None:
    """The table is read from a plain string path as well."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n' + '\n'.join(str(i) for i in range(256)) + '\n')
    values = obstcoiss.read_lut(str(table))
    assert values.tolist() == [float(i) for i in range(256)]


def test_a_lookup_table_of_the_wrong_length_is_refused(tmp_path: Path) -> None:
    """The table must hold one value per 8-bit DN."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n1\n2\n')
    with pytest.raises(ValueError, match='holds 2 values, not 256'):
        obstcoiss.read_lut(FCPath(table))
