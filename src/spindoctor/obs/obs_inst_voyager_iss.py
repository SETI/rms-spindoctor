import math
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import host_voyager
import numpy as np
from filecache import FCPath

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.support.sclk import exposure_counts, fractional_count
from spindoctor.support.time import et_to_utc
from spindoctor.support.types import NDArrayAnyType, NDArrayFloatType, PathLike

from .obs_snapshot_inst import HostLabel, ObsSnapshotInst, TwinFrameSettings

_READOUT_MODE = 'ALL'
"""The one readout mode of the star photometry's mode tables: a Voyager camera's star
limit and star width do not depend on the readout."""

_LAB03_GAIN_RE = re.compile(r'\b(?P<gain>LO|HI) GAIN\b')
"""The gain state in the VICAR label's ``LAB03`` record, as in ``LO GAIN``."""

_GAIN_STATES = {'LO': 'LOW', 'HI': 'HIGH'}
"""The gain state for each ``LAB03`` spelling, spelled the way the PDS3 label's
``GAIN_MODE_ID`` spells it."""

# SCLK01_MODULI_31/_32 and SCLK01_OFFSETS_31/_32 of the Voyager 1 and 2 spacecraft clock
# kernels, $OOPS_RESOURCES/SPICE/Voyager/SCLK/vg100042.tsc and vg200041.tsc, which give both
# clocks the same three fields: a leading count of 48-minute units, the first five digits
# of an image number; the 60 frames of 48 seconds in one of them; and the 800 lines of
# 60 milliseconds in a frame, counted from 1.
_SCLK_MODULI = (65536, 60, 800)
_SCLK_OFFSETS = (0, 0, 1)


def _sclk_count(count: str) -> Fraction:
    """Return a Voyager spacecraft clock count as a number of the clock's leading units.

    A count is ``LEADING:FRAME:LINE``: the leading field counts 48-minute units, the frame
    field the 60 frames of 48 seconds in one, and the line field the 800 lines of 60
    milliseconds in a frame, counted from 1.  So ``34461:39:672`` is
    ``34461 + 39 / 60 + (672 - 1) / (60 * 800)``.

    Parameters:
        count: The count as text.

    Returns:
        The count in the clock's leading units, exactly, the frame and the line as a
        fraction of one.
    """
    return fractional_count(
        tuple(int(field) for field in count.strip().split(':')), _SCLK_MODULI, _SCLK_OFFSETS
    )


def _published_sclk(start: str | None, stop: str | None) -> dict[str, float | None]:
    """Return the spacecraft clock counts Voyager ISS publishes for one image.

    A Voyager label's start count lies near the shutter opening, but its stop count is
    the count of the frame the image was read out in, with the line field 001, which can
    come minutes after the shutter closed.  The two do not bracket the exposure, so no
    midtime count is published.

    Parameters:
        start: The label's ``SPACECRAFT_CLOCK_START_COUNT``, or None when it carries none.
        stop: The label's ``SPACECRAFT_CLOCK_STOP_COUNT``, or None when it carries none.

    Returns:
        ``start_time_sclk`` and ``end_time_sclk``, the two counts in the clock's leading
        units, each None when the label does not carry it, and ``midtime_sclk``, always
        None.
    """
    return exposure_counts(
        None if start is None else _sclk_count(start),
        None if stop is None else _sclk_count(stop),
        bracketed=False,
    )


def _if_data(data: NDArrayAnyType, subfields: Mapping[str, Any]) -> NDArrayFloatType:
    """Return a calibrated Voyager image's data in units of I/F.

    The host gives the factor that converts the data to I/F as the ``if_scale``
    subfield: the PDS3 label's REFLECTANCE_SCALING_FACTOR when the label is read, and
    otherwise the factor stated in the VICAR header, with the documented Voyager 1
    corrections already applied.

    Parameters:
        data: The image's data, as the host read it.
        subfields: The host's subfields of the image.

    Returns:
        The data in units of I/F.

    Raises:
        ValueError: If the host does not give an ``if_scale``, because no file it read
            states an I/F factor.
    """
    if 'if_scale' not in subfields:
        raise ValueError(
            'no label of the image gives an I/F factor; Voyager ISS images are navigated '
            'from calibrated GEOMED products'
        )
    if_data: NDArrayFloatType = data * subfields['if_scale']
    return if_data


def _camera_name(spacecraft: str, detector: str) -> str:
    """Return the name of a Voyager camera's block inside the ``voyager_iss`` section.

    Parameters:
        spacecraft: The spacecraft digit, ``'1'`` or ``'2'``.
        detector: The oops detector name, ``'NAC'`` or ``'WAC'``.

    Returns:
        ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, or ``vgiss_2_wac``.
    """
    return f'vgiss_{spacecraft}_{detector.lower()}'


class ObsVoyagerISS(ObsSnapshotInst, HostLabel):
    """Implements an observation of a Voyager ISS image.

    This class provides specialized functionality for accessing and analyzing Voyager
    ISS image data.
    """

    model_source = 'spice'

    detector: str
    """The camera, ``'NAC'`` or ``'WAC'``."""

    filter: str
    """The filter, as the PDS3 label writes it; absent when no label gives one."""

    planet: str
    """The planet of the encounter the image was taken in, such as ``'SATURN'``."""

    spacecraft: int
    """Which Voyager took the image: 1 or 2."""

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the PDS3 label beside a Voyager ISS image file.

        A PDS3 volume of Voyager ISS images gives each image file, whatever its processing
        (``C2783018_RAW.IMG``, ``C2783018_CALIB.IMG``, ``C2783018_GEOMED.IMG``), a
        detached label beside it with the same name and the suffix ``.LBL``.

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
        **_kwargs: Any,
    ) -> 'ObsVoyagerISS':
        """Creates an ObsVoyagerISS from a Voyager ISS image file.

        The host reads the image's PDS3 label together with the image file (see
        :meth:`label_files`), and the data are converted to I/F.

        Parameters:
            path: Path to the Voyager ISS image file.
            config: Configuration object to use. If None, uses the default configuration.
            extfov_margin_vu: Optional tuple that overrides the extended field of view margins
                found in the config.
            label: The image's PDS3 label, if known; otherwise the label beside the image.
            **_kwargs: Additional keyword arguments (none for this instrument).

        Returns:
            An ObsVoyagerISS object containing the image data and metadata.

        Raises:
            OSError, RuntimeError: If the SPICE kernels lack data the image needs, such as
                its pointing, which cspyce reports when the observation is first used.
            oops.host.HostError: If the host cannot read the image or its label.
            ValueError: If no label of the image gives an I/F factor.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        logger.debug(f'Reading Voyager ISS image {path}')
        obs = host_voyager.VoyagerISS.from_file(ObsVoyagerISS.host_file(path, label=label))

        data = _if_data(obs.subfields['data'], obs.subfields)
        obs.insert_subfield('data', data)
        logger.debug(
            f'  Voyager {obs.subfields["spacecraft"]} at {obs.subfields["planet"]}, '
            f'I/F factor {obs.subfields["if_scale"]}'
        )

        camera = config.camera_block(
            'voyager_iss',
            _camera_name(str(obs.subfields['spacecraft']), str(obs.subfields['detector'])),
        )
        if extfov_margin_vu is None:
            extfov_margin_vu = camera.extfov_margin_for(data.shape[0])
        logger.debug(f'  Data shape: {data.shape}')
        logger.debug(f'  Extfov margin vu: {extfov_margin_vu}')
        logger.debug(f'  Data min: {np.min(data)}, max: {np.max(data)}')

        new_obs = ObsVoyagerISS(obs, config=config, extfov_margin_vu=extfov_margin_vu)
        new_obs._camera_block = camera
        return new_obs

    def twin_frame_settings(self) -> TwinFrameSettings:
        """The frame's filter, as a simulated twin states it.

        The filter is the label's ``FILTER_NAME``, spelled the same way in the DN-scale tables
        of the simulated ``vgiss_*`` instruments.  The simulated vidicon has one gain
        state, so the gain state is left unset.

        Returns:
            The settings; the filter is None for a label that does not give one.
        """
        return TwinFrameSettings(filter_name=self.subfields.get('filter'))

    def star_min_usable_vmag(self) -> float:
        """Returns the minimum usable magnitude for stars in this observation.

        Mirrors the Cassini ISS reference implementation, which imposes no
        bright-end cutoff (saturation of bright stars is handled elsewhere).

        Returns:
            The minimum usable magnitude for stars in this observation.
        """
        return 0.0

    @property
    def _star_photometry_path(self) -> str:
        """The key path of this camera's star photometry, which a message gives."""
        return (
            f'voyager_iss.{_camera_name(self.spacecraft_digit, str(self.detector))}.star_photometry'
        )

    def star_max_usable_vmag(self) -> float:
        """Returns the faintest camera magnitude of a catalog star the star model uses.

        The limit is photometric, from the camera block's ``star_photometry`` (see
        :class:`~spindoctor.config.sections_camera.StarPhotometry`), whose rate is in
        raw DN, because the Voyager calibration works in DN and does not convert to
        electrons.
        The filter is the observation's filter, the gain state is read from the VICAR
        header's ``LAB03`` record, which the host keeps in ``header_dict`` (``LO GAIN`` or
        ``HI GAIN``, read as
        ``LOW`` or ``HIGH``), and the mode tables have the one mode ``ALL``.

        Returns:
            The limiting magnitude, or ``-inf`` for a frame whose exposure is not
            positive.

        Raises:
            ValueError: If the label does not give a gain state, or the block has no
                ``star_photometry``, or its tables leave out the frame's filter or gain
                state.  A label that does not give a filter leaves the filter empty, which
                the tables lack.
        """
        if self.texp <= 0.0:
            return -math.inf
        header = self.subfields.get('header_dict', {})
        match = _LAB03_GAIN_RE.search(str(header.get('LAB03', '')))
        if match is None:
            raise ValueError(f'{self.detector} label does not give a gain state in LAB03')
        return self._photometric_star_limit(
            texp=self.texp,
            where=self._star_photometry_path,
            gain_state=_GAIN_STATES[match.group('gain')],
            mode=_READOUT_MODE,
            filter_name=self.subfields.get('filter', ''),
        )

    def star_psf_sigma(self) -> float:
        """Returns the Gaussian sigma, in pixels, of a star in this observation.

        Returns:
            The camera block's ``star_photometry.psf_sigma`` entry ``ALL``.

        Raises:
            ValueError: If the block has no ``star_photometry``, or its ``psf_sigma`` has no
                entry ``ALL``.
        """
        return self._photometric_star_sigma(where=self._star_photometry_path, mode=_READOUT_MODE)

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
    def spacecraft_digit(self) -> str:
        """Which Voyager took this observation.

        The host's ``spacecraft`` subfield, which every image has.  SPICE frame, kernel
        and clock identifiers are all keyed per spacecraft, so consumers that need one of
        them derive it from this subfield.

        Returns:
            ``'1'`` for Voyager 1 or ``'2'`` for Voyager 2.
        """
        return str(self.spacecraft)

    def get_public_metadata(self) -> dict[str, Any]:
        """Returns the public metadata for Voyager ISS.

        The spacecraft clock counts are the host's ``spacecraft_clock_start_count`` and
        ``spacecraft_clock_stop_count``, in the clock's leading units.  Each is None when
        no label gives it, and the midtime count is always None.  The filters are the
        host's ``filter``, or none when no label gives it.

        Returns:
            A dictionary containing the public metadata for Voyager ISS.
        """

        spacecraft = self.spacecraft_digit

        # The instrument LID and `camera` field encode the camera as iss{n,w};
        # guard against an unexpected detector so a malformed LID never reaches
        # a PDS4 label.
        if self.detector not in ('NAC', 'WAC'):
            raise ValueError(
                f"unexpected Voyager ISS detector {self.detector!r}; expected 'NAC' or 'WAC'"
            )

        return {
            'image_path': self.image_url,
            'image_name': self.image_name,
            'instrument_host_lid': (
                f'urn:nasa:pds:context:instrument_host:spacecraft.vg{spacecraft}'
            ),
            'instrument_lid': (
                f'urn:nasa:pds:context:instrument:vg{spacecraft}.iss{self.detector[0].lower()}'
            ),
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
            'filters': [self.subfields['filter']] if 'filter' in self.subfields else [],
        }
