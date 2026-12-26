import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal

import host_galileo
import numpy as np
from filecache import FCPath

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.support.sclk import exposure_counts, fractional_count
from spindoctor.support.time import et_to_utc, utc_to_et
from spindoctor.support.types import NDArrayAnyType, NDArrayBoolType, PathLike

from .obs_snapshot_inst import HostLabel, ObsSnapshotInst, TwinFrameSettings

# SCLK01_MODULI_77 and SCLK01_OFFSETS_77 of the Galileo spacecraft clock kernel,
# $OOPS_RESOURCES/SPICE/Galileo/SCLK/mk00062a.tsc: the RIM count, then its 91 MOD91
# counts, each of 10 MOD10 counts, each of 8 MOD8 counts.
_SCLK_MODULI = (16777215, 91, 10, 8)
_SCLK_OFFSETS = (0, 0, 0, 0)

_SCLK_FINE_FIELDS = ('MOD10', 'MOD8')
"""The VICAR header items holding the two finer fields of an image's frame count.

The host gives them in ``dict`` under these names, since the PDS3 count holds only the
RIM and MOD91 fields.
"""

_STAR_PHOTOMETRY = 'galileo_ssi.star_photometry'
"""The key path of the camera block's star photometry."""

GalileoSSIReadoutMode = Literal['FULL', 'SUMMED']
"""A Galileo SSI readout mode, as the star photometry's mode tables key it: ``FULL`` for a
full 800 x 800 frame, ``SUMMED`` for a frame read out in 2x2 summation, 400 x 400."""

_GAIN_STATES = ('400K', '100K', '40K', '10K')
"""The gain states the camera has, spelled as in the label's ``GAIN_MODE_ID`` item; the
host gives a VICAR header's ``GAIN`` code under that name."""

_READOUT_MODES: dict[str, GalileoSSIReadoutMode] = {
    'AI8': 'SUMMED',
    'HIS': 'SUMMED',
    'HCA': 'FULL',
    'HCJ': 'FULL',
    'HCM': 'FULL',
    'HIM': 'FULL',
    'HMA': 'FULL',
    'IM4': 'FULL',
    'IM8': 'FULL',
    'XCM': 'FULL',
}
"""The readout mode of each telemetry format the label's ``TELEMETRY_FORMAT_ID`` item gives:
every format the Galileo SSI volumes use.  The image host gives the two summed formats, AI8 and
HIS, a 400 x 400 field of view and every other format the full 800 x 800 one."""


def _sclk_count(fields: Sequence[int]) -> Fraction:
    """Return a Galileo spacecraft clock count as a number of RIM counts.

    Parameters:
        fields: The count's four fields: RIM, MOD91, MOD10 and MOD8.

    Returns:
        The count in RIM counts, ``RIM + MOD91 / 91 + MOD10 / 910 + MOD8 / 7280``.
    """
    return fractional_count(fields, _SCLK_MODULI, _SCLK_OFFSETS)


def _published_sclk(
    start_count: str | None, metadata: Mapping[str, Any]
) -> dict[str, float | None]:
    """Return the spacecraft clock counts Galileo SSI publishes for one image.

    A Galileo SSI image has one count, its frame count, which comes a few seconds before
    the exposure.  Its four fields are RIM, MOD91, MOD10 and MOD8.  The host gives the
    first two as the ``spacecraft_clock_start_count`` subfield, ``RRRRRRRR.MM`` as the
    PDS3 label writes it, and the last two in ``dict`` under their own names.  No label
    gives a count at the end of the image.

    Parameters:
        start_count: The host's ``spacecraft_clock_start_count``, or None when no label
            gives it.
        metadata: The host's ``dict``.

    Returns:
        ``start_time_sclk``, the frame count in RIM counts, or None when any of the four
        fields is missing; ``midtime_sclk`` and ``end_time_sclk``, always None.
    """
    fine: list[Any] = [metadata.get(name) for name in _SCLK_FINE_FIELDS]
    if start_count is None or None in fine:
        return exposure_counts(None, None, bracketed=False)
    rim, _, mod91 = start_count.partition('.')
    return exposure_counts(_sclk_count((int(rim), int(mod91), *fine)), None, bracketed=False)


class ObsGalileoSSI(ObsSnapshotInst, HostLabel):
    """Implements an observation of a Galileo SSI image.

    This class provides specialized functionality for accessing and analyzing Galileo
    SSI image data.
    """

    model_source = 'spice'

    filter: str
    """The filter, as the PDS3 label writes it; absent when no label gives one."""

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the PDS3 label beside a Galileo SSI image file.

        A PDS3 volume of Galileo SSI images gives each image file (``C0368211900R.IMG``) a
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
    ) -> 'ObsGalileoSSI':
        """Creates an ObsGalileoSSI from a Galileo SSI image file.

        The host reads the image's PDS3 label together with the image file (see
        :meth:`label_files`), and keeps the image's full field of view.

        Parameters:
            path: Path to the Galileo SSI image file.
            config: Configuration object to use. If None, uses the default configuration.
            extfov_margin_vu: Optional tuple that overrides the extended field of view margins
                found in the config.
            label: The image's PDS3 label, if known; otherwise the label beside the image.
            **_kwargs: Additional keyword arguments (none for this instrument).

        Returns:
            An ObsGalileoSSI object containing the image data and metadata.

        Raises:
            OSError, RuntimeError: If the SPICE kernels lack data the image needs, such as
                its pointing, which cspyce reports when the observation is first used.
            oops.host.HostError: If the host cannot read the image or its label.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        logger.debug(f'Reading Galileo SSI image {path}')
        # Galileo SSI navigates in raw DN: there is no I/F-calibrated SSI
        # product and there never will be.  The navigation pipeline treats
        # image brightness scale-invariantly (NCC correlation, image-derived
        # MAD noise thresholds, magnitude-based star gate), so no photometric
        # calibration is required here.
        obs = host_galileo.GalileoSSI.from_file(
            ObsGalileoSSI.host_file(path, label=label), full_fov=True
        )
        # The host inserts the image as the data subfield, which the Snapshot it returns
        # does not declare.
        data: NDArrayAnyType = obs.subfields['data']

        camera = config.camera_block('galileo_ssi')
        if extfov_margin_vu is None:
            extfov_margin_vu = camera.extfov_margin_for(data.shape[0])
        logger.debug(f'  Data shape: {data.shape}')
        logger.debug(f'  Extfov margin vu: {extfov_margin_vu}')
        logger.debug(f'  Data min: {np.min(data)}, max: {np.max(data)}')

        new_obs = ObsGalileoSSI(obs, config=config, extfov_margin_vu=extfov_margin_vu)
        new_obs._camera_block = camera
        return new_obs

    def star_min_usable_vmag(self) -> float:
        """Returns the minimum usable magnitude for stars in this observation.

        Mirrors the Cassini ISS reference implementation, which imposes no
        bright-end cutoff (saturation of bright stars is handled elsewhere).

        Returns:
            The minimum usable magnitude for stars in this observation.
        """
        return 0.0

    def twin_frame_settings(self) -> TwinFrameSettings:
        """The frame's filter and gain state number, which a simulated twin states.

        The filter is the label's ``FILTER_NAME``, which the simulated ``gossi``
        instrument's filter table spells the same way.  The instrument numbers its gain
        states as the label's ``GAIN_MODE_ID`` spellings are ordered: 0 is ``400K``, 1 is
        ``100K``, 2 is ``40K``, and 3 is ``10K``.

        Returns:
            The settings; the filter is None for a label that does not give one, and the
            gain state is None for a label that does not give a known gain state.
        """
        filter_name = self.subfields.get('filter')
        gain_item = self.dict.get('GAIN_MODE_ID', None)
        return TwinFrameSettings(
            filter_name=filter_name,
            gain_state=_GAIN_STATES.index(gain_item) if gain_item in _GAIN_STATES else None,
        )

    def star_max_usable_vmag(self) -> float:
        """Returns the faintest camera magnitude of a catalog star the star model uses.

        The limit is photometric, from the camera block's ``star_photometry`` (see
        :class:`~spindoctor.config.sections_camera.StarPhotometry`), whose rate counts
        electrons.  The filter is the label's ``FILTER_NAME``, the gain state the label's
        ``GAIN_MODE_ID`` item, ``400K``, ``100K``, ``40K``, or ``10K``, and the readout
        mode :attr:`readout_mode`.

        Returns:
            The limiting magnitude, or ``-inf`` for a frame whose exposure is not
            positive.

        Raises:
            ValueError: If the label does not give a gain state or telemetry format the
                camera has, or the block has no ``star_photometry``, or its tables leave
                out the frame's readout mode, filter, or gain state.  A label that gives
                no filter leaves the filter empty, which the tables lack.
        """
        if self.texp <= 0.0:
            return -math.inf
        mode = self.readout_mode
        gain_item = self.dict.get('GAIN_MODE_ID', None)
        if gain_item not in _GAIN_STATES:
            raise ValueError(
                f'SSI label does not give a known gain state: GAIN_MODE_ID is {gain_item!r}'
            )
        return self._photometric_star_limit(
            texp=self.texp,
            where=_STAR_PHOTOMETRY,
            gain_state=gain_item,
            mode=mode,
            filter_name=self.subfields.get('filter', ''),
            throughput=self._aperture_cover_transmission(),
        )

    def _aperture_cover_transmission(self) -> float:
        """Return the fraction of a star's light the front aperture cover passes.

        The camera flew with the cover through the Venus and Earth-1 encounters, and a frame
        whose exposure starts before the block's ``aperture_cover.end_time`` is read through
        it.

        Returns:
            The cover's transmission for a frame that starts before its end time, else 1.
        """
        cover = self._star_photometry(_STAR_PHOTOMETRY).aperture_cover
        if cover is None or self.time[0] >= utc_to_et(cover.end_time):
            return 1.0
        return cover.transmission

    @property
    def readout_mode(self) -> GalileoSSIReadoutMode:
        """The readout mode this observation was read out in.

        Returns:
            ``'SUMMED'`` for a frame read out in 2x2 summation, ``'FULL'`` for a full
            frame, from the telemetry format the label's ``TELEMETRY_FORMAT_ID`` item gives.

        Raises:
            ValueError: If the label does not give a telemetry format the camera has.
        """
        format_item = self.dict.get('TELEMETRY_FORMAT_ID', None)
        if format_item not in _READOUT_MODES:
            raise ValueError(
                'SSI label does not give a known telemetry format: '
                f'TELEMETRY_FORMAT_ID is {format_item!r}'
            )
        return _READOUT_MODES[format_item]

    def star_psf_sigma(self) -> float:
        """Returns the Gaussian sigma, in pixels, of a star in this observation.

        Returns:
            The camera block's ``star_photometry.psf_sigma`` for the frame's readout mode.

        Raises:
            ValueError: If the label does not give a telemetry format the camera has, or
                the block has no ``star_photometry``, or its ``psf_sigma`` leaves out the
                frame's readout mode.
        """
        return self._photometric_star_sigma(where=_STAR_PHOTOMETRY, mode=self.readout_mode)

    def star_color_term(self) -> float:
        """Returns how a star's color changes its magnitude in this camera's band.

        Returns:
            The camera block's ``star_photometry.color_term``, zero when the block leaves it
            out.

        Raises:
            ValueError: If the block has no ``star_photometry``.
        """
        return self._star_photometry(_STAR_PHOTOMETRY).color_term

    def extfov_window_mask(self) -> NDArrayBoolType:
        """Return the mask of the window the frame was cut out to.

        The label's ``CUT_OUT_WINDOW`` item gives the window as the first line, the first
        sample, the number of lines, and the number of samples, counted from 1.  A label
        without the item describes a whole frame.

        Returns:
            Boolean array with the shape of ``extdata``; True inside the window.
        """
        window = self.dict.get('CUT_OUT_WINDOW', None)
        if window is None:
            return super().extfov_window_mask()
        first_line, first_sample, n_lines, n_samples = (int(item) for item in window)
        return self._window_mask_from_rects(
            [(first_line - 1, first_sample - 1, n_lines, n_samples)]
        )

    @property
    def camera(self) -> str:
        """The camera that took this observation.

        Returns:
            Always ``'SSI'``; Galileo carries a single camera.
        """
        return 'SSI'

    def get_public_metadata(self) -> dict[str, Any]:
        """Returns the public metadata for Galileo SSI.

        The spacecraft clock count is the image's frame count, in RIM counts, which comes
        a few seconds before the exposure.  No label gives a count at the end of the
        image, so the midtime and end counts are None.  The filters are the host's
        ``filter``, or none when no label gives it.

        Returns:
            A dictionary containing the public metadata for Galileo SSI.
        """

        return {
            'image_path': self.image_url,
            'image_name': self.image_name,
            'instrument_host_lid': 'urn:nasa:pds:context:instrument_host:spacecraft.go',
            'instrument_lid': 'urn:nasa:pds:context:instrument:go.ssi',
            'start_time_utc': et_to_utc(self.time[0]),
            'midtime_utc': et_to_utc(self.midtime),
            'end_time_utc': et_to_utc(self.time[1]),
            'start_time_et': self.time[0],
            'midtime_et': self.midtime,
            'end_time_et': self.time[1],
            **_published_sclk(self.subfields.get('spacecraft_clock_start_count'), self.dict),
            'image_shape_xy': self.data_shape_uv,
            'camera': self.camera,
            'exposure_time': self.texp,
            'filters': [self.subfields['filter']] if 'filter' in self.subfields else [],
        }
