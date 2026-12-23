import math
from fractions import Fraction
from typing import Any, Literal

import host_new_horizons
import numpy as np
from filecache import FCPath

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.support.sclk import exposure_counts, fractional_count
from spindoctor.support.time import et_to_utc
from spindoctor.support.types import NDArrayAnyType, NDArrayBoolType, PathLike

from .obs_snapshot_inst import HostLabel, ObsSnapshotInst

_STAR_PHOTOMETRY = 'newhorizons_lorri.star_photometry'
"""The key path of the camera block's star photometry."""

NewHorizonsLORRIBinning = Literal['1X1', '4X4']
"""A LORRI binning mode, as the star photometry's mode and gain tables key it."""

_BINNING_BY_ROWS: dict[int, NewHorizonsLORRIBinning] = {1024: '1X1', 256: '4X4'}
"""The binning mode of a frame of each row count, as the image host reads it."""

_HOUSEKEEPING_WINDOW = (0, 0, 1, 34)
"""The window ``(first row, first column, rows, columns)`` that holds the 34-pixel
housekeeping header at the start of row 0, which every frame lists beside its science
windows and which is not image data."""

# SCLK01_MODULI_98 and SCLK01_OFFSETS_98 of the New Horizons spacecraft clock kernel,
# $OOPS_RESOURCES/SPICE/New-Horizons/SCLK/new_horizons_2132.tsc: whole seconds, then
# 1/50000-second ticks.
_SCLK_MODULI = (4294967296, 50000)
_SCLK_OFFSETS = (0, 0)


def _sclk_count(count: str) -> Fraction:
    """Return a New Horizons clock count as seconds, with its ticks as a fraction.

    A count is ``SECONDS:TICKS``: whole seconds, then the 1/50000-second ticks past them,
    so ``0031650238:48850`` is ``31650238 + 48850 / 50000``, or ``31650238.977``.

    Parameters:
        count: The count as text.

    Returns:
        The count in seconds of the clock, exactly.
    """
    seconds, _, ticks = count.strip().partition(':')
    return fractional_count((int(seconds), int(ticks)), _SCLK_MODULI, _SCLK_OFFSETS)


def _published_sclk(start: str | None, stop: str | None) -> dict[str, float | None]:
    """Return the spacecraft clock counts New Horizons LORRI publishes for one exposure.

    A LORRI label's two counts mark the start and the end of the exposure, so the count
    halfway between them is its middle.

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


class ObsNewHorizonsLORRI(ObsSnapshotInst, HostLabel):
    """Implements an observation of a New Horizons LORRI image.

    This class provides specialized functionality for accessing and analyzing New
    Horizons LORRI image data.
    """

    model_source = 'spice'

    # A twin does not state a filter or gain for this camera, so ``twin_frame_settings`` is the
    # base method's: the simulated ``nhlorri`` instrument has no filter table, and its one
    # gain state is the camera's only one.

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the PDS3 label beside a New Horizons LORRI image file.

        A PDS3 volume of New Horizons LORRI images gives each FITS file
        (``lor_0299147641_0x630_sci.fit``) a detached label beside it with the same name
        and the suffix ``.lbl``.

        Parameters:
            image: The image file.

        Returns:
            The label file, whether or not it exists.
        """
        return (image.with_suffix('.lbl'),)

    @staticmethod
    @logged_section('obs', 'LOAD IMAGE')
    def from_file(
        path: PathLike,
        *,
        config: Config | None = None,
        extfov_margin_vu: tuple[int, int] | None = None,
        label: PathLike | None = None,
        **_kwargs: Any,
    ) -> 'ObsNewHorizonsLORRI':
        """Creates an ObsNewHorizonsLORRI from a New Horizons LORRI image file.

        The host reads the image's PDS3 label together with the FITS file (see
        :meth:`label_files`).

        Parameters:
            path: Path to the New Horizons LORRI image file.
            config: Configuration object to use. If None, uses the default configuration.
            extfov_margin_vu: Optional tuple that overrides the extended field of view margins
                found in the config.
            label: The image's PDS3 label, if known; otherwise the label beside the image.
            **_kwargs: Additional keyword arguments (none for this instrument).

        Returns:
            An ObsNewHorizonsLORRI object containing the image data and metadata.

        Raises:
            OSError, RuntimeError: If the SPICE kernels lack data the image needs, such as
                its pointing, which cspyce reports when the observation is first used.
            oops.host.HostError: If the host cannot read the image or its label.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        logger.debug(f'Reading New Horizons LORRI image {path}')
        # The host gives the data as the FITS file stores them, in DN, and where it
        # can, attaches the conversion to I/F as a calibration, which is not applied:
        # the navigation pipeline treats image brightness scale-invariantly (NCC
        # correlation, image-derived MAD noise thresholds, magnitude-based star gate).
        obs = host_new_horizons.NewHorizonsLORRI.from_file(
            ObsNewHorizonsLORRI.host_file(path, label=label)
        )
        # The host inserts the image as the data subfield, which the Snapshot it returns
        # does not declare.
        data: NDArrayAnyType = obs.subfields['data']

        camera = config.camera_block('newhorizons_lorri')

        if extfov_margin_vu is None:
            extfov_margin_vu = camera.extfov_margin_for(data.shape[0])
        logger.debug(f'  Data shape: {data.shape}')
        logger.debug(f'  Extfov margin vu: {extfov_margin_vu}')
        logger.debug(f'  Data min: {np.min(data)}, max: {np.max(data)}')

        new_obs = ObsNewHorizonsLORRI(obs, config=config, extfov_margin_vu=extfov_margin_vu)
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

    @property
    def binning(self) -> NewHorizonsLORRIBinning:
        """The binning mode this observation was read out in.

        Returns:
            ``'1X1'`` for a 1024-row frame or ``'4X4'`` for a 256-row frame, the rule
            the image host applies.

        Raises:
            ValueError: If the frame has any other row count.
        """
        rows = int(self.data_shape_vu[0])
        if rows not in _BINNING_BY_ROWS:
            raise ValueError(f'LORRI frame has {rows} rows; a binning mode needs 1024 or 256')
        return _BINNING_BY_ROWS[rows]

    def star_max_usable_vmag(self) -> float:
        """Returns the faintest camera magnitude of a catalog star the star model uses.

        The limit is photometric, from the camera block's ``star_photometry`` (see
        :class:`~spindoctor.config.sections_camera.StarPhotometry`), whose rate counts
        electrons.  LORRI has no filter and one gain state, so the gain table and the mode
        tables are both keyed by :attr:`binning`, and no filter offset is read.

        Returns:
            The limiting magnitude, or ``-inf`` for a frame whose exposure is not
            positive.

        Raises:
            ValueError: If the frame has neither 1024 nor 256 rows, or the block has no
                ``star_photometry``, or its tables leave out the frame's binning mode.
        """
        if self.texp <= 0.0:
            return -math.inf
        binning = self.binning
        return self._photometric_star_limit(
            texp=self.texp,
            where=_STAR_PHOTOMETRY,
            gain_state=binning,
            mode=binning,
            filter_name=None,
        )

    def star_psf_sigma(self) -> float:
        """Returns the Gaussian sigma, in pixels, of a star in this observation.

        Returns:
            The camera block's ``star_photometry.psf_sigma`` for the frame's binning mode.

        Raises:
            ValueError: If the frame has neither 1024 nor 256 rows, or the block has no
                ``star_photometry``, or its ``psf_sigma`` leaves out the binning mode.
        """
        return self._photometric_star_sigma(where=_STAR_PHOTOMETRY, mode=self.binning)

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
        """Return the mask of the windows the frame was commanded to send back.

        The FITS header lists each window in the numbered ``WINX_nnn``, ``WINY_nnn``,
        ``WINW_nnn``, and ``WINH_nnn`` keywords (first column, first row, width, and
        height, counted from 0).  A window of zero height is the encoding of a full-frame
        read, and a frame that lists one is whole however many partial windows it also
        lists.  Otherwise the housekeeping header window and a window that lies off the
        array are left out, and a frame that lists no other window is whole.

        Returns:
            Boolean array with the shape of ``extdata``; True inside a science window.
        """
        rects: list[tuple[int, int, int, int]] = []
        index = 0
        while f'WINX_{index:03d}' in self.dict:
            first_u = int(self.dict[f'WINX_{index:03d}'])
            first_v = int(self.dict[f'WINY_{index:03d}'])
            n_u = int(self.dict[f'WINW_{index:03d}'])
            n_v = int(self.dict[f'WINH_{index:03d}'])
            index += 1
            if n_v == 0:
                return super().extfov_window_mask()
            rect = (first_v, first_u, n_v, n_u)
            if rect != _HOUSEKEEPING_WINDOW:
                rects.append(rect)
        mask = self._window_mask_from_rects(rects)
        if not mask.any():
            return super().extfov_window_mask()
        return mask

    @property
    def camera(self) -> str:
        """The camera that took this observation.

        Returns:
            Always ``'LORRI'``; New Horizons LORRI is a single camera.
        """
        return 'LORRI'

    def get_public_metadata(self) -> dict[str, Any]:
        """Returns the public metadata for New Horizons LORRI.

        The spacecraft clock counts are the host's ``spacecraft_clock_start_count`` and
        ``spacecraft_clock_stop_count``, in seconds of the clock; each is None when no
        label gives it.

        Returns:
            A dictionary containing the public metadata for New Horizons LORRI.
        """

        return {
            'image_path': self.image_url,
            'image_name': self.image_name,
            'instrument_host_lid': 'urn:nasa:pds:context:instrument_host:spacecraft.nh',
            'instrument_lid': 'urn:nasa:pds:context:instrument:nh.lorri',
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
            'filters': [],
        }
