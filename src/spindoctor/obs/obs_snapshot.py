from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import oops
from filecache import FCPath
from oops import Meshgrid
from oops.backplane import Backplane
from oops.observation import Snapshot
from polymath import Matrix3, Vector3

from spindoctor.config import Config
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.image import pad_array
from spindoctor.support.types import (
    DTypeLike,
    NDArrayAnyType,
    NDArrayBoolType,
    NDArrayFloatType,
    NDArrayType,
    NPType,
)

from .obs import Obs


class _FindClosestPlanet:
    """The default of ``closest_planet``: find the closest planet from the geometry."""


_FIND_CLOSEST_PLANET = _FindClosestPlanet()


class ObsSnapshot(Obs, Snapshot):
    """Provides cached Backplane and Meshgrid operations for snapshot observations.

    This class extends both Obs and Snapshot to provide navigation-specific functionality
    for snapshot observations, including FOV management and backplane caching.

    The annotations below are the attributes of the wrapped snapshot that this package
    reads beyond what an oops ``Snapshot`` itself declares.  Every oops host inserts
    them as subfields; a simulated observation sets ``data``, ``image_abspath`` and
    ``image_url`` itself and has no SPICE frame.  The attributes particular to one
    instrument are declared on that instrument's class.
    """

    data: NDArrayAnyType
    """The image array, indexed ``[v, u]``."""

    image_abspath: Path | FCPath
    """The image file on local storage; a host resolves its symlinks."""

    image_url: str
    """The image file as the caller named it, published as the image path."""

    spice_to_frame: Matrix3
    """The rotation from the instrument's SPICE frame convention to the oops convention."""

    spice_frame_name: str
    """The SPICE name of the camera frame the observation was built on."""

    spice_frame_id: int
    """The SPICE id of the camera frame the observation was built on."""

    ck_object_id: int
    """The SPICE id of the object whose C kernels give the observation's pointing."""

    ck_sclk_id: int
    """The SPICE id of the spacecraft clock those C kernels are tagged against."""

    spice_frame_is_frozen: bool
    """Whether the host froze the camera frame from one pointing lookup."""

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        extfov_margin_vu: int | tuple[int, int] | None = None,
        config: Config | None = None,
        closest_planet: str | _FindClosestPlanet | None = _FIND_CLOSEST_PLANET,
        **kwargs: Any,
    ) -> None:
        """Initialize an ObsSnapshot by wrapping an existing Snapshot.

        Parameters:
            snapshot: The Snapshot object to wrap.
            extfov_margin_vu: The extended field of view margins in (v, u) pixels.
            config: The configuration object to use. If None, uses DEFAULT_CONFIG.
            closest_planet: The planet nearest the observer, or None for none.  By
                default it is found from the geometry, by measuring the distance to
                each planet the configuration names; a caller whose observation has
                no real geometry, such as a simulated image, states it instead.
            **kwargs: Additional keyword arguments used by subclasses.

        Warning:
            The provided snapshot object should not be used after this call,
            as its internal state is transferred to this instance.
        """

        if not isinstance(snapshot, Snapshot):
            raise TypeError(f'Expected Snapshot, got {type(snapshot).__name__}')

        # Because the oops image read routines create a Snapshot and not a
        # Navigation class, we need to create a Navigation class that looks
        # like a Snapshot but then adds our own attributes. This cool trick
        # with __dict__ makes Navigation have the exact same set of attributes
        # as the original Snapshot. Warning: Do not use that Snapshot anymore!
        self.__dict__ = snapshot.__dict__

        super().__init__(config=config, **kwargs)

        if self.data.ndim != 2:
            raise ValueError(f'Data shape must be 2D, got {self.data.shape}')

        self._data_shape_uv = cast(tuple[int, int], self.data.shape[::-1])
        self._data_shape_vu = cast(tuple[int, int], self.data.shape)
        self._fov_vu_min = (0, 0)
        self._fov_vu_max = (self._data_shape_vu[0] - 1, self._data_shape_vu[1] - 1)

        if extfov_margin_vu is None:
            self._extfov_margin_vu = (0, 0)
        elif isinstance(extfov_margin_vu, int):
            self._extfov_margin_vu = (int(extfov_margin_vu), int(extfov_margin_vu))
        else:
            self._extfov_margin_vu = (
                int(extfov_margin_vu[0]),
                int(extfov_margin_vu[1]),
            )

        if self._extfov_margin_vu[0] < 0 or self._extfov_margin_vu[1] < 0:
            raise ValueError('extfov_margin_vu must be non-negative (v,u).')

        self._extdata = pad_array(self.data, self._extfov_margin_vu)
        self._extdata_shape_uv = cast(tuple[int, int], self._extdata.shape[::-1])
        self._extdata_shape_vu = cast(tuple[int, int], self._extdata.shape)
        self._extfov_vu_min = (-self._extfov_margin_vu[0], -self._extfov_margin_vu[1])
        self._extfov_vu_max = (
            self._data_shape_vu[0] + self._extfov_margin_vu[0] - 1,
            self._data_shape_vu[1] + self._extfov_margin_vu[1] - 1,
        )
        self.reset_all()

        if isinstance(closest_planet, _FindClosestPlanet):
            closest_planet = None
            closest_dist = 1e38
            for planet in self._config.planets:
                dist = self.body_distance(planet)
                if dist < closest_dist:
                    closest_planet = planet
                    closest_dist = dist

        self._closest_planet: str | None = closest_planet

    def replace_data(self, data: NDArrayFloatType) -> None:
        """Replace the frame's pixels, keeping its geometry, pointing, and label values.

        The extended-FOV copy is padded again from the new pixels, so ``data`` and
        ``extdata`` agree.  Every cached backplane and meshgrid stays valid, since none
        reads the pixels, and is left alone.

        Parameters:
            data: The new pixels, with the shape of the frame's own.

        Raises:
            ValueError: If the shape differs from the frame's.
        """
        if data.shape != self._data_shape_vu:
            raise ValueError(
                f'Replacement data shape {data.shape} differs from the frame shape '
                f'{self._data_shape_vu}'
            )
        self.insert_subfield('data', data)
        self._extdata = pad_array(data, self._extfov_margin_vu)

    def make_fov_zeros(self, dtype: DTypeLike = np.float64) -> NDArrayFloatType:
        """Creates a zero-filled array matching the original FOV dimensions.

        Parameters:
            dtype: Data type for the array elements.

        Returns:
            A zero-filled array with the same shape as the original data.
        """
        return np.zeros(self.data.shape, dtype=dtype)

    def make_extfov_zeros(self, dtype: DTypeLike = np.float64) -> NDArrayFloatType:
        """Creates a zero-filled array matching the extended FOV dimensions.

        Parameters:
            dtype: Data type for the array elements.

        Returns:
            A zero-filled array with the same shape as the extended FOV.
        """
        return np.zeros(self.extdata.shape, dtype=dtype)

    def make_extfov_false(self) -> NDArrayBoolType:
        """Creates a boolean array of False values matching the extended FOV dimensions.

        Returns:
            A boolean array of False values with the same shape as the extended FOV.
        """
        return np.zeros(self.extdata.shape, dtype=bool)

    def extfov_window_mask(self) -> NDArrayBoolType:
        """Boolean mask over extdata that is True where the frame carries data.

        A camera commanded to send back only part of the detector (a windowed frame) still
        gives a full-size array, with the area outside the window filled.  The mask is
        True inside the window and False outside it, and False in the zero-padded margin
        that ``extdata`` adds around the original field of view.

        Returns:
            Boolean array with the same shape as ``extdata``.  This default is True over
            the whole original field of view; an instrument whose products record a
            window overrides it, building the mask with :meth:`_window_mask_from_rects`.
        """
        return self._window_mask_from_rects([(0, 0, *self._data_shape_vu)])

    def _window_mask_from_rects(
        self, rects: Sequence[tuple[int, int, int, int]]
    ) -> NDArrayBoolType:
        """Return the mask of the union of some rectangles of the original field of view.

        Parameters:
            rects: Each rectangle as ``(first_v, first_u, n_v, n_u)``, counted from 0 in
                the original field of view.  The part of a rectangle outside the field of
                view is ignored.

        Returns:
            Boolean array with the same shape as ``extdata``; True inside any rectangle.
        """
        mask = np.zeros(self.extdata.shape, dtype=bool)
        mv, mu = self._extfov_margin_vu
        dv, du = self._data_shape_vu
        for first_v, first_u, n_v, n_u in rects:
            v0, v1 = max(first_v, 0), min(first_v + n_v, dv)
            u0, u1 = max(first_u, 0), min(first_u + n_u, du)
            if v0 < v1 and u0 < u1:
                mask[mv + v0 : mv + v1, mu + u0 : mu + u1] = True
        return mask

    def extfov_data_sensor_mask(self) -> NDArrayBoolType:
        """Boolean mask over extdata that is True where real sensor data lives.

        ``extdata`` wraps ``data`` in a zero-padded margin so that correlation
        can search offsets outside the original field of view. The returned
        mask is True where the frame's window lies inside the original-FOV rectangle
        (see :meth:`extfov_window_mask`) and False in the zero-padded margin.

        Returns:
            Boolean array with the same shape as ``extdata``.
        """
        return self.extfov_window_mask()

    def unpad_array_to_extfov(self, array: NDArrayType[NPType]) -> NDArrayType[NPType]:
        """Crop an array down to the extended-FOV (extdata) shape.

        Slices ``array`` to ``extdata_shape_vu`` by keeping the top-left
        region; any extra rows/columns are dropped.  This is most useful
        for trimming the result of ``np.unpackbits``, which rounds the
        bit-unpacked length up to a multiple of 8 and so can be larger
        than the extended FOV.

        Parameters:
            array: Array at least as large as ``extdata_shape_vu`` in both
                axes; only its top-left ``extdata_shape_vu`` region is kept.

        Returns:
            The array cropped to ``extdata_shape_vu``.
        """
        return array[: self.extdata_shape_vu[0], : self.extdata_shape_vu[1]]

    def clip_fov(self, u: int, v: int) -> tuple[int, int]:
        """Clips coordinates to ensure they are within the original FOV boundaries.

        Parameters:
            u: U coordinate to clip
            v: V coordinate to clip

        Returns:
            A tuple of (u, v) coordinates clipped to the FOV boundaries.
        """
        return (
            int(np.clip(u, self.fov_u_min, self.fov_u_max)),
            int(np.clip(v, self.fov_v_min, self.fov_v_max)),
        )

    def clip_rect_fov(
        self, u_min: int, u_max: int, v_min: int, v_max: int
    ) -> tuple[int, int, int, int]:
        """Clip a rectangle to the original FOV bounds.

        Returns:
            (u0, u1, v0, v1) clipped to [fov_u_min..fov_u_max], [fov_v_min..fov_v_max]
        """
        u0 = int(np.clip(u_min, self.fov_u_min, self.fov_u_max))
        u1 = int(np.clip(u_max, self.fov_u_min, self.fov_u_max))
        v0 = int(np.clip(v_min, self.fov_v_min, self.fov_v_max))
        v1 = int(np.clip(v_max, self.fov_v_min, self.fov_v_max))
        return u0, u1, v0, v1

    def inventory_body_in_fov(self, inv: dict[str, Any]) -> bool:
        """Returns True if an inventory box overlaps the original FOV."""
        return bool(
            inv['u_max_unclipped'] >= self.fov_u_min
            and inv['u_min_unclipped'] <= self.fov_u_max
            and inv['v_max_unclipped'] >= self.fov_v_min
            and inv['v_min_unclipped'] <= self.fov_v_max
        )

    def clip_extfov(self, u: int, v: int) -> tuple[int, int]:
        """Clips coordinates to ensure they are within the extended FOV boundaries.

        Parameters:
            u: U coordinate to clip
            v: V coordinate to clip

        Returns:
            A tuple of (u, v) coordinates clipped to the extended FOV boundaries.
        """
        return (
            int(np.clip(u, self.extfov_u_min, self.extfov_u_max)),
            int(np.clip(v, self.extfov_v_min, self.extfov_v_max)),
        )

    def clip_rect_extfov(
        self, u_min: int, u_max: int, v_min: int, v_max: int
    ) -> tuple[int, int, int, int]:
        """Clip a rectangle to the extended FOV bounds.

        Returns:
            (u0, u1, v0, v1) clipped to [extfov_u_min..extfov_u_max], [extfov_v_min..extfov_v_max]
        """
        u0 = int(np.clip(u_min, self.extfov_u_min, self.extfov_u_max))
        u1 = int(np.clip(u_max, self.extfov_u_min, self.extfov_u_max))
        v0 = int(np.clip(v_min, self.extfov_v_min, self.extfov_v_max))
        v1 = int(np.clip(v_max, self.extfov_v_min, self.extfov_v_max))
        return u0, u1, v0, v1

    def inventory_body_in_extfov(self, inv: dict[str, Any]) -> bool:
        """Returns True if an inventory box overlaps the extended FOV."""
        return bool(
            inv['u_max_unclipped'] >= self.extfov_u_min
            and inv['u_min_unclipped'] <= self.extfov_u_max
            and inv['v_max_unclipped'] >= self.extfov_v_min
            and inv['v_min_unclipped'] <= self.extfov_v_max
        )

    @property
    def image_name(self) -> str:
        """The image file's name as the caller gave it, which is the published image name.

        It is taken from ``image_url`` rather than ``image_abspath``, whose symlinks are
        resolved: an image reached through a link with a name of its own would otherwise be
        published under its target's name.
        """
        return FCPath(self.image_url).name

    @property
    def data_shape_uv(self) -> tuple[int, int]:
        return self._data_shape_uv

    @property
    def data_shape_vu(self) -> tuple[int, int]:
        return self._data_shape_vu

    @property
    def data_shape_u(self) -> int:
        return self._data_shape_uv[0]

    @property
    def data_shape_v(self) -> int:
        return self._data_shape_uv[1]

    @property
    def fov_vu_min(self) -> tuple[int, int]:
        return self._fov_vu_min

    @property
    def fov_vu_max(self) -> tuple[int, int]:
        return self._fov_vu_max

    @property
    def fov_v_min(self) -> int:
        return self._fov_vu_min[0]

    @property
    def fov_v_max(self) -> int:
        return self._fov_vu_max[0]

    @property
    def fov_u_min(self) -> int:
        return self._fov_vu_min[1]

    @property
    def fov_u_max(self) -> int:
        return self._fov_vu_max[1]

    @property
    def extfov_margin_vu(self) -> tuple[int, int]:
        return self._extfov_margin_vu

    @property
    def extfov_margin_v(self) -> int:
        return self._extfov_margin_vu[0]

    @property
    def extfov_margin_u(self) -> int:
        return self._extfov_margin_vu[1]

    @property
    def boresight_vu(self) -> tuple[float, float]:
        """The image position of the camera's optical axis, the pivot of a fitted rotation.

        The optical axis is the +Z axis of the camera frame.  Its image position is
        what the field of view maps that direction to, ``fov.uv_from_los(+Z)``, so a
        field of view that models distortion places it with the distortion included.
        It need not be the middle of the array.

        A technique that fits a camera rotation states its offset about this point:
        a feature predicted at ``x`` is found at ``B + R (x - B + d)``, with ``B`` the
        boresight, ``R`` the fitted rotation, and ``d`` the reported offset.

        Returns:
            ``(v, u)`` in the nominal (unpadded) frame, pixel corner.
        """
        uv = np.asarray(self.fov.uv_from_los(Vector3.ZAXIS).vals, dtype=np.float64)
        return (float(uv[1]), float(uv[0]))

    @property
    def extdata(self) -> NDArrayFloatType:
        return self._extdata

    @property
    def extdata_shape_uv(self) -> tuple[int, int]:
        return self._extdata_shape_uv

    @property
    def extdata_shape_vu(self) -> tuple[int, int]:
        return self._extdata_shape_vu

    @property
    def extfov_vu_min(self) -> tuple[int, int]:
        return self._extfov_vu_min

    @property
    def extfov_vu_max(self) -> tuple[int, int]:
        return self._extfov_vu_max

    @property
    def extfov_v_min(self) -> int:
        return self._extfov_vu_min[0]

    @property
    def extfov_v_max(self) -> int:
        return self._extfov_vu_max[0]

    @property
    def extfov_u_min(self) -> int:
        return self._extfov_vu_min[1]

    @property
    def extfov_u_max(self) -> int:
        return self._extfov_vu_max[1]

    @property
    def closest_planet(self) -> str | None:
        return self._closest_planet

    def reset_all(self) -> None:
        """Reset every cached Backplane and Meshgrid to its initial state.

        Two callers want this, for unrelated reasons.

        Anything that mutates the observation -- an applied pointing offset,
        a replaced C-matrix -- has to call it, or geometry computed against
        the old attitude survives into the answer.

        Anything that has finished with the geometry can call it to give the
        memory back.  A ``Backplane`` caches every event, intercept and
        computed surface it was ever asked for, and on an extended-FOV grid
        that reaches gigabytes: on a Voyager frame with a 400-pixel margin,
        about five.  Dropping them costs only the recomputation of whatever
        is asked for next, because every one of these is a property that
        rebuilds itself on the following read.
        """

        # Standard FOV
        self._meshgrid: Meshgrid | None = None
        self._bp: Backplane | None = None

        # Extended FOV
        self._ext_meshgrid: Meshgrid | None = None
        self._ext_bp: Backplane | None = None

        # Standard FOV at four corners only
        self._corner_meshgrid: Meshgrid | None = None
        self._corner_bp: Backplane | None = None

        # Extended FOV at four corners only
        self._ext_corner_meshgrid: Meshgrid | None = None
        self._ext_corner_bp: Backplane | None = None

        # Center pixel only
        self._center_meshgrid: Meshgrid | None = None
        self._center_bp: Backplane | None = None

    @property
    def bp(self) -> Backplane:
        """Returns a Backplane for the entire original FOV, creating it if needed."""

        if self._bp is None:
            self._bp = Backplane(self, meshgrid=self.meshgrid())

        return self._bp

    @property
    def ext_bp(self) -> Backplane:
        """Create a Backplane for the entire extended FOV.

        When the extended-FOV margin is ``(0, 0)`` the extended Backplane is
        identical to :attr:`bp`, so this returns the *same* Backplane object
        rather than a copy.  Callers must not mutate the result in place
        assuming the extended and non-extended caches are independent.
        """

        if self._ext_bp is None:
            if self._extfov_margin_vu == (0, 0):
                self._ext_bp = self.bp
            else:
                # The extended-frame bounds are array bounds; the meshgrid
                # reads the geometry layer's pixel corner coordinates, so the
                # half pixel goes on here.
                ext_meshgrid = Meshgrid.for_fov(
                    self.fov,
                    origin=(
                        self.extfov_u_min + PIXEL_CENTER_TO_CORNER_PX,
                        self.extfov_v_min + PIXEL_CENTER_TO_CORNER_PX,
                    ),
                    limit=(
                        self.extfov_u_max + PIXEL_CENTER_TO_CORNER_PX,
                        self.extfov_v_max + PIXEL_CENTER_TO_CORNER_PX,
                    ),
                    swap=True,
                )
                self._ext_bp = Backplane(self, meshgrid=ext_meshgrid)

        return self._ext_bp

    @property
    def corner_bp(self) -> Backplane:
        """Create a Backplane with points only in the four corners of the original FOV."""

        if self._corner_bp is None:
            corner_meshgrid = Meshgrid.for_fov(
                self.fov,
                origin=(0, 0),
                limit=self._data_shape_uv,
                undersample=self._data_shape_uv,
                swap=True,
            )
            self._corner_bp = Backplane(self, meshgrid=corner_meshgrid)

        return self._corner_bp

    @property
    def ext_corner_bp(self) -> Backplane:
        """Create a Backplane with points only in the four corners of the extended FOV.

        As with :attr:`ext_bp`, when the extended-FOV margin is ``(0, 0)``
        this returns the *same* object as :attr:`corner_bp`; do not mutate
        it assuming the extended and non-extended caches are independent.
        """

        if self._ext_corner_bp is None:
            if self._extfov_margin_vu == (0, 0):
                self._ext_corner_bp = self.corner_bp
            else:
                ext_corner_meshgrid = Meshgrid.for_fov(
                    self.fov,
                    origin=(self.extfov_u_min, self.extfov_v_min),
                    limit=(self.extfov_u_max + 1, self.extfov_v_max + 1),
                    undersample=(self._extdata_shape_uv[0], self._extdata_shape_uv[1]),
                    swap=True,
                )
                self._ext_corner_bp = Backplane(self, meshgrid=ext_corner_meshgrid)

        return self._ext_corner_bp

    @property
    def center_bp(self) -> Backplane:
        """Create a Backplane with only a single point in the center."""

        if self._center_bp is None:
            center_meshgrid = Meshgrid.for_fov(
                self.fov,
                origin=(self._data_shape_uv[0] // 2, self._data_shape_uv[1] // 2),
                limit=(self._data_shape_uv[0] // 2, self._data_shape_uv[1] // 2),
                swap=True,
            )
            self._center_bp = Backplane(self, meshgrid=center_meshgrid)
        return self._center_bp

    def center_ra_dec(self, *, apparent: bool = True) -> tuple[float, float]:
        """Return the sky direction the frame center points at.

        Read off :attr:`center_bp`, the cached one-pixel backplane, so repeated
        calls build nothing.

        Parameters:
            apparent: True for the direction a photon appears to arrive from,
                which is what a catalog position must be compared against;
                False for the geometric direction.

        Returns:
            ``(ra, dec)`` in radians.
        """
        backplane = self.center_bp
        # The center meshgrid is one pixel, so each backplane is a (1, 1)
        # array, which float() refuses; item() is the one value it holds.
        ra = float(backplane.right_ascension(apparent=apparent).vals.item())
        dec = float(backplane.declination(apparent=apparent).vals.item())
        return ra, dec

    def extract_offset_array(
        self,
        array: NDArrayType[NPType],
        offset: tuple[float, float] | tuple[int, int] | None,
    ) -> NDArrayType[NPType]:
        """Extracts a full-size array from the given extended FOV array.

        Parameters:
            array: Array to extract the subimage from. This must be the same shape as the
                extended FOV.
            offset: Offset (dv,du) to extract the subarray at. An offset of (0,0) means
                to extract the center of the normal FOV. A positive offset means to
                extract in the negative direction of v and u.

        Returns:
            The extracted subimage, shaped like the original (unpadded) FOV. When the
            offset exceeds the extfov margin in either axis, the requested slice is
            partly outside the extfov; the in-bounds portion is copied from ``array``
            and the out-of-bounds portion is zero-filled (or ``False`` for boolean
            input). This is the right semantic for overlay / model arrays -- pixels
            outside the extfov simply have no predicted content there.
        """

        if array.shape != self.extdata_shape_vu:
            raise ValueError(
                f'array shape {array.shape} must equal extdata shape {self.extdata_shape_vu}'
            )
        if offset is None:
            offset = (0, 0)
        v_size, u_size = self.extdata_shape_vu
        v0 = self.extfov_margin_v - int(np.round(offset[0]))
        u0 = self.extfov_margin_u - int(np.round(offset[1]))
        v1 = v0 + self.data_shape_v
        u1 = u0 + self.data_shape_u
        out = np.zeros((self.data_shape_v, self.data_shape_u, *array.shape[2:]), dtype=array.dtype)
        src_v_lo = max(0, v0)
        src_u_lo = max(0, u0)
        src_v_hi = min(v_size, v1)
        src_u_hi = min(u_size, u1)
        if src_v_hi <= src_v_lo or src_u_hi <= src_u_lo:
            return out
        dst_v_lo = src_v_lo - v0
        dst_u_lo = src_u_lo - u0
        dst_v_hi = dst_v_lo + (src_v_hi - src_v_lo)
        dst_u_hi = dst_u_lo + (src_u_hi - src_u_lo)
        out[dst_v_lo:dst_v_hi, dst_u_lo:dst_u_hi] = array[src_v_lo:src_v_hi, src_u_lo:src_u_hi]
        return out

    def _ra_dec_limits(
        self, bp: Backplane, apparent: bool = True
    ) -> tuple[float, float, float, float]:
        """Find the RA and DEC limits of an observation.

        Parameters:
            bp: Backplane to use.
            apparent: Whether to compensate for aberration and light travel time.

        Returns:
            ra_min, ra_max, dec_min, dec_max (radians)
        """

        ra = bp.right_ascension(apparent=apparent)
        dec = bp.declination(apparent=apparent)

        ra_min = ra.min()
        ra_max = ra.max()
        if ra_max - ra_min > np.pi:
            # Wrap around
            ra_min = ra[np.where(ra > np.pi)].min()
            ra_max = ra[np.where(ra < np.pi)].max()

        # Declination ranges only over [-pi/2, +pi/2] and does not wrap, so
        # (unlike RA) there is no wrap-around case to handle here.
        dec_min = dec.min()
        dec_max = dec.max()

        ra_min = ra_min.vals
        ra_max = ra_max.vals
        dec_min = dec_min.vals
        dec_max = dec_max.vals

        return ra_min, ra_max, dec_min, dec_max

    def ra_dec_limits(self, apparent: bool = True) -> tuple[float, float, float, float]:
        """Finds the right ascension and declination limits of the observation using the
        standard FOV.

        Parameters:
            apparent: Whether to compensate for aberration and light travel time.

        Returns:
            A tuple containing (ra_min, ra_max, dec_min, dec_max) in radians.
        """

        return self._ra_dec_limits(self.corner_bp, apparent=apparent)

    def ra_dec_limits_ext(self, apparent: bool = True) -> tuple[float, float, float, float]:
        """Finds the right ascension and declination limits of the observation using the
        extended FOV.

        Parameters:
            apparent: Whether to compensate for aberration and light travel time.

        Returns:
            A tuple containing (ra_min, ra_max, dec_min, dec_max) in radians.
        """

        return self._ra_dec_limits(self.ext_corner_bp, apparent=apparent)

    def sun_body_distance(self, body: str) -> float:
        """Computes the distance from the Sun to the specified celestial body in
        kilometers.

        Parameters:
            body: Name of the celestial body.

        Returns:
            Distance in kilometers from the Sun to the specified body.
        """

        target_sun_path = oops.path.Path.as_waypoint(body.upper()).wrt('SUN')
        sun_event = target_sun_path.event_at_time(self.midtime)
        return cast(float, sun_event.pos.norm().vals)

    def body_distance(self, body: str) -> float:
        """Computes the distance from the spacecraft to the specified celestial body.

        Parameters:
            body: Name of the celestial body.

        Returns:
            Distance in kilometers from the spacecraft to the specified body.
        """

        return cast(float, self.center_bp.center_distance(body).vals)
