"""The stage interface of the render pipeline.

A render is a fixed-order sequence of stages, each a callable matching the
:class:`Stage` protocol, mutating a :class:`SimFrame` in place.  The order
(scene radiance, optics, downsample, detector, telemetry) is physical: light
is composed, passes through the camera optics, lands on the detector grid,
is read out, and is then transmitted.

A stage receives only the frame and the scene.  Each stage derives every random stream
it needs by name with :func:`~spindoctor.sim.seeds.derive_effect_seed`, from the scene's
single ``random_seed`` and a name that begins with the stage the effect belongs to: the
detector stage's shot and read noise draw from the stream ``detector``, its hot pixels
from ``detector/hot_pixels``, the radiance stage's background stars from
``scene_radiance/background_stars``, and so on.  The downsample stage draws nothing.  A
stream may in turn seed its own named sub-streams: ``scene_radiance/craters`` seeds one
``body:<index>:<name>`` stream for each body, which seeds that body's ``relief``,
``albedo``, and ``pose_scatter`` streams and one ``crater:<k>`` stream for each crater.
A scene may also set ``noise_seed``.  The detector's per-frame streams then derive from
it in place of ``random_seed``, under the same names, so the same scene and camera are
read out with a new draw of the noise.

The derivation is a stable digest, so a stream's seed is the same in every process and
on every run.  A stream's seed is computed from nothing but its name and the seed it is
derived from, so one stage's realization is the same whichever other stages are
enabled, and adding a stream never reseeds the others.  A stream name is part of the
noise realization of every scene that uses it.  Renaming one reseeds those scenes and
moves their committed renders, so a stream name must never change.

Before the first stage runs, the render resolves its settings once
(:func:`~spindoctor.sim.render.settings.resolve_render_settings`) and carries them on the
frame, and every stage reads its settings from there.  A scene with an active
whole-scene PSF renders its radiance, by default, on an oversampled grid (``oversample``
> 1) so the convolution resolves sub-detector-pixel edge structure; the box downsample
after optics returns the image and the pixel-space truth metadata to the detector grid.
A scene with no PSF renders at ``oversample`` 1 by default, where the downsample is a
no-op.  A scene's explicit ``oversample`` overrides either default, and a preview render
always uses 1.

The ``signal`` plane carries normalized intensive scene units through the optics
stage, where 1 is a white disc lit face-on and a bright law, spot, or haze can carry it
above 1; the detector stage converts it to electrons through the
exposure and digitizes it to DN in place (the electron unit chain).  The
``point_e`` plane carries the detector-native point sources (stars): electrons
for a CCD, added into the electron image after the signal conversion and before
Poisson so they never pass through the intensive scale; DN for the Voyager
vidicon (which has no electron domain), added onto the converted signal before
the DN-domain noise.  Both planes share every optical transform (PSF, smear,
distortion, ghosts), so a star's shape tracks the limb and ring-edge profiles.

A camera's optics spread light from just outside its field of view into the pixels at
its edge, and spread the light at the edge outward.  The planes therefore cover more
than the frame: a margin on every side, as wide as the optics stage reaches (see
:func:`~spindoctor.sim.render.optics.stage.optics_margin_px`).  The radiance stage
draws the scene across the margin as well as the frame, the optics stage spreads light
across both, and the downsample stage cuts the frame out before it averages.  A scene
whose optics spread no light has no margin.  The truth metadata describes the frame
alone: the radiance stage cuts its per-pixel arrays to the frame and states every
position in frame pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import numpy as np

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.render.raw_grid import RawGridMap, integrate_to_raw, raw_grid_map
from spindoctor.sim.shared.ring import RingOrbit
from spindoctor.support.types import NDArrayFloatType

# The settings module imports the stages that import this one, so the record's type is
# named for the type checker alone.
if TYPE_CHECKING:
    from spindoctor.sim.render.settings import RenderSettings
    from spindoctor.sim.scene.truth import Scene

__all__ = [
    'RadianceLayers',
    'RenderGrid',
    'SimFrame',
    'Stage',
    'crop_to_frame',
    'downsample_to_detector',
    'new_sim_frame',
]

# A length converted by the grid: a scalar or a whole array of lengths.
_Length = TypeVar('_Length', float, NDArrayFloatType)


@dataclass(frozen=True)
class RenderGrid:
    """The grid on which a render draws its radiance, and the conversions to and from it.

    A scene states its lengths and positions in detector pixels.  A render draws on a
    grid ``factor`` times finer than the detector along each axis (see
    :func:`~spindoctor.sim.render.settings.resolve_render_settings`), and the downsample
    stage averages each ``factor`` by ``factor`` block back into one detector pixel.
    Every scene length reaches a renderer through :meth:`to_render`, and every
    pixel-space truth value returns to the detector through :meth:`to_detector`, so a
    renderer works in render pixels and does not read the factor to scale a length.

    Positions are pixel corner coordinates on both grids, measured from the grid's own
    corner, so a position converts by the same multiply as a length: uv 0 is the corner
    on either grid, and detector pixel ``(v, u)`` covers render pixels ``v * factor`` up
    to ``(v + 1) * factor`` along each axis.  A pixel centric position is half a pixel
    from the corner on its own grid, so it converts through :meth:`to_render_centric`.

    Parameters:
        detector_shape: The frame's rows and columns in detector pixels.
        factor: How many render pixels span one detector pixel along each axis.
    """

    detector_shape: tuple[int, int]
    factor: int = 1

    @property
    def shape(self) -> tuple[int, int]:
        """The frame's rows and columns on the render grid."""
        return self.detector_shape[0] * self.factor, self.detector_shape[1] * self.factor

    @property
    def block_size(self) -> int:
        """How many render pixels make up one detector pixel.

        A point source deposits its flux times this count, so the downsample's mean
        over each block conserves the source's detector-grid sum.
        """
        return self.factor * self.factor

    def to_render(self, length: _Length) -> _Length:
        """Convert a length, or a corner-coordinate position, to render pixels.

        Parameters:
            length: A length or position in detector pixels.

        Returns:
            The same length in render pixels.
        """
        return length * self.factor

    def to_render_orbit(self, orbit: RingOrbit) -> RingOrbit:
        """Convert a ring orbit in detector pixels to render pixels.

        Radii and radial amplitudes scale by the grid factor; angles, rates, and the
        edge-wave damping do not.

        Parameters:
            orbit: The orbit with its radial quantities in detector pixels.

        Returns:
            The same orbit with its radial quantities in render pixels.
        """
        return orbit.scaled(float(self.factor))

    def to_render_count(self, count: int) -> int:
        """Convert a whole number of detector pixels to whole render pixels.

        Parameters:
            count: A whole number of detector pixels.

        Returns:
            The same span in render pixels.
        """
        return int(count) * self.factor

    def to_render_point(self, v: float, u: float) -> tuple[float, float]:
        """Convert a corner-coordinate position to the render grid.

        Parameters:
            v: The position's v coordinate in detector pixels.
            u: The position's u coordinate in detector pixels.

        Returns:
            The position ``(v, u)`` in render pixels.
        """
        return self.to_render(v), self.to_render(u)

    def to_render_centric(self, position: float) -> float:
        """Convert a pixel centric coordinate to a pixel centric render coordinate.

        The center of detector pixel 0 is the center of its block of render pixels,
        ``(factor - 1) / 2`` render pixels past the center of render pixel 0.

        Parameters:
            position: A pixel centric coordinate in detector pixels.

        Returns:
            The same point as a pixel centric coordinate in render pixels.
        """
        return position * self.factor + (self.factor - 1) / 2.0

    def to_detector_centric(self, position: float) -> float:
        """Convert a pixel centric render coordinate to a pixel centric detector coordinate.

        The inverse of :meth:`to_render_centric`.

        Parameters:
            position: A pixel centric coordinate in render pixels.

        Returns:
            The same point as a pixel centric coordinate in detector pixels.
        """
        return (position - (self.factor - 1) / 2.0) / self.factor

    def to_detector(self, length: _Length) -> _Length:
        """Convert a render-pixel length, or corner-coordinate position, to the detector.

        Parameters:
            length: A length or position in render pixels.

        Returns:
            The same length in detector pixels.
        """
        return length / self.factor

    def to_detector_count(self, count: int) -> int:
        """Convert a whole number of render pixels to whole detector pixels.

        Parameters:
            count: A whole number of render pixels, a multiple of the factor.

        Returns:
            The same span in detector pixels.
        """
        return int(count) // self.factor

    def on_detector(self) -> RenderGrid:
        """The detector grid of the same frame, a grid with factor 1."""
        return replace(self, factor=1)


@dataclass(frozen=True)
class RadianceLayers:
    """The radiance of each class of object by itself, for differential smear.

    Each layer is drawn with the composite's geometry and depth order, so the layers
    carry the composite's occlusion.  The body and ring layers sum to the composite
    signal plane, and the star layer equals the composite point-source plane.

    Parameters:
        stars: The catalog stars and the background sky, in the point-source plane's
            units (electrons for a CCD, DN for the vidicon).
        bodies: The bodies' light and their halos' glow, in the signal plane's units.
        rings: The ring system's light, in the signal plane's units.
    """

    stars: NDArrayFloatType
    bodies: NDArrayFloatType
    rings: NDArrayFloatType


@dataclass
class SimFrame:
    """The mutable image state threaded through the rendering stages.

    Parameters:
        signal: The render grid's float64 image of intensive scene signal
            (I/F-like normalized units): bodies, rings, and diffuse
            backgrounds.  The detector stage converts it to DN in place.
        point_e: The render grid's float64 image of detector-native point
            sources (stars), kept separate because one array cannot carry two
            unit systems through the detector stage's signal-to-electron
            conversion.  Electrons for a CCD, DN for the vidicon (see the module
            docstring); zeroed on a scene with no stars.
        settings: What the render does, resolved once before the first stage runs.
        scene: The typed scene being rendered, which the stages read.
        grid: The grid the planes are on: the settings' grid until the downsample stage
            returns the planes to the detector grid and replaces it with
            :meth:`RenderGrid.on_detector`.
        truth: Feature truth accumulated by the radiance stage (the rendered
            star records, body masks, inventory, and z-order maps).  This is
            renderer output metadata; none of it crosses the information
            boundary to the navigator side.  The per-pixel arrays and the
            inventory are carried on the render grid and returned to the detector
            grid by the downsample stage.
        margin: How many render-grid pixels the planes extend past the frame on each
            side, a whole number of detector pixels (see the module docstring).  The
            frame's first pixel is plane pixel ``(margin, margin)``.  The downsample
            stage cuts the frame out and sets it to 0.
        layers: The radiance of each class of object by itself, on the planes' grid.
            The radiance stage fills it when the settings call for differential smear
            (:attr:`~spindoctor.sim.render.settings.RenderSettings.differential_smear`),
            and the optics stage's smear consumes it and sets it back to None.
        raw_grid: The map of a camera whose full frame the downsample stage carried to the
            camera's raw grid, or None.  While it is set the planes are on the raw grid and
            the telemetry stage resamples them back to the detector grid.
    """

    signal: NDArrayFloatType
    point_e: NDArrayFloatType
    settings: RenderSettings
    scene: Scene
    grid: RenderGrid
    truth: dict[str, Any] = field(default_factory=dict)
    margin: int = 0
    layers: RadianceLayers | None = None
    raw_grid: RawGridMap | None = None

    @property
    def frame_shape(self) -> tuple[int, int]:
        """The frame's rows and columns on the render grid, without the margin."""
        size_v, size_u = self.signal.shape
        return size_v - 2 * self.margin, size_u - 2 * self.margin

    @property
    def frame_box(self) -> tuple[slice, slice]:
        """The rows and columns of the planes that hold the frame."""
        size_v, size_u = self.frame_shape
        return (
            slice(self.margin, self.margin + size_v),
            slice(self.margin, self.margin + size_u),
        )


class Stage(Protocol):
    """One rendering stage: a transform that mutates a :class:`SimFrame` in place.

    A stage seeds its own random streams by name from the scene seed (see the module
    docstring).

    Parameters:
        frame: The frame to mutate.  A stage reads the frame's typed scene, and a stage
            whose scene block is absent is disabled and contributes nothing.
    """

    def __call__(self, frame: SimFrame) -> None: ...


def new_sim_frame(*, settings: RenderSettings, scene: Scene) -> SimFrame:
    """Allocate a zeroed :class:`SimFrame` for a scene.

    The planes are on the settings' render grid and extend past the frame by the
    settings' margin.

    Parameters:
        settings: The render's settings.
        scene: The typed scene being rendered.

    Returns:
        A frame with zeroed ``signal`` and ``point_e`` planes.
    """
    grid = settings.grid
    margin = grid.to_render_count(settings.margin_px)
    render_v, render_u = grid.shape
    shape = (render_v + 2 * margin, render_u + 2 * margin)
    return SimFrame(
        signal=np.zeros(shape, dtype=np.float64),
        point_e=np.zeros(shape, dtype=np.float64),
        settings=settings,
        scene=scene,
        grid=grid,
        margin=margin,
    )


def crop_to_frame(frame: SimFrame) -> None:
    """Cut the frame out of the planes, dropping the margin, in place.

    A frame without a margin is left as it is.

    Parameters:
        frame: The frame whose planes are cut.
    """
    if frame.margin == 0:
        return
    box = frame.frame_box
    frame.signal = np.ascontiguousarray(frame.signal[box])
    frame.point_e = np.ascontiguousarray(frame.point_e[box])
    frame.margin = 0


# Truth-metadata keys carrying a per-pixel array on the render grid.  The
# masks classify pixels, so they are reduced by how much of each detector
# pixel they cover rather than averaged (an averaged bool has no meaning).
_TRUTH_MASK_KEYS: tuple[str, ...] = ('body_masks', 'ring_masks')
# Truth-metadata inventory-bbox fields in pixel units (converted back by the grid);
# the 'range' entry is a physical distance and is left unscaled.
_INVENTORY_PIXEL_KEYS: tuple[str, ...] = (
    'v_min_unclipped',
    'v_max_unclipped',
    'u_min_unclipped',
    'u_max_unclipped',
    'v_pixel_size',
    'u_pixel_size',
)


def _covering_mask(mask: Any, factor: int) -> Any:
    """Reduce a boolean render-grid mask to the detector grid by coverage.

    A detector pixel is true when at least half of the ``factor * factor`` subsamples of
    its block are true.  The count is compared as whole subsamples, so a block
    covered exactly half is true at every ``factor``.  The rule is symmetric about
    the block, which is what keeps a reduced mask registered with the
    box-averaged image it describes: no subsample is preferred over the one
    mirroring it, so a straight edge sweeping across a block turns the pixel on
    as it passes the block's middle rather than a fixed fraction of a pixel to
    one side of it.

    Parameters:
        mask: A ``(V*factor, U*factor)`` boolean array on the render grid.
        factor: The oversampling factor.

    Returns:
        The ``(V, U)`` detector-grid boolean array.
    """
    size_v = mask.shape[0] // factor
    size_u = mask.shape[1] // factor
    counts = np.count_nonzero(mask.reshape(size_v, factor, size_u, factor), axis=(1, 3))
    return 2 * counts >= factor * factor


def _covering_index_map(index_map: Any, factor: int) -> Any:
    """Reduce the body index map to the detector grid by coverage.

    Each detector pixel takes the body covering the most subsamples of its
    block.  The labels run from 1 upward in near-to-far order with 0 for no
    body, so a tie between two bodies goes to the nearer one, and the no-body
    label wins only where it strictly covers more of the block than any single
    body does.  A block one body covers exactly half therefore comes out as that
    body, which is the answer :func:`_covering_mask` gives the same block.

    That agreement does not extend to every block, because the two answer
    different questions: this one asks which body covers the most of a block,
    and :func:`_covering_mask` asks whether one named body covers half of it.
    Where several bodies share a block and none reaches half, the block still
    has a most-covering body while every one of their masks is false.  Nor are
    the two the same quantity before either is reduced: a mask is a body's whole
    silhouette, while the index map holds only the nearest body at each
    subsample, so they already differ wherever one body hides another.  Read the
    index map for which body a detector pixel shows and a mask for how far one
    body reaches; a caller wanting them to mean the same thing wants the index
    map twice.

    Parameters:
        index_map: A ``(V*factor, U*factor)`` integer array on the render grid.
        factor: The oversampling factor.

    Returns:
        The ``(V, U)`` detector-grid integer array.
    """
    size_v = index_map.shape[0] // factor
    size_u = index_map.shape[1] // factor
    dtype = index_map.dtype
    best_count = np.zeros((size_v, size_u), dtype=np.int64)
    best_label = np.zeros((size_v, size_u), dtype=dtype)
    covered = np.zeros((size_v, size_u), dtype=np.int64)
    # The labels are small non-negative integers, so counting them finds the ones
    # present, in ascending order, without sorting the whole map.
    present = np.flatnonzero(np.bincount(index_map.ravel()))
    for label in (int(value) for value in present if int(value) != 0):
        counts = np.count_nonzero(
            (index_map == label).reshape(size_v, factor, size_u, factor), axis=(1, 3)
        )
        covered += counts
        wins = counts > best_count
        best_count = np.where(wins, counts, best_count)
        best_label = np.where(wins, np.asarray(label, dtype=dtype), best_label)
    empty = factor * factor - covered
    return np.where(empty > best_count, np.asarray(0, dtype=dtype), best_label)


def _frame_raw_grid(frame: SimFrame) -> RawGridMap | None:
    """The raw-grid map of a frame the downsample stage carries to the camera's raw grid.

    A camera whose vidicon chain states a raw grid has a full frame carried there: a scene
    whose frame is not the camera's native product frame (a subframe) has no place on the
    camera's raw grid and is drawn on its own grid.

    Parameters:
        frame: The frame about to be downsampled.

    Returns:
        The camera's map, or None for a frame drawn on its own grid.
    """
    entry = instrument_entry(frame.scene.instrument)
    vidicon = entry.detector.vidicon
    if vidicon is None or vidicon.raw_grid is None:
        return None
    native = entry.native_frame_size_px
    if (frame.scene.size_v, frame.scene.size_u) != (native, native):
        return None
    return raw_grid_map(vidicon.raw_grid.positions, vidicon.raw_grid.size_px, native)


def downsample_to_detector(frame: SimFrame) -> None:
    """Cut the frame out of the planes, then box-downsample it to the detector grid.

    The margin the planes carry past the frame (see :class:`SimFrame`) is dropped
    first, so only the frame reaches the detector.  The box filter is a mean over
    the ``factor**2`` subsamples, so the intensive ``signal`` passes through unchanged
    in level.  The pixel-space truth
    metadata (body/ring masks, the body index map, inventory bounding boxes,
    and star hit-test records) is returned to the detector grid alongside the
    image: classifying arrays are reduced by coverage (see
    :func:`_covering_mask` and :func:`_covering_index_map`), and pixel-unit
    scalars convert through :meth:`RenderGrid.to_detector`.  On a grid with factor 1
    the downsample only cuts the frame out.

    A frame that the camera's vidicon chain draws on its raw grid (see
    :mod:`spindoctor.sim.render.raw_grid`) is carried there instead: each raw pixel takes
    the mean of the planes over its footprint, the planes are then on the raw grid, and the
    frame records the map for the telemetry stage, which resamples it to the detector grid.

    Parameters:
        frame: The frame to downsample in place.
    """
    grid = frame.grid
    factor = grid.factor
    rmap = _frame_raw_grid(frame)
    if rmap is not None:
        box = frame.frame_box
        frame.signal, frame.point_e = integrate_to_raw(
            frame.signal[box], frame.point_e[box], rmap, factor=factor
        )
        frame.margin = 0
        frame.raw_grid = rmap
        frame.grid = grid.on_detector()
        if factor != 1:
            _downsample_truth(frame.truth, grid)
        return
    if factor == 1:
        crop_to_frame(frame)
        return
    # The frame is averaged straight from the planes: a view of the frame's rows and
    # columns reshapes into blocks without a copy, and its mean sums each block in
    # the order a copied frame's would, so the result is the same to the last bit.
    box = frame.frame_box
    size_v = frame.frame_shape[0] // factor
    size_u = frame.frame_shape[1] // factor
    frame.signal = frame.signal[box].reshape(size_v, factor, size_u, factor).mean(axis=(1, 3))
    # The point-source plane carries extensive electron weights scaled by
    # factor**2 at deposition, so the mean conserves the per-star electron sum.
    frame.point_e = frame.point_e[box].reshape(size_v, factor, size_u, factor).mean(axis=(1, 3))
    frame.margin = 0
    frame.grid = grid.on_detector()
    _downsample_truth(frame.truth, grid)


def _downsample_truth(truth: dict[str, Any], grid: RenderGrid) -> None:
    """Return the render-grid truth metadata to the detector grid in place.

    The per-pixel arrays are reduced by coverage, and the inventory's pixel-unit
    fields convert through the grid.  The star records and the star hit-test entries
    are stated in detector pixels by the star renderer itself.
    """
    factor = grid.factor
    index_map = truth.get('body_index_map')
    if index_map is not None:
        truth['body_index_map'] = _covering_index_map(index_map, factor)
    # The body masks and the body mask map hold the same arrays, so each array is
    # reduced once; a repeat gets a copy, which keeps the entries independent.
    # The cache holds each source array too, so no id is reused while it is read.
    reduced: dict[int, tuple[Any, Any]] = {}

    def _reduce(mask: Any) -> Any:
        """The mask reduced to the detector grid, computed once per source array."""
        if id(mask) in reduced:
            return reduced[id(mask)][1].copy()
        reduced[id(mask)] = (mask, _covering_mask(mask, factor))
        return reduced[id(mask)][1]

    for key in _TRUTH_MASK_KEYS:
        masks = truth.get(key)
        if masks is not None:
            truth[key] = [_reduce(mask) for mask in masks]
    mask_map = truth.get('body_mask_map')
    if isinstance(mask_map, dict):
        truth['body_mask_map'] = {name: _reduce(mask) for name, mask in mask_map.items()}
    inventory = truth.get('inventory')
    if isinstance(inventory, dict):
        for item in inventory.values():
            for key in _INVENTORY_PIXEL_KEYS:
                if key in item:
                    item[key] = grid.to_detector(item[key])
