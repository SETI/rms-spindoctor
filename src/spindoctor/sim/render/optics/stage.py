"""Image-side optics stage: what the camera's optical path does to the scene.

The optics stage runs on the radiance image on the render grid, in a fixed internal
order chosen to mirror image formation:

1. **Smear** averages the scene radiance over the exposure along the pointing
   drift (whole-scene, or per object class for differential smear).  It runs
   first, while the per-class layers are still separable, so the optics below
   form the image of the time-averaged radiance.  The drift is the scene's
   motion, so a planted camera roll turns it with the scene.
2. **Distortion** warps the geometric image: the residual field-position error
   the navigator does not correct maps where each point of the scene lands.  A
   simulated twin of a real frame is warped here through the real camera model as
   well, in the same resampling (see :mod:`~spindoctor.sim.render.optics.distortion`).
3. **PSF** blurs the mapped image by the aperture's core-plus-wing kernel; the
   limb, ring-edge, and star profiles all inherit it.
4. **Ghosts** add displaced, defocused, low-amplitude copies of the formed
   focal-plane image (internal reflections).
5. **Stray light** adds the smooth scattered-light background last.

The distortion, the PSF, the ghosts, and the radial stray-light bump belong to the
camera, so a planted roll leaves them where the scene puts them on the detector.  A
linear stray-light ramp rises toward a bright source beyond the field of view, and a
roll turns that source's direction on the detector, so the ramp turns with the roll
about the frame center (see :func:`apply_stray_light`).  A simulated twin renders without
its planted offset and roll, which its camera map applies, so its ramp is read through
the camera map (:class:`DrawingPositions`): it turns with the planted roll as an ordinary
scene's does, and the real camera's distortion bends it as it bends the scene.

A stage whose scene block is absent contributes nothing.  Only the distortion
non-radial field draws randomness, from its own stream ``optics/distortion``
derived from the scene seed.

The first four steps move light sideways, so a pixel at the frame edge receives light
from beyond it.  They run on planes that extend past the frame by a margin as wide as
the four reach together (:func:`optics_margin_px`), which the radiance stage fills with
the scene beyond the frame edge.  Each step treats the planes as dark beyond the margin,
because the frame does not receive any light from there.  Stray light is defined over the
frame.  No later step spreads it, so it is added to the frame alone.  A frame drawn on
the camera's raw grid is the exception.  Its raw pixels read the planes over footprints
that reach past the frame (:attr:`~spindoctor.sim.render.raw_grid.RawGridMap.reach_px`),
so the field also covers that reach and continues the frame's own field there.
"""

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.interpolate import RectBivariateSpline

from spindoctor.sim.render.optics.distortion import (
    CameraMap,
    apply_distortion,
    distortion_reach_px,
)
from spindoctor.sim.render.optics.ghosts import apply_ghosts, ghost_reach_px
from spindoctor.sim.render.optics.psf import apply_psf
from spindoctor.sim.render.optics.smear import apply_smear, smear_reach_px
from spindoctor.sim.render.raw_grid import scene_raw_grid
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_optics import Optics, OpticsDistortion
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'DrawingPositions',
    'apply_optics',
    'apply_stray_light',
    'optics_margin_px',
    'twin_drawing_positions',
]

# A twin's drawing positions are computed through its camera map on a lattice this many
# detector pixels apart and interpolated between.  On a Galileo SSI and a Voyager ISS
# twin, the bicubic spline over this lattice lies within 1.2e-8 pixels of the map.
_DRAWING_LATTICE_DETECTOR_PX = 16


def optics_margin_px(
    optics: Optics | None,
    *,
    roll_deg: float,
    random_seed: int,
    psf_truncation_px: int | None,
    distortion: OpticsDistortion | None,
    grid: RenderGrid,
    camera_map: CameraMap | None = None,
) -> int:
    """How far past the frame the optics stage reads light, in detector pixels.

    Smear, distortion, the PSF, and ghosts each move light by up to a fixed reach,
    and they run one after another, so light reaches a frame pixel from as far away
    as the sum of their reaches.  The sum is rounded up to whole detector pixels.  A
    scene whose optics move no light gets 0, and its render is unchanged by the
    margin.

    The PSF reaches its kernel's half-width, the instrument's ``truncation_px``.  A
    smear reaches half its drift, turned by any planted roll, rounded up to a whole
    pixel.  A ghost reaches its offset, rounded up, plus four sigmas of its
    defocus blur.  The distortion reaches its largest displacement over the frame
    widened by the other three reaches, which holds every pixel the stages after it
    read, plus the two pixels its cubic spline reads.  Its spline also responds to
    the plane's edge, so the distortion adds 27 render-grid pixels, across which that
    response falls below 4e-16.  A simulated twin's camera map is part of the
    distortion's warp, so its displacement, a planted pointing offset included, adds to
    the distortion's reach.

    Parameters:
        optics: The scene's typed ``optics`` block, or None when it has none.
        roll_deg: The planted camera roll, in degrees.
        random_seed: The scene's ``random_seed``.
        psf_truncation_px: The PSF kernel's half-width in detector pixels, or None
            when the render applies no PSF.
        distortion: The resolved distortion block the render applies, or None.
        grid: The render grid, which carries the frame's detector size.
        camera_map: A simulated twin's camera map, or None.

    Returns:
        The margin, in detector pixels.
    """
    reach = 0
    smear = optics.smear if optics is not None else None
    if smear:
        reach += smear_reach_px(smear, grid=grid, roll_deg=roll_deg)
    if psf_truncation_px is not None:
        reach += grid.to_render_count(psf_truncation_px)
    ghosts = optics.ghosts if optics is not None else None
    if ghosts:
        reach += ghost_reach_px(ghosts, grid=grid)
    if distortion is not None or camera_map is not None:
        reach += distortion_reach_px(
            distortion,
            random_seed,
            margin=reach,
            grid=grid,
            camera_map=camera_map,
        )
    return math.ceil(grid.to_detector(reach))


@dataclass(frozen=True)
class DrawingPositions:
    """Where each frame pixel of a simulated twin looks in the scene's drawing.

    The positions are pixel centric on the render grid, as the signal plane is.

    Parameters:
        v: Each frame pixel's drawing row, in the frame's render-grid shape.
        u: Each frame pixel's drawing column, the same shape.
        center_v: The frame center's drawing row.
        center_u: The frame center's drawing column.
    """

    v: NDArrayFloatType
    u: NDArrayFloatType
    center_v: float
    center_u: float


def twin_drawing_positions(
    camera_map: CameraMap, frame_shape: tuple[int, int], *, factor: int, origin: int = 0
) -> DrawingPositions:
    """The drawing position of each frame pixel of a twin, through its camera map.

    The map is evaluated on a lattice of render-grid pixels every
    ``_DRAWING_LATTICE_DETECTOR_PX`` detector pixels, with the last row and column, and
    a bicubic spline carries it to every pixel.  The frame center is mapped directly.
    The positions cover the frame and ``origin`` render pixels past it on each side, the
    lattice running over all of them.

    Parameters:
        camera_map: The twin's camera map, from detector to drawing position, both in
            pixel corner coordinates.
        frame_shape: The frame's rows and columns on the render grid.
        factor: How many render pixels span one detector pixel along each axis.
        origin: How many render pixels the positions extend past the frame on each side.

    Returns:
        The positions, pixel centric on the render grid, with the frame's first pixel
        at row and column ``origin`` of each array.
    """
    half = PIXEL_CENTER_TO_CORNER_PX
    step = _DRAWING_LATTICE_DETECTOR_PX * factor
    axes = [
        np.unique(np.append(np.arange(-origin, size + origin, step), size - 1 + origin)).astype(
            np.float64
        )
        for size in frame_shape
    ]
    lattice_v, lattice_u = np.meshgrid(axes[0], axes[1], indexing='ij')
    flat_v, flat_u = camera_map((lattice_v + half) / factor, (lattice_u + half) / factor)
    rows = np.arange(-origin, frame_shape[0] + origin, dtype=np.float64)
    cols = np.arange(-origin, frame_shape[1] + origin, dtype=np.float64)
    degree = [min(3, len(axis) - 1) for axis in axes]
    positions = [
        RectBivariateSpline(
            axes[0], axes[1], np.asarray(flat) * factor - half, kx=degree[0], ky=degree[1]
        )(rows, cols)
        for flat in (flat_v, flat_u)
    ]
    center_v, center_u = camera_map(
        np.array([frame_shape[0] / (2.0 * factor)]), np.array([frame_shape[1] / (2.0 * factor)])
    )
    return DrawingPositions(
        v=positions[0],
        u=positions[1],
        center_v=float(center_v[0]) * factor - half,
        center_u=float(center_u[0]) * factor - half,
    )


def apply_stray_light(
    img: NDArrayFloatType,
    *,
    amplitude: float,
    direction_deg: float = 0.0,
    model: str = 'linear',
    center_v: float | None = None,
    center_u: float | None = None,
    roll_deg: float = 0.0,
    drawing: DrawingPositions | None = None,
    origin: int = 0,
) -> None:
    """Add a smooth low-frequency stray-light field to the signal in place.

    Scattered light raises a slowly-varying background across the frame; the
    navigator's BANDPASS_DOG source-image filter is meant to remove it.  The
    field is additive, so it brightens dark sky as well as lit features (a
    multiplicative field would leave the dark sky -- where the gradient most
    needs suppressing -- untouched).  It is applied to the noise-free signal
    before the detector stage.

    A linear ramp rises toward a bright source beyond the field of view, so a
    planted camera roll turns it: the rolled ramp is the unrolled one turned about
    the frame center, with the same slope and the same value there.  Where the
    turned frame reaches past the span the unrolled ramp was scaled to, the field
    continues the same line, below zero clipped to zero, since light is never
    negative, and above ``amplitude`` left as it is.  The radial bump is centered
    by the camera's optics, so a roll leaves it alone.

    A simulated twin's ramp is read at each pixel's drawing position, measured from the
    frame center's, with the unrolled ramp's value at the frame center: the ramp is the
    drawing's, turned and bent as the camera map turns and bends the scene, and a
    planted offset, which moves the whole drawing, leaves it where it is, as on an
    ordinary scene.  It is clipped as a rolled ramp is.

    ``img`` may carry ``origin`` pixels past the frame on each side, as the planes of a
    frame drawn on the camera's raw grid do, since the raw pixels' footprints reach past
    the frame.  The field is the frame's: its span, center, and value at the frame center are
    the frame's own.  It continues across the extra pixels by the same rule, and a
    negative value there is set to zero.  The frame's pixels are therefore the same
    whatever ``origin`` is.

    Parameters:
        img: Normalized signal image, modified in place, holding the frame and ``origin``
            pixels past it on each side.
        amplitude: Peak stray-light level added, in normalized signal units.
        direction_deg: Ramp direction for the 'linear' model, in degrees.
        model: 'linear' (a ramp spanning [0, amplitude] over the unrolled frame)
            or 'radial' (a bump of height amplitude fading to 0 at the farthest
            corner).
        center_v: Bump center v for 'radial'; frame center when None.
        center_u: Bump center u for 'radial'; frame center when None.
        roll_deg: The planted camera roll in degrees, from ``+v`` toward ``+u``;
            it turns the 'linear' ramp only.
        drawing: A simulated twin's drawing positions of the pixels of ``img``, at which
            the 'linear' ramp is read, or None for an ordinary scene.
        origin: How many pixels ``img`` extends past the frame on each side.  The centers
            and the frame center are measured from the frame's first pixel.

    Raises:
        ValueError: If ``model`` is not 'linear' or 'radial'.
    """
    if amplitude <= 0.0:
        return
    size_v, size_u = (n - 2 * origin for n in img.shape)
    vv, uu = np.mgrid[-origin : size_v + origin, -origin : size_u + origin]
    vv = vv.astype(np.float64)
    uu = uu.astype(np.float64)
    frame = (slice(origin, origin + size_v), slice(origin, origin + size_u))
    if model == 'linear':
        theta = np.radians(direction_deg)
        proj = np.cos(theta) * vv + np.sin(theta) * uu
        low = float(proj[frame].min())
        proj -= low
        span = float(proj[frame].max())
        if span <= 0.0:
            field = np.zeros_like(proj)
        elif drawing is not None:
            center = np.cos(theta) * (size_v - 1) / 2.0 + np.sin(theta) * (size_u - 1) / 2.0
            read = (
                np.cos(theta) * (drawing.v - drawing.center_v)
                + np.sin(theta) * (drawing.u - drawing.center_u)
                + (center - low)
            )
            field = amplitude * np.maximum(read, 0.0) / span
        elif roll_deg == 0.0:
            field = amplitude * (np.maximum(proj, 0.0) / span)
        else:
            turned = _turned_ramp(theta, (vv, uu), (size_v, size_u), roll_deg=roll_deg, low=low)
            field = amplitude * np.maximum(turned, 0.0) / span
    elif model == 'radial':
        # ``vv`` / ``uu`` are pixel-centric, so the frame's center is
        # ``(size - 1) / 2`` and its outer corners sit half a pixel outside the
        # first and last sample.
        half = PIXEL_CENTER_TO_CORNER_PX
        cv = (size_v - 1) / 2.0 if center_v is None else float(center_v)
        cu = (size_u - 1) / 2.0 if center_u is None else float(center_u)
        radius = np.sqrt((vv - cv) ** 2 + (uu - cu) ** 2)
        v_lo, v_hi = -half, size_v - half
        u_lo, u_hi = -half, size_u - half
        corners = [(v_lo, u_lo), (v_lo, u_hi), (v_hi, u_lo), (v_hi, u_hi)]
        r_max = max(float(stable_hypot(cv - c[0], cu - c[1])) for c in corners)
        if r_max <= 0.0:
            return
        field = amplitude * np.clip(1.0 - radius / r_max, 0.0, 1.0)
    else:
        raise ValueError(f"stray_light model must be 'linear' or 'radial'; got {model!r}")
    img += field


def _turned_ramp(
    theta: float,
    grid: tuple[NDArrayFloatType, NDArrayFloatType],
    frame_shape: tuple[int, int],
    *,
    roll_deg: float,
    low: float,
) -> NDArrayFloatType:
    """The unrolled ramp's projection, less its frame minimum, turned by the roll.

    The unrolled projection at a pixel ``p`` is ``d . p - low`` for the direction
    ``d`` at ``theta``.  The rolled frame shows at ``p`` what the unrolled frame shows
    at ``p`` turned back by the roll about the frame center ``c``, which is
    ``(R d) . (p - c) + d . c - low``: the direction turned by the roll, and the value
    at the frame center kept.

    Parameters:
        theta: The unrolled ramp direction in radians, from ``+v`` toward ``+u``.
        grid: The pixel centric v and u coordinate of each pixel, from the frame's first
            pixel.
        frame_shape: The frame's rows and columns.
        roll_deg: The roll in degrees, from ``+v`` toward ``+u``.
        low: The unrolled projection's minimum over the frame.

    Returns:
        The turned projection, in the unrolled projection's units.
    """
    vv, uu = grid
    # The frame center, ``size / 2`` in pixel corner coordinates, written pixel
    # centric as the grid is.
    center_v = (frame_shape[0] - 1) / 2.0
    center_u = (frame_shape[1] - 1) / 2.0
    turned = theta + np.radians(roll_deg)
    at_center = float(np.cos(theta) * center_v + np.sin(theta) * center_u) - low
    return cast(
        NDArrayFloatType,
        np.cos(turned) * (vv - center_v) + np.sin(turned) * (uu - center_u) + at_center,
    )


def apply_optics(frame: SimFrame) -> None:
    """Optics stage: apply the scene's optical-path effects in place.

    Runs the smear, distortion, PSF, ghost, and stray-light sub-stages in the
    fixed internal order documented at the module level.  The smear, the PSF, and the
    distortion are the ones resolved by the frame's settings
    (:class:`~spindoctor.sim.render.settings.RenderSettings`); every other sub-stage
    whose block is absent from the scene ``optics`` mapping contributes nothing.  The
    first four sub-stages run over the frame's margin as well as the frame, and stray
    light is added to the frame, and to the raw pixels' footprint reach past it for a
    frame drawn on the camera's raw grid (see the module docstring).

    Parameters:
        frame: The frame whose signal and point-source planes are modified.
    """
    scene = frame.scene
    optics = scene.optics
    settings = frame.settings
    grid = frame.grid
    roll_deg = float(declared_value(scene, 'offset_rotation_deg'))

    if settings.smear:
        apply_smear(frame, smear=settings.smear, roll_deg=roll_deg)

    # The settings leave out the residual warp and a twin's camera map on the editor's
    # fast preview: the residual moves light by under a pixel for most cameras, and the
    # warp is one of the slowest steps.
    if settings.distortion is not None or settings.camera_map is not None:
        apply_distortion(
            frame,
            random_seed=scene.random_seed,
            distortion=settings.distortion,
            camera_map=settings.camera_map,
        )

    if settings.psf is not None:
        apply_psf(
            frame.signal,
            frame.point_e,
            kernel=settings.psf,
            truncation_px=settings.psf_truncation_px,
            grid=grid,
            jitter=settings.psf_jitter,
        )

    ghosts = optics.ghosts if optics is not None else None
    if ghosts:
        apply_ghosts(frame, ghosts=ghosts)

    stray = optics.stray_light if optics is not None else None
    if stray:
        # A scene states a center in pixel-corner coordinates on the detector
        # grid; the signal plane is pixel-centric on the render grid.
        center_v = declared_value(stray, 'center_v')
        center_u = declared_value(stray, 'center_u')
        if center_v is not None:
            center_v = grid.to_render(float(center_v)) - PIXEL_CENTER_TO_CORNER_PX
        if center_u is not None:
            center_u = grid.to_render(float(center_u)) - PIXEL_CENTER_TO_CORNER_PX
        # The linear ramp rises toward a bright source beyond the field of view, so a
        # planted roll turns it; the radial bump is centered by the optics and stays
        # put.  A twin renders unrolled, and its camera map carries the roll.
        model = str(declared_value(stray, 'model'))
        # A frame drawn on the camera's raw grid reads the planes past the frame as well,
        # over the raw pixels' footprints, so the field covers that reach too.
        raw_map = scene_raw_grid(scene)
        reach = 0 if raw_map is None else grid.to_render_count(raw_map.reach_px)
        drawing = (
            twin_drawing_positions(
                settings.camera_map, frame.frame_shape, factor=grid.factor, origin=reach
            )
            if settings.camera_map is not None and model == 'linear'
            else None
        )
        box = frame.margin - reach
        apply_stray_light(
            frame.signal[box : frame.signal.shape[0] - box, box : frame.signal.shape[1] - box],
            amplitude=float(declared_value(stray, 'amplitude')),
            direction_deg=float(declared_value(stray, 'direction_deg')),
            model=model,
            center_v=center_v,
            center_u=center_u,
            roll_deg=roll_deg,
            drawing=drawing,
            origin=reach,
        )
