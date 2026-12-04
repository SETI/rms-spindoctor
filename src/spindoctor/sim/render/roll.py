"""The planted camera roll: turning the directions a scene states.

A planted roll is a rotation of the camera frame about the boresight.  Everything in
the field of view turns by the roll angle in one direction about one point: body
positions and orientations, the direction a body is lit from, stars, star smear,
companions, the background sky, and the ring system.  The scene states all of it as
the unrolled camera would see it, the navigator predicts that unrolled scene, and the
renderer draws it rolled.  This module turns a body about its own center, turns any
image-plane vector, and gives the translation that follows the turn.  It also holds
:class:`Pointing`, the planted pointing error of one render: the offset, the roll, and
the parallax of a planted spacecraft-ephemeris error.  The scene radiance stage builds
it once, and every body and ring system takes its place on the frame from it.  The star
and sky renderers take the same roll and shift, and the optics smear turns by the same
roll.

The roll angle runs from ``+v`` toward ``+u``: a positive roll carries a point at
``(dv, du)`` from the pivot to ``(cos * dv - sin * du, sin * dv + cos * du)``.  This
is the rotation the navigator's star similarity fit reports, so the rotation it
recovers equals the planted roll.

The pivot is the boresight: the frame center, ``(size_v / 2, size_u / 2)`` in pixel
corner coordinates, after the planted offset has moved the camera.  The offset ``d``
is the boresight's pointing error, so a point the scene states at ``x`` from the
frame center lands at ``R (x + d)`` from it, ``R`` being the roll.  The renderer
writes that as ``R x + R d``: it turns the scene about the frame center and then
moves everything by the offset turned by the roll, which :func:`boresight_shift`
gives.  The radiance stage takes that shift once and moves every star, body, and
ring system by it, so no object can apply the offset and the roll in another order.
The planted offset itself stays the truth for the navigator's translation.

Two of a body's angles run the other way.  ``rotation_z`` turns the grid an ellipsoid
is sampled on, so the drawn outline turns by ``-rotation_z``, and
``illumination_angle`` is measured from the top of the image toward ``+u``, so the
light direction ``(-cos, sin)`` turns by ``-illumination_angle``.  A roll therefore
subtracts from both.  A mesh body's pose is ``Rz @ Ry @ Rx`` in camera axes ordered
``(u, v, depth)``, so the line-of-sight angle is the outermost one and a roll
subtracts from it too.

The camera's own optics stay where they are: the PSF, the distortion, the ghosts,
and the radial stray-light bump belong to the detector rather than the field of
view.  Motion smear is the scene drifting across the detector, so it turns, and a
linear stray-light ramp rises toward a bright source beyond the field of view, so
its direction turns too.

Only the image side reads this module.  The roll is a truth key, so the navigator
never learns it.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import numpy as np

from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_atmosphere import BodyAtmosphere
from spindoctor.sim.scene.truth_body import Body, BodyTransitMoon, BodyTransitShadow

__all__ = ['Pointing', 'boresight_shift', 'roll_body', 'scene_pointing', 'turn_vector']

_OffsetBlock = TypeVar('_OffsetBlock', BodyTransitMoon, BodyTransitShadow)


def turn_vector(dv: float, du: float, *, roll_deg: float) -> tuple[float, float]:
    """Turn an image-plane vector by the roll.

    Parameters:
        dv: The vector's v component.
        du: The vector's u component.
        roll_deg: The roll in degrees, from ``+v`` toward ``+u``.

    Returns:
        The turned vector ``(dv, du)``.
    """
    roll = math.radians(roll_deg)
    cos_r = math.cos(roll)
    sin_r = math.sin(roll)
    return cos_r * dv - sin_r * du, sin_r * dv + cos_r * du


def boresight_shift(offset_v: float, offset_u: float, *, roll_deg: float) -> tuple[float, float]:
    """The translation that follows the roll's turn about the frame center.

    The roll turns the frame about the boresight, which the planted offset ``d`` has
    moved, so a point at ``x`` from the frame center lands at ``R (x + d)``.  That is
    the point turned about the frame center, ``R x``, moved by ``R d``, which this
    returns.  With no roll it is the offset itself, and with no offset it is zero.

    Parameters:
        offset_v: The planted offset's v component.
        offset_u: The planted offset's u component.
        roll_deg: The roll in degrees, from ``+v`` toward ``+u``.

    Returns:
        The shift ``(dv, du)``, in the offset's units.
    """
    return turn_vector(offset_v, offset_u, roll_deg=roll_deg)


@dataclass(frozen=True)
class Pointing:
    """The planted pointing error of one render, on its render grid.

    A planted spacecraft-ephemeris error moves an object at range ``R`` km by the
    planted image-plane error times ``reference_range_km / R``, so near objects move
    more than far ones and stars, at infinity, do not move.  The roll then turns the
    object about the frame center, and the boresight shift moves it with everything
    else (see the module docstring).

    Parameters:
        grid: The render grid.
        roll_deg: The planted roll in degrees, from ``+v`` toward ``+u``.
        shift_v: The planted offset turned by the roll, v, in render pixels
            (:func:`boresight_shift`).
        shift_u: The u component of the same shift.
        parallax_v: The planted ephemeris error, v, in detector pixels at the
            reference range; 0 when the scene plants none.
        parallax_u: The u component of the same error.
        reference_range_km: The range at which the ephemeris error is stated, or None
            when the scene plants none.  An error stated without a range has a
            reference range of 0 and moves every object by 0.
    """

    grid: RenderGrid
    roll_deg: float
    shift_v: float
    shift_u: float
    parallax_v: float = 0.0
    parallax_u: float = 0.0
    reference_range_km: float | None = None

    @property
    def center_v(self) -> float:
        """The frame center's v, the roll's pivot, in detector pixels."""
        return self.grid.detector_shape[0] / 2.0

    @property
    def center_u(self) -> float:
        """The frame center's u in detector pixels."""
        return self.grid.detector_shape[1] / 2.0

    def parallax(self, range_km: float) -> tuple[float, float]:
        """The ephemeris parallax of an object at a range, in detector pixels.

        Parameters:
            range_km: The object's range in km.

        Returns:
            The displacement ``(dv, du)``; zero for an object at no positive range or
            when the scene plants no ephemeris error.
        """
        if self.reference_range_km is None or range_km <= 0.0:
            return 0.0, 0.0
        factor = self.reference_range_km / range_km
        return self.parallax_v * factor, self.parallax_u * factor

    def place(self, v: float, u: float, *, range_km: float | None) -> tuple[float, float]:
        """Place an object's stated position on the render grid, before the shift.

        The parallax at the object's range moves the position, and the roll turns it
        about the frame center.  Adding ``(shift_v, shift_u)`` gives the position the
        object is drawn at.

        Parameters:
            v: The stated position's v in detector pixel corner coordinates.
            u: The stated position's u.
            range_km: The object's range in km, or None for an object without a range,
                which the parallax leaves in place.

        Returns:
            The position ``(v, u)`` in render pixels.
        """
        if range_km is not None:
            parallax_v, parallax_u = self.parallax(range_km)
            v += parallax_v
            u += parallax_u
        if self.roll_deg != 0.0:
            roll_cos = float(np.cos(np.radians(self.roll_deg)))
            roll_sin = float(np.sin(np.radians(self.roll_deg)))
            rel_v = v - self.center_v
            rel_u = u - self.center_u
            v = self.center_v + roll_cos * rel_v - roll_sin * rel_u
            u = self.center_u + roll_sin * rel_v + roll_cos * rel_u
        return self.grid.to_render_point(v, u)


def scene_pointing(scene: Scene, grid: RenderGrid) -> Pointing:
    """The planted pointing error of a scene's render.

    Parameters:
        scene: The typed scene, which states the offset, the roll, and any
            spacecraft-ephemeris error.
        grid: The render grid.

    Returns:
        The render's pointing error.
    """
    roll_deg = float(declared_value(scene, 'offset_rotation_deg'))
    planted = grid.to_render_point(
        float(declared_value(scene, 'offset_v')), float(declared_value(scene, 'offset_u'))
    )
    shift_v, shift_u = boresight_shift(*planted, roll_deg=roll_deg)
    spk_error = scene.spk_error
    if spk_error is None:
        return Pointing(grid=grid, roll_deg=roll_deg, shift_v=shift_v, shift_u=shift_u)
    return Pointing(
        grid=grid,
        roll_deg=roll_deg,
        shift_v=shift_v,
        shift_u=shift_u,
        parallax_v=float(declared_value(spk_error, 'dv_px')),
        parallax_u=float(declared_value(spk_error, 'du_px')),
        reference_range_km=(
            0.0 if spk_error.reference_range_km is None else float(spk_error.reference_range_km)
        ),
    )


def _turned_offset_block(block: _OffsetBlock | None, *, roll_deg: float) -> _OffsetBlock | None:
    """A transit ``moon`` or ``shadow`` block with its offset from the body turned.

    Parameters:
        block: The block, or None.
        roll_deg: The roll in degrees.

    Returns:
        A copy with ``dv_px`` and ``du_px`` turned, or None when the block is None.
    """
    if block is None:
        return None
    dv, du = turn_vector(
        float(declared_value(block, 'dv_px')),
        float(declared_value(block, 'du_px')),
        roll_deg=roll_deg,
    )
    return replace(block, dv_px=dv, du_px=du)


def _turned_atmosphere(atmosphere: BodyAtmosphere, *, roll_deg: float) -> BodyAtmosphere:
    """An ``atmosphere`` block with each cloud's offset from the body center turned.

    The haze's other directions follow the body's orientation and light, which the
    caller turns.

    Parameters:
        atmosphere: The block.
        roll_deg: The roll in degrees.

    Returns:
        A copy with each ``cloud_blobs`` entry's ``center_vu`` turned, or the input
        unchanged when it carries no clouds.
    """
    if not atmosphere.cloud_blobs:
        return atmosphere
    blobs = []
    for blob in atmosphere.cloud_blobs:
        center = blob.center_vu if blob.center_vu is not None else (0.0, 0.0)
        turned = turn_vector(float(center[0]), float(center[1]), roll_deg=roll_deg)
        blobs.append(replace(blob, center_vu=turned))
    return replace(atmosphere, cloud_blobs=tuple(blobs))


def roll_body(body: Body, *, roll_deg: float) -> Body:
    """A scene body turned by the roll about its own center.

    The orientation (``rotation_z`` for an ellipsoid, the line-of-sight angle of
    ``pose_euler_deg`` for a mesh) and ``illumination_angle`` take the roll with the
    sign each runs in, and a transit's moon and shadow and an atmosphere's clouds,
    which the scene places by their offset from the body center, have that offset
    turned.  A key the scene leaves out turns from its default.
    The body's relief, albedo texture, and disc texture are fixed to its surface and
    turn with its orientation.  Its craters are drawn on the image grid, so the
    renderer turns their layout itself (see the ``roll_deg`` argument of
    :func:`~spindoctor.sim.render.bodies.render.render_single_body`).  The body's center is
    left alone: it turns about the frame center, which the caller handles.

    Parameters:
        body: One parsed scene body.
        roll_deg: The roll in degrees, from ``+v`` toward ``+u``.

    Returns:
        A new body; the input is unchanged.
    """
    changes: dict[str, Any] = {
        'illumination_angle': float(declared_value(body, 'illumination_angle')) - roll_deg
    }
    if declared_value(body, 'shape_model') == 'polyhedral_mesh':
        pose = body.pose_euler_deg if body.pose_euler_deg is not None else (0.0, 0.0, 0.0)
        changes['pose_euler_deg'] = (float(pose[0]), float(pose[1]), float(pose[2]) - roll_deg)
    else:
        changes['rotation_z'] = float(declared_value(body, 'rotation_z')) - roll_deg
    if body.transits is not None:
        changes['transits'] = tuple(
            replace(
                entry,
                moon=_turned_offset_block(entry.moon, roll_deg=roll_deg),
                shadow=_turned_offset_block(entry.shadow, roll_deg=roll_deg),
            )
            for entry in body.transits
        )
    if body.atmosphere is not None:
        changes['atmosphere'] = _turned_atmosphere(body.atmosphere, roll_deg=roll_deg)
    return replace(body, **changes)
