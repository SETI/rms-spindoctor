"""The navigator's predicted silhouette of a simulated body.

Every navigator-side model that draws a simulated body -- the body model's template
and its occluders, and the haze model's occluders and contaminant boxes -- draws it
here, from the body's entry in the navigator view (``obs.nav_params['bodies']``).  The
entry carries only idealized keys, since the boundary filter strips the truth before
this code sees it.  Three rules apply in this one place, so the models cannot draw the
same body differently:

- a body that states no center sits at the frame center, where the image-side
  renderer puts it;
- a body that states no ``semi_c_px`` takes the shorter of its two image-plane
  semi-axes;
- a ``polyhedral_mesh`` body is drawn as its mesh through
  :func:`~spindoctor.sim.shared.mesh.render_mesh_body_image`.

The production body model navigates every ellipsoid body of a simulated frame, so the
body model here renders a mesh body alone.  An ellipsoid body still matters here as
an occluder: a nearer ellipsoid hides part of a mesh body, and the haze model's
occluders and contaminant boxes include ellipsoids.  The coverage and silhouette
functions draw that outline through
:func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`, without shading.

A body that the simulator draws in perspective is predicted through the same
:class:`~spindoctor.sim.shared.body_view.BodyView`.  The frame supplies the camera's
focal length, as a real frame does.
:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.perspective_view` applies the
renderer's rule to the body's entry.  Each function here takes that view.  A view of
None draws the orthographic outline.

The predicted brightness is 0 on the body's night side, so the silhouette comes from
the geometry instead: the pixels the outline touches, lit or not.  The SPICE-backed
body model differs here: it adds 0.05 to its Lambert prediction over the whole body,
so its night side is a 0.05 pedestal under a lit maximum of 1.05.  Its lit region is
the pixels whose mean angle of incidence is below 90 deg, and a render here finds the
same pixels.  A render returns the image, the coverage, the silhouette, and the lit
region as a :class:`PredictedBody`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.shared.body_view import BodyView, perspective_reach_px
from spindoctor.sim.shared.ellipsoid import ellipsoid_coverage, project_ellipsoid
from spindoctor.sim.shared.mesh import (
    mesh_perspective_reach_px,
    mesh_projected_reach_px,
    render_mesh_body_image,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

BODY_PEDESTAL: float = 0.05
"""Brightness added to every body pixel after the Lambert law, as the SPICE-backed model does."""

UNLIT_BODY_BRIGHTNESS: float = 0.01
"""Brightness of every body pixel when no pixel of the body is lit."""

__all__ = [
    'BODY_PEDESTAL',
    'UNLIT_BODY_BRIGHTNESS',
    'PredictedBody',
    'predicted_canvas_px',
    'predicted_coverage',
    'predicted_reach_px',
    'predicted_silhouette',
    'predicted_silhouette_bbox',
    'render_predicted_body',
]


@dataclass(frozen=True)
class PredictedBody:
    """A body's predicted render on one canvas.

    Parameters:
        image: The predicted brightness, 0 outside the body, the Lambert brightness plus
            :data:`BODY_PEDESTAL` on it (so 0.05 on the night side and up to 1.05 in
            the light), or :data:`UNLIT_BODY_BRIGHTNESS` everywhere on it when no
            pixel of the body is lit.
        coverage: The share of each pixel that the body's outline covers, lit or
            not: 1 inside the disc, a fraction on the limb, and 0 off the body.
        silhouette: The pixels touched by the body's outline, lit or not: the pixels
            whose coverage is above 0.
        lit: The silhouette pixels whose mean angle of incidence over their
            subpixels on the body is below 90 deg, the SPICE-backed body model's
            rule for its lit region.
    """

    image: NDArrayFloatType
    coverage: NDArrayFloatType
    silhouette: NDArrayBoolType
    lit: NDArrayBoolType


def _degrees(value: float | None) -> float:
    """An angle field in radians, 0 when the entry leaves it out (its declared default).

    Parameters:
        value: The angle in degrees, or None.

    Returns:
        The angle in radians.
    """
    return math.radians(float(0.0 if value is None else value))


def predicted_reach_px(nav_body: IdealizedBody, view: BodyView | None = None) -> float:
    """Return how far a body can reach from its center in the image plane.

    Half again the longest semi-axis, which an ellipsoid of any pose stays inside; a
    mesh body also reaches as far as its farthest projected vertex, which a very lumpy
    mesh puts past that.  An ellipsoid in perspective reaches as far as the renderer's
    :func:`~spindoctor.sim.shared.body_view.perspective_reach_px` allows for a sphere
    of its longest semi-axis, when that is farther.  A mesh in perspective reaches as far
    as its farthest projected vertex
    (:func:`~spindoctor.sim.shared.mesh.mesh_perspective_reach_px`), or without bound
    when a vertex is at or behind the camera's near plane.

    Parameters:
        nav_body: The body's entry in the navigator view.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        The reach in pixels.
    """
    semi_axes_px = nav_body.semi_axes_px()
    is_mesh = nav_body.effective_shape_model() == 'polyhedral_mesh'
    reach = 1.5 * max(semi_axes_px)
    if is_mesh:
        reach = max(reach, mesh_projected_reach_px(semi_axes_px, nav_body.mesh_spec()))
    if view is None:
        return reach
    if is_mesh:
        # A mesh with every vertex ahead of the camera has its image inside its projected
        # vertices, even when its bounding sphere holds the camera.
        return max(reach, mesh_perspective_reach_px(semi_axes_px, nav_body.mesh_spec(), view))
    # The perspective bound is a sphere that holds the body: the longest semi-axis.  The
    # safety multiplier of the orthographic reach would push the sphere of a bounded body to
    # the camera.
    return max(reach, perspective_reach_px(max(semi_axes_px), view))


def predicted_canvas_px(nav_body: IdealizedBody, view: BodyView | None = None) -> int:
    """Return the side of a square canvas that holds a body's whole silhouette.

    Parameters:
        nav_body: The body's entry in the navigator view.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        Twice the body's reach plus a fixed margin, in pixels.
    """
    return math.ceil(2.0 * predicted_reach_px(nav_body, view)) + 16


def _with_pedestal(
    lambert: NDArrayFloatType, silhouette: NDArrayBoolType, lit: NDArrayBoolType
) -> NDArrayFloatType:
    """Return a Lambert render with the SPICE-backed model's pedestal on the body.

    Parameters:
        lambert: The Lambert brightness, 0 on the night side and outside the body.
        silhouette: The pixels the body's outline touches.
        lit: The silhouette pixels whose mean angle of incidence is below 90 deg.

    Returns:
        The image, 0 off the body.  On it, the Lambert brightness plus
        :data:`BODY_PEDESTAL`, or :data:`UNLIT_BODY_BRIGHTNESS` everywhere when
        no pixel of the body is lit.
    """
    image = np.zeros(lambert.shape, dtype=np.float64)
    if not lit.any():
        image[silhouette] = UNLIT_BODY_BRIGHTNESS
        return image
    image[silhouette] = lambert[silhouette] + BODY_PEDESTAL
    return image


def render_predicted_body(
    nav_body: IdealizedBody,
    illumination_angle_rad: float,
    phase_angle_rad: float,
    *,
    shape_vu: tuple[int, int],
    center_vu: tuple[float, float],
    view: BodyView | None = None,
) -> PredictedBody:
    """Render a mesh body's predicted image and silhouette on a canvas.

    The body is drawn at full anti-aliasing, with the mesh, pose, and lighting its
    entry states.

    Parameters:
        nav_body: The body's entry in the navigator view.
        illumination_angle_rad: Direction of the light in the image plane, in radians.
        phase_angle_rad: Phase angle of the render in radians.
        shape_vu: ``(rows, columns)`` of the canvas.
        center_vu: The body center on the canvas, in pixel-corner coordinates.  A
            render on the frame passes the body's
            :meth:`~spindoctor.sim.scene.idealized.IdealizedBody.center_vu`.
        view: The camera that sees the body, in the canvas's pixels, or None for the
            orthographic view.

    Returns:
        The :class:`PredictedBody` on the canvas.
    """
    mesh_render = render_mesh_body_image(
        size=shape_vu,
        center=center_vu,
        semi_axes_px=nav_body.semi_axes_px(),
        spec=nav_body.mesh_spec(),
        illumination_angle=illumination_angle_rad,
        phase_angle=phase_angle_rad,
        anti_aliasing=1.0,
        with_lit=True,
        view=view,
    )
    assert mesh_render.lit is not None
    silhouette = np.asarray(mesh_render.coverage > 0.0, dtype=bool)
    return PredictedBody(
        image=_with_pedestal(mesh_render.intensity, silhouette, mesh_render.lit),
        coverage=mesh_render.coverage,
        silhouette=silhouette,
        lit=mesh_render.lit,
    )


def _coverage_on_frame(
    nav_body: IdealizedBody,
    data_shape_vu: tuple[int, int],
    margin_vu: tuple[int, int],
    view: BodyView | None,
) -> NDArrayFloatType:
    """Draw a body's outline, front lit, on the frame extended by the margins.

    A mesh body is rendered as its mesh.  An ellipsoid body is projected and its coverage
    taken, since an occluder needs only its outline.

    Parameters:
        nav_body: The body's entry in the navigator view.
        data_shape_vu: ``(rows, columns)`` of the frame, which places a body
            without a stated center.
        margin_vu: ``(margin_v, margin_u)`` added to the frame on each side.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        The coverage on a canvas of the frame's shape plus twice each margin.
    """
    center_v, center_u = nav_body.center_vu(data_shape_vu)
    shape_vu = (data_shape_vu[0] + 2 * margin_vu[0], data_shape_vu[1] + 2 * margin_vu[1])
    center_vu = (center_v + margin_vu[0], center_u + margin_vu[1])
    if nav_body.effective_shape_model() == 'polyhedral_mesh':
        return render_predicted_body(
            nav_body, 0.0, 0.0, shape_vu=shape_vu, center_vu=center_vu, view=view
        ).coverage
    semi_axes_px = nav_body.semi_axes_px()
    return ellipsoid_coverage(
        project_ellipsoid(
            shape_vu,
            center_vu,
            semi_axes_px[0],
            semi_b_px=semi_axes_px[1],
            semi_c_px=semi_axes_px[2],
            rotation_z=_degrees(nav_body.rotation_z),
            sub_observer_lat=_degrees(nav_body.sub_observer_lat_deg),
            anti_aliasing=1.0,
            view=view,
        )
    )


def predicted_silhouette(
    nav_body: IdealizedBody,
    data_shape_vu: tuple[int, int],
    *,
    margin_vu: tuple[int, int] = (0, 0),
    view: BodyView | None = None,
) -> NDArrayBoolType:
    """Return a body's predicted silhouette on the frame, or on the frame extended.

    Parameters:
        nav_body: The body's entry in the navigator view.
        data_shape_vu: ``(rows, columns)`` of the frame, which places a body that
            states no center.
        margin_vu: ``(margin_v, margin_u)`` added to the frame on each side.  The
            default draws the frame alone; the extended field of view passes its
            margins.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        The boolean mask, of the frame's shape plus twice each margin, of the pixels
        the body covers, rendered at its own phase.
    """
    return np.asarray(
        _coverage_on_frame(nav_body, data_shape_vu, margin_vu, view) > 0.0, dtype=bool
    )


def predicted_coverage(
    nav_body: IdealizedBody,
    data_shape_vu: tuple[int, int],
    *,
    margin_vu: tuple[int, int] = (0, 0),
    view: BodyView | None = None,
) -> NDArrayFloatType:
    """Return the share of each pixel that a body's predicted outline covers.

    Parameters:
        nav_body: The body's entry in the navigator view.
        data_shape_vu: ``(rows, columns)`` of the frame, which places a body
            without a stated center.
        margin_vu: ``(margin_v, margin_u)`` added to the frame on each side.  The
            default draws the frame alone; the extended field of view passes its
            margins.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        The coverage in [0, 1], of the frame's shape plus twice each margin, rendered
        at the body's own phase: 1 where the body covers the whole pixel, a fraction
        on its limb, and 0 off it.  The pixels above 0 form the body's
        :func:`predicted_silhouette`.
    """
    return _coverage_on_frame(nav_body, data_shape_vu, margin_vu, view)


def predicted_silhouette_bbox(
    nav_body: IdealizedBody,
    data_shape_vu: tuple[int, int],
    *,
    margin_vu: tuple[int, int],
    view: BodyView | None = None,
) -> tuple[int, int, int, int] | None:
    """Return the bounding box of a body's predicted silhouette on the extended frame.

    The silhouette is drawn on the frame extended by the margins, so the cost is set
    by the frame and not by the body, and the box bounds exactly the part of the body
    that falls on the extended frame.  Where a body runs past the extended frame,
    the box stops at its edge and bounds only the part inside it.

    Parameters:
        nav_body: The body's entry in the navigator view.
        data_shape_vu: ``(rows, columns)`` of the frame, which places a body that
            states no center.
        margin_vu: ``(margin_v, margin_u)`` added to the frame on each side.
        view: The camera that sees the body, or None for the orthographic view.

    Returns:
        ``(v_min, v_max, u_min, u_max)``, the inclusive pixel-index bounds in frame
        coordinates (from ``-margin`` to ``size + margin - 1``), or None when the body
        covers no pixel of the extended frame.
    """
    vs, us = np.nonzero(
        predicted_silhouette(nav_body, data_shape_vu, margin_vu=margin_vu, view=view)
    )
    if vs.size == 0:
        return None
    return (
        int(vs.min()) - margin_vu[0],
        int(vs.max()) - margin_vu[0],
        int(us.min()) - margin_vu[1],
        int(us.max()) - margin_vu[1],
    )
