"""Unit tests for the navigator's predicted silhouette of a simulated body.

The silhouette on the extended frame is held against a render at the stated center
plus the margin.
"""

import math
from typing import Any

import numpy as np
import pytest

from spindoctor.nav_model.simulated.predicted_body import (
    BODY_PEDESTAL,
    UNLIT_BODY_BRIGHTNESS,
    predicted_coverage,
    predicted_reach_px,
    predicted_silhouette,
    render_predicted_body,
)
from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.shared.ellipsoid import ellipsoid_coverage, project_ellipsoid
from spindoctor.sim.shared.mesh import render_mesh_body_image

_SHAPE_VU = (200, 240)
_MARGIN_VU = (30, 20)


# Direction of the light in the image plane, in radians, for every body below.
_LIGHT_RAD = math.radians(30.0)


def _mesh_body(**overrides: Any) -> IdealizedBody:
    """A lumpy mesh body off the frame center, at a fractional center."""
    params: dict[str, Any] = {
        'name': 'MOON',
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.45,
        'mesh_seed': 2,
        'center_v': 90.7,
        'center_u': 130.3,
        'semi_a_px': 30.0,
        'semi_b_px': 18.0,
        'semi_c_px': 18.0,
        **overrides,
    }
    return IdealizedBody(**params)


def test_ellipsoid_reach_ignores_the_mesh_keys() -> None:
    """An ellipsoid reaches half again its longest semi-axis, whatever mesh keys it carries."""
    body = _mesh_body(shape_model='ellipsoid', mesh_lumpiness=3.0, mesh_seed=5)
    assert predicted_reach_px(body) == pytest.approx(1.5 * 30.0)


def test_extended_silhouette_keeps_the_sub_pixel_center() -> None:
    """The extended-frame silhouette is the body at its stated center plus the margin.

    The center sits half a pixel past a whole number, where moving it to a whole
    pixel changes which edge pixels the body touches.
    """
    body = _mesh_body(center_v=90.5, center_u=130.5)
    expected = render_predicted_body(
        body,
        _LIGHT_RAD,
        math.radians(45.0),
        shape_vu=(_SHAPE_VU[0] + 2 * _MARGIN_VU[0], _SHAPE_VU[1] + 2 * _MARGIN_VU[1]),
        center_vu=(90.5 + _MARGIN_VU[0], 130.5 + _MARGIN_VU[1]),
    ).silhouette
    got = predicted_silhouette(body, _SHAPE_VU, margin_vu=_MARGIN_VU)
    assert np.array_equal(got, expected)


def test_mesh_coverage_is_the_mesh_renderers_coverage() -> None:
    """A mesh body's predicted coverage is the fraction drawn by the mesh renderer."""
    body = _mesh_body()
    expected = render_mesh_body_image(
        size=_SHAPE_VU,
        center=body.center_vu(_SHAPE_VU),
        semi_axes_px=body.semi_axes_px(),
        spec=body.mesh_spec(),
        illumination_angle=_LIGHT_RAD,
        phase_angle=math.radians(45.0),
        anti_aliasing=1.0,
    ).coverage
    assert np.array_equal(predicted_coverage(body, _SHAPE_VU), expected)


def test_ellipsoid_coverage_is_the_projected_outline() -> None:
    """An ellipsoid occluder's predicted coverage is the coverage of its projection."""
    body = _mesh_body(shape_model='ellipsoid', rotation_z=20.0, sub_observer_lat_deg=15.0)
    semi_a, semi_b, semi_c = body.semi_axes_px()
    expected = ellipsoid_coverage(
        project_ellipsoid(
            _SHAPE_VU,
            body.center_vu(_SHAPE_VU),
            semi_a,
            semi_b_px=semi_b,
            semi_c_px=semi_c,
            rotation_z=math.radians(20.0),
            sub_observer_lat=math.radians(15.0),
            anti_aliasing=1.0,
        )
    )
    assert np.array_equal(predicted_coverage(body, _SHAPE_VU), expected)


def test_silhouette_covers_the_night_side() -> None:
    """At 150 deg phase the predicted silhouette is the outline a face-on light shows.

    The night side carries only the pedestal, so the silhouette must come from the
    outline and not from the brightness.
    """
    body = _mesh_body()
    center_vu = (90.7, 130.3)
    crescent = render_predicted_body(
        body, _LIGHT_RAD, math.radians(150.0), shape_vu=_SHAPE_VU, center_vu=center_vu
    )
    face_on = render_predicted_body(body, _LIGHT_RAD, 0.0, shape_vu=_SHAPE_VU, center_vu=center_vu)
    assert np.array_equal(crescent.silhouette, face_on.image > 0.0)


def test_night_side_carries_the_pedestal() -> None:
    """The night side is the 0.05 pedestal, under a lit maximum of 1.05 and above 0 sky."""
    body = _mesh_body()
    crescent = render_predicted_body(
        body, _LIGHT_RAD, math.radians(150.0), shape_vu=_SHAPE_VU, center_vu=(90.7, 130.3)
    )
    night = crescent.silhouette & ~crescent.lit
    assert night.any()
    assert float(crescent.image[night].min()) == pytest.approx(BODY_PEDESTAL)
    assert float(np.median(crescent.image[night])) == pytest.approx(BODY_PEDESTAL)
    assert float(crescent.image.max()) <= 1.0 + BODY_PEDESTAL
    assert float(crescent.image[~crescent.silhouette].max()) == 0.0


def test_body_with_no_lit_pixel_is_flat() -> None:
    """A body entirely on its night side is a flat 0.01 on the silhouette, as in production."""
    body = _mesh_body()
    dark = render_predicted_body(
        body, _LIGHT_RAD, math.radians(179.9), shape_vu=_SHAPE_VU, center_vu=(90.7, 130.3)
    )
    assert not dark.lit.any()
    assert np.all(dark.image[dark.silhouette] == UNLIT_BODY_BRIGHTNESS)
