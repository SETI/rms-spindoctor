"""The simulated body model's silhouette overflow.

The overflow is the share of the whole predicted silhouette that falls outside the
frame.  It decides the body's disc and blob features, as the SPICE-backed model's
overflow does.
"""

import math
from typing import Any

import numpy as np
import pytest
from tests.shims import bare_nav_context
from tests.spindoctor.nav_model.simulated.body_fixtures import SIZE, body_feature_types, small_obs
from tests.spindoctor.nav_model.simulated.test_body import (
    _SUN,
    _body_params,
    _ideal,
    _mesh_params,
)

from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.sim.scene.idealized import SceneSun

# ---------------------------------------------------------------------------
# Silhouette overflow: the SPICE-backed model's BODY_DISC and BODY_BLOB gates.
# ---------------------------------------------------------------------------


#: The Sun that lights the spheres below.
_SPHERE_SUN = SceneSun(illumination_angle=30.0, phase_angle=20.0)


def _sphere(center_u: float) -> dict[str, Any]:
    """A 60 px lit sphere centered on the frame's middle row at ``center_u``."""
    return _body_params(
        name='MIMAS',
        semi_a_px=30.0,
        semi_b_px=30.0,
        semi_c_px=30.0,
        center_u=center_u,
    )


def _overflow_model(body_params: dict[str, Any], sun: SceneSun = _SUN) -> NavModelBodySimulated:
    """The built model for ``body_params`` on the standard obs."""
    body = _ideal(body_params)
    model = NavModelBodySimulated('body', small_obs(), body.name_at(0), body, sun=sun)
    model.create_model()
    return model


@pytest.mark.parametrize(
    ('body_params', 'sun'),
    [(_sphere(SIZE / 2.0 + 0.3), _SPHERE_SUN), (_mesh_params(), _SUN)],
    ids=['sphere', 'mesh'],
)
def test_a_framed_body_has_zero_overflow(body_params: dict[str, Any], sun: SceneSun) -> None:
    """A body wholly inside the frame overflows by exactly 0."""
    assert _overflow_model(body_params, sun)._overflow_fraction == 0.0


def test_a_body_centered_on_the_frame_edge_overflows_by_half() -> None:
    """A sphere centered on the left edge has about half its silhouette off frame."""
    assert _overflow_model(_sphere(0.0), _SPHERE_SUN)._overflow_fraction == pytest.approx(
        0.5, abs=0.02
    )


def test_a_body_half_off_the_frame_withholds_its_disc_and_blob() -> None:
    """Past both overflow limits the model emits neither a disc nor a blob."""
    types = body_feature_types(small_obs(), _ideal(_sphere(0.0)), sun=_SPHERE_SUN)
    assert 'BODY_DISC' not in types
    assert 'BODY_BLOB' not in types


def test_a_slightly_clipped_body_keeps_its_disc_and_withholds_its_blob() -> None:
    """About 11 percent off frame is under the disc limit and over the blob limit."""
    model = _overflow_model(_sphere(20.0), _SPHERE_SUN)
    assert 0.05 < model._overflow_fraction < 0.3
    types = [f.feature_type.name for f in model.to_features(bare_nav_context(small_obs()))]
    assert 'BODY_DISC' in types
    assert 'BODY_BLOB' not in types


def test_the_disc_reports_its_overflow() -> None:
    """The emitted disc carries the model's overflow fraction in its geometry."""
    model = _overflow_model(_sphere(20.0), _SPHERE_SUN)
    disc = next(
        f
        for f in model.to_features(bare_nav_context(small_obs()))
        if f.feature_type.name == 'BODY_DISC'
    )
    assert disc.geometry.overflow_fraction == model._overflow_fraction  # type: ignore[union-attr]


def test_a_frame_filling_body_counts_its_overflow_on_a_bounded_canvas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A body wider than the overflow canvas cap counts on a downsampled canvas.

    The cap is lowered so a 300 px sphere on the 96 px frame needs downsampling;
    its overflow then matches the full-resolution count to within a percent, and
    no render exceeds the cap.
    """
    from spindoctor.nav_model.simulated import body as module

    body = _sphere(SIZE / 2.0) | {'semi_a_px': 150.0, 'semi_b_px': 150.0, 'semi_c_px': 150.0}
    full = _overflow_model(body, _SPHERE_SUN)._overflow_fraction
    sizes: list[int] = []
    original = NavModelBodySimulated._render_prediction

    def recording(self: NavModelBodySimulated, *args: Any, **kwargs: Any) -> Any:
        size = kwargs.get('size')
        if size is not None:
            sizes.append(max(size))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module, '_OVERFLOW_CANVAS_MAX_PX', 128)
    monkeypatch.setattr(NavModelBodySimulated, '_render_prediction', recording)
    bounded = _overflow_model(body, _SPHERE_SUN)._overflow_fraction
    assert bounded == pytest.approx(full, abs=0.01)
    assert max(sizes) <= 128


# A body flattened across (b = 8) and long in depth (c = 40), turned 70 degrees
# toward the observer, so semi-axis c fills most of its outline along the pole.
_TURNED = {
    'name': 'MIMAS',
    'semi_a_px': 30.0,
    'semi_b_px': 8.0,
    'semi_c_px': 40.0,
    'sub_observer_lat_deg': 70.0,
}


def test_a_turned_body_counts_its_whole_silhouette_in_its_overflow() -> None:
    """A turned body near the frame edge reports the overflow of its whole silhouette.

    The reference draws the same prediction on the frame padded by 100 px on every
    side, at the same sub-pixel phase, and counts the share of it outside the frame.
    """
    body = _body_params(**_TURNED, center_v=30.3)
    model = _overflow_model(body)
    pad = 100
    whole = model._render_prediction(
        math.radians(float(_SUN.phase_angle or 0.0)),
        size=(SIZE + 2 * pad, SIZE + 2 * pad),
        center=(body['center_v'] + pad, body['center_u'] + pad),
    ).silhouette
    inside = whole[pad : pad + SIZE, pad : pad + SIZE]
    expected = 1.0 - np.count_nonzero(inside) / np.count_nonzero(whole)
    assert model._overflow_fraction == pytest.approx(expected, abs=1e-12)


# A mesh body whose relief is so strong that its outline reaches past the 1.5 times its
# longest semi-axis the model used to size its canvas by.
_LUMPY = {
    'name': 'MIMAS',
    'shape_model': 'polyhedral_mesh',
    'semi_a_px': 20.0,
    'semi_b_px': 20.0,
    'semi_c_px': 20.0,
    'mesh_lumpiness': 3.0,
    'mesh_seed': 0,
}


def _whole_lumpy_silhouette(model: NavModelBodySimulated, body: dict[str, Any], pad: int) -> Any:
    """The lumpy body drawn on the frame padded by ``pad`` px on every side."""
    return model._render_prediction(
        math.radians(float(_SUN.phase_angle or 0.0)),
        size=(SIZE + 2 * pad, SIZE + 2 * pad),
        center=(body['center_v'] + pad, body['center_u'] + pad),
    ).silhouette


def test_a_lumpy_mesh_reaches_past_its_old_canvas() -> None:
    """The fixture's silhouette is wider than the canvas the model used to draw it on."""
    body = _body_params(**_LUMPY, center_v=30.3)
    whole = _whole_lumpy_silhouette(_overflow_model(body), body, 100)
    rows = np.flatnonzero(whole.any(axis=1))
    assert rows[-1] - rows[0] + 1 > math.ceil(3.0 * 20.0) + 16


def test_a_lumpy_mesh_counts_its_whole_silhouette_in_its_overflow() -> None:
    """A lumpy mesh near the frame edge reports the overflow of its whole silhouette.

    The reference draws the same prediction on the frame padded by 100 px on every
    side and counts the share of it outside the frame.
    """
    body = _body_params(**_LUMPY, center_v=30.3)
    model = _overflow_model(body)
    pad = 100
    whole = _whole_lumpy_silhouette(model, body, pad)
    inside = whole[pad : pad + SIZE, pad : pad + SIZE]
    expected = 1.0 - np.count_nonzero(inside) / np.count_nonzero(whole)
    assert expected > 0.0
    assert model._overflow_fraction == pytest.approx(expected, abs=1e-12)


def test_a_lumpy_mesh_measures_its_visible_arc_against_its_whole_limb() -> None:
    """The visible-arc fraction divides by the limb length of the whole silhouette."""
    from spindoctor.nav_model.simulated.body_arcs import _visible_arc_fraction

    body = _body_params(**_LUMPY, center_v=30.3)
    model = _overflow_model(body)
    whole = _whole_lumpy_silhouette(model, body, 100)
    total = int(np.count_nonzero(model._compute_limb_mask_from_body_mask(whole)))
    assert model._arc_inputs is not None
    fraction = _visible_arc_fraction(
        model._arc_inputs,
        total // 2,
        edge_mask=lambda full: model._compute_limb_mask_from_body_mask(full.silhouette),
    )
    assert fraction == pytest.approx((total // 2) / total, abs=1e-12)
