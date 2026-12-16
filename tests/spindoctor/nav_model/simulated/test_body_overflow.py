"""The simulated body model's silhouette overflow.

The overflow is the share of the whole predicted silhouette that falls outside the
frame.  It decides the body's disc and blob features, as the SPICE-backed model's
overflow does.
"""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from tests.shims import bare_nav_context
from tests.spindoctor.nav_model.simulated.body_fixtures import SIZE, body_feature_types, small_obs
from tests.spindoctor.nav_model.simulated.test_body import _body_params, _ideal, _mesh_params

from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.shared.body_view import BodyView

# ---------------------------------------------------------------------------
# Silhouette overflow: the SPICE-backed model's BODY_DISC and BODY_BLOB gates.
# ---------------------------------------------------------------------------


# The phase angle of the standard obs's Sun, which lights every body in these tests.
_SUN_PHASE_RAD = math.radians(45.0)


def _sphere(center_u: float) -> dict[str, Any]:
    """A 60 px lit sphere centered on the frame's middle row at ``center_u``."""
    return _body_params(
        name='MIMAS',
        semi_a_px=30.0,
        semi_b_px=30.0,
        semi_c_px=30.0,
        center_u=center_u,
    )


def _overflow_model(body_params: dict[str, Any]) -> NavModelBodySimulated:
    """The built model for ``body_params`` on the standard obs."""
    body = _ideal(body_params)
    obs = small_obs()
    model = NavModelBodySimulated('body', obs, body.name_at(0), body, sun=obs.nav_params.sun)
    model.create_model()
    return model


@pytest.mark.parametrize(
    'body_params',
    [_sphere(SIZE / 2.0 + 0.3), _mesh_params()],
    ids=['sphere', 'mesh'],
)
def test_a_framed_body_has_zero_overflow(body_params: dict[str, Any]) -> None:
    """A body wholly inside the frame overflows by exactly 0."""
    assert _overflow_model(body_params)._overflow_fraction == 0.0


def test_a_body_centered_on_the_frame_edge_overflows_by_half() -> None:
    """A sphere centered on the left edge has about half its silhouette off frame."""
    assert _overflow_model(_sphere(0.0))._overflow_fraction == pytest.approx(0.5, abs=0.02)


def test_a_body_half_off_the_frame_withholds_its_disc_and_blob() -> None:
    """Past both overflow limits the model emits neither a disc nor a blob."""
    types = body_feature_types(small_obs(), _ideal(_sphere(0.0)))
    assert 'BODY_DISC' not in types
    assert 'BODY_BLOB' not in types


def test_a_slightly_clipped_body_keeps_its_disc_and_withholds_its_blob() -> None:
    """About 11 percent off frame is under the disc limit and over the blob limit."""
    model = _overflow_model(_sphere(20.0))
    assert 0.05 < model._overflow_fraction < 0.3
    types = [f.feature_type.name for f in model.to_features(bare_nav_context(small_obs()))]
    assert 'BODY_DISC' in types
    assert 'BODY_BLOB' not in types


def test_the_disc_reports_its_overflow() -> None:
    """The emitted disc carries the model's overflow fraction in its geometry."""
    model = _overflow_model(_sphere(20.0))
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
    full = _overflow_model(body)._overflow_fraction
    sizes: list[int] = []
    original = NavModelBodySimulated._render_prediction

    def recording(self: NavModelBodySimulated, *args: Any, **kwargs: Any) -> Any:
        size = kwargs.get('size')
        if size is not None:
            sizes.append(max(size))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module, '_OVERFLOW_CANVAS_MAX_PX', 128)
    monkeypatch.setattr(NavModelBodySimulated, '_render_prediction', recording)
    bounded = _overflow_model(body)._overflow_fraction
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
        _SUN_PHASE_RAD,
        size=(SIZE + 2 * pad, SIZE + 2 * pad),
        center=(body['center_v'] + pad, body['center_u'] + pad),
    ).silhouette
    inside = whole[pad : pad + SIZE, pad : pad + SIZE]
    expected = 1.0 - np.count_nonzero(inside) / np.count_nonzero(whole)
    assert model._overflow_fraction == pytest.approx(expected, abs=1e-12)


# A mesh body at the largest lumpiness a scene allows, on the seed (of the first 400)
# whose outline reaches farthest, 1.62 times its radius.  The model used to size its
# canvas as 2 * ceil(1.5 * longest semi-axis) + 16 px square, a half-width of
# 1.5 * 300 + 8 = 458 px.  At 300 px the outline's longest row or column extent from
# its center is about 476 px, past that half-width by about 18 px; a
# smaller body would reach 1.62 times its radius and still fit the margin.
_LUMPY: dict[str, Any] = {
    'name': 'MIMAS',
    'shape_model': 'polyhedral_mesh',
    'semi_a_px': 300.0,
    'semi_b_px': 300.0,
    'semi_c_px': 300.0,
    'mesh_lumpiness': 1.0,
    'mesh_seed': 303,
}


# Padding that holds the whole lumpy silhouette (reach about 490 px) around the frame.
_LUMPY_PAD = 520

# Half-width of the canvas the model used to draw, from the formula above.
_OLD_CANVAS_HALF_PX = (math.ceil(2.0 * 1.5 * _LUMPY['semi_a_px']) + 16) / 2.0


def _whole_lumpy_silhouette(model: NavModelBodySimulated, body: dict[str, Any], pad: int) -> Any:
    """The lumpy body drawn on the frame padded by ``pad`` px on every side."""
    return model._render_prediction(
        _SUN_PHASE_RAD,
        size=(SIZE + 2 * pad, SIZE + 2 * pad),
        center=(body['center_v'] + pad, body['center_u'] + pad),
    ).silhouette


def test_a_lumpy_mesh_reaches_past_its_old_canvas() -> None:
    """A row or column extent of the silhouette passes the former canvas's half-width."""
    body = _body_params(**_LUMPY, center_v=30.3)
    pad = _LUMPY_PAD
    whole = _whole_lumpy_silhouette(_overflow_model(body), body, pad)
    rows, cols = np.nonzero(whole)
    center_v = body['center_v'] + pad
    center_u = body['center_u'] + pad
    extent = max(
        center_v - rows.min(),
        rows.max() + 1 - center_v,
        center_u - cols.min(),
        cols.max() + 1 - center_u,
    )
    assert extent > _OLD_CANVAS_HALF_PX + 10.0


def test_a_lumpy_mesh_counts_its_whole_silhouette_in_its_overflow() -> None:
    """A lumpy mesh near the frame edge reports the overflow of its whole silhouette.

    The reference draws the same prediction on the frame padded by 520 px on every
    side and counts the share of it outside the frame.
    """
    body = _body_params(**_LUMPY, center_v=12.3)
    model = _overflow_model(body)
    pad = _LUMPY_PAD
    whole = _whole_lumpy_silhouette(model, body, pad)
    inside = whole[pad : pad + SIZE, pad : pad + SIZE]
    expected = 1.0 - np.count_nonzero(inside) / np.count_nonzero(whole)
    assert expected > 0.0
    assert model._overflow_fraction == pytest.approx(expected, abs=1e-12)


def test_a_lumpy_mesh_measures_its_visible_arc_against_its_whole_limb() -> None:
    """The visible-arc fraction divides by the limb length of the whole silhouette."""
    from spindoctor.nav_model.simulated.body_arcs import _visible_arc_fraction

    # The center sits on a whole pixel, the sub-pixel phase of the canvas the arc fraction
    # draws the whole body on (a 986 px canvas centered at 493), so both limb counts agree.
    # See issue 1538 for the counts disagreeing at other sub-pixel phases.
    body = _body_params(**_LUMPY, center_v=30.0, center_u=30.0)
    model = _overflow_model(body)
    whole = _whole_lumpy_silhouette(model, body, _LUMPY_PAD)
    total = int(np.count_nonzero(model._compute_limb_mask_from_body_mask(whole)))
    assert model._arc_inputs is not None
    fraction = _visible_arc_fraction(
        model._arc_inputs,
        total // 2,
        edge_mask=lambda full: model._compute_limb_mask_from_body_mask(full.silhouette),
    )
    assert fraction == pytest.approx((total // 2) / total, abs=1e-12)


def test_an_arc_of_a_body_with_an_unbounded_silhouette_is_not_drawn_whole() -> None:
    """A body whose cone of sight reaches the horizon scores 1.0 without a whole render.

    The body's perspective reach is the whole grid, so the canvas that would hold the
    whole silhouette is billions of pixels wide.  The test fails if the render is called.
    """
    from spindoctor.nav_model.simulated.body_arcs import _visible_arc_fraction

    body = _body_params(**_LUMPY, center_v=30.0, center_u=30.0)
    model = _overflow_model(body)
    assert model._arc_inputs is not None
    inputs = dataclasses.replace(
        model._arc_inputs,
        view=BodyView(10.0),
        render=lambda *args, **kwargs: pytest.fail('the whole silhouette was rendered'),
    )
    assert _visible_arc_fraction(inputs, 5, edge_mask=lambda full: full.silhouette) == 1.0


def test_an_arc_of_a_body_wider_than_the_canvas_cap_is_counted_on_a_downscaled_render() -> None:
    """A mesh whose whole silhouette needs a 12,000 px canvas is drawn at a fraction of its size.

    The rasterizer works on a grid four times as wide as the canvas.  A canvas that wide
    needs tens of gigabytes.  The render is asked for a canvas within the cap, of a body
    shrunk by the same factor.  The edge count is scaled back.
    """
    from spindoctor.nav_model.simulated.body_arcs import _ARC_CANVAS_MAX_PX, _visible_arc_fraction
    from spindoctor.nav_model.simulated.predicted_body import PredictedBody

    body = _body_params(**dict(_LUMPY, semi_a_px=4000.0, semi_b_px=4000.0, semi_c_px=4000.0))
    model = _overflow_model(body)
    assert model._arc_inputs is not None
    calls: list[tuple[tuple[int, int] | None, float | None, float]] = []

    def render(
        phase_angle_rad: float,
        *,
        size: tuple[int, int] | None = None,
        center: tuple[float, float] | None = None,
        params: IdealizedBody | None = None,
        view_scale: float = 1.0,
    ) -> PredictedBody:
        assert params is not None
        assert size is not None
        calls.append((size, params.semi_a_px, view_scale))
        edge = np.zeros(size, dtype=bool)
        edge[0, :10] = True
        zeros = np.zeros(size)
        return PredictedBody(image=zeros, coverage=zeros, silhouette=edge, lit=edge)

    inputs = dataclasses.replace(model._arc_inputs, render=render)
    fraction = _visible_arc_fraction(inputs, 5, edge_mask=lambda full: full.silhouette)
    ((size, semi_a, view_scale),) = calls
    assert size is not None
    assert semi_a is not None
    assert max(size) <= _ARC_CANVAS_MAX_PX
    assert semi_a * (1.0 / view_scale) == pytest.approx(4000.0)
    # The edge has 10 pixels on the downscaled canvas.  The whole edge has 10 times the factor.
    assert fraction == pytest.approx(5.0 / (10.0 * round(1.0 / view_scale)))


def test_a_body_with_an_unbounded_silhouette_overflows_by_one_without_a_render() -> None:
    """A body whose cone of sight reaches the horizon overflows by 1 without a render.

    Shrinking an unbounded silhouette by the factor that fits the canvas cap leaves
    every triangle too small to rasterize.  A render would count an empty
    silhouette and report an overflow of 0.  The test fails if the render is called.
    """
    model = _overflow_model(_sphere(SIZE / 2.0))
    model._view_of = lambda body: BodyView(10.0)  # type: ignore[method-assign]
    model._render_prediction = lambda *args, **kwargs: pytest.fail('a silhouette was rendered')  # type: ignore[method-assign]
    overflow = model._silhouette_overflow_fraction(100, _SUN_PHASE_RAD, SIZE / 2.0, SIZE / 2.0)
    assert overflow == 1.0
