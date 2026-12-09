"""Tests for the limb-navigation bias harness.

The renderer-validation tests run the simulator body renderer directly (no
navigation, no holdings), so they execute in the plain unit suite and guard
the assumption the sim-based diagnosis rests on: the simulator plants a body
at its requested sub-pixel center without embedding a positional bias.  The
navigation smoke test is marked ``integration`` because it drives the full
model / technique stack.
"""

from __future__ import annotations

import pytest

from tests.integration.limb_bias import (
    build_body_scene,
    compare_model_to_render,
    measure_sim_limb_bias,
    renderer_centroid_offset,
    ridge_inset_phase_zero,
)


@pytest.mark.parametrize('center_v', [100.0, 100.25, 100.5, 100.75])
@pytest.mark.parametrize('center_u', [100.0, 100.4])
def test_renderer_centroid_is_unbiased(center_v: float, center_u: float) -> None:
    """A phase-0 sphere's brightness centroid lands on its geometric center."""
    check = renderer_centroid_offset(center_vu=(center_v, center_u), diameter_px=140.0)
    assert check.centroid_error_mag_px < 0.02


def test_renderer_gradient_ridge_sits_inside_limb() -> None:
    """A Lambert sphere's brightness gradient ridge is inset from the geometric limb.

    A positive inset is the photometric roll-off signature: the steepest-slope
    point that the edge distance transform localizes lies inside the true
    silhouette boundary, so a limb fit that assumes the edge is at the geometry
    is pulled inward on the lit side.  The roll-off is the Lambert law's, so the
    sphere states that law.
    """
    inset = ridge_inset_phase_zero(diameter_px=160.0, photometric_law='lambert')
    assert inset > 0.1


def test_zero_offset_scene_has_finite_bias() -> None:
    """A noise-free integer-offset scene yields a finite error under half a pixel.

    Rendered at a whole-pixel offset there is no interpolation of the observed
    image, so any error is the pure edge-model component.  The scene states the
    Lambert law, the one the production body model assumes, so the error is the limb
    technique's own and carries no photometric mismatch.
    """
    scene = build_body_scene(
        diameter_px=160.0,
        phase_deg=30.0,
        illumination_deg=25.0,
        offset_vu=(0.0, 0.0),
    )
    scene['bodies'][0]['photometric_law'] = 'lambert'
    sample = measure_sim_limb_bias(scene)
    assert sample.error_vu is not None
    assert sample.error_mag_px is not None
    assert sample.error_mag_px < 0.5


def test_photometric_law_mismatch_pulls_the_limb_fit() -> None:
    """A body drawn with a law the production model does not assume is fit worse.

    The production body model predicts the brightness with the Lambert law.  The
    default simulated law brightens the lit limb, so the steepest slope moves from
    where the model puts it and the fit moves by a fraction of a pixel.
    """
    errors = []
    for law in ('lambert', 'lommel_seeliger'):
        scene = build_body_scene(
            diameter_px=120.0, phase_deg=30.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
        )
        scene['bodies'][0]['photometric_law'] = law
        sample = measure_sim_limb_bias(scene)
        assert sample.error_mag_px is not None
        errors.append(sample.error_mag_px)
    assert errors[1] > errors[0] + 0.3


@pytest.mark.integration
def test_sim_limb_navigation_recovers_offset() -> None:
    """The limb technique recovers a planted offset to better than one pixel."""
    scene = build_body_scene(
        diameter_px=160.0,
        phase_deg=30.0,
        illumination_deg=25.0,
        offset_vu=(1.3, -0.7),
    )
    sample = measure_sim_limb_bias(scene)
    assert sample.recovered_offset_vu is not None
    assert sample.error_mag_px is not None
    assert sample.error_mag_px < 1.0


# The renderer's mask counts every pixel the body touches, so it holds the partial pixels
# of the rim that the model's coverage weighs by their share: the model's area is 2-3%
# below the mask's for a body 120 px across, and a rim 0.7 px thick accounts for it.
_RIM_AREA_RATIO_RANGE = (0.96, 1.0)
_CENTROID_TOLERANCE_PX = 0.05
# A reflected or rotated outline keeps the area and the centroid of a centered body and
# loses its shared area; the rim accounts for the 3% the model's weighted edge leaves.
_MIN_OVERLAP_FRACTION = 0.96


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'rotation_z': 30.0, 'sub_observer_lat_deg': 25.0, 'semi_b_px': 45.0},
        {'center_v': 140.0, 'center_u': 110.0},
    ],
    ids=['sphere', 'tilted_ellipsoid', 'off_center'],
)
def test_production_model_limb_matches_rendered_limb(body: dict[str, float]) -> None:
    """The production body model's silhouette matches the rendered one.

    The model is built from the body's published geometry through oops, with no code
    shared with the renderer, so this is a measurement of the two against each other.
    """
    scene = build_body_scene(
        diameter_px=120.0, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    scene['bodies'][0].update(body)
    comparison = compare_model_to_render(scene, 'RHEA')
    assert _RIM_AREA_RATIO_RANGE[0] < comparison.area_ratio < _RIM_AREA_RATIO_RANGE[1]
    assert max(abs(x) for x in comparison.centroid_error_vu) < _CENTROID_TOLERANCE_PX
    assert comparison.overlap_fraction > _MIN_OVERLAP_FRACTION


def test_planted_renderer_outline_error_shows_in_the_comparison() -> None:
    """A radius 0.3 px larger than published, drawn on the image side only, shows.

    The scene draws the body 0.3 px larger than the radius it publishes.  The
    prediction comes from the published geometry alone, so its area stays at the
    published disc's while the rendered body grows by the ring the error adds.
    """
    published = build_body_scene(
        diameter_px=120.0, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    drawn = build_body_scene(
        diameter_px=120.6, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    drawn['bodies'][0]['nav_override'] = {
        'semi_a_px': 60.0,
        'semi_b_px': 60.0,
        'semi_c_px': 60.0,
    }
    honest = compare_model_to_render(published, 'RHEA')
    planted = compare_model_to_render(drawn, 'RHEA')
    assert planted.model_area_px == pytest.approx(honest.model_area_px)
    # A ring 0.3 px thick around a circle of radius 60 px adds about 113 px.
    assert planted.render_area_px - honest.render_area_px > 80.0
