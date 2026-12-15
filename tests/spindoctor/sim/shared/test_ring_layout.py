"""The shared radial layout of the ring feature kinds."""

import pytest
from tests.spindoctor.sim.scenes import (
    ring_system_block,
    typed_ring_feature,
    typed_ring_system,
    typed_scene,
)

from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.idealized_ring import RING_FEATURE_KINDS
from spindoctor.sim.shared.ring_layout import (
    RING_LAYOUT_KINDS,
    ring_feature_layout,
    ring_system_reach_px,
)


def test_every_ring_feature_kind_has_a_layout() -> None:
    """The layout table has one builder for each ring feature kind."""
    assert sorted(RING_LAYOUT_KINDS) == sorted(RING_FEATURE_KINDS)


def test_layout_lengths_are_in_the_callers_unit() -> None:
    """A band's width is its ring-plane pixel width times the caller's scale."""
    feature = typed_ring_feature(
        {'kind': 'ringlet', 'tau': 1.0, 'width_px': 2.5, 'orbit': {'a_px': 10.0}}
    )
    assert ring_feature_layout(feature, scale=3.0, km_per_pixel=1.0).width == 7.5


def test_a_width_in_km_is_divided_by_the_scale() -> None:
    """A band's width in km is km over the ring system's scale, times the caller's scale."""
    system = typed_ring_system(
        {
            'geometry': {'opening_deg_obs': 90.0},
            'features': [
                {'kind': 'ringlet', 'tau': 1.0, 'width_km': 5.0, 'orbit': {'a_km': 1000.0}}
            ],
            'range_km': 1.0e6,
        }
    )
    assert system.features is not None
    assert ring_feature_layout(system.features[0], scale=3.0, km_per_pixel=2.0).width == 7.5


def test_both_sides_read_the_same_layout() -> None:
    """The navigator's view of a feature has the same layout as the rendered feature."""
    feature = {
        'kind': 'ramp',
        'tau': 0.5,
        'width_px': 4.0,
        'side': 'in',
        'orbit': {'a_px': 20.0},
        'navigable': True,
    }
    scene = typed_scene({'random_seed': 0, 'ring_system': ring_system_block(32.0, 32.0, [feature])})
    assert scene.ring_system is not None
    assert scene.ring_system.features is not None
    navigator_view = build_nav_params(scene).ring_system
    assert navigator_view is not None
    assert navigator_view.features is not None
    rendered = ring_feature_layout(scene.ring_system.features[0], scale=1.0, km_per_pixel=1.0)
    assert ring_feature_layout(navigator_view.features[0], scale=1.0, km_per_pixel=1.0) == rendered


def test_the_system_reach_includes_the_radial_modes() -> None:
    """An m = 2 mode of amplitude 20 px moves the outer edge of a ringlet at 90 px to 111 px."""
    system = typed_ring_system(
        {
            'geometry': {'opening_deg_obs': 90.0},
            'features': [
                {
                    'kind': 'ringlet',
                    'tau': 1.0,
                    'width_px': 1.0,
                    'orbit': {
                        'a_px': 90.0,
                        'modes': [{'m': 2, 'amp_px': 20.0, 'peri_deg': 0.0}],
                    },
                }
            ],
            'range_km': 1.0e6,
        }
    )
    assert system.features is not None
    assert ring_system_reach_px(system.features, km_per_pixel=1.0) == pytest.approx(111.0)
