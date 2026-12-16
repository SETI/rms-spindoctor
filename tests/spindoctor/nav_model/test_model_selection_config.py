"""Tests that model selection honors a per-run config override (issue #146)."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from tests.packaged_sections import NavConfigWith
from tests.shims import OopsSeam

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.nav_model.nav_model_body import NavModelBody
from spindoctor.nav_model.nav_model_rings import NavModelRings


class _FakeJupiterObs(OopsSeam):
    """Observation stand-in exposing what ring-model selection inspects."""

    closest_planet = 'JUPITER'
    extdata_shape_vu = (10, 10)
    ext_bp = object()


def _config_with_jupiter_rings(nav_config_with: NavConfigWith) -> Config:
    return nav_config_with(
        {
            'sky': {
                'rings': {
                    'ring_features': {
                        'JUPITER': {
                            'epoch': '2000-01-01 12:00:00',
                            'fade_width_pix': 100.0,
                            'min_allowed_fade_width_pix': 3.0,
                            'min_feature_pixels': 2.0,
                            'features': {},
                        }
                    }
                }
            }
        }
    )


def test_rings_selection_defaults_to_no_jupiter_model() -> None:
    # The bundled defaults carry no Jupiter ring catalog, so no model applies.
    instances = NavModelRings.instances_for_obs(cast(Any, _FakeJupiterObs()), config=DEFAULT_CONFIG)
    assert instances == []


def test_rings_selection_honors_config_override(nav_config_with: NavConfigWith) -> None:
    # A per-run override that adds a Jupiter ring catalog must change which
    # models are instantiated, not just how the instances behave.
    config = _config_with_jupiter_rings(nav_config_with)
    instances = NavModelRings.instances_for_obs(cast(Any, _FakeJupiterObs()), config=config)
    assert len(instances) == 1
    assert instances[0].name == 'rings:JUPITER'
    assert instances[0]._config is config


class _FakeSaturnObs(OopsSeam):
    """Observation stand-in with an inventory for body-model selection."""

    closest_planet = 'saturn'

    def inventory(self, body_list: list[str], return_type: str = 'full') -> dict[str, Any]:
        """Report every requested body as present in the FOV."""
        del return_type
        entry = {'center_uv': np.array([5.0, 5.0]), 'u_pixel_size': 4.0, 'v_pixel_size': 4.0}
        return dict.fromkeys(body_list, entry)

    def inventory_body_in_extfov(self, entry: dict[str, Any]) -> bool:
        """Every reported body is inside the extended FOV."""
        del entry
        return True


def _config_with_titan_only_satellites(nav_config_with: NavConfigWith) -> Config:
    # List values replace wholesale on merge, so this shrinks Saturn's
    # satellite catalog to a single body.
    return nav_config_with({'sky': {'satellites': {'SATURN': ['TITAN']}}})


def test_body_selection_uses_config_satellite_catalog(nav_config_with: NavConfigWith) -> None:
    # The satellite catalog in the supplied config decides which bodies are
    # even considered.  Titan is handled as a special opaque-atmosphere case,
    # so it never builds a shape-based NavModelBody even when it is the only
    # satellite: only Saturn remains.
    config = _config_with_titan_only_satellites(nav_config_with)
    instances = NavModelBody.instances_for_obs(cast(Any, _FakeSaturnObs()), config=config)
    assert sorted(m.name for m in instances) == ['body:SATURN']
    default_instances = NavModelBody.instances_for_obs(
        cast(Any, _FakeSaturnObs()), config=DEFAULT_CONFIG
    )
    assert len(default_instances) > len(instances)


def test_candidate_bodies_normalizes_a_lowercase_planet(nav_config_with: NavConfigWith) -> None:
    # A frame that reports its closest planet in lower case still gets the planet in the
    # configuration's upper case, followed by that planet's satellites.
    config = _config_with_titan_only_satellites(nav_config_with)
    names = _FakeSaturnObs().candidate_bodies(config)
    assert names == ['SATURN', 'TITAN']


def test_body_selection_threads_config_to_instances(nav_config_with: NavConfigWith) -> None:
    # The selection stage and the constructed instances must share the same
    # per-run config object.
    config = _config_with_jupiter_rings(nav_config_with)
    instances = NavModelBody.instances_for_obs(cast(Any, _FakeSaturnObs()), config=config)
    assert len(instances) > 0
    assert all(m._config is config for m in instances)
