"""The NavModel registry and the builder's choice of model classes.

``build_models_for_obs`` asks a registered class for instances only when the class's
``inputs`` matches the observation's ``model_source``.  These tests record which
classes the builder asks, so they need no SPICE geometry and no rendered scene.
"""

from types import SimpleNamespace
from typing import cast

import pytest
from tests.packaged_sections import NavConfigWith

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.nav_model import NavModel, build_models_for_obs, nav_model_body
from spindoctor.nav_model.body_shape import load_body_shape
from spindoctor.nav_model.nav_model_body import NavModelBody
from spindoctor.nav_model.stars.nav_model_stars import NavModelStars
from spindoctor.obs import ObsSnapshotInst


def _classes_asked(
    monkeypatch: pytest.MonkeyPatch,
    model_source: str,
    *,
    has_oops_bodies: bool,
    has_oops_rings: bool = False,
) -> list[str]:
    """Return the shipped model classes the builder asks for an observation.

    Parameters:
        monkeypatch: Replaces each registered class's ``instances_for_obs`` with a
            recorder for the duration of the test.
        model_source: The observation's ``model_source``.
        has_oops_bodies: Whether oops holds the observation's bodies.
        has_oops_rings: Whether the production ring model navigates the observation.

    Returns:
        The names of the shipped classes asked, in registry order.
    """
    asked: list[str] = []

    def _record(
        cls: type[NavModel], obs: ObsSnapshotInst, *, config: Config | None = None
    ) -> list[NavModel]:
        del obs, config
        asked.append(cls.__name__)
        return []

    registry = NavModel._registry
    shipped = {cls.__name__ for cls in registry if cls.__module__.startswith('spindoctor.')}
    for cls in registry:
        monkeypatch.setattr(cls, 'instances_for_obs', classmethod(_record))
    build_models_for_obs(
        cast(
            ObsSnapshotInst,
            SimpleNamespace(
                model_source=model_source,
                config=DEFAULT_CONFIG,
                has_oops_bodies=has_oops_bodies,
                has_oops_rings=has_oops_rings,
                star_catalog_names=lambda config: (
                    ('sim',) if model_source == 'scene_view' else ('ucac4',)
                ),
            ),
        )
    )
    return [name for name in asked if name in shipped]


def test_scene_view_observation_asks_the_star_model_and_the_simulated_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated frame is given the production star model and the simulated models."""
    assert _classes_asked(monkeypatch, 'scene_view', has_oops_bodies=False) == [
        'NavModelStars',
        'NavModelBodySimulated',
        'NavModelRingsSimulated',
    ]


def test_scene_view_observation_with_oops_rings_also_asks_the_production_ring_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated frame whose ring plane is in oops is also given the production ring model."""
    assert _classes_asked(monkeypatch, 'scene_view', has_oops_bodies=True, has_oops_rings=True) == [
        'NavModelStars',
        'NavModelBody',
        'NavModelBodySimulated',
        'NavModelRings',
        'NavModelRingsSimulated',
        'NavModelTitan',
    ]


def test_scene_view_observation_with_oops_bodies_also_asks_the_production_body_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulated frame whose bodies are in oops is also given the production body model."""
    assert _classes_asked(monkeypatch, 'scene_view', has_oops_bodies=True) == [
        'NavModelStars',
        'NavModelBody',
        'NavModelBodySimulated',
        'NavModelRingsSimulated',
        'NavModelTitan',
    ]


def test_spice_observation_asks_only_the_production_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real frame's models come from the classes that work from SPICE geometry."""
    assert _classes_asked(monkeypatch, 'spice', has_oops_bodies=True, has_oops_rings=True) == [
        'NavModelStars',
        'NavModelBody',
        'NavModelRings',
        'NavModelTitan',
    ]


def test_concrete_model_must_set_its_own_inputs() -> None:
    """A registered class that only inherits ``inputs`` is refused at definition.

    The production star model is concrete and builds from SPICE, so a subclass that
    forgot to set ``inputs`` would otherwise be built for every real frame.
    """
    registry_before = list(NavModel._registry)
    with pytest.raises(TypeError, match='_Forgetful must set inputs'):

        class _Forgetful(NavModelStars):
            pass

    assert NavModel._registry == registry_before


def test_models_take_the_observation_configuration(
    monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A body-shape entry in the observation's configuration reaches ``load_body_shape``."""
    config = nav_config_with(
        {'sky': {'bodies': {'shape': {'ZZTESTBODY': {'crater_scale_km': 123.0}}}}}
    )
    obs = cast(
        ObsSnapshotInst,
        SimpleNamespace(
            model_source='spice',
            config=config,
            has_oops_bodies=True,
            has_oops_rings=True,
            body_range_km=lambda name, oops_range_km: oops_range_km,
            star_catalog_names=lambda config: ('ucac4',),
        ),
    )
    for cls in NavModel._registry:
        if cls is not NavModelBody and cls.inputs == 'spice':
            monkeypatch.setattr(
                cls, 'instances_for_obs', classmethod(lambda cls, obs, *, config=None: [])
            )
    monkeypatch.setattr(
        nav_model_body,
        'bodies_in_extfov',
        lambda obs, *, config=None: [('ZZTESTBODY', {'range': 1.0})],
    )
    models = build_models_for_obs(obs)
    assert len(models) == 1
    assert load_body_shape('ZZTESTBODY', config=models[0].config).crater_scale_km == 123.0
    default_obs = cast(
        ObsSnapshotInst,
        SimpleNamespace(
            model_source='spice',
            config=DEFAULT_CONFIG,
            has_oops_bodies=True,
            has_oops_rings=True,
            body_range_km=lambda name, oops_range_km: oops_range_km,
            star_catalog_names=lambda config: ('ucac4',),
        ),
    )
    default_models = build_models_for_obs(default_obs)
    assert default_models[0].config is DEFAULT_CONFIG
    assert load_body_shape('ZZTESTBODY', config=default_models[0].config).crater_scale_km != 123.0
