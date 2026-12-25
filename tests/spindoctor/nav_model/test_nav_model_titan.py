"""Tests for ``spindoctor.nav_model.nav_model_titan.NavModelTitan``.

The model is built whenever Titan is inside the extended FOV and always
emits exactly one ``TITAN_LIMB`` feature; frame quality is carried by that
feature's reliability rather than by a decline.  The tests split along the
same seam the code does: the reliability and feature-payload rules are
exercised on directly-constructed :class:`TitanGeometryInputs` with no
observation at all, while the contaminant-mask assembly runs against an
analytic backplane stand-in patched over the module's ``oops`` names.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from tests.packaged_sections import NavConfigWith
from tests.shims import BodyBackplaneData, FakeBackplane, FakeObs

import spindoctor.nav_model.titan_geometry as geometry_module
from spindoctor.config import Config
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import TitanHazeGeometry
from spindoctor.nav_model.nav_model_body import NavModelBody, occluder_mask_for_body
from spindoctor.nav_model.nav_model_titan import (
    NavModelTitan,
    build_titan_feature,
    haze_overlay,
    titan_haze_reliability,
)
from spindoctor.nav_model.titan_geometry import TitanGeometryInputs
from spindoctor.obs import ObsSnapshotInst

_EXTFOV_SHAPE = (200, 200)
_WINDOW_PX = 10.0
_TITAN_RADIUS_KM = 2575.0


# ---------------------------------------------------------------------------
# Geometry-inputs factory (no observation required)
# ---------------------------------------------------------------------------


def _inputs(
    *,
    r_env_px: float = 40.0,
    occluded_fraction: float = 0.0,
    center_vu: tuple[float, float] = (100.0, 100.0),
    phase_deg: float = 30.0,
    theta_rad: float = 0.5,
    axis_degenerate: bool = False,
    filters: tuple[str, ...] = ('CL1', 'CL2'),
    extfov_shape_vu: tuple[int, int] = _EXTFOV_SHAPE,
    extfov_margin_vu: tuple[float, float] = (_WINDOW_PX, _WINDOW_PX),
) -> TitanGeometryInputs:
    """Build a ``TitanGeometryInputs`` with everything but the varied field fixed."""
    return TitanGeometryInputs(
        predicted_center_vu=center_vu,
        r_solid_px=0.9 * r_env_px,
        r_env_px=r_env_px,
        km_per_px=_TITAN_RADIUS_KM / max(0.9 * r_env_px, 1.0e-9),
        phase_deg=phase_deg,
        theta_rad=theta_rad,
        axis_degenerate=axis_degenerate,
        occluded_fraction=occluded_fraction,
        contaminant_mask=None,
        extfov_shape_vu=extfov_shape_vu,
        window_px=max(extfov_margin_vu),
        extfov_margin_vu=extfov_margin_vu,
        bbox_extfov_vu=(60, 60, 141, 141),
        subject_range_km=1.2e6,
        filters=filters,
    )


@pytest.fixture
def config() -> Config:
    """Project configuration carrying the shipped ``titan`` defaults."""
    return Config()


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


def test_reliability_follows_the_diameter_sigmoid(config: Config) -> None:
    """A well-resolved unoccluded envelope scores its sigmoid value.

    With the shipped midpoint of 52 px and scale of 14 px, a 104 px
    envelope sits 52 px above the midpoint.
    """
    reliability, _ = titan_haze_reliability(_inputs(r_env_px=52.0), config=config)
    assert reliability == pytest.approx(1.0 / (1.0 + math.exp(-(104.0 - 52.0) / 14.0)))


def test_reliability_scales_down_with_occlusion(config: Config) -> None:
    """Partial occlusion multiplies the size term by the visible fraction."""
    clean, _ = titan_haze_reliability(_inputs(r_env_px=52.0), config=config)
    occluded, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, occluded_fraction=0.05), config=config
    )
    assert occluded == pytest.approx(clean * 0.95)


@pytest.mark.parametrize(
    ('occluded_fraction', 'crossing_diameter_px'),
    [(0.0, 40.138), (0.10, 42.296)],
    ids=['unoccluded', 'max_permitted_occlusion'],
)
def test_reliability_crosses_the_type_gate_near_the_diameter_floor(
    config: Config, occluded_fraction: float, crossing_diameter_px: float
) -> None:
    """The sigmoid crosses the 0.30 TITAN_LIMB gate just above the hard floor.

    The two gates are deliberately aligned: an envelope barely above the
    40 px emission floor is also barely above the type threshold.  The
    crossing moves up with occlusion, and at the maximum occlusion the
    hard-zero condition permits it is still only 2.2 px above the floor, so
    the band of emit-then-gate frames stays narrow.
    """
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=0.5 * crossing_diameter_px, occluded_fraction=occluded_fraction),
        config=config,
    )
    assert reliability == pytest.approx(0.30, abs=0.005)


def test_reliability_reports_the_envelope_diameter(config: Config) -> None:
    """The breakdown names the diameter that drove the score."""
    _, breakdown = titan_haze_reliability(_inputs(r_env_px=52.0), config=config)
    assert breakdown.titan_envelope_diameter_px == pytest.approx(104.0)


def test_reliability_reports_the_occluded_fraction(config: Config) -> None:
    """The breakdown names the occlusion that drove the score."""
    _, breakdown = titan_haze_reliability(
        _inputs(r_env_px=52.0, occluded_fraction=0.05), config=config
    )
    assert breakdown.titan_occluded_fraction == pytest.approx(0.05)


def test_hard_zero_when_the_envelope_cannot_be_framed(config: Config) -> None:
    """An envelope whose search window leaves the frame scores exactly zero.

    Full visibility is a property of the TRUE position, so the disc is
    dilated by the search window before the containment test: a body 45 px
    from the edge with a 40 px envelope and a 10 px window fails.
    """
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, center_vu=(52.0, 100.0)), config=config
    )
    assert reliability == 0.0


def test_framed_envelope_is_not_hard_zeroed(config: Config) -> None:
    """The same envelope one pixel further inside the frame scores normally."""
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, center_vu=(63.0, 100.0)), config=config
    )
    assert reliability > 0.0


def test_visibility_dilation_uses_each_axis_own_margin(config: Config) -> None:
    """An envelope clearing the detector on both axes scores normally.

    The margins here are deliberately unequal (5 rows against 40 columns,
    the shape a Cassini NAC has).  The body center sits at row 60 of the
    EXTENDED frame, so it is 55 px inside the detector's top edge, and its
    52 px envelope clears that edge by 3 px.  Dilating the row axis by the
    40 px column margin instead would demand 92 px and fail the frame for
    no physical reason.
    """
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, center_vu=(60.0, 100.0), extfov_margin_vu=(5.0, 40.0)),
        config=config,
    )
    assert reliability > 0.0


def test_visibility_still_hard_zeroes_when_an_axis_is_clipped(config: Config) -> None:
    """The same body four pixels nearer the top edge fails the row test.

    At row 56 of the extended frame the center is 51 px inside the
    detector's top edge, one pixel less than the envelope radius, so the
    envelope genuinely crosses it.
    """
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, center_vu=(56.0, 100.0), extfov_margin_vu=(5.0, 40.0)),
        config=config,
    )
    assert reliability == 0.0


def test_hard_zero_when_occlusion_exceeds_the_maximum(config: Config) -> None:
    """Occlusion past ``max_occluded_fraction`` scores exactly zero."""
    reliability, _ = titan_haze_reliability(
        _inputs(r_env_px=52.0, occluded_fraction=0.11), config=config
    )
    assert reliability == 0.0


def test_hard_zero_when_the_envelope_is_too_small(config: Config) -> None:
    """An envelope below ``min_envelope_diameter_px`` scores exactly zero."""
    reliability, _ = titan_haze_reliability(_inputs(r_env_px=19.0), config=config)
    assert reliability == 0.0


def test_hard_zero_breakdown_still_reports_its_cause(config: Config) -> None:
    """A hard-zeroed feature still names the quantity that zeroed it."""
    _, breakdown = titan_haze_reliability(_inputs(r_env_px=19.0), config=config)
    assert breakdown.titan_envelope_diameter_px == pytest.approx(38.0)


def test_zero_radius_geometry_is_hard_zeroed(config: Config) -> None:
    """The degenerate-geometry default (zero radii) scores exactly zero."""
    degenerate = _inputs(r_env_px=0.0)
    reliability, _ = titan_haze_reliability(degenerate, config=config)
    assert reliability == 0.0


# ---------------------------------------------------------------------------
# Feature payload
# ---------------------------------------------------------------------------


def test_feature_uses_the_documented_identity(config: Config) -> None:
    """The feature id follows the ``<type_lc>:<scope>`` convention."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.feature_id == 'titan_limb:TITAN'


def test_feature_declares_its_usable_type(config: Config) -> None:
    """The feature is consumable only as TITAN_LIMB."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.usable_types == frozenset({NavFeatureType.TITAN_LIMB})


def test_feature_records_its_source_model(config: Config) -> None:
    """The emitting model's name travels with the feature."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.source_model == 'titan:TITAN'


def test_feature_attributes_itself_to_the_body(config: Config) -> None:
    """Body attribution reads off the flags dataclass, not the feature id."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.body_name == 'TITAN'


def test_feature_geometry_carries_the_symmetry_axis(config: Config) -> None:
    """The geometry payload hands the technique the axis the model derived."""
    feature = build_titan_feature(
        _inputs(theta_rad=0.75), source_model='titan:TITAN', config=config
    )
    assert isinstance(feature.geometry, TitanHazeGeometry)
    assert feature.geometry.sun_angle_rad == pytest.approx(0.75)


def test_surface_window_filter_flag_fires_for_a_methane_window(config: Config) -> None:
    """A filter that sees through to the surface sets the flag."""
    feature = build_titan_feature(
        _inputs(filters=('CB3', 'CL2')), source_model='titan:TITAN', config=config
    )
    assert feature.flags.surface_window_filter is True  # type: ignore[union-attr]


def test_surface_window_filter_flag_is_clear_for_a_clear_filter(config: Config) -> None:
    """A filter that does not reach the surface leaves the flag clear."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.flags.surface_window_filter is False  # type: ignore[union-attr]


def test_an_observation_naming_each_wheel_reports_each_filter_once() -> None:
    """The two wheels' names are the filters; the combined name repeats them."""
    obs = SimpleNamespace(filter1='CL1', filter2='CB3', filter='CB3')
    assert geometry_module._filter_names(cast(ObsSnapshotInst, obs)) == ('CL1', 'CB3')


def test_high_phase_flag_fires_above_the_threshold(config: Config) -> None:
    """A crescent-phase frame is flagged for its thin sunward arc."""
    feature = build_titan_feature(
        _inputs(phase_deg=160.0), source_model='titan:TITAN', config=config
    )
    assert feature.flags.high_phase is True  # type: ignore[union-attr]


def test_high_phase_flag_is_clear_at_moderate_phase(config: Config) -> None:
    """A moderate-phase frame is not flagged."""
    feature = build_titan_feature(_inputs(), source_model='titan:TITAN', config=config)
    assert feature.flags.high_phase is False  # type: ignore[union-attr]


def test_high_phase_threshold_is_configurable(nav_config_with: NavConfigWith) -> None:
    """Lowering sky.titan.navigation.high_phase_deg moves the flag's threshold."""
    config = nav_config_with({'sky': {'titan': {'navigation': {'high_phase_deg': 90.0}}}})
    feature = build_titan_feature(
        _inputs(phase_deg=120.0), source_model='titan:TITAN', config=config
    )
    assert feature.flags.high_phase is True  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------


def _titan_only_config(nav_config_with: NavConfigWith) -> Config:
    """Configuration whose Saturn satellite list contains Titan alone."""
    return nav_config_with(_satellites_override(('TITAN',)))


def _inventory_entry(
    center_vu: tuple[float, float], half_size_px: float, range_km: float
) -> dict[str, Any]:
    """Build an inventory record for a body of the given center and size."""
    return {
        'u_min_unclipped': center_vu[1] - half_size_px,
        'u_max_unclipped': center_vu[1] + half_size_px,
        'v_min_unclipped': center_vu[0] - half_size_px,
        'v_max_unclipped': center_vu[0] + half_size_px,
        'u_pixel_size': 2.0 * half_size_px,
        'v_pixel_size': 2.0 * half_size_px,
        'range': range_km,
        'center_uv': np.array([center_vu[1], center_vu[0]]),
    }


def test_titan_model_built_for_titan_in_fov(nav_config_with: NavConfigWith) -> None:
    """Titan in the FOV builds one active NavModelTitan."""
    config = _titan_only_config(nav_config_with)
    obs = FakeObs(
        data=np.zeros((120, 120)),
        closest_planet='SATURN',
        inventory_records={'TITAN': _inventory_entry((60.0, 60.0), 30.0, 1.2e6)},
    )
    instances = NavModelTitan.instances_for_obs(cast(Any, obs), config=config)
    assert [m.name for m in instances] == ['titan:TITAN']


def test_body_model_excludes_titan(nav_config_with: NavConfigWith) -> None:
    """The shape-based body model builds nothing for Titan."""
    config = _titan_only_config(nav_config_with)
    obs = FakeObs(
        data=np.zeros((120, 120)),
        closest_planet='SATURN',
        inventory_records={'TITAN': _inventory_entry((60.0, 60.0), 30.0, 1.2e6)},
    )
    instances = NavModelBody.instances_for_obs(cast(Any, obs), config=config)
    assert all('TITAN' not in m.name.upper() for m in instances)


# ---------------------------------------------------------------------------
# Analytic geometry scene
# ---------------------------------------------------------------------------


class _Pair:
    """Stand-in for the ``polymath.Pair`` a meshgrid exposes as ``uv``."""

    def __init__(self, vals: np.ndarray) -> None:
        self.vals = vals


class _BoxMeshgrid:
    """Meshgrid stand-in materializing the ``(u, v)`` of every box sample.

    Mirrors ``oops.Meshgrid.for_fov`` closely enough for the model's
    coordinate arithmetic: one sample per pixel center over the requested
    nominal-frame box, indexed ``(v, u)``.
    """

    def __init__(
        self, origin: tuple[float, float], limit: tuple[float, float], undersample: int = 1
    ) -> None:
        step = float(max(1, undersample))
        us = np.arange(origin[0], limit[0] + 0.5, step, dtype=np.float64)
        vs = np.arange(origin[1], limit[1] + 0.5, step, dtype=np.float64)
        uu, vv = np.meshgrid(us, vs, indexing='xy')
        self.us = us
        self.vs = vs
        self.uu = uu
        self.vv = vv
        self.uv = _Pair(np.stack([uu, vv], axis=-1))

    @classmethod
    def for_fov(
        cls,
        fov: Any,
        *,
        origin: tuple[float, float],
        limit: tuple[float, float],
        oversample: tuple[int, int] = (1, 1),
        undersample: int = 1,
        swap: bool = False,
    ) -> _BoxMeshgrid:
        """Mirror the ``oops.Meshgrid.for_fov`` factory signature."""
        return cls(origin, limit, undersample)


class _MaskedArray:
    """Minimal stand-in for the masked array a backplane Scalar exposes."""

    def __init__(self, values: np.ndarray, mask: np.ndarray) -> None:
        self._values = values
        self._mask = mask

    def filled(self, fill: Any) -> np.ndarray:
        """Return the values with masked entries replaced by ``fill``."""
        return np.where(self._mask, fill, self._values)


class _Scalar:
    """Minimal stand-in for the ``polymath.Scalar`` a backplane returns."""

    def __init__(self, values: np.ndarray, mask: np.ndarray) -> None:
        self.vals = values
        self.mvals = _MaskedArray(values, mask)
        self._mask = mask

    def expand_mask(self) -> _Scalar:
        """Return self; the shim always carries a full-shape mask."""
        return self

    @property
    def mask(self) -> np.ndarray:
        """Boolean array marking invalid samples."""
        return self._mask


class _SceneBackplane:
    """Analytic backplane over a box meshgrid: one lit body, one occluder, rings.

    ``incidence_angle`` puts its minimum exactly at the planted sub-solar
    pixel, so the model's minimum-incidence axis rule has a known answer.
    """

    sub_solar_offset_vu: tuple[float, float] = (0.0, 0.0)
    titan_center_vu: tuple[float, float] = (60.5, 60.5)
    titan_radius_px: float = 26.0
    occluder_center_vu: tuple[float, float] | None = None
    occluder_radius_px: float = 10.0
    ring_radius_at_u: float | None = None
    ring_distance_km: float = 1.0e9

    def __init__(self, obs: Any, *, meshgrid: _BoxMeshgrid) -> None:
        self._mg = meshgrid

    def incidence_angle(self, body_name: str) -> _Scalar:
        """Return incidence rising with distance from the sub-solar pixel.

        Every position here is a field-of-view coordinate, the same frame
        the meshgrid samples and the same frame the model builds its
        predicted center in.  No half-pixel adjustment is applied: baking
        one in would hide a frame mismatch between the two ends of the
        angle the model computes.
        """
        center_v, center_u = self.titan_center_vu
        off_body = np.hypot(self._mg.vv - center_v, self._mg.uu - center_u) > self.titan_radius_px
        sun_v = center_v + self.sub_solar_offset_vu[0]
        sun_u = center_u + self.sub_solar_offset_vu[1]
        values = np.hypot(self._mg.vv - sun_v, self._mg.uu - sun_u)
        return _Scalar(values, off_body)

    def where_in_front(self, sibling_name: str, body_name: str) -> _Scalar:
        """Return the planted occluder silhouette, or nothing when unplanted."""
        if self.occluder_center_vu is None:
            hidden = np.zeros(self._mg.vv.shape, dtype=bool)
        else:
            hidden = (
                np.hypot(
                    self._mg.vv - self.occluder_center_vu[0],
                    self._mg.uu - self.occluder_center_vu[1],
                )
                <= self.occluder_radius_px
            )
        return _Scalar(hidden, np.zeros(hidden.shape, dtype=bool))

    def ring_radius(self, ring_target: str) -> _Scalar:
        """Return a ring-plane radius ramp, all-masked when rings are unplanted."""
        shape = self._mg.vv.shape
        if self.ring_radius_at_u is None:
            return _Scalar(np.zeros(shape), np.ones(shape, dtype=bool))
        values = np.full(shape, self.ring_radius_at_u, dtype=np.float64)
        return _Scalar(values, np.zeros(shape, dtype=bool))

    def distance(self, ring_target: str, direction: str = 'dep') -> _Scalar:
        """Return the constant ring-intercept distance."""
        shape = self._mg.vv.shape
        return _Scalar(np.full(shape, self.ring_distance_km), np.zeros(shape, dtype=bool))


def _scene_obs(
    *,
    titan_entry: dict[str, Any],
    extra: dict[str, dict[str, Any]],
    obs_class: type[FakeObs] = FakeObs,
) -> FakeObs:
    """Build the FakeObs the contaminant-mask tests share.

    Parameters:
        titan_entry: Titan's inventory record.
        extra: Inventory records of the other bodies in the scene, by name.
        obs_class: The observation class to build; a subclass of ``FakeObs``
            when a test needs one of its attributes to misbehave.
    """
    records = {'TITAN': titan_entry}
    records.update(extra)
    body = BodyBackplaneData(
        body_mask=np.ones((120, 120), dtype=bool),
        incidence_rad=np.zeros((120, 120)),
        default_resolution_km_px=_TITAN_RADIUS_KM / 26.0,
        center_phase_rad=math.radians(30.0),
    )
    return obs_class(
        data=np.zeros((120, 120)),
        extfov_margin_vu=(10, 10),
        closest_planet='SATURN',
        ext_bp=cast(Any, FakeBackplane(per_body={'TITAN': body})),
        inventory_records=records,
    )


@pytest.fixture
def scene(monkeypatch: pytest.MonkeyPatch) -> type[_SceneBackplane]:
    """Patch the module's oops names onto the analytic scene and return it."""

    class _Scene(_SceneBackplane):
        pass

    monkeypatch.setattr(geometry_module, 'Meshgrid', _BoxMeshgrid)
    monkeypatch.setattr(geometry_module, 'Backplane', _Scene)
    monkeypatch.setattr(FakeObs, 'oops_radius_km', lambda self, name: _TITAN_RADIUS_KM)
    monkeypatch.setattr(geometry_module, 'stars_in_extfov', lambda *a, **k: [])
    return _Scene


def _geometry(obs: FakeObs, config: Config) -> TitanGeometryInputs:
    """Run the model's observation-side geometry extraction."""
    model = NavModelTitan.instances_for_obs(cast(Any, obs), config=config)[0]
    model.create_model()
    return cast(NavModelTitan, model).geometry_inputs


# ---------------------------------------------------------------------------
# Every stage propagates its leaf failure
# ---------------------------------------------------------------------------


class _PlantedExtfovObs(FakeObs):
    """FakeObs whose extended-FOV shape raises the planted fault, if any."""

    extfov_fault: Exception | None = None

    @property
    def extdata_shape_vu(self) -> tuple[int, int]:
        """Raise the planted fault, or report the shape when none is planted."""
        if self.extfov_fault is not None:
            raise self.extfov_fault
        return super().extdata_shape_vu


_FaultPlanter = Callable[[FakeObs, type[_SceneBackplane], pytest.MonkeyPatch, Exception], None]
"""Installs one fault at the leaf call of one geometry stage."""


def _raiser(fault: Exception) -> Callable[..., Any]:
    """Return a callable of any signature that raises ``fault``."""

    def _raise(*args: Any, **kwargs: Any) -> Any:
        raise fault

    return _raise


def _plant_extfov_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the observation's extended-FOV shape."""
    monkeypatch.setattr(obs, 'extfov_fault', fault)


def _plant_center_resolution_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the extended backplane's center resolution."""
    monkeypatch.setattr(obs.ext_bp, 'center_resolution', _raiser(fault))


def _plant_incidence_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the incidence backplane."""
    monkeypatch.setattr(scene, 'incidence_angle', _raiser(fault))


def _plant_ring_radius_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the ring-radius backplane."""
    monkeypatch.setattr(scene, 'ring_radius', _raiser(fault))


def _plant_second_backplane_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the mask-box backplane, the second one the geometry builds."""
    builds = itertools.count(1)
    original_init = scene.__init__

    def _init(self: _SceneBackplane, obs_: Any, *, meshgrid: _BoxMeshgrid) -> None:
        if next(builds) == 2:
            raise fault
        original_init(self, obs_, meshgrid=meshgrid)

    monkeypatch.setattr(scene, '__init__', _init)


def _plant_star_query_fault(
    obs: FakeObs, scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """Fail the star-catalog query."""
    monkeypatch.setattr(geometry_module, 'stars_in_extfov', _raiser(fault))


_STAGE_FAULTS: dict[str, tuple[_FaultPlanter, str]] = {
    'frame_bounds': (_plant_extfov_fault, 'Titan: extended-FOV geometry could not be evaluated'),
    'body_scale': (
        _plant_center_resolution_fault,
        'Titan: image scale, phase or body radius could not be evaluated',
    ),
    'symmetry_axis': (_plant_incidence_fault, 'Titan: incidence backplane could not be evaluated'),
    'ring_occlusion': (_plant_ring_radius_fault, 'Titan: ring backplanes could not be evaluated'),
    'contaminant_mask': (
        _plant_second_backplane_fault,
        'Titan: mask-box backplane could not be evaluated',
    ),
    'bright_stars': (_plant_star_query_fault, 'Titan: ybsc star query could not be evaluated'),
}
"""Per stage: how to fail its leaf call, and the one log line its handler writes."""


@pytest.mark.parametrize('stage', list(_STAGE_FAULTS), ids=list(_STAGE_FAULTS))
def test_every_stage_propagates_its_leaf_failure(
    scene: type[_SceneBackplane],
    nav_config_with: NavConfigWith,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    """A failing leaf call leaves ``geometry_from_obs`` through its stage's handler.

    Each stage wraps one leaf call -- the observation's extended-FOV shape,
    the backplane's center resolution, the incidence angle, the ring radius,
    the mask-box backplane's construction, the star-catalog query -- in a
    handler that logs one line and re-raises whatever was raised.

    Parameters:
        stage: The geometry stage whose leaf call raises.
    """
    planter, log_line = _STAGE_FAULTS[stage]
    fault = RuntimeError('the stage could not be evaluated')
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    entry = _inventory_entry((60.5, 60.5), 26.0, 1.2e6)
    obs = _scene_obs(titan_entry=entry, extra={}, obs_class=_PlantedExtfovObs)
    planter(obs, scene, monkeypatch, fault)
    with pytest.raises(RuntimeError, match='the stage could not be evaluated') as exc_info:
        geometry_module.geometry_from_obs(
            cast(Any, obs), _titan_only_config(nav_config_with), inventory=entry, siblings=[]
        )
    assert f'{log_line}: {exc_info.value}' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The predicted center's coordinate system
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('margin', [0, 7])
def test_predicted_center_of_a_centered_body_is_the_array_center(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, margin: int
) -> None:
    """A body on the frame's center predicts the center of the array.

    The two ends of this are stated independently of the code under test.  A
    field of view puts the center of a ``size``-wide frame at ``size / 2``: a
    whole number there falls on the boundary between two pixels, so the center
    of a 120-wide axis is 60.0, and that is what the inventory reports.  The
    array puts its own center at ``(size - 1) / 2``, because a whole number
    there falls at a pixel's center, so the same point is 59.5.  The haze fit
    samples the array, so the predicted center has to be the second of those.

    The margin is whole pixels of padding, so it shifts the answer and does
    not change which system it is in; running with and without it catches a
    conversion applied to the padded position rather than to the raw one.

    Parameters:
        margin: Extended-FOV padding to place the frame inside.
    """
    rows = 120
    entry = _inventory_entry((rows / 2.0, rows / 2.0), 26.0, 1.2e6)
    obs = _scene_obs(titan_entry=entry, extra={})
    obs.extfov_margin_vu = (margin, margin)
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    expected = (rows - 1) / 2.0 + margin
    assert geometry.predicted_center_vu[0] == pytest.approx(expected, abs=1e-9)
    assert geometry.predicted_center_vu[1] == pytest.approx(expected, abs=1e-9)


def test_predicted_center_of_an_offset_body_keeps_the_same_half_pixel(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The conversion is the same half pixel away from the frame's center.

    A body placed on a pixel's center in the field of view's terms -- a whole
    number plus a half -- lands on a whole-numbered array position, which is
    the clearest case for reading the answer off by eye.
    """
    entry = _inventory_entry((44.5, 71.5), 26.0, 1.2e6)
    obs = _scene_obs(titan_entry=entry, extra={})
    obs.extfov_margin_vu = (0, 0)
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.predicted_center_vu[0] == pytest.approx(44.0, abs=1e-9)
    assert geometry.predicted_center_vu[1] == pytest.approx(71.0, abs=1e-9)


@pytest.mark.parametrize('margin', [0, 7])
def test_the_recorded_center_is_the_inventory_position(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, margin: int
) -> None:
    """What the model records is the inventory's own number for the body.

    The geometry works in the padded array's coordinates because that is what
    the fit measures.  A reader comparing the recorded center against a scene
    file, an image viewer or the field of view needs the position in the image
    itself, so the half pixel goes back on and the padding comes off.  Running
    the same assertion under padding is what catches a margin left on.

    Parameters:
        margin: Extended-FOV padding to place the frame inside.
    """
    entry = _inventory_entry((44.5, 71.5), 26.0, 1.2e6)
    obs = _scene_obs(titan_entry=entry, extra={})
    obs.extfov_margin_vu = (margin, margin)
    model = NavModelTitan.instances_for_obs(
        cast(Any, obs), config=_titan_only_config(nav_config_with)
    )[0]
    model.create_model()
    assert model.metadata['predicted_center_vu'] == pytest.approx([44.5, 71.5], abs=1e-9)


def test_the_logged_center_is_the_inventory_position(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, capsys: pytest.CaptureFixture[str]
) -> None:
    """The per-image log states the center where the document does.

    An operator reads the log line and the document interchangeably, so the
    line carries the inventory's own position in the image, with the padding
    the geometry works in taken back off.
    """
    entry = _inventory_entry((44.5, 71.5), 26.0, 1.2e6)
    obs = _scene_obs(titan_entry=entry, extra={})
    obs.extfov_margin_vu = (7, 7)
    model = NavModelTitan.instances_for_obs(
        cast(Any, obs), config=_titan_only_config(nav_config_with)
    )[0]
    model.create_model()
    assert 'Predicted center (v, u) = (44.50, 71.50)' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Backplane box bounds
# ---------------------------------------------------------------------------


def test_bbox_undersample_leaves_a_box_within_the_cap_alone() -> None:
    """A box no larger than the cap samples every pixel."""
    assert geometry_module._bbox_undersample((0, 99, 0, 99), 10_000) == 1


def test_bbox_undersample_strides_a_box_above_the_cap() -> None:
    """A box of four times the cap samples every second pixel on each axis."""
    assert geometry_module._bbox_undersample((0, 199, 0, 199), 10_000) == 2


def test_bbox_undersample_bounds_the_sampled_count() -> None:
    """However large the box, the stride keeps the grid inside the cap."""
    cap = 1_000_000
    bbox = (-4343, 4344, -4343, 4344)
    stride = geometry_module._bbox_undersample(bbox, cap)
    width, height = geometry_module._bbox_extent(bbox)
    sampled = math.ceil(width / stride) * math.ceil(height / stride)
    assert sampled <= cap


@pytest.mark.parametrize('r_env_px', [0.4, 5.0, 24.9, 40.5, 77.3, 100.0, 313.6])
@pytest.mark.parametrize('center_fraction', [0.0, 0.5])
def test_envelope_stride_bound_is_never_below_the_search_stride(
    r_env_px: float, center_fraction: float
) -> None:
    """The stride bound holds for the box that the envelope search builds around any center."""
    cap = 1000
    reach = r_env_px + geometry_module._MASK_BOX_SLOP_PX
    center = 50.0 + center_fraction
    bbox = (
        math.floor(center - reach),
        math.ceil(center + reach),
        math.floor(center - reach),
        math.ceil(center + reach),
    )
    bound = geometry_module.envelope_stride_bound_px(r_env_px, cap)
    assert bound >= geometry_module._bbox_undersample(bbox, cap)


def test_envelope_stride_bound_is_one_without_a_cap() -> None:
    """A non-positive sample cap samples every pixel."""
    assert geometry_module.envelope_stride_bound_px(500.0, 0) == 1


def test_bbox_undersample_bounds_the_count_when_each_axis_rounds_up() -> None:
    """The stride has to bound what it samples, not what an exact division says.

    A 101 x 101 box under a cap of 2600 divides to a stride of 2, which then
    samples 51 x 51 = 2601 -- one over, because each axis rounds up
    independently and the division knows about neither rounding.
    """
    bbox = (0, 100, 0, 100)
    cap = 2600
    stride = geometry_module._bbox_undersample(bbox, cap)
    width, height = geometry_module._bbox_extent(bbox)
    assert math.ceil(width / stride) * math.ceil(height / stride) <= cap


def test_bbox_undersample_ignores_a_non_positive_cap() -> None:
    """A cap of zero is the deliberate spelling of no bound at all."""
    assert geometry_module._bbox_undersample((0, 9999, 0, 9999), 0) == 1


def test_clip_bbox_keeps_a_box_already_inside_the_extended_frame() -> None:
    """A box within the extended frame is returned unchanged."""
    assert geometry_module._clip_bbox_to_extfov((0, 50, 0, 50), (140, 140), (10, 10)) == (
        0,
        50,
        0,
        50,
    )


def test_clip_bbox_trims_a_box_that_overhangs_the_extended_frame() -> None:
    """An overhanging box is trimmed to the extended frame on every side."""
    clipped = geometry_module._clip_bbox_to_extfov((-500, 500, -500, 500), (140, 140), (10, 10))
    assert clipped == (-10, 129, -10, 129)


def test_clip_bbox_returns_none_for_a_box_beyond_the_extended_frame() -> None:
    """A box that never reaches the extended frame clips to nothing."""
    assert geometry_module._clip_bbox_to_extfov((400, 500, 400, 500), (140, 140), (10, 10)) is None


def _close_scene_obs(*, resolution_km_px: float, half_size_px: float) -> FakeObs:
    """Build a scene whose Titan is close enough to overflow the frame."""
    body = BodyBackplaneData(
        body_mask=np.ones((120, 120), dtype=bool),
        incidence_rad=np.zeros((120, 120)),
        default_resolution_km_px=resolution_km_px,
        center_phase_rad=math.radians(30.0),
    )
    return FakeObs(
        data=np.zeros((120, 120)),
        extfov_margin_vu=(10, 10),
        closest_planet='SATURN',
        ext_bp=cast(Any, FakeBackplane(per_body={'TITAN': body})),
        inventory_records={'TITAN': _inventory_entry((60.5, 60.5), half_size_px, 1.2e6)},
    )


@dataclasses.dataclass(frozen=True)
class _RecordedBackplane:
    """One backplane the geometry built: its box, its stride, and its meshgrid."""

    bbox: tuple[int, int, int, int]
    stride: int
    meshgrid: _BoxMeshgrid


def _recorded_boxes(monkeypatch: pytest.MonkeyPatch) -> list[_RecordedBackplane]:
    """Record the box, stride and meshgrid of every backplane the geometry builds."""
    calls: list[_RecordedBackplane] = []
    real = geometry_module._restricted_backplane

    def _record(
        obs: Any, bbox: tuple[int, int, int, int], *, undersample: int = 1
    ) -> tuple[Any, Any]:
        """Build the backplane the module would have built, and note how.

        Parameters:
            obs: Observation snapshot, passed through.
            bbox: The box the caller asked for, recorded as given.
            undersample: The stride the caller asked for, recorded as given.

        Returns:
            Whatever the real helper returns, unchanged.
        """
        bp, meshgrid = real(obs, bbox, undersample=undersample)
        calls.append(_RecordedBackplane(bbox, undersample, cast(_BoxMeshgrid, meshgrid)))
        return bp, meshgrid

    monkeypatch.setattr(geometry_module, '_restricted_backplane', _record)
    return calls


def test_every_titan_backplane_stays_within_the_sample_cap(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A body far wider than the frame still evaluates a bounded grid.

    The count asserted on is the one each meshgrid actually holds, not a
    recomputation of the stride arithmetic the code itself uses.
    """
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 2000.0
    scene.sub_solar_offset_vu = (1500.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    calls = _recorded_boxes(monkeypatch)
    config = _titan_only_config(nav_config_with)
    cap = config.sky.titan.navigation.backplane_max_samples
    _geometry(
        _close_scene_obs(resolution_km_px=_TITAN_RADIUS_KM / 2000.0, half_size_px=2000.0), config
    )
    assert calls
    for call in calls:
        assert call.meshgrid.uu.size <= cap


def test_the_mask_backplane_is_clipped_to_the_extended_frame(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No mask backplane reaches outside the frame, whose pixels alone survive.

    The mask box is evaluated a strip of rows at a time, so what is asserted is
    the property every one of those strips has to have rather than the identity
    of any one of them: the symmetry axis gets its unclipped envelope box, and
    every box after it lies inside the extended frame.
    """
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 2000.0
    scene.sub_solar_offset_vu = (1500.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    calls = _recorded_boxes(monkeypatch)
    geometry = _geometry(
        _close_scene_obs(resolution_km_px=_TITAN_RADIUS_KM / 2000.0, half_size_px=2000.0),
        _titan_only_config(nav_config_with),
    )
    rows, cols = geometry.extfov_shape_vu
    margin_v, margin_u = geometry.extfov_margin_vu
    # The first call is the symmetry axis, whose box is deliberately unclipped.
    mask_boxes = [call.bbox for call in calls[1:]]
    assert mask_boxes
    assert all(u_min >= -margin_u for u_min, _, _, _ in mask_boxes)
    assert all(u_max <= cols - margin_u - 1 for _, u_max, _, _ in mask_boxes)
    assert all(v_min >= -margin_v for _, _, v_min, _ in mask_boxes)
    assert all(v_max <= rows - margin_v - 1 for _, _, _, v_max in mask_boxes)


def test_striped_occlusion_matches_the_whole_box_evaluation(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The masks stitched from strips are the masks one whole-box backplane gives.

    The box is three strips tall and the planted occluder straddles the first
    strip boundary, so the seam between strips runs through the occluded disc.
    The ring plane is nearer than Titan on even rows only, so the ring mask
    varies by row and a strip stitched back in the wrong place shows there too.
    """
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 26.0
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = (float(geometry_module.OCCLUDER_STRIP_ROWS), 60.5)
    scene.occluder_radius_px = 10.0
    scene.ring_radius_at_u = 100_000.0

    def _alternate_row_distance(self: Any, ring_target: str, direction: str = 'dep') -> Any:
        """Put the ring plane nearer than Titan on even rows and far on odd ones."""
        del ring_target, direction
        vv = self._mg.vv
        values = np.where(np.floor(vv) % 2.0 == 0.0, 1.0e5, 1.0e9)
        return _Scalar(values, np.zeros(vv.shape, dtype=bool))

    monkeypatch.setattr(scene, 'distance', _alternate_row_distance)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    bbox = (0, 119, 0, 3 * geometry_module.OCCLUDER_STRIP_ROWS - 1)
    sibling_ranges = [('RHEA', 1.0e5)]
    ring_radii_km = (74490.0, 140500.0)
    body_striped, ring_striped = geometry_module._striped_occlusion(
        obs=cast(Any, obs),
        bbox_nominal=bbox,
        sibling_ranges=sibling_ranges,
        subject_range_km=1.2e6,
        planet='SATURN',
        ring_radii_km=ring_radii_km,
    )
    whole_bp, _ = geometry_module._restricted_backplane(cast(Any, obs), bbox)
    body_whole = occluder_mask_for_body(
        whole_bp, 'TITAN', 'TITAN', sibling_ranges, 1.2e6, oversample_v=1, oversample_u=1
    )
    ring_whole = geometry_module._ring_occlusion_local(
        whole_bp, 'saturn:ring', 1.2e6, ring_radii_km
    )
    assert body_striped is not None
    assert body_whole is not None
    assert np.array_equal(body_striped, body_whole)
    assert ring_striped is not None
    assert ring_whole is not None
    assert np.array_equal(ring_striped, ring_whole)


def test_a_frame_without_a_ring_plane_has_no_ring_mask(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame whose ring key is None skips the ring step, as one without a planet does."""
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 26.0
    scene.ring_radius_at_u = 100_000.0
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    monkeypatch.setattr(obs, 'oops_ring_key', lambda planet: None)
    ring_queries: list[str] = []

    def _record_query(*args: object, **kwargs: object) -> None:
        ring_queries.append('queried')
        raise AssertionError('a frame without a ring plane queried the rings')

    monkeypatch.setattr(scene, 'ring_radius', _record_query)
    monkeypatch.setattr(scene, 'distance', _record_query)
    _, ring_mask = geometry_module._striped_occlusion(
        obs=cast(Any, obs),
        bbox_nominal=(0, 119, 0, 3),
        sibling_ranges=[],
        subject_range_km=1.2e6,
        planet='SATURN',
        ring_radii_km=(74490.0, 140500.0),
    )
    assert ring_mask is None
    assert ring_queries == []


def test_a_strided_envelope_box_still_points_the_axis_sunward(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Striding the envelope box quantizes the axis without turning it."""
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 2000.0
    scene.sub_solar_offset_vu = (1500.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    calls = _recorded_boxes(monkeypatch)
    geometry = _geometry(
        _close_scene_obs(resolution_km_px=_TITAN_RADIUS_KM / 2000.0, half_size_px=2000.0),
        _titan_only_config(nav_config_with),
    )
    assert calls[0].stride > 1
    assert geometry.theta_rad == pytest.approx(math.pi / 2.0, abs=0.02)


def test_degenerate_axis_guard_scales_with_the_stride(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An arm above 3 px but under 3 strides is degenerate on a strided box.

    A strided box locates the sunward pixel only to within the stride, so the
    floor on the arm is applied in strides.  The stride is read off a first
    pass over the scene; the sub-solar point is then planted two strides from
    the center, above the 3 px floor and under three strides.
    """
    scene.titan_center_vu = (60.5, 60.5)
    scene.titan_radius_px = 2000.0
    scene.sub_solar_offset_vu = (1500.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    calls = _recorded_boxes(monkeypatch)
    config = _titan_only_config(nav_config_with)
    obs = _close_scene_obs(resolution_km_px=_TITAN_RADIUS_KM / 2000.0, half_size_px=2000.0)
    _geometry(obs, config)
    stride = calls[0].stride
    # Without a stride above one the planted arm would clear the unstrided
    # guard on its own and the test would pass without testing anything.
    assert stride > 1
    scene.sub_solar_offset_vu = (2.0 * stride, 0.0)
    geometry = _geometry(obs, config)
    assert geometry.axis_degenerate is True


def test_symmetry_axis_points_at_the_sub_solar_pixel(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The minimum-incidence pixel sets the axis angle."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.theta_rad == pytest.approx(math.pi / 2.0, abs=1.0e-6)


def test_near_zero_phase_axis_is_degenerate(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A sub-solar point at the disc center marks the axis degenerate."""
    scene.sub_solar_offset_vu = (0.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.axis_degenerate is True


def test_sibling_moon_enters_the_contaminant_mask(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A moon beside Titan is masked so its sliver cannot pollute the fit."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(
        titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6),
        extra={'RHEA': _inventory_entry((60.0, 100.0), 4.0, 2.0e6)},
    )
    config = nav_config_with(_satellites_override(('TITAN', 'RHEA')))
    geometry = _geometry(obs, config)
    assert geometry.contaminant_mask is not None
    assert bool(geometry.contaminant_mask[70, 110]) is True


def test_farther_sibling_does_not_count_as_occlusion(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A moon behind Titan hides nothing, so it stays out of the fraction."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(
        titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6),
        extra={'RHEA': _inventory_entry((60.0, 100.0), 4.0, 2.0e6)},
    )
    config = nav_config_with(_satellites_override(('TITAN', 'RHEA')))
    geometry = _geometry(obs, config)
    assert geometry.occluded_fraction == 0.0


def test_nearer_moon_counts_toward_the_occluded_fraction(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A nearer moon covering the disc raises the occluded fraction."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = (60.5, 60.5)
    scene.occluder_radius_px = 8.0
    scene.ring_radius_at_u = None
    obs = _scene_obs(
        titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6),
        extra={'RHEA': _inventory_entry((60.0, 60.0), 8.0, 5.0e5)},
    )
    config = nav_config_with(_satellites_override(('TITAN', 'RHEA')))
    geometry = _geometry(obs, config)
    assert geometry.occluded_fraction > 0.0


def test_a_sibling_is_compared_with_titan_in_the_scene_range(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A moon that is farther by its oops range and nearer by its scene range occludes."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = (60.5, 60.5)
    scene.occluder_radius_px = 8.0
    scene.ring_radius_at_u = None
    monkeypatch.setattr(
        FakeObs,
        'body_range_km',
        lambda self, name, oops_range_km: 1.0e6 if name.upper() == 'RHEA' else oops_range_km,
    )
    obs = _scene_obs(
        titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6),
        extra={'RHEA': _inventory_entry((60.0, 60.0), 8.0, 1.3e6)},
    )
    config = nav_config_with(_satellites_override(('TITAN', 'RHEA')))
    geometry = _geometry(obs, config)
    assert geometry.occluded_fraction > 0.0


def test_nearer_moon_also_enters_the_contaminant_mask(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The occluding moon is masked as well as counted."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = (60.5, 60.5)
    scene.occluder_radius_px = 8.0
    scene.ring_radius_at_u = None
    obs = _scene_obs(
        titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6),
        extra={'RHEA': _inventory_entry((60.0, 60.0), 8.0, 5.0e5)},
    )
    config = nav_config_with(_satellites_override(('TITAN', 'RHEA')))
    geometry = _geometry(obs, config)
    assert geometry.contaminant_mask is not None
    assert bool(geometry.contaminant_mask[70, 70]) is True


def _plant_meshes(
    monkeypatch: pytest.MonkeyPatch,
    mesh_ranges_km: list[float | None],
    titan_scene_range_km: float,
    *,
    box_vu: tuple[int, int, int, int] = (55, 65, 95, 105),
    views: list[Any] | None = None,
) -> None:
    """Give the observation mesh bodies and a scene range for Titan.

    Parameters:
        monkeypatch: The pytest fixture that restores the observation class.
        mesh_ranges_km: The scene range of each mesh body, or None for one that states none.
        titan_scene_range_km: The scene range of Titan, a different number from its oops range.
        box_vu: The rows and columns, first and last, of every mesh body's silhouette in the
            frame.
        views: A list that receives the view each silhouette is drawn with, or None.
    """
    meshes = [SimpleNamespace(range_km=range_km) for range_km in mesh_ranges_km]

    def all_meshes(self: FakeObs) -> list[Any]:
        return meshes

    def silhouette(
        mesh: Any,
        shape: tuple[int, int],
        *,
        km_per_pixel: float,
        margin_vu: tuple[int, int],
        view: Any,
    ) -> Any:
        if views is not None:
            views.append(view)
        drawn = np.zeros((shape[0] + 2 * margin_vu[0], shape[1] + 2 * margin_vu[1]), dtype=bool)
        v_first, v_last, u_first, u_last = box_vu
        drawn[
            v_first + margin_vu[0] : v_last + margin_vu[0] + 1,
            u_first + margin_vu[1] : u_last + margin_vu[1] + 1,
        ] = True
        return drawn

    monkeypatch.setattr(FakeObs, 'unregistered_bodies', all_meshes)
    monkeypatch.setattr(
        FakeObs, 'body_range_km', lambda self, name, oops_range_km: titan_scene_range_km
    )
    monkeypatch.setattr(FakeObs, 'body_view', lambda self, body: ('view of', body))
    monkeypatch.setattr(FakeObs, 'body_km_per_pixel', lambda self, body: 1.0)
    monkeypatch.setattr(geometry_module, 'predicted_silhouette', silhouette)


def test_mesh_body_silhouette_uses_the_scene_view_of_that_body(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh body's outline is drawn with its own view, perspective where the scene has one."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    views: list[Any] = []
    _plant_meshes(monkeypatch, [5.0e5], 7.0e5, views=views)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    _geometry(obs, _titan_only_config(nav_config_with))
    mesh = FakeObs.unregistered_bodies(obs)[0]
    assert views == [('view of', mesh)]


def test_mesh_bodies_are_compared_with_titans_scene_range(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh body between Titan's scene range and its oops range does not occlude Titan."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _plant_meshes(monkeypatch, [9.0e5], 7.0e5, box_vu=(40, 80, 40, 80))
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.occluded_fraction == 0.0


def test_nearer_mesh_body_occludes_titan(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh body in front of Titan whose silhouette covers the envelope hides all of it."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _plant_meshes(monkeypatch, [5.0e5], 7.0e5, box_vu=(0, 500, 0, 500))
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.occluded_fraction == 1.0


def test_farther_mesh_body_enters_the_contaminant_mask_only(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh body behind Titan is masked and does not count as occlusion."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _plant_meshes(monkeypatch, [3.0e6], 7.0e5)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.contaminant_mask is not None
    assert bool(geometry.contaminant_mask[70, 110]) is True
    assert geometry.occluded_fraction == 0.0


def test_mesh_body_without_a_range_enters_the_contaminant_mask_only(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh body that states no range is masked and does not count as occlusion."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _plant_meshes(monkeypatch, [None], 7.0e5)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.contaminant_mask is not None
    assert bool(geometry.contaminant_mask[70, 110]) is True
    assert geometry.occluded_fraction == 0.0


def test_rings_in_front_count_toward_the_occluded_fraction(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """Main-ring material nearer than the body occludes it."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = 100000.0
    scene.ring_distance_km = 5.0e5
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.occluded_fraction > 0.5


def test_rings_behind_the_body_do_not_occlude(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """Ring material farther than the body hides nothing."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = 100000.0
    scene.ring_distance_km = 5.0e6
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.occluded_fraction == 0.0


def test_ring_material_outside_the_annulus_does_not_occlude(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """Ring-plane intercepts outside the configured radii are not opaque."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = 500000.0
    scene.ring_distance_km = 5.0e5
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.occluded_fraction == 0.0


def _satellites_override(names: tuple[str, ...]) -> dict[str, Any]:
    """Return a satellite-list override listing exactly ``names`` for Saturn."""
    return {'sky': {'satellites': {'SATURN': list(names)}}}


# ---------------------------------------------------------------------------
# Bright-star masking
# ---------------------------------------------------------------------------


class _FakeStar:
    """Catalog-star stand-in exposing the predicted pixel position and magnitude."""

    def __init__(self, v: float, u: float, vmag: float) -> None:
        self.v = v
        self.u = u
        self.vmag = vmag
        self.johnson_mag_v = vmag
        self.johnson_mag_b = vmag


def _install_star_catalog(monkeypatch: pytest.MonkeyPatch, stars: list[_FakeStar]) -> None:
    """Serve ``stars`` from the magnitude window each catalog query asks for."""

    def _fake_query(
        obs: Any,
        config: Any,
        *,
        catalog_name: str,
        mag_min: float,
        mag_max: float,
        radec_movement: Any = None,
        position_only: bool = False,
    ) -> list[_FakeStar]:
        return [s for s in stars if mag_min <= s.vmag < mag_max]

    monkeypatch.setattr(geometry_module, 'stars_in_extfov', _fake_query)


def _install_saturation_catalog(monkeypatch: pytest.MonkeyPatch, stars: list[_FakeStar]) -> None:
    """Serve every star in ``stars`` whatever its magnitude, as the saturation reference does."""

    def _fake_query(obs: Any, config: Any, *, catalog_name: str, **kwargs: Any) -> list[_FakeStar]:
        return list(stars)

    monkeypatch.setattr(geometry_module, 'stars_in_extfov', _fake_query)


def test_bright_star_contributes_a_masked_disc(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A star brighter than the mask limit paints a disc at its prediction."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _install_star_catalog(monkeypatch, [_FakeStar(v=60.0, u=95.0, vmag=5.0)])
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.contaminant_mask is not None
    assert bool(geometry.contaminant_mask[70, 105]) is True


def test_faint_star_is_left_unmasked(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A star fainter than ``star_mask_vmag_limit`` is deliberately not masked."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _install_star_catalog(monkeypatch, [_FakeStar(v=60.0, u=95.0, vmag=9.0)])
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.contaminant_mask is None


def test_star_kept_by_the_saturation_reference_is_not_masked_past_the_limit(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A star the catalog query returns but that is fainter than the mask limit is left unmasked."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    _install_saturation_catalog(monkeypatch, [_FakeStar(v=60.0, u=95.0, vmag=8.2)])
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.contaminant_mask is None


def _record_star_queries(
    scene: type[_SceneBackplane],
    monkeypatch: pytest.MonkeyPatch,
    nav_config_with: NavConfigWith,
    *,
    vmag_limit: float | None = None,
) -> list[tuple[str, float, float]]:
    """Run the geometry and return the ``(catalog, mag_min, mag_max)`` queries it made."""
    queried: list[tuple[str, float, float]] = []

    def _record(
        obs: Any,
        config: Any,
        *,
        catalog_name: str,
        mag_min: float,
        mag_max: float,
        radec_movement: Any = None,
        position_only: bool = False,
    ) -> list[_FakeStar]:
        assert position_only is True
        queried.append((catalog_name, mag_min, mag_max))
        return []

    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    monkeypatch.setattr(geometry_module, 'stars_in_extfov', _record)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    config = _titan_only_config(nav_config_with)
    if vmag_limit is not None:
        config = nav_config_with(
            {
                'sky': {
                    'satellites': {'SATURN': ['TITAN']},
                    'titan': {'navigation': {'star_mask_vmag_limit': vmag_limit}},
                }
            }
        )
    _geometry(obs, config)
    return queried


def test_star_mask_queries_exactly_the_photometry_catalogs(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """The mask is built from two windows of the two photometry catalogs.

    Pinned exactly: the windows must tile ``[-2.0, star_mask_vmag_limit)``
    without a gap, and each must come from the catalog whose bright-end
    photometry is trusted over that range.
    """
    queried = _record_star_queries(scene, monkeypatch, nav_config_with)
    assert queried == [('ybsc', -2.0, 6.5), ('tycho2', 6.5, 8.0)]


def test_star_mask_caps_the_bright_catalog_at_the_configured_limit(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A limit under the catalog split caps the bright catalog and skips the faint one."""
    queried = _record_star_queries(scene, monkeypatch, nav_config_with, vmag_limit=5.0)
    assert queried == [('ybsc', -2.0, 5.0)]


def test_star_mask_ignores_an_empty_star_catalog_list(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A real frame's mask reads both photometry catalogs when the star model lists none."""
    queried: list[str] = []

    def _record(obs: Any, config: Any, *, catalog_name: str, **kwargs: Any) -> list[_FakeStar]:
        queried.append(catalog_name)
        return []

    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    monkeypatch.setattr(geometry_module, 'stars_in_extfov', _record)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    config = nav_config_with(
        {'sky': {'satellites': {'SATURN': ['TITAN']}, 'stars': {'catalogs': []}}}
    )
    _geometry(obs, config)
    assert queried == ['ybsc', 'tycho2']


def test_star_mask_never_queries_ucac4(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """UCAC4's saturated bright end is never used to build the mask."""
    queried = _record_star_queries(scene, monkeypatch, nav_config_with)
    assert 'ucac4' not in [name for name, _lo, _hi in queried]


# ---------------------------------------------------------------------------
# Answered conditions, defects, and emission
# ---------------------------------------------------------------------------


class _BrokenObs(FakeObs):
    """Observation whose inventory lookup fails the way a bad frame does."""

    def inventory(self, body_list: list[str], *, return_type: str = 'full') -> Any:
        """Raise the way an unresolvable body does inside oops."""
        raise ValueError('body not resolvable in this scene')


def test_an_unresolvable_body_fails_the_image(nav_config_with: NavConfigWith) -> None:
    """``create_model`` propagates an inventory lookup that raises.

    Nothing between the lookup and the caller absorbs the exception, so the
    orchestrator can fail the image with ``status_reason=internal_error``
    naming what raised.  A zero-reliability feature in its place would record
    the frame as marginal when its geometry was never evaluated.
    """
    obs = _BrokenObs(data=np.zeros((120, 120)), extfov_margin_vu=(10, 10))
    model = NavModelTitan('titan:TITAN', cast(Any, obs), config=_titan_only_config(nav_config_with))
    with pytest.raises(ValueError, match='body not resolvable'):
        model.create_model()


def _degenerate_geometry_feature(
    scene: type[_SceneBackplane],
    monkeypatch: pytest.MonkeyPatch,
    nav_config_with: NavConfigWith,
    *,
    bbox_fill: float | None = None,
    radius_km: float | None = None,
    range_km: float | None = None,
) -> Any:
    """Emit the haze feature for a frame whose inventory or scale is degenerate.

    ``bbox_fill`` poisons every inventory bounding-box coordinate,
    ``radius_km`` replaces the registered body radius, and ``range_km``
    replaces the inventory range.  Each is a real outcome of an unresolvable
    SPICE geometry.
    """
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    if radius_km is not None:
        monkeypatch.setattr(FakeObs, 'oops_radius_km', lambda self, name: radius_km)
    entry = _inventory_entry((60.5, 60.5), 26.0, 1.2e6 if range_km is None else range_km)
    if bbox_fill is not None:
        for key in (
            'u_min_unclipped',
            'u_max_unclipped',
            'v_min_unclipped',
            'v_max_unclipped',
        ):
            entry[key] = bbox_fill
        entry['center_uv'] = np.array([bbox_fill, bbox_fill])
    obs = _scene_obs(titan_entry=entry, extra={})
    model = NavModelTitan(
        'titan:TITAN',
        cast(Any, obs),
        inventory=entry,
        siblings=[],
        config=_titan_only_config(nav_config_with),
    )
    model.create_model()
    features = model.to_features(cast(Any, None))
    assert len(features) == 1
    return features[0]


@pytest.mark.parametrize(
    ('bbox_fill', 'radius_km', 'range_km'),
    [
        (float('nan'), None, None),
        (None, float('nan'), None),
        (None, 0.0, None),
        (None, None, float('nan')),
    ],
    ids=['nan_bbox', 'nan_radius', 'zero_radius', 'nan_range'],
)
def test_degenerate_geometry_emits_a_hard_zeroed_feature(
    scene: type[_SceneBackplane],
    monkeypatch: pytest.MonkeyPatch,
    nav_config_with: NavConfigWith,
    bbox_fill: float | None,
    radius_km: float | None,
    range_km: float | None,
) -> None:
    """Each answered condition emits the feature, hard-zeroed, with no usable axis.

    One case per condition the geometry answers rather than raises: a
    non-finite inventory field, a non-finite radius, a non-positive radius,
    and a non-finite range.  A NaN that reached ``NavFeature`` would be
    rejected at construction, and the image would then fail with
    ``status_reason=internal_error`` for a frame condition rather than a
    defect.

    Parameters:
        bbox_fill: Value planted in every bounding-box coordinate, if any.
        radius_km: Registered body radius to plant, if any.
        range_km: Inventory range to plant, if any.
    """
    feature = _degenerate_geometry_feature(
        scene,
        monkeypatch,
        nav_config_with,
        bbox_fill=bbox_fill,
        radius_km=radius_km,
        range_km=range_km,
    )
    assert feature.feature_type is NavFeatureType.TITAN_LIMB
    assert feature.reliability == 0.0
    assert feature.geometry.axis_degenerate is True


def test_negative_range_is_a_defect(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A negative inventory range propagates rather than reading as unknown.

    It would make every sibling and every ring intercept count as nearer than
    the body, so it is a defect and not a frame condition.
    """
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, -1.0), extra={})
    with pytest.raises(ValueError, match='range is negative'):
        _geometry(obs, _titan_only_config(nav_config_with))


_SUB_STRIDE_RADIUS_KM = 50.0
"""A body radius that spans half a pixel at the scene's image scale."""


def _all_masked_scene(scene: type[_SceneBackplane]) -> None:
    """Configure the scene so that no sample intercepts the body's surface.

    A negative body radius puts every sample off the body, so the incidence
    backplane comes back fully masked.
    """
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    scene.titan_radius_px = -1.0


def test_sub_stride_body_with_no_surface_intercept_keeps_its_radii(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A body narrower than the sampling stride may miss every sample.

    The box then holds no surface-intercept pixel, which is a frame condition
    for such a body: the axis is degenerate and the radii stay as measured.
    """
    _all_masked_scene(scene)
    monkeypatch.setattr(FakeObs, 'oops_radius_km', lambda self, name: _SUB_STRIDE_RADIUS_KM)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    geometry = _geometry(obs, _titan_only_config(nav_config_with))
    assert geometry.axis_degenerate is True
    assert geometry.r_solid_px == pytest.approx(_SUB_STRIDE_RADIUS_KM * 26.0 / _TITAN_RADIUS_KM)


def test_body_wider_than_the_stride_with_no_surface_intercept_is_a_defect(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """An envelope box that must contain the body cannot be empty."""
    _all_masked_scene(scene)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    with pytest.raises(RuntimeError, match='must contain the body'):
        _geometry(obs, _titan_only_config(nav_config_with))


def test_incidence_backplane_shape_mismatch_is_a_defect(
    scene: type[_SceneBackplane], monkeypatch: pytest.MonkeyPatch, nav_config_with: NavConfigWith
) -> None:
    """A backplane evaluated over a different shape than its meshgrid raises."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    original = scene.incidence_angle

    def _truncated(self: _SceneBackplane, body_name: str) -> _Scalar:
        scalar = original(self, body_name)
        return _Scalar(scalar.vals[:-1], scalar.mask[:-1])

    monkeypatch.setattr(scene, 'incidence_angle', _truncated)
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    with pytest.raises(RuntimeError, match='does not match its meshgrid'):
        _geometry(obs, _titan_only_config(nav_config_with))


def test_create_model_records_the_geometry(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """``create_model`` publishes the envelope size into the model metadata."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    model = NavModelTitan.instances_for_obs(
        cast(Any, obs), config=_titan_only_config(nav_config_with)
    )[0]
    model.create_model()
    assert model.metadata['envelope_diameter_px'] > 0.0


def test_create_model_logs_the_titan_section(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith, capsys: Any
) -> None:
    """The model keeps its named log section for per-image inspection."""
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.occluder_center_vu = None
    scene.ring_radius_at_u = None
    obs = _scene_obs(titan_entry=_inventory_entry((60.5, 60.5), 26.0, 1.2e6), extra={})
    model = NavModelTitan.instances_for_obs(
        cast(Any, obs), config=_titan_only_config(nav_config_with)
    )[0]
    model.create_model()
    assert 'TITAN MODEL' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Overlay rasterization
# ---------------------------------------------------------------------------


_SECTOR_HALF_ANGLE_DEG = 60.0
"""Arc-fit sector half-width the overlay tests draw with."""


_GATED_DOT_SPACING = 4
"""Dot spacing the gated-overlay tests draw with (the shipped config value)."""


def _overlay(
    *,
    dot_spacing: int = 1,
    center_vu: tuple[float, float] = (100.0, 100.0),
    r_env_px: float = 60.0,
    theta_rad: float = 0.0,
) -> np.ndarray:
    """Rasterize the overlay of a haze geometry with the given parameters."""
    return haze_overlay(
        _inputs(r_env_px=r_env_px, center_vu=center_vu, theta_rad=theta_rad),
        sector_half_angle_deg=_SECTOR_HALF_ANGLE_DEG,
        dot_spacing=dot_spacing,
    )


def _painted_near(
    overlay: np.ndarray,
    center_vu: tuple[float, float],
    radius_px: float,
    phi_deg: float,
) -> bool:
    """Whether any pixel within one pixel of ``(radius, phi)`` is painted.

    Curves are rasterized from samples half a pixel apart, so the pixel a
    given polar position lands on can differ by one from the ideal point's;
    the tests assert on a one-pixel neighborhood rather than pinning the
    rounding.
    """
    phi_rad = math.radians(phi_deg)
    v = round(center_vu[0] + radius_px * math.sin(phi_rad))
    u = round(center_vu[1] + radius_px * math.cos(phi_rad))
    return bool(overlay[v - 1 : v + 2, u - 1 : u + 2].any())


@pytest.mark.parametrize('phi_deg', [0.0, 45.0, 90.0, 180.0, 270.0], ids=str)
def test_overlay_draws_the_envelope_circle(phi_deg: float) -> None:
    """The envelope circle is painted all the way around the disc."""
    overlay = _overlay()
    assert _painted_near(overlay, (100.0, 100.0), 60.0, phi_deg) is True


def test_overlay_draws_the_sunward_half_of_the_symmetry_axis() -> None:
    """The mirror plane is drawn through the disc toward the sub-solar side."""
    overlay = _overlay(theta_rad=math.radians(30.0))
    assert _painted_near(overlay, (100.0, 100.0), 30.0, 30.0) is True


def test_overlay_draws_the_anti_sunward_half_of_the_symmetry_axis() -> None:
    """The chord spans both sides, so the mirror plane reads as a line."""
    overlay = _overlay(theta_rad=math.radians(30.0))
    assert _painted_near(overlay, (100.0, 100.0), 30.0, 210.0) is True


def test_overlay_marks_the_disc_center() -> None:
    """A cross marks the center the summary PNG then shifts onto the fit."""
    overlay = _overlay()
    assert bool(overlay[100, 100]) is True


def test_overlay_draws_the_sector_arc_at_the_solid_radius() -> None:
    """The arc-fit sector's inner boundary sits at the solid-body radius.

    ``_inputs`` builds the solid radius at nine tenths of the envelope, so
    54 px is the solid radius of the 60 px envelope drawn here.
    """
    overlay = _overlay(theta_rad=math.radians(30.0))
    assert _painted_near(overlay, (100.0, 100.0), 54.0, 75.0) is True


def test_overlay_draws_the_sector_edge_rays() -> None:
    """The sector edges join the solid radius to the envelope."""
    overlay = _overlay(theta_rad=math.radians(30.0))
    edge_deg = 30.0 + _SECTOR_HALF_ANGLE_DEG
    assert _painted_near(overlay, (100.0, 100.0), 57.0, edge_deg) is True


def test_overlay_leaves_the_band_outside_the_sector_clear() -> None:
    """Between the two radii, only the sector and the axis are drawn."""
    overlay = _overlay(theta_rad=math.radians(30.0))
    assert _painted_near(overlay, (100.0, 100.0), 57.0, 150.0) is False


def test_gated_overlay_paints_fewer_pixels() -> None:
    """A gated feature's curves are dotted rather than solid."""
    solid = _overlay()
    dotted = _overlay(dot_spacing=_GATED_DOT_SPACING)
    assert int(dotted.sum()) < int(solid.sum())


def test_gated_overlay_paints_a_subset_of_the_solid_one() -> None:
    """Dotting drops samples; it never moves the curves."""
    solid = _overlay()
    dotted = _overlay(dot_spacing=_GATED_DOT_SPACING)
    assert bool(np.all(solid[dotted]))


def test_overlay_clips_a_body_hanging_off_the_frame_edge() -> None:
    """A partly-framed disc paints the part that is inside the frame."""
    overlay = _overlay(center_vu=(5.0, 5.0))
    assert int(overlay.sum()) > 0


def test_overlay_is_empty_for_a_body_nowhere_near_the_frame() -> None:
    """A disc entirely outside the frame paints nothing."""
    overlay = _overlay(center_vu=(-500.0, -500.0))
    assert int(overlay.sum()) == 0


def test_overlay_is_empty_for_an_unevaluated_geometry() -> None:
    """A zero-radius envelope draws nothing, not a cross at the frame origin."""
    overlay = _overlay(r_env_px=0.0, center_vu=(0.0, 0.0))
    assert int(overlay.sum()) == 0


def test_overlay_is_empty_for_a_non_finite_axis() -> None:
    """An undefined symmetry axis draws nothing rather than raising.

    Nothing in the geometry path produces one today, but the overlay is
    built inside a sandboxed model hook: a curve sampled from a NaN angle
    would raise where the contract promises an annotation collection.
    """
    overlay = _overlay(theta_rad=float('nan'))
    assert int(overlay.sum()) == 0


def test_overlay_is_empty_for_a_non_finite_center() -> None:
    """An undefined disc center draws nothing rather than raising."""
    overlay = _overlay(center_vu=(float('nan'), float('nan')))
    assert int(overlay.sum()) == 0


def test_overlay_is_empty_for_a_non_finite_solid_radius() -> None:
    """An undefined solid radius draws nothing rather than raising."""
    inputs = dataclasses.replace(_inputs(r_env_px=60.0), r_solid_px=float('nan'))
    overlay = haze_overlay(inputs, sector_half_angle_deg=_SECTOR_HALF_ANGLE_DEG)
    assert int(overlay.sum()) == 0


# ---------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------


def _annotated_model(
    scene: type[_SceneBackplane],
    nav_config_with: NavConfigWith,
    *,
    center_vu: tuple[float, float] = (60.5, 60.5),
    occluder: bool = False,
    config_override: Mapping[str, Any] | None = None,
) -> tuple[NavModelTitan, FakeObs]:
    """Build and evaluate a Titan model over the analytic scene.

    Parameters:
        scene: The patched analytic backplane class.
        nav_config_with: Builds a configuration from an override mapping.
        center_vu: Titan's field-of-view center.
        occluder: When True, a nearer moon covers enough of the disc to
            drive the occlusion hard-zero, leaving every drawn quantity
            (center, radii, axis) untouched.
        config_override: Optional override sections layered onto the config
            after the satellite list.
    """
    scene.sub_solar_offset_vu = (10.0, 0.0)
    scene.ring_radius_at_u = None
    scene.titan_center_vu = center_vu
    scene.occluder_center_vu = center_vu if occluder else None
    scene.occluder_radius_px = 20.0
    extra = (
        {'RHEA': _inventory_entry((center_vu[0], center_vu[1]), 20.0, 5.0e5)} if occluder else {}
    )
    obs = _scene_obs(titan_entry=_inventory_entry(center_vu, 26.0, 1.2e6), extra=extra)
    overrides = _satellites_override(('TITAN', 'RHEA') if occluder else ('TITAN',))
    if config_override is not None:
        overrides.update(config_override)
    config = nav_config_with(overrides)
    model = NavModelTitan.instances_for_obs(cast(Any, obs), config=config)[0]
    model.create_model()
    return cast(NavModelTitan, model), obs


def test_to_annotations_emits_one_annotation(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A navigable Titan contributes exactly one annotation."""
    model, _obs = _annotated_model(scene, nav_config_with)
    assert len(model.to_annotations(cast(Any, None)).annotations) == 1


def test_annotation_overlay_matches_the_extended_frame(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The overlay is extfov-shaped, which the Annotation itself enforces."""
    model, obs = _annotated_model(scene, nav_config_with)
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    assert annotation.overlay.shape == obs.extdata_shape_vu


def test_annotation_draws_the_envelope_circle(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The circle is painted at the envelope radius around the disc center."""
    model, _obs = _annotated_model(scene, nav_config_with)
    geometry = model.geometry_inputs
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    painted = _painted_near(
        annotation.overlay, geometry.predicted_center_vu, geometry.r_env_px, 0.0
    )
    assert painted is True


def test_annotation_uses_the_body_overlay_color(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """Titan's overlay is drawn in the same color as every other body's limb."""
    model, _obs = _annotated_model(scene, nav_config_with)
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    assert tuple(annotation.overlay_color) == tuple(Config().sky.bodies.label_limb_color)


def test_annotation_labels_the_body(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The overlay carries the body label every other body overlay carries."""
    model, _obs = _annotated_model(scene, nav_config_with)
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    assert annotation.text_info_list[0].text == 'TITAN'


def test_annotation_label_names_a_low_reliability_feature(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """A hard-zeroed frame says so; a dotted circle alone would not explain it.

    The label states what the model measured -- reliability below the
    per-type threshold -- rather than a gate verdict, because manual
    navigation renders the same overlay with the gate deliberately skipped.
    """
    model, _obs = _annotated_model(scene, nav_config_with, occluder=True)
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    assert annotation.text_info_list[0].text == 'TITAN (low reliability)'


def test_low_reliability_annotation_overlay_is_dotted(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The same geometry draws fewer pixels once its feature scores below the gate."""
    kept_model, _kept_obs = _annotated_model(scene, nav_config_with)
    kept = kept_model.to_annotations(cast(Any, None)).annotations[0]
    gated_model, _gated_obs = _annotated_model(scene, nav_config_with, occluder=True)
    gated = gated_model.to_annotations(cast(Any, None)).annotations[0]
    assert int(gated.overlay.sum()) < int(kept.overlay.sum())


def test_gated_dot_spacing_is_configurable(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """sky.titan.annotation.gated_dot_spacing of one renders a gated overlay solid."""
    kept_model, _kept_obs = _annotated_model(scene, nav_config_with)
    kept = kept_model.to_annotations(cast(Any, None)).annotations[0]
    solid_gated_model, _obs = _annotated_model(
        scene,
        nav_config_with,
        occluder=True,
        config_override={'sky': {'titan': {'annotation': {'gated_dot_spacing': 1}}}},
    )
    solid_gated = solid_gated_model.to_annotations(cast(Any, None)).annotations[0]
    assert int(solid_gated.overlay.sum()) == int(kept.overlay.sum())


def test_annotation_avoids_placing_text_over_the_disc(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The label-avoid mask covers the envelope so text lands off the body."""
    model, _obs = _annotated_model(scene, nav_config_with)
    geometry = model.geometry_inputs
    annotation = model.to_annotations(cast(Any, None)).annotations[0]
    assert annotation.avoid_mask is not None
    v = round(geometry.predicted_center_vu[0])
    u = round(geometry.predicted_center_vu[1] + 0.5 * geometry.r_env_px)
    assert bool(annotation.avoid_mask[v, u]) is True


def test_annotation_renders_into_the_summary_overlay(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The annotation composites into the RGB the summary PNG is written from."""
    model, obs = _annotated_model(scene, nav_config_with)
    geometry = model.geometry_inputs
    rgb = model.to_annotations(cast(Any, None)).combine(offset=(0.0, 0.0), include_text=False)
    assert rgb is not None
    margin_v, margin_u = obs.extfov_margin_vu
    center_fov = (
        geometry.predicted_center_vu[0] - margin_v,
        geometry.predicted_center_vu[1] - margin_u,
    )
    assert _painted_near(rgb[..., 0] > 0, center_fov, geometry.r_env_px, 0.0) is True


def test_summary_overlay_follows_the_navigated_offset(
    scene: type[_SceneBackplane], nav_config_with: NavConfigWith
) -> None:
    """The committed offset shifts the overlay onto the fitted center.

    This is what makes a predicted-geometry overlay a picture of the fit:
    the summary PNG combines annotations at the navigated offset, so the
    center cross lands where the technique put the body.
    """
    model, obs = _annotated_model(scene, nav_config_with)
    geometry = model.geometry_inputs
    rgb = model.to_annotations(cast(Any, None)).combine(offset=(4.0, -3.0), include_text=False)
    assert rgb is not None
    margin_v, margin_u = obs.extfov_margin_vu
    center_fov = (
        geometry.predicted_center_vu[0] - margin_v + 4.0,
        geometry.predicted_center_vu[1] - margin_u - 3.0,
    )
    assert _painted_near(rgb[..., 0] > 0, center_fov, 0.0, 0.0) is True
