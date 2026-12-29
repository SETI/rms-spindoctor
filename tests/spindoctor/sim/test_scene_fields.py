"""The scene field helpers' default limb roughness, from the body-shape table."""

from types import SimpleNamespace
from typing import Any

import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.scene.fields import MAX_LIMB_ROUGHNESS_RMS, default_limb_roughness_rms


def test_default_limb_roughness_of_an_unnamed_body_is_zero() -> None:
    """A body that leaves ``name`` out has no published roughness."""
    assert default_limb_roughness_rms(None) == 0.0


_LIMB_FIT_NAMES = sorted(
    name
    for name, entry in DEFAULT_CONFIG.sky.bodies.shape.items()
    if entry.ellipsoid_rms_residual_basis == 'limb_fit' and entry.shape_class_hint != 'irregular'
)


@pytest.mark.parametrize('name', _LIMB_FIT_NAMES)
def test_limb_fit_roughness_is_within_the_key_range(name: str) -> None:
    """Every limb-fit roughness is one ``limb_roughness_rms`` accepts."""
    assert 0.0 < default_limb_roughness_rms(name) <= MAX_LIMB_ROUGHNESS_RMS


def test_limb_fit_roughness_is_the_residual_over_the_mean_radius() -> None:
    """The fraction is the table's km residual over the mean of its radii."""
    entry = DEFAULT_CONFIG.sky.bodies.shape['MIMAS']
    assert entry.radii_km is not None
    assert entry.ellipsoid_rms_residual_km is not None
    expected = entry.ellipsoid_rms_residual_km / (sum(entry.radii_km) / 3.0)
    assert default_limb_roughness_rms('mimas') == pytest.approx(expected)


def test_a_residual_over_the_key_range_is_capped_at_the_range() -> None:
    """A table entry whose residual exceeds the key's maximum yields the maximum."""
    entry = SimpleNamespace(
        ellipsoid_rms_residual_basis='limb_fit',
        ellipsoid_rms_residual_km=50.0,
        radii_km=(100.0, 100.0, 100.0),
        shape_class_hint='ellipsoid',
    )
    config: Any = SimpleNamespace(sky=SimpleNamespace(bodies=SimpleNamespace(shape={'BIG': entry})))
    assert default_limb_roughness_rms('big', config) == MAX_LIMB_ROUGHNESS_RMS


def test_an_irregular_body_takes_no_roughness() -> None:
    """An irregular body is drawn as a mesh, which refuses the key, so it takes none."""
    assert default_limb_roughness_rms('PHOEBE') == 0.0


@pytest.mark.parametrize('name', ['TITAN', 'HYPERION'])
def test_a_residual_that_is_not_a_limb_fit_leaves_the_body_smooth(name: str) -> None:
    """An IAU-table or estimated residual is not inherited."""
    assert default_limb_roughness_rms(name) == 0.0


def test_a_body_with_no_table_entry_is_smooth() -> None:
    """A made-up body name has no entry to inherit from."""
    assert default_limb_roughness_rms('NOT-A-MOON') == 0.0
