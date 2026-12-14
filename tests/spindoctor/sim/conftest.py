"""Fixtures shared by the simulator tests.

The base scenes themselves are plain functions in ``scenes.py`` beside this file, so a
module can also build parametrize lists and constants from them at import time.
Each fixture here hands its test a fresh scene the test may change freely.
"""

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from tests.spindoctor.sim.scenes import body_scene, frame_scene, with_ring_planet

from spindoctor.obs import obs_inst_sim
from spindoctor.schema import parse as schema_parse
from spindoctor.sim.render import driver
from spindoctor.sim.scene import validate


@pytest.fixture
def empty_frame() -> dict[str, Any]:
    """A 64 x 64 coiss_nac frame with random seed 1 and nothing in view."""
    return frame_scene()


@pytest.fixture
def lit_body_frame() -> dict[str, Any]:
    """The empty frame holding one fully lit spherical body of radius 10 at its center."""
    return body_scene()


#: The tests whose subject is a ring system or a body that leaves out its range.
_TESTS_OF_A_MISSING_RANGE = frozenset(
    {
        'test_spk_error_requires_ring_system_range_km',
        'test_the_validator_enforces_the_kind_shape_table',
        'test_a_length_in_km_needs_the_system_range',
        'test_ring_system_over_body_requires_both_ranges',
        'test_overlapping_ring_without_range_km_is_an_error',
        'test_overlapping_bodies_without_range_km_are_an_error',
    }
)


@pytest.fixture(autouse=True)
def _ring_systems_state_their_planet(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[None]:
    """Give a scene mapping with a ring system a small planet before it is parsed.

    A ring system states its planet and range, which most tests of the rings do not read.
    The scene mapping a test writes gains a planet one pixel in radius.
    """
    if request.node.originalname in _TESTS_OF_A_MISSING_RANGE:
        yield
        return
    parse: Callable[..., Any] = schema_parse

    def parse_with_planet(cls: type, raw: dict[str, Any], **kwargs: Any) -> Any:
        """Parse a scene mapping after it gains its ring planet."""
        if cls.__name__ == 'Scene' and isinstance(raw, dict):
            raw = with_ring_planet(raw)
        return parse(cls, raw, **kwargs)

    for module in (validate, obs_inst_sim, driver):
        monkeypatch.setattr(module, 'parse', parse_with_planet)
    yield
