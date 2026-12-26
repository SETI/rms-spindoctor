"""Unit tests for the ``ObsInst`` instrument mix-in helpers."""

from typing import Any

import pytest
from starcat import Star
from tests.packaged_sections import raw_camera

from spindoctor.obs.obs_inst import ObsInst


class _ConcreteObsInst(ObsInst):
    """Minimal concrete ``ObsInst`` for exercising the generic helpers.

    The abstract methods are stubbed so the class can be instantiated
    without a real ``Obs`` / ``oops.Observation`` backing it.
    """

    @staticmethod
    def from_file(path: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    @property
    def camera(self) -> str:
        return 'TEST'

    def star_min_usable_vmag(self) -> float:
        return 0.0

    def star_max_usable_vmag(self) -> float:
        return 20.0

    def get_public_metadata(self) -> dict[str, Any]:
        return {}


def _make_star(vmag: float) -> Star:
    """Build a ``Star`` carrying the given visual magnitude."""
    star = Star()
    star.vmag = vmag
    return star


@pytest.mark.parametrize(
    ('vmag', 'size'), [(4.0, (3, 3)), (99.0, (7, 7))], ids=['brighter', 'fainter-than-all']
)
def test_star_psf_size_follows_the_magnitude_bins(vmag: float, size: tuple[int, int]) -> None:
    """A star takes the first bin it is brighter than, or the last when fainter than all."""
    inst = _ConcreteObsInst()
    inst._camera_block = raw_camera(star_psf_sizes={5: (3, 3), 10: (7, 7)})
    assert inst.star_psf_size(_make_star(vmag)) == size


def test_shutter_mode_defaults_to_none() -> None:
    """An instrument whose host exposes no shutter mode reports None."""
    assert _ConcreteObsInst().shutter_mode is None
