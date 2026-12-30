"""Unit tests for the ``ObsInst`` instrument mix-in helpers."""

from typing import Any

import pytest
from starcat import Star
from tests.packaged_sections import raw_camera

from spindoctor.obs.obs_inst import HOST_CLOCK_FIELDS, ObsInst, host_clock_facts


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


def test_the_clock_facts_are_the_hosts_values_as_text() -> None:
    """The five clock facts are the host's subfields, unchanged, under the host's names."""
    subfields = {
        'exposure_start_sclk': '1/1635282917.129',
        'exposure_midtime_sclk': '1/1635282917.157',
        'exposure_end_sclk': '1/1635282917.186',
        'spacecraft_clock_start_count': '1635282917.063',
        'spacecraft_clock_stop_count': '1635282917.118',
        'filter1': 'CL1',
    }
    assert host_clock_facts(subfields) == {name: subfields[name] for name in HOST_CLOCK_FIELDS}


def test_a_clock_fact_the_host_gives_none_of_is_null() -> None:
    """A subfield the host leaves out is recorded as null, and the others are kept."""
    facts = host_clock_facts({'exposure_start_sclk': '1/00597509:09:7:2'})
    assert facts['exposure_start_sclk'] == '1/00597509:09:7:2'
    assert facts['exposure_midtime_sclk'] is None
    assert facts['spacecraft_clock_stop_count'] is None
    assert list(facts) == list(HOST_CLOCK_FIELDS)
