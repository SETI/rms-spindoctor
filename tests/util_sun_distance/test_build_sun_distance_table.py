"""Tests for the builder of the simulator's table of heliocentric distances.

The builder lives in ``util/sun_distance/build_sun_distance_table.py``, outside the importable
package, and is loaded under its own module name.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import pytest

_BUILDER = (
    Path(__file__).resolve().parents[2] / 'util' / 'sun_distance' / 'build_sun_distance_table.py'
)


def _load_builder() -> ModuleType:
    """Load ``util/sun_distance/build_sun_distance_table.py`` as a uniquely named module."""
    spec = importlib.util.spec_from_file_location('sun_distance_builder', _BUILDER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The builder imports a host module that reads OOPS_RESOURCES at load. CI leaves it unset, and
# the module is skipped there as the other resource-dependent modules are.
if 'OOPS_RESOURCES' not in os.environ:
    pytest.skip('OOPS_RESOURCES is not set; skipping the builder tests', allow_module_level=True)

builder = _load_builder()


def test_a_body_with_partial_spice_coverage_leaves_no_row_and_the_others_build(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A body whose kernel stops inside the window is reported, and the rest still build."""

    def window_mean_au(body: str, start: str, end: str) -> tuple[float, int]:
        """A distance for Jupiter, and the error of a kernel that ends early for Saturn."""
        if body == 'SATURN':
            raise OSError('insufficient ephemeris data has been loaded')
        return 5.2, 3

    monkeypatch.setattr(builder.cassini_iss, 'initialize', lambda: None)
    monkeypatch.setattr(builder, 'window_mean_au', window_mean_au)
    monkeypatch.setattr(
        builder,
        'WINDOWS',
        {'SATURN': ('2004-07-01', '2017-09-15', 'a'), 'JUPITER': ('1995-12-07', '2003-09-21', 'b')},
    )
    table = builder.build()
    assert [row['body'] for row in table['rows']] == ['JUPITER']
    assert 'SATURN: no row (OSError' in capsys.readouterr().err
