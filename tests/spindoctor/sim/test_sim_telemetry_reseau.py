"""Telemetry reseau scars: patches on the reseau lattice, thinned to the mark count.

The ``reseau_scars`` mode emulates the patches that a ground pipeline leaves behind
when it removes the reseau marks.  These tests check that the patches smooth the frame, that the
lattice is thinned to the configured mark count and spans the archive frame, and
that the mode is a no-op at probability 0.
"""

import numpy as np
from tests.spindoctor.sim.scenes import telemetry_context

from spindoctor.sim.render.telemetry.artifacts import _reseau_lattice, apply_reseau_scars


def test_reseau_scars_smooth_lattice_patches() -> None:
    """Reseau scars smooth patches on the lattice, lowering local variation."""
    rng = np.random.default_rng(4)
    signal = rng.uniform(0.0, 100.0, size=(128, 128))
    before = signal.copy()
    record = apply_reseau_scars(
        signal,
        {'probability': 1.0, 'spacing_px': 46, 'patch_radius_px': 4, 'mark_count': 202},
        np.random.default_rng(1),
        telemetry_context(),
    )
    # (40, 23) is a lattice point whose patch lies wholly inside the frame.
    patch = np.s_[36:45, 19:28]
    assert record['active'] is True
    assert record['marks'] > 0
    assert signal[patch].std() < 0.5 * before[patch].std()


def test_reseau_scars_plant_the_requested_mark_count() -> None:
    """The scars thin the lattice to the configured mark count, not a fixed one."""
    signal = np.zeros((400, 400), dtype=np.float64)
    record = apply_reseau_scars(
        signal,
        {'probability': 1.0, 'spacing_px': 46, 'patch_radius_px': 4, 'mark_count': 40},
        np.random.default_rng(1),
        telemetry_context(),
    )
    assert record['marks'] == 40


def test_reseau_lattice_spans_the_archive_frame() -> None:
    """At the 1000x1000 GEOMED size and 59-pixel spacing, the 202 marks span the frame."""
    points = _reseau_lattice(1000, 1000, 59, 202)
    assert len(points) == 202
    rows = [v for v, _u in points]
    assert max(rows) - min(rows) >= 0.9 * 1000


def test_reseau_scars_disabled_at_zero_probability() -> None:
    """A zero probability plants no scars."""
    rng = np.random.default_rng(5)
    signal = rng.uniform(0.0, 100.0, size=(128, 128))
    before = signal.copy()
    record = apply_reseau_scars(
        signal,
        {'probability': 0.0, 'spacing_px': 46, 'patch_radius_px': 4},
        np.random.default_rng(1),
        telemetry_context(),
    )
    assert record['active'] is False
    assert np.array_equal(signal, before)
