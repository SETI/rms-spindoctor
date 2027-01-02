"""Test setup for the FOV distortion tool.

The decomposition tests draw stars through the simulator's distortion stage, whose
results depend on the NumPy SIMD pin that the ``tests`` package applies on import, so
the package is imported here, before any test module imports NumPy.
"""

import tests  # noqa: F401
