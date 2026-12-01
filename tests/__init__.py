"""The test suite.

Importing this package pins NumPy's SIMD dispatch to the x86-64 baseline before
NumPy is first imported.  NumPy picks vectorized code paths by CPU, and they
differ in the last bits of their results.  The simulator draws its noise one pixel
at a time, so such a difference rarely reaches a pixel's noise, and the simulator
baselines compare offsets and confidence within a tolerance.  Every committed render
and gallery image is compared exactly, though, and a sweep check can sit near its
threshold, so a last-bit difference that falls on a mask edge or a rounding step
can fail one.  With every x86 machine on the baseline path, the committed
baselines, renders, and gallery images reproduce on any of them.
The package is imported both by pytest and by the ``python -m
tests.integration...`` tools that regenerate those files, so both see the same
pin.

The pin applies on x86-64 with NumPy 2.4 or later, whose dispatch groups it
names.  It is a default: a value already in ``NPY_DISABLE_CPU_FEATURES`` wins.

NumPy reads the variable once, when it is first imported, so a script that imports
NumPy (or anything that imports it, such as ``spindoctor``) before this package
would run unpinned.  Its simulator results would then differ in their last digits
from the committed baselines while looking like ordinary results, and a scene
checked that way seems to depend on what ran before it.  Importing this package
after NumPy without the variable set therefore raises :class:`RuntimeError`.
"""

import os
import platform
import sys
from importlib.metadata import version

NUMPY_SIMD_ABOVE_BASELINE = 'X86_V3 X86_V4 AVX512_ICL AVX512_SPR'
"""The NumPy dispatch groups above the x86-64-v2 baseline, which the pin disables."""


def _pin_numpy_simd() -> None:
    """Default ``NPY_DISABLE_CPU_FEATURES`` to every group above the baseline.

    Raises:
        RuntimeError: If the variable is unset and NumPy is already imported, so the
            pin could no longer take effect.
    """
    if platform.machine().lower() not in {'x86_64', 'amd64'}:
        return
    major, minor = (int(part) for part in version('numpy').split('.')[:2])
    if (major, minor) < (2, 4):
        return
    if 'NPY_DISABLE_CPU_FEATURES' in os.environ:
        return
    if 'numpy' in sys.modules:
        raise RuntimeError(
            'NumPy was imported before the tests package, so its SIMD pin cannot take '
            'effect and simulator results would differ in their last digits from the '
            'committed files; import tests before anything that imports NumPy (for '
            'example "import tests" as the first import), or set NPY_DISABLE_CPU_FEATURES '
            'in the environment'
        )
    os.environ['NPY_DISABLE_CPU_FEATURES'] = NUMPY_SIMD_ABOVE_BASELINE


_pin_numpy_simd()
