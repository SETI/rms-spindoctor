"""Star photometry tools: zero points, PSFs, and star limits measured on real frames.

The programs here read real frames and measure their stars.  Several import the
simulator's realism profiles, which need the NumPy SIMD pin of the ``tests`` package.
"""

# Importing ``tests`` first applies its NumPy SIMD pin (``NPY_DISABLE_CPU_FEATURES``)
# before any program here imports NumPy.  ``python -m util.star_photometry.<name>``
# imports this package before the program module.
import tests  # noqa: F401
