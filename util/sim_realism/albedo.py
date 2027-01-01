"""A body's normal albedo, measured from the I/F of its disc in a real frame.

The simulator draws a body's surface as its normal albedo times its photometric law,
which is 1 where the surface is lit and viewed head-on at zero phase.  A matched
simulated frame takes the real body's brightness from the real frame: each disc pixel's
I/F divided by the law's value at that pixel's lighting and viewing angles is one
estimate of the normal albedo, and :func:`disc_normal_albedo` returns their median.

Only pixels where the Sun and the camera are both within about 73 degrees of overhead
count (both cosines at least 0.3).  Near the terminator and the limb the law's value is
small, so the division magnifies the noise and any error in the pixel's angles.  The
caller leaves out pixels near the edge of the disc, where the optics blur the disc into
the sky.

A real calibrated product's dark sky keeps a residual level, and the disc carries it too.
A matched scene that states the real frame's sky level adds that level to every pixel.
The caller passes the level in I/F, and it comes off each disc pixel's I/F before the
division, so the matched disc carries the level once.

Some cameras' calibration divides a polarizer frame by the efficiency of the combination
with the clear element in the polarizer's place.  The frame's I/F then carries the
polarizer combination's throughput over the clear combination's
(:func:`~spindoctor.sim.instruments.resolvers.resolve_calibration_polarizer_factor`).  A
matched frame through the same filter carries the same ratio.  The caller passes that
ratio.  Each disc pixel's I/F, less the sky level, is divided by it, so the albedo is the
surface's.  The matched body, drawn at that albedo and calibrated through the same
filter, reads the real disc's I/F.
"""

from __future__ import annotations

import numpy as np

from spindoctor.sim.render.bodies.photometry import shade_surface
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'MIN_ALBEDO_PIXELS',
    'MIN_DISC_COSINE',
    'disc_normal_albedo',
]

MIN_DISC_COSINE = 0.3
"""The smallest cosine of incidence or emission a disc pixel may have and still count."""

MIN_ALBEDO_PIXELS = 50
"""The fewest disc pixels that give a normal albedo."""


def disc_normal_albedo(
    disc_if: NDArrayFloatType,
    cos_incidence: NDArrayFloatType,
    cos_emission: NDArrayFloatType,
    *,
    law: str,
    phase_angle: float,
    minnaert_k: float = 0.5,
    sky_if: float = 0.0,
    calibration_factor: float = 1.0,
) -> float | None:
    """The median normal albedo of a body's disc pixels under a photometric law.

    Parameters:
        disc_if: The I/F of each disc pixel, any shape.
        cos_incidence: The cosine of the solar incidence angle at each pixel.
        cos_emission: The cosine of the emission angle at each pixel.
        law: The photometric law the albedo is measured against, one of
            :data:`~spindoctor.sim.scene.truth_body.PHOTOMETRIC_LAWS`.
        phase_angle: The phase angle in radians, which the lunar-Lambert law reads.
        minnaert_k: The Minnaert exponent, which the Minnaert law reads.
        sky_if: The real frame's sky level in I/F, added to every pixel by the matched
            scene.  It is subtracted from each disc pixel's I/F before the division.  0,
            the default, takes the I/F as it is.
        calibration_factor: The factor left on the surface's I/F by the frame's
            calibration.  Each disc pixel's I/F less ``sky_if`` is divided by it.  1, the
            default, takes that I/F as the surface's.

    Returns:
        The median over the pixels whose I/F is finite, whose two cosines are both at
        least 0.3, and where the law's value is positive and the I/F divided by it is
        finite, of that quotient.  None when fewer than 50 pixels count or the median
        is not positive.
    """
    values = (np.asarray(disc_if, dtype=np.float64).ravel() - sky_if) / calibration_factor
    mu0 = np.asarray(cos_incidence, dtype=np.float64).ravel()
    mu = np.asarray(cos_emission, dtype=np.float64).ravel()
    keep = np.isfinite(values) & (mu0 >= MIN_DISC_COSINE) & (mu >= MIN_DISC_COSINE)
    shaded = np.zeros(values.shape)
    shaded[keep] = shade_surface(
        mu0[keep], mu[keep], law=law, phase_angle=phase_angle, minnaert_k=minnaert_k
    )
    # A law value that underflows to zero (a large Minnaert exponent) does not give an
    # estimate, and neither does one so small that the division overflows.
    keep &= np.isfinite(shaded) & (shaded > 0.0)
    with np.errstate(over='ignore'):
        ratios = values[keep] / shaded[keep]
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size < MIN_ALBEDO_PIXELS:
        return None
    albedo = float(np.median(ratios))
    if not albedo > 0.0:
        return None
    return albedo
