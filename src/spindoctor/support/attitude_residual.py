"""Compare two cameras' recorded attitude corrections through their fixed rotation.

Two cameras on one spacecraft that expose at the same moment share one bus
attitude, so the correction navigation finds for one camera, rotated through the
constant rotation between the two camera frames, predicts the correction for the
other.  This module measures how far the second camera's own recorded correction
is from that prediction.  The frame rotation comes from SPICE, and the
corrections from the ``pointing`` blocks that navigation records.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cspyce
import numpy as np

from spindoctor.support.types import NDArrayFloatType

__all__ = ['AttitudeResidual', 'attitude_residual']


@dataclass(frozen=True)
class AttitudeResidual:
    """How far one camera's correction is from its partner's prediction of it.

    Parameters:
        cross_boresight_rad: Magnitude, in radians, of the residual rotation
            about the two axes perpendicular to the boresight.  This is the
            part that shifts the image.
        about_boresight_rad: Magnitude, in radians, of the residual rotation
            about the boresight, which twists the image.
        cross_boresight_px: ``cross_boresight_rad`` in pixels of the camera the
            residual is measured in.
    """

    cross_boresight_rad: float
    about_boresight_rad: float
    cross_boresight_px: float


def _correction(pointing: Mapping[str, Any]) -> NDArrayFloatType:
    """Return the camera-frame rotation that takes the original attitude to the corrected one.

    Parameters:
        pointing: A ``pointing`` block with ``cmatrix`` and ``cmatrix_original``.

    Returns:
        The rotation ``C_corrected . C_original^T``, a 3x3 matrix.
    """
    corrected = np.asarray(pointing['cmatrix'], dtype=np.float64).reshape(3, 3)
    original = np.asarray(pointing['cmatrix_original'], dtype=np.float64).reshape(3, 3)
    result: NDArrayFloatType = corrected @ original.T
    return result


def attitude_residual(
    own: Mapping[str, Any],
    partner: Mapping[str, Any],
    et: float,
    *,
    pixels_per_rad: float,
) -> AttitudeResidual:
    """Measure the residual between a camera's correction and its partner's, carried over.

    Parameters:
        own: The ``pointing`` block of the camera the residual is measured in.
        partner: The ``pointing`` block of the partner camera.
        et: The ephemeris time the frame rotation is evaluated at.
        pixels_per_rad: The pixel scale of the camera the residual is measured in.

    Returns:
        The residual, as the rotation that takes the partner's correction, carried
        into this camera's frame, to this camera's own.
    """
    frame_rotation = np.asarray(
        cspyce.pxform(str(partner['camera_frame']), str(own['camera_frame']), et),
        dtype=np.float64,
    )
    predicted = frame_rotation @ _correction(partner) @ frame_rotation.T
    residual = _correction(own) @ predicted.T
    axis, angle = cspyce.raxisa(residual)
    vector = np.asarray(axis, dtype=np.float64) * float(angle)
    cross = float(np.hypot(vector[0], vector[1]))
    return AttitudeResidual(
        cross_boresight_rad=cross,
        about_boresight_rad=float(abs(vector[2])),
        cross_boresight_px=cross * pixels_per_rad,
    )
