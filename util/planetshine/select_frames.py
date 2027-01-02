"""List Cassini ISS night-side frames of Saturn's midsize moons for the planetshine check.

Usage::

    python -m util.planetshine.select_frames > candidates.txt

The program reads the PDS3 index table and the moon, Saturn, and ring geometry summary
tables of each COISS_2xxx volume under ``PDS3_HOLDINGS_DIR``, and prints one line for each
frame of Mimas, Enceladus, Tethys, or Dione that meets all of these conditions:

- The moon's center and limb are both in the frame: the emission angle on the moon spans
  from under 10 degrees to over 85 degrees.
- The moon's radius is 20 to 200 pixels at the resolution of its center.
- The phase angle at the moon's center is at least 110 degrees, so most of the visible
  disc is night side.
- The Sun-Saturn-moon angle ``beta`` and the Saturn-moon-camera angle ``alpha_p`` are both
  at most 70 degrees.  Both are measured from the point below Saturn, which is at
  longitude 0 on a synchronous moon.  ``beta`` is 180 degrees minus the angle from that
  point to the sub-solar point, and ``alpha_p`` is the angle from that point to the
  sub-observer point.
- Saturn's surface and the main rings, inside 140,000 km, are out of the frame.
- The filter is CL1+CL2, and the calibrated image exists.

Each line gives the moon, the volume, the frame ID, the camera, the phase angle, ``beta``,
``alpha_p``, the moon's radius in pixels, the exposure in milliseconds as the index table
gives it, and the image's mid time, separated by commas.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import glob
import math
import os
from typing import Any

from pdstable import PdsTable

from spindoctor.sim.scene.idealized import table_semi_axes_km

#: The moons of the comparison.
MOONS = ('MIMAS', 'ENCELADUS', 'TETHYS', 'DIONE')

#: The least phase angle at the moon's center, in degrees.
MIN_PHASE_DEG = 110.0

#: The largest ``beta`` and ``alpha_p``, in degrees.
MAX_PLANET_ANGLE_DEG = 70.0

#: The moon's radius in pixels, least and largest.
RADIUS_PX = (20.0, 200.0)

#: A ring radius in the frame below this many km puts the main rings in it.
MAIN_RING_OUTER_KM = 140000.0

#: Values below this mark a geometry summary column that does not apply to the frame.
NOT_APPLICABLE_BELOW = -900.0


def mean_radius_km(moon: str) -> float:
    """A moon's mean radius from the body-shape table.

    Parameters:
        moon: The moon's name.

    Returns:
        The geometric mean of its semi-axes, in km.
    """
    semi_axes = table_semi_axes_km(moon)
    assert semi_axes is not None
    semi_a, semi_b, semi_c = semi_axes
    return float((semi_a * semi_b * semi_c) ** (1.0 / 3.0))


def angle_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """The angle between two points on a sphere.

    Parameters:
        lat1: The first point's latitude, in degrees.
        lon1: The first point's longitude, in degrees.
        lat2: The second point's latitude, in degrees.
        lon2: The second point's longitude, in degrees.

    Returns:
        The angle, in degrees.
    """
    l1, o1, l2, o2 = (math.radians(value) for value in (lat1, lon1, lat2, lon2))
    cosine = math.sin(l1) * math.sin(l2) + math.cos(l1) * math.cos(l2) * math.cos(o1 - o2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def table_rows(label: str) -> list[dict[str, Any]]:
    """The rows of a PDS3 table.

    Parameters:
        label: The table's label file.

    Returns:
        One mapping of column name to value for each row.
    """
    rows: list[dict[str, Any]] = PdsTable(label).dicts_by_row()
    return rows


def volume_candidates(
    holdings: str, volume: str, radius_km: dict[str, float]
) -> list[tuple[Any, ...]]:
    """The candidate frames of one volume.

    Parameters:
        holdings: The PDS3 holdings directory.
        volume: The volume, such as ``COISS_2025``.
        radius_km: Each moon's mean radius, in km.

    Returns:
        One tuple for each candidate, in the order of the printed line.
    """
    metadata = f'{holdings}/metadata/COISS_2xxx/{volume}'
    index = {
        row['FILE_SPECIFICATION_NAME'].strip().replace('.IMG', '.LBL'): row
        for row in table_rows(f'{metadata}/{volume}_index.lbl')
    }
    saturn = {
        row['FILE_SPECIFICATION_NAME'].strip(): row
        for row in table_rows(f'{metadata}/{volume}_saturn_summary.lbl')
    }
    ring = {
        row['FILE_SPECIFICATION_NAME'].strip(): row
        for row in table_rows(f'{metadata}/{volume}_ring_summary.lbl')
    }
    found: list[tuple[Any, ...]] = []
    for row in table_rows(f'{metadata}/{volume}_moon_summary.lbl'):
        name = row['TARGET_NAME'].strip()
        if name not in MOONS:
            continue
        spec = row['FILE_SPECIFICATION_NAME'].strip()
        resolution = row['CENTER_RESOLUTION']
        phase = row['CENTER_PHASE_ANGLE']
        if resolution <= 0 or phase < MIN_PHASE_DEG:
            continue
        if row['MINIMUM_EMISSION_ANGLE'] < NOT_APPLICABLE_BELOW:
            continue
        if not (row['MINIMUM_EMISSION_ANGLE'] < 10 and row['MAXIMUM_EMISSION_ANGLE'] > 85):
            continue
        radius_px = radius_km[name] / resolution
        if not RADIUS_PX[0] <= radius_px <= RADIUS_PX[1]:
            continue
        beta = 180.0 - angle_deg(
            row['SUB_SOLAR_PLANETOCENTRIC_LATITUDE'], row['SUB_SOLAR_IAU_LONGITUDE'], 0.0, 0.0
        )
        alpha_p = angle_deg(
            row['SUB_OBSERVER_PLANETOCENTRIC_LATITUDE'],
            row['SUB_OBSERVER_IAU_LONGITUDE'],
            0.0,
            0.0,
        )
        if beta > MAX_PLANET_ANGLE_DEG or alpha_p > MAX_PLANET_ANGLE_DEG:
            continue
        saturn_row = saturn.get(spec)
        ring_row = ring.get(spec)
        index_row = index.get(spec)
        if index_row is None:
            continue
        if saturn_row is not None and saturn_row['MINIMUM_PHASE_ANGLE'] > NOT_APPLICABLE_BELOW:
            continue
        if ring_row is not None and (
            NOT_APPLICABLE_BELOW < ring_row['MINIMUM_RING_RADIUS'] < MAIN_RING_OUTER_KM
        ):
            continue
        filters = index_row['FILTER_NAME']
        filter_name = (
            filters.strip()
            if isinstance(filters, str)
            else '+'.join(part.strip() for part in filters)
        )
        if filter_name != 'CL1+CL2':
            continue
        frame_id = os.path.basename(spec).replace('.LBL', '')
        if not glob.glob(f'{holdings}/calibrated/COISS_2xxx/{volume}/data/*/{frame_id}_CALIB.IMG'):
            continue
        found.append(
            (
                name,
                volume,
                frame_id,
                index_row['INSTRUMENT_ID'].strip(),
                phase,
                beta,
                alpha_p,
                radius_px,
                index_row['EXPOSURE_DURATION'],
                index_row.get('IMAGE_MID_TIME', ''),
            )
        )
    return found


def main() -> None:
    """Print the candidate frames of every COISS_2xxx volume, sorted by moon."""
    holdings = os.environ['PDS3_HOLDINGS_DIR']
    radius_km = {moon: mean_radius_km(moon) for moon in MOONS}
    candidates: list[tuple[Any, ...]] = []
    for directory in sorted(glob.glob(f'{holdings}/metadata/COISS_2xxx/COISS_2[01]*')):
        volume = os.path.basename(directory)
        if volume == 'COISS_2999':
            continue
        try:
            candidates.extend(volume_candidates(holdings, volume, radius_km))
        except (OSError, KeyError, ValueError) as error:
            print(f'# {volume}: {error}')
    for candidate in sorted(candidates):
        print(
            ','.join(
                f'{value:.2f}' if isinstance(value, float) else str(value) for value in candidate
            )
        )


if __name__ == '__main__':
    main()
