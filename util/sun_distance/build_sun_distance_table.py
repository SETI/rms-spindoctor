"""Build the simulator's table of heliocentric distances from SPICE.

Usage::

    python util/sun_distance/build_sun_distance_table.py [<out_file>]

A scene that states no Sun distance, and has no SPICE at its time, takes the distance of
its camera's primary target from this table (see
:mod:`spindoctor.sim.instruments.sun_distance`).  Each row is the mean distance, in AU, of
a body from the Sun over an epoch window, found by sampling the window evenly (one
sample a day, at least two) through the same oops path lookup the navigator uses for a
real frame (``oops.path.Path.as_waypoint(body).wrt('SUN')``), with the kernels that
``oops.hosts.cassini.iss.initialize`` furnishes.  A row records its window, its sample
count, and the SPK kernels that were loaded. Each value traces to a measurement.

The windows are those of the encounters that the cameras of the catalog observed: Saturn
over the Cassini orbital tour, Jupiter over the Galileo orbital tour, and Pluto, Uranus, and
Neptune on the day of each planet's flyby.  A moon takes its planet's row.  The script reports
a body whose ephemeris is missing from the loaded kernels and does not write a row for it.

The default output is ``src/spindoctor/sim/instruments/sun_distances.json``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cspyce
import numpy as np
import oops
import oops.hosts.cassini.iss as cassini_iss

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.sun_distance import KM_PER_AU
from spindoctor.support.time import utc_to_et

REPO = Path(__file__).resolve().parents[2]
OUT_FILE = REPO / 'src/spindoctor/sim/instruments/sun_distances.json'

# Samples per day of the window, and the fewest samples of a row.
SAMPLES_PER_DAY = 1
MIN_SAMPLES = 2

# Each body and the UTC window its mean is taken over, with the reason for the window.
WINDOWS: dict[str, tuple[str, str, str]] = {
    'SATURN': ('2004-07-01', '2017-09-15', 'the Cassini orbital tour'),
    'JUPITER': ('1995-12-07', '2003-09-21', 'the Galileo orbital tour'),
    'PLUTO': ('2015-07-14', '2015-07-15', 'the New Horizons flyby day'),
    'URANUS': ('1986-01-24', '1986-01-25', 'the Voyager 2 flyby day'),
    'NEPTUNE': ('1989-08-25', '1989-08-26', 'the Voyager 2 flyby day'),
}

# Moons that take a planet's row beyond those of the satellite config.
SATELLITES: dict[str, tuple[str, ...]] = {
    'SATURN': (
        'MIMAS',
        'ENCELADUS',
        'TETHYS',
        'DIONE',
        'RHEA',
        'TITAN',
        'HYPERION',
        'IAPETUS',
        'PHOEBE',
        'JANUS',
        'EPIMETHEUS',
        'PROMETHEUS',
        'PANDORA',
        'ATLAS',
        'PAN',
        'PALLENE',
    ),
    'JUPITER': ('IO', 'EUROPA', 'GANYMEDE', 'CALLISTO', 'AMALTHEA', 'CALLIRRHOE'),
    'PLUTO': ('CHARON', 'NIX', 'HYDRA'),
    'URANUS': (),
    'NEPTUNE': (),
}


def window_mean_au(body: str, start: str, end: str) -> tuple[float, int]:
    """The mean heliocentric distance of a body over a window.

    Parameters:
        body: The body's SPICE name.
        start: The window's first UTC date.
        end: The window's last UTC date.

    Returns:
        The mean distance in AU and the number of samples.
    """
    first, last = utc_to_et(start), utc_to_et(end)
    days = (last - first) / 86400.0
    count = max(MIN_SAMPLES, math.ceil(days * SAMPLES_PER_DAY) + 1)
    path = oops.path.Path.as_waypoint(body).wrt('SUN')
    distances = [
        float(path.event_at_time(float(et)).pos.norm().vals)
        for et in np.linspace(first, last, count)
    ]
    return float(np.mean(distances)) / KM_PER_AU, count


def loaded_spk_names() -> list[str]:
    """The names of the SPK kernels that are loaded."""
    return sorted(
        {Path(str(cspyce.kdata(index, 'SPK')[0])).name for index in range(cspyce.ktotal('SPK'))}
    )


def satellites() -> dict[str, list[str]]:
    """The moons of each planet with a window: those of the satellite config and the extras."""
    configured = DEFAULT_CONFIG.sky.satellites
    return {
        planet: sorted({*configured.get(planet, ()), *extras})
        for planet, extras in SATELLITES.items()
    }


def build() -> dict[str, Any]:
    """The table: one row per body whose ephemeris is loaded, and the moons of each planet."""
    cassini_iss.initialize()
    rows = []
    for body, (start, end, why) in WINDOWS.items():
        try:
            distance_au, count = window_mean_au(body, start, end)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            print(f'{body}: no row ({type(error).__name__}: {error})', file=sys.stderr)
            continue
        rows.append(
            {
                'body': body,
                'distance_au': distance_au,
                'epoch_start': start,
                'epoch_end': end,
                'samples': count,
                'window': why,
            }
        )
    return {
        'rows': rows,
        'satellites': satellites(),
        'spk_kernels': loaded_spk_names(),
    }


def main() -> None:
    """Write the table to the file named on the command line, or to the default."""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_FILE
    out.write_text(json.dumps(build(), indent=2, sort_keys=True) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
