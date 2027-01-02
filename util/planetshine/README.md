# Planetshine on Saturn's moons: measurements

Planetshine is sunlight that a planet reflects onto its moons. The simulator
draws it when a scene sets its `planet` key: every other body then takes the
planet's light on top of the Sun's, and a moon's night side is lit on the
hemisphere facing the planet. Of the rings' roles, the simulator draws one: the
rings' shadow darkens the part of the planet on the far side of the ring plane
from the Sun, so that part sends less light to each moon. The simulator leaves
out the other roles of the rings. It does not light the moons with the rings'
own sunlight. It does not dim the planet's light where the light crosses the
rings on its way to a moon. It does not light the rings with the planet's light
or with the moons' light. The developer guide's Planetshine section describes
the model; this report holds the measurements behind its paragraph on accuracy.

## Programs

- `compare_frames.py` compares the simulated I/F of a moon's night side with ten
  calibrated Cassini ISS frames (the tables under "Ten night-side frames").
- `irradiance_table.py` gives Saturn's light on each of its moons (the table
  under "Saturn's light on its moons").
- `select_frames.py` lists the 631 candidate frames (under "How the frames were
  chosen").

All three read `PDS3_HOLDINGS_DIR`. The first two also read the SPICE kernels
furnished by the Cassini ISS host. `compare_frames.py` takes about 4 minutes for
the ten frames, and `select_frames.py` about 4 minutes for all the volumes. Run
them as modules from the root of the repository, so that Python finds the
repository's `tests` package:

```bash
python -m util.planetshine.compare_frames
python -m util.planetshine.irradiance_table
python -m util.planetshine.select_frames > candidates.txt
```

## The sampling against closed forms

The unit tests in `tests/spindoctor/sim/render/bodies/test_planetshine.py` and
`tests/spindoctor/sim/shared/test_lighting.py` repeat these comparisons at some
of the distances and tilts.

- Seen from 1.5 and 3 planet radii, a white Lambert sphere at full phase lights
  a surface facing it 1.40 and 1.23 times as brightly as the far-field value, by
  the closed form of the integral over the visible cap. The far-field value is
  two thirds of `sin(theta)**2`, with `theta` the planet's angular radius. The
  sampled irradiance is within 0.04 percent of that closed form from 1.5 to 100
  radii.
- For a uniformly bright sphere 19 degrees in radius, the size of Saturn seen
  from Mimas, the irradiance table is within 0.03 percent of the irradiance on
  the facing element at every tilt of the normal, including the tilts at which
  the element's horizon cuts the sphere.
- With rings opaque at every radius and the Sun 30 degrees above them, the
  rings' shadow on the planet removes 0.1951 of a far white Lambert sphere's
  full-phase light, against 0.1955 by integration.

## The scene's rings against a measured profile

The committed Saturn ring scenes carry the C, B, and A rings as bands of uniform
optical depth, 0.1, 1.5, and 0.6. Take two night-side frames of Enceladus,
N1824805988_1 and N1824801508_1, with the Sun 25.4 degrees above the rings. With
the rings' shadow on Saturn from these bands, Saturn's light on the surface
element of Enceladus facing Saturn is 0.858 and 0.874 of its value without the
shadow. With the optical depth of a Cassini UVIS stellar occultation profile of
the rings at 10 km resolution, it is 0.854 and 0.871. The uniform bands
therefore let through 0.003 to 0.004 more of Saturn's unshadowed light than the
measured rings.

The profile comparison was made with a separate integrator over Saturn's disc,
which read a downloaded UVIS profile. That program is outside the repository: it
reads the downloaded profile, and it calls functions that are not part of the
simulator.

## Saturn's light on its moons

The table gives Saturn's irradiance on a surface element of each moon facing
Saturn's center, at four values of `beta`, the Sun-Saturn-moon angle, as a
percentage of the Sun's irradiance on a surface facing the Sun. For a Lambert
surface of one albedo, this is also the ratio of the night side's brightness at
the point below Saturn to the dayside's brightness at the point below the Sun.
The values are for the narrow-angle camera's CL1+CL2 at equinox, with the Sun in
the ring plane, where the rings do not cast a shadow on Saturn, and each moon at
its mean distance from Saturn over 2008, from the SPICE ephemerides. The disc
I/F is the mean over Saturn's disc seen from far away in its equatorial plane.

| `beta` (degrees) | Saturn's disc I/F | Mimas | Enceladus | Tethys | Dione | Rhea | Titan | Iapetus |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.4527 | 5.07% | 3.02% | 1.94% | 1.16% | 0.578% | 0.103% | 0.0118% |
| 40 | 0.3119 | 3.45% | 2.02% | 1.29% | 0.771% | 0.387% | 0.070% | 0.0081% |
| 90 | 0.1242 | 1.01% | 0.64% | 0.428% | 0.267% | 0.140% | 0.0267% | 0.0032% |
| 120 | 0.0545 | 0.333% | 0.221% | 0.149% | 0.0937% | 0.0521% | 0.0110% | 0.0014% |

The mean distances are 185,572 km for Mimas, 238,038 km for Enceladus, 294,673
km for Tethys, 377,415 km for Dione, 527,068 km for Rhea, 1,222,329 km for
Titan, and 3,563,790 km for Iapetus.

## Ten night-side frames

Ten calibrated CL1+CL2 frames of the night sides of Mimas, Tethys, Dione, and
Enceladus, seven from the narrow-angle camera and three from the wide-angle
camera, were compared with the simulation of each frame's geometry. The ring
system is that of the committed Saturn ring scenes. Here `psi` is the angle at
the moon's center between a surface point and the point below Saturn, and the
night side is the moon's pixels with solar incidence above 95 degrees and
emission below 75 degrees. Each frame is moved by the pointing shift that best
matches the whole moon, its sunlit crescent included.

The table gives the ratio of the measured to the simulated I/F in the band
between 0.7 and 0.9 in `cos(psi)`, except where a column heading gives another
band. "Share left by the rings' shadow" is Saturn's light on the surface element
of the moon facing Saturn, with the rings' shadow on Saturn, over the same light
without it.

| Moon | Frame | Camera | `beta` | Share left by the rings' shadow | Shifted | Unshifted | Shifted, 0.4 to 0.7 | Shifted, without the rings' shadow |
|---|---|---|---|---|---|---|---|---|
| Mimas | N1536635106_1 | narrow-angle | 39.2 | 0.830 | 1.128 | 1.096 | 1.100 | 0.934 |
| Mimas | W1864506016_1 | wide-angle | 40.3 | 0.864 | 1.018 | 0.969 | 1.010 | 0.876 |
| Tethys | N1501724087_1 | narrow-angle | 27.4 | 0.826 | 1.055 | 1.029 | 1.021 | 0.871 |
| Tethys | N1512192126_1 | narrow-angle | 44.6 | 0.826 | 1.142 | 0.990 | 1.077 | 0.943 |
| Tethys | N1870757128_1 | narrow-angle | 41.1 | 0.867 | 0.973 | 0.864 | 0.941 | 0.843 |
| Dione | N1525449606_1 | narrow-angle | 48.3 | 0.835 | 0.746 | 0.638 | 0.733 | 0.624 |
| Dione | W1662192258_1 | wide-angle | 6.1 | 0.918 | 0.926 | 0.918 | 0.930 | 0.851 |
| Dione | W1818541016_1 | wide-angle | 25.4 | 0.847 | 0.975 | 0.982 | 1.058 | 0.826 |
| Enceladus | N1737189232_1 | narrow-angle | 32.2 | 0.822 | 0.915 | 0.930 | 0.832 | 0.752 |
| Enceladus | N1874761771_1 | narrow-angle | 63.8 | 0.903 | 0.825 | 0.710 | 0.795 | 0.745 |

- In the band between 0.7 and 0.9, with the shift, the measured I/F is 0.75 to
  1.14 of the simulated I/F, with a median of 0.97. Without the shift the median
  is 0.95.
- Each frame's statistical error is at most 1.3 percent.
- In the band between 0.4 and 0.7, with the shift, the median is 0.98 and the
  range 0.73 to 1.10.
- Without the rings' shadow on Saturn, the median in the band between 0.7 and
  0.9 would be 0.85.

Caveats on the frames:

- The pointing shift comes from a correlation with a model of the whole moon,
  not from the navigator.
- Two of the frames need a large shift: N1870757128_1 at (10, -22) pixels and
  W1864506016_1 at (11, 3).
- In N1737189232_1 the brightest band reaches 3779 of 4095 DN, 92 percent of
  full scale, where the detector may respond nonlinearly.
- The sky noise is the standard deviation of the local sky, which includes stars
  and cosmic rays.

### The wide-angle frames

In the three wide-angle frames Saturn lies 136 to 146 degrees from the moon as
Cassini sees it, behind the camera, where a scene cannot place it: a scene
places a body at a pixel position, which holds only directions within 90 degrees
of the boresight. The simulated I/F of every frame is therefore computed by
giving the real geometry directly to the simulator's sampling of the planet and
to its drawing of the moon in the planet's light, as `compare_frames.py` does.
For the seven narrow-angle frames, a scene built in each frame's geometry and
rendered through the simulator gives every band ratio within 0.004 of this
direct computation.

### How the frames were chosen

The candidates came from the PDS3 index tables of the COISS_2xxx volumes and
their moon, Saturn, and ring geometry summary tables. A frame was a candidate
when all of these held:

- The moon's center and limb are both in the frame, at 20 to 200 pixels radius.
- The phase angle at the moon's center is at least 110 degrees.
- `beta` and the Saturn-moon-camera angle `alpha_p` are both at most 70 degrees.
- Saturn's surface and the main rings are out of the frame.
- The filter is CL1+CL2.

That gave 631 candidates: for Dione, 163 narrow-angle and 8 wide-angle frames;
for Enceladus, 423 and 7; for Mimas, 7 and 1; and for Tethys, 21 and 1. Forty of
them, spread over the mission, were measured. A frame was kept when all of these
held:

- Under 1 percent of the raw values in the band between 0.7 and 0.9 lie at 95
  percent of full scale or above (4095 for 12-bit data and 255 for data
  converted to 8 bits).
- That band's signal is at least 20 times the local sky noise.
- The pointing shift lies inside its search of 30 pixels on each axis.

Ten were left out because the detector saturates where the planetshine is
brightest, which caps the measured I/F. Twenty were left out because the band's
signal is under 20 times the local sky noise or the pointing shift lies at the
edge of its search. The frames left out are listed below. "Raw maximum" is the
largest raw value in the band between 0.7 and 0.9, over full scale.

| Moon | Frame | Camera | Raw maximum | Signal over sky noise | Reason |
|---|---|---|---|---|---|
| Mimas | N1727115277_1 | narrow-angle | 255/255 | 36 | saturated |
| Mimas | N1727118127_1 | narrow-angle | 255/255 | 161 | saturated |
| Mimas | N1727119349_1 | narrow-angle | 255/255 | 103 | saturated |
| Mimas | N1493896334_2 | narrow-angle | 121/4095 | 0 | signal |
| Mimas | N1661973971_1 | narrow-angle | 115/4095 | 5 | signal |
| Tethys | N1525530990_1 | narrow-angle | 4095/4095 | 14 | saturated |
| Tethys | N1509561027_1 | narrow-angle | 22/255 | 1 | signal |
| Tethys | N1516399581_1 | narrow-angle | 222/4095 | 8 | signal |
| Tethys | N1529624022_1 | narrow-angle | 35/255 | 5 | signal |
| Tethys | N1531073741_1 | narrow-angle | 48/255 | 6 | signal |
| Tethys | N1536631671_1 | narrow-angle | 228/4095 | 6 | signal |
| Tethys | N1820638544_1 | narrow-angle | 422/4095 | 3 | signal |
| Tethys | W1713129824_1 | wide-angle | 327/4095 | 3 | signal |
| Dione | N1532786898_1 | narrow-angle | 4095/4095 | 12 | saturated |
| Dione | N1855909498_1 | narrow-angle | 4095/4095 | 7 | saturated |
| Dione | N1880301547_1 | narrow-angle | 4095/4095 | 26 | saturated |
| Dione | N1487409586_1 | narrow-angle | 21/255 | 0 | signal, shift |
| Dione | N1514625586_1 | narrow-angle | 36/255 | 0 | signal |
| Dione | N1516278160_2 | narrow-angle | 234/4095 | 2 | signal, shift |
| Dione | N1521897562_1 | narrow-angle | 52/255 | 4 | signal |
| Dione | N1816859029_1 | narrow-angle | 722/4095 | 12 | signal |
| Dione | W1702369296_1 | wide-angle | 109/4095 | 19 | signal |
| Enceladus | N1824805988_1 | narrow-angle | 4095/4095 | 373 | saturated |
| Enceladus | N1824801508_1 | narrow-angle | 4095/4095 | 244 | saturated |
| Enceladus | N1643187583_1 | narrow-angle | 4095/4095 | 23 | saturated |
| Enceladus | N1516367311_1 | narrow-angle | 153/4095 | 2 | signal |
| Enceladus | N1820661426_1 | narrow-angle | 323/4095 | 1 | signal |
| Enceladus | N1859730898_2 | narrow-angle | 2316/4095 | 2 | signal |
| Enceladus | W1671580139_1 | wide-angle | 1109/4095 | 0 | signal |
| Enceladus | W1675141226_1 | wide-angle | 639/4095 | 6 | signal |

The measures of the 40 frames were made by a separate program outside the
repository. Its search for the pointing shift used a simpler model of the night
side: Saturn as a uniformly bright sphere seen from far away.
`compare_frames.py` computes the same measures for any frame given on its
command line, with the simulator's model in its search for the shift. For the
ten kept frames it gives the same shifts, and every ratio in the tables above.
