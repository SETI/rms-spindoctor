# Albedo round trip of the realism match (Cassini NAC)

This report holds the measurements behind the statement in the simulator guide
of how closely the matched bodies of the realism match recover the albedo
assigned to them (the developer guide's simulator chapter, "How bright the
matched bodies are"). The guide describes the albedo measurement and the
polarizer factor. This file keeps the per-frame values, the polarizer frames of
the cohort, and the checks of the small-disc shortfall. The cohort is the
Cassini image library and the realism set together.

## How the round trip is measured

The realism match (`sim_realism.run_realism_match`) measures each real NAC
body's normal albedo on the calibrated frame (`albedo.disc_normal_albedo`,
called through `sim_realism_body.real_body`) and gives it to the matched body.
Each body frame's matched scene is then rendered again
(`sim_realism._sim_obs_for_record`), and the same measurement is made on it: the
matched body's sphere cosines (`sim_realism_laws._sphere_cosines`), the same
three steps of erosion, the same cosine cuts, the matched body's law, and the
same polarizer factor taken off (`resolve_calibration_polarizer_factor`). The
ratio of the value measured on the matched frame to the value given to it is the
round trip.

The values below were taken on 2027-01-01. The matched frames apply the
camera's distortion residual, measured for each camera, because they render with
the camera's own optics.

## The polarizer factor

A calibrated polarizer frame reads the surface's I/F times the polarizer
combination's throughput over the clear combination's. From the narrow angle
camera's entries, this factor f is 5,770 / 13,400 = 0.4306 through P0+MT2 and
P120+MT2, and 134,000 / 413,000 = 0.3245 through P60+GRN and P120+GRN.

The real data show the same factor. Through P60+GRN, a Dione disc at 51 degrees
phase measures an albedo of 0.130 from its calibrated I/F, and 0.40 with
f = 0.3245 taken off. The value 0.40 lies between the 0.50 of a Dione disc at 34
degrees in RED and GRN and the 0.34 of one at 107 degrees through P120+MT2 (with
its own f taken off), as the darkening with phase leads one to expect. The value
0.130 lies below both.

With f left on the real disc, the matched body is drawn at f times the surface's
albedo, and its calibrated disc reads f again. The round trip then comes back at
f times the round trip measured with f taken off. Measured on 2026-12-31 in that
way, it gave 0.413 for the P0+MT2 Mimas, 0.429 for the P120+MT2 Dione, and 0.324
for the P120+GRN Saturn.

## Polarizer frames in the cohort

The cohort holds 8 polarizer frames out of 62, all from the narrow angle camera:

| Frame | Filter | Class | Gives a body albedo | In the law study |
|---|---|---|---|---|
| N1447064164 | P120+GRN | ring_plus_body (Saturn) | yes | no |
| N1484688342 | P0+MT2 | ring_plus_body (Mimas) | yes | yes |
| N1489256001 | P120+MT2 | high_phase_terminator (Dione) | yes | yes |
| N1488823805 | P60+GRN | stars_plus_body (Dione) | no | yes |
| N1550270436 | P120+GRN | stars_plus_body (Hyperion) | no | no |
| N1490836866 | P60+GRN | body_irregular (Epimetheus) | no | no |
| N1571691490 | P60+GRN | body_irregular (Hyperion) | no | no |
| N1828122657 | P120+GRN | body_irregular (Epimetheus) | no | no |

Of the 22 NAC body frames that take an albedo, three were taken through a
polarizer. Two of them, the P120+MT2 Dione and the P120+GRN Saturn, are among
the 21 frames whose round trip comes back within 3.2%. The third is the P0+MT2
Mimas, below.

## Round trip on each body frame

The cohort holds 25 NAC body frames. The 3 with a clipped disc do not take an
albedo (two Enceladus frames, N1486991973 and N1598065103, and a Mimas frame,
N1747232897). The
other 22 are listed in order of the disc's apparent diameter (Size). Ratio is
the round trip, the measured albedo over the given one.

| Frame | Filter | Body | Size (px) | Phase (deg) | Given | Measured | Ratio |
|---|---|---|---|---|---|---|---|
| N1598093741 | CL1+CB3 | Mimas | 52.0 | 15.3 | 0.5902 | 0.5829 | 0.9876 |
| N1853392805 | CL1+GRN | Prometheus | 54.5 | 51.3 | 0.1331 | 0.1316 | 0.9889 |
| N1484688342 | P0+MT2 | Mimas | 55.5 | 126.3 | 0.3010 | 0.2885 | 0.9584 |
| N1572472169 | BL1+CL2 | Tethys | 63.8 | 24.5 | 0.7214 | 0.7164 | 0.9932 |
| N1867601758 | CL1+CL2 | Pan | 81.1 | 53.2 | 0.4276 | 0.4254 | 0.9948 |
| N1503576135 | CL1+CL2 | Tethys | 83.6 | 87.2 | 0.4444 | 0.4419 | 0.9942 |
| N1489603610 | BL1+CL2 | Rhea | 87.6 | 74.2 | 0.2899 | 0.2882 | 0.9942 |
| N1867602424 | CL1+CL2 | Pan | 97.7 | 50.2 | 0.4361 | 0.4345 | 0.9963 |
| N1487595731 | CL1+CL2 | Dione | 125.7 | 92.3 | 0.3897 | 0.3883 | 0.9965 |
| N1633925572 | RED+CL2 | Tethys | 126.0 | 135.7 | 0.2444 | 0.2366 | 0.9680 |
| N1519300016 | CL1+CL2 | Dione | 137.4 | 74.5 | 0.4259 | 0.4249 | 0.9978 |
| N1489256001 | P120+MT2 | Dione | 160.5 | 106.9 | 0.3367 | 0.3356 | 0.9968 |
| N1447064164 | P120+GRN | Saturn | 180.6 | 60.7 | 0.4609 | 0.4602 | 0.9986 |
| N1597846115 | CL1+CL2 | Tethys | 355.6 | 110.5 | 0.4290 | 0.4283 | 0.9984 |
| N1855878123 | CL1+GRN | Mimas | 377.2 | 28.9 | 0.6234 | 0.6236 | 1.0003 |
| N1858933303 | CL1+IR3 | Enceladus | 650.7 | 117.0 | 0.4889 | 0.4876 | 0.9973 |
| N1634226853 | CL1+IR1 | Tethys | 765.1 | 1.5 | 0.8905 | 0.8914 | 1.0010 |
| N1699263827 | CL1+CL2 | Enceladus | 788.8 | 21.3 | 0.9848 | 0.9858 | 1.0010 |
| N1637475277 | CL1+IR3 | Enceladus | 868.8 | 40.4 | 0.8581 | 0.8588 | 1.0008 |
| N1481737141 | RED+GRN | Dione | 1161.8 | 33.8 | 0.4974 | 0.4979 | 1.0012 |
| N1816644691 | CL1+IR3 | Dione | 1264.4 | 88.6 | 0.3146 | 0.3136 | 0.9967 |
| N1484593951 | CL1+CL2 | Rhea | 1581.0 | 79.1 | 0.4585 | 0.4579 | 0.9987 |

The 7 bodies over 400 px across come back within 0.33%, and 21 of the 22 frames
within 3.2%.

## Small discs at high phase

Two frames come back more than 1.3% low, both small discs at high phase:

- The Tethys disc of N1633925572, 126 px across at 136 degrees phase (RED+CL2),
  of which about 200 pixels count, comes back 3.2% low.
- The Mimas disc of N1484688342, 55.5 px across at 126 degrees phase (P0+MT2),
  of which about 60 pixels count, comes back 4.2% low, at 0.2885 for 0.3010.

The wing of the camera's PSF holds 70.5% of a point's light and reaches 18.5 px.
It carries light from the thin lit crescent onto the unlit side and the sky.

The polarizer does not cause the Mimas shortfall. The same matched scene drawn
through CL1+MT2 comes back 4.3% low (0.2881). Drawn with the PSF's core alone (a
Gaussian of sigma 0.754 px, the catalog kernel's core, with its wing removed),
it comes back 0.8% high (0.3035).
