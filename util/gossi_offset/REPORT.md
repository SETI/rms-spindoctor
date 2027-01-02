# Galileo SSI zero-exposure offset: measurements

This report holds the measurements behind the *Zero-exposure offset* section of
the Galileo SSI chapter of the developer guide and behind the `readout_dark`
entry of `src/spindoctor/sim/instruments/configs/gossi.yaml`. The numbers come
from `measure_offset.py` in this directory, and its results are in
`results/offset.json` (measured 2026-12-31).

The script measures the camera's zero-exposure offset on three sets of images:

- the dark files of the calibration volume GO_0001, for the 60 2/3 s mode and
  the 15 1/6 s summation mode;
- the frames of the 1990 Earth-flyby sequences OPNAV01A and OPNAV01B on GO_0003;
- the simulated twins of the image library's five frames of those sequences.

The script's module docstring defines each statistic: the line profile, the line
ramp, the block map, and the fits.

## Rerunning the measurement

From the repository root, with the environment set up for the integration tests
(`PDS3_HOLDINGS_DIR` for the dark files and the frames, and the SPICE kernels
for the twins):

```bash
python -m util.gossi_offset.measure_offset [--out-dir DIR]
```

The script writes `offset.json` to `DIR`, which defaults to
`util/gossi_offset/results`.

## Dark files

In the 60 2/3 s mode with normal exposures, the 1990 dark files rise from the
first lines to the last. `4F60_DC01` rises by 82 e- (2.10 DN) at the 10K gain
state, and `3F60_DC01` rises by 93 e- (0.50 DN) at 40K. At 100K the file rises
by 19 e- (0.05 DN). The extended-exposure files of the same mode rise by 8 e-.
The files of later clock ranges rise more: `4F60_DC04` rises by 118 e- (3.04
DN).

The dark files read a median of 10.2 DN at 10K, 3.4 DN at 40K, and 3.0 DN at
100K. Their samples fall to the right by 0.87 DN at 10K and 0.71 DN at 40K. Once
its line profile is removed, the 10K file `4F60_DC01` varies by 0.37 DN rms in
50-pixel blocks.

## Readout-dark fit

One fit covers the line profiles, in electrons, of the 10K and 40K files of the
first two clock ranges (`4F60_DC01`, `4F60_DC02`, `3F60_DC01`, and `3F60_DC02`).
It shares one amplitude and one exponent, and it gives each file a level of its
own.

- Amplitude at the last line: 148.1 +- 1.1 e-.
- Exponent: 0.332 +- 0.004.
- Each profile's rms about the fit: 2.7 to 5.8 e-.

The simulator's entry rounds these to an amplitude of 148 e- and an exponent of
0.33.

A fit of the same form gives the 15 1/6 s summation-mode files an amplitude of
377 to 379 e- per summed pixel. The simulator scales the native amplitude by the
square of the binning, to 592 e-.

## Earth-flyby frames

The sequences OPNAV01A and OPNAV01B repeat 50, 100, 133, and 200 ms at 10K and
100 ms at 100K at each pointing.

- At every exposure, their 72 frames at 10K rise by 2.06 to 2.20 DN down the
  lines and average 10.11 to 10.20 DN.
- In blocks of 50 by 50 pixels, the 10K frames match `4F60_DC01` to 0.054 to
  0.083 DN rms.
- Their 18 frames at 100K average 3.00 to 3.01 DN.

On the image library's five frames of the sequences, the Earth and the Moon lie
147 to 150 degrees from the optical axis.

## Twins of the library frames

The tolerances were set from the real data before any twin was rendered.

- Line profiles: the twins follow the real frames' to 0.109 to 0.116 DN rms. The
  readout dark's fit to the camera's dark file, 0.097 DN rms, and the frames'
  own scatter about that file, up to 0.059 DN rms, give a tolerance of 0.114 DN
  together. Four of the five twins are within it.
- Block maps: in blocks of 50 by 50 pixels the twins differ from the frames by
  0.39 to 0.47 DN rms, where the offset's undrawn structure is 0.37 DN rms.
- Levels: the twins' median is 22 to 24 DN, from the camera entry's bias, where
  the frames read 10 DN.
