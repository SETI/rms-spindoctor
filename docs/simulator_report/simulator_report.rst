============================================
Simulator Performance and Sensitivity Report
============================================

This chapter reports how the SpinDoctor navigation pipeline performs on simulated
images: how closely each technique recovers a known transform, and how its
navigation responds as a single scene parameter is swept. It is a standalone
chapter, separate from the user and developer guides, and is regenerable on
demand from the simulator scene catalog and sweep harness.

**What these numbers measure.** Every recovery error in this chapter is measured on
simulated frames, mostly Cassini NAC frames with a few Voyager ISS ones, and none is a
real-frame accuracy. A recovery on a clean frame is a self-consistency floor, except where
a body shades differently from the navigator's template (see below); a sweep that plants a
deliberate mismatch (a shape, a ring orbit, a PSF, a haze altitude) measures sensitivity
to that one mismatch. On a simulated frame the production body, ring, haze, and star models
navigate through the observation, which supplies the geometry that a real frame takes from
SPICE. A polyhedral-mesh body is registered in oops as the ellipsoid of its semi-axes, so the
production body model predicts it as it predicts every body. The star model reads the
scene's stars from a simulated star catalog and smears them by the scene's star smear.
Every ring system of a scene states its planet and its range, which the production ring
model reads. The navigator's body and ring models do not
share the renderer's body shading. A body renders with the lunar-Lambert law unless its
scene states another, and the navigator's body template shades with the Lambert law. Below
about 104 degrees phase the two laws differ, so there a clean recovery measures the
template's bias as well as the floor.
A recovery therefore says how tightly a technique converges on a frame drawn by its own
kind of model, and how that changes as one parameter moves. A simulated number becomes a
statement about real frames only for a class of frame where simulated error has been shown
to predict real error, and no such comparison has been made yet. The confidence values the
navigator reports are provisional: their coefficients and tier boundaries were fitted on
one simulated campaign.

The numbers below are representative measurements from the committed scene
catalog and sweeps. The technique solvers carry sub-millipixel floating-point
jitter across processes and machines, so treat the recovery errors as
"comfortably within the stated bound" rather than exact constants; the
qualitative results (which technique is load-bearing, where navigation fails, how
error trends with phase) are stable.

.. contents::
   :local:
   :depth: 2

Purpose and scope
=================

This report summarizes two measurements taken on simulated frames with ground
truth that is correct by construction:

* **Algorithmic-invariant recovery** -- a planted offset (or camera roll) the
  navigator must recover, for each technique in the ladder.
* **Single-variable sensitivity** -- a base scene driven across noise, phase, and
  body size, showing the navigability cliff, the phase response, and the
  technique-selection transitions.

The report keys on the *recovered geometry* (offset error, roll error, primary
technique, success/fail). The per-technique confidence coefficients are
sim-calibrated (see ``config_300_navigation_techniques.yaml``), so the confidence
column reflects the shipped formulas; tier interpretation against real frames
still rests on the operator-curated image library, not on these clean scenes.

Methodology
===========

A **sweep** drives one base scene by overriding a single parameter across a list
of values and navigating each step. For an offset or camera-roll sweep the
planted ground truth is read from the (overridden) parameter itself, so the error
is ``recovered - planted``. A sweep optionally **pins** one technique
(``only_techniques=<name>``) and reads that technique's own recovered offset, so
each technique is characterized independently. The harness, spec schema, runner,
and plotting live in ``tests/integration/sim_sweep.py`` and, under ``util/sim_reports/``,
``sim_sweep_runner.py`` and ``sim_sweep_plots.py``.

**Offset value sets.** Two offset sweeps per technique probe the offset axis at
two scales:

- A **dense sub-pixel** sweep plants every offset in

  ::

     0.0, 0.05, 0.1, 0.137, 0.2, 0.25, 0.31, 0.382, 0.45, 0.5, 0.55, 0.611,
     0.667, 0.7, 0.75, 0.823, 0.9, 0.95, 1.0, 1.25, 1.5, 1.618, 1.75   (px)

  -- the quarter- and half-pixel anchors, the thirds, golden-ratio fractions, and
  a spread of other non-power-of-2 fractions, sampling the pixel densely enough to
  expose any fraction-dependent residual.
- A **wide-range** sweep plants offsets across the full navigable range with
  varied fractional parts, up to each technique's ceiling.

**Navigable range.** The recoverable offset is bounded by the extended-FOV search
margin. It is size-keyed per instrument: Cassini NAC is ``[13, 25]`` px at 256,
``[25, 50]`` at 512, and ``[50, 140]`` at the full 1024. The sweeps run at 220 px
(margin ~50 px, the generic fallback) for tractable runtime -- a 1024 px
navigation costs ~35 s -- and sweep to the measured per-technique ceiling:

.. list-table:: Per-technique offset sweep (base scene + navigable ceiling)
   :header-rows: 1
   :widths: 22 34 14 14

   * - Technique
     - Base scene (pinned technique)
     - Wide ceiling
     - Limit set by
   * - BodyDiscCorrelateNav
     - ``regular_sphere_base`` (90 px sphere)
     - ~48 px
     - extfov margin
   * - RingEdgeNav
     - ``planted_offset_ring`` (A ring edges at 20 km/px)
     - ~24 px
     - edge overlap
   * - BodyLimbNav
     - ``planted_offset_limb`` (130 px sphere)
     - ~40 px
     - extfov margin
   * - StarFieldFromCatalogNav
     - ``planted_offset_star_field`` (6-star field)
     - ~20 px
     - frame size / per-star search window
   * - BodyBlobNav
     - ``small_sphere_base`` (20 px sphere)
     - ~extfov margin
     - lit-shape (disc / crescent) coarse acquisition
   * - TitanHazeNav
     - ``titan_haze`` (120 px hazy body, phase 60)
     - ~45 px
     - extfov margin

Beyond a technique's ceiling the navigator correctly reports failure (the feature
is outside the searchable region); the wide sweeps run to the ceiling and, for the
blob, a little past it to show the degradation.

``BodyBlobNav`` previously stopped at ~6 px (the predicted bounding box plus its
per-body slop), past which the brightness-weighted centroid clipped and silently
biased. A coarse lit-shape correlation now re-centers each blob's box on the body
across the full search window before the centroid is taken, so the capture range
matches the other techniques (recovery holds to a few hundredths of a pixel out to the
extfov margin on the low-phase ``small_sphere_base`` sweep). The template tracks phase:
a filled disc at or below half phase, and a synthesized crescent above it, oriented
along the sub-solar direction the blob feature carries. A high-phase crescent displaced
~20 px beyond its bounding box recovers to a few hundredths of a pixel on the
``planted_offset_blob_crescent_displaced`` invariant scene. See
:doc:`../dev_guide/dev_guide_techniques_body_blob`.

Running the sweeps
==================

The sweeps are **not** part of the normal pytest run. Generate every sweep's
response curve (JSON under ``tests/integration/sim_sweeps/results/``) and the
figures in this chapter with:

.. code-block:: bash

   python -m util.sim_reports.sim_sweep_runner

A single sweep can be inspected from Python via
``tests.integration.sim_sweep.load_sweep`` / ``run_sweep``. The planted-recovery
table below comes from the algorithmic-invariant scenes, which *do* run in the
deliberate (integration-marked) tier:

.. code-block:: bash

   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
   pytest tests/integration/test_sim_algorithmic_invariants.py -m "" -n 4 --dist=loadfile

Targeted regression scenes under ``sim_scenes/regression/`` guard specific
behaviors in the normal suite without running the full sweep.

See :doc:`/dev_guide/dev_guide_simulator` for the scene catalog, scene formats,
and the sweep / image-dump tooling, :doc:`/dev_guide/dev_guide_testing` for the
test tiers, and :doc:`/dev_guide/dev_guide_navigation_models` for the simulated
models that emit the features each technique consumes.

Realism match against real cohorts
==================================

The recovery-error and model-mismatch curves in the sections that follow are
taken on frames the simulator rendered and navigated through the observation seams,
so they are reproducibility results on synthetic input.  Whether a simulated
frame looks like a real one is a precondition for reading any of them as a
statement about real frames, and this section measures it, per instrument,
with labels for how far each cohort reaches.  It is a precondition only: a
close image match doesn't show that simulated navigation error predicts real
error.  The match also has no threshold for how close is close enough, and it
was tuned on the same frames that report it.

The realism runner (``python -m util.sim_realism.sim_realism``; see
:ref:`sim-realism-match` for the machinery) compares the curated real-image
library against matched simulated frames -- one per real frame, same
instrument signal chain, same exposure, same content class -- on seven
figures of merit, per instrument.  Each compared statistic is reported as a
distribution overlay plus one scalar: the Wasserstein-1 distance on
quantile-clipped samples, normalized by the real distribution's IQR (a
value of 1.0 means the two distributions are displaced by about one real
IQR).  The numbers below are read against each cohort's support.

The realism match runs only when someone runs it. It needs the image library's
holdings, SPICE kernels, and star catalogs and takes about an hour for the whole
library, so neither CI nor the test suite runs it. Its committed record is the
evidence for the numbers below. The record stores the commit of the code that made it.
The current record was made at commit ``d67fd8c2c`` on 2026-12-29. A separate tool
measures how far each statistic moves between runs on unchanged code (see
:ref:`sim-realism-record`), so that a later run can be read against that spread.
For each statistic whose support is *limited* or *supported* (defined below) it
measures the normalized W1, the real median, and the simulated median, each when the
record gives a number, and for each curve with that support the curve's normalized W1.
On LORRI that is 19 values. The spread of every one of them was 0 over 10 runs.

Figure of merit 7 (technique diagnostics) is read-only and was not consulted
for any tuned value -- it is built from
the navigator's own outputs, and tuning the image side until the
navigator's diagnostics agree would re-admit circularity through parameter
fitting.

Cohort support (2026-12-29 record, 102 frames).  A label counts the frames that
contribute to the figure of merit on each side, real and simulated, and the
smaller count sets it: *unsupported* below 2 frames, *limited* for 2 to 7, and
*supported* for 8 or more.

.. list-table::
   :header-rows: 1
   :widths: 22 10 13 13 13 13 13 13

   * - Instrument (cohort)
     - Frames
     - 1 noise
     - 2 PSF
     - 3 limbs
     - 4 rings
     - 5 range
     - 6 artifacts
   * - Cassini NAC (CALIB)
     - 58
     - supported
     - supported
     - supported
     - supported
     - supported
     - supported
   * - Cassini WAC (CALIB)
     - 4
     - limited
     - limited
     - unsupported
     - unsupported
     - limited
     - limited
   * - Galileo SSI (REDR)
     - 8
     - supported
     - unsupported
     - unsupported
     - unsupported
     - supported
     - supported
   * - Voyager 1 ISS NA (GEOMED)
     - 5
     - limited
     - limited
     - limited
     - unsupported
     - limited
     - limited
   * - Voyager 1 ISS WA (GEOMED)
     - 9
     - supported
     - limited
     - limited
     - unsupported
     - supported
     - supported
   * - Voyager 2 ISS NA (GEOMED)
     - 8
     - supported
     - limited
     - limited
     - unsupported
     - supported
     - supported
   * - Voyager 2 ISS WA (GEOMED)
     - 8
     - supported
     - limited
     - limited
     - unsupported
     - supported
     - supported
   * - New Horizons LORRI (sci)
     - 2
     - unsupported
     - limited
     - unsupported
     - unsupported
     - limited
     - limited

Where a figure of merit is *unsupported* and no independent evidence
exists, that instrument's simulated frames rest on **unverified
forward-model fidelity** for that figure: the Galileo cohort holds only negative-case
frames (no star, limb, or ring content), so nothing in it verifies the gossi
shape rendering; the Voyager and LORRI cohorts support only fragments.  This is a Cassini match first,
and the labels say exactly how far the others reach.

Artifact-rate defaults and provenance
-------------------------------------

The per-instrument artifact-rate defaults the forward model applies live
in the ``detector`` block of each instrument entry under
``sim/instruments/configs/``, resolved by ``resolve_detector_defaults_native``.  A
calibrated Cassini entry states only what calibration changes and sets its raw
camera as its ``base``, inheriting every other value from that entry.  Its
cosmic-ray terms, and their provenance, are therefore in the ``coiss_nac`` and
``coiss_wac`` entries of ``coiss.yaml``.  The two rates the realism match keys on are the stationary
hot-pixel fraction and the transient cosmic-ray rate; the table records each
instrument's value and where it comes from.

.. list-table:: Artifact-rate defaults and cohort provenance
   :header-rows: 1
   :widths: 16 18 20 46

   * - Instrument
     - hot-pixel fraction
     - cosmic_ray_events_per_pixel_per_sec
     - Provenance
   * - ``coiss_calib_nac``
     - 1.7e-5
     - 2.0e-5
     - Hot-pixel population fitted to the calibrated NAC cohort's isolated
       stationary spikes (the fit and its measured fractions are in :ref:`the
       Cassini ISS chapter <coiss-calibrated-hot-pixels>`).  Cosmic-ray terms fitted in
       closed loop to the 12-bit dark-sky frames: they flag 120-270 spikes per megapixel at
       every exposure from 60 ms to 2.6 s and 650 at 18 s, so the hits arrive
       mostly while the frame waits to be read (6 s of dwell), and the spikes
       peak at a median 800-1,300 e- over 4-8 pixels (a 1,000 e- deposit
       scale, diffused by 0.6 px).
   * - ``coiss_calib_wac``
     - 3.0e-6
     - 2.0e-5
     - Hot-pixel population scaled from the NAC's fraction, so the fraction is uncertain by a
       factor of several (see
       :ref:`the Cassini ISS chapter <coiss-calibrated-hot-pixels>`).  Cosmic-ray terms shared with the NAC: the two
       cameras share the CCD and its readout.  The WAC's one 12-bit dark frame, a 26 s star field,
       flags more spikes than the terms deposit, its stars adding to the
       count.
   * - ``gossi``
     - 9e-5
     - 2.0e-5
     - Hot-pixel population fitted on raw dark frames (see :ref:`the Galileo SSI
       chapter <gossi-hot-pixels>`).  The 8-frame Galileo REDR cohort's stationary spike
       fraction is 1.4e-6.  Cosmic-ray terms fitted in closed loop to the
       cohort's transient spikes, 57-129 per frame at 33/58/150 DN (10th,
       50th, and 90th percentile): 4.33 s of dwell (half the full-frame
       readout), a 6,000 e- deposit scale, and 0.4 px of diffusion.  The
       rendered frames' saturated fraction stays at 3e-6; full-well deposits
       had pushed it to 2.3e-4 against 1.3e-5 real.
   * - ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, ``vgiss_2_wac``
     - n/a (vidicon path)
     - 0.0
     - The vidicon chain carries no hot-pixel stage, so hot pixels are absent
       by construction.  Its cosmic-ray stage deposits hits on the stored
       target image with the CCD's per-pixel-per-second meaning, and the rate
       is a retained zero.  The GEOMED cohort measures a mean per-frame transient
       spike fraction of 2.93e-4, 2.37e-4, 1.34e-5, and 1.9e-5 on the Voyager 1
       narrow angle, Voyager 1 wide angle, Voyager 2 narrow angle, and Voyager 2
       wide angle cameras, with stationary spikes set apart.  The reseau-anchored
       resampling interpolates most hits away, so the fraction cannot say how many
       hits the target took.  Raw or CALIB Voyager frames, read before the
       resampling, would give that count.  The vidicon read noise is measured on
       each camera's own frames.  The pixel component is 0.52, 0.61, 0.61, and
       0.57 DN, and the line component 0.03, 0.04, 0.03, and 0.02 DN, on the
       Voyager 1 narrow angle, Voyager 1 wide angle, Voyager 2 narrow angle, and
       Voyager 2 wide angle cameras.  The entries of the Voyager 1 narrow angle,
       Voyager 1 wide angle, and Voyager 2 wide angle cameras draw a pixel variance
       that rises with a frame's raw dark level, by a line fitted to each camera's
       frames (see the Voyager ISS chapter of the developer guide,
       :doc:`/dev_guide/instruments/voyager_iss`).  On these three cameras the pixel
       component is that of a frame at the camera's bias, the camera's median raw
       dark level rounded to a whole DN.  The realism match sets each matched
       scene's bias to its real frame's level.

       .. The read noise measurement is tracked as issue #1700.
   * - ``nhlorri``
     - 0.0
     - 1.24e-6
     - Hot pixels are disabled: the instrument's PDS hot-pixel maps are zeroes.
       The cosmic-ray rate is a lower bound from the two 4x4-binned star frames:
       13 transient events above 200 DN away from the catalog stars in two 5 s
       frames, with a Poisson uncertainty of 3.6 events (28%).  The rate is per
       native pixel.

Cassini match quality
---------------------

The tuning pass (2026-07-17) adjusted the forward-model defaults so that
rendered frames match the real Cassini cohort on FOMs 1-6.  The instrument
entries under ``sim/instruments/configs/`` state each tuned value, with its
tuning date and cohort statistics in the comment beside it.  This table records
the headline divergences before that pass and in the current record
(2026-12-29; normalized W1; smaller is better, ~1 means displaced by one
real IQR):

.. list-table::
   :header-rows: 1
   :widths: 34 22 11 11 11 11

   * - Statistic (FOM)
     - Cohort median (real)
     - W1/IQR before
     - W1/IQR after
     - n real
     - n sim
   * - sky noise sigma (FOM 1)
     - 2.0e-4 I/F
     - 10.0
     - 1.44 [#table]_
     - 4205
     - 5923
   * - sky level above floor (FOM 1)
     - 3.5e-4 I/F
     - 13.9
     - 3.23 [#tail]_
     - 4205
     - 5923
   * - noise at signal (FOM 1)
     - 2.8e-4 I/F
     - 13.8
     - 1.34
     - 15700
     - 36347
   * - star EE50 (FOM 2)
     - 0.80 px
     - 1.09
     - 0.87
     - 57
     - 45
   * - star EE80 (FOM 2)
     - 1.66 px
     - 1.28
     - 0.35
     - 57
     - 45
   * - limb rise width, co-populated strata (FOM 3)
     - 2.59 px
     - -- [#copop]_
     - 0.17
     - 3052
     - 3047
   * - ring-edge rise width (FOM 4)
     - 3.34 px
     - 0.47
     - 0.18
     - 3166
     - 17442
   * - near-floor fraction, 0.05-0.5 s (FOM 5)
     - 0.119
     - 0.76
     - 0.69
     - 27
     - 27
   * - p99 - p50 stretch, 0.05-0.5 s (FOM 5)
     - 0.104 I/F
     - 0.89
     - 0.20
     - 27
     - 27
   * - spike fraction (FOM 6)
     - 1.1e-4
     - 11.0
     - 0.58
     - 58
     - 58

.. [#table] Sky patches count only where they lie on dark sky in both
   frames.  The *calibrated sky residual* is the level at which the
   simulator draws empty sky on a calibrated Cassini frame, 4e-5 I/F on
   both cameras.  The *dark-sky ceiling* is 2.5e-3 I/F above it, and a
   patch lies on dark sky when its mean is at or below the ceiling.  On a
   ring- or body-filled frame the darkest patches lie
   on that content, and this test leaves them out.  It keeps 28 of the 58
   NAC frame pairs, all of them 12-bit frames.  The 12-bit frames keep 28
   of 32: 3 are dropped because one of the two frames has no patch on dark
   sky, and 1 has no real sky patch.  Their per-frame ratio of simulated to
   real median sky sigma has a median of 0.97 (quartiles 0.92-1.18).  None
   of the 26 TABLE frames is compared: 24 have no tile where the table's
   code step is small against the noise, and 2 are lossy-compressed.  So
   the pooled sky statistics hold only 12-bit frames.  The TABLE frames'
   sky level is left out of the comparison in any case.  It comes only from
   patches that survive the uniformity test, and on a TABLE frame those lie
   where the sky spans a code boundary, that is, in content-bright fields
   carrying scattered light that the matched frames do not draw.  The real
   TABLE skies that have a patch sit 4.5e-4 to 2.3e-3 I/F above the
   residual, while the matched frames' skies sit within 5e-5 I/F of it.
   Six gain-29 TABLE frames have no bright content and no patch.  The mean
   of the 10 darkest 32-pixel block medians of their calibrated frames is
   1.1e-5 to 1.4e-4 I/F, the range of the 12-bit frames (median 1.7e-5) and
   of the matched frames.  The same measure on the TABLE frames that do
   have a patch is 2.7e-4 to 1.05e-3 I/F, and the one lossy frame reaches
   2.1e-3.  A zero-signal sky decoded through the table gives +0.27 DN at
   gain 29 and +0.08 DN at gain 12, which is 3e-5 to 1e-4 I/F, at least 5
   times below the offsets above.  The offset is therefore scattered light
   and a selection of structured fields, not a decode or calibration bias.
   Whether the simulator's TABLE path is too quiet remains an open
   question.

.. [#tail] The pooled medians are 5.4e-4 simulated and 3.5e-4 I/F real.
   In the 2026-11-07 record the W1/IQR was 31.4, carried by a tail of
   simulated sky patches near bright content in body- and ring-bearing
   frames.  The dark-sky test leaves such patches out.

.. [#copop] The pooled FOM 3 statistic is computed over strata populated
   on *both* sides.  Earlier records pooled every stratum, but the
   simulated body model's limb emission gates (diameter >= 100 px, phase
   <= 60 deg) left six of the eight real-populated strata -- every
   high-phase and small-body stratum -- with no sim counterpart, so the
   previously reported pooled values (0.36 before / 0.46 after) compared
   different stratum mixtures and were not like-for-like.  The
   measurement path now bypasses those navigation-policy gates and the
   matched ring-scene moon tracks the real body's diameter and phase, so
   every real-populated stratum has a sim counterpart in the current
   record (the summary's ``limb_bins_real_only`` is empty); a
   like-for-like "before" number cannot be reconstructed for the
   pre-tuning model, so the cell is blank.

The FOM 3 strata behind the pooled number (2026-12-29; p = phase bin
< 60 / 60-120 / > 120 deg, r = diameter bin < 100 / 100-400 / > 400 px):

.. list-table::
   :header-rows: 1
   :widths: 18 14 17 17 17 17

   * - Stratum
     - W1/IQR
     - real median (px)
     - sim median (px)
     - n real
     - n sim
   * - p0 r0
     - 0.43
     - 2.87
     - 2.38
     - 522
     - 540
   * - p0 r1
     - 0.64
     - 2.63
     - 2.82
     - 200
     - 199
   * - p0 r2
     - 0.55
     - 3.09
     - 3.46
     - 733
     - 695
   * - p1 r0
     - 0.39
     - 2.19
     - 2.13
     - 226
     - 229
   * - p1 r1
     - 0.39
     - 2.35
     - 2.30
     - 623
     - 627
   * - p1 r2
     - 0.79
     - 2.58
     - 3.09
     - 525
     - 541
   * - p2 r0
     - 0.92
     - 1.75
     - 1.66
     - 70
     - 64
   * - p2 r1
     - 0.21
     - 1.75
     - 1.75
     - 153
     - 152

The record also holds the limb gradient-peak comparison
(:ref:`sim-realism-limb-peak`), which measures how far each limb's steepest
brightness fall lies from the body's true silhouette.  It gives these NAC bins
(offsets in pixels, negative inside the silhouette; the band is set from the real
limbs alone, and only a bin with at least 3 real limbs has one).  Each frame contributes the limb
of the body its matched frame renders, and only when both frames measured it:

.. list-table::
   :header-rows: 1
   :widths: 16 14 14 14 14 14 14

   * - Stratum
     - real median
     - sim median
     - band
     - n real
     - n sim
     - within
   * - p0 r0
     - +0.04
     - +0.03
     - --
     - 2
     - 2
     - --
   * - p0 r1
     - +1.63
     - +0.07
     - --
     - 1
     - 1
     - --
   * - p0 r2
     - +0.83
     - +0.06
     - 0.58
     - 3
     - 3
     - no
   * - p1 r0
     - -0.00
     - +0.08
     - --
     - 2
     - 2
     - --
   * - p1 r1
     - +0.09
     - +0.09
     - 0.10
     - 3
     - 3
     - yes
   * - p1 r2
     - -0.65
     - +0.11
     - --
     - 1
     - 1
     - --
   * - p2 r0
     - +0.33
     - +0.47
     - --
     - 1
     - 1
     - --
   * - p2 r1
     - +0.19
     - +0.29
     - --
     - 1
     - 1
     - --

Each matched body takes the real body's brightness, measured from the real disc's I/F, is
shaded with the lunar-Lambert law, and is lit at the real body's phase angle from the
direction the real body's light comes from.  Each real limb is measured against a
silhouette whose radii, for the mid-sized Saturnian moons, are the IAU values.  The
Cassini kernels give older radii, and the IAU radii are used because they are the later
fits, made to the images of Cassini's nominal mission.  Each matched limb is measured
against the outline of its sphere as the renderer draws it.  Every limb is read along each
point's direction from the body's center, so the result does not change as a limb turns in
the image.  A real limb point is left out when its track crosses another moon in front or
behind, the planet, the planet's main rings in front of the body or beside it, or the
planet's shadow over the body.  So is each rise width whose profile reaches one of them.
The widths come only from the body drawn in the matched frame, and the matched frame's
limb and widths are measured over the same stretch of limb as the real ones.  A real limb
whose remaining arc is too short to tell a radial offset from a shift of the whole limb,
or whose offset is known to worse than 0.2 px, is left out with its reason.  Four real NAC
limbs are left out this way.  A Dione limb that runs off the frame keeps too short an arc
(128 degrees).  Three give too imprecise an offset: a Rhea limb that runs off the frame, a
Dione limb mostly off the frame, and the Dione limb in front of Rhea, of which 38 points
on a 41 degree arc remain.

In p1 r1, the three real limbs, of Dione and Tethys between 75 and 111 degrees phase, lie
from 0.05 px inside the silhouette to 0.10 px outside it, with a median 0.09 px outside.
Their matched limbs give 0.09 px, and the two medians differ by 0.004 px.  The 10 real
limbs of bodies under 400 px across are the r0 and r1 rows of the table, which gives each
row's medians.  p0 r2 lies outside its band.  Two of its three real limbs are Enceladus
limbs, 869 and 789 px across, that peak 0.83 and 1.17 px outside their shape model's
silhouette, while the bin's three matched spheres have a median peak 0.06 px outside their
silhouettes.  At those scales a pixel is 0.58 to 0.64 km, so the difference between
Enceladus's shape model and its true shape is a large part of a pixel, and a sphere cannot
show it.  The record keeps the bin as a finding.  Three real NAC discs are clipped at the
camera's full scale; they have no real limb and no albedo, and their matched bodies render
white.  Prometheus and Pan have no limb in the real frames, because the navigator does not
place a limb on their shapes, so their matched limbs are not measured.  Of the 23 matched
bodies with an unclipped real disc, one overflows the detector's full well, an Enceladus
at 21 degrees phase (11,878 pixels, at up to 1.13 times the full well), where the law
brightens the limb above the disc interior on which the albedo is measured.  The bins
without a verdict are set by one or two limbs, such as a 377 px Mimas whose real limb
peaks 1.63 px outside.  The WAC cohort's one limb peaks -0.12 px real against +0.09 px
matched.

The record also holds the photometric-law study
(:ref:`sim-realism-law-study`).  For every moon the cohort shows resolved, whatever its
frame's scene class, the study renders a twin under each of the four laws the simulator
offers and compares how the brightness falls across the disc, measured by the fitted
Minnaert exponent.  It measured 37 discs on 33 frames between 1.5 and 136 degrees
phase: 27 discs of Saturn's moons on Cassini frames (Dione, Tethys, Mimas, Rhea,
Enceladus, and Iapetus, whose dark and bright terrains are measured apart, each over a
cap drawn inside it) and 10 discs on Voyager frames, of Ganymede, Callisto, Triton, Io,
Europa, and Mimas.  It left out 93 moons in view, each with its reason in the record: 70
under 10 px across, 9 of irregular shape, 5 whose shape is not known, 3 clipped discs, 4
Iapetus terrain caps not lit on the side in view, and two that showed too little of the
lit disc.  Each twin is a sphere, so the study does not pair one with a moon that is
irregular or whose shape is not known.

The study reads calibrated frames only, because its fits need each pixel in I/F, and it
leaves out moons under 10 px across.  Each instrument chapter of the developer guide
(:doc:`/dev_guide/instruments/instruments`) says whether its camera's frames enter the
study, and so whether the body statistics (the limb peak, the rise width, the disc
profile, and the law) are checked for that camera.  Nine of the Voyager discs show moons
of Jupiter and Neptune, the only surfaces measured by the study that are not Saturn's.
Six of them are in the bin below 60 degrees and three in the bin from 60 to 120 degrees.
The one dark surface measured on a Cassini frame is Iapetus's dark terrain, on one frame.
The study did not measure any moon of Jupiter other than Io, Europa, Ganymede, and
Callisto, any moon of Uranus, any moon of Neptune other than Triton, or Charon, Phoebe,
Janus, Helene, Telesto, or Daphnis.

Each law's median distance of its twins' exponent from the real discs':

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Law
     - below 60 deg (19 discs)
     - 60 to 120 deg (16 discs)
     - above 120 deg (2 discs)
   * - Lambert
     - 0.324
     - 0.133
     - 0.153
   * - Lommel-Seeliger
     - 0.123
     - 0.213
     - 0.086
   * - lunar-Lambert (the default)
     - 0.045
     - 0.056
     - 0.153
   * - Minnaert, exponent from the real discs' trend
     - 0.040
     - 0.062
     - 0.120

In both bins with a comparison the default agrees best among the laws that separate from
it (bands 0.025 and 0.062).  Minnaert's law, whose exponent is fitted to the same real
discs, does not separate from it in either bin, and Lambert's does not separate from it
at 60 to 120 degrees.  On the Cassini narrow-angle camera's discs the
default's disc-profile check lies within its band in both bins with a verdict: -0.010
against 0.020 below 60 degrees (11 discs), and +0.036 against 0.055 at 60 to 120 degrees
(13 discs).  On the Voyager discs the Voyager 1 wide-angle camera's three discs below 60
degrees lie within their band (+0.067 against 0.242), and so do the Voyager 2 wide-angle
camera's three discs at 60 to 120 degrees (+0.035 against 0.052).  The
two narrow-angle Voyager cameras have two discs each, too few for a verdict.  Each band
comes from the scatter of the same twin-and-real pairs it judges.  Iapetus's dark terrain
follows the default (exponent 0.85; the default misses by 0.02).  Three findings stand
apart.  The first two are on too few frames for a verdict.  Iapetus's bright terrain at 81
degrees falls more steeply than every twin (exponent 1.10; Lambert misses by 0.09 and the
default by 0.20).  The two discs above 120 degrees, where the default is Lambert's, fall
more gently than Lambert's law: over the pixels also counted by their twins, their
exponents are 0.85 and 0.74, where the Lambert twins fit 0.95 and 0.95.  The third is in
the Voyager discs of Triton and Callisto, which the default misses by more than it misses
the Saturnian moons' discs.  The default's median distance is 0.19 on Triton's two discs,
whose default twins fall more gently than the real discs.  Lambert's twins miss them by
0.04 and 0.001.  On Callisto's two discs it is 0.13, and both default twins fall more
steeply than the real discs.  On Ganymede's three discs, Io's one, and Europa's one it is
0.08, 0.07, and 0.07.

.. figure:: _figures/realism_law_fits.png
   :width: 100%

   The real discs' fitted Minnaert exponent and lunar-Lambert blend against phase, one
   marker per body, with McEwen's blend and the exponent the Minnaert twins take: the
   line through the real exponents, held to 0.2 to 1.5.

.. figure:: _figures/realism_disc_profiles.png
   :width: 100%

   Left: each disc's twin exponent less its real one over the same pixels, under every
   law; every twin of a disc and the real disc are fitted over the pixels all of its
   twins count.  Right: the default law's pairs, each real exponent beside the twin's,
   with each camera's verdict by phase bin.

.. figure:: _figures/realism_law_sheet.png
   :width: 80%

   Real discs beside their twins under each law, each row at the real disc's stretch and
   over its crop.

.. _sim-realism-filter-results:

**Filter survey.**  The cohort holds too few frames of most filters to split the law study by
filter, and none of Saturn or Jupiter.  The filter survey (:ref:`sim-realism-filter-survey`)
measures two filter effects on calibrated Cassini frames from the holdings instead: how a moon
disc's fitted Minnaert exponent changes with the filter, and how strongly the latitude bands of
Saturn and Jupiter show in each filter. It selected 755 frames, 333 of Saturn's moons and 422 of the
two planets, and measured 364 of them.  The other 391 could not be measured.  By camera and kind:

.. list-table:: Frames selected and measured
   :header-rows: 1
   :widths: 34 22 22 22

   * - Frames
     - Selected
     - Measured
     - Not measured
   * - Narrow angle, moons
     - 270
     - 171
     - 99
   * - Wide angle, moons
     - 63
     - 49
     - 14
   * - Narrow angle, Saturn and Jupiter
     - 254
     - 104
     - 150
   * - Wide angle, Saturn
     - 168
     - 40
     - 128

The reasons, from the record's status of each frame:

.. list-table:: Why 391 frames could not be measured
   :header-rows: 1
   :widths: 46 18 18 18

   * - Reason
     - Narrow angle
     - Wide angle
     - Total
   * - Moons: the frame's best correlation with the predicted limb was under 0.5 (the pointing is
       unknown)
     - 91
     - 12
     - 103
   * - Moons: none in view at the nominal pointing
     - 0
     - 0
     - 0
   * - Moons: no disc passed the law study's disc selection
     - 8
     - 2
     - 10
   * - Planets: best correlation under 0.5
     - 150
     - 124
     - 274
   * - Planets: too few usable pixels
     - 0
     - 4
     - 4
   * - Planets: no band fit trial was valid
     - 0
     - 0
     - 0

Of the 10 moon frames whose discs all failed the selection, 4 had a disc clipped at the camera's
full scale, 2 had too little of the lit area in the frame, 2 showed a disc too small to fit, 1 had
too few lit pixels clear of the limb and the terminator, and 1 showed a body too irregular for a
spherical twin.

Of the 377 frames refused for their correlation, the best correlation ranged from 0.00 to 0.50.  A
frame that cannot be measured is left out.  A filter whose frames failed more often is measured on
fewer frames.  The tables below give the frames that were measured.  The survey took pointing from
the frame itself, because a frame outside the library lacks a verified pointing.  The planet frames
fail this step most often.  The Saturn frames that pass peak at a median correlation of 0.59.  The
Jupiter frames peak at 0.62. The tables give only filters measured on 3 or more frames.  An offset
also needs 2 or more bodies.  A filter below a threshold is listed under its table without a value.

*Limb darkening.*  Each fitted exponent is modeled as the level of its body, plus one slope in phase
shared by the bodies, plus an offset of its filter from ``CL1+CL2``.  A positive offset is a larger
exponent.  The brightness of the disc then falls more steeply toward the limb.

The narrow-angle fit holds 140 discs on 135 frames.  The scatter of the discs' residuals from the
fitted model is 0.064.  The shared slope is 0.0032 per degree of phase with an error of 0.0003.  The
body levels are 0.57 (Dione), 0.61 (Enceladus), 0.57 (Mimas), 0.55 (Rhea), and 0.59 (Tethys). The
bright terrain and the dark terrain of Iapetus are left out because the reference filter shows none
of their discs.

.. list-table:: Narrow angle camera: Minnaert exponent offset from ``CL1+CL2``
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Filter
     - Frames
     - Bodies
     - Offset
     - Error
   * - ``BL1+CL2``
     - 5
     - 4
     - -0.016
     - 0.046
   * - ``BL1+GRN``
     - 4
     - 4
     - 0.020
     - 0.037
   * - ``CL1+BL2``
     - 5
     - 5
     - -0.008
     - 0.046
   * - ``CL1+CB2``
     - 5
     - 4
     - 0.045
     - 0.046
   * - ``CL1+CB3``
     - 5
     - 3
     - 0.019
     - 0.039
   * - ``CL1+GRN``
     - 3
     - 3
     - 0.063
     - --
   * - ``CL1+IR1``
     - 3
     - 3
     - -0.041
     - --
   * - ``CL1+IR3``
     - 4
     - 3
     - 0.001
     - 0.034
   * - ``CL1+MT1``
     - 4
     - 4
     - 0.028
     - 0.051
   * - ``CL1+MT2``
     - 5
     - 5
     - 0.029
     - 0.035
   * - ``CL1+MT3``
     - 5
     - 3
     - 0.038
     - 0.043
   * - ``CL1+UV3``
     - 3
     - 3
     - 0.067
     - --
   * - ``HAL+CL2``
     - 4
     - 4
     - 0.074
     - 0.035
   * - ``IR2+CL2``
     - 3
     - 3
     - 0.039
     - 0.043
   * - ``IR2+IR1``
     - 5
     - 5
     - 0.044
     - 0.031
   * - ``IR2+IR3``
     - 5
     - 5
     - 0.069
     - 0.035
   * - ``IR4+CL2``
     - 4
     - 4
     - 0.065
     - 0.040
   * - ``IR4+IR3``
     - 5
     - 5
     - 0.071
     - 0.033
   * - ``P0+GRN``
     - 3
     - 3
     - 0.073
     - 0.038
   * - ``P0+UV3``
     - 4
     - 4
     - 0.080
     - 0.045
   * - ``P120+GRN``
     - 3
     - 3
     - 0.076
     - 0.036
   * - ``P120+MT2``
     - 4
     - 4
     - -0.024
     - 0.040
   * - ``P120+UV3``
     - 4
     - 4
     - 0.028
     - 0.040
   * - ``P60+GRN``
     - 4
     - 4
     - 0.064
     - 0.039
   * - ``P60+MT2``
     - 3
     - 3
     - -0.047
     - --
   * - ``P60+UV3``
     - 4
     - 4
     - 0.028
     - 0.040
   * - ``RED+CL2``
     - 3
     - 3
     - 0.014
     - --
   * - ``RED+GRN``
     - 4
     - 4
     - 0.034
     - 0.043
   * - ``RED+IR1``
     - 4
     - 4
     - 0.013
     - 0.032
   * - ``UV1+CL2``
     - 4
     - 4
     - -0.033
     - 0.106
   * - ``UV2+CL2``
     - 3
     - 3
     - 0.046
     - --
   * - ``UV2+UV3``
     - 4
     - 4
     - -0.020
     - 0.035

A blank error marks an offset for which fewer than 90 percent of the 1000 resamples of the frames
gave an estimate (``CL1+GRN``, ``CL1+IR1``, ``CL1+UV3``, ``P60+MT2``, ``RED+CL2``, and ``UV2+CL2``).
The narrow-angle filters without a value are ``CL1+CB1`` (1 frame, 1 body), ``P0+CL2`` (2 frames, 1
body), ``P0+IR3`` (0 frames, 0 bodies), ``P0+MT2`` (2 frames, 2 bodies), ``P120+CL2`` (2 frames, 1
body), and ``P60+CL2`` (2 frames, 1 body). Of the 26 offsets with an error, none lies beyond 3
errors of zero. Eight more (``IR4+IR3``, ``HAL+CL2``, ``P120+GRN``, ``IR2+IR3``, ``P0+GRN``,
``P0+UV3``, ``IR4+CL2``, and ``P60+GRN``) lie between 1.6 and 2.2 errors of zero.  The rest are
within 1.4 errors.


The wide-angle fit holds 32 discs on 32 frames.  The scatter of the discs' residuals from the fitted
model is 0.056.  The shared slope is 0.0024 per degree with an error of 0.0014.  Its body levels are
0.61 (Dione), 0.62 (Enceladus), 0.62 (Mimas), 0.63 (Rhea), and 0.62 (Tethys).

.. list-table:: Wide angle camera: Minnaert exponent offset from ``CL1+CL2``
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Filter
     - Frames
     - Bodies
     - Offset
     - Error
   * - ``CL1+BL1``
     - 6
     - 5
     - -0.025
     - 0.054
   * - ``CL1+GRN``
     - 4
     - 4
     - -0.048
     - --
   * - ``CL1+IR1``
     - 5
     - 4
     - 0.039
     - --
   * - ``CL1+RED``
     - 5
     - 5
     - -0.030
     - --
   * - ``CL1+VIO``
     - 4
     - 4
     - 0.035
     - --
   * - ``IR3+CL2``
     - 3
     - 2
     - -0.019
     - --

The wide-angle filters without a value are ``CB2+IRP0`` (2 frames, 2 bodies), ``CB2+IRP90`` (2
frames, 2 bodies), ``CB3+CL2`` (2 frames, 1 body), ``IR2+CL2`` (5 frames, 1 body), ``IR4+CL2`` (2
frames, 1 body), ``IR4+IRP0`` (2 frames, 2 bodies), and ``IR4+IRP90`` (2 frames, 2 bodies). The
offsets of ``CL1+GRN``, ``CL1+IR1``, ``CL1+RED``, ``CL1+VIO``, and ``IR3+CL2`` are given without an
error, because fewer than 90 percent of the 1000 resamples of the frames gave an estimate for any of
them. The 6 offsets run from -0.048 to +0.039. The 1 with an error lies within 0.5 errors of zero.

*Band contrast.*  The amplitude is the semi-amplitude of the factor ``1 + A cos(w * lat + phi)``
fitted to a frame, with ``w`` searched over the integers 1 to 24. The tables give the median over
frames of the amplitude at each frame's best ``w``, the range of the best ``w``, and the median
amplitude with ``w`` held at 8.  The errors are resamples of the frames.  The best ``w`` is chosen
as the frame's smallest residual.  The amplitude at ``w = 8`` is the one a scene gets when it leaves
the wavenumber out. On the narrow angle camera, 13 of the 70 Saturn frames fit best at a ``w`` of 4
or less: 2 of ``CL1+UV3`` (4, 4), 5 of ``UV1+CL2`` (3, 3, 3, 3, 3), and 6 of ``UV2+CL2`` (4, 4, 4,
4, 4, 4). On the wide angle camera, 13 of the 40 Saturn frames fit best at a ``w`` of 4 or less: 2
of ``CB2+CL2`` (1, 1), 2 of ``CB2+IRP0`` (1, 1), 2 of ``CB2+IRP90`` (1, 2), 1 of ``CB3+CL2`` (1), 2
of ``CB3+IRP0`` (1, 1), 2 of ``CB3+IRP90`` (1, 1), 1 of ``CL1+GRN`` (1), and 1 of ``CL1+RED`` (1). A
``w`` of 1 is a trend between the north and south ends of the frame's latitude span.  A ``w`` of 2
is a trend between the poles and the equator.  A frame at these wavenumbers shows a broad brightness
gradient in latitude rather than a pattern of bands.

.. _sim-realism-filter-band-limit:

The band fit solves a quadratic shading and the band factor together.  A Minnaert disc's shading is
not exactly a quadratic in the two cosines.  At a low wavenumber the band factor is smooth enough
that the leftover shading error is absorbed into it.  The next table measures this on a synthetic
disc.  The disc is lit at a phase angle of 40 degrees, is shaded by Minnaert's law with an exponent
of 0.8, and carries bands of amplitude 0.1 at one wavenumber.  The fit is given only that
wavenumber.  A disc whose shading lies inside the quadratic basis recovers 0.1 to within 6e-17 at
every wavenumber and phase listed.

.. list-table:: Band amplitude recovered from a synthetic Minnaert disc with a true amplitude of 0.1
   :header-rows: 1
   :widths: 22 26 26 26

   * - Wavenumber
     - Recovered at a band phase of 0 degrees
     - Recovered at a band phase of 60 degrees
     - Recovered at a band phase of 120 degrees
   * - 1
     - 0.149
     - 0.125
     - 0.092
   * - 2
     - 0.102
     - 0.100
     - 0.102
   * - 3
     - 0.093
     - 0.097
     - 0.103
   * - 4
     - 0.095
     - 0.098
     - 0.102
   * - 8
     - 0.100
     - 0.100
     - 0.100
   * - 16
     - 0.100
     - 0.100
     - 0.100
   * - 24
     - 0.100
     - 0.100
     - 0.100

At a wavenumber of 1 the recovered amplitude is 0.092 to 0.149, an error of -8 to +49 percent.  At 2
to 4 it lies within 7 percent of the true value.  At 8 and above it lies within 0.4 percent.  A
measured amplitude whose best wavenumber is 1 to 4 carries this falloff error.  At a wavenumber of 1
it overstates the band contrast at two of the three band phases, by up to 49 percent.

.. list-table:: Narrow angle camera, Jupiter: band amplitude
   :header-rows: 1
   :widths: 22 12 14 16 12 16 12

   * - Filter
     - Frames
     - Best w
     - A at best w
     - Error
     - A at w = 8
     - Error
   * - ``BL1+CL2``
     - 3
     - 12 to 14
     - 0.140
     - 0.003
     - 0.071
     - 0.011
   * - ``CL1+CB1``
     - 6
     - 12 to 13
     - 0.070
     - 0.006
     - 0.025
     - 0.003
   * - ``CL1+CB2``
     - 3
     - 13 to 15
     - 0.044
     - 0.004
     - 0.026
     - 0.007
   * - ``CL1+CB3``
     - 6
     - 12 to 14
     - 0.059
     - 0.007
     - 0.011
     - 0.002
   * - ``CL1+GRN``
     - 6
     - 12 to 13
     - 0.098
     - 0.007
     - 0.040
     - 0.003
   * - ``CL1+MT1``
     - 6
     - 12 to 13
     - 0.077
     - 0.007
     - 0.024
     - 0.003
   * - ``CL1+MT2``
     - 3
     - 12 to 13
     - 0.080
     - 0.003
     - 0.033
     - 0.005

Narrow-angle Jupiter filters without a value: ``CL1+MT3`` (1 frame).  The best ``w`` of every
Jupiter frame on the narrow angle camera lies between 10 and 15.  The amplitudes at the best ``w``
run from 0.044 (``CL1+CB2``) to 0.140 (``BL1+CL2``).

.. list-table:: Narrow angle camera, Saturn: band amplitude
   :header-rows: 1
   :widths: 22 12 14 16 12 16 12

   * - Filter
     - Frames
     - Best w
     - A at best w
     - Error
     - A at w = 8
     - Error
   * - ``BL1+CL2``
     - 5
     - 7
     - 0.067
     - 0.001
     - 0.059
     - 0.001
   * - ``CL1+BL2``
     - 5
     - 8
     - 0.065
     - 0.001
     - 0.065
     - 0.001
   * - ``CL1+CB1``
     - 6
     - 5
     - 0.076
     - 0.001
     - 0.047
     - 0.001
   * - ``CL1+CB2``
     - 6
     - 5 to 6
     - 0.041
     - 0.002
     - 0.028
     - 0.001
   * - ``CL1+CB3``
     - 3
     - 6
     - 0.050
     - 0.001
     - 0.039
     - 0.001
   * - ``CL1+GRN``
     - 5
     - 5
     - 0.103
     - 0.000
     - 0.062
     - 0.001
   * - ``CL1+IR1``
     - 3
     - 5
     - 0.089
     - 0.002
     - 0.055
     - 0.002
   * - ``HAL+CL2``
     - 5
     - 5 to 6
     - 0.064
     - 0.003
     - 0.041
     - 0.001
   * - ``P0+BL2``
     - 4
     - 8
     - 0.047
     - 0.001
     - 0.047
     - 0.001
   * - ``P60+BL2``
     - 6
     - 8
     - 0.062
     - 0.002
     - 0.062
     - 0.002
   * - ``UV1+CL2``
     - 5
     - 3
     - 0.395
     - 0.003
     - 0.055
     - 0.003
   * - ``UV2+CL2``
     - 6
     - 4
     - 0.206
     - 0.002
     - 0.077
     - 0.001

Narrow-angle Saturn filters without a value: ``BL1+GRN`` (1 frame), ``CL1+CL2`` (1 frame),
``CL1+MT1`` (1 frame), ``CL1+UV3`` (2 frames), ``IR2+IR1`` (1 frame), ``P120+BL2`` (2 frames),
``RED+CL2`` (1 frame), ``RED+GRN`` (1 frame), and ``RED+IR1`` (1 frame).  The best ``w`` of every
Saturn frame on the narrow angle camera lies between 3 and 8.  The amplitudes at the best ``w`` run
from 0.041 (``CL1+CB2``) to 0.395 (``UV1+CL2``).

.. list-table:: Wide angle camera, Saturn: band amplitude
   :header-rows: 1
   :widths: 22 12 14 16 12 16 12

   * - Filter
     - Frames
     - Best w
     - A at best w
     - Error
     - A at w = 8
     - Error
   * - ``CB2+CL2``
     - 4
     - 1 to 6
     - 0.217
     - 0.162
     - 0.028
     - 0.004
   * - ``CB2+IRP0``
     - 4
     - 1 to 6
     - 0.081
     - 0.498
     - 0.026
     - 0.004
   * - ``CB2+IRP90``
     - 5
     - 1 to 17
     - 0.057
     - 0.093
     - 0.022
     - 0.006
   * - ``CB3+IRP0``
     - 6
     - 1 to 7
     - 0.049
     - 23.059
     - 0.043
     - 0.004
   * - ``CB3+IRP90``
     - 6
     - 1 to 7
     - 0.054
     - 0.318
     - 0.043
     - 0.007
   * - ``CL1+BL1``
     - 3
     - 7 to 8
     - 0.033
     - 0.013
     - 0.033
     - 0.010
   * - ``CL1+GRN``
     - 3
     - 1 to 7
     - 0.090
     - 0.031
     - 0.046
     - 0.015

Wide-angle Saturn filters without a value: ``CB3+CL2`` (2 frames), ``CL1+CL2`` (1 frame),
``CL1+IR1`` (1 frame), ``CL1+RED`` (2 frames), ``CL1+VIO`` (2 frames), and ``IR2+IR1`` (1 frame).
The best ``w`` of every Saturn frame on the wide angle camera lies between 1 and 17.  The amplitudes
at the best ``w`` run from 0.033 (``CL1+BL1``) to 0.217 (``CB2+CL2``).

The survey measures these values and leaves every simulator default alone.  The simulator's band
amplitude defaults to 0 and its wavenumber to 8.  A scene sets either one. Of the 110 Saturn frames,
54 have a best ``w`` below 6.  Jupiter's best ``w`` values are 10 to 15.  Of the 34 Jupiter frames,
33 fall outside the range of 6 to 10 that the scene key's documentation gives as Saturn-like.  A
filter listed without a value has too few frames or bodies for a fit, though its frames may be
measured.  That is different from a measured amplitude of 0.

The headline reading: each matched star frame holds the catalog stars of its real frame's
field, and the simulated star cutouts number 45, from 14 of the matched frames, against 57
real cutouts from 12 frames.  The record before (2026-11-07) had 32 simulated cutouts,
drawn from a made-up magnitude ladder.  The simulator draws NAC stars fainter than real
stars of the same catalog magnitude.  The record rates FOM 2 as supported on the NAC.  On
those 45 cutouts the simulated EE50 and EE80 medians are 0.84 and 1.88 px, against 0.80
and 1.66 px real (W1/IQR 0.87 and 0.35).  The kernel is the tuned one.  The isolated
stationary artifact rate is 3.3e-6 of pixels real, with a spread of 1.4e-6, against 2.7e-6
simulated, with hot pixels recurring at fixed detector positions on both sides.  This
comparison counts a spike only where no other spike of its frame lies within 6 px, and is
a separate measurement from the committed record cited above, whose stationary fractions
are 1.6e-5 real and 2.8e-5 simulated.  :ref:`The Cassini ISS chapter
<coiss-calibrated-hot-pixels>` gives the fit.  The transient (cosmic-ray) share comes from
the catalog's fitted cosmic-ray terms (see the measured-transients known gap).  Limb rise
widths differ in the like-for-like pool (co-populated-strata medians 2.73 sim vs 2.59 px
real, W1/IQR 0.17) with per-stratum divergences from 0.21 to 0.92.  The simulated limb
measures narrower than the real one in five of the eight strata, by 0.0004 to 0.50 px, and
wider in three, by 0.19 to 0.51 px: the 100-400 and over 400 px bodies at low phase (2.82
and 3.46 px against 2.63 and 3.09 px) and the over 400 px bodies at 60 to 120 degrees
phase (3.09 px against 2.58 px).  The matched bodies shade with the lunar-Lambert law,
which keeps more of the brightness near the limb than Lambert's does and so steepens the
rise.  Ring-edge widths differ by 1.0 px (2.34 sim vs 3.34 px real, W1/IQR 0.18).  The
sky-noise distribution has a W1/IQR of 1.44 (from 10.0 before the tuning pass), with the
simulated median above the real one (2.5e-4 vs 2.0e-4 I/F).  Only patches on dark sky
enter it, and the split by downlink format remains (the table's first footnote).  The
record doesn't separate the causes of the differences in limb width.  Limb content may
contribute (real topography, the smooth law's approximation), and so may the rendered PSF:
the simulated star cutouts are wider than the real ones at both EE50 and EE80.  The curve
*shapes* agree closer than the scalar samples: the density-W1 of the frame-averaged curves
is 0.05 for the sky power spectrum, 0.09 for the star radial profile, 0.09 for the limb
profile, and 0.09 for the ring radial profile (axis units over the real IQR;
``curve_divergences`` in the summary).  The sky power spectrum's distance fell from 0.29
in the 2026-11-07 record.  A tile's spectrum enters only when its brightest patch exceeds
the brightest kept sky patch by no more than the patch-to-patch scatter.  The scatter is
1.4826 times the median absolute deviation of the kept patches' means.  Each of the tile's
four patches must also pass the instrument's dark-sky ceiling and, on a companded frame,
the code step test.  That keeps most ring and limb light out of the spectrum.

Two caveats apply to every FOM 2/3 width above.  First, registration.
Each star cutout, real or simulated, is re-centered on its own measured
centroid before its profile is taken, so the star widths carry no
registration error.  Real-side limb profiles are centered through
the sidecar offset and catalog geometry.  Operator-verified registration
residuals therefore inflate the real limb widths one-sidedly.  The
matched sim frames are registered exactly by construction.
Second, the absolute rise-width medians are estimator-specific (the
10-90% estimator biases roughly +17% at the widest profiles and -6% at
the narrowest); what makes the comparison fair is that both sides run
the identical estimator, so the *difference* is meaningful even where
the absolute value is not.

.. figure:: _figures/realism_coiss_calib_nac_noise.png
   :width: 100%
   :alt: Cassini NAC sky-noise distributions, real vs sim

   FOM 1, Cassini NAC: sky-patch noise sigma, sky level above floor,
   noise at signal, and the sky power spectrum.

.. figure:: _figures/realism_coiss_calib_nac_psf.png
   :width: 100%
   :alt: Cassini NAC star radial profile and encircled energy, real vs sim

   FOM 2, Cassini NAC: star radial profiles and encircled-energy radii of
   the real cutouts and of the matched frames' catalog stars.

.. figure:: _figures/realism_coiss_calib_nac_limb.png
   :width: 100%
   :alt: Cassini NAC limb profile and rise widths, real vs sim

   FOM 3, Cassini NAC: normalized limb profiles and 10-90% rise widths by
   phase (p) and resolution (r) bin.

.. figure:: _figures/realism_coiss_calib_nac_ring.png
   :width: 100%
   :alt: Cassini NAC ring-edge profiles, real vs sim

   FOM 4, Cassini NAC: ring-edge radial profiles and rise widths.

.. figure:: _figures/realism_coiss_calib_nac_dynrange.png
   :width: 100%
   :alt: Cassini NAC exposure-stratified dynamic range, real vs sim

   FOM 5, Cassini NAC: near-floor fractions and signal stretch per
   exposure stratum.

.. figure:: _figures/realism_coiss_calib_nac_artifacts.png
   :width: 100%
   :alt: Cassini NAC artifact rates, real vs sim

   FOM 6, Cassini NAC: measured line-loss and single-pixel-spike rates
   against the detector defaults.

The other instruments
---------------------

**Cassini WAC** (4 frames, limited).  The cohort's two star frames give
9 usable real star cutouts that pin the tuned WAC kernel: cohort
EE50/EE80 = 1.03/1.73 px against simulated 1.07/1.98 px over 9 real and 10 simulated cutouts,
normalized W1 0.46 and 0.72.  The
matched scenes render each frame's own filter, gain state, and downlink
table and the calibration residual (see the calibrated-product known
gap).  Two of the four frame pairs, the 12-bit ones, are compared.  Pooled,
the simulated sky sigma sits at 3.6e-4 I/F against 1.8e-4 real (W1/IQR 0.72,
from 94 at the nominal DN-to-I/F scale), noise at signal at W1/IQR 9.4 (from
98), and the sky level above the floor at 8.0e-4 against 3.0e-4 I/F (W1/IQR
1.14, from 2377).  Frame by frame:

.. list-table::
   :header-rows: 1
   :widths: 22 10 12 11 12 12 11 10

   * - Frame
     - Exposure
     - Filter
     - Downlink
     - Real patches kept
     - Sim patches kept
     - Sim/real sigma
     - Outcome
   * - W1444747627
     - 1.8 s
     - CL1+VIO
     - TABLE
     - 0 of 90
     - 0 of 253
     - --
     - not compared
   * - W1449079117
     - 25 ms
     - CL1+RED
     - 12-bit
     - 209 of 209
     - 248 of 248
     - 2.01
     - compared
   * - W1580760393
     - 26 s
     - CL1+CL2
     - 12-bit
     - 79 of 79
     - 119 of 119
     - 1.64
     - compared
   * - W1637520502
     - 5 ms
     - CL1+CL2
     - TABLE
     - 0 of 98
     - 0 of 109
     - --
     - not compared

The two 12-bit frames run 1.64 and 2.01 times noisier in the simulation.  The two
TABLE frames are not compared, because the table's code step is large against the
noise of their sky patches, as on the NAC.  W1637520502 is a full-frame view of
Rhea.  The remaining WAC statistics rest on 1-2
frames per stratum and are reported in the summary JSON without
distributional claims.

**Galileo SSI** (8 frames).  Every Galileo frame in the library is a
negative case, so FOMs 2-4 are unsupported and *the gossi shape rendering
rests on unverified forward-model fidelity* (see
:doc:`/dev_guide/instruments/galileo_ssi`).
What the cohort does support is FOM 6 and FOM 1.  In FOM 6 the real frames'
stationary spike fraction is 1.4e-6, and
the matched frames show no stationary spikes, although the catalog's hot
pixels cover 9e-5 of the pixels (see :ref:`the Galileo SSI chapter
<gossi-hot-pixels>`).  The real
transient fraction, 1.2e-4 of pixels, meets 1.6e-4 from the catalog's fitted
cosmic-ray terms (spike-fraction W1/IQR 0.44; the measured-transients known
gap).  In FOM 1 every frame pair contributes sky patches, and the matched
frames have about a quarter of the real sky noise: 0.19 DN against 0.96 DN, over 355 simulated and 822
real sky patches (W1/IQR 8.5).  The real frames also carry an extended
background glow the matched sky frames do not model (see the known gaps).

**Voyager ISS** (30 frames, limited to supported).  Each camera is compared with its own
library frames: 5 for the Voyager 1 narrow angle camera, 9 for the Voyager 1 wide angle
camera, 8 for the Voyager 2 narrow angle camera, and 8 for the Voyager 2 wide angle
camera.  The one Titan frame, from the Voyager 1 narrow angle camera, is left out because
its matched scene cannot draw Titan's haze.  In FOM 1 the sky of a frame pair is compared
only on patches that lie on dark sky in both frames.  Of the 30 pairs, 29 are compared,
and the Voyager 1 wide angle frame of Io through the SODIUM filter is dropped, because
Io's light lifts its sky above the camera's dark-sky ceiling.  The results for each camera
are on the Voyager ISS page of the developer guide
(:doc:`/dev_guide/instruments/voyager_iss`).

.. The LORRI wing is tracked as issue #1492.

**New Horizons LORRI** (2 frames, limited).  Both frames are 4x4-binned
star fields, and the matched frames render through the 4x4 readout mode,
where the catalog's kernel is rescaled to binned pixels.  Each matched frame
holds its field's catalog stars, and the two sides give 16 star cutouts each,
from the same extraction.  The kernel's wing is the power law measured on 35
LORRI stars, with the core held at the published widths.  Against the real
frames, the simulated stars are narrower at EE50 (0.49 px simulated against
0.54 px real; normalized W1 4.9) and at EE80 (0.91 px against 1.05 px;
normalized W1 0.31).  The spike fraction is 1.3e-3 simulated against 1.1e-3 real.
On frames of 5 s and longer, the p95 - p50 spread of the signal is 4.0 DN
simulated against 4.5 DN real, and the p99 - p50 spread is 20.5 DN against 26.8 DN.
The near-floor fraction on those frames is 0.13 simulated against 0.089 real, and
the saturated fraction is 4.6e-5 against 8.4e-5.  The 4x4 frames reach the kernel
only through the rescaling, so they say little about a 1x1 frame.  The sky
statistics of FOM 1 are unsupported: the real frames hold one sky patch between
them, and the matched frames hold none, so those statistics have a real side
only.

Technique diagnostics (read-only)
---------------------------------

For a handful of matched pairs per instrument (at most three: one star
field, one limb frame, one ring frame) the full navigator ran on both the
real frame and its matched simulated frame; the per-technique diagnostics
are recorded in the summary JSON (``fom7_rows``).  Headline reading of the
2026-12-29 pairs:

- Star-field pairs behave comparably where both sides lock: ``StarFieldFromCatalogNav``
  reports 0.95 confidence on both sides of the LORRI star pair, with the simulated inlier
  residual tighter than the real one (0.10 px vs 0.30 px).  ``StarUniqueMatchNav`` reports
  0.80 on both sides of the WAC and LORRI pairs, with residuals of 0.12 px simulated
  against 0.26 px real on the WAC and 0.03 px against 0.12 px on LORRI -- the sim errs
  optimistic on star sharpness.  The Voyager 1 wide angle and Voyager 2 narrow angle pairs
  lock on both sides too: the wide angle pair at 0.94 on 7 of 15 predicted stars real and
  0.95 on 9 of 12 simulated, and the narrow angle pair at 0.95 on 7 of 19 real and 0.94 on
  8 of 8 simulated.  On the narrow angle pair the simulated inliers sit farther from their
  predictions (0.54 px against 0.40 px).
- The Cassini ring pair agrees on confidence, and the simulated residual is smaller.
  ``RingEdgeNav`` reports 0.84 on the real frame and on its matched render, and
  both fits stop without converging.  The mean per-edge DT residual is 0.88 px real
  and 0.09 px simulated.  The simulated fit uses six edges and the real one uses
  three, so the two residuals come from different edge sets.
- Both limb pairs succeed on both sides, and on both the simulated fit is
  the tighter.  On the NAC pair (0.67 real vs 0.79 sim) the DT RMS is 0.49
  px simulated against 0.97 px real, and the simulated fit stops at its
  30-iteration limit without converging; on the WAC pair (0.76 real vs 0.81
  sim) it is 0.42 against 0.62 px.
- The NAC star pair locks weakly on both sides.
  ``StarFieldFromCatalogNav`` reports 0.6 on both, a wide-offset lock on 3
  inliers, with a median residual of 0.32 px real and 0.02 px simulated;
  ``StarRefineNav`` reports 0.90 real and 0.93 simulated.

These rows are the evidence a human reads to judge whether the techniques
*behave* comparably on matched frames.  They were not consulted during
tuning and never will be: they are built from the navigator's own outputs,
and fitting the image model to them would make navigator errors invisible
by construction.

.. _sim-report-known-gaps:

Known gaps
----------

Where a figure of merit reveals a forward-model gap that parameter tuning
cannot close, it is recorded here rather than force-fitted:

1. **Calibrated-product noise floor.**  A real Cassini CALIB sky is
   continuous, not on the DN lattice: CISSCAL subtracts per-pixel models
   from integer DN.  On the 12-bit NAC frames its noise is about 0.9
   DN-equivalent at gain state 2 (0.66-1.21 over 22 frames, through each
   frame's own DN-to-I/F scale fitted on raw/CALIB pairs).  Three measured
   terms build that floor, and the sim models each:

   - the per-filter DN-to-I/F scale (``detector.filter``), one camera
     constant times the CISSCAL efficiency and absolute correction of the
     frame's filter, from 6,400 e-/s per I/F (NAC CL1+CB3) to 1.45 million
     (NAC clear) and 13.5 million (WAC clear).  At the nominal 55,000
     (NAC) and 47,500 (WAC) the per-frame sim/real sky-sigma ratio spans
     0.06 to 110 on the NAC cohort, so the pooled agreement was a
     cancellation, and the WAC's pooled shortfall is a mix of frames (see
     the WAC subsection);
   - the readout dark (``readout_dark``): the raw dark sky rises
     linearly by 55 e- from the first line to the last at every exposure,
     and CISSCAL's dark model removes the ramp but not its shot noise;
   - the calibration residual (``calibration_column_residual_e`` and
     ``calibration_pixel_residual_e``): CALIB minus raw carries a
     column-to-column pattern (NAC 0.93 e-, WAC 0.99 e-, fixed in electrons
     up to 30 s) and a per-pixel scatter (NAC 1.0 to 1.2 e-) that the raw
     frames don't have.

   The matched scenes render each frame's own filter, gain state, and
   downlink table (``sqrt_lut`` through the 12-to-8-bit table measured from
   the TABLE frames, whose 3-4 DN step near a dark sky is several times a
   12-bit frame's 1 DN).  The raw per-pixel noise the sim renders, 12 e-
   of read noise plus the readout dark's shot noise, sits about 15% below
   the 15.5 e- measured on the raw dark sky; tuning read noise to close it
   would misattribute the difference and was not done.  On the TABLE
   frames and a few 12-bit ones the real uniform patches lie on rings and
   bodies (mean I/F up to 0.9) while the matched sim's lie on dark sky, so
   FOM 1 leaves those frames out (the matched-frame content gap below).
   Voyager GEOMED products are resampled, which interpolates the values,
   dithers the quantization, and correlates neighboring pixels.  The
   matched Voyager scenes are drawn on the camera's raw grid and resampled to
   the GEOMED grid by bilinear interpolation, as the archive does (see
   :doc:`/dev_guide/instruments/voyager_iss`).
2. **Matched-frame content limits.**  Simulated ring edges are sharp
   optical-depth steps and simulated matched bodies are relief-free
   ellipsoids, so residual FOM 3/4 width differences fold in real edge
   structure (ring radial profiles, limb topography) as well as any PSF
   difference FOM 2 shows.  The Galileo negative frames carry an
   extended background glow (scattered light) that matched sky frames do
   not model, which dominates that cohort's FOM 5 comparison.  FOM 1 takes
   each frame's darkest-quartile uniform patches as sky, and on a ring- or
   body-filled frame those lie on the content.  On the Cassini cameras a
   patch therefore counts only where it lies on dark sky in both frames
   (the match table's first footnote).  The test reads only a patch's
   level, so sky brightened by scattered light below the dark-sky ceiling
   still counts as dark sky.  A matched star frame holds its field's catalog
   stars, but the simulator draws NAC stars fainter than real stars of the
   same catalog magnitude, so the matched NAC star frames give 9 star
   cutouts against the real frames' 25.

   .. The simulated star brightness scale is tracked as issue #895.
3. **Measured transients.**  The Cassini and Galileo transients come from
   cosmic-ray terms fitted in closed loop.  The cosmic-ray stage collects hits
   during the exposure and a readout dwell, deposits a modest charge, and
   diffuses it, and the catalog's terms reproduce the spike counts,
   amplitudes, and sizes of the dark-sky frames through the FOM 6
   detector.  Four differences remain.  The simulated NAC amplitude tail
   is shorter (90th percentile ~1,800 e- against 4,000-7,000 e- real).
   At gain state 3 the sim flags 4-6x the two real frames, whose stronger
   line noise raises the detector's threshold.  The cohort's mean
   transient share is pulled up by a few frames that flag 900-2,400
   spikes from quantization steps and ring or body texture, so the
   mean-based split runs below it while the per-frame median matches.
   And LORRI's rate is a lower bound from its two binned star fields, where a
   faint star is indistinguishable from a transient, so only events above
   200 DN away from the catalog stars count.  Voyager keeps a zero rate,
   because the GEOMED resampling interpolates most transients away.  Each
   catalog entry records its measurement and, for a zero, the unblocking
   condition.

4. **Brightness in a pixel cut by a ramp.**  The renderer reads the brightness
   of overlapping features once at the pixel center and averages only the
   optical depth across the pixel (see :ref:`sim-ring-structure`).  Measured
   against a 20,001-point integration across the pixel, for a ramp of optical
   depth 1.0 at the pixel over a wide ringlet of optical depth 0.1, at a
   viewing cosine and a Sun cosine of 0.5, the relative error in the pixel's
   light is:

   .. list-table::
      :header-rows: 1

      * - Ramp slope across the pixel
        - Brightness factor 1.4 against 1.0
        - Brightness factor 2.0 against 1.0
      * - 0.2 per pixel
        - 7e-5
        - 1.2e-4
      * - 1 per pixel
        - 2e-3
        - 3.4e-3
      * - 2 per pixel
        - 1.1e-2
        - 2.0e-2

   At cosines of 0.9 and 0.3 the errors stay within 6% of these.

5. **Titan's limb altitude.**  The simulator draws Titan's haze from one published
   profile, the same at every epoch (see :ref:`Titan's haze <sim-titan-haze>`).  Six real
   frames of Titan have simulated twins in the Cassini ISS chapter.  On each, the limb's
   altitude is the sunward half maximum, where the sunward profile falls to half its peak.
   The table gives the real altitude minus the simulated one, each difference taken before
   rounding:

   .. list-table::
      :header-rows: 1

      * - Frame
        - Year
        - Phase (deg)
        - Filters
        - Real minus simulated (km)
      * - W1552216540
        - 2007
        - 60.6
        - ``CL1+RED``
        - +58
      * - W1561790952
        - 2007
        - 166.5
        - ``CL1+CL2``
        - +89
      * - N1634463227
        - 2009
        - 81.1
        - ``CL1+CL2``
        - +34
      * - N1702239331
        - 2011
        - 107.1
        - ``CL1+CL2``
        - +12
      * - W1721822901
        - 2012
        - 149.2
        - ``CL1+CL2``
        - +62
      * - W1822132529
        - 2015
        - 63.1
        - ``CL1+BL1``
        - -2

   The difference is largest on a frame from 2007, at 89 km, and close to zero on the
   frame from 2015, at -2 km.  The frames also differ in phase and filter, and six frames
   cannot separate those effects from a change with epoch.  The simulator keeps the one
   published profile, because fitting the profile to these frames would tune the
   simulator to the frames that check it.

   The real limb stands higher in a broad clear filter than in a narrow red filter, and
   by more than the simulated limb does.  On two real frames taken 54 minutes apart at
   166.5 deg phase, the real clear-filter limb stands 36.2 km above the red one, and the
   simulated limb 4.0 km.  The simulator averages the haze over the filter's passband.
   Rendering the haze in wavelength bins that each hold close to an equal share of the
   solar-weighted light, and summing their light, raises the simulated difference only
   to 8.3 km.  The sum changes little because the clear passband carries little of its
   light below 430 nm, where the haze is deepest.  One possible explanation of the rest
   is a real haze that deepens toward short wavelengths more steeply than the published
   optical-depth law.  From a red to a violet filter the real limb rises 79 km, and the
   law raises a surface of fixed optical depth by about 46 km.  The two half maxima are
   taken against peaks of different brightness.  Each also depends on the haze's
   scattering in its filter as well as on its optical depth.  These frames therefore
   cannot measure the law's steepness.  A steeper law has to come from a published
   measurement, and the simulator keeps the averaged haze.  The Cassini ISS chapter gives
   the measurements and the tool that makes them (see
   :ref:`Titan's limb in the clear filter <coiss-titan-limb>`).

   .. The measurements are from issue #1220. A published haze law below 430 nm belongs
      with issue #1219.

6. **Giant-planet brightness across filters.**  A giant planet's disc takes the two
   measured Minnaert curves of its filter's kind whose wavelengths bracket the filter's,
   interpolated linearly in wavelength (see :ref:`the Minnaert curves
   <sim-minnaert-curves>`). Outside a curve's measured range, the curve follows the
   planet's phase profile. The values below are the coefficient ``K`` at the phases
   stated. The curves and their interpolation have five limits.

   *No Jupiter curve below 400 nm.*  Jupiter's shortest-wavelength curve is the Voyager
   ISS ``VIOLET`` curve, at 400 nm. The ultraviolet filters, 266 to 345 nm, take that
   curve, which gives 0.429 at 5 degrees and 0.548 at 120 degrees. Jupiter's coefficient
   rises with wavelength through the blue: at 5 degrees its curves give 0.429 at 400 nm,
   0.534 at 419.8 nm, and 0.699 at 480 nm. An ultraviolet frame of Jupiter therefore
   comes out too bright. Saturn's shortest-wavelength curve is at 462.9 nm, and a scene
   of Saturn through a filter from 266 to 460 nm takes it.

   *Reversals between neighboring curves.*  Between two neighboring curves the
   coefficient follows a straight line in wavelength. Where the longer-wavelength curve
   gives the lower value, the coefficient falls with wavelength between them. Three pairs
   of Jupiter's continuum curves do so at some or all of the phases 5, 30, 60, 90, 120,
   and 140 degrees:

   .. list-table::
      :header-rows: 1

      * - Curves
        - Fall at the longer wavelength
      * - Cassini ISS narrow-angle ``BL1+CL2``, 455.5 nm; Cassini ISS wide-angle
          ``CL1+BL1``, 462.9 nm
        - 2.9% at 5 degrees (0.646 and 0.628), 1.1% to 3.1% from 30 to 90 degrees, and
          11.6% at 120 degrees (0.9045 and 0.7994); at 140 degrees the second is 9.8%
          higher
      * - Cassini ISS ``CL1+GRN``, 569.2 nm; Voyager ISS ``GREEN``, 585 nm
        - 4.1% to 8.2% at every phase (0.827 and 0.793 at 5 degrees)
      * - New Horizons LORRI, 607.6 nm; Voyager ISS ``ORANGE``, 615 nm
        - 6.0% to 8.8% at every phase (0.853 and 0.799 at 5 degrees)

   *One phase profile for each kind.*  Outside its measured range, every curve of a kind
   follows the same phase profile, whatever its wavelength. Measured curves change with
   phase in different ways. Between the bins centered at 127.5 and 138.75 degrees,
   Jupiter's 455.5 nm curve rises 9% (1.124 to 1.230) and its 480 nm curve rises 81%
   (0.896 to 1.620). Jupiter's continuum profile rises 61% there. The 462.9 nm curve,
   measured only up to 90.6 degrees, therefore rises 61% between those two phases.

   *Curves from different years and cameras.*  Jupiter's curves come from Voyager ISS
   frames of 1979, Cassini ISS frames of 2000, and New Horizons LORRI frames of 2007.
   Each of the reversals above lies between curves of two different cameras. The
   Cassini ``CL1+GRN`` curve is fitted to frames of both cameras, whose passbands lie
   1 nm apart, at 568.2 and 569.2 nm. Wide-angle frames hold 15 of the 19 frames of its
   bins below 105 degrees, and narrow-angle frames hold all 13 above. A calibration
   difference between the cameras would therefore appear in the curve as a change with
   phase.

   *One phase bin on Uranus and Neptune.*  Each curve of Uranus and of Neptune is one
   phase bin, so its coefficient is a constant. The curves of Uranus cover 13.7 to 19.1
   degrees of phase, and those of Neptune cover 13.8 to 15.3 degrees. The phase profiles
   of both planets are flat, so their coefficient does not change with phase. A scene of
   Uranus or Neptune at any phase takes the coefficient measured at those low phases.
   The Voyager ISS chapter gives each curve's range and frames (see :ref:`the giant-planet
   photometry <vgiss-giant-planet-photometry>`).

   Jupiter's only methane-band curve is measured at 619 nm.  A frame through a
   methane-band filter of another band takes that curve and warns, so its disc has the
   brightness of the 619 nm band.  Each camera's instrument chapter lists its
   methane-band filters and the curves they take.  A methane-band frame of Saturn,
   Uranus, or Neptune takes continuum curves and warns, and its disc comes out too
   bright.

Example scenes
==============

The frames below are the actual catalog scenes behind the measurements in this
chapter, rendered from their YAML by
``python -m util.sim_reports.sim_doc_images``.

.. figure:: _scene_images/disc.png
   :width: 45%
   :align: center

   Resolved disc

.. figure:: _scene_images/mesh_disc.png
   :width: 45%
   :align: center

   Irregular mesh body

.. figure:: _scene_images/limb_mesh.png
   :width: 45%
   :align: center

   Mesh limb

.. figure:: _scene_images/blob_crescent.png
   :width: 45%
   :align: center

   High-phase crescent

.. figure:: _scene_images/mesh_crescent.png
   :width: 45%
   :align: center

   Mesh crescent

.. figure:: _scene_images/ring.png
   :width: 45%
   :align: center

   Ring edge

.. figure:: _scene_images/star_field.png
   :width: 45%
   :align: center

   Star field

.. figure:: _scene_images/regular_sphere_base.png
   :width: 45%
   :align: center

   Sweep base sphere

Algorithmic-invariant recovery
==============================

**Self-consistency floor (not accuracy).** The scenes in this section and the
sub-pixel sweeps that follow plant a rigid transform.  A frame rendered from
exactly the geometry, the shading, and the point-spread function the navigator
assumes has no *model* mismatch, and the recovery error it yields is the
*self-consistency floor* -- a bound on how reproducibly the solver returns its
own input, not a bound on accuracy against a real frame.  The zero-mismatch
render is defined by equality with the navigator's configuration: a pure
Gaussian PSF (no wings, no field variation, sigma_v = sigma_u) at the
instrument's configured ``star_psf_sigma``, never an empirical kernel -- an
empirical PSF, or wings the navigator does not model, would plant a hidden
mismatch into the floor itself.

Some of these frames keep one mismatch, in the shading.  The bodies of the
ellipsoid scenes in this section and of the limb sweeps shade with the scene
default, the lunar-Lambert law, while the navigator's template shades with the
Lambert law.  Below about 104 degrees phase their errors include the template's bias
and lie above the floor.  Read every other
clean-recovery number below as the floor; the *Model-mismatch sensitivity*
section is where those floors become the first point of an error-vs-mismatch
curve.

Each scene below plants a known transform and the navigator predicts the
unshifted geometry, so the recovered offset (or roll) should equal the planted
value. The planted offsets are deliberately off-grid (no integer, half-, or
quarter-pixel values), so a technique cannot land on a sub-pixel-bias null and
report a flatteringly small error; these are single-sample correctness checks at
one arbitrary phase, while per-technique sub-pixel precision across many offsets is
characterized in the offset-accuracy section below. The technique column gives the
load-bearing technique -- pinned for the single-technique scenes (blob, limb,
ring, roll) so each is characterized in isolation, and the full ensemble for the
disc and star scenes. On the two disc scenes the pinned disc correlation
recovers the same offset as the full ensemble.

.. list-table:: Planted-transform recovery by technique
   :header-rows: 1
   :widths: 26 30 16 16 12

   * - Scene
     - Technique
     - Planted
     - Recovered
     - Error
   * - ``planted_offset_disc``
     - BodyDiscCorrelateNav
     - (1.43, -0.61) px
     - (1.01, -0.48) px
     - 0.44 px
   * - ``planted_offset_irregular``
     - full ensemble (mesh, predicted as an ellipsoid)
     - (1.43, -0.61) px
     - (1.82, -0.70) px
     - 0.40 px
   * - ``planted_offset_blob``
     - BodyBlobNav
     - (1.43, -0.61) px
     - (1.68, -0.69) px
     - 0.27 px
   * - ``planted_offset_blob_crescent``
     - BodyBlobNav (120 deg)
     - (1.43, -0.61) px
     - (1.42, -0.60) px
     - 0.01 px
   * - ``planted_offset_star_field``
     - StarField + UniqueMatch + Refine
     - (1.43, -0.61) px
     - (1.45, -0.58) px
     - 0.04 px
   * - ``planted_offset_limb``
     - BodyLimbNav
     - (1.43, -0.61) px
     - (1.23, -0.51) px
     - 0.22 px
   * - ``planted_offset_ring``
     - RingEdgeNav
     - (1.43, -0.61) px
     - (1.34, -0.64) px
     - 0.10 px
   * - ``planted_rotation_star_field``
     - StarFieldFromCatalogNav (roll)
     - (1.43, -0.61) px, 1.37 deg
     - 1.351 deg
     - 0.02 deg

Observations:

* All scenes plant the **same** off-grid offset ``(1.43, -0.61)`` px, so the
  per-technique errors are at one common sub-pixel phase and directly comparable.
  Each scene has its own truth check, measured over 16 noise seeds. Most scenes
  are held to a tolerance: the largest error over the seeds plus a margin of
  0.05 px or a fifth of that error, whichever is larger. The roll is held to
  0.03 deg. The ellipsoid disc, full-disc blob, and limb scenes are held to bands
  around their known errors instead, because their lunar-Lambert bodies at 30 deg
  phase bias the navigator's Lambert template. Every technique lands inside its
  check.
* At this phase (2026-11-25 measurement, except the mesh disc scene, which is the
  2026-12-29 measurement) the mesh disc scene's fused answer lands 0.40 px off, because
  the navigator predicts the mesh as an ellipsoid, the ring edge ~0.10 px, and the fused
  star field to ~0.04 px. On the ellipsoid bodies the template bias puts the disc 0.44 px
  and the limb 0.22 px toward the Sun, and the blob centroid 0.27 px away from it. The
  ring edge's error varies by 0.21 px over the noise seeds, and the mesh disc scene's by
  0.17 px (0.37 to 0.54 px). Every other error varies by 0.02 px or less. At 120 deg phase
  the default law is Lambert's, and the crescent's blob centroid recovers to 0.01 px. The
  full ensemble on the limb scene fuses the limb fit with the disc correlation and lands
  0.40 px off.
* These are single-phase samples, so a given technique can sit above or below its
  multi-offset median in the offset-accuracy section. The sweeps' disc and blob
  bodies shade with the Lambert law, so the disc's median on the dense fractional
  sweep is 0.057 px, against 0.03 px over the phase sweep's 0 to 90 deg steps; the
  table is a same-phase comparison and a correctness check, not the precision
  benchmark.

Single-variable sensitivity
===========================

The noise, phase, and range sweeps drive one base scene -- a well-resolved sphere
with a planted ``(1.5, -0.5)`` offset -- so the offset error column is the
recovery error at each step. (The offset and roll sweeps that follow use their
own base scenes.)

Read-noise sweep
----------------

Varying ``noise.read_noise_dn`` from a clean frame to past the navigability
cliff:

.. list-table:: Read-noise response
   :header-rows: 1
   :widths: 16 16 16 16 28

   * - ``read_noise_dn``
     - Status
     - Offset error
     - Confidence
     - Primary technique
   * - 1
     - success
     - 0.06 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 4
     - success
     - 0.06 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 8
     - success
     - 0.05 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 16
     - success
     - 0.06 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 32
     - success
     - 0.06 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 64
     - **failed**
     - --
     - 0.00
     - --

The disc correlation is robust: the offset is recovered to within 0.06 px until the read
noise overwhelms the body signal, at which point the frame is classified
unnavigable and navigation fails cleanly. The calibrated confidence is flat
across the navigable range -- the correlation-quality diagnostics the formula
consumes do not degrade until the cliff itself.

Phase-angle sweep
-----------------

One Sun lights every scene, bodies and rings alike, so each sweep step changes the
Sun's phase angle for the whole frame. Varying ``sun.phase_angle`` across the full range
on the resolved sphere:

.. list-table:: Phase-angle response
   :header-rows: 1
   :widths: 14 16 16 16 28

   * - Phase (deg)
     - Status
     - Offset error
     - Confidence
     - Primary technique
   * - 0
     - success
     - 0.00 px
     - 0.84
     - BodyDiscCorrelateNav
   * - 30
     - success
     - 0.06 px
     - 0.81
     - BodyDiscCorrelateNav
   * - 60
     - success
     - 0.03 px
     - 0.99
     - BodyDiscCorrelateNav
   * - 90
     - success
     - 0.06 px
     - 0.99
     - BodyDiscCorrelateNav
   * - 120
     - success
     - 0.54 px
     - 0.77
     - BodyLimbNav
   * - 150
     - success
     - 0.79 px
     - 0.73
     - BodyLimbNav

The resolved body navigates to success at every phase (2026-12-28 measurement, the
scene's own noise draw). From 0 to 90 deg the disc correlation carries the frame and
recovers the planted offset to within 0.07 px, including zero phase, where the blob
centroid agrees but its 0.40 structural cap keeps it the secondary. At 120 and 150 deg
too little of the disc is lit for the navigator to emit a disc feature, and the limb fit
alone answers: 0.54 px off at 120 deg and 0.79 px off at 150 deg. The confidence is 0.81
to 0.99 while the disc carries the frame, and 0.73 to 0.77 when the limb fit answers
alone.

.. _simulator_report_limb_bias:

Limb bias at high phase
-----------------------

These measurements navigate a 160 px sphere, lit from 25 degrees and planted at a known
sub-pixel offset, with the limb technique alone. The harness (see :ref:`dev_guide_simulator_limb_bias_harness`) reports
the recovered minus the planted offset on each axis. For a sphere planted at
(0.3, 0.3) px, each phase was measured on 24 draws: the scene seed, ``random_seed`` 101 to
1515 in steps of 101, and ``noise_seed`` 2101 to 2808 in steps of 101, with detector noise
on. The table gives the mean signed error in ``(dv, du)`` and the spread of each axis over
the draws.

.. list-table::
   :header-rows: 1

   * - Phase
     - Mean ``dv`` error (px)
     - ``dv`` spread (px)
     - Mean ``du`` error (px)
     - ``du`` spread (px)
   * - 60 degrees
     - -0.317
     - 0.006
     - -0.017
     - 0.027
   * - 90 degrees
     - -0.323
     - 0.007
     - -0.004
     - 0.037
   * - 120 degrees
     - -0.318
     - 0.028
     - 0.122
     - 0.085
   * - 135 degrees
     - -0.320
     - 0.010
     - 0.179
     - 0.034

These values describe one planted offset, because the error depends on where the body sits
within a pixel. The same 24 draws were repeated at 30, 90, and 135 degrees for six
planted offsets. The planted offset, the mean signed error, and the spread over the draws
are:

.. list-table::
   :header-rows: 1

   * - Phase
     - Planted ``(dv, du)`` (px)
     - Mean ``dv`` error (px)
     - ``dv`` spread (px)
     - Mean ``du`` error (px)
     - ``du`` spread (px)
   * - 30 degrees
     - (0, 0)
     - -0.241
     - 0.002
     - 0.221
     - 0.010
   * - 30 degrees
     - (0.3, 0)
     - -0.288
     - 0.004
     - 0.122
     - 0.006
   * - 30 degrees
     - (-0.3, 0)
     - -0.467
     - 0.017
     - 0.078
     - 0.013
   * - 30 degrees
     - (0, 0.3)
     - -0.211
     - 0.026
     - 0.331
     - 0.019
   * - 30 degrees
     - (0, -0.3)
     - -0.240
     - 0.012
     - 0.187
     - 0.007
   * - 30 degrees
     - (0.3, 0.3)
     - -0.300
     - 0.018
     - 0.091
     - 0.021
   * - 90 degrees
     - (0, 0)
     - -0.017
     - 0.010
     - 0.109
     - 0.015
   * - 90 degrees
     - (0.3, 0)
     - -0.305
     - 0.003
     - 0.090
     - 0.003
   * - 90 degrees
     - (-0.3, 0)
     - -0.588
     - 0.007
     - 0.035
     - 0.004
   * - 90 degrees
     - (0, 0.3)
     - -0.048
     - 0.002
     - 0.512
     - 0.030
   * - 90 degrees
     - (0, -0.3)
     - -0.017
     - 0.003
     - 0.291
     - 0.002
   * - 90 degrees
     - (0.3, 0.3)
     - -0.323
     - 0.007
     - -0.004
     - 0.037
   * - 135 degrees
     - (0, 0)
     - -0.496
     - 0.084
     - 0.160
     - 0.049
   * - 135 degrees
     - (0.3, 0)
     - -0.390
     - 0.010
     - 0.203
     - 0.021
   * - 135 degrees
     - (-0.3, 0)
     - -0.511
     - 0.010
     - 0.095
     - 0.025
   * - 135 degrees
     - (0, 0.3)
     - -0.450
     - 0.155
     - 0.191
     - 0.269
   * - 135 degrees
     - (0, -0.3)
     - -0.372
     - 0.007
     - 0.261
     - 0.045
   * - 135 degrees
     - (0.3, 0.3)
     - -0.320
     - 0.010
     - 0.179
     - 0.034

At 30 degrees the mean error ranges from -0.47 to -0.21 px in ``dv`` and from +0.08 to
+0.33 px in ``du``. At 90 degrees it ranges from -0.59 to -0.02 px in ``dv`` and from -0.004
to +0.51 px in ``du``. At 135 degrees it ranges from -0.51 to -0.32 px in ``dv`` and from
+0.10 to +0.26 px in ``du``. The spread over the draws is at most 0.04 px at 30 and
90 degrees. At 135 degrees it is at most 0.16 px in ``dv`` and 0.27 px in ``du``, both for
the planted offset (0, 0.3). All 24 draws of each case return a result, and the noise-free
draw of each case is not flagged spurious.

The next two tables sweep the planted offset at 90 degrees phase in steps of 0.1 px, from
-1.0 to +1.0 px along ``dv`` with ``du`` at 0, and then along ``du`` with ``dv`` at 0.
Each planted offset was measured on the scene's own noise-free draw and on four noisy
draws (``random_seed`` 101, 202, 303, and 404 with ``noise_seed`` 2101, 2202, 2303, and
2404). The results repeat with a period of exactly 1.0 px, so each table lists the
planted fraction of a pixel, 0.0 to 0.9. The noisy mean is over the four noisy draws, and
the range is the largest minus the smallest of them. The last column is the error on the
axis that was not planted.

.. list-table:: Limb error at 90 degrees phase for a planted offset along v only
   :header-rows: 1

   * - Planted fraction in ``dv`` (px)
     - Recovered ``dv`` (px)
     - Error (px)
     - Noisy mean error (px)
     - Noisy range (px)
     - Error in ``du`` (px)
   * - 0.0
     - -0.019
     - -0.019
     - -0.015
     - 0.009
     - 0.108
   * - 0.1
     - -0.013
     - -0.113
     - -0.113
     - 0.001
     - 0.115
   * - 0.2
     - -0.011
     - -0.211
     - -0.210
     - 0.001
     - 0.105
   * - 0.3
     - -0.005
     - -0.305
     - -0.305
     - 0.000
     - 0.090
   * - 0.4
     - 0.024
     - -0.376
     - -0.364
     - 0.010
     - 0.045
   * - 0.5
     - 0.055
     - -0.445
     - -0.445
     - 0.000
     - 0.041
   * - 0.6
     - 0.099
     - -0.501
     - -0.502
     - 0.004
     - 0.040
   * - 0.7
     - 0.112
     - -0.588
     - -0.588
     - 0.000
     - 0.035
   * - 0.8
     - 0.854
     - 0.054
     - 0.040
     - 0.029
     - 0.119
   * - 0.9
     - 0.968
     - 0.068
     - 0.068
     - 0.002
     - 0.085

.. list-table:: Limb error at 90 degrees phase for a planted offset along u only
   :header-rows: 1

   * - Planted fraction in ``du`` (px)
     - Recovered ``du`` (px)
     - Error (px)
     - Noisy mean error (px)
     - Noisy range (px)
     - Error in ``dv`` (px)
   * - 0.0
     - 0.108
     - 0.108
     - 0.110
     - 0.014
     - -0.019
   * - 0.1
     - 0.166
     - 0.066
     - 0.066
     - 0.005
     - -0.052
   * - 0.2
     - 0.247
     - 0.047
     - 0.066
     - 0.034
     - -0.087
   * - 0.3
     - 0.809
     - 0.509
     - 0.508
     - 0.007
     - -0.047
   * - 0.4
     - 0.906
     - 0.506
     - 0.504
     - 0.012
     - -0.042
   * - 0.5
     - 0.969
     - 0.469
     - 0.470
     - 0.001
     - -0.028
   * - 0.6
     - 0.979
     - 0.379
     - 0.380
     - 0.003
     - -0.023
   * - 0.7
     - 0.991
     - 0.291
     - 0.291
     - 0.000
     - -0.017
   * - 0.8
     - 0.999
     - 0.199
     - 0.199
     - 0.000
     - -0.019
   * - 0.9
     - 1.027
     - 0.127
     - 0.140
     - 0.027
     - -0.044

The recovered offset stays near a whole pixel and jumps by about one pixel partway across
each period, near a planted fraction of 0.75 in ``dv`` and near 0.25 in ``du``. The error
is therefore a sawtooth with a period of one pixel. On the noise-free draw it reaches
0.59 px in ``dv`` and 0.51 px in ``du``. A noisy draw differs from the noise-free draw by
at most 0.04 px. The error on the axis that was not planted ranges from 0.03 to 0.12 px for
planted offsets along ``dv``, and from -0.09 to -0.01 px for planted offsets along ``du``.

Body-size (range) sweep
-----------------------

Moving the body away by raising ``bodies.0.range_km``, which shrinks its apparent size
from well-resolved to unnavigable while its radii stay at the lengths in km stated by the
scene.
This is the technique ladder the range regime is meant to exercise:

.. list-table:: Body-size response
   :header-rows: 1
   :widths: 16 16 16 16 28

   * - Diameter (px)
     - Status
     - Offset error
     - Confidence
     - Primary technique
   * - 130
     - success
     - 0.05 px
     - 0.99
     - BodyDiscCorrelateNav
   * - 90
     - success
     - 0.06 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 60
     - success
     - 0.04 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 40
     - success
     - 0.03 px
     - 0.82
     - BodyDiscCorrelateNav
   * - 20
     - success
     - 0.42 px
     - 0.69
     - BodyLimbNav
   * - 12
     - success
     - 0.11 px
     - 0.40
     - BodyBlobNav
   * - 6
     - success
     - 0.06 px
     - 0.40
     - BodyBlobNav
   * - 4
     - **failed**
     - --
     - 0.00
     - --

Down to 6 px the primary technique transitions as resolution falls: a
well-resolved body (130 px) fuses the limb fit with the disc correlation at 0.99
combined confidence (the disc ranks primary -- with the 2.61 px limb model-error
floor priced into its covariance, the limb corroborates the fuse rather than
leading it); a mid-size body (40-90 px) is carried by the disc correlation alone;
at 20 px the limb fit carries the frame at 0.69 confidence; and at 12 px and 6 px
the orientation-free blob centroid carries it at the blob's 0.40 confidence cap.
The 4 px body is below the 5 px ``BODY_BLOB`` emission floor. No technique has a
feature to fit, and navigation fails cleanly. Every navigable step recovers the
planted offset to within 0.42 px. The limb-carried 20 px step has the largest
error, and the 12 px blob step has the next largest, 0.11 px.

Offset accuracy by technique
============================

The invariant scenes above plant a single offset near the middle of a pixel. To
look for pixel-boundary, quantization, and range corner cases, each technique is
swept across the dense sub-pixel set and the wide range described under
*Methodology*. The dense sweep traces accuracy across the pixel:

.. figure:: _figures/offset_accuracy_fine.png
   :width: 100%
   :alt: Sub-pixel offset recovery error by technique.

   Recovered-offset error (log scale) vs planted sub-pixel offset, each technique
   pinned. The disc, blob, and star field sit at or below a few hundredths of a
   pixel; the ring edge (median ~0.17 px) and the limb (~0.40 px) hold
   distance-transform residuals.

.. list-table:: Sub-pixel recovery error (px) over the dense fractional sweep
   :header-rows: 1
   :widths: 34 14 14 14

   * - Technique
     - min
     - median
     - max
   * - BodyDiscCorrelateNav
     - 0.046
     - 0.057
     - 0.067
   * - BodyLimbNav
     - 0.280
     - 0.403
     - 0.478
   * - RingEdgeNav
     - 0.016
     - 0.165
     - 0.363
   * - BodyBlobNav
     - 0.002
     - 0.007
     - 0.009
   * - StarFieldFromCatalogNav (dim field)
     - 0.0001
     - 0.0006
     - 0.0012
   * - StarFieldFromCatalogNav (bright field)
     - 0.0002
     - 0.0013
     - 0.0023
   * - TitanHazeNav
     - 0.944
     - 0.975
     - 0.994

The wide sweep gives a median of 0.050 px for the disc (0.047 to 0.062 px), 0.009 px
for the blob (0.006 to 0.010 px), 0.17 px for the ring edge over its seven successful
steps (0.05 to 0.45 px; the fit fails at offsets of 31 px and more),
0.36 px for the limb (0.28 to 0.47 px),
and 0.98 px for the haze symmetry fit (0.93 to 1.02 px).
The limb sweep's body shades with the lunar-Lambert law, which the
navigator's Lambert template does not match (see the invariant table above).

The correlation and centroid techniques sit at or below a few hundredths of a
pixel; the distance-transform techniques carry a larger sub-pixel residual:

- **The disc recovers to 0.05 to 0.07 px and the blob to 0.002 to 0.009 px** on the
  dense fractional sweep, a steady error at every offset. A zero shift between identical
  frames recovers the disc exactly at ``(0, 0)``. That is a zero-shift baseline, the
  self-consistency floor (not accuracy); it does not bound recovery at other offsets.
- **The ring edge holds a ~0.17 px median residual** (0.016 to 0.36 px) and **the limb a
  ~0.40 px residual** across the dense sweep. Both are distance-transform effects that vary with the
  sub-pixel phase. The limb sweep's lunar-Lambert body adds the Lambert
  template's pull toward the Sun to the limb's residual. See :doc:`/dev_guide/dev_guide_techniques_body_limb` for the
  mechanism.
- **The haze symmetry fit holds a recovery error of about 1.0 px** across the dense
  sweep, the same at every step. The rendered haze limb is not the circle that the fit
  assumes, so this is a simulated recovery error under that mismatch rather than the
  self-consistency floor that this section measures elsewhere. The whole residual lies
  along the Sun axis, and the error across it is zero at every step. The
  ``titan_haze`` scene renders an opaque haze with multiple scattering, which
  brightens the arc unevenly toward the Sun, so the free-radius circle fit to the
  arc finds a center displaced along the Sun axis by the same amount at every
  planted offset. The fit reports an along-track uncertainty of about 1.0 px, so the
  residual sits near one reported sigma. See
  :doc:`/dev_guide/dev_guide_techniques_titan_haze`.
- **The star field recovers every planted offset of the dense sweep**, the
  sub-pixel ones included: the dim field to a median 0.0006 px and the bright field
  to 0.0013 px. Every star of the bright field is saturated, and the next section
  explains why that costs almost nothing; the per-star centroiding
  mechanism is in :doc:`/dev_guide/dev_guide_techniques_star_field`.

The wide-range sweep confirms each technique recovers across the navigable range:

.. figure:: _figures/offset_accuracy_wide.png
   :width: 100%
   :alt: Wide-range offset recovery error by technique.

   Recovered-offset error vs planted offset across the navigable range. Disc,
   ring, limb, blob, and star each recover to their ceilings; the blob now tracks
   the body across the full window via its coarse acquisition.

The disc, limb, and star recover with the same accuracy out to their ceilings
(~48, ~40, ~20 px). The ring edge recovers out to a ceiling of ~24 px and fails at every
planted offset of 31 px and more. Inside that ceiling its error is not flat: it ranges from
0.05 px to 0.45 px. The failed step at 31.6 px keeps a 5.6 px error in the pinned
technique's offset, with zero fused confidence, and is not a recovery. The haze
symmetry fit holds its 1.0 px recovery error
flat out to a planted 45 px -- the extended-FOV search margin, not a limit of the
method: the mirror-correlation scan searches the whole margin and the arc fit
recenters once, so nothing degrades across the range. The **blob now holds across the navigable
range too**: for the 20 px body it stays under ~0.01 px out to ~45 px, where it
was previously a ~6 px small-offset technique (degrading to ~5.8 px at 20 px) --
the blob-shaped-disc coarse acquisition re-centers the integration window on the
body before the centroid, so the body no longer clips out of the predicted bbox.
Past half phase the acquisition correlates a synthesized crescent in place of the
disc, so a high-phase crescent beyond its bbox is found as well: on the
``planted_offset_blob_crescent_displaced`` scene, ~20 px beyond its box, the blob
lands 0.01 to 0.02 px off, as the crescent inside its box does. Only a body past
half phase whose sun direction is unknown still needs a prior. See
:doc:`/dev_guide/dev_guide_techniques_body_blob`.

Star-field centroiding: dim vs bright
=====================================

Two sweeps measure the star field on the same six-star Cassini NAC geometry and
planted offset, varying only the stars' brightness. ``star_offset_fine`` plants a dim
field (vmag 6.14-7.14, peaks from about 2,200 DN to the 4,095 DN converter limit), and
``star_offset_fine_bright``
a bright field three magnitudes brighter (vmag 3.14-3.94). The simulator's NAC full
well holds 150,000 electrons, measured on real full frames, which is more than the
12-bit converter's 4095 DN limit at gain state 2, so a star clips at the converter
limit as real NAC stars do. Two to four stars of the dim field reach it,
depending on the planted offset, and every star of the bright field overfills it: each bright
star's core is a flat top of 4 to 9 pixels at 4095 DN.

.. figure:: _figures/star_regime_accuracy.png
   :width: 100%
   :alt: Star-field sub-pixel accuracy for dim vs bright fields.

   Recovered-offset error (log scale) vs planted offset for the dim and bright
   star fields. The dim field stays between 0.0001 and 0.0012 px; the bright field,
   whose stars are all saturated, lies between 0.0002 and 0.0023 px.

The dim field recovers to a median 0.0006 px (0.0001 to 0.0012 px) and the bright field
to 0.0013 px (0.0002 to 0.0023 px). Both fields are bright enough that the star field
locates every unsaturated star by its brightness-weighted center rather than by fitting
the point-spread function. A star whose core is cut flat at the converter limit would
pull that center off by a few hundredths of a pixel, so such a core is located by a fit
that uses the unclipped pixels and takes the clipped pixels as lower bounds, and the saturated stars cost almost no accuracy. The
centroiding mechanism is documented in
:doc:`/dev_guide/dev_guide_techniques_star_field`.

A finer characterization sweeps a uniform-brightness field across a 20x
integrated-SNR range and overlays three centroiding modes -- moment-only,
PSF-everywhere, and the shipped SNR-adaptive choice -- under three backgrounds:
clean, elevated read noise, and a stray-light gradient. (Run by
``python -m util.sim_reports.star_snr_characterization``; not part of pytest.)

.. figure:: _figures/star_snr_clean.png
   :width: 100%
   :alt: Star-field centroiding error vs SNR, clean background.

   Clean background. The moment (blue) improves as the field brightens; the PSF
   fit (orange) wins at low SNR but plateaus at ~0.05-0.07 px. The shipped
   adaptive choice (green) rides the lower envelope of the two, crossing near an
   integrated SNR of ~30.

.. figure:: _figures/star_snr_highnoise.png
   :width: 100%
   :alt: Star-field centroiding error vs SNR, elevated read noise.

   Elevated read noise (read_noise_dn 20). The crossover sits near an integrated
   SNR of ~16.

.. figure:: _figures/star_snr_gradient.png
   :width: 100%
   :alt: Star-field centroiding error vs SNR, stray-light gradient.

   Stray-light linear gradient. The crossover sits near an integrated SNR of ~21;
   the gradient barely shifts the curves.

The moment/PSF crossover sits near an integrated SNR of ~30 on a clean
background, ~16 under heavy read noise, and ~21 under a stray-light gradient. The
estimator selection and its tuning are documented in
:doc:`/dev_guide/dev_guide_techniques_star_field`.

Per-technique accuracy across SNR and injected offset
=====================================================

Each technique's accuracy versus signal-to-noise and versus the injected offset
is characterized by ``python -m util.sim_reports.technique_snr_characterization``
(runner-only). Two figure families come out of it; offsets and noise levels are
stated on each panel.

**Accuracy versus SNR (fixed injected offset).** Each technique's base scene is
rendered at a fixed off-grid ``(dv, du) = (+0.317, -0.211)`` px offset. The
per-image read noise is swept from a clean frame down toward the navigability
cliff; the x-axis is a uniform per-image SNR proxy
``(peak - background) / robust_noise``. Each technique's feature has a different
intrinsic brightness, so the curves occupy different SNR bands.

.. figure:: _figures/technique_snr_nominal.png
   :width: 100%
   :alt: Per-technique recovered-offset error vs SNR, nominal background.

   Nominal background. The disc (~0.01 px) and blob (~0.008 px) recover most
   tightly and both stay flat with SNR. The star improves steadily with SNR. The ring
   is flat at ~0.06 px and the limb at ~0.15 px, both distance-transform residuals
   independent of SNR.

.. figure:: _figures/technique_snr_gradient.png
   :width: 100%
   :alt: Per-technique recovered-offset error vs SNR, stray-light gradient.

   A gentle stray-light gradient (linear ramp ~3% of full scale). The blob stays
   tightest (~0.016 px), the disc rises to ~0.04 px, the ring holds ~0.06 px;
   the limb and star field return no result (their curves are absent). Stray light
   is a larger threat to the faint-feature techniques than read noise alone.

The disc and ring sub-pixel residuals are off-grid effects, measured here against an
off-grid planted offset. The sweeps of this section measure a steady disc error of 0.05
to 0.07 px at every offset. The zero crossings of the mechanism's offset curve
therefore do not appear in them. The mechanisms are documented in
:doc:`/dev_guide/dev_guide_techniques_body_disc` and
:doc:`/dev_guide/dev_guide_techniques_ring_edge`.

**Accuracy versus injected offset (fixed SNR).** Holding the read noise at three levels, a
pure-vertical offset is swept from 0 to 1.75 px (``u`` held at 0) for every technique. The
panels share a y-range so the degradation as SNR drops reads directly.

.. figure:: _figures/technique_offset_high_snr.png
   :width: 100%
   :alt: Per-technique error vs injected offset, high SNR.

   High SNR (read noise 1 DN). Every technique recovers to a few hundredths of a pixel with
   no dependence on the fractional part; only the limb's bias floor stands out. This panel matches the dense fractional sweep.

.. figure:: _figures/technique_offset_medium_snr.png
   :width: 100%
   :alt: Per-technique error vs injected offset, medium SNR.

   Medium SNR (read noise 8 DN). The star field degrades to ~0.05-0.07 px and the others
   hold; the limb stays at its bias floor.

.. figure:: _figures/technique_offset_low_snr.png
   :width: 100%
   :alt: Per-technique error vs injected offset, low SNR.

   Low SNR (read noise 32 DN). The disc, blob, and ring still recover (their features are
   bright), but the limb and star field have crossed their navigability cliff and return no
   result at any offset -- the missing curves are the failure, not an omission.

Irregular-body navigation
=========================

Non-ellipsoidal bodies (Hyperion-like, Phoebe-like) are rendered from a
procedurally generated polyhedral mesh at a chosen three-axis pose. The mesh's
relief is a random sum of spherical harmonics of degrees 3 to 5 with an RMS of
``mesh_lumpiness / 8`` of the radius, so a lumpiness of 0.4 is a 5% RMS shape
error that no ellipsoid can absorb. The relief has no degree 0, 1, or 2 part. To
first order it does not resize, move, or stretch the body, so the scene's semi-axes
are the drawn body's best-fit ellipsoid. To second order a large relief resizes and
moves the body slightly. At lumpiness 0.7 the volume-equivalent radius grows by about
0.75% and the volume centroid moves by about 0.8% of the radius (medians over 40
seeds, the centroid up to 1.3%). ``mesh_seed`` selects the realization, and the scenes
below use a 64 by 128 tessellation so that no facets show (see
:doc:`/dev_guide/dev_guide_simulator`).

The navigator has no shape model, so it predicts every body, a mesh body included, as an
ellipsoid: the radii of the body-shape table for a named body, as defaults that semi-axes
stated by the scene or its ``nav_override`` replace, or, for a body absent from the table,
the semi-axes stated by the scene. The predicted ellipsoid has its axes along the mesh's, because the mesh's pose
reaches the navigator as a body's orientation reaches it on a real frame, from the kernels.
The body model also withholds the limb, terminator, and
disc of a resolved body of the highly irregular shape class, as it does on a real frame. A
mesh scene therefore measures how far the ellipsoid of a body's radii lies from the body
shown in the image, and what the navigator does when the two disagree
(:doc:`/dev_guide/dev_guide_simulator`).

.. list-table:: Mesh-body planted-offset recovery
   :header-rows: 1
   :widths: 30 26 16 16 12

   * - Scene
     - Technique (geometry)
     - Planted
     - Recovered
     - Error
   * - ``planted_offset_irregular``
     - full ensemble (Janus, mesh 70 px)
     - (1.43, -0.61) px
     - (1.82, -0.70) px
     - 0.40 px
   * - ``planted_offset_limb_mesh``
     - full ensemble (Janus, mesh 134 px)
     - (1.43, -0.61) px
     - (1.72, -0.72) px
     - 0.31 px
   * - ``planted_offset_blob_mesh_crescent``
     - BodyBlobNav (Hyperion, mesh, 120 deg)
     - (1.43, -0.61) px
     - (-16.98, 5.84) px
     - 19.51 px

Every row is the committed draw, measured on 2026-12-29 over 24 draws: the committed one,
15 draws of ``random_seed``, and 8 draws of ``noise_seed``. Each scene draws one mesh
shape. The mesh disc scene draws Janus with ``mesh_lumpiness`` 0.4, a 5% RMS
non-ellipsoidal relief, at a three-axis pose. The disc correlation lands 0.37 to 0.42 px
off, the blob 2.00 to 2.12 px, and the limb fit 0.72 px, flagged spurious on 19 of the 24
draws. The mesh's relief moves each of them. The fused answer is a success 0.37 to 0.54 px
off at 0.64 to 0.66 confidence, 0.13 to 0.28 times its reported sigma. On the 19 draws on
which the limb fit is flagged spurious, the fused answer is the disc correlation's, a
low-tier success 0.37 to 0.42 px off. On the other 5 the fused answer combines the disc
correlation and the limb fit, and it is a medium-tier success 0.53 to 0.54 px off. The
same scene with ``mesh_lumpiness`` 0, a smooth body at the same pose, recovers 0.06 px off
on the committed draw, so the error is the cost of the relief. The disc reports the body's
ellipsoid residual as part of its sigma. The blob then lies within the disc's and the
blob's combined uncertainty, so the shape-lock veto does not decline the frame.

The mesh limb scene draws Janus 134 px across. The body model emits its limb, disc, and
blob. The limb fit lands 0.35 to 0.36 px off, the disc correlation 0.24 to 0.25 px, and
the blob 0.30 to 0.36 px. The fused answer is a medium-tier success 0.30 to 0.31 px off at
0.99 confidence, 0.16 times its reported sigma.

The mesh crescent draws Hyperion at 120 deg phase. Hyperion is a highly irregular body, so the
body model leaves out its limb, disc, and terminator, and the blob is the frame's only
feature. The blob lands 19.51 px off on every one of the 24 draws, 6.50
times its reported sigma, a low-tier success. The night-side pedestal of the body template
pulls the predicted centroid toward the disc center, where the image's night side is black.
The same scene with ``mesh_lumpiness`` 0 lands 18.17 px off on the committed draw, so the
pedestal accounts for most of it.

.. The pedestal is tracked as issue #1382.

The navigator over a population of shapes is measured on the mesh disc scene at
``mesh_lumpiness`` 0.7, an RMS relief of 8.75% of the mean radius, about 7.9 km. The
population is mesh seeds 0 to 12 on 25 noise draws, 325 frames, navigated in two cases
(2026-12-29 measurement):

.. list-table:: Irregular-body population at lumpiness 0.7
   :header-rows: 1
   :widths: 40 30 30

   * - Measure
     - Relief stated (7.9 km)
     - Body definitions (3.5 km)
   * - Successes
     - 317
     - 301
   * - Failed below the confidence threshold
     - 8
     - 24
   * - Declined by the shape-lock veto
     - 0
     - 0
   * - Successes at 0.6 confidence or more
     - 0
     - 171
   * - Worst error, in reported sigmas
     - 2.2
     - 2.6

When the scene states the relief as the body's ellipsoid residual, the limb uncertainty is
over the navigator's 3 px limit. The body model then emits the blob and a terminator arc
on every one of the 325 frames, and the blob carries every success. Seed 9 fails below the
confidence threshold on 8 of the 25 draws. When the scene leaves the residual out, the
navigator reads the body definitions' 3.5 km for Janus, under half the relief (see
:doc:`/dev_guide/dev_guide_orchestrator_ensemble`). The farthest disc- or limb-carried
success is then seed 10's, 4.48 to 4.50 px off at 0.82 to 0.83 confidence, on every draw.
Seed 9 ends a success 3.72 to 3.75 px off at 0.90 to 0.92 confidence on every draw. Seed 1
ends a success 3.31 to 3.62 px off at 0.65 to 0.69 confidence on every draw. When a body
definition understates the relief this much, these frames report too small a sigma.

The seed-20260718 calibration campaign renders every irregular body at
``mesh_lumpiness`` = 3 x its published ellipsoid residual over its mean radius
(up to 0.22, for Hyperion). That is a non-ellipsoidal relief of 3/8 of the
published residual, so the campaign's irregular bodies are smoother than the
real ones, and the formula is calibrated only over that range. Beyond it the
disc diagnostics carry no mismatch signal, and only a cross-technique veto can
catch the shape lock. Matching the published residuals takes ``mesh_lumpiness``
= 8 x the residual over the mean radius; rerunning the campaign at that relief
and recalibrating the formula is a follow-up issue.

.. The campaign rerun is tracked as issue #793.

Camera-roll sensitivity and roll / translation separability
============================================================

Sweeping the planted camera roll on a star field shows both the working window
and the separability floor:

.. list-table:: Camera-roll recovery
   :header-rows: 1
   :widths: 14 30 30

   * - Planted roll
     - Full-ensemble error
     - Fused status and tier
   * - 0.5 deg
     - 0.0003 deg
     - success, high
   * - 1.0 deg
     - 0.0004 deg
     - success, high
   * - 1.5 deg
     - 0.0001 deg
     - success, high
   * - 2.0 deg
     - 0.0004 deg
     - success, high
   * - -1.5 deg
     - 0.0001 deg
     - success, high
   * - -2.0 deg
     - 0.0008 deg
     - success, high

The sweep recovers every planted roll from 0.5 to 2 deg, in both directions, to within
0.001 deg. ``StarFieldFromCatalogNav`` is not flagged spurious at any of them. A
small roll is not separable from a translation by ``StarFieldFromCatalogNav``. A roll
fitted by that technique below the configurable ``rotation_separability_floor_deg``
(default 0.75 deg) is therefore reported with the rotation-unobservable sentinel variance
and the ``rotation_below_separability_floor`` diagnostics flag, not as a confident
near-zero value. The sweep does not plant a roll below 0.5 deg or above 2 deg. See
:doc:`/dev_guide/dev_guide_techniques_star_field` and
:doc:`/dev_guide/dev_guide_techniques_star_unique_match`.

Small-body navigation floor
===========================

The range sweep above navigates 12 px and 6 px bodies by ``BodyBlobNav``. Below
5 px the model emits no ``BODY_BLOB`` feature at all, so the blob centroid cannot
navigate a 4 px body. The sweep reports a failure with no features extracted. The blob
floor is set where the model stops emitting the feature (a sub-5-px silhouette
covers so few pixels that the centroid is PSF- and noise-dominated), not by the
feature's reliability: the ``BODY_BLOB`` reliability is driven by a measured
detection SNR, so a bright body is admitted at any emitted size while a
predicted body with no image signal anywhere in its search window is culled
regardless of size. See :doc:`/dev_guide/dev_guide_techniques_body_blob`.

I/F-calibrated vs raw-DN navigation
===================================

Every sweep and scene above renders in raw DN. The ``planted_offset_disc_if``
invariant scene confirms navigation is unit-agnostic: the same kind of body on the
I/F-calibrated ``coiss_calib_nac`` instrument lands 0.369 to 0.377 px from the
planted offset, near the 0.389 to 0.398 px of the raw-DN ``planted_offset_disc``.
That scene turns on the camera's noise alone (``instrument_defaults: [noise]``), so
it carries propagated shot and read noise through the calibration inverse into I/F.
A ``calibrated_if`` scene with every ``instrument_defaults`` group runs the full DN
detector chain and then the calibration inverse, so calibrated frames carry
propagated noise and quantization texture in I/F units.
The realism match above compares exactly that path against the real
calibrated cohorts.

Every calibrated instrument marks a lost pixel with ``0``, as the Cassini CALIB
and Voyager GEOMED products do. The calibration inverse adds a calibrated sky
residual and moves a pixel that lands exactly on 0 to the next float above it, so a
dark sky never reads as missing data. Each camera's sky residual or sky level, and the
real sky measurement behind it, is on its instrument page. The disc scene with a planted
(3, -2) px offset recovers it on ``coiss_nac``, ``coiss_calib_nac``, and ``vgiss_1_nac``
alike: exactly on the noise-free floor, and to within 0.07 px under
``instrument_defaults`` (see :doc:`/dev_guide/instruments/voyager_iss`).

Model-mismatch sensitivity
==========================

Most recovery errors above are measured on frames that plant a rigid
transform but no model mismatch, and each of those clean-recovery numbers is a
point on the self-consistency floor.  The exceptions are the shape- and
pose-mismatch sweeps and the lunar-Lambert bodies, whose shading the
navigator's Lambert template does not match (see the algorithmic-invariant
section).  On a real frame the navigator always works against a model that differs
from the scene.  The sweeps here drive one render-vs-navigate mismatch at a
time -- the axes cataloged below -- and report the recovery error as a function
of that mismatch; the error-vs-mismatch curve is the product.  It measures
sensitivity to that one mismatch, on simulated frames navigated through the
observation seams, so it isn't a real-frame accuracy either.

.. figure:: _figures/mismatch_axes.png
   :width: 100%
   :alt: recovery error versus model mismatch for the Section 8 axes

   Recovery error vs model mismatch, one panel per axis.  Eight panels walk a
   single render-vs-navigate mismatch from the self-consistency floor -- the
   first point, drawn as a green star, where the render matches the navigator's
   model -- into the mismatched regime, and the recovery-error-vs-mismatch curve
   is the product.  A dashed line marks the navigability cliff, the mismatch at
   which the fit fails.  The error axis is logarithmic, so an exact recovery is
   drawn at 1e-4 px.

Each axis pairs a render-side knob (what the frame carries) with the
navigator-side assumption (what the model predicts); the machinery column gives
the dedicated sweep or the scene class that drives it:

.. list-table:: Model-mismatch axes and their machinery
   :header-rows: 1
   :widths: 20 26 26 28

   * - Axis
     - Render knob
     - Navigate-side assumption
     - Machinery
   * - PSF core mismatch
     - ``optics.psf`` sigma broadened
     - pure Gaussian at ``star_psf_sigma``
     - sweep ``psf_limb_mismatch``
   * - PSF wing mismatch
     - ``optics.psf`` Moffat wing energy ``w`` raised
     - pure Gaussian (no wings)
     - sweep ``psf_limb_wings``
   * - Shape mismatch
     - mesh relief and pose
     - ellipsoid of the body's radii
     - scenes ``planted_offset_irregular``, ``planted_offset_limb_mesh``
   * - Photometric mismatch
     - Minnaert law, ``minnaert_k`` < 1
     - Lambert
     - sweep ``photometric_minnaert_mismatch``
   * - Body ephemeris
     - planted ``offset_v`` / ``offset_u``
     - catalog center
     - sweeps disc/limb/blob/ring/star ``offset_fine`` and ``offset_wide``
   * - Ring ephemeris
     - ``orbit_error`` ``delta_a_km`` on the A ring and Encke gap features
     - catalog orbit
     - sweep ``ring_orbit_error``
   * - Spacecraft ephemeris
     - ``spk_error`` parallax shift
     - consistent geometry
     - sweep ``spk_parallax_error``
   * - Differential smear
     - ``optics.smear`` on stars
     - unsmeared prediction
     - sweep ``differential_smear``
   * - Pointing jitter
     - ``optics.psf.jitter``, a Gaussian along one direction or a few pointing steps
     - the commanded pointing, with no spread
     - sweeps ``jitter_limb_mismatch`` and ``jitter_star_steps``
   * - Ring clutter
     - full ring system rendered
     - navigable subset
     - ``ring_system`` scene class
   * - Star clutter
     - ``sky_counts`` ``density_factor``
     - navigable subset
     - sweep ``star_confounder_density``
   * - Star catalog error
     - ``star_catalog_scatter_px``
     - catalog positions
     - sweep ``star_catalog_scatter``
   * - Mutual event
     - overlapping bodies
     - occlusion-aware limb arcs and disc templates
     - ``mutual_event`` scene class
   * - Haze symmetry structure
     - ``atmosphere`` axis tilt, hemispheric and azimuthal falloff, interior
       ramp, cloud blobs
     - a haze mirror-symmetric about the predicted sun axis
     - ``util/titan_truth`` planted-truth campaign
   * - Detector noise
     - full stage 4/5 noise stack
     - not modeled
     - sweeps ``noise_read_noise``, ``noise_read_noise_calib``, and
       ``noise_exposure_calib``
   * - Artifact stress
     - structured loss (``missing_lines`` ``expected_events``)
     - not modeled
     - sweep ``artifact_missing_lines`` and ``artifact_sweep`` scene class

Eight of these sweeps -- ``psf_limb_mismatch``, ``psf_limb_wings``,
``photometric_minnaert_mismatch``, ``spk_parallax_error``, ``differential_smear``,
``jitter_limb_mismatch``, ``jitter_star_steps``, and ``ring_orbit_error`` -- each begin
at a self-consistency floor:
their first swept value plants no mismatch, so its recovery error is the floor
(reproducibility), and the curve measures sensitivity to the mismatch from the second
point on.

A generic haze over a body with a hard limb is not swept. The generic haze's scale
height is 13% of the body's radius, far from the 0.1% of a giant planet's.
Titan is navigated by its own haze model. A giant planet's limb is predicted from the
silhouette of its 1-bar ellipsoid. The altitude of the optical limb above that surface
depends on wavelength and aerosol loading, and the shape table carries it as an estimated
shape uncertainty.

Pointing jitter is swept in two forms that a wider round core cannot make. A Gaussian
track along v, walked from 0 to 3 px rms, raises the limb error from 0.30 to 0.52 px.
Two equally dwelled pointing positions leave every star centered half their
separation from where the navigator predicts it, and the recovered error follows that
half separation to 1.00 px at 2 px; at 4 px the navigator fails. The amplitudes are a
characterization range, not a published pointing-stability figure.

The observer's opening angle above the ring plane is swept on the base scene
``a_ring_low_opening``, a lit A ring scene committed at 2.5 degrees. The sweep walks the
opening angle over 11 values from 0.25 to 5 degrees, four noise draws each, with the ring
thickness left out, so the plane has zero thickness and each frame is drawn at the opening
angle predicted by the navigator. The scene's Sun is fixed by its illumination and phase
angles, so its elevation above the plane follows the observer: 10.25 degrees at an opening
angle of 0.25 degrees, 12.0 degrees at 2.5, and 13.93 degrees at 5. The Sun is above the
plane at every value. Saturn's rings are about 30 m thick, which changes the drawn plane only
within about 0.000006 degrees of edge-on, so the thickness is not the axis needed by this sweep.

Only the ring annulus fit answers on this scene. It is flagged spurious at 0.5 degrees
and below, where the fused result fails. At every larger opening angle it carries the
fused result.

.. figure:: _figures/ring_opening_angle.png
   :width: 100%
   :alt: ring annulus offset error and confidence against the observer opening angle

   The ring annulus fit's error from the planted offset, and its confidence, against the
   observer's opening angle, one point per noise draw. The error axis is logarithmic.

.. list-table:: Ring annulus answer against the observer's opening angle (four draws per value)
   :header-rows: 1
   :widths: 25 25 25 25

   * - Opening angle (degrees)
     - Error (px)
     - Confidence
     - Fused status and tier
   * - 0.25
     - --
     - 0.000
     - failed
   * - 0.5
     - --
     - 0.000
     - failed
   * - 0.75
     - 0.09 to 0.10
     - 0.855
     - success, medium
   * - 1.0
     - 0.19
     - 0.871
     - success, medium
   * - 1.25
     - 0.21 to 0.22
     - 0.885
     - success, medium
   * - 1.5
     - 0.19 to 0.20
     - 0.895
     - success, medium
   * - 2.0
     - 0.13
     - 0.908
     - success, medium
   * - 2.5
     - 0.08
     - 0.915
     - success, medium
   * - 3.0
     - 0.08
     - 0.921
     - success, medium
   * - 4.0
     - 0.12
     - 0.932
     - success, high
   * - 5.0
     - 0.25
     - 0.942
     - success, high

Navigability by the ring annulus changes between 0.5 and 0.75 degrees. At 0.75 degrees
and above the fit lands within 0.25 px of the planted offset. Its confidence rises
from 0.855 to 0.942 as the opening angle grows. The fused result is a success at medium
tier from 0.75 to 3 degrees and at high tier from 4 degrees. At 0.5 degrees and below
the fit is flagged spurious with a confidence of 0 and the fused result fails, which
signals the loss. The samples at 0.5 and 0.75 degrees bound the observed change. The
sweep places it only between those two values.

Calibrated path
---------------

Every sweep above renders raw DN. Three sweeps drive the calibrated path
instead: ``regular_sphere_calib_base`` is the raw base's sphere and planted
offset rendered as a Cassini NAC CALIB product through the full instrument chain
(``instrument_defaults``: shot, read, and readout-dark noise, hot pixels, cosmic
rays, and the calibration residual) in the CL1+GRN filter, at 0.26 s, the median
exposure of the real frames of its target class in its phase window. The exposure sweep runs from 1 s down to 5 ms, the shortest
exposure the camera commands. The camera's shutter exposes each pixel for about 2.7 ms
less than the commanded exposure, so over that range the light falls by a factor of
only about 420. The sweep's base, ``regular_sphere_calib_dim_base``, is the same scene
with a disc 3% as bright, so that the walk reaches the navigability cliff: its disc
peaks near 12,000 e- at 1 s. At a tenth as bright, the limb fit still recovered the
5 ms frame. The dark current and cosmic rays collect
over the whole exposure. The 1 s step therefore carries about 3.8 times the base's,
and it recovers on every noise draw.

.. list-table:: Calibrated sweeps, with the raw twin where there is one
   :header-rows: 1
   :widths: 24 38 38

   * - Sweep
     - Calibrated result
     - Raw twin
   * - Read noise 1-64 DN (``noise_read_noise_calib``)
     - every step recovers; error at most 0.063 px
     - fails at 64 DN; error at most 0.056 px below it
   * - Exposure 1 s to 5 ms (``noise_exposure_calib``)
     - recovers to 30 ms (about 340 e- at the disc's peak), with the disc carrying
       it. At 10 ms (about 90 e-) it fails with every technique flagged spurious, as
       19 of 25 noise draws do. It fails at 5 ms (about 30 e-).
     - none
   * - Disc offset, 23 sub-pixel steps (``disc_offset_fine_calib``)
     - every step recovers; error 0.061 to 0.069 px at every offset
     - every step recovers; error 0.046 to 0.067 px at every offset

The two discs carry comparable charge (about 1,340 DN at the calibrated
disc's peak, 1,800 DN at the raw one's), so the raw sweep's cliff at 64 DN
comes from more than the read noise.

The calibrated disc recovers as closely as the raw one at every offset. Both
renders shade the disc on the grid they render it on, as the navigator's model
does. The calibrated scene renders on a grid four times finer
than the detector's, because its instrument has a point-spread function.
Shading that disc at detector resolution and interpolating it onto the finer
grid would move its light about 0.007 px away from the Sun, and the disc
correlation would carry that shift as a steady error of about 0.015 px at
every offset.

The disc correlation first finds the correlation peak to a whole pixel. It then
refines the offset on the high-pass versions of the image and the template, in a
window that reaches half a pixel to each side of the sub-pixel estimate of a
quadratic fitted to the correlation values around the whole-pixel peak. A planted offset
therefore does not end the refinement at the edge of its window, and the error
of each sweep stays between 0.046 and 0.069 px at every offset. Because the error
is nearly the same at every offset, the sweeps point to a steady bias rather than
the refinement grid, but they record only its size, not its direction, so the
cause is not isolated. The simulated template's pedestal is one candidate, and no
sweep here changes the pedestal to test it.
The figures are one noise draw of each sweep.

Summary
=======

* Seven of the eight feature techniques (disc, blob, high-phase blob, star
  field, limb, ring edge, haze symmetry) plus the camera-roll fit recover their
  planted transform to within a pixel and half a degree on clean simulated
  frames. For the star field, the ring edge, and the roll that is
  the self-consistency floor. The mesh disc measures a shape mismatch instead,
  described below. The ellipsoid disc, full-disc blob, and limb scenes
  shade with the lunar-Lambert law at 30 deg phase, which biases the navigator's
  Lambert template by 0.22 to 0.44 px, and the haze scene deliberately renders a
  limb that isn't the circle the fit assumes.
* The disc, blob, and star field are quantization-free: they recover
  any offset -- whole, near-boundary, or arbitrary fraction -- to within 0.1 px. The blob recovers to 0.002 to 0.009 px on the
  dense sweep. The disc's two offset sweeps carry a steady error of
  0.05 to 0.07 px. The limb holds a ~0.40 px residual on its lunar-Lambert sweep
  body and the ring edge a ~0.17 px median residual, with a phase-dependent spread up to
  0.36 px.
* The star field recovers a dim field to a median 0.0006 px and a bright field, whose
  stars all saturate, to a median 0.0013 px: a star whose core is cut flat at the
  converter limit is located by a fit of its unclipped pixels, with the clipped pixels as
  lower bounds, when that fit succeeds.
* The haze symmetry fit recovers a hazy body to within 1.02 px across both the dense
  sub-pixel sweep and the full navigable range, against a rendered haze limb that
  is deliberately not the circle it fits. Its randomized planted-truth campaign
  (700 scenes over offset, phase, size, noise, clouds, star fields,
  detector artifacts, and five symmetry-breaking structure axes) puts the
  95th percentile of recovery error at
  0.17 px cross-track and 0.82 px along-track on clean scenes.
* The navigator predicts a mesh body as an ellipsoid with its axes along the mesh's, so
  the mesh scenes measure the shape mismatch. The mesh disc scene lands 0.37 to 0.54 px
  off as a success, 0.13 to 0.28 times its reported sigma. The mesh limb scene lands 0.30
  to 0.31 px off, carried by the limb fit and the disc correlation; the blob is read only
  by the shape-lock veto. The mesh crescent lands 19.5 px off, which is mostly the
  night-side pedestal of the body template. Over 13 mesh shapes at an RMS relief of 8.75%
  of the mean radius, on 25 noise draws, no success lands more than 2.2 times its reported
  sigma off when the scene states the relief. When the body definitions state under half
  the relief, seed 10 ends a success 4.48 to 4.50 px off at 0.82 to 0.83 confidence on
  every draw.
* The sweeps show the expected qualitative behavior: navigation degrades to a
  clean failure past the noise cliff, the resolved body recovers across the full
  phase range without a mid-phase accuracy penalty, and the primary technique walks
  from the limb-corroborated disc fuse on a well-resolved body through the disc
  alone and the limb at 20 px to the blob at 12 px and 6 px. The 4 px body, below
  the blob's emission floor, fails cleanly.
* The camera-roll sweep recovers every roll from 0.5 to 2 deg, in both directions,
  to within 0.001 deg. ``StarFieldFromCatalogNav`` reports a roll that it fits below the
  0.75 deg separability floor as unobservable rather than as a confident near-zero value. The blob centroid's
  small-body floor is the 5 px size below which the model emits no ``BODY_BLOB``
  feature, not a limit of the centroid algorithm.
  Navigation is unit-agnostic: a noise-free I/F frame recovers the planted
  offset exactly, as its raw-DN twin does. Under the full instrument chain the
  calibrated sweeps and their raw twins differ at the noise cliff. On the offset
  sweeps both discs carry the same steady error of 0.05 to 0.07 px.
* The confidence column reflects the per-technique formulas calibrated on the
  seed-20260718 campaign: the limb-corroborated fuse reports ~0.99, the disc
  ~0.69-0.84 on a resolved body, and the blob is capped at 0.40 on clean frames.
  The disc coefficients were fitted while the correlation's runner-up peak was
  often the winning peak's own wrapped duplicate. The disc confidences here apply
  those coefficients to the corrected runner-up, so they run about 0.09 above the
  values the campaign fitted, and a refit is pending. The report verifies the
  recovered geometry and the technique selection, while tier behavior on real
  frames is validated against the operator-curated library.

  .. The refit is tracked as issue #942.
