=====================
New Horizons LORRI
=====================

Code map
========

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Piece
     - Where
   * - Obs class
     - :class:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI`,
       registered under the instrument name ``nhlorri``
   * - DataSet class
     - :class:`~spindoctor.dataset.dataset_pds3_newhorizons_lorri.DataSetPDS3NewHorizonsLORRI`,
       registered under ``nhlorri`` with an ``nhlorri_pds3`` alias
   * - Config block
     - ``newhorizons_lorri`` in ``config_215_instruments_nhlorri.yaml``, flat
   * - Sim instrument key
     - ``nhlorri``
   * - Statistics key
     - ``nhlorri``
   * - Log key
     - ``other.obs`` governs the image-scoped ``LOAD IMAGE`` section; there is
       no per-instrument logging key
   * - Host
     - ``host_new_horizons.NewHorizonsLORRI``, from the ``rms-host-new-horizons``
       package

Loading the image
=================

:meth:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI.from_file`
calls ``host_new_horizons.NewHorizonsLORRI.from_file`` with the file that
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.host_file` chooses: the
image's PDS3 label, so that the host reads the label and the FITS file together,
or the image file alone if the image has no label.
:meth:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI.label_files`
gives the label of an image such as ``lor_0299147641_0x630_sci.fit`` as the file beside it
with the same name and the suffix ``.lbl``, as a PDS3 volume of New Horizons LORRI images
places it.
The host gives the data as the FITS file stores them, in DN, and where it can,
attaches its conversion to I/F as a calibration object, which SpinDoctor does
not apply. The
navigation pipeline treats image brightness scale-invariantly --
normalized cross-correlation, an image-derived noise floor, a magnitude limit
for stars -- so no conversion is needed. The one other keyword argument read is
``label``, the label's URL when the caller knows it, and the leading underscore of
``**_kwargs`` marks every other keyword argument as unused.

Beyond the host call it reads the flat ``newhorizons_lorri`` config section
and resolves the extended-FOV margin from the size-keyed table by
``obs.data.shape[0]``. An explicit ``extfov_margin_vu`` argument wins over the
configuration entirely.

A frame can be commanded to send back only some windows of the detector; the FITS file
still holds the full array, with every pixel outside the windows at 0. The header lists
each window in the numbered ``WINX_nnn``, ``WINY_nnn``, ``WINW_nnn``, and ``WINH_nnn``
keywords (first column, first row, width, and height, counted from 0). The first window
of every frame is the 34-pixel housekeeping header in row 0, and a window can lie wholly
off the array. A window of zero height is the encoding of a full-frame read: a frame that
lists one holds data in every pixel, whatever partial windows are listed beside it, and
its label says it is not windowed.
:meth:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI.extfov_window_mask`
gives a sensor mask of the whole array to such a frame, to a frame that has no numbered window
keyword, and to one whose science windows all lie outside the array. Otherwise it unites
the windows on the array, leaving out the housekeeping header's window entry (a science
window that overlaps the header keeps those pixels). The union is the frame's
sensor mask. The image classifier counts missing data only inside that mask, and the
techniques treat the pixels outside it as missing. The single ``WINDOWX``, ``WINDOWY``,
``WINDOWW``, and ``WINDOWH`` keywords hold only the last window, so they are not read.

Label and index dependencies
============================

**Host subfields read.** Beyond what the base class reads for the exposure
times and the image shape, ``spacecraft_clock_start_count`` and
``spacecraft_clock_stop_count``, which
:meth:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI.get_public_metadata`
publishes. The host spells both as the PDS3 label does; from the FITS header
alone, they come from ``SPCSCLK0`` and ``STOPMET``.
A count is ``SECONDS:TICKS``: whole seconds, then the 1/50000-second ticks
past them. ``_sclk_count`` converts it to an exact number of seconds through
:func:`~spindoctor.support.sclk.fractional_count`, with the moduli
``(4294967296, 50000)`` and offsets ``(0, 0)`` that the clock kernel
``new_horizons_2132.tsc`` gives, so ``0031650238:48850`` is
``31650238 + 48850 / 50000``. The two counts mark the start and the end of the
exposure, so ``_published_sclk`` passes ``bracketed=True`` to
:func:`~spindoctor.support.sclk.exposure_counts` and ``midtime_sclk`` is their
exact mean. Where the host does not give such a count, the count is published as
``None``, and so is the mean.

:meth:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI.get_public_metadata`
writes ``filters`` as an empty list: the camera is panchromatic with no filter
wheel, so there is no filter name to record.

**Index columns.** ``_INDEX_COLUMNS`` is ``FILE_SPECIFICATION_NAME``.
``_INDEX_CAMERA_COLUMNS`` is ``('INSTRUMENT_ID',)`` and ``_INDEX_CAMERA_MAP``
is ``{'LORRI': 'LORRI'}`` -- an identity map, present so that the camera an
image is attributed to comes from the same mechanism for every instrument
rather than being special-cased for a single-camera one.

**Filespec parsing.** This archive's names are **lowercase**, and every parser
here matches lowercase deliberately. ``_get_label_filespec_from_index``
requires the index value to end ``_sci.lbl`` or ``_eng.lbl`` and passes it
through unchanged; both the science and the engineering products are navigated.
``_get_image_filespec_from_label_filespec`` swaps ``.lbl`` for ``.fit``, since
the image is FITS rather than a PDS3 raster.

``_get_img_name_from_label_filespec`` requires exactly three levels, a leading
``DATA``, and a 15-character range directory with ``_`` at index 8 -- two
seven-digit request identifiers joined by an underscore. The image name is the
**leading fourteen characters** of the file name, which drops the readout-mode
component and the ``_sci`` / ``_eng`` suffix.

The two parsers fail differently, which is worth knowing when a run reports a
short image count. A suffix ``_get_label_filespec_from_index`` rejects
propagates and stops the run; a structure
``_get_img_name_from_label_filespec`` rejects is caught by the index scan,
logged as an error that gives the index file and the filespec, and drops that row
alone.

``_img_name_valid`` uppercases before testing, so a name given on the command
line may be in either case; it requires exactly fourteen characters starting
``LOR_`` followed by ten digits. ``_extract_img_number`` is those ten digits.

**Monotonicity.** ``_IMG_NUM_MONOTONIC_ACROSS_VOLUMES`` is left at its
``True`` default, so a ``--last-image-num`` scan stops after the first volume
entirely past the range.

Configuration block
===================

One flat section. There is one camera, so nothing is nested and the
observation reads ``config.camera_block('newhorizons_lorri')``.

Nothing departs from the common raw-DN schema. ``extfov_margin_vu`` is a
size-keyed table.

**This block uses the** ``_sources`` **convention.** It carries a ``_sources``
sub-block mirroring the shape of ``noise``, ``image_quality_thresholds`` and
``mag_offset``, with one string per value saying where that value came from and
whether it is measured or still to be measured. The configuration loader drops
every key beginning with ``_`` as it reads each file (see
:ref:`config-merge`), so the block has no runtime effect at all; it exists so a
reviewer can trace a number's provenance and so a calibration pass has a
checklist.

Placeholder values, carrying inline ``# PLACEHOLDER`` markers: ``blank_max_dn``,
``noisy_threshold_dn``, and the ``mag_offset_table`` entry.

Photometric and PSF calibration
===============================

**Limiting magnitude.** Photometric, from the camera block's ``star_photometry``
(see :ref:`config-camera-blocks`), whose rate counts electrons. The camera has no
filter, so the block has no ``filter_mag_offset``. It has one gain state, but its
binning mode changes the electrons per DN, the noise of a pixel, and the width of a
star in pixels, so the gain table and both mode tables are keyed by the mode, ``1X1``
or ``4X4``. The mode follows from the row count, as the image host reads it: 1024 rows
is ``1X1`` and 256 rows is ``4X4``, and any other row count is refused. A star of
Johnson V magnitude ``V`` and color ``B-V`` has the camera magnitude
``m = V + c (B-V)``, where ``c`` is the block's ``color_term`` (-0.57), and puts

.. math::

    \mathrm{DN} = \frac{R \cdot 10^{-0.4\,m} \cdot t_{\mathrm{exp}}}{g}

in the image, where ``R`` is ``flux_per_s_vmag0`` (4.883e8 electrons per second for a
star of V = 0 and B-V = 0) and ``g`` is the mode's ``gain`` entry, in electrons per DN.
The dimmest visible star puts the mode's ``min_detectable_dn`` in the image, and the
limit is that star's camera magnitude plus ``search_depth_mag`` (1.0). At 1 s the
limit is camera magnitude 14.3 unbinned and 15.1 binned. A star of the Sun's color
(B-V 0.65) reaches it at a V 0.37 mag fainter, and a red star of B-V 1.5 at a V 0.86
mag fainter. A frame is refused when the tables leave out its mode, and
the message gives the key path (``instruments.newhorizons_lorri.star_photometry...``). A frame whose
exposure is not positive gets a limit of ``-inf``.

The rate, the detection thresholds, and the star widths were measured in 2026 on star
fields of the cruise and the Pluto approach, read through the navigator's own reader,
against the catalog stars' Johnson V magnitudes (see
:doc:`/dev_guide/dev_guide_navigation_models_star`).
Each frame's pointing was found from the stars alone, by a vote over star and peak
pairs refined to a translation and a rotation, and a frame was kept when three or more
stars, each on its own image peak, agreed within 1 px and the chance of such a cluster
anywhere in the search window (100 px unbinned, 40 px binned) was below one in a
thousand. That kept 342 of 468 measured frames, and one frame in three was held out of
the fit. Frames shorter than 50 ms were left out: the camera has no shutter, so the
frame transfer adds light to a short exposure.

- The rate and the color term are fitted together on the 3,949 stars with a measured
  color: 2.325e7 DN per second for a star of V = 0 and B-V = 0 unbinned (+-0.02 mag),
  times 21.0 electrons per DN, and a color term of -0.571 +- 0.009. A star of the
  default class, G0 (B-V 0.59), gets 3.17e7 DN per second, and the zero point of Weaver
  et al. (2020) gives 3.2e7.
- The camera has no filter, and its band reaches far into the red, so a redder star
  reads brighter than its V. Without the color term the stars scatter by 0.33 mag about
  the fit and rise 0.42 mag for each magnitude of B-V. With it they scatter by 0.27 mag
  and rise 0.02 mag. The fields lie near the galactic center, and their stars reach a
  B-V of 3.6.
- The remaining scatter comes mostly from the stars whose V and B-V come from APASS:
  between V 12 and 13 they scatter by 0.25 mag about the fit, against 0.15 mag for the
  stars whose V and color come from 2MASS. Fitted on the UCAC4 aperture magnitude
  instead, the same APASS stars scatter by 0.05 mag.
- The electrons per DN are those of Weaver et al. (2020), 21.0 unbinned and 19.4
  binned. The stars measure the binned to unbinned DN ratio at 1.110, against the
  1.082 these give.
- ``min_detectable_dn`` is where a detection-probability curve, fitted to every
  clean star of the mode, reaches 80% of the way from its floor to its plateau:
  115 +- 13 DN unbinned and 60 +- 3 DN binned.

On the held-out frames, the second-faintest star detected lies a median 0.02 mag inside the
predicted dimmest visible star.

``star_min_usable_vmag`` is 0.0: no bright-end cutoff, and saturated stars are
handled downstream.

**PSF.** The navigator's star sigma is ``star_photometry.psf_sigma`` for the frame's mode,
in that frame's own pixels. Unbinned it is 0.9 px, the median of 311 stars on 45 frames
(16th to 84th percentile 0.82 to 0.97); the FWHMs of Weaver et al. (2020), 2.04 by 2.70
px, are sigmas of 0.87 by 1.15. Binned it is 0.45 px, from the 5 to 10 s frames a
navigation run sees; sub-second star calibrations give 0.28, since pointing jitter widens
a long exposure. The camera block's own ``star_psf_sigma`` holds the unbinned value for
the simulator, which reads it there in unbinned pixels and takes a quarter of it, 0.225
px, on a simulated binned frame, so the simulator and the navigator agree only on unbinned
frames. ``star_psf_sizes`` is a single ``100: [7, 7]``, so every star gets a 7x7 cutout
regardless of magnitude. The simulator's kernel for this instrument is elliptical, and it
is a separate parameter from the navigator's star sigma, with a separate purpose.

**Magnitude offsets.** ``fallback_combo`` is ``'1'`` -- the single panchromatic
filter slot, encoded as the digit one -- and the table carries one entry with a
default of 0.0. Both are placeholders.

**Star limit.** The camera block's ``noise`` sets no read noise or zero point. A
simulated frame of the camera takes its star limit from the star photometry, as a real
frame does, so the zero point there is 4.883e8 e- per second for a star of B-V = 0. The
simulator draws its stars at its own zero point, measured for a star of B-V 0.65 at
7.0e8 e- per second (see the simulator model below), and that value is not an input to
the limit.

**Recalibrating.** The measurement tools are in ``util/star_photometry``; its LORRI
frame selection and the fit are described in its module docstrings. Rerun the fit on
new star fields and update the camera block's ``star_photometry`` values and their
comments together.

Frames, attitude, and rotation fitting
======================================

**Camera frame.** ``NH_LORRI``.

**CK object and clock.** -98000, the spacecraft, whose time tags are encoded
against spacecraft clock -98. Note that the corrected object is the spacecraft
itself rather than a platform: this instrument is body-mounted and the
spacecraft turns to point it.

**The oops-from-SPICE flip.** ``R = diag(+1, -1, -1)``, applied by the
``rms-host-new-horizons`` host, because the SPICE boresight is -Z where
the oops convention wants +Z. The correction is built in the oops observation
frame and must be conjugated through ``R`` before it is composed onto a
``pxform``-derived matrix. ``R`` is measured at runtime as
``C_oops . cmatrix_original^T``, checked against this constant, and checked
again for being the same at the exposure start and stop.

**Frame evaluation.** The observation frame is evaluated, not frozen: a
``pxform`` at the exposure midtime reproduces what the host built.

**Per-spacecraft variation.** None. One spacecraft, one camera, one CK object
and one clock.

**Rotation fitting.** ``fit_camera_rotation`` is ``false``, with
``max_rotation_deg: 5.0`` carried but unused. That is the measured setting: the
twist is large but static, at +0.191 degrees with a corner scatter of only
0.027 pixels, so a fixed frame-kernel correction is the right instrument for it
and a per-frame fit would be finding one number over and over. Because rotation
fitting is off, every image of this instrument is eligible for a corrected
C-kernel.

C-kernel specifics
==================

**Baseline structure.** Ordinary time-varying type-3 kernels for object -98000,
and a corrected segment composes a body-fixed ``delta`` onto the baseline's own
attitude at each record epoch.

**Angular-velocity census.** All 4346 -98000 segments in the local baselines
carry angular velocity, so the refusal for a baseline that supplies pointing
without a rate is unreachable for this mission against those holdings.

**Kernel-name class rules.** ``_NEW_HORIZONS_NAME_RULES`` in
:mod:`spindoctor.cli.ck.index` carries two patterns matched in full against the
lowercased basename:

.. code-block:: text

   nh_.+_recon\.bc     -> RECONSTRUCTED
   nh_.+_pred\.bc      -> PREDICTED

Only the pair of kernels that exist in both forms declares a class. Every other
name in the holdings -- the merged pointing files and the hazard-search kernels
-- is left ``UNCLASSIFIED`` rather than guessed at from a prefix that says which
product a kernel is and not how its pointing was made. The tie-break among
reproducing candidates prefers reconstructed over predicted, then the
lexicographically greatest basename, then the greatest path.

**The phantom object.** This mission's merged pointing files describe an object
**-1** beside -98000, and no furnished kernel defines a spacecraft clock for
it. The index reports coverage in TDB, which needs that clock, so -1 is
recorded as unreadable and offers no coverage rather than stopping the scan.
Refusing there would make the whole mission unindexable for the sake of an
object no image ever asks about. The driver warns once in its run log, listing
the skipped objects, so a kernel set genuinely missing a clock still says so;
an image that actually corrected such an object is refused with the missing
clock named.

**Deviations in segment construction.** None. The object is not in
:data:`~spindoctor.spice_ids.FROZEN_ATTITUDE_CK_IDS`, so it takes the standard
time-varying path: records at start, midtime and stop plus a 1 s cadence past
10 s, the baseline's angular-velocity vectors copied bit-identically, and
``avflag = 1``.

**Rigid-rotation residual.** An exact rigid rotation is not exactly a uniform
tangent-plane shift, and the difference is measured over a 17x17 grid across
the full frame, worst case over eight offset directions, at 50 pixels of total
boresight displacement: 1.62e-8 rad, which is 8.15e-4 tangent-plane pixels and
1.23e-3 pixels in pixel space. It is linear in the offset, so quoting it
without the offset it was measured at means nothing.

**Reproduction path.** ``cspyce.pxform('J2000', 'NH_LORRI', midtime_et)``
against each furnished candidate, accepted at 1e-9 radians.

Simulator model
===============

**Instrument key.** ``nhlorri``, resolving to the flat ``newhorizons_lorri``
block. The ``nhlorri`` entry in
``src/spindoctor/sim/instruments/configs/nhlorri.yaml`` holds the values below.

**PSF kernel.** ``{sigma_v: 1.13, sigma_u: 0.87, w: 0.648, wing: {form: power_law,
index: 3.06, r_inner: 1.06, r_outer: 16}}``, truncated at 16 pixels. The core is
elliptical, at the published in-flight widths for unbinned frames, and the wing is the
power law measured on the camera's stars (below). The cohort's two star frames for this
instrument are binned four by four -- their measured binned-pixel encircled-energy radius
at 50% is 0.54 pixels -- and cannot constrain an unbinned kernel, so a per-readout-mode
kernel is future work rather than a refinement of this one.

**PSF wing measurement.** ``util/star_photometry/newhorizons_lorri_star_psf.py`` measures
the wing on the camera's real stars, in the full-resolution mode, whose pixels are the
kernel's own. The binned mode is not measured: a binned pixel holds 16 native ones, so its
rings at 2 to 32 pixels lie at 8 to 128 native pixels, past the kernel's 16 pixel window, and
a star's core is narrower than its pixel. The program takes the frames of the
calibrated volumes' supplemental index, 1349 in the full-resolution mode, with the frame
measurement of the star-limit program, and leaves out a frame by the shared rules. Of the
1349, 745 are centered within 5 degrees of the galactic plane, 420 have a refused pointing
fix, 27 have elongated stars, 9 reached the catalog query's star budget, and 1 has a loose
fix. Of the 147 that remain, 20 hold a star passing the cuts and are used.

The stars are the weak part of this sample. The 147 frames hold 7128 stars that are
unblended, unsaturated, and unsmeared, but their flux signal-to-noise ratio within 8 pixels
has a median of 0.3. Of them, 192 reach 5, 52 reach 10, 9 reach 30, and 2 reach 100, the
cut of the Cassini narrow angle camera. A cut at 100 leaves one star, so the program's cut
is 5. The other cuts are the Cassini narrow angle camera's (smear under 0.5 pixels, a peak
under 60% of saturation, no catalog neighbor within 24 pixels that is not 6 magnitudes
fainter, and none from 24 to 46 pixels that is within 1 magnitude), and the sample is too
small to test them by class. With them, 35 stars on 20 frames stack. Stacked by signal-to-noise
class (with the isolation and peak cuts, the rings in units of 1e-6 of the light within
4 pixels, with the bootstrap error), the rings fall with the class:

.. list-table::
   :header-rows: 1

   * - Class
     - Stars (frames)
     - Ring at 4.5 px
     - Ring at 5.5 px
     - Ring at 7 px
   * - 5 to 10
     - 24 (17)
     - 900 +- 436
     - 1426 +- 303
     - 771 +- 217
   * - 10 to 20
     - 6 (4)
     - 872 +- 337
     - 399 +- 384
     - 475 +- 195
   * - 20 to 30
     - 4 (4)
     - 502 +- 256
     - 416 +- 102
     - 227 +- 120

A star selected on its flux within 8 pixels is selected on noise in the same pixels that make
up the inner rings, so a faint star's rings are biased high. The fall with class is the
direction of that bias, though the classes are small. The wing's level therefore rests on
stars too faint to fix it.

In the stack of all 35 stars the light within 8 pixels is 1.059 +- 0.014 times the light
within 4 pixels, and the light within 24 pixels is 1.098 +- 0.104 times it. Its rings, with their bootstrap errors, are
8690 +- 598, 2243 +- 176, 842 +- 132, 445 +- 125, 228 +- 107, 108 +- 91, 60 +- 73, 19 +- 69,
20 +- 65, 5 +- 59, and 6 +- 25 (1e-6 of the light within 4 pixels) at 2.5, 3.5, 4.5, 5.5, 7,
9, 11, 14.1, 18.1, 22.1, and 28.2 pixels. The ring at 7 pixels is 2.1 sigma from zero, and
every ring beyond it is within 1.2 sigma. The slope of the stacked rings is 3.22 +- 0.47.
Two kernel forms, a Moffat and a power law, each with a half-width of 32 pixels, are fitted
to the stack, first with the core free (at the entry's ratio of sigma_v to sigma_u) and then with the core held at
the published in-flight widths, sigma_v 1.13 and sigma_u 0.87 (Weaver et al. 2020), which
rest on far more and brighter stars than these 35:

.. list-table::
   :header-rows: 1

   * - Fit
     - Parameters
     - Chi-square per point
   * - Moffat, core free
     - sigma_v 1.031, sigma_u 0.794, w 0.399, r0 1.598, n 3.516
     - 0.086
   * - Moffat, core held
     - w 0.161 +- 0.018, r0 7.4 +- 4.4, n 8.0 +- 6.6
     - 0.55
   * - Power law, core free
     - sigma_v 1.115, sigma_u 0.859, w 0.652, index 3.079, r_inner 1.074, r_outer 22.98
     - 0.093
   * - Power law, core held
     - w 0.648, index 3.061, r_inner 1.056, r_outer 22.90
     - 0.094

The errors are formal, scaled by the reduced chi-square. With the core free, the Moffat
errors are 0.019, 0.094, 0.551, and 0.318 on sigma, w, r0, and n, and the power-law errors
are 0.028, 0.055, 0.115, 0.045, and 8.7 on sigma, w, index, r_inner, and r_outer. With the
core held, the power-law errors are 0.052, 0.109, 0.029, and 16.5 on w, index, r_inner,
and r_outer. The Moffat's n lies near its fit bound of 8, and its r0 and n are degenerate,
so the fit fixes the wing's level and fall-off and not the two separately. Against the
stack's rings (1e-6 of the light within 4 pixels), the held Moffat gives 9350, 1988, 859,
515, 237, 82, 29, 8, 1.4, 0.3, and 0.1 at the eleven radii. These lie within 1.5 times the
stack's errors at every radius, and under the stack's central values beyond 14 pixels.

With the core free, the two forms differ by 0.007 in chi-square, and the stack's errors
beyond 9 pixels are as large as the wing, so the free fits leave the form open. With the core
held at the published widths, the stars favor the power law: its w, index, and r_inner are
well determined, and its chi-square is 0.094 per point, while the Moffat runs to its index bound
and fits at 0.55, six times worse. The camera's entry takes the held power-law wing, with w
0.648, index 3.06, r_inner 1.06, and r_outer 16 pixels. The fitted r_outer is 23 +- 16
pixels, beyond the kernel's 16 pixel truncation, which cuts the wing first; the schema
refuses an r_outer past the truncation, so the entry states 16. The selection by flux within
8 pixels raises a faint star's rings, and the 20 to 30 class lies under the 5 to 10 class, so
the adopted level is an upper estimate. On the two 4x4 star frames of the cohort, the realism
match measures an EE80 of 0.91 binned pixels on the rendered stars and 1.05 on the real ones,
by the same extraction on both sides. The program's ``fit`` command with its
``--hold-core`` option reproduces the fit and the committed outputs, in
``util/star_photometry/newhorizons_lorri_psf/``: the summary, a plot, every frame with the
reason it was left out, and every star on an accepted frame that was used or has a
signal-to-noise ratio of 5 or more, with its reason.

**Star zero point.** ``star_flux.e_per_s_vmag0`` is 7.0e8, the electrons a star of
V = 0 deposits each second. It was measured on sci frames from the volumes
NHLALO_2001, NHJULO_2001, NHPCLO_2001, and NHPELO_2001, the library's two binned
frames among them, with each frame collecting light for its exposure plus the
camera's extra 0.63 ms. Each frame's pointing was refitted to its own brightest
stars, and the light of every catalog star was summed within 5 pixels of where the
star falls (3 pixels on a binned frame), less the sky around it. That sum was scaled
by the measured ratio of the light within twice the radius, 1.064 unbinned and 1.024
binned. Field stars of V 10 to 14, with their V and B-V from APASS, give these rates
for a star of B-V 0.65:

* Unbinned, at 21 e-/DN, 6.8e8 from 173 stars on 27 frames of 0.05 to 0.97 s. The
  stars scatter by 0.11 mag about that rate, and the frames by 0.05 mag.
* Binned four by four, at 19.4 e-/DN, 7.2e8 from 444 stars on 65 frames of 0.03 to
  10 s. The stars scatter by 0.18 mag, and the frames by 0.11 mag.

The zero point lies within 0.03 mag of both rates. Redder stars read brighter, by
0.10 mag for each magnitude of B-V on unbinned frames and 0.23 mag on binned ones,
and the simulator draws every star at the one zero point.

**Pivot wavelength.** ``effective_wavelength_nm`` states one value, ``CLEAR: 607.6``, for
the camera's one passband, used by the simulator to choose and weight a body's measured
Minnaert curves by wavelength (see :ref:`the simulator guide <sim-minnaert-curves>`).
It is the LORRI pivot wavelength, 607.6 nm, at which Cheng et al. 2008 (Space Sci. Rev.
140, 189) report spectral radiance. Equation 3 on page 27 of
``document/lorri_ssr.pdf`` (volume NHLALO_1001) gives the response to the average Pluto
spectrum in (DN/s/pixel) per (W/cm\ :sup:`2`/sr/nm) "at the LORRI pivot wavelength
(Horne, 2004), which is 607.6 nm". The label of ``calib/lorri_responsivity.tab`` gives
the same value for "the NH calibration". The instrument catalog, ``catalog/lorri.cat``,
states only the range of the passband, 350 to 850 nm, and no volume file gives a center
or an effective wavelength. A pivot wavelength is a reference for converting a spectral
radiance, so the value stands for the passband and is not a weighted mean. It lies nearest
the 633.8 nm curve of Saturn's row in the albedo table.

**Distortion residuals.**
``{k1: 8.13e-04, k2: -1.10e-03, nonradial_rms_px: 0.0}``, measured by the
star-field distortion analysis. The radial term is a mid-field hump close to
the measurement floor; this camera's significant geometric signature is the
twist, not the distortion.

**Artifact-mode availability.** The instrument entry's ``artifact_modes.offered``
lists its modes, and the simulator guide's mode tables
(:ref:`sim-telemetry-modes` and :ref:`sim-detector-modes`) give each mode's
cameras. Its detector model is ``ccd``. The entry lists ``frame_transfer_smear``,
``banding``, and ``bias_structure`` under ``artifact_modes.instrument_defaults``, so
``instrument_defaults`` turns them on: the smear at its measured transfer times
(below), and the banding as the camera's two published patterns. The first is a
random horizontal striping of at most 1 DN that moves from frame to frame (Weaver et
al. 2020): each row takes its own offset, drawn evenly from within 21 e- of zero.
The second is vertical banding near the low column numbers, which Cheng et al.
(2008) trace to an oscillation of the amplifier and put at about 0.8 DN from peak to
trough. It is drawn as a damped wave that starts at the first column and is the same
in every frame. Its period of 103 native columns and its decay to 1/e over 71 are read
from the bias frame Weaver et al. show, so both are estimates. A binned frame
column takes the mean of the wave over the native columns it holds. The entry's
shape defaults give ``embedded_header`` a 34-pixel header, the binary housekeeping at the
start of row 0 of every image.

**Frame transfer and integration time.** Both were measured on raw frames. In a raw
frame, each row above or below a bright source carries a share of its column's
charge, the frame-transfer smear. That share is a fixed transfer time spread over
1,024 rows and divided by the time the frame collects light. The fit uses 14
unsaturated full-resolution frames of Io, Europa, Ganymede, and Callisto, taken at 3
to 16 ms, whose smear is 34 to 510 DN in each row. It gives a mean transfer time of
11.66 ms and 0.63 ms of collected light beyond the commanded exposure, with
residuals of at most 0.09 ms. Leaving out any one frame moves the extra time between
0.61 and 0.64 ms. The entry states the extra time as ``extra_integration_sec``.

Four Charon frames taken at 100 and 150 ms carry only 2 to 5 DN of smear in each
row, so a sky error of 0.1 DN moves them by 2% to 5%. They read 1% to 3% above the
fit. Fitting them too gives an extra time of 0.70 ms and a transfer time of 11.83 ms,
so the extra time lies between 0.6 and 0.7 ms.

Three pairs of Europa frames taken at 5 and 10 ms show the same smear in DN, within
0.4%, while the exposure doubles. So the transfer time stays fixed, and the extra
time is light the frame collects. The 10 ms frames, measured on their unsaturated
edge columns and left out of the fit, match it within 0.2%. The pipeline's desmear
times for short exposures show the same effect: the SOC-to-Instrument Pipeline ICD
gives 7.1, 8.75, 9.65, and 10.5 ms at 1, 2, 3, and 6 ms, and the fit gives 7.16,
8.87, 9.64, and 10.55 ms. The ICD's 10.7 ms for nominal exposures is below the
11.6 ms that the fit gives at 100 ms, and the reason is not known.

The rows above a source, toward line 0, carry the larger share. On the 14 frames it
is 1.090 to 1.093 times the share of the rows below, and on the four Charon frames
1.088 to 1.096. Cheng et al. (2008) give the two transfers as 1.044 and 0.956 of
their mean, a ratio of 1.092, which splits the mean into 12.17 ms above the source
and 11.15 ms below it. The simulator draws ``t_transfer_sec`` above the source, so
the entry gives it the larger time, although Cheng et al. attribute the larger time
to the scrub. A simulated 5 ms frame of a bright disc carries 2.106e-3 of its
column's charge in each row above the disc and 1.936e-3 in each row below it. The
real frame lor_0034849319 carries 2.115e-3 and 1.937e-3.

The entry states an explicit **exclusion reason** for three modes:

* ``hot_pixels`` -- "explicitly disabled for LORRI, which has none".
* ``shutter_shading`` -- "not offered for LORRI, a frame-transfer camera with no
  shutter".
* ``bloom`` -- "explicitly disabled for LORRI, an antiblooming CCD with no
  column bloom". A saturated LORRI source therefore never bleeds along its column,
  also under ``instrument_defaults``; its ``serial_tail`` mode draws the
  undershoot along the line instead.

Those are physical statements rather than gaps in coverage, which is why they
are recorded as reasons rather than as absences from the list. A
scene that asks for one of these modes on this instrument is refused with the reason
quoted back.

**Cosmic rays.** The catalog rate, 1.24e-6 events per native pixel per second with
a smallest deposit of 3880 electrons (200 DN at the 4x4 gain), is a lower bound from
the cohort's two 4x4-binned star frames. Each frame holds events above 200 DN that
lie away from the catalog stars and do not recur in the other frame 6 s later: 4 in
one and 9 in the other. The Poisson uncertainty of the 13 is 3.6 events (28%), and
events fainter than 200 DN are not counted. A star-free frame would let the count
reach below the 200 DN threshold.

**Realism-match status.** Unverified for the unbinned readout mode, which is
what the kernel describes. The binned frames the cohort holds are measured but
cannot check it.

**Body statistics.** The cohort's LORRI frames are raw DN, and the photometric-law
study reads only frames calibrated to I/F (see :ref:`sim-realism-law-study`), so their
moons do not enter it. For this camera the body statistics (the limb peak, the rise
width, the disc profile, and the law) are unchecked.

.. _nhlorri-jupiter-curve:

**Jupiter's Minnaert curve.** Jupiter's row in the albedo table carries one curve measured
on LORRI frames (see :ref:`the configuration guide <config-body-jupiter-curves>`). Its
wavelength is 607.62 nm, the pivot wavelength in the FITS header of each product. The
camera's configured wavelength, 607.6 nm, lies between this curve and the Voyager
``GREEN`` curve at 585 nm. A LORRI scene of Jupiter therefore takes 0.999 of this curve
and 0.001 of the ``GREEN`` curve. The curve is a constant, with an exponent ``k`` of 0.95
and a coefficient ``K`` of 0.853. It holds 5 frames of the whole disc, at 9.41 to 9.83
degrees of phase. A frame's phase is the mean over the pixels kept by its fit. In every
measured frame that meets the frame limits, the frame's phase differs from the summary
table's phase at the planet's center by less than 0.6 degrees. The curve's published
measured range is 9.40 to 9.84 degrees. That range does not overlap any other curve of
Jupiter's, so the curve stays out of Jupiter's phase profile. Outside the range, the curve
follows the profile, scaled to the curve's value (see :ref:`the simulator guide
<sim-minnaert-curves>`). The profile covers 12.47 to 149.22 degrees, so between 9.84 and
12.47 degrees, and below 9.40 degrees, the coefficient holds 0.853 and the scene issues
the phase warning. The ``GREEN`` curve's measured range and the profile both start at
12.47 degrees, and below 12.47 degrees that curve issues the phase warning. A scene at a
phase inside this curve's measured range therefore warns as well.

The frames are the level 2 products of the Jupiter encounter volume, in calibrated DN.
Each is converted to I/F by the formula of the New Horizons SOC Instrument Interface
Control Document in the volume (05310-SOCINST-01, March 2017, page 45):
``I/F = pi r**2 DN / (t RJUPITER F)``. Here ``t`` is the exposure in seconds, ``r`` is
Jupiter's distance from the Sun in AU, ``F`` is the solar flux at 1 AU at the pivot
wavelength (176 erg/cm²/s/Å, from the same page), and ``RJUPITER`` is the FITS header's
conversion from DN/s per pixel to the radiance of a target with a spectrum like Jupiter's.
The Interface Control Document says that the header's photometry keywords ``RSOLAR``,
``RCHARON``, ``RJUPITER``, and ``RPHOLUS`` convert count rates into radiance at the pivot
wavelength for a target with a solar-like, Charon-like, Jupiter-like, or Pholus-like
spectrum. The image host attaches the conversion by ``RSOLAR`` to each observation as its
I/F calibration, so the measurement multiplies that I/F by ``RSOLAR / RJUPITER``, both
read from the frame's header. For the frames of the curve ``RSOLAR`` is 266,400 and
``RJUPITER`` 234,700 (DN/s/pixel)/(erg/cm²/s/Å/sr), a factor of 1.135.

.. The image host's I/F calibration by RSOLAR is SETI/rms-host-new-horizons issue 29.

The product's quality map flags each pixel saturated in the level 1 data. The measurement
masks those pixels, grown by one pixel, and the pixels flagged by the map as calibration
defects. None of the 5 frames of the curve has a saturated pixel on the disc. The map also
flags each pixel missing from the level 1 data. The measurement moves the image by the
limb shift and interpolates each moved pixel from its neighbors. A missing neighbor would
change the moved pixel's value, so the measurement leaves out every moved pixel
interpolated from a missing pixel. Both passes of the limb fit also leave out the samples
of their brightness profiles that draw on a missing pixel. In these frames the missing
pixels are the 34 pixels of the housekeeping header, at the start of the first row.

The frame selection reads the Jupiter summary table, and 97 of its frames meet the
geometry rules. They fall in three groups of phase:

- 79 frames from 2.9 to 9.8 degrees, 70 of the whole disc and 9 of part of it;
- 3 crescent frames at 151.3 degrees;
- 15 crescent frames at 158.2 to 158.9 degrees. Ten have a disc of 400 to 4,000 px in
  radius and a lit pixel at an incidence below 75 degrees. The other 5 meet only the
  looser limits of a radius of 150 px or more and an incidence below 80 degrees.

Each group lies in a single phase bin. The first 5 frames measured near 9 degrees all meet
the frame limits. The 13 crescent frames measured do not fill a bin with 3 frames that
meet the limits, and 12 of them failed the limb fit. The fit reads only the lit limb, and
skips each point within 12 pixels of a saturated pixel or a moon. In 11 of the 12 frames,
every point of the lit limb away from the frame's edge lies within 12 pixels of a
saturated pixel. In the twelfth, each such point lies that close to a saturated pixel or a
moon.

Image library and test coverage
===============================

**Cohort.** Two sidecars, both under ``star_dominated``, and both binned four
by four, which is why the navigator's limiting magnitude and both PSFs above are
derivations rather than measurements. The star zero point was measured on a wider
set of frames, described with the simulator's value.

**Integration tests.** The per-image regression suite
(``tests/integration/test_autonomous_nav.py``) and the structural-invariants
test (``test_image_library.py``) run on those sidecars.
``tests/integration/test_cmatrix_frames.py`` measures the oops-from-SPICE flip
on a real frame of this instrument and checks it against ``diag(+1, -1, -1)``.
``tests/integration/test_ck_round_trip.py`` includes a frame of this instrument
in its round-trip cohort: it is navigated, its corrected kernel is written, and
it is re-navigated in a fresh process with that kernel furnished.

**Simulator guard scenes.** The ``full_frame_cameras`` scene class (see
:ref:`sim-full-frame-cameras`) holds two scenes of this instrument, each at the
full 1024 px frame with the measured twist of +0.19 degrees. The image library's
frames of this camera are only about a pixel off, so the scenes' 32 px offset
instead reaches half the camera's search window.

- ``nhlorri_star_field``: 18 stars of V 10.5 to 13.0 at 5 s. The navigator
  measures all 18. The twist moves their mean position by about 0.4 px, because
  a translation follows the turned stars it measures, and the answer lands 0.41
  to 0.42 px off over 24 draws. Without the twist it lands 0.02 px off.
- ``nhlorri_star_field_short_exposure``: the same field at 1 s. The navigator
  measures all 18, and the twist moves their mean position by about 0.4 px. The
  answer lands 0.41 to 0.43 px off over 24 draws, and 0.01 px off without the
  twist.

**Mixed-defect guard scene.** ``nhlorri_moon_raw`` in the ``mixed_defects`` scene class
(see :ref:`sim-mixed-defects`) is a raw unbinned frame of a moon 197 px across, following
a real Jupiter-flyby frame taken at 5 ms. It carries the camera's chain, including the
frame-transfer smear, plus the housekeeping header at the start of row 0, the fixed
pattern, and radiation hits. Simulated brightness has no shared scale with real frames, so
the scene runs 85 ms, and its body is set as bright as the real one: the brightest 1% of
the disc reads what the real frame's does. The middle of the disc reads 15% more than the
real one's, because the real Europa brightens toward its sunlit limb more than the
lunar-Lambert law does. The rate of radiation hits is scaled down by the exposure's factor, and
about 16 hits land in the frame. The scene sets its own smear times, so that each row
above and below the disc carries the share of its column's charge that the real frame
shows: 2.115e-3 above and 1.937e-3 below. With the camera's extra 0.63 ms the frame
collects light for 85.63 ms, and the times that give those shares are 0.1855 s above the
disc and 0.1698 s below it. The simulated rows carry 2.113e-3 and 1.934e-3. The extra time
stays 0.63 ms rather than growing with the exposure, since it belongs to the camera. The
simulated header holds values up to 255, where the real one reaches 4,038 DN.

The fused answer lands 0.55 px off over 24 draws, at medium confidence, from the disc
correlation and the limb fit together, toward the Sun, where the navigator's Lambert
template meets the lunar-Lambert surface (see :ref:`sim-photometric-laws`). The disc
correlation lands 0.64 to 0.65 px off without flagging its answer, and the limb fit 0.29
to 0.30 px off. On a Lambert surface the disc correlation landed 0.18 to 0.19 px off, with
the smear or without it, and 0.004 to 0.022 px off without the twist. The blob technique
lands 7.3 to 7.6 px off without flagging it, pulled by the smear columns. On a Lambert
surface it landed 6.8 to 7.1 px off, and 0.16 to 0.19 px off without the smear. The simulated
smear is a step at each column's centroid, where the real smear builds up across the disc,
so part of that pull may be the simulator's. The fixed pattern and the radiation hits are
realistic, and each moves the fused answer by at most 0.01 px, so the scene shows that the
navigator is unaffected by them. The simulated header also moves it by at most 0.01 px,
but its values reach only 255 DN where the real header reaches 4,038 DN, so the scene
shows only that the navigator ignores this approximation of the header.

**Unit tests.** ``tests/spindoctor/inst/test_inst_newhorizons_lorri.py`` pins
the star limit of each binning mode at 1 s, 2.5 mag per factor of ten in exposure,
``-inf`` for a non-positive exposure, the refusal of a row count other than 1024 or
256, and each mode's star sigma. It also pins the published clock counts:
fractional seconds, a midtime count that is the float nearest their exact mean, and,
on a real image, the counts of the PDS3 label beside it.

PDS4 hooks
==========

Not supported. The dataset leaves ``PDS4_CONFIG_KEY`` as None, so
``sd_create_bundle`` refuses it before it runs a pass, and the loader refuses a ``pds4``
entry written for it. Every PDS4 hook raises ``NotImplementedError``.

To make bundles here:

* add a template directory;
* set ``PDS4_CONFIG_KEY``, and add a ``pds4`` entry under that key;
* implement ``pds4_bundle_template_dir``, ``pds4_bundle_name``, ``pds4_bundle_version``,
  ``pds4_information_model_version``, and ``pds4_schemas``, which read the entry;
* implement ``pds4_required_templates``, which names the templates and files each
  pass takes from the template directory, and ``pds4_user_guide_file_name``, which
  names the bundle's user guide in it; and
* implement ``pds4_bundle_path_for_image``, ``pds4_path_stub``,
  ``pds4_lid_part_to_image_name``, the four LID and LIDVID builders, and
  ``pds4_template_variables``.

Backplanes, mosaics, and statistics
===================================

**Backplanes.** Nothing instrument-specific. The stage reads the recorded
C-matrix through the shared pointing ladder, and since rotation fitting is off
for this instrument, its records carry a usable C-matrix and take the matrix
path rather than the offset fallback.

**Mosaics.** Nothing instrument-specific.

**Statistics.** Nothing particular.
:func:`~spindoctor.cli.stats.report_sections.resolve_offset_limit` reads
``instruments.newhorizons_lorri.extfov_margin_vu`` from the flat section and indexes the
size-keyed table with the recorded image height, so a database row with no
recorded shape resolves to an explanatory string instead of a limit. The
report's image-name rule is the leading fourteen characters of the
extension-stripped stem, so ``lor_0003103486_0x630_sci.fit`` reduces to
``lor_0003103486``.

Open items
==========

* Every value marked ``# PLACEHOLDER`` in ``config_215_instruments_nhlorri.yaml``,
  each with its own ``_sources`` line saying what has to be measured:
  ``blank_max_dn``, ``noisy_threshold_dn``, and the ``mag_offset_table`` entry.
* At the longest exposures the binned star limit passes V 17, deeper than the star
  catalog is complete, and the star model's cap on the number of stars keeps only the
  brightest of them.
* The simulator PSF describes the unbinned readout mode and the cohort holds
  only binned frames; a per-readout-mode kernel is future work.
* The star wing's level rests on faint stars: the 35 stars of the fit have a
  signal-to-noise ratio of 5 or more, and the full-resolution frames hold 2 stars with a
  ratio of 100 or more. Stars of a high ratio are needed to confirm the form and the level.
* The camera twist is measured over one epoch cohort only. The later epochs
  fall outside the pointing-kernel coverage that was loaded and are unmeasured.
