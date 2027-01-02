============
Galileo SSI
============

Code map
========

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Piece
     - Where
   * - Obs class
     - :class:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI`, registered
       under the instrument name ``gossi``
   * - DataSet class
     - :class:`~spindoctor.dataset.dataset_pds3_galileo_ssi.DataSetPDS3GalileoSSI`,
       registered under ``gossi`` with a ``gossi_pds3`` alias
   * - Config block
     - ``galileo_ssi`` in ``config_210_instruments_gossi.yaml``, flat
   * - Sim instrument key
     - ``gossi``
   * - Statistics key
     - ``gossi``
   * - Log key
     - ``other.obs`` governs the image-scoped ``LOAD IMAGE`` section; there is
       no per-instrument logging key
   * - Host
     - ``host_galileo.GalileoSSI``, from the ``rms-host-galileo`` package

Loading the image
=================

:meth:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI.from_file` calls
``host_galileo.GalileoSSI.from_file`` with ``full_fov=True`` and the file that
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.host_file` chooses: the
image's PDS3 label, so that the host reads the label and the VICAR file together,
or the image file alone if the image has no label.
:meth:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI.label_files`
gives the label of an image such as ``C0368211900R.IMG`` as the file beside it
with the same name and the suffix ``.LBL``, as a PDS3 volume of Galileo SSI images
places it.
``full_fov=True`` turns off the host's trimming to the label's cutout window, so
the navigation models are generated over the whole field of view of the frame's
telemetry format: 800 x 800, or 400 x 400 for the summed formats AI8 and HIS.
It does not enlarge a summed frame to 800 x 800. The one other keyword argument
read is ``label``, the label's URL when the caller knows it, and the leading
underscore of ``**_kwargs`` marks every other keyword argument as unused.

The host records ``obs.image_url``, the absolute source URL, from which the
published image name is taken. Beyond the host call ``from_file`` reads the
flat ``galileo_ssi`` config section and resolves the extended-FOV margin for the
image's height with
:meth:`~spindoctor.config.sections_camera.CameraBlock.extfov_margin_for`.

There is no calibration step. The PDS3 archive holds no I/F-calibrated Galileo
SSI product, and the navigation pipeline treats image brightness
scale-invariantly -- normalized cross-correlation, an image-derived noise
floor, a magnitude-based star gate -- so no photometric calibration is required
to navigate.

Label and index dependencies
============================

**Host values read.** The ``filter`` subfield, for the single ``filters``
entry in the metadata, which is empty when the host does not give a filter; and the
``spacecraft_clock_start_count`` and ``spacecraft_clock_stop_count`` subfields, and the
three subfields ``exposure_start_sclk``, ``exposure_midtime_sclk``, and
``exposure_end_sclk``, the clock readings at the exposure's start, midtime, and end.
The host computes them from the exposure times, and leaves them out where the clock kernel
does not cover a time.
:meth:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI.get_public_metadata`
records all five as the host gives them, through
:func:`~spindoctor.obs.obs_inst.host_clock_facts`, and a subfield not given by the
host is ``None``. The label's start count is the image's frame count, which comes a few
seconds before the exposure, and the label has no count at the end of the image.

**Index columns.** ``_INDEX_COLUMNS`` is ``FILE_SPECIFICATION_NAME``,
``_INDEX_CAMERA_COLUMNS`` is ``('INSTRUMENT_ID',)`` and ``_INDEX_CAMERA_MAP``
is ``{'SSI': 'SSI'}`` -- an
identity map, present so that the camera an image is attributed to comes from
the same mechanism for every instrument rather than being special-cased for a
single-camera one.

**Filespec parsing.** ``_get_label_filespec_from_index`` requires the index
value to end ``.LBL`` and passes it through unchanged; the suffix is matched
uppercase, deliberately.

``_get_img_name_from_label_filespec`` follows this archive's layout, which is
organized by target rather than by image number. It drops a leading ``GO_*``
volume component, requires two to four remaining levels, drops a leading
``REDO`` component, and then branches on the target directory name:

* ``RAW_CAL``, ``VENUS``, ``EARTH``, ``MOON``, ``GASPRA``, ``IDA``, ``SL9``,
  ``EMCONJ``, ``GOPEX`` are two-level, and the image is the second component.
* ``C3``, ``C9``, ``C10``, ``C20``, ``C21``, ``C22``, ``C30``, ``E4``, ``E6``,
  ``E11``, ``E12``, ``E14``, ``E15``, ``E17``, ``E18``, ``E19``, ``E26``,
  ``G1``, ``G2``, ``G7``, ``G8``, ``G28``, ``G29``, ``I24``, ``I25``, ``I27``,
  ``I31``, ``I32``, ``I33``, ``J0`` are three-level orbit directories, and the
  image is the third component.
* Anything else raises ``ValueError``, which the index scan catches per row:
  it logs an error that gives the index file and the offending filespec and drops
  that row alone. So a layout the parser does not know shows up in the log
  rather than silently reducing the image count, but it does not stop the run.

Both lists are literal and both must be extended if the archive grows a
directory. A component that survives the branch but does not end ``.LBL``
returns ``None`` and is skipped without a message, which is the ordinary case
for a non-label file sitting beside the images.

``_img_name_valid`` uppercases and requires exactly twelve characters: ``C``,
ten digits, and a trailing ``R`` or ``S``. ``_extract_img_number`` is the ten
digits between them.

**Monotonicity.** ``_IMG_NUM_MONOTONIC_ACROSS_VOLUMES`` is left at its
``True`` default, so a ``--last-image-num`` scan stops after the first volume
entirely past the range.

Configuration block
===================

One flat section. There is one camera, so nothing is nested and the
observation reads ``config.camera_block('galileo_ssi')``.

Nothing departs from the common raw-DN schema: ``data_units: raw_dn``, a full
``noise`` block, a full ``image_quality_thresholds`` block with a
``saturation_threshold_dn``, a ``source_image_filter`` and a ``mag_offset``
table. ``extfov_margin_vu`` is keyed by image height, ``{400: [175, 175], 800: [350,
350]}``: a summed frame's pixel covers twice the angle of a full frame's, so the search
reaches the same angle on the sky in both.

Placeholder values, carrying inline ``# PLACEHOLDER`` markers: ``blank_max_dn``,
``noisy_threshold_dn``, and the ``mag_offset_table`` entry. Only
``saturation_dn`` and ``saturation_threshold_dn`` (255, the 8-bit ADC ceiling)
and ``marker_value`` are hard facts. The ``_sources`` convention is not used in
this file.

A summed frame (AI8 or HIS) is a 400 x 400 image, and the host gives it a 400 x 400
field of view even with ``full_fov=True``. Every other format is 800 x 800. A frame's
cutout window can leave part of its array unread. The label's ``CUT_OUT_WINDOW`` item gives
the window as the first line, the first sample, the number of lines, and the number of
samples, counted from 1 in the frame's own array (400 x 400 for a summed format), and
:meth:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI.extfov_window_mask` turns it
into the frame's sensor mask. A label without the item describes a whole frame. The image
classifier's ``max_missing_frac_clean`` counts only the missing pixels inside the window
and outside lines left wholly unread, so the unsent area and those lines do not count
against it, and the techniques treat the unsent area as missing.

``fit_camera_rotation: false``, commented in place. The residuals it declines
to fit are real; :doc:`/dev_guide/dev_guide_rotation` carries the reasoning.

Photometric and PSF calibration
===============================

**Limiting magnitude.** Photometric, from the camera block's ``star_photometry``
(see :ref:`config-camera-blocks`), whose rate counts electrons. A star of Johnson V
magnitude ``V`` and color ``B-V`` has the camera magnitude ``m = V + c (B-V)``, where
``c`` is the block's ``color_term`` (-0.41), and puts

.. math::

    \mathrm{DN} = \frac{R \cdot 10^{-0.4\,(m + f)} \cdot t_{\mathrm{exp}}}{g}

in the image, where ``R`` is ``flux_per_s_vmag0`` (2.385e8 electrons per second for
a star of V = 0 and B-V = 0 through CLEAR), ``f`` is the frame's filter's
``filter_mag_offset``, and ``g`` is the ``gain`` entry of its gain state, in electrons
per DN. The dimmest visible star puts ``min_detectable_dn`` for the frame's readout
mode and gain state in the image (on a full frame 297 DN at 10K and 41.6 DN at 100K, on
a summed frame 56 DN at 10K), and the limit is that star's camera magnitude plus
``search_depth_mag`` (1.0). At 1 s through CLEAR a full frame's limit is camera
magnitude 11.8 at the 10K gain state and 11.5 at 100K, and a summed frame's is 13.6 at
10K. A star of the Sun's color (B-V 0.65) reaches the limit at a V 0.27 mag fainter.
The
filter is the label's ``FILTER_NAME``, and the gain state is the label's
``GAIN_MODE_ID`` item, into which the host also converts the VICAR header's
``GAIN`` code: 1 is 400K, 2 is 100K, 3 is 40K, and 4 is 10K. The readout mode follows
from the telemetry format, the label's ``TELEMETRY_FORMAT_ID`` item: AI8 and HIS are read out
in 2x2 summation (``SUMMED``), and every other format is a full frame (``FULL``), the
same split the image host makes when it gives a summed frame a 400 x 400 field of
view. These are the keys of the gain and mode tables. Summing on the chip keeps a
star's charge, so the rate and the electrons per DN hold in both modes, but summation
changes the noise of a pixel and the width of a star in pixels, so
``min_detectable_dn`` and ``psf_sigma`` are given per mode. The noise in DN also changes
with the gain state, so ``min_detectable_dn`` gives each mode a table by gain state. A
frame is refused when its
``GAIN_MODE_ID`` or ``TELEMETRY_FORMAT_ID`` item is not one of these values, or when the tables leave out its
filter, gain state, or readout mode, and the message gives the key path
(``instruments.galileo_ssi.star_photometry...``). A frame whose exposure is not positive gets a limit
of ``-inf``.

The rate, the detection thresholds, and the star widths were measured in 2026 on the
cruise star fields of 1990 and 1992, read through the navigator's own reader, against
the catalog stars' Johnson V magnitudes (see
:doc:`/dev_guide/dev_guide_navigation_models_star`). Each
frame's pointing was found from the stars alone, by a vote over star and peak pairs
refined to a translation and a rotation, and a frame was kept when three or more
stars, each on its own image peak, agreed within 1 px and the chance of such a cluster
anywhere in the 350 px search window was below one in a thousand. That kept 100 of
1,419 measured frames, 79 full frames in the HCM format and 21 summed frames in AI8,
and one frame in three was held out of the fit. A filter or gain state is measured
only from 15 or more stars; only CLEAR, 10K, and 100K have that many, so the others
take the calibration documents' values, and their stars are left out of the fits.

- The rate and the color term are fitted together on the 75 stars with a measured
  color: 6.16e6 DN per second for a star of V = 0 and B-V = 0 through CLEAR at 10K
  (+-0.14 mag), times the 38.7 electrons per DN of 10K, and a color term of
  -0.41 +- 0.14. A star of the default class, G0 (B-V 0.59), gets 7.7e6 DN per second.
  Klaasen et al. (1999) give an absolute response that predicts 5.9e6 DN per second.
  The rate is the 1992 frames' scale. The 1990 frames, taken through the camera's dust
  cover, read 1.46 mag fainter at the same settings (see **Aperture cover** below).
- A redder star reads brighter than its V, because the camera's clear band reaches well
  into the near infrared. Without the color term the stars scatter by 0.55 mag about
  the fit and rise 0.19 mag for each magnitude of B-V. With it they scatter by 0.36 mag
  and show no slope. The stars through other filters are too few to measure a color
  term of their own, so every filter takes this one.
- The electrons per DN are Klaasen (1993) at 10K, 38.7, and at 40K and 400K, from the
  published ratios; no stars were taken at those two states. The 20 stars taken at
  100K measure its DN at 0.1098 (+-0.12 mag) of 10K's, or 352.3 electrons per DN,
  where Klaasen's ratio gives 378.1.
- ``min_detectable_dn`` is where a detection-probability curve, fitted to the clean
  stars of one readout mode and gain state taken through CLEAR, reaches 80% of the way
  from its floor to its plateau: on the full frames 297 +- 175 DN at 10K (654 stars)
  and 42 +- 5 DN at 100K (987 stars), and on the summed frames 56 +- 8 DN at 10K (131
  stars). Every other pair takes the value of the same mode's nearest measured gain
  state, scaled by the ratio of their DN per electron, so that the dimmest visible star
  holds the same number of electrons: 78.4 and 8.0 DN at 40K and 400K on a full frame,
  and 11.6, 6.1, and 1.2 DN at 40K, 100K, and 400K on a summed one.
- The filter offsets are 2.5 log10 of the solar filter factors of Klaasen et al.
  (1999). The stars measured through filters are too few to measure an offset, and are
  mostly hot Pleiades members, far bluer than the Sun.

On the 28 held-out frames, the second-faintest star detected lies a median 0.20 mag
past the predicted dimmest visible star, with a spread from 0.23 mag inside the limit
to 1.28 mag past it. One DN per readout mode at every gain state gave a median of 0.86
mag, and 1.6 mag on the frames taken at 100K, where a DN holds about nine times the
electrons. That figure was measured before the 1990 frames' cover was allowed for, when
their stars read 0.4 to 1.7 mag fainter than the 1992 scale the limit followed.

``star_min_usable_vmag`` is 0.0: no bright-end cutoff, and saturated stars are
handled downstream.

**Aperture cover.** The camera flew with a deployable quartz dust cover over its front
aperture, kept in place until just before the Gaspra encounter (NSSDCA experiment
1989-084B-10, after Belton et al. 1992; Helfenstein et al. 1993, LPSC XXIV, 635). The
stars of the 1990 frames, taken with the cover on, read 1.46 mag fainter than those of
1992 at the same settings: through CLEAR at 10K, a median zero point of -15.35 over 51
stars on 6 frames against -16.82 over 265 stars, the same within a weak check through
RED. The ground calibration measured the camera with its protective optics cover on, and
through CLEAR at gain state 2 it gives 0.3874 of the cover-off sensitivity, 1.03 mag
(:ref:`Optics cover <gossi-optics-cover>` below). The calibration report says early flight
data may be taken with the cover still in place, so its cover is most likely the flight
cover, but the stars read 0.43 mag fainter than the ground ratio predicts. Dust collected
on the cover in flight, which Helfenstein et al. report as blemishes on the Earth-1
frames, may account for some of the difference; the cause is not established. The
navigator follows the stars: ``star_photometry.aperture_cover`` gives the transmission they
measure, 0.2606 (:math:`10^{-0.4 \times 1.46}`), and an end time of 1991-10-28, the start
of the Gaspra encounter's attitude kernels. A frame whose exposure starts before the end
time has its predicted star signal multiplied by the transmission, which makes its limit
1.46 mag brighter. No source gives the date the cover came off, but no kernel gives the
pointing of a frame between 1990-12-17 and the end time, so the choice of date within that
interval affects none of the frames that can be navigated.

**PSF.** The navigator's star sigma is ``star_photometry.psf_sigma`` for the frame's
readout mode, in that frame's own pixels. On a full frame it is 0.40 px, the static
optics core measured across the lines: the median of unsaturated, isolated stars on the
0.1 s full frames, whose width across the lines stays 0.34 to 0.45 px at every exposure.
Image motion along the lines widens a star on longer exposures by an amount that differs
from frame to frame, compact on some 0.8 s frames and a streak of 8 to 10 px on others,
and the width leaves it out: the star model measures that motion from the image as a
smear (:doc:`/dev_guide/dev_guide_navigation_models_star`). Klaasen et al. (1999) give a
line-spread FWHM of 1.39 px through CLEAR, a sigma of 0.59. On a summed frame it is
0.40 px, the median of 21 unsaturated stars on 9 summed frames (16th to 84th percentile
0.28 to 0.54). The camera block's
own ``star_psf_sigma`` is the simulator's full-frame width, 0.65 px, which the navigator
does not read; the simulator takes half of it on a simulated summed frame. ``star_psf_sizes`` is a single
``100: [7, 7]``, so every star gets a 7x7 cutout regardless of magnitude.

**Magnitude offsets.** ``fallback_combo`` is ``'CL'`` and the table carries one
entry with a default of 0.0. Both are placeholders.

**Star limit.** The camera block's ``noise`` sets no read noise or zero point. A
simulated frame of the camera takes its star limit from the star photometry, as a real
frame does, so the zero point there is 2.385e8 e- per second for a star of B-V = 0. The
simulator draws its stars at its own zero point, measured for a star of B-V 0.65 at
2.3e8 e- per second (see the simulator model below), and that value is not an input to
the limit.

**Recalibrating.** The measurement tools are in ``util/star_photometry``; its
Galileo frame selection, the fit, and the table of independent pointing fixes are
described in its module docstrings. Rerun the fit on new star fields and update the
camera block's ``star_photometry`` values and their comments together, in YAML rather
than in code.

Frames, attitude, and rotation fitting
======================================

**Camera frame.** ``GLL_SCAN_PLATFORM``. The "camera frame" is the platform
frame itself rather than a frame hung off it, because that is the frame
``oops`` builds the observation in.

**CK object and clock.** -77001, the scan platform, whose time tags are encoded
against spacecraft clock -77.

**The oops-from-SPICE flip.** The identity. ``oops`` uses
``GLL_SCAN_PLATFORM`` directly, so the observation frame and the SPICE camera
frame are the same frame and no conjugation changes anything. The measurement
is still made and still checked at the exposure start, midtime and stop, since
an identity that stopped being the identity is exactly the failure the check
exists for.

**Frame evaluation.** The observation frame is evaluated, not frozen: a
``pxform`` at the exposure midtime reproduces what the host built.

**Per-spacecraft variation.** None. One spacecraft, one camera, one CK object
and one clock.

**Rotation fitting.** ``fit_camera_rotation`` is ``false``. Every technique
works in two degrees of freedom, ``(dv, du)``, every covariance is 2x2, and
the combined estimate carries no ``rotation_rad``. The twist these frames
carry is real and is absorbed into the reported translation.

What the flag decides, and what a fitted rotation costs, is in
:doc:`/dev_guide/dev_guide_rotation` rather than here.

C-kernel specifics
==================

Corrected kernels are written for this instrument. What follows is what a run
does, and is what the writer's holdings tests exercise.

**Baseline structure.** Ordinary time-varying type-3 kernels for object
-77001, which a corrected segment would compose a body-fixed ``delta`` onto at
each record epoch.

**Angular-velocity census.** Of the 150 -77001 segments in the local baselines,
**38 carry no angular velocity**. A corrected segment must carry a rate at
every record -- ``avflag = 0`` makes SPICE skip the segment for ``ckgpav`` and
``sxform`` and answer from the uncorrected original instead -- and the writer
applies all records or none, with none meaning refuse. So roughly a quarter of
this mission's baseline segments would stop a run that reached them, reported
as a ``ValueError`` that gives the missing rate rather than as an omission, since
an exposure whose baseline supplies pointing but not a rate has no entry in the
closed omission-reason set.

**Kernel-name class rules.** None. This mission is listed in
``_MISSION_NAME_RULES`` with an empty rule tuple, which records that its
holdings were read and encode nothing rather than that nobody looked. Every
candidate is ``UNCLASSIFIED`` and the tie-break falls through to the
lexicographically greatest basename.

**Deviations in segment construction.** None. The host reports
``spice_frame_is_frozen`` as false, so the object would take the standard
time-varying path.

**Rigid-rotation residual.** An exact rigid rotation is not exactly a uniform
tangent-plane shift, and the difference is measured over a 17x17 grid across
the full frame, worst case over eight offset directions, at 50 pixels of total
boresight displacement: 1.82e-8 rad, which is 1.79e-3 pixels both in the
tangent plane and in pixel space. It is linear in the offset, so quoting it
without the offset it was measured at means nothing. The same term governs
any attitude-versus-offset comparison on this instrument.

**Reproduction path.** ``cspyce.pxform('J2000', 'GLL_SCAN_PLATFORM',
midtime_et)`` against each furnished candidate, accepted at 1e-9 radians.

Simulator model
===============

**Instrument key.** ``gossi``, resolving to the flat ``galileo_ssi`` block. The
``gossi`` entry in ``src/spindoctor/sim/instruments/configs/gossi.yaml`` holds the
values below.

**PSF kernel.** ``{sigma_v: 0.36, sigma_u: 0.36, w: 0.25, r0: 2.0, n: 5.0}``,
fitted to real stars. The stars are 23 images of 15 bright, isolated, unsaturated
stars on 11 full frames of the 1992 Pleiades sequence on volume GO_0008, all taken at
0.1 s or less, 18 of the images at the 100K gain state. Each frame's pointing is the
one the star zero point uses, refitted to the frame's own stars. No other catalog star
lies within 14 px of a measured star. Each star's cutout is 27 px square, so a
neighbor 14 to 19 px away can still reach its corners. Only one pair of measured stars
comes that close, 18.6 px apart on one frame. Fitted without that pair, the core moves
by 0.006 px and the wing fraction by 0.015.

Each star was fitted with the kernel drawn the way the simulator renders a star:
sampled on the 4x render grid, with the star's light shared between the four nearest
grid points, and averaged into detector pixels. Every star has its own center, flux,
and background, and all of them share the core sigma and the wing fraction ``w``.
Before the final fit, any pixel at least 2.5 px from a star's center that stands 5
noise sigmas out of the star's own radial profile is left out, with its neighbors. A
hit or a neighbor's light stands out that way, and a wing the kernel misfits does not,
since it raises or lowers a whole ring of pixels. On these stars that leaves out 29
pixels on three stars.

The fit gives a core sigma of 0.360 +- 0.001 px and a wing fraction of 0.251 +- 0.003.
Those are formal errors. Fitted on different subsets of the stars, the core moves by
about 0.05 px and the wing fraction by about 0.1.

The core is well measured. The wing is not determined by these frames. On stars this
narrow the wing's ``r0`` and ``n`` trade off against the core and the wing fraction,
and a fit that frees all five parameters runs to its bounds, so ``r0`` and ``n`` are
held at 2 and 5. Over a grid of ``r0`` from 0.5 to 4 px and ``n`` from 2.5 to 5, the
fits reach a reduced chi-square of 1.11 to 1.33. The kernel's 1.21 is not the best:
``r0`` 0.5 with ``n`` 3.5, and ``r0`` 1 with ``n`` 5, reach 1.11 and 1.12. Copies of the
stars drawn with the kernel and fitted the same way give about 0.27, so no kernel of
this form fits the real stars to their noise.

Measured the way the realism match measures stars, around each star's fitted center,
the stars' median EE50 is 0.585 px and their median EE80 is 1.22 px. From star to star
these scatter by 0.054 and 0.38 px. The realism match centers each star at its
predicted position plus the frame's offset instead. Measured there, 0.22 px from the
fitted centers on the median, the stars give 0.607 and 1.23 px.

The kernel cannot be compared with those radii noise-free. The stars are 8-bit images,
most of them at 100K with a sky of about 3 DN and too little noise to dither it, so
rounding to whole DN takes away the faint part of the wing. Copies of the stars drawn
with the kernel, at each star's own center, flux, sky, noise, and rounding, and
measured the same way, give EE50 0.54 px and EE80 1.03 px. Over the whole grid the
copies' EE80 runs from 0.92 to 1.07 px, so no kernel of this form reaches the stars'
1.22 px. Noise-free at the same centers, the kernel gives 0.558 and 1.17 px.

Three checks bound the result:

* Brightness. Saturation would broaden the bright stars. Of the 47 clean stars at
  15 DN or more, the fainter half measures EE50 0.656 px and EE80 1.69 px, against
  0.584 and 1.23 px for the brighter half. Fitted on its own, the fainter half gives
  the larger wing fraction, 0.35 against 0.25. Rounding works the other way: copies
  of the faint stars drawn with the kernel measure 0.50 and 0.87 px and fit a wing
  fraction of 0.18. The cause of the faint stars' larger wing is unknown.
* Gain state. Only 9 clean stars were taken at the 10K gain state. They fit a larger
  wing (0.55) than the 38 at 100K (0.24). Nine stars cannot confirm it, and 18 of the
  23 images the kernel is fitted to were taken at 100K.
* Exposure. Stars in the sequence's longer exposures are smeared by camera motion: by
  0.7 to 2 px at 0.2 s and by 1 to 10 px at 0.8 s on this one 1992 sequence, mostly
  along the lines, in a direction that holds within a frame and changes from one frame
  to the next. The C-kernels predict no smear for these frames, and the simulator does
  not draw it, so those frames are left out.

.. The smear of the long exposures is #1278; the measurement is #1258.

``util/star_photometry/star_field.py`` holds the kernel fit (``fit_psf_kernel``) and
``util/star_photometry/star_psf_summary.py`` the kernel's encircled energy at given star
centers, noise-free (``kernel_encircled_energy``) and on copies of the stars drawn with
their noise and rounding (``kernel_encircled_energy_like_stars``).

**Star zero point.** ``star_flux.e_per_s_vmag0`` is 2.3e8, the electrons a star of
V = 0 deposits each second through the clear filter. It was measured on the full
frames of the 1992 Pleiades sequence on volume GO_0008. Each frame's pointing was
refitted to its own brightest stars, and the light of every catalog star was summed
within 4 pixels of where the star falls, less the sky around it. Field stars of V 10
to 14, with their V and B-V from APASS, give these rates for a star of B-V 0.65:

* At the 10K gain state, 2.07e8 within 4 pixels, from 118 stars on 12 frames. The
  stars scatter by 0.18 mag about that rate, and the frames by 0.07 mag. A circle of
  4 pixels holds 1/1.125 of the light within 8 pixels, so the total is 2.33e8.
* At the 100K gain state, 2.0e8 in total, from 62 stars on 18 frames, 0.15 mag below
  the 10K rate.

The absolute response of Klaasen et al. (1999), 5.9e6 DN per second at 38.7 e-/DN,
is 2.28e8. Redder stars read brighter, by 0.3 to 0.4 mag for each magnitude of B-V,
and the hot Pleiades members read 0.35 mag below field stars of the same V. The
simulator draws every star at the one zero point. No frame covers the 40K or 400K
gain state through the clear filter. Summed frames read 1.33 times the DN that full
frames read for the same 14 stars at the same gain, and the simulator renders a
summed frame at the full-frame gain.

The 1990 cruise frames, the library's two Pleiades frames among them, read 1.3 mag
fainter than the 1992 frames, 7.0e7 in total, for a reason not yet known. The zero
point follows the 1992 frames, as the navigator's star photometry does.

.. _gossi-filter-throughputs:

**Filter throughputs.** ``filters.throughput_e_per_s_per_if`` gives the electrons per
second a native pixel collects from a surface of I/F 1.0 in sunlight at 5.2 AU, for
each of the eight positions of the one filter wheel, keyed by the label's
``FILTER_NAME``. ``filters.clear`` is ``CLEAR``, the filter that the star zero point
refers to. The values are published. The SSI Calibration Report Part 2 (Klaasen 1993,
on the calibration volume GO_0001 as ``DOCUMENT/CALRPT2.PDF``), Table 3-8 on report page 27,
gives the DN per millisecond of a surface of unit reflectivity in sunlight at 5.2 AU, in
gain state 2, from the best fit to the whole ground calibration at +8 C with the optics
cover off. The report's gain state 2 is the 100K state, about 380 e-/DN. Each entry is
the table's value times 1000 and the entry's 100K gain of 377 e-/DN, so a simulated
100K frame reads the published DN per millisecond. The report puts the systematic
error of its luminance standard at about 4%.

.. list-table::
   :header-rows: 1

   * - Filter
     - Table 3-8 (DN/ms)
     - Entry (e-/s per I/F)
     - Belton et al. 1992 (DN/ms)
   * - ``CLEAR``
     - 32.16
     - 1.21e7
     - 35.0
   * - ``GREEN``
     - 5.092
     - 1.92e6
     - 5.5
   * - ``RED``
     - 5.375
     - 2.03e6
     - 4.9
   * - ``VIOLET``
     - 1.263
     - 4.76e5
     - 2.0
   * - ``IR-7270``
     - 0.4311
     - 1.63e5
     - 0.44
   * - ``IR-7560``
     - 0.7373
     - 2.78e5
     - 0.78
   * - ``IR-8890``
     - 0.1233
     - 4.65e4
     - 0.17
   * - ``IR-9680``
     - 0.1124
     - 4.24e4
     - 0.16

Belton et al. (1992, Table II) list the same quantity from an earlier reduction, with
an accuracy of about 10%. Their violet value is 1.6 times the report's, and their
IR-8890 and IR-9680 values are 1.4 times.

Two checks were made on 2026-12-23. The first compares the table with the star zero
point. A native pixel of 2.0942 arcsec that sees a surface of I/F 1.0 at 5.2 AU, with
the Sun at V = -26.76, collects 1.41e7 e-/s by the zero point, and the ``CLEAR`` entry
is 0.86 of that. The Cassini cameras' check of their tables against their zero points
holds a ratio within 0.25 of 1, and this one falls inside that band.

The second compares the table with real frames. In 11 sequences that image one moon
through several filters within minutes, on volumes GO_0017 to GO_0023 from 1996 to
2002, each frame was registered on the sequence's reference frame, and the median
ratio of the two frames' DN over the moon, less the sky, was taken per millisecond and
converted to electrons with the report's gain ratios (Table 3-2). Table 3-4 of the
report gives each filter's response to the spectra of Io, Europa's leading and trailing
sides, Ganymede, and Callisto, so it predicts each ratio for the moon in view. The
measured ratio over the predicted one:

* ``RED`` over ``GREEN``: 0.94 to 1.04, on three Io sequences.
* ``IR-7560`` over ``GREEN``: 1.02 to 1.25, with a mean of 1.14, on three Io and two
  Europa sequences.
* ``VIOLET`` over ``GREEN``: 0.93 on Ganymede and 0.90 on Callisto. On Europa's leading
  side it is 0.90 and 1.03, and on its trailing side 1.73. On Io it is 0.55 to 0.74,
  over ``GREEN`` or ``RED``. Table 3-4's violet factor for Io runs from 25 to 86 between
  its whitest and reddest terrain, so the ratio on Io and Europa follows the terrain in
  view. ``VIOLET`` over ``CLEAR`` on one Io sequence is 0.73, which agrees with the Io
  ratios over ``GREEN``.
* ``IR-9680`` over ``GREEN``: 1.48 on Ganymede, 1.52 on Callisto, and 1.56 to 1.80 on
  three Europa sequences. On Io, over ``IR-7560``, it is 1.35.
* ``IR-8890`` over ``GREEN``: 1.63 on Europa. On Io it is 1.56 over ``RED`` and 1.33 over
  ``IR-7560``.

The real frames therefore read ``IR-8890`` and ``IR-9680`` about 1.5 times brighter,
relative to ``GREEN``, than the report predicts, and ``IR-7560`` about 1.14 times
brighter. These frames cannot separate a change in the camera after launch from an
error in the report's spectra of the moons. The entries keep the report's values. The
sky beside each moon reads 2 to 8 DN in every filter, which is the bias and dark level.

The frames, by sequence:

* Io, 1996-06-27: C0349746300R, C0349746313R, C0349746326R, and C0349746336R.
* Io, 1996-12-17: C0374493500R and C0374493623R.
* Io, 1997-09-18: C0413570407R, C0413570900R, and C0413571407R.
* Io, 1999-10-11: C0520873465R, C0520873478R, and C0520873500R.
* Io, 2000-12-30: C0584333978R, C0584333985R, C0584334178R, and C0584334185R; and
  C0584396678R, C0584396685R, C0584396878R, and C0584396885R.
* Europa, 1996-09-07: C0360063900R, C0360063913R, and C0360063926R.
* Europa, 1997-06-27: C0401727700R, C0401727726R, C0401727733R, C0401727765R, and
  C0401727772R.
* Europa, 2002-01-18: C0639063400R, C0639063413R, C0639063426R, and C0639063433R.
* Ganymede, 2001-05-25: C0605087600R, C0605087900R, and C0605088200R.
* Callisto, 2001-05-26: C0605271600R, C0605271900R, and C0605272200R.

**Sun distance.** The entry states ``filters.reference_sun_distance_au`` as 5.2 AU, the
range for which Table 3-8 gives its values ("for solar illumination at a range of 5.2
A.U."). A surface at another distance collects the table rate times the square of the
ratio of 5.2 AU to its distance. A scene that does not set a filter takes the ``CLEAR``
entry. A scene states its distance with ``sun.distance_au``, or selects a body with
``sun.distance_body`` and takes that body's heliocentric distance. A scene that leaves
out both takes Jupiter's, the entry's ``filters.default_sun_distance_body``, from SPICE at
the scene's ``time`` when the scene states one and oops has the ephemeris loaded, and
otherwise the mean in ``sun_distances.json``, 5.106 AU. Because the table and the Sun
distance set the surface scale, the entry leaves out ``signal_full_scale_e`` and
``exposure_ref_sec``, and a scene may not set ``detector.exposure_ref_sec`` or
``detector.signal_full_scale_frac``. A scene without a filter at 5.2 AU deposits
1.21e7 e-/s per I/F, the ``CLEAR`` entry.

.. _gossi-optics-cover:

**Optics cover.** The report states that all the ground calibration was taken with the
protective optics cover off, and that "early flight data may be taken with the cover
still in place" (report page 27). Table 3-9 on report page 28, "SSI Sensitivity in
Radiometric Units with Optics Cover On (gain state 2)", gives the same quantity as Table
3-8 with the cover on:

.. list-table::
   :header-rows: 1

   * - Filter
     - Table 3-8, cover off (DN/ms)
     - Table 3-9, cover on (DN/ms)
     - Cover on over cover off
   * - ``CLEAR``
     - 32.16
     - 12.46
     - 0.3874
   * - ``GREEN``
     - 5.092
     - 2.063
     - 0.4051
   * - ``RED``
     - 5.375
     - 2.336
     - 0.4346
   * - ``VIOLET``
     - 1.263
     - 0.2002
     - 0.1585
   * - ``IR-7270``
     - 0.4311
     - 0.1913
     - 0.4437
   * - ``IR-7560``
     - 0.7373
     - 0.3259
     - 0.4420
   * - ``IR-8890``
     - 0.1233
     - 0.04817
     - 0.3907
   * - ``IR-9680``
     - 0.1124
     - 0.03466
     - 0.3084

The entry's ``filters.optics_cover_factor`` holds the last column. A scene sets
``detector.optics_cover: true`` to close the cover. The key multiplies the surface rate
of the scene's filter (the ``CLEAR`` entry when the scene sets none) by its factor, and
the star zero point by the same factor, since the cover dims every source. A scene that
leaves the key out, or sets it to false, renders with the cover off. A camera whose entry
leaves out ``filters.optics_cover_factor`` refuses the key, and so does a scene that
renders this camera through the vidicon chain. The
entry does not say which frames of the mission were taken with the cover closed, so a
scene for such a frame sets the key. A closed cover dims a ``CLEAR`` star by 1.03 mag,
and the 1990 cruise frames were taken with the cover on (see **Aperture cover** above).

.. _gossi-filter-wavelengths:

**Filter wavelengths.** ``effective_wavelength_nm`` states each filter's center
wavelength, used by the simulator to choose and weight a body's measured Minnaert curves
by wavelength (see :ref:`the simulator guide <sim-minnaert-curves>`). The source is
the instrument catalog of the volume GO_0001, ``CATALOG/INST.CAT``, whose "Filters"
section gives each filter's ``MINIMUM_WAVELENGTH``, ``CENTER_FILTER_WAVELENGTH``, and
``MAXIMUM_WAVELENGTH`` in microns. The catalog spells four filters by their band, and
the entry's names are the label's ``FILTER_NAME`` spellings, matched here by wavelength:

.. list-table::
   :header-rows: 1

   * - Entry
     - Catalog name
     - Limits (micron)
     - Center (nm)
   * - ``CLEAR``
     - ``CLEAR``
     - 0.38 to 0.82
     - 611
   * - ``VIOLET``
     - ``VIOLET``
     - 0.38 to 0.43
     - 404
   * - ``GREEN``
     - ``GREEN``
     - 0.53 to 0.59
     - 559
   * - ``RED``
     - ``RED``
     - 0.64 to 0.70
     - 671
   * - ``IR-7270``
     - ``METHANE7270``
     - 0.729 to 0.739
     - 734
   * - ``IR-7560``
     - ``CONTINUUM``
     - 0.747 to 0.765
     - 756
   * - ``IR-8890``
     - ``METHANE8890``
     - 0.779 to 0.895
     - 887
   * - ``IR-9680``
     - ``INFRARED``
     - 0.96 to 1.0
     - 986

The catalog lists only the center wavelength of each filter, not an effective
wavelength. The catalog prints the lower limit of
``METHANE8890`` as 0.779, which is far below its center. Every filter of the table has a
value, and a scene without a filter takes the ``CLEAR`` value, 611 nm. A scene of Saturn
at that wavelength takes 0.35 of the 568.2 nm curve of Saturn's row in the albedo table
and 0.65 of its 633.8 nm curve.

**Distortion residuals.**
``{k1: 2.45e-03, k2: -2.49e-03, nonradial_rms_px: 0.0}``, measured by the
star-field distortion analysis on all 18 frames of its cohort: a barrel term
that draws a star inward by about 0.25 px at 0.75 to 0.8 of the half diagonal. A
positive ``k1`` draws a star inward, and the analysis converts the stars' fitted
outward displacement to the warp's coefficients. The measured non-radial RMS,
0.15 px, is below the centroid floor of 0.18 px, so the non-radial wander is off.

**Cosmic rays.** The catalog's terms are fitted in closed loop to the cohort's
transient spikes, 57-129 per frame: a rate of 2.0e-5 events per pixel per
second, a 4.33 s readout dwell (half the full-frame readout), a 6,000 e-
deposit scale, and 0.4 native pixels of diffusion. The simulator report's
artifact-rate table gives the fit's evidence.

.. _gossi-hot-pixels:

**Hot pixels.** The hot-pixel values are fitted on raw frames at the 10K gain
state, 39 e-/DN. A pixel that spikes in at least three frames of a set counts as a
hot pixel. A hot pixel's charge and its streak are constants of the frame mode: they
do not grow with the exposure, so ``rate_e_per_sec`` is 0 and the charges are set
by ``readout_e`` and ``streak_e``.

* Nine dark frames of zero exposure from volumes GO_0002 and GO_0006 were taken
  late in 1990 in the 60 2/3 s frame mode, which most of the image-library frames
  use. Of the 640,000 pixels, 8 hold 300 e- or more, 2 hold 500 e-, and 1 holds
  1,000 e-. An exponential population with a fraction of 9e-5 and a mean of
  150 e- matches those counts, so ``pixel_fraction`` is 9e-5 and ``readout_e`` is
  150 e-.
* 47 dark-sky frames from volumes GO_0007 and GO_0008 were taken on 3 December
  1992 in the 8 2/3 s frame mode, at exposures from 0.1 to 0.8 s. Their counts are
  the same at every exposure: 435 pixels at 300 e- or more, 89 at 500 e-, and 6 at
  1,000 e-. The charge therefore does not come from the exposure, and its mean is
  about 150 e- here too. A dark rate above 8 e-/s at relative amplitude 1 would
  have raised the 500 e- count by a tenth from 0.1 to 0.8 s. These frames hold
  about 50 times the hot pixels of the 60 2/3 s frames, a difference the
  simulator does not model.
* The counts fall twentyfold from 150 to 300 e- in pairs of 60 2/3 s darks, in
  1990 and in 1992. An exponential falls that fast, and a power law would need an
  index near 4, so ``amplitude_law`` stays ``exponential``.
* Longer exposures in these sets use the extended-exposure mode. Its longer frame
  cycle is not modeled, so those frames are not used.
* The rows read after a hot pixel carry a flat streak, and the rows read before it
  carry nothing. On the median of the six 60 2/3 s darks of GO_0007, from 1992,
  237 hot pixels of 300 e- or more give 0.51% +- 0.05% of the pixel's charge per
  row. The four undated 60 2/3 s darks of GO_0002 give 0.29% +- 0.04% from 102
  hot pixels, and the seven dated 1990 darks hold only nine hot pixels, too few to
  measure. Two zero-exposure darks of GO_0007 in the 8 2/3 s mode give 0.55% +-
  0.08%. ``streak_e`` is 0.5% of 150 e-, which is 0.75 e-.
* The pixel to the right of a strong hot pixel holds up to a tenth of its charge,
  a trail along the row that the simulator leaves out.

**Zero-exposure offset.** A raw frame of empty sky at a short exposure reads the camera's
zero-exposure offset: the bias, and the charge collected by each line while it waits to
be read. The calibration volume GO_0001 holds the offset of each frame mode as dark files
named ``DARK/<g>F60_DC0<n>.DAT`` for the 60 2/3 s mode. Here ``<g>`` is the VICAR
``GAIN`` code (4 is 10K) and ``<n>`` numbers the spacecraft-clock range the file covers.
Each file sums several zero-exposure frames, and files with an ``X`` after ``F60`` are
taken in the extended-exposure mode.

In the 60 2/3 s mode with normal exposures, the 1990 dark files rise from the first lines
to the last. ``4F60_DC01`` rises by 82 e- (2.10 DN) at the 10K gain state, and
``3F60_DC01`` rises by 93 e- (0.50 DN) at 40K. The rise is charge collected by the
detector, not an electronic offset in DN. In electrons it is about the same at the two
gain states. At 100K the same charge, about 90 e-, is 0.24 DN, less than one DN step. The
100K file therefore cannot measure the rise, and it reads 19 e- (0.05 DN).

The offset does not grow with the exposure. The Earth-flyby frames of GO_0003 taken at
10K rise down the lines by the same amount at every exposure from 50 to 200 ms, and in
blocks of 50 by 50 pixels they match ``4F60_DC01`` to better than 0.1 DN rms.

The entry draws the rise with its ``readout_dark`` mode. The mode adds ``amplitude`` times
x to the power ``nonlinear`` to each line, where x runs from 0 at the first line to 1 at
the last. ``instrument_defaults`` turns it on with an amplitude of 148 e- and an exponent
of 0.33. These come from one fit to the line profiles, in electrons, of the 10K and 40K
files of the first two clock ranges (``4F60_DC01``, ``4F60_DC02``, ``3F60_DC01``, and
``3F60_DC02``). The fit shares the amplitude and the exponent, and it gives each file a
level of its own. The ``bias_structure`` mode keeps only its estimated pedestal.

The simulator differs from the dark files in five ways:

* The samples fall to the right by 0.87 DN at 10K and 0.71 DN at 40K. The
  ``bias_structure`` mode's column gradient can only rise to the right, so the fall is
  not drawn. The rest of the structure is not drawn either: once the line profile is
  removed, the 10K file varies by 0.37 DN rms in 50-pixel blocks.
* The entry's ``bias_dn`` is 20 DN at every gain state. The dark files read a median of
  10.2 DN at 10K, 3.4 DN at 40K, and 3.0 DN at 100K, so a simulated frame reads higher
  than a real one.
* The extended-exposure files rise by 8 e-. The simulator does not model the
  extended-exposure mode, and it draws the 148 e- rise at every exposure.
* A fit of the same form gives the 15 1/6 s summation-mode files an amplitude of 377 to
  379 e- per summed pixel. The mode scales the native amplitude by the square of the
  binning, to 592 e-, about 1.6 times the measured rise.
* The files of later clock ranges rise more: ``4F60_DC04`` rises by 118 e- (3.04 DN).
  The entry follows the files of the first two.

The twins of the image library's five Earth-flyby frames follow the frames' line profiles
to about 0.1 DN rms. They leave out the offset's structure across the lines and in
blocks, and their level, set by the entry's bias, is about twice the frames'. The
measurements behind this section are in ``util/gossi_offset/REPORT.md``.

**Artifact-mode availability.** The instrument entry's ``artifact_modes.offered`` lists
its modes, and the simulator guide's mode tables (:ref:`sim-telemetry-modes` and
:ref:`sim-detector-modes`) give each mode's cameras. Its detector model is ``ccd``.
``alternating_lines`` defaults to its ``keep`` mode for this instrument's vertical
decimation, rather than the ``drop`` mode that blanks every Nth line: the HMA and HCA
telemetry formats carry valid data on every 2nd or every 4th line only. ``missing_blocks``
defaults to 8-line blocks, the height of a lost compression slice, and ``truth_window`` to
a 96-pixel square, the losslessly coded window. The entry does not state a band width
for ``edited_frame``, so that mode takes the registry's generic fallback.
``instrument_defaults`` turns on ``hot_pixels``, ``banding``, ``bias_structure``,
``readout_dark``, and ``bloom``. The banding is the published supply noise, vertical bands
of 65 e- every 42 pixels; a high-gain scene adds the camera's horizontal component with
``orientation: both``. The published shutter values are an exposure offset, the extra time
the shutter adds to each line: 1.5 ms at the first line and 1.05 ms at the last. The
``shutter_shading`` shape defaults hold those two numbers, and the mode scales the light
by their ratio, so the last line gets 0.70 of the first line's light at every exposure.
The entry doesn't state an exclusion reason.

**Realism-match status.** The PSF kernel and the star zero point are measured on
real star frames outside the cohort. The cohort has no star frame, so the realism
match does not compare stars for this camera, and it offers nothing to check the
other optical values against.

**Body statistics.** The cohort's Galileo frames are raw DN, and the photometric-law
study reads only frames calibrated to I/F (see :ref:`sim-realism-law-study`), so their
moons do not enter it. For this camera the body statistics (the limb peak, the rise
width, the disc profile, and the law) are unchecked.

.. _gossi-jupiter-curve:

**Jupiter's Minnaert curve.** No curve of Jupiter in the albedo table is measured on
Galileo frames (see :ref:`the configuration guide <config-body-jupiter-curves>`). The
measurement needs I/F. The archive holds only the Raw Experiment Data Records (REDR) of
SSI, so a frame of the disc gives DN. The Jupiter summary tables of GO_0002 to GO_0023
list 1,568 frames with Jupiter geometry. Of these, 77 meet the geometry rules of the frame
selection:

- ``CLEAR``: 8 frames at 9.3 degrees of phase;
- ``IR-7270``: 1 frame at 155.8 degrees;
- ``IR-7560``: 24 frames at 79.6 to 156.1 degrees;
- ``IR-8890``: 23 frames at 51.4 to 155.8 degrees;
- ``VIOLET``: 21 frames at 143.8 to 156.0 degrees.

A scene of Jupiter takes the two curves of the row that bracket its filter's wavelength,
interpolated linearly in wavelength:

.. list-table::
   :header-rows: 1

   * - Filter
     - Wavelength (nm)
     - Curves taken, with their weights
   * - ``CLEAR``, or no filter
     - 611
     - 0.54 of the New Horizons LORRI curve (607.62 nm) and 0.46 of the Voyager
       ``ORANGE`` curve (615 nm)
   * - ``VIOLET``
     - 404
     - 0.80 of the Voyager ``VIOLET`` curve (400 nm) and 0.20 of the Cassini wide-angle
       ``CL1+VIO`` curve (419.80 nm)
   * - ``GREEN``
     - 559
     - 0.11 of the Voyager ``BLUE`` curve (480 nm) and 0.89 of the Cassini ``CL1+GRN``
       curve (569.24 nm)

Through ``RED`` (671 nm), ``IR-7560`` (756 nm), and ``IR-9680`` (986 nm), the scene takes
the curve at 647.24 nm, measured on Cassini wide-angle ``CL1+RED`` frames, the
longest-wavelength curve of the row. The entry lists ``IR-7270`` and ``IR-8890`` as
methane-band filters (``methane_band_filters``), the filters named METHANE7270 and
METHANE8890 in the instrument catalog of GO_0001. Through either, the scene takes
Jupiter's only methane-band curve, the Voyager ``CH4_JS`` curve at 619 nm, and warns that
the curve was measured in another band.

Image library and test coverage
===============================

**Cohort.** Eight sidecars, all single-camera: six under ``negative_cases`` and two under
``scattered_light``. Five of them are frames of the 1990 Earth flyby at 10K. They were
chosen as scattered-light frames for their background gradient. That gradient is the
camera's zero-exposure offset and not glare: the Earth and the Moon lie 147 to 150 degrees
from the optical axis, behind the camera (see *Zero-exposure offset* above). There is
**no star frame**, so the twist and distortion measurements rest on the eighteen frames
of the separate distortion cohort, all of which are kept. The star limit, the navigator's
star sigma, and the simulator's PSF kernel were measured outside the cohort, on the cruise
star fields described above.

**Integration tests.** The per-image regression suite
(``tests/integration/test_autonomous_nav.py``) and the structural-invariants
test (``test_image_library.py``) run on those sidecars.
``tests/integration/test_cmatrix_frames.py`` measures the oops-from-SPICE flip
on a real frame of this instrument and checks it against the identity.
``tests/integration/test_ck_round_trip.py`` asserts that a frame of this
instrument fits no camera rotation, records a corrected attitude alongside its
uncorrected one, and is not omitted as ``rotation_unsupported``.

**Simulator guard scenes.** The ``full_frame_cameras`` scene class (see
:ref:`sim-full-frame-cameras`) holds three scenes of this instrument, each at the
full 800 px frame with a twist of -0.0526 degrees, measured on 7 of the 18 frames.
The measurement on all 18 frames gives -0.0578 degrees. Simulated skies of
this camera are about four times quieter than real ones, so each scene plants
the measured sky noise of 0.96 DN in place of the catalog's read noise.

- ``gossi_star_field``: two bright stars among 14 fainter ones at 1.6 s, offset
  257 px, the size of the library's scattered-light frames. Every star in view
  saturates. The navigator matches 11 stars and lands 0.03 to 0.06 px off over
  24 draws, and 0.028 px off without the twist.
- ``gossi_star_field_short_exposure``: the same field at 0.1 s, the exposure of
  the real Pleiades frames, which navigate on three stars. At this exposure the
  navigator's star limit on a simulated frame, from the star photometry, is V 9.0. It
  matches 11 stars and lands 0.0005 to 0.082 px off over 24 draws, and 0.048 px off
  without the twist. The real
  frames are from 1990 and read about 1.3 mag fainter than the 1992 frames the
  zero point follows, so the scene checks the short-exposure path rather than
  copying those frames.
- ``gossi_disc``: a moon 240 px across, offset 286 px, as bright as Europa in a
  real frame at 27 degrees phase. The answer lands 0.23 to 0.25 px off with the twist
  over 24 draws. Without the twist the committed draw lands 0.11 px off. On a Lambert
  surface the answer lands 0.24 to 0.26 px off with the twist over the same draws, and
  the committed draw lands 0.17 px off without it. The navigator's template is a Lambert
  disc (see :ref:`sim-photometric-laws`). On each draw, the lunar-Lambert surface puts
  the answer 0.22 to 0.24 px from where a Lambert surface puts it, more than the twist
  moves it (0.14 px on the committed draw).
  The middle of the simulated disc reads 120 DN above the sky, where the real one
  reads 105 DN, because the real Europa brightens toward its limb more than the law
  does. The scene takes about 20 seconds to navigate, because the search window
  reaches 350 px. It is exposed for 2.15 ms, because the clear filter's rate
  at 5.2 AU saturates a disc of that brightness at 0.1 s.

**Mixed-defect guard scene.** ``gossi_ict_moon`` in the ``mixed_defects`` scene
class (see :ref:`sim-mixed-defects`) is a full frame, exposed for 3.4245 ms, of a moon
400 px across with
the camera's chain and its fitted cosmic rays on, lossy compression, and a band of
lost 8-line compression slices. In the metadata indexes of GO_0017, GO_0019, and
GO_0023, 1,318 of 1,865 frames use the camera's lossy codec, at a median
compression ratio of 9.5. In a sample of 40 of those frames showing a moon, 34
have zero bands in multiples of 8 lines. Most of them are frames cut short at the
top or bottom, and 10 lose bands of 8 to 24 lines inside the frame or at its top
edge. The three moon-filled frames the scene follows each lost one band of 3 or 4
slices.

The simulator has no model of the lossy codec, so the scene uses the generic one
with a step of 4 DN. That step keeps the contrast across block edges inside the
disc close to the contrast inside the blocks (1.01 to 1.05 times as large), as on
the real frame the disc follows (1.00); a step of 8 DN raises it to 1.8 to 2.0. The
simulator also cannot plant exactly one band of slices that starts on any slice.
The scene loses whole bands of three slices on a 24-line grid instead, a random
number of them with one expected, so some seeds lose none and some lose two. On the
committed seed one band crosses the middle of the disc.

The scene plants a 260 px offset and the camera's twist. Over 24 draws the fused answer
lands 0.36 to 0.41 px off, toward the Sun. It is at medium confidence on 23 draws. On
random seed 1212, whose band of lost slices covers the bottom limb, it is at low
confidence. The disc correlation lands 0.15 to 0.17 px off and the limb fit 0.57 to 0.62
px off. A band of lost slices crosses the disc on 14 draws. The blob technique flags its
answer on 13 of them, all but random seed 1212, where it lands 1.7 px off without
flagging it. On the other 10 draws, where no band of lost slices crosses the disc, it
lands 2.56 to 3.09 px off without flagging it.

The scene's body is drawn with the lunar-Lambert law, and the navigator's body template
is a Lambert surface (see :ref:`sim-photometric-laws`). A body drawn as a Lambert surface
gives smaller errors over the same 24 draws. The fused answer lands 0.15 to 0.24 px off.
Draw by draw, that is 0.17 to 0.24 px nearer than on the lunar-Lambert surface. It is at
medium confidence on every draw. The disc correlation lands 0.07 to 0.10 px off on every
draw, including the 14 whose band of lost slices crosses the disc. The limb fit lands
0.35 to 0.52 px off. Draw by draw, that is 0.05 to 0.25 px nearer than on the
lunar-Lambert surface. It does not flag its answer on any draw. The blob technique flags
its answer on the same 13 draws, and lands 3.40 to 4.80 px off without flagging it on
the other 11.

On the Lambert surface, taking the twist out of the scene moves the fused answer by at
most 0.060 px, and taking the compression out moves it by at most 0.050 px. The twist
and the compression account for only a few hundredths of a pixel of its 0.15 to 0.24 px
error.

**Unit tests.** ``tests/spindoctor/inst/test_inst_galileo_ssi.py`` pins the
star limit: its value at 1 s through CLEAR at 10K, 2.5 mag per factor of ten in
exposure, the shift of another gain state and of a filter, and ``-inf`` for a
non-positive exposure. It pins the refusal of a filter that the camera block lacks,
of a label without a known gain state or telemetry format, and of a camera block
without star photometry, and it pins the star sigma. It also pins an empty ``filters``
entry when the host does not give a filter.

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

**Backplanes.** Nothing instrument-specific in the stage itself. A navigated
image records a corrected C-matrix and the stage takes the C-matrix path;
``no_cmatrix_rotation_fitted`` is not counted, since no rotation is fitted.

**Mosaics.** As for backplanes.

**Statistics.** Nothing particular.
:func:`~spindoctor.cli.stats.report_sections.resolve_offset_limit` reads
``instruments.galileo_ssi.extfov_margin_vu`` from the flat section, and since the value is
not a size-keyed table the recorded image height is not consulted. The report's
image-name rule is the extension-stripped stem with nothing further removed,
since this instrument's product names carry no suffix.

Open items
==========

* Every value marked ``# PLACEHOLDER`` in ``config_210_instruments_gossi.yaml``:
  ``blank_max_dn``, ``noisy_threshold_dn``, and the ``mag_offset_table`` entry.
* The 1990 cruise star frames read 0.4 to 1.7 mag fainter than the 1992 frames at
  the same settings, and the cause is not known. The star limit uses the 1992 scale.
* The filter offsets are the published solar filter factors, which the few stars
  measured through filters do not confirm.
* The simulator's filter throughputs are the published ground calibration, and real
  frames read ``IR-8890`` and ``IR-9680`` about 1.5 times brighter, and ``IR-7560``
  about 1.14 times brighter, relative to ``GREEN`` (see :ref:`the filter throughputs
  <gossi-filter-throughputs>`).
* ``from_file`` carries a TODO saying the extended-FOV margin branch belongs
  somewhere shared.
* The simulator's PSF wing is not determined by the 1992 star frames, and the
  kernel's form misfits them. It rests on stars taken at the 100K gain state; the 9
  clean stars at 10K fit a larger wing, which needs more short exposures at 10K to
  confirm.
* On the 1992 Pleiades sequence, camera motion smears stars by 0.7 to 2 px at 0.2 s
  and by 1 to 10 px at 0.8 s. The simulator does not draw that smear.
