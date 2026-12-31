============
Voyager ISS
============

Overview
========

The Voyager Imaging Science Subsystem is two spacecraft each carrying a narrow
angle and a wide angle vidicon camera, which SpinDoctor navigates across the
whole PDS3 archive: the Jupiter and Saturn encounters of both spacecraft and
the Uranus and Neptune encounters of Voyager 2. The two spacecraft differ in
their SPICE identities, in one photometric correction, in each camera's star
brightness, star limits, and star width, and in the identifiers they write into
metadata; everywhere else they are handled identically, and the sections below
mention a spacecraft only where they actually differ.

Pipeline support
================

* **Navigation** -- supported, both spacecraft and both cameras.
* **Corrected-pointing C-kernels** -- supported, as ``sd_create_ck vgiss``
  (see :doc:`/user_guide/user_guide_ck_kernels`). The segments carry one
  constant attitude, and the reader that loads Voyager images does not see
  them: see `Corrected-pointing C-kernels`_.
* **Backplanes** -- supported.
* **Mosaics** -- supported, body and ring.
* **PDS4 bundles** -- not supported. ``sd_create_bundle``
  (:doc:`/user_guide/user_guide_pds4_bundle`) stops with a message saying that the
  dataset does not produce PDS4 bundles.
* **Simulator** -- supported, under four instrument keys, one for each spacecraft and
  camera: ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``.
* **Statistics** -- supported.

Datasets and image selection
============================

**Dataset names.** ``vgiss``, with the alias ``vgiss_pds3`` for the same
dataset. Both are case-insensitive. There are no sub-datasets: one dataset
covers both spacecraft and all four encounters.

**Volumes.** Six ranges, one per spacecraft and encounter:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Encounter
     - Spacecraft
     - Volumes
   * - Jupiter
     - Voyager 1
     - VGISS_5101 - VGISS_5120
   * - Jupiter
     - Voyager 2
     - VGISS_5201 - VGISS_5214
   * - Saturn
     - Voyager 1
     - VGISS_6101 - VGISS_6121
   * - Saturn
     - Voyager 2
     - VGISS_6201 - VGISS_6215
   * - Uranus
     - Voyager 2
     - VGISS_7201 - VGISS_7207
   * - Neptune
     - Voyager 2
     - VGISS_8201 - VGISS_8210

Asking for a volume outside those ranges is an error rather than an empty
result.

**Holdings layout.** Images are read from the ``volumes/`` subtree:

.. code-block:: text

   $PDS3_HOLDINGS_DIR/volumes/VGISS_6xxx/VGISS_6101/data/...
   $PDS3_HOLDINGS_DIR/metadata/VGISS_6xxx/VGISS_6101/VGISS_6101_index.lbl

The volume set directory takes the volume's first digit: ``VGISS_5xxx``,
``VGISS_6xxx``, ``VGISS_7xxx``, or ``VGISS_8xxx``.

**Which product is navigated.** The geometrically corrected product, and only
that one. The image files are VICAR. PDS3 is the archive organization around
them. Each volume carries ``_RAW``, ``_CALIB``, and ``_GEOMED`` products for
each frame. The dataset navigates ``_GEOMED`` and **silently skips** the other
two, so an image count from a volume listing will not match the number of
images a run considers. The filespec is
``DATA/Cddddddd/Cddddddd_GEOMED.LBL``, matched uppercase, which is the
archive's own convention.

**Image names.** A name is ``C`` followed by seven digits -- the Flight Data
Subsystem count. Product suffixes and extensions are stripped before the name
is validated, so all of these name the same image:

.. code-block:: text

   C1636338
   C1636338_GEOMED
   C1636338_GEOMED.IMG

Names given on the command line, or in an ``--image-file-list`` file, are
matched case-insensitively. Filespecs given in an ``--image-filespec-csv`` file
are parsed as archive filespecs, so their ``_GEOMED.LBL`` suffix must be
uppercase; one that is not is skipped.

**Image numbering, and the range-selection caveat.** The image number is the
seven-digit FDS count, and it **restarts per spacecraft and per encounter**.
The volume order interleaves the two spacecraft, and Voyager 2's Neptune counts
roll over below Voyager 1's Jupiter counts, so an image-number range can match
frames in any volume. The dataset therefore declares image numbers
non-monotonic across volumes and no volume-level early exit is possible:
``--first-image-num`` and ``--last-image-num`` still filter correctly, but they
scan every requested volume rather than stopping once the range is passed. On a
whole-archive run that is the difference between reading one PDS3 index and
reading all eighty-seven. Restrict the volumes as well when the frames wanted
are known to sit in one encounter.

**Cameras and instrument-specific flags.** Two cameras per spacecraft, reported
as ``NAC`` and ``WAC``. The Voyager PDS3 indexes carry no instrument identifier
column, so the camera is read from ``INSTRUMENT_NAME``, whose values spell it
out as ``NARROW ANGLE CAMERA`` and ``WIDE ANGLE CAMERA``. This instrument adds
no selection flags of its own; the shared PDS3 options are the whole surface,
and there is no camera filter.

**Grouping.** None.

**Examples.** These invocations run ``sd_offset``
(see :doc:`/user_guide/user_guide_navigation_running`).

.. code-block:: bash

   # One image by name
   sd_offset vgiss C1636338

   # One volume
   sd_offset vgiss --volumes VGISS_6101

   # Two volumes of one encounter, which is also how a number range is
   # kept from scanning the whole archive
   sd_offset vgiss --volumes VGISS_5101 --volumes VGISS_5102 \
       --first-image-num 1500000 --last-image-num 1600000

Image data and units
====================

**Units.** I/F. The GEOMED products are archived as scaled integers, and the
loader converts them. The data are multiplied by the reflectance scaling factor
of the image's PDS3 label. An image read without its label uses the factor its
VICAR header states, as ``FOR (I/F)*10000., MULTIPLY DN VALUE BY`` followed by
the factor, divided by 10000.

**The Voyager 1 corrections.** The archive's documentation gives three
corrections to the Voyager 1 factors in the VICAR headers: a factor of 3.345 for frames taken at
Saturn, where the calibration computed I/F as though every image had been taken
at Jupiter's distance from the Sun, 40 for the SODIUM filter, and 12.5 for the
CH4_U filter. The label's factor already includes them, and the factor of an
image read without its label has them applied, so a Voyager 1 Saturn frame's
I/F is the corrected one either way.

**Saturation.** The configuration records a 255 DN ceiling, the 8-bit ADC
limit, but that is a raw-DN quantity and the navigated product is in I/F. As
with any calibrated-I/F input, no per-pixel saturation mask is built and no
saturation threshold applies: the reported saturation fraction is always zero
and the early-out that abandons a fully overexposed image never fires. There is
no raw Voyager product the pipeline can navigate instead.

**Stars.** The faintest catalog star the navigator looks for depends on the
camera, the exposure, the filter, and the gain state. At 1 s through the clear
filter at low gain it is magnitude 9.6 for the Voyager 2 narrow-angle camera, 7.4 for
the Voyager 2 wide-angle camera, 9.1 for the Voyager 1 narrow-angle camera, and 6.8
for the Voyager 1 wide-angle camera. These limits lie 2 magnitudes past the faintest
star each camera reliably shows. That brightness was measured for the two Voyager 2
cameras and is scaled from them for Voyager 1. The search reaches 2 magnitudes past it
because the measurement is good only to about half a magnitude, and because published
navigation of Voyager images reached stars about 2 magnitudes fainter. Each factor of
ten in exposure reaches 2.5 magnitudes deeper, high gain reaches about 1.5 magnitudes
deeper, and the other filters reach 0.7 to 5.4 magnitudes less deep than the clear
one. The navigator expects a star's light to spread with a Gaussian sigma of 1.2
pixels on the Voyager 2 narrow-angle camera, 1.1 pixels on the Voyager 2 wide-angle
camera, 1.1 pixels on the Voyager 1 narrow-angle camera, and 1.2 pixels on the
Voyager 1 wide-angle camera. For each Voyager 2 camera the star width, how bright a
star reads through the clear filter at low gain, and the faintest signal that the
camera shows were measured on star fields where the stars alone fixed the pointing. The other
filters and high gain follow from the published calibration of Benesh and Jepsen
(1978), because too few of the stars in those fields were taken through them to
measure. Only one Voyager 1 frame could be fixed that way, so the Voyager 1 limits
are scaled from Voyager 2's by the cameras' sensitivities measured before launch. The
Voyager 1 star width was measured on frames where a looser agreement among at least
two stars fixed the pointing: 23 stars on 8 narrow-angle frames and 135 stars on 23
wide-angle frames, all of exposures under 100 seconds.

**Simulated sky.** A simulated frame with the camera's noise turned on takes its own sky
level, drawn from the spread of levels measured on the camera's real frames. Its sky also
changes smoothly across the frame, typically by 1 to 2 DN from its darkest to its
brightest part, and the change is drawn anew for each frame. A scene can set the frame's
sky level in DN with ``detector.calibrated_sky_dn``
(:doc:`/user_guide/user_guide_simulated_images`).

**Missing pixels.** The marker is ``0``.

**Classification thresholds.** An image whose data stays below 1.0e-4 in I/F is
classified blank and not navigated; one whose noise estimate exceeds 0.005 in
I/F is classified noisy. An image is no longer clean once more than 30% of its
pixels are missing or more than 80% are overexposed.

**Provisional values.** The blank and noisy thresholds, the expected-noise and
read-noise figures, and the magnitude-offset table are all placeholders
awaiting calibration. The I/F scaling read from each label is a measurement;
the thresholds it is judged against are not yet.

Field of view and geometry
==========================

**Extended-FOV margins.** A margin of ``[400, 400]`` pixels, declared for an
image size of 1000, which is what a GEOMED product is. It is generous because
the reconstructed attitude carries real per-frame error, and it is the largest
offset a search can find. The margin table has no entry for any other image
size, so an image of another size cannot be loaded. A lone star, which no other star
checks, is believed only inside the ellipse reaching 0.6 of the margin along each axis.

**Camera rotation.** Rotation fitting is **off**, and that is a cost decision
rather than a statement that there is nothing to fit. These cameras do carry
per-frame rotation residuals, which the measurements below quantify; fitting
them per frame is too slow to enable across the archive. What a user sees is a
two degree of freedom offset, ``(dv, du)``, with a real per-frame twist
absorbed into the translation rather than reported. The setting is worth
revisiting whenever the rotation search becomes fast enough.

**Measured twist.** The twist is **frame-varying** on the three cameras that
have a measurement, which is the regime no static kernel correction can fix. In
each case the frame-to-frame scatter is well above the threshold at which a
twist counts as one common value.

.. list-table:: Measured twist
   :header-rows: 1

   * - Camera
     - Frames
     - Mean twist (degrees)
     - At the field corner (pixels)
     - Scatter at the corner (pixels)
   * - Voyager 1 wide angle
     - 4
     - +0.450 +/- 0.009
     - 5.55
     - 0.28
   * - Voyager 2 narrow angle
     - 19
     - +0.042 +/- 0.003
     - 0.52
     - 0.61
   * - Voyager 2 wide angle
     - 20
     - +0.210 +/- 0.004
     - 2.59
     - 0.86

The Voyager 1 narrow angle camera is unmeasured: its four star frames lock, but
too few stars on each can be measured.

**Residual distortion.** Consistent with the resampled vidicon geometry, the
residual distortion is several tenths of a pixel, against a high
centroid-and-astrometry floor of 0.25 to 0.32 pixels. On the Voyager 1 wide
angle camera the radial term moves a star by about -0.45 pixels at mid-field and
+0.55 pixels at the farthest measured star. On the Voyager 2 narrow angle camera
it is under 0.1 pixels out to 0.7 of the way to the corner. On the Voyager 2
wide angle camera, the 16 frames with a residual below twice the median give
-0.22 pixels at mid-field and +0.68 pixels three quarters of the way to the
corner. The non-radial part does not separate from the floor on any of
the three cameras. These figures are of low confidence.
See :doc:`/fov_distortion_report/fov_distortion_report` for the coefficients,
the method, and the figures.

Metadata fields
===============

Beyond the keys every instrument writes -- image path and name, the start,
midtime, and end of the exposure in UTC and in TDB seconds, the image shape,
the camera, the exposure time, and the instrument host and instrument LIDs --
a Voyager ISS record carries one filter entry in ``filters``. Its
``instrument`` is ``vgiss`` and its ``camera`` is ``NAC`` or ``WAC``. It writes
no ``shutter_mode``, since its labels carry none.

It writes the spacecraft-clock fields ``start_time_sclk`` and ``end_time_sclk``
from the start and stop counts of the PDS3 label beside the image. The start
count lies near the shutter opening, but the stop count is the count of the
frame the image was read out in, which can come minutes after the shutter
closed. The two do not bracket the exposure, so ``midtime_sclk`` is null. Both
are counts of the clock's leading field, the first five digits of the image
number: one unit is 48 minutes, 60 frames of 48 seconds, each 800 lines of 60
milliseconds, and the frame and the line are a fraction of it. The ``times``
block's clock strings are computed from the exposure times and can differ from
these counts by minutes. It writes none of ``sampling``, ``gain_mode``,
``description``, or ``observation_id``.

The two LIDs vary by spacecraft and camera, and are the one place the metadata
distinguishes the two spacecraft. The instrument host LID is
``...:instrument_host:spacecraft.vg1`` or ``...:spacecraft.vg2``, and the
instrument LID is ``...:instrument:vg1.issn``, ``vg1.issw``, ``vg2.issn``, or
``vg2.issw``. Which spacecraft took a frame is read from the instrument host
given in its own labels, not from the volume it sits in.

Corrected-pointing C-kernels
============================

**What is corrected.** The corrected object is the **scan platform**, which is
**-31100** for Voyager 1 and **-32100** for Voyager 2. A corrected kernel
carries the platform attitude the navigation implies, so no camera frame is
fabricated and no frame kernel has to change. Segment time tags are encoded
against spacecraft clock **-31** or **-32** respectively; the clock is not
derivable from the object by arithmetic, and each object states its own.

**The image reader does not see the corrections.** The reader that loads a
Voyager image, the rms-host-voyager package, looks up the scan platform's
pointing at the image's own clock count, the one in its file name, and accepts
only a record within 1.2 seconds of it. That count is the frame the image was
read out in, which can come minutes after the shutter closed. A corrected
segment covers the exposure itself, from the shutter opening to its closing, so
an image loaded with corrected kernels furnished gets its original pointing
whenever that count lies outside the exposure and more than 1.2 seconds from
the end of a corrected segment. Within 1.2 seconds of a segment's end, the
lookup can still select the corrected record. The
corrections serve a consumer that evaluates the scan platform's attitude itself
at the exposure midtime. A consumer that loads images through the reader needs
the recorded pointing applied afterward. SpinDoctor's backplane stage and mosaic
programs apply the recorded corrected C-matrix first, and apply the pixel offset in
the metadata document only when the record's C-matrix is unusable or refused. The offset is relative to the SPICE kernels that were
furnished when the image was navigated.

The camera frames the correction is measured in are ``VG1_ISSNA``,
``VG1_ISSWA``, ``VG2_ISSNA``, and ``VG2_ISSWA``. One ``sd_create_ck vgiss`` run
covers both spacecraft and writes segments for whichever objects its images
name.

**Running it.**

.. code-block:: bash

   sd_create_ck vgiss \
       --nav-results-root /data/nav/results \
       --kernel-dir $SPICE_PATH/Voyager \
       --kernel-dir $SPICE_PATH/Voyager/SCLK \
       --kernel-dir $SPICE_PATH/Voyager/FK \
       --kernel-dir $SPICE_PATH/Voyager/CK \
       --output-dir /data/nav/ck

Directories are not searched recursively, so a holdings tree that keeps its
kernels in per-kind subdirectories needs one flag per subdirectory. Both
spacecraft's clock and frame kernels must be present when the run's images
span both.

**Baseline kernel naming.** Voyager basenames declare no kernel class. The
holdings hold one kind of C-kernel and nothing in a basename says how its
pointing was made, so every candidate is unclassified and, when more than one
reproduces an image's attitude, the tie-break falls through to the
lexicographically greatest basename. That is a deterministic choice among
candidates that agree on the attitude, not a quality judgment.

**What a segment records: one constant attitude.** The navigated attitude comes
from a single tolerance-snapped pointing lookup that is constant across the
exposure, so a corrected segment carries **that one attitude, constant across
its window, with zero angular velocity**. There is nothing to interpolate
between the records, and therefore no interpolation error at all: every epoch
inside a Voyager segment is exact.

The zero angular velocity is a measurement rather than an omission -- zero is
what a constant attitude's angular velocity is -- and it is written explicitly
rather than declared absent, because a segment declaring no angular velocity is
skipped by SPICE for ``ckgpav`` and ``sxform``, which would answer those calls
from the uncorrected original instead.

**Angular velocity in the baselines.** None of the nine -31100 and -32100
segments in the local baselines carries angular velocity. That does not matter:
a frozen segment never reads its baseline's attitude history, and writes its
own zeros.

**Omission reasons this instrument produces.** ``not_eligible`` and
``no_reproducing_baseline``. ``rotation_unsupported`` never appears, because
rotation fitting is off. ``botsim_loser`` cannot appear, since it needs two
cameras exposed at once and a Voyager exposure uses one.
``baseline_coverage_gap`` cannot arise from segment building either, since a
frozen segment never reads the baseline at its record epochs.

**A case that produces** ``no_reproducing_baseline``. The reader finds an image's
pointing record at the image's own clock count, within 1.2 seconds, and carries nothing
from one image to the next. The check that picks a baseline kernel looks up the
pointing near the exposure midtime instead. Where no record it finds there has the
attitude the navigation recorded, as when the only one is another image's with a
different attitude, no kernel reproduces that attitude, and the image is refused
rather than corrected against a baseline it did not use.
Its pixel offset in the metadata is unaffected.

**Interpolation error.** None, for the reason above. A Voyager segment
reproduces its corrected attitude exactly at every epoch it covers, not only at
its record epochs.

Known limitations
=================

* Only the geometrically corrected products are navigated, and the raw and
  calibrated products in the same volumes are skipped without being reported.
* No saturation mask is built and the reported saturation fraction is always
  zero, with no raw product available to navigate instead.
* Image-number range selection cannot skip volumes, so a whole-archive number
  range reads every volume's PDS3 index.
* The per-frame twist these cameras carry is real and is not fitted; it is
  absorbed into the reported translation. The Voyager 1 wide angle measurement
  is over five pixels at the field corner.
* The residual distortion is not removed, and its measurement floor is high
  enough that the numbers themselves are of low confidence.
* The Voyager 1 narrow angle camera has no twist or distortion measurement:
  too few stars can be measured on its star frames. The Voyager 1 wide angle
  measurement rests on four frames.
* The Voyager 1 star limits are scaled from Voyager 2 rather than measured, and the
  Voyager 1 narrow-angle star width rests on 8 frames.
* The simulator's Voyager 1 narrow angle camera carries the Voyager 2 narrow angle
  distortion parameters as a stand-in, for want of a measurement of its own. The two
  cameras are the same telescope design on the two spacecraft.
* By default the simulator draws Voyager 2 stars with each camera's point-spread
  function as measured on its own star frames, including the blur of the archive's
  resampling. A simulated star is round and has the same core at every brightness. A
  real star is 1.2 to 1.7 times longer than wide, and its core grows wider as the star
  gets brighter. The Voyager 1 cameras use an estimate, because too few Voyager 1 star
  frames could be pointed by their stars.
* PDS4 bundles are not generated.

References
==========

* The VGISS_xxxx volumes' ``document/`` directory on the PDS Ring-Moon Systems
  Node, which carries the ISS instrument description, the GEOMED processing
  description, and the volume ``*_index.lbl`` column definitions this pipeline
  reads.
* B. A. Smith et al., "Voyager Imaging Experiment", *Space Science Reviews* 21,
  103-127 (1977).
* :doc:`/fov_distortion_report/fov_distortion_report` -- the measured twist and
  residual distortion quoted above.
