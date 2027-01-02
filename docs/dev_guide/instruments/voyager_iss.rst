============
Voyager ISS
============

Code map
========

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Piece
     - Where
   * - Obs class
     - :class:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS`, registered
       under the instrument name ``vgiss``
   * - DataSet class
     - :class:`~spindoctor.dataset.dataset_pds3_voyager_iss.DataSetPDS3VoyagerISS`,
       registered under ``vgiss`` with a ``vgiss_pds3`` alias
   * - Config block
     - ``voyager_iss`` in ``config_220_instruments_vgiss.yaml``, one block per camera:
       ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``
   * - Sim instrument keys
     - ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``
   * - Statistics key
     - ``vgiss``
   * - Log key
     - ``other.obs`` governs the image-scoped ``LOAD IMAGE`` section; there is
       no per-instrument logging key
   * - Host
     - ``host_voyager.VoyagerISS``, from the ``rms-host-voyager`` package

One instrument key serves two spacecraft and four cameras. Everything that has
to distinguish them derives the distinction from the image's own label, which is
why the frame identities below are computed per image, and the camera block is
chosen the same way.

Loading the image
=================

:meth:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS.from_file` calls
``host_voyager.VoyagerISS.from_file`` with the file that
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.host_file` chooses: the
image's PDS3 label, so that the host reads the label and the VICAR file together,
or the image file alone if the image has no label.
:meth:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS.label_files`
gives the label of an image such as ``C2783018_GEOMED.IMG`` as the file beside it
with the same name and the suffix ``.LBL``, as a PDS3 volume of Voyager ISS images
places it.
The label gives more than the start clock count. Some VICAR headers have no
usable time, and some give a clock count one or two FDS minutes late, at which
the C kernels have no pointing. The host takes both values from the label.

It also **modifies the pixel data**, in ``_if_data``: the data are multiplied
by the host's ``if_scale`` subfield, the factor that converts the data to I/F.
When the host reads the label, it takes the label's
``REFLECTANCE_SCALING_FACTOR``. When it reads the image file alone, it takes
the factor in the VICAR header's line ``FOR (I/F)*10000., MULTIPLY DN VALUE BY
x``, divided by 10000, and applies the Voyager 1 corrections the archive
documents: 3.345 at Saturn, where the archive's calibration computed I/F as
though the image had been taken at Jupiter's distance from the Sun, 40 for the
SODIUM filter, and 12.5 for CH4_U. The label's factor already includes them, so
the reader does not apply a correction of its own. An image for which no file gives a
factor has no ``if_scale``, and the load raises ``ValueError``. Refusing is
right here: silently skipping the scaling would produce a frame in the wrong
units that every threshold downstream would then judge.

Beyond that it reads the camera's block, ``instruments.voyager_iss.vgiss_<digit>_<nac or wac>``,
chosen by the host's ``spacecraft`` subfield and the oops detector, and resolves the
extended-FOV margin from the size-keyed table by ``obs.data.shape[0]``. That
table has exactly one entry, for size 1000, which is what a geometrically
corrected product is; an image of any other size raises ``KeyError`` from the
margin lookup rather than loading with a wrong margin.

Label and index dependencies
============================

**Host subfields read.**

* ``if_scale`` -- the I/F scaling factor. Missing stops the load.
* ``spacecraft`` -- the integer ``1`` or ``2``, which the host gives for every
  image. This one value decides the SPICE frame names, the CK object, the
  spacecraft clock, and both metadata LIDs; the ``spacecraft_digit`` property
  gives it as text.
* ``planet`` -- the planet of the encounter, written to the load log.
* ``filter`` -- for the single ``filters`` entry. The host leaves it out when no
  label gives a filter, and then ``filters`` is empty.
* ``spacecraft_clock_start_count`` and ``spacecraft_clock_stop_count`` -- the
  clock counts, spelled as the PDS3 label spells them. The VICAR header gives
  only the stop count, so the start count comes from the label.
  The start count lies near the shutter opening, but the stop count is that of
  the frame in which the image was read out, with the line field ``001``, which can
  come minutes after the shutter closed.
* The ``exposure_start_sclk``, ``exposure_midtime_sclk``, and
  ``exposure_end_sclk`` subfields, the clock readings at the exposure's start,
  midtime, and end. The host computes them from the exposure times. All five
  clock subfields are recorded as the host gives them, as text, through
  :func:`~spindoctor.obs.obs_inst.host_clock_facts`, and a subfield not given by the
  host is ``None``.

:meth:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS.get_public_metadata`
refuses a detector that is neither ``NAC`` nor ``WAC``, because the instrument
LID encodes the camera and a malformed LID must never reach a PDS4 label.

**Index columns.** ``_INDEX_COLUMNS`` is ``FILE_SPECIFICATION_NAME``.

``_INDEX_CAMERA_COLUMNS`` is ``('INSTRUMENT_NAME',)``, because the Voyager
indexes carry no ``INSTRUMENT_ID`` column. The keys of ``_INDEX_CAMERA_MAP``
are correspondingly prose:

.. code-block:: python

   {'NARROW ANGLE CAMERA': 'NAC', 'WIDE ANGLE CAMERA': 'WAC'}

Values are upper-cased and stripped before the lookup, and an unmapped value is
reported as unknown rather than passed through.

**Filespec parsing.** ``_get_label_filespec_from_index`` requires the index
value to end ``.LBL`` and passes it through unchanged.

``_get_img_name_from_label_filespec`` requires exactly three levels, a leading
``DATA``, and an 8-character range directory beginning ``C``. Then comes the
product filter that shapes the whole dataset: a name not ending
``_GEOMED.LBL`` returns ``None`` and is **skipped silently**. Each volume
carries ``_RAW``, ``_CALIB`` and ``_GEOMED`` products per frame, so two thirds
of the index rows are dropped this way by design, and an image count taken from
a volume listing will not match the number of images a run considers.

``_img_name_valid`` is permissive, because users list product file names rather
than image names: it upper-cases, strips anything from the first ``.`` and then
anything from the first ``_``, and validates the remaining ``Cddddddd`` core.
So ``C1234567``, ``C1234567_GEOMED``, ``C1234567_CALIB`` and
``C1234567_GEOMED.IMG`` all validate to the same image. ``_extract_img_number``
is the seven digits after the ``C``.

**Monotonicity.** ``_IMG_NUM_MONOTONIC_ACROSS_VOLUMES`` is set to ``False``.
Flight Data Subsystem counts restart per spacecraft and per encounter; the
volume order interleaves the two spacecraft, and Voyager 2's Neptune counts
roll over below Voyager 1's Jupiter counts. An image-number range can therefore
match frames in any volume and no volume-level early exit is possible, at the
cost of scanning every requested volume.

Configuration block
===================

One section holding a block for each of the four cameras, ``vgiss_1_nac``,
``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``. Each camera's optics and vidicon
are its own, so each block states every value itself, even where the number is the same
in all four.

``data_units`` is ``calibrated_if``, so the block carries what a calibrated camera
block carries (see :ref:`config-camera-blocks`): the ``image_quality_thresholds`` are
``blank_max_if`` and ``noisy_threshold_if``, and the ``noise`` block holds only
``marker_value: 0``. The pipeline navigates the scaled I/F product, so
``NavOrchestrator._build_saturation_mask`` returns an empty mask for this instrument as
for any ``calibrated_if`` input. There is no raw product this pipeline can navigate
instead.

Placeholder values, carrying inline ``# PLACEHOLDER`` markers: ``blank_max_if``,
``noisy_threshold_if``, and the ``mag_offset_table`` entry. The ``_sources``
convention is not used in this file.

``fit_camera_rotation: false`` carries a three-line comment saying it is kept
off because rotation fitting is too slow, that the instrument does carry
non-negligible attitude rotation residuals, and that it should be revisited
once the rotation search is fast enough. That comment is the whole rationale
and should move with the flag if the flag moves.

Photometric and PSF calibration
===============================

**Limiting magnitude.** Photometric, from the ``star_photometry`` of the camera's
block (see :ref:`config-camera-blocks`). The Voyager calibration works in DN and does
not convert to electrons, so the rate is in raw DN (``flux_unit: dn``), and the gain
state's entry multiplies it. A star of V magnitude ``m`` puts

.. math::

    \mathrm{DN} = R \cdot 10^{-0.4\,(m + f)} \cdot t_{\mathrm{exp}} \cdot k

in the raw frame, where ``R`` is the camera's ``flux_per_s_vmag0`` (raw DN per
second for a V = 0 star through CLEAR at low gain), ``f`` is the frame's filter's
``filter_mag_offset``, and ``k`` is the ``gain`` entry of its gain state, its DN
factor against low gain. A camera's star limit and star width do not depend on the
readout, so its mode tables have one entry, ``ALL``. The dimmest visible star puts
``min_detectable_dn`` in the frame, and the limit is that star's magnitude plus the
camera's ``search_depth_mag``. The navigator's image is in
I/F, but the limit depends only on the ratio of the rate to ``min_detectable_dn``,
and those share a scale. The filter and the gain state (``LO GAIN`` or ``HI GAIN``,
read as ``LOW`` or ``HIGH``) come from the VICAR label's ``LAB03`` record. A frame is
refused when its label does not give a gain state, or when the camera's tables leave out
its filter or gain state, and the message gives the key path (for example
``instruments.voyager_iss.vgiss_2_nac.star_photometry.filter_mag_offset``). A frame whose exposure
is not positive gets a limit of ``-inf``.

Each of the four cameras searches 2.0 mag past its dimmest visible star. The star
fields measure the limits below only to within 0.5 to 0.7 mag. The published Voyager
navigation figure, V 9.5 for the narrow-angle camera in 0.96 s, is 1.6 to 2.3 mag
deeper than the measured dimmest visible star, so a search of 1 mag would leave out
stars the camera can show.

.. list-table:: Each camera's values, and its limit at 1 s through CLEAR at low gain
   :header-rows: 1

   * - Camera
     - Rate (DN/s)
     - High-gain factor
     - ``min_detectable_dn``
     - Limit at 1 s
   * - Voyager 1 narrow angle
     - 4.52e4
     - 3.92
     - 64
     - V 9.1
   * - Voyager 1 wide angle
     - 2.84e3
     - 3.94
     - 33
     - V 6.8
   * - Voyager 2 narrow angle
     - 6.98e4
     - 4.24
     - 64
     - V 9.6
   * - Voyager 2 wide angle
     - 4.73e3
     - 4.04
     - 33
     - V 7.4

The Voyager 2 rates, detection thresholds, and star widths were measured in 2026 on
star fields of its cruise and encounters, read through the navigator's own reader and
photometered on the raw vidicon frame, against the catalog stars' Johnson V magnitudes
(see :doc:`/dev_guide/dev_guide_navigation_models_star`). Each frame's pointing was found from the stars
alone, by a vote over star and peak pairs refined to a translation and a rotation, and
a frame was kept when three or more stars, each on its own image peak, agreed within
1.5 px and the chance of such a cluster anywhere in the 400 px search window was below
one in a thousand. That kept 38 narrow-angle and 47 wide-angle frames, and one frame
in three was held out of the fit.

- The narrow-angle rate is the fit of 36 stars, 6.98e4 DN per second (+-0.07 mag). The
  wide-angle rate rests on 17 bright stars, 4.73e3 DN per second (+-0.23 mag). Fainter
  wide-angle stars read brighter than that rate predicts, by 0.5 mag at V 8 to 9 and
  1.2 mag at V 9 to 10, which points to a compressive vidicon response at high signal.
- ``min_detectable_dn`` is where a detection-probability curve, fitted to the clean
  stars taken through CLEAR at low gain, reaches 80% of the way from its floor to its
  plateau: 64 +- 17 DN on the narrow-angle camera and 33 +- 19 DN on the wide-angle
  camera.
- Every measured frame is at low gain, so the high-gain factor is the published
  constant ``g`` of Benesh and Jepsen (1978, Table 4-3) for the camera's serial number.
- The filter offsets are 2.5 log10 of each camera's solar filter factors (Benesh and
  Jepsen 1978). A filter or gain state is measured only from 15 or more stars, and only
  CLEAR at low gain has that many. The 4 narrow-angle VIOLET stars, for example, give
  1.68 +- 0.24 mag against the 1.34 in use.
- No camera block gives a ``color_term``, so each camera compares a star's V with its
  limit. Fitted with the rate, the 33 narrow-angle stars with a measured color give a
  color term of +0.18 +- 0.19, which cannot be told from zero. Only 3 of the 17
  wide-angle stars have a measured color: the rest are bright Tycho-2 stars, whose
  color the catalog reduction does not keep.

Voyager 1 gave only one such frame, too few to fit. Its rates are Voyager 2's for
the same kind of camera, scaled by the bench sensitivities Benesh and Jepsen (1978)
measured before launch: the clear, low-gain light-transfer slope in DN per
foot-lambert-second over the solar conversion factor of each serial number. Voyager
1's cameras are S/N 07 (narrow angle) and S/N 06 (wide angle), Voyager 2's S/N 05
and S/N 04, so the narrow-angle rate is scaled by 0.648 and the wide-angle rate by
0.600. Voyager 1 keeps its own filter factors and high-gain constants, and takes
Voyager 2's ``min_detectable_dn``. Like Voyager 2's cameras, it has no color term.

On the held-out Voyager 2 frames, the second-faintest star detected lies a median 0.57 mag
inside the predicted dimmest visible star on the narrow-angle camera, and 0.62 mag
past it on the wide-angle camera, with broad spreads, so the limit carries about half
a magnitude of uncertainty.

``star_min_usable_vmag`` is 0.0: no bright-end cutoff, and saturated stars are
handled downstream.

**PSF.** Each camera's star sigma is its block's ``star_photometry.psf_sigma``, in pixels
of the geometrically corrected image. On Voyager 2 it is the median Gaussian sigma of
stars on frames read out at 5:1: 1.2 px for the narrow-angle camera (53 stars on 15
frames) and 1.1 px for the wide-angle camera (213 stars on 26 frames). A star's core is
about 0.8 px, and platform motion elongates a long exposure. The archive's despike step
cut the cores of some of those stars, which makes them look wider; without them the
medians are 1.21 px (42 stars) and 1.06 px (149 stars), which round to the same values.
The width depends on exposure: the wide-angle camera measures 1.12 px on frames under
100 s, 1.38 px on frames of 100 s and over, and 1.18 px as the median over frames of
all exposures, so its value is a short-exposure value. The narrow-angle frames are mostly
100 s or longer (1.25 px there; 0.99 px from 7 stars under 100 s). Readout mode matters
less: at matched exposure 1:1 is about 0.1 px narrower on the wide-angle camera.

The Voyager 1 values are 1.1 px for the narrow-angle camera and 1.2 px for the wide-angle
camera, each the median over frames of each frame's median sigma (1.12 and 1.22 px; star
medians 1.09 and 1.21 px). They come from 23 stars on 8 frames and 135 stars on 23 frames,
all on frames under 100 s and almost all read out at 1:1. A star counts when the frame's
pointing is fixed by two or more stars agreeing within 3 px, and the star passes the usual
isolation, saturation, smear, and signal-to-noise tests, is detected, has a fitted center
within 3 px of its prediction, a fitted sigma of at least 0.6 px, a fit residual of at
most 0.15, and an axis ratio of at most 2. The despike step below cut the cores of 12 and
62 of those stars; the intact stars alone give frame medians of 1.12 px on both cameras.
The measurement covers 943 of the 3,888 frames in the spacecraft's kernel coverage; the
rest are short body exposures, on which width stars per 250 frames fell 140, 17, 1, 1, so
they were not run. Voyager 1 measures about 0.1 to 0.2 px wider than Voyager 2 at the same
readout and exposure.

**Despiked star cores.** The archive's despike step, which makes the cleaned product that
the calibrated and GEOMED products are made from, takes the sharp core of a faint star for
a spike and replaces its brightest pixels with values near the sky. On 83 Voyager 2
frames, it changed a pixel within 2.5 raw pixels of 23 to 57% of the stars peaking 8 to
100 DN above the sky. Such a star reads up to 44% faint, its fitted width grows by 0.1 to
0.5 px, and its centroid lands about 0.2 px farther from the star's position on the raw
product than an intact star's. The navigator still detects nearly all of them. Putting the
raw core values back into GEOMED left the pointing error the same overall: over the 49
frames navigated within 5 px of the raw stars' pointing, the median error stayed 0.68 px,
with 6 frames better and 6 worse by more than 0.1 px. So the navigator uses these stars as
they are, and the star brightness fits leave them out. The width summary reports each
camera's width over all stars and over intact cores alone; the configured widths are taken
over all stars, the way the navigator meets them. Each camera block's own
``star_psf_sigma``, 3.0 px in all four, is read only by the simulator. ``star_psf_sizes``
is a single ``100: [7, 7]``, so every star gets a 7x7 cutout regardless of magnitude and
regardless of camera.

**Magnitude offsets.** ``fallback_combo`` is ``'CL'`` and the table carries one
entry with a default of 0.0. Both are placeholders.

**Recalibrating.** The measurement tools are in ``util/star_photometry``; its Voyager
frame selection and the fit are described in its module docstrings. The Voyager
measurement flags each star whose core the archive's cleaning changed (raw against
cleaned pixels around the star's position; the despike step is the main cause), and the
fit leaves flagged stars out of the aperture correction, the star brightness, and the star
width while keeping them in the detection limit. A star outside the tiepoint mesh has no
position in the raw image, so it is never flagged and the fit keeps it. Rerun the fit on
new star fields, on each camera of each spacecraft, and update that camera block's
``star_photometry`` and its comments together. The simulator's PSF kernels are measured
on the raw frames instead (see PSF kernel under Simulator model). To measure a camera's
kernel, run ``util.star_photometry.voyager_iss_star_limits`` over its star frames, then
run it again with ``--raw-cutouts-from`` on that output, which cuts every pointed
frame's isolated stars out of the raw product and refits each frame's translation and
twist on them. Fit the cutouts with ``fit_psf_kernel`` and carry the result to GEOMED
pixels with ``resampled_kernel``, as that section describes. To measure a camera's wing,
run ``python -m util.star_photometry.voyager_iss_star_psf fit OUT_DIR RECORDS.jsonl ...
--camera NAC`` (or ``WAC``) on star-limit records; ``--max-texp`` lifts the exposure
limit. The summary written by ``fit`` lists each fitted kernel and the form supported by the
stars. It also gives the kernel adopted by ``fit``, the form of that kernel,
and its aperture factor.
``python -m util.star_photometry.voyager_iss_star_psf stretch OUT.json`` measures each
camera's GEOMED stretch and area factor.

Frames, attitude, and rotation fitting
======================================

**Camera frames.** Built per image as ``f'VG{digit}_ISS{obs.camera[0]}A'``,
giving ``VG1_ISSNA``, ``VG1_ISSWA``, ``VG2_ISSNA`` and ``VG2_ISSWA``. The
Voyager frame kernel spells the cameras ``ISSNA`` and ``ISSWA``, so the oops
detector names ``NAC`` and ``WAC`` contribute only their first letter -- an
abbreviation that happens to work and is worth not "fixing".

**CK object and clock.** The host gives them as the ``ck_object_id`` and
``ck_sclk_id`` subfields: -31100 and -31 for Voyager 1's scan platform, -32100
and -32 for Voyager 2's. The attitude computation checks the clock given by
the host against what ``ckmeta`` resolves for the object, so a wrong pairing is
refused instead of producing a self-consistent wrong one. The clock is **not
derivable by arithmetic**: ``-31100 // 1000`` is -32 in Python, which is the
other spacecraft. The C-kernel writer, which reads navigation records rather
than observations, reads the same pair from each image's ``pointing`` block.

**The oops-from-SPICE flip.** The identity, by construction rather than by
measurement, for the reason in the next paragraph.

**Frame evaluation: frozen, not evaluated.** The host does not build this
observation frame from a frame chain. It builds it as

.. code-block:: text

   P . ckgp(ck_id, ticks(clock_count_sclk), 20, 'J2000')
   P = pxform('VGn_SCAN_PLATFORM', camera_frame, 0)

-- a single **tolerance-snapped** pointing lookup, frozen and
time-independent, composed with a constant rotation read at epoch zero. The
host looks the record up at the image's own clock count within a tolerance of
20 ticks (1.2 s): the archive's C kernels stamp each image's record at that
count, which can fall whole FDS minutes after the shutter closed. The host
publishes the ticks it looks at as the ``clock_count_sclk`` subfield, in SPICE's
``scdecd`` text with the partition included, and its tolerance as the
``ck_tolerance_ticks`` subfield, in ticks of 60 ms. It gives both whenever the
count falls in exactly one imaging-period partition; without the count it marks
the frame as not frozen. A ``pxform`` at the exposure midtime does not
reproduce the frame, and in fact does not resolve at all, which an integration test pins.

The C-kernel steps below read ``clock_count_sclk`` from the metadata document's
pointing block, encode it with ``scencd`` against the recorded ``ck_sclk_id``,
and make the host's lookup at those ticks within the recorded
``ck_tolerance_ticks``. A corrected segment stamps a record at those ticks as
well as at the exposure
start, midtime, and stop, so a corrected kernel changes the frame the host builds.

Everything downstream follows from that. The host sets the
``spice_frame_is_frozen`` subfield to ``True`` for such a frame, so
``_frame_identity`` sets ``frozen_oops_attitude=True``, and
``_attitude_baseline`` takes the frozen branch: ``cmatrix_original`` is the observation frame's own attitude, the flip
is the identity by construction, and neither the flip check nor the
across-the-exposure constancy check runs, because there is nothing evaluated to
compare.

**Per-spacecraft variation.** Two spacecraft, two CK objects, two clocks, four
camera frames -- all derived per image from one label character. Nothing in
configuration refers to a spacecraft.

**Rotation fitting.** ``fit_camera_rotation`` is ``false``, and that is **not**
because there is nothing to fit. The distortion analysis measures a
frame-varying twist on both Voyager 2 cameras, with corner scatters of 0.61 and
0.86 pixels, well above the threshold at which a twist counts as one common
value, and the wide angle mean twist is +0.21 degrees, 2.6 pixels at the corner. No
static kernel removes a frame-varying twist. The flag is off for cost, and the
config comment says so.

The flag also decides C-kernel eligibility: leaving rotation fitting off is
what **keeps** this instrument's images eligible for corrected kernels. Turning
it on would make every image ``rotation_unsupported`` and stop the mission's
kernels being produced. Anyone enabling it should expect that trade and decide
it deliberately.

C-kernel specifics
==================

**Baseline structure.** Ordinary type-3 kernels for objects -31100 and -32100,
but a corrected segment does not compose onto them; it takes the frozen path
below.

**Segment construction: the frozen path.** The CK objects are those whose images record
``spice_frame_is_frozen`` as true, and
:func:`~spindoctor.cli.ck.segment.build_segment` branches on that. A frozen
segment carries the corrected midtime attitude repeated at every record epoch,
with an angular velocity of exactly zero and ``avflag = 1``. It **never reads
the baseline's attitude history at all**: no ``delta``, no per-epoch baseline
lookup, no coverage read at the record epochs.

Three consequences follow that are easy to get wrong:

* The zeros are a measurement, not an invention. A constant attitude's angular
  velocity is zero. They are written explicitly rather than declared absent
  because ``avflag = 0`` makes SPICE skip the segment for ``ckgpav`` and
  ``sxform`` and answer from the uncorrected original instead.
* The baseline's own angular-velocity vectors are **not** copied. The
  rigid-attachment argument that licenses copying them does not hold for a
  segment that deliberately drops the baseline's time variation.
* The angular-velocity census is therefore irrelevant for this instrument. None
  of the nine -31100 and -32100 segments in the local baselines carries angular
  velocity, and that changes nothing.

**Reproduction path.** Also the frozen one, and it makes the host's lookup.
:mod:`spindoctor.cli.ck.assignment` encodes the recorded ``clock_count_sclk`` with
``scencd`` against the recorded clock, makes one ``ckgp`` at those ticks within
the recorded ``ck_tolerance_ticks`` (20 ticks), and
composes it with ``pxform(object_frame, camera_frame, 0.0)`` for the fixed
rotation. The judgment compares attitudes, not record identities: a candidate
reproduces an image when that lookup gives an attitude within
``REPRODUCTION_TOL_RAD`` (1e-9 rad) of the recorded ``cmatrix_original``. An image
is omitted as ``no_reproducing_baseline`` when no record within the recorded
tolerance of its clock count has that attitude.

The index widens a frozen-attitude object's coverage by
:data:`~spindoctor.cli.ck.index.SNAPPED_LOOKUP_TOL_TICKS` (80000 ticks), because
the clock count can lie minutes from the exposure the coverage filter measures
from, so that every image the lookup can serve survives the filter and reaches
the reproduction step.

**Rigid-rotation residual.** An exact rigid rotation is not exactly a uniform
tangent-plane shift, and the difference is measured over a 17x17 grid across
the full frame, worst case over eight offset directions, at 50 pixels of total
boresight displacement. On a Voyager 2 narrow angle frame it is 1.29e-8 rad,
which is 1.64e-3 pixels both in the tangent plane and in pixel space. It is
linear in the offset, so quoting it without the offset it was measured at means
nothing. The wide angle camera has no such measurement.

**Where the reader and the writer's lookups meet.** The host makes one lookup, at
the image's clock count within 20 ticks, and builds an unregistered ``Cmatrix``
from the record it finds. When the C kernels lack a record there it returns the
camera's ``SpiceFrame``, which raises when used, and the image does not load.
No lookup is cached across images. The writer makes the same lookup at the same
ticks, so an image is reported as ``no_reproducing_baseline`` when no record
within 20 ticks of its clock count has the attitude it recorded, rather than
corrected against a baseline it did not use.

**Kernel-name class rules.** None. This mission is listed in
``_MISSION_NAME_RULES`` with an empty rule tuple, which records that its
holdings were read and encode nothing rather than that nobody looked. Every
candidate is ``UNCLASSIFIED`` and the tie-break falls through to the
lexicographically greatest basename.

**Omission reasons.** ``not_eligible`` and ``no_reproducing_baseline``.
``baseline_coverage_gap`` cannot arise from segment building, since a frozen
segment reads no baseline at its record epochs.

Simulator model
===============

**Instrument keys.** One key for each spacecraft and camera: ``vgiss_1_nac`` and
``vgiss_1_wac`` for Voyager 1, ``vgiss_2_nac`` and ``vgiss_2_wac`` for Voyager 2. The four
entries sit in ``src/spindoctor/sim/instruments/configs/vgiss.yaml``. Each entry states
every value itself and none takes a value from another, because each vidicon and telescope
is unique. The optical values (the PSF, the residual distortion, the plate scale, the star
zero point, and the vidicon detector values) are per camera. Apart from the Voyager 2
cameras' star zero points and PSF kernels, and the plate scale, they hold the same numbers
in all four entries today, and a comment beside each says where the number comes from and
that it is not yet measured for that camera. The plate scale is the GEOMED pixel's, the pixel field of view in the GEOMED labels of the
PDS Voyager ISS volumes: 1.6186 arcsec (Voyager 1) and 1.6175 arcsec (Voyager 2) on the narrow
angle cameras, and 12.132 and 12.110 arcsec on the wide angle cameras. The published raw
values, 1.908 and 14.256 arcsec, apply to raw frames. The values that do not describe a
camera's optics (the data
units, the navigator link, the readout modes, and the artifact-mode availability) are
repeated in each entry as well, because a shared parent would have to be one of the
cameras. Every
analysis is per camera too: the realism match, the field-of-view distortion, and the
rotation each use one camera's frames. No simulator entry holds a rotation value today.
Each entry is read with the block of its own camera in the ``voyager_iss`` section of the
navigator configuration: ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, and
``vgiss_2_wac``. The realism match compares each camera only with its own library frames.
A library sidecar for a Voyager frame gives its spacecraft (``VG1`` or ``VG2``) beside the
mission and the camera, so the match can tell the four cameras apart. The entry states
``data_units: calibrated_if``, the units of the GEOMED product and of each camera's block,
so a simulated frame is in I/F.

**Realism match.** The match compares each camera with its own library frames (the
2026-12-29 record in ``util/sim_realism/realism_results/``): 5 frames for ``vgiss_1_nac``,
9 for ``vgiss_1_wac``, 8 for ``vgiss_2_nac``, and 8 for ``vgiss_2_wac``. The record leaves
out the one Titan frame. Its matched scene would draw Titan as a hard-limbed body, and the
production body model leaves Titan out. Each matched scene sets its frame's own Sun
distance, and the vidicon DN scale follows it. It also sets its frame's raw dark level
(the raw DN of its dark sky) as its bias, and the noise of the wide angle cameras and of
the Voyager 1 narrow angle camera follows it (see Read noise below). The level is measured
on the frame's RAW, CLEANED, and CALIB products, by the same dark-patch estimator used for
the noise fit (see Read noise). The level is the median of the patches' raw medians, so it
can fall on a half DN. The 8-bit chain rounds the bias with the signal, while the
calibration subtracts the bias as given. The level is therefore rounded to a whole DN,
with a half DN rounded up. Two frames, C1638927 and C1036959, have too few dark patches
for it, and their matched scenes take the camera's bias. Each matched scene also sets its
frame's own calibrated sky level (``detector.calibrated_sky_dn``). The level is the
frame's far-sky level, the median sky at least 40 pixels from every lit pixel.
``util/vgiss_dn_scale/measure_matched_sky.py`` measures it (``far_sky_dn`` in
``util/vgiss_dn_scale/results/matched_sky.json``). Light near a limb ends by 40 pixels on
the matched Saturn frames (see the measurements below). The ``vgiss_1_nac`` frame C3494034
lacks the measurement, and its matched scene draws its level as any scene with the
camera's noise does. The record's entry for each frame in the sky comparison gives the
bias and the sky level stated by its matched scene (``bias_dn`` and
``calibrated_sky_dn``).

The table gives the median of each statistic on the simulated and the real frames.
W1/IQR is the Wasserstein distance between the simulated and the real distributions,
divided by the real distribution's interquartile range. A value near 1 means the
simulated distribution is displaced by about one real interquartile range. The patch
counts are simulated over real. The sky and signal statistics are supported on
``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac`` (8 or more frames), and limited on
``vgiss_1_nac``. The sky statistics come only from patches on dark sky in both frames of
a pair (see Dark-sky ceiling below). The four cameras compare 5 of 5, 8 of 9, 8 of 8,
and 8 of 8 pairs, and ``vgiss_1_wac`` drops the Io frame C1638927, whose real sky is
brightened by Io's light. The ratio of the simulated to the real median sky sigma of a
pair has a median of 1.20, 0.90, 1.51, and 0.73 (quartiles 1.14 to 1.21, 0.86 to 1.03,
1.30 to 1.54, and 0.69 to 0.80). The near-floor fraction and the p95 - p50 spread are
taken from the frames of the longest exposure stratum only (5 s and longer). That
stratum holds 5 frames for ``vgiss_1_wac``, 2 for ``vgiss_2_wac``, 1 for
``vgiss_2_nac``, and 0 for ``vgiss_1_nac``. These two statistics have no W1/IQR.

.. list-table::
   :header-rows: 1
   :widths: 16 24 10 10 10 14

   * - Camera
     - Statistic
     - Simulated
     - Real
     - W1/IQR
     - Patches
   * - ``vgiss_1_nac``
     - Sky noise (I/F)
     - 4.2e-4
     - 3.5e-4
     - 0.086
     - 1021 / 999
   * - ``vgiss_1_nac``
     - Sky level above the floor (I/F)
     - 1.2e-3
     - 1.1e-3
     - 0.23
     - 1021 / 999
   * - ``vgiss_1_nac``
     - Noise at signal (I/F)
     - 4.1e-4
     - 2.9e-4
     - 0.25
     - 3055 / 2989
   * - ``vgiss_1_nac``
     - Constant-row fraction
     - 0.015
     - 0.012
     - --
     - --
   * - ``vgiss_1_nac``
     - Near-floor fraction
     - --
     - --
     - --
     - --
   * - ``vgiss_1_nac``
     - p95 - p50 spread (I/F)
     - --
     - --
     - --
     - --
   * - ``vgiss_1_wac``
     - Sky noise (I/F)
     - 8.3e-5
     - 9.6e-5
     - 0.072
     - 1614 / 1587
   * - ``vgiss_1_wac``
     - Sky level above the floor (I/F)
     - 2.2e-4
     - 3.3e-4
     - 0.11
     - 1614 / 1587
   * - ``vgiss_1_wac``
     - Noise at signal (I/F)
     - 8.6e-5
     - 9.6e-5
     - 0.17
     - 5364 / 5204
   * - ``vgiss_1_wac``
     - Constant-row fraction
     - 0.016
     - 0.013
     - 3.3
     - --
   * - ``vgiss_1_wac``
     - Near-floor fraction
     - 0.033
     - 0.025
     - --
     - --
   * - ``vgiss_1_wac``
     - p95 - p50 spread (I/F)
     - 4.6e-3
     - 7.0e-3
     - --
     - --
   * - ``vgiss_2_nac``
     - Sky noise (I/F)
     - 4.8e-3
     - 3.1e-3
     - 0.34
     - 1594 / 1487
   * - ``vgiss_2_nac``
     - Sky level above the floor (I/F)
     - 0.012
     - 0.013
     - 0.28
     - 1594 / 1487
   * - ``vgiss_2_nac``
     - Noise at signal (I/F)
     - 4.9e-3
     - 4.2e-3
     - 0.087
     - 4762 / 4445
   * - ``vgiss_2_nac``
     - Constant-row fraction
     - 0.017
     - 0.016
     - 3.2
     - --
   * - ``vgiss_2_nac``
     - Near-floor fraction
     - 0.069
     - 0.039
     - --
     - --
   * - ``vgiss_2_nac``
     - p95 - p50 spread (I/F)
     - 1.8e-4
     - 1.9e-4
     - --
     - --
   * - ``vgiss_2_wac``
     - Sky noise (I/F)
     - 9.3e-4
     - 1.3e-3
     - 0.29
     - 1549 / 1288
   * - ``vgiss_2_wac``
     - Sky level above the floor (I/F)
     - 2.8e-3
     - 3.5e-3
     - 0.19
     - 1549 / 1288
   * - ``vgiss_2_wac``
     - Noise at signal (I/F)
     - 9.5e-4
     - 1.1e-3
     - 0.15
     - 4658 / 3853
   * - ``vgiss_2_wac``
     - Constant-row fraction
     - 0.016
     - 0.016
     - --
     - --
   * - ``vgiss_2_wac``
     - Near-floor fraction
     - 0.034
     - 0.027
     - --
     - --
   * - ``vgiss_2_wac``
     - p95 - p50 spread (I/F)
     - 0.025
     - 0.024
     - --
     - --

* Of the statistics in the table, one sits well away from the real frames. The
  constant-row fraction has a W1/IQR of 3.3 on ``vgiss_1_wac`` and 3.2 on
  ``vgiss_2_nac``.
* On these frames the constant rows are the rows of the product's resample border.
* The realism match finds its own stars. They are not the stars used by the PSF fit (see
  PSF kernel below). The median EE50 is 1.29 px simulated and 1.17 px real on
  ``vgiss_1_nac`` (5 and 12 stars), 1.07 and 1.47 on ``vgiss_1_wac`` (28 and 26), 1.12
  and 1.24 on ``vgiss_2_nac`` (33 and 22), and 1.51 and 1.44 on ``vgiss_2_wac`` (18 and
  18).
* Each camera has one diagnostic frame: the first star-dominated frame of its cohort,
  which the full navigator navigates on both the real and the matched side. The table
  below gives the star-field fit's confidence on that frame and its inliers among the
  predicted stars.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Camera
     - Real frame
     - Matched frame
   * - ``vgiss_1_nac``
     - 0.95, 7 of 17 stars
     - does not lock, 1 of 7 stars
   * - ``vgiss_1_wac``
     - 0.94, 7 of 15 stars
     - 0.95, 9 of 12 stars
   * - ``vgiss_2_nac``
     - 0.95, 7 of 19 stars
     - 0.94, 8 of 8 stars
   * - ``vgiss_2_wac``
     - does not lock, 0 of 5 stars
     - 0.60, 3 of 4 stars

The real frames' median sky noise differs by camera by a factor of about 30 (see the
table).
The read noise of each simulated camera is measured on that camera's own frames (see
Read noise below). The realism match sets each frame's bias, which moves the pixel noise
of a wide angle camera or of the Voyager 1 narrow angle camera along its noise law. The
real frames are resampled from the 800 by 800 raw grid onto the 1000 by 1000 GEOMED grid,
which correlates neighboring pixels. The simulator draws the matched scenes as full frames
on the raw grid and resamples them the same way (see Raw grid). The paired-difference
estimate of the sky noise therefore reads the correlated noise on both sides.

The floor of the sky level, the near-floor fraction, and the p95 - p50 spread are taken
over the covered pixels of each frame, on the real and the simulated frames alike. The
covered pixels are those outside the product's resample border, the zero-valued region at
least 3 pixels thick that reaches the frame's edge. A lost line or a truncated line is
thinner than that and stays covered.

The remaining offsets are measured differences. The simulated sky level above the floor
is higher than the real one on ``vgiss_1_nac``, about equal on ``vgiss_2_nac`` (1.24e-2
against 1.31e-2 I/F), and lower on ``vgiss_1_wac`` and ``vgiss_2_wac`` (see the table).
Each camera's simulated sky-spectrum curve lies 0.11 (``vgiss_1_nac``, 5 frames), 0.19
(``vgiss_1_wac``, 8), 0.12 (``vgiss_2_nac``, 8), and 0.30 (``vgiss_2_wac``, 7 real and 8
simulated) real IQRs from its real curve. On every camera the real curve
holds more power than the simulated one in the lowest frequency bin. The simulated and
the real spectra both lack a line near 0.125 cycles per pixel. The entries do not draw
the banding by default.

In the realism match, a frame's sky level is the median of the darkest quarter of its sky
patches. Two measured causes set the real darkest quarter apart from a camera's median
level, and each matched scene draws both.

* Each real frame has its own sky level, which scatters about the camera's median. On
  the wide angle camera of Voyager 1, the sky of the Saturn frames taken with the CH4_JS
  filter at 7.68 s falls from 5.0 to 0.0 DN over the sequence. Light from Saturn does
  not account for it. On the 14 measured frames of the sequence, which include the two
  matched frames, the sky within 10 pixels of a lit pixel stands only 0.1 to 1.4 DN
  above the sky 80 to 160 pixels away. Each matched scene takes its real frame's far-sky
  level (see Realism match above).
* The real sky's darkest quarter lies below the frame's level. The real sky has a
  large-scale pattern, and the darkest quarter of its patches lies below the frame's
  level. On the two Saturn frames, at 1.4 DN, it lies 0.35 to 0.42 DN below. Each
  matched scene draws a pattern of the camera's spreads (see Sky pattern below).

Every column of the table is a median over the compared frames that have a measured DN
scale. The measurement of the matched frames leaves out one ``vgiss_1_nac``
frame (C3494034), because no readable PDS3 index has a CALIB row for it. The darkest
quarters in I/F come from the realism record. The values in DN are the I/F values times
each frame's DN per unit I/F. The fifth column gives the far-sky level less the darkest
quarter, simulated and real. The last column gives each frame's simulated darkest quarter
less its real one, without sign.

.. list-table::
   :header-rows: 1
   :widths: 16 12 12 12 12 18 18

   * - Camera
     - Simulated darkest quarter (I/F)
     - Real darkest quarter (I/F)
     - Simulated darkest quarter (DN)
     - Real darkest quarter (DN)
     - Far-sky level less the darkest quarter, simulated / real (DN)
     - Simulated less real darkest quarter, without sign (DN)
   * - ``vgiss_1_nac``
     - -5.5e-4
     - -3.6e-4
     - -0.57
     - -0.45
     - 0.35 / 0.18
     - 0.20
   * - ``vgiss_1_wac``
     - -7.8e-6
     - -8.4e-6
     - -0.40
     - -0.11
     - 0.42 / 0.18
     - 0.23
   * - ``vgiss_2_nac``
     - 8.3e-4
     - 4.3e-3
     - 0.06
     - 0.28
     - 0.36 / 0.17
     - 0.16
   * - ``vgiss_2_wac``
     - -1.6e-3
     - -1.8e-3
     - -0.16
     - 0.04
     - 0.32 / 0.36
     - 0.36

At the median, a camera's simulated darkest quarter lies 0.16 to 0.36 DN from its real one
(last column). On three cameras the simulated darkest quarter lies about twice as far
below the far-sky level as the real one. The drawn pattern sets most of the simulated
offset (see below). Rendered without the pattern, the compared frames' twins put the
darkest quarter a median of 0.03 DN below the far-sky level, from the noise alone.

Three frames, one from ``vgiss_1_wac`` and two from ``vgiss_2_wac``, lie outside these
two causes.

* On the Voyager 1 wide angle frame of Io through the SODIUM filter at 15.36 s (C1638927),
  Io's light brightens the whole sky. The sky falls from 12.4 DN within 10 pixels of a lit
  pixel to 8.7 DN 320 to 640 pixels away, and the real darkest quarter is 9.8 DN. It lies
  above the camera's dark-sky ceiling (see Dark-sky ceiling below), so the pair is dropped
  from the sky comparison. Its matched scene takes the far-sky level of 10.1 DN.
* On the Voyager 2 wide angle star frame C1036959, the sky lies 33 to 47 DN below 0, and
  the real darkest quarter is -34.8 DN. The far-sky level is -40.6 DN, and the simulated
  darkest quarter, -41.1 DN, misses the real one by 6.3 DN, the most of any frame. The
  dark-sky ceiling bounds a patch only from above, so the pair is compared.
* On the Voyager 2 wide angle frame of Neptune through the ORANGE filter at 7.68 s
  (C1137515), the levels of 74 to 87 DN near Neptune are its limb-darkened disc. The sky
  beside the disc falls from 2.2 DN within 10 pixels of it to 1.1 DN 80 to 160 pixels
  away. The real darkest quarter is 0.71 DN. Its tiles lie 20 to 320 pixels from the
  disc, and their level falls from 1.0 DN at 20 to 40 pixels to 0.21 DN at 160 to 320
  pixels. The matched scene places the disc where the real one lies, 160 px right of the
  frame's center. The dark-sky ceiling drops 8 of the simulated frame's 132
  darkest-quarter patches. Those 8 lie on the disc (see Dark-sky ceiling below).
  The other 124 give a darkest quarter of 0.27 DN, 0.001 DN above the camera's level.
  The real darkest quarter therefore holds light from Neptune on the sky near the disc,
  and the simulated one does not.

Two measurements rule out other causes. The GEOMED product equals a bilinear resample of
the CALIB product: on the same darkest-quarter tiles, the darkest-quarter levels of the
two differ by at most 0.0049 DN on the matched frames and at most 0.0096 DN on their
sequence frames, the largest on C1037019. On the two Saturn frames, light near the limb
adds 0.4 DN within 10 pixels of a lit pixel and 0.1 to 0.2 DN from 10 to 20 pixels, and
the excess ends by 40 pixels. Their darkest-quarter tiles lie a median of about 340
pixels from the nearest lit pixel. Of the 5108 darkest-quarter tiles of the matched
frames, 17 lie within 20 pixels of a lit pixel, 14 of them on the unlit part of
Ganymede's disc on C1640315. The measurement script is
``util/vgiss_dn_scale/measure_matched_sky.py``, and its results are in
``util/vgiss_dn_scale/results/matched_sky.json``. The sky noise differences are stated
above.

The pattern's spreads are measured on the dark patches of other frames (see Sky pattern
below), and the realism match reads the darkest quarter on its own tiles. A measurement
of 2026-12-29 on the compared frames went from the pattern measurement to the realism
match one change at a time, and recorded what each change does to the darkest quarter.
Every step uses the same statistic: the median of the levels at or below their 25th
percentile, less the median of all the levels. The pattern measurement uses it too.

* The outlier limit and the resample to the GEOMED grid do not move the darkest quarter.
  A dark patch's level leaves out the pixels beyond its outlier limit. On each real frame,
  the statistic of its dark patches read on CALIB changes by at most 0.003 DN when every
  pixel of each patch enters its mean. It changes by at most 0.006 DN more when each patch
  is then read on the GEOMED pixels that map into it through the frame's tiepoints. On
  each matched frame's twin, the statistic of the real frame's dark patches is the same,
  within 0.003 DN, on the twin's GEOMED pixels and on the twin carried back onto the raw
  grid through the camera's raw-grid map (see Raw grid below).
* The tile size does not move it. Replacing each patch's GEOMED pixels by a 32 by 32
  GEOMED tile centered on the patch changes the statistic by at most 0.020 DN.
* The realism match's tiles cover more of the frame than the dark patches, so a drawn
  surface's darkest quarter lies deeper on them. The camera medians of the counts are
  about 820 to 840 uniform tiles on a twin, 790 to 820 on a real frame, and 140 to 180
  dark patches on a real frame. Surfaces are drawn with each camera's spreads and read at
  three sets of positions: the frame's dark patches, its twin's tiles, and the real
  frame's tiles. At each set, a frame's value is the median offset of the darkest quarter
  over 4000 draws, and the table gives the median over the frames. At both sets of tile
  positions, the darkest quarter lies 0.06 to 0.08 DN deeper than at the dark patches.
* The reference level does not move it. The real offset is taken from the far-sky level,
  the median of the frame's sky pixels at least 40 pixels from every lit pixel. The
  simulated offset is taken from the level stated by the matched scene, which is the mean
  of the drawn surface over the field. On each frame, the same 4000 surfaces are read at
  the tiles and at the frame's far-sky pixels. Taking the tiles' darkest quarter from the
  surfaces' median over the far-sky pixels, in place of their level, changes a camera's
  median offset by at most 0.013 DN.

.. list-table::
   :header-rows: 1

   * - Camera
     - Compared frames
     - Drawn surfaces, dark patches (DN)
     - Drawn surfaces, twin tiles (DN)
     - Drawn surfaces, real tiles (DN)
     - Real frames, dark patches (DN)
     - Real frames, realism (DN)
   * - ``vgiss_1_nac``
     - 4
     - -0.28
     - -0.36
     - -0.35
     - -0.12
     - -0.18
   * - ``vgiss_1_wac``
     - 8
     - -0.29
     - -0.37
     - -0.37
     - -0.18
     - -0.18
   * - ``vgiss_2_nac``
     - 8
     - -0.25
     - -0.31
     - -0.31
     - -0.16
     - -0.17
   * - ``vgiss_2_wac``
     - 8 (6 with dark patches)
     - -0.27
     - -0.32
     - -0.32
     - -0.37
     - -0.36

The last column is the realism match's offset, the darkest quarter less the far-sky level.
On ``vgiss_2_wac``, C1036959 has no dark patches and C1137515 has 12, too few for the
pattern measurement, so the dark-patch columns of that camera use the other 6 frames.

A matched frame's simulated offset is measured from the level stated by the matched
scene. Measured the same way, the drawn surfaces put the darkest quarter of the twins'
tiles 0.32 to 0.37 DN below that level. Each matched frame draws one surface, so a
camera's median offset scatters about that value. In 20000 simulated sets of the compared
frames, each surface is added to the tiles of its frame's twin rendered without the
pattern, and the darkest quarter is taken on the sums as the realism match takes it. Over
the 20000 sets, each camera's simulated median centers on 0.37, 0.38, 0.32, and 0.30 DN,
in the order of the table, and the middle 68 percent of each camera's sets lies within
0.23 to 0.50 DN. The twins rendered by the measurement give median offsets of 0.35, 0.42,
0.36, and 0.26 DN, each within the middle 68 percent of its camera's simulated medians.

The realism table above gives the same medians on the first three cameras, and 0.32 DN
on ``vgiss_2_wac``. The two differ on one frame, C1137515. In the realism table, its
twin's darkest quarter lies 0.62 DN below the far-sky level, with Neptune's disc drawn at
the frame's center. The measurement's twin draws the disc where the real one lies, as
described among the three frames outside the two causes above. Its darkest quarter lies
0.28 DN above the far-sky level.

The real offsets of ``vgiss_1_nac``, ``vgiss_1_wac``, and ``vgiss_2_nac`` are smaller
because their compared frames come from a few sequences with small patterns. Frames of one
sequence share their pattern (see Sky pattern below), while each matched frame draws its
own. A sequence here is a run of compared frames of one camera, each taken at most 90
minutes after the one before. Of the 28 compared frames, 17 are of star fields or empty
sky, and every frame of the pattern measurement has a planet, Saturn's rings, or a moon as
its target.

* Three of the four compared ``vgiss_1_nac`` frames are the Taurus frames C1737332 to
  C1737348. Their gradients down the lines (the coefficient of ``v``) are -0.20 to -0.22
  DN, and their darkest quarter on the dark patches is 0.11 to 0.15 DN deep. Of the frames
  of the pattern measurement, 74 to 87 percent have a deeper one.
* Four of the eight ``vgiss_1_wac`` frames are the Taurus frames C1737237 to C1737343,
  with gradients of -0.03 to 0.07 DN. Of the frames of the pattern measurement, 88 to 93
  percent have a deeper darkest quarter.
* Five of the eight ``vgiss_2_nac`` frames are the Pleiades and Orion frames C1205021 to
  C1205245. Four of them have gradients of 0.18 to 0.25 DN, and 70 to 83 percent of the
  frames of the pattern measurement have a deeper darkest quarter. C1205021 has a gradient
  of 0.46 DN, and 28 percent have a deeper one.
* On ``vgiss_2_wac``, the two Pleiades frames C1205026 and C1205207 have gradients of 0.96
  and 0.84 DN, and only 12 and 13 percent of the frames of the pattern measurement have a
  deeper darkest quarter.

Each of the first three cameras' real median is set by its largest sequence. When the
matched frames of each sequence share one drawn surface, the real median of
``vgiss_1_nac``, ``vgiss_1_wac``, and ``vgiss_2_nac`` lies shallower than 89, 97, and 88
percent of 20000 simulated medians, and that of ``vgiss_2_wac`` shallower than 29 percent.

The outlier limit, the resample, the tile size, and the reference level each move the
darkest quarter by at most 0.020 DN. The tiles' coverage deepens a drawn surface's
darkest quarter by 0.06 to 0.08 DN, and by the same amount, within 0.006 DN, at the real
frames' tile positions as at the twins'. The spreads measured on dark patches therefore
serve the realism match, and a measurement of the pattern on GEOMED tiles is not needed.

The measurement script for the compared frames is
``util/vgiss_dn_scale/measure_sky_pattern_matched.py``, and its results are in
``util/vgiss_dn_scale/results/sky_pattern_matched.json``. These two commands reproduce
every value of the measurement, including the noise offset of the twins rendered without
the pattern. The first writes the pattern's results, which the second reads.

.. code-block:: bash

   python -m util.vgiss_dn_scale.measure_sky_pattern
   python -m util.vgiss_dn_scale.measure_sky_pattern_matched

.. The read noise match is tracked as issue #1700.

**Clipped pixels in the realism match.** The match leaves a real frame's clipped pixels
out of its disc fits. A disc with at least 1% of its interior clipped is left out of the
photometric-law study, the limb statistics, and the albedo measurement (see
:ref:`sim-realism-limb-peak`). The GEOMED product is calibrated and resampled, so its
clipped pixels do not share a single value and cannot be found from their GEOMED values.
The frame's RAW product reads 255 DN, the camera's full scale, at every clipped pixel.
The RAW product shares the CALIB product's grid. The frame's ``*_GEOMA.TAB`` tiepoints
carry each GEOMED pixel to a point on that grid, and the GEOMED pixel is the bilinear
interpolation of the four pixels around that point. A GEOMED pixel counts as clipped when
any of those four pixels that has a nonzero weight reads 255 DN on the RAW product. Its
value then includes a clipped count. Roundoff in the tiepoint interpolation can leave a
point that should land on a RAW pixel center slightly off it, which gives the next pixel
a tiny weight. A point within a millionth of a pixel of a RAW pixel center is therefore
moved onto that center. On the match's 30 Voyager frames, the tiepoints carry the GEOMED
frame's border up to 10.7 pixels past the edge of the RAW frame. A pixel carried outside
the RAW frame does not count as clipped. The reader of the frame's settings
(``util/sim_realism/sim_realism_frames_voyager.py``) gives these pixels to the match.

A twin in the photometric-law study counts a pixel as clipped when the pixel's value lies
within 4 standard deviations of its noise below the camera's full scale. The twin is
drawn on the RAW grid and resampled to the GEOMED grid by bilinear interpolation, as the
archive does. The Ganymede disc of C1640315 and the Callisto disc of C1642205 each give
three twins, under the Lambert, Lommel-Seeliger, and lunar-Lambert laws. Five of these
six twins have clipped pixels. In each of the five, every pixel counted as clipped has a
RAW pixel at the full scale among the four in its interpolation. A rule that takes only
the nearest RAW pixel misses up to 121 of a twin's clipped pixels. It also counts as
clipped up to 500 pixels left unclipped by the twin.

The rule gives these counts on the two discs, over the pixels selected for the law
study's fits and over the interior read by the 1% test above:

.. list-table::
   :header-rows: 1

   * - Frame
     - Disc
     - Clipped pixels among those selected
     - Clipped share of the interior
   * - C1640315
     - Ganymede
     - 3,906 of 46,285
     - 6.5%
   * - C1642205
     - Callisto
     - 11,146 of 49,808
     - 18.0%

Both discs therefore count as clipped.

**Star zero points.** The Voyager 2 zero points are measured on each camera's own
star frames. Each frame is pointed by its own stars, and each star's raw DN is
read on the archive's cleaned product. Through the clear filter, a magnitude-0 star
gives 8.7e4 raw DN per second on the narrow angle camera and 4.6e3 on the wide
angle camera. The narrow angle value comes from faint stars, where the vidicon
responds linearly. Brighter stars read low, because the vidicon compresses at
high signal: on C1205021 the two brightest Pleiades stars peak at 190 and 140 DN
and hold about two thirds of what the linear rate predicts. The wide angle value
comes from stars of magnitude 2 to 7, the stars its frames navigate on. Fainter
stars read brighter for their magnitude, but part of that is the catalog's own
error at magnitudes 8 to 9, so the wide angle camera's rate for faint stars is
not settled. The simulated vidicon is linear up to its full scale, so a bright
simulated star reads brighter than a real one, up to the full scale, where it
clips. The Voyager 1 cameras keep the 3.0e3 estimate from the published limiting
magnitudes, since no Voyager 1 star frame has been measured.

Each rate is a sum over raw pixels in a 6-pixel aperture, less the median of an 8 to 13
pixel sky annulus. The simulator draws a star's whole light on the GEOMED grid, so each
Voyager 2 entry states its rate as a total there, with two measured factors (2026-12-23):

* Area. The archive's bilinear resample keeps each pixel's DN, so a star's sum on the
  GEOMED grid is its raw sum times the square of the GEOMED pixels per raw pixel (see
  GEOMED stretch below). The factor is the square of that stretch's median over the
  frame, the factor of a star at a typical place: 1.381 on the narrow angle camera and
  1.391 on the wide angle camera. A star at the frame's center gets 1.35 and 1.36, and
  one at the 90th percentile of the frame's area 1.51 and 1.54.
* Aperture. Each camera's raw kernel (see PSF kernel), drawn at 200 sub-pixel centers
  with the simulator's kernel half-width of 16 GEOMED pixels (14 raw pixels) and
  measured with the same aperture and annulus, keeps 0.977 of its light on the narrow
  angle camera and 0.980 on the wide angle camera, so the factor is 1.024 and 1.020.

The stated rates are 8.7e4 x 1.381 x 1.024 = 1.23e5 DN per second on the narrow angle
camera, 0.38 mag brighter than its raw rate, and 4.6e3 x 1.391 x 1.020 = 6.53e3 on the
wide angle camera, 0.38 mag brighter. Both factors come from
``util/star_photometry/voyager_iss_star_psf.py``: the area factor from its ``stretch``
command (output in ``util/star_photometry/voyager_geomed_stretch.json``) and the
aperture factor from ``aperture_factor``, reported by its ``fit`` command in each
camera's ``summary.json``.

The kernel's aperture factor holds for the stars used in its fit. In the Voyager 2
records of the star-width measurement (see PSF under Photometric and PSF calibration),
the isolated, unsaturated stars with intact cores on the cleaned product hold a median
1.96 (narrow angle, 5:1 readout, 60 stars) and 1.34 (wide angle, 5:1 readout, 548 stars)
times as much light in the 6-pixel aperture as in a 3-pixel one. The kernels give 1.025
and 1.086. Those records take every exposure, and the light between 3 and 6 pixels comes
from the long exposures, whose stars are smeared by the platform's motion.

The wing measurement (see PSF kernel) uses raw stars. Measured the same way, about the
place given by the frame's GEOMED pointing, the median is 1.02 on the narrow angle
camera's 15 stars of 0.96 to 5.76 s and 1.18 on the wide angle camera's 82 stars of 0.48
to 15.36 s. Through the clear filter without a limit on the exposure, the same selection
gives 1.49 on 65 narrow angle stars and 1.14 on 135 wide angle stars. The fitted core
sigma is 1.49 and 0.65 raw pixels there, against 0.68 and 0.64 on the short exposures
(``all_exposures_summary.json`` beside each camera's ``summary.json``). The wide angle
camera's frames over 61 s all hold a catalog search that stopped at its star budget, so
none of their stars is measured, and the wide angle every-exposure summary rests on
frames of at most 61.44 s.

The zero-point fits do not limit the exposure, so a smeared zero-point star loses more
light outside the aperture than the kernel predicts (see the open item on the
zero-point stars' exposures). The Voyager 1 estimate is sized in the simulator's own DN
chain rather than measured as a raw-pixel aperture sum, so the two factors do not apply
to it.

The simulator's vidicon chain works in raw DN. A surface of unit I/F deposits the
scale of the scene's filter (``dn_per_s_per_if``, a table keyed by filter name) x
``exposure_sec`` x (``reference_sun_distance_au`` / Sun distance)\ :sup:`2` raw DN,
capped at the full scale, and the calibration inverse divides the same factor out. A
calibrated frame therefore reads the same I/F at every exposure and Sun distance, while
the I/F of one raw DN follows both. A
star's DN follows its own zero point, and the two scales are independent, so a
simulated star at a given exposure has the real star's raw DN and the I/F given to that DN
by the archive's calibration.

**Surface DN scale.** Each camera's scale is measured on its own pairs of RAW and
CALIB products for each filter of its wheel
(``util/vgiss_dn_scale/measure_dn_scale.py``, outputs in
``util/vgiss_dn_scale/results``). Each pair is a low-gain frame at full
frame whose shutter was open, and a frame belongs to the filter given by its label.
A frame keeps the pixels that meet all of these conditions:

* The RAW and CLEANED products agree there.
* The pixel reads between 25 and 180 raw DN.
* The pixel is not in the 10-pixel border.
* The calibrated I/F is above the frame's median by six robust sigmas.

This keeps the lit surface and drops the sky. The CALIB product scales its counts by
the ``REFLECTANCE_SCALING_FACTOR`` of its own label, which is 1e-4 on some frames and
1e-5 on others, and the script reads it for each frame. A frame's slope of raw DN
against I/F is its DN per unit I/F. Dividing that slope by the exposure and by
(9.5 AU / Sun distance)\ :sup:`2` gives the camera's scale ``K`` through that filter,
where the Sun distance is the planet's, from SPICE, at the frame's time. A frame whose
``K`` lies more than three robust sigmas (at least 3%) from its filter's median is
clipped first. The fit of log ``K`` against log exposure and log of the inverse squared
Sun distance, with a free exponent each, then clips a further three sigma. The value is
the geometric mean of the kept frames. A filter has a value when it has at least 6 kept
frames and a scatter of at most 15%.

Each filter of each camera, measured from at most 60 frames tried:

.. list-table::
   :header-rows: 1

   * - Camera
     - Filter
     - ``K`` (DN per s per unit I/F at 9.5 AU)
     - Frames kept of fitted
     - Exposure (s)
     - Sun distance (AU)
     - Scatter of one frame
     - Exposure exponent
     - Inverse-square exponent
   * - ``vgiss_1_nac``
     - CLEAR
     - 427
     - 22 of 24
     - 0.03 to 15.36
     - 5.3 to 9.5
     - 3.8%
     - 1.00 +- 0.01
     - 1.04 +- 0.01
   * - ``vgiss_1_nac``
     - BLUE
     - 197
     - 24 of 24
     - 0.12 to 1.44
     - 5.3 to 9.5
     - 5.4%
     - 1.02 +- 0.07
     - 1.06 +- 0.11
   * - ``vgiss_1_nac``
     - GREEN
     - 92.7
     - 23 of 24
     - 0.24 to 1.92
     - 5.3 to 9.5
     - 4.4%
     - 0.91 +- 0.04
     - 0.93 +- 0.04
   * - ``vgiss_1_nac``
     - ORANGE
     - 42.8
     - 22 of 24
     - 0.96 to 2.88
     - 5.3 to 9.5
     - 2.8%
     - not determined
     - not determined
   * - ``vgiss_1_nac``
     - UV
     - 17.1
     - 23 of 24
     - 7.68 to 15.36
     - 5.3 to 9.5
     - 7.3%
     - 0.79 +- 0.06
     - 0.95 +- 0.03
   * - ``vgiss_1_nac``
     - VIOLET
     - 160
     - 22 of 24
     - 0.18 to 1.92
     - 5.3 to 9.5
     - 6.7%
     - 1.04 +- 0.05
     - 1.07 +- 0.07
   * - ``vgiss_1_wac``
     - CLEAR
     - 2680
     - 22 of 24
     - 0.06 to 3.84
     - 5.3 to 9.5
     - 7.2%
     - 1.00 +- 0.01
     - 1.08 +- 0.04
   * - ``vgiss_1_wac``
     - BLUE
     - 1380
     - 24 of 24
     - 0.06 to 0.72
     - 5.3 to 9.5
     - 2.9%
     - 1.00 +- 0.01
     - 1.01 +- 0.02
   * - ``vgiss_1_wac``
     - CH4_JS
     - 27.3
     - 24 of 24
     - 3.84 to 7.68
     - 5.3 to 9.5
     - 2.1%
     - not determined
     - not determined
   * - ``vgiss_1_wac``
     - GREEN
     - 741
     - 22 of 24
     - 0.09 to 0.48
     - 5.3 to 9.5
     - 1.8%
     - 0.99 +- 0.02
     - 0.98 +- 0.03
   * - ``vgiss_1_wac``
     - ORANGE
     - 179
     - 23 of 24
     - 0.36 to 1.92
     - 5.3 to 9.5
     - 2.3%
     - 0.96 +- 0.03
     - 0.96 +- 0.04
   * - ``vgiss_1_wac``
     - SODIUM
     - 19.3
     - 7 of 10
     - 15.36 to 96
     - 5.3 to 5.3
     - 8.4%
     - not determined
     - not determined
   * - ``vgiss_1_wac``
     - VIOLET
     - 728
     - 24 of 24
     - 0.09 to 0.96
     - 5.3 to 9.5
     - 2.3%
     - 0.96 +- 0.02
     - 0.97 +- 0.02
   * - ``vgiss_2_nac``
     - CLEAR
     - 659
     - 22 of 24
     - 0.12 to 46.08
     - 5.3 to 30.2
     - 2.9%
     - 0.99 +- 0.01
     - 0.98 +- 0.01
   * - ``vgiss_2_nac``
     - BLUE
     - 273
     - 23 of 24
     - 0.24 to 11.52
     - 5.3 to 30.2
     - 4.3%
     - 0.99 +- 0.01
     - 1.02 +- 0.01
   * - ``vgiss_2_nac``
     - GREEN
     - 140
     - 20 of 24
     - 0.12 to 15.36
     - 5.3 to 30.2
     - 5.4%
     - 0.99 +- 0.03
     - 1.00 +- 0.03
   * - ``vgiss_2_nac``
     - ORANGE
     - 60.7
     - 23 of 24
     - 0.24 to 30.72
     - 5.3 to 30.2
     - 4.8%
     - 0.99 +- 0.01
     - 1.01 +- 0.01
   * - ``vgiss_2_nac``
     - UV
     - 20.8
     - 23 of 24
     - 1.44 to 61.44
     - 5.3 to 30.2
     - 6.1%
     - 1.03 +- 0.02
     - 1.04 +- 0.01
   * - ``vgiss_2_nac``
     - VIOLET
     - 206
     - 22 of 24
     - 0.09 to 11.52
     - 5.3 to 30.2
     - 4.5%
     - 0.99 +- 0.01
     - 1.02 +- 0.01
   * - ``vgiss_2_wac``
     - CLEAR
     - 3560
     - 22 of 24
     - 0.06 to 11.52
     - 5.3 to 30.2
     - 6.2%
     - 0.98 +- 0.01
     - 1.02 +- 0.01
   * - ``vgiss_2_wac``
     - BLUE
     - 1850
     - 21 of 24
     - 0.06 to 0.96
     - 5.3 to 30.2
     - 3.2%
     - 0.98 +- 0.01
     - 1.01 +- 0.01
   * - ``vgiss_2_wac``
     - CH4_JS
     - 36.9
     - 24 of 24
     - 1.92 to 111.36
     - 5.3 to 30.2
     - 2.6%
     - 1.05 +- 0.02
     - 1.05 +- 0.02
   * - ``vgiss_2_wac``
     - CH4_U
     - 83.9
     - 21 of 24
     - 15.36 to 46.08
     - 19.1 to 30.2
     - 6.3%
     - 0.98 +- 0.03
     - 0.93 +- 0.03
   * - ``vgiss_2_wac``
     - GREEN
     - 1070
     - 24 of 24
     - 0.04 to 15.36
     - 5.3 to 30.2
     - 9.0%
     - 0.97 +- 0.01
     - 1.02 +- 0.02
   * - ``vgiss_2_wac``
     - ORANGE
     - 291
     - 22 of 24
     - 0.18 to 7.68
     - 5.3 to 30.2
     - 3.4%
     - 0.95 +- 0.02
     - 0.96 +- 0.02
   * - ``vgiss_2_wac``
     - SODIUM
     - no value
     - 3 fitted, too few to keep
     - --
     - --
     - --
     - --
     - --
   * - ``vgiss_2_wac``
     - VIOLET
     - 798
     - 24 of 24
     - 0.09 to 2.88
     - 5.3 to 30.2
     - 4.4%
     - 0.99 +- 0.01
     - 1.01 +- 0.01

Where a filter's frames span a factor of at least 1.3 in Sun distance and the exponents
have an error of at most 0.25, both exponents are within 0.1 of 1 except for two
``vgiss_1_nac`` filters: GREEN (0.91 and 0.93, each +- 0.04) and UV (exposure exponent
0.79 +- 0.06). Where a filter's frames cover too narrow a range of exposure or Sun
distance for the fit, the
exponents are not determined and the value rests on the model's exponents of 1: the
``vgiss_1_nac`` ORANGE filter (exposure range 3 times), the ``vgiss_1_wac`` CH4_JS filter
(two exposures), and the ``vgiss_1_wac`` SODIUM filter (one Sun distance, Jupiter, at 15
to 96 s). The SODIUM value rests on 6 frames of Io and one of Callisto and is the
least secure; the ``vgiss_2_wac`` SODIUM filter has only 3 usable frames, so it has no
value, and a scene that selects it is refused with a message that lists the measured
filters. The frames are Jupiter and Saturn on the Voyager 1 cameras, and Jupiter,
Saturn, Uranus, and Neptune on the Voyager 2 cameras (some filters lack the farther
planets), so the Voyager 1 cameras' frames span a factor of 1.8 in Sun distance.

Three Neptune frames of the ``vgiss_2_nac`` GREEN filter and two of its VIOLET filter,
at 30 AU, read 2.4 to 11 times the other frames' ``K`` and are clipped; the reason is
not known. The archive's calibration is mildly nonlinear in raw DN, with the local I/F
per DN varying about 10% between 32 and 255 DN, so each slope averages it and has a
systematic error of about 5%. The Voyager 2 narrow angle frame C2676527 (rings of
Uranus, 15.36 s at 19.1 AU) has 2660 DN per unit I/F in its own pixels, against 2500
from the camera's clear scale, which is 3.75e-4 and 4.0e-4 I/F per DN.

A scene's ``detector.filter`` selects its filter's scale, in the spelling given by the
label, and a scene without a filter takes CLEAR. This is the Voyager part of the
per-filter throughput tables: the CCD cameras key their tables under ``filters`` and
the vidicon cameras key theirs in the ``vidicon`` block. A star's zero point is the
camera's through CLEAR, and a filter scales it by the filter's DN scale over the clear
one, as every simulated camera scales its stars by its filter's surface throughput. The
ratio is exact for a star of the Sun's color. Each camera's value is its own, and the
scales are not interchangeable.

.. The per-filter throughput tables are tracked as issue #885.

.. _vgiss-filter-wavelengths:

**Filter wavelengths.** Each camera's entry states ``effective_wavelength_nm`` for each
filter of its DN scale table, used by the simulator to choose and weight a body's
measured Minnaert curves by wavelength (see :ref:`the simulator guide
<sim-minnaert-curves>`). The values are the center wavelengths of the filter
descriptions carried by the four re-calibrated volumes: VGISS_5101, VGISS_6101,
VGISS_7201, and VGISS_8201, in ``DOCUMENT/FILTERS/VG1_NA_<filter>.HTM``,
``VG1_WA_<filter>.HTM``, ``VG2_NA_<filter>.HTM``, and ``VG2_WA_<filter>.HTM``. Each page
lists a filter's "Minimum Wavelength", "Maximum Wavelength", and "Center Filter
Wavelength", in microns, from Danielson et al. 1981 (J. Geophys. Res. 86, 8683). The
four volumes give the same values, and the two spacecraft give the same value for each
filter of a camera type. The value is the center of the page's limits, not an
effective wavelength, and no file of the volumes gives an effective wavelength. The
transmission tables of Danielson et al. 1981 (``DOCUMENT/REPORTS/DANIELSON_1981_TABLE4_VG1_NA.TAB``
and its three siblings) are not weighted into one, so the simulator does not compute
one.

.. list-table::
   :header-rows: 1

   * - Filter
     - Center (nm)
     - Limits (micron)
     - Cameras
   * - ``CLEAR``
     - 460
     - 0.28 to 0.64
     - all four
   * - ``BLUE``
     - 480
     - 0.43 to 0.53
     - all four
   * - ``GREEN``
     - 585
     - 0.53 to 0.64
     - all four
   * - ``ORANGE``
     - 615
     - 0.59 to 0.64
     - all four
   * - ``VIOLET``
     - 400
     - 0.35 to 0.45
     - all four
   * - ``UV``
     - 325
     - 0.28 to 0.37
     - ``vgiss_1_nac``, ``vgiss_2_nac``
   * - ``CH4_JS``
     - 619
     - 0.614 to 0.624
     - ``vgiss_1_wac``, ``vgiss_2_wac``
   * - ``CH4_U``
     - 540
     - 0.536 to 0.546
     - ``vgiss_2_wac``
   * - ``SODIUM``
     - 589
     - 0.588 to 0.59
     - ``vgiss_1_wac``

The ``CLEAR`` value is the middle of the 0.28 to 0.64 micron limits of the filter; the vidicon and the optics shape the passband further. A scene without a filter takes it, 460 nm,
which lies below the 462.9 nm curve, the shortest-wavelength curve of Saturn's row in the
albedo table, so a scene of Saturn takes that curve. In Jupiter's row 460 nm lies between
the 455.5 nm curve, measured on Cassini narrow-angle ``BL1+CL2`` frames, and the 462.9 nm
curve, measured on Cassini wide-angle ``CL1+BL1`` frames. A scene of Jupiter takes 0.39 of
the first and 0.61 of the second. Every filter of each camera's DN scale table has a
published value.

Both wide-angle entries list ``CH4_JS`` as a filter that passes a methane absorption band
(``methane_band_filters``), and the ``vgiss_2_wac`` entry also lists ``CH4_U``. A scene
through one of these filters takes a methane-band curve. A scene of Jupiter through
``CH4_JS`` takes Jupiter's ``CH4_JS`` curve. A ``vgiss_2_wac`` scene of Jupiter through
``CH4_U``, at 540 nm, takes the same curve, 79 nm away, and warns that the curve was
measured in another band. A methane-band scene of Saturn, Uranus, or Neptune takes the
planet's continuum curves and warns. Through ``CH4_U`` a scene of Saturn takes 0.27 of its
462.9 nm curve and 0.73 of its 568.2 nm curve. Scenes of Uranus and Neptune through
``CH4_U`` take 0.43 of their ``BLUE`` curve, at 480 nm, and 0.57 of their ``GREEN`` curve,
at 585 nm.

**PSF kernel.** Each Voyager 2 camera's kernel is fitted to its own stars on the raw
frames. The configured kernel is stated in GEOMED pixels (see To GEOMED pixels below).
The core is elliptical. ``sigma_u`` is the sigma along its first principal axis, which
lies ``angle_deg`` degrees from the sample axis toward the line axis. ``sigma_v`` is the
sigma along the second axis, perpendicular to the first (see Elongation below). Each
kernel comes from the elongation fit below, with the core fit's wing:

* ``vgiss_2_nac``: ``{sigma_v: 0.619, sigma_u: 0.896, angle_deg: -14.2, w: 0.093,
  r0: 2.350, n: 3.0}``. The wing measurement (see Wing below) does not fix the wing's
  form, so the core fit's wing stays.
* ``vgiss_2_wac``: ``{sigma_v: 0.414, sigma_u: 0.877, angle_deg: -34.7, w: 0.604,
  r0: 2.359, n: 5.0}``. The wing measurement (see Wing below) does not replace the core
  fit's wing.

The core fit below describes the earlier raw fit (2026-11-28), which gave each camera's
kernel until the wing measurement (2026-12-23) and the elongation fit (2026-12-23); its
checks and encircled energies are of the round kernels of that fit.

The two Voyager 1 entries keep the estimate ``{sigma_v: 0.85, sigma_u: 0.85, w: 1.2e-2,
r0: 2.0, n: 3.0}``, with a round core. Of the Voyager 1 frames the measurement tried, the
pointing fix locks on 5 of 543 narrow angle frames, which hold one usable star, and on
none of 130 wide angle frames. Too few stars are available on either camera to fit a
width or an elongation, and a Voyager 2 kernel would describe another camera's optics,
so the estimate keeps its round core.

*Frames and stars.* The frames are the star-limit measurement's (see Photometric and
PSF calibration), each pointed by its own stars on the GEOMED product. Each star is
carried to the raw geometry through the frame's ``*_GEOMA.TAB`` tiepoints and cut out of
the ``*_RAW.IMG`` product: 8-bit DN, 800 by 800, before any resampling. The cleaned,
calibrated, and GEOMED products can't be used, because the archive's despike step
treats a sharp star core as a spike. Of the Voyager 2 stars that peak 15 to 60 DN above
the sky, 64% have a pixel within 2.5 raw pixels of their center changed in the cleaned
product, and 45% of those that peak 60 to 100 DN. In a sample of 40 stars that peak 15
to 100 DN, the brightest pixel itself changed on 15 of 21 stars at 15 to 30 DN, 4 of 9 at
30 to 60 DN, and 3 of 10 at 60 to 100 DN, often to a value near the sky. Pixels within 3.5
raw pixels of a reseau mark are left out, and so is a star within 6 pixels of one. A
star is used when no catalog star less than 3 magnitudes fainter lies within 14 raw
pixels, it peaks 15 to 100 DN above the sky, and its cutout is at least 85% valid. Each
frame's translation and twist are fitted to its own stars' centers (the translation
alone on a frame with fewer than three stars), and a star more than 1 raw pixel from
that fit is dropped.

*Exposure and smear.* On the narrow angle camera only the Pleiades frames are used.
Its frames of moons and planets track their target, and their stars are up to 2.8
times longer than wide, most of them more than twice, in a direction that changes
between targets. On the Pleiades frames at 0.96 and 1.44 s the stars are 1.4 times
longer than wide, 12 degrees from the lines' direction. On the wide angle camera the
stars are 1.2 to 1.7 times longer than wide, about 41 degrees from the lines, on frames
from 0.18 to 15.36 s and from 1979 to 1989, so the elongation belongs to the camera
rather than to the exposure; the one 61 s frame, whose stars point other ways, is left
out. Elongation is measured on the raw stars in Elongation below.

*Fit.* The fit is ``fit_psf_kernel`` in ``util/star_photometry/star_field.py``, which
draws each star as the simulator renders it, in raw pixels, with the wing's ``r0`` and
``n`` held. The wing form is chosen on a grid of ``r0`` 0.5 to 3 raw pixels and ``n``
2.5 to 5. A grid point replaces the catalog's form (``r0`` 2 and ``n`` 3) only when it
beats the next best point by more than one in chi-square. The chi-square difference is
first divided by the fit's reduced chi-square, which allows for a model that misfits
the stars. On the
wide angle camera ``r0`` 2 and ``n`` 5 beats the next point, ``r0`` 1 and ``n`` 3, by
160 in chi-square, or 127 after the division, over 153,139 degrees of freedom, so it is
used. On the narrow angle camera the best point, ``r0`` 3 and ``n`` 4, beats the
catalog's form by 1.0, or 0.6 after the division, over 8,572 degrees of freedom, so the
catalog's form stays. There a wing of about 0.1 is detected, since a Gaussian alone fits
worse by 234 in chi-square, but its form is not.

.. list-table::
   :header-rows: 1

   * -
     - Narrow angle
     - Wide angle
   * - Star images, stars, frames
     - 12, 6, 6 (``VGISS_8210``, 1989)
     - 215, 57, 43 (1979 to 1989)
   * - Wing form, raw pixels
     - ``r0`` 2, ``n`` 3
     - ``r0`` 2, ``n`` 5
   * - Core sigma and wing fraction, raw pixels
     - 0.679 +- 0.002, 0.093 +- 0.019
     - 0.643 +- 0.003, 0.604 +- 0.006
   * - Reduced chi-square: fit, perfect model, Gaussian alone
     - 1.61, 1.0, 1.64
     - 1.26, 1.0, 1.34
   * - Over the grid: reduced chi-square, core sigma
     - 1.615 to 1.618, 0.674 to 0.689
     - 1.262 to 1.276, 0.64 to 1.05

The perfect-model value refits copies of the same stars drawn with the fitted kernel
and the stars' own sky noise and rounding. On both cameras the stars do not fit this
round form to their noise. On the wide angle camera the core and the wing trade off
against each other along the grid, so the core sigma depends on the wing form chosen.
The formal errors understate what moves between subsets of the stars, below.

*To GEOMED pixels.* The simulator composes the scene on the GEOMED grid, and the real
frames read by the navigator are GEOMED products. The configured kernel is therefore the
raw kernel stretched to GEOMED pixels. The stretch is the median over the frame (see
GEOMED stretch below): 1.175 on the narrow angle camera and 1.180 on the wide angle
camera. The core's sigmas and ``r0`` are multiplied by the stretch, and ``w``, ``n``, and
the angle are kept. The result is the kernels listed above. The median stretch is that of
a star at a typical place in the frame, and its square is the star zero points' area
factor. The core fit's stars have a median stretch of 1.165 and 1.172. Theirs is lower
because they lie nearer the center than the frame's area does on average. The stretch
varies over the field, from 1.16 at the center to about 1.20 most of the way to the
corners and 1.3 in the corners themselves.

The configured kernel leaves out the blur of the archive's resample, because the
simulator adds that blur itself. It draws the kernel on its oversampled grid and
integrates it over each raw pixel's footprint. It then draws the vidicon chain on the raw
grid and resamples the frame to the GEOMED grid by bilinear interpolation (see Raw grid
below). That resample blurs the stars as the archive's resample does. The Voyager 1
kernels are estimates in GEOMED pixels, and the resample blurs them in the same way.

The comparisons below need a kernel in GEOMED pixels that draws the same light as a raw
kernel carried through the resample, with or without the bilinear blur. A fit finds it
(``resampled_kernel`` in ``util/star_photometry/star_psf_summary.py``). Without the blur
a round core would be sigma 0.819 and ``w`` 0.092 on the narrow angle camera, and sigma
0.784 and ``w`` 0.609 on the wide angle camera. The blur widens the core by about 0.13
pixel on the narrow angle camera and 0.17 pixel on the wide angle camera.

*Checks.* Fitted with a round core in bins of peak DN, with the wing fraction held at the
camera's fitted value, a star's core sigma grows with its brightness on both cameras
(Brightness growth below tests it with an elliptical core). The core sigma in raw pixels
runs:

.. list-table::
   :header-rows: 1

   * - Peak above the sky (DN)
     - Narrow angle: images, stars, sigma, reduced chi-square
     - Wide angle: images, stars, sigma, reduced chi-square
   * - 15 to 30
     - 4, 2, 0.58, 1.20
     - 119, 46, 0.48, 1.14
   * - 30 to 60
     - 4, 3, 0.65, 1.40
     - 58, 30, 0.58, 1.34
   * - 60 to 100
     - 4, 3, 0.69, 2.26
     - 38, 14, 0.70, 1.67
   * - 100 to 150
     - 3, 3, 0.85, 6.0
     - 22, 8, 0.92, 2.25
   * - 150 to 255
     - 9, 5, 0.97, 12.5
     - 15, 6, 1.35, 4.6

The two brightest bins fit poorly and rest on few stars, so their sigmas show the trend
and do not measure a kernel. On the wide angle camera the encircled energy runs the
other way: the faint stars spread more of their light. The real stars that peak 15 to
30 DN hold 80% of their light within 4.6 raw pixels, against 2.1 for those that peak 60
to 100 DN. The faint stars are 119 of the 215 images, so the far light drawn by the wing
comes mostly from them. Copies of the 15 to 30 DN stars drawn with the wider
kernel of the 30 to 60 DN stars refit to that wider kernel, so the narrow faint cores
are not an effect of the rounding. The fit uses stars that peak 15 to 100 DN above the
sky. These sigmas come from a round core, fitted to stars that are elongated (see
Elongation).

*Brightness growth.* With the elliptical core of Elongation, the core of the fainter
stars does not widen. The ``fit`` command of
``util/star_photometry/voyager_iss_star_shape.py`` fits each peak bin's stars with one
common scale of the core's two sigmas. The elliptical core's ratio and angle and the
wing are held. The scale, against the core of the 15 to 100 DN stars,
is 0.96, 0.93, and 1.29 on the wide angle camera in the bins 15 to 30, 30 to 60, and 60 to
100 DN (49, 24, and 9 stars), then 1.84 and 3.39 at 100 to 150 and 150 to 255 DN (8 and
13 stars); on the narrow angle camera 0.95, 0.99, and 1.01 (6, 6, and 3 stars), then 1.19
and 1.53 (2 and 10 stars). The centers of the stars above 100 DN are refitted with the
fitted core held before their bins are fitted. Below 60 DN the core's width does not
grow with brightness, so the growth shown by the round-core table in those bins
disappears with an elliptical core. Above 60 DN the core widens. A compressive response
explains that about as well as a wider core does: a bright star's peak is flattened, and
a Gaussian fits the flat top as wider. Fitting the response ``DN = x / (1 + x / x0)``
of the linear signal ``x`` above the
sky, with the faint core held, gives a similar ``x0`` in every bin. On the wide angle
camera ``x0`` is 199, 182, and 195 DN in the bins 60 to 100, 100 to 150, and 150 to 255
DN, with reduced chi-squares of 2.2, 19.2, and 622 (2.3, 16.5, and 606 with the wider
core). On the narrow angle camera ``x0`` is 282 and 222 DN at 100 to 150 and 150 to 255
DN, with reduced chi-squares of 57.4 and 167.7 (57.4 and 176.6 with the wider core).
Optics do not widen a core as a star brightens, and one ``x0`` accounts for the
widening across bins, so the growth is assigned to the vidicon's response. The
measurement under Response at high signal puts the loss in the peak, with the aperture
light near linear. The simulator draws that broadening on the Voyager 2 cameras (see Core
broadening of bright stars). The bins above 100 DN rest on 2 to 13 stars and fit poorly,
so their ``x0`` values show that the effect exists, and a later measurement of the
response would replace them.

With the wing fraction held, the fainter and brighter halves of the fitted stars give a
core sigma of 0.60 and 0.69 raw pixels on the narrow angle camera and 0.48 and 0.66 on
the wide angle camera. On the wide angle camera the stars in the inner and outer halves
of the field give 0.67 and 0.60.

*Encircled energy.* EE50 and EE80 are the radii holding half and 80% of a star's light
within 8 pixels, the median over the stars. In raw pixels, with each kernel star drawn
at a real star's center, flux, and background, with its sky noise and 8-bit rounding:

.. list-table::
   :header-rows: 1

   * -
     - Narrow angle EE50, EE80
     - Wide angle EE50, EE80
   * - Real stars (scatter)
     - 0.74 (0.16), 1.28 (0.37)
     - 1.18 (0.43), 3.42 (2.47)
   * - Raw kernel, drawn like the stars
     - 0.77, 1.34
     - 1.10, 2.43
   * - Raw kernel, noise-free
     - 0.74, 1.24
     - 1.02, 1.98

In GEOMED pixels, three kernels are drawn against the same stars on the GEOMED product:

#. A kernel of the same wing form, fitted directly to the GEOMED stars and drawn on the
   GEOMED grid with the raw sky noise and rounding, without a resample.
#. The raw kernel, drawn like the stars and resampled through the frame's tiepoints with
   bilinear interpolation. The archive resamples this way, and the simulator's chain does
   the same at the frame's median stretch (see Raw grid). On C1205021 the calibrated
   product resampled this way differs from the GEOMED product by 10 rms, where the GEOMED
   sky is about 320 and the brightest star reaches 29,700.
#. The estimated kernel kept by the two Voyager 1 entries (see above), drawn on the
   GEOMED grid without a resample. It shows how far that estimate lies from these stars.

.. list-table::
   :header-rows: 1

   * -
     - Narrow angle EE50, EE80
     - Wide angle EE50, EE80
   * - Real GEOMED stars (scatter)
     - 1.06 (0.13), 1.78 (0.28)
     - 1.46 (0.25), 2.71 (0.68)
   * - Kernel fitted to the GEOMED stars, drawn without a resample
     - 1.15, 2.02
     - 1.51, 2.89
   * - Raw kernel through the resample
     - 1.07, 1.77
     - 1.39, 2.72
   * - Voyager 1 estimate, drawn without a resample
     - 0.97, 1.78
     - 0.99, 1.79

The kernel fitted directly to the GEOMED stars is sigma 0.982 and ``w`` 0.067, with a
reduced chi-square of 2.18, on the narrow angle camera, and sigma 1.077 and ``w`` 0.630,
with a reduced chi-square of 1.65, on the wide angle camera. Its stars carry the despike
damage, which flattens a faint core, while the raw stars do not (see Archive despike). The
raw kernel through the resample draws stars within 0.01 and 0.07 pixel of the real GEOMED
stars' EE50 (narrow and wide angle camera) and within 0.01 pixel of their EE80.

*Wing.* The wing is measured on the stacked radial profile of each camera's isolated,
unsaturated stars, with the method of the Cassini wing measurement
(``util/star_photometry/star_wing.py``). The ``fit`` command of
``util/star_photometry/voyager_iss_star_psf.py`` makes the measurement, and its frame
and star lists and summary are in ``util/star_photometry/voyager_2_nac_psf/`` and
``voyager_2_wac_psf/``. The stars are measured on the raw product, for the reasons given
under the core fit: on the cleaned, calibrated, and GEOMED products the despike step
cuts the light within the 4-pixel reference radius, the divisor of every profile, and
the GEOMED resample stretches the frame unevenly and blurs it.

Each frame's star-limit record (see Photometric and PSF calibration) gives its stars'
places, carried to the raw frame through its tiepoints. The records are those of the
star-width measurement and, for the narrow angle camera, of its 160 frames of star
targets exposed under 100 s. The frames whose catalog search stopped at the star budget
are measured again at a larger one (see below). A star is cut out 48 raw pixels about
its place, with its sky taken between 36 and 46 pixels, outside the simulator's kernel,
and its center is fitted anew with the core fit's kernel. In the wing, these take their
ring's level:

* pixels within 3.5 raw pixels of a reseau mark;
* pixels changed by the cleaning, more than 4 pixels from the star's center (spikes);
* hits; and
* fainter neighbors.

A star is used when it meets all of these conditions:

* It lies in a clear-filter frame of at most 16 s. The core fit's frames reach 15.36 s.
* The frame's catalog search ran to its requested depth. A search that stopped at its
  star budget can miss neighbors, so its blend flags are unreliable.
* It peaks 15 to 100 DN above the sky.
* It has no reseau mark within 7.5 pixels.
* It has no catalog neighbor within 24 pixels that is less than 3 magnitudes fainter,
  and none within 46 pixels that is less than 1 magnitude fainter.
* It lies 48 pixels or more inside the frame.

The stack's uncertainties are the scatter of bootstrap resamples of whole frames.
Kernels with a Moffat wing (four parameters) and a power-law wing (five) are fitted to
the stack with the simulator's half-width, 14 raw pixels. The power law is chosen when
it lowers the chi-square by more than two for its extra parameter (the Akaike
criterion). A fitted kernel replaces the core fit's when it lowers the chi-square by
more than the 95% point of chi-square with its number of parameters (9.49 for four).

.. list-table::
   :header-rows: 1

   * -
     - Narrow angle
     - Wide angle
   * - Stars, frames
     - 15, 9 (0.96 to 5.76 s)
     - 82, 26 (0.48 to 15.36 s)
   * - Light within 8 px over light within 4 px
     - 1.022 +- 0.021
     - 1.035 +- 0.021
   * - Ring 6 to 8 px, of the light within 4 px
     - 8e-5 +- 13e-5
     - 2e-5 +- 18e-5
   * - Chi-square over 25 points: core fit's kernel, Moffat, power law
     - 15.1, 8.4, 8.1
     - 11.8, 5.7, 5.3
   * - Fitted Moffat, raw pixels: sigma, ``w``, ``r0``, ``n``
     - 0.72, 0.06, 2.7 +- 8.3, 2.2 (bound)
     - 0.663 +- 0.032, 0.450 +- 0.061, 3.53 +- 1.00, 8.0 (bound)
   * - Fitted power law, raw pixels: sigma, ``w``, index, inner and outer radius
     - 0.74, 0.17, 2.2 +- 0.7, 0.1, 13.5
     - 0.74, 0.25, 4.5 +- 0.2, 2.8, 6.8
   * - Kernel set
     - Core fit's kept
     - Core fit's kept

The stars of both cameras have no light beyond 6 raw pixels: every ring from 6 to 32
pixels is zero within 1.2 times its uncertainty, which is 0.6e-4 to 1.8e-4 of the light
within 4 pixels. On the narrow angle camera the 15 stars do not fix the wing's form: the
best Moffat's index runs to its bound and its ``r0`` is unconstrained, and it improves
on the core fit's kernel by 6.7 in chi-square, short of 9.49, so that kernel stays. On
the wide angle camera the fitted Moffat improves on the core fit's kernel by 6.1, also
short of 9.49, and its index sits at the fit's bound of 8 with an ``r0`` error of 1.0, so
the core fit's kernel stays. The power law's fifth parameter lowers the chi-square by
only 0.4. The reduced chi-squares, 0.28 to 0.43, show that the bootstrap uncertainties
are larger than the stack's scatter about the fits.

A frame whose catalog search stopped at its star budget is left out, since an incomplete
search can miss a neighbor. The star-width records stopped their searches at 3,000
stars. Of the 76 Voyager 2 clear-filter frames with an accepted pointing fix and a search
that stopped there, 25 (one narrow angle and 24 wide angle) ran to their requested depth
at 12,000 stars, with 3,232 to 11,044 stars in their lists, and 13 more (all wide angle)
at 48,000, with 12,407 to 44,314. The other 38, all wide angle, stopped at 48,000
stars and are left out: 3 of them at 15.36 s, 1 at 30.72 s, and 34 of 96 s or more,
which include every frame over 61.44 s. The measurements at 12,000 and 48,000 stars are
in the records read by the fits, after the star-width records, so that a frame's
complete measurement replaces its stopped one.

*Elongation.* Real stars are not round. The ``fit`` command of
``util/star_photometry/voyager_iss_star_shape.py`` fits each Voyager 2 camera's stars
with an elliptical Gaussian core and the camera's wing held (the wing of the kernel
above), on the raw pixels within 5.5 raw pixels of each star's center. The stars and
frames are those of the wing measurement (``util/star_photometry/voyager_2_nac_psf/``
and ``voyager_2_wac_psf/``), the stars that peak 15 to 100 DN above the sky, so the
vidicon responds linearly.

Each star is drawn as the simulator draws it, with the core and wing integrated over the
pixel. Each star's flux, sky, and center are fitted on its own, and the core's two sigmas
and angle are shared by every star of the camera. The fit weights each star by its sky
noise. The held wing is normalized over the simulator's window, 14 raw pixels either side
of the center, as the wing measurement's kernel and the simulator's are. The errors are
bootstraps of whole frames with the star centers held. The angle is that of the long axis
from the sample axis toward the line axis. Results are in ``voyager_2_nac_shape/`` and
``voyager_2_wac_shape/``:

.. list-table::
   :header-rows: 1

   * -
     - Narrow angle
     - Wide angle
   * - Stars, frames, pixels fitted
     - 15, 9, 1,426
     - 82, 26, 7,778
   * - Long and short sigma, raw pixels
     - 0.763 +- 0.012, 0.527 +- 0.035
     - 0.744 +- 0.030, 0.351 +- 0.033
   * - Axis ratio
     - 1.45 +- 0.11
     - 2.12 +- 0.15
   * - Angle, degrees
     - -14.2 +- 2.9
     - -34.7 +- 2.2
   * - Chi-square: round core, elliptical core
     - 17,511, 9,309
     - 22,479, 15,831
   * - Kernel in GEOMED pixels: ``sigma_u``, ``sigma_v``, angle, ``w``
     - 1.039, 0.813, -14.4, 0.089
     - 1.072, 0.660, -34.9, 0.649

The ratio and angle belong to the camera, for three reasons.

First, the fits agree across splits of the sample. The sample is split by encounter,
exposure, and brightness, and each part is fitted on its own. On the wide angle camera
the three encounters (1981 to 1989) give 2.31 +- 0.83 at -36 +- 8 degrees, 2.78 +- 0.43
at -31 +- 1, and 1.85 +- 0.13 at -34 +- 3. The exposures of at most 3 s and over 3 s give
2.30 +- 0.52 at -40 +- 7 and 2.09 +- 0.13 at -33 +- 2. The fainter and brighter halves
give 2.38 +- 0.42 at -28 +- 2 and 2.10 +- 0.17 at -36 +- 2. The angles agree within their
errors across the encounters and the exposures, and differ across the brightness halves
by 8 degrees. Each split is tested alone, so that no star enters a chi-square twice: the
angles give 0.8 over 2 degrees of freedom across the encounters, 0.7 over 1 across the
exposures, and 9.5 over 1 across the brightness halves. The two brightness halves share
frames, so that test is made on their difference, bootstrapped by resampling the frames
of both halves together: ratio -0.28 +- 0.45 and angle -8.5 +- 2.8 degrees. The ratios
agree across the encounters (4.6 over 2, short of the 95% point, 6.0), the exposures
(0.16 over 1), and the brightness halves (0.4 over 1), and the Uranus frames give the
highest ratio.

The narrow angle stars are all on 1989 frames of 0.96 to 5.76 s. Their two brightness
halves give 1.47 +- 0.09 at -7 +- 5 and 1.45 +- 0.10 at -15 +- 3. The chi-square is 0.01
for the ratios and 1.3 for the angles over 1 degree of freedom (differences of
-0.02 +- 0.18 and -8.3 +- 7.3 degrees). Fitted frame by frame, the angle of the 17 wide
angle frames with two or more stars has a median of -33.5 degrees and a scatter (1.48
times the median absolute deviation) of 7 degrees, between -65 and -27. The six narrow
angle frames with two or more stars have a median of -15 and a scatter of 8.

Second, the resampling cannot cause the elongation. The median Jacobian of the tiepoint
map at the fitted stars is 1.163, 0.013, -0.012, and 1.172 (narrow angle) and 1.173,
0.009, 0.012, and 1.174 (wide angle) GEOMED pixels per raw pixel. That is within 1% of a
uniform stretch, which changes an axis ratio by under 1% and an angle by under 1
degree, and the bilinear interpolation's blur is the same along both axes.

Third, a smear from the platform's motion would not give one angle. A smear points along
the motion, which differs between frames, as the narrow angle frames that track a moon
or planet show (their stars are up to 2.8 times longer than wide in directions that
change between targets, and are left out). A smear would not put 26 frames of three
encounters, at exposures from 0.48 to 15.36 s, within 8 degrees of one angle.

The elongation is fixed on the detector, so it belongs to the camera's optics or its
vidicon readout, and the data do not separate the two. The kernel draws it either way.

The angle is the same for every choice of the fit. The fits vary the wing's fraction (0,
0.5, and 1.5 times the held value) and the fit radius (4, 5.5, and 7 raw pixels). The
narrow angle fit gives a ratio of 1.44 to 1.45 and an angle of -14.2 to -14.4 degrees.
The wide angle fit gives an angle of -34.7 to -36.0 degrees for the three fit radii and
for wing fractions of zero, half the held fraction, and the held fraction. With 1.5
times the held fraction the wing outweighs the core and a frame's fit collapses to a
zero short axis, so the ratio is unbounded.

The wide angle ratio depends on the held wing, since its core and wing share the star's
light: 1.57 without a wing, 1.72 with half the fraction, and 2.12 held (reduced
chi-square 2.13, the lowest of the three). It is 2.12 at the fit radii of 4 and 7 raw
pixels. In a separate study, a single-Gaussian fit to each star, without the wing, gave
1.2 to 1.7 at about -41 degrees on the wide angle camera and 1.4 at about -12 degrees on
the narrow angle camera. The fit here keeps the wing drawn by the simulator, so its
ratio is the core's and is larger. The fit leaves a reduced chi-square of 6.8 (narrow
angle) and 2.1 (wide angle): the model does not follow every star's pixels to their
noise, and the bootstrap errors carry that scatter.

.. The single-Gaussian study is tracked as issue #1259.

The raw kernel is carried to GEOMED pixels by ``resampled_kernel`` in
``util/star_photometry/star_psf_summary.py``: stretched by the camera's median stretch
(1.175 and 1.180, from the table below), blurred by the bilinear interpolation, and
fitted with an elliptical core. It matches its target to 0.34% (narrow angle) and 0.55%
(wide angle) of the peak. The aperture factor of the zero points does not change, since
the 6 pixel aperture holds the whole core: 1.0238 (narrow angle) and 1.0202 (wide angle)
for the round and the elliptical kernel.

**GEOMED stretch.** The archive resamples each 800 by 800 raw frame onto the 1000 by 1000
GEOMED grid through the frame's ``*_GEOMA.TAB`` tiepoints, which carry the reseau marks
of the raw frame to fixed places on the GEOMED grid. The stretch is GEOMED pixels per raw
pixel, one over the square root of the raw area covered by a GEOMED pixel, from the
map's derivatives (``geomed_stretch_grid`` in
``util/star_photometry/voyager_iss_star_limits.py``, run by the ``stretch`` command of
``util/star_photometry/voyager_iss_star_psf.py``, output in
``util/star_photometry/voyager_geomed_stretch.json``). It was measured on 2026-12-23 on
40 frames of each camera, spaced evenly through the camera's GEOMED products in the
PDS3 indexes of ``VGISS_5xxx`` to ``VGISS_8xxx``, on a 10-pixel grid over the 92% of the
GEOMED frame covered by the tiepoints:

.. list-table::
   :header-rows: 1

   * -
     - ``vgiss_1_nac``
     - ``vgiss_1_wac``
     - ``vgiss_2_nac``
     - ``vgiss_2_wac``
   * - Center (within 50 px)
     - 1.166
     - 1.173
     - 1.162
     - 1.166
   * - Median over the frame
     - 1.180
     - 1.186
     - 1.175
     - 1.180
   * - 90th percentile over the frame
     - 1.236
     - 1.240
     - 1.228
     - 1.239
   * - 500 px or more from the center
     - 1.237
     - 1.245
     - 1.228
     - 1.241
   * - Reseau marks: median neighbor distance, GEOMED and raw pixels
     - 57.34, 47.30
     - 57.33, 47.27
     - 57.37, 47.60
     - 57.40, 47.32
   * - 440-sample band: middle line, median over lines, widest line
     - 515.2, 515.4, 527
     - 518.3, 518.4, 532
     - 514.3, 515.3, 528
     - 514.5, 514.7, 527

Each length takes the value that suits how the simulator draws it:

* The star zero points take the square of the median over the frame, the area factor of
  a star at a typical place (see Star zero points).
* ``reseau_scars.positions`` selects each camera's own table of the 202 marks on the
  GEOMED grid, ``src/spindoctor/sim/instruments/reseau/<camera>.csv``. Each frame's
  ``*_RESLOC.TAB`` gives the marks in the raw frame, and the tiepoints of its
  ``*_GEOMA.TAB`` carry each to the GEOMED grid, where a camera's marks sit at the same
  place on every frame. Both tables lack a PDS3 table label, so
  ``util/reseau/build_reseau_positions.py`` reads both as comma-separated text.
  It takes 40 frames of each camera, spaced evenly through the star-field cohort's
  index, and stores each mark's median position on the GEOMED grid and in the raw frame
  (zero-based line and sample). The raw positions of a mark differ from frame to frame by
  0.3 to 0.6 pixel at the median and at most 3.3 to 4.9 pixels on the four cameras. A mark
  falls at the same GEOMED place on 95 percent of the mark-and-frame pairs (to 1e-12
  pixel, because the tiepoints sit on the marks), and differs from its median by at most
  0.4, 0.5, 0.5, and 0.6 pixel on the four cameras. The marks are not one uniform
  lattice: the 82 marks within 400 pixels of the center along each axis form a square
  grid 92 GEOMED pixels on a side, and the other 120 lie in a denser border. The
  median distance between neighboring marks is 57.3 to 57.4 pixels on the four
  cameras. Each scar is a disc of ``patch_radius_px`` raw pixels, the camera model's
  radius, drawn at the mark's raw position.
* ``edited_frame.band_width_px`` takes the band's median width over the GEOMED lines.
  On each line the width is the distance between the two points mapped by the tiepoints
  from the band's raw edges. The band widens toward the top and bottom lines, and the
  simulated band has straight edges. On the raw product of one 1:2 edited frame of
  each camera (C1570945, C1570956, C1996650, and C1996657) the band is the middle 440
  samples, with zero DN outside it. On the GEOMED products of C1570956 and C2041429,
  where the scene lets the band's edges be read against the calibrated zero DN outside
  it, the band is 518.7 and 514.2 pixels wide at the middle line, within 0.4 pixel of
  the tiepoints' width. Other sampled edited raw products hold bands of 400, 480, 544,
  and 88 samples, widths that are not in the published list of edited modes.

The simulator writes the missing-data marker outside the band. On the two edited GEOMED
products read for this (C1570945 and C1996650), the pixels outside the band hold the
calibration of zero raw DN, a negative I/F.

**Raw grid.** Each entry states ``raw_grid`` in its vidicon chain, the 800 by 800 raw
frame and the table of reseau marks that anchors the resample. A full 1000 by 1000 frame
is drawn on the GEOMED grid and carried to the raw grid, drawn through the vidicon chain
there, and resampled back. A scene whose frame is smaller than the product frame is drawn
on its own grid.

* *The map.* The 202 marks of the camera's table sit at one GEOMED and one raw position
  each. The map between the grids is piecewise linear over a triangulation of the marks,
  and both directions use the same triangulation. The tool that builds the table maps each
  frame's marks through its tiepoints in the same piecewise-linear way.
* *Anchor ring.* A triangulation of the marks alone joins distant marks along the frame's
  edges. On each camera 17 to 22 of its triangles reverse orientation on the other grid,
  which would fold the map there. The triangulation therefore continues over a ring of
  anchor points 60 pixels outside the GEOMED frame. A thin-plate spline through the marks
  places the anchors on the raw grid. No triangle of the four cameras' meshes reverses
  orientation.
* *Round trip.* A point carried to the raw grid and back returns to its place to within
  6e-13 pixel over the whole frame, edges included.
* *Flux near the edges.* A source near a frame edge keeps its flux through the raw grid
  and back to within 2.1%. The test draws 12 Gaussians of 1.5 pixel sigma near the edges
  on each camera, and their flux ratios run from 0.979 to 1.019.
* *Stretch.* The map's stretch matches the tiepoint measurement (see GEOMED stretch),
  whose per-camera results are stored in ``voyager_geomed_stretch.json``. At the center
  and at the median the two agree within 0.2% on all four cameras. At the 90th percentile
  they agree within 1.3%. The table below gives the medians.
* *Fill beyond the hull.* The archive's geometric correction also fills the GEOMED area
  beyond the marks' hull, up to the raw frame's edge. The check reads 40 frames per camera
  and keeps those whose raw calibrated product is lit at its edges: 12, 30, 23, and 28
  frames. On those frames the archive filled between 4,000 and 6,500 of the 81,300 pixels
  outside the frame's own tiepoint hull. The check fits a thin-plate spline to each
  frame's own tiepoints, as the simulator fits one to the marks to place its anchors. That
  spline misclassifies a median of 215, 393, 394, and 234 of those pixels
  (``util/reseau/results/extension_check.json``).
* *Coverage and border.* The raw frame covers about 90% of the GEOMED frame. The rest is
  the product's resample border, which the simulator leaves at the missing-data marker
  (see Units). The table gives the border's width in pixels at the top, bottom, left, and
  right edges. It compares the simulated border with the median over the camera's GEOMED
  frames.

  .. list-table::
     :header-rows: 1

     * - Camera
       - Median stretch: map, tiepoints
       - Coverage (%)
       - Border, simulated
       - Border, archive median
     * - ``vgiss_1_nac``
       - 1.180, 1.180
       - 90
       - 5, 12, 10, 17
       - 3, 11, 10, 16
     * - ``vgiss_1_wac``
       - 1.186, 1.186
       - 91
       - 4, 14, 5, 8
       - 2, 12, 2, 7
     * - ``vgiss_2_nac``
       - 1.174, 1.175
       - 89
       - 10, 9, 10, 6
       - 10, 8, 10, 8
     * - ``vgiss_2_wac``
       - 1.178, 1.180
       - 90
       - 0, 17, 11, 22
       - 0, 17, 10, 21

* *Raw frame.* The downsample stage gives each raw pixel the mean of the oversampled
  planes over the pixel's footprint. The footprint is a square whose side is the pixel's
  stretch, centered on the pixel's mapped place. The mean avoids any interpolation of the
  GEOMED grid, which would blur a star's core. A raw pixel takes the mean, not the sum, so
  its DN is the level of the GEOMED planes at that place, although its footprint covers
  more than one GEOMED pixel. The archive's resample also carries a pixel's DN level
  unchanged between grids of different pixel size. The planes carry a margin past the
  GEOMED frame. The margin holds the footprints of the edge raw pixels that map beyond the
  frame. Those footprints reach 0, 0, 0, and 7 GEOMED pixels past the frame on the
  Voyager 1 narrow angle, Voyager 1 wide angle, Voyager 2 narrow angle, and Voyager 2 wide
  angle cameras. Stars are drawn with the configured kernel, which is the raw kernel
  stretched to GEOMED pixels (see PSF kernel), and integrated over the raw pixel.
* *Vidicon chain and archive steps.* The detector stage then runs the vidicon chain on the
  raw grid: the read noise, the banding, the residual image, the beam bend, and the 8-bit
  digitization, in raw pixels. The telemetry stage applies the reseau scars, at the raw
  positions of the marks, and the despike, on the raw grid, where the archive applies
  them.
* *Resample.* The frame is resampled to the GEOMED grid by bilinear interpolation, which
  is how the archive resamples (see PSF kernel). The structured-loss modes act on the
  GEOMED grid after it.

The resample correlates the read noise between neighboring GEOMED pixels, so the product's
sky noise and the star damage of the despike follow from drawing them on the raw grid. The
resample also lowers white noise. A raw frame of unit-variance white noise, resampled
through any of the four maps, has a standard deviation of 0.667 over the covered area 100
pixels in from the edges (``util/reseau/results/extension_check.json``). The read noise
values are measured on raw frames and applied on the raw grid, so the resample applies
this factor once, as it does to the archive's frames.

**Distortion residuals.** Each entry states its own block, from the star-field
distortion analysis. A positive ``k1`` draws a star inward, and the analysis
converts the stars' fitted outward displacement to the warp's coefficients over
the field radii covered by its stars.

.. list-table:: Distortion residual per entry
   :header-rows: 1

   * - Entry
     - ``k1``
     - ``k2``
     - ``nonradial_rms_px``
     - Source
   * - ``vgiss_1_nac``
     - 4.90e-04
     - -1.63e-03
     - 0.2
     - the Voyager 2 narrow angle measurement on 19 kept frames of 27
   * - ``vgiss_1_wac``
     - 1.14e-02
     - -2.51e-02
     - 0.2
     - this camera's 4 verified library star frames
   * - ``vgiss_2_nac``
     - 4.90e-04
     - -1.63e-03
     - 0.2
     - this camera's 19 kept frames of 27
   * - ``vgiss_2_wac``
     - 6.30e-03
     - -1.52e-02
     - 0.2
     - 16 of this camera's 20 kept frames of 45

The Voyager 1 narrow angle camera has no measurement of its own: its star frames
lock, but too few stars on each can be measured. Its entry carries the Voyager 2 narrow
angle block as a stand-in until it is measured. The Voyager 2 narrow angle camera is
built to the same telescope design on the other spacecraft, which makes it the most
similar camera that has a measurement. The part of the residual that comes from each
camera's own vidicon may differ.

.. Why the Voyager 1 narrow angle search keeps one star is tracked as issue #1796.

The Voyager 2 wide angle block leaves out the four of its 20 kept frames whose residual
exceeds twice the median, one of them a frame whose star-only lock lies 450 px from the
other frames' locks. The measured stars reach 0.73 to 0.87 of the half diagonal, so the
value of a block at the corner is an extrapolation: 6.7 px for the Voyager 2 wide angle
block, 10.7 px for the Voyager 1 wide angle block, whose outer rise rests on two
stars, and 0.8 px for the Voyager 2 narrow angle block. The Voyager 2 narrow angle block
draws its farthest star, at 0.87 of the half diagonal, 0.35 px outward.
The non-radial wander is 0.2 px on every entry. On the three measured cameras the
non-radial RMS, 0.20 to 0.25 px, lies below the centroid floor of 0.25 to 0.32 px, so
the measurement cannot tell a wander of that size from centroid noise. The wander is
drawn because the resampled vidicon geometry carries coherent tangential distortion,
which a radial polynomial cannot represent.

**Artifact-mode availability.** The instrument entry's ``artifact_modes.offered``
lists its modes, and the simulator guide's mode tables
(:ref:`sim-telemetry-modes` and :ref:`sim-detector-modes`) give each mode's
cameras. Its detector model is ``vidicon``, so the modes that act in the CCD
chain alone are unavailable to it. The entry states the reason for
``fixed_pattern``: the vidicon DN chain has no fixed-pattern stage, so if a
scene asks for the mode, validation fails with that reason. ``reseau_scars``
(the reseau-removal patches left by archive processing) and ``despike`` (the archive's
replacement of pixels sharply brighter than their line neighbors) are telemetry-stage
modes, because they emulate archive processing rather than a detector or transmission
defect. They act on the raw grid, before the resample to the GEOMED grid and the
structured-loss modes (see Raw grid).

The edited modes downlink a centered band of 608, 440, 272, 160, or 80 of the 800
samples in a raw line. Each entry's shape defaults give ``edited_frame`` the
440-sample band on the GEOMED grid (see GEOMED stretch above): 515 pixels on
``vgiss_1_nac``, ``vgiss_2_nac``, and ``vgiss_2_wac``, and 518 on ``vgiss_1_wac``. A
scene that sets only a ``probability`` gets that band. The entries have no
``instrument_defaults``, so no mode is on by default. The shape defaults give
``banding`` the published coherent component, vertical bands of 0.25 DN at 8 raw pixels,
which a frame carries only when its scene turns the mode on (see Banding below). The
shape defaults give ``reseau_scars`` the 202 marks of
the camera's own table, at their raw positions (see GEOMED stretch above).
``native_frame_size_px`` is 1000, the GEOMED product's size, which the realism
match uses to tell a full frame from a subframe.

**Units.** A frame from any of the four cameras is in I/F, with a ``0`` missing-data
marker. The simulator reads the same configuration block as real navigation, so a
simulated frame carries the units and marker of the GEOMED product: the product stores
I/F as scaled integers and fills lost pixels and its resample border with zero, about
10% of each frame. The calibrated Cassini instruments share the I/F units and the ``0``
marker.

The four Voyager entries keep a full well, which clips at 255 DN. The clip sets an I/F
ceiling of 255 divided by the frame's DN per unit I/F. That scale follows the filter, the
exposure, and the Sun distance (see :ref:`Instruments <sim-instruments>`): the ceiling is
2.49 for ``vgiss_1_nac`` through the clear filter for 0.24 s, and higher for a shorter
exposure or a filter that passes less light. An author should expect a frame to span
from about 0 to about 1: the dark sky sits near 0, at the camera's calibrated sky level
(see Sky level below), and the noise takes part of it below 0. A display tool whose
range is set for DN frames shows a Voyager frame as black, because the frame's values
run only up to about 1.

**Sky level.** The calibration inverse subtracts the bias pedestal and then adds the
frame's calibrated sky level on the frame's own DN scale: the camera's value for the
frame's filter, times the exposure, times the Sun distance factor. The level is a number
of DN, and its I/F follows the scale. For ``vgiss_1_nac`` through CLEAR at 1 s at the
9.5 AU reference distance, the camera's median level of 0.16 DN is 3.7e-4 I/F (0.16 over
427). A Voyager entry cannot state ``calibrated_sky_if``.

The frame's level comes from one of three places.

* A scene that sets ``detector.calibrated_sky_dn`` takes that level, which may be
  negative. A real frame's matched scene in the realism match sets the frame's far-sky
  level, and so does the photometric-law study's twin of a disc on the frame (see Realism
  match above).
* A scene that turns on the camera's ``noise`` group draws its level from a normal
  distribution about the camera's median, ``calibrated_sky_dn`` in the ``vidicon`` block.
  The standard deviation is the camera's frame-to-frame scatter,
  ``calibrated_sky_scatter_dn``. The draw comes from the stream ``detector/sky_level`` of
  the scene's noise seed, so the level changes with the scene's noise seed
  (``noise_seed``).
* Any other scene takes the camera's median.

Each camera's level is measured on its own frames by
``util/vgiss_dn_scale/measure_sky.py`` (results in
``util/vgiss_dn_scale/results/sky.json`` and ``sky_frames.csv``, 2026-12-26). The frames
are those of the DN-scale measurement (see Surface DN scale above), 12 for each camera
and filter. A 32 by 32 patch is dark sky when the ground pipeline left all its pixels
unedited, none is saturated or on the frame border, its calibrated level is within 6 DN
of 0, its four quadrants agree with its median to 1 DN, and it has no star. A frame
needs 8 such patches. A frame's level is the median CALIB I/F of its dark patches times
the frame's DN per unit I/F, and each entry takes the median over its frames.

.. list-table::
   :header-rows: 1

   * - Camera
     - Frames
     - Patches
     - Level (DN)
     - Scatter of one frame (DN)
     - 16th to 84th percentile (DN)
     - Medians by filter (DN)
   * - ``vgiss_1_nac``
     - 72
     - 12242
     - 0.16
     - 0.92
     - -0.63 to 1.32
     - -0.23 to 0.55
   * - ``vgiss_1_wac``
     - 84
     - 14966
     - 0.00
     - 1.31
     - -1.12 to 1.32
     - -0.88 to 0.77
   * - ``vgiss_2_nac``
     - 72
     - 8292
     - 0.38
     - 0.73
     - -0.40 to 1.54
     - 0.15 to 0.65
   * - ``vgiss_2_wac``
     - 84
     - 13180
     - 0.27
     - 1.58
     - -1.07 to 1.77
     - -0.46 to 1.04

The scatter is the robust standard deviation over frames. The level is a dark-subtraction
residual and takes either sign, so the real calibrated sky goes below 0: the 16th
percentile is negative on every camera. The frame-to-frame scatter, 0.73 to 1.58 DN, is
larger than each camera's median, and the per-filter medians of one camera differ by up to
1.65 DN. Each entry's ``calibrated_sky_scatter_dn`` is the scatter in the table. The
measured distribution is roughly normal near its center. Its upper tail is longer than the
normal distribution's on every camera, and its lower tail is longer on the Voyager 2
cameras only. The table gives the measured percentiles beside those of the normal
distribution drawn by the simulator.

.. list-table::
   :header-rows: 1

   * - Camera
     - 2.5th percentile, measured / drawn (DN)
     - 16th percentile, measured / drawn (DN)
     - 84th percentile, measured / drawn (DN)
     - 97.5th percentile, measured / drawn (DN)
   * - ``vgiss_1_nac``
     - -1.02 / -1.65
     - -0.63 / -0.77
     - 1.32 / 1.08
     - 3.81 / 1.97
   * - ``vgiss_1_wac``
     - -2.11 / -2.56
     - -1.12 / -1.31
     - 1.32 / 1.31
     - 3.37 / 2.56
   * - ``vgiss_2_nac``
     - -2.57 / -1.05
     - -0.40 / -0.35
     - 1.54 / 1.11
     - 2.44 / 1.81
   * - ``vgiss_2_wac``
     - -3.99 / -2.82
     - -1.07 / -1.31
     - 1.77 / 1.85
     - 3.43 / 3.36

The draw does not depend on the filter or the exposure. The rank correlation of the level
with the exposure is 0.20, 0.32, -0.26, and -0.07 on ``vgiss_1_nac``, ``vgiss_1_wac``,
``vgiss_2_nac``, and ``vgiss_2_wac``, so its sign changes from camera to camera.

The level of ``vgiss_1_wac`` is 0, so a noise-free sky pixel of that camera calibrates to
exactly 0 I/F, the missing-data marker. The calibration inverse moves a pixel that lands
exactly on the marker to the next float above it, so the pixel counts as data. The reseau
scars, the codec, and despike recompute valid pixels after the inverse, and each of them
moves a valid pixel put exactly on the marker to the next float above it. Without that
step, the reseau scars' smoothing of such a sky would underflow back to exactly 0.

**Sky pattern.** The real calibrated dark sky is not flat. Its level changes smoothly
across each frame, and the darkest quarter of a frame's dark patches lies 0.22 to 0.33 DN
below the median of its patches. The realism match takes a frame's sky level on its
darkest quarter, so the pattern moves that level below the frame's own level. A scene that
turns on the camera's ``noise`` group adds a surface in raw DN to the frame, drawn from
the stream ``detector/sky_pattern``. The real pattern lies in the raw signal, so the
surface is added before the bias, the quantization, and the ADC clip. A saturated pixel
therefore reads the ceiling even where the surface is negative. The coordinates ``v`` and
``u`` run from -1 to 1 across the camera's field along the lines and the samples. The
surface has five terms: ``v``, ``u``, ``(3 v^2 - 1) / 2``, ``(3 u^2 - 1) / 2``, and
``v u``. Each averages to 0 over the field, so the surface leaves the frame's level as it
is. Each frame draws the coefficient of each term from a normal distribution of mean 0,
whose standard deviation is the term's value in the ``sky_pattern`` block of the camera's
``vidicon`` block. A frame on the raw grid spans the field. A frame that covers less than
the camera's field holds the middle of the same surface.

The values are measured by ``util/vgiss_dn_scale/measure_sky_pattern.py`` (results in
``util/vgiss_dn_scale/results/sky_pattern.json``, 2026-12-28) on the frames used for the
sky level that have at least 30 dark patches. A patch's level is the mean calibrated DN of
its pixels, leaving out a pixel beyond the patch's outlier limit. Each frame's patch
levels are fitted with a constant and the five terms, with ``v`` and ``u`` spanning the
raw frame. A term's value is the robust spread of its coefficient over the frames. The
coefficients' medians lie within 0.12 DN of 0.

.. list-table::
   :header-rows: 1

   * - Camera
     - Frames (patches)
     - ``v`` (DN)
     - ``u`` (DN)
     - ``(3 v^2 - 1) / 2`` (DN)
     - ``(3 u^2 - 1) / 2`` (DN)
     - ``v u`` (DN)
     - Fraction of the variance fitted, plane / five terms
     - Scatter about the fit (DN)
   * - ``vgiss_1_nac``
     - 69 (12182)
     - 0.58
     - 0.24
     - 0.16
     - 0.19
     - 0.18
     - 0.69 / 0.79
     - 0.083
   * - ``vgiss_1_wac``
     - 84 (14966)
     - 0.60
     - 0.16
     - 0.22
     - 0.28
     - 0.29
     - 0.52 / 0.73
     - 0.10
   * - ``vgiss_2_nac``
     - 69 (8245)
     - 0.49
     - 0.23
     - 0.20
     - 0.12
     - 0.16
     - 0.69 / 0.81
     - 0.090
   * - ``vgiss_2_wac``
     - 82 (13139)
     - 0.59
     - 0.16
     - 0.22
     - 0.14
     - 0.17
     - 0.69 / 0.83
     - 0.095

The fractions are medians over the frames. The largest term on every camera is the
gradient down the lines, ``v``. The residuals of two patches one patch apart correlate at
0.91 to 0.94, and the correlation falls to 0.31 to 0.45 at 8 patches (256 raw pixels) and
to -0.16 to -0.07 at 16 patches (``vgiss_2_nac`` has too few pairs at that lag). The
scatter about the fit, 0.08 to 0.10 DN, is structure on smaller scales than the five
terms, and the simulator does not draw it.

The pattern changes from frame to frame. Averaged cell by cell over the frames, the
residual maps spread by 0.07 to 0.11 DN, far less than one frame's residuals do. The
averages over two random halves of the frames correlate at 0.49, 0.07, 0.63,
and 0.31 on the four cameras. A fixed pattern would give a correlation near 1 and a spread
near that of one frame's residuals. The simulator therefore draws a new surface on every
frame.

Frames taken close together share their pattern. Over the 78 pairs of frames of one camera
taken at most 90 minutes apart, the gradients down the lines differ by a median of 0.12 DN
(quartiles 0.04 and 0.22 DN), against 0.59 DN between the other pairs. The compared frames
of the realism match show the same within their sequences (see Realism match above).

The frames whose target in the PDS3 index is a moon have a shallower darkest quarter than
those whose target is a planet or Saturn's rings. Each frame's value is the offset of its
dark patches' darkest quarter below their median. The table gives the median of those
values over each group.

.. list-table::
   :header-rows: 1

   * - Camera
     - Moon frames
     - Darkest quarter (DN)
     - Planet and ring frames
     - Darkest quarter (DN)
   * - ``vgiss_1_nac``
     - 6
     - -0.21
     - 63
     - -0.24
   * - ``vgiss_1_wac``
     - 16
     - -0.28
     - 68
     - -0.33
   * - ``vgiss_2_nac``
     - 15
     - -0.13
     - 54
     - -0.26
   * - ``vgiss_2_wac``
     - 9
     - -0.25
     - 73
     - -0.29

A sequence is a run of frames of one camera, each taken at most 90 minutes after the one
before. Frames of one sequence share their sky, so the test counts the moon frames of one
sequence as one observation and its planet frames as another, each at the median offset of
its frames. A permutation test of the two groups' mean ranks over these observations,
within each camera, gives a one-sided p of 0.0009 pooled over the four cameras. A sequence
that has both moon and planet frames gives two observations. Each shuffle either swaps
their two labels or leaves them, and permutes the labels of the other observations among
themselves. The p is below 0.001 on ``vgiss_2_nac``, 0.02 on ``vgiss_2_wac``, 0.23 on
``vgiss_1_nac``, and 0.36 on ``vgiss_1_wac``. The measurement does not include a frame of
a star field or of empty sky. The frames, the pairs, and the test are in
``sky_pattern.json`` (``frames``, ``close_pairs``, and ``moon_frames``), from the same
script.

The surfaces drawn this way reproduce the darkest quarter. For each frame, 20 surfaces
are drawn at that frame's patches, and the frame's value is the median offset of their
darkest quarter below their median. The table gives the median of those values over the
frames. The fitted surfaces are each frame's own fit of the five terms.

.. list-table::
   :header-rows: 1

   * - Camera
     - Real patches (DN)
     - Fitted surfaces (DN)
     - Drawn surfaces (DN)
   * - ``vgiss_1_nac``
     - -0.24
     - -0.25
     - -0.30
   * - ``vgiss_1_wac``
     - -0.33
     - -0.32
     - -0.29
   * - ``vgiss_2_nac``
     - -0.22
     - -0.21
     - -0.24
   * - ``vgiss_2_wac``
     - -0.27
     - -0.25
     - -0.24

On three of the four Voyager catalog scenes, the drawn pattern moves the navigator's
answer by 0.02 px at most. On ``vgiss_1_nac_disc`` the disc correlation and the limb fit
give the same answers with and without the pattern, to within 0.011 px. The blob centroid
moves by 0.01 px, and the ensemble drops it either way, because the disc and limb answers
supersede it. With the pattern, the fused answer is the disc correlation's alone, at
confidence 0.81, and lands 0.39 px off. Without it, the disc and limb answers fuse at
0.99, and the answer lands 0.37 px off, 0.03 px from the answer with the pattern.
Drawing the pattern on the raw grid's 800 by 800 pixels takes 1.6 ms, and a whole render
of the ``vgiss_1_wac_saturn`` catalog scene takes 3.2 s with it or without it (medians of
7 interleaved renders each, 2026-12-28).

**Dark-sky ceiling.** The realism match compares the sky of a frame pair only on patches
that lie on dark sky in both frames (see :ref:`sim-realism-match`). A patch lies on dark
sky when its mean is at most the camera's ``dark_sky_ceiling_if`` above the calibrated sky
residual. A Voyager entry cannot set ``calibrated_sky_if``, so the test uses the generic
entry's 4e-5 I/F, which is negligible here. The ceiling is 7.0e-3 I/F on ``vgiss_1_wac``
and 5.0e-2 I/F on the other three cameras. Each value was chosen from the levels of the
darkest quarter of the uniform patches on the camera's matched frames, real and
simulated, and sits in an empty interval of those levels above the dark sky. Because the
sky level is a number of DN, its I/F follows the frame's DN per unit I/F, which runs from
23 to 64000 over the matched frames. One DN of sky is up to 4.3e-2 I/F on the shortest
frames, so the ceiling has to clear their dark sky. The levels below are in I/F.

* ``vgiss_1_nac``: real dark sky lies at -5.7e-3 to 1.1e-3 and simulated sky at 6.7e-5
  to 1.4e-3. No body or ring patch enters a darkest quarter, so these frames bound the
  ceiling only from below. The camera takes the value of the Voyager 2 cameras, which lies
  below every patch on a lit body on the real and simulated Voyager matched frames. The
  lowest such patch lies on the real ``vgiss_1_wac`` Callisto frame (C1642205), at
  7.58e-2. The lowest on a simulated frame lies on the simulated ``vgiss_1_wac`` Io frame
  (C1638927), at 1.02e-1.
* ``vgiss_1_wac``: real dark sky lies at -1.9e-3 to 5.6e-3, and the two Saturn frames,
  whose sky carries scattered light, give the top. The sky of the Io frame through the
  SODIUM filter (C1638927) lies at 9.1e-3 to 1.1e-2, 8.7 to 10.7 DN, and brightens toward
  Io across the whole frame. The real levels leave one empty interval, from 5.6e-3 to
  9.1e-3, and the ceiling sits in it. Simulated sky lies at -3.1e-4 to just below 0.
* ``vgiss_2_nac``: real dark sky lies at -3.2e-3 to 2.6e-2. The top comes from the star
  frame C1205021, of 0.48 s, whose sky of 0.3 to 0.8 DN is 9.6e-3 to 2.6e-2 in I/F.
  Simulated sky lies at 5.3e-5 to 1.6e-2. The lowest patch on a lit body lies on the
  simulated Ganymede frame, at 3.66e-1.
* ``vgiss_2_wac``: real dark sky lies at -1.0e-1 to 3.1e-2. The bottom is the star frame
  C1036959, and the top the star frame C1036118, of 0.18 s, whose sky of 1.7 to 2.0 DN is
  2.7e-2 to 3.1e-2 in I/F. Simulated sky lies at 7.5e-5 to 3.9e-3. On the simulated
  Neptune frame (C1137515), 8 of the 132 darkest-quarter patches lie on the disc, at
  3.66e-1 and above, and the ceiling drops them. Every darkest-quarter patch of the real
  frame lies on the sky, and its disc patches lie at 3.43e-1 and above.

Any ceiling from 3.1e-2 to 3.43e-1 gives the same verdicts on ``vgiss_1_nac``,
``vgiss_2_nac``, and ``vgiss_2_wac``. The brightened sky of C1638927 lies above the
``vgiss_1_wac`` ceiling, so every real sky patch of that frame fails the test, and its
pair is dropped. A ceiling from 1.1e-2 up would compare that brightened sky with the
simulated frame's dark sky. The ceiling bounds a patch only from above, so the four
patches of C1036959, at -1.0e-1 I/F (about -35 DN), are kept, and its pair is compared.

**Banding.** The published coherent component of the vidicon readout, vertical bands of
about 0.5 DN peak to peak at 8 raw pixels, is not found at that size in the archive's
frames. ``util/vgiss_dn_scale/measure_sky.py`` measures it on RAW windows of 32 lines by
256 columns, eight adjacent dark patches, taken from the dark sky of the lit frames
above and from the archive's dark frames (target DARK, shutter closed, low gain, 1:1
edit mode, up to 40 per camera). The mean over a window's 32 lines lowers the pixel
noise and keeps a component that is the same down a column. The column-mean profile,
with its straight-line fit removed and a Hann taper applied, gives the amplitude at each
frequency. A camera's power spectrum is the mean over its windows, and its noise floor
is the median power between 0.05 and 0.235 cycles per raw pixel, leaving out 0.105 to
0.145 around the 8-pixel line, divided by the median-to-mean ratio of the gamma
distribution described next. One window's noise power at a frequency follows an
exponential distribution, so the mean over M windows follows a gamma distribution, whose
median is 0.996 to 0.999 of its mean for these window counts. The amplitude at the line
is the square root of the excess of the peak power between 0.115 and 0.135 cycles per
pixel over the floor. The 2-sigma upper bound adds twice the standard deviation of the
mean power at the peak to that difference before the root. The windows come from frames
of different noise levels, and the windows of one frame share its pixel pattern, so the
standard deviation comes from the windows' own powers with the frame as the unit. Each
frame's window powers are summed, and the standard deviation comes from how far those
sums scatter about each frame's share of the mean power (its window count times the
mean). The same estimate at the frequencies of the reference band, where no line lies,
gives the standard deviation under noise alone, the unit of a peak's height above the
floor. A second estimate averages the windows' complex Fourier coefficients before
taking the power, with each window's phase referred to its first raw column, which keeps
a band fixed to the detector's columns and cancels one whose phase changes from window
to window.

.. list-table::
   :header-rows: 1

   * - Camera
     - Dark frames
     - Dark windows
     - Bound on dark frames (DN)
     - Lit frames
     - Lit windows
     - Bound on lit frames (DN)
   * - ``vgiss_1_nac``
     - 37
     - 383
     - 0.011
     - 69
     - 465
     - 0.015
   * - ``vgiss_1_wac``
     - 40
     - 287
     - 0.029
     - 77
     - 528
     - 0.043
   * - ``vgiss_2_nac``
     - 37
     - 89
     - 0.013
     - 60
     - 162
     - 0.0097
   * - ``vgiss_2_wac``
     - 40
     - 299
     - 0.020
     - 71
     - 368
     - 0.020

The frame counts are the frames that gave at least one window. The largest power inside
the line band is 1.07 to 1.61 times the floor, at 0.115 to 0.135 cycles per pixel, an
amplitude of 0.005 to 0.035 DN. Noise alone lifts the largest power somewhat above the
floor: one standard deviation of the mean power under noise alone is 0.060 to 0.106 of
the floor. The highest peak, 1.61 times the floor and 0.035 DN at 0.121 cycles per
pixel, is on the lit sky of ``vgiss_1_wac``. It lies about 8.1 standard deviations of
noise alone above the floor, so that camera's lit sky holds a band of about 0.035 DN,
with a bound of 0.043 DN. The other seven peaks lie 0.8 to 4.3 standard deviations above
their floors, the highest on the lit sky of ``vgiss_1_nac`` at 0.011 DN, and each lies
under its bound. The coherent average of the lit windows of ``vgiss_1_wac`` peaks at the
same frequency with 0.018 DN, a power about five times its floor of 0.009 DN. Noise
alone gives a coherent power that high at about one frequency in 160, so part of the
band is probably fixed to the detector's columns. Each bound lies more than five times
below the published 0.25 DN amplitude, and the band of ``vgiss_1_wac`` is about 1/15 of
its frame-to-frame noise of 0.53 DN, so no entry turns ``banding`` on by default.

**Cosmic rays.** The vidicon's cosmic-ray stage reads the rate as events per
pixel per second of exposure, with no readout dwell, and each hit saturates the
pixels it lands on, with no diffusion (see :ref:`sim-detector-stage`). The
catalog rate is a retained zero. The cohort measures a mean per-frame transient spike
fraction of 2.93e-4, 2.37e-4, 1.34e-5, and 1.9e-5 on the Voyager 1 narrow angle, Voyager
1 wide angle, Voyager 2 narrow angle, and Voyager 2 wide angle cameras, with stationary
spikes set apart. The reseau-anchored resampling interpolates most hits away, so the
fraction cannot say how many hits the target took.

**Read noise.** The line noise of every entry (``read_noise_line_dn``) and the pixel
noise of each narrow angle entry (``read_noise_pixel_dn``) are measured on that camera's
own raw dark frames, before any resample, by ``--read-noise`` of
``util/vgiss_dn_scale/measure_dn_scale.py`` (results in
``util/vgiss_dn_scale/results/read_noise.json``). A pair is two consecutive dark frames
(target DARK, shutter closed, low gain, 1:1 edit mode) of one volume, filter, exposure,
and scan rate, taken within 30 minutes of each other. Each camera contributes at most 12
pairs per scan rate, spread over the mission. The difference of a pair holds the noise of
both frames, and their shared structure cancels. The per-line mean of the difference gives
the line component, and what remains gives the pixel component. Each component is divided
by the square root of 2 and corrected for the 8-bit digitization. Gaussian noise of sigma
s that is rounded to whole DN has a variance of s\ :sup:`2` + 1/12 where s is above about
0.3 DN, and the correction inverts the exact rounded variance. A pair leaves out pixels at
0 or 255 DN, the outer 10 pixels, lines with more than a tenth of their pixels at 0, and
pixels more than 4 sigma from the difference's median. A pair counts only when at least
400 of its lines are usable.

.. list-table::
   :header-rows: 1

   * - Camera
     - Pairs
     - Pixel (DN)
     - Line (DN)
     - Pixel by scan rate (DN)
     - Pixel as digitized (DN)
   * - ``vgiss_1_nac``
     - 28
     - 0.52
     - 0.03
     - 0.52 to 0.59
     - 0.60
   * - ``vgiss_1_wac``
     - 26
     - 0.54
     - 0.04
     - 0.52 to 0.61
     - 0.61
   * - ``vgiss_2_nac``
     - 31
     - 0.61
     - 0.03
     - 0.60 to 0.61
     - 0.67
   * - ``vgiss_2_wac``
     - 25
     - 0.48
     - 0.02
     - 0.47 to 0.50
     - 0.56

The line value of every entry and the pixel value of each narrow angle entry are the
medians over all of their pairs, which cover scan rates 1:1 to 5:1. The wide angle
entries take their pixel values from the calibrated sky (see the noise law below). The
pixel component varies by under 0.1 DN between scan rates, and the line component by
under 0.1 DN except on the wide angle camera of Voyager 1, whose two 5:1 pairs give 0.34
DN. The digitized pixel component is the observed standard deviation before the
correction.

Benesh and Jepsen (1978, Table 4-9, pages 4-130 to 4-133 of the report, and the summary on
page 4-129) give the noise of each camera's flat fields at low gain, at mean levels of
about 35 to 170 DN: random noise of 0.71 DN rms on the Voyager 1 narrow angle camera
(serial number 07), 0.73 on the Voyager 1 wide angle camera (06), 0.79 on the Voyager 2
narrow angle camera (05), and 0.70 on the Voyager 2 wide angle camera (04). Those figures
include the digitization and a part that grows with the signal, and the report does not
separate a line component from a pixel component, so the dark measurement sets the line
values and the narrow angle cameras' pixel values. The dark values lie below the
published ones, as the growth with signal predicts. The report's high-gain random noise
(2.6 DN for serial number 04, 2.7 for 05, and 3.0 for 06) does not apply, because the
simulator renders low gain only.

The noise within one frame's dark sky is higher than the frame-to-frame value, and the
archive's calibration removes the excess. ``util/vgiss_dn_scale/measure_noise_split.py``
(results in ``util/vgiss_dn_scale/results/noise_split.json``) runs two estimators on the
same 32 by 32 dark patches of the read-noise pairs (see Sky level for the patches): the
frame-to-frame difference above, and the difference of horizontally adjacent pixels inside
one frame, which cancels the level, the line offset, and the gradient of the frame. The
single-frame value also holds a pixel pattern that the two frames of a pair share. That
pattern's variance grows with the raw dark level. The correlation of the horizontal
differences of frames months or years apart is about half that of the two frames of a pair
(0.14 against 0.28 on ``vgiss_1_nac``). On the dark patches of the sky measurement's lit
frames, the single-frame estimator reads less on the CALIB product than on the RAW
product. The CALIB value is in calibrated DN with the raw rounding removed. One raw DN is
carried into calibrated DN through the frame's own DN per unit I/F, fitted on its lit
pixels by the DN-scale measurement, so a lit frame without that fit is left out: 18, 9,
19, and 31 frames on the four cameras in the table's order. The simulator emulates the
calibrated product. On the narrow angle cameras the CALIB value lies within 0.03 DN of the
frame-to-frame value, so the narrow angle entries take the frame-to-frame value. On
``vgiss_1_nac`` that value is also the noise law's sigma at the camera's bias (see the
noise law below). On the wide angle cameras the CALIB value lies 0.08 DN above the
frame-to-frame value and rises with the frame's raw dark level, so the wide angle entries
take their pixel noise from the CALIB values (see the noise law below).

.. list-table::
   :header-rows: 1

   * - Camera
     - Pairs
     - Frame to frame (DN)
     - Single frame (DN)
     - Shared pattern (DN)
     - Lit frames
     - RAW (DN)
     - CALIB (DN)
     - CALIB by raw level (DN)
   * - ``vgiss_1_nac``
     - 26
     - 0.52
     - 0.62
     - 0.31
     - 54
     - 0.58
     - 0.52
     - 0.48, 0.55, 0.59
   * - ``vgiss_1_wac``
     - 25
     - 0.53
     - 0.78
     - 0.56
     - 75
     - 0.88
     - 0.61
     - 0.51, 0.59, 0.82
   * - ``vgiss_2_nac``
     - 31
     - 0.61
     - 0.66
     - 0.22
     - 53
     - 0.67
     - 0.63
     - 0.63, 0.62, 0.65
   * - ``vgiss_2_wac``
     - 24
     - 0.48
     - 0.60
     - 0.35
     - 53
     - 0.75
     - 0.56
     - 0.47, 0.54, 0.63

The pairs are those of the read-noise table with at least 8 patches dark in both frames.
The shared pattern compares two estimates that both cancel the line offsets: one frame's
horizontal-neighbor difference, and the pair difference differenced again between
horizontal neighbors. Subtracting half the second variance from the first leaves twice
the shared pattern's variance, and the two estimates' digitization cancels. The pair
difference with only each patch's mean removed, the frame-to-frame column, keeps the
line noise of both frames. The last column takes the CALIB value in each of three bins
of the lit frames by raw sky level, split at its terciles (the 33.3rd and 66.7th
percentiles), with a frame on a split in the upper bin. The level spans 7 to 27, 13 to
58, 10 to 36, and 10 to 42 DN on the four cameras in the table's order.

*Noise law.* The rank correlation of the calibrated noise with the raw dark level is 0.54,
0.77, 0.30, and 0.76 on the four cameras in the table's order. On the wide angle cameras
the noise follows the raw dark level more closely than the exposure or the calibrated sky
level. The rank correlation of the calibrated noise with the exposure is 0.17 and 0.27
there, and with the calibrated sky level 0.03 and 0.20.

The wide angle entries and the ``vgiss_1_nac`` entry draw this rise of the noise with the
level. A Theil-Sen line is fitted to the frames' calibrated variances against their raw
dark levels. Its slope is the median of the slopes between every two frames. A few frames
far from the trend do not move such a line. The measurement, the fit, and each camera's
median level are in ``util/vgiss_dn_scale/results/noise_split.json``.

A vidicon frame's bias is its raw dark level. The bias (``bias_dn``) of each entry is the
median level of the camera's lit frames in the table, rounded to a whole DN for the reason
given under Realism match above. The medians are 12.0 DN on ``vgiss_1_nac``, 26.0 DN on
``vgiss_1_wac``, 23.0 DN on ``vgiss_2_nac``, and 25.5 DN on ``vgiss_2_wac``, so the
entries' biases are 12, 26, 23, and 26 DN. The quartiles of the ``vgiss_1_nac`` levels are
10 and 17.75 DN. In an entry that draws the rise, the pixel noise
(``read_noise_pixel_dn``) is the line's sigma at that bias. The line's slope
(``read_noise_pixel_dn2_per_bias_dn``) is added to a frame's pixel noise variance for each
DN of its bias above the entry's bias, and subtracted for each DN below. A scene that sets
its bias (``detector.bias_dn``) draws the noise of a frame at that level, and the realism
match sets each matched scene's bias to its frame's measured level, rounded to a whole DN
(see Realism match above).

On ``vgiss_2_wac`` the residuals of the variance about the line rise with the exposure
(rank correlation 0.50). On ``vgiss_1_wac`` they do not (-0.07). The line alone gives
each third's median CALIB noise on ``vgiss_2_wac`` to within 0.015 DN, so the law leaves
out the exposure.

.. list-table::
   :header-rows: 1

   * - Camera
     - Variance at level 0 (DN\ :sup:`2`)
     - Slope (DN\ :sup:`2` per DN)
     - 95% interval of the slope
     - Bias (DN)
     - Pixel sigma at the bias (DN)
     - Median level of each third (DN)
     - CALIB by raw level (DN)
     - Line by raw level (DN)
   * - ``vgiss_1_nac``
     - 0.118
     - 0.0127
     - 0.0075 to 0.0180
     - 12.0
     - 0.52
     - 9, 12, 18
     - 0.48, 0.55, 0.59
     - 0.48, 0.52, 0.59
   * - ``vgiss_1_wac``
     - 0.032
     - 0.0131
     - 0.0109 to 0.0149
     - 26.0
     - 0.61
     - 15, 26, 44
     - 0.51, 0.59, 0.82
     - 0.48, 0.61, 0.78
   * - ``vgiss_2_wac``
     - 0.058
     - 0.0101
     - 0.0072 to 0.0132
     - 26.0
     - 0.57
     - 16, 22, 34
     - 0.47, 0.54, 0.63
     - 0.47, 0.53, 0.63

The thirds are those of the table above. The last column gives the line's sigma at each
third's median level.

On ``vgiss_1_nac`` the rank correlation of the calibrated noise with the exposure is 0.43
and with the calibrated sky level 0.25, against 0.54 with the raw dark level. The
residuals about the line are flat across the levels. Their rank correlation with the level
is 0.01, and with the distance from the median level -0.08. Their rank correlation with
the exposure is 0.22. A second-degree term fitted beside the line is insignificant (p =
0.55).

The ``vgiss_2_nac`` entry draws one pixel value at every bias. The same fit gives a slope
of 0.0045 DN\ :sup:`2` per DN there (95% interval 0.0007 to 0.0077), at levels of 10 to 36
DN with a median of 23 DN. The line does not describe the camera's noise. The median CALIB
noise is 0.62 DN in the 45 frames from 10 to 25.5 DN, and 0.68 DN in the 8 frames above.
The values run from 0.24 to 0.71 DN in the first group and from 0.50 to 0.93 DN in the
second. The residuals about the line rise with the distance from the median level (rank
correlation 0.43), and a second-degree term fitted beside the line is significant (p below
0.001). Without the one frame farthest from the line (C2602422, whose noise is 0.93 DN at
34 DN), the slope's interval, -0.0002 to 0.0068, includes 0.

**Response at high signal.** The response depends on the kind of source.

*Extended sources.* Benesh and Jepsen (1978, PDF page 108) give the operating point a
gamma of 1.00 +- 0.02 and show the flat-field light-transfer curves of each camera in
figures 3-46 to 3-51. The archive's calibration holds the same curve for each camera and
filter: each ``FICOR77`` file of volumes VGISS_5120 and VGISS_5214 carries ten luminances
and, for every pixel, the stored value at each (the stored value is read as eight times
the raw DN, a scale supported by the frames' own ratios). For the clear filter, the top
level of the table, at 223 to 243 raw DN, holds 0.853 (``vgiss_1_nac``, 236 DN), 0.840
(``vgiss_1_wac``, 243 DN), 0.957 (``vgiss_2_nac``, 223 DN), and 0.932 (``vgiss_2_wac``,
229 DN) of the line through the table's points below 100 DN. The same ratio measured on
each camera's own frames, the raw DN over the DN predicted by the line fitted below 180 DN
to the frame's calibrated product, gives the following medians. They rest on 144, 154,
144, and 171 frames, and the last row of each camera is mostly pixels at the 255 DN full
scale (79%, 59%, 78%, and 90%), where the ratio is a lower bound.

.. list-table::
   :header-rows: 1

   * - Predicted DN
     - ``vgiss_1_nac``
     - ``vgiss_1_wac``
     - ``vgiss_2_nac``
     - ``vgiss_2_wac``
   * - 175 to 200
     - 0.973
     - 0.975
     - 0.989
     - 0.981
   * - 200 to 225
     - 0.951
     - 0.963
     - 0.978
     - 0.971
   * - 225 to 250
     - 0.942
     - 0.942
     - 0.969
     - 0.961
   * - 250 to 300
     - 0.909
     - 0.925
     - 0.947
     - 0.949

The frames show a smaller departure from linear than the table does on the Voyager 1
cameras (0.94 against 0.85 and 0.84 at about 240 DN) and agree within about 3% on the
Voyager 2 cameras. The calibrated product removes the departure. The calibration maps
every pixel's raw DN through that pixel's own light-transfer curve. An extended source in
a GEOMED frame is therefore linear in I/F, and the simulator's vidicon chain leaves it
linear.

*Point sources.* A star does not follow that curve. On the Voyager 2 cameras the isolated
clear-filter stars of the PSF measurement (``voyager_2_nac_psf`` and ``voyager_2_wac_psf``
under ``util/star_photometry``) give each star's raw peak and its sums within 3 and 6
pixels, less the sky, from ``util/star_photometry/voyager_iss_star_psf.py response``. The
linear rate of each measure is its median over the stars that peak 15 to 50 DN above the
sky (9 narrow angle and 69 wide angle stars), and the table gives the median ratio of
observed to predicted by the predicted peak. A bright star's peak falls to about a third
of its linear value while the light in the apertures stays near it.

.. list-table::
   :header-rows: 1

   * - Camera, predicted peak (DN)
     - Stars
     - Peak
     - 3 px sum
     - 6 px sum
     - Peak over 3 px sum
   * - Narrow, below 50
     - 28
     - 1.09
     - 0.97
     - 1.34
     - 0.287
   * - Narrow, 250 to 400
     - 2
     - 0.57
     - 0.89
     - 1.02
     - 0.172
   * - Narrow, 400 to 1000
     - 6
     - 0.38
     - 0.78
     - 0.88
     - 0.138
   * - Narrow, 1000 and above
     - 2
     - 0.17
     - 0.42
     - 0.51
     - 0.109
   * - Wide, below 50
     - 230
     - 1.00
     - 1.01
     - 1.08
     - 0.238
   * - Wide, 50 to 100
     - 16
     - 0.82
     - 1.05
     - 1.08
     - 0.208
   * - Wide, 150 to 250
     - 5
     - 0.61
     - 0.95
     - 0.92
     - 0.142
   * - Wide, 250 to 400
     - 4
     - 0.47
     - 0.90
     - 0.88
     - 0.121
   * - Wide, 400 to 1000
     - 12
     - 0.34
     - 0.89
     - 0.94
     - 0.090

The peak over the 3-pixel sum halves from the faint to the bright stars on both cameras,
which points to a wider core that keeps most of its light. The wide angle camera's linear
rate rests on 69 stars, and its bright stars hold 0.89 to 0.94 of the light. The narrow
angle camera's rests on 9, and its faint stars read 1.34 times the rate in the 6-pixel
sum, so its aperture ratios are uncertain by about 30%. Its peak and peak-over-sum ratios
do not depend on the rate in that way. The Voyager 1 point-source response is not
measured: of the Voyager 1 frames the PSF measurement tried, the pointing fix locks on 5
of 543 narrow angle frames, which hold one usable star, and on none of 130 wide angle
frames (see PSF kernel above).

A curve applied to each pixel's DN does not describe this. The calibration's per-pixel
curve restores only a few percent at 240 DN, and a bright star's peak sits far below
linear, so the extended-source curve does not explain the peak. The broadening also keeps
most of the star's light, which a curve on each pixel's DN would remove. The entries
therefore keep the vidicon chain linear on all four cameras, and each entry's
comment states the measurement. The Voyager 2 entries draw the star's core broadening
instead (see below), and the Voyager 1 entries leave it out, since their point-source
response is unmeasured.

*Core broadening of bright stars.* ``util/star_photometry/voyager_iss_star_broadening.py``
(results in ``util/star_photometry/voyager_broadening/broadening.json``) measures how much
a bright star's core widens. The tool models each star as the simulator draws it. The
deposit is spread by a discrete kernel of the added variance, and the camera's whole raw
kernel, core and wing, then convolves it. For each Voyager 2 star whose raw peak plus sky
is below 240 DN, the tool finds the variance whose model peak over 3-pixel sum matches the
star. Brighter stars may be clipped at the 255 DN full scale. The model's peak over its
sum falls as the spread grows, and the inversion uses the falling branch. Of the 268 wide
angle stars, 2 are left out because they are clipped or have a nonpositive sum, and the
other 266 fit. Of the 43 narrow angle stars, 4 are left out for the same reasons, and 39
fit.

The added variance grows with the star's linear predicted peak above the sky, ``x``. The
law is ``slope * max(x - onset, 0)`` in raw pixels squared, fitted to the stars' variances
by least absolute deviations, since the faint stars' ratios are noisy and carry a heavy
tail, with bootstrap errors over the stars. The data fix two parameters, the onset and the
slope. The spread is a sampled Gaussian per axis. Its sigma is chosen so that the taps'
second moment equals the requested variance at every size, on the fit's grid and on the
simulator's.

.. list-table::
   :header-rows: 1

   * - Camera
     - Stars
     - Onset (DN)
     - Slope (raw px\ :sup:`2` per DN)
     - Slope (GEOMED px\ :sup:`2` per DN)
     - Residual rms (px\ :sup:`2`)
   * - ``vgiss_2_nac``
     - 39
     - 25 +- 24
     - 9.3e-4 +- 2.7e-4
     - 1.29e-3
     - 0.133 (0.168 over the 20 above the onset)
   * - ``vgiss_2_wac``
     - 266
     - 40 +- 16
     - 2.08e-3 +- 2.5e-4
     - 2.89e-3
     - 0.185 (0.115 over the 46 above the onset)

The narrow angle onset is not distinguishable from zero. The median added variance of the
wide angle stars at a median predicted peak of 186, 290, 343, and 526 DN is 0.27, 0.49,
0.56, and 1.10 px\ :sup:`2`, against the law's 0.30, 0.52, 0.63, and 1.01. The narrow
angle stars at 74, 129, 289, 426, and 638 DN give 0.10, 0.15, 0.40, 0.37, and 0.64 against
0.05, 0.10, 0.25, 0.37, and 0.57, so the law runs below the bright narrow angle stars'
median by up to 0.15 px\ :sup:`2` at 289 DN, within the 0.17 px\ :sup:`2` rms residual of
the 20 stars above the onset. The 11 wide angle stars above 373 DN predicted all lie at
517 to 628 DN, so the law is least constrained there.

The star's light follows from the same fit. The wide angle stars between 100 and 700 DN
predicted keep 0.92 to 0.97 of their linear light in 3 pixels, and 0.99 to 1.14 of the
catalog zero point's in 6 pixels: the light is spread. The narrow angle stars between 300
and 700 DN predicted keep 0.78 to 0.81 in 3 pixels and 0.52 to 0.54 of the catalog zero
point's in 6 pixels. The narrow angle stars above 700 DN keep 0.40 and 0.28.

The simulator draws the law on both Voyager 2 cameras. The broadening is the detector's
response to the light delivered by a star, so a star's deposit is spread after the planets
and rings in front of it have dimmed it. A star behind a body leaves the sky past the
body's limb dark, and a star beside one keeps all its delivered light. The planes of a
scene with a body or a ring system carry the bodies and rings past the frame. The margin
is the reach of the spread of a star as bright as any in the scene's sky or star catalog.
At the star field scenes' exposures it is 33 pixels for the narrow angle camera and 14 for
the wide angle camera. A star beyond the frame's edge, behind a body that crosses the
edge, therefore does not light the frame. The spread keeps the star's flux and centroid.
The kernel, core and wing together, then convolves the spread deposit, as in the fit. A
bright background star just outside the frame lights the frame's edge through its spread.
The vidicon chain then saturates, adds noise, and despikes the raw-grid frame as it does
any frame.

The simulator computes a star's linear predicted peak as ``x = F * R / Z``. Here ``F`` is
the star's deposited flux, ``Z`` is the camera's clear-filter zero point, and ``R`` is the
camera's linear peak rate. ``R`` is the peak in DN per second that a magnitude-0 star
would have through the clear filter with a linear response. ``x`` is in DN, and it follows
the star's magnitude, the exposure, and the scene's filter. The ``star_broadening`` key of
each Voyager 2 entry holds that rate, the onset, and the slope. The slope is stated in
GEOMED pixels squared, the units of the kernel. It is the raw slope times the GEOMED area
factor of the camera's zero point. The discs, rings, and sky of a scene are extended
sources and are not touched. The Voyager 1 cameras have no measured point-source response,
so their entries leave out the broadening and their stars keep the kernel's width.

On the ``vgiss_2_nac_star_field`` scene the two brightest stars peak at about 206 and
130 DN above the sky, against the real frame's 167 and 115 DN.

**Archive despike.** The archive's despike step makes the cleaned product, from which the
calibrated and GEOMED products are made. ``PROCESSING.TXT`` of the volumes describes the
step. It replaces a pixel that differs too much from its neighbors by the average of the
nearest neighbors. The description does not state a threshold or a neighborhood. The
simulator's rule is therefore measured by comparing raw with cleaned products
(``util/vgiss_dn_scale/measure_despike.py``, with results in
``util/vgiss_dn_scale/results/despike.json`` and ``despike_stars.csv``). The measurement
uses 9, 43, 16, and 16 frames of ``vgiss_2_nac``, ``vgiss_2_wac``, ``vgiss_1_nac``, and
``vgiss_1_wac``. The Voyager 2 frames are the PSF measurement's star frames, and the
Voyager 1 frames are a spread over the DN-scale measurement's frames, since no Voyager 1
camera has star frames. A pixel is counted as changed when the cleaning lowered it by more
than 1.5 DN. The reseau marks and the known blemishes are left out.

The changed pixels are positive spikes against the neighbors on the line. Only a pixel
that exceeds both neighbors can be changed, and a negative spike is left alone. The margin
over the larger neighbor on the line predicts a change better than the margin over the
larger neighbor on the column (area under the ROC curve 0.85 against 0.80 on
``vgiss_2_nac``, 0.89 against 0.82 on ``vgiss_2_wac``, 0.77 against 0.64 on
``vgiss_1_nac``, and 0.83 against 0.80 on ``vgiss_1_wac``). No threshold in DN separates
the changed pixels from the unchanged: the fraction changed rises with the margin to a
plateau of about half on the Voyager 2 cameras. The rule is the probability ``p_max / (1 +
exp(-(m - m50_dn) / width_dn))`` that a pixel with margin ``m`` is replaced by the mean of
its two line neighbors. That mean matches the cleaned value in 61 to 63% of the changed
pixels on the Voyager 2 cameras. The rule applies to margins from 3 to 40 DN. The fits are
as follows.

.. list-table::
   :header-rows: 1

   * - Camera
     - Frames
     - Changed of candidates
     - ``p_max``
     - ``m50_dn``
     - ``width_dn``
   * - ``vgiss_1_nac``
     - 16
     - 410 of 20,927
     - 0.155
     - 5.32
     - 0.79
   * - ``vgiss_1_wac``
     - 16
     - 1,781 of 144,889
     - 0.236
     - 6.76
     - 0.91
   * - ``vgiss_2_nac``
     - 9
     - 763 of 9,496
     - 0.508
     - 4.66
     - 0.51
   * - ``vgiss_2_wac``
     - 43
     - 3,043 of 142,045
     - 0.460
     - 5.61
     - 0.54

The simulator applies the rule as the telemetry mode ``despike``, after ``reseau_scars``
and on the raw grid (see Raw grid), on every Voyager scene that turns it on. The realism
match's twins turn it on. The four committed Voyager scenes under
``tests/integration/sim_scenes/full_frame_cameras`` do too. The Voyager 1 rules rest on 16
frames without star measurements, so they describe the pixels changed by the step and not
the damage to a star. The star damage is checked on the Voyager 2 stars: the fraction of
stars with a changed pixel within 2.5 raw pixels, observed against the rule's, is 0.55
against 0.46 at 15 to 30 DN above the sky and 0.60 against 0.64 at 30 to 60 DN on the wide
angle camera (47 and 25 stars), and 0.67 against 0.70 at 30 to 60 DN on the narrow angle
camera (6 stars). The rule predicts more damage than observed for the brightest stars:
0.44 against 0.72 at 60 to 100 DN (9 stars) and none observed against 0.85 at 100 to 150
DN (8 stars) on the wide angle camera.

``util/vgiss_dn_scale/simulate_despike.py`` puts the same questions to the simulator's
stars (results in ``util/vgiss_dn_scale/results/despike_simulated.json``). It renders full
frames of identical stars on a grid at sub-pixel positions. The render stops where the
despike acts, after the detector stage on the 800 by 800 raw grid, and the tool applies
the camera's rule there. Each star is measured before and after with the real
measurement's tools, at its fractional position carried through the optics' distortion and
the camera's map to the raw grid. The levels of brightness reach median raw peaks of 12 to
124 DN on ``vgiss_2_wac`` and 12 to 197 DN on ``vgiss_2_nac``, below the linear aim of 220
DN because a bright star's core broadens. The fraction of stars with a changed pixel
within 2.5 raw pixels is 0.52 and 0.61 at 15 to 30 and 30 to 60 DN above the sky on
``vgiss_2_wac`` (0.55 and 0.60 measured), and 0.51 and 0.71 on ``vgiss_2_nac`` (0.67
measured at 30 to 60 DN). At 60 to 100 DN it is 0.74 on the wide angle camera and 0.83 on
the narrow angle camera, and at 100 to 150 DN 0.82 and 0.78, which carries the rule's
overstatement for the brightest stars. The light kept within 6 raw pixels by a changed
simulated star is 0.89 to 0.96 on the wide angle camera and 0.87 to 0.92 on the narrow
angle camera, against the 0.72 to 0.88 and 0.59 to 0.75 kept by the measured wide and
narrow angle stars, so the simulated stars lose less light to the step than the real stars
do.

The star zero points are not biased low by this damage. They are measured on the cleaned
product, and the fit leaves out every star whose core the cleaning changed (see
Photometric and PSF calibration), so they describe intact stars. A simulated star is
then despiked like a real GEOMED star, so its light matches the real GEOMED population.
The cleaned, calibrated, and GEOMED products themselves read faint stars low: by the
measurement above a faint star's 6-pixel light is 13 to 16% short on the wide angle
camera at 15 to 60 DN above the sky and 35% short on the narrow angle camera at 30 to 100
DN. The fit of the detection limit keeps the stars changed by the cleaning (see
Recalibrating), so the limit already includes this shortfall.

**Realism-match status.** The Voyager 2 PSF kernels are fitted to real stars on
the raw frames and carried through the archive's resample (see PSF kernel above); the
Voyager 1 kernels are not measured. The distortion is measured on three of the four
cameras, and the Voyager 1 narrow angle entry carries the Voyager 2 narrow angle block
as a stand-in.

**Body statistics.** The photometric-law study leaves out moons under 10 px across (see
:ref:`sim-realism-law-study`). Of the cohort's calibrated Voyager frames, ten show a moon
at least that large, and each gives one disc: three from each wide angle camera and two
from each narrow angle camera, of Ganymede, Callisto, Triton, Io, Europa, and Mimas. The
default law's disc-profile check has a verdict for two of the four cameras. On the Voyager
1 wide angle camera the twins' exponents differ from the real ones by a median of +0.067
over three discs below 60 degrees, within the band of 0.242. On the Voyager 2 wide angle
camera they differ by +0.035 over three discs at 60 to 120 degrees, within the band of
0.052. Each narrow angle camera has two discs, too few for a verdict. The limb peak has no
verdict for any Voyager camera, because no bin holds three of its limbs.

Three of the discs' twins reach the camera's ceiling (see :ref:`sim-realism-law-study`).
Each twin takes its real frame's raw dark level as its bias: 20 DN on the Voyager 2
narrow angle Triton frame, 15 DN on the Voyager 1 wide angle Ganymede frame, and 19 DN on
the Voyager 1 wide angle Callisto frame. On each of the three frames, the bias lies below
the camera's entry value: 23 DN on the Voyager 2 narrow angle camera and 26 DN on the
Voyager 1 wide angle camera. The lower bias leaves room for more signal below the ceiling.

.. _vgiss-giant-planet-photometry:

**Giant-planet photometry.** The Minnaert curves of Jupiter, Uranus, and Neptune in the
albedo table (see :ref:`the configuration guide <config-body-jupiter-curves>`) are
measured on GEOMED products, read through
:class:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS`. The class converts a product
to I/F by the ``REFLECTANCE_SCALING_FACTOR`` of its label, or by the factor in the VICAR
header when the label is not read. It raises ``ValueError`` only when the label and the
header both lack the factor, and the measurement leaves such a frame out. The factor is
1.0e-4 for some frames and 1.0e-5 for others, because the archive chose it from each
frame's expected range (see ``DOCUMENT/PROCESSING.TXT``, item 11). A product stores I/F as
a 16-bit integer, so a frame with the factor 1.0e-5 clips at an I/F of 0.3277. A lit disc
of Jupiter, Uranus, or Neptune is brighter than that in the clear, violet, blue, green,
and orange filters. The measurement masks every pixel at the clip, so a frame whose disc
is clipped has too few pixels left to fit.

In the RAW product a saturated pixel reads 255 DN, the camera's full scale. The
measurement masks these pixels too, after a dilation of one pixel. The RAW frame is 800 by
800 pixels and keeps the camera's geometric distortion, so its mask is moved onto the
GEOMED grid by the frame's ``*_GEOMA.TAB`` tiepoints. Each tiepoint is a reseau mark,
given by its place in the RAW frame and its place in the GEOMED frame. The label describes
the GEOMED coordinates as scaled from the 800 pixel frame, but they are 1-based GEOMED
pixels. The marks cover 92% of the frame. A pixel between marks is placed by linear
interpolation, and a pixel beyond them takes the nearest mark. On one Jupiter frame, this
mapping carries the CALIB image onto its GEOMED product with a median ratio of 1.000 and a
root-mean-square difference of 0.6%. Both figures are over the pixels that are unclipped
and moderately bright in the two images.

A GEOMED product stores 0, the missing-data marker, at a lost pixel and in its resample
border. The measurement moves the image by the limb shift, a fraction of a pixel, and
interpolates each moved pixel from its neighbors. A neighbor at 0 would dim the moved
pixel, so the measurement leaves out every moved pixel interpolated from a 0. A 0 would
also read as a drop in brightness at the limb, so both passes of the limb fit leave out
the samples of their brightness profiles that draw on a 0.

The frame selection spaces the frames of a phase bin by the start of each exposure. The
PDS3 index gives a Voyager frame's time as the shutter close, so the start is that time
less the exposure.

The two-pass limb fit leaves a root-mean-square residual of 0.15 to 4.48 pixels (median
0.43) over the 172 frames of the three planets' curves. In those frames the limb margin is
3.0 to 13.7 pixels (median 3.0). The fit reads only the lit limb. It fails when the limb
normals leave one coordinate of the shift unresolved, as for a limb that crosses the frame
in a nearly straight arc, and when too little of the lit limb lies clear of saturated
pixels and the frame's edge. Of the 1,140 frames attempted, 21 raised an error because the
kernel set has no pointing of the spacecraft at their time. Of the 1,119 frames measured,
493 failed the limb fit. The moon test looks up each satellite at two times: when the
frame's light arrives, for a moon in front of the disc, and when that light left the
planet, one planet-to-spacecraft light time earlier, for a moon's shadow. In all 1,119
measured frames the kernels give every satellite's position at both times. A frame's phase
is the mean over the pixels kept by its fit. Among the frames that meet the limits, a
frame's phase differs from the summary table's phase at the planet's center by -0.3 to 4.4
degrees for Jupiter (the median is 1.0), by -0.3 to 2.5 for Uranus, and by -0.3 to 1.4 for
Neptune.

The filters measured are ``CLEAR``, ``BLUE``, ``VIOLET``, ``GREEN``, and ``ORANGE`` on
every planet, and ``CH4_JS`` on Jupiter. The ``CLEAR`` frames of Jupiter and Uranus were
measured, but only Neptune has a ``CLEAR`` curve. No ``CLEAR`` frame of Jupiter below 120
degrees gives a free exponent, and no phase bin holds 3 ``CLEAR`` frames of Uranus that
meet the frame limits. In three groups, most of the frames were left out, as follows.

- Jupiter ``CLEAR``: of the 22 frames attempted below 120 degrees, 3 raised an error, 18
  failed the limb fit, and 1 kept fewer than 1,500 sampled pixels.
- Uranus ``CLEAR``: of the 108 frames measured, 94 failed the limb fit, and in 35 of these
  over half the disc's pixels are saturated. Of the other 14, 12 kept fewer than 1,500
  sampled pixels, 1 exceeded the limb margin, and 1 met the limits.
- Jupiter ``BLUE``: of the 69 frames measured below 120 degrees, 56 failed a limit. Of
  these, 26 failed the limb fit, and 30 failed both the limb margin and the residual limit
  of 0.25 in ln I/F.

The ultraviolet, sodium, and ``CH4_U`` filters are not measured. The filter descriptions
of the volumes give the center wavelengths of the measured filters: ``CLEAR`` 460 nm,
``BLUE`` 480 nm, ``VIOLET`` 400 nm, ``GREEN`` 585 nm, ``ORANGE`` 615 nm, and ``CH4_JS``
619 nm. Only the two wide-angle cameras carry ``CH4_JS``. Each camera that carries a
filter has the same center wavelength for it, on both spacecraft, so each curve pools the
frames of every camera that carries its filter.

The curves measured on these frames are listed below. The bins column gives the number of
phase bins and the phases they span. The configuration guide gives the rule that chooses a
curve's run of bins and leaves the other runs out (see :ref:`the configuration guide
<config-body-jupiter-curves>`).

.. list-table::
   :widths: 10 12 8 20 8 14 28
   :header-rows: 1

   * - Planet
     - Filter
     - ``k``
     - Bins
     - Frames
     - Measured range (degrees)
     - Other runs measured and left out (degrees)
   * - Jupiter
     - ``BLUE``
     - 1.00
     - 4, 120 to 152.5 degrees
     - 18
     - 123.1 to 149.2
     - 1.0 to 12.4 (1 bin), 48.1 to 54.1 (1 bin)
   * - Jupiter
     - ``VIOLET``
     - 0.89
     - 5, 105 to 152.5 degrees
     - 22
     - 116.0 to 148.5
     - 12.4 to 54.2 (4 bins)
   * - Jupiter
     - ``GREEN``
     - 0.99
     - 4, 0 to 60 degrees
     - 20
     - 12.5 to 54.3
     - 120.3 to 146.6 (3 bins)
   * - Jupiter
     - ``ORANGE``
     - 1.01
     - 4, 0 to 60 degrees
     - 19
     - 12.5 to 54.0
     - 116.0 to 127.3 (2 bins), 143.4 to 146.1 (1 bin)
   * - Jupiter
     - ``CH4_JS``
     - 1.00
     - 4, 0 to 60 degrees
     - 18
     - 12.5 to 52.0
     - 123.1 to 146.5 (3 bins)
   * - Uranus
     - ``BLUE``
     - 0.77
     - 1
     - 9
     - 13.7 to 19.0
     - 145.2 (1 bin)
   * - Uranus
     - ``VIOLET``
     - 0.75
     - 1
     - 5
     - 15.7 to 19.1
     - 145.2 (1 bin)
   * - Uranus
     - ``GREEN``
     - 0.78
     - 1
     - 5
     - 15.4 to 19.0
     - 145.2 (1 bin), 152.8 to 157.4 (1 bin)
   * - Uranus
     - ``ORANGE``
     - 0.78
     - 1
     - 9
     - 13.7 to 19.0
     - 145.2 (1 bin)
   * - Neptune
     - ``CLEAR``
     - 0.75
     - 1
     - 7
     - 13.9 to 15.1
     - none
   * - Neptune
     - ``BLUE``
     - 0.77
     - 1
     - 10
     - 14.0 to 15.1
     - 136.3 to 137.6 (1 bin)
   * - Neptune
     - ``VIOLET``
     - 0.77
     - 1
     - 10
     - 14.1 to 15.1
     - 136.3 to 137.5 (1 bin)
   * - Neptune
     - ``GREEN``
     - 0.71
     - 1
     - 10
     - 13.8 to 15.0
     - 136.3 to 137.5 (1 bin)
   * - Neptune
     - ``ORANGE``
     - 0.66
     - 1
     - 10
     - 13.9 to 15.3
     - 136.3 to 137.5 (1 bin)

- Jupiter's frames cover two groups of phases. The ``GREEN``, ``ORANGE``, and ``CH4_JS``
  runs of 12 to 54 degrees are the longest, so those curves hold them. Their high-phase
  runs (116 to 147 degrees) are left out. The ``VIOLET`` run of 116 to 148.5 degrees (5
  bins) is longer than its run of 12 to 54 degrees (4 bins), so the ``VIOLET`` curve holds
  the high-phase run. The ``BLUE`` curve holds only the high-phase run, 123.1 to 149.2
  degrees in 4 bins. The ``BLUE`` frames below 120 degrees leave runs of one bin (1.0 to
  12.4 and 48.1 to 54.1 degrees).
- Uranus's curves lie within 13.7 to 19.1 degrees, the phases of the approach. That span
  is under 15 degrees, so each curve is a single bin of the filter's 5 to 9 frames, and so
  is a constant. The frames near 145 degrees (the departure) form runs of one bin, and so
  do the ``GREEN`` frames at 152.8 to 157.4 degrees. The curves leave these runs out.
- Neptune's frames lie within 13.8 to 15.3 degrees of phase and near 137 degrees. The
  curve of each of Neptune's five filters is a single bin between 13.8 and 15.3 degrees,
  with the filter's 7 to 10 frames in it, and so is a constant. For four of the filters,
  the frames near 137 degrees form a second run of one bin, and the curves leave it out.

A scene of Jupiter through ``BLUE``, ``VIOLET``, ``GREEN``, or ``ORANGE`` takes its
filter's curve alone. A scene through another filter takes the two curves of Jupiter's
row that bracket the filter's wavelength, interpolated linearly in wavelength. Through
``CLEAR``, at 460 nm, it takes 0.39 of the 455.5 nm curve, measured on Cassini
narrow-angle ``BL1+CL2`` frames, and 0.61 of the 462.9 nm curve, measured on Cassini
wide-angle ``CL1+BL1`` frames. Through ``SODIUM``, at 589 nm, it takes 0.82 of the
``GREEN`` curve and 0.18 of the New Horizons LORRI curve, at 607.62 nm. Through ``UV``,
at 325 nm, it takes the ``VIOLET`` curve, the shortest-wavelength curve of the row. The
:ref:`simulator report <sim-report-known-gaps>` gives the limits of these curves.

Image library and test coverage
===============================

**Cohort.** Twenty-five sidecars: ten under ``body_partial_overflow``, two under
``scattered_light``, twelve under ``star_dominated``, and one under ``stars_plus_body``.
All are geometrically corrected products, and one of the star-dominated frames is also the
frame the C-kernel round trip runs on.

The two ``scattered_light`` frames are Voyager 1 wide-angle frames of Saturn, which lies
on the detector near the frame's center. Their background gradient is the camera's
dark-sky pattern (see Sky pattern above). On their dark patches the gradient down the
lines (the coefficient of ``v``) is 0.58 and 0.59 DN. The coefficient's spread over the
frames of the pattern measurement is 0.60 DN, so these gradients are typical of the
camera. The darkest quarter lies 0.40 and 0.38 DN below the patches' median, and 39 and
42 percent of the frames of the pattern measurement have a deeper darkest quarter
(``util/vgiss_dn_scale/results/sky_pattern_matched.json``). The simulator draws the
camera's pattern as a random surface drawn for each frame, so a twin's surface differs
from the frame's own. The simulator does not draw the structure on smaller scales.

**Integration tests.** The per-image regression suite
(``tests/integration/test_autonomous_nav.py``) and the structural-invariants
test (``test_image_library.py``) run on those sidecars.

``tests/integration/test_cmatrix_frames.py`` gives this instrument its own
tests rather than a parametrized row, because the shared assertions do not
apply: it pins that the recorded uncorrected attitude **is** the frozen
observation frame, that a plain ``pxform`` at the midtime does not resolve at
all, that the frame identities are derived per spacecraft, and that the flip is
the identity.

``tests/integration/test_ck_round_trip.py`` includes a frame of this instrument
in its round-trip cohort, and needs an extra step for it: because the host
freezes the observation frame during ``from_file``, a kernel furnished after
that call cannot be seen at all, so the image is loaded a **second** time with
the correction already furnished. Its two offset tests fail on this frame,
because the corrected records are not where the host looks (see "Frame
evaluation" above).

**Simulator guard scenes.** The ``full_frame_cameras`` scene class (see
:ref:`sim-full-frame-cameras`) holds one scene for each of the four cameras, each
at the full 1000 px GEOMED frame with the camera's vidicon chain. Each follows a
real frame of its camera, which its comments cite, and holds what that frame
navigates on: a moon, Saturn, or stars. The offsets are 32 to 49 px, the size of
the image library's Voyager offsets, and point in four different directions. The
Voyager 2 scenes plant each camera's mean twist measured on 5 and 14 locked frames
(0.030 and 0.358 degrees). The measurement on 19 and 20 kept frames gives 0.042 and
0.210 degrees. The two Voyager 1 scenes plant a placeholder roll of 0.023 degrees,
the size of the frame-to-frame twist scatter on the Voyager 2 cameras in the
measurement on 5 and 14 locked frames (0.28 pixels at the corner).
Both Voyager 1 scenes plant the same value because rotation is grouped per
spacecraft. The Voyager 1 wide angle twist measured on four star frames is 0.450
degrees, and the narrow angle twist is unmeasured. Roll fitting stays off, as the
cameras ship.

The simulated frames are in I/F, and the exposure does not change a simulated
body's brightness in I/F; it sets the raw DN deposited by the body, and so the I/F
step of one DN. Each body's normal albedo sets its brightness from its real
frame: the brightest 1% of the simulated disc matches the brightest 1% of the real
one, both measured in I/F above the sky. The moon, shaded with the default
lunar-Lambert law, takes 0.357 and peaks near I/F 0.44, where the real disc peaks
near 0.5. Saturn takes 0.357, and its ring albedos are scaled with it, so each ring
keeps its brightness relative to the disc.

A scene modeled on a frame away from Saturn sets that frame's Sun distance, which
scales the vidicon's DN per unit I/F from its 9.5 AU reference. The Ganymede disc
scene sets 5.266 AU (C1630824), and the two Voyager 2 star field scenes set 30.359 AU
(C1205021 and C1204825). Each is the spacecraft's distance at the frame's midtime.

- ``vgiss_1_nac_disc``: a moon 197 px across at a phase of 32 degrees, after a Voyager 1
  frame of Ganymede at 0.24 s, offset 42 px. The answer lands 0.06 to 0.60 px off over 24
  draws. On 20 draws it fuses the disc correlation and the limb fit at medium confidence.
  On 4 it is the disc correlation's alone, at medium confidence on 2 and low on 2. On a
  Lambert surface it lands 0.07 to 0.49 px off. The navigator's template is a Lambert disc
  (see :ref:`sim-photometric-laws`). On each draw, the lunar-Lambert surface puts the
  answer 0.37 to 0.45 px from where a Lambert surface puts it. That shift is less than the
  0.54 px scatter over the draws.
- ``vgiss_1_wac_saturn``: Saturn about 95 px across with its rings at an opening of 8.6
  degrees, after two library frames at 7.68 s, offset 32 px. The scale, the ring radii,
  and the ring brightness follow the real frame, and the planet's disc follows the real
  frame's flatter limb with a Minnaert law. The real frames navigate on the planet, and
  the navigator models the rings only as an annulus, which it flags spurious, so the scene
  marks no ring navigable. As on the real frame, the disc correlation passes its quality
  threshold and the limb fit runs. Over 24 draws the answer lands 0.15 to 0.61 px off, at
  medium confidence.
- ``vgiss_2_nac_star_field``: the Pleiades field of the library frame C1205021 at 0.48 s,
  offset 49 px. With the camera's measured star zero point, the star-field fit locks on 6
  of 12 predicted stars at confidence 0.93 on the committed draw, as on the real frame,
  and the answer lands 0.02 to 0.28 px off over 24 draws, at high confidence.
  The two brightest stars peak at about 206 and 130 DN above the sky, against the 167 and
  115 raw DN of the real frame. Both stars peak above the real ones, because a simulated
  bright narrow angle star holds more light than a real one (see Open items). The scene
  turns on the despike.
- ``vgiss_2_wac_star_field``: a Scorpius field at 0.48 s, after a frame of the twist
  measurement, offset 35 px. Its brightest star, beta1 Scorpii at V 2.6, has a V 4.5
  companion, beta2 Scorpii, 1.1 px away. The pair peaks 30 DN above the simulated sky,
  against the real frame's 44. In a 6-pixel raw aperture the real pair holds 0.47
  magnitude more than the camera's raw rate gives it. The stated zero point is 0.38
  magnitude brighter than the raw rate, for the GEOMED area and the light outside the
  aperture (see Star zero points). The twist of +0.358 degrees moves the navigator's
  measured stars by 0.07 to 3.2 px, and their mean position by 1.6 px, so the answer lands
  1.1 to 1.5 px off over 24 draws. Without the twist it lands 0.27 px off.

The two scenes with a disc are the slowest in the class. Each takes about a
minute to render and navigate on a quiet machine and two to three minutes on a
busy one, because the disc correlation searches the camera's 400 px window. The
star fields take a few seconds.

**Unit tests.** ``tests/spindoctor/inst/test_inst_voyager_iss.py`` covers the
I/F scaling by the host's factor alone and the refusal of a product lacking an
I/F factor; the spacecraft digit; each camera's star limit at 1 s through CLEAR at low
gain and its shifts with exposure, gain state, and filter, ``-inf`` for a non-positive
exposure, the refusal of a filter that the camera's block lacks and of a label without
a gain state, each camera's star sigma; the per-spacecraft metadata LIDs; and, on a
real image, the five clock subfields recorded in the observation block.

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

It also means deciding whether one bundle covers both spacecraft or each gets its own.

Backplanes, mosaics, and statistics
===================================

**Backplanes.** Nothing instrument-specific in the stage. The records carry a
usable C-matrix, since rotation fitting is off, so they take the matrix path
rather than the offset fallback. The replacement frame the reader installs is
constant across the exposure, which for this instrument is not an
approximation at all: the navigated attitude was constant to begin with.

**Mosaics.** Nothing instrument-specific.

**Statistics.** Nothing particular.
:func:`~spindoctor.cli.stats.report_sections.resolve_offset_limit` cannot
tell from a record which spacecraft took the image, so it selects the
``extfov_margin_vu`` entry for the recorded image height in each of the
four camera blocks and gives a limit only when all four agree. A database
row with no recorded shape, one recording a height other than 1000, or an
override that gives one camera a different margin resolves to an
explanatory string instead of a limit. The report's image-name rule is
``stem.split('_', 1)[0]``, so ``C1234567_GEOMED`` reduces to ``C1234567``.

Open items
==========

* Every value marked ``# PLACEHOLDER`` in ``config_220_instruments_vgiss.yaml``:
  ``blank_max_if``, ``noisy_threshold_if``, and the ``mag_offset_table`` entry.
* ``fit_camera_rotation`` is off for cost against a measurement that says it
  should be on. Revisiting it means both speeding the rotation search and
  accepting the loss of corrected C-kernels for this instrument, or recording
  the rotation pivot so the two can coexist.
* The Voyager 1 star limits are scaled from Voyager 2 by bench sensitivities, and
  the Voyager 1 narrow-angle star sigma rests on 8 frames.
* The wide-angle rate rests on 13 bright stars, and fainter stars read brighter than
  it predicts.
* The Voyager 1 narrow angle entry carries the Voyager 2 narrow angle distortion block
  as a stand-in until its own stars can be measured. The two Voyager 1 cameras carry the
  estimated PSF kernel.
* Measure the Voyager 1 cameras' point-source response. Their entries leave out the
  broadening of a bright star's core, because the PSF measurement locks on 5 of 543
  narrow angle frames, which hold one usable star, and on none of 130 wide angle frames.
  A bright simulated star on them peaks above a real one.
* The narrow angle light deficit is not drawn. The narrow angle stars between 300 and 700
  DN predicted hold 0.52 to 0.54 of the catalog zero point's light in 6 pixels, and the
  stars above 700 DN hold 0.28. In 6 pixels, the catalog zero point's light is 1.67 times
  the light of the camera's linear stars. A broadened core cannot move that much light
  beyond 6 pixels, and the aperture sums cannot separate light lost from light spread, so
  the broadening draws only the loss of peak and keeps each star's light. As a result, a
  simulated bright narrow angle star holds more light than a real one, and it peaks above
  a real star of the same magnitude.
* The wide angle width law is least constrained above 373 DN predicted, where 11 stars
  fit, all at 517 to 628 DN. The law adds 1.2 px\ :sup:`2` at 628 DN. The star elongation
  fits' ``x0`` of about 180 to 200 DN (wide angle) and 220 to 280 DN (narrow angle) for
  ``DN = x / (1 + x / x0)`` come from bins of 2 to 13 stars that fit poorly.
* The Voyager 1 cameras draw round stars: too few of the Voyager 1 frames tried by the
  PSF measurement lock to measure an elongation (5 of 543 narrow angle frames, with one
  usable star, and none of 130 wide angle frames).
* Check the exposures of the Voyager 2 zero-point stars. The zero-point fits do not
  limit the exposure, and stars smeared by a long exposure hold more light outside the
  6-pixel aperture than the kernel predicts (1.49 and 1.14 times the light within 3
  pixels on the narrow and wide angle cameras' raw stars of every exposure, against 1.02
  and 1.18 at 16 s or less), so the aperture factor is low for such stars.
* Measure the Voyager 2 narrow angle wing on more stars. Its 9 short clear-filter
  frames give 15 stars, which do not fix the wing's form, so the kernel keeps the core
  fit's wing. Short frames through other filters, or the frames accepted only by the width
  rule's looser pointing fix, would add stars.
* Fill the outside of a simulated edited band as the archive does. The simulator
  writes the missing-data marker there. The edited GEOMED products that were read hold
  the calibration of zero raw DN there, and real edited bands of 400, 480, 544, and 88
  raw samples are not among the published widths.
* Correct the archive despike rule for bright stars. The rule overstates the damage to
  stars that peak above 60 DN on the wide angle camera, and the Voyager 1 rules rest on
  16 frames each without star measurements.
* The Voyager 1 simulator cameras keep an estimated star zero point.
* The ``vgiss_2_wac`` SODIUM filter and any other filter without enough usable frames
  have no DN scale, and the ``vgiss_1_wac`` SODIUM value rests on one Sun distance.
  Measure them as more frames are read; the volumes of the PDS3 index refused by the table
  reader (13 of them) are not read.
* A filter scales a star's zero point by its surface DN scale, which holds for a star
  of the Sun's color. Measure each filter's color term from star frames through that
  filter.
* The simulator draws a frame's sky level from one distribution per camera, whatever the
  filter, and the per-filter medians of one camera differ by up to 1.65 DN. The measured
  levels also have a longer upper tail than the normal distribution drawn (see Sky level).
  Measure the level of each filter on more frames, and decide whether the draw should
  follow the filter.
* The sky pattern drawn has five terms, and the real sky scatters about them by 0.08 to
  0.10 DN on smaller scales, which the simulator does not draw (see Sky pattern).
* The ``vgiss_2_nac`` entry draws one pixel noise value at every raw dark level. The
  camera's median CALIB noise is 0.62 DN up to 25.5 DN and 0.68 DN in the 8 frames above
  (see Read noise). Measure more of the camera's frames at high raw levels, and decide
  whether the entry draws a rise there.
* The Voyager 1 narrow angle camera has no twist or distortion measurement: its four
  star frames lock, but the centroid search keeps fewer than four stars on each. The
  Voyager 1 wide angle twist and distortion rest on four frames of one sequence.
