============
Cassini ISS
============

Overview
========

The Cassini Imaging Science Subsystem carries two framing cameras, a narrow
angle camera (NAC) and a wide angle camera (WAC), which SpinDoctor navigates
over the whole PDS3 archive: the cruise volumes covering the Venus, Earth, and
Jupiter encounters, and the Saturn tour. Both cameras are supported by every
stage of the pipeline.

Pipeline support
================

* **Navigation** -- supported, both cameras.
* **Corrected-pointing C-kernels** -- supported, as ``sd_create_ck coiss``
  (see :doc:`/user_guide/user_guide_ck_kernels`).
* **Backplanes** -- supported.
* **Mosaics** -- supported, body and ring.
* **PDS4 bundles** -- supported for the Saturn dataset, ``coiss_saturn``, whose label
  templates and bundle configuration ship with the package. The package ships neither
  for the cruise dataset; to bundle it, you supply both (see
  :doc:`/user_guide/user_guide_pds4_bundle`). The Saturn bundle's labels identify
  Saturn, each satellite the configuration lists for it, and Saturn's main rings, whose
  PDS4 context product is ``Saturn Rings``; the shipped targets table has an entry for
  every one. A data label states no ring geometry: for the rings it gives only the
  target, and the image's ring ranges are in the global rings index table. A
  Saturn image whose backplanes cover none of these is left out of the bundle:
  a frame of stars alone, of a satellite the configuration does not list, or of
  rings outside the main rings, such as the F ring.
* **Simulator** -- supported, under four instrument keys: raw and calibrated,
  each per camera.
* **Statistics** -- supported, with a BOTSIM pair consistency section in the
  report.

Datasets and image selection
============================

**Dataset names.** ``coiss`` selects the whole archive; ``coiss_cruise`` and
``coiss_saturn`` select the two halves of it. Each has a ``_pds3`` alias
(``coiss_pds3``, ``coiss_cruise_pds3``, ``coiss_saturn_pds3``) for the same
dataset, and all names are case-insensitive.

**Volumes.** ``coiss_cruise`` covers COISS_1001 through COISS_1009;
``coiss_saturn`` covers COISS_2001 through COISS_2116; ``coiss`` covers both
ranges, in that order. Asking for a volume outside the selected dataset's range
is an error rather than an empty result.

**Holdings layout.** Images are read from the ``calibrated/`` subtree of the
holdings root, not from ``volumes/``:

.. code-block:: text

   $PDS3_HOLDINGS_DIR/calibrated/COISS_2xxx/COISS_2001/data/...
   $PDS3_HOLDINGS_DIR/metadata/COISS_2xxx/COISS_2001/COISS_2001_index.lbl

The volume set directory is ``COISS_1xxx`` or ``COISS_2xxx`` according to the
volume's first digit. In the PDS3 index file name, the volume identifier keeps
its uppercase form and the ``_index.lbl`` suffix is lowercase.

**Which product is navigated.** The calibrated product, always. The image files
are VICAR; PDS3 is the archive organization around them. Each row of the
PDS3 index gives a raw ``.IMG`` filespec, which the dataset rewrites to
``_CALIB.LBL`` before the image is opened, so every selection route -- volume
ranges, image number ranges, explicit names, ``--image-file-list``,
``--image-filespec-csv`` -- enumerates ``_CALIB.IMG`` files. The raw
configuration block exists and is selected by the absence of ``_CALIB`` in the
filename, but no ``sd_offset`` selection route reaches it (see
:doc:`/user_guide/user_guide_navigation_running`): a ``_RAW`` image name is
rejected by the name rule, and the path a run opens always comes from the PDS3
index rewrite. Navigating a raw frame means calling the observation loader on
the ``_RAW.IMG`` path from Python.

**Image names.** A name is a camera letter, ``N`` or ``W``, followed by ten
digits, optionally followed by ``_`` and one or two more digits, and
optionally carrying a ``_CALIB`` suffix and an ``.IMG`` extension. Names are
matched **uppercase only**. All of these name the same image:

.. code-block:: text

   N1454725799
   N1454725799_1
   N1454725799_1_CALIB
   N1454725799_1_CALIB.IMG

**Image numbering.** The image number is the ten digits after the camera
letter, a spacecraft-clock-derived counter that increases across the archive.
Every image number in a volume exceeds every image number in the volumes
before it, so ``--last-image-num`` stops scanning once it passes the range
rather than reading every remaining volume.

**Cameras and instrument-specific flags.** ``--camera`` takes ``nac`` or
``wac`` in either case. It filters on the image name's leading letter, so it
composes with every other selection option.

**Grouping.** ``botsim`` is supported. A BOTSIM ("both simultaneous") command
fires both shutters at once, and the grouping pairs the two frames into one
group so a driver sees them together. A pair is formed only when both frames
carry ``SHUTTER_MODE_ID == 'BOTSIM'``, come from opposite cameras, share an
``OBSERVATION_ID``, and have ``IMAGE_TIME`` values within 2.0 seconds of each
other; the NAC frame is placed first in the group. Frames failing any of those
tests are yielded singly, and no frame is ever dropped.

``sd_offset coiss --group botsim`` navigates a pair as one batch, the narrow angle
frame first. Each frame is navigated on its own, as it is without the option, and its
metadata document lists its partner. The wide angle frame's document also records how
far its attitude correction is from the correction the narrow angle frame predicts. The
two cameras are not aligned exactly as the frame kernel says, so a pair that agrees on
the pointing reports a difference that is not zero. In the sample examined, six pairs
from one day reported the same difference to within a few tenths of a microradian,
about 50 microradians (0.85 wide angle pixel). Four pairs from other sequences reported
between 30 and 100 microradians. Two pairs reported about 500 and 650 microradians, and
in each of them one frame's answer is probably wrong. A difference far above 100
microradians therefore marks a pair in which one frame's answer is suspect. Selecting a
pair with ``--group`` does not change which frame writes the corrected attitude (see
"Corrected-pointing C-kernels" below).

**Examples.**

.. code-block:: bash

   # One image by name
   sd_offset coiss N1454725799

   # One tour volume, narrow angle only
   sd_offset coiss_saturn --volumes COISS_2001 --camera nac

   # A span of volumes, ten random images, no processing
   sd_offset coiss --first-volume COISS_2001 --last-volume COISS_2010 \
       --choose-random-images 10 --dry-run

Image data and units
====================

Two configuration blocks exist, and the one used is chosen from the filename:
``_CALIB`` in the name selects ``cassini_iss_calib``, anything else selects
``cassini_iss``. Since the pipeline navigates the calibrated product, the
calibrated block is what an ordinary run uses. Both blocks are keyed per
camera.

**Units.** Calibrated frames are in I/F; raw frames are in DN.

**Saturation.** The raw block declares a 4095 DN ceiling, the 12-bit ADC
limit, and lowers it for full frames at 95 electrons per DN, whose pixels fill
before the converter does: a pixel at or above 1500 DN on the narrow angle
camera, or 1150 DN on the wide angle camera, counts as saturated. The first and
last column of a frame summed 2x2 or 4x4 read high on their own, so the
navigator does not read them. The calibrated block declares **no saturation threshold at all**, and
that is deliberate: the calibration pipeline applies an exposure-, filter-, and
gain-dependent scaling, so no single I/F constant identifies the physically
saturated DN ceiling. The consequence for a user is concrete -- on a
calibrated frame the per-pixel saturation mask is empty, the reported
saturation fraction is always zero, and the early-out that abandons a fully
overexposed image never fires. A user who needs accurate saturation flags has
to navigate the matching ``_RAW.IMG``, which is a Python-level call rather than
a command-line option. Calibration is not a geometric reprojection, so the raw
and calibrated frames share pixel coordinates and an offset measured on one
applies to the other.

**Missing pixels.** The marker is ``0`` for the raw and the calibrated products
alike: a missing pixel reads exactly 0.

**Classification thresholds.** An image whose data stays below the blank
threshold is classified blank and not navigated; one whose noise estimate
exceeds the noisy threshold is classified noisy. The raw block uses 5.0 DN and
10.0 DN; the calibrated block uses 1.0e-4 and 0.005 in I/F. An image is
no longer clean once more than 30% of its pixels are missing or more than 80% are
overexposed.

**Corrections applied at load.** None beyond what the host reader does. The
data array is used as the archive supplies it.

**Stars.** The faintest catalog star the navigator looks for depends on the exposure,
the filter pair, the gain state, and whether the frame was summed on the chip, and on
the star's color: both cameras see red stars brighter than their V magnitude says. At
1 s through the two clear filters at 29 electrons per DN a full narrow angle frame
reaches a star of the Sun's color at magnitude 14.1, and a full wide angle frame at
magnitude 10.0. Because of the shutter's timing, light reaches the detector for less
than the commanded exposure: about 2.7 ms less on the narrow angle camera and 2.1 ms
less on the wide angle camera. Each factor of ten in that shortened exposure reaches
2.5 magnitudes deeper; the difference from the commanded exposure matters only for
exposures of a few tens of milliseconds or less. Every other filter pair reaches less
deep by the share of sunlight it passes. The navigator expects a star's light to spread
with a Gaussian sigma of 0.54 pixels on a full narrow angle frame and 0.77 pixels on a
full wide angle frame, and less on a summed frame. How
bright a star of each color reads through the clear filters, the gain states, and the
faintest signal each camera shows at each gain state and summation were measured on
star fields from 2004 to 2017, on frames where the stars alone fixed the pointing. The
other filter pairs follow from the archive's calibration software: too few stars were
measured through most of them, and through the narrow ones only stars that happened to
read bright passed the measurement, which would make those filters look clearer than
they are.

**Shutter offset.** The shutter stays open for a little less than the commanded exposure,
so each pixel collects light for the exposure less a shutter offset of 2 to 3 ms. The
offset depends on the pixel's sample, because the shutter blades travel along the lines.
The archive's calibration software, CISSCAL, divides each pixel by the exposure less its
offset. The offset is the sample's value in the software's shutter-offset file plus a
constant, which the software writes into the calibrated label as ``EXPOSURE_OFFSET``. The
simulator uses the files CISSCAL reads at optics temperatures from -5 to +25 C, which
cover all but a few hundred frames of the Saturn tour: ``nacfm_so_p5.img`` and
``wacfm_so_p5.img``, from the ``calib/offset`` directory of the COISS_0011 volume.

* On the narrow angle camera the file runs from +0.14 ms at the first sample to -0.19 ms
  at the last, and the constant is 2.75 ms, so the offset runs from 2.89 ms to 2.56 ms.
* On the wide angle camera the file runs from -0.53 ms at the first sample to -0.64 ms
  near sample 866, and the constant is 2.67 ms, so the offset runs from 2.14 ms to
  2.03 ms.

The navigator's star limit uses the exposure less the offset averaged across the
columns: 2.69 ms on the narrow angle camera and 2.07 ms on the wide angle camera. At
5 ms that makes the narrow angle limit 0.84 magnitudes brighter than the commanded
exposure gives, at 10 ms 0.34, and at 50 ms 0.06. A frame whose exposure does not exceed
the offset has no star limit and no star is expected on it.

A simulated frame collects light for the exposure less the offset of each column, and a
simulated calibrated frame divides by the same time. At 5 ms a frame collects about half
the light the commanded exposure suggests, and above 0.3 s the difference is under 1%.
The simulator refuses a scene whose exposure does not exceed the largest offset on its
frame.

**Provisional values.** The calibrated block's blank and noisy thresholds, the
expected-noise and read-noise figures in the raw block, and the
magnitude-offset table are all placeholders awaiting calibration. They are
starting guesses, not measurements, and an image classified marginally blank or
noisy is worth looking at by eye before the classification is believed.

Field of view and geometry
==========================

**Extended-FOV margins.** The margin is how far outside the frame the model is
generated, and therefore the largest offset a search can find. It is keyed by
image size, because the archive holds both full frames and on-chip summed
frames, and a margin that is right for one is wrong for the other:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Image size
     - NAC margin ``[v, u]``
     - WAC margin ``[v, u]``
   * - 256
     - ``[13, 25]``
     - ``[5, 10]``
   * - 512
     - ``[25, 50]``
     - ``[7, 10]``
   * - 1024
     - ``[50, 140]``
     - ``[13, 13]``

**Margins and pointing error.** Every technique, the star searches among them, finds
offsets only inside the margin above. A lone star, which no other star checks, is
believed only inside the ellipse reaching 0.6 (narrow angle) or 0.7 (wide angle) of the
margin along each axis: 9.1 pixels on a full wide angle frame. The wide angle ellipse is
wider because that camera's pointing error reaches the edge of its margin. A
lone star's source must also peak no more than 150 (narrow angle) or 40 (wide angle) noise
sigmas above its surroundings per unit of the star's predicted signal-to-noise ratio. The
two brightness bounds are measured values: on a sample of star frames the brightest stars these cameras
show reach about 126 and 21. On each
axis, 98.7% of wide angle star frames have a pointing error within 12.4 full-frame
pixels, and the error reaches 14, so the wide angle margin reaches 13 pixels on a full
frame, 7 on a 2x2 summed frame, and 5 on a 4x4 summed frame. On each axis, 98.7% of
narrow angle star frames have a pointing error within 50 full-frame pixels, which the
narrow angle margins hold at every size; that error reaches 82 pixels. Every margin is
provisional until full runs confirm it.

**Sharp narrow angle stars.** A narrow angle star's image (point-spread sigma 0.54
pixels) is sharper than the footprint over which the star techniques weigh a source, so
a single-pixel cosmic ray or hot pixel outshines it once the spike reaches about 1.7
times the star's peak, or 2.5 times when the star sits on a pixel corner. The
techniques pass over a peak sharper than any star; at the positions of 6322 catalog
stars in narrow angle frames, that limit passed over two sources, one of them a hot
pixel.

**Camera rotation.** Rotation fitting is off for both cameras. Offsets are
two degrees of freedom, ``(dv, du)``, and no rotation is reported. That is a
measured decision rather than a default: the twist is one common value, so
nothing per-frame is left for a fit to find.

**Measured twist.** Over fifty narrow angle star frames the twist is
+0.0115 +/- 0.0002 degrees, which displaces the field corner by 0.15 pixels,
with a frame-to-frame scatter of 0.039 pixels. The wide angle camera measures
-0.0115 +/- 0.0002 degrees over forty-six frames, 0.15 pixels at the corner in
the opposite direction, scatter 0.037 pixels. Both are far below the threshold
at which a per-frame fit would be worth its cost.

**Residual distortion.** After the host's distortion model is applied, what is
left is a few hundredths of a pixel and close to radially symmetric: the narrow
angle camera measures a radial RMS of 0.048 pixels against a
centroid-and-astrometry floor of 0.081, and the wide angle camera 0.086 against
a floor of 0.053. See :doc:`/fov_distortion_report/fov_distortion_report` for
the method, the coefficients, and the figures.

Metadata fields
===============

Every instrument writes the image path and name, the start, midtime, and end of
the exposure in UTC and in TDB seconds, the image shape, and the exposure time.
A Cassini ISS record also carries these fields:

* ``instrument`` and ``camera`` -- ``coiss``, and ``NAC`` or ``WAC``.
* ``instrument_host_lid`` and ``instrument_lid`` --
  ``...:instrument_host:spacecraft.co``, and ``...:instrument:issna.co`` or
  ``...:instrument:isswa.co``.
* ``shutter_mode`` -- ``NACONLY``, ``WACONLY``, or ``BOTSIM``, the last when
  both cameras were exposed at once, sharing one spacecraft attitude.
* ``exposure_start_sclk``, ``exposure_midtime_sclk``, ``exposure_end_sclk`` --
  the spacecraft clock readings at the start, middle, and end of the exposure,
  computed from the exposure times, with the clock partition first.
* ``spacecraft_clock_start_count``, ``spacecraft_clock_stop_count`` -- the
  label's counts at the start and the end of the exposure, as text: seconds, a
  period, then three digits of 1/256-second ticks. For an early cruise image
  whose label gives a wrong start count, both counts are computed from the image
  number and the exposure instead. They can differ from the exposure's clock
  readings by a fraction of a second.
* ``filters`` -- two entries, the two filter wheels, in that order, for
  example ``["CL1", "CL2"]``, or no entries when the labels do not give both.
* ``label_metadata`` -- everything the image itself states about the exposure,
  in the table below.

The ``label_metadata`` values come from the image's two labels: the detached
PDS3 label beside the calibrated image file, and the label stored inside that
file. Where the two give the same value, it is recorded once. Where they
differ, the value comes from the PDS3 label, except for the mission phase and
the exposure method description, which come from the label inside the file, and
the description and the product creation time, which describe the raw image
product and also come from the label inside the file. The keys are the
attributes of the Cassini data dictionary's ISS specific attributes, each
behind a ``cassini:`` prefix.
Those names are used rather than the label's own so that a record says the same
thing whether it was built from a PDS3 volume or from a PDS4 Cassini source
bundle, and whether the image file read was raw or calibrated.

Each value is in the PDS3 label's form:

* A number stays a number and text stays text. The PDS3 label writes most
  numbers to six decimal places, for example ``-89.243546``.
* A time is UTC with the day of the year, for example
  ``2007-312T21:41:14.946``. The product creation time is the exception, as
  its row says.
* ``cassini:image_number`` is text, as the PDS3 label quotes it, and
  ``cassini:image_observation_type`` is a list, for example ``["SCIENCE"]``.
* Where one label keyword fills several attributes, each value is recorded
  under the attribute that matches its position, in the label's own order. The
  four compression parameters and the two optics temperatures are read this
  way, among others. A label that states a single value for such a keyword
  fills the first of its attributes, and the rest are null.
* A value that a label writes as a placeholder for a missing value is recorded
  as null. The placeholders are text such as ``N/A`` and ``UNK``, and
  ``-999.0`` in a temperature, a data rate, or a compression ratio. What a null
  means depends on the attribute, and the attribute's row gives that meaning where
  it matters.

Every attribute below is present on every record, so the block carries the same
keys for every image. An attribute that neither label states is null. The labels
of a tour image state all of them; the labels of an earlier image may state
fewer, and each one they do not state is null. An earlier label may also carry
items of its own, some of them the same quantities under different names, and
those are not recorded.

``cassini:pre-pds_version_number`` is the one value no label keyword states. It
is taken from the image's file name, the segment after the image number, which
is the same for a raw file and for the calibrated product made from it.

Two of these attributes are recorded a second time outside the block, in the
form the rest of the pipeline uses: the two filter names are ``filters``, and
the shutter mode is ``shutter_mode``. A program that wants the on-chip summing
mode reads the image size.

.. list-table::
   :header-rows: 1
   :widths: 36 49 15

   * - Key
     - Meaning
     - Unit
   * - ``cassini:mission_phase_name``
     - The mission phase the image belongs to, for example ``TOUR``.
     - none
   * - ``cassini:spacecraft_clock_count_partition``
     - The spacecraft clock partition the two clock counts belong to.
     - none
   * - ``cassini:spacecraft_clock_start_count``
     - The spacecraft clock count at shutter open, as text: seconds, a
       period, then three digits of 1/256-second ticks.
     - none
   * - ``cassini:spacecraft_clock_stop_count``
     - The spacecraft clock count at shutter close, in the same form.
     - none
   * - ``cassini:limitations``
     - The raw image product's free text about the image, from the label
       inside the file; null when it carries none.
     - none
   * - ``cassini:antiblooming_state_flag``
     - Whether antiblooming was on: ``ON`` or ``OFF``.
     - none
   * - ``cassini:bias_strip_mean``
     - The mean of the overclocked pixels, over every line but the first and
       last.
     - DN
   * - ``cassini:calibration_lamp_state_flag``
     - Whether the calibration lamp was on: ``ON`` or ``OFF``, or null for
       the narrow angle camera, which has no lamp.
     - none
   * - ``cassini:command_file_name``
     - The instrument operations file that described the observation.
     - none
   * - ``cassini:command_sequence_number``
     - The trigger number of the commands that took the image.
     - none
   * - ``cassini:dark_strip_mean``
     - The mean of the extended (dark) pixels, over every line but the first
       and last.
     - DN
   * - ``cassini:data_conversion_type``
     - How the 12-bit data were reduced to 8 bits: ``12BIT`` (not reduced),
       ``TABLE`` (by look-up table), or ``8LSB`` (keeping the 8 least
       significant bits).
     - none
   * - ``cassini:delayed_readout_flag``
     - Whether the image may have waited on the detector while the other
       camera read out: ``YES`` or ``NO``.
     - none
   * - ``cassini:detector_temperature``
     - The temperature of the detector; null when the label has no reading.
     - degrees C
   * - ``cassini:electronics_bias``
     - The commanded electronics bias, which keeps every DN above zero.
     - none
   * - ``cassini:earth_received_start_time``
     - When the earliest data of the image were received on Earth.
     - UTC
   * - ``cassini:earth_received_stop_time``
     - When the latest data of the image were received on Earth.
     - UTC
   * - ``cassini:expected_maximum_full_well``
     - The maximum DN predicted for the image, as a percentage of the
       full-well level, which is ``cassini:valid_maximum_full_well``.
     - percent
   * - ``cassini:expected_maximum_DN_sat``
     - The same prediction as a percentage of the saturation level, which is
       ``cassini:valid_maximum_DN_sat``.
     - percent
   * - ``cassini:expected_packets``
     - The number of telemetry packets expected for the image, each 7616
       bits.
     - packets
   * - ``cassini:exposure_duration``
     - The exposure duration as the label states it. ``exposure_time`` is the
       same duration in seconds, except that a zero-length exposure is
       recorded there as 0.000001.
     - milliseconds
   * - ``cassini:filter_name_1``
     - The position of the first filter wheel; the first entry of ``filters``.
     - none
   * - ``cassini:filter_name_2``
     - The position of the second filter wheel; the second entry of
       ``filters``.
     - none
   * - ``cassini:filter_temperature``
     - The temperature of the filter wheels; null when the label has no
       reading.
     - degrees C
   * - ``cassini:flight_software_version_id``
     - The version of the instrument flight software.
     - none
   * - ``cassini:gain_mode_id``
     - The gain setting as the label states it, for example
       ``29 ELECTRONS PER DN``.
     - none
   * - ``cassini:ground_software_version_id``
     - The version of the ground software that built the image.
     - none
   * - ``cassini:image_mid_time``
     - The middle of the exposure.
     - UTC
   * - ``cassini:image_number``
     - The image number, as text: the whole seconds of the spacecraft clock
       at shutter close, the number in the image's name.
     - none
   * - ``cassini:image_time``
     - Shutter close; the same as ``cassini:stop_time_doy``.
     - UTC
   * - ``cassini:image_observation_type``
     - The purposes of the image, as an array of text, for example
       ``["SCIENCE"]``.
     - none
   * - ``cassini:instrument_data_rate``
     - The rate at which data left the camera; null when the label has no
       value.
     - kilobits per second
   * - ``cassini:instrument_mode_id``
     - The on-chip summing mode: ``FULL``, ``SUM2``, or ``SUM4``. The recorded
       image size follows from it.
     - none
   * - ``cassini:inst_cmprs_type``
     - The on-board compression: ``LOSSLESS``, ``LOSSY``, or ``NOTCOMP`` (not
       compressed).
     - none
   * - ``cassini:inst_cmprs_param_malgo``
     - The lossy compression algorithm; null when the image was not lossy
       compressed or its parameters were not recorded.
     - none
   * - ``cassini:inst_cmprs_param_tb``
     - The lossy compression block type; null on the same images.
     - none
   * - ``cassini:inst_cmprs_param_blocks``
     - The lossy compression blocks per group; null on the same images.
     - none
   * - ``cassini:inst_cmprs_param_quant``
     - The lossy compression quantization factor; null on the same images.
     - none
   * - ``cassini:inst_cmprs_rate_expected_bits``
     - The average number of bits per pixel expected after compression.
     - bits per pixel
   * - ``cassini:inst_cmprs_rate_actual_bits``
     - The average number of bits per pixel received; null when the label
       has no value, as on some lossy compressed images, most of them images
       that were only partly received.
     - bits per pixel
   * - ``cassini:inst_cmprs_ratio``
     - The expected image size over the size received; null for an image
       that was not compressed, and when the label has no value, as on some
       lossy compressed images, most of them images that were only partly
       received.
     - none
   * - ``cassini:light_flood_state_flag``
     - Whether the detector was light flooded just before the image: ``ON``
       or ``OFF``.
     - none
   * - ``cassini:method_description``
     - The information or algorithm used to choose the exposure; null when
       none was given.
     - none
   * - ``cassini:missing_lines``
     - The number of missing or incomplete image lines, which is counted only
       for an image that was not lossy compressed: it is null for a lossy
       compressed image.
     - lines
   * - ``cassini:missing_packet_flag``
     - Whether telemetry packets the image needed were missing: ``YES`` or
       ``NO``.
     - none
   * - ``cassini:observation_id``
     - The observation this frame belongs to.
     - none
   * - ``cassini:optics_temperature_front``
     - The temperature of the front optics. A label that states one optics
       temperature rather than two states this one.
     - degrees C
   * - ``cassini:optics_temperature_back``
     - The temperature of the rear optics; null for the wide angle camera,
       which has no rear optics sensor, for an image whose extended header
       was missing, and where the label states one optics temperature rather
       than two.
     - degrees C
   * - ``cassini:order_number``
     - The image's identifier within its instrument operations file.
     - none
   * - ``cassini:parallel_clock_voltage_index``
     - The commanded parallel clock voltage index.
     - none
   * - ``cassini:pds3_product_creation_time``
     - When the raw image product was built on the ground, as the label
       inside the file states it. The archive states this time in Pacific
       local time, not UTC, although some labels end it with ``Z``.
     - Pacific local time
   * - ``cassini:pds3_product_version_type``
     - The product's version type; ``FINAL`` for every archived product.
     - none
   * - ``cassini:pds3_target_desc``
     - The intended target the exposure was chosen for.
     - none
   * - ``cassini:pds3_target_list``
     - Always null: the labels never state the bodies in view.
     - none
   * - ``cassini:pds3_target_name``
     - The target named when the observation was planned, which is often not
       what the image shows; null when it is unknown.
     - none
   * - ``cassini:pre-pds_version_number``
     - The internal version of the image that was archived. No label keyword
       states it; the segment after the image number in the file name does.
     - none
   * - ``cassini:prepare_cycle_index``
     - The entry of the prepare-cycle table used for the image.
     - none
   * - ``cassini:readout_cycle_index``
     - The entry of the readout-cycle table used for the image.
     - none
   * - ``cassini:received_packets``
     - The number of telemetry packets received for the image, each 7616
       bits.
     - packets
   * - ``cassini:sensor_head_electronics_temperature``
     - The temperature of the sensor head electronics; null when the label
       has no reading.
     - degrees C
   * - ``cassini:sequence_id``
     - The spacecraft sequence the image belongs to, for example ``S35``.
     - none
   * - ``cassini:sequence_number``
     - Where the image falls in the order its observation planned.
     - none
   * - ``cassini:sequence_title``
     - The name of the activity the image belongs to; ``--`` when none was
       given.
     - none
   * - ``cassini:shutter_mode_id``
     - Which cameras the command exposed: ``NACONLY``, ``WACONLY``, or
       ``BOTSIM`` for both at once. Recorded again as ``shutter_mode``.
     - none
   * - ``cassini:shutter_state_id``
     - Whether the shutter was enabled: ``ENABLED`` or ``DISABLED``. When it
       was disabled, the label's start, middle, and stop times are all the
       start of the exposure window.
     - none
   * - ``cassini:start_time_doy``
     - Shutter open.
     - UTC
   * - ``cassini:stop_time_doy``
     - Shutter close.
     - UTC
   * - ``cassini:telemetry_format_id``
     - The telemetry mode, for example ``S&ER3``; null when it is unknown.
     - none
   * - ``cassini:valid_maximum_full_well``
     - The minimum full-well saturation level, which may exceed 4095.
     - DN
   * - ``cassini:valid_maximum_DN_sat``
     - The saturation level of the analog-to-digital converter, 4095 or 255.
     - DN

Its ``instrument`` is ``coiss`` and its ``camera`` is ``NAC`` or ``WAC``. The
instrument host LID is ``...:instrument_host:spacecraft.co``. The instrument
LID encodes the camera: ``...:instrument:issna.co`` for the narrow
angle camera and ``...:instrument:isswa.co`` for the wide angle camera.

Corrected-pointing C-kernels
============================

**What is corrected.** The corrected object is **-82000, the spacecraft bus**.
A corrected kernel carries the bus attitude the navigation implies, so no
camera frame is fabricated and no frame kernel has to change. The camera frames
the correction is measured in are ``CASSINI_ISS_NAC`` and ``CASSINI_ISS_WAC``.
Segment time tags are encoded against spacecraft clock **-82**.

**Running it.**

.. code-block:: bash

   sd_create_ck coiss \
       --nav-results-root /data/nav/results \
       --kernel-dir $SPICE_PATH/Cassini \
       --kernel-dir $SPICE_PATH/Cassini/SCLK \
       --kernel-dir $SPICE_PATH/Cassini/FK \
       --kernel-dir $SPICE_PATH/Cassini/CK-reconstructed \
       --output-dir /data/nav/ck

Directories are not searched recursively, which is why a Cassini holdings tree
needs one flag per kernel kind. The first contributes the leapseconds kernel,
which sits at the top of the tree; the next two contribute the spacecraft clock
and frame kernels the navigation recorded; the last is the set of originals to
pair images against.

**Baseline kernel naming.** Cassini basenames declare a kernel's class in a
release code following the two dates the kernel spans: ``p`` for planned
pointing, ``r`` for reconstructed, plus a letter distinguishing successive
releases of one span. Two date conventions are in use and the digit count tells
them apart -- the tour and the cruise stamp ``YYDOY_YYDOY``, the Jupiter flyby
stamps ``YYMMDD_YYMMDD``, and the earliest flyby release omits the code
altogether. Gapfill kernels are ``pa`` names carrying ``_gapfill_vN``. When
several kernels reproduce one image's attitude, which the overlapping
reconstructed, gapfill, and predicted sets make ordinary, reconstructed is
preferred over gapfill over predicted.

**Angular velocity.** Every -82000 segment in the reconstructed baselines
carries angular velocity -- 2645 of 2645 measured locally -- so no Cassini
image is refused for a baseline that supplies pointing without a rate.

**What a segment records.** A segment carries records at the exposure start,
midtime, and stop, plus a one-second cadence once the exposure reaches ten
seconds. The attitude is time-varying: the correction is held body-fixed and
composed onto the baseline's own pointing at each record epoch.

**Omission reasons this instrument produces.** ``not_eligible``,
``botsim_loser``, ``no_reproducing_baseline``, and ``baseline_coverage_gap``.
``rotation_unsupported`` never appears, because rotation fitting is off for
both cameras.

``botsim_loser`` follows from the corrected object being the bus. A BOTSIM
exposure produces two frames, one per camera, sharing one bus attitude, and one
attitude cannot carry two different corrections. The narrow angle member keeps
its correction and the wide angle member yields. A wide angle frame yields only
to a partner that actually writes: one whose narrow angle partner is
ineligible, or has no reproducing baseline, keeps its own correction rather
than losing it to nothing.

**Interpolation error.** Not yet measured for this instrument. What is known is
how the error behaves rather than how large it is: it is zero at every record
epoch, depends between them on how the baseline was moving across the window,
and shrinks as records are added. Two things make the size a
per-camera question here. The error is an angle, and a wide angle pixel
subtends about ten times what a narrow angle pixel does, so the same angular
error is roughly ten times fewer pixels on the wide angle camera. And how much
attitude structure a segment spans depends on how the bus was slewing during
the exposure, which the tour varies widely. A consumer who evaluates geometry
at the exposure midtime is exact and unaffected; one who needs a bound at
arbitrary interior epochs should measure it on the frames they care about, by
comparing a corrected segment against its baseline at epochs between the
records with the correction set to zero.

Known limitations
=================

* The saturation policy on calibrated frames leaves the saturation fraction at
  zero and disables the fully-overexposed early-out, and the raw frames that
  would carry a real ceiling are not reachable from the command line.
* The blank and noisy thresholds in the calibrated block are placeholders, so
  the blank and noisy classifications are provisional.
* A BOTSIM wide angle frame receives no corrected segment whenever its narrow
  angle partner writes one. Its pixel offset in the metadata is unaffected.
* The package ships PDS4 label templates and bundle configuration for the Saturn
  dataset only. To bundle the cruise dataset, you supply both.
* The faintest signal each camera shows was measured on exposures of 46 seconds or
  less. Longer exposures carry several times the noise, so on such a frame the
  navigator looks for stars fainter than the frame shows.

References
==========

* The COISS volumes' ``document/`` directory on the PDS Ring-Moon Systems
  Node, which carries the ISS Data User's Guide and the volume ``*_index.lbl``
  column definitions this pipeline reads.
* C. C. Porco et al., "Cassini Imaging Science: Instrument Characteristics and
  Anticipated Scientific Investigations at Saturn", *Space Science Reviews*
  115, 363-497 (2004).
* The Cassini ISS calibration reports distributed with the CISSCAL software,
  for what the calibrated product's I/F values mean.
* :doc:`/fov_distortion_report/fov_distortion_report` -- the measured twist and
  residual distortion quoted above.
