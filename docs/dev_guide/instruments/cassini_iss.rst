============
Cassini ISS
============

Code map
========

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Piece
     - Where
   * - Obs class
     - :class:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS`, registered
       under the instrument name ``coiss``
   * - DataSet classes
     - :class:`~spindoctor.dataset.dataset_pds3_cassini_iss.DataSetPDS3CassiniISS`
       and its two subclasses
       :class:`~spindoctor.dataset.dataset_pds3_cassini_iss.DataSetPDS3CassiniISSCruise`
       and
       :class:`~spindoctor.dataset.dataset_pds3_cassini_iss.DataSetPDS3CassiniISSSaturn`,
       registered under ``coiss``, ``coiss_cruise`` and ``coiss_saturn`` plus
       a ``_pds3`` alias for each
   * - Config block
     - ``cassini_iss`` and ``cassini_iss_calib`` in
       ``config_205_instruments_coiss.yaml``, each nested per detector
   * - Sim instrument keys
     - ``coiss_nac``, ``coiss_wac``, ``coiss_calib_nac``, ``coiss_calib_wac``
   * - Statistics key
     - ``coiss``
   * - Log key
     - ``other.obs`` governs the image-scoped ``LOAD IMAGE`` section; there is
       no per-instrument logging key
   * - Host
     - ``host_cassini.CassiniISS``, from the ``rms-host-cassini`` package

Loading the image
=================

:meth:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS.from_file` calls
``host_cassini.CassiniISS.from_file`` with ``fast_distortion`` and
``return_all_planets`` and the file that
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.host_file` chooses: the
image's PDS3 label, so that the host reads the label and the VICAR file together,
or the image file alone if the image has no label.
:meth:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS.label_files` gives the
label of a raw image ``N1454725799_1.IMG`` or a calibrated one
``N1454725799_1_CALIB.IMG`` as the file beside it with the suffix ``.LBL``, as a
PDS3 volume of Cassini ISS images places it. The two keyword arguments are read
from ``**kwargs`` and default to ``True``.
``fast_distortion`` selects the host's polynomial inverse rather than an
iterative one, which is what makes per-pixel geometry affordable in a batch;
``return_all_planets`` makes the host list the kernels of every planet in the
observation's ``spice_kernels`` rather than those of Jupiter or Saturn alone.

The host records ``obs.image_url``, the absolute source URL, so a run against
remote holdings still records which file it read; the published image name
is taken from it. Beyond the host call ``from_file`` does three things:

1. Selects the configuration block. ``'_CALIB' in fc_path.name.upper()``
   chooses ``cassini_iss_calib``; anything else chooses ``cassini_iss``.
2. Indexes that block by ``obs.detector.lower()``. A missing section, or a
   section with no entry for the detector, raises ``ValueError`` listing the
   detectors that are present, rather than failing later on a missing key.
3. Resolves the extended-FOV margin. The configured value is a mapping keyed
   by image size, so the margin is ``entry[obs.data.shape[0]]``; an explicit
   ``extfov_margin_vu`` argument wins over the configuration entirely.

Label and index dependencies
============================

**Host values read.**

* The ``spacecraft_clock_start_count`` and ``spacecraft_clock_stop_count``
  subfields, read in
  :meth:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS.get_public_metadata`.
  The host spells them as the PDS3 label does, and computes both counts of an
  early cruise image, whose labels give a wrong start count, from the image
  number and the exposure, whichever file it reads.
  They are recorded as the host gives them, through
  :func:`~spindoctor.obs.obs_inst.host_clock_facts`.
* The ``exposure_start_sclk``, ``exposure_midtime_sclk``, and
  ``exposure_end_sclk`` subfields, the clock readings at the exposure's start,
  midtime, and end. The host computes them from the exposure times through
  the clock kernel, and leaves them out where the kernel does not cover a time.
  They are recorded as the host gives them, without conversion.
* The ``filter1`` and ``filter2`` subfields, for ``filters``. The host gives
  them only when the labels give both filters, and ``filters`` is otherwise
  empty.
* ``SHUTTER_MODE_ID`` in ``dict``, read by the ``shutter_mode`` property. A
  missing key yields ``None``; a non-string value raises, because ``str()`` would
  serialize any object without complaint and the result would pass downstream
  as a legible shutter mode.
* The label metadata. ``_label_metadata`` builds the ``label_metadata`` block from
  ``_LABEL_METADATA``, a table of one entry per attribute of the Cassini data
  dictionary's ISS specific attributes, in the order that dictionary declares them.
  Each entry gives the attribute, the PDS3 label keyword that states it, and, for a
  keyword holding several values, which element. The published key is the attribute
  behind the ``cassini:`` prefix.

  The dictionary's names are used rather than the label's own so that a record says
  the same thing whether it was built from a PDS3 volume or from a PDS4 Cassini source
  bundle, and whether the image file was raw or calibrated. It is the one place in
  the library that lists PDS4 attributes, and it is deliberate.

  Each value is written as SpinDoctor's conversion step, ``_document_value``, writes
  it: numbers as numbers, text as text, a time in the label parser's PDS3 form, and a
  set as a list. "Which label is read" below describes that step. The one other
  transformation is the positional split the attribute names require:
  ``EXPECTED_MAXIMUM``, ``FILTER_NAME``, ``INST_CMPRS_PARAM``, ``INST_CMPRS_RATE``,
  ``OPTICS_TEMPERATURE``, and ``VALID_MAXIMUM`` fill several attributes each, and
  ``_element`` takes the value at the attribute's position.

  A label may state a single value where another states a sequence, and ``_element``
  reads that as the first position: the value fills the first attribute and the later
  ones are ``None``. ``OPTICS_TEMPERATURE`` is the keyword this happens on --- an early
  label states one optics reading where a later one states a front reading beside a rear
  reading. That is the same thing the two-value form says when the rear reading is
  missing, as for a camera with no rear sensor, where the host gives ``None`` in place
  of ``-999.0`` in that position. Reading a single value as no sequence at all would publish the
  front reading the label does state as ``None``, which is what the cruise-era test
  holds against.

  ``DESCRIPTION``, ``INSTRUMENT_MODE_ID``, ``OBSERVATION_ID`` and ``SHUTTER_MODE_ID``
  are read here under the dictionary's names for them --- ``cassini:limitations``,
  ``cassini:instrument_mode_id``, ``cassini:observation_id`` and
  ``cassini:shutter_mode_id``. The block no longer states any of them a second time
  under a name of its own, so ``sampling``, ``gain_mode``, ``description`` and
  ``observation_id`` are gone from the observation block; ``filters`` stays beside the
  block, because every host publishes it, and ``shutter_mode`` stays because the
  writer takes it from the ``shutter_mode`` property rather than from here. A program
  that wants the summing mode reads the image size.

  ``cassini:pre-pds_version_number`` is stated by no keyword, which is what its
  ``None`` keyword in the table records. ``_version_number`` reads it from the image's
  file name instead, as the segment after the image number: ``N1521598221_1.IMG`` and
  ``N1521598221_1_CALIB.IMG`` both state ``1``, so a raw file and its calibrated
  counterpart agree. A name the pattern does not fit states no version and the
  attribute is ``None``, like any other unstated value.

  Every attribute is published for every image, so the block is one shape across the
  archive; an attribute whose keyword is not given by the host is ``None``. The
  keywords read are the observation keywords of the archive's PDS3 label, which states
  the same set throughout. The VICAR label inside a calibrated image carries all of
  them for a tour-era image; an earlier image's label may carry fewer. Such a label may
  also hold items no attribute reads, some of them differently named equivalents of the
  same quantities, and those are not published. The table is written out rather than
  read from the label, so that a label carrying a keyword the table omits is a
  difference a reader can see rather than one that drops a keyword in silence; tests
  over a real tour-era label and a real cruise-era label hold both behaviors. Six
  keywords a tour-era VICAR label states are read by no attribute --- ``DATA_SET_ID``,
  ``INSTRUMENT_HOST_NAME``, ``INSTRUMENT_ID``, ``INSTRUMENT_NAME``, ``MISSION_NAME``
  and ``PRODUCT_ID`` --- and the tour-era test lists exactly those, so a seventh
  would fail it. That test reads the host's ``header_dict``, the VICAR label as the
  file writes it.

**Which label is read.** ``obs.dict`` is the host's merge of the ``_CALIB.LBL``
and the VICAR label inside the ``_CALIB.IMG`` file. Where the two give an item and
agree, it is that value; where they disagree, it is the ``_CALIB.LBL``'s, except
``MISSION_PHASE_NAME`` and ``METHOD_DESC``, which the host takes from the VICAR
label. The values have the PDS3 label's types: reals as the label prints them,
to six decimal places, ``IMAGE_NUMBER`` as text, and ``IMAGE_OBSERVATION_TYPE``
as a set. A time is the exception to these types: the host gives it as the text written in
its label, and it is published as that text, so a time taken by the host from the
VICAR label alone keeps the VICAR label's form, trailing ``Z`` included. A
metadata document cannot hold a set, so ``_document_value`` writes it as a list
in the label's order, which the label parser keeps under the keyword with
``_list`` appended. A set taken by the host from the VICAR label alone has no
such list and is written as a sorted list. A value that a label gives as a
placeholder (``N/A``, ``UNK``, or ``-999`` in a temperature, a data rate, or a
compression ratio) is left out, so its attribute is ``None``. The
rms-host-cassini user guide lists the merge rules.

The ``_CALIB.LBL`` describes the calibrated product: its ``DESCRIPTION`` is the
calibration's history and its ``PRODUCT_CREATION_TIME`` is the calibration's,
such as ``2019-06-09T12:39:25``. The VICAR label keeps the raw product's values,
which are what ``cassini:limitations`` and ``cassini:pds3_product_creation_time``
mean, so ``_RAW_PRODUCT_KEYWORDS`` reads those two keywords from the host's
``header_dict`` instead, as the VICAR label writes them, and a placeholder there
is ``None`` as well. Where the VICAR label repeats a keyword, such as
``DAT_TIM``, ``header_dict`` holds its first value. Every read here looks a
keyword up by name, and none reads a repeated one.

:meth:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS.get_public_metadata`
also refuses a detector that is neither ``NAC`` nor ``WAC``, because the
instrument LID encodes the camera as ``issna`` or ``isswa``, and a malformed one
must never be published.

**Index columns.** ``_INDEX_COLUMNS`` is ``FILE_SPECIFICATION_NAME``.
``_INDEX_CAMERA_COLUMNS`` is ``('INSTRUMENT_ID',)`` and ``_INDEX_CAMERA_MAP``
is ``{'ISSNA': 'NAC', 'ISSWA': 'WAC'}``, whose values are exactly what
``ObsCassiniISS.camera`` returns. The BOTSIM grouping asks for four more
columns per row (``SHUTTER_MODE_ID``, ``IMAGE_NUMBER``, ``OBSERVATION_ID``,
``IMAGE_TIME``), which is why grouping is a separate code path rather than a
filter.

The index table's ``INST_CMPRS_PARAM`` column holds the four compression
parameters in another order than the image label: blocks per group,
algorithm, quantization factor, block type, where its own column description
and the label give algorithm, block type, blocks per group, quantization
factor. A label's ``(1, 1, 41, 0)`` is the index's ``(41, 1, 0, 1)``. The
label metadata is read from the label for this reason among others, so
``cassini:inst_cmprs_param_malgo``, ``cassini:inst_cmprs_param_tb``,
``cassini:inst_cmprs_param_blocks`` and ``cassini:inst_cmprs_param_quant``
carry the label's order; a consumer filling them from an index row instead
would shuffle them.

**Filespec parsing.** ``_get_label_filespec_from_index`` requires the index
value to end ``.IMG`` and rewrites it to ``_CALIB.LBL``; both suffixes are
matched uppercase, deliberately. ``_get_img_name_from_label_filespec`` drops a
leading ``COISS_*`` volume component if present, then requires exactly three
levels, a leading ``DATA``, and a 21-character range directory with ``_`` at
index 10; the image name is the last component up to its first ``.`` or ``_``.

``_img_name_valid`` uppercases, strips ``_CALIB`` and ``.IMG``, and accepts
``[NW]`` followed by ten digits, optionally followed by ``_`` and one or two
digits. ``_extract_img_number`` is the ten digits after the camera letter.

**Monotonicity.** ``_IMG_NUM_MONOTONIC_ACROSS_VOLUMES`` is left at its
``True`` default, so a ``--last-image-num`` scan stops after the first volume
entirely past the range.

**BOTSIM pairing.** ``_is_botsim_pair`` requires both rows to carry
``SHUTTER_MODE_ID == 'BOTSIM'``, opposite camera letters, an equal
``OBSERVATION_ID``, and ``IMAGE_TIME`` values within
``_BOTSIM_MAX_TIME_DELTA_SEC`` (2.0 s) of each other. ``IMAGE_TIME`` is parsed
with ``'%Y-%jT%H:%M:%S.%f'`` and a value that will not parse fails the pairing
rather than raising. ``IMAGE_NUMBER`` is deliberately **not** the pairing key:
it is a spacecraft-clock-derived counter, not a wall clock. The generator holds
one frame back for a single iteration to test it against its successor, and
yields the held frame before moving on, so no frame is ever dropped.

Configuration block
===================

Two sections, each nested per detector (``nac``, ``wac``), which is why the
observation asks for its block by section and detector, as in
``config.camera_block('cassini_iss', 'nac')``.

``cassini_iss`` is a full raw-DN block. ``cassini_iss_calib`` sets
``data_units: calibrated_if``, so it carries what a calibrated camera block carries
(see :ref:`config-camera-blocks`): its ``noise`` block holds only ``marker_value: 0``,
and its ``image_quality_thresholds`` hold only the two ``_if`` thresholds and the three
fractions. It has no ``saturation_dn``, no ``read_noise_dn``, and no
``star_flux_dn_per_s_vmag0``, and the loader refuses any of them.

The calibration pipeline applies an exposure-, filter-, and gain-dependent scaling, so
no single I/F constant identifies the saturated DN ceiling.
``NavOrchestrator._build_saturation_mask`` returns an empty mask for any
``calibrated_if`` input and the classifier sees an infinite threshold, so
``saturation_frac`` is always 0.0 and the ``fully_overexposed`` early-out is
disabled. A camera block has no I/F saturation threshold to set.

The raw blocks' ``saturation_dn`` of 4095 DN is the 12-bit converter's ceiling, and it is
where the brightest stars clip at 12 and 29 e-/DN in every readout mode. Of the stars the
star-photometry run measured on raw frames at an independent pointing fix, 87 narrow angle
stars at 29 e-/DN in full-resolution frames read exactly 4095 DN, and unclipped star peaks
fill the range up to 4080 DN with no pile-up below it. The wide angle camera shows the same
pile-up at 4095 DN for 423 stars. So at the standard gain state the full well lies above
the converter's ceiling. At 95 e-/DN in full-resolution frames the full well comes first:
the narrow angle camera's clipped star peaks read 1620 to 1740 DN, with no star between 313
and 1620 DN, and frame maxima reach 1960 DN. At 93.1 e-/DN that is a full well of about
145,000 to 155,000 electrons, which at 30.27 e-/DN would be above 4095 DN. Summed frames
at 12, 29, and 95 e-/DN, and frames summed 4x4 at 215 e-/DN, reach 4095 DN away from their
first and last columns, so the 4095 DN level flags their clipped pixels.

The raw blocks' ``noise.saturation_by_state`` table lowers the level for the readout mode
and gain state whose full well comes first, and a frame whose mode and gain state it
leaves out reads ``saturation_dn``. The table has one entry in each block, full frames at
95 e-/DN: 1500 DN for the narrow angle camera and 1150 DN for the wide angle camera. Each
sits below the lowest plateau measured on real frames at that state, with room for the
read noise. Of 125 sampled narrow angle frames the star cores plateau at 1625 to 1732 DN
and the Titan bleed columns at 1556 to 1596 DN, over a bias of 79 to 80 DN. Of 153 sampled
wide angle frames the star cores plateau at 1402 to 1436 DN and the Saturn bleed columns
at 1185 to 1250 DN, over a bias of 49 to 52 DN. Of those frames, 87 and 128 have a pixel
at or above the new level and below 4095 DN, which the 4095 DN level did not flag. The
mask compares the raw DN with its bias, so the levels include it.
A label that does not give a gain state reads ``saturation_dn``, and a warning says so.

The first and last column of a summed frame read about 1.4 to 1.8 times the column beside
them. Over 633 sampled summed frames the median excess over the bias is 1.7 to 1.8 times
at 2x2 and 1.35 to 1.45 times at 4x4, at both ends, and edge columns alone reach 4095 DN
in frames whose body is far below it. The navigator does not read those columns: the
camera block's ``unreliable_edge_columns`` gives one column at each side for the 2x2 and
4x4 modes, and the observation leaves them out of its sensor mask. They therefore take no
part in the saturation flag, star detection, or any fit, as the margin around a frame does
not. The smoothing before the gradients fills them from the read pixels, as it fills missing
pixels, so their values do not reach the gradients beside them. The calibrated blocks do not
set it.

A Cassini readout that stopped early leaves its last lines unread, and the label's
``MISSING_LINES`` counts them. The raw and calibrated products both fill them with 0,
the marker. Those lines never refuse a frame by themselves: the frame is navigated
on the lines it read out.

Placeholder values, carrying inline ``# PLACEHOLDER`` markers: the calibrated block's
``blank_max_if`` and ``noisy_threshold_if``, and both blocks'
``mag_offset_table`` entries. The ``_sources`` convention is not used in this
file.

Photometric and PSF calibration
===============================

**Limiting magnitude.** Photometric, from the ``star_photometry`` of the camera's
block (see :ref:`config-camera-blocks`), whose rate counts electrons. The raw and the
calibrated block of a camera carry the same values, since the limit is set by the raw
signal either way. A star of Johnson V magnitude ``V`` and color ``B-V`` has the camera
magnitude ``m = V + c (B-V)``, where ``c`` is the block's ``color_term`` (-0.44 for the
narrow angle camera, -0.43 for the wide angle), and puts

.. math::

    \mathrm{DN} = \frac{R \cdot 10^{-0.4\,(m + f)} \cdot (t_{\mathrm{exp}} - t_{\mathrm{so}})}{g}

in the image, where ``R`` is ``flux_per_s_vmag0`` (1.393e8 electrons per second for the
narrow angle camera and 1.497e7 for the wide angle, for a star of V = 0 and B-V = 0
through CL1+CL2), ``f`` is the frame's filter pair's ``filter_mag_offset``, and ``g`` is
the ``gain`` entry of its gain state, in electrons per DN, and ``t_so`` is the block's
``shutter_offset_sec``, the shutter offset that CISSCAL subtracts from the exposure,
averaged across the detector's 1,024 samples (2.6946 ms for the narrow angle camera and
2.0692 ms for the wide angle). The mean is of the sample values in ``nacfm_so_p5.img`` and
``wacfm_so_p5.img`` (``COISS_0011/calib/offset``) plus the label constant (2.75 ms and
2.67 ms), which the vicar package reads. A frame is not weighted by which columns it
covers, so a windowed frame's mean differs by under 0.2 ms. The dimmest visible star puts
``min_detectable_dn`` for the frame's readout mode and gain state in the image, and the
limit is that star's camera magnitude plus ``search_depth_mag`` (1.0). At 1 s through
CL1+CL2 at 29 e/DN a full narrow angle frame's limit is camera magnitude 13.8 and a full
wide angle frame's is 9.7; a star of the Sun's color (B-V 0.65) reaches them at a V 0.29
and 0.28 mag fainter.

The filter pair is the label's two ``FILTER_NAME`` values joined by ``+`` (``CL1+CL2``),
the gain state is the nominal electrons per DN of the label's ``GAIN_MODE_ID`` (``215``,
``95``, ``29``, or ``12``), and the readout mode is the label's ``INSTRUMENT_MODE_ID``
(``FULL``, or ``SUM2`` or ``SUM4`` for a frame summed 2x2 or 4x4 on the chip). These are
the keys of the filter, gain, and mode tables. Summing on the chip keeps a star's charge,
so the rate holds in every mode, but summation changes the noise of a pixel and the
width of a star in pixels, so ``min_detectable_dn`` and ``psf_sigma`` are given per mode.
The noise in DN also changes with the gain state, so ``min_detectable_dn`` gives each
mode a table by gain state. A frame is refused when its readout mode or gain state is
not one of these values, or when the tables leave out its filter pair, gain state, or
readout mode, and the message gives the key path (``instruments.cassini_iss.nac.star_photometry...``
or ``instruments.cassini_iss_calib.nac.star_photometry...``). A frame whose exposure is not positive
or not longer than ``t_so`` gets a limit of ``-inf``.

The values were measured in 2026 on tour star fields, read through the navigator's own
reader, against the catalog stars' Johnson V magnitudes (see
:doc:`/dev_guide/dev_guide_navigation_models_star`), with
``util/star_photometry/cassini_iss_star_limits.py`` and the fit of
``util/star_photometry/star_limit_fit.py``. The sample is 1,046 frames from the
cumulative index of the tour volumes: frames whose index marks every ring as out of
view, whose inventory lists neither Saturn nor Jupiter, not aimed at Titan, with lossless or no
compression and no missing lines, exposed at least 0.1 s, and sampled across camera,
gain state, readout mode, filter pair, and exposure. Detection and the pointing are
measured on the calibrated image the navigator reads; each star's DN is measured on
the raw image at the same point, decoded through the calibration volume's inverse
lookup table when the raw image is table-encoded. Each frame's pointing was found from
the stars alone, as for the other cameras, and a frame was kept when three or more stars
agreed within 1 px. That kept 650 frames, 388 narrow angle and 262 wide angle. The rate,
the gain states, the color term, and the detection limits come from the frames through
CL1+CL2 (256 narrow angle, 157 wide angle), one in three held out of the fit, and the
frames near the galactic plane left out of the rate, the gain states, and the color
term, as explained below. Each frame's catalog list holds every star to 4 mag past the
frame's limit.

- The rate and the color term are fitted together on the stars with a measured color:
  4.60e6 DN per second for a narrow angle star of V = 0 and B-V = 0 at 29 e/DN (+-0.11
  mag, 4,600 stars on 139 frames) and 5.41e5 for a wide angle one (+-0.01 mag, 2,926
  stars on 65 frames), times the calibration software's (CISSCAL's) 30.27 and 27.68
  electrons per DN at that state. The color terms are -0.44 +- 0.08 and -0.43 +- 0.01:
  a redder star reads brighter than its V. With them the stars scatter by 0.34 and 0.16
  mag about the fit, and their residuals change by at most 0.05 mag per magnitude of
  B-V. The stars through other filter pairs are too few to measure a color term of their
  own, so every pair takes the camera's.
- Frames within 5 degrees of the galactic plane are left out of the rate, the gain
  states, and the color term, because crowding and dust reddening bias them. The
  latitude is that of the frame's center, from its pointing. In such a field, stars too
  faint for the catalog add light to each star's aperture, and dust reddens the stars, so
  that most of their spread in B-V comes from the dust. Dust changes a star's camera
  magnitude more for each magnitude of B-V than the star's own temperature does, so it
  steepens the fitted color term. The rule leaves out 14 narrow angle and 5 wide angle
  fitting frames. With them the narrow angle color term is -0.68 +- 0.14 and the rate
  0.16 mag fainter, most of the change coming from one 46 s exposure of the field of M7
  against the galactic bulge. The wide angle values stay within their uncertainties. The
  frames near the plane stay in the detection limits below, since the navigator meets
  such fields and predicts their stars the same way.
- The electrons per DN are CISSCAL's value at 29 e/DN over its gain ratios. The stars
  measure the DN ratio of 12 e/DN to 29 e/DN as 2.280 (+-0.10 mag, 1,815 stars) on the
  narrow angle camera and 2.309 (+-0.02 mag, 862 stars) on the wide angle, where CISSCAL
  gives 2.357 and 2.360, and of 95 e/DN on the narrow angle camera as 0.328 (+-0.10 mag,
  118 stars), where CISSCAL gives 0.310; the measured ratios are used. The other states
  take CISSCAL's ratios.
- ``min_detectable_dn`` is where a detection-probability curve, fitted to the clean,
  unsmeared stars of one readout mode and gain state on frames exposed 46 s or less,
  reaches 80% of the way from its floor to its plateau. Longer exposures, most of them
  tracking a distant moon, carry several times the noise of a short one and would set
  the limit of every frame. On a full narrow angle frame it is 34 +- 7 DN at 29 e/DN
  and 77 +- 23 DN at 12 e/DN, which hold the same number of electrons to 1%; on a 2x2
  summed one 76 +- 16 and 153 +- 34 DN at 29 and 12 e/DN. On a full wide angle frame it
  is 178 +- 85 DN at 29 e/DN and 339 +- 69 DN at 12 e/DN, and on a summed one 99 +- 36
  and 331 +- 86 DN. Every other pair takes the value of the same mode's nearest measured
  gain state, scaled by the ratio of their DN per electron, so that the dimmest visible
  star holds the same number of electrons. That includes the 2x2 summed narrow angle
  frames at 95 e/DN, whose 431 stars put the curve's rise at the edge of their range. The
  4x4 summed values rest on a few frames each.
- The filter offsets are CISSCAL's prediction for a solar spectrum (see
  ``systrans_filter_offsets`` in the measurement program): 2.5 log10 of the clear pair's
  signal over the pair's, each the pair's system transmission times the solar photon
  flux, times the camera's quantum-efficiency correction, times the pair's absolute
  correction factor, with the mean of the parallel and perpendicular tables for a
  polarizer, since starlight is unpolarized. The offsets the stars measure agree for the
  broad pairs (narrow angle RED+CL2 1.07 +- 0.02 against 1.10; wide angle CL1+GRN 1.13
  against 1.11, CL1+RED 0.89 against 0.87) but read a magnitude or more too bright in
  the narrow and infrared pairs, where only the stars that came out bright pass the
  fitting cut, so the measured offsets are not used.

On the held-out frames, the second-faintest star detected lies a median 0.94 mag
(narrow angle, 37 frames) and 1.21 mag (wide angle, 22 frames) past the predicted
dimmest visible star. The detection curves rise over a wide span of DN, so the faintest
stars a frame shows lie well past the 80% point; the stars between the dimmest visible
star and the limit are detected 65% and 61% of the time.

``star_min_usable_vmag`` is 0.0 for both cameras: there is no bright-end cutoff, and
saturated stars are handled downstream.

**PSF.** The navigator's star sigma is ``star_photometry.psf_sigma`` for the frame's
readout mode, in that frame's own pixels. On a full frame it is the camera block's own
``star_psf_sigma``, 0.54 px for the narrow angle camera and 0.77 px for the wide angle.
The clear-pair stars of the star-field measurement on frames exposed under 10 s give
medians of 0.58 px (1,001 stars) and 0.86 px (1,522 stars); longer exposures widen as
the pointing drifts. On a 2x2 summed frame it is 0.39 px and 0.49 px, and on a 4x4
summed frame 0.32 px and 0.43 px, the medians of the same stars (1,171 and 817 stars,
and 41 and 33). ``star_psf_sizes`` is keyed by magnitude upper bound: brighter than 7
gives a 15x15 cutout, brighter than 8 gives 13x13, brighter than 9 gives 11x11, and
everything fainter gives 9x9.

**Lone-star brightness bound.** ``star_max_peak_per_predicted_snr`` is 150 for the NAC
and 40 for the WAC, for raw and calibrated images alike: a lone star's source may peak
at most that many noise sigmas above its local background per unit of the star's
predicted SNR (see :doc:`../dev_guide_techniques_star_unique_match`). Both are measured
values, and nothing yet derives them from the cameras' photometry. Of 3463 NAC stars
found at the published bundles' pointing on the F ring and spokes star frames the
brightest is 126 (median 10), and two lone sources at 166 and 259, 88 and 48 px from the
bundle's answer, are refused. Of 191 WAC stars found at the bundles' pointing on the same
frames the brightest is 20.8 (median 10.6), and the bound is about twice that.

**Lone-star ellipse.** ``one_star_ellipse_fraction`` is 0.6 for the NAC and 0.7 for the
WAC, for raw and calibrated images alike: a lone star is believed only inside the ellipse
whose semi-axes are the offset window's half-widths times it, (30, 84) px on a full NAC
frame and 9.1 px on a full WAC frame ((4.9, 7.0) px on a 2x2 summed one). The WAC's
pointing error reaches the edge of its window, and at 0.6 the WAC refuses 12
lone stars of ``ISS_173RI_SPOKEMOV003_PRIME`` (W1728775362 through W1728801375) lying
between 0.60 and 0.72 of its 13 px window. At 0.7 the 11 within 0.70 are taken, a star
check finds the star at each answer, and no other answer of the replayed F ring and
spokes star frames changes.

**Magnitude offsets.** ``fallback_combo`` is ``'CL1+CL2'``, the two clear
filter slots, and the table carries one entry with a default of 0.0. Both are
placeholders. The star limit does not read them; it reads the filter pair's offset in
``star_photometry``.

**Star limit.** The raw camera blocks' ``noise`` sets no read noise or zero point. A
simulated frame of a camera takes its star limit from the star photometry, as a real
frame does, so the zero points there are the ``flux_per_s_vmag0`` values for a star of
B-V = 0 given above. The simulator draws its stars at its own zero points, measured for a
star of B-V 0.65: 1.97e8 e- per second for the NAC and 1.9e7 for the WAC (see the
simulator model below). Those values are not inputs to the limit. The NAC value is a
refit of the light within 8 pixels from 1.843e8 to 1.895e8 e- per second, stored as 1.90e8
and divided by the share of the NAC kernel's light within 8 pixels, 0.9655. The
fit leaves out frames within 5 degrees of the galactic plane and frames that reached
the star budget, holds the navigator's color terms, and fits a per-column shutter
offset.

**Recalibrating.** The star photometry is re-measured with the two programs named
above: ``cassini_iss_star_limits.py OUT.jsonl`` measures the sample, and
``star_limit_fit.py`` fits its clear-pair frames with ``--reference-filter CL1+CL2
--reference-gain 29 --color-term NAC WAC --limit-exclude-smeared --limit-by-gain
--limit-max-texp 46 --zero-point-min-galactic-latitude 5``, CISSCAL's gain ratios as
``--calibration-gain-ratios``, and the filter offsets of ``systrans_filter_offsets`` as
``--calibration-offsets``. The measurement picks each frame's catalog stars by their V
magnitude, so the color term in the camera block never changes which stars are
measured. Its star budget of 100,000 is above the longest list of any sampled frame
with a pointing fix; a frame whose list still reaches it is marked in its record and
left out of the fit, since its stars' neighbors may be missing. The fit gives the rate,
the gain ratios, and the color term two uncertainties each: one that counts the stars as
independent, and one from refitting on frames drawn with replacement. The stars of one
frame share its exposure, smear, sky, and crowding, so the second is the larger, and it
is the one quoted above. The placeholders are all in the config file rather than in code, so a
calibration pass edits YAML, and the ``# PLACEHOLDER`` marker is what says a
value has not been through that pass.

Frames, attitude, and rotation fitting
======================================

**Camera frames.** ``CASSINI_ISS_NAC`` and ``CASSINI_ISS_WAC``, built as
``f'CASSINI_ISS_{obs.camera}'`` from the oops detector name.

**CK object and clock.** -82000, the spacecraft bus, whose time tags are
encoded against spacecraft clock -82.

**The oops-from-SPICE flip.** ``R = diag(-1, -1, +1)``, a 180 degree rotation
about the boresight, applied by the ``rms-host-cassini`` host. The correction
is built in the oops observation frame and must be conjugated through ``R``
before it is composed onto a ``pxform``-derived matrix; dropping the
conjugation yields a proper rotation of the correct magnitude with both
tangent-plane components negated, which no hermetic test can see. ``R`` is
measured at runtime as ``C_oops . cmatrix_original^T``, checked against this
constant, and checked again for being the same at the exposure start and stop.

**Frame evaluation.** The observation frame is evaluated, not frozen: a
``pxform`` at the exposure midtime reproduces what the host built, which is
what lets the C-kernel writer pair an image with its baseline by ``pxform``
alone.

**Per-spacecraft variation.** None. One spacecraft, two cameras, one CK object
and one clock.

**Rotation fitting.** ``fit_camera_rotation`` is ``false`` for both cameras,
with ``max_rotation_deg: 5.0`` carried but unused. That is the measured
setting rather than a default: the twist is one common value near
+/-0.01 degrees with a frame-to-frame scatter below 0.04 pixels at the field
corner, so there is nothing per-frame for a fit to find. Because it is off,
every image of this instrument is eligible for a corrected C-kernel; turning it
on would make every image ``rotation_unsupported`` and stop the mission's
kernels being produced at all.

C-kernel specifics
==================

**Baseline structure.** The reconstructed holdings are ordinary time-varying
type-3 kernels for object -82000, and a corrected segment composes a
body-fixed ``delta`` onto the baseline's own attitude at each record epoch.

**Angular-velocity census.** All 2645 -82000 segments in the local baselines
carry angular velocity, so the refusal for a baseline that supplies pointing
without a rate is unreachable for this mission against those holdings.

**Kernel-name class rules.** ``_CASSINI_NAME_RULES`` in
:mod:`spindoctor.cli.ck.index` carries four patterns matched in full against
the lowercased basename:

.. code-block:: text

   \d{5}_\d{5}p[a-z]_gapfill_v\d+\.bc      -> GAPFILL
   \d{5}_\d{5}p[a-z](?!_gapfill).*\.bc     -> PREDICTED
   \d{5}_\d{5}r[a-z]\.bc                   -> RECONSTRUCTED
   \d{6}_\d{6}(?:r[a-z])?\.bc              -> RECONSTRUCTED

The class is a release code following the two dates a kernel spans: ``p`` for
planned pointing, ``r`` for reconstructed, plus a letter distinguishing
successive releases of one span. Two reconstructed patterns exist because two
date conventions are in use and the digit count is what tells them apart -- the
tour and the cruise stamp ``YYDOY_YYDOY``, the Jupiter flyby stamps
``YYMMDD_YYMMDD``, and the earliest flyby release omits the code altogether.
The predicted pattern excludes ``_gapfill`` itself rather than relying on being
tested after the gapfill pattern, so the four are mutually exclusive by
construction rather than by order.

**Deviations in segment construction.** None. It takes the standard
time-varying path: records at start, midtime and stop plus a 1 s cadence past
10 s, the baseline's angular-velocity vectors copied bit-identically, and
``avflag = 1``.

**The simultaneous-exposure rule.** ``botsim_loser`` follows from the corrected
object being the bus. Two BOTSIM frames share one bus attitude and one attitude
cannot carry two corrections, so
:func:`~spindoctor.cli.ck.images.botsim_losers` yields the wide angle member --
but only to a partner that actually writes. A wide angle frame whose narrow
angle partner is ineligible, or has no reproducing baseline, keeps its own
correction rather than losing it to nothing.

**Rigid-rotation residual.** An exact rigid rotation is not exactly a uniform
tangent-plane shift, and the difference is measured per camera over a 17x17
grid across the full frame, worst case over eight offset directions, at 50
pixels of total boresight displacement. The narrow angle camera measures
6.01e-9 rad -- 1.00e-3 tangent-plane pixels, 1.24e-3 pixels in pixel space --
and the wide angle camera 5.91e-6 rad, 9.89e-2 tangent-plane pixels and 7.86e-2
in pixel space. The wide angle figure is the case to watch: at a 50 pixel
offset this term alone reaches the round-trip target of 0.1 pixels per axis. It
is linear in the offset, so quoting it without the offset it was measured at
means nothing.

**Reproduction path.** ``cspyce.pxform('J2000', camera_frame, midtime_et)``
against each furnished candidate, accepted at 1e-9 radians. The tie-break
among reproducing candidates prefers reconstructed over gapfill over predicted,
then the lexicographically greatest basename, then the greatest path. The
overlapping reconstructed, gapfill and predicted sets in this mission's
holdings make multiple reproducing candidates ordinary rather than exceptional.

Simulator model
===============

**Instrument keys.** Four, each a top-level instrument entry of the file
``src/spindoctor/sim/instruments/configs/coiss.yaml``, which holds the values
below. ``coiss_nac`` and ``coiss_wac`` resolve to the ``cassini_iss`` block's two
detectors, and ``coiss_calib_nac`` and ``coiss_calib_wac`` to the
``cassini_iss_calib`` block's. Each calibrated entry sets its raw camera as its
``base`` and states only what calibration changes: its units and its detector
terms. Its ``data_units`` is ``calibrated_if``, matching the ``cassini_iss_calib``
block. Everything else comes from the raw camera, so a calibrated scene gets the
same artifact defaults as its raw counterpart.

**Full well.** ``full_well_e`` is 150,000 e- for ``coiss_nac`` and 131,000 e- for
``coiss_wac``, and a summed pixel holds the wells of its block. The well sets only
where a pixel clips. The entries do not state a surface scale of their own. The filter
table and the Sun distance set it (see the Sun distance paragraph below). A clipped star reads
the lower of the well and the 4095 DN ADC clip. On ``coiss_nac`` the well comes first
at gain state 1, 95 e-/DN, where a full frame clips at 1,599 DN, and at gain state 0,
233 e-/DN, where a full frame clips at 664 DN and a 2x2 summed frame at 2,595 DN. The
other gain states and readout modes of ``coiss_nac`` clip at 4095 DN. On
``coiss_wac`` the well comes first at gain state 1, 95.1 e-/DN, where a full frame
clips near 1,377 DN over the bias, and gain states 2 and 3 clip at 4095 DN.

The ``coiss_wac`` gain states are 1, 2, and 3, at 95.1, 27.68, and 11.73 e-/DN. The
Cassini ISS Data User's Guide (Table A.4) gives 27.68 e-/DN at state 2 and the ratios
of that gain to the gain at states 1 and 3, 0.291 and 2.360, and states 1 and 3 divide 27.68 by
those ratios. The navigator's star photometry measures 11.99 e-/DN at state 3.
The 4x4 summed state 0 is not cataloged for the wide angle camera.
The wide angle camera's bias is a median of the 12-bit BIAS_STRIP_MEAN values in the
labels of every frame at that gain state and summation, the same source as the
narrow angle camera's. At gain state 1 it reads 51, 62, and 65 DN for full, 2x2, and 4x4
frames, at state 2 it reads 72, 133, and 149 DN, and at state 3 it reads 61, 242, and 292 DN.
It has no 8LSB table, so a wide angle scene that selects the ``ls8b`` quantization
states its own bias.

Both values come from real 12-bit raw frames. At 12 and 29 e-/DN, saturated stars read
4095 DN in every readout mode on both cameras. Saturated stars, moons, and Saturn also
read 4095 DN on narrow angle frames summed at 95 e-/DN, on wide angle frames summed 2x2
at 95 e-/DN, and on frames of either camera summed 4x4 at 215 e-/DN. The well shows
only on full frames at 95 e-/DN. There, 46 narrow angle frames of star fields hold a
clipped star whose core tops out at 1,625 to 1,732 DN over an 80 DN bias, median
1,650 DN. That is 144,000 to 154,000 e- at the measured 93.1 e-/DN of that state, and
151,000 to 161,000 e- at CISSCAL's 97.6 e-/DN. Eight wide angle frames of one star
field hold a clipped star whose core reads 1,402 to 1,436 DN over a 51 DN bias at
exposures from 0.18 to 10 s, which is 129,000 to 132,000 e- at CISSCAL's 95.24 e-/DN.
The plateau differs from star to star. Columns bled from an overexposed source read
lower: 113,000 to 125,000 e- from Saturn on the wide angle camera, and 137,000 to
143,000 e- from Titan on the narrow angle camera with anti-blooming on. None of the 57
narrow angle frames summed 2x2 at 215 e-/DN has a saturated source, so the 2,595 DN
clip of a 2x2 summed frame at gain state 0 has not been checked against a real frame.
The first or last column of a summed frame can read almost twice its neighbor and reach
4095 DN by itself.

A simulated frame reads the saturation level of its camera block's ``saturation_dn``,
4095 DN. That catches a simulated star clipped at the ADC. It misses a simulated star
clipped at the well, at gain state 0 or 1.

**Units.** A ``coiss_calib_*`` frame is in I/F with a ``0`` missing-data marker,
as the CALIB products are: across 24 CALIB images from four volumes no pixel is
``NaN``, and exact zeros appear only on the lines the index reports missing. A
lost pixel reads 0, and the dark sky sits on the 4.0e-5 I/F calibrated sky
residual, the median sky of 13 dark NAC CALIB frames, so it reads as dark and
never as missing (see :ref:`Instruments <sim-instruments>`). The generic entry
carries the same value, so the simulator also uses it when a scene pins an
instrument to calibrated I/F and the instrument entry sets no sky
residual.
Those real frames' sky scatters around 0 with a sigma of 1.9e-4 I/F, and under
``instrument_defaults`` about 28% of the pixels of a disc scene a third of the
frame across sit below 0, down to about -0.0006, as on the real frames. The
chain's DN ceiling applies before the calibration inverse, so a
``coiss_calib_nac`` frame tops out at about 2.2 I/F at the reference exposure.

**Calibration residual.** CISSCAL subtracts per-pixel models from integer DN, and their
mismatch leaves a pattern the raw frame doesn't carry (see :ref:`Instruments
<sim-instruments>` for the two keys). The residual is measured as the CALIB-minus-raw
difference over the sky of 12-bit full frames, with each line's level removed, in
electrons. Its column-to-column part is the standard deviation, over columns 8 to 1015,
of the clipped column means about their 31-column running median. On the NAC it has a median of 0.93 e- over
93 frames of 0.01 to 26 s, with a 16th to 84th percentile range of 0.73 to 1.73 e-. On
the WAC it is 0.99 e- over 66 frames of 5 ms to 26 s. On the NAC, binned by exposure, the
medians lie between 0.8 and 1.4 e- up to 30 s. Binned by gain state, they lie between
0.77 and 0.97 e-. On frames of 120 to 1200 s the median reaches 1.6 e-. The pattern
changes from frame to frame: the median correlation between two frames' patterns is 0.49
on the NAC and 0.78 on the WAC. On 15 NAC CALIB frames of 0.05 s, the CALIB product's own
column pattern, measured the same way, is 0.74 to 2.2 e-.

The difference's larger column features belong to the raw frame. The NAC raw frame's
first 8 columns read 77 to 223 e- below the rest, and its last column reads 88 e- above.
The WAC raw frame's first and last columns read 97 and 91 e- above the rest. CISSCAL
evens these columns out. Over all 1024 columns these edge columns make the standard
deviation of the NAC's column means 15.6 e- at every exposure up to 30 s. On the NAC the
difference also carries a smooth column profile of 3.6 e- rms that mirrors the raw
frame's own profile (correlation -0.89): it is the raw frame's profile, which CISSCAL
removes. In the CALIB product itself, the NAC's columns 0, 1, and 1023 sit 23, 45, and
21 e- below their neighbors, and the WAC's columns 0 and 1023 sit 28 and 23 e- below
theirs.

On 30 NAC sky frames at gain state 2, the difference's per-pixel scatter, estimated from
the differences of horizontally adjacent pixels, is 1.0 e- as a median absolute
deviation and 1.2 e- as a clipped standard deviation. Estimated the same way, the
calibrated sky's noise exceeds the raw frame's by 0.01 to 0.06 DN-equivalent (clipped
standard deviations, medians of 0.63 and 0.61 DN). On 2 long WAC exposures the per-pixel
scatter measures 30 e-. On 64 px sky tiles of 10 NAC CALIB frames, 1.3 to 2.1% of the
power lies at zero vertical frequency, and the lowest of 16 radial frequency bins holds
0.19 of the power.

.. The per-pixel term is measured again on both cameras in #1821.

**Downlink table.** The two cameras share the 12-to-8-bit downlink table the
``sqrt_lut`` quantization decodes through (see :ref:`sim-detector-stage`). Each
raw entry sets it, ``table_12_to_8``, as its default, and the calibrated entries
inherit it. It was measured from the 26 TABLE frames of the CALIB cohort. The
calibrated DN-equivalent step between consecutive raw codes is an integer that
grows by one about every ten codes: 3 DN near code 10, 5 near 25, 8 near 55, 13
near 100, and 24 near 200. Code ``c`` decodes to ``round(2 * c + 0.055 *
c**2)`` DN (``codes`` 256, ``linear_dn`` 2, ``quadratic_dn`` 0.055,
``whole_dn`` true), which reproduces those steps and tops out at 4086 DN at
code 255. Near a dark sky the step is 3 to 4 DN, against 1 DN in a 12-bit
frame, so a TABLE frame's calibrated sky is several times noisier than a 12-bit
frame's.

**Dark-sky ceiling.** The realism match compares sky noise only on patches that
lie on dark sky (see :ref:`sim-realism-match`). On a CALIB frame or its matched
frame, a patch lies on dark sky when its mean is at most 2.5e-3 I/F above the
calibrated sky residual. Both calibrated entries set ``dark_sky_ceiling_if`` to
this value. It was chosen from the levels of the darkest quarter of the uniform
patches in the CALIB cohort and in its matched frames. The levels below are all
in I/F above the residual.

On the NAC, real dark sky on 12-bit frames lies from -9.4e-4 to 6.9e-4. The
TABLE frames' skies sit higher, up to 2.18e-3. The highest is a frame whose whole
sky lies between 2.12e-3 and 2.18e-3. Ring and body material lies at 1.26e-2 and
above. The real patch levels leave one empty interval, from 2.34e-3 to 2.78e-3,
and the ceiling sits in it. The matched frames separate cleanly: their sky lies
at most 2.8e-5 above the residual, and their body patches start at 9.7e-3. Any
ceiling from 6e-4 to 2.5e-3 compares the same 26 NAC 12-bit frames. On the WAC,
real dark sky reaches 6.5e-5, and the next patches up lie at 4.88e-3, so the same
ceiling falls inside that gap.

The ceiling tests only a patch's level. On the NAC, sky brightened by scattered
light spans 5.4e-4 to 7.7e-3 I/F. The light comes from glow in the Encke and
Keeler gaps, glare from nearby rings, glow beside a limb, and the halos around
bright moons. Where such sky lies below the ceiling, it counts as dark sky, so a
few frames' brightened sky is compared with the matched frames' dark sky. Where
it lies above the ceiling, it drops out. On the WAC frame of Rhea, the darkest
patches are the halo sky around the moon, at 4.88e-3 and above, so that frame
drops out.

Two TABLE skies below the ceiling are nearly flat, with sky sigmas of 2.3e-5 and
4.4e-6 I/F. Their matched frames' sky sigmas come out about 5 and 3 times as
large. The TABLE frames' sky noise remains an open question, and these two frames
are part of it. The comparison leaves the TABLE frames' sky level out: it comes only
from patches that survive the uniformity test, and on a TABLE frame those are
content-bright fields carrying scattered light that the matched frames do not draw.

.. The TABLE sky noise is tracked in issue 977.

**Shutter offset.** The shutter blades travel along the lines, so each pixel's exposure
falls short of the commanded one by an offset that depends on its sample. CISSCAL's
``cassimg__dividebyexpot.pro`` divides each pixel by the exposure less the sample's
value in a shutter-offset file and less a constant, 2.75 ms on the NAC and 2.67 ms on
the WAC, which it writes into the CALIB label as ``EXPOSURE_OFFSET``. The files are in
the ``calib/offset`` directory of COISS_0011, one per camera and optics temperature:
VICAR images of one line of 1,024 samples in VAX single precision, in milliseconds.
Each raw entry's ``detector.shutter_offset_sec`` is a cubic in ``sample / 1023`` fitted
to the sum of the constant and the file CISSCAL reads at optics temperatures from -5 to
+25 C, ``nacfm_so_p5.img`` or ``wacfm_so_p5.img``. All but 162 of the 294,280 NAC
frames and 57 of the 113,019 WAC frames in COISS_2999 read that file. The cubic fits
the sum to within 0.002 ms.

.. list-table:: The shutter offset across the frame
   :header-rows: 1
   :widths: 16 28 28 28

   * - Camera
     - Sample 0
     - Lowest
     - Mean
   * - NAC
     - 2.89 ms
     - 2.56 ms, at sample 1023
     - 2.69 ms
   * - WAC
     - 2.14 ms
     - 2.03 ms, near sample 866
     - 2.07 ms

The offset varies by 0.33 ms across the NAC, 12% of its mean, so at the camera's
shortest exposure of 5 ms the open time runs from 2.11 to 2.44 ms across the frame. The
WAC's 0.10 ms spread moves its 5 ms open time by 3.6%. Each column therefore takes its
own offset, and a calibrated frame divides each column by its own open time, as CISSCAL
does. A scene whose exposure does not exceed the largest offset on its frame is
refused. Both entries leave ``shutter_shading`` out of their offered modes and state
why. That mode ramps the light from the first line to the last at every exposure, and
this shutter's offset runs along the lines and matters only at short exposures.

The star zero points are measured on the exposure less the full offset at each
star's sample, read from the cubic above. The filter throughputs were measured by
dividing by the exposure less the label's constant alone. On the WAC that leaves out
the file's -0.53 to -0.64 ms, which changes a rate measured at 50 ms by 1.3% and at
0.5 s by 0.1%. On the NAC the file's mean, -0.06 ms, changes it by a tenth as much.

W1487193390 (WAC, CL1+CL2, 5 ms) reads 1,450 raw DN per unit calibrated I/F on its
bright pixels, from its raw frame decoded through CISSCAL's 8-to-12-bit table and
its CALIB product. Its simulated twin at the frame's exposure reads 1,416 at the
center of the frame and 1,396 to 1,429 across the lit columns. Without the shutter
offset it read 2,411.

**Readout dark and cosmic rays.** The raw dark sky rises linearly from the
first line to the last at every exposure, by 55 e- on the NAC and 33 e- on the
WAC. Each entry's ``readout_dark`` shape default catalogs that rise as the
amplitude a native pixel of the last line collects. The cosmic-ray terms, fitted
in closed loop to the NAC's 12-bit dark-sky frames and shared by the WAC, are a
rate of 2.0e-5 events per pixel per second, a 6 s readout dwell, a 1,000 e-
deposit scale, and 0.6 native pixels of diffusion; the simulator report's
artifact-rate table gives the fit's evidence.

**Hot pixels.** The raw cameras' hot-pixel values are fitted on raw 12-bit
full-frame dark frames, taken with the shutter disabled, at exposures of 0, 10, 32,
100, 320, 560, and 1200 s. Each exposure has five to seven frames, and their median
removes the cosmic rays. The NAC has four such series: COISS_2019 (January 2006),
COISS_2041 (January 2008), COISS_2069 (July 2011), and COISS_2114 (June 2017). The
WAC has the first two. The frames are converted to electrons at 30 e-/DN on the NAC
and 28 e-/DN on the WAC.

* A hot pixel's charge grows in proportion to the exposure from 10 to 1200 s, to
  within 3%. A frame of zero exposure still holds the charge the hot pixel collects
  in 0.09 s on the NAC and in 0.10 s on the WAC, which is ``readout_sec``.
* The rates follow a power law with an upper cutoff. Each pixel's rate is read from
  the shortest exposure that holds it well above the noise. In the 2008 series,
  1.0% of the NAC's pixels are hotter than 1 e-/s, and the number hotter than a
  given rate falls as that rate to the power -0.94, up to 1,100 e-/s, above which
  there are none. On the WAC the figures are 0.72%, -0.98, and 1,260 e-/s. The fit
  follows the real counts to within 15% up to 100 or 200 e-/s, and to within 45%
  above that, where a frame holds 30 such pixels or fewer.
* The table gives the number of NAC pixels in a full frame holding at least 75 e-,
  the real 2008 count against the fitted power law:

  ============  ======  ==========
  Exposure (s)  Real    Power law
  ============  ======  ==========
  0.01          7       6
  0.1           17      24
  1             190     182
  3             551     509
  10            1,811   1,579
  30            4,391   4,435
  60            7,709   8,511
  ============  ======  ==========

* The population grows over the mission at about the same slope. On the NAC,
  0.76% of the pixels are hotter than 1 e-/s in 2006, 1.8% in 2011, and 2.3% in
  2017, and the cutoff rises to between 2,000 and 5,000 e-/s. The published 0.15%
  of pixels in 2004 and about 0.28% by 2008 match the dark frames' count of pixels
  hotter than about 4 e-/s.
* The rows read after a hot pixel carry a flat streak, out to 1,000 rows from it.
  Each charge packet that passes through the hot pixel picks up the charge the
  hot pixel collects in 0.0146 s on the NAC and in 0.0142 s on the WAC, at every
  exposure, which is ``streak_sec``. The rows read before a hot pixel carry
  nothing. The camera timing model of the ISS ground calibration report reads the
  CCD at 69 to 79 lines per second in full-frame mode, 0.0126 to 0.0145 s per
  line, which matches. The same model slows the readout to the telemetry rate once
  the camera's 336-line buffer fills, which would lengthen the streak on rows far
  below a hot pixel, but the dark frames show no such step.
* A binned row is given ``binning`` times a native row's streak. No dark frame
  settles that factor: summed-mode darks give 0.027 +- 0.012 s per binned row after
  a hot pixel, against 0.018 s before it. The timing model's summed-mode line rate,
  88 to 96 lines per second, would give about 0.011 s.
* The first three rows after a hot pixel also carry a short trail that grows about
  as the square root of the hot pixel's charge: 2.5% of the charge on the first
  row at 1,000 e-, and 0.4% at 70,000 e-. The simulator leaves it out.

.. _coiss-calibrated-hot-pixels:

**Calibrated hot pixels.** A calibrated product carries its raw camera's hot-pixel
map positions, with a population of its own. CISSCAL's dark subtraction removes the
raw camera's hot pixels: where the nearest dark series has a pixel hotter than
20 e-/s, a calibrated frame holds less than the frame around it, by 0.2 to 1.3
times the raw charge. What a calibrated frame keeps are spikes that recur at one
position and grow only weakly with the exposure. Frames of 0.08 to 0.2 s show them at
2,000 to 9,000 e-, more than any raw hot pixel collects in that time.

* The calibrated population is fitted to the isolated stationary spikes of the
  58-frame NAC cohort: 202 spikes at 70 positions, a mean fraction of 3.3e-6 of each
  frame's pixels. The realism match counts a spike only where no other spike of its
  frame lies within 6 px. Two frames 14 days apart, N1487595731 (0.18 s) and
  N1488823805 (1.2 s), share 192 positions at about the same charge, all in one
  square of rows and columns 512 to 767. Each of their spikes has a nearest neighbor
  at 1.0, 2.0, 2.2, or 4.0 px or closer (50th, 90th, 95th, and 99th percentile),
  which is how scene texture looks, where a hot pixel stands alone, so the isolation
  test leaves them out. Between 4 and 12 px the count moves only from 3.4e-6 to
  3.2e-6. The most that any two frames share is 26 of the 70 positions. The spread
  is 1.4e-6: the frames' fraction recomputed on 300 random subsets that leave out 12
  of the 58 frames, with the standard deviation of those results scaled by the
  delete-d jackknife factor.
* A spike's charge is the excess over the 3x3 median of its neighbors in the raw
  frame, in electrons. At the 43 positions seen over a range of at least 3 in
  exposure, the slope of log charge against log exposure has a median of 0.59 (16th
  to 84th percentile 0.06 to 0.86), so the charge is neither fixed nor in
  proportion to the exposure. A pooled charge of a * (exposure + t0) leaves a
  scatter of a factor of 3.5 for any t0 of 12 s or more, and a larger one below that.
* The law is that charge with ``rate_e_per_sec`` 20 and ``readout_sec`` 12: a
  pixel of unit amplitude collects 240 e- in a frame of no exposure and 20 e-
  more for each second. Each position's amplitude, its charge over the exposure
  plus 12 s, has the 0, 10, 25, 50, 75, 90, and 100 percentiles 13.6, 17, 21, 36,
  66, 138, and 371 e-/s. Above 20 e-/s the number above an amplitude falls as one
  over it (a maximum-likelihood index of 1.02), so the amplitude index is 1.0 and
  ``amplitude_max`` is 18.5, which is 371 e-/s over the 20 e-/s unit.
* ``pixel_fraction`` is fitted on the realism match's isolated stationary
  fraction. At 8.0e-6 the matched frames show 1.6e-6, and at 1.7e-5 they show
  2.7e-6, inside the real spread around 3.3e-6, so the fraction is 1.7e-5. The
  NAC's map holds 15 such pixels in a full frame, and the matched frames' spike
  thresholds flag about one in six of them.
* The WAC cohort has four frames and one isolated stationary pixel, seen in two of
  them: 2,314 e- at 1.8 s and 2,285 e- at 0.025 s, a mean fraction of 4.8e-7. One pixel
  is too few to fit a fraction on, so the WAC takes the NAC's law, whose amplitude puts
  that pixel at about 9 to 10 times the 20 e-/s unit, and scales the NAC's fraction.
  The NAC's map fraction of 1.7e-5 shows as 2.7e-6 on the matched frames, a detection
  share of about 0.16, so the WAC's real 4.8e-7 gives a fraction of 3.0e-6. The
  scaling does not look at the WAC's random map, which at this fraction may not
  contain a stationary pixel of that amplitude. The real fraction is uncertain by a
  factor of several.
* The residual pixels' streaks are not measured, so the calibrated population has
  none.

**PSF kernels.** ``coiss_nac`` is a Gaussian core of sigma 0.754 pixels with a
power-law wing that holds 70.5% of the light:
``{sigma_v: 0.754, sigma_u: 0.754, w: 0.705, wing: {form: power_law, index: 2.67,
r_inner: 0.43, r_outer: 18.5}}``. The wing is flat inside 0.43 pixels, falls as
r\ :sup:`-2.67` out to 18.5 pixels, and is zero beyond. All five values were fitted
together to the stacked profile of real stars described below. That stack held one more
star, which the program leaves out because its fitted center lies at the center search's
bound. The fit to the stack of the 299 stars that remain gives sigma 0.764, w 0.720, index
2.66, r_inner 0.41, and r_outer 18.4, each within the formal errors of the entry.

The narrow angle wing has been measured on real stars by
``util/star_photometry/cassini_iss_star_psf.py``: 299 isolated, unsaturated, and
unsmeared stars on 71 full-resolution ``CL1+CL2`` sky frames of the Saturn tour, in
raw DN. A star is left out when a catalog neighbor within 24 pixels is less than 6
magnitudes fainter than it, or one within 46 pixels, the outer edge of its sky annulus,
is less than 1 magnitude fainter. It is also left out when it is smeared by 0.5 pixels
or more, when its brightest pixel, less the sky, reaches 60% of the signal available
before saturation, or when its flux signal-to-noise ratio within 8 pixels is below 100.
A star within 68 pixels of the frame's edge is left out. The frame measurement lists
only stars at least 22 pixels from the edge. The margin keeps the frame's border from
hiding a neighbor that the catalog search returns. Each star's center is fitted anew.
Pixels beyond 4 pixels from the center that stand 5 noise sigmas out of their 1 pixel
ring are taken as cosmic-ray hits, hot pixels, or a fainter neighbor's light. Each is
replaced by the ring's level, along with its four neighbors. The kernel is drawn at the
same center and measured by the same code, so the comparison is like for like. The real
stars hold more light outside 4 pixels than the kernel fitted to the image-library cohort's
encircled-energy radii (the cohort-fitted kernel) does:

.. list-table::
   :header-rows: 1

   * - Measure
     - Real stars
     - Cohort-fitted kernel
   * - Light within 8 px over light within 4 px
     - 1.051 +- 0.001
     - 1.030
   * - Light within 24 px over light within 4 px
     - 1.092 +- 0.006
     - 1.044
   * - Wing power-law index, 4 to 16 px
     - 2.49 +- 0.08
     - 3.43
   * - Mean pixel at 6 to 8 px over light within 4 px
     - 2.15e-4 +- 0.06e-4
     - 1.11e-4

The uncertainties are the scatter of bootstrap resamples of whole frames. In
``util/star_photometry/cassini_nac_psf/``, beside the summary and a plot, every frame
is listed with the reason it was left out. Every star on an accepted frame that was
used is listed with its reason, and so is every star measured at a signal-to-noise
ratio of 30 or more that has no blend, no body or ring conflict, and no smear, lies on
data, is not saturated, and has both raw and calibrated photometry. Against the stacked profile, the entry's kernel gives a chi-square of 3.9 per
point. The best kernel with a Moffat wing, ``{sigma 0.75, w 0.70, r0 0.31, n 2.68}``,
gives 4.3: it falls too slowly beyond 16 pixels. The cohort-fitted kernel,
``{sigma 0.70, w 0.12}`` with a Moffat wing of ``r0 3.0`` and ``n 4.0``, gives 254. The
real stars' rings fall to zero beyond about 18 pixels, where a wing that ran on to the
32 pixel window would still be measured, so the fitted outer radius comes from the
stars. Fitted with the core and the outer radius, the index is
2.67, while the slope of the stacked rings alone from 4 to 16 pixels is 2.49.

**Registration error in the tuned wing.** The realism match centers each real star at
its predicted place shifted by the frame's pointing offset, a correction relative to the
SPICE kernels furnished when the image was navigated. An error in that offset widens the
real profile. Measured about their own centers, the 299 stars give
encircled-energy radii of 0.72 and 1.56 pixels at 50% and 80% through the realism
match's estimator, against the cohort's 0.91 and 1.79 on other frames. Moving the
kernel's centers by a Gaussian error of 0.5 pixels on each axis raises its 80% radius
by 0.21 pixels; an error of 1.0 pixel, the image library's usual stated offset
uncertainty, raises it by 0.61 pixels. The cohort's 80% radius lies 0.23 pixels above
that of these stars, about what a 0.5 pixel error adds. That is the observed difference
between two samples measured on different frames. It also reflects every other way the
samples differ, so it does not bound or estimate the cohort's registration error. The
measured wing is taken about each star's own fitted center, not the place the pointing
fix gives, so the pointing error does not widen it. The fitted center is itself an
estimate from noisy pixels. The wing is stronger than the cohort-fitted kernel's wing, which is
too weak beyond 4 pixels.

``coiss_wac`` is ``{sigma_v: 0.882, sigma_u: 0.882, w: 0.602, wing: {form: moffat, r0: 1.211,
n: 3.998}}``. The same program (``fit --camera WAC --min-snr 60``) fits the stacked
profile of 417 stars on 205 full-resolution ``CL1+CL2`` sky frames to ``{sigma 0.880,
w 0.605, r0 1.216, n 4.011}``, and the entry lies within its formal errors of 0.038, 0.077,
0.136, and 0.094. The fit's chi-square is 10.1 per point, and the entry's is 10.14. The
kernel fitted to the first 120 of these stars, ``{sigma 0.842, w 0.563, r0 1.369,
n 4.196}``, gives 16.6 on the 417. Measured about their own centers, the stars give encircled-energy radii of
1.042 +- 0.005 and 1.835 pixels at 50% and 80%, and the kernel 1.014 and 1.806. The stars
at the camera's own cut, a signal-to-noise ratio of 200 or more (270 stars on 188 frames),
fit to ``{sigma 0.883, w 0.606, r0 1.206, n 4.009}``. The stars hold 1.0389 +- 0.0004
times as much light within 8 pixels as within 4 pixels, and the kernel 1.0400.

The wing form is the one that follows the stars. A power-law wing, flat inside
``r_inner`` and falling as r^-index out to ``r_outer``, was fitted to the same stack from
eight starting kernels. Each start ends on the bounds of the fit, at ``w`` 0.9 and an
``r_outer`` of 32 pixels, with ``sigma`` 1.11, index 3.71, and ``r_inner`` 1.09. Its
chi-square is 11.78 per point, against 10.12 for the Moffat wing. The stars do not
constrain its ``r_outer`` (the fit's error is 49 pixels). The power law therefore does not describe
these stars better than the Moffat wing. The slope of the stacked rings alone from 4 to
16 pixels is 3.59 +- 0.06, where the Moffat wing falls as r^-3.90 over the whole profile.

The same two wing forms were fitted to the stars of each wide angle filter that has its own
fit. The power law gives the lower chi-square per point at 9 of the 13 filters and the
higher at 4: ``CL1+BL1``, ``CL1+CL2``, ``IR3+CL2``, and ``CL1+VIO``. Of the 9, ``IR2+IR1``
shows the largest difference, 60.46 per point for the Moffat wing against 12.51. At the
other 8 the two forms are within 0.5 per point of each other, except at ``IR2+CL2``, where
they are 1.3 apart. Every wide angle filter
uses the Moffat wing, because the wing form is chosen from the camera's clear-filter
stars, where the power law has no interior best fit (``w`` and ``r_outer`` sit on their
bounds) and the Moffat wing scores 10.12 per point against 11.78 on 417 stars. The
``CL1+CL2`` row is the 417 star fit; the other rows are the fits of the filter table
below.

.. list-table::
   :header-rows: 1

   * - Filter
     - Stars
     - Chi-square per point, Moffat wing
     - Chi-square per point, power-law wing
   * - ``CL1+BL1``
     - 64
     - 1.25
     - 10.51
   * - ``CL1+GRN``
     - 78
     - 1.92
     - 1.83
   * - ``CL1+CL2``
     - 417
     - 10.12
     - 11.78
   * - ``CL1+RED``
     - 78
     - 1.31
     - 1.19
   * - ``CL1+HAL``
     - 153
     - 2.21
     - 1.97
   * - ``MT2+CL2``
     - 78
     - 3.65
     - 3.43
   * - ``CL1+IR1``
     - 63
     - 1.85
     - 1.39
   * - ``CB2+CL2``
     - 150
     - 2.66
     - 2.57
   * - ``IR2+IR1``
     - 160
     - 60.46
     - 12.51
   * - ``IR2+CL2``
     - 196
     - 6.21
     - 4.94
   * - ``MT3+CL2``
     - 72
     - 2.18
     - 1.89
   * - ``IR3+CL2``
     - 71
     - 1.08
     - 1.67
   * - ``CL1+VIO``
     - 64
     - 11.32
     - 25.13

The wide angle wing has been measured by the same program, run with
``--camera WAC``, on 270 stars on 188 of the 344 full-resolution ``CL1+CL2`` sky
frames of the Saturn tour. The wide angle camera's star cuts were chosen on its own
stars. The 10,241 stars that pass the other rules at a signal-to-noise ratio of 30 or
more were stacked in classes of each quantity:

* The median star has 94 catalog stars within 46 pixels. With a margin of 2 magnitudes within 24 pixels, the ring at 4 to 5 pixels falls from
  720e-6 at a signal-to-noise ratio of 200 to 400 to 640e-6 at 400 to 800: a faint
  star's neighbor can stay under the replacement threshold. With a margin of 4
  magnitudes both give 678e-6, so a neighbor within 24 pixels must be at least 4
  magnitudes fainter.
* At a signal-to-noise ratio of 100 to 200 that ring lies 6 sigma above its value at
  200 to 400, so a star needs a ratio of 200.
* Stars whose brightest pixel reaches 60% to 75% of saturation stack within 2.5 sigma
  of the fainter ones from 4 to 24 pixels, and those at 75% to 90% lie 8 sigma lower at
  8 to 10 pixels, so the limit is 75% of saturation.
* With those cuts, stars whose brightest neighbor at 24 to 46 pixels is brighter than
  themselves stack below zero beyond 10 pixels, those at 1 to 2 magnitudes fainter
  beyond 20 pixels, and those at 2 to 3 magnitudes at -9e-6 +- 1e-6 at 24 to 32 pixels.
  The 77 stars at 0 to 1 magnitudes stack above zero. Stars at 3 magnitudes or more
  stack above zero at every ring, so a neighbor at 24 to 46 pixels must be at least 3
  magnitudes fainter.
* The smear limit is 0.5 pixels, and the edge margin is 68 pixels: the 22 pixel border
  of the frame measurement plus the 46 pixel isolation radius.

The replacement threshold of 5 noise sigmas holds on these frames as well: beyond 4
pixels, 0.8% to 2.7% of the pixels stand more than 5 sigmas above their ring, the faint
stars of the crowded field among them, and 2 to 64 pixels in a million stand that far
below it.

.. list-table::
   :header-rows: 1

   * - Measure
     - Real stars
     - Cohort-tuned ``coiss_wac`` kernel
     - Best kernel of the same form
   * - Light within 8 px over light within 4 px
     - 1.0384 +- 0.0004
     - 1.031
     - 1.040
   * - Light within 24 px over light within 4 px
     - 1.054 +- 0.001
     - 1.045
     - 1.052
   * - Wing power-law index, 4 to 16 px
     - 3.59 +- 0.06
     - 3.48
     - 3.91
   * - Mean pixel at 6 to 8 px over light within 4 px
     - 1.07e-4 +- 0.01e-4
     - 1.11e-4
     - 1.21e-4
   * - Mean pixel at 2 to 3 px over light within 4 px
     - 7.69e-3 +- 0.07e-3
     - 10.95e-3
     - 7.87e-3
   * - Chi-square per point against the stars
     -
     - 380
     - 11.2

The cohort-tuned ``coiss_wac`` kernel's core was too broad: it held less light within 1 pixel than the
stars (0.323 against 0.412), puts 42% more light than the stars do at 2 to 3 pixels, and 19% to 30% less at 4 to 6 pixels. From 6 to 16 pixels its rings
lie within 4% to 18% of the stars', and beyond 16 pixels they fall below them. The best
kernel of the simulator's form is ``{sigma 0.88, w 0.61, r0 1.21, n 4.01}``, with
formal errors of 0.04, 0.08, 0.14, and 0.10. It matches the core, but it falls faster
than the stars beyond 7 pixels: at 7 pixels it is 12% too bright (9 sigma), and at 14
pixels 28% too faint (5 sigma). The stars' rings beyond 16 pixels move by up to
2.3e-6 when the outer neighbor margin goes from 2 to 3 magnitudes; those from 4 to 10
pixels move by less than 3%, and those from 10 to 16 pixels by 8% to 12%. In
``util/star_photometry/cassini_wac_psf/`` the frames and stars are listed with their
reasons in the same way, beside the summary and the plot. The table of stars lists the
same ones: those used, and those measured at a signal-to-noise ratio of 30 or more that
meet the clean-star rule given for the NAC. Measured about their
own centers, the stars give encircled-energy radii of 1.03 and 1.80 pixels at 50% and
80% through the realism match's estimator, against 1.15 and 1.93 for the
cohort-tuned kernel. The best kernel of the simulator's form on those stars lies close to the
kernel above, which fits the stars at a signal-to-noise ratio of 60 or more.

Both raw entries state a kernel truncation window (``psf.truncation_px``) of 32
detector pixels rather than the generic 16, because the documented wings run
further out, and the calibrated entries inherit it.

**PSF per filter.** A star is not the same width through every filter, and the two
cameras differ in how. A scene that sets ``detector.filter`` and turns on the ``optics``
group gets the kernel of that filter from ``filter_psf_kernel``
(``spindoctor.sim.instruments.passbands``). A scene that leaves the filter out gets the
camera's kernel, which is the kernel of ``CL1+CL2``, and a scene's own ``optics.psf``
gives the kernel whatever the filter. The navigator's ``star_psf_sigma`` does not change
with the filter.

The camera's ``psf`` block holds a kernel for each filter combination measured
(``filter_kernels``) and, for the narrow angle camera, a width law (``filter_law``) for
every other combination. The measurements are made by
``util/star_photometry/cassini_iss_star_psf.py`` with ``--filter``, on real stars through
the filter: the same cuts, hit replacement, and kernel fit as the clear measurement. A star
through a filter is fainter, so the cut on the flux signal-to-noise ratio is 30 on the
narrow angle camera and 60 on the wide angle camera, and the clear combination is measured
at the same cut as the filters it is compared with, because a lower cut raises EE50
(0.723 px at a ratio of 100 or more on 299 stars, 0.773 px at 30 or more on 164 stars). Each
value in ``coiss.yaml`` carries its stars, frames, errors, and method in the comment above it.

*Narrow angle.* The stars' ring 6 to 8 pixels from the center holds 2.3e-4 of the light
through ``CL1+CL2``, and 2.35e-4 +- 0.5e-4, 1.8e-4 +- 0.9e-4, and 2.4e-4 +- 0.6e-4
through ``CL1+GRN``, ``CL1+IR1``, and ``CL1+IR3``. The light within 8 pixels over the
light within 4 pixels is 1.046 to 1.058 through all of them. Only the core changes, so a
filter's kernel is the clear kernel with its sigmas and the wing's inner radius multiplied
by a scale ``s``. Five combinations were measured, and ``s`` is the factor that reproduces
the combination's EE50 as the clear combination's ratio does, which cancels the bias of the
cut. Every other combination takes the width law

.. math::

   s^2 = (1 - f) + f \left(\frac{\lambda}{\lambda_0}\right)^2

where ``f`` is ``diffraction_fraction``, ``lambda`` is the effective wavelength of the
combination's solar-weighted passband (``Passband.effective_wavelength_nm``), and
``lambda_0`` is the same for ``CL1+CL2``, 651.06 nm. The fit to the five measured scales
gives ``f = 0.73 +- 0.07`` at a chi-square of 12 for 4 degrees of freedom. A core that does
not change with wavelength (``f = 0``) gives 119 for 5, and a core proportional to the
wavelength (``f = 1``) gives 27 for 5. Leaving out each measured combination in turn,
the law misses its ``s`` by 0.03 to 0.14, which is 3% to 10% of its EE50, or 0.02 to 0.07
pixels. It under-predicts ``BL1+CL2`` and ``CL1+IR3``, the two ends.

.. list-table::
   :header-rows: 1

   * - Combination
     - Effective wavelength (nm)
     - Scale ``s``
     - Basis
   * - ``UV1+CL2``
     - 266
     - 0.626
     - law, about 0.12 px of EE50 (no star on any sky frame)
   * - ``UV2+CL2``
     - 306
     - 0.657
     - law, about 0.12 px (no star)
   * - ``UV2+UV3``
     - 318
     - 0.666
     - law, about 0.12 px
   * - ``CL1+UV3``
     - 343
     - 0.688
     - law, about 0.12 px; 10 stars measure 0.859 +- 0.081
   * - ``CL1+BL2``
     - 441
     - 0.778
     - law, about 0.07 px (no star)
   * - ``BL1+CL2``
     - 455
     - 0.901
     - measured, 280 stars on 37 frames, 0.900 +- 0.043
   * - ``BL1+GRN``
     - 497
     - 0.834
     - law, about 0.07 px (a crossed pair with a 6 nm span)
   * - ``CL1+GRN``
     - 569
     - 0.824
     - measured, 39 stars on 20 frames, 0.824 +- 0.055
   * - ``RED+GRN``
     - 601
     - 0.944
     - law, about 0.07 px
   * - ``CL1+MT1``, ``CL1+CB1``
     - 619
     - 0.964, 0.965
     - law, about 0.07 px
   * - ``RED+CL2``
     - 649
     - 1.078
     - measured, 58 stars on 19 frames, 1.078 +- 0.043
   * - ``CL1+CL2``
     - 651
     - 1
     - the kernel itself
   * - ``HAL+CL2``
     - 656
     - 1.005
     - law, about 0.07 px
   * - ``RED+IR1``
     - 702
     - 1.057
     - law, about 0.07 px
   * - ``CL1+MT2``
     - 727
     - 1.087
     - law, about 0.07 px
   * - ``CL1+IR1``
     - 750
     - 1.142
     - measured, 16 stars on 11 frames, 1.142 +- 0.092
   * - ``CL1+CB2``
     - 750
     - 1.114
     - law, about 0.07 px
   * - ``IR2+IR1``
     - 827
     - 1.204
     - law, about 0.07 px
   * - ``IR2+CL2``
     - 861
     - 1.244
     - law, about 0.07 px; 7 stars measure 1.155 +- 0.071
   * - ``CL1+MT3``
     - 889
     - 1.277
     - law, about 0.07 px
   * - ``IR2+IR3``
     - 902
     - 1.292
     - law, about 0.07 px
   * - ``CL1+IR3``
     - 928
     - 1.349
     - measured, 241 stars on 81 frames, 1.349 +- 0.032
   * - ``CL1+CB3``
     - 938
     - 1.336
     - law, about 0.07 px
   * - ``IR4+IR3``
     - 996
     - 1.407
     - law, about 0.07 px
   * - ``IR4+CL2``
     - 1002
     - 1.414
     - law, about 0.07 px; 7 stars measure 1.334 +- 0.145

The polarizer combinations take the law at the effective wavelength of their own
passbands. Eleven of them pass only leakage: the polarizers P0, P60, and P120 with
``CB3``, ``IR3``, and ``MT3``, and ``IRP0`` with ``BL2`` and ``UV3``. CISSCAL tabulates
the visible polarizers only to 800 nm, so these pairs have no band, and the 646 nm
that ``P60+CB3`` averages (``CL1+CB3`` averages 938 nm) is the middle of the tabulated
range. A combination is a blocked pair when its peak transmission is under 3e-4 of the
clear combination's peak. Every other narrow angle pair passes at least 0.08 of that peak, and
the faintest wide angle pair passes 1.0e-3. A blocked pair takes the clear kernel, since
no wavelength fits it, and its throughput and star limit already show the blocking.

*Wide angle.* The camera's width does not follow the wavelength. The stars' EE50 is 0.52
px through ``CL1+GRN`` (568 nm), 0.65 px through ``CL1+RED`` (647 nm), 0.56 px through
``CL1+HAL`` (656 nm), 0.91 px through ``CL1+BL1`` (463 nm), and 1.85 px through
``IR2+IR1``, and the 6 to 8 pixel ring moves by a factor of 3 between ``GRN`` and ``BL1``.
Predicting each measured filter from the others, linearly in wavelength between its two
neighbors or with a monotone cubic through all the others, missed by 2.5 to 150 times
the measurement's spread for 9 of the 12 interior filters, and by 3 times or less for the
other three.
Each filter therefore takes its own measured kernel, and no kernel is interpolated.

.. list-table::
   :header-rows: 1

   * - Combination
     - Effective wavelength (nm)
     - Stars, frames
     - EE50 (px)
     - sigma, w, r0, n
     - Basis
   * - ``CL1+VIO``
     - 420
     - 64, 29
     - 0.991 +- 0.015
     - 0.473, 0.612, 2.563, 6.091
     - fit, chi-square 11.3
   * - ``CL1+BL1``
     - 463
     - 64, 30
     - 0.910 +- 0.023
     - 0.469, 0.521, 2.591, 5.108
     - fit
   * - ``CL1+GRN``
     - 568
     - 78, 29
     - 0.515 +- 0.007
     - 0.491, 0.670, 0.200, 2.994
     - fit, r0 at its lower limit
   * - ``CL1+CL2``
     - 634
     - 417, 205
     - 1.042 +- 0.005
     - 0.880, 0.605, 1.216, 4.011
     - fit; the camera's kernel lies within its formal errors
   * - ``CL1+RED``
     - 647
     - 78, 34
     - 0.653 +- 0.005
     - 0.709, 0.570, 0.316, 3.078
     - fit
   * - ``CL1+HAL``
     - 656
     - 153, 88
     - 0.563 +- 0.003
     - 0.664, 0.742, 0.200, 2.981
     - fit, r0 at its lower limit
   * - ``MT2+CL2``
     - 729
     - 78, 44
     - 0.661 +- 0.010
     - 0.777, 0.620, 0.200, 2.880
     - fit, r0 at its lower limit
   * - ``CL1+IR1``
     - 740
     - 63, 41
     - 0.777 +- 0.008
     - 0.917, 0.616, 0.394, 3.159
     - fit
   * - ``CB2+CL2``
     - 752
     - 150, 78
     - 0.650 +- 0.007
     - 0.722, 0.634, 0.246, 2.923
     - fit
   * - ``IR2+IR1``
     - 826
     - 160, 83
     - 1.854 +- 0.015
     - 1.500, 0.103, 3.934, 4.322
     - poor fit, chi-square 60
   * - ``IR2+CL2``
     - 852
     - 196, 125
     - 0.780 +- 0.004
     - 0.927, 0.626, 0.366, 3.099
     - fit, chi-square 6.2
   * - ``MT3+CL2``
     - 890
     - 72, 43
     - 0.865 +- 0.022
     - 0.958, 0.593, 0.404, 3.116
     - fit
   * - ``IR3+CL2``
     - 917
     - 71, 32
     - 0.832 +- 0.011
     - 1.195, 0.778, 0.569, 3.470
     - fit
   * - ``CB3+CL2``
     - 938
     - 50, 39
     - 0.863 +- 0.035
     - 0.624, 0.602, 1.211, 3.998
     - measured width, clear wing
   * - ``IR4+CL2``
     - 1002
     - 48, 38
     - 0.835 +- 0.012
     - 0.580, 0.602, 1.211, 3.998
     - measured width, clear wing
   * - ``IR5+CL2``
     - 1034
     - none
     - not measured
     - the clear kernel
     - no star passes the cuts

A fit that gives an EE50 within 8% of the stars' is used as it stands. The fit draws
the kernel at the stars' own centers, so the clear fit reads 4% narrower than its stars
and the others between 0.7% and 7%. Two fits miss by more, ``CB3+CL2`` (kernel 0.754 px
against 0.863) and ``IR4+CL2`` (0.761 against 0.835), and they have the fewest stars. Each
of those two takes the clear kernel's ``w``, ``r0``, and ``n`` and the ``sigma`` that gives
the stars' EE50 through the program's own kernel measure. The third, ``IR2+IR1``, a
crossed pair with a span of 28 nm, is the widest filter by a factor of 2.4 and no kernel
of this form fits it (chi-square of 60 per point, its kernel 11% narrower than its stars,
its wing parameters not constrained by the bootstrap). The kernel is kept as the best fit,
and a scene through it renders narrower than the real stars. A combination that is not in
the table, which is every wide angle combination with a polarizer and ``IR5+CL2``, takes
the clear kernel. ``IR5+CL2`` has no measurement: no star through it passes the cuts on
any sky frame, so it needs a measurement from bright stars with a longer exposure, or from
a planet or a ring edge.

**Distortion residuals.** ``coiss_nac`` is
``{k1: 3.17e-04, k2: -3.51e-04, nonradial_rms_px: 0.0}`` and ``coiss_wac`` is
``{k1: 9.0e-06, k2: 5.48e-05, nonradial_rms_px: 0.0}``, both measured by the
star-field distortion analysis. The corrected field is sub-pixel and close to
radially symmetric, which is why the non-radial wander is zero.

**Star zero points.** ``star_flux.e_per_s_vmag0`` is 1.97e8 for ``coiss_nac`` and
1.9e7 for ``coiss_wac``, the electrons a star of V = 0 deposits each second through
CL1+CL2, and the calibrated entries share them. The narrow angle measurement below
counts a star's light within 8 pixels, 1.90e8. The narrow angle kernel holds 96.55% of
a star's light within 8 pixels, so the entry states 1.90e8 divided by 0.9655. Both were
measured on 12-bit sky frames taken through CL1+CL2 during the Saturn tour, drawn across
gain states, readout modes, and exposures from 2004 to 2017, with the library's Cassini star
frames added. Each frame's pointing was fixed on its own brightest stars. The raw
light of every catalog star was summed within 4 pixels of where the star falls (3
pixels on a summed frame), less the sky between 14 and 20 pixels (11 and 17 summed).
That sky is the ring's mean after leaving out stars, cosmic rays, and hot pixels: a
median would be held to the raw frame's whole DN, which moves a faint star's sum by up
to half a DN in every pixel. The sum, times the gain CISSCAL writes into the calibrated
label, over the exposure less the shutter offset at the star's sample (the label's
constant plus CISSCAL's per-sample term, as the simulator subtracts it from each
column), is the star's rate in electrons. The rate was then scaled by the measured
ratio of the light within twice that radius to the light within it, over stars bright
enough that faint neighbors and hot pixels cannot raise it: 1.05 on full narrow angle
frames and 1.06 on summed ones, and 1.04 on full and summed wide angle frames.

Frames are left out as the navigator's star photometry leaves them out. A frame whose
catalog list stopped at its budget of 100,000 stars is left out, since its list may
miss the faint neighbors that blend a star; three wide angle frames reach it. A frame
centered within 5 degrees of the galactic plane is left out too, since crowding and
dust reddening bias its stars: 34 narrow angle and 20 wide angle frames lie there.

Field stars of V 10 to 14, with their V and B-V from APASS, give these rates for a star
of B-V 0.65. The fit holds the change with color at the navigator's measured color
terms, -0.44 for the narrow angle camera and -0.43 for the wide angle camera: a star
reads 0.44 or 0.43 mag brighter for each magnitude of B-V.

* Narrow angle camera: 1.90e8 from 663 stars on 66 frames of 0.15 to 220 s, nearly
  all of them at 29 e-/DN, full and summed. The stars scatter by 0.11 mag about that
  rate, and the frames by 0.13 mag, so the rate is good to 0.029 mag.
* Wide angle camera: 1.92e7 from 439 stars on 37 frames of 1.2 to 220 s, nearly all
  at 29 e-/DN. The stars scatter by 0.10 mag, and the frames by 0.06 mag, so the rate
  is good to 0.012 mag.

The uncertainties come from the scatter between frames. A frame's error enters the
rate in proportion to the stars it holds, so the frame scatter is scaled by the square
root of the sum of the squared star counts over the sum of the counts. Stars on one
frame share its pointing, its sky, and its exposure, so the scatter of single stars,
over the square root of their number, would give 0.005 mag, which understates it.

Stars were chosen by catalog magnitude and never by their measured light. A star was
left out when it was blended, when it lay behind a body or inside a ring annulus, when
it was predicted to move more than a pixel during the exposure, or when it was
predicted to peak above 60% of the level where its pixel saturates (the full well or
the ADC, whichever comes first). On the narrow angle camera the predicted motion
removed 313 stars, and 84 more sat on frames whose stars are measurably elongated
although the attitude kept the camera still. Saturation removed 165. On the wide
angle camera the motion removed 25 stars and saturation 62. The deep catalog list
marks many wide angle stars as blended with fainter neighbors, which is why the
wide angle camera keeps fewer stars than the narrow angle camera.

The rates hold across most of the checks. They change by 0.015 mag or less for each
magnitude of the star. The narrow angle rate changes by less than 0.01 mag from the
center of the field to its edge, and the wide angle rate falls by 0.09 mag. The
narrow angle rate rises by 0.02 mag for each factor of ten in the exposure, and the
wide angle rate by 0.01 mag. Summed narrow angle frames read 0.02 mag above full
ones, and the 57 summed wide angle stars agree with the full ones. The 25 narrow
angle stars at 95 e-/DN read 0.09 mag below those at 29 e-/DN, from a few frames.
Other gain states gave either camera too few stars to test: their stars are
smeared, near saturation, or behind the rings. Fitted freely on these stars, the
change with color is 0.53 mag for each magnitude of B-V on the narrow angle camera
and 0.38 mag on the wide angle camera. The simulator draws every star at the one
zero point.

The same apertures on the calibrated products, times the clear-filter throughput,
give 2.03e8 and 2.04e7, which is 0.08 and 0.07 mag above the electron rates. These
calibrated rates are what a calibrated simulated frame needs to show the stars as
the real frames do. They grow with the Sun's distance, by 0.18 and 0.28 mag per AU
over the frames' 9.0 to 10.1 AU, because CISSCAL's I/F divides by the sunlight at
that distance. The electron rates do not grow with it. The narrow angle rate falls,
by 0.11 mag per AU, and since the Sun's distance grew through the tour, that is also
a fall with time. The wide angle rate falls by 0.07 mag per AU.

The same measurement through other filters checks how the simulator dims stars by
each filter's throughput for sunlight. Through CL1+GRN and CL1+IR1 the electron
rates come within 0.07 mag of the measured clear rate times that throughput ratio on
both cameras, from 210 and 86 narrow angle stars and 61 and 74 wide angle stars.
Through RED+CL2 the narrow angle rate, from 91 stars, is 0.20 mag above it. Through
CL1+IR3 the narrow angle rate is 1.1e7 from 27 stars on 4 frames, 0.29 mag above the
8.3e6 the throughput ratio gives, and in the infrared redder stars read brighter by
0.7 to 1.1 mag for each magnitude of B-V. These comparisons use clear rates of
1.84e8 and 1.90e7, measured without the frame exclusions and the fixed color terms
above, and the filter throughputs have yet to be refitted on the full shutter offset.

The catalog's idealized narrow angle star scenes test one technique or one
confounder at a time. Their stars' magnitudes, and the background sky some of them
add, are set to give each test the charge it needs at this zero point.

.. _coiss-filter-throughputs:

**Filter throughputs.** Each raw entry's ``filters.throughput_e_per_s_per_if``
gives the electrons per second a native pixel collects from a surface at I/F 1.0
through each filter combination, and the calibrated entries share it. The values
come from raw/CALIB pairs, as the entry's comment describes. A combination that
holds a polarizer has its own entry. The narrow angle camera's polarizers are P0,
P60, P120, and IRP0, in wheel 1, and the wide angle camera's are IRP0 and IRP90, in
wheel 2. A polarizer combination's entry is the entry of the combination with the
wheel's clear element in the polarizer's place, times the ratio of the two
combinations' system transmissions weighted by the solar spectrum. The
transmissions are CISSCAL's tables on the calibration volume COISS_0011
(``calib/efficiency/systrans``), which give each polarizer combination twice: with
the polarizer parallel to the light's polarization and perpendicular to it. The
mean of the two is the transmission for unpolarized light, and it is the column the
passband table carries for the combination.

Through GRN the narrow angle polarizers P0, P60, and P120 pass 0.323 of the
sunlight that CL1+GRN passes, so P60+GRN collects 134,000 e-/s per I/F, where
CL1+GRN collects 413,000. Through the other filters they pass 0.26 (UV3) to 0.46
(CB2), and under 0.0002 through CB3, IR3, and MT3, whose bands lie beyond 880 nm.
IRP0 passes 0.10 through GRN, under 0.001 through BL2 and UV3, and 0.30 to 0.51
through the other filters. The wide angle camera's IRP0 and IRP90 pass 0.27 with
CL1 and 0.46 to 0.50 with the other filters.

CISSCAL divides a polarizer frame by the clear combination's efficiency factor:
the CALIB label of N1488823805, through P60+GRN, gives 21.6041, as the labels of
CL1+GRN frames do. A real polarizer frame's calibrated I/F is therefore the
surface's I/F times the polarizer's transmission for unpolarized light, 0.323
through GRN, and the label model that sets the other entries would give a
polarizer combination its clear value. A simulated calibrated frame does what the
CISSCAL products do: it divides by the clear combination's throughput, the entry
with the clear element in the polarizer's place, so it reads the surface's I/F
times the polarizer combination's entry over the clear combination's. The entry's
``polarizer_clear`` lists each polarizer and the clear element that replaces it.
A raw frame's electrons follow the polarizer combination's own entry, and a
calibrated frame through a combination without a polarizer divides by its own.

.. _coiss-effective-wavelengths:

**Effective wavelengths.** A combination's effective wavelength is the solar-weighted mean
wavelength of its passband
(:attr:`~spindoctor.sim.instruments.passbands.Passband.effective_wavelength_nm`), from the
entry's passband table. It agrees with column 5 of ``na_effwl.tab`` (``coiss_nac``) and
``wa_effwl.tab`` (``coiss_wac``) of the Cassini ISS calibration volume, in
``COISS_0011/calib/efficiency``, to within 0.02 nm on the combinations used by the
measured curves:

.. list-table::
   :header-rows: 1

   * - Entry
     - Combination
     - Passband (nm)
     - Calibration table (nm)
   * - ``coiss_wac``
     - ``CL1+CL2``
     - 633.82
     - 633.82
   * - ``coiss_wac``
     - ``CL1+GRN``
     - 568.21
     - 568.21
   * - ``coiss_wac``
     - ``CL1+BL1``
     - 462.87
     - 462.86
   * - ``coiss_wac``
     - ``CL1+RED``
     - 647.24
     - 647.24
   * - ``coiss_wac``
     - ``CL1+VIO``
     - 419.80
     - 419.82
   * - ``coiss_nac``
     - ``CL1+CL2``
     - 651.06
     - 651.06
   * - ``coiss_nac``
     - ``CL1+GRN``
     - 569.24
     - 569.24
   * - ``coiss_nac``
     - ``BL1+CL2``
     - 455.47
     - 455.47

The calibrated entries share the raw entry's table. The simulator reads the wavelength to
choose and weight a body's measured Minnaert curves (see :ref:`the simulator guide
<sim-minnaert-curves>`). A curve measured on Cassini ISS frames lies at the passband value
of its combination on the first camera it lists. A scene through that combination on any
camera listed by the curve takes the curve alone. A scene of a calibrated product matches
a curve that lists its raw camera, so a ``coiss_calib_wac`` scene through ``CL1+GRN``
takes the curve that lists ``coiss_wac`` and ``CL1+GRN``. A scene without a filter takes
its camera's clear combination.

.. _coiss-jupiter-frames:

**Jupiter frames.** Jupiter's row in the albedo table carries five curves measured on
Cassini frames of the 2000 flyby (see :ref:`the configuration guide
<config-body-jupiter-curves>`). The Jupiter summary tables of COISS_1001 to COISS_1007
list 19,759 full-frame images, taken from 2000-10-01 to 2002-05-11. The frame selection
leaves out the 43 ``8LSB`` frames among them (below), and 17,172 of the other 19,716 meet
its geometry rules, at 0.8 to 20.3 and 53.1 to 141.2 degrees of phase. The frame selection
reads the usable epochs of the SPICE kernel set from the table
``util/cohort_curation/spice_coverage.json``. Its Cassini window runs from 1999-01-09 to
2017-09-14. The window rests on a sample of 141 frames of both cameras, 110 of them from
the cruise volumes COISS_1001 to COISS_1009. Every sampled frame was read with a backplane
of its target, and none failed.

Each camera and filter combination is a group of its own, because the passbands of the two
cameras differ. The ``CL1+GRN`` passbands of the two cameras lie 1 nm apart, so the curve
of that combination is fitted to the measured frames of both groups. The measurement reads
the calibrated product, which the archive holds in its ``calibrated`` tree under the path
of the raw product with ``_CALIB`` added to the file name. The calibrated product is in
I/F, made by CISSCAL, and stores 0 at a missing pixel. Saturated pixels are found in the
raw product, and each is grown into the four pixels beside it. A 12-bit frame
(``DATA_CONVERSION_TYPE`` ``12BIT``) is read as stored, and a frame of 8-bit values
(``TABLE``) is first decoded to 12-bit DN through the camera's inverse lookup table. A
pixel is saturated at or above the level given by the raw camera block for the frame's
gain state (above). The frames measured are at 12 and 29 e-/DN, where that level is 4095
DN. An ``8LSB`` frame keeps only the low 8 bits of each value, so a bright pixel wraps
around to a low value, and the frame selection leaves the frame out. The nine broadband
groups are measured: ``BL1+CL2``, ``CL1+GRN``, ``RED+CL2``, and ``CL1+CL2`` of the
narrow-angle camera, and ``CL1+BL1``, ``CL1+GRN``, ``CL1+RED``, ``CL1+CL2``, and
``CL1+VIO`` of the wide-angle camera. The narrow-band, methane, polarizing, and infrared
combinations are not measured.

All 838 frames measured were read, and 323 of them failed the limb fit. In the four
wide-angle groups whose frames enter a curve, 359 frames kept fewer than 1,500 sampled
pixels at the curve's exponent. In the 130 frames that meet the frame limits, a frame's
phase differs from the summary table's phase at the planet's center by -0.02 to 0.26
degrees (median 0.13). In the 101 frames of the curves, the limb margin is 3.0 pixels.
Five curves are measured: the narrow-angle ``BL1+CL2``, the wide-angle ``CL1+BL1``,
``CL1+RED``, and ``CL1+VIO``, and ``CL1+GRN`` on the frames of both cameras. The other
three groups have no curve, because no frame of theirs below 120 degrees gives a free
exponent. Every frame is first fitted at a starting exponent of 0.85, and this list gives
the result of that fit. The phases in the list are those of the summary tables.

- narrow-angle ``RED+CL2``: 49 frames measured, at 102.4 to 140.8 degrees of phase. Of
  these, 41 failed the limb fit, 3 kept fewer than 1,500 sampled pixels, and 5 met the
  frame limits.
- narrow-angle ``CL1+CL2``: 65 frames at 6.1 to 130.1 degrees. Of these, 43 failed the
  limb fit, 20 the residual limit (6 of them also the limb margin), and 2 the pixel count.
- wide-angle ``CL1+CL2``: 33 frames at 7.3 to 20.2 degrees, all of which failed the limb
  fit.

The five curves are listed below. The bins column gives the number of phase bins and the
phases they span. The configuration guide gives the rule that chooses a curve's run of
bins and leaves the other runs out (see :ref:`the configuration guide
<config-body-jupiter-curves>`).

.. list-table::
   :widths: 20 8 20 8 16 28
   :header-rows: 1

   * - Combination
     - ``k``
     - Bins
     - Frames
     - Measured range (degrees)
     - Other runs measured and left out (degrees)
   * - narrow-angle ``BL1+CL2``
     - 0.99
     - 7, 45 to 142.5 degrees
     - 34
     - 53.4 to 139.1
     - 8.9 to 20.3 (2 bins)
   * - wide-angle ``CL1+VIO``
     - 0.99
     - 2, 60 to 90 degrees
     - 10
     - 60.8 to 77.2
     - none
   * - wide-angle ``CL1+BL1``
     - 1.01
     - 4, 45 to 105 degrees
     - 19
     - 53.2 to 90.6
     - none
   * - ``CL1+GRN``, both cameras
     - 1.07
     - 7, 45 to 142.5 degrees
     - 32
     - 53.4 to 139.0
     - 17.5 to 20.3 (1 bin)
   * - wide-angle ``CL1+RED``
     - 1.12
     - 2, 60 to 90 degrees
     - 6
     - 60.8 to 77.2
     - none

The curves cover 53.2 to 139.1 degrees of phase. The narrow-angle ``BL1+CL2`` curve is the
longest, 53.4 to 139.1 degrees in 7 bins. The ``CL1+GRN`` curve covers 53.4 to 139.0
degrees in 7 bins. The narrow-angle camera took 17 of its 32 frames: all 13 above 105
degrees, and 4 of the 19 below. The wide-angle ``CL1+BL1`` curve ends at 90.6 degrees, and
the ``CL1+VIO`` and ``CL1+RED`` curves cover only 60.8 to 77.2 degrees.

Each curve's wavelength is the effective wavelength of its first camera's combination
from the passband table (see :ref:`the table above <coiss-effective-wavelengths>`). The
``CL1+GRN`` curve lists the narrow-angle camera first, because it took most of the frames,
so the curve lies at 569.24 nm. The curve lists the wide-angle camera too, so a
wide-angle ``CL1+GRN`` scene, at 568.21 nm, takes the ``CL1+GRN`` curve alone. A scene of
Jupiter through another combination
takes the two curves of the row that bracket its effective wavelength, interpolated
linearly in wavelength:

.. list-table::
   :header-rows: 1

   * - Combination
     - Wavelength (nm)
     - Curves taken, with their weights
   * - narrow-angle ``CL1+BL2``
     - 441.0
     - 0.41 of the wide-angle ``CL1+VIO`` curve (419.80 nm) and 0.59 of the narrow-angle
       ``BL1+CL2`` curve (455.47 nm)
   * - narrow-angle ``RED+GRN``
     - 601.0
     - 0.29 of the Voyager ``GREEN`` curve (585 nm) and 0.71 of the New Horizons LORRI
       curve (607.62 nm)
   * - narrow-angle ``CL1+CB1``
     - 619.3
     - 0.87 of the Voyager ``ORANGE`` curve (615 nm) and 0.13 of the wide-angle
       ``CL1+RED`` curve (647.24 nm)
   * - wide-angle ``CL1+CL2``
     - 633.82
     - 0.42 of the Voyager ``ORANGE`` curve and 0.58 of the wide-angle ``CL1+RED`` curve

Through every continuum combination above 647.24 nm, the narrow-angle clear combination
(651.06 nm) among them, the scene takes the wide-angle ``CL1+RED`` curve, the
longest-wavelength curve of the row. Through the ultraviolet combinations, 266.3 to 345.5
nm, it takes the Voyager ``VIOLET`` curve, at 400 nm, the shortest. The :ref:`simulator
report <sim-report-known-gaps>` gives the limits of these curves.

The narrow-angle entry lists ``MT1``, ``MT2``, and ``MT3`` as the elements that pass a
methane absorption band (``methane_band_filters``). The wide-angle entry lists ``MT2`` and
``MT3``. Their combinations with the clear element of the other wheel have effective
wavelengths of 619.0, 727.4, and 889.2 nm on the narrow-angle camera and 728.6 and 890.3
nm on the wide-angle camera. A scene through a combination with one of them takes a
methane-band curve. Jupiter's only methane-band curve is the Voyager ``CH4_JS`` curve, at
619 nm. Through ``MT1`` the scene takes it. Through ``MT2`` or ``MT3`` the scene takes it
too, and warns that the curve was measured in another band. A methane-band scene of Saturn
takes its continuum curves and warns. Through ``MT1`` it takes 0.23 of Saturn's 568.2 nm
curve and 0.77 of its 633.8 nm curve. Through ``MT2`` or ``MT3`` it takes the 633.8 nm
curve.

**Sun distance.** An entry that states ``filters.reference_sun_distance_au`` holds its
throughput table at that Sun distance. The reference distance is 9.04 AU for
``coiss_nac`` and 9.13 AU for ``coiss_wac``. A surface at another distance collects the
table rate times the square of the ratio of the reference distance to the surface's
distance. A scene's Sun distance therefore sets its surface scale for every filter, and a
scene that sets none takes the clear combination CL1+CL2. A scene states its
distance with ``sun.distance_au``, or selects a body with ``sun.distance_body`` and takes
that body's heliocentric distance. A scene that leaves out both takes Saturn's, the
entry's ``filters.default_sun_distance_body``. The distance of a body comes from SPICE
at the scene's ``time`` when the scene states one and oops has the body's ephemeris
loaded. Otherwise it is the mean in ``sun_distances.json`` beside the instrument
entries. ``util/sun_distance/build_sun_distance_table.py`` builds it from SPICE
with the epoch window and the kernels of each row. The mean for Saturn is 9.578 AU
over the Cassini orbital tour, 2004-07-01 to 2017-09-15. A scene that states a time
and takes the mean receives a warning, because the table's mean can differ from the
frame's distance. A calibrated frame divides by the same rate. Its I/F does not
depend on the Sun distance, as with CISSCAL. The star zero point does not depend on it
either.

A scene states its observation time in ``time``, as TDB seconds or as a UTC ISO
date-time string such as ``2008-01-01T12:00:00``. The scene converts the string to TDB
seconds when it reads the scene. Every consumer sees one number. ``ring_epoch`` takes the same two forms.

**Table against zero point.** The throughput table and the star zero point are separate
measurements of one surface. A native pixel of angular area omega that sees a surface
of I/F 1.0 collects the Sun's light, the zero point times
``10 ** (0.4 * 26.76)`` for the Sun's V magnitude of -26.76 (Willmer 2018, ApJS 236,
47), times omega over pi, at the Sun distance. Both zero points are for a star of
B - V 0.65. No color term enters. The test in ``tests/spindoctor/sim/instruments``
requires the ratio of the table's clear-combination rate to that rate to lie within
0.25 of 1 for each camera whose entry states a reference distance. The band holds the table's fit scatter of about 15 percent,
the zero point's 0.029 magnitude for the narrow angle camera and 0.012 magnitude for
the wide angle camera, and the Sun's 0.02 magnitude. A table value that is 40 percent
off, a zero point 0.3 magnitude fainter or 0.35 magnitude brighter, and a reference
distance 15 percent off each leave the band. The reference distance is fitted by
``fit`` in ``util/star_photometry/cassini_iss_star_zero_points.py`` from each star's
raw rate and calibrated rate. The two differ by the square of the ratio of the frame's
Sun distance to the reference distance. The fit uses 519 stars on 54 frames for the narrow
angle camera and 303 stars on 25 frames for the wide angle camera. The median distances are
9.043 AU with a standard error of 0.021 AU for the narrow angle camera and 9.126 AU with
a standard error of 0.041 AU for the wide angle camera. The errors come from resampling
whole frames. The entries state the distances to the hundredth of an AU.

At the mean Saturn distance of 9.578 AU, a surface collects 0.891 of the table's rate on the
narrow angle camera and 0.909 on the wide angle camera.

**Artifact-mode availability.** Each raw entry's ``artifact_modes.offered``
lists its modes, and the calibrated entries inherit the list. The simulator
guide's mode tables (:ref:`sim-telemetry-modes` and :ref:`sim-detector-modes`)
give each mode's cameras. Both cameras' detector model is ``ccd``, and each entry
states one exclusion reason, for ``shutter_shading`` (see the shutter offset above).
On a raw camera ``instrument_defaults`` turns on
``hot_pixels``, ``banding``, ``readout_dark``, ``bias_structure``, and ``bloom``. The
calibrated entries drop ``banding`` and ``bias_structure``, which CISSCAL removes, and
set the hot-pixel fraction to the calibrated populations described above: 1.7e-5 on
the narrow angle camera and 3.0e-6 on the wide angle camera.

**Lost lines.** The raw entries offer ``compression_truncated_lines`` and
``downlink_gaps``, and the calibrated entries inherit them. Neither is turned on
by ``instrument_defaults``; a scene sets each one itself. The facts below come
from the binary line prefixes, which give each line's valid samples, of every
losslessly compressed 12-bit frame with lost lines in the current metadata
indexes of COISS_2010, COISS_2023, COISS_2050, and COISS_2068: 321 narrow angle
frames and 82 wide angle frames. No uncompressed 12-bit frame in them lost lines.

*The lossless compressor.* The ISS User's Guide (sections 2.3 and 3.6) says that
the lossless mode must reach 2:1 on each pair of lines and truncates as many
pixels as it needs from the end of the pair to get there. The Calibration Report
(section 5.5.2) adds that the compressor codes the differences between
horizontally adjacent pixels, that it works on 12-bit data packed in 16-bit
words, and that its coder is the one of Rice and Lee, "Some Practical Universal
Noiseless Coding Techniques, Part II" (JPL Publication 83-17). That coder splits
the differences into blocks and codes each block with the cheapest of a family of
codes. The entries' shape defaults are that model: 16-sample blocks, 4 bits to
name a block's code, codes that send 0 to 13 low bits as they are, and a budget
of 16 bits for each sample of one line, so a pair may use one uncompressed line's
bits. The 16-sample block is why every real cut keeps a whole number of 16
samples.

61 narrow angle frames and one wide angle frame lose line ends to the compressor.
On them, ``util/coiss_line_loss/lossless_check.py`` codes every pair whose first
line is whole. The 14,038 pairs whose second line lost its end code to 0.970 to
1.009 of the budget between the 0.1st and 99.9th percentiles, with a median of
0.991, and the budget left at the cut is a median 0.65 of a block. The 5,245 whole
pairs fit in all but 6, which exceed the budget by at most 1.7%.

On the real frames the cut lines are the second lines of their pairs, the cuts
start and stop where bright or detailed content does, a frame of sparse content
cuts few of its pairs, and within one frame the lost share varies by a few percent
of the line. ``util/coiss_line_loss/twins.py`` checks that the simulator draws the
same. It builds a simulated twin of each of ten such frames, from the frame's
smooth brightness and fresh noise of its measured local spread, and cuts it with
the simulator. The twins cut the same sections as their frames, such as the first
37% of the lines on one frame and the last 21% on another. Their median lost share
is within one block of the real one on nine of the ten, and within two on the
tenth. Their spread of lost share within the frame is within 35% of the real one
on all ten, and neighboring cut lines lose the same share at the median. Where
the content is sparse, a twin cuts somewhat more of its pairs than its frame does:
29% against 20%, 48% against 31%, and 13% against 4%.

*Downlink gaps.* Packets lost on the way to the ground take groups of whole lines.
The shape defaults are measured on the 260 narrow angle frames whose line ends the
compressor did not cut, where 61 frames (39 full and 22 summed) lose 373 groups
inside the frame, and on the 81 such wide angle frames, where 19 frames (13 full
and 6 summed) lose 83 groups. ``util/coiss_line_loss/gap_census.py`` measures
them, and ``util/coiss_line_loss/gap_fit.py`` fits the values that the frames do
not give directly and compares simulated frames with the real ones. The tables
give the 0th, 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th, and 100th
percentiles. In a size or gap table each measured whole number is spread evenly
over the half line on either side of it, so a draw rounded to a whole line comes
out at each number as often as on the real frames. The simulator draws between
a table's points in the logarithm of the value. On full narrow angle frames
one-line groups are only 2.1% of the groups, so the lowest 5% of the table holds
two-line groups too, and a logarithmic draw starting from half a line would come
out at one line about twice as often as the frames do. That table therefore
starts at 1.38 lines, where the draw gives one-line groups their 2.1%.

- Sizes are in lines of their own frame. Full and summed frames each have their
  own table, because summed groups have other sizes. A narrow angle group on a
  full frame is 2, 3, 5, 10, and 20.7 lines at the 10th, 25th, 50th, 75th, and 90th
  percentiles, and on a summed frame 3, 4, 4, 6, and 11. A sequence of 13 summed
  frames from 2008 holds 145 of the 181 summed groups, and the summed groups still
  differ from the full ones without it. None of the narrow angle frames is summed
  4x4, so 4x4 frames take the 2x2 table. A wide angle group is 2, 3, 5, 11.5,
  and 18.8 lines on a full frame, and 5, 6, 13, 30, and 52 on a summed one. The
  wide angle summed table rests on six frames (five summed 2x2 and one 4x4), too
  few to give each mode its own.
- A narrow angle frame loses a mean 6.1 groups with a variance of 127: one group
  on 49% of the frames, 16 at the 90th percentile, and up to 59. A wide angle
  frame loses a mean 4.4 with a variance of 28.7, one on 47% of the frames. The
  count, the clustering, and the partial lines pool full and summed frames; the
  check of each readout mode below says why.
- Groups cluster. On the narrow angle camera the kept lines between neighboring
  groups are 1, 2, 6, 19, and 55 at the 10th, 25th, 50th, 75th, and 90th
  percentiles. On a frame with more than one group, the first and last span 14%,
  56%, and 84% of its height at the quartiles. Frames that lose many groups
  spread them over the whole frame, and frames that lose a few hold them close
  together or far apart. The gap table inside a cluster is the gaps of 20 lines or
  less, 241 of the 312. On the wide angle camera it is the 42 gaps of 20 lines or
  less of the 64.
- The chance that a group starts a new cluster is fitted on simulated frames, 3,000
  for each value from 0.20 to 0.70 in steps of 0.05. The fit takes the value with
  the smallest loss: the sum of the squared logarithms of the ratios of simulated
  to real gaps at the 25th, 50th, 75th, and 90th percentiles, plus a quarter of the
  sum of the squared differences of the span's quartiles, in tenths of the height.
  On the narrow angle camera the loss is 0.43, 0.33, and 0.40 at 0.35, 0.40, and
  0.45, against 0.84 at 0.30 and at 0.50, so the fit is flat from 0.35 to 0.45 and
  takes 0.40. On the wide angle camera it is 1.48 at 0.60 and 1.60, 1.51, and 1.57
  at 0.55, 0.65, and 0.70, so that fit takes 0.60 and is flat from 0.55 to 0.70.
- The count law is fitted on simulated frames, because a frame too small for its
  groups loses some of them: a negative binomial of mean 5.11 and dispersion 4.47
  beyond the first group gives the measured mean and share of frames with one
  group on the narrow angle camera, and one of mean 3.37 and dispersion 3.36 on the
  wide angle camera.
- 36.6% of the narrow angle lines just above one group lose their end, and 12.7%
  of those just below. A single kept line between two groups is the line below
  one and the line above the other, and 23 of the 51 such lines lost their end,
  the 45% that two independent draws give. So
  38% of the groups show a head line and 17% a tail line. On the wide angle camera
  the shares are 27.8% and 11.4%, and 28% and 12% with the shared lines. Every such
  line keeps a whole number of 16 samples. A narrow angle line above a group keeps
  a median 34% of the line, and one below 38%. A wide angle line above keeps a
  median 45%, and one below 20%, from its own 10 lines; that is lower than the
  narrow angle share at a rank-sum p of 0.02.

Over 20,000 simulated frames of each camera, at the heights and readout modes of
the real frames in turn, and measured the same way, every statistic lies inside
the real frames' 90% interval. The interval comes from resampling: 2,000 sets of
the real frames drawn with replacement, each readout mode keeping its number of
frames, and the interval runs from the 5th to the 95th percentile of the statistic
over the sets. Each real value below is followed by its interval.

.. list-table::
   :header-rows: 1

   * - Statistic
     - Narrow angle, real
     - Narrow angle, simulated
     - Wide angle, real
     - Wide angle, simulated
   * - Groups per frame, mean
     - 6.1 (3.9 to 8.6)
     - 6.1
     - 4.4 (2.6 to 6.4)
     - 4.4
   * - Groups per frame, variance
     - 127 (40 to 225)
     - 112
     - 28.7 (5.0 to 50.2)
     - 38.5
   * - Frames with one group
     - 49% (39 to 59%)
     - 49%
     - 47% (32 to 63%)
     - 47%
   * - Groups per frame, 90th percentile
     - 16 (7 to 29)
     - 17
     - 10.6 (5.2 to 20)
     - 11
   * - Full-frame sizes, 25th percentile
     - 3 (2 to 3)
     - 3
     - 3 (2 to 4)
     - 3
   * - Full-frame sizes, 50th percentile
     - 5 (4 to 7)
     - 5
     - 5 (4 to 7)
     - 5
   * - Full-frame sizes, 75th percentile
     - 10 (7 to 15)
     - 10
     - 11.5 (7 to 18)
     - 12
   * - Full-frame sizes, 90th percentile
     - 20.7 (12 to 42)
     - 21
     - 18.8 (13 to 158)
     - 19
   * - Summed-frame sizes, 25th percentile
     - 4 (4 to 4)
     - 4
     - 6 (5 to 10)
     - 6
   * - Summed-frame sizes, 50th percentile
     - 4 (4 to 5)
     - 4
     - 13 (8 to 27)
     - 13
   * - Summed-frame sizes, 75th percentile
     - 6 (6 to 8)
     - 6
     - 30 (16 to 51)
     - 27
   * - Summed-frame sizes, 90th percentile
     - 11 (8 to 14)
     - 11
     - 52 (30 to 59)
     - 48
   * - One-line groups
     - 3.8% (2.2 to 5.8%)
     - 3.4%
     - 3.6% (1.1 to 7.4%)
     - 5.4%
   * - Gaps, 25th percentile
     - 2 (2 to 4)
     - 2
     - 6 (5 to 7)
     - 5
   * - Gaps, 50th percentile
     - 6 (4 to 11)
     - 6
     - 11.5 (9 to 16)
     - 12
   * - Gaps, 75th percentile
     - 19 (11 to 34)
     - 18
     - 30 (16 to 162)
     - 49
   * - Gaps, 90th percentile
     - 55 (31 to 113)
     - 87
     - 181 (41 to 244)
     - 155
   * - Span, 25th percentile
     - 0.14 (0.08 to 0.45)
     - 0.17
     - 0.24 (0.05 to 0.82)
     - 0.30
   * - Span, 50th percentile
     - 0.56 (0.41 to 0.71)
     - 0.57
     - 0.80 (0.16 to 0.87)
     - 0.63
   * - Span, 75th percentile
     - 0.84 (0.70 to 0.93)
     - 0.84
     - 0.87 (0.76 to 0.91)
     - 0.86
   * - Groups with a head line
     - 37.8% (28.4 to 45.0%)
     - 37.6%
     - 27.7% (23.1 to 33.3%)
     - 28.0%
   * - Groups with a tail line
     - 17.2% (11.8 to 21.2%)
     - 17.1%
     - 12.0% (7.5 to 15.4%)
     - 12.7%

The largest differences are the narrow angle 90th percentile of the gaps, 87
lines against 55, and the wide angle median span, 0.63 against 0.80, and 75th
percentile of the gaps, 49 lines against 30. The wide angle frames with more than
one group are only 10, so their span and gaps are loosely known.

*Each readout mode.* The check is repeated on the full frames alone and on the
summed frames alone, with the pooled count, clustering, and partial-line laws. A
sequence here is a run of frames less than a day apart.

- On the 39 full narrow angle frames, in 15 sequences, every statistic lies inside
  its interval. The simulated frames lose a mean 6.2 groups against 4.9 (2.0 to
  8.3), one group on 49% of the frames against 59% (46 to 72%), and their gaps reach
  112 lines at the 90th percentile against 30 (12 to 316).
- On the 22 summed narrow angle frames five statistics miss their intervals: the
  gaps are 2, 5, and 14 lines at the quartiles against 4, 10, and 27 (3 to 6, 8 to
  18, and 19 to 54), 18% of the gaps are one line against 5.7% (3.3 to 8.3%), and
  38% of the groups show a head line against 31% (26 to 37%). One sequence of 13 frames from 2008
  (N1606722214 to N1606787565) holds 145 of the 181 summed groups and 132 of the 159
  gaps, so these statistics are mostly that sequence's. The other nine summed
  frames hold their groups closer together than the pooled law does, at 2, 3, and 7
  lines between groups at the quartiles. The frames therefore cannot give summed
  frames a law of their own, and they take the pooled one.
- On the 13 full wide angle frames, in nine sequences, the gaps' 25th percentile
  misses: 6 lines against 8.75 (7 to 101.5). Three frames of one 2011 sequence
  (W1683625725 to W1683626155) hold 29 of the 43 groups and 26 of the 30 gaps.
- On the six summed wide angle frames, in three sequences, two statistics miss: the
  gaps' 25th percentile, 3 lines against 5 (5 to 5.5), and the one-line gaps, 11%
  against 5.9% (0 to 10.3%). Two frames of one 2011 sequence (W1683220339 and
  W1683220356) hold 23 of the 40 groups and 21 of the 34 gaps. Both wide angle modes
  therefore take the pooled law too.

**Realism-match status.** The narrow angle PSF is tuned against eleven frames, and
its wing is measured on 71 sky frames (see **PSF kernels** above).
The wide angle PSF is fitted to the stars of 39 sky frames (see **PSF kernels** above).

**Limb silhouettes in the realism match.** The realism match measures where each real
limb's brightness gradient peaks against the body's silhouette. For Mimas, Enceladus,
Tethys, Dione, and Rhea the frame reader sets that silhouette from the IAU radii in NAIF's
pck00010 and pck00011 (Thomas 2010), in
``util/sim_realism/sim_realism_frames_cassini.py``. The Cassini frames load the Cassini
PCK after NAIF's, and it gives the older radii of Thomas et al. (2007): Tethys 540.4 by
531.1 by 527.5 km against 538.4 by 528.3 by 526.3 km, and Rhea's long axis 767.2 km
against 765.0 km. The IAU radii are used because they are the later fits, made to the
images of Cassini's nominal mission. The realism match measures five real Tethys limbs on
the narrow angle camera, at 1.5 to 136 degrees phase. Against the IAU radii they lie 0.08
to 0.26 px inside their matched limbs. The narrow angle bin at 60 to 120 degrees phase and
100 to 400 px lies within its band. Only the silhouettes use the IAU radii. The body
models, the albedo measurement, and real navigation keep the Cassini PCK's.

In that bin a Dione frame taken through the P120 polarizer and the MT2 methane-band
filter at 107 degrees phase, N1489256001, peaks 0.10 px outside its silhouette, and its
matched limb 0.11 px. Of the other two real limbs kept by the bin, one, Dione at 75
degrees, lies 0.09 px outside its silhouette and the other, Tethys at 111 degrees,
0.05 px inside it. The bin's fourth limb, of Dione in N1487595731 at 92 degrees, passes in
front of Rhea; with the vertices whose tracks cross Rhea's disc left out, the arc that
remains gives too imprecise an offset, so the realism match leaves it out.

**Frames in the photometric-law study.** Of the 37 discs measured by the photometric-law
study, 27 come from the cohort's calibrated Cassini frames of Saturn's moons: 26 narrow
angle and one wide angle, of Rhea (see :ref:`sim-realism-law-study`). The choice of the
default body law rests on these frames (see :ref:`sim-photometric-laws`).

.. _coiss-filter-survey-frames:

**Selecting frames for the filter survey.** The survey (see
:ref:`sim-realism-filter-survey`) reads the summary tables and the PDS3 index of each COISS
volume of the PDS3 holdings. These are volumes 1001 to 1009 of ``COISS_1xxx`` and 2001 to
2116 of ``COISS_2xxx``. It keeps the full-frame products of the filters that the camera's
catalog lists. A moon frame shows Mimas, Enceladus, Tethys, Dione, Rhea, or Iapetus at least
100 px across, at a phase angle of 10 to 140 degrees. A planet frame shows Saturn or Jupiter
with a disc radius of 150 to 600 px, at a phase angle under 80 degrees, and with pixels lit
from an incidence of 20 degrees or less to one of 70 degrees or more, read from the same
summary table, so that a frame covers the disc's range of shading. For each camera and
filter, at most 6 moon frames are kept, taking the moons in turn and spreading phase over
the picks. For each camera, filter, and planet, at most 6 planet frames are kept, at the
times nearest to evenly spaced times from the first frame to the last. The cohort's
calibrated frames are added to the moon frames. A cohort frame that the selection also took
as a planet frame is measured as a planet frame. Its verified pointing is kept for
comparison.

**Filters in the filter survey.** The filter survey (see :ref:`sim-realism-filter-survey`, with its
results in the :ref:`simulator report <sim-realism-filter-results>`) measured calibrated frames of
both cameras, chosen from the holdings and from the cohort, with the pointing found from each frame.
Its reference filter is ``CL1+CL2``.

*Narrow angle.* Of 270 moon frames, 171 gave a measurement (140 discs on 135 frames, counting the
cohort's). The discs' exponents scatter by 0.064 about the fitted model. They rise by 0.0032 per
degree of phase. Of 38 filters, 32 had 3 or more frames and 2 or more bodies. Each of these has an
exponent offset from ``CL1+CL2``. 26 of them have an error. The offsets run from -0.047
(``P60+MT2``) to +0.080 (``P0+UV3``). None lies beyond 3 errors of zero. Of 254 Saturn and Jupiter
frames, 104 gave a measurement. The fit selects a best wavenumber for each frame. The best
wavenumbers of the Saturn frames are 3 to 8. The median amplitude of a filter's frames, each taken
at its own best wavenumber, is 0.041 to 0.395 over 12 filters measured on 3 or more frames. For the
Jupiter frames the best wavenumbers are 10 to 15 and the median amplitudes 0.044 to 0.140 over 7
filters. The record gives each filter's values.

*Wide angle.* Of 63 moon frames, 49 gave a measurement (32 discs on 32 frames). The discs' exponents
scatter by 0.056 about the fitted model and rise by 0.0024 per degree of phase. Of 13 filters, 6 had
3 or more frames and 2 or more bodies. Their offsets from ``CL1+CL2`` run from -0.048 to +0.039,
with an error of 0.054 for 1 of the 6. Of 168 Saturn frames, 40 gave a measurement. The best
wavenumbers of those frames are 1 to 17. The median amplitude of a filter's frames, each taken at
its own best wavenumber, is 0.033 to 0.217 over 7 filters measured on 3 or more frames. Of the 40
frames, 13 fit best at a wavenumber of 1 (a north-south trend) or 2 (a pole-to-equator trend). In
all, 13 fit best at 1 to 4. For frames whose best wavenumber is 1 to 4, read the amplitude with the
falloff error of the band fit in the :ref:`simulator report <sim-realism-filter-band-limit>`.

**Iapetus in the photometric-law study.** The study measures Iapetus over a cap inside
each of its two terrains (see :ref:`sim-realism-law-study`). Of the cohort's three
Iapetus frames, one shows the dark terrain's cap lit (N1806609736, at 58 degrees phase),
one shows the bright terrain's cap lit (N1686349893, at 81 degrees), and in one neither
cap is lit on the side in view (N1483174087).

**Passbands.** Each camera's entry sets a passband table (``coiss_nac`` and
``coiss_wac``) built from the system transmission files of the CISSCAL
calibration volume, ``COISS_0011``, with its solar spectrum. The solar-weighted
mean wavelength of each combination matches the effective wavelength the same
volume lists, 651.1 nm for the narrow angle clear combination and 633.8 nm for
the wide angle's.

Titan's haze is refused in ``MT1``, ``MT2``, ``MT3``, ``CB1``, ``CB2``, and
``CB3`` by name, in ``CL1+IR3``, ``IR2+CL2``, ``IR2+IR3``, ``RED+GRN`` (narrow
angle) and ``IR2+CL2``, ``IR3+CL2`` (wide angle) because they put 0.11 to 0.43 of
their light in the methane band cores, and in the ultraviolet combinations and
``CL1+VIO`` because 0.87 or more of their light lies below 430 nm. The clear,
``RED``, ``GRN``, and ``IR1`` combinations put 0.05 to 0.07 of their light in the
band cores.

**Titan haze.** The simulated Titan haze (see :ref:`sim-atmosphere`) was compared
with seven calibrated Titan frames from the cohort in ``util/titan_cohort``, each
rendered in its own filter. All values are I/F, and every row is measured by
``util/titan_haze/limb_wedge_cassini.py``. It places Titan on the real frame from the
navigator's Titan model and the frame's navigated offset, a correction relative to the
SPICE kernels furnished when the frame was navigated. It also renders the frame's twin,
which is Titan alone at the frame's own scale and phase, before the optics and the
detector. On both it averages the I/F in radial bins of 0.25 px within plus or minus
10 deg of the sunward direction. "Half max" is the altitude above the solid radius
where that sunward profile, followed outward from its peak, falls to half the peak. The
peak altitude is negative where the sunward peak lies on the disc. The disc center is
the I/F of the pixel that holds Titan's center, and the anti-sunward peak is the
brightest bin above the solid radius in the same wedge turned away from the Sun. The
``CL1+VIO`` frame has no simulated twin, since the haze is not modeled there.

.. list-table::
   :header-rows: 1

   * - Frame
     - Filters
     - Phase (deg)
     - Disc center, real / simulated
     - Sunward peak, real / simulated
     - Peak altitude (km), real / simulated
     - Half max (km), real / simulated
     - Anti-sunward peak, real / simulated
   * - W1552216646
     - CL1, VIO
     - 60.6
     - 0.0401 / --
     - 0.094 / --
     - -69 / --
     - 334 / --
     - 0.0005 / --
   * - W1552216540
     - CL1, RED
     - 60.6
     - 0.1369 / 0.1080
     - 0.266 / 0.216
     - -278 / -21
     - 255 / 197
     - 0.0012 / 0.0000
   * - W1822132529
     - CL1, BL1
     - 63.1
     - 0.0633 / 0.0670
     - 0.126 / 0.148
     - -372 / 137
     - 257 / 259
     - 0.0007 / 0.0000
   * - N1634463227
     - CL1, CL2
     - 81.1
     - 0.0504 / 0.0366
     - 0.224 / 0.209
     - -247 / 27
     - 237 / 203
     - 0.0009 / 0.0000
   * - N1702239331
     - CL1, CL2
     - 107.1
     - 0.0026 / 0.0016
     - 0.288 / 0.240
     - -41 / 90
     - 224 / 213
     - 0.0006 / 0.0000
   * - W1721822901
     - CL1, CL2
     - 149.2
     - 0.0049 / 0.0000
     - 0.851 / 0.679
     - 206 / 200
     - 321 / 259
     - 0.0282 / 0.0001
   * - W1561790952
     - CL1, CL2
     - 166.5
     - 0.1025 / 0.0000
     - 2.702 / 2.435
     - 295 / 244
     - 386 / 297
     - 0.3313 / 0.3681

The 0.1025 at the center of W1561790952 is scattered light from the bright ring around it.
The real haze's limb stands higher in the violet: at 60.6 deg the ``VIO`` frame's sunward
edge falls to half its peak at 334 km, against 255 km in ``RED``. From 60 to 107 deg the
simulated disc is 21% darker than the real one in ``RED``, 27% darker at 81.1 deg and 38%
darker at 107.1 deg in the clear filters, and 6% brighter in ``BL1``. The simulated
sunward peak is 7 to 19% fainter in the other filters, and 17% brighter in ``BL1``. At 149
and 167 deg the real ring of light is 1.25 and 1.11 times as bright as the simulated one,
and the simulated peak sits up to 51 km lower. At 149 deg the simulated anti-sunward side
reaches only 0.0001, where the real frame shows 0.028, and at 167 deg the simulated
anti-sunward side is 11% brighter than the real one. Light scattered more than once by the
haze accounts for much of the disc and the ring at 149 and 167 deg. The simulator's
plane-parallel solver for it agrees with a Monte Carlo simulation of the same layer
(:ref:`sim-atmosphere`). Its tangent-column geometry is not settled. The renderer also
leaves out that the haze's single-scattering albedo rises below 144 km (Tomasko et al.
2008), and the methane absorption in the frames' passbands is not drawn either.

.. _coiss-titan-limb:

**Titan's limb in the clear filter.** The simulator report lists the difference in Titan's
limb altitude as a known gap (:ref:`sim-report-known-gaps`). The difference between the
clear and red limbs is measured on two wide angle frames taken 53.9 minutes apart:
W1561790952 in ``CL1+CL2`` at 166.53 deg phase, and W1561794185 in ``CL1+RED`` at 166.56
deg. The real limb sits 36.2 km higher in ``CL1+CL2`` than in ``CL1+RED``, and the
simulated limb sits 4.0 km higher. Each altitude below is the sunward half maximum above
the 2575 km solid radius, measured by the same tool and in the same way as the table
above, on each frame and on its twin at the frame's own scale and phase. The scale is
13.69 km per pixel on W1561790952 and 12.53 km per pixel on W1561794185. The averaged row
comes from each twin as the simulator renders it, with the haze averaged over the
passband, so its ``CL1+CL2`` value is the simulated W1561790952 half max in the table
above. The summed row comes from rendering the haze separately in 16 wavelength bins, each
holding close to a sixteenth of the passband's solar-weighted light (the tool's
``--passband-bins`` option). Their I/F is added, each bin weighted by its own share of the
light. The shares come to 0.057 to 0.067 in ``CL1+CL2`` and 0.048 to 0.072 in ``CL1+RED``,
because the bin edges fall on the passband table's wavelengths. The simulator does not
render this sum, and the tool renders it for this comparison. Each difference is taken
before rounding.

.. list-table::
   :header-rows: 1

   * - Haze
     - ``CL1+CL2`` (km)
     - ``CL1+RED`` (km)
     - ``CL1+CL2`` minus ``CL1+RED`` (km)
   * - Averaged over the passband
     - 296.6
     - 292.7
     - +4.0
   * - Summed over 16 bins
     - 302.3
     - 293.9
     - +8.3
   * - Real frames
     - 385.9
     - 349.7
     - +36.2

The sum raises the ``CL1+CL2`` limb by 5.6 km and the ``CL1+RED`` limb by 1.3 km. The
simulated difference grows to 8.3 km, 27.9 km short of the real one. The sum dims the
``CL1+CL2`` sunward peak from 2.435 to 2.218 I/F, so the real W1561790952 peak of 2.702 is
about 1.22 times the summed one, against 1.11 times the averaged one. Sixteen bins are
enough. On both frames, and on the two narrow angle ``CL1+CL2`` frames in the table above
at 81.1 and 107.1 deg, summing over eight bins moves the altitude by less than 0.3 km.

The sum and the average differ little because the clear passband carries little light
where the haze is deepest. The wide angle camera's ``CL1+CL2`` passband carries 1.1% of
its solar-weighted light below 430 nm, and the narrow angle camera's carries 5.8%. An
estimate from the optical depth alone gives the size of the effect. Far out on the limb,
where the haze is thin, the altitude at which the optical depth falls to a given value
goes as the scale height times the logarithm of the optical depth. For the summed haze
that optical depth is the passband's mean. For the averaged haze it is the geometric mean,
because the simulator averages the optical depth in its logarithm. Over the ``CL1+CL2``
passband the two altitudes differ by 3.5 km on the wide angle camera and by 7.1 km on the
narrow angle camera. The estimate leaves out the haze's albedo and phase function, which
also vary across the passband and set the thin limb's brightness along with the optical
depth, so the rendered sum and average can differ by more or less than it.

One possible explanation of the larger real difference between the clear and red limbs is
a haze that deepens toward short wavelengths more steeply than the published optical-depth
law. At 60.6 deg the real ``VIO`` limb sits 79 km above the real ``RED`` limb (334 against
255 km in the table above). The published law, with its exponent of -2.339 and the 45 km
scale height, raises a surface of fixed optical depth by about 46 km from 650 to 420 nm.
The 79 km and the 46 km are different quantities, so these frames cannot measure the
law's steepness. Each half maximum is taken against its own frame's peak, and it depends
on the haze's albedo and phase function in that filter as well as on its optical depth.
The ``VIO`` frame has no simulated twin to separate them. The simulator evaluates the
published law at every wavelength of a passband. Its table of the haze's albedo and phase
function covers the Huygens wavelengths from 430 to 1078 nm, and below 430 nm it takes the
values at 430 nm. A steeper law needs a published measurement. The simulator does not fit
one to these frames, since that would tune it to the frames that check it.

.. These measurements are from issue #1220. A published haze law below 430 nm belongs
   with issue #1219.

The Titan scenes are exposed from these frames. The haze's peak stands 1933,
2150, and 2696 DN above the sky on the three frames at 60.6 to 63.1 deg
(W1552216646, W1552216540, and W1822132529), a median of 2150 DN, and 2787 DN
above it on W1721822901 at 149.2 deg, the cohort frame nearest 155 deg. The
low-phase scenes ``titan_haze`` (60 deg) and ``titan_haze_limb`` (40 deg) take
0.2442 s and 0.25 s, which put their haze's peak 2117 and 2114 DN above the sky, and
``titan_crescent_horns`` and its noiseless twin (155 deg) take 0.0735 s, which puts
the ring of light 2784 DN above it. The noisy scenes carry the narrow angle
camera's read noise, 12 e-, which is 0.4 DN at the 30 e-/DN of gain state 2.

Every other catalog scene on the narrow angle camera that renders without the
camera's whole chain turns on only its noise, with ``instrument_defaults: [noise]``, so
it takes the same 12 e- read noise along with the camera's shot noise and dark current.
The quantized sky of such a scene measures a standard deviation of 0.48 to 0.57 DN,
against 0.69 DN on N1702239331, a 150 ms clear-filter frame, whose sky also carries the
detector effects those scenes leave off. Only the two steps of the read-noise sweep set
their own level, 4 and 20 DN.

Image library and test coverage
===============================

**Cohort.** Sixty-two sidecars, 58 narrow angle and 4 wide angle, spread across
the scene classes. Every one is a calibrated product.

**Integration tests.** The per-image regression suite
(``tests/integration/test_autonomous_nav.py``) and the structural-invariants
test (``test_image_library.py``) run on those sidecars.
``tests/integration/test_cmatrix_frames.py`` measures the oops-from-SPICE flip
on a real frame of this instrument and checks it against ``diag(-1, -1, +1)``.
``tests/integration/test_ck_round_trip.py`` runs its round trip on two frames
of this instrument, a star-navigated narrow angle frame and a star-navigated
wide angle one, plus a wide angle body frame whose ensemble is carried by the
correlation and distance-transform techniques instead. The wide angle frames
are there on purpose: on that camera the difference between an exact rigid
rotation and a uniform pixel shift reaches 9.89e-2 pixels for a 50 pixel total
offset, linear in the offset. The hermetic writer tests build their own minimal
kernels and do not depend on this instrument's holdings, but the
angular-velocity measurement quoted above was made against the real
reconstructed kernel ``04002_04009ra.bc``.

**Simulator guard scenes.** The ``full_frame_cameras`` scene class (see
:ref:`sim-full-frame-cameras`) holds five scenes of this instrument, each at the
full 1024 px frame. The offsets lie within the range of real pointing errors on
each camera, most of them near its upper end. The narrow angle scenes plant the
measured twist of +0.0115 degrees, and the wide angle scenes -0.0115 degrees.

- ``coiss_nac_star_field``: a raw narrow angle star field, 18 stars of V 8.7 to
  11.4 at 2 s through CL1+IR3, as the real frame it follows was taken, offset
  39 px. Through CL1+IR3 the simulator dims each star by the filter's throughput
  for sunlight, 22 times, which puts the stars 0.3 mag below the brightness real
  CL1+IR3 frames show for a star of B-V 0.65 (see **Star zero points** above). The
  star-field technique matches the catalog against the 30 brightest sources it
  detects, and the frame's cosmic rays crowd the faint stars out of that list, so
  it returns spurious on every draw. With the cosmic rays turned off it finds the
  offset to 0.02 px, hot pixels and all. The single-star and refinement
  techniques carry the answer, 0.01 to 0.27 px off. The fused answer lands
  0.008 to 0.26 px off on 21 of the 24 distinct draws. On random seed 909 and
  noise seeds 2505 and 2606 the single-star technique also returns spurious,
  the refinement has no start, and the frame fails.
- ``coiss_calib_nac_disc``: a calibrated narrow angle frame of a moon 280 px
  across, offset 57 px, as bright as Dione in a real frame at 34 degrees phase.
  The answer lands 0.23 px off, toward the Sun, where the navigator's Lambert
  template meets the lunar-Lambert surface (see :ref:`sim-photometric-laws`).
- ``coiss_wac_disc``: a raw wide angle frame of a moon 128 px across, offset
  13 px, as bright as Rhea in a real frame taken through the same filters at the
  same 5 ms exposure. The disc correlation finds the offset to 0.25 px, and the
  frame lands 0.29 px off at medium confidence on every draw.
- ``coiss_calib_wac_star_field``: a calibrated wide angle star field, 95 stars
  of V 7.4 to 10.4 at 26 s, offset 12 px. The answer lands 0.01 to 0.02 px off.
- ``coiss_calib_wac_star_field_large_offset``: the same field with the offset at
  the largest real per-axis extent, 12.4 px. Both star techniques find the
  offset to within 0.06 px, but an answer within 1 px of the 13 px search limit
  has its confidence set to zero, so the frame is refused. The scene's expected
  block holds the failure.

**Simulator ring guard scenes.** The ``dense_rings`` scene class (see
:ref:`sim-dense-rings`) holds six full-size narrow angle frames of the main
rings. Each has a pointing error of 21 to 34 px and the camera's measured twist
of 0.0115 degrees, with roll fitting off as the camera ships.

- ``keeler_gap_unlit_ansa`` draws the Keeler gap on the unlit face, 28 degrees from
  the ansa, from 250,000 km, beside 453 one-kilometer bins of a radial profile measured
  on a library frame. The radial scale at the frame center is 1.46 km/px and the gap is
  25 px wide. Its edges curve with a radius of about 7,000 px, bending 24 px across
  the frame. The ring albedo of 0.90 puts the brightest bin and the median bin at the
  frame's measured I/F. The detector settings are not the frame's. The scene is shot
  through CL1+CL2 for 0.56 s, the median exposure of real frames of the unlit face of
  the C to A rings at this ring opening, Sun elevation, and phase. The edge fit lands
  1.591 to 1.617 px off at 30.2 to 32.1 times its reported sigma.
- ``a_ring_edge_f_ring`` draws the outer A ring at 10 km/px from its unlit face, with the
  observer 18 degrees from the ring plane, the Sun 26.7 degrees above it on the other side, and
  a phase of 156 degrees. The F ring lies 344 px outside the A ring's edge, and the Encke
  gap's central ringlet sits inside the gap. The F ring is the core, the two strands, and the
  three-Gaussian dust envelope of ``f_ring_dusty_halo`` with a third strand 42 km inside the
  core's centroid, drawn on the image alone: none of it is in the ring catalog or the
  navigator's view. Its optical depths were solved on a render of ``f_ring_dusty_halo`` whose
  line of sight meets the F ring core 49.5 degrees below the ring plane, with the Sun 26.7
  degrees above it, the Sun elevation used here, so its brightness here follows from them.
  Saturn's shadow ends about 123,700 km from the planet's center, short of the frame. The
  stacked profile peaks at I/F 0.16, 4.0 times the A ring bulk's I/F of 0.041, and the
  envelope peaks at 0.97 times it. The scene is shot through CL1+CL2 for 0.82 s, the median
  exposure of the most common filter combination among real full-frame frames of the unlit
  face at this ring opening, Sun elevation, and phase; the F ring's core clips in 1,616
  pixels. The core and each strand carry two kinks, whose amplitudes, widths, and
  longitudes are illustrative. The edges bow 100 px across the frame. The edge fit lands
  0.598 to 0.607 px off, mostly along them, at 16.4 to 16.6 times its reported sigma, on
  every draw. It is a success at medium confidence on 6 draws and high confidence on 18.
  The committed draw lands at the same error with the F ring and its kinks removed.
- ``a_ring_low_opening`` draws the same cataloged edges, with an illustrative F ring
  and Encke ringlet of its own, at a ring opening of 2.5 degrees.
  The edges become nested hairpins about the ansa, and along their arms the
  rings' radial direction is squeezed to about a twentieth of its length. The
  Keeler gap, 3.7 px wide at the ansa, is under a pixel wide over most of its arc.
  The frame succeeds at medium confidence on every draw, 0.081 to 0.083 px off at
  0.15 to 0.16 times its reported sigma. The annulus correlation is the only
  technique in the consensus.
- ``maxwell_hidden_eccentricity`` draws the Maxwell ringlet with its measured
  eccentricity while the navigator's orbit for it is circular. The fit follows the
  drawn ringlet, about 5 px inward of the circular orbit, and lands 5.669 to 5.671 px
  off. It flags the answer spurious on every draw, and the ensemble refuses the frame.
- In ``b_ring_saturated_plateau`` a 2 s exposure through CL1 and CL2 saturates the B ring
  into a flat plateau beside the Huygens gap, with the Herschel and Russell gaps in the
  Cassini Division beyond it. The exposure is the median of the real frames of these
  edges whose B ring reads the saturation level. In the frame, 77% of the pixels read it.
  The edge fit lands 3.768 to 4.448 px off at 110 to 156 times its reported sigma.
- ``huygens_gap_catalog`` takes the Huygens gap region at 2 km/px straight from the
  ring catalog in km, with every radial and inclination mode of its edges, and draws
  it in perspective from 333,000 km. The edge fit lands in two groups. On 18 of the 24
  draws, including the committed one, it lands 0.937 to 0.942 px off, at 13.9 to 15.1
  times its reported sigma, a sigma of about 0.065 px. On the other 6 draws it lands
  4.542 to 4.543 px off, at 98.9 to 99.5 times its reported sigma, a sigma of about
  0.046 px. The committed draw's error lies along the direction in which these arcs
  determine the fit least. The structure that the navigator
  is never told about moves the answer along that line: with the twist removed it
  lands 2.6 px off on the other side, with the ringlets' inclination modes removed
  (the navigator leaves them out, as the production ring model does) 4.3 px off, and
  with both removed 5.6 px off.

The perspective projection is written in the simulator and tested against the ring
geometry that oops computes for a real frame. For W1592117070, a wide-angle view
of the main rings from 1.1e6 km at B = 27.5 degrees, the view built from oops's
ring center pixel, opening angle, range, and pixel scale, with only the node angle
fitted, places ring radii within 0.023 px RMS of oops's, measured in image pixels
through the local radial scale, and ring longitudes within 0.008 px RMS, measured as
arc length in the ring plane after removing one constant longitude offset. Both
comparisons set oops's lens distortion aside. An orthographic projection
fitted to the same radii, its center, opening angle, node, and scale all free,
leaves 3.7 px RMS and 17 px at most. Keeping the simulator's geometry apart from
the code used by the production ring model means that a geometry error in that
code cannot cancel out of every simulated test.

Turning a frame about the boresight slides a curved ring edge along itself by
about the twist angle times the edge's radius of curvature on the sky. For the A
ring edge beside the F ring, at 10 km/px and a ring opening of 18 degrees, that is
about 0.26 px, and the navigator's reported sigma leaves it out. The twist is not what
puts these scenes above three sigma. Without it they sit at 28.3 sigma (the A ring
edge beside the F ring), 5.5 sigma (the saturated B ring), 25 sigma (the Keeler
gap), 17 sigma (the low opening), and 144 sigma (the hidden eccentricity). Where the along-edge answer
is weakly determined, as at the Keeler gap, the twist moves it by more than a
slide would, in a direction that depends on the twist's sign. Rendering and
navigating one of these frames takes 6 to 40 seconds.

**Mixed-defect guard scenes.** Two narrow angle scenes in the ``mixed_defects``
scene class (see :ref:`sim-mixed-defects`) carry the raw chain with the defects
real frames of this camera carry together:

- ``coiss_nac_lossy_moon`` is a moon frame passed through the 12-to-8-bit downlink
  table and lossy compression. In the metadata indexes of COISS_2010, COISS_2023,
  COISS_2050, and COISS_2068, every lossy frame of either camera is an 8-bit
  frame, and lossy labels give no count of lost lines. The simulator's codec steps
  every frequency alike, so its step is illustrative. The step is set by one
  figure, the contrast across block edges inside the disc divided by the contrast
  inside the blocks. Three real lossy Rhea frames show 1.04, 1.10, and 1.51, a mean
  of 1.22, and the scene's 64 DN step gives 1.12 to 1.27. The figure depends on how
  much fine detail each disc carries, so the step follows all three frames rather
  than the one the scene copies, which shows the sharpest block edges. Steps of 80
  and 128 DN give 1.25 to 1.43 and 1.60. The step zeroes more of the fine detail
  than the real frames lose. The brightest 1% of the disc reads the same DN as on
  the real frame the scene follows. The scene seeds only the noise, so it has 24
  distinct draws, and the fused answer lands 0.33 to 0.34 px off over them, toward
  the Sun, where the navigator's Lambert template meets the lunar-Lambert surface.
  The table and the compression are realistic but left the answer where it was on
  a white Lambert surface with a 128 DN step: the fused answer landed 0.043 to
  0.054 px off, and 0.046 to 0.057 px off with either one removed. So the scene
  shows that the navigator is unaffected by them.
- ``coiss_nac_stars_moon_lost_lines`` is a frame of stars and a gibbous moon that
  lost its last 41 lines and several groups of whole lines down the frame, and whose
  scene drifts 2 px during the exposure. It follows two real frames, one that lost
  its last 41 lines and one that lost 43 lines in six groups of 4 to 11 lines. The
  scene draws groups with ``downlink_gaps`` at this camera's measured sizes,
  clustering, and partial lines (see **Lost lines** above), with a mean of six
  groups. Neither real frame lost line ends to the compressor, and with the
  compressor on the scene's draws lose none either, so the scene leaves it off. The
  committed seed loses seven groups and 50 lines in two clusters, as the real frame
  lost four of its six groups in one cluster, and four of the groups cross the
  disc, as the real groups crossed the planet. The truncated lines hold dark sky,
  as they do on the real truncated frame. The scene runs the real frame's 3.8 s
  through its CL1+UV3, where the simulator dims the stars 74 times, so only the
  brightest two stand well above the noise. It reads out at the real frame's gain
  state, which the simulator catalogs at 13 e-/DN where the real frame's label says
  12 e-/DN, so a DN in the scene holds 1.08 times the charge it does in the real
  frame. Its moon shades with the default lunar-Lambert law, and its albedo, 0.178,
  is set from the real frame's raw DN. Both frames are measured the same way: the 99th percentile of the
  raw DN over the pixels on the disc, with the real frame's disc placed at its
  verified pointing, and with lost and saturated pixels left out. The disc reads
  1,148 DN in the scene and 1,147 DN in the real frame. The albedo stands in for
  Iapetus's two-tone surface, whose bright side sets the 99th percentile. The fused
  answer lands 0.032 to 0.36 px off over 24 draws, at high confidence on 14 of them
  and medium on 10, and follows the star refinement. The disc correlation lands
  0.074 to 0.17 px off, toward the Sun, where the navigator's Lambert template meets
  the lunar-Lambert surface (see :ref:`sim-photometric-laws`). On the committed seed
  the disc correlation, which treats the lost lines as zeros, lands 0.16 px off,
  against 0.074 px without the groups, and the stars hold the fused answer at
  0.14 px either way. The hot pixels and cosmic rays crowd the faint stars out of
  the sources the star-field technique matches, so it returns spurious on every
  draw. On 5 of the 16 random seeds, the committed seed among them, lost groups
  across the disc would move the blob's centroid by more than 1% of the radius, and
  the blob technique drops the body. On the other 11 it lands 9.3 to 11.3 px off
  the gibbous disc without flagging it.

**Unit tests.** ``tests/spindoctor/inst/test_inst_cassini_iss.py`` covers the
config-block selection, the shutter-mode property, and the metadata surface.

**Body disc refinement against star solutions.** The body disc technique refines its
final pass on a high-pass surface (see :doc:`../dev_guide_techniques_body_disc`). That
refinement was measured on 69 narrow-angle and 6 wide-angle frames with strong star
solutions, each compared with a half-pixel window around the integer peak.

- **Narrow-angle camera.** The median per-axis error of the disc answer falls from
  0.29 / 0.30 px to 0.23 / 0.23 px. The median distance from the star solution moves from
  0.467 to 0.470 px, the mean falls from 0.747 to 0.634 px, and the largest rises from
  5.21 to 6.20 px. 42 frames improve by more than 0.05 px, and 15 get worse by as much.
- **Wide-angle camera.** The high-pass refinement is worse overall: the median distance
  from the star solution rises from 1.79 to 2.77 px. Two of the six frames are saturated,
  with spill around the body, which is the structure the refinement handles worst:
  W1568165771_2 goes from 1.70 to 2.80 px, and W1568166187_2 from 1.79 to 2.79 px.

PDS4 hooks
==========

This dataset is the reference implementation, and implements every hook.

* ``pds4_bundle_template_dir`` reads ``config.products.pds4.<key>.template_dir`` and resolves a
  relative name against ``src/spindoctor/cli/pds4/templates/``.
* ``pds4_bundle_name``, ``pds4_bundle_version``, ``pds4_information_model_version``,
  and ``pds4_schemas`` read ``config.products.pds4.<key>.bundle_name``, ``bundle_version``,
  ``information_model_version``, and ``schemas``.  The shipped ``coiss_saturn`` entry
  gives the schemas of the ``pds``, ``disp``, ``geom``, and ``cassini`` dictionaries.
  The last is the Cassini mission dictionary, whose namespace the data label declares
  for its mission area.
* ``pds4_required_templates`` names the templates each pass renders and the files it
  copies, and ``pds4_user_guide_file_name`` names the bundle's user guide in the
  template directory; each subclass names its own bundle's guide.
* ``pds4_bundle_path_for_image`` maps ``N1234567890`` to
  ``1234xxxxxx/123456xxxx/``, raising on a name shorter than 11 characters
  rather than returning an empty string a caller would concatenate into a
  malformed path.
* ``pds4_path_stub`` appends the LID part, which moves the camera letter to a
  lowercase suffix: ``N1454725799`` becomes ``1454725799n``.
  ``pds4_lid_part_to_image_name`` inverts exactly that transform.
* The four LID and LIDVID builders share the same LID part and differ only in
  the ``browse`` / ``data`` collection; a LIDVID is its LID at the bundle's version.
* ``pds4_template_variables`` emits the camera width, the three exposure
  times from the navigation metadata, the product LIDs and LIDVIDs, and roughly
  sixty ``cassini:`` namespace variables read straight from the PDS3 index row.

The five hooks that read configuration take the entry under the dataset's
``PDS4_CONFIG_KEY``, written ``<key>`` above. The Cruise and Saturn subclasses set it
to ``coiss_cruise`` and ``coiss_saturn``. ``DataSetPDS3CassiniISS`` itself leaves it
as None, so those five hooks and ``pds4_user_guide_file_name`` raise
``NotImplementedError`` there, and ``sd_create_bundle``
(:doc:`/user_guide/user_guide_pds4_bundle`) refuses the undivided ``coiss`` dataset
before it runs a pass. A bundle belongs to one of the two halves, not
to both.

The package ships only the ``coiss_saturn`` entry and its ``cassini_iss_saturn_1.0``
template directory. To build a cruise bundle, supply a ``pds4.coiss_cruise`` entry and a
template directory.

Backplanes, mosaics, and statistics
===================================

**Backplanes.** Nothing instrument-specific. The stage reads the recorded
C-matrix through the shared pointing ladder, and since rotation fitting is off
for this instrument, its records carry a usable C-matrix and take the matrix
path rather than the offset fallback.

**Mosaics.** Nothing instrument-specific.

**Statistics.**
:func:`~spindoctor.cli.stats.report_sections.add_botsim_section` pairs
``N``/``W`` rows sharing a ten-digit number and reports the disagreement
between the two frames of one simultaneous exposure, as a consistency check.
:func:`~spindoctor.cli.stats.report_sections.resolve_offset_limit` picks the
config section from ``_CALIB`` in the image name and the detector from the
name's leading ``N`` or ``W``, then indexes the size-keyed table with the
recorded image height. The report's image-name rule is
``stem.split('_', 1)[0]``, so ``N1454725799_1_CALIB.IMG`` reduces to
``N1454725799``.

Open items
==========

* Every value marked ``# PLACEHOLDER`` in ``config_205_instruments_coiss.yaml``: the
  calibrated block's ``blank_max_if`` and ``noisy_threshold_if``, and the magnitude-offset
  tables on all four detector entries.
* ``from_file`` carries a TODO noting that the ``np.min`` / ``np.max`` debug
  line is slow even when debug logging is off, because the arguments are
  evaluated before the level is checked.
* ``star_min_usable_vmag`` has a wide angle branch that returns the same value
  as the narrow angle fall-through; it is a placeholder for a bright-end cutoff
  that has not been needed yet.
* The wide angle limiting-magnitude anchor rests on a very small cohort.
* The PSF of ``IR5+CL2`` is unmeasured, and the narrow angle width law is a prediction
  for every combination without a measurement, with the largest uncertainty in the
  ultraviolet.
