=================================
The Per-Image Metadata Document
=================================

Overview
========

The navigation pipeline records what it did to an image in one metadata document, almost
always as a JSON file written under the navigation results root, named after the image
with a ``_metadata.json`` suffix, beside the ``_summary.png`` picture of the same image.
The one image whose metadata document is returned to the caller without being written to
disk is described under `Early return`_. The metadata document is the pipeline's
authoritative record of what happened to that image: the measured
pointing offset and its uncertainty, the corrected camera attitude, every technique's
individual answer, every extracted feature and whether it was used, the image-quality
verdict, and the record of what the run was made of. A feature is one thing in the image a
model predicted and expects to be matched: one star, one arc of a body's limb, one ring
edge, and so on. The metadata document is read by the backplane generator, the
reprojection and mosaic tools, the PDS4 bundle builder, the metadata consolidator, the
results index, and the C-kernel writer, and it is meant to be read directly by users as
well.

This chapter specifies the file exactly: every key that can appear, its type, its
meaning, when it is present and when it is absent, and one complete example of each
structure a metadata document can take. ``sd_offset`` writes the file, in autonomous
runs and in manual navigation alike; see :doc:`user_guide_navigation_running`. A unit
test compares this chapter's examples against what ``sd_offset`` actually writes, so
the chapter and the program cannot silently drift apart.

Keys are written here in the form ``block.key`` when it helps to say where a key
sits: ``provenance.spice_kernels`` is the ``spice_kernels`` key inside the
``provenance`` block.

Serialization
-------------

The file is UTF-8 JSON with two-space indentation. Keys appear in the fixed order
shown in the examples. Non-finite floats never appear in the file: ``+inf`` is
written as the finite sentinel ``1.0e9``, ``-inf`` as ``-1.0e9``, and NaN as
``1.0e9`` as well. A NaN here only ever comes from a degenerate variance, and
writing it as ``0.0`` would read as zero-variance certainty, the opposite of the
truth. A value equal to the sentinel therefore means "unbounded, no information",
never a measured billion of anything.

The top-level ``offset`` is written exactly as the navigation computed it, with no
rounding, and no sentinel can appear in it. A non-finite offset would be arithmetic
gone wrong inside the pipeline, and the navigation refuses such a value where the
offset is formed rather than writing it to the file.

The offset convention
---------------------

Everything in this file uses the ``(v, u)`` pixel convention: ``v`` is the row
(line) coordinate and ``u`` the column (sample) coordinate. An offset is a pair
``[dv, du]`` with the meaning: if the SPICE-predicted position of a feature is
``(v, u)``, its actual position in the image is ``(v + dv, u + du)``.

.. _rotation-about-the-boresight:

A camera can also turn slightly about its line of sight, which turns the whole scene
in the image. When rotation fitting is on for the camera, the navigation measures that
turn too and records it as ``rotation_deg``. A positive angle turns from ``+v`` toward
``+u``. The turn is about the **boresight**, the point in the image where the camera's
optical axis lands. The camera's field-of-view model places that point, including any
distortion the model describes, and it need not be the middle of the image.

The offset then comes first and the turn after it. A feature predicted at ``x`` is
found at ``B + R (x - B + offset)``, where ``B`` is the boresight and ``R`` turns by
``rotation_deg``. Every technique states its offset this way, so the offsets of
different techniques compare directly. With no rotation this is the rule above.

The offset is a correction **relative to the SPICE kernels that were furnished when
the image was navigated**. Those kernels are named in the same file, under
``provenance.spice_kernels``. Read against a different set of kernels the offset
means something else, which is why the corrected attitude in ``pointing.cmatrix`` is
the value a consumer should normally use: it already carries the correction, and it
stands on its own.

A position the pipeline states -- the ``(v, u)`` above, a star position in a
navigation log, a predicted body center -- is written in pixel-corner
coordinates in the image frame, measured from the image's upper-left corner, so
a whole number falls on the boundary between two pixels and the center of row
``n`` is ``n + 0.5``. A star at ``v = 64.5`` sits in the middle of row 64.
Positions are measured in the image itself, not in the padded frame the
navigation searches, so something just outside the image is stated outside the
image's range: past the top or left edge that is a negative coordinate, and past
the bottom or right edge it is a coordinate larger than the image is wide or
tall. See :ref:`coordinate-systems`.

The same measured offset appears twice, at two precisions:

* The top-level ``offset`` key holds the **full-precision** value, exactly as the
  navigation computed it. Downstream geometry work (backplanes, mosaics) reads this
  one.
* The ``offset_px`` key inside ``navigation_result`` holds the same value **rounded
  to 4 decimals**, the display form used in reports and logs.

Metadata document structures
============================

A metadata document takes one of four structures. Which one an image gets depends on
how far the pipeline carried it:

**Navigated**
    The image loaded and the navigation ran to completion. The metadata document
    has a full ``navigation_result`` block. The top-level ``status`` is the
    navigation outcome: ``success``, ``failed``, or ``conflicted``. This structure
    covers failed navigations too. A failure still records what is known about the
    exposure from the image itself, such as its exposure times and filters, and
    also every technique that ran, the feature inventory, the image classifier, the
    provenance record, and the ``pointing`` and ``times`` blocks when the attitude
    was computed. The offset and its uncertainty are absent on every failed
    navigation.

**Load error**
    The image file could not be read, or SPICE coverage was missing for its epoch,
    so no observation ever existed. ``status`` is ``error``, ``status_error`` says
    which kind, ``status_exception`` and ``status_traceback`` carry the failure, and
    there is no ``navigation_result``. The ``observation`` block is limited to what
    was known about the image before anything tried to open it.

**Internal error**
    Navigating the image raised an exception the navigation does not turn into a
    result, or the run faulted before the image's own log section opened. The same
    keys as the load-error structure, with ``status_error`` ``internal_error``, the
    exception's type and message in ``status_exception``, and its traceback in
    ``status_traceback``. The ``observation`` block is again limited to what was
    known before the image was opened, since an observation that has raised is not
    consulted again.

**Early return**
    ``sd_offset`` refused the request before reaching the image, because the
    image's results-path stub would have placed its per-image log outside the log
    root. Such a metadata document is **returned to the caller**, and recorded in
    cloud-task results, but is **not written to disk**: there is no per-image
    results location to write it to.

Top-level keys
==============

.. list-table::
   :header-rows: 1
   :widths: 22 14 14 50

   * - Key
     - Type
     - Present in
     - Meaning
   * - ``status``
     - string
     - all
     - ``success``, ``failed``, or ``conflicted`` for a navigated metadata
       document, where the ``status`` key inside ``navigation_result`` repeats
       it. ``error`` for the load-error, internal-error, and early-return
       structures.
   * - ``status_error``
     - string
     - error structures
     - Machine-readable error class; see the vocabulary below. Never present on
       a navigated metadata document, whose discrete reason is the
       ``status_reason`` key inside ``navigation_result``.
   * - ``status_exception``
     - string
     - error structures
     - The exception or refusal message as text. Free text, for people to
       read.
   * - ``status_traceback``
     - string
     - load error, internal error
     - The traceback of the exception named in ``status_exception``, as the
       interpreter renders it, newlines and all. A chained exception brings its
       chain with it. It is present on the two error structures written to disk,
       so a failure can be diagnosed from the metadata document alone. An
       early-return metadata document has none: it refuses a request rather
       than fails on one.
   * - ``observation``
     - object
     - all
     - The image's identity and what its instrument states about it; see
       `The observation block`_.
   * - ``navigation_result``
     - object
     - navigated
     - The full navigation outcome; see `The navigation_result block`_.
   * - ``grouping``
     - object
     - navigated, when run with ``--group``
     - Present only for an image navigated as a member of a group. ``partners`` lists
       the other members, each with its ``image_name`` and ``camera``. ``consistency``
       has one entry for each partner navigated earlier in the group, when both
       navigations succeeded: ``partner_image_name``, and the difference between this
       image's attitude correction and the correction predicted from the partner's, once the
       partner's is carried through the fixed rotation between the two camera frames. That difference is given
       as ``cross_boresight_urad`` (the part that shifts the image, in microradians),
       ``about_boresight_urad`` (the part that twists it), and ``cross_boresight_px`` (the
       shift in this camera's pixels). The list is empty for the first member of a group,
       for an image whose navigation did not succeed, and for one that fitted a camera
       rotation, which records no corrected matrix to compare; a partner of that kind
       is skipped.
   * - ``timing``
     - object
     - all
     - Run timing and memory usage: ``start_iso8601`` and ``end_iso8601`` (UTC
       8601 strings with a ``Z`` suffix, microsecond precision),
       ``elapsed_s`` (float seconds), and ``peak_memory_bytes`` (integer or
       null).
       For a load-error metadata document the window ends at error time. The peak is
       the largest resident size the navigating process reached while this
       image was being navigated. Use it to size a worker to the images it will
       handle. It is a sizing figure and not a limit: a container's memory limit
       is accounted separately from a process's resident size. A process that
       navigates a single image reports that image's whole memory usage. A
       process handling several reports what it reached while each ran, measured
       from a floor that includes what earlier images left resident. It is null
       where the operating system publishes no peak, and where the measurement
       could not be reset ahead of this image.
   * - ``offset``
     - array
     - navigated
     - The full-precision ``[dv, du]`` offset in pixels. Present exactly when
       the navigation produced an offset: on ``success`` and ``conflicted``
       metadata documents, absent on ``failed`` ones.
   * - ``confidence``
     - number
     - navigated
     - The full-precision calibrated confidence in ``[0, 1]``; ``0.0`` on a
       failed navigation. The rounded display form is the ``confidence`` key
       inside ``navigation_result``.

The status_error vocabulary
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Value
     - Meaning
   * - ``missing_spice_data``
     - The image load raised a SPICE error indicating missing kernel
       coverage for the image epoch (the message carried
       ``SPICE(CKINSUFFDATA)``, ``SPICE(SPKINSUFFDATA)``, or
       ``SPICE(NOFRAMECONNECT)``). Written to disk.
   * - ``image_read_error``
     - The image could not be read for any other reason, such as a corrupt or
       unreadable file. Written to disk.
   * - ``internal_error``
     - Navigating the image raised an exception the navigation does not turn
       into a result: while assembling the provenance record or the navigation
       context, while computing the corrected pointing, while drawing the
       summary picture, or before the image's own log section opened.
       ``status_exception`` carries the exception type and message,
       ``status_traceback`` carries the traceback, and the run goes on to the
       next image. The summary picture is not written, except when the fault
       arose in writing the metadata document itself, after the picture. A
       model or technique that raised is recorded differently, as
       ``status_reason`` ``internal_error`` on a ``failed`` metadata document.
       Written to disk.
   * - ``invalid_results_path_stub``
     - The image's results-path stub would have placed its per-image log
       outside the log root. Early return; not written to disk.

The observation block
=====================

The block has two parts.

The first six keys below identify the image: where it was read from, what it is
called, which instrument and camera took it, the shutter mode, and the pixel
dimensions of the data. These are the identity keys, and they are written on every
structure of metadata document that knows them.

The rest are what the image's instrument states about it: the identifiers of its
spacecraft and camera, and metadata about the exposure, such as its times and its
filters. Those are present on every navigated metadata document, successful or
failed, whether or not a ``pointing`` block was recorded. A load-error or
internal-error metadata document carries none of them. Which of the keys below an
instrument records, and what each holds for it, is in the Metadata fields section of
that instrument's chapter under :doc:`/user_guide/instruments/instruments`; a key an
instrument does not record is absent. An instrument may also record what the image
itself states, in a ``label_metadata`` block of its own; that section of its chapter
lists its keys, and the table below does not repeat them.

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Key
     - Type
     - Meaning and presence
   * - ``image_path``
     - string
     - Where the run read the source image from: its URL when the holdings
       are remote (``gs://...``, ``https://...``), its absolute path when they
       are local. Never the local cache copy of a remote image, which is
       transient and private to the machine that made it. Present on navigated,
       load-error, and internal-error metadata documents. An early-return
       metadata document has none, because no image was ever resolved.
   * - ``image_name``
     - string
     - Basename of the source image file. Same presence as ``image_path``.
   * - ``instrument``
     - string
     - The name of the instrument that took the image, as SpinDoctor names it
       (``coiss``, ``vgiss``, ``gossi``, ``nhlorri``, or ``sim`` for a
       simulated image), or ``unknown`` when the instrument could not be
       identified. Always present, in every structure.
   * - ``camera``
     - string
     - The camera that took the image, as the instrument names it (``NAC``,
       ``WAC``, ``SSI``, ``LORRI``). On a navigated metadata document it comes
       from the loaded image and is always present. On a load-error metadata
       document the image was never opened, so the value falls back to what the
       PDS3 index table recorded when the image was enumerated. Reading that
       table needs no SPICE and never opens the image, so a frame whose
       navigation failed for want of a kernel is still attributed to its camera.
       The fallback is therefore available only when that table supplied it: an
       image navigated by explicit path, rather than enumerated from the PDS3
       index table, has none.
   * - ``shutter_mode``
     - string
     - The shutter mode the image was taken in, for an instrument whose label
       carries one. Omitted for an instrument whose labels carry no such field,
       and on load-error and internal-error metadata documents.
   * - ``image_shape``
     - array
     - ``[v, u]`` pixel dimensions of the loaded image data, as two integers.
       Present only on navigated metadata documents: on the error structures no
       pixel data was ever read.
   * - ``instrument_host_lid``
     - string
     - The PDS4 context identifier of the spacecraft that carried the
       camera.
   * - ``instrument_lid``
     - string
     - The PDS4 context identifier of the camera.
   * - ``start_time_utc``, ``midtime_utc``, ``end_time_utc``
     - string
     - When the exposure began, its midpoint, and when it ended, as UTC
       timestamps to the millisecond.
   * - ``start_time_et``, ``midtime_et``, ``end_time_et``
     - number
     - The same three instants in TDB seconds past J2000, unrounded. When
       the ``times`` block is present, its ``start_et``, ``midtime_et``, and
       ``stop_et`` hold these same values.
   * - ``exposure_start_sclk``, ``exposure_midtime_sclk``, ``exposure_end_sclk``
     - string or null
     - The spacecraft clock reading at the start of the exposure, at its
       midpoint, and at its end, as the mission's clock kernel writes a time:
       the clock partition, a slash, then the count. A reading is null when
       the clock kernel does not cover that time. When the ``times`` block is
       present, its ``sclk_start``, ``sclk_midtime``, and ``sclk_stop`` are
       the same readings.
   * - ``spacecraft_clock_start_count``, ``spacecraft_clock_stop_count``
     - string or null
     - The start and stop counts recorded in the image label, as text exactly as
       the label spells them, without a partition. A count is null when the
       label does not give it; an image with no label takes a count from its own header
       where the instrument's header carries one. What each count marks depends on
       the instrument, so it can differ from the exposure's own clock readings.
   * - ``exposure_time``
     - number
     - Exposure duration in seconds.
   * - ``filters``
     - array
     - The names of the filters the image was taken through, as strings, one
       per filter wheel; an empty array for a camera that has no filters.
   * - ``label_metadata``
     - object
     - What the image itself states about the exposure, for an instrument
       that records it, under the names that instrument's data dictionary
       gives those quantities. Its keys, their meanings, and their units are
       listed in that instrument's chapter.

The navigation_result block
===========================

This block holds the navigation outcome. Every key below is always present unless
marked conditional.

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Key
     - Type
     - Meaning
   * - ``status``
     - string
     - ``success``, ``failed``, or ``conflicted``. Identical to the
       top-level ``status``.
   * - ``status_reason``
     - string
     - The discrete reason for the outcome, from the vocabulary listed below.
       The top-level ``status_error`` classifies a failure that happened before
       navigation began; this key explains the outcome of a navigation that
       ran, including its success modes.
   * - ``offset_px``
     - array or null
     - ``[dv, du]`` rounded to 4 decimals; ``null`` on a failed
       navigation. The full-precision value is the top-level ``offset``.
   * - ``sigma_px``
     - array or null
     - Per-axis 1-sigma marginal uncertainty ``[sigma_dv, sigma_du]`` in
       pixels, from the square roots of the combined covariance diagonal;
       rounded to 4 decimals; ``null`` on failure.
   * - ``sigma_along_unobservable_px``
     - number or null
     - Set only when the fit constrained one direction and left the
       perpendicular direction unmeasured; see `One-axis results`_. The
       uncertainty along that unmeasured direction is unbounded, so the value
       written is the ``1.0e9`` sentinel. ``null`` when both directions were
       measured, and on failures.
   * - ``confidence``
     - number
     - Calibrated confidence in ``[0, 1]``, rounded to 3 decimals; ``0.0``
       on failure. The full-precision value is the top-level
       ``confidence``.
   * - ``confidence_provisional``
     - boolean
     - Always ``true``: a literal marker that confidence values and
       ``confidence_rank`` tiers are calibrated against simulated
       planted-truth recovery only and must not be read as probabilities
       of real-image accuracy. It stays ``true`` until a calibration
       against real-image error measurements lands.
   * - ``confidence_rank``
     - string
     - Five-bucket rank: ``high``, ``medium``, ``low``, ``conflicted``, or
       ``failed``. A frame earns a tier only when its confidence is at least
       that tier's minimum and its offset uncertainty is no larger than that
       tier's maximum, so a precise-but-doubtful fit and a confident-but-loose
       fit both fall short. The thresholds are configurable; see
       :doc:`user_guide_configuration`.
   * - ``covariance_px2``
     - array or null
     - The combined covariance as nested row lists, entries rounded to 4
       decimals; ``null`` on failure. **2x2** (units pixel\ :sup:`2`) for a
       translation-only result; **3x3** when a camera rotation was fitted,
       with the third row and column carrying the rotation terms. The same
       2x2-vs-3x3 rule applies to every ``per_technique`` covariance.
   * - ``rotation_deg``
     - number
     - *Conditional.* The fitted camera rotation in degrees, rounded to 3
       decimals, about the boresight (see :ref:`the offset convention <rotation-about-the-boresight>`).
       Present only when rotation fitting ran and produced a rotation; absent
       otherwise.
   * - ``sigma_rotation_deg``
     - number
     - *Conditional.* 1-sigma uncertainty of the fitted rotation in
       degrees, rounded to 3 decimals; same presence rule.
   * - ``techniques_used``
     - array
     - Sorted names of every technique that produced a result, listed once
       each, whether or not its answer was used. An answer that never became a
       candidate for the combination, such as one the technique marked
       ``spurious``, is listed here and is not listed in
       ``excluded_from_consensus``, so absence from that list does not by itself
       mean an answer formed the reported offset.
   * - ``excluded_from_consensus``
     - array
     - Sorted names of the techniques whose usable answers were left out when
       the answers were combined: outliers rejected against a consensus of
       several techniques, or the runner-up answer on a conflicted result.
       Empty when every usable answer contributed.
   * - ``matched_star_count``
     - integer or null
     - How many different catalog stars the star techniques that formed the
       reported offset matched to the image. ``1`` means the offset rests on a
       single star; see `Single-star results`_. ``0`` when the offset rests on
       no star, and ``null`` on a failed navigation and on an offset an operator
       chose by hand. A frame can carry more
       star features than this, because a star that is predicted but not
       found, or found by a technique whose answer was set aside, is not
       counted.
   * - ``feature_count_by_type``
     - object
     - Map from feature-type name (see `Feature inventory entries`_) to the
       number of features of that type that were **passed to the techniques**.
       Features dropped for low reliability are not counted. A feature type
       that has no surviving features is simply absent, and a metadata document
       can carry an empty object here.
   * - ``per_technique``
     - array
     - One entry per technique result; see
       `Per-technique entries`_. This includes answers that did not contribute to
       the reported offset. An answer set aside as an outlier is named in
       ``excluded_from_consensus``; an answer that marked itself ``spurious`` is
       not, because it was never a candidate for the consensus.
   * - ``feature_inventory``
     - array
     - One entry per extracted feature, whether it was used or dropped; see
       `Feature inventory entries`_.
   * - ``image_classifier``
     - object
     - The image-quality classifier's verdict; see
       `The image_classifier block`_.
   * - ``provenance``
     - object
     - What the run was made of; see `The provenance block`_.
   * - ``pointing``
     - object
     - *Conditional.* The recorded camera attitude; see
       `The pointing block`_. Present whenever the image's attitude could be
       computed, on failed navigations too. It is absent for a spacecraft that
       has no SPICE camera-frame mapping, which includes simulated images, and
       when the attitude computation itself failed. Such a failure is written to
       the log and never stops the navigation.
   * - ``times``
     - object
     - *Conditional.* The exposure epochs the attitude belongs to; see
       `The times block`_. Present exactly when ``pointing`` is present.

The status_reason vocabulary
----------------------------

The full set of values. ``ok``, ``rank_1_only``, and ``single_star_only`` accompany
``status`` ``success``. ``conflicted_techniques`` and ``body_shape_lock_suspect``
accompany ``conflicted``. Every other value accompanies ``failed``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Value
     - Meaning
   * - ``ok``
     - Normal success.
   * - ``rank_1_only``
     - Success along one direction only, with the perpendicular direction
       unmeasured -- a flat ring edge that has no other feature crossing it,
       for example. ``sigma_along_unobservable_px`` is set. See `One-axis
       results`_.
   * - ``single_star_only``
     - Success whose offset rests on one matched star. ``sigma_px`` is the
       predicted precision of that star's position, nothing measured it, and
       a misidentified star would look the same. See `Single-star results`_.
   * - ``conflicted_techniques``
     - Multiple agreement groups existed and the best-vs-runner-up
       summed-confidence gap fell below the configured ``agreement_gap``;
       the best group's offset is reported with ``status`` ``conflicted``
       and reduced confidence.
   * - ``body_shape_lock_suspect``
     - A geometric body consensus (disc / limb) agreed at a multi-pixel
       offset that the pose-free brightness centroid on the same well-lit
       body contradicts -- the signature of a lock onto a mismatched
       shape. Reported ``conflicted`` rather than as a confident success.
   * - ``lone_blob_in_collapsed_regime``
     - The only surviving body offset was the brightness centroid while a
       sibling geometric technique on the same body self-flagged spurious;
       the centroid carries a photometric bias no diagnostic can see, so
       the frame is declined (``failed``).
   * - ``no_signal_in_image``
     - The image classifier flagged a blank or dark frame.
   * - ``image_overexposed``
     - The image classifier saw most pixels at full-well DN.
   * - ``missing_data_dominant``
     - The image classifier saw too many missing-data pixels on the lines that
       were read out. The count leaves out the pixels outside the commanded window and
       includes the missing pixels inside it.
   * - ``image_corrupt``
     - The image file failed to parse or read after loading began.
   * - ``kernels_unavailable``
     - SPICE coverage was missing for the image epoch.
   * - ``instrument_not_configured``
     - No per-instrument configuration block exists for this camera.
   * - ``body_fills_fov``
     - A body's disc covers the extended field of view, shows neither a limb
       nor a terminator inside it, and nothing in front of it produced a
       feature. The only features, if any, were stars the body hides. The image
       could not have been navigated, and a statistics report can omit it from
       success statistics on that basis. ``no_features_extracted`` says the same
       of an image that has nothing in it at all.
   * - ``no_features_extracted``
     - No model produced a feature.
   * - ``all_features_gated``
     - Features were extracted, but every one of them scored below the minimum
       reliability configured for its feature type, so none was passed to a
       technique.
   * - ``no_feasible_techniques``
     - Features survived, but no technique found them usable.
   * - ``all_techniques_spurious``
     - Every technique that ran flagged its own result spurious.
   * - ``final_confidence_below_threshold``
     - The combined confidence of all the techniques' answers sat below the
       configured minimum.
   * - ``final_sigma_above_threshold``
     - The combined confidence cleared the lowest tier, but the offset
       uncertainty was larger than the maximum every tier allows: confident,
       and too imprecise to earn a tier.
   * - ``unobservable_offset``
     - Every input covariance shared one null direction; the
       precision-weighted combine could not proceed.
   * - ``contract_violation``
     - An internal navigation invariant was violated -- a programming
       error upstream, not bad image data. The full traceback is in the
       error log.
   * - ``internal_error``
     - A navigation model or technique raised an exception nothing anticipated, so
       the image was not navigated as designed and is reported failed rather than
       answered from the evidence that survived. The ``internal_error`` block below
       records the component and the exception class; the full traceback is in the
       error log.

.. _internal-error-block:

The internal-error block
------------------------

A result whose ``status_reason`` is ``internal_error`` carries an ``internal_error``
object, and no other result carries one. It records the part of the navigation that
failed and the class of error it hit, so a program reading the metadata document,
rather than a person reading the log, can tell a navigation that hit a defect from
one that simply found nothing. The `Internal error`_ example below is a different
kind of failure. There, the error was raised while the summary picture was being
captioned, which is outside any model or technique. Its metadata document has a
top-level ``status_error`` of ``internal_error``, and it has no ``internal_error``
object.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning
   * - ``component``
     - What raised, as ``<name>.<step>``. The name is the model's name for this
       image (``stars``, ``rings:SATURN``, ``body:TITAN``) or the technique's
       name (``RingEdgeNav``), which is the same name the logs and the
       configuration use.
   * - ``exception_type``
     - The name of the exception class raised.

The exception's message and traceback are not repeated here. They are unbounded
free text, which can run to array contents and machine-specific detail, so they are
left to the per-image error log, which carries both.

.. _rank-one-results:

One-axis results
----------------

A navigation normally measures the pointing correction in both image directions. Some
scenes only allow one. The plainest case is a single ring edge that crosses the frame
as a straight line: moving the model across the edge changes how well it fits, while
sliding it along the edge changes nothing, so the correction along the edge is never
measured. Such a fit is called rank deficient, or rank one, because it measures one
direction out of the two it would take to fix the pointing completely.

A navigation like that is still reported as a success, and the offset it reports is
right along the direction that was measured. The metadata document says so in three
places:

* ``status_reason`` is ``rank_1_only``.
* ``sigma_along_unobservable_px`` is set, to the ``1.0e9`` sentinel: the uncertainty
  along the unmeasured direction is unbounded.
* ``confidence_rank`` is capped at ``medium``, however precise the measured direction
  is, because one of the two numbers in the offset rests on an assumption rather than
  a measurement.

A consumer that needs the pointing in both directions must treat such a result as
incomplete. One that only needs the measured direction -- a ring radius scale, for
instance -- can use it as it stands. A second feature that runs across the first,
such as a body limb or a single identified star, is enough to make both directions
measurable, and then ``sigma_along_unobservable_px`` is ``null``.

.. _single-star-results:

Single-star results
-------------------

A star field fixes the pointing correction by matching catalog stars to the stars in
the image. With two or more stars, each star's position checks the others: if one is
matched to the wrong source, the stars disagree and the match is refused or reported
``conflicted``. With one star there is nothing to check against. The star's two image
coordinates determine the two numbers of the correction exactly, so the fit has no
residual left to measure its uncertainty from, and a star matched to the wrong source
produces a result that looks exactly like a correct one.

Such a navigation is still reported as a success, because on the frames measured it is
almost always right, but the metadata document marks it in three places:

* ``status_reason`` is ``single_star_only``.
* ``matched_star_count`` is ``1``.
* ``confidence_rank`` is capped at ``low``. The ``medium`` and ``high`` tiers require
  a measured uncertainty, and ``sigma_px`` on such a result is the precision the star's
  brightness predicts for its centroid, not a measurement.

A consumer that cannot tolerate an occasional wrong frame -- a mosaic in which one
frame alone covers a stretch of longitude, for instance -- should leave these results
out or check them against neighboring frames.


Per-technique entries
---------------------

Each element of ``per_technique`` records what one technique answered:

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - Key
     - Type
     - Meaning
   * - ``technique_name``
     - string
     - The name of the technique that produced this answer (``BodyLimbNav``,
       ``StarFieldFromCatalogNav``, and so on). These are the same names
       ``sd_offset`` accepts in its ``--nav-techniques`` option; see
       :doc:`user_guide_navigation_models`.
   * - ``feature_ids``
     - array
     - The features this technique actually used, by identifier
       (``limb_arc:RHEA``, ``star:...``, and so on). Each one matches an entry
       in ``feature_inventory``.
   * - ``offset_px``
     - array
     - This technique's own ``[dv, du]``, rounded to 4 decimals. Never
       null: a technique that could not produce an offset produces no
       entry at all.
   * - ``covariance_px2``
     - array
     - This technique's covariance, 2x2 or 3x3 (see the top-level
       ``covariance_px2`` rule), entries rounded to 4 decimals.
   * - ``confidence``
     - number
     - The technique's self-assessed calibrated confidence, rounded to 3
       decimals.
   * - ``spurious``
     - boolean
     - True when the technique judged its own fit structurally unsound. Such a
       result never contributes to the reported offset, and it is still listed
       here.
   * - ``at_edge``
     - boolean
     - True when the solution may be only the best answer inside its search window,
       because a better one could lie beyond the window's boundary.
   * - ``diagnostics``
     - object
     - Technique-specific diagnostic values. Each technique publishes its own
       fixed set of keys, listed in
       :doc:`/dev_guide/dev_guide_techniques_diagnostics`. Float values are
       rounded to 3 decimals.
   * - ``rotation_deg``
     - number
     - *Conditional.* This technique's fitted camera rotation in degrees,
       3 decimals, about the boresight; present only when the technique fitted
       one.
   * - ``sigma_rotation_deg``
     - number
     - *Conditional.* Its 1-sigma rotation uncertainty; same presence
       rule.

Feature inventory entries
-------------------------

A feature is one thing in the image a model predicted and expects to be matched: a
star, an arc of a body's limb or terminator, a ring edge, and so on. Each model
scores each feature it produces for reliability, and a feature that scores below the
minimum configured for its type is dropped before any technique sees it. Each element
of ``feature_inventory`` records one extracted feature, whether it was used or
dropped:

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - Key
     - Type
     - Meaning
   * - ``feature_id``
     - string
     - Unique identifier of the feature (``limb_arc:RHEA``,
       ``body_blob:TETHYS``, and so on).
   * - ``feature_type``
     - string
     - One of ``STAR``, ``LIMB_ARC``, ``TERMINATOR_ARC``, ``BODY_DISC``,
       ``BODY_BLOB``, ``RING_EDGE``, ``RING_ANNULUS``, ``TITAN_LIMB``, or
       ``CARTOGRAPHIC_MODEL``.
   * - ``source_model``
     - string
     - The name of the model that produced this feature (``stars``,
       ``body:MIMAS``, ``rings:SATURN``).
   * - ``reliability``
     - number
     - How much the model that produced the feature expects it to be matchable,
       from 0 to 1, rounded to 3 decimals.
   * - ``gated``
     - boolean
     - True when this feature's reliability fell below the minimum configured
       for its feature type, so it was dropped before any technique saw it.
   * - ``gate_reason``
     - string or null
     - Why the feature was dropped, in words, when ``gated`` is true; ``null``
       otherwise.
   * - ``bbox_extfov_vu``
     - array
     - Bounding box ``[v_min, u_min, v_max, u_max]``, four integers giving a
       half-open slice range in the *extended* frame: rows ``v_min`` up to
       but not including ``v_max``, columns ``u_min`` up to but not
       including ``u_max``. The extended frame is the image padded on all
       four sides by the instrument's configured ``extfov_margin_vu``, so
       subtract the margin to get image rows and columns. Read as
       pixel-corner coordinates the four numbers are the rectangle covering
       exactly those pixels, so no half pixel is added either way (see
       :ref:`coordinate-systems`). With a Cassini NAC margin of 50 rows and
       140 columns, the ``[495, 577, 644, 727]`` in the example below is
       the half-open image range rows 445 to 594 and columns 437 to 587,
       which covers image rows 445 through 593 and columns 437 through 586.
   * - ``reliability_reasons``
     - object
     - The per-component breakdown of ``reliability``, so the decision to keep
       or drop a feature can be traced from this file alone. Only the
       components that apply to this feature type appear; float components are
       rounded to 3 decimals, boolean components pass through. The components
       are ``predicted_snr``, ``visible_arc_fraction``, ``incidence_factor``,
       ``albedo_penalty``, ``shadow_occluded_fraction``,
       ``visible_lit_fraction``, ``overflow_fraction``, ``blob_snr``,
       ``blob_extent_px``, ``in_body_silhouette``,
       ``in_saturation_or_cosmic``, ``smear_length_ok``,
       ``titan_envelope_diameter_px``, and ``titan_occluded_fraction``.

The image_classifier block
--------------------------

The image-quality verdict for this frame:

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Key
     - Type
     - Meaning
   * - ``class``
     - string
     - One of ``clean``, ``blank``, ``fully_overexposed``,
       ``mostly_missing_data``, or ``corrupt``.
   * - ``saturation_frac``
     - number
     - Fraction of pixels read at or above the saturation DN, 3 decimals. Missing
       pixels never count as saturated.
   * - ``missing_frac``
     - number
     - Fraction of the pixels inside the commanded window that are missing, 3 decimals.
       Pixels outside the window are left out of the count. Lines on which every pixel is
       missing are counted, so a window whose only loss is half its lines unread reports
       0.5. The limit that refuses a frame as mostly missing data uses a
       narrower share: only the missing pixels on lines that were partly read, so unread
       lines never raise it.
   * - ``unread_line_frac``
     - number
     - Fraction of the lines inside the commanded window on which every pixel is
       missing, 3 decimals. These are lines whose pixels are all missing, such as the
       end of a readout that stopped early. They do not count against the limit on missing pixels, and
       they never refuse a frame by themselves: the frame is navigated on the lines it
       read out, if those lines hold enough to navigate on.
   * - ``noise_sigma``
     - number
     - Per-image MAD-based noise sigma in DN units, 3 decimals. Missing pixels, such as
       the lines of a truncated readout, do not count toward it, and neither do areas
       where every pixel holds the same value. Where almost every pixel matches its
       neighbors exactly, the noise is too small to measure, and the value is 0.494 for
       data in whole counts and 0 for other data.
   * - ``max_dn``
     - number
     - Maximum DN observed in the image, 3 decimals.
   * - ``background_gradient_score``
     - number or null
     - Dimensionless score of the low-order brightness ramp across the sensor.
       A flat field scores near zero; a scattered-light veiling gradient scores
       well above five. ``null`` when the image is too small for the measure, or
       when the image is perfectly uniform.
   * - ``flags``
     - array
     - Advisory flags, independent of ``class``: ``partial_dropout``
       and/or ``noisy``. Usually empty.

The provenance block
--------------------

The provenance block records what the run was made of: which version of the
software navigated the image, which SPICE kernels were loaded, which star catalogs
were used, which configuration was in force, and when the run started.

It exists so that a reader can answer one question: what would I have to reproduce
to get this answer again? That matters most for the offset, which is a correction
relative to the kernels that were furnished at navigation time. Read against a
different set of kernels the offset means something else, and
``provenance.spice_kernels`` is where those kernels are named. The same block
answers the everyday questions that follow a surprising result: was this frame
navigated by an older version of the software than its neighbors, did it run with a
configuration override in place, and were its kernels the ones the rest of the batch
used.

Two navigations with identical inputs produce identical provenance except
``pipeline_run_iso8601``, which is a wall-clock time and differs by construction.

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Key
     - Type
     - Meaning
   * - ``spindoctor_version``
     - string
     - The version of SpinDoctor that navigated the image.
   * - ``spindoctor_git_sha``
     - string or null
     - Short git SHA of the source tree the run used, with a ``-dirty`` suffix
       when it carried uncommitted changes; ``null`` when the source is not a
       git checkout, or when git was unavailable.
   * - ``spice_kernels``
     - array
     - Sorted filenames of every SPICE kernel that was loaded when the image
       was navigated. Filenames only, without directories, so the list is the
       same on two machines that keep their kernels in different places. The
       recorded ``offset`` is a correction relative to exactly these kernels.
   * - ``spice_kernel_count``
     - integer
     - How many entries ``spice_kernels`` holds.
   * - ``static_data_hashes``
     - object
     - Map from the filename of a static data file to the SHA-256 hex digest of
       its contents: the body-shape catalog, every ring catalog, and every
       per-instrument configuration file shipped with SpinDoctor. Two runs whose
       digests match read the same catalogs.
   * - ``technique_names``
     - array
     - Sorted names of every technique SpinDoctor knows, whether or not it ran
       on this image.
   * - ``extractor_names``
     - array
     - Sorted names of the models built for this image (``stars``,
       ``body:RHEA``, ``rings:SATURN``, and so on).
   * - ``config_hash``
     - string or null
     - SHA-256 hex digest of the configuration that was actually in force: the
       shipped defaults with every override applied. ``null`` when it could not
       be computed. Two runs whose digests match were configured identically.
   * - ``config_overrides``
     - array
     - The configuration override files the run applied, as paths, in the order
       they were applied; a later file wins where two set the same value. Often
       empty.
   * - ``star_catalogs``
     - object
     - Map from the name of each configured star catalog to the path or URL the
       run read it from, or ``""`` when it could not be resolved. The catalog
       data carries no version number to record, so the location is what
       identifies it.
   * - ``image_et``
     - number
     - The exposure midtime in TDB seconds past J2000, rounded to 6 decimals.
       The unrounded epochs are in ``times``.
   * - ``pipeline_run_iso8601``
     - string
     - UTC timestamp when the run began (``Z`` suffix, whole seconds).

The pointing block
------------------

The recorded camera attitude. A C-matrix here is the rotation taking a vector
expressed in J2000 to the same vector expressed in the camera frame::

    v_frame = C . v_J2000

Both matrices are given in the **SPICE camera frame** convention, evaluated at the
exposure midtime, and written as **nine row-major floats**. On some instruments that
frame differs by a constant rotation from the frame the image's own geometry is
expressed in, so a consumer that mixes the two must apply that rotation.

The matrices are deliberately **unrounded**. ``sd_create_ck`` (see
:doc:`user_guide_ck_kernels`) identifies the kernel an image was navigated against by
reproducing ``cmatrix_original`` to within a nanoradian, and rounding would break
that bound.

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - Key
     - Type
     - Meaning
   * - ``cmatrix``
     - array
     - *Conditional.* The corrected attitude: the one the camera actually had,
       according to the navigation. This is the value downstream work should
       use. Present only when the navigation produced an offset **and** fitted
       no camera rotation. A fitted rotation turns about a pivot this file does
       not record, so no corrected attitude is claimed for it. Absent on failed
       navigations.
   * - ``cmatrix_original``
     - array
     - Always present when the block is. The uncorrected attitude the
       furnished kernels gave at navigation time.
   * - ``camera_frame``
     - string
     - SPICE name of the camera frame the matrices are expressed in
       (``CASSINI_ISS_NAC``, ``GLL_SCAN_PLATFORM``, ``NH_LORRI``,
       ``VG1_ISSNA``, ...).
   * - ``camera_frame_id``
     - integer
     - SPICE id of that frame.
   * - ``ck_frame_id``
     - integer
     - SPICE id of the object a corrected C-kernel targets (the
       spacecraft bus or scan platform the mission's kernels describe).
   * - ``ck_sclk_id``
     - integer
     - SPICE id of the spacecraft clock used to encode that object's time tags, as
       the camera's host reports it.
   * - ``spice_frame_is_frozen``
     - boolean
     - ``true`` when the host fixes the image's frame from a single pointing
       lookup, so the image's frame is the same throughout the exposure even
       where the object's attitude changes. ``false`` for every instrument that
       evaluates the frame over the exposure.
   * - ``clock_count_sclk``
     - text or null
     - The clock count at which the host looked up the pointing record of a
       frozen frame, as the text SPICE gives for the count with its clock
       partition, such as ``2/34502:01:001``. ``null`` where the host gives
       none, which is every instrument but Voyager ISS.
   * - ``ck_tolerance_ticks``
     - integer or null
     - How many spacecraft clock ticks from that count the host's lookup
       reaches for a pointing record, as the host gives it. ``null`` where the host
       gives none, which is every instrument but Voyager ISS.

The times block
---------------

The exposure epochs the attitude belongs to, present exactly when
``pointing`` is. Like the C-matrices, every value is **unrounded**: the
epochs define a C-kernel segment's interpolation interval exactly.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Key
     - Type
     - Meaning
   * - ``start_et``
     - number
     - Exposure start, TDB seconds past J2000.
   * - ``stop_et``
     - number
     - Exposure stop, TDB seconds past J2000.
   * - ``midtime_et``
     - number
     - Exposure midtime, TDB seconds past J2000. The epoch both
       C-matrices are evaluated at.
   * - ``exposure_s``
     - number
     - Exposure duration in seconds.
   * - ``sclk_start``
     - string
     - Spacecraft clock string at ``start_et``.
   * - ``sclk_midtime``
     - string
     - Spacecraft clock string at ``midtime_et``.
   * - ``sclk_stop``
     - string
     - Spacecraft clock string at ``stop_et``.

Rounding summary
================

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Fields
     - Precision
   * - The ``offset_px``, ``sigma_px``, and ``sigma_along_unobservable_px``
       keys inside ``navigation_result``, every ``covariance_px2`` entry at
       both levels, and each per-technique ``offset_px``
     - 4 decimals (pixel quantities)
   * - The ``confidence`` key inside ``navigation_result``, each per-technique
       ``confidence``, ``rotation_deg`` at both levels, ``sigma_rotation_deg`` at
       both levels, float ``diagnostics`` values, ``reliability`` and its float
       ``reliability_reasons`` components, and every float in
       ``image_classifier``
     - 3 decimals (scores and degrees)
   * - ``provenance.image_et``
     - 6 decimals
   * - The top-level ``offset`` and ``confidence``, everything in ``pointing``
       and ``times``, and the ``timing`` block
     - Exact (full precision, unrounded)

Rounded values are written to more decimal places than the accuracy of the
navigation itself, so nothing a consumer needs is lost to rounding. Only two parts
of the file change from run to run on the same input, ``pipeline_run_iso8601`` and
the ``timing`` block; set those aside and two runs of the same image produce
byte-identical files.

How other programs use the record
=================================

The stages that rebuild an image's geometry -- backplane generation, reprojection,
and mosaicing -- read this file to correct the image's pointing, and they prefer the
recorded ``pointing.cmatrix``: when the navigation succeeded and a usable corrected
matrix is present, the image's attitude is replaced with it outright. Where there is
no usable corrected matrix, as on a result that fitted a camera rotation or on a
simulated image, they fall back to applying the top-level ``offset`` as a shift of
the field of view. Where neither is usable, the image is left uncorrected, and the
reason is written to the log. A metadata document whose ``status`` is not ``success``
is never used to correct anything.

``sd_create_ck`` reads the same ``pointing`` and ``times`` blocks to build corrected
SPICE kernels.

Examples
========

The examples below are captured from real runs. For display, long arrays (the SPICE
kernel list) and repetitive list entries are shortened as noted, the leading
directories of the paths in ``image_path`` and ``star_catalogs`` are abbreviated, and
the ``status_exception`` and ``status_traceback`` text of an error example is cut short
where that example says so. Every other value is verbatim. All of this shortening is
this chapter's own: the file a run writes carries every one of these values in full.

Navigated, success
------------------

A Cassini narrow-angle frame of Rhea and Tethys, navigated by a two-body limb fit
corroborated by the brightness centroid. Three things are worth noticing. The
top-level ``offset`` is the full-precision form of the ``offset_px`` inside
``navigation_result``. ``BodyBlobNav``'s own offset disagrees with the limb fit, but
its large covariance keeps the two consistent, so nothing was excluded. And the
``pointing`` block carries both matrices, because the navigation succeeded without
fitting a rotation. The ``observation`` block ends with the ``label_metadata``
block, whose keys the Cassini ISS chapter lists. Of the six ``feature_inventory``
entries, four are shown; the two ``TERMINATOR_ARC`` entries follow the same form. Of
79 SPICE kernels, three are shown.

.. code-block:: json

    {
      "status": "success",
      "observation": {
        "image_path": "/holdings/calibrated/COISS_2xxx/COISS_2058/data/1635278317_1635374244/N1635282917_1_CALIB.IMG",
        "image_name": "N1635282917_1_CALIB.IMG",
        "instrument": "coiss",
        "camera": "NAC",
        "shutter_mode": "NACONLY",
        "image_shape": [1024, 1024],
        "instrument_host_lid": "urn:nasa:pds:context:instrument_host:spacecraft.co",
        "instrument_lid": "urn:nasa:pds:context:instrument:issna.co",
        "start_time_utc": "2009-10-26T20:32:22.024",
        "midtime_utc": "2009-10-26T20:32:22.134",
        "end_time_utc": "2009-10-26T20:32:22.244",
        "start_time_et": 309861208.2064568,
        "midtime_et": 309861208.3164568,
        "end_time_et": 309861208.4264568,
        "exposure_start_sclk": "1/1635282917.129",
        "exposure_midtime_sclk": "1/1635282917.157",
        "exposure_end_sclk": "1/1635282917.186",
        "spacecraft_clock_start_count": "1635282917.063",
        "spacecraft_clock_stop_count": "1635282917.118",
        "exposure_time": 0.22,
        "filters": ["CL1", "CL2"],
        "label_metadata": {
          "cassini:mission_phase_name": "EXTENDED MISSION",
          "cassini:spacecraft_clock_count_partition": 1,
          "cassini:spacecraft_clock_start_count": "1635282917.063",
          "cassini:spacecraft_clock_stop_count": "1635282917.118",
          "cassini:limitations": null,
          "cassini:antiblooming_state_flag": "ON",
          "cassini:bias_strip_mean": 7.328441,
          "cassini:calibration_lamp_state_flag": null,
          "cassini:command_file_name": "trigger_24820_2.ioi",
          "cassini:command_sequence_number": 24820,
          "cassini:dark_strip_mean": 0.300024,
          "cassini:data_conversion_type": "TABLE",
          "cassini:delayed_readout_flag": "NO",
          "cassini:detector_temperature": -89.318428,
          "cassini:electronics_bias": 112,
          "cassini:earth_received_start_time": "2009-300T10:02:17.070",
          "cassini:earth_received_stop_time": "2009-300T10:02:34.491",
          "cassini:expected_maximum_full_well": 50.657799,
          "cassini:expected_maximum_DN_sat": 55.850899,
          "cassini:expected_packets": 390,
          "cassini:exposure_duration": 220.0,
          "cassini:filter_name_1": "CL1",
          "cassini:filter_name_2": "CL2",
          "cassini:filter_temperature": -0.468354,
          "cassini:flight_software_version_id": "1.4",
          "cassini:gain_mode_id": "29 ELECTRONS PER DN",
          "cassini:ground_software_version_id": "ISS 11.00 05-24-2006",
          "cassini:image_mid_time": "2009-299T20:32:22.134",
          "cassini:image_number": "1635282917",
          "cassini:image_time": "2009-299T20:32:22.244",
          "cassini:image_observation_type": ["SCIENCE"],
          "cassini:instrument_data_rate": 182.783997,
          "cassini:instrument_mode_id": "FULL",
          "cassini:inst_cmprs_type": "LOSSLESS",
          "cassini:inst_cmprs_param_malgo": null,
          "cassini:inst_cmprs_param_tb": null,
          "cassini:inst_cmprs_param_blocks": null,
          "cassini:inst_cmprs_param_quant": null,
          "cassini:inst_cmprs_rate_expected_bits": 2.7,
          "cassini:inst_cmprs_rate_actual_bits": 1.565079,
          "cassini:inst_cmprs_ratio": 5.111564,
          "cassini:light_flood_state_flag": "ON",
          "cassini:method_description": "Rhea;ISS_120RH_MUTUALEVE001_PRIME_1",
          "cassini:missing_lines": 0,
          "cassini:missing_packet_flag": "NO",
          "cassini:observation_id": "ISS_120RH_MUTUALEVE001_PRIME",
          "cassini:optics_temperature_front": 0.712693,
          "cassini:optics_temperature_back": 1.905708,
          "cassini:order_number": 12,
          "cassini:parallel_clock_voltage_index": 9,
          "cassini:pds3_product_creation_time": "2009-300T13:56:32.000",
          "cassini:pds3_product_version_type": "FINAL",
          "cassini:pds3_target_desc": "Rhea",
          "cassini:pds3_target_list": null,
          "cassini:pds3_target_name": "RHEA",
          "cassini:pre-pds_version_number": 1,
          "cassini:prepare_cycle_index": 0,
          "cassini:readout_cycle_index": 10,
          "cassini:received_packets": 231,
          "cassini:sensor_head_electronics_temperature": 1.633024,
          "cassini:sequence_id": "S54",
          "cassini:sequence_number": 12,
          "cassini:sequence_title": "MUTUALEVENT",
          "cassini:shutter_mode_id": "NACONLY",
          "cassini:shutter_state_id": "ENABLED",
          "cassini:start_time_doy": "2009-299T20:32:22.024",
          "cassini:stop_time_doy": "2009-299T20:32:22.244",
          "cassini:telemetry_format_id": "S&ER3",
          "cassini:valid_maximum_full_well": 4095,
          "cassini:valid_maximum_DN_sat": 4095
        }
      },
      "navigation_result": {
        "status": "success",
        "status_reason": "ok",
        "offset_px": [-1.1201, -5.9495],
        "sigma_px": [2.6104, 2.6112],
        "sigma_along_unobservable_px": null,
        "confidence": 0.788,
        "confidence_provisional": true,
        "confidence_rank": "low",
        "covariance_px2": [[6.8142, -0.0001], [-0.0001, 6.8185]],
        "techniques_used": ["BodyBlobNav", "BodyLimbNav"],
        "excluded_from_consensus": [],
        "matched_star_count": 0,
        "feature_count_by_type": {
          "LIMB_ARC": 2,
          "BODY_BLOB": 2,
          "TERMINATOR_ARC": 2
        },
        "per_technique": [
          {
            "technique_name": "BodyLimbNav",
            "feature_ids": ["limb_arc:RHEA", "limb_arc:TETHYS"],
            "offset_px": [-1.1201, -5.9495],
            "covariance_px2": [[6.8142, -0.0001], [-0.0001, 6.8185]],
            "confidence": 0.788,
            "spurious": false,
            "at_edge": false,
            "diagnostics": {
              "visible_limb_arc_fraction": 0.986,
              "visible_arc_px": 277.0,
              "dt_fit_rms_px": 0.278,
              "lm_iterations": 30,
              "tukey_inlier_count": 269,
              "lm_converged": false,
              "polarity_rejection_fraction": 0.0,
              "coarse_peak_fraction": 0.625
            }
          },
          {
            "technique_name": "BodyBlobNav",
            "feature_ids": ["body_blob:RHEA", "body_blob:TETHYS"],
            "offset_px": [-17.5206, 16.7562],
            "covariance_px2": [[406.7417, 0.0], [0.0, 232.5061]],
            "confidence": 0.4,
            "spurious": false,
            "at_edge": false,
            "diagnostics": {
              "body_snr_inside_predicted_bbox": 592.079,
              "body_extent_px": 104.037,
              "blob_count": 2,
              "residual_px": 36.243,
              "max_phase_angle_deg": 113.059,
              "max_phase_irregularity_factor": 0.008
            }
          }
        ],
        "feature_inventory": [
          {
            "feature_id": "limb_arc:RHEA",
            "feature_type": "LIMB_ARC",
            "source_model": "body:RHEA",
            "reliability": 0.814,
            "gated": false,
            "gate_reason": null,
            "bbox_extfov_vu": [495, 577, 644, 727],
            "reliability_reasons": {
              "visible_arc_fraction": 1.0
            }
          },
          {
            "feature_id": "body_blob:RHEA",
            "feature_type": "BODY_BLOB",
            "source_model": "body:RHEA",
            "reliability": 0.4,
            "gated": false,
            "gate_reason": null,
            "bbox_extfov_vu": [495, 577, 644, 727],
            "reliability_reasons": {
              "blob_snr": 1.0,
              "blob_extent_px": 1.0
            }
          },
          {
            "feature_id": "terminator_arc:RHEA",
            "feature_type": "TERMINATOR_ARC",
            "source_model": "body:RHEA",
            "reliability": 0.54,
            "gated": false,
            "gate_reason": null,
            "bbox_extfov_vu": [495, 577, 644, 727],
            "reliability_reasons": {
              "visible_arc_fraction": 1.0,
              "albedo_penalty": 0.1
            }
          },
          {
            "feature_id": "limb_arc:TETHYS",
            "feature_type": "LIMB_ARC",
            "source_model": "body:TETHYS",
            "reliability": 0.786,
            "gated": false,
            "gate_reason": null,
            "bbox_extfov_vu": [592, 579, 672, 659],
            "reliability_reasons": {
              "visible_arc_fraction": 0.958
            }
          }
        ],
        "image_classifier": {
          "class": "clean",
          "saturation_frac": 0.0,
          "missing_frac": 0.0,
          "unread_line_frac": 0.0,
          "noise_sigma": 0.0,
          "max_dn": 0.27,
          "background_gradient_score": 1.732,
          "flags": []
        },
        "provenance": {
          "spindoctor_version": "0.0.0",
          "spindoctor_git_sha": "719cde5",
          "spice_kernels": [
            "09321_09326ra.bc",
            "cas00172.tsc",
            "sat428.bsp"
          ],
          "spice_kernel_count": 79,
          "static_data_hashes": {
            "config_140_sky_body_shape.yaml": "ac10e82c9c141c0e449dcfc92d8c4f341400ffa51976f53c94c98eaabac7a52a",
            "config_205_instruments_coiss.yaml": "8c20d352ed0b5b690f7fc573f505f062551966c3305a01ae0e6fba63a8400f17"
          },
          "technique_names": [
            "BodyBlobNav",
            "BodyDiscCorrelateNav",
            "BodyLimbNav",
            "BodyTerminatorNav",
            "RingAnnulusNav",
            "RingEdgeNav",
            "StarFieldFromCatalogNav",
            "StarRefineNav",
            "StarUniqueMatchNav",
            "TitanHazeNav"
          ],
          "extractor_names": [
            "body:CALYPSO",
            "body:HELENE",
            "body:RHEA",
            "body:TETHYS",
            "rings:SATURN",
            "stars"
          ],
          "config_hash": "3ca76ec39b1fb875a86bed2793adc4430785242e07d705f2d65581963040a6b6",
          "config_overrides": [],
          "star_catalogs": {
            "tycho2": "/resources/SPICE/Stars",
            "ucac4": "/star-catalogs/UCAC4",
            "ybsc": "/star-catalogs/YBSC"
          },
          "image_et": 309861208.316457,
          "pipeline_run_iso8601": "2026-08-08T16:46:29Z"
        },
        "pointing": {
          "cmatrix": [
            0.0629406951266923,
            0.05708572229135894,
            0.9963833043600459,
            -0.9339862054881185,
            -0.34847441240168675,
            0.07896424418181579,
            0.3517218174280283,
            -0.9355783260699085,
            0.03138405540002703
          ],
          "cmatrix_original": [
            0.06292815672785314,
            0.05711907456756452,
            0.996382184912687,
            -0.933988565757791,
            -0.34846813405888966,
            0.07896403345334142,
            0.35171779330102065,
            -0.9355786289062297,
            0.031420105178051556
          ],
          "camera_frame": "CASSINI_ISS_NAC",
          "camera_frame_id": -82360,
          "ck_frame_id": -82000,
          "ck_sclk_id": -82,
          "spice_frame_is_frozen": false,
          "clock_count_sclk": null,
          "ck_tolerance_ticks": null
        },
        "times": {
          "start_et": 309861208.2064568,
          "stop_et": 309861208.4264568,
          "midtime_et": 309861208.3164568,
          "exposure_s": 0.22,
          "sclk_start": "1/1635282917.129",
          "sclk_midtime": "1/1635282917.157",
          "sclk_stop": "1/1635282917.186"
        }
      },
      "timing": {
        "start_iso8601": "2026-08-08T16:46:25.933806Z",
        "end_iso8601": "2026-08-08T16:46:33.084108Z",
        "elapsed_s": 7.150302,
        "peak_memory_bytes": 2410176512
      },
      "offset": [-1.1200818816475144, -5.949490270240176],
      "confidence": 0.787797219762289
    }

Navigated, failed
-----------------

A Galileo SSI frame in which no model produced a feature. Everything the pipeline
learned is still recorded: what is known about the exposure from the image itself,
including its exposure times and filter, the image-quality verdict, the provenance
block, and the ``pointing`` block -- with ``cmatrix_original`` only, since a failed
navigation produces no corrected attitude. There is no top-level ``offset`` key at
all, and both confidence values are ``0.0``. The empty lists and the provenance
block follow the same form as the success example and are shortened here.

.. code-block:: json

    {
      "status": "failed",
      "observation": {
        "image_path": "/holdings/volumes/GO_0xxx/GO_0002/RAW_CAL/C0059750900R.IMG",
        "image_name": "C0059750900R.IMG",
        "instrument": "gossi",
        "camera": "SSI",
        "image_shape": [800, 800],
        "instrument_host_lid": "urn:nasa:pds:context:instrument_host:spacecraft.go",
        "instrument_lid": "urn:nasa:pds:context:instrument:go.ssi",
        "start_time_utc": "1990-11-29T22:27:07.068",
        "midtime_utc": "1990-11-29T22:27:07.071",
        "end_time_utc": "1990-11-29T22:27:07.074",
        "start_time_et": -286810315.74894506,
        "midtime_et": -286810315.74582005,
        "end_time_et": -286810315.74269503,
        "exposure_start_sclk": "1/00597509:09:7:2",
        "exposure_midtime_sclk": "1/00597509:09:7:2",
        "exposure_end_sclk": "1/00597509:09:7:3",
        "spacecraft_clock_start_count": "00597509.09",
        "spacecraft_clock_stop_count": null,
        "exposure_time": 0.00625,
        "filters": ["GREEN"]
      },
      "navigation_result": {
        "status": "failed",
        "status_reason": "no_features_extracted",
        "offset_px": null,
        "sigma_px": null,
        "sigma_along_unobservable_px": null,
        "confidence": 0.0,
        "confidence_provisional": true,
        "confidence_rank": "failed",
        "covariance_px2": null,
        "techniques_used": [],
        "excluded_from_consensus": [],
        "matched_star_count": null,
        "feature_count_by_type": {},
        "per_technique": [],
        "feature_inventory": [],
        "image_classifier": {
          "class": "clean",
          "saturation_frac": 0.0,
          "missing_frac": 0.015,
          "unread_line_frac": 0.0,
          "noise_sigma": 0.0,
          "max_dn": 251.0,
          "background_gradient_score": 2.594,
          "flags": []
        },
        "provenance": {
          "spindoctor_version": "0.0.0",
          "spindoctor_git_sha": "719cde5",
          "spice_kernels": [
            "ckc03b_plt.bc",
            "gll00010.tsc",
            "s980326b.bsp"
          ],
          "spice_kernel_count": 107,
          "static_data_hashes": {
            "config_140_sky_body_shape.yaml": "ac10e82c9c141c0e449dcfc92d8c4f341400ffa51976f53c94c98eaabac7a52a",
            "config_210_instruments_gossi.yaml": "c8c2fb961e2af58cc2b982f811a32aaed5ed4535ef5db7c5096ca24beb8a5adf"
          },
          "technique_names": [
            "BodyBlobNav",
            "BodyDiscCorrelateNav",
            "BodyLimbNav",
            "BodyTerminatorNav",
            "RingAnnulusNav",
            "RingEdgeNav",
            "StarFieldFromCatalogNav",
            "StarRefineNav",
            "StarUniqueMatchNav",
            "TitanHazeNav"
          ],
          "extractor_names": ["stars"],
          "config_hash": "3ca76ec39b1fb875a86bed2793adc4430785242e07d705f2d65581963040a6b6",
          "config_overrides": [],
          "star_catalogs": {
            "tycho2": "/resources/SPICE/Stars",
            "ucac4": "/star-catalogs/UCAC4",
            "ybsc": "/star-catalogs/YBSC"
          },
          "image_et": -286810315.74582,
          "pipeline_run_iso8601": "2026-08-08T16:47:26Z"
        },
        "pointing": {
          "cmatrix_original": [
            0.49729971289310543,
            0.34631054724236016,
            0.7954633872310731,
            0.8463774300432968,
            0.007802257200792453,
            -0.5325264037546653,
            -0.19062592024627462,
            0.9380874850733643,
            -0.2892293707060044
          ],
          "camera_frame": "GLL_SCAN_PLATFORM",
          "camera_frame_id": -77001,
          "ck_frame_id": -77001,
          "ck_sclk_id": -77,
          "spice_frame_is_frozen": false,
          "clock_count_sclk": null,
          "ck_tolerance_ticks": null
        },
        "times": {
          "start_et": -286810315.74894506,
          "stop_et": -286810315.74269503,
          "midtime_et": -286810315.74582005,
          "exposure_s": 0.00625,
          "sclk_start": "1/00597509:09:7:2",
          "sclk_midtime": "1/00597509:09:7:2",
          "sclk_stop": "1/00597509:09:7:3"
        }
      },
      "timing": {
        "start_iso8601": "2026-08-08T16:47:23.974357Z",
        "end_iso8601": "2026-08-08T16:47:27.861701Z",
        "elapsed_s": 3.887344,
        "peak_memory_bytes": 1975517184
      },
      "confidence": 0.0
    }

Load error
----------

A Cassini frame whose epoch falls in a C-kernel coverage gap. The image was never
opened, so there is no ``navigation_result``, no ``image_shape``, and no epoch
anywhere: an epoch is the exposure midtime, and nothing ever read the exposure.
``camera`` comes from the PDS3 index table, which needs no SPICE. The exception text
and its traceback are shortened here; the real file carries the full SPICE message
and every frame of the traceback.

.. code-block:: json

    {
      "status": "error",
      "status_error": "missing_spice_data",
      "status_exception": "SPICE(NOFRAMECONNECT) -- sxform -- At epoch 2.2130942680406E+08 TDB (2007 JAN 05 22:50:26.804 TDB), there is insufficient information available to transform from reference frame 1 (J2000) to reference frame -82360 (CASSINI_ISS_NAC).",
      "status_traceback": "Traceback (most recent call last):\n  File \"spindoctor/navigate_image_files.py\", line 268, in navigate_image_files\n    snapshot_inst = obs_class.from_file(image_url, extra_params=extra_params)\n  File \"spindoctor/obs/obs_inst_cassini_iss.py\", line 298, in from_file\n    obs = host_cassini.CassiniISS.from_file(\nspiceypy.utils.exceptions.NotFoundError: SPICE(NOFRAMECONNECT) -- sxform -- ...",
      "observation": {
        "image_path": "/holdings/calibrated/COISS_2xxx/COISS_2028/data/1546716727_1546797712/N1546730528_4_CALIB.IMG",
        "image_name": "N1546730528_4_CALIB.IMG",
        "instrument": "coiss",
        "camera": "NAC"
      },
      "timing": {
        "start_iso8601": "2026-08-08T16:47:07.470594Z",
        "end_iso8601": "2026-08-08T16:47:11.430781Z",
        "elapsed_s": 3.960187,
        "peak_memory_bytes": 1883242496
      }
    }

Internal error
--------------

A Cassini frame that loaded and then raised where the navigation does not turn an
exception into a result, here while the summary picture was being captioned. The
same keys as the load-error structure. ``camera`` comes from the PDS3 index table,
since an image that has raised is not consulted again; ``status_exception`` gives
the exception type and message; and ``status_traceback`` carries the traceback,
shortened here.

.. code-block:: json

    {
      "status": "error",
      "status_error": "internal_error",
      "status_exception": "ValueError: summary PNG: exposure_time is not a number: None",
      "status_traceback": "Traceback (most recent call last):\n  File \"spindoctor/navigate_image_files.py\", line 303, in navigate_image_files\n    write_summary_png(snapshot_inst, nav_result, summary_png_file, logger)\n  File \"spindoctor/navigate_image_files.py\", line 612, in write_summary_png\n    caption = _caption_lines(obs.get_public_metadata())\nValueError: summary PNG: exposure_time is not a number: None",
      "observation": {
        "image_path": "/holdings/calibrated/COISS_2xxx/COISS_2028/data/1546716727_1546797712/N1546730528_4_CALIB.IMG",
        "image_name": "N1546730528_4_CALIB.IMG",
        "instrument": "coiss",
        "camera": "NAC"
      },
      "timing": {
        "start_iso8601": "2026-09-08T15:02:41.118204Z",
        "end_iso8601": "2026-09-08T15:02:47.402317Z",
        "elapsed_s": 6.284113,
        "peak_memory_bytes": 2216689664
      }
    }

Early return
------------

The metadata document ``sd_offset`` returns, and does not write to disk, when an
image's results-path stub would have put its per-image log outside the log root. The
``observation`` block carries only the instrument, because no image was ever read;
here the instrument could not be identified either, so it reads ``unknown``. This
example was captured from the returned value, since these metadata documents are
never stored.

.. code-block:: json

    {
      "status": "error",
      "status_error": "invalid_results_path_stub",
      "status_exception": "Results path stub must stay within the log root, got '../../escaped/fake_image'",
      "observation": {
        "instrument": "unknown"
      },
      "timing": {
        "start_iso8601": "2026-09-29T00:10:24.111908Z",
        "end_iso8601": "2026-09-29T00:10:24.297621Z",
        "elapsed_s": 0.185713,
        "peak_memory_bytes": 214089728
      }
    }
