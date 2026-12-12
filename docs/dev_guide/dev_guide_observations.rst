============
Observations
============

Overview
========

The :mod:`spindoctor.obs` subsystem wraps an ``oops`` snapshot in a
navigation-aware class that adds backplane caching, extended-FOV
accessors, image masks, and per-instrument calibration hooks. Every
navigation pipeline takes an
:class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst` instance as its
input and reads the per-image data, geometry, and instrument-specific
calibration through that object.

The class hierarchy splits responsibility across three axes:

- :class:`~spindoctor.obs.obs.Obs` — abstract observation root, wires
  :class:`~spindoctor.support.nav_base.NavBase` into the ``oops`` class tree so
  every concrete observation inherits ``config`` and ``logger``.
- :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` — extends
  :class:`~spindoctor.obs.obs.Obs` and ``oops.observation.snapshot.Snapshot``.
  Adds the FOV / extended-FOV accessors, backplane caching, and the
  per-image mask helpers that every navigation model and technique
  consumes.
- :class:`~spindoctor.obs.obs_inst.ObsInst` — abstract mix-in carrying
  per-instrument calibration: the ``from_file`` constructor contract,
  the optical PSF, the per-instrument visual-magnitude window, and the
  per-image public-metadata projection.
- :class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst` — concrete mix-in
  of :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` and
  :class:`~spindoctor.obs.obs_inst.ObsInst`. Per-mission subclasses derive
  from this base.

.. _coordinate-systems:

Coordinate systems
==================

Positions in a frame are written in one of two coordinate systems, and they
differ by half a pixel.

In **pixel-corner coordinates** a whole number falls on the boundary between
two pixels, so the first pixel spans 0.0 to 1.0 and its center is at 0.5. The
``oops`` geometry calls work this way.

In **pixel-centric coordinates** a whole number falls on the center of a pixel,
so the first pixel spans -0.5 to 0.5 and its center is at 0.0. Anything that
draws into an array or measures out of one works this way.

Both are continuous: a position in either system is a floating-point number
like any other, and the systems say only where the whole numbers fall. Neither
is a system of whole numbers, so a position in one is not an index.

Converting between them adds or subtracts
:data:`~spindoctor.support.constants.PIXEL_CENTER_TO_CORNER_PX`::

    pixel_centric = pixel_corner  - PIXEL_CENTER_TO_CORNER_PX
    pixel_corner  = pixel_centric + PIXEL_CENTER_TO_CORNER_PX

Spell a conversion with that name rather than a bare ``0.5``, so that the
crossing can be found and so that a reader can tell it from the several other
reasons a half appears in this code -- an anti-aliasing ramp's midpoint, a
coverage fraction, a Minnaert exponent, a threshold on a distance.

Where each one is used
----------------------

Which system applies follows from the stage, so the question to ask of any
number is what produced it and what will consume it.

**Pixel-corner coordinates** are what the ``oops`` geometry calls answer in and
what a person writes and reads. Note that
:mod:`spindoctor.feature.geometry` is not among them despite the name: the
feature payloads it defines state their positions pixel-centric, and they are
listed under that heading below.

The pixel-corner cases:

- Every field-of-view call: the observation's ``uv_from_ra_and_dec``, the field
  of view's ``uv_from_los`` and ``los_from_uv``, and its ``uv_los`` attribute,
  which gives where the boresight falls on the detector. For the Cassini
  narrow-angle camera at full resolution that is ``(512.0, 512.0)`` on a
  1024-square detector -- the corner where the four central pixels meet -- and
  it halves with each summation mode, to 256.0 at 512 and 128.0 at 256.
- The ``origin`` and ``limit`` of a ``Meshgrid`` built for a field of view, and
  therefore the sample positions a ``Backplane`` is evaluated at. An
  unqualified backplane samples the center of every pixel, so cell ``(i, j)``
  holds the geometry of the point ``(i + 0.5, j + 0.5)``.
- The ``oops`` inventory: a body's ``center_uv``, and the unclipped bounds,
  which are the floor and ceiling of that body's projected extent.
- A :class:`~spindoctor.support.types.MutableStar` record's ``v`` and ``u``,
  which outlive the model that produced them.
- Every position a simulator scene states: a star's ``v`` / ``u``, a body's
  ``center_v`` / ``center_u``, the ring system's ``geometry.center_v`` /
  ``center_u``, and the distortion and stray-light centers in the ``optics``
  block. The center of a ``size_v`` by ``size_u`` frame is ``(size_v / 2,
  size_u / 2)``.
- Every position the pipeline reports: the positions in a navigation document,
  the coordinates in a log line, a coordinate readout in the mosaic viewer, the
  scene editor or the manual-navigation dialog, and a body center in a
  backplane sidecar.

**Pixel-centric coordinates** are what anything addressing an array works in:

- A coordinate grid built with ``np.arange``, ``np.mgrid``, ``np.meshgrid`` or
  ``np.indices`` over an image, and anything compared against one.
- Anything measured out of an array: a centroid, a peak located with ``argmax``
  and ``unravel_index``, a moment, a sub-pixel refinement added to one of
  those.
- Coordinates handed to ``scipy.ndimage`` for sampling, such as
  ``map_coordinates``.
- The edge distance transform on
  :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.image_edge_dt_ext`,
  whose zero locus is the centers of the detected edge pixels, and
  :func:`~spindoctor.support.distance_transform.sample_dt_bilinear`, which
  samples it.
- Every position a :class:`~spindoctor.feature.feature.NavFeature` carries:
  :attr:`~spindoctor.feature.geometry.StarGeometry.predicted_vu`, the
  ``vertices_vu`` of a limb, terminator or ring-edge polyline, and
  ``predicted_center_vu`` on every payload that has one. A technique compares
  these against something it measured in the image, so both ends of that
  comparison are in one system.
- The extended-FOV bounds --
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_v_min` and its three
  siblings -- which name the first and last pixel of the padded frame, and
  every clip and slice built from them.
- The simulator's render grids, including the oversampled plane a scene is
  drawn into before it is reduced to the detector.

**Displacements carry no coordinate system at all**, because they are
differences between two positions in one of them: a navigated offset
``(dv, du)`` and its sigmas and covariance, a star's per-exposure smear vector,
a separation, a radius, a width, a search window, and the extended-FOV margin
itself. None of them converts, and adding a half pixel to one is always
wrong.

A **half-open bounding box** is a third case that needs no conversion. The four
integers of ``bbox_extfov_vu`` are a slice range, so ``arr[v_min:v_max]``
covers rows ``v_min`` through ``v_max - 1``; those same integers are the
pixel-corner rectangle that covers exactly those pixels, because pixel ``i``
spans ``[i, i + 1)``. The two readings coincide.

A **mosaic grid** is not a pixel grid and answers the question differently
again: row ``r`` of a ring mosaic is the sample taken at radius
``radius_inner + r * radius_resolution``, and column ``c`` of a body mosaic is
the sample taken at longitude ``c * longitude_resolution``. A row stands for a
point, not the interval around it.

Where the conversion happens
----------------------------

A navigation model asks the geometry layer where something is and receives
pixel-corner coordinates; what it emits for a technique is pixel-centric,
because the technique compares it against something measured in the image
array. The crossing therefore happens inside every model, and where a model
writes it follows from where the value came from.

The body, ring and Titan models build their model images by asking for a
sampling grid over the extended frame. That frame's bounds are the array's, so
the half pixel goes on there, and a position later read back out of the
resulting array is already in the array's coordinates. A position that does not
come out of that array converts where it is taken: the body's and Titan's
predicted center, which the ``oops`` inventory states exactly, and the Titan
model's sunward pixel, which is read off the grid's own ``uv``. The ring
model's predicted center is the extended frame's own center, computed in the
array's coordinates, so it converts nothing.

A star record is different: it is handed on to several consumers and outlives
the model that produced it, so it keeps the geometry layer's coordinates and
each point of use converts --
:class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` where it
emits a feature and where it draws its overlay, the Titan model where it paints
a bright star into a contaminant mask, and the star catalog's edge cull, which
converts the four frame bounds once rather than the six positions of every
star.

A number crosses back at the boundary where it becomes a reader's. Every
position the pipeline states to a person -- in a log line, in a navigation
document, on an overlay label -- is pixel-corner in the nominal (unpadded)
frame, which is what compares directly against a scene file, an image viewer,
or another program's output. A position inside the extended-FOV margin is
reported as a negative number, which is where it is.

Three packages outside this repository have a convention of their own, and the
pipeline meets each of them. ``QPainter`` places a whole number on a pixel
boundary, so a widget coordinate is directly comparable with a pixel-corner
position. ``PIL.ImageDraw`` addresses cells, so it takes a pixel-centric one.
``psfmodel`` measures its evaluation offset from a pixel's lower edge, which is
the pixel-corner reading.

Getting this wrong is hard to detect from inside the pipeline. A navigated
offset is the difference between a predicted position and a measured one, so a
half-pixel error common to both cancels in everything computed from the same
pair: overlays land on target, residuals look clean, and the reported
confidence is unaffected. It survives only in the absolute answer, where it can
be found by comparing against an independently navigated frame or by predicting
star positions from the recorded attitude and centroiding the image.

ObsSnapshot
===========

:class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` is the navigation-side wrapper
around an ``oops`` snapshot. It exposes three families of helpers:

- **FOV / extended-FOV geometry.**
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.data_shape_uv` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.data_shape_vu`
  report the sensor shape;
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.fov_v_min` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.fov_v_max` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.fov_u_min` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.fov_u_max` name the first and last
  pixel of the sensor as whole numbers, pixel-centric (see
  :ref:`coordinate-systems`), so they run 0 to ``data_shape - 1``;
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_margin_v` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_margin_u` give the per-axis margin
  appended by :class:`~spindoctor.nav_orchestrator.instrument_config.InstrumentSettings`;
  the corresponding ``extfov_*`` accessors name the first and last pixel of the
  padded frame the same way, so
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_v_min` is
  ``-extfov_margin_v`` and
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_v_max` is
  ``data_shape_v + extfov_margin_v - 1``.  The padded array's shape comes from
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extdata_shape_vu` /
  :attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extdata_shape_uv`.
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_fov` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_extfov` clamp ``(u, v)`` coordinates
  into either grid;
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_rect_fov` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_rect_extfov` clamp full
  rectangles.
- **Mask and template constructors.**
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.make_fov_zeros` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.make_extfov_zeros` allocate float arrays of
  the right shape;
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.make_extfov_false` allocates the boolean
  equivalent;
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.unpad_array_to_extfov` trims an array
  that is at least as large as the extended-FOV grid down to it, keeping the
  top-left region; the caller it exists for is ``np.unpackbits``, which rounds
  its length up to a multiple of eight.
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.extfov_data_sensor_mask` returns a boolean
  mask that is ``True`` where the extended-FOV pixel corresponds to a
  real sensor pixel and ``False`` in the margin.
- **Inventory predicates.**
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.inventory_body_in_fov` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.inventory_body_in_extfov` consume an
  ``oops`` inventory entry and return whether the predicted body bounding box overlaps
  the sensor / extended FOV. Per-:class:`~spindoctor.nav_model.nav_model.NavModel`
  :meth:`~spindoctor.nav_model.nav_model.NavModel.instances_for_obs` hooks (e.g.
  :meth:`~spindoctor.nav_model.nav_model_body.NavModelBody.instances_for_obs`)
  call these to decide which bodies to instantiate.

What the host supplies
----------------------

An ``oops`` host reads the image file and stores what it learns as attributes of the
snapshot it returns. :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` declares the ones
this package reads on every observation: the image array (``data``), the image file on
local storage and as the caller gave it (``image_abspath`` and ``image_url``), and the SPICE
camera frame the host built the observation on (``spice_to_frame``,
``spice_frame_name``, and ``spice_frame_id``). An attribute that only some hosts
supply, such as the two Cassini ISS filter wheels, is declared on the class of each
instrument whose host supplies it. :class:`~spindoctor.obs.obs_snapshot_inst.HostLabel` declares the
label that the Cassini ISS, Voyager ISS, and Galileo SSI hosts keep. Together these
declarations list everything the package relies on a host for.

A host resolves every symlink in ``image_abspath``, so an image reached through a link with a
name of its own has its target's name there. The published image name has to be the name
the caller used, so
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.image_name` takes it from ``image_url``,
and ``image_abspath`` serves only to read the file.

When it wraps a snapshot, :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` finds the
planet nearest the observer by measuring the distance to each planet in the
configuration. A caller whose observation has no real geometry, such as a simulated
image, states the planet instead with the ``closest_planet`` keyword.

Backplane caching and thread safety
-----------------------------------

Backplanes are cached in the underlying ``oops`` snapshot, so repeated
queries of the same backplane on the same
:class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` reuse the prior computation.
The cache is mutating state attached to the snapshot itself: every read of
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.bp`,
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.ext_bp`,
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.corner_bp`,
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.ext_corner_bp` or
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.center_bp` (or any helper
that builds an ``oops.Backplane`` from the snapshot, including
:meth:`~spindoctor.reproj.bodies.BodyMosaic.reproject` and
:func:`~spindoctor.reproj.cartographic_model.create_cartographic_model`)
allocates per-quantity arrays inside the snapshot's cache and reads
back any entries already present.

A single :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` is therefore **not
safe for concurrent use across threads**. Two threads that simultaneously
sample backplanes through the same snapshot can race on the cache and
return inconsistent or partially-populated arrays. Code that needs to
parallelize over a single image must give each thread its own
:meth:`~spindoctor.obs.obs_inst.ObsInst.from_file` -constructed snapshot
instance; the navigation pipeline runs serially per image, so the
single-threaded contract is sufficient for the orchestrator's own use.

ObsInst
=======

:class:`~spindoctor.obs.obs_inst.ObsInst` is the per-instrument calibration
mix-in. It defines the abstract contract every per-mission subclass
must implement:

- :meth:`~spindoctor.obs.obs_inst.ObsInst.from_file` — load an image file and return the
  matching :class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst`. Subclasses delegate the
  actual decode to the mission's ``oops`` host, then wrap the snapshot it returns.
- :meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf` — returns the per-instrument optical
  :class:`~psfmodel.PSF` (typically a
  :class:`~psfmodel.GaussianPSF`). Used by
  :class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` to predict
  the per-star detection footprint. Its sigma comes from
  :meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf_sigma`, which reads the camera
  block's ``star_psf_sigma`` unless the instrument overrides it to read
  ``star_photometry.psf_sigma`` for the frame's readout mode.
- :meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf_size` — returns the per-star kernel support
  rectangle in pixels.
- :meth:`~spindoctor.obs.obs_inst.ObsInst.star_min_usable_vmag` /
  :meth:`~spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag` — the per-instrument
  photometric window. Stars outside this window do not contribute predicted detections.
- :attr:`~spindoctor.obs.obs_inst.ObsInst.camera` — the camera that took the
  observation. Instruments with more than one camera distinguish them
  (Cassini ISS and Voyager ISS return ``'NAC'`` or ``'WAC'``, from the
  ``oops`` detector); single-camera instruments return their one camera's
  name (``'SSI'``, ``'LORRI'``). Pointing error is a property of the camera
  rather than the spacecraft — one Cassini WAC pixel is ten NAC pixels — so
  this is what ``navigate_image_files`` records as ``observation.camera``
  and what the statistics report groups offset distributions by.
- :meth:`~spindoctor.obs.obs_inst.ObsInst.get_public_metadata` — returns a JSON-friendly dict
  of per-image metadata fields (mission, instrument, exposure, filter wheel positions,
  etc.) for the per-image sidecar. Read the camera from
  :attr:`~spindoctor.obs.obs_inst.ObsInst.camera` rather than repeating a
  literal, so the name has one source.
- :attr:`~spindoctor.obs.obs_inst.ObsInst.model_source` — the input this
  observation provides to the navigation models, one of the
  :data:`~spindoctor.obs.obs_inst.ModelSource` values: ``'spice'`` for a real
  camera, ``'scene_view'`` for :class:`~spindoctor.obs.obs_inst_sim.ObsSim`. Only the
  models whose ``inputs`` matches are built for the image. Set it in the class body
  itself; a class that leaves it out raises ``TypeError`` as soon as it is defined.
  A shared base such as
  :class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst` sets
  ``_abstract = True`` instead.

The :attr:`~spindoctor.obs.obs_inst.ObsInst.inst_config` property gives the block of
the camera that took the image, a :class:`~spindoctor.config.sections_camera.CameraBlock`
(see :ref:`config-camera-blocks`), so subclass methods can read instrument-specific
knobs without hard-coding them. A subclass's ``from_file`` takes the block from
:meth:`~spindoctor.config.config.Config.camera_block` and sets it on the new observation.

Per-instrument subclasses
=========================

Concrete subclasses live in ``src/spindoctor/obs/`` and are registered (via
the :mod:`spindoctor.obs` package's ``__init__.py``) under a per-mission /
per-instrument key consumed by :class:`~spindoctor.dataset.dataset.DataSet`.
Shipping subclasses:

- :class:`~spindoctor.obs.obs_inst_cassini_iss.ObsCassiniISS` — Cassini ISS
  NAC and WAC, read by ``host_cassini.CassiniISS`` from the ``rms-host-cassini``
  package.
- :class:`~spindoctor.obs.obs_inst_voyager_iss.ObsVoyagerISS` — Voyager 1 / 2
  ISS NA and WA cameras, read by ``host_voyager.VoyagerISS`` from the
  ``rms-host-voyager`` package.
- :class:`~spindoctor.obs.obs_inst_galileo_ssi.ObsGalileoSSI` — Galileo SSI,
  read by ``host_galileo.GalileoSSI`` from the ``rms-host-galileo`` package
  with ``full_fov=True``, which keeps the full sensor regardless of the on-chip
  window.
- :class:`~spindoctor.obs.obs_inst_newhorizons_lorri.ObsNewHorizonsLORRI` —
  New Horizons LORRI, read by ``host_new_horizons.NewHorizonsLORRI`` from the
  ``rms-host-new-horizons`` package.
- :class:`~spindoctor.obs.obs_inst_sim.ObsSim` — simulated-image observation
  backed by a validated YAML scene (bodies, rings, stars); renders the frame with
  the simulator's renderer and exposes the navigator the filtered idealized scene view
  ``obs.nav_params`` (see :doc:`dev_guide_simulator`). Its ellipsoid bodies are also
  registered in oops under identifiers of their own, so the production body
  model can navigate them. The observation base class gives the models nine members:
  ``has_oops_bodies`` (whether oops holds any of the frame's bodies), ``is_in_oops``
  (whether it holds one body), ``oops_key`` (the key a backplane method takes for a body and
  its Sun), ``oops_surface_key`` (the key of the body's surface alone), ``body_range_km``
  (a body's range in the unit the models compare ranges in), ``candidate_bodies``
  (the names of the bodies the frame may contain, nearest planet first), and
  ``oops_ring_key`` (the backplane name of a planet's ring plane, or None), and
  ``oops_ring_event_key`` (that ring plane with its light source, the event a shadow is
  asked of), and ``ring_occlusion_annuli`` (the planet's opaque annuli that can hide a star,
  from the configured table for a real frame and none for a scene). A real observation answers each from SPICE: ``has_oops_bodies`` and
  ``is_in_oops`` answer true, ``oops_key`` and ``oops_surface_key`` return the body's name,
  ``oops_ring_key`` and ``oops_ring_event_key`` return ``'<planet>:ring'``,
  ``body_range_km`` returns the oops range unchanged, and ``candidate_bodies`` lists the
  closest planet and its configured satellites.
  ``ObsSim`` overrides all nine and answers from the oops bodies and ring plane it
  registered, so its keys differ from the body's name.

Each real-camera subclass overrides :meth:`~spindoctor.obs.obs_inst.ObsInst.from_file` to
call its host, wires up the per-instrument PSF and photometric window, and forwards
per-image metadata into :meth:`~spindoctor.obs.obs_inst.ObsInst.get_public_metadata`.

Reading an image through its host
---------------------------------

Each real camera is read by a host package, one per mission, whose class method
``from_file`` returns an ``oops`` ``Snapshot``. The hosts behave alike:

- **What is read.** Given an image file, a host reads that file alone. Given the PDS3
  label, it reads the label and the image file beside it, and merges the metadata of
  the two under the PDS3 names. The data are the same either way. Some values come
  only from the PDS3 label, such as a clock count that the image file does not record,
  so every reader passes the label when there is one.
  :meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.host_file` makes that
  choice. Every reader's ``from_file`` takes the label as its ``label`` argument, and
  the programs that load an image from a dataset pass the label URL the dataset
  already holds (``ImageFile.label_file_url``), which is then the file read. For a
  caller that does not give a label, the instrument says where its labels are:
  :meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.label_files`, which each
  reader defines from the way its archive products are named, lists the candidate
  label files, and the first that exists is read. The image file is read alone only
  when none exists. A label that cannot be retrieved for another reason, such as a
  web server that does not answer, raises ``OSError``, and the image is recorded as
  ``image_read_error``: reading the image alone would publish less than the label
  gives, without any record of it.
- **Where values are.** A reader takes what it needs from the host's documented
  subfields by name, such as ``detector``, ``filter``, and the clock counts
  ``spacecraft_clock_start_count`` and ``spacecraft_clock_stop_count``, which every
  host spells as the PDS3 label does, and the C-kernel object, its clock, and whether
  the camera frame is frozen (``ck_object_id``, ``ck_sclk_id``, and
  ``spice_frame_is_frozen``). Everything else is in ``dict``, the merged metadata, with
  the types given by the label parser, except that a time is the text written in its
  label, never a ``datetime``. The two raw sources stay in ``label_dict`` and
  ``header_dict``.
- **Missing values.** A host leaves out a value that no label gives, or that a label
  gives as a placeholder such as ``UNK`` or ``N/A``: there is no subfield and no
  ``dict`` key, and never None. A reader therefore tests for the key, and publishes
  None, or an empty list, in its place. A list some of whose elements are missing is
  given as each host's documentation says: a host may make each missing element None,
  or keep the list as the label gives it, placeholders included. A reader that
  publishes such a list follows its host's rule and never publishes a placeholder as a
  value.
- **Errors.** No host checks the pointing when it reads an image. Where the SPICE
  kernels lack what the image needs, such as its pointing, ``cspyce`` raises its error,
  with the SPICE code, when the observation is first used, which is while the reader
  builds it. A host raises a subclass of ``oops.host.HostError`` when it cannot read or
  use a file, and ``OSError`` when the file cannot be found or retrieved; rms-oops
  raises ``oops.OopsValueError`` for a PDS3 label it cannot parse.
  :func:`~spindoctor.navigate_image_files.navigate_image_files` records an error
  carrying ``CKINSUFFDATA``, ``SPKINSUFFDATA``, or ``NOFRAMECONNECT`` as
  ``missing_spice_data``, and any other ``HostError``, ``OSError``, or
  ``OopsValueError`` as ``image_read_error``.

Each host documents its subfields, its merge rules, and its errors in its own
documentation, a user guide or the API reference.

Simulated-image instrument config: inherit / override / self-specify
--------------------------------------------------------------------

A simulated scene sets an ``instrument`` (``coiss_nac``, ``vgiss_1_nac``, ...) so its
:class:`~spindoctor.obs.obs_inst_sim.ObsSim` goes through
the same per-instrument units, noise, saturation, and PSF the navigator applies
to a real frame.
:func:`~spindoctor.sim.instruments.navigator_link.resolve_sim_inst_config` maps that
name to the matching ``config_2NN_instruments_*.yaml`` block (or the standalone ``sim``
block for the ``generic`` alias).

A scene may additionally carry an ``instrument_config`` mapping that is
**merged** over the resolved block (nested mappings merge key by key; scalars and
lists replace; a filter of another kind replaces the whole filter). The merged block is
parsed with the camera block's type and follows the same rules as every camera's
block. This gives three modes:

- **Inherit** -- omit ``instrument_config``; every setting tracks the instrument's
  config.
- **Override** -- supply only the keys to change; those are pinned to the scene and
  the rest still track the instrument.
- **Self-specify** -- choose ``generic`` and override everything; the scene's config
  is fully its own.

**Why it exists, and what breaks without it.** A sim scene used as a navigation
fixture wants reproducible behavior. If every setting is inherited live from a
real camera's config, then editing that camera's ``star_psf_sigma`` (or noise,
saturation, ...) silently shifts the recovered offset of
every sim scene that uses it -- re-blessing baselines for a change that had
nothing to do with the simulator. Pinning a key via ``instrument_config``
decouples it from the camera config: the merge produces a separate block, so a later
camera-config edit cannot reach a pinned key. Full self-specification (generic +
complete overrides) makes a scene immune to *all* instrument-config drift.

The block holds what the navigator believes about the camera. The image comes from the
instrument's simulator config entry and the scene's own ``detector`` and ``noise``
blocks, so overriding ``noise.saturation_dn`` here moves the level the navigator masks
at and leaves the image alone. The image shares two values with the block, the
missing-data marker and the matched PSF (see :doc:`dev_guide_simulator`). A scene can't
set ``data_units`` there: a frame's units come only from the instrument's
simulator config entry.

Adding a new instrument
=======================

The end-to-end checklist lives at
:doc:`dev_guide_extending`; the obs-side bullet is:

1. Subclass :class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst` in
   ``src/spindoctor/obs/obs_inst_<mission>_<inst>.py``, and set
   :attr:`~spindoctor.obs.obs_inst.ObsInst.model_source` to ``'spice'`` in the
   class body.
2. Implement :meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.label_files`
   with the instrument's own rule for where an image's label is, and
   :meth:`~spindoctor.obs.obs_inst.ObsInst.from_file` (pass
   ``host_file(path, label=label)`` to the mission's host package, as
   `Reading an image through its host`_ describes),
   :meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf`,
   :meth:`~spindoctor.obs.obs_inst.ObsInst.star_min_usable_vmag`,
   :meth:`~spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag`, and
   :meth:`~spindoctor.obs.obs_inst.ObsInst.get_public_metadata`.
3. Register the subclass in :mod:`spindoctor.obs` (``src/spindoctor/obs/__init__.py``)
   under the per-mission / per-instrument key the corresponding
   :class:`~spindoctor.dataset.dataset.DataSet` subclass passes to
   :meth:`~spindoctor.obs.obs_inst.ObsInst.from_file`.
4. Add the per-instrument config block at
   ``src/spindoctor/config_files/config_2NN_instruments_<mission>_<inst>.yaml`` so
   :attr:`~spindoctor.obs.obs_inst.ObsInst.inst_config` carries the instrument's tuning
   knobs. The block sets ``data_units`` and the other camera-block keys (see
   :ref:`config-camera-blocks`).

API reference
=============

The autodocumented API surface is at :doc:`/api_reference/api_obs`.
