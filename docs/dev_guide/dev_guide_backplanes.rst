==========
Backplanes
==========

The :mod:`backplanes` package writes per-pixel geometry products (longitude,
latitude, incidence / emission / phase angles, ring radius, resolution, ...)
for a navigated image, packaged as a multi-extension FITS file plus a sidecar
metadata JSON. Backplanes are the geometry input that downstream PDS4 bundles
ship and that operator-side analysis tools (mosaicing, photometric correction,
limb fitting) consume.

This chapter is the developer's reference for the pipeline's internals — the
phase structure, the per-source generation algorithms, the distance-aware
merge, and the FITS writer's HDU layout. The CLI walkthrough, configurable
backplane list, and FITS / sidecar shape from a user's perspective lives at
:doc:`/user_guide/user_guide_backplanes`.

Overview
========

A backplane is a sensor-shaped float array carrying one geometric quantity per
pixel. ``oops`` exposes dozens of backplane methods on its
:class:`~oops.backplane.Backplane` class — every quantity the
SPICE prediction can resolve at the pixel grid (planetographic latitude,
photon-arrival timestamps, sub-solar / sub-observer angles, ring-orbit phase,
...). The backplanes pipeline picks a configurable subset of those methods,
evaluates them once per applicable source (each body in the inventory, plus
the ring system), merges the per-source results into one master array per
backplane name (so the per-pixel output is unambiguous when a body silhouette
overlaps the rings), and writes the result.

The pipeline preserves the navigated pointing. ``sd_backplanes`` reads the
``_metadata.json`` produced by ``sd_offset``, applies the recorded pointing
to the :class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` — the corrected
C-matrix by frame replacement when the record carries a usable one, else the
``(dv, du)`` offset via :class:`oops.fov.OffsetFOV`, and when the furnished
kernel pool *already* answers the corrected attitude (corrected C-kernels
furnished at load time) it deliberately applies nothing at all, since either
mechanism would double-correct (see
:doc:`dev_guide_ck_kernels` for the reader mechanism and its fallback
ladder) — and *then* evaluates every backplane. Every output pixel is
therefore the geometry that the navigation step says it is — not the
geometry that the raw SPICE prediction would have produced before the
correction.

Pipeline overview
=================

Per-image, the driver runs three phases:

1. **Build the pointing-corrected snapshot.**  Read the per-image navigation
   record through the stage's
   :class:`~spindoctor.cli.reproj.pointing_source.PointingSource` -- the
   ``_metadata.json`` document under ``--nav-results-root``, or one row of the
   results index named by ``--results-index-db`` -- refuse to proceed if
   ``status != 'success'``, build the per-instrument
   :class:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst` with
   ``extfov_margin_vu=(0, 0)`` (backplanes are evaluated on the sensor
   only, not on the extended FOV used by navigation), apply the recorded
   pointing via :func:`~spindoctor.cli.reproj.offsets.select_pointing` /
   :func:`~spindoctor.cli.reproj.offsets.apply_pointing_to_obs` (the
   corrected C-matrix when usable, else the navigated offset via
   :class:`oops.fov.OffsetFOV`; an already-corrected kernel pool is left
   alone), and stash it as ``snapshot``.
2. **Evaluate per-source backplanes.**
   :func:`~spindoctor.cli.backplanes.backplanes_bodies.create_body_backplanes` walks
   every body in the per-image inventory and, for each, builds a clipped
   meshgrid around the body's bounding box (no oversampling — backplanes
   target sensor-resolution accuracy) and evaluates the configured body
   backplane methods against an ``oops.Backplane`` over that meshgrid.
   :func:`~spindoctor.cli.backplanes.backplanes_rings.create_ring_backplanes` evaluates
   the configured ring backplane methods against the snapshot's
   full-frame ``snapshot.bp``. Both functions return per-pixel arrays
   plus the per-source ``distance`` array used by phase 3.
3. **Distance-aware merge + write.**
   :func:`~spindoctor.cli.backplanes.merge.merge_sources_into_master` gives each
   body plane the values of the nearest body at each pixel, and each ring plane the
   ring values wherever no body is nearer than the ring plane. The merge also fills
   a per-pixel ``BODY_ID_MAP`` carrying the NAIF ID of the nearest body at each
   pixel.  :func:`~spindoctor.cli.backplanes.writer.write_fits`
   serializes the master arrays and the body-ID map to FITS, attaching
   the ``BUNIT`` header from the per-backplane config, and writes a
   companion ``_backplane_metadata.json`` with per-body inventory and
   per-backplane min/max statistics, taken from the merged master arrays.

Phase 1 skips the image if the navigation step did not converge, writing no
FITS for it; the downstream PDS4 driver also refuses to render a label for an
image whose backplane FITS is missing, so a single missing product propagates
cleanly.
A failure belongs to its image: the driver reports it against that image,
counts it, and goes on to the next one, closing the pass with a summary of
how many images were done, skipped and failed.

Entry points
============

``sd_backplanes`` and ``sd_backplanes_cloud_tasks``
(``src/spindoctor/cli/sd_backplanes.py`` and ``src/spindoctor/cli/sd_backplanes_cloud_tasks.py``)
are thin CLI wrappers around
:func:`~spindoctor.cli.backplanes.backplanes.generate_backplanes_image_files`. CLI flags,
selection options, and per-batch behavior are documented at
:doc:`/user_guide/user_guide_backplanes`. Code that embeds backplane generation in a
Python pipeline calls the function directly.

Restrictions and assumptions
============================

- **Snapshots only.**  The pipeline supports
  :class:`~oops.observation.snapshot.Snapshot`-derived observations only;
  push-broom and other observation modes are rejected at the
  ``isinstance(obs, ObsSnapshot)`` check. Adding a non-snapshot path
  requires a different per-source meshgrid construction (rate-and-state
  geometry) that the existing bodies / rings helpers do not implement.
- **Sensor frame, not extfov.**  Backplanes are evaluated on the sensor
  pixel grid (``extfov_margin_vu=(0, 0)``). The extended-FOV margin used
  by navigation does not appear in the FITS file.
- **A successful record supplying no offset is processed, not refused.**
  The rule applies below the status check of phase 1: a record whose
  ``status`` is anything but ``success`` is skipped before its offset is
  ever read.  A ``success`` record that reports ``offset = None``, or
  carries no ``offset`` key at all, and has no usable C-matrix is
  processed on uncorrected pointing with a warning, which means the
  resulting backplanes carry the raw SPICE prediction's geometry; the
  result reports
  ``pointing_source: 'none'``, ``uncorrected_pointing: true`` and the
  reason (``null_offset`` or ``missing_offset_key``).  The two are one
  class to this stage on purpose: the results index stores an absent
  offset and a null one in the same NULL column pair, so a stage that
  refused one and processed the other would build a product from a
  document and refuse the same image read as a row.  Operators who want
  to refuse those images can filter on ``confidence_tier`` before
  running the bundle step.
- **Per-body bounding-box evaluation.**  Body backplanes are evaluated
  on a meshgrid clipped to the body's predicted bounding box (no
  oversampling). Pixels outside any body's bounding box and outside
  the ring system have no backplane contribution and carry the masked
  value in the master arrays.

Per-source backplane generation
===============================

Bodies
------

:func:`~spindoctor.cli.backplanes.backplanes_bodies.create_body_backplanes` evaluates the
configured ``backplanes.bodies`` list against every body in the per-image
inventory. For each body:

1. Query the per-image inventory to get the body's predicted bounding
   box (``u_min_unclipped`` … ``v_max_unclipped``); clip into the
   sensor. Bodies with no overlap contribute nothing.
2. Build a meshgrid of pixel centers inside the clipped bounding box,
   build an :class:`oops.backplane.Backplane` over that meshgrid, and
   evaluate every method named in ``backplanes.bodies``.
3. Mask each per-pixel array against the body silhouette (the
   incidence-angle backplane returns finite where the line of sight
   intersects the body); embed the masked array into a sensor-shaped
   frame so the merge step can work pixel-by-pixel without per-body
   coordinate math.
4. Compute the body's per-pixel distance (the distance backplane on
   the same meshgrid) for the merge step.
5. Record the body's NAIF ID and the per-backplane min/max for the
   sidecar JSON.

A simulated frame's backplanes come from its truth record,
:class:`~spindoctor.obs.obs_inst_sim.SimTruth`, which the stage loads with
:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.from_file_with_truth` and hands to the body
backplanes and to the writer as ``sim_truth``. The record's renderer inventory takes the
place of the SPICE inventory, and each simulated body takes the
``_create_simulated_body_backplane`` path: the per-pixel array is a
synthesized constant within the simulated body's mask
(``sim_truth.body_mask_map[body_name]`` if present, otherwise the body
slot in ``sim_truth.body_index_map`` matched against
``sim_truth.body_order_near_to_far``). Simulation produces deterministic
fake NAIF IDs so the merge step does not crash when a simulated body has
no SPICE entry.

Rings
-----

:func:`~spindoctor.cli.backplanes.backplanes_rings.create_ring_backplanes` evaluates the
configured ``backplanes.rings`` list against the snapshot's full-frame
``snapshot.bp``. Unlike bodies the ring backplanes do not need a
clipped meshgrid — the ring system covers a continuous range of radii
across the FOV, and ``oops``'s ring backplanes are cheap on a
sensor-shaped grid.

The ring step also produces a per-pixel ``distance`` array (distance from
the spacecraft to the ring intersection point along the line of sight)
that the merge step compares to per-body distances to decide which source
owns each pixel.

The ring target is the one :func:`~spindoctor.cli.backplanes.backplanes_rings.ring_target`
returns for the image's closest planet: ``SATURN_MAIN_RINGS`` for Saturn, whose main rings
the ring backplanes cover, and ``<PLANET>_RING_SYSTEM`` for any other.  The ring step also
takes the incidence angle of sunlight on that target's plane, once for the image, through
``oops``'s ``ring_center_incidence_angle`` on the same full-frame backplane: the angle at
the ring system's center, for the light that reaches the camera at the observation's
midtime, measured from the normal on the plane's sunlit side, converted to degrees as a
:class:`~spindoctor.cli.backplanes.backplanes_rings.RingIncidenceAngle`.  Sunlight falls
on a ring plane at one angle over an image -- on a real frame the angle at the center
differs from every ring pixel's by a few thousandths of a degree -- so no backplane holds
it.  The stage records the target and the angle for every image with a closest planet,
whether or not any pixel is on the rings.  It also keeps the angle at each pixel,
``oops``'s ``ring_incidence_angle`` on the same target and measured the same way, which no
plane holds either: the writer records its least, greatest, and mean over the ring pixels
the merged planes hold, beside the angle at the center.

Distance-aware merge
====================

:func:`~spindoctor.cli.backplanes.merge.merge_sources_into_master` treats bodies and
rings by two rules, because a body is opaque and the rings are translucent.

- **Body planes.** At each pixel, the body planes take the values of the nearest body
  whose silhouette covers it. A nearer body hides a farther one. The ring plane does
  not hide a body: the rings are translucent, so the body behind them is still seen, and
  its latitude, longitude, and angles there are still the right answer.
- **Ring planes.** The ring planes take the ring values wherever the ring plane is
  intercepted and no body is nearer along the line of sight. A body in front of the
  rings hides them.

So a pixel where the rings lie in front of a body carries both: the body's values in
the body planes and the ring values in the ring planes. Body planes and ring planes are
different planes, so the two never compete for one value. Pixels that neither rule
fills carry the masked value.

The masked value is ``products.backplanes.masked_value`` in
``config_400_products_backplanes.yaml``, ``-999.0`` as shipped. It sits outside the
range of every plane written, so one comparison -- ``!= masked_value`` --
identifies the measured pixels of any plane, and the PDS4 label declares it
as the array's missing constant. ``BODY_ID_MAP`` is the exception: it is the
body identity map rather than a measurement, and ``0`` is not a NAIF ID, so
zero there already means no body claimed the pixel.

The function also fills a sensor-shaped ``BODY_ID_MAP`` carrying, per pixel, the NAIF
ID of the body whose values the body planes hold there, so it follows the body-plane
rule: where the rings lie in front of a body, the map names the body. It is a map of
bodies only. The rings have no NAIF ID, and a pixel that shows only the rings holds
``0`` like any other pixel no body claimed; the ring planes' own values say where the
rings are. A frame that shows no body at all therefore writes no ``BODY_ID_MAP``, because
the writer omits an empty map. Bodies use their real NAIF IDs; a simulated body whose
name SPICE does not know uses its synthesized fake ID, so the map is well-formed on
simulated images too.

FITS writer
===========

:func:`~spindoctor.cli.backplanes.writer.write_fits` serializes the master arrays. The
output FITS file structure:

- **Primary HDU** — empty, conventional placeholder.
- **BODY_ID_MAP HDU** — first ImageHDU, ``int32`` per-pixel NAIF IDs;
  emitted only when at least one pixel has a non-zero ID.
- **One HDU per backplane** — name from ``backplanes.bodies[i].name`` /
  ``backplanes.rings[i].name``, ``BUNIT`` header from the per-backplane
  ``units`` field, ``float32`` data. Backplanes that are entirely the
  masked value on this image are omitted (a body backplane on a
  no-body-in-FOV image contributes no HDU).

Alongside the FITS file the writer drops a companion
``<image>_backplane_metadata.json`` with two top-level keys, ``bodies``
and ``rings``:

- ``bodies`` holds one entry per body in the field of view, keyed by body
  name. Each entry carries a ``backplanes`` sub-dict of per-backplane
  statistics, ``center_uv`` — the body's predicted center as ``[v, u]``, a
  pixel-corner position in the nominal frame (see
  :ref:`coordinate-systems`) — ``center_range``, the range to that center
  in km, and ``size_uv``, the body's ``[u, v]`` pixel diameters.
- ``rings`` holds the ring target the ring backplanes were computed for
  (``target``), the incidence angle of sunlight on its plane
  (``incidence_angle``: its ``value`` at the ring system's center and, when
  a ring plane has a value anywhere, its ``min``, ``max`` and ``mean`` over
  the pixels where one does, in degrees with their unit), and a
  ``backplanes`` sub-dict of the same per-backplane statistics.

A ``backplanes`` sub-dict is keyed by backplane name, and each entry gives
the min and the max over that backplane's valid pixels.  The PDS4 bundle's
rings index states the incidence angle's ``min``, ``max`` and ``mean`` and
the ring longitude's wrapped range (below), and no data label states either.

Each statistic states the unit its values are in, which for an angular plane
is not the unit of the array it was taken from.

Every statistic is taken from the master arrays the FITS holds, after the merge,
over the pixels where the plane has a value, so that it summarizes exactly what a
reader of the FITS finds: a body's over the pixels ``BODY_ID_MAP`` gives the body,
and the rings' over every pixel.  A pixel of the rings or of a body that a nearer
body covers holds the nearer body's value, so it counts for the nearer body alone,
and a body a nearer body hides entirely is recorded with no statistic.  The body
and ring steps compute none of their own.

The ring longitude statistic (plane
:data:`~spindoctor.cli.backplanes.backplanes_rings.RING_LONGITUDE`) also records its range
wrapped at zero, ``wrapped_min`` and ``wrapped_max``, which
:func:`~spindoctor.cli.backplanes.statistics.wrapped_range` finds over the same pixels.
Sorted around the circle, the longitudes leave a gap between each one and the next, and
one of those gaps runs across zero, from the greatest longitude back to the least. The
widest gap is the part of the circle the image does not cover. The arc runs from the
longitude just after that gap to the one just before it, so when the arc crosses zero its
start is greater than its end.  Longitudes that leave
no gap wider than the coarsest value of the ring longitudinal resolution (plane
:data:`~spindoctor.cli.backplanes.backplanes_rings.RING_LONGITUDINAL_RESOLUTION`) cover
the whole circle, recorded as 0 to 360.  With no value of that plane, as when the
configuration declares none, the statistic records no wrapped range.

Each body's longitude statistic (plane
:data:`~spindoctor.cli.backplanes.backplanes_bodies.BODY_LONGITUDE`) records its range
wrapped at zero too, by the same rule, over the pixels that ``BODY_ID_MAP`` assigns to the
body.  A body's resolutions are sizes on its surface, in km per pixel, so the widest gap
that leaves the circle covered is instead the widest longitude step between two of the
body's pixels that share an edge, taken the short way round the circle, as
:func:`~spindoctor.cli.backplanes.statistics.longitude_step` finds it.  Longitude changes
fastest from pixel to pixel near the limb and round a pole in view, where every longitude
meets, so the step is as wide as any gap the body's sampling leaves: a body seen round a
pole covers the whole circle, and one seen from its equator the arc its visible side
spans.  The angle a pixel spans on the surface, from the body's coarsest resolution and
its radius, is not the threshold: it grows without bound toward the limb, where the
surface turns edge-on, and a small body's would be wider than the half of it out of view,
reading every view of it as the whole circle.  A body whose longitude plane has no value
records no statistic, and so no range.

The PDS4 bundle generator (:doc:`dev_guide_pds4`) reads this sidecar
when rendering the per-image data label.

Units: radians in the arrays, degrees in the statistics
=======================================================

An angular backplane array is written in radians, and its ``BUNIT`` header
says so. The statistics in the metadata document are in degrees, because they
become columns of the bundle's index tables, which people read; each statistic
records its unit.

:func:`~spindoctor.cli.backplanes.statistics.statistics_units` holds the rule.
If the part of a unit before any ``/`` is exactly ``rad``, it becomes ``deg``
and the rest is kept, so ``rad/pixel`` becomes ``deg/pixel``. Every other unit
is left alone. An angular unit other than ``rad`` (``mrad``, ``arcsec``) would
need a change to that function, and every unit needs a format in
:data:`~spindoctor.cli.pds4.index_columns.INDEX_VALUE_FORMATS`. Two tests over the
shipped configuration fail on a unit that needs either change: one allows only
the measures ``rad``, ``deg`` and ``km``, and the other looks every unit up in
that table.

``sd_backplane_viewer`` has its own rule: it shows in degrees a plane whose
``BUNIT`` is ``rad`` in any letter case, or whose name contains ``longitude``,
``latitude``, ``incidence``, ``emission`` or ``phase``.

Configuration
=============

The configurable backplane list lives in
``src/spindoctor/config_files/config_400_products_backplanes.yaml`` under the ``backplanes``
section. When the configuration loads, the section is parsed into a
:class:`~spindoctor.config.sections_products.BackplanesSection`, exposed as
``config.products.backplanes``, and each plane into a
:class:`~spindoctor.config.sections_products.PlaneEntry`. The loader refuses a plane
that lacks a ``name``, ``method``, ``units``, or ``index``. The full YAML schema and
the shipping defaults are documented at :doc:`/user_guide/user_guide_backplanes`; this
section covers the developer-facing parts of the contract.

- ``method`` resolves against :class:`oops.backplane.Backplane` by name at
  evaluation time. The loader checks only that it is a string, so a misspelled method
  goes unnoticed until the body or rings step calls it on a real image. A test confirms
  that every shipped ``method`` is a method of the class. Check a new one against the
  ``oops`` source before you add it.
- The body / rings dispatch is a hard split: ``backplanes.bodies`` entries
  are evaluated against the per-body meshgrid and merged with body
  ``distance``; ``backplanes.rings`` entries are evaluated against the
  full-frame ``snapshot.bp`` and merged with ring ``distance``. An entry
  in the wrong list fails at evaluation time.
- The :class:`~spindoctor.config.config.Config` loader's deep-merge rules apply
  to the ``backplanes`` block the same way they apply elsewhere; an
  override file overwrites the per-source list wholesale (lists are
  overwritten, not appended). See
  :doc:`dev_guide_config_and_static_data` for the loader contract.

Per-instrument overrides are not exposed — every instrument gets the same
backplane set. An instrument-specific backplane would require a per-
instrument ``backplanes`` block in ``config_2NN_instruments_*.yaml`` plus a
config-merge hook in :func:`~spindoctor.cli.backplanes.backplanes.generate_backplanes_image_files`
to splice it onto the global list.

Snapshot helpers
================

The backplanes pipeline relies on four helpers added to
:class:`~spindoctor.obs.obs_snapshot.ObsSnapshot` (also consumed by the navigation
pipeline):

- :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.inventory_body_in_fov` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.inventory_body_in_extfov` —
  consume an ``oops`` inventory entry and return whether the predicted
  body bounding box overlaps the sensor / extended FOV. The body
  backplane step queries the inventory and uses these to decide which
  bodies contribute.
- :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_rect_fov` /
  :meth:`~spindoctor.obs.obs_snapshot.ObsSnapshot.clip_rect_extfov` — clamp a
  rectangle ``(u_min, u_max, v_min, v_max)`` into the sensor / extended
  FOV. The body backplane step uses ``clip_rect_fov`` on every body's
  inflated inventory bounding box before building the per-body meshgrid.

These helpers are documented in :doc:`dev_guide_observations`.

Adding a backplane
==================

1. Pick the source (body or rings) and the corresponding ``oops``
   :class:`~oops.backplane.Backplane` method to call. Verify the
   method exists by reading the ``oops`` source; the loader does not check
   the name against the class.
2. Append a ``{name, method, units, index}`` entry to the matching list in
   ``config_400_products_backplanes.yaml``. Pick a ``name`` that scans well as a FITS HDU name
   (uppercase or snake_case, no spaces). ``units`` describes the array, which for an
   angular plane means radians; the statistics are converted from it, per the units
   section above. The ``index`` block gives the names of the two columns that the PDS4
   bundle's global index tables use for the plane's statistic, their data type, and their
   descriptions (see :doc:`dev_guide_pds4`).
3. Rebuild a sample image with ``sd_backplanes`` and verify the new
   HDU appears in the FITS file with the expected ``BUNIT`` header and
   non-trivial pixel content (use ``sd_backplane_viewer`` for a quick
   visual check).
4. If the new backplane is consumed by the PDS4 bundle, extend the
   per-dataset ``data.lblx`` template to declare the corresponding
   ``Array_2D_Image`` element and update
   :meth:`~spindoctor.dataset.dataset.DataSet.pds4_template_variables` to
   surface the relevant per-HDU stats (min, max, units) into the
   template's variable dict. See :doc:`dev_guide_pds4`.

Testing
=======

A smoke test under ``experiments/backplanes/`` drives the end-to-end
pipeline against a simulated-image JSON, verifies the FITS file
structure, and asserts that simulated per-body backplanes respect each
body's mask (so a fake backplane does not paint a rectangular block
beyond the simulated body's edge).

Per-component unit tests under ``tests/backplanes/`` (where they exist)
cover the merge-step distance comparison, the per-body bounding-box
clipping, and the writer's ``BODY_ID_MAP`` emission rule.

API reference
=============

The :mod:`backplanes` package has no autogenerated entry under
:doc:`/api_reference`; the public surface is the functions listed
below:

- :func:`~spindoctor.cli.backplanes.backplanes.generate_backplanes_image_files` —
  per-image driver.
- :func:`~spindoctor.cli.backplanes.backplanes_bodies.create_body_backplanes` — body
  source.
- :func:`~spindoctor.cli.backplanes.backplanes_rings.create_ring_backplanes` — ring
  source.
- :func:`~spindoctor.cli.backplanes.backplanes_bodies.backplane_body_names` and
  :func:`~spindoctor.cli.backplanes.backplanes_rings.ring_target` — the bodies the stage
  looks for in an image of one planet's system, and the ring target it computes that
  image's ring backplanes for, which name them in the metadata document.
- :func:`~spindoctor.cli.backplanes.statistics.plane_statistics` — per-plane
  reduction to a minimum, a maximum and the unit they are in, over
  :func:`~spindoctor.cli.backplanes.statistics.statistics_units`.
- :func:`~spindoctor.cli.backplanes.merge.merge_sources_into_master` — distance-aware
  merge.
- :func:`~spindoctor.cli.backplanes.writer.write_fits` — FITS + sidecar writer.
