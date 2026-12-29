===================
The Image Simulator
===================

Overview
========

The image simulator (the ``spindoctor.sim`` package) renders synthetic spacecraft
frames -- stars, planetary bodies, and rings, with a realistic detector model --
from operator-supplied geometry rather than from SPICE. It exists to **test and
validate the navigation pipeline**, not as an end-user product: because every
simulated frame's true pointing offset is known by construction, a simulated
image is the only frame whose navigation answer can be checked exactly. The
simulator drives the algorithmic-invariant tests, the regression baselines, the
single-variable sensitivity sweeps, and the sensitivity report
(:doc:`/simulator_report/simulator_report`).

Its results are reproducibility and self-consistency results, measured mostly on
the Cassini NAC. On a simulated frame the production star model navigates the scene's stars. The
production body, ring, and haze models navigate whatever the scene registers in oops.
The navigator predicts every body, a mesh body included, as an ellipsoid, because it
has no shape model of any body. An edge-on ring system does not supply ring features. A body shades as the
navigator's Lambert template does only when its scene states
``photometric_law: lambert``. The default law is lunar-Lambert, and below about 104
degrees phase it differs from the template, so there a recovery also measures the
template's bias (see :ref:`sim-photometric-laws`). A recovered offset says how tightly
the techniques converge on a frame drawn by their own kind of model, not how accurately
navigation works on a real frame.
The confidence values the navigator reports are provisional: they were fitted on
a simulated campaign. :ref:`sim-capability-envelope` sets out what the simulator
can and cannot establish.

The simulator has three equally valid entry points (the "three peers"):

- the **Python API** (:func:`spindoctor.sim.render.driver.render_scene`, a thin
  cached driver over the stage pipeline in :mod:`spindoctor.sim.render`),
- the **YAML scene catalog** under ``tests/integration/sim_scenes/`` (validated by
  :mod:`spindoctor.sim.scene`), which is the durable test artifact, and
- the **GUI** ``sd_create_simulated_image`` (the ``spindoctor.ui.sim_editor``
  package), an interactive editor for the same parameters.

The Python API and the YAML catalog reach every scene key. The editor has a control
for every key except the two listed under :ref:`keys without controls
<sim-editor-keys-without-controls>`, and a
test sets every one of its controls and checks that the keys written cover the scene's
field table, so a key added to the field table without a control fails it. A key that
the scene's camera or its other keys leave unused keeps its control, grayed out. Adding
a physical effect means adding it to the renderer and to the scene's field table, which
generates the editor's control for a scalar key; a key of any other type gets a control
written by hand or a place on that list. All three
hold a scene to the same rules: every render validates its scene first, whether
the scene came from a file, a Python dict, or the editor. The editor's fast preview
and its full render are both such renders. The navigator side -- how a simulated
frame is turned into ``NavFeature`` objects and navigated -- is documented in the
navigation-model chapters
(:doc:`dev_guide_navigation_models`) and, for stars, in
:ref:`star-simulated-frames`; this chapter documents the
architecture, the rendering side, and the scene formats.

.. _sim-glossary:

Terms
=====

The simulator's code and its developer guide pages use these words with one meaning
each:

- **scene**: the full scene mapping a render reads, with every idealized, truth, and
  test-only key; a scene file holds one.
- **navigator view**: the part of the scene the navigator side reads,
  ``obs.nav_params``, a :class:`~spindoctor.sim.scene.idealized.NavigatorScene` built by
  :func:`~spindoctor.sim.scene.boundary.build_nav_params` (see
  :ref:`sim-information-boundary`).
- **instrument entry**: one simulated camera's entry in the instrument catalog,
  read from a file under ``sim/instruments/configs/`` (see :ref:`sim-instrument-files`).
- **navigator block**: the navigator's configuration block that an instrument entry
  points at, for the camera the entry emulates.
  :func:`~spindoctor.sim.instruments.navigator_link.resolve_sim_inst_config` returns it
  with the scene's ``instrument_config`` merged over it.
- **detector defaults**: an instrument entry's ``detector`` block with the scene's
  readout mode merged over it. They also carry the entry's per-mode artifact shape
  defaults, under ``artifact_modes``, when the entry states any.
  :func:`~spindoctor.sim.instruments.resolvers.resolve_detector_defaults` returns them.
  :func:`~spindoctor.sim.instruments.resolvers.resolve_detector_defaults_native`
  returns the entry's native values, before any readout mode is merged.
- **truth**: information only the test knows, which the navigator side must never
  see. It is carried by the scene's truth keys
  (:data:`~spindoctor.sim.scene.boundary.TRUTH_KEYS`) and by what the render produced
  about the image, the frame's
  :attr:`~spindoctor.sim.render.stages.SimFrame.truth` (masks, index maps, the star
  inventory, and realized artifact counts).
- **mode**: an artifact mode (see :ref:`sim-artifact-framework`). Every other kind of
  mode carries its qualifier: readout mode, orbit m-mode, quantization mode, and
  shading mode.

.. _sim-two-sided:

The two-sided architecture
==========================

The simulator is split into two sides that exchange information through exactly
one channel. Understanding this split comes before everything else in this
chapter, because a change that quietly bridges it destroys the property the
simulator exists to provide: that a recovery error, the recovered offset minus the
planted offset, comes only from the techniques and from the mismatches and noise that the
scene declares.

**The image side** renders the frame the navigator is given, reading the *full*
scene -- including every planted error, noise knob, and contaminant. It lives in
:mod:`spindoctor.sim.render`, whose stages each have a subpackage (paths are
relative to ``sim/render/``):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Module
     - Role
   * - ``driver.py``
     - The entry point, :func:`~spindoctor.sim.render.driver.render_scene`: it
       validates the scene and runs the pipeline on a fresh frame, behind a render
       cache (see :ref:`sim-stage-pipeline`).
   * - ``stages.py``
     - The :class:`~spindoctor.sim.render.stages.SimFrame` dataclass and the
       :class:`~spindoctor.sim.render.stages.Stage` protocol (see
       :ref:`sim-stage-pipeline`).
   * - ``settings.py``
     - The :class:`~spindoctor.sim.render.settings.RenderSettings` record of what one
       render does, which
       :func:`~spindoctor.sim.render.settings.resolve_render_settings` builds once
       before the first stage runs (see :ref:`sim-stage-pipeline`).
   * - ``pipeline.py``
     - The fixed-order stage registry and ``run_pipeline`` driver.
   * - ``radiance/compose.py``
     - Composes the noise-free signal image in named steps: the pointing error, the
       background and catalog stars, the placement of the bodies and the ring
       system, the compositing, the per-class layers for differential smear, and the
       truth.
   * - ``radiance/compositing.py``
     - The radiance stage's compositing step: paints the bodies and the ring system
       far to near, applies the ring system to the pixels that go into the stack at
       each depth, orders the bodies by their ``range_km``, dims the stars behind the stack, and replays the
       stack class by class for differential smear.
   * - ``bodies/render.py`` / ``bodies/placement.py``
     - Sends each body to the renderer that draws it, chooses the canvas it is drawn
       on, and moves the drawing into the frame (see :ref:`sim-body-renderer`).
   * - ``bodies/ellipsoid.py`` / ``bodies/ellipsoid_grid.py`` /
       ``bodies/ellipsoid_relief.py`` / ``bodies/craters.py`` /
       ``bodies/texture.py`` / ``bodies/mesh.py``
     - The ellipsoid renderer (relief, photometric laws, craters, surface texture,
       transits) with its grids, its relief shading, and its crater carving, and the
       polyhedral-mesh renderer. The relief field (``bodies/relief.py``), the search
       along each line of sight for its terrain (``bodies/relief_sight.py``), and the
       photometric laws (``bodies/photometry.py``) sit beside them.
   * - ``bodies/translate.py``
     - Moves a body drawn at a reference position into place by linear
       interpolation, resampling only the box the body covers. The drawing can be the
       size of the frame or reach past it. For a drawing the size of the frame, the
       result inside that box is bit-identical to shifting the whole frame.
   * - ``optics/lit_clusters.py``
     - Groups the lit pixels of a render-grid plane into clusters, so that the
       distortion warp and the PSF blur process each cluster on its own crop.
   * - ``rings/render.py``
     - The optical-depth ring-system renderer: radial tau features on
       perturbed orbits, projected through the shared opening-angle
       geometry, lit by the single-scattering closed forms, and composited
       as a transmission screen (see :ref:`sim-ring-system`). Its steps are named
       functions: the drawn opening angle and lit face, the closed forms at the pixel
       centers, the integration of the pixels cut by a boundary or ramp, the azimuthal
       structure, the moonlet discs, and the planet's shadow.
   * - ``rings/plane.py`` / ``rings/optical_depth.py``
     - The ring plane as the render grid sees it (the ring-plane radius, longitude, and
       radial scale of every pixel center, and the bounding boxes they give a feature),
       and the features' composed optical depth: the tau and emission weights at the
       pixel centers, the boundaries and ramp bands inside pixel footprints, and the
       propeller lobes.
   * - ``radiance/stars.py`` / ``radiance/sky.py``
     - The catalog-star renderer with the point-mass deposit, and the background
       sky field.
   * - ``optics/stage.py``
     - The optical-path stage: it runs motion smear, residual distortion, the
       whole-scene PSF, ghost reflections, and the stray-light field in a fixed
       internal order (see :ref:`sim-optics-stage`). The smear, distortion,
       PSF, and ghost sub-stages live in the sibling modules ``smear.py``,
       ``distortion.py``, ``psf.py``, and ``ghosts.py``.
   * - ``detector/``
     - The detector stage as a package: the CCD electron chain, the vidicon DN
       chain, and the calibrated-I/F inversion (``chain.py``), the
       resolved-parameter view (``params.py``), and one module per kind of effect:
       ``shot_noise.py``, ``dark.py``, ``bias.py``, ``banding.py``,
       ``pixel_defects.py``, ``fixed_pattern.py``, ``transients.py``,
       ``saturation.py``, ``shutter.py``, ``vidicon.py``, and
       ``quantization.py`` with its companding tables (``sqrt_lut.py``).
       ``detector_maps.py`` holds the maps that stay the same for a detector in
       every scene (see :ref:`sim-detector-stage`).
   * - ``telemetry/stage.py``
     - Transmission loss: applies every telemetry mode in one loop, in slot
       order, through its applier in the stage's applier table, then the
       per-pixel missing-data markers.
   * - ``telemetry/loss.py``
     - The structured telemetry-loss appliers (missing / partial /
       alternating lines, missing blocks, garble, dead pixels, commanded
       frame shapes), each recording its realized geometry into the frame
       truth. The test helper ``tests/spindoctor/sim/artifact_counts.py``
       counts those records (see :ref:`sim-artifact-truth`).
   * - ``telemetry/artifacts.py``
     - Telemetry-stage artifacts beyond packet loss: lossy DCT compression
       blockiness and the scars of a ground pipeline's geometric correction
       (reseau-removal patches at a camera's reseau marks).
   * - ``feature_loci.py``
     - Navigation-feature loci (body / ring rows, limb and star pixels)
       extracted from the frame truth for adversarial artifact placement.
   * - ``roll.py``
     - Turns a body, and any image-plane vector, by the planted camera roll
       (see :ref:`the planted roll <sim-planted-roll>`), and holds the render's
       planted pointing error, which places every body and ring system.
   * - ``bodies/atmosphere.py``
     - The haze-limb layer for atmospheric (Titan-class) bodies: an
       exponential haze column over the disc and above the limb, giving a soft
       limb, a surface dimmed or hidden by the column, a terminator that
       brightens past 90 deg, and a forward-scattering ring of light at high
       phase (see :ref:`sim-atmosphere`).
   * - ``bodies/haze_columns.py``
     - The haze columns of that layer over the box around the body: the column
       down to the surface over the disc, the tangent column above the limb, and
       the disc-side structure, in that order.
   * - ``bodies/haze_scattering.py``
     - The reflectance of a haze column of finite optical depth, single and
       multiple scattering together, and the effective cosines of grazing
       paths (see :ref:`sim-atmosphere`).
   * - ``bodies/haze_geometry.py``
     - The image-plane geometry of that haze: the box it is evaluated in, the
       latitude of the column a pixel sees, and the surface incidence under the
       disc.
   * - ``bodies/haze.py``
     - The optional symmetry-breaking structure of that haze layer: axis tilt,
       hemispheric and azimuthal falloff variation, an interior brightness
       ramp, and cloud blobs. Bypassed entirely when a body's ``atmosphere``
       block sets none of its keys (see :ref:`sim-atmosphere`).

The image side reads each simulated camera's settings from the instrument
catalog, :mod:`spindoctor.sim.instruments`, whose configuration files are under
``sim/instruments/configs/``, and the artifact modes it can plant from the
registry beside it in :mod:`spindoctor.sim` (paths are relative to ``sim/``):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Module
     - Role
   * - ``instruments/catalog.py``
     - Reads the instrument files, merges each entry over its ``base``, parses
       the result, and runs the checks that span entries (see
       :ref:`sim-instrument-files`).
   * - ``instruments/schema.py``
     - The typed schema of an entry: each key's type and range, which keys an
       entry must carry, and the rules that tie its parts together.
   * - ``instruments/schema_detector.py``
     - The typed schema of an entry's detector block and readout modes.
   * - ``instruments/resolvers.py``
     - The functions the rest of the simulator calls to read an entry: the PSF
       and its truncation radius, distortion residual, detector chain, readout
       modes, star zero point, plate scale, downlink tables, filter throughputs,
       and offered artifact modes.
   * - ``instruments/navigator_link.py``
     - Every read the simulator makes of the navigator's configuration: the
       navigator block of a sim instrument, the matched PSF, the missing-data
       marker, and the extended-FOV margin (see
       :ref:`Instruments <sim-instruments>`).
   * - ``artifact_modes/``
     - The artifact-mode registry: each mode's stage, slot, parameters, and
       implementation status, read by the scene's ``artifacts`` type, both stages,
       and the scene editor (see :ref:`sim-artifact-framework`).  ``params.py``
       says how a mode and its parameters are declared and lists the detector
       models and quantization modes; ``telemetry.py`` and ``detector.py`` hold
       the entries of each stage.

**The navigator side** predicts what the scene *should* look like, standing in
for the SPICE-backed models that predict a real frame. The production models navigate a
simulated frame through the observation seams: the star model, which reads the scene's
stars, the body model for every body, the ring model for a ring system that the
observation holds in oops, and the haze model for Titan. Every ring system of a scene states
its planet and its range, so the scene is refused otherwise. The production models build their
predictions from the scene's published geometry through oops and share no outline, ring
projection, or flux routine with the renderer, so a recovery test through them can detect an
error in the renderer's. A body drawn by the renderer as a polyhedral mesh is registered in
oops as the ellipsoid of its semi-axes, because the navigator's view of the scene leaves out
the mesh and the relief. The navigator orients that ellipsoid by the mesh's ``pose_euler_deg``,
as a real frame takes a body's orientation from the kernels, so the semi-axes lie along
the posed mesh's body axes. The navigator therefore predicts a mesh body as a smooth
ellipsoid, and the difference between that prediction and the drawn mesh is the shape
mismatch measured by a mesh scene. A body named in the body-shape table takes the table's
radii as defaults: semi-axes stated by the scene, on the body or in its ``nav_override``,
take precedence, and a body the table does not hold takes the semi-axes in kilometers that
the scene states. The body's shape class comes from the table or from the scene's ``shape_class_hint``,
so the production body model withholds the limb, terminator, and disc of a resolved body of
the highly irregular class, as it does on a real frame. The body model's template shades
with the Lambert law, and a body's shading matches it only when the scene states
``photometric_law: lambert``, since the default law is lunar-Lambert (see
:ref:`sim-photometric-laws`). A scene that states the Lambert law and plants no other
deliberate mismatch is the navigator's own template plus a shift and noise. For stars
that holds only when the scene's PSF is the navigator's own,
``optics: {psf: {match_navigator: true}}`` (see :ref:`sim-floor`); without an
``optics`` block a star renders as a point, which the navigator's Gaussian
doesn't match. A ``polyhedral_mesh`` body is drawn by
:func:`~spindoctor.sim.shared.mesh.render_mesh_body_image`.
The catalog of a scene's stars, :class:`~spindoctor.obs.sim_star_catalog.SimStarCatalog`,
takes its defaults from the shared star record builder. The production haze model masks
the stars of that catalog. A scene's frame never queries a real catalog.

.. _sim-information-boundary:

The information boundary
------------------------

Every key in the scene schema is classified into one of three disjoint classes.
**Idealized** keys are information the production pipeline could know from
catalogs, SPICE, labels, or configuration: instrument identity, image size,
exposure, body ellipsoid/mesh geometry and pose, ring orbits and epochs, star
catalog positions and magnitudes, and the per-star ``navigable`` flag.
**Truth** keys are nature's values and the test's contaminants: the planted
pointing offset and roll, the RNG realization, the noise and stray-light blocks,
crater terrain and the limb-relief field, the surface photometric law and
opposition surge, the albedo and disc textures and transiting moons and their
shadows, the mesh shape, relief, tessellation, shading mode, and per-frame pose scatter, the per-star PSF
anomaly and planted catalog error, the background sky, the ``nav_override``
channel, and the per-body ``navigable`` flag. **Test-only** keys are the
scene's declared navigation outcome (the ``expected`` block), read only by the
integration suite's assertion machinery, and the ``published_equals_truth``
list, read only by the validator; neither the renderer nor the navigator reads
them. :data:`spindoctor.sim.scene.boundary.TRUTH_KEYS` is the machine-readable truth
inventory. The typed scene builds the classification into its structure: the idealized
types in :mod:`spindoctor.sim.scene.idealized` hold the keys a real pipeline could know,
the truth types extend them with the keys only the test knows, and every field declares
its class, so a key can't be added without one. The whole ``artifacts`` block is truth.
An import-time assertion in :mod:`spindoctor.sim.scene.boundary` fails if a key lands in two
classes. The boundary filter is default-deny, so the test-only keys are stripped from the
navigator view alongside the truth keys.

The boundary's enforcement has two distinct strengths, and it matters which
applies where. The *channel* is structural:

- :class:`~spindoctor.obs.obs_inst_sim.ObsSim` gives the navigator-side models the
  **navigator view** ``obs.nav_params``, a
  :class:`~spindoctor.sim.scene.idealized.NavigatorScene` built from the typed scene by
  :func:`spindoctor.sim.scene.boundary.build_nav_params`. The view is made of the
  idealized types alone: each body is an
  :class:`~spindoctor.sim.scene.idealized.IdealizedBody`, each star an
  :class:`~spindoctor.sim.scene.idealized.IdealizedStar`, and the ring system an
  :class:`~spindoctor.sim.scene.idealized_ring.IdealizedRingSystem`, so a field crosses
  only when its type is idealized, and a truth field is not a name the navigator can
  reach. Mypy checks every read. A body's ``nav_override`` is overlaid onto its
  idealized fields (the navigator sees what it *believes*, never the true values
  underneath), and a key that ``nav_override`` leaves out keeps the body's own value.
  The view states all three semi-axes of each body. They come from the body's own keys,
  or else from the body-shape table of the observation's configuration, and are resolved
  before the override is applied. An override that renames a body therefore leaves each
  axis it omits at the original body's value.
  A body or star set ``navigable: false`` is left out of the view entirely. A body's
  flag is a truth field, so the view's body type lacks a ``navigable`` field, and a
  withheld body looks the same to navigator code as a body that was never planted,
  with one exception: a later unnamed body keeps the name of its scene position, so
  it is ``SIM-BODY-2`` behind a withheld first body where it would be ``SIM-BODY-1``
  without it. The name matches the one the render's truth records. A ring feature
  behaves the same way: an unnamed feature behind a withheld one is ``RING-FEATURE-2``
  where it would be ``RING-FEATURE-1`` without it.
  The view's types are frozen, and its top-level values are deep copies.
  Three values inside the truth-side ``detector`` block are published: the readout
  binning, which the view carries as its ``binning`` field (1 when the scene sets
  none), the gain state, as its ``gain_state`` field (None when the scene sets none,
  which leaves the camera's default state), and the filter, as its ``filter`` field
  (None when the scene sets none; the renderer then keeps the instrument entry's
  nominal surface scale and draws stars at the clear filter's brightness, and the
  navigator's star limit takes the clear filter's offset of 0).
  A real frame's label states its readout mode, gain state, and filter, so a real
  pipeline always knows them. A simulated frame reads its saturation level and its
  unreliable edge columns from the navigator's camera block for that readout mode and
  gain state, as a real frame does. The gain state is matched to a listed state by its
  electrons per DN, within 10%. No other ``detector`` key crosses.
  Nothing reachable *through the navigator view* carries truth.
- The navigator-side models read **only** ``obs.nav_params``, and they take only the
  idealized types. The defaults that both sides apply, such as a body center at the
  frame center and a semi-axis given by the body-shape table (semi-axis c at the smaller
  of a and b when the table does not list the body), are methods of those types.
  None of the
  renderer's output -- rendered star records, body masks, z-order maps, all
  accumulated on the frame's ``truth`` metadata -- ever crosses.
- Navigator-side quantities that depend on the detector are derived from the
  emulated instrument's **published** configuration, never from the scene's
  truth-side blocks. The star detection limit
  (:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.star_max_usable_vmag`) is the
  worked example. For every camera emulating a real one, the limit is the one a real
  frame of that camera gets from the navigator block's ``star_photometry`` (see
  :doc:`dev_guide_config_and_static_data`), with the same inputs as a real frame's
  label: the exposure, the filter, the readout mode, and the gain state. Raw and
  calibrated frames of a camera get the same limit, as real ones do. A filter moves
  the limit by the filter's magnitude offset in the photometry, so a frame through a
  narrow filter uses only brighter stars. The navigator block's tables
  are keyed the way the camera's labels spell the readout mode and gain state
  (``FULL`` and ``29`` for a Cassini frame, for example), and each instrument entry
  gives that spelling for every binning and gain state it offers, under
  ``navigator.star_photometry_states`` (see :ref:`sim-instrument-files`). The
  generic camera's block lacks star photometry, and its limit is the magnitude at
  which a star's peak pixel falls to twice the block's ``read_noise_dn``: the
  block's ``star_flux_dn_per_s_vmag0`` times the exposure, spread over a Gaussian
  core of ``star_psf_sigma`` that counts as at least one pixel, and a noise of at
  least 1 DN. Either way the limit is independent of the scene's ``noise`` block, so
  a scene that plants noise different from the published values gets a detection
  limit that does not match the scene's noise. The saturation ceiling works the same
  way: ``detector.saturation_dn`` clips the image, and on a raw-DN camera the
  navigator masks at its own block's ``noise.saturation_dn`` (a calibrated camera
  skips the saturation mask). That is planted model error, exactly what such a scene is
  for. The limit never reads the simulator's camera tables.
- ``tests/spindoctor/sim/test_information_boundary.py`` constructs a scene
  exercising every ``TRUTH_KEYS`` entry and asserts none is reachable through
  the navigator view. This test is the independence guarantee: any change that
  adds a truth key must extend it in the same change (the test iterates the
  frozenset, so an unextended sample table fails loudly).

The *consumer* side is structural too. The observation carries only the navigator
view of the scene. The full scene, planted offset included, and the
renderer's records (the per-body inventory, the body masks, the body index map, and
the bodies' order from nearest to farthest) form a separate truth record,
:class:`~spindoctor.obs.obs_inst_sim.SimTruth`, which only
:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.from_file_with_truth` returns, beside the
observation. :meth:`~spindoctor.obs.obs_inst_sim.ObsSim.from_file`, the loader
navigation uses, drops the record, so a navigator-side model, which holds only the
observation as ``self.obs``, cannot reach it. The backplane stage loads a simulated
frame with the truth loader and hands the record to the body backplanes and to the
writer. A test that needs the planted values asks for the record, or reads the scene
it built.

Three tests keep it that way:

- ``tests/spindoctor/sim/test_information_boundary.py`` loads a frame that uses every
  truth key the way navigation loads it, builds its models with the production
  factory, and walks every object reachable from the observation and the models. It
  fails on an attribute named ``sim_params``, ``sim_offset_v``, or ``sim_offset_u``,
  on the full scene itself, on any mapping that holds a top-level truth key, and on any
  object whose type is one of the truth-bearing scene types.
- The static guard test (``tests/spindoctor/sim/test_boundary_static_guard.py``) walks
  the AST of every module under ``nav_model/``, ``nav_technique/``, and
  ``nav_orchestrator/``. It fails on a call of the truth loader and on any use of a
  ``sim_`` truth attribute name whose value the truth record holds, such as
  ``sim_params`` or ``sim_inventory``, and it holds those modules to the import rule
  described below.
- The same file scans :mod:`spindoctor.obs.obs_inst_sim` and fails if it stores a
  ``sim_`` attribute at all.

What a simulated image's navigation document records about the observation
stays on the idealized side too. Its ``instrument`` is ``sim`` and its
``camera`` is ``SIM``, and
:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.get_public_metadata` publishes
``sim`` as both its Planetary Data System 4 (PDS4) context identifiers and a
description saying the image was simulated from a scene file. A simulated image
has no spacecraft and no clock, so its document records no ``shutter_mode`` and
none of the exposure's start, midtime and end times, clock counts, exposure
duration or filters that a spacecraft instrument's document records.

Sharing code is fine; sharing information is not
------------------------------------------------

Both sides deliberately call the same geometry helpers and the same idealized types --
:mod:`spindoctor.sim.shared.albedo`, :mod:`spindoctor.sim.shared.ellipsoid`,
:mod:`spindoctor.sim.shared.lighting`,
:mod:`spindoctor.sim.shared.mesh`, :mod:`spindoctor.sim.shared.ring`,
:mod:`spindoctor.sim.shared.ring_layout`, :mod:`spindoctor.sim.shared.ring_projection`,
and :mod:`spindoctor.sim.shared.stars`.
This is not a boundary leak; it is what makes the measurement clean. With
shared conventions (the coordinate systems, the sign of ``dv``, edge
rasterization, record defaults) the recovery error is free of convention differences
between the two sides. Independent implementations would each carry their own
conventions, and any delta between them would land as an unknown systematic
inside the measured error -- contaminating the truth reference every simulator
result rests on. For the same reason both sides derive the light direction in one
place, :mod:`spindoctor.sim.shared.lighting`, which every ellipsoid, mesh, and haze
shading path uses. The rings and the haze, both on the image side, also take their
Henyey-Greenstein phase function from that module, so a scattering asymmetry ``g``
means the same thing in both. The discipline the shared helpers follow: they never
read the scene and never accept a truth key. Most take explicit geometry
arguments. The star record builder (:func:`spindoctor.sim.shared.stars.star_record`)
takes an :class:`~spindoctor.sim.scene.idealized.IdealizedStar` and the frame size, and
the orbit builder
(:func:`spindoctor.sim.shared.ring.ring_orbit`) takes a feature's typed ``orbit``
block. The ring layout builder
(:func:`spindoctor.sim.shared.ring_layout.ring_feature_layout`) takes a typed ring
feature and is the one place where the feature kinds are told apart. It returns the
feature's radial layout: the width of its band, where its optical depth steps or bends,
which of its boundaries the navigator fits, and how far its optical depth reaches. Each
side then reads the layout without asking which kind the feature is, and a kind that is
added later needs one entry in the builder's table. A body's mesh shape comes from
:meth:`~spindoctor.sim.scene.truth_body.Body.mesh_spec`, a truth-side method that only
the renderer calls, since the navigator's view leaves out the mesh. The renderer passes the
truth-bearing objects, which extend the idealized ones read by the navigator.

An ellipsoid body shows how far the sharing goes. The image-side ellipsoid renderer places
the body on a pixel grid with :func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`,
which returns an :class:`~spindoctor.sim.shared.ellipsoid.EllipsoidProjection`. The renderer
projects each body onto its working grid and its detector grid (see
:ref:`sim-shading-grids`), takes the surface normals from
:func:`~spindoctor.sim.shared.ellipsoid.ellipsoid_image_normals`, and builds its own
image from there, with relief, craters, photometric laws, and textures. The navigator's
prediction comes from the body registered by the observation in oops, so the two sides
share no outline routine. For a smooth body they agree on which pixels the body covers,
but each draws its own limb. A body drawn with relief is the deliberate exception: relief
displaces its silhouette from the reference ellipsoid, so the pixels it covers differ from
the navigator's outline.

The shared helpers live in :mod:`spindoctor.sim.shared`. A module under
``nav_model/``, ``nav_technique/``, or ``nav_orchestrator/`` may import that package
and the idealized scene types (:mod:`spindoctor.sim.scene.idealized`,
:mod:`spindoctor.sim.scene.idealized_ring`, and
:mod:`spindoctor.sim.scene.idealized_camera`); every other module of the simulator
and of the scene editor is refused. A module of ``sim/shared/`` may also import
:mod:`spindoctor.sim.scene.fields`, the field helpers every scene reader shares.
A test imports the idealized types in a fresh process and checks that the renderer's
modules and the modules of the truth-bearing types stay unloaded. The simulated
observation, which renders the image and builds the navigator view, is the one
navigator-side module that may import the renderer.
The static guard checks these rules by package.

One gap remains: a bug in a shared helper that makes rendered features
subtly unlike *real* features leaves both sides consistent and recovery clean
-- scenes wrong, measurement blind. Its detectors are the reviewed render-diff
contact sheet (see :ref:`sim-catalog-workflow`) and the per-instrument realism
comparison against real cohorts, not any structural test.

One working rule follows from the blind spot. When implementing or extending
the image-side renderers in ``sim/render/``, derive behavior from instrument
references and physics, **not** by consulting the navigator-side predicted
renderers. Copying the navigator's rendering choices manufactures exactly the
shared assumption the boundary cannot detect; the shared geometry helpers are
the sanctioned channel for conventions that must agree, and anything beyond
them agreeing is evidence, not a goal.

.. _sim-capability-envelope:

What the simulator can and cannot establish
===========================================

Everything after this section describes machinery. This section states what
that machinery's outputs *mean* -- which numbers are proofs, which are
measurements with conditions attached, and which are not evidence at all. It
is the chapter's answer to "what is this whole system for, and where does it
end."

The four axes
-------------

**Verification is unconditional, within the simulated models.** Every
simulated frame carries a planted offset the navigator cannot see. A
recovery error is the recovered offset minus the planted offset. A technique that recovers
the planted offset exactly has a recovery error of zero, whatever the offset. The error is
nonzero when noise perturbs the fit or when the renderer draws something that the model
predicts differently, such as an edge wave that the renderer draws but the production ring
model omits. This does not depend on the renderer being realistic: the information boundary
(:ref:`sim-information-boundary`) guarantees the navigator cannot read the
planted offset. A planted-truth recovery, an algorithmic-invariant test, or a
regression pin is therefore an exact statement about the techniques navigating
against the models of a simulated frame: if a change breaks a baseline, the techniques,
those models, or the rendered scene changed behavior. The production body, ring, haze, and
star models are among those models. A simulated frame does not test the real
catalogs or the SPICE geometry that they read on a real frame. Within that
scope, this is the axis on which the simulator's word is final.

**Precision is unconditional too, and is labeled as such.** The sweep curves
and the self-consistency floor (:ref:`sim-floor`) measure repeatability: how
tightly the pipeline reconverges when the rendered scene equals the
navigator's own model plus one controlled departure. The floor point on every
mismatch curve is reproducibility, never accuracy, and both this guide and the
simulator report mark it so. A sub-0.1 px floor says the machinery is
numerically tight; it says nothing about how far a real frame's answer is from
the truth.

**Accuracy isn't established for any instrument yet.** A simulated error
curve becomes a statement about real frames only for a class of frame where
simulated navigation error has been shown to predict real error, and no such
comparison has been made. The realism match (:ref:`sim-realism-match`) is a
precondition for that, not the comparison itself: it measures how closely
simulated image statistics resemble a real cohort's. It has no threshold for
how close is close enough, and CI does not run it: it is a program someone runs on
demand, with a record of its last run (:ref:`sim-realism-record`). Its tuned values were fitted on the
same frames that report them. The Cassini NAC is the best-supported cohort.
The simulator report's realism section
(:doc:`/simulator_report/simulator_report`) gives its current match: which
statistics agree, and which don't. The WAC cohort is four frames, and the
Galileo, Voyager, and LORRI cohorts support fragments at most. On every
instrument, the simulator's error numbers are reproducibility statements.

**Calibration is fitted on simulation, so it is provisional.** The
confidence formulas and tier boundaries have exact meaning on
the campaign that fitted them: each tier boundary is the smallest confidence
at which the tier's sigma-gated subset achieves a 0.9 success rate against the
tier's own error budget. That meaning comes with its basis attached: the
fitting campaign rendered with the empirical instrument chain off and emulated
the Cassini NAC exclusively (the disclosure lives in
``util/calibration/CAMPAIGN_20260718.md``, "Calibration basis and scope"), so
the realism match vouches for a different renderer configuration than the one
the coefficients were fitted on. Real-frame transfer is measured, not assumed:
the library cross-check against 75 operator sidecars agreed on status 69
times and on tier 46, and ``confidence_provisional: true`` rides every
metadata product until a real-anchored fit exists.

What this buys in practice
--------------------------

Three things, each impossible with real frames alone:

- **Navigator changes are measurable against truth.** The regression net --
  baselines, invariants, sweeps, and the expected-outcome pins -- turns "did
  this change help" into a measured delta against known answers, instead of a
  judgment call over operator labels.
- **Model error has a measured price.** Because the campaign plants model error
  the navigator cannot represent, the fit learns what that error costs: the
  2.61 px limb covariance floor (unmodeled terrain bounds a limb fix's real
  accuracy no matter how clean the fit), the terminator technique's low
  ~0.03-0.05 confidence plateau on a cohort with zero sub-pixel successes,
  and occlusion-aware visible-arc fractions on mutual-event scenes are all
  prices the simulator measured rather than guessed.
- **A navigator's own assumption can be attacked.** A navigator that measures
  pointing FROM a symmetry would be graded against its own premise if every
  rendered scene held that symmetry exactly. The haze layer's structure keys
  (:ref:`sim-atmosphere`) break it deliberately -- a tilted illumination axis,
  a non-affine hemispheric falloff difference, an azimuthal sharpness
  gradient, cloud blobs -- so the recovery error is measured against scenes
  the method's assumption does not describe.
- **Failure modes real data cannot isolate become provable.** The worked
  example is the planted-radial-error family: ``orbit_error_ringlet`` plants a
  3 px radial catalog error. The fused result is a success that is 3.1 px
  wrong. On a real frame this is indistinguishable from a good lock -- only a
  frame whose truth is known by construction can *prove* the ensemble absorbs
  this error into the offset, and keep proving it (the known-error check in
  :ref:`sim-expected`) until the gap is closed.

What it cannot do
-----------------

- **Certify real-frame accuracy.** The operator-verified image library
  remains the accuracy anchor -- and its independence from the simulator is
  precisely why the calibration is non-circular. No simulated measurement can
  replace it; the simulator's role is to make the navigator's behavior
  legible, not to grade its own renders.
- **Vouch for any instrument's accuracy.** Until simulated error is shown to
  predict real error for a class of frame, every instrument's numbers bound
  reproducibility only (see the four axes above). The Galileo, Voyager, and
  LORRI cohorts support only some image-side comparisons; the per-instrument
  support labels identify them.
- **See outside its modeled axes.** A model error the renderer does not
  implement contributes nothing to any curve or fit. The main unmodeled axes
  today: image mid-time error, readout shear, and body-on-body cast shadows
  (mutual events render occlusion, not shadowing).
- **Fix the gaps it exposes.** A known-error check is evidence, not
  mitigation. Closing the gap it documents requires ensemble work (consuming
  declared model-error bars, cross-technique vetoes). The body-witness veto
  closes part of the shape-mismatch mode: at the extreme lumpiness of the
  irregularity population it declines 1 to 2 of 13 irregular shapes per noise draw
  with the ``body_shape_lock_suspect`` reason, but some of the others end
  disc-carried successes up to 7.42 px wrong at 0.72 to 0.82 confidence. It does not close the haze mode: in
  ``titan_haze_limb`` the ensemble returns a medium-tier success 7.04 to
  7.43 px wrong on 14 of 16 draws. That scene, the ring planted-orbit-error lock, and the other
  hazards under a known-error check (:ref:`sim-expected`) stand until their own
  fixes land (see the ensemble chapter, :doc:`dev_guide_orchestrator_ensemble`).
- **Transfer its calibration to real frames by itself.** That path runs
  through the sidecar re-ratchet and a pre-stated transfer criterion (the
  proposed transfer watch in ``util/calibration/CAMPAIGN_20260718.md``), not
  through more simulation.

The realism figures behind the accuracy axis live in the simulator report's
realism section (:doc:`/simulator_report/simulator_report`); the calibration
basis and the cross-check numbers live in
``util/calibration/CAMPAIGN_20260718.md``.

.. _sim-stage-pipeline:

The stage pipeline
==================

The renderer draws a frame in a fixed physical order that does not vary per
scene (:mod:`spindoctor.sim.render.pipeline`):

.. list-table::
   :widths: 20 30 50
   :header-rows: 1

   * - Stage
     - Callable
     - What it does
   * - Scene radiance
     - :func:`~spindoctor.sim.render.radiance.compose.compose_scene_radiance`
     - Composes the noise-free signal: bodies depth-sorted far to near
       into ``frame.signal``, each going over what lies behind it by how much
       of each pixel it covers, with the ring system going into the stack
       pixel by pixel at its own depth as a transmission screen, and the star
       field (catalog stars plus the background sky) into the point-source
       plane ``frame.point_e``, with the planted offset and camera roll
       applied. Stars are flux-normalized point
       masses shaped only by the
       whole-scene PSF (see :ref:`sim-star-params`). Draws the scene across a
       margin around the frame as well as the frame, for the optics stage to
       spread into the frame (see :ref:`sim-frame-margin`). Accumulates feature
       truth (star records, masks, inventory, z-order) for the frame alone into
       ``frame.truth``.
   * - Optics
     - :func:`~spindoctor.sim.render.optics.stage.apply_optics`
     - Applies the optical-path effects in a fixed internal order -- motion
       smear, residual distortion, the whole-scene PSF, ghost reflections, then
       the stray-light field -- each contributing only when its ``optics``
       sub-block is present (see :ref:`sim-optics-stage`).
   * - Downsampling
     - :func:`~spindoctor.sim.render.stages.downsample_to_detector`
     - Cuts the frame out of the margin, then box-downsamples the oversampled
       planes to the detector grid. A frame carried to a raw grid keeps the margin
       until the raw pixels' footprints are averaged. A scene with an active PSF renders
       on a 4x oversampled grid and downsamples here; with no PSF the factor is 1 and
       the downsample is a no-op.
   * - Detector
     - :func:`~spindoctor.sim.render.detector.apply_detector`
     - Runs the electron unit chain: converts the composed signal to
       electrons through the exposure, applies Poisson shot noise, full-well
       bloom, read noise, banding, gain to DN, bias structure, quantization, and
       the ADC clip (see :ref:`sim-detector-stage`). The Voyager vidicon takes
       the DN-domain path; a calibrated instrument inverts the calibration
       transform afterward.
   * - Telemetry
     - :func:`~spindoctor.sim.render.telemetry.stage.apply_telemetry`
     - Applies the per-pixel missing-data markers.

Each stage is a callable matching the
:class:`~spindoctor.sim.render.stages.Stage` protocol: it mutates a
:class:`~spindoctor.sim.render.stages.SimFrame` in place, reads its parameters
from the scene, and draws randomness only from streams it seeds by name (see
*Seeding by name* below). Every effect is **off unless asked
for**: with no ``stray_light`` block no field is added, with no
``missing_data_rate`` no pixels are dropped, and with no ``noise``, ``detector``,
or ``artifacts`` block the detector adds no shot noise, read noise, dark, hot
pixels, banding, or bias structure. The detector always converts the composed
signal to detector counts -- that is what makes a DN frame -- but the stochastic
and structured effects activate only through a scene ``noise`` block (which pins
the individual parameters, e.g. ``poisson: true`` with a ``read_noise_dn``), an
artifact mode the scene sets, or the ``artifacts.instrument_defaults`` switch
(which turns on groups of the emulated camera's cataloged defaults -- its optics,
its noise including Poisson shot noise, its cosmic rays, and the artifact modes every
frame of the camera shows -- see :ref:`sim-artifacts-catalog`). A scene with none of
those blocks renders a clean DN frame: the self-consistency floor. A single-variable
sweep therefore relies on every other block staying absent so it attributes
error to the one effect it varies.

A scene that wants the camera's own noisy sky and nothing else of the camera lists
only the ``noise`` group, ``instrument_defaults: [noise]``, so its read noise, shot
noise, and dark current follow the catalog. A scene that sets its own noise level
says why in its comments: a step of a read-noise sweep, a noiseless twin, or a
planted sky noise measured on real frames.

``SimFrame`` carries the mutable image state between stages:

- ``signal`` -- the float64 image on the render grid. It holds normalized
  intensive scene units through the radiance and optics stages, where 1 is a
  white disc lit face-on. A limb-brightened law, a bright albedo spot, or a haze
  can carry it above 1, and so can a point-mass star deposit on a fine render
  grid before the PSF spreads it. The detector stage converts it to electrons
  through the exposure and digitizes it to DN in place (the electron unit
  chain).
- ``point_e`` -- a same-shaped plane reserved for electron-unit point sources.
  The detector adds it into the electron image after the intensive conversion
  and before Poisson, so anything in it never passes through the signal scale.
  Stars deposit in signal units, so this plane stays zeroed.
- ``settings`` -- what the render does, resolved once before the first stage runs
  (see *Render settings* below). Every stage reads its settings from here.
- ``grid`` -- the render grid the planes are on (see *The render grid* below): the
  settings' grid until the downsample stage returns the planes to the detector grid and
  replaces it with the detector grid, whose factor is 1.
- ``margin`` -- how many render-grid pixels the planes extend past the frame on
  each side (see :ref:`sim-frame-margin`). The downsample stage cuts the frame out
  and sets it to 0.
- ``truth`` -- renderer output metadata (rendered star records, body masks,
  inventory, z-order maps), describing the frame alone. None of it crosses the
  information boundary.

**The typed scene on the frame.** The frame also carries the typed
:class:`~spindoctor.sim.scene.truth.Scene` that the driver builds from the scene mapping
with :func:`~spindoctor.sim.scene.validate.parse_scene`. A stage reads its scene keys
from the typed scene, so it needs no default of its own for a key the scene leaves out:
:func:`~spindoctor.sim.scene.declare.declared_value` returns the value the key's
declaration gives. Every stage reads the typed scene this way. The detector and
telemetry stages take most of their values from the render settings described below,
which are resolved from the typed scene. The settings hold each active artifact mode as
a mapping that carries every key of the mode, filled in from the artifact catalog.

**The render grid.** A scene states every length and position in detector pixels. A
render with a factor above 1 draws its radiance on a grid that many times finer along
each axis, and the downsample stage averages each block of render pixels back into one
detector pixel. The grid is a :class:`~spindoctor.sim.render.stages.RenderGrid`, which
holds the frame's detector size and the factor and converts between the two grids. The
radiance and optics stages convert each scene length to render pixels through the grid
as they read it, and the star renderer and the downsample stage convert the pixel-space
truth back through the grid's inverse, so no renderer reads the factor to scale a
length. Positions are pixel corner coordinates on both grids, measured from each grid's
own corner, so a position converts by the same multiply as a length. Relief and craters
are laid out on the detector grid, where the body renderer reads the factor only as the
size of the block it samples. The grid belongs to the frame. The body render calls
take it as an argument, from the canvas, and the ellipsoid spec describes the body
alone. The shape caches key on the grid beside the spec. Surface texture and
transits are shaded together with the relief and craters, so their lengths stay in
detector pixels too.

**Render settings.** Several settings of a render depend on more than one scene key,
on the camera's catalog entry, and on the groups of camera defaults the
``artifacts.instrument_defaults`` switch turns on.
:func:`~spindoctor.sim.render.settings.resolve_render_settings` works every one of them
out once per render, and the driver carries the result, a frozen
:class:`~spindoctor.sim.render.settings.RenderSettings`, on the frame. It is the only
place in the renderer that reads the switch, so one function says what each group turns
on: it decides the ``optics`` group itself and hands the ``noise``, ``cosmic_rays``,
and ``detector_artifacts`` groups to the detector parameters (see
:ref:`sim-artifacts-catalog` for the members of each group). The record holds:

- the render grid, with its oversampling factor. A scene's ``oversample`` key sets the
  factor directly. Without that
  key, a scene with a PSF renders the radiance on a 4x oversampled grid, and the box
  downsample returns it to the detector grid; otherwise the factor is 1. The generic
  camera's catalog entry has no kernel, so a generic scene with the ``optics``
  group renders at oversample 1. The oversampling choice and the
  optics stage read the same PSF, so the two always agree.
- the margin the planes carry past the frame (see :ref:`sim-frame-margin`).
- the PSF: an explicit ``optics.psf`` block, else the camera's cataloged kernel when
  the ``optics`` group is on, else none. The radiance stage records its width in
  the star truth and sets the faint limit of the background sky from it.
- the residual distortion, by the same rule with ``optics.distortion`` and the camera's
  measured residual.
- the resolved detector parameters, among them the active detector artifact modes (see
  :ref:`sim-detector-stage`).
- the resolved configuration of each telemetry artifact mode the scene sets and its
  camera offers.

The settings record formats itself as lines
(:meth:`~spindoctor.sim.render.settings.RenderSettings.log_lines`): the instrument entry,
binning, oversampling, PSF, distortion, detector parameters, the active detector and
telemetry artifact modes with their configurations, and the seeds. The callers report
those lines: the observation writes them at debug level in a section of its own, under
the ``obs`` logging key, and the scene editor shows them in the tooltip of its units
label. Logging stays with the callers because the render runs both inside navigation
and outside it, in the editor, the generators, and the tests.

The scene editor asks the same function what a scene will do, such as the ADC ceiling
of the frame it shows.

**Seeding by name.** A stage is handed only the frame and the scene. Each stage
derives every random stream it needs with
:func:`spindoctor.sim.seeds.derive_effect_seed`, from the scene's
``random_seed`` and a name that begins with the stage's prefix: ``scene_radiance``
for scene radiance, ``optics`` for optics, ``detector`` for the detector, and
``telemetry`` for telemetry. Downsampling draws nothing. The detector's shot and
read noise draw from the stream ``detector``. The usual hot pixels come from the
detector's own fixed map, which depends only on the detector's name. Every
scene that emulates that detector has the same hot pixels. Only hot pixels
placed adversarially on the navigation features draw from ``detector/hot_pixels``.
The missing-data losses draw from ``telemetry`` and the
missing-lines mode from ``telemetry/missing_lines``. The background stars draw
from ``scene_radiance/background_stars``, those in the margin around the frame from
its sub-stream ``margin``, and the distortion field from ``optics/distortion``.

A stream may in turn seed its own named sub-streams. The bodies work this way:
``scene_radiance/craters`` seeds one stream for each body, named
``body:<index>:<name>``, and that stream seeds the body's ``relief``, ``albedo``,
and ``pose_scatter`` streams and one ``crater:<k>`` stream for each crater.
Because each crater draws from its own stream, a small change to the body's
outline moves only a crater whose center lands on a changed pixel and leaves the
rest of the crater field where it was.

The derivation is a stable digest, never Python's per-process salted ``hash``, so
a stream's seed is the same in every process and on every run. A stream's seed is
computed from nothing but its name and the seed it is derived from. Enabling or
disabling a stage therefore never changes another stage's seeds, and adding a
stream never reseeds the others. A stage's output can still change when an
earlier stage changes its input: an optics PSF changes the signal reaching the
detector, and so the detector's shot noise, though the detector draws from the
same stream. A stream name is part of the noise realization
of every scene that uses it: renaming one reseeds those scenes and moves their
committed renders, so a stream name must never change.

A scene may also set ``noise_seed``, an integer from 0 to 2147483647, the range the
scene editor offers. The detector's per-frame streams then derive from it in place of
``random_seed``, under the same names.
A real camera draws these again for every frame: the shot and read noise (``detector``),
the cosmic rays, the banding, the bias structure, the calibrated product's
per-pixel residual, the anti-blooming pairs, and the
radiation transients. Everything else stays on ``random_seed``. That covers the scene
itself (stars, surfaces, and spokes), the optics' distortion, the telemetry losses, and
whether each artifact mode is active. It also covers the detector's fixed pattern, which
a real camera shows in every frame: the hot pixels, the pattern the ``fixed_pattern``
mode draws, and the enhanced columns of the readout dark. A new ``noise_seed``
therefore renders the same scene on the same camera with a new draw of the noise. A
scene that leaves the key out draws its noise from ``random_seed``. It renders exactly as
it would with ``noise_seed`` set to that value, whenever the value is in the range above.
The integration tests use the key to measure a check over several noise draws.

Every random stream of one body (its craters, its relief terrain, its albedo noise,
and a mesh body's pose scatter) derives from one identity seed.
:func:`~spindoctor.sim.seeds.body_identity_seed` computes it from the
scene's ``scene_radiance/craters`` stream, mixed with the body's index and name, so
two bodies of the same geometry get independent surfaces. The craters are seeded with
the identity seed itself, and each other effect with a named stream of it. Each body
renderer requires the scene's stream seed as an argument, and a test or tool that
calls a renderer directly passes a seed of its own.

**The driver.** :func:`spindoctor.sim.render.driver.render_scene` takes a
scene and returns ``(image, metadata)``. It encodes the scene as
deterministic sorted-key JSON, validates the scene with
:func:`spindoctor.sim.scene.validate.validate_sim_params`, runs the pipeline on a fresh frame,
and caches the result on a key built from that JSON. The render cache holds three
entries (``lru_cache(maxsize=3)``), one each for the scene editor's fast preview, its
full render, and the frame read by the navigator. The star renderer (with its broadening
kernels), the background sky, the ellipsoid and mesh body renderers, the relief field, the
PSF, the distortion, and the raw-grid maps keep small caches of their own. Each of their
modules has a public function that drops them:
:func:`~spindoctor.sim.render.radiance.stars.clear_star_caches`,
:func:`~spindoctor.sim.render.radiance.sky.clear_sky_caches`,
:func:`~spindoctor.sim.render.bodies.render.clear_ellipsoid_shape_caches`,
:func:`~spindoctor.sim.render.bodies.mesh.clear_mesh_shape_caches`,
:func:`~spindoctor.sim.render.bodies.relief.clear_relief_caches`,
:func:`~spindoctor.sim.render.optics.psf.clear_psf_caches`,
:func:`~spindoctor.sim.render.optics.distortion.clear_distortion_caches`, and
:func:`~spindoctor.sim.render.raw_grid.clear_raw_grid_caches`.
:func:`~spindoctor.sim.render.driver.clear_render_caches` calls each of them and also
drops the scene and validation caches, so a determinism test can render from cold
caches. The caching contract: scene parameters are JSON-serializable scalars, lists,
and maps, no wall-clock or global RNG state is consulted, and two renders of the same
scene are bit-identical on one machine.

The render validates through :func:`spindoctor.sim.scene.validate.validate_scene`. It keeps a
small cache keyed on the scene's full JSON and on the ``source`` label that begins
each error message. That key always includes the planted offset and roll, which the
render cache key leaves out for an offset-free render. Loading a scene file uses the
same cache. A scene file that is loaded and then rendered is therefore checked once.
A scene rendered many times is checked once, too. A scene that passes prints each
truth-echo warning once. A scene that changes after a check misses the cache and is
checked again. A refused scene raises the same
:class:`~spindoctor.sim.scene.errors.SimSceneValidationError` that loading it from a
file would raise.

:class:`~spindoctor.obs.obs_inst_sim.ObsSim` renders a scene file under the label it
loaded the file with, so the render finds the load's check in the cache. A scene
handed to ``ObsSim`` in memory is checked by the render, and the error message starts
with the label the caller gave.

Before each preview the editor calls :func:`spindoctor.sim.scene.validate.validate_scene`, so
the author sees why a scene would be refused. A refused scene leaves the last valid
picture on screen. A scene that passes renders through
:func:`~spindoctor.sim.render.driver.render_scene` with ``ignore_offset=True`` and
``preview=True``, which draws its fast preview without its planted offset and roll.
The editor's check and the render's own check use the same label, so the render finds
the editor's check in the cache. The editor's first check of a loaded scene misses the
load's entry and runs in full: it uses the editor's own label, and the editor rebuilds
a loaded scene with its defaults filled in, so the contents differ from the file's.

.. _sim-editor-preview-render:

**The editor's fast preview.** ``render_scene(..., preview=True)`` renders
the approximate image the scene editor shows while its user edits. The flag reaches the
render's settings, which the stages read, and simplifies three of them:

- **Oversampling.** The radiance is drawn on the detector grid. A scene with a PSF
  would otherwise draw on a grid 4 times finer in each direction, 16 times the pixels,
  and every later stage would pay for that.
- **Limb anti-aliasing.** Each body is drawn with ``anti_aliasing`` 0. On the detector
  grid, the default ``anti_aliasing`` of 1 draws the limb on a supersampling grid 4
  times finer in each direction, which on a full-size frame costs most of a preview's
  time. A 418-pixel disc took 1.3 s with it and 0.1 s without it.
- **Distortion.** The optics stage skips the residual distortion warp. It moves light
  by a fraction of a pixel for most cameras, and it is one of the slowest optics steps.

Every other stage runs as in the full render. The PSF stays, at oversample 1, where
its convolution takes 10 to 20 ms on a full-size frame. Without it, every star's deposit
would hold its whole flux in at most 2 x 2 pixels before any motion smear, since the PSF
is a star's only shape. The
editor's display is stretched to the frame's peak, so stars that concentrated would dim
everything else on screen. The body moves to its position by linear interpolation
from its cached drawing, as in the full render (see :ref:`placing a body
<sim-body-placement>`). That move costs little at oversample 1.

The preview is deterministic, and it never modifies the caller's scene. The flag is
part of the render cache key, so a preview is never handed out for a full render. On a
1024 x 1024 Cassini narrow-angle frame of one 418-pixel sphere with
``instrument_defaults`` on, the preview took 0.22 s, and 0.18 s after an edit that
reused the cached body drawing. The full render took 2.4 to 3.1 s, and 1.2 to 1.4 s
after such an edit. These were measured on one core of a shared machine under load.
Nothing but the editor's on-screen picture may ask for a preview: a test, sweep,
baseline, saved PNG, or any other image that leaves the editor uses the full render.

.. _sim-instruments:

**Instruments.** The ``instrument`` field selects an instrument entry
(see :ref:`sim-instrument-files`) and the navigator block the entry points at. The
recognized names are the entries' top-level keys, ``coiss_nac``, ``coiss_wac``,
``coiss_calib_nac``, ``coiss_calib_wac``, ``gossi``, ``nhlorri``, ``vgiss_1_nac``,
``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``, plus ``generic`` (alias ``sim``)
for the instrument-agnostic defaults.

The entry is the only source of the camera's physics: the renderer takes the detector,
the PSF, and the distortion from it. A scene's ``detector`` and ``noise`` blocks change
that physics. The navigator block is what the navigator believes about the camera, and
a scene changes it with ``instrument_config`` (see :ref:`sim-instrument-config`). So a
scene can make the two differ. For example, ``detector.saturation_dn`` clips the image
at a ceiling the navigator doesn't know about.

A frame has to share a few values with the navigator, and the renderer reads those from
the navigator's configuration, through
:mod:`spindoctor.sim.instruments.navigator_link`. They are the missing-data marker that
a lost pixel carries and the star PSF. The PSF is read for a scene that sets
``optics.psf.match_navigator``. A static guard keeps every other read of the
navigator's configuration out of the renderer.

Each instrument renders into one of two unit classes, set by the ``data_units``
key of its instrument entry (see :ref:`sim-instrument-files`). A scene can't change
them. For frames in the other units, use an instrument that renders them. Every
shipped navigator block marks a lost pixel with ``0`` (``noise.marker_value``):

* ``coiss_nac``, ``coiss_wac``, ``gossi``, ``nhlorri``, and ``generic`` render raw
  DN. The bias pedestal keeps the dark sky above the marker.
* ``coiss_calib_nac``, ``coiss_calib_wac``, and the four ``vgiss`` entries render
  calibrated I/F.
  The Cassini CALIB and Voyager GEOMED products these blocks describe fill lost
  pixels with zero, and GEOMED fills its resample border with zero as well.
  The ``vgiss`` entries also keep a full well: each entry's 255 DN full scale sets an
  I/F ceiling.

The telemetry stage writes the marker the navigator applies to the same frame
(:func:`~spindoctor.support.image_class.missing_data_marker`), so a lost line
reads as missing data in both classes.

Calibrated scenes render through the full DN chain and then invert the
calibration transform, so they carry propagated shot/read noise and quantization
texture in I/F units. The chain's DN ceiling, the lower of the full well and the
ADC clip, applies before the inverse, so a calibrated frame has an I/F ceiling as
well; each camera's instrument page (:doc:`instruments/instruments`) gives its
value. The navigator applies no saturation test to an I/F
frame of either kind. The telemetry modes that act on transmitted DN work the same
way on a calibrated frame. The lossy codec, ``line_garble``, and ``pixel_spikes``
map the I/F back to DN, alter it there, and write the result as I/F. A bit-flip
spike is capped at the ADC word, 255 DN on the ``vgiss`` cameras, so it calibrates to at
most the I/F ceiling. A garbled line and a uniform spike draw anywhere in the ADC word.
The codec doesn't clip what it rebuilds, so a saturated block can come back above the
word, but a garbled line or a uniform spike drawn after it stays inside the word. A
calibrated value that lands exactly on the 0 I/F marker moves to the next float above
it, as the calibration inverse does.

The inverse subtracts the bias and dark pedestals, which would put a noise-free
dark sky at exactly 0 I/F, the marker. A real calibrated product's dark sky keeps
a residual level, so the inverse then adds the instrument's calibrated sky
residual to every pixel
(:func:`~spindoctor.sim.instruments.resolvers.resolve_calibrated_sky_if`).
The value is ``calibrated_sky_if`` in the instrument entry's ``detector`` block. If
the entry sets none, as when a scene pins a raw camera to ``calibrated_if``, the
generic entry's value applies. The generic value is the Cassini CALIB cameras'
value. A camera whose ``vidicon`` block has ``calibrated_sky_dn`` (the Voyager cameras)
gives the residual in raw DN instead. The inverse divides it by the frame's own DN per
unit I/F, so the pedestal is the same number of DN at every filter, exposure, and Sun
distance. Each camera's value, and the real sky measurements behind it, are on its
instrument page: the Voyager page for the ``vgiss`` cameras and the Cassini page for the
CALIB cameras.

Before the divide, the inverse subtracts the calibration residual: the
structure a real pipeline's per-pixel corrections leave in its product. A real
calibrated product is continuous, because CISSCAL subtracts per-pixel models (an
interpolated dark model, a per-line 2 Hz and bias estimate from the overclocked
pixels) from integer DN, and the models' mismatch leaves a pattern the raw frame
doesn't carry. Two noise keys reproduce it, both in electrons per native pixel:

* ``calibration_column_residual_e`` is a column pattern fixed per detector: a
  Gaussian per native column keyed on the camera, so every scene emulating it
  carries the same columns.
* ``calibration_pixel_residual_e`` is a Gaussian per pixel, drawn per frame.

Both are 0 unless the scene sets them or the ``noise`` group of
``instrument_defaults`` takes the detector defaults, and only the calibrated Cassini products' entries set them (the
Cassini page gives the measured values). A binned pixel sums
its native pixels: a column's ``b`` rows add coherently and its ``b`` columns
independently, and the pixel term adds in quadrature.

With the residual off, a calibrated frame's values fall on the whole-DN
lattice, and at some exposures the subtracted dark pedestal puts a lattice point
on 0 (10.7 s at the NAC's default gain state). The inverse moves a pixel that
lands exactly on a numeric marker to the next float above it, so no pixel the
detector delivers reads as missing data. Only planted
loss puts a calibrated pixel at the marker: the artifact modes and
``detector.missing_data_rate``, which work on both classes.

The editor's status bar shows a rendered frame's units and value range and the
share of pixels at the marker (``frame_units_summary`` in
``src/spindoctor/ui/sim_editor/frame_status.py``).
It reads the full render of the frame the navigator reads, with the planted offset
applied, although the picture beside it is offset-free: the offset moves the scene
within the frame, and can take a body near the edge out of it. When the navigator's image
classifier would not call that frame clean, the status bar says why, in the
classifier's order (``read_frame_as_navigator`` in the same module, which calls the
navigator's own decision in :mod:`spindoctor.support.image_class`):
a peak below the blank limit first, then the overexposed share, then a marker
share above ``max_missing_frac_clean`` outside the unread lines. An empty
``coiss_calib_nac`` frame's sky
residual is below the blank limit, so the navigator calls it blank; an empty
``vgiss`` frame's is above it. The display stretch is relative to the frame, so
the units are otherwise invisible: a ``vgiss`` frame spanning about 0 to 1 looks
the same as a ``coiss_nac`` frame spanning about 17 to 4095.

The editor validates the scene on the UI thread before it renders the preview. If
validation refuses the scene, the last valid picture stays on screen, the status bar
shows ``scene would be refused:`` and the reason, and the editor starts no background
render. It cancels any background render already running or waiting. The marks,
the saturation overlay, and the hit test read the scene behind the picture. A
right-click leaves the selection empty while that scene differs from the edited one,
since an object's index in the picture can belong to a different object in the edited
scene. When a later edit makes the scene valid again, the preview renders as usual. A
rule checked only by the render refuses the scene the same way, through the status bar. Any other
failure of the preview on a valid scene opens an error dialog, and so does a validator
that fails with an error other than a refusal.

Once a scene passes validation, the editor draws its fast preview (see
:ref:`the fast preview <sim-editor-preview-render>`), and the status bar shows the
units followed by ``verdict pending``. When the editor has been idle for its delay,
the full render runs on a worker thread. Without a planted offset, the full render is
the frame the navigator reads, and the status bar describes it when it arrives. With
one, the navigated frame is a render of its own, and a second worker runs it at the
same time. Its summary replaces the pending line when it finishes. A newer edit
discards both renders, so the status bar never shows the verdict for an older scene.
A failed background render puts the first line of its error on the status bar, cut
to 80 characters, and prints its traceback to standard error. When the full render
of an offset-free scene fails, the units line and the saturation overlay's status say
so in place of waiting for it. :ref:`sim-editor-verdict-thread` describes the
workers.

.. _sim-optics-stage:

The optics stage
================

The optics stage runs on the oversampled radiance image in a fixed internal
order that mirrors image formation
(:func:`~spindoctor.sim.render.optics.stage.apply_optics`). Each sub-stage
contributes only when its ``optics`` sub-block is present, so a scene states
exactly the optical effects it wants and leaves the rest at the floor.

1. **Motion smear** (:mod:`~spindoctor.sim.render.optics.smear`) averages the
   radiance over the exposure along the pointing drift. It runs first, while
   the per-object-class radiance layers are still separable, so the optics
   below form the image of the time-averaged radiance. A single
   ``object_class: all`` entry smears the whole scene; several entries give
   differential smear, where each class carries its own drift vector. When the
   render's settings call for differential smear
   (:attr:`~spindoctor.sim.render.settings.RenderSettings.differential_smear`), the
   radiance stage draws the stars, the bodies, and the rings each into a layer of
   its own on the frame (:class:`~spindoctor.sim.render.stages.RadianceLayers`).
   The smear sums the layers back, each smeared by its own vector, and drops them
   from the frame. A differential smear over a frame without its layers raises.
2. **Residual distortion** (:mod:`~spindoctor.sim.render.optics.distortion`) warps
   the geometric image by the low-order radial polynomial (``k1``, ``k2`` about
   the optical center) plus an optional seeded non-radial wander -- the field
   error left after the navigator applies each camera's known distortion model.
   A limb fitted at the frame edge then disagrees with a ring fitted through the
   center by the differential residual, which the navigator gets no model to
   remove. The warp runs before the PSF, so the image is usually zero away from
   the bodies, rings, and stars, and the warp resamples only the parts that hold
   light. The image is divided into blocks of 32 x 32 render-grid pixels, and lit
   blocks that touch form a cluster. Each cluster is warped on its own crop, with
   a margin of 64 dark render-grid pixels. Every lit pixel comes out as it would
   from warping the whole frame, apart from rounding. The saving depends on how
   much of the frame is lit. On a 1024 x 1024 calibrated Cassini frame of a moon
   that covers 13% of the image, the warp takes 0.3 s instead of 1.7 s. Smear or
   a diffuse sky can light every pixel of a frame. A frame lit like that is
   warped whole and gains nothing.
3. **Whole-scene PSF** (:mod:`~spindoctor.sim.render.optics.psf`) convolves the image
   by a kernel of a Gaussian core and a wing, so the limb gradient, the
   ring-edge gradient, and every star shape inherit one profile. Each camera's
   entry states the wing's form and where its values come from: a Moffat wing, or a
   power-law wing that is flat inside an inner radius, falls as a power of the
   radius out to an outer radius, and is zero beyond it. A scene's own
   ``optics.psf`` block always has a Moffat wing. The core is
   elliptical (``sigma_v`` may differ from ``sigma_u``, and an entry's ``angle_deg``
   turns its axes from the sample axis toward the line axis; a scene's block has no
   angle); ``w`` is exactly the fraction of the kernel's energy in the isotropic wing,
   and each term is
   normalized so the kernel conserves flux. Each instrument entry states
   the kernel's truncation window (``psf.truncation_px``); the Cassini cameras
   state a wider one for their documented long wings. Like the warp, the blur
   convolves each cluster of lit pixels on its own crop and adds the results.
   The smaller FFTs round differently from one whole-frame FFT, by up to about
   1e-15 of the peak. In the dark, where a whole-frame FFT leaves residue of that
   size, they leave exact zeros. On the full-size Cassini frame above, the blur
   takes 0.15 s instead of 0.50 s. A star field with more than a few hundred
   separate stars is blurred whole. A scene's pointing jitter
   (``optics.psf.jitter``) is folded into the same kernel: the track the pointing
   traced during the exposure, either a Gaussian along one direction or a few
   discrete positions with dwell weights, is drawn on the same oversampled grid
   and convolved with the optics kernel. The result is cut to the same window and
   renormalized, so stars, bodies, rings, and sky all inherit the jitter through
   the one blur, and a scene without jitter gets the optics kernel unchanged. Each
   track position is split over the four render pixels around it, which keeps flux
   and, before any truncation, the track's mean position, and adds at most a quarter
   of a render pixel squared of variance across an off-axis track. Truncation drops
   the positions outside the window and renormalizes the rest, which can move the mean
   of a track that reaches past it. A round Gaussian jitter would
   only widen a Gaussian core, which the core-sigma sweep covers; the one-direction
   and discrete forms are shapes the core cannot make.
4. **Ghost reflections** (:mod:`~spindoctor.sim.render.optics.ghosts`) add displaced,
   defocused, low-amplitude copies of the formed focal-plane image (internal
   reflections). Each ghost copies the pre-ghost signal, so ghosts do not
   reflect one another.
5. **Stray light** adds the smooth low-frequency scattered-light field (a linear
   ramp or a radial bump) last, before the detector stage. It is additive, so it
   brightens dark sky as well as lit features; the navigator's source-image
   background filter is meant to remove it.

Only the distortion non-radial field draws randomness, from its own stream
``optics/distortion`` derived from the scene seed. A sub-stage whose block is a
true no-op (all-zero radial distortion, an amplitude-0 ghost) renders
bit-identically to one without it.

.. _sim-frame-margin:

Light from beyond the frame edge
--------------------------------

Smear, distortion, the PSF, and ghosts move light sideways. A real camera's edge
pixels therefore receive light from the scene just outside its field of view, and
lose some of their own light past the edge. The render reproduces both. The radiance
and optics stages work on planes larger than the frame by a margin on every side, and
the downsample stage cuts the frame out before it averages. If the optics treated the
outside of the frame as dark instead, a planet filling a Cassini narrow-angle frame
would read 0.72 of its brightness in the first row and 0.52 in a corner, a false edge
along the frame border, and a star centered just outside the frame would put none of
its light into it.

The margin is as wide as the four steps reach together
(:func:`~spindoctor.sim.render.optics.stage.optics_margin_px`), rounded up to whole
detector pixels: the PSF's ``truncation_px``, half the smear drift rounded up, each
ghost's offset plus four sigmas of its defocus, and the distortion's largest
displacement plus the two pixels its cubic spline reads. The spline also responds to
the edge of the plane, past which it continues the plane as its mirror image rather
than the scene, so the distortion adds 27 render-grid pixels, across which that
response falls below 4e-16. A scene with none of the four steps has no margin. A
Cassini scene with ``instrument_defaults`` has a margin of 40 detector pixels: 32 for
the PSF and 8 for the distortion. The margin costs time in proportion to the area it
adds. The cold renders of the performance budget (see :ref:`sim-perf-budget`) take 7%
to 16% longer at 1024 x 1024 and 15% to 31% longer at 512 x 512, and all stay within
their budgets. The margin is the same on every side, although a ghost brings light
from one side only. A ghost displaced 300 pixels on a 1024 x 1024 Cassini frame
widens the margin to 362 pixels: the frame renders in 10.4 s, against 5.8 s with no
margin, and takes about 400 MB more memory. A smear of 150 pixels widens it to 115
pixels, and the frame renders in 8.2 s against 6.7 s.

A camera that broadens a bright star's core adds the reach of that spread to the margin
(:func:`~spindoctor.sim.render.radiance.compose.star_broadening_margin_px`). The camera
spreads the light delivered by a star after the foreground has dimmed it. A scene with a
body or a ring system therefore draws its bodies and rings as far past the frame as the
spread reaches. The spread reaches as far as that of a star as bright as any in the
scene's sky or star catalog (magnitude -2), at the scene's exposure and filter. A camera
whose full frame is carried to a raw grid adds the reach of the raw pixels' footprints
(:attr:`~spindoctor.sim.render.raw_grid.RawGridMap.reach_px`), and the downsample stage
keeps the margin until it has averaged them.

Every source of light is drawn across the margin: bodies with their halos, the ring
system, catalog stars, and the background sky. The sky stars of the margin draw from a
stream of their own, so the stars in the frame are the same whatever the margin.
Everything that depends on the frame's size still uses the frame alone: the frame
center, the roll pivot, the distortion's optical center and normalizing radius, and
where each body is drawn and its craters are laid out. The non-radial distortion
wander is defined over the frame and repeats its edge value across the margin. Stray
light is added to the frame, because no later step spreads it. On a frame drawn on the
camera's raw grid it is also added to the footprint reach. There the field continues the
frame's ramp, and a negative value is set to zero.

The margin therefore changes none of the frame's radiance before the optics. A sky
star less than a pixel past the frame lights the edge pixels whether the frame has a
margin or not, so even the edge pixels are the same. The margin changes only the
light the optics carry across the frame edge. That light includes the light of the
sky stars in the margin. A star counts when its light lands on any pixel of the margin,
including a star less than a pixel past the outermost one, whose share on that pixel
is bilinear like any other. Each of those stars is the same whatever the margin's
width, so widening the margin for a longer smear or a wider PSF adds only the light of
the stars in the pixels it adds. The truth metadata describes
the frame alone: the masks and the body index map are cut to the frame, so
whether a scene is valid does not depend on how far its optics reach.

.. _sim-detector-stage:

The detector stage
==================

The detector stage (:mod:`spindoctor.sim.render.detector`, a package) is the
normative unit chain of the renderer. For a CCD instrument the composed
intensive signal passes through the electron unit chain in
:func:`~spindoctor.sim.render.detector.chain.apply_detector`.

The chain runs on the integration time: the scene's ``exposure_sec`` plus the
detector's ``extra_integration_sec``, which is zero for a camera that states none.
Whatever the frame collects over its exposure, it collects over the integration time:
the light of the scene and its stars, the dark current, the cosmic rays and other
radiation hits, the hot pixels' rate charge, and the bright/dark pairs. The sky's
faint star limit follows it too, and the frame-transfer smear's share of each column
falls as it grows. A calibrated product divides by ``exposure_sec`` alone, the only
exposure given by its label. The vidicon chain takes the exposure through its DN scale
(see :ref:`sim-detector-stage`), so a vidicon entry cannot state an extra integration
time, and a scene that renders a CCD camera through the vidicon chain collects for
``exposure_sec`` alone.

A detector that states ``shutter_offset_sec`` opens its shutter for less than the
commanded exposure. The offset varies across the detector, and each frame column takes
it at the center of the native samples it sums
(:func:`~spindoctor.sim.instruments.resolvers.resolve_shutter_offset_sec`). The light
of the scene and its stars collects for the integration time less the column's offset,
and a calibrated product divides each column by ``exposure_sec`` less its offset, so
a calibrated frame reads the same I/F at any exposure. The dark current, the radiation
hits, and the hot pixels' charge collect whether the shutter is open or not, so they
keep the whole integration time. Scene validation refuses an exposure that does not
exceed the largest offset on the frame. The vidicon chain does not take an offset.

1. **Signal to electrons.** The intensive signal is scaled to electrons
   through ``signal_full_scale_e``, the charge a signal of 1.0 deposits in a native
   pixel over ``exposure_ref_sec``, times the integration time over
   ``exposure_ref_sec``. The full well does not enter the scale, so it sets only
   where pixels clip. A scene that sets ``signal_full_scale_frac`` asks instead for
   that fraction of the full well. The signal is not capped first: a
   limb-brightened law or a bright albedo spot can carry it above 1, and the full
   well in step 4 saturates it as a real camera does. A scene that sets a filter (see
   :ref:`sim-detector-block`) sets ``exposure_ref_sec`` from the filter's
   measured throughput, so a signal of 1.0 collects that filter's electrons. A camera
   whose filter table states a reference Sun distance does not state a reference exposure.
   A signal of 1.0 deposits the table's rate at the scene's Sun distance over one
   second, with the clear combination when the scene sets no filter.
2. **Point sources.** The point-source plane (``frame.point_e``) carries the
   stars: for a CCD it is electrons, added after the intensive conversion and
   before Poisson so it never passes through the signal scale; for the Voyager
   vidicon it is DN, added onto the converted signal before the DN-domain
   noise (see :ref:`sim-star-params`). The shutter offset, the shutter shading, and
   the fixed-pattern response scale this light.
3. **Dark signal, then Poisson.** The dark current accumulates over the exposure, the
   same on every line. The readout dark is the charge each line collects while it
   waits to be read: 0 at the first line, rising to the mode's ``amplitude`` at the
   last, whatever the exposure. The amplitude is stated per native pixel, so a binned
   pixel sums its native pixels' share. Both are added before the shot term, so the
   shot noise grows with the dark signal. A calibrated CCD product subtracts the dark
   current and the readout dark again, line by line, as a real pipeline's dark model
   does. It keeps their shot noise and the readout dark's enhanced columns. The
   frame-transfer smear and the hot pixels, described below, join the charge here
   too. Poisson shot noise then acts on the electron image, one pixel at a time. The
   chain draws one uniform
   value per pixel and turns it into a count through that pixel's own Poisson
   distribution (:func:`~spindoctor.sim.render.detector.shot_noise.sample_poisson`).
   How the count is found depends on the pixel's mean. Below 30 electrons it is
   the exact Poisson quantile, found by adding up the chances of 0, 1, 2, and more
   counts until the total reaches the uniform value. A pixel whose total lands
   within rounding distance of its uniform value is settled again by a search on
   SciPy's distribution function, so rounding never picks the count. From 30
   electrons up it is the rounded Cornish-Fisher quantile. That differs from the
   exact count on about 0.6% of pixels at 30 electrons and 0.03% at 10,000, always
   by one count, against a spread of 5.5 counts or more, and its mean and variance
   match the exact quantile's. The gain and the read noise then hide nearly all of
   those differences: a 1024 by 1024 calibrated Cassini frame differed in 68
   pixels from the same frame made with the exact quantile at every mean. A NaN
   or infinite mean raises an error. The sampler takes about 0.07 s for that
   frame. The exact quantile at every mean takes 0.31 s, and NumPy's frame-wide
   sampler 0.03 s.

   **Hot pixels.** A hot pixel is a pixel whose dark current is far above the rest
   of the detector's. Each one has a relative amplitude, and its rate is that
   amplitude times ``rate_e_per_sec``. Its charge is its rate times the exposure plus
   ``readout_sec``, the time it collects charge outside the exposure in each frame,
   and it also holds the amplitude times ``readout_e``, a charge that does not depend
   on the rate or the exposure. During readout every line moves one row toward line
   0, which is read first, so the charge of every row below a hot pixel passes
   through it on the way out. Each of those rows picks up the pixel's rate times
   ``streak_sec``, the time a row spends there, plus the amplitude times
   ``streak_e``, the same at every exposure. The result is a flat warm streak from
   the row after the hot pixel to the last line. The rows above it are read before
   it and get none. A binned row holds ``binning`` native rows that each passed the
   hot pixel, so it picks up ``binning`` times as much; no dark frame has tested
   that factor. A camera whose hot-pixel charge follows its dark rate states
   the ``_sec`` terms, and one whose charge stays the same at every exposure states
   the ``_e`` terms with a zero rate.

   ``amplitude_law`` sets how the relative amplitudes are spread. ``exponential``
   draws them with mean 1, so ``rate_e_per_sec`` is the population's mean rate.
   ``power_law`` draws them from 1 up to ``amplitude_max``, with the number above
   an amplitude falling as that amplitude to the power ``-amplitude_index``. Then
   ``rate_e_per_sec`` is the lowest rate in the population, and ``pixel_fraction``
   is the fraction of pixels at least that hot.

   The hot pixels belong to the detector: a pixel is hot when a draw keyed only on
   the emulated detector and the pixel's coordinates falls below ``pixel_fraction``,
   so every scene emulating that camera, whatever its seed, has the same hot pixels
   at the same coordinates with the same relative amplitudes. A smaller frame sees
   the map's corner from ``(0, 0)``, and raising the fraction only adds pixels. A
   population the scene sets itself under the adversarial switch is drawn onto the
   navigation features instead (see :ref:`sim-adversarial-placement`). The
   instrument pages give each camera's fitted values.
4. **Pixel defects, radiation, and the full well.** The anti-blooming pairs and the
   radiation hits are added. Where the ``bloom`` mode is on, charge above
   ``full_well_e`` then spills along the column up to ``bloom_length`` pixels each way,
   and the image is capped at the well. A frame therefore saturates at the lower of
   ``full_well_e / gain_e_per_dn`` above the bias and the ADC clip, and which one
   comes first depends on the camera and its gain state. The instrument pages
   describe where each camera saturates.
5. **Cosmic rays and read noise.** Cosmic rays deposit after the bloom cap. The
   detector collects them during the exposure and while the frame waits to be
   read, so the event count is a Poisson draw with mean
   ``cosmic_ray_events_per_pixel_per_sec`` x (the integration time +
   ``cosmic_ray_readout_dwell_sec``) x pixel count. Each event deposits at least
   ``cosmic_ray_amplitude_e``, diffused by a Gaussian of sigma
   ``cosmic_ray_spread_px``. Without a deposit scale every hit is full-well
   scale, so it reaches the ADC ceiling and lands on the orchestrator's masks;
   the fitted Cassini and Galileo hits are modest, as real ones are. Gaussian
   read noise is added in electrons.
6. **Banding, gain to DN, bias structure.** Banding is added in
   electrons; the image is divided by ``gain_e_per_dn`` and offset by the bias
   pedestal into DN. A camera whose bias depends on the gain state, as the Cassini
   cameras' does, states a bias for each state a real frame used, and a readout mode
   can state its own table, as the summed modes of the Cassini cameras do. The frame's
   gain state and binning pick one value, and a scene that picks a combination without
   one is refused unless it states its own ``bias_dn``. A frame that selects the ``ls8b``
   quantization reads the camera's separate ``bias_ls8b_dn`` table, measured on 8LSB
   frames, because the low eight bits read a different level than the 12-bit frames
   (the narrow-angle camera at gain state 2 reads 12 DN there, against 17 DN); a state
   or summation that table leaves out is refused the same way. The other 8-bit
   quantizations encode the 12-bit frame, so they read the 12-bit table. The bias is
   added in 12-bit DN
   before the 12-to-8-bit table encodes the frame, and decoding returns the nearest
   table level, so a table frame's pedestal can differ slightly from the catalog's
   (the narrow-angle camera's gain state 3 value of 51 DN decodes to 50 DN). Low-order bias
   structure (per-image pedestal jitter, row and column gradients), the fixed
   pattern's offsets, and the serial tail are added in DN.
7. **Quantize and clip.** The DN image is quantized by the selected ADC sub-mode
   and clipped at ``saturation_dn``.

Each effect has one implementation and one setting. An effect whose setting is an
artifact mode is drawn only where the mode is active (see
:ref:`sim-artifacts-block`), and every other effect is a no-op when its amplitude or
rate is zero. The deterministic signal-to-DN conversion always runs, since it is what
makes a DN frame. The shot and read noise share one random stream, and every other
random effect draws from its own, seeded by name (see :ref:`sim-stage-pipeline`), so
toggling one of those never changes another.

.. list-table:: The detector's effects
   :header-rows: 1
   :widths: 24 36 14 26

   * - Effect
     - Setting
     - Chain
     - Module
   * - Shot noise
     - ``noise.poisson``
     - CCD
     - ``shot_noise.py``
   * - Read noise
     - ``noise.read_noise_dn`` on a CCD, ``noise.vidicon`` on a vidicon
     - both
     - ``chain.py``
   * - Dark current
     - ``noise.dark_current_e_per_sec``
     - CCD
     - ``dark.py``
   * - Readout dark
     - ``artifacts.readout_dark``
     - both
     - ``dark.py``
   * - Shutter shading
     - ``artifacts.shutter_shading``
     - both
     - ``shutter.py``
   * - Frame-transfer smear
     - ``artifacts.frame_transfer_smear``
     - CCD
     - ``shutter.py``
   * - Fixed pattern
     - ``artifacts.fixed_pattern``
     - CCD
     - ``fixed_pattern.py``
   * - Hot pixels
     - ``artifacts.hot_pixels``
     - CCD
     - ``pixel_defects.py``
   * - Anti-blooming bright and dark pairs
     - ``artifacts.bright_dark_pairs``
     - CCD
     - ``pixel_defects.py``
   * - Cosmic rays
     - the four ``noise.cosmic_ray_*`` keys
     - both
     - ``transients.py``
   * - Radiation transients
     - ``artifacts.radiation_transients``
     - CCD
     - ``transients.py``
   * - Column bloom
     - ``artifacts.bloom``
     - CCD
     - ``saturation.py``
   * - Serial tail
     - ``artifacts.serial_tail``
     - CCD
     - ``saturation.py``
   * - Banding
     - ``artifacts.banding``
     - both
     - ``banding.py``
   * - Bias pedestal
     - ``detector.bias_dn``
     - both
     - ``chain.py``
   * - Bias structure
     - ``artifacts.bias_structure``
     - both
     - ``bias.py``
   * - Residual image
     - ``artifacts.residual_image``
     - vidicon
     - ``vidicon.py``
   * - Beam bend
     - ``artifacts.beam_bend``
     - vidicon
     - ``vidicon.py``
   * - Quantization
     - ``detector.quantization``, with ``downlink_table`` and ``contour_step``
     - both
     - ``quantization.py``
   * - Calibration residual
     - ``noise.calibration_column_residual_e`` and
       ``noise.calibration_pixel_residual_e``
     - calibrated frames
     - ``chain.py``

Cosmic rays and radiation transients are two populations that leave hits of the same
shapes. Cosmic rays arrive at a rate per pixel per second, and each deposits at least
a set charge, with a long tail above it. Radiation hits arrive at a rate per second
over the whole frame, which the environment scales, and their charge falls off steeply
from a few DN.

No draw in the chain takes a number of random values that depends on the signal.
The shot noise, the read noise, the response pattern, and the calibration
residual each draw one value per pixel (the vidicon's line noise draws one per
line), and every event count takes its mean from the scene rather than from the
pixels. So changing the signal in one region of a frame leaves the noise
everywhere else unchanged, and a last-bit change in a pixel's mean, such as a
convolution tail that crosses zero, changes that pixel's count only in the rare
case that its uniform value falls on a step of the Poisson distribution.

**Quantization sub-modes.** ``exact`` rounds to integer DN (uniform bins);
``8bit`` rounds to integer DN and clips at the 255 code ceiling (the output
word width, independent of ``saturation_dn``); ``uneven_12bit`` snaps values
near the power-of-two carry boundaries to reproduce the histogram spikes of an
ADC with unequal bit weights; ``sqrt_lut`` companding sends each value through
a table of codes and back, the encoder picking the code whose decoded DN is
nearest, so the step grows with the signal and leaves a signal-dependent
quantization residual; ``ls8b`` keeps only the low 8 bits, so a value above 255
wraps modulo 256 (the banded wraparound on a bright target); and
``contour_8bit`` posterizes an 8-bit word to multiples of its step, the visible
contouring of a coarse ADC.

The scene's ``detector.quantization`` selects the sub-mode, and the camera's entry
supplies the default. Real archives mix downlink formats, so a campaign that emulates
one sets the key scene by scene. ``detector.contour_step`` sets the step of
``contour_8bit``, an integer from 1 to 255, and 8 DN unless the scene sets it.

The ``sqrt_lut`` sub-mode decodes through one of the tables listed under
``downlink_tables`` in the camera's instrument entry (see
:ref:`sim-instrument-files`): the one the scene selects with
``detector.downlink_table``, or else the entry's default. A parametric table
sends ``codes`` codes (256 for an 8-bit code word), and code ``c`` decodes to
``linear_dn * c + quadratic_dn * c**2`` DN, rounded to whole DN when
``whole_dn`` is set. A tabulated table lists the DN each code decodes to, in
code order, under ``decoded_dn``, so a curve of any shape takes an instrument entry
and no code; the load requires at least two distinct values, none of them
negative. When a frame is companded through a listed table, the scene validator
and the detector resolver both refuse a table whose largest decoded value lies
above the ADC ceiling, ``saturation_dn``, because the quantizer would then write DN
the ADC can't produce. Both apply the table's own rule,
:meth:`~spindoctor.sim.instruments.schema.DownlinkTable.check_ceiling`. If a camera's entry lists no table, the camera gets the plain
square-root curve over 256 codes, whose top code decodes to ``saturation_dn``:
``linear_dn`` 0, ``quadratic_dn`` ``saturation_dn / 255**2``, and fractional DN
kept.

A scene may set ``detector.downlink_table`` only when it quantizes with ``sqrt_lut``, and
``detector.contour_step`` only when it quantizes with ``contour_8bit``. The scene's
quantization is its own ``detector.quantization``, else the camera's default for the
selected readout mode.
Validation refuses either key in any other scene, because the render would ignore
it.

The Cassini cameras' table and its measurement are on the Cassini page
(:doc:`instruments/cassini_iss`).

**The vidicon path.** The Voyager vidicon
(:func:`~spindoctor.sim.render.detector.chain.apply_detector`, vidicon branch)
is not photon-noise dominated, so it skips the electron conversion: the signal
maps to DN through the chain's DN per unit I/F. For a Voyager camera, that is the
camera's ``dn_per_s_per_if`` for the scene's filter, times the exposure, times the
square of the ratio of the camera's ``reference_sun_distance_au`` to the scene's Sun
distance. When the scene does not set a filter, the CLEAR value is used. When the scene
does not set ``sun.distance_au`` or ``sun.distance_body``, the Sun distance is the
reference distance. For another vidicon camera, the DN per unit I/F is
``signal_full_scale_frac`` times the full scale. The target saturates where the charge
stored on it (the signal, the stars, the residual image, and the cosmic-ray hits
together) passes its full scale (``full_well_dn``), and the noise is applied in DN -- a
line-correlated read-noise term (a per-line offset plus a within-line white
component) and the banding -- then 8-bit quantization. The ``amplitude`` of the
``banding`` and ``readout_dark`` modes is in the units of the chain that draws them:
electrons on the CCD chain and DN on this one. A ``vgiss`` scene that renders through
the CCD chain reads the camera's values as electrons at a gain of 1 e- per DN, so it
draws the same 0.25 DN bands and 6 DN readout dark.

Cosmic rays work on the vidicon through the CCD's stage: the event count is a
Poisson draw with mean ``cosmic_ray_events_per_pixel_per_sec`` x
``exposure_sec`` x pixel count, with no readout dwell, and every hit is at the
vidicon's full scale with no diffusion. A vidicon stores the
image as charge on its photoconductive target until the electron beam scans it,
and a charged particle crossing the target discharges it the way light does. So
the hits join the stored image: after the stars and the erase-cycle residual
image (a ghost of the prior frame, which this frame's hits never reach), and
before the readout, whose read noise, readout dark, banding,
and beam bend all act on them. Each hit deposits at least the DN full scale
(``full_well_dn``) and the target saturates there, so a hit's core holds exactly
the full scale and digitizes at the 8-bit ceiling. The beam bend reads local
brightness against the charge a fully lit scene stores (signal 1.0), not
against the frame's brightest spot, so a hit bends the beam only within about
10 px of itself. The real target
also takes hits while it waits to be read; the stage counts the exposure alone,
as on a CCD.

**The calibrated-I/F path.** A calibrated instrument (``coiss_calib_*`` on the
CCD chain, the ``vgiss`` cameras on the vidicon chain) renders through its DN chain
and then inverts the calibration transform: the bias and dark pedestals are subtracted
before the exposure divide (matching the real pipeline; the vidicon has no dark current,
and its readout dark is cataloged as what its calibrated product keeps), so a calibrated
frame carries no spurious 1/exposure pedestal and
comes out in I/F units with propagated shot / read noise and quantization
texture. The calibration scale is derived so a noise-free signal of 1.0 at the
reference exposure round-trips to I/F 1.0. The inverse then adds the calibrated
sky residual and keeps every pixel off a numeric marker (see
:ref:`Instruments <sim-instruments>`).

:func:`~spindoctor.sim.render.detector.params.resolve_detector_params`
collapses the emulated instrument's detector defaults, the
scene ``detector`` / ``noise`` blocks, and the
``artifacts.instrument_defaults`` switch into one flat
:class:`~spindoctor.sim.render.detector.params.DetectorParams` view. A render resolves
it once, as part of its settings, and the chain and the telemetry stage read it from
there. A scene's ``detector`` key replaces the detector default, which
applies whatever ``instrument_defaults`` says. A noise term takes the scene's
``noise`` key if the scene sets one, then the detector default when the term's group
(``noise`` or ``cosmic_rays``) is on, then the disabled floor -- the physical-chain artifacts
default to zero, so an unconfigured scene renders a clean DN frame. A scene that selects
a gain state the instrument does not catalog is a validation error.

.. _sim-artifacts-catalog:

The instrument-defaults switch and the artifacts catalog
========================================================

``artifacts.instrument_defaults`` turns on the emulated camera's cataloged defaults at
its instrument entry's values, in four groups. ``true`` turns on all four, ``false``
(or leaving the key out) turns on none, and a list such as
``instrument_defaults: [noise]`` turns on only the groups in it:

.. list-table::
   :widths: 22 48 30
   :header-rows: 1

   * - Group
     - The camera's values it supplies
     - The scene keys that replace them
   * - ``optics``
     - the whole-scene PSF kernel and the residual distortion
     - ``optics.psf``, ``optics.distortion``
   * - ``noise``
     - Poisson shot noise, read noise, dark current, the calibration residuals, and
       the vidicon read noise
     - ``noise.poisson``, ``noise.read_noise_dn``, ``noise.dark_current_e_per_sec``,
       ``noise.calibration_*``, ``noise.vidicon``
   * - ``cosmic_rays``
     - the cosmic-ray rate, readout dwell, smallest deposit, and spread
     - ``noise.cosmic_ray_*``
   * - ``detector_artifacts``
     - the artifact modes the camera's entry lists under
       ``artifact_modes.instrument_defaults``, such as a raw Cassini camera's hot
       pixels, readout dark, bloom, banding, and bias structure
     - each key of the mode's own map

The groups follow the renderer's own seams. ``optics`` is what the optics stage reads
from the catalog. ``noise`` holds the random terms every pixel carries, and
``cosmic_rays`` holds the discrete radiation hits, which have their own stage and keys. A
scene that wants the camera's noise floor therefore gets it without the hits. The
gain, bias, ADC ceiling, full well, signal scale, shutter offset, and missing-data rate
apply in every scene, so they belong to no group, and the switch turns on no telemetry
mode. An unknown group name, an empty list, and a group named twice fail validation.

The render settings
(:func:`~spindoctor.sim.render.settings.resolve_render_settings`) are the one place the
renderer reads the switch. The Cassini cameras, Galileo SSI, and LORRI
carry cosmic-ray terms measured on their cohorts' transient events; Voyager
keeps a zero rate, with its reason in the catalog. An explicit ``noise``
key still wins in either direction -- ``noise: {poisson: false}`` turns the shot term
off under the ``noise`` group -- and so does a key of a mode:
``banding: {probability: 0.0}`` turns the banding off, and
``banding: {amplitude: 60.0}`` changes its amplitude and leaves the rest as the camera
has it. The ``detector_artifacts`` group turns on only what every frame of the camera
shows. The other modes
(whole-line telemetry loss, compression-block dropouts, radiation transients, and
the like) keep their activation keys at zero, so a defaults scene is a
clean-but-realistic frame, not a damaged one.

Each instrument entry is the single home for those per-instrument
values (see :ref:`sim-instrument-files`): the PSF kernel, the residual
distortion, the full electron-chain, gain-table, read-noise, and vidicon
numbers, the modes its instrument defaults turn on, and the per-mode shape
defaults -- banding amplitudes and periods, frame-transfer scrub/transfer times,
fixed-pattern components, and the rest. A mode's parameters resolve one by one, in
``resolve_mode_with_catalog``: the scene's value first, then, under the
``detector_artifacts`` group, the entry's ``artifact_modes.instrument_defaults`` value,
then the entry's shape default, then the registry default. So a scene that sets only
a mode's activation key inherits the camera's shape. A shape default never holds an
activation key, so choosing an instrument plants nothing by itself. Every value carries
its provenance in a YAML comment beside it. Most are interim, sized from published
FWHMs, gain tables, and documented residual-error bounds until the per-instrument
measurement passes replace them, so the wing parameters and noise amplitudes
are the first quantities the realism-match pass revisits. Each calibrated
Cassini instrument's entry sets its raw camera as its ``base`` and states
``data_units: calibrated_if`` in place of the raw camera's ``raw_dn``. ``generic``
(alias ``sim``) is an instrument-agnostic ideal 12-bit detector whose electron
well equals its DN depth at unit gain.

.. _sim-instrument-files:

Instrument files
----------------

Each mission's simulated cameras share one YAML file in
``src/spindoctor/sim/instruments/configs/``, as the navigator's config files group
a mission's instrument blocks. Each
top-level key of a file holds one instrument entry, and a scene selects it by
writing that key in ``instrument``; the file's name plays no part. ``coiss.yaml``
holds four instruments (``coiss_nac``, ``coiss_wac``, ``coiss_calib_nac``, and
``coiss_calib_wac``), ``vgiss.yaml`` holds the four Voyager cameras (``vgiss_1_nac``,
``vgiss_1_wac``, ``vgiss_2_nac``, and ``vgiss_2_wac``), and ``gossi.yaml``,
``nhlorri.yaml``, and ``generic.yaml`` hold one each. The ``generic`` entry is the
instrument-agnostic one: a scene renders through it when it doesn't set ``instrument``
or sets it to ``generic`` or ``sim``. The directory sits outside ``config_files/``, so
the navigator's :class:`~spindoctor.config.config.Config` never loads a simulator value.
What the navigator knows about a camera stays in its own section of the ``instruments`` group,
and the sim entry points at that section.

An entry may set another instrument as its ``base``, and then inherits that
instrument's entry. The base's entry is merged under the entry's own keys:
mappings merge key by key, and any other value (a list, a number) replaces the
base's. The base may be defined in another file. Setting a key to null removes
the key the base would otherwise pass on, so ``readout_modes: {4: null}`` drops
one inherited readout mode and ``distortion_residual: null`` drops the inherited
residual. The merged entry is then checked as a whole, so removing a required key
fails. A null removes nothing in an entry without a ``base``, or for a key the base
doesn't have, so the load fails with a message that gives the key. That includes
a key nested under a mapping the base lacks, such as a combination in a ``filters``
block the base doesn't state. A null list item fails too: a list replaces the
base's whole list, so an item has nothing to remove. ``aliases`` and
``realism_cohort`` belong to one entry only. A base doesn't pass them on, so a
null for either removes nothing and fails. The merge is the schema package's layer
merge, under its rule that a null removes a value (see :doc:`dev_guide_schema`).

:func:`~spindoctor.sim.instruments.catalog.load_instrument_catalog` reads every
file once per directory (the result is cached) and merges the top-level keys of
all of them. It parses each merged entry into an
:class:`~spindoctor.sim.instruments.schema.InstrumentEntry`, a frozen dataclass
whose parts are typed too (the detector block is a
:class:`~spindoctor.sim.instruments.schema_detector.Detector`, each readout mode a
:class:`~spindoctor.sim.instruments.schema_detector.ReadoutMode`, and so on). A
rule that ties one part of an entry to another is a ``__post_init__`` method of the
type that holds both parts. A shape default or an ``instrument_defaults`` map is
typed as its mode's parameters, as the artifact-mode registry declares them (see
:ref:`sim-artifact-framework`).

The load reports every problem it finds at once, in one
:class:`~spindoctor.schema.errors.SchemaError` with one line per problem. Each line
gives the file and entry that set the value, and the key path, as in
``coiss.yaml: coiss_calib_nac: detector.gain_e_per_dn_by_state: ...``. If an entry
removes a required key with a null, the line gives that entry. When two keys don't fit
together, the line gives the entry that set one of them last. For example, if an entry
sets a ``native_frame_size_px`` that its base's binnings don't divide, the line gives
that entry, although the binnings come from the base. A problem in an entry that other
entries inherit is reported once.

A message about a whole file gives the file, and a message about the directory, such as
a stray file or a missing ``generic`` entry, gives the directory. The directory may hold
only ``.yaml`` files: a ``.yml`` file, or any other entry in the directory, fails the
load rather than being skipped. A file also fails the load if it isn't valid YAML,
writes a key twice, is empty, or doesn't hold a mapping of instrument names to entries.
An instrument name must be a string, so a name that YAML reads as a number, a boolean,
or a date, such as a bare ``123``, fails.

The load fails if two files define the same instrument, or if an instrument's
top-level value isn't a mapping. Within an entry, the load fails on:

* an unknown key, a missing required key, or a value of the wrong type,
  including a number that YAML reads as a string, such as ``.5e3``;
* a ``data_units`` other than ``raw_dn`` or ``calibrated_if``;
* a number that isn't finite (``.nan``, ``.inf``) or is out of its range: gains, the full
  well, the ADC ceiling, the signal scale, the reference exposure, the plate scale, the
  star zero point, the PSF radii, periods, filter throughputs, the native frame size, and
  the dark-sky ceiling must be positive; noise amplitudes, rates, the bias, and the
  truncation radius must be non-negative; fractions (the PSF wing fraction and the
  missing-data rate) lie in [0, 1]; gain states are non-negative integers and binnings
  positive ones; a shape default's value must lie in
  its parameter's range, as a scene's must;
* a ``base`` that doesn't exist or that loops back on itself, an alias that is
  already an instrument's name or another entry's alias (the message gives the
  file that holds it), or a real cohort camera that two entries both claim (the
  message gives both entries);
* anything the entry refers to but doesn't define: a default gain state missing
  from its gain table, a clear filter missing from the filter table, a default
  downlink table the entry doesn't list, or shape
  defaults or an ``instrument_defaults`` entry for a mode the entry doesn't
  offer; and a ``generic`` entry without ``detector.calibrated_sky_if``, since
  every entry that doesn't set its own falls back on that value;
* a combination the renderer can't honor: a ``vidicon`` block on a CCD, a
  filter table on a vidicon (a filter sets the CCD signal scale), a readout mode
  that changes ``detector_model`` or the ``vidicon`` block, a binned readout on
  a vidicon, readout modes without binning 1 or with a binning that doesn't
  divide the native frame size, a readout mode whose gain table adds or drops a
  state, a star zero point in the wrong unit for the detector model, a downlink
  table that mixes the parametric and tabulated forms, sends fewer than 2 codes,
  or decodes to fewer than 2 distinct values or to a negative one (a parametric
  table with ``whole_dn`` set counts its values after rounding), or an
  ``instrument_defaults`` mode that isn't a detector-stage mode;
* a setting that would do nothing: an activation key (``probability``,
  ``expected_events``, and the others) or ``count`` in ``shape_defaults``, which
  never turns a mode on; an ``instrument_defaults`` entry
  without a positive activation key; a mode the entry offers, gives shape
  defaults, or turns on although its detector model has no stage for the mode
  (see the detector-stage modes below); an unavailability reason for a mode the
  entry offers; a filter spelled other than canonically; a
  ``dark_sky_ceiling_if`` on an entry whose ``data_units`` is ``raw_dn``, since
  the realism match applies the ceiling only to calibrated frames; and a ``dark_sky_ceiling_if`` in a readout mode, since the realism
  match reads the ceiling from the ``detector`` block alone.

Three rules shape what an entry may state. **Canonical filter spelling:** a
scene's ``detector.filter`` is read element by element, stripped of spaces and
upper-cased, so the filter table's keys must be written in that form
(``CL1+GRN``, ``P120+GRN``); the load fails on ``Red`` with a message
that says to write ``RED``. **Contiguous gain states:** the gain states are
integers that run without a gap from the lowest one. Both ``{2: 27.68}`` and
``{0: ..., 1: ..., 2: ..., 3: ...}`` are contiguous. This lets the scene
editor's gain-state control run from the lowest state to the highest and offer
only cataloged ones. A readout mode that restates the gain table keeps the same
states. **Downlink tables:** an entry lists its tables under
``downlink_tables.tables``, each in one of two forms, and
sets one as ``downlink_tables.default``. A scene can select another with
``detector.downlink_table``. Validation checks that choice against the entry's
list, and refuses it in a scene that never quantizes with ``sqrt_lut`` (see the
quantization sub-modes above).

The loader takes a ``config_dir`` keyword so a test can load a directory of its
own.

The rest of the simulator reads the catalog only through the resolver functions
in :mod:`spindoctor.sim.instruments.resolvers`. They cover the frame units, the
detector defaults, readout modes, native frame size, star zero point, plate scale,
PSF kernel and truncation radius, distortion residual, detector identity,
calibrated sky, downlink tables, filters, and artifact-mode availability and shape
defaults. The navigator block an entry points at is read by
:func:`~spindoctor.sim.instruments.navigator_link.resolve_sim_inst_config`. Each of these
raises :class:`ValueError` for an instrument that no entry defines. Every caller shares
one catalog, so a resolver that returns a list or a mapping, such as a gain table,
returns a copy of it. Scene validation's allowed names, the scene editor's instrument
list, and the realism match's cohort map all come from the catalog.

An entry's ``data_units`` must match the ``data_units`` of the navigator block it
points at. Otherwise the navigator would read a calibrated frame as DN, or a DN
frame as I/F. A block must set ``data_units``, because the navigator refuses a
frame whose block doesn't. The check runs each time the block is resolved, against
the configuration in use, so it also catches a user configuration that changes a
block's units. The check can't run when the catalog loads: the catalog is loaded
once per directory and cached, and doesn't know which configuration a render will
use. The message for a mismatch gives the file, the entry, the block, and both
values::

    coiss.yaml: coiss_calib_nac: data_units: the entry renders raw_dn frames, but its
    navigator block cassini_iss_calib.nac reads frames as calibrated_if; the units
    must match

Unit tests tie the catalog to the navigator's packaged configuration without the
simulator reading it at load. Every entry's ``navigator`` section and detector
must point at a block that exists, so an inherited ``detector`` fails there if the
entry changes ``section``. Every entry's ``data_units`` must match its block's.
An entry whose block has ``star_photometry`` gives, under
``navigator.star_photometry_states``, the readout mode and the gain state of every
binning and gain state that it offers, spelled as keys of the photometry's mode and gain
tables, and each spelled gain state's electrons per DN must be within 10% of the
simulator's for that state. A navigator block whose ``data_units`` is ``raw_dn`` and
that has no ``star_photometry`` must state ``star_flux_dn_per_s_vmag0``. That value must
match the entry's star zero point, converted to DN through the default gain state for a
CCD, within half the place value of the last digit the navigator's config file writes,
so ``1.3e4`` is held to 500. The navigator states its own value, so a simulator retune
does not move what the navigator knows; the test fails when the two drift apart by more
than the navigator value's rounding. Only the generic camera's star limit reads these DN
values; every other camera's limit reads its star photometry.

The keys of an entry, all directly under the instrument's top-level key:

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Required
     - Meaning
   * - ``base``
     - no
     - Another instrument whose entry is merged under this entry's keys (see
       above). A calibrated product's entry sets its raw camera here, so it
       states only what calibration changes.
   * - ``aliases``
     - no
     - Other names a scene may write for this instrument (``generic`` lists
       ``sim``). Not passed on to an entry that sets this one as its ``base``.
   * - ``data_units``
     - yes
     - The units the simulated frame is written in: ``raw_dn`` for detector
       counts, or ``calibrated_if`` for calibrated I/F. They must match the
       navigator block's ``data_units`` (see above). A calibrated product's
       entry states ``calibrated_if`` in place of its raw camera's ``raw_dn``.
   * - ``navigator``
     - yes
     - ``section`` (and ``detector`` for a block with one entry per camera):
       the navigator block that the navigator reads the simulated frame with. It
       supplies the marker, the saturation ceiling, the star photometry, the PSF
       sigma, and the thresholds. The navigator reads the frame in this block's units.
       ``star_photometry_states``, required when the block has ``star_photometry``:
       for each binning that the entry offers, the readout mode (``mode``) and the key of
       each gain state (``gain_states``, keyed by the entry's gain state, with ``0``
       for a camera without gain states), spelled as the photometry's tables spell
       them.
   * - ``detector_id``
     - no
     - The physical detector, which keys the fixed hot-pixel map and the
       calibration column pattern; defaults to the instrument's own name. A
       calibrated product's entry sets it to its raw camera.
   * - ``detector``
     - yes
     - The detector chain. The ``noise`` and ``cosmic_rays`` groups turn its noise on;
       the rest applies to every frame. Every entry states
       ``detector_model`` (``ccd`` or ``vidicon``), ``exposure_ref_sec`` (left out by a
       camera whose filter table states a reference Sun distance),
       ``bias_dn`` (one value, or a value for each gain state that a real frame used;
       a camera with a table may add ``bias_ls8b_dn``, the table of the 8LSB frames),
       ``saturation_dn`` (the ADC ceiling), ``full_well_dn``,
       ``signal_full_scale_frac`` (the fraction of the well a signal of 1.0 fills on
       the vidicon chain; a ``vidicon`` entry states either this key or, in its
       ``vidicon`` block, both ``dn_per_s_per_if`` and ``reference_sun_distance_au``),
       ``missing_data_rate``, ``quantization``, and
       ``cosmic_ray_events_per_pixel_per_sec``. ``full_well_dn`` is the DN full scale of
       the vidicon chain. A ``ccd`` entry also
       states the electron chain (``full_well_e``, ``signal_full_scale_e``, the charge
       a signal of 1.0 deposits in a native pixel over the reference exposure, left out
       by a camera whose filter table states a reference Sun distance,
       ``gain_e_per_dn_by_state``,
       ``default_gain_state``, ``read_noise_e``, and ``dark_current_e_per_sec``); a
       ``vidicon`` entry states the ``vidicon`` sub-map, which only a vidicon
       may carry. The sub-map holds the read-noise terms. A camera whose surface scale
       follows its exposure and the Sun distance (the Voyager cameras) also states these
       three keys:

       * ``dn_per_s_per_if``, the measured DN per second per unit I/F at the reference
         distance. It is a table keyed by the filter names of the frame labels, and it
         must hold ``CLEAR``. A scene's ``detector.filter`` selects one entry, and a
         filter that is left out is refused with a message that lists the measured
         filters.
       * ``reference_sun_distance_au``, the distance at which ``dn_per_s_per_if`` is
         stated.
       * ``calibrated_sky_dn``, the sky pedestal in raw DN, stated by a ``vidicon`` entry
         in place of ``calibrated_sky_if``.
       * ``star_broadening``, optional: the broadening of a bright star's core, drawn
         with the star's light kept. It holds ``linear_peak_dn_per_s_vmag0`` (the peak a
         magnitude-0 star would have per second through the clear filter if it kept the
         faint stars' linear response), ``onset_peak_dn``, and ``slope_px2_per_dn`` (the
         variance added per DN of linear predicted peak above the onset, in GEOMED pixels
         squared). A camera whose point-source response is unmeasured leaves it out and
         its stars keep the kernel's width.

       Optional: the cosmic-ray dwell, amplitude, and spread, and
       ``extra_integration_sec``, the time a CCD collects light beyond the commanded
       exposure (zero when left out; at least 0 and below 0.1 s; a ``vidicon`` entry
       may not state it), and ``shutter_offset_sec``, the time by which the shutter's
       exposure falls short of the commanded one, as polynomial coefficients in
       ascending powers of a native sample's position across the detector, ``sample /
       (native_frame_size_px - 1)`` (the offset lies at least 0 and below 0.1 s across
       the detector; an entry that states it also states ``native_frame_size_px``; a
       ``vidicon`` entry may not state it). Also optional are the calibrated-product terms
       (``calibrated_sky_if``, stated by a CCD entry and refused by an entry with a
       ``vidicon`` chain, ``calibration_column_residual_e``, and
       ``calibration_pixel_residual_e``) and the realism match's dark-sky ceiling,
       ``dark_sky_ceiling_if``. Only an entry whose ``data_units`` is ``calibrated_if``
       may set the ceiling.
   * - ``readout_modes``
     - yes
     - The binning factors at which the camera reads out. Each maps to the
       ``detector`` keys that its published characterization changes, and an
       empty map keeps every 1x1 value. Binning 1 is required. A readout mode
       may not change ``detector_model``, the ``vidicon`` block,
       ``extra_integration_sec``, or ``shutter_offset_sec``, and a vidicon has binning
       1 only.
   * - ``native_frame_size_px``
     - no
     - The full unbinned frame's size on a side, from which the realism match
       reads a cohort frame's binning and tells a full frame from a subframe. A
       detector's shutter offset varies across it, so an entry that states
       ``shutter_offset_sec`` states it too.
   * - ``star_flux``
     - yes
     - The star photometric zero point: ``e_per_s_vmag0`` (electrons a
       magnitude-0 star deposits per second) for a CCD, ``dn_per_s_vmag0`` for a
       vidicon, which has no electron domain.
   * - ``sky_pixel_scale_arcsec``
     - yes
     - The plate scale, in arcseconds per native pixel. It sets the frame's angular
       scale, which is the plate scale times the binning, for the stars, the bodies,
       and the rings, and it turns a scene's pixel area into the background sky's star
       count. A scene's ``detector.sky_pixel_scale_arcsec`` replaces it.
   * - ``psf``
     - yes
     - ``truncation_px``, the kernel window, and optionally ``kernel``
       (``sigma_v`` and ``sigma_u`` in native pixels, ``w`` the wing's share of the
       light, ``wing``, and optionally ``angle_deg``), the kernel applied by the ``optics``
       group. The angle ``angle_deg`` is that of the ``sigma_u`` axis from the
       sample axis toward the line axis, in degrees; it is greater than -90 and at most
       90, and 0 when absent. ``wing`` states its ``form``:
       ``moffat`` with ``r0`` and ``n``, or ``power_law`` with ``index``,
       ``r_inner``, and ``r_outer``, the outer radius at most ``truncation_px``.
       Without a kernel the frame renders unblurred unless the scene states
       ``optics.psf``. A camera whose kernel depends on the filter adds
       ``filter_kernels``, a kernel for each measured filter combination, and
       ``filter_law``, whose ``diffraction_fraction`` widens the kernel of every other
       combination with its effective wavelength. A scene
       that sets ``detector.filter`` gets that filter's kernel, and the clear
       combination gets ``kernel``.
   * - ``distortion_residual``
     - no
     - ``k1``, ``k2``, and ``nonradial_rms_px``: the distortion left after the
       navigator's own distortion model, which the ``optics`` group applies.
   * - ``downlink_tables``
     - no
     - ``tables``, the downlink tables by name, and ``default``, the table that
       a frame quantized by ``sqrt_lut`` decodes through unless the scene
       selects another with ``detector.downlink_table``. A parametric table
       states ``codes``, ``linear_dn``, ``quadratic_dn``, and ``whole_dn``; a
       tabulated one states ``decoded_dn``, each code's decoded DN in code
       order.
   * - ``artifact_modes``
     - yes
     - ``offered`` (a list of mode names, or ``all``), and optionally
       ``unavailable_reasons`` (the message validation gives a scene that asks
       for a mode the camera doesn't offer), ``shape_defaults`` (each offered
       mode's shape parameter defaults, never its activation key), and
       ``instrument_defaults`` (the detector-stage modes that a scene's
       ``detector_artifacts`` group turns on, each with the scene map it gets,
       including a positive activation key).
   * - ``filters``
     - no
     - ``throughput_e_per_s_per_if`` (electrons per second per native pixel at
       I/F 1.0, by filter combination, spelled canonically), ``clear`` (the
       combination the star zero point refers to), optionally
       ``polarizer_clear`` (each polarizer element and the clear element that
       replaces it, for a camera whose calibration divides a polarizer frame by
       the clear combination's efficiency), optionally
       ``passbands`` (the name of a table in ``sim/instruments/passbands/`` of
       each combination's system transmission against wavelength, which a
       wavelength-dependent body property such as Titan's haze weights by the
       solar spectrum beside it, and whose effective wavelength chooses a body's
       measured Minnaert curve; ``util/passbands/build_passbands.py`` builds the
       tables from the camera team's calibration files), optionally
       ``reference_sun_distance_au`` and ``default_sun_distance_body`` (the Sun
       distance at which the table holds, and the body whose distance is
       taken by a scene that states none), and optionally ``optics_cover_factor`` (each
       combination's rate with the camera's optics cover on over its rate with it
       off, applied by a scene with ``detector.optics_cover``, and stated only with
       ``reference_sun_distance_au``).
   * - ``effective_wavelength_nm``
     - no
     - The wavelength in nm of each filter, from a published source, keyed by the
       filter's name as the frame labels spell it, with ``CLEAR`` for the one passband
       of a camera without a filter table. It chooses a body's measured Minnaert curve
       for a camera whose ``filters`` has no passband table, and an entry with one
       leaves it out. A filter left out takes the default curve.
   * - ``realism_cohort``
     - no
     - The image library's ``{mission, camera}`` pairs, with an optional
       ``spacecraft``, whose frames the realism match compares against this
       instrument. A sidecar's ``spacecraft`` must equal the entry's when the entry
       states one. Not passed on to an entry that sets this one as its ``base``.

Write a number so YAML reads it as one: ``1.0e+7`` and ``1.0e7`` are numbers,
but ``.5e3`` is a string, which the loader refuses.

**Adding a camera.** Add a top-level entry for it to its mission's file, or
start a file for a mission that has none. Add the navigator's
``instruments`` section for the camera it emulates too, if there isn't one yet. Point the entry's
``navigator`` key at that block, and give the entry the same ``data_units`` as the
block. State every required key with the value's provenance as a comment beside it,
and list the artifact modes the camera offers. For each offered mode whose shape is
a camera attribute (a band width, a block height, a header length), state the
camera's own value; a mode without one takes the registry's generic fallback. No
code refers to an instrument by name,
so the scene validator, the renderer, and the scene editor's instrument list pick
the entry up as it is. The realism match picks it up too, as long as the match
renders the camera's frames at the camera's own settings. If the matched scene
must copy commanded settings from the camera's real frames (a filter, a gain
state, a downlink table), the realism match needs a reader of the real label.
That reader goes in a mission-named module,
``util/sim_realism/sim_realism_frames_<mission>.py``, which registers it for
the sidecar's mission when imported.

.. _sim-artifact-framework:

The artifact-mode framework
===========================

Beyond the ``instrument_defaults`` switch, the ``artifacts`` block carries one
map per *artifact mode*: a named scene defect (a telemetry loss, a
detector-electronics effect, an archive-processing scar) the operator opts into
one at a time. The modes are registered once in
:mod:`spindoctor.sim.artifact_modes` -- the ``ARTIFACT_MODES`` registry
is their single source of truth. Each :class:`~spindoctor.sim.artifact_modes.params.ArtifactMode`
fixes the mode's name, its label (the name in words that the sim editor shows as the group's title, derived from the name unless the entry declares one), its rendering stage (``telemetry`` or ``detector``), its
slot (its position in that stage's application order), its parameters, its activation key with that key's meaning for the mode, and a sentence
saying what it plants. Each :class:`~spindoctor.sim.artifact_modes.params.ModeParam`
gives a parameter's type as a schema annotation, such as ``NonNeg``, ``Unit``, or
``Literal['drop', 'keep']`` (see :doc:`dev_guide_schema`), its default, and what it
means. From those the mode builds one frozen dataclass,
:attr:`~spindoctor.sim.artifact_modes.params.ArtifactMode.params_type`, whose fields
carry each key's scene declaration, as every typed scene field does. The scene's
``artifacts`` type (:data:`~spindoctor.sim.scene.truth_artifacts.Artifacts`) holds one
field per mode of that type, and the instrument catalog checks its shape defaults with
it too, so a scene and a shape default are refused with the same words, and the
generated scene schema reference lists every mode's parameters. The rule between two
keys of one map, that ``count`` and ``expected_events`` exclude each other, is on the
mode's type. Each instrument entry's ``artifact_modes`` list says which modes that
instrument offers (see :ref:`sim-instrument-files`), and the rules that read it, with
the rule that the frame's detector chain must render each mode, are in
:mod:`spindoctor.sim.scene.rules_detector`. Every consumer reads the registry's
description rather than carrying its own copy: the scene's type, the telemetry and
detector stages, and the scene-editor GUI all iterate the registry, so registering a
mode is the whole job of adding one editor row, one scene field, and one dispatch
slot.

The block's two non-mode keys are switches: ``instrument_defaults`` (the
groups of camera defaults above) and ``adversarial`` (placement, below). Every other
key must be a registered mode name, and an unknown key or an unimplemented mode
fails validation. If a scene sets a mode on an instrument that doesn't offer it,
validation fails with the reason the instrument entry states or, when
the entry states none, with a list of the instruments that offer it.

.. _sim-artifact-activation-keys:

Activation keys
---------------

Every mode carries exactly one activation key, and the key's name says what
quantity it holds. The registry records which key each mode takes
(``ArtifactMode.activation``):

* **Count** modes draw a Poisson number of events per frame (lost lines, lost
  blocks, spiked pixels, dead pixels, and dead columns). Their key is
  ``expected_events``, the expected number of events per frame, any non-negative
  number. Each caps the draw at the number of places its events can land: the
  frame's lines for a line loss, its columns for ``dead_columns``, its pixels
  for a pixel loss, and the compression-block count for ``missing_blocks``.
* **Rate** modes ``bright_dark_pairs`` and ``radiation_transients`` take
  ``expected_events_per_sec``, the expected number of events per second, any
  non-negative number, and their draws are uncapped. Both count over the
  integration time, ``exposure_sec`` plus the camera's ``extra_integration_sec``
  (see :ref:`sim-detector-stage`). For ``bright_dark_pairs`` the frame's expected
  count is that rate times the integration time. A radiation hit also lands while
  the frame waits for readout, and the entry's ``environment_factor`` scales the
  radiation environment, so ``radiation_transients`` expects
  ``expected_events_per_sec * environment_factor`` times the integration time plus
  ``readout_dwell_sec``. A non-positive exposure counts as zero seconds, so such
  a frame collects only the dwell's hits. The scene validator refuses a
  non-positive ``exposure_sec``, so only a direct caller of the detector stage
  can pass one.
* **Probability** modes are commanded, periodic, or frame-level (a frame edit, a
  cutout, the lossless compressor's cuts, downlink gaps, most detector effects).
  Their key is ``probability``, the per-frame probability in [0, 1] that the mode
  activates at all. A frame that ``downlink_gaps`` activates on loses at least one
  group of lines, and the mode's own parameters draw how many.
* **Density** mode ``hot_pixels`` takes ``pixel_fraction``, the fraction of
  detector pixels that are hot, in [0, 1].

``dead_pixels`` and ``dead_columns`` also accept ``count``, a fixed number of
dead pixels or columns in place of the Poisson draw. A static detector defect
has a definite count, so ``count`` is the usual choice there. The two keys are
mutually exclusive, and the validator refuses a map that sets both. The
sim editor keeps the two exclusive too: ``count`` carries a "set" box, setting
it removes ``expected_events``, and editing ``expected_events`` removes the
count.

The stage-activation rule reads the same for every key: a mode is a no-op when
its activation key is 0, or its ``count`` where given is 0. The keys default to
0, so listing a mode without its activation key, or its ``count`` where given, doesn't
plant anything. Under the ``detector_artifacts`` group, a mode the camera's entry turns
on takes its activation key from the entry instead, unless the scene sets it.

A mode's map accepts only that mode's parameters, so an unknown key in it fails
validation. The sweep harness validates each step as a whole scene, so a sweep
path stepping a value out of its range, or adding an unknown key to a block the
validator checks key by key (every artifact mode's map does), fails when the
sweep is built.

.. _sim-telemetry-modes:

Telemetry-stage modes
---------------------

Applied at the detector grid after readout, in the physical order of
transmission (see :data:`~spindoctor.sim.artifact_modes.TELEMETRY_MODE_ORDER`).
Loss modes write the instrument's missing-data marker, its ``noise.marker_value``:
0 on every shipped instrument. Garble and spikes write *wrong*
values instead. In the Availability column, ``vgiss_*`` stands for the four Voyager
entries.

.. list-table::
   :header-rows: 1
   :widths: 18 44 20 18

   * - Mode
     - Shape
     - Availability
     - Activation key
   * - ``missing_lines``
     - whole lines zeroed to the marker (a contiguous run or scattered)
     - all
     - ``expected_events``
   * - ``partial_lines``
     - a line truncated from a column to its end, or a middle segment lost
     - nac, wac, vgiss_*
     - ``expected_events``
   * - ``alternating_lines``
     - every Nth line dropped, or (``mode: keep``) only every Nth line kept, the
       vertical decimation of a telemetry format that sends a subset of lines
       (see :doc:`instruments/galileo_ssi`)
     - nac, wac, gossi
     - ``probability``
   * - ``compression_truncated_lines``
     - the second line of each line pair that does not fit the lossless
       compressor's budget loses its end, in whole coded blocks
     - per camera; see :doc:`instruments/cassini_iss`
     - ``probability``
   * - ``edited_frame``
     - only a centered column band of the camera's default width, or the top or
       bottom half of the frame, kept
     - gossi, vgiss_*
     - ``probability``
   * - ``truncated_frame``
     - a clean full-width band of lines (a quarter frame by default) cut from
       the top or bottom
     - nac, wac, gossi
     - ``probability``
   * - ``missing_blocks``
     - compression-block-aligned bands zeroed
     - nac, wac, gossi
     - ``expected_events``
   * - ``downlink_gaps``
     - clustered groups of whole lines of varying size, starting on any line, and
       the ends of the lines above and below a group
     - per camera; see :doc:`instruments/cassini_iss`
     - ``probability``
   * - ``line_garble``
     - a line's tail replaced with random DN, not the marker
     - gossi, vgiss_*
     - ``expected_events``
   * - ``pixel_spikes``
     - isolated pixels flipped to a wrong DN (a bit-flip or a uniform draw)
     - vgiss_*
     - ``expected_events``
   * - ``dead_pixels``
     - singleton pixels held at a low response
     - all CCD
     - ``expected_events``
   * - ``dead_columns``
     - whole columns held at a low response
     - all CCD
     - ``expected_events``
   * - ``embedded_header``
     - the start of row 0 overwritten with binary housekeeping, a header the
       camera embeds in every image (see :doc:`instruments/newhorizons_lorri`)
     - lorri
     - ``probability``
   * - ``truth_window``
     - a losslessly-clean carve-out the other losses must spare
     - gossi
     - ``probability``
   * - ``cutout_window``
     - only a commanded rectangle survives; the border is blanked
     - gossi, lorri
     - ``probability``
   * - ``compression_dct``
     - lossy DCT block quantization on the transmitted signal, before loss
     - all CCD
     - ``probability``
   * - ``reseau_scars``
     - reseau-removal smudges at the camera's reseau marks (archive processing)
     - vgiss_*
     - ``probability``
   * - ``despike``
     - pixels sharply brighter than both line neighbors replaced by their mean
       (archive processing)
     - vgiss_*
     - ``probability``

The telemetry stage applies its modes in one loop, in the order of their slots
(:data:`~spindoctor.sim.artifact_modes.TELEMETRY_MODE_ORDER`). Every telemetry
applier takes the frame, the mode's resolved configuration, the mode's own random
stream, and the stage's shared context
(:class:`~spindoctor.sim.render.telemetry.loss.TelemetryContext`), and the stage
finds each mode's applier in
:data:`~spindoctor.sim.render.telemetry.stage.TELEMETRY_APPLIERS`. The commanded
``truth_window`` holds the first slot: it sets the context's protected rectangle,
which compression and the block and line losses leave clean. Lossy compression comes
next (a codec compresses, then packets drop), then the structured losses, then the
archive-processing scars, applied after the losses: the marks a ground
pipeline leaves when it removes reseau marks and replaces spikes (see
:doc:`instruments/voyager_iss`). On a frame drawn on the camera's raw grid, these two
modes run first, on the raw grid, where the archive applies them. The stage then
resamples the frame to the product grid and runs the losses. On the raw grid the scars
sit at the raw columns of the positions table set by the scene. The resample leaves the
product's border at the missing-data marker. Line garble and pixel spikes write only to
covered pixels, so their truth records list only the pixels changed by them.

Two loss modes draw the forms that a camera's real frames show. One computes its
loss from the frame's content, and the other draws it from distributions measured on
real frames, which the camera's entry gives as shape defaults.

``compression_truncated_lines`` cuts the lines a lossless compressor cannot fit.
The compressor codes the differences between neighboring samples of a line in
blocks of ``block_samples``. Each block takes whichever of its code options spends
the fewest bits: option ``k``, from 0 to ``max_split``, sends the low ``k`` bits of
each difference as they are and the rest in unary, and ``id_bits`` name the option.
A pair of lines may use ``word_bits`` bits for each sample of one line. The
compressor codes the pair's first line, then the second line's blocks in order
while they still fit, and the second line loses the rest. If the first line alone
does not fit, it keeps the blocks that do, and the second line is lost whole. A
smooth frame loses nothing. Noise and fine detail cut the pairs they cross, so the
cut lines start and stop where such content does, and neighboring cut lines lose
nearly the same share. The mode codes the DN the camera sent, after the detector
stage and before every downlink loss. On a calibrated frame it codes the DN that
the calibration maps back to. The scene validator refuses the mode on a frame that
quantizes to 8 bits, because the budget for 8-bit frames was never measured. No
camera turns the mode on under the ``detector_artifacts`` group; a scene turns it on
itself.
The coder lives in :mod:`spindoctor.sim.render.telemetry.lossless`.

``downlink_gaps`` draws the groups of whole lines that a frame loses when packets
are lost on the way to the ground. A frame that the mode activates on loses one
group plus a negative-binomial number more. ``mean_groups`` is the mean number of
groups in all. The extra groups' variance is their mean plus ``dispersion`` times
its square, and a dispersion of 0 draws them Poisson. Each group's size is drawn
from ``size_percentiles``, a percentile table in lines, and rounds to a whole
number of lines, at least one. A percentile table gives a distribution by its
values at the 0th, 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th, and 100th
percentiles, in rising order
(:data:`~spindoctor.sim.artifact_modes.params.PERCENTILE_POINTS`); a size table is
interpolated in the logarithm, so its top decile does not crowd toward the
largest size. A binned frame draws its sizes from ``summed_size_percentiles``
when the map sets it, and from ``size_percentiles`` otherwise.

The groups form clusters. The first group starts a cluster, and each later group
starts a new one with ``cluster_probability``. Otherwise it joins the cluster
before it, after a gap of kept lines drawn from ``gap_percentiles``, which is
interpolated in the logarithm too and rounds to at least one line. The clusters
then fall in a random order at uniform positions down the frame, with at least one
kept line between two clusters and between a cluster and the frame's first or last
line. So no two groups touch, none reaches the edge of the frame, and the frame
shows as many groups as it drew. When the clusters do not fit, the frame draws
the sizes and gaps again, a few times, and then loses one group fewer. With a
``cluster_probability`` of 1, the default, every group falls on its own. With
adversarial placement each cluster starts on a feature row instead, and clusters
that overlap merge in the frame and stay separate in the truth record. Each
cluster must still fit between the frame's first and last lines, and a draw
with a longer cluster counts as one that does not fit.

With ``head_probability`` the line just above a group loses its end, and with
``tail_probability`` the line just below does. Such a line keeps a whole number of
``step_samples`` from its start, at least one step and all but one at most, its
kept share drawn from ``head_kept_percentiles`` or ``tail_kept_percentiles``. A
single kept line between two groups is the line below one and the line above the
other, and it loses its end when either draw says it does. A frame whose lines
are no wider than one step keeps the lines beside its groups whole, since such a
line cannot keep a step and lose the rest.

.. _sim-detector-modes:

Detector-stage modes
--------------------

Applied inside the detector electron chain, each at the physically right point (the
readout dark with the dark current, banding in electrons pre-DN, fixed-pattern
PRNU multiplicative pre-Poisson, serial tail as a post-gain DN undershoot). Each
chain lists its points, such as the collected light, the charge before shot noise,
and the digitized DN, with the appliers of the modes that act at each. At each point
the chain applies its active modes in slot order
(:data:`~spindoctor.sim.artifact_modes.DETECTOR_MODE_ORDER`), each through its
applier, which takes the plane, the mode's resolved configuration, the mode's own
random stream, and the chain's shared context
(:class:`~spindoctor.sim.render.detector.chain.DetectorContext`). A mode whose
effect is a setting of a later step, such as ``bloom``'s length for the full-well
cap, writes it to the context.

Each mode renders only in the chains that have a stage for it, which its
registry entry lists as
:attr:`~spindoctor.sim.artifact_modes.params.ArtifactMode.detector_models`.
``hot_pixels``, ``bloom``, ``radiation_transients``, ``bright_dark_pairs``,
``frame_transfer_smear``, ``serial_tail``, and ``fixed_pattern`` act in the CCD
electron chain alone; ``beam_bend`` and ``residual_image`` act in the vidicon DN
chain alone; the rest act in both. An instrument entry may not offer, give shape
defaults to, or turn on a mode its detector model never renders. If a scene
asks for a mode that its detector model never renders, scene validation refuses
it. The scene's detector model is its own ``detector.detector_model``, else its
camera's default in the scene's readout mode. Validation also refuses
the ``detector_artifacts`` group in a scene if the camera's ``instrument_defaults``
map turns on a mode that the scene's detector model never renders. In the Availability
column, ``vgiss_*`` stands for the four Voyager entries.

.. list-table::
   :header-rows: 1
   :widths: 18 44 20 18

   * - Mode
     - Shape
     - Availability
     - Activation key
   * - ``hot_pixels``
     - a fixed spatial population of high-dark-current pixels and their warm streaks
     - nac, wac, gossi
     - ``pixel_fraction``
   * - ``banding``
     - readout interference: bands along the rows, the columns, or both, and an
       amplifier's ringing from the first column
     - all
     - ``probability``
   * - ``bias_structure``
     - a bias pedestal with row and column gradients
     - all
     - ``probability``
   * - ``readout_dark``
     - dark charge that grows down the frame, as each line waits to be read
     - all
     - ``probability``
   * - ``shutter_shading``
     - a focal-plane shutter's line-dependent exposure
     - gossi, vgiss_*
     - ``probability``
   * - ``bloom``
     - electron-domain column bleed from saturated wells
     - nac, wac, gossi
     - ``probability``
   * - ``radiation_transients``
     - cosmic-ray hits during integration and readout dwell
     - all CCD
     - ``expected_events_per_sec``
   * - ``bright_dark_pairs``
     - anti-blooming-mode vertical bright / dark pixel pairs
     - nac, wac
     - ``expected_events_per_sec``
   * - ``frame_transfer_smear``
     - frame-transfer column smear
     - lorri
     - ``probability``
   * - ``serial_tail``
     - a post-saturation serial-register tail
     - lorri
     - ``probability``
   * - ``beam_bend``
     - a brightness-dependent vidicon limb bend
     - vgiss_*
     - ``probability``
   * - ``residual_image``
     - a prior-frame ghost from incomplete erasure
     - vgiss_*
     - ``probability``
   * - ``fixed_pattern``
     - a static PRNU / vignetting / stitch / jail-bar / dust composite
     - all CCD
     - ``probability``

Precedence
----------

A mode's parameters resolve one by one: the scene's value, then, under the
``detector_artifacts`` group, the value in the instrument entry's
``artifact_modes.instrument_defaults`` map for the mode, then the entry's shape
default, then the registry default
(:func:`~spindoctor.sim.instruments.resolvers.resolve_mode_with_catalog`). So a scene
that sets a mode with only its activation key inherits the instrument's cataloged
shape, and a scene under the group can change one parameter of a mode
the camera shows, or turn the mode off by setting its activation key to 0. The shape
defaults never hold an activation key or ``count``.

.. _sim-adversarial-placement:

Adversarial placement
---------------------

``artifacts: {adversarial: true}`` biases every enabled mode's stochastic
placement onto the navigation features -- a lost line crosses the disc, a dead
pixel lands on a star -- through the shared
:mod:`spindoctor.sim.render.feature_loci` helpers; placement is uniform when the
switch is off or absent. Purely periodic or commanded shapes (``alternating_lines``,
the frame-level edits) ignore the switch: their geometry is fixed once active. So
does ``compression_truncated_lines``, whose cuts follow the frame's content.
The switch is one scene-level flag, and it applies to every mode the scene sets
itself. A mode that only the ``detector_artifacts`` group turns on keeps the camera's own
placement. A raw Cassini camera's hot pixels therefore stay on the detector's fixed map
in an adversarial scene, where every frame of the camera shows them. A scene that wants
hot pixels on the features sets ``hot_pixels: {pixel_fraction: ...}`` itself.

The per-pixel modes (``pixel_spikes`` and ``dead_pixels``) draw distinct pixels,
uniform or adversarial. An adversarial draw weights each pixel by the number of
feature pixels within 3 px of it. Those are the odds of picking a feature pixel,
then jittering it, and the draw is without replacement. The neighborhood can be small, such as a
lone star's 49 pixels, and a draw asking for more pixels than it holds plants each
of them once. The truth record then lists that smaller set, and
``planted_artifact_counts``, in the test helper described below, counts it.

.. _sim-artifact-truth:

Truth bookkeeping and the planted-versus-measured match
-------------------------------------------------------

Each applied mode records its realized geometry -- which lines, blocks, or pixels
it touched -- into ``frame.truth['artifacts'][<mode>]``, so a later measurement
can compare *planted* against *measured*. The counting lives in the test helpers,
in ``tests/spindoctor/sim/artifact_counts.py``, which carries both sides.
``planted_artifact_counts`` reads the truth records into a realized event count
per mode (exact by construction). The ``measured_*`` estimators recover the same
counts from the DN image alone, the way a detector run against a real archive
frame would. The image estimators key on the marker, so each is exact for its
marker-based structural mode (``missing_lines``, ``partial_lines``,
``missing_blocks``, or ``dead_pixels``) when that mode is the only one planting
the marker, on a frame whose scene floor sits above the marker. When two of these
modes overlap, one mode's pixels can be counted under another: every row of a
missing block also reads as a missing line, and a dead pixel inside a lost line
is not counted. Modes that plant wrong values rather than the marker -- garble, spikes,
and the detector-electronics modes -- are not recoverable pixel-by-pixel from a
single frame (distinguishing them from scene structure needs multi-frame or noise
statistics), so for those the truth side is authoritative.

The artifact-sweep scene class
------------------------------

The ``artifact_sweep`` scene class (``tests/integration/sim_scenes/artifact_sweep/``)
pins the survivable end of the artifact axis: a disc scene and a star-field scene,
each under a modest structured loss (a few missing lines plus a few truncated
lines per frame), in a uniform-placement and an adversarial-placement variant.
Each scene is a stress test: its loss pattern is chosen to probe the navigator and
does not describe how real frames lose lines. The navigator must still reach success
and recover the planted offset within tolerance, which marks a level of loss that
navigation survives. The companion
``artifact_missing_lines`` sweep (``tests/integration/sim_sweeps/``) drives the
other end: it raises the missing-line ``expected_events`` from a clean frame past
the navigability cliff and records the curve of navigation quality against the
number of lost lines.

.. _sim-star-confounder:

Star confounders and the breakdown curve
----------------------------------------

The ``star_confounder`` scene class (``tests/integration/sim_scenes/star_confounder/``)
is the star-field analog of the artifact sweep's survivable end: one, two, or
three navigable stars planted in a field of non-navigable confounders (the
1/2/3-star lock regimes), plus a saturated-star and a double-star scene. The
navigator must recover the planted offset within a tolerance wide enough to
absorb any centroid bias the confounders and planted catalog error induce. The
confounders are ``navigable: false`` catalog stars and the raised-brightness
``sky_counts`` field: both render, neither reaches the navigator, so the star
technique has to lock on the true subset while comparable-brightness clutter
crowds its search window.

Two scenes plant a moon the navigator is not told about. In
``unresolved_moon_in_star_field`` a moon 0.8 px across, drawn as a point source a
little brighter than the faintest of four catalog stars and 5.7 px from it, looks like
an uncataloged star; every star technique keeps to the catalog stars over all 24 draws,
and the fused error stays under 0.01 px. In ``unknown_moon_beside_body``
(``multi_body_geometry``) a bright moon 14 px across sits 13 px past the limb of a
predicted moon; the disc correlation, the limb fit, and the blob each give the same
answer with the unknown moon removed, and the fused error is the Lambert template's
pull toward the Sun, held to a band.

The companion ``star_confounder_density`` sweep (``tests/integration/sim_sweeps/``)
drives the breakdown: it walks the confounder field's ``density_factor`` from a
clean frame up past the cliff on the one-star lock geometry, so the recovery goes
from a confident sub-pixel lock to a failed / low-confidence result. The measured
transition point is the deliverable -- as comparable-brightness confounders crowd
the window the brightness-uniqueness gate trips and the technique returns
spurious, never a confident wrong offset. The sweep's ``ensemble_seeds`` mode
replicates each density across several seeds (the geometry fixed, the confounder
field redrawn per seed), so each sweep point is a small *population* rather than a
single realization. Near the cliff the population splits between recovery and
failure -- exactly the raw material an estimator-validation study needs, and the
reason the mode exists.

.. _sim-expected:

The expected-outcome block
--------------------------

A scene may carry a scene-level ``expected`` block declaring the outcome the
navigator should produce: a ``status`` (``success`` / ``failed`` /
``conflicted``; required unless the block sets ``max_success_error_px``), an optional ``confidence_tier`` (one of the five navigation ranks;
leave it out to assert the status only), an optional ``status_reason`` token, and an
optional ``known_offset_error_px`` / ``known_offset_error_tol_px`` pair (the
known-error check, below). It is
a **test-only** key -- read by the assertion machinery in
``tests/integration/sim_expected.py``, fed to neither the renderer nor the
navigator, and stripped from ``nav_params`` by the information boundary along
with the truth keys. The block is modeled on the image-library sidecar's
expected-outcome taxonomy (the same status / tier / reason cross-field rules: a
``failed`` or ``conflicted`` status pins the matching tier) but is validated
independently -- a sim scene is not a sidecar. Its type is
:class:`~spindoctor.sim.scene.truth.Expected`, which carries those rules, and the
:doc:`dev_guide_simulator_scene_schema` page lists its keys.

A scene whose measured quantity sits on a cutoff sets ``max_success_error_px`` in place
of a status. A confidence just above the high tier's floor, or a fit that conflicts on some noise
draws and succeeds on the rest, changes its status or tier whenever unrelated work
moves the quantity, although the navigator's accuracy is unchanged. Such a
scene holds the property that matters instead: a failed, conflicted, or lower-tier
result passes, and a success must lie within ``max_success_error_px`` of the planted
offset. The optional ``accurate_from_tier`` gives the lowest tier whose success is held
to that limit, and a block that sets the limit cannot also set a status, a tier, a
status reason, or the known-error check. The scene's regression baseline follows the
same rule: its status, tier, and confidence are not compared, and its offsets are
compared only when the fresh status and tier both equal the baseline's, so a different
outcome is covered by the accuracy limit alone. Each marked scene's comment states the
threshold it sits on, and a scene whose purpose is a specific outcome keeps its pin.

The ``expected_fail`` scene class (``tests/integration/sim_scenes/expected_fail/``)
is why the block exists. When a scene scatters every star off its catalog
position, or drowns a lone star in an overwhelming confounder field, the
*correct* navigation outcome is a failed or low-confidence result -- never a
confident wrong offset. Each such scene carries an ``expected`` block, and the
machinery turns "must not be confidently wrong here" into a passing assertion.

**The known-error check.** A small second family inverts the reading. In these scenes
the measured behavior *is* a wrong offset, for a reason that is understood but
not yet fixed. There are 25. In 13 of them an ellipsoid body shades with the
default lunar-Lambert law, or with Saturn's measured Minnaert law in
``banded_planet_transit``, and the navigator's Lambert template pulls the answer
toward the Sun (see :ref:`sim-photometric-laws`): ``disc_subpixel_offset``,
``low_phase_limb_misconverge``, ``banded_planet_transit``, ``disc_structured_loss``
and its adversarial twin, ``two_moons``, the full-frame discs
``coiss_calib_nac_disc``, ``coiss_wac_disc``, ``gossi_disc``, and
``vgiss_1_nac_disc``, and the damaged moons ``coiss_nac_lossy_moon``,
``gossi_ict_moon``, and ``nhlorri_moon_raw``. These land 0.11 to 0.84 px off. The
other twelve:

- ``orbit_error_ringlet`` plants a radial catalog error. The declared-sigma
  covariance channel demotes its tier, but the bias survives: the frame is a
  low-confidence success 3.09 to 3.12 px off, 1.7 to 2.1 times its reported sigma.
- In ``relief_psf_stray_light``, the disc correlation lands on the maximum of its
  high-pass surface, 0.99 to 1.00 px off, pulled by the relief that the smooth
  template lacks and by the same template bias.
- In ``titan_haze_limb``, the disc correlation reads the edge of a haze the
  navigator does not model as the limb and carries a medium-confidence success
  7.0 to 7.4 px wrong.
- In ``mutual_grazing`` and ``mutual_half``, the disc correlation lands on the
  maximum of its high-pass surface, pulled by the template bias.
- In ``mutual_deep``, the far body's crescent and the template bias pull the disc
  correlation.
- In ``keeler_gap_unlit_ansa``, the edge fit lands 1.59 to 1.62 px off along curved edges that
  bend 24 px across the frame.
- In ``a_ring_edge_f_ring``, the edge fit lands 0.598 to 0.607 px off along arcs that bow
  100 px across the frame, at 16.4 to 16.6 times its reported sigma. The unfit camera
  twist slides the edges along themselves, and removing it leaves the fit 0.82 px off.
- In ``b_ring_saturated_plateau``, the saturated edge reads farther out than the
  same edge unsaturated, and the twist slides the edges along themselves.
- In ``roll_blob_only``, the moon is of the highly irregular shape class and resolved, so
  the production body model withholds its limb, terminator, and disc and emits the blob
  alone. Its limb uncertainty of 8.16 px would also exceed the 3 px that the emission rule
  allows. No technique fits the roll. The fused answer is the blob's, stated
  with the roll left at 0, and it lands 7.09 to 7.10 px off as a low-confidence success
  that is 1.49 times its reported sigma.
- In ``roll_disc``, the limb fit reports a roll 0.47 to 0.50 degrees short of the planted
  one, with a sigma of 1.8 degrees. The disc correlation and the blob fit do not report
  an angle, so their shifts are stated with that short roll, and the fused answer lands
  2.33 to 2.51 px off as a medium-confidence success, 2.46 to 2.65 times its reported
  sigma.
- In ``roll_limb_terminator``, the elongated moon's limb uncertainty is 5.0 px, so its limb
  is withheld, and the limb fit runs on the crescent of the large moon instead. Both
  moons are lit by the scene's one Sun, at 90 degrees illumination and 90 degrees phase.
  The frame is a low-confidence success on all 24 draws, with a confidence of 0.58. The
  limb fit, which carries the fused answer, lands 11.57 to 11.71 px off with a roll near
  0. The blob lands 12.20 to 12.25 px off, and the terminator fit is flagged spurious on
  every draw and lands 2.9 to 63.9 px off.

Pinning bare ``status: success`` on such a scene would quietly freeze the wrong
answer as correct behavior. So the scene also declares the known error in one of two
forms. The first is the ``known_offset_error_px`` and ``known_offset_error_tol_px``
pair of the ``expected`` block. It sets a band around the fused error. The second is
a ``known_error`` band in the ``fused`` entry under ``expected.techniques``, as
``keeler_gap_unlit_ansa`` does. Either band covers the error measured over the 24 draws
of the truth checks: the scene's own draw and 23 more. On ``textured_moon_offset`` and
``relief_psf_stray_light`` the 23 are all noise draws. Each end of the band sits outside
the measured range by a margin of 0.05 px or a fifth of the spread, whichever is
larger. On ``orbit_error_ringlet`` the scene's ``known_offset_error_px`` and
``known_offset_error_tol_px`` hold that band. The assertion fails in *both* directions. A
regression that worsens the error fails. A genuine fix that shrinks the error
also fails loudly, which prompts a deliberate re-measurement of the known error,
or retirement of the check, instead of a silent behavior change. The success the
check holds marks a known hazard. The scene comments and the campaign record
carry the analysis, and the ensemble chapter
(:doc:`dev_guide_orchestrator_ensemble`) describes the failure family.

.. _sim-full-frame-cameras:

Full-frame camera scenes
------------------------

The ``full_frame_cameras`` scene class
(``tests/integration/sim_scenes/full_frame_cameras/``) holds realistic frames
from the cataloged cameras. Each scene renders at its camera's real frame size
with the camera's whole detector chain, and uses an exposure a real frame of
that kind uses. Each offset is as large as the camera's real pointing errors,
or larger where those are small, and the offsets point in different directions.
Each scene also plants
the camera's measured twist, or, where none is measured, a placeholder its
instrument chapter states, and leaves roll fitting off, as the cameras ship.
Together the scenes guard the renderer and the navigator, so a change that moves
a realistic frame's answer shows up.

Each scene that navigates has its fused answer held to a tolerance measured
over the 24 draws of the truth checks, like the other validation scenes. A scene the navigator fails is
an expected failure: its expected block holds the failure, so a fix fails the
scene until the block is retired. A scene whose answer depends on a navigator
weakness says so in its comments and in the bands of its ``expected`` block.

The instrument chapters list each camera's scenes, with their content, their
measured errors, and the failures they hold.

``test_sim_full_frame_cameras.py`` navigates each scene once per run. A star
field takes a few seconds to navigate. A frame with a disc takes up to a minute
on a quiet machine and about three times as long on a busy one, since the disc
correlation searches the camera's whole offset window.

.. _sim-mixed-defects:

Mixed-defect scenes
-------------------

Real frames rarely carry one defect at a time. A frame that lost part of its
downlink was often compressed too, and every raw frame carries its camera's whole
detector chain under whatever else went wrong. The ``mixed_defects`` scene class
(``tests/integration/sim_scenes/mixed_defects/``) holds full-size frames that
carry several defects at once: the camera's detector chain under
``instrument_defaults``, plus the artifact modes and optics effects that real
frames of that camera carry together. Each scene follows real frames, which its
comments cite with their exposures, compression, and lost lines, and says which
of its values are measured and which are illustrative. Each plants a pointing
error of the size real frames of its camera carry and the camera's measured
twist, with roll fitting off.

Each scene's fused answer is held to a tolerance measured over 24 draws, as for
the other validation scenes. The seed also places the lost lines and blocks, so
the draws that set ``random_seed`` cover 16 placements of the damage as well as
noise draws. Where
one technique fails on a scene, the scene says whether the failure is the
simulator's or the navigator's, from controls that each remove one defect. The
same controls show which defects move the answer at all. Some realistic defects do
not, and a scene that carries one says so: it shows that the navigator is
unaffected by that defect, which is all it can show about it. The instrument
chapters (:doc:`instruments/instruments`) describe each camera's scene and its
results.

``test_sim_mixed_defects.py`` navigates each scene once per run and takes about a
minute on one worker.

.. _sim-camera-roll:

Camera-roll scenes
------------------

A technique that fits a camera roll states its shift about the boresight, so two
techniques that see the same roll report the same shift. The ``camera_roll`` scene
class (``tests/integration/sim_scenes/camera_roll/``) checks that on full-size frames.
Each scene except ``roll_ring_edges`` plants a roll of 1.18 to 1.43 degrees in magnitude,
well inside the camera's limit. Each turns roll fitting on and puts its content about
300 px or more from the boresight, apart from the stars of ``roll_stars_blob``. At that
distance a roll of 1.3 degrees moves a feature by about 7 px, so a shift stated about
the wrong point misses by several pixels. Each scene feeds a different kind of
technique:

- ``roll_limb_terminator``: an elongated moon whose limb is too uncertain to emit, and a
  large moon that runs off the frame edge, whose lit crescent feeds ``BodyLimbNav`` and
  whose terminator feeds ``BodyTerminatorNav``, both lit by one Sun at 90 degrees
  phase.
- ``roll_ring_edges``: the A ring at 20 km/px, seen at a ring opening of 15 degrees, in
  a 1024 px frame centered on an ansa of the ring's middle radius. The ring center is
  6,000 px from the boresight. The ring's two edges cross the frame as nested hairpins,
  so the edge fit constrains both axes. It recovers the planted roll of -0.1 degrees only
  in part: over the 24 draws its roll lies 0.014 to 0.050 degrees from the planted one.
  The edge regime of the production ring model, described under :ref:`the ring catalog
  scenes <sim-ring-catalog-scenes>`, applies at 20 km/px.
- ``roll_disc``: an elongated moon at 30 degrees phase, built for
  ``BodyDiscCorrelateNav``. Its limb uncertainty is under the 3 px that the emission rule
  allows, so the production body model emits the limb and, beside it, the disc. The disc
  correlation does not measure the roll, and the limb fit does.
- ``roll_blob_only``: an elongated moon at 30 degrees phase whose shape class withholds
  its limb, terminator, and disc, so ``BodyBlobNav`` is the only technique that runs and
  none measures the roll. The navigator should report low confidence and an uncertainty
  that covers the error of the unmeasured roll.
- ``roll_sparse_stars``: five stars in one corner of the frame, which drive the
  two-star path of ``StarUniqueMatchNav`` and then ``StarRefineNav``.
- ``roll_stars_blob``: seven stars near the boresight, which measure the roll, and a
  small moon 320 px away, whose ``BodyBlobNav`` does not measure the roll. The navigator
  converts the blob's shift with the roll that the first pass agreed on.

Each technique's answer in the full run is checked against the planted offset: a
tolerance where the technique recovers it, and a known-error band where it misses for a
reason given in the scene's comments. ``test_sim_camera_roll.py`` navigates each scene
once per run.

.. _sim-floor:

The self-consistency floor
==========================

With no ``optics``, ``noise``, ``detector``, or ``artifacts`` block a scene
renders the *self-consistency floor*: the detector converts the composed signal
to DN and nothing else acts -- no PSF, no shot or read noise, no dark, hot
pixels, bloom, banding, bias structure, distortion, smear, ghosts, or stray
light. Each effect is off unless asked for, and a single-variable sweep relies
on every other block staying absent so it attributes error to the one effect it
varies. The floor's matching PSF configuration is ``optics: {psf:
{match_navigator: true}}``: the authored form is preserved through validation,
saving, and loading, and the renderer resolves it into the navigator's own
model -- a pure Gaussian at the emulated instrument's ``star_psf_sigma``, no
Moffat wing, no field variation -- when it builds the kernel. Because an active
whole-scene PSF is the *only* convolution a star receives (stars deposit as
point masses, never pre-spread-then-convolved), a floor scene's rendered star
sigma equals the navigator's configured sigma exactly and the only residual is
the one the scene plants elsewhere.

.. _dev_guide_simulator_limb_bias_harness:

Limb-bias harness
=================

The limb-bias harness (:mod:`tests.integration.limb_bias`, driven by
``python -m util.sim_reports.limb_bias_runner``) plants a sphere at a known sub-pixel
offset on a simulated frame, navigates it with the limb technique alone, and reports the
signed per-axis difference between the recovered and the planted offset. The prediction
comes from the production body model, which builds the outline from the body's published
geometry through oops and does not use the renderer's outline code, so a placement error in
the renderer shows up as a bias.

The harness requires the production body model. ``require_production_body_models`` raises
a ``ValueError`` for a scene whose observation does not build a body model, in both the
navigation measurement and the silhouette comparison. A bias reported by the harness
therefore comes from the production prediction.

The phase sweep covers 0 to 60 degrees and then 90, 120, and 135 degrees. The probe is a
160 px sphere lit from 25 degrees. The measured results are in
:ref:`simulator_report_limb_bias`.

The test ``test_limb_bias_at_high_phase_stays_in_its_measured_band`` holds the signed
error of the scene's own noise-free draw to a band around each measured range, with a
margin of the larger of 0.05 px and a fifth of the spread. The test
``test_limb_bias_at_90_degrees_depends_on_the_planted_offset`` applies the same rule to
three other planted offsets at 90 degrees.

Model-mismatch sweeps
=====================

The single-variable sweep harness (:mod:`tests.integration.sim_sweep`; specs
under ``tests/integration/sim_sweeps/``, run by
``python -m util.sim_reports.sim_sweep_runner``) takes one catalog scene, walks
a single parameter across a list of values, navigates each step, and records the
recovered-offset error, confidence, status, and primary technique per step. A
sweep may set ``ensemble_seeds: N`` to replicate every point across N seeds (the
geometry fixed, the noise and confounders redrawn) so a point becomes a
population rather than a single realization.

``test_sim_sweeps`` holds each check to one of two kinds of bound. A check that holds on
every noise draw is a single-draw tripwire on the scene's own draw, and its docstring
records the spread measured over other draws. A check whose outcome moves with the noise
is asserted on a population: the sweep runs on the scene's own draw and on four more,
each with ``noise_seed`` set, so only the detector noise changes between them. Each
population bound was measured over 25 draws and holds for every choice of 5 of them.
The population of irregular shapes is asserted the same way, in
``test_sim_irregularity_population``.

The raw offset sweeps (the fine and wide sweep of each technique) are measured on 24
draws: the scene's own draw, ``random_seed`` at 101, 202, ..., 1515, and ``noise_seed`` at
2101, 2202, ..., 2808. These are the draws of the truth checks in
``tests/integration/sim_truth.py``, held in ``SWEEP_DRAWS`` of the sweep harness. The
``noise_seed`` range does not overlap the ``random_seed`` values. Each draw is a
distinct frame. ``python -m util.sim_reports.sim_sweep_runner --draws RECORD`` navigates
every raw offset sweep on every draw and writes the error at each step. A measurement of
all 24 draws navigates about 5,000 frames. It is run on demand and not by the test
suite.

``python -m util.sim_reports.sweep_accuracy RECORD`` reads that record and takes two
statistics for each sweep and draw: the median and the largest error over the steps on
which the technique gave an offset. A step without an offset is counted. The script
prints the committed draw's error, the range of each statistic over the draws, and the
limit each statistic would be held to. The margin outside the measured range is the
larger of a floor and a fifth of the largest value, or for a band a fifth of the spread.
The floor and the choice between an upper limit and a band are arguments the script
requires. A sweep spec may hold an ``expected:`` block with the ``median`` and ``worst``
bounds and the ``missing_offsets`` count. Each bound lists the committed-draw value, the
smallest and largest values over the draws, the spread, the margin, ``high``, and for a
band ``low``. The loader refuses an unknown or missing key and a limit that lies inside
the measured range.

A *model-mismatch* sweep uses this harness to characterize one render-vs-navigate
disagreement. Each starts from a
**self-consistency floor** -- the value at which
the rendered image equals the navigator's own model, so the floor point measures
reproducibility, not accuracy -- and walks the mismatch up; the
recovery-error-vs-mismatch curve is the product. The floor is equality with the
navigator's configuration (for the PSF axis, a pure Gaussian at the instrument's
``star_psf_sigma`` with the wing weight at zero; for the photometric axis,
Minnaert ``k = 1``, which is exactly Lambert; for the ephemeris and smear axes, a
zero planted error). The base bodies of the PSF and ephemeris sweeps state
the Lambert law, the navigator's own, so their floors carry no photometric
mismatch. So do the base bodies of the noise, exposure, phase, range, offset, and
missing-line sweeps, ``regular_sphere_base``, ``regular_sphere_calib_base``,
``regular_sphere_calib_dim_base``, and ``small_sphere_base``, so that each of those
sweeps varies only its own setting.
The mismatch parameter is a render-side truth key the boundary filter strips, so
the navigator keeps its default belief while the render departs from it. The
sweeps and their floors:

- ``psf_limb_mismatch`` -- rendered PSF sigma broadened above the navigator's
  Gaussian; the softened limb edge biases the distance-transform fit, which stays
  within 0.7 px through a 3 px sigma and fails on most draws at 4 px.
- ``jitter_limb_mismatch`` -- a Gaussian pointing track along v, walked from 0 to 3 px
  rms, on the navigator-matched PSF; the limb softens only where its normal has a
  component along the track, and the limb error rises from 0.30 to 0.52 px with every
  step still a success. The track amplitudes are a characterization range: no published
  figure for Cassini ISS pointing stability during an exposure was used.
- ``jitter_star_steps`` -- two equally dwelled pointing positions, the second displaced
  along u by 0 to 4 px; the stars are drawn spread over the track and centered half the
  separation away, so the recovered error is half the separation (0.25, 0.50, and 1.00 px
  at 0.5, 1, and 2 px) and the 4 px step fails.
- ``photometric_minnaert_mismatch`` -- Minnaert ``k`` walked below 1; the
  limb-brightened disc departs from the Lambert template.
- ``spk_parallax_error`` -- a spacecraft-position error parallax-shifts the body
  while the navigator predicts the catalog geometry; the recovery absorbs the
  shift almost one-for-one.
- ``differential_smear`` -- a per-object-class motion vector trails the stars
  while the navigator predicts point sources.
- ``ring_orbit_error`` -- a navigable ringlet's rendered orbit displaced radially
  off the catalog orbit.

The remaining Section 8 axes are covered by pre-existing sweeps
(``noise_read_noise`` and its calibrated twin ``noise_read_noise_calib``, the
calibrated exposure walk ``noise_exposure_calib``, which has no raw twin,
``artifact_missing_lines``, ``star_confounder_density``, ``star_catalog_scatter``, and
the per-technique ``*_offset_fine`` / ``*_offset_wide`` body-ephemeris sweeps) or
by scene classes where a single-parameter sweep is not the right shape (the
``ring_system`` clutter scenes and the ``mutual_event`` occluded-limb scenes).
:mod:`util.sim_reports.sim_sweep_plots` renders the mismatch curves into
``docs/simulator_report/_figures/mismatch_axes.png``, one panel per axis with the
floor point drawn distinctly.

.. _sim-body-renderer:

The body renderer
=================

A body is drawn by one of two renderers chosen by ``shape_model``: the
ellipsoid renderer (``bodies/ellipsoid.py``) and the polyhedral-mesh renderer
(``bodies/mesh.py``), both sharing the axis convention below. The ellipsoid
renderer draws every ellipsoid body, whatever its settings: a smooth disc, a
limb-relief field, any photometric law, an opposition surge, craters, surface
textures, and transits. All of those ingredients are truth keys: the
production body model predicts an ellipsoid body as a Lambert disc, so every one
plants a known model error the technique must survive. The default lunar-Lambert
law is one of them below about 104 degrees phase, where it is not yet Lambert. The
navigator predicts a
mesh body as the ellipsoid of its semi-axes, oriented by the mesh's pose, because the
mesh and its relief are truth keys while the pose is an idealized key. A mesh body's
shape, limb relief, ``shading``, and ``pose_scatter`` are among the errors it plants.

**The modules.** :func:`~spindoctor.sim.render.bodies.render.render_single_body` reads
``shape_model`` and sends the body to the mesh renderer or down the ellipsoid path,
which builds the ellipsoid renderer's spec and draws the body through a shape cache.
The ellipsoid renderer carves its craters with
:mod:`~spindoctor.sim.render.bodies.craters`. Both paths end in
:func:`~spindoctor.sim.render.bodies.placement.place_single_body`, which moves the
drawing into the frame (see :ref:`placing a body <sim-body-placement>`), and
:func:`~spindoctor.sim.render.bodies.placement.composite_body` puts it over the image. The
imports run one way. The dispatcher imports both renderers and the placement, the
ellipsoid renderer imports the crater carving, and the mesh renderer imports the
placement. No body module imports the dispatcher.

**The typed body.** The scene radiance stage reads each ``bodies`` entry as the typed
body, :class:`~spindoctor.sim.scene.truth_body.Body`, which the scene parse built. Under a
planted roll the stage first turns the body about its own center
(:func:`~spindoctor.sim.render.roll.roll_body`; see
:ref:`the planted roll <sim-planted-roll>`), and it hands the roll to the body renderer,
which turns the crater layout by it. A body that takes Titan's haze by name gets the
haze in the column's keys
(:func:`~spindoctor.sim.render.bodies.titan_haze.resolve_model_atmosphere`). The stage
then fills in the body's name and range when the entry leaves them out, shifts each
center by the ephemeris parallax, turns it about the frame center by the roll, and
scales the centers and axes to the render grid. The body renderer adds the planted
offset, turned by the roll, when it draws the body, which makes the roll a turn about
the boresight. A key the entry leaves out is None in the typed body, and the renderer
reads it with the default its declaration gives; those defaults are constants of
:mod:`spindoctor.sim.scene.truth_body` that the renderer imports. Two blocks become
render specs only once the render is known, because the ``atmosphere`` block's pixel
lengths scale with the oversampling factor and the ``albedo_texture`` noise draws its
seed from the body's identity. The renderer builds them with
:func:`~spindoctor.sim.render.bodies.atmosphere.atmosphere_spec_from_block` and
:func:`~spindoctor.sim.render.bodies.texture.albedo_spec_from_block`.

The stage also writes each body's entry in the render truth. The entry starts as a
copy of the scene entry. Under a planted roll the entry is the turned one, and the
angles the roll turns (``rotation_z`` or ``pose_euler_deg``, and the light's
``illumination_angle`` from the Sun) are always present: one left out of the scene
carries its default turned by the roll. The light's ``phase_angle`` from the Sun is also
always present, and the roll leaves it unchanged. The stage then puts in the render-grid centers
and axes, fills in the name and range when the scene leaves them out, and, for a mesh
body, adds the pose scatter it drew.

.. _sim-body-placement:

**Placing a body.** Each body is drawn once, centered on the frame, and the drawing
is cached on every parameter except position. The renderer then moves the drawing to
the body's scene position plus the planted offset by linear interpolation
(:mod:`~spindoctor.sim.render.bodies.translate`). An offset sweep therefore draws each body
once and only moves it at each step. At catalog size a new drawing costs 0.03 to
0.12 s. At 1024 x 1024 it costs 1.3 to 4.6 s, against 0.02 to 1.9 s to move a cached
one.

**Bodies too large for the frame.** A frame-sized drawing of a body centered on the
frame holds only the part of the body that falls inside the frame. When the move then
shifts a large body off center, part of what should come into view was never drawn: the
body comes out cut off at a straight line, or vanishes if it is far enough off center.
So the renderer first asks whether the body fits. A body fits when everything it can
spread over, its outline (foreshortened by any sub-observer latitude), the lift of its
limb relief, and its halo, stays at least one pixel inside the frame when the body is at
the frame center. The pixel of clearance is there because the move reads nothing past
the drawing, so a body touching its outermost pixels would lose part of their light.

A body that fits is drawn on the frame, as described above. A body that does not fit
is drawn on a larger canvas
(:func:`~spindoctor.sim.render.bodies.placement.body_canvas`): the frame's pixel grid
continued past its edges, but only as far as the move needs to fill the frame from
this body's position, plus 8 detector pixels so the spline that interpolates the
relief tilt never ends inside the frame. The canvas is bounded by the frame, never by
the body, so a body thousands of pixels across costs about as much as one that fills
the frame. Either way, the body is drawn at the frame center and then moved. When the
frame carries a margin for the optics stage (see :ref:`sim-frame-margin`), the move
fills the margin too, and a body that does not fit has its canvas widened by the
margin. The frame alone decides whether a body fits and where its craters go, so the
margin changes no pixel of the frame.

The result matches what the same part of a frame large enough to hold the whole body
would show, to rounding, for smooth ellipsoids, mesh bodies, and halos. The mesh
renderer measures each face and each pixel center from the pixel corner at the
body's center, or just before it, so the size of the canvas cannot change which
pixels a face covers. There are two small exceptions. A body with limb relief at an
oversampling factor above 1 differs by about 1e-6 of full brightness, from the ends
of the spline. A cratered body
has its craters laid out on a grid that holds the whole body, so they stay in the
same places on its surface whichever part of it is drawn; a larger frame would lay
them out differently.

The canvas depends on where the body lands, so a body this large is drawn again at
every step of an offset sweep, where a body that fits is drawn once. Only the last
such drawing is kept.
That is enough for a scene with one large body, which a scene that smears each layer
apart draws twice per render, and it keeps a sweep to one drawing in memory. A scene
with two such bodies draws each of them twice. For a body of radius 5000 pixels with
relief, craters, and a halo, a drawing takes 1.4 to 1.8 s, against 1.1 s for a
frame-filling body drawn on the frame, on a 256 x 256 frame at oversampling 4, and 12
to 15 s against 12 s on a 1024 x 1024 frame at oversampling 1.

A move by a fraction ``f`` of a pixel blends two copies of the drawing: one at the
whole-pixel position, weighted ``1 - f``, and one a pixel farther, weighted ``f``.
The body's total brightness, its centroid, and the midpoint of its limb come out
exact. The limb, though, is softer than it would be if the body were drawn at that
position: the blend adds a variance of ``f(1 - f)`` square pixels, up to 0.25 at half
a pixel. A scene with a PSF is drawn on a grid 4 times finer and then blurred, so
there the softening is negligible. A scene without a PSF is drawn on the detector
grid, and the softening reaches the image.

Navigation barely notices it. On a 220 x 220 limb scene and a disc scene, both
without a PSF, planted offsets were stepped by 0.1 px across a whole pixel, with 8
seeds per step. Drawing each body at its exact sub-pixel position instead changed no
technique's offset error by more than 0.025 px and no confidence by more than 0.003.
That is at or below the scatter from noise alone. BodyLimbNav's own error varies by
about 0.1 px with the fractional part of the offset, but it varies the same way with
exact drawing and with a PSF, so the move does not cause it. The simulator therefore
keeps the cached drawing and the interpolated move.

.. Measured 2026-11-14 for #984, which decided against drawing at the exact
   sub-pixel position. The BodyLimbNav ripple is #282.

Limb relief
-----------

**The relief field.** Limb relief is a 2-D fractional-height field
``h(lat, lon)`` on the body surface, not a 1-D profile on the limb, so the
limb, the disc's shading, and its cast shadows all come from one consistent
surface (``relief.py``). The field is an isotropic Gaussian random
field on the sphere, synthesized as a sum of real spherical harmonics whose
coefficients are independent Gaussians with variance
``C_l proportional to exp(-(l corr_rad / 2)**2)`` (``l`` the harmonic degree,
``corr_rad`` the correlation length in radians of surface arc), band-limited at
``lmax = ceil(8 / corr_rad)`` where ``C`` has fallen to ~1e-7 of its peak.
Because it is built on the sphere, the field is single-valued everywhere and
has the same statistics at every point. The field's poles lie on the body's
semi-axis c. When the body is seen equator-on, that axis points at the observer,
so the limb is the field's equator and the disc center is a pole, which is as
smooth as any other point of the surface. The field turns with the body, so from
any other sub-observer latitude the limb is another great circle of the field.

Harmonic degrees below **3** are zeroed before use: degree-1 radius content
is, to first order, a translation of the body -- an untruthed center offset
no limb fit could separate from the pointing error -- and degree-2 content
aliases ellipsoid shape error, which is a separate scene knob. After the
cutoff the field is rescaled so the standard deviation of the *limb slice*, its
equator, equals the commanded ``limb_relief_rms`` per realization. That RMS is a
fraction of the body radius: 0.02 moves the limb of a 100-pixel-radius body seen
equator-on by 2 pixels RMS. From any other sub-observer latitude the limb runs over
different terrain. At a correlation length of 15 degrees, its RMS there came to 0.63 to
1.63 times the commanded value over 40 seeds and the latitudes 30, -60, and 89 degrees.

The scene validator caps that RMS at 0.1, a limit of the scene format. At the cap the
relief surface stays about half the radius out from the body center: over 16 seeds at
each of 1, 2, 5, 15, and 30 degrees of correlation length, the field's deepest point
lies 0.5004 of the radius below the smooth surface. At an RMS of 0.2 it reaches the
center. At the cap the disc is drawn faithfully: the table below finds the renderer's
point more than half a correlation length off on at most 0.025% of the disc. The
ellipsoid renderer reads the terrain under each disc pixel where the pixel's line of
sight first meets the relief surface (see below). Near the limb that point can lie well
away from where the line of sight meets the smooth sphere: under a pixel at elevation
``lat`` the two lie about ``h cot(lat)`` radians apart. The table gives the share of the
disc where they lie more than half a correlation length apart, which is the error a
renderer reading the smooth sphere's direction would make, and the share where the
renderer's point lies that far from a brute-force search's. The brute force samples
every line of sight every 1/64 of a field grid cell. Each share is averaged over 4 seeds
of the field, 3,000 pixels each:

.. list-table::
   :widths: 25 15 30 30
   :header-rows: 1

   * - Correlation length
     - RMS
     - Smooth sphere's direction
     - Renderer
   * - 30 degrees
     - 0.1
     - 7.1%
     - 0.009%
   * - 15 degrees
     - 0.05
     - 9.2%
     - 0
   * - 15 degrees
     - 0.1
     - 25%
     - 0
   * - 15 degrees
     - 0.2
     - 44%
     - 0
   * - 10 degrees
     - 0.05
     - 17%
     - 0
   * - 5 degrees
     - 0.05
     - 37%
     - 0
   * - 5 degrees
     - 0.1
     - 56%
     - 0
   * - 2 degrees
     - 0.05
     - 63%
     - 0.008%
   * - 2 degrees
     - 0.1
     - 79%
     - 0.025%

The bodies in the table are spheres seen equator-on. A turned body is read as
faithfully. At latitudes of 30, -60, and 89 degrees, the renderer's point was never more
than half a correlation length off. That held on a sphere and on a body with
semi-axes of 75, 60, and 50 px, at 5% relief at 15 and 5 degrees and at 10% relief at
2 degrees. Each case had two seeds and about 1,100 lines of sight that meet the body.
The brute force followed each one through the body's own frame, 1/64 of a cell at a
time.

Where the renderer and the brute force disagree, either the brute force steps
over a ridge top that the renderer finds, or the ridge top is narrower than
1/256 of a cell, the finest piece the renderer searches. In the cases examined,
such a ridge top pokes about 3e-6 of the radius into the line of sight.

The validator holds mesh bodies to the same cap. A mesh body's relief displaces
the mesh's vertices in 3-D, so its disc shows the displaced surface itself.

The validator also requires ``limb_relief_corr_deg`` of at least 1 degree. That
floor bounds cost. The field's synthesis costs about the cube of ``1 / corr``:
0.5 s and 0.2 GB at 1 degree, 3.1 s and 0.5 GB at 0.5 degrees, and 26 s and
1.7 GB at 0.25 degrees. A realization is cached by its correlation length and seed and
rescaled to the RMS, so a render, or the scene editor, pays that cost again
only when the correlation length or the relief seed changes. The outline
envelope below costs about 2 s more at 1 degree and 0.5 s at 2 degrees, and
is cached by correlation length, seed, and RMS. The
correlation length is checked even on a body whose relief is off, as every
other key's range is checked on its own.

**Limb, shading, and shadow application.** Take latitude and longitude about the
direction toward the observer, in the body's parameter space, where the smooth ellipsoid
is the unit sphere: latitude is measured from the limb's plane, and longitude is the
azimuth around the limb. A surface point at ``(lat, lon)`` then projects to azimuth
``lon`` at radius ``(1 + h) cos(lat)``. The relief surface's outline at azimuth
``theta`` is therefore the envelope ``max over lat of (1 + h(lat, theta)) cos(lat)``, at
or beyond the limb's own height ``1 + h(0, theta)`` everywhere. The renderer's
normalized ellipse radial function ``e(p)`` (1 exactly at the unperturbed limb) is
divided by ``1 + delta(theta)``, with ``delta`` that envelope less 1. The limb lands on
the outline, and the silhouette turns ragged. The envelope is sampled at eight nodes per
field column and located to an eighth of a field row in latitude. That holds it within
7e-4 of the exact envelope on 99.9% of the azimuths at 5% relief, which is 0.06 px on an
80 px radius, and within 1.4e-3 at 10%. The largest errors anywhere were 2e-3 and 4e-3.
These were measured over 8 seeds at a 15-degree correlation length, from sub-observer
latitudes of 0, 30, -60, and 89 degrees. The relief azimuth ``theta`` is the elliptical
parametric angle in the body's rotated frame, not the image azimuth about the body
center: the field is attached to the body, so the outline, the shading, and the shadows
read one consistent surface under any in-plane rotation (for a circular disc the two are
identical).

The envelope is kept per realization, and for a turned body per view as well, so a body
rendered again under the same view reads it back without rebuilding it. A field built by
hand, without a seed, rebuilds it each time.

Each pixel reads the terrain where its line of sight first meets the relief surface. A
line of sight stays in one meridian plane about the direction toward the observer, and
the renderer walks down that meridian from the highest latitude the terrain can reach.
When the body is seen equator-on these meridians are the field's own, and from any other
sub-observer latitude each sample is first turned into the field's frame. Each step is
as long as the field's slope bound allows without passing through the surface, and at
least a quarter of a field grid cell, so the walk resolves the terrain at its own
resolution whatever the body's size. A step that long can pass over the top of a ridge
that pokes into the line of sight between two samples outside the surface. Wherever the
slope bound leaves room for such a ridge top, the step is halved, and the halves are
tested again, until the pieces are 1/256 of a cell long. Seen equator-on, that test
takes the slope from the field's rows beside the step. From any other latitude it
takes the steepest slope of the field cells within a cell of the step, raised by a
millionth of itself plus 0.000001 per radian. So it rules out only steps that stay
clear of the surface by far more than rounding, and it finds the same ridge tops as the
field's slope bound would, with fewer halvings. The step that enters the surface is
then narrowed by interpolation. Near the limb the point found can lie far
from the smooth sphere's direction under the pixel, and behind a ridge the line of sight
meets the ridge and never reaches the terrain beyond it. A pixel just outside the
outline reads the closest of the walk's samples, which is the outline point beside it to
within a quarter of a cell, so the shading continues smoothly across the limb.

The disc is shaded from the relief surface's normals. In the body's parameter
space, where the smooth ellipsoid is the unit sphere, the relief surface
``(1 + h) p`` has the normal ``p - grad h / (1 + h)``, with ``grad h`` the
field's surface gradient. The normal goes to the body frame through the
ellipsoid's inverse semi-axes and into the image like the smooth normals, so a
slope facing the sun brightens and one facing away darkens, across the whole
lit disc and not only at the terminator. The surface a line of sight meets first
faces the observer. Where the line of sight grazes a ridge, though, the normal
taken from the field's differences half a cell apart can lean away, by as much
as -0.82 in its toward-observer component. The renderer lays such a normal just
in front of the sky plane, with a toward-observer component of one millionth, so
it still faces the observer as the surface does. At phase 0 the Sun then lights
it, as it lights all the terrain the camera sees; under any other light its
incidence cosine moves by at most a millionth. On 75 px bodies over four seeds,
such a normal turns up at up to 0.07% of the pixels inside the outline at a
correlation length of 5 degrees or more and 5% relief, 0.29% at 1 degree and 5%
relief, and 0.30% at 2 degrees and 10% relief.

The terrain also casts shadows. The map from the body frame to parameter space
is affine, and an affine map carries a ray to a ray and a surface to a surface,
so a pixel's sun ray meets the terrain in parameter space exactly when it does
on the body. Each candidate pixel's ray starts where the pixel's line of sight
crosses the terrain, on that line of sight. The search places that point only to
within its precision, as much as a field cell inside or outside the terrain, so
the point is first moved along the line of sight onto the surface, by steps that
double until one crosses it and are then halved. The ray is marched until it
leaves the relief shell ``r <= 1 + h_max``. The pixel is shadowed when the ray,
once it has risen above the terrain, falls below it again, so only terrain
between the point the camera sees and the Sun casts a shadow there. At phase 0,
where the Sun ray runs back along the line of sight, no terrain lies in its way,
so the march shadows nothing inside a fully lit disc. The first step is sampled
eight times more finely than the rest, after six samples nearer still whose
distances double up to that spacing, so a wall close to the point still shows
open sky between itself and the point. The march reads terrain on the far
hemisphere as readily as on the near one, and the body's curvature is in the
geometry rather than an approximation.

Past the first step, the march skips samples it can prove lie above the terrain. Per
unit of distance along the ray, the ray's distance from the center changes by at most
one unit, and its direction turns by at most one radian divided by that distance.
Above the terrain that distance is at least the lowest terrain's, and no terrain rises
faster than the field's slope bound. So the gap between the ray and the terrain closes
by at most one unit plus the slope bound divided by the lowest terrain's distance from
the center, and a sample some height above the terrain stays above it for at least that
height divided by this rate. The march skips every sample within that distance. Once a
ray climbs, the gap closes more slowly, and a ray that climbs faster than any terrain
can rise is done. Every skipped sample lies above the terrain, so the march finds
exactly the shadows it would find by taking every sample. On a 150 px body with 5%
relief at a 5-degree correlation length, a ray takes about 44 samples instead of about
150. Drawn at oversample 4 on one core, that body takes about 7.5 s, and a 280 px body
with 5% relief at a 1-degree correlation length about 66 s. Most of what remains goes
to the march and the line-of-sight search, in about equal parts on the 150 px body,
while on finer relief the search takes the larger part.

The terrain right at the point can also turn away from the Sun while the shading
normal still faces it, because that normal is taken from differences half a cell
apart. So the renderer also differences the depth below the terrain over 1/4096
of a cell, toward the Sun and toward the observer, and shadows the pixel where the
depth grows toward the Sun and shrinks toward the observer, each faster than a
millionth per unit of distance. The second condition holds wherever a line of
sight crosses into the terrain. It keeps a point placed just past a crease, on
terrain the camera does not see, from being darkened, and at phase 0, where the
Sun lies toward the observer, the two conditions cannot both hold.

Against a brute-force truth on 18 bodies from 60 to 150 px in radius, with relief
from 2% to 8% and seen at phases from 0 to 150 degrees, the renderer lights none
of the pixels whose terrain turns away from the Sun and shadows none that the
truth leaves lit. Of the truth's 24,245 cast-shadowed pixels whose normal faces
the Sun, it misses 19, and at phase 0 every pixel it covers is lit. A pixel whose
normal faces away from the Sun is always marked shadowed. It is night by its own
normal anyway, and the mark keeps craters, which tilt the normals afterward, from
lighting it. A shadowed pixel renders as night.

Which pixels can be shadowed follows from the field's steepest slope ``s_max``:
along a ray the terrain rises at most ``s_max / (1 + h_min)`` per unit of the
ray's own rise. A pixel whose sun elevation has ``tan(elevation)`` at or above
that bound is never shadowed, and one at or below its negative always is. The
march visits the pixels inside that band, widened by half again because
``s_max`` is taken from the field grid's own differences, and of those only the
ones whose normal faces the Sun. The steps are an eighth of a field grid cell,
whatever the body's size in pixels. A step tied to the shading pixel would skip
ridge tips on a small body with fine relief and leave their shadows
lit. Against a march at a quarter of that step, the decisions differ on under
0.3% of the shadowed pixels, for bodies from 30 to 300 pixels in radius with
relief from 1 to 12 degrees across.

On an oversampled or anti-aliased body, the relief's tilt is computed once per detector
pixel and interpolated over most of the disc. :ref:`sim-shading-grids` explains where
and why.

.. _sim-limb-roughness:

Limb roughness
--------------

A real moon's limb is lined with hills and crater rims a kilometer or so high, spaced
more closely along the limb than the camera's blur. Each pixel near the limb then sees
the outline at many heights at once, so the limb fades over a wider band than a smooth
outline would, with no wobble a fit could follow. The relief field can't draw terrain
that fine: its correlation length is at least 1 degree of arc, about 7 pixels along the
limb of a 400-pixel-radius moon, and its cost grows as the inverse cube of that length.

An ellipsoid body's ``limb_roughness_rms`` key gives the RMS height of that unresolved
terrain, as a fraction of the radius like ``limb_relief_rms``, and at most 0.01. Because
each pixel averages over the heights, the image is the average of the body drawn with
its outline at each height. :func:`~spindoctor.sim.render.bodies.render.roughness_nodes`
picks the heights: Gaussian weights out to 3 RMS each way, half a detector pixel apart,
and at most 101 of them. When the cap applies, the range stays at 3 RMS each way and the
spacing widens: a 5000-pixel body at the largest roughness, 0.01, has an RMS of 50 pixels,
so the 101 heights span 300 pixels and sit 3 pixels apart. Each drawing scales every semi-axis by one plus its height, so
the outline moves by that height and the disc inside by less. Each drawing's edge already
spreads over a pixel, so the half-pixel steps add up to a smooth ramp, and the body's
total light changes only by the square of the roughness. A body whose roughness spans
under a twentieth of a pixel is drawn once, as a smooth body. Drawing time grows with
the number of heights: 13 for a roughness of one pixel. The key is truth only, since
the navigator's template is always the smooth body, and a mesh body refuses it because
its vertices carry their own relief.

.. _sim-published-limb-roughness:

Published limb roughness
^^^^^^^^^^^^^^^^^^^^^^^^

An ellipsoid body that leaves ``limb_roughness_rms`` out takes the roughness of the
body definition its ``name`` key refers to, compared without regard to case. The
simulator keeps no table of its own: the body definitions are the entries of the body
shape table of the navigator's configuration (``sky.bodies.shape``), so the navigator
and the simulator read one value for each body. A scene that sets the key keeps its own
value, and 0 turns the roughness off.

The simulator takes an entry's ``ellipsoid_rms_residual_km`` only when the entry's
``ellipsoid_rms_residual_basis`` is ``limb_fit``, a published fit whose method is
stated. It divides the residual by the mean of the entry's ``radii_km`` to get the
fraction of the radius that ``limb_roughness_rms`` holds, and
:func:`~spindoctor.sim.scene.fields.default_limb_roughness_rms` returns it. The
renderer, the scene editor, and the realism match all read it there. The function reads
the configuration's entry as it stands. The navigator's built-in fallback profiles
carry no basis, so they are never consulted.

The residual of a ``limb_fit`` entry is the RMS of the radial residuals of measured
limb points from the body's best-fit ellipsoid or sphere, the measure Thomas et al.
(2007) define as limb roughness. The entries whose basis is ``iau_table`` take their
value from the RMS deviation column of the IAU cartographic working group's satellite
table, which does not say how each value was measured, and its values come from limb
fits, altimetry, radar, and control networks alike. The entries whose basis is
``estimate`` are order-of-magnitude judgments. Neither kind is a limb fit, so a body
with one of those bases renders a smooth limb. So does a body with no entry. The
configuration file gives the source of each value.

The bodies that take a roughness are the ``limb_fit`` entries: Mimas, Enceladus,
Tethys, Dione, Rhea, Iapetus, Pluto, and Charon. The New Horizons limbs were measured
at 2.3 to 3.8 km per pixel, so the Pluto and Charon values include the scatter of the
limb picks themselves, which the paper puts at about 1 km.

Phoebe's entry is a ``limb_fit`` as well, but its limb departs from its ellipsoid by
0.0215 of its radius (Thomas et al. 2007, Fig. 8a), more than the key accepts. That
departure is the shape of an irregular body, and irregular bodies are drawn as meshes,
which refuse the key, so the simulator skips an entry whose shape class is irregular and
Phoebe takes no roughness. So do Hyperion, the small inner
satellites, and the other irregular moons. Bodies with no ``limb_fit`` entry include
Titan, Io, Europa, Ganymede, Callisto, Miranda, Ariel, Umbriel, Titania, Oberon,
Triton, the Moon, and the planets, whose limbs are atmospheric.

The realism match's twins take the same values (see
:ref:`sim-realism-limb-roughness`).

.. _sim-shading-grids:

Shading grids
-------------

The ellipsoid renderer draws a body on its *working grid*: the oversampled grid,
or, at oversample 1, the anti-aliasing supersample grid. The relief-perturbed
silhouette, the smooth ellipsoid's surface normals, and the photometric law are
always evaluated on the working grid. Near the limb the normal turns as the square
root of the distance from the edge, and at the terminator the law clips. Shading
there on a coarser grid and interpolating would move a disc's light a few
thousandths of a pixel away from the Sun, a shift the navigator's predicted body
does not share.

Relief and craters are laid out on the *detector grid*, one point per detector
pixel, and interpolated onto the working grid. The tilt the relief gives each normal
is interpolated with a cubic spline, and the crater slopes bilinearly. Computing the
relief once per detector pixel instead of once per working pixel is what lets a large
relief body meet the render budget below. In four places interpolation isn't good
enough, so there the relief's normals and its cast shadows are computed on the
working grid:

- A band along the limb, 3 detector pixels beyond the reach of the relief
  outline on either side, where the relief's tilt turns with the smooth normal.
- The detector cells along the relief's own day-night edge, widened by 3 cells.
  An interpolated tilt varies less than the terrain does, and where the law clips
  at the terminator, that smaller variation darkens the disc.
- Every detector cell a cast shadow reaches, with its neighbors, because a shadow's
  edge is sharp.
- Every pair of neighboring detector cells whose points on the relief surface lie
  more than twice as far apart as their points on the smooth sphere would, with
  their neighbors. That happens where a ridge hides the terrain behind it, so the
  point a pixel sees jumps from the ridge to the terrain beyond, and where a slope
  is seen nearly edge-on. Without these cells a crescent's light moves 0.0007 px.

Outside those places the interpolated tilt is added to the smooth normal as it is,
without scaling the sum back to unit length. On the day side a Lambert surface's
brightness is then the smooth brightness plus the interpolated difference between the
relief and smooth brightness. Rescaling the sum would brighten rough terrain slightly.
Only the rectangle a relief or cratered body covers is shaded, and on the working grid
the relief is computed only at pixels inside the silhouette, since the silhouette
masks every other pixel to zero.

The craters are carved on the detector grid and their slopes taken there by
central differences. On a finer grid those slopes are interpolated, so a body has
the same craters at every oversampling factor. The price is that a crater is
no finer than the detector grid it is carved on: a crater about a pixel across is a
pixel-sized dimple, even at oversample 4 or under full anti-aliasing.

A body that has no relief and no craters is shaded wholly on its working grid,
textures and transits included, because their spots, storms, and discs have sharp
edges. A surface setting that changes nothing leaves a body smooth: a crater fill too
small to place a crater at detector resolution, an albedo texture that has no noise
field and no spots, banding of zero amplitude without storms, or a transit that has
neither a moon nor a shadow. A setting at an effectively zero value renders as the
smooth body: a relief of 1e-9 of the radius changes no pixel by more than about 1e-8
of the peak.

Relief whose correlation length, in radians times the body's smaller semi-axis,
spans fewer than 5 detector pixels is shaded wholly on the working grid. The spline
can't follow relief that fine, and shading it wholly on the working grid costs no
more, because the bands above cover most of such a disc anyway. With its tilt
interpolated, 1% relief at a phase of 80 degrees put the light up to 0.012 px off at
about one pixel of correlation length, and up to 0.0023 px at two.

Measured against the same body shaded wholly on its working grid, the center of a
relief body's light lands within 0.0004 px on nine test bodies with 2% relief at a
12-degree correlation length, whose relief tilt is interpolated. They include 36 px
bodies at several seeds and phases, a crescent, a Minnaert body, a cratered body, and a
body clipped by the frame edge. A 5 px body with the same relief is too fine to
interpolate and is shaded wholly on its working grid. On 48 more bodies with that
relief, spheres and triaxial bodies seen from latitudes between -60 and 89 degrees at
phases of 60 to 120 degrees, it lands within 0.0009 px.
On a 150 px body with rougher relief (an RMS of 3% to 5% at a 5-degree correlation
length) at a phase of 80 degrees, it lands within 0.0008 px. Just above the cutover,
on a 60 px body whose correlation length spans 5.03 detector pixels, it lands within
0.00142 px over four seeds, and on a 150 px body whose correlation length spans 5.24,
within 0.0011 px. A cratered or textured body has nothing to compare: shading it
wholly on the working grid uses the same interpolated crater slopes and the same
texture.

A small body at oversample 4 misses a render 8 times finer by the sampling of the
working grid, with or without relief, and the miss depends on where the body sits
within a pixel. At 90 degrees of phase, the worst over 103 sub-pixel centers was
0.068 px in the light and 4.7% in brightness at 4 px across, 0.043 px and 1.6% at
8 px, and 0.024 px and 0.56% at 16 px.

The navigator's predicted body is shaded on a grid four times finer than the
detector's. A smooth body that states ``photometric_law: lambert`` and whose working
grid has that same factor (oversample 4, the default for a scene with a point-spread
function, or full anti-aliasing at oversample 1) is shaded exactly as the predicted
body is, unless it is small enough to be drawn on a fine grid of its own. A scene that sets
another oversample factor samples the body differently from the navigator. On
the calibrated disc sweep, shading the smooth disc at detector resolution gave
the disc correlation a steady error of about 0.015 px.

.. The working-grid shading of featured bodies and the zero-value and small-body
   measurements are #931 and #901 (2026-11-19).
   The line-of-sight reading and the fine-relief cutover are #875 and #1068
   (2026-11-21).

.. _sim-photometric-laws:

Photometric laws
----------------

The ellipsoid renderer shades a body with a scene-selected law
(``photometry.py``), each normalized to 1 at disc center under head-on
illumination and written in ``mu0 = cos(incidence)`` and ``mu = cos(emission)``.
A body that leaves ``photometric_law`` out shades with ``lunar_lambert``, and a body
that states another law shades with that one:

.. list-table::
   :widths: 22 10 68
   :header-rows: 1

   * - ``photometric_law``
     - Side
     - Form
   * - ``lambert``
     - truth
     - ``I = mu0`` (the navigator's own template law).
   * - ``lommel_seeliger``
     - truth
     - ``I = 2 mu0 / (mu0 + mu)`` -- limb-brightened, rising to 2 at the sunlit
       limb.
   * - ``minnaert``
     - truth
     - ``I = mu0**k mu**(k - 1)`` with ``minnaert_k``; ``k = 1`` is Lambert,
       ``k = 0.5`` the classic lunar value. Below ``k = 1`` the law grows without
       bound toward the limb, so it is capped at 2, the Lommel-Seeliger limb value.
       Without the cap the brightest limb pixel would depend on the pixel size.
   * - ``lunar_lambert``
     - truth
     - ``2 L(a) mu0 / (mu0 + mu) + (1 - L(a)) mu0`` with the McEwen (1991)
       cubic blend ``L(a) = 1 - 0.019 a + 2.42e-4 a**2 - 1.46e-6 a**3`` in phase
       ``a`` (degrees), clipped to 0 to 1: Lommel-Seeliger at opposition, Lambert
       once the cubic reaches 0 near 104 deg. The default.

An optional ``opposition_surge`` (truth) multiplies the law by a normalized
exponential ``(1 + amplitude exp(-a / width)) / (1 + amplitude)`` -- 1 at exact
opposition, ``1 / (1 + amplitude)`` far from it -- so it plants the
brightness-versus-phase surge signature. Because the navigator always shades
Lambert, every other law, the default included, and any surge move the terminator
and the limb-darkening profile by a known amount.

The default is lunar-Lambert because the discs of real airless icy moons follow it. On
real frames of Saturn's mid-sized moons the photometric-law study (see
:ref:`sim-realism-law-study`) fits each disc's own blend ``L``. McEwen's curve differs
from the fitted values by an rms of 0.15, with a mean difference under 0.001, over 27
discs from 1.5 to 136 degrees phase. Twins of those discs under the default law
reproduce how the brightness falls across them, measured by Minnaert's exponent, to a
median of 0.03 below 60 degrees phase and 0.05 from 60 to 120 degrees. A Lommel-Seeliger
twin misses by 0.13 and 0.22, and a Lambert twin by 0.33 and 0.12. A Minnaert twin whose
exponent follows the real discs' own trend with phase does about as well as the default,
0.02 and 0.06, which the study cannot tell apart from it. The default also puts each
limb's steepest brightness fall where the real limbs put it. On the discs under 100 px
across below 60 degrees phase, the real limbs put it 0.04 px outside the silhouette and
the default law 0.01 px outside, where the Lambert law puts it 0.54 px inside. Above
about 104 degrees the blend reaches 0 and the default is Lambert's.

The study reads calibrated frames only, because its albedo and its fits need each pixel
in I/F, and it leaves out moons under 10 px across. So only the cameras whose cohort
frames meet both conditions back the choice of law. Each instrument chapter of this
guide (:doc:`instruments/instruments`) says whether its camera's frames enter the study,
and so whether the body statistics (the limb peak, the rise width, the disc profile, and
the law) are checked for that camera. The default law is also untested on surfaces unlike the Saturnian icy moons, such as
volcanic or rocky and icy ones. The one dark surface the study measures is Iapetus's
dark terrain, on one frame, and it follows the default (see
:ref:`sim-realism-law-study`).

At zero phase the default law is Lommel-Seeliger's, 1 wherever the surface faces, so
craters and relief slopes add no shading there. A scene or test that needs them to show
at full illumination states the Lambert law. Scenes and tests whose purpose is a match
with the navigator's own template also state it, such as the floors of the
model-mismatch sweeps and the sphere scenes that the phase, range, disc, blob, noise, and
missing-lines sweeps start from. The limb sweep starts from a scene that keeps the
default law.

Every other ellipsoid scene below about 104 degrees phase shades with a law the
navigator's Lambert template does not match, and the template is biased on it. On the
clean spheres of the algorithmic-invariant scenes, at 30 degrees phase, the disc
correlation lands 0.44 to 0.45 px toward the Sun and the limb fit 0.22 to 0.23 px
toward it. The blob centroid lands 0.27 px away from the Sun. Over noise draws each
of these errors varies by 0.02 px or less. The 120 degree crescents shade Lambert,
and their blob centroids land within 0.02 px. The truth checks hold these answers to
bands around their known errors, so a change to the template shows up as a change. A
mesh body has no law key and always shades Lambert.

.. The template bias is tracked in #1110.

**Normal albedo.**  A body's ``normal_albedo`` (truth) sets how bright its surface
is: its I/F when lit and viewed head-on at zero phase. The law is 1 there, so the
surface renders as ``normal_albedo`` times the law, times the opposition surge and
any texture. The key scales an ellipsoid and a
mesh body alike, and leaves a haze layer's glow as it is, since the haze is not the
surface. It must be a positive, finite number.

A body that leaves the key out takes its value from the albedo table when its ``name``
is a row of the table, compared without regard to case. A body that is not a row of the
table is a white surface, a normal albedo of 1. A stated ``normal_albedo`` overrides
the table, 1.0 included. A scene that wants a white Rhea states ``normal_albedo: 1.0``.
Each row of the table holds a published value with its quantity, band, and citation
(see :ref:`config-body-albedo-table`). Every row is a geometric albedo, the disc's
brightness at zero phase relative to a Lambert disc of the same cross section. The
renderer derives the normal albedo from it
(:func:`~spindoctor.sim.shared.albedo.derive_normal_albedo`) with the body's own law: the geometric
albedo divided by the law's mean over the projected disc at zero phase, where
``mu0 = mu``. That mean is the quadrature of the law's own shading function over the
area element ``2 * mu * dmu``. It is 1 for Lommel-Seeliger and for the default
lunar-Lambert law, because both are 1 everywhere on the disc at zero phase. It is 2/3 for
Lambert. A Lambert disc of normal albedo 0.6 therefore has a geometric albedo of 0.4.
A row that carries a phase curve sets the body's brightness at the scene's phase instead
(see :ref:`the phase-curve paragraph below <sim-phase-curves>`). A row that carries a
Minnaert curve sets the law and its coefficient from measured frames (see
:ref:`the Minnaert-curve paragraph <sim-minnaert-curves>`). A row that gives a
normal albedo is used as published. It is the body half of a radiometric
scale that stars, bodies, and rings will share. A camera's filter table, its reference
Sun distance, and the scene's Sun distance are its other parts. A matched realism
scene sets it from the real frame's disc (see :ref:`sim-realism-limb-peak`).

.. _sim-phase-curves:

**Phase curves.**  A body that is a row of the albedo table, that has a ``phase_curve`` in
the row, and that leaves ``normal_albedo`` out takes its disc-integrated brightness at the
scene's phase from the curve. The curve is that of Filacchione et al. (2022), the Akimov
disk function times ``a0 + a1 g + a2 g**2``. The disc's reflectance at phase ``g`` is the
polynomial times the disk function's mean over the projected disc, a mean I/F over the disc
(its value at zero phase is ``a0``). The renderer then scales the law so that the drawn
disc has that mean I/F: the normal albedo at the scene's phase is the curve's reflectance
divided by the law's mean over the disc at that phase, the surge included. The mean is
taken over the body's own projected disc, from a drawing of the body at the scene's
geometry with the limb sampled as the render samples it. The drawing shows the body as a
distant observer sees it, in a perspective scene too, because the curve describes the whole
disc seen from far away and the albedo belongs to the surface. A smooth ellipsoid, a sphere
included, and a mesh body each have their own drawing. A
body at 180 degrees of phase has a dark disc and a mean of 0. A mean of 0 cannot divide the
curve's reflectance. The body takes the albedo derived from the table's value instead. The
law spreads the brightness over the disc. A stated ``normal_albedo`` overrides the curve, as
it overrides the rest of the row.

The fit covers 10 to 120 degrees of phase. A scene outside that range takes the curve's
value at the nearest end of it. Below 10 degrees the disc is as bright as at 10 degrees,
and the opposition surge is left out. Above 120 degrees the disc is as bright as at 120
degrees. The curve is a function of the phase alone. It sets the brightness of the disc,
and the law sets its shape.

The bodies with a phase curve are Mimas, Enceladus, Tethys, Dione, and Rhea. Saturn has a
Minnaert curve (see the next paragraph). Every other body keeps its law with one normal
albedo at every phase: Pallene, Epimetheus, Pan, Atlas, Prometheus, Calypso, Callirrhoe,
Phoebe, Io, Europa, Ganymede, Callisto, and each body that is not a row of the table.

.. _sim-minnaert-curves:

**Minnaert curves.**  A row of the albedo table may carry measured Minnaert curves, one for
each of several passbands: one Minnaert exponent ``k`` and a coefficient ``K`` for each bin
of phase, fitted on frames of the body through one filter combination (see
:ref:`config-body-albedo-table` for the list's keys). The law is the Minnaert law
``K mu0**k mu**(k - 1)``, so ``K`` is the I/F of the surface at normal incidence and
emission. Each curve states the effective wavelength of the passband it was measured in and
the cameras the frames come from.

*Which curve.*  The scene's camera and filter give an effective wavelength
(``effective_wavelength_nm`` in ``spindoctor.sim.instruments.passbands``). A camera with a
passband table gives the solar-weighted mean wavelength of the scene's combination; the
Cassini values are in the :ref:`Cassini ISS chapter <coiss-effective-wavelengths>`. Any other
camera gives the wavelength stated by its entry for the filter, a published value given
with its source in the camera's instrument chapter. A scene that
names no filter takes its camera's clear combination. The curve whose wavelength is nearest
applies. A camera or filter that has no effective wavelength takes the row's default curve,
which for Saturn is the CL1+CL2 curve.

*What a body takes.*  One function, ``resolve_body_photometry``, resolves each body's law,
exponent, and curve when the scene is composed, and the lit body carries the result. The
renderer and the scene editor both read it. The rule is:

* A key the body states (``photometric_law``, ``minnaert_k``, ``normal_albedo``) is used as
  stated.
* A body that leaves ``photometric_law`` out draws the Minnaert law, and one that leaves
  ``minnaert_k`` out takes the curve's exponent. A row without curves gives the declared
  defaults.
* A body that leaves ``normal_albedo`` out and is drawn with the Minnaert law at the
  curve's exponent takes the curve's ``K`` at the scene's phase, interpolated linearly in
  phase between bin centers. A body drawn with another law or exponent takes the normal
  albedo that the row's ``value`` gives under that law, as a row without curves does. A
  mesh body is shaded with Lambert, so it takes that value too.

*Phase.*  Beyond the centers of the first and last bins, ``K`` takes the end bin's value. A
phase outside the measured range takes the value at the nearest end of that range, so ``K``
is continuous there, and issues one ``MinnaertPhaseWarning`` (a ``UserWarning``), as the Sun
distance table issues a ``SunDistanceTableWarning``. The warning is issued where the albedo
is read, so it names a body that the renderer or the editor reads. A scene never refuses a
disc for its phase or its filter. The suite turns warnings into errors, except that
committed ring scenes put an undrawn Saturn at zero phase, and ``pyproject.toml`` lets that
warning through.

Saturn is the one body with curves, one for each of three passbands, the Cassini ISS
CL1+GRN, CL1+CL2 (the default), and CL1+BL1. A Saturn that states the default law takes the
geometric-albedo derivation of the published 0.499. Saturn's reflectance and limb darkening
vary with wavelength, so each passband has its own exponent and coefficients, measured on
Cassini ISS frames of the disc through that filter (the frame selection and masking are in
the table's ``source`` text):

.. list-table::
   :header-rows: 1

   * - Combination
     - Measured on
     - Effective wavelength
     - Exponent
     - Bins
     - Frames
     - Measured range
   * - ``CL1+GRN``
     - wide and narrow angle
     - 568.21414 nm wide, 569.23560 nm narrow
     - 0.85
     - 14, from 0 to 162.5 degrees
     - 67
     - 3.6 to 160.4 degrees
   * - ``CL1+CL2``
     - wide angle
     - 633.81717 nm wide, 651.05671 nm narrow
     - 0.88
     - 11, from 0 to 147.5 degrees
     - 48
     - 12.45 to 146.06 degrees
   * - ``CL1+BL1``
     - wide angle
     - 462.86494 nm wide
     - 0.75
     - 10, from 0 to 142.5 degrees
     - 49
     - 13.07 to 141.49 degrees

Each curve's ``wavelength_nm`` is the wide-angle value, the effective wavelength of the
combination in ``wa_effwl.tab`` of the Cassini ISS calibration volume. A narrow-angle
scene's wavelength is that of its own passband, and it picks the nearest curve: through
``CL1+CL2`` it is 651 nm and takes the CL1+CL2 curve, and through ``CL1+GRN`` it is 569 nm
and takes the CL1+GRN curve.

The CL1+CL2 and CL1+BL1 curves are measured on wide-angle frames chosen from the geometry
summary tables, up to 5 frames in each 15 degree bin. Below 135 degrees of phase each frame
shows the disc center and the limb; from 135 degrees on the frames show the lit part near the
limb. Clear-combination exposures longer than 20 ms saturate the lit disc, so the CL1+CL2
frames are exposures of 20 ms or less. All three curves use the same masks and the same
frame limits: a limb margin of at most 15 px and a Minnaert fit residual of at most 0.25 in
ln I/F, which every CL1+GRN frame meets (its largest residual is 0.12 and its largest margin
7 px).

The check on the green curve is a script over the measured frames. For each of the 20
whole-disc wide-angle frames of 27.6 to 131.3 degrees of phase, it integrates the Minnaert
shading over a sphere at the frame's phase, multiplies by the curve's coefficient, and
divides by the frame's mean I/F (its measured pixels plus a Minnaert fill where the frame
cannot see). The ratio falls between 0.97 and 1.05, with a median of 1.01. The default
lunar-Lambert law with the geometric albedo 0.499 gave 0.48 to 1.13, falling below 1 above
85 degrees of phase. Per frame, the curve's coefficient at the frame's phase divides the
frame's own fitted coefficient to a median per bin of 0.96 to 1.06. The frames of the
part-disc bins fall between 0.87 and 1.33 of it, because the curve is linear between bin
centers while the coefficient rises steeply with phase there.

No law is capped at 1. The body stages carry the brightness uncapped to the
detector, which saturates at its full well. A scene's albedo spot brighter than 1
brightens everywhere it lies, until the detector saturates. None of the laws has a
night-side term, so a body's night side renders black, as a real airless body's
does; the body's silhouette is drawn separately, so a black pixel inside the body
still occludes what lies behind it.

Surface texture and transits
-----------------------------

Three multiplicative-texture families sit on the body *shading* (never the
silhouette), so they change what disc correlation sees without moving the limb
the navigator fits (``bodies/texture.py``):

- ``albedo_texture`` (truth): a band-limited multiplicative noise field
  (``rms``, and ``corr_km``, a length in km on the surface, stated by the block and
  divided in the renderer by the km per pixel at the body) plus discrete circular
  ``spots`` -- the disc contrast of an icy moon. The noise reuses the relief's
  spherical-harmonic synthesis on its own seeded stream. It is single-valued
  at its poles and statistically the same everywhere on the body, and only
  its mean is zeroed (albedo cannot alias a translation the way relief
  can, and large-scale hemispheric contrast is exactly what the texture exists
  to plant). ``rms`` is its area-weighted standard deviation over the sphere.
- ``disc_texture`` (truth): a low-frequency latitude band pattern
  ``1 + band_amplitude cos(band_wavenumber lat_p + band_phase)``, with the phase in
  radians, plus discrete
  storm ovals -- the zones/belts and a great-red-spot-class storm of a giant
  planet.
- ``transits`` (truth): a list of entries, each a transiting moon disc
  (``moon``: ``dv_px``, ``du_px``, ``radius_km``, ``albedo_factor``) and/or its
  cast shadow (``shadow``: ``dv_px``, ``du_px``, ``radius_km``, ``darkness``),
  with the offsets in detector pixels from the body center and the radius in km, both stated
  by each moon and shadow. Every shadow multiplies the textured
  shading first, then every moon disc overwrites on top, and a transiting disc
  renders only where it overlaps the parent silhouette.

The cast shadow is the point of the confound: it is a sharp, high-contrast
circular *false crater* on the disc. A disc-correlation or blob technique that
starts chasing the shadow (or the storm) moves the offset baseline, so a banded
planet with a transit and shadow is the regression tripwire for that failure --
the measured behavior is that the correlation and limb fit stay accurate
against the smooth Lambert template, and the scene fails loudly if that stops
being true.

.. _sim-mesh-appearance:

Mesh shading, detail, relief, and pose scatter
----------------------------------------------

The mesh renderer builds an irregular polyhedron hidden from the navigator: it predicts
the ellipsoid of the body's semi-axes instead, turned by the mesh's pose (the primitives live in the shared
:mod:`spindoctor.sim.shared.mesh` module). The polyhedron is a
latitude-longitude sphere of ``mesh_n_lat`` bands and ``mesh_n_lon`` divisions.
Each vertex sits at radius ``1 + mesh_lumpiness * h(u)`` along its unit direction
``u``, floored at 0.2. The relief ``h`` is a random sum of real spherical
harmonics of degrees 2 to 5, drawn from ``mesh_seed`` with the same synthesis the
limb-relief field uses (:mod:`spindoctor.sim.shared.spherical_harmonics`). Because ``h``
is a function on the sphere, the surface is smooth everywhere, including at the
mesh's poles, and raising ``mesh_n_lat`` and ``mesh_n_lon`` samples the same
surface more finely.

``h`` has no degree 0 or degree 1 content. Degree 0 would only change the body's
size and degree 1 would only move its center, and neither is irregularity. The
mean radius therefore stays 1 at every lumpiness, and the body's center stays
put to first order. To second order a large lumpiness grows the volume slightly
and shifts its centroid, both in proportion to the square of the lumpiness: at
0.7 the volume-equivalent radius grows by about 1.1% and the volume centroid
moves by about 1.1% of the radius (medians over 40 seeds). Degree 2 is an
ellipsoid-like elongation on top of the scene's axes. Degrees 3 to 5 are the
lopsided lumps that a best-fit ellipsoid cannot absorb. Each seed's draw is
scaled so that this non-ellipsoidal part has an RMS of exactly
``mesh_lumpiness / 8`` of the radius; the degree 2 part varies with the seed,
at about two thirds of that on average. A lumpiness of 0.4
therefore plants a non-ellipsoidal shape error of 5% of the radius RMS on every
seed. A scene refuses a lumpiness above 1. At 1 the farthest vertex measured 1.69
times the unit radius at detail octaves 0, 2, and 4 (200 seeds each) and 1.60 at
octaves 6 (20 seeds) and 8 (10 seeds), so the lumpiness alone keeps every vertex
within twice the body's semi-axes. The renderer sizes a small mesh's drawing box from
its farthest vertex after limb relief, which can add up to a tenth of the radius RMS,
and pads it to whole pixels, so the limit bounds the box's size rather than fixing it
at twice the body. The unit test repeats the check at octaves 0,
2, and 4 on 60 seeds; the finer octaves take too long per mesh for the unit suite.

The expected per-degree RMS shares, ``_BASE_DEGREE_RMS`` in the module
(0.082, 0.092, 0.072, and 0.040 for degrees 2 to 5), are a convention for the
simulator's bodies. They aren't fitted to any real body's shape spectrum.

``mesh_seed`` selects a shape only through this synthesis: the same seed gives the
same shape at every tessellation and every lumpiness, and a different relief
synthesis would give it a different shape. When a test's verdict depends on
which shape the seed draws, one realization can land anywhere in the
population's spread. Such a scene picks its seed by a rule fixed before it
navigates and states the rule in the scene file, its single-seed assertions are
a tripwire on that realization, and any property claimed for irregular bodies in
general is asserted over a population of seeds, as ``test_sim_irregularity_population``
does for the veto's behavior over mesh seeds 0 to 12 on five noise draws.

Faceting is a sampling effect. At the default 16 by 32 tessellation a large body
shows rings of flat-shaded quadrilaterals around the mesh pole and a polygonal
silhouette. The shipped mesh scenes and the gallery's other mesh panels use 64
by 128, at which
neither is visible on a body up to about 150 pixels across. Because
``mesh_n_lat`` and ``mesh_n_lon`` are truth keys, the tessellation changes only the
rendered image.
``gouraud`` shading also hides the facets inside the silhouette, but it is
truth-side: it changes only the rendered image, and it leaves the silhouette a
polygon.

The mesh keys are all truth keys. The renderer adds these on top, none of which the
prediction consumes:

- ``shading`` (truth) selects the shared rasterizer's mode for the *rendered*
  image: ``flat`` (default) or ``gouraud`` per-vertex smooth shading. The
  rasterizer capability is shared with the renderer's own users, and the key never crosses
  the boundary. The gallery renders the same body flat and gouraud so the
  difference is visible.
- ``mesh_detail_octaves`` (truth) adds bands of higher harmonic degrees to
  the base relief (0 = base only). Octave ``k`` covers degrees ``5 * 2**(k-1) + 1``
  to ``5 * 2**k`` at an RMS of ``0.5**k`` times the base's non-ellipsoidal RMS, so
  ``mesh_n_lon`` should be at least ``20 * 2**k``.
- ``limb_relief_rms`` / ``limb_relief_corr_deg`` (truth) apply the same relief
  machinery as a per-vertex radial perturbation of the unit mesh, sampled in
  body-fixed coordinates so the terrain rotates with the pose.
- ``pose_scatter`` (truth): a seeded per-frame Gaussian perturbation
  (``sigma_deg`` per Euler axis) added to the *rendered* pose only. The
  navigator orients its ellipsoid by the pose without the scatter, so the drawn rotation
  is a known-wrong rotation state; the draw is recorded in the render truth as
  ``pose_scatter_drawn_deg``.

The non-Lambert photometric laws, opposition surge, crater carving, limb
roughness, the surface-texture and transit families, and the atmosphere halo are
ellipsoid-path features; a mesh body carries the relief, shading, detail, and
pose-scatter keys. The scene validator *rejects* each of sixteen ellipsoid-only
keys on a ``polyhedral_mesh`` body: the appearance keys ``atmosphere``,
``photometric_law``, ``minnaert_k``, ``opposition_surge``, ``albedo_texture``,
``disc_texture``, ``transits``, ``crater_fill``, ``crater_min_radius``,
``crater_max_radius``, ``crater_power_law_exponent``, ``crater_relief_scale``, and
``limb_roughness_rms``, and the orientation keys ``rotation_z``, ``sub_observer_lat_deg``, and
``sub_observer_lon_deg``, since a mesh body is turned by its ``pose_euler_deg``
instead. The validator refuses the same keys in the ``nav_override`` of a mesh
body, which orients the navigator's ellipsoid by the pose, so a planted
orientation error there is stated through ``nav_override.pose_euler_deg``. The mesh renderer
would silently ignore these keys, and a scene that asks for an effect must render
it or fail loudly. The list is ``MESH_UNSUPPORTED_KEYS`` in
:mod:`spindoctor.sim.scene.fields`, and ``mesh_unsupported_message`` there
builds the refusal. The sim editor reads the list: on a mesh body it grays out
each of these keys, with the reason in its tooltip, and a key that the body sets
stays set, with the refusal shown in the body's panel (see :ref:`sim-gui`).

The reverse rule holds too. The validator rejects the mesh-only
keys ``shading``, ``mesh_detail_octaves``, ``pose_euler_deg``, and
``pose_scatter`` on an ellipsoid body, including a body that doesn't state a
``shape_model``. The ellipsoid renderer would silently ignore them. That list is
``ELLIPSOID_UNSUPPORTED_KEYS`` beside ``MESH_UNSUPPORTED_KEYS``. The editor
grays them out on an ellipsoid body, with the mesh's shape keys.

Silhouette ``anti_aliasing`` is consumed at oversample 1 only, on both render
paths (an oversampled scene already resolves the limb on its own grid).

Mutual events
-------------

A scene can place two bodies so the nearer one occludes part of the farther one
(depth-ordered by ``range_km``; bodies at exactly equal ranges tie-break
deterministically by scene-list position, the earlier-listed body rendering as
the nearer). The renderer draws the true occlusion. Where the nearer body's limb
covers a fraction ``c`` of a pixel, the pixel holds ``c`` of the nearer body's light
and ``1 - c`` of whatever lies behind it, so the limb shows no dark outline against
the farther body, a ring, or the sky. The same fraction scales the light of a star
behind the limb. The renderer also
records the outcome in the render truth (``body_occlusion``): each body's
visible fraction and the angular extent of any hidden limb arc. This is
bookkeeping the test can read, not something the navigator sees.

The body model, :class:`~spindoctor.nav_model.nav_model_body.NavModelBody`, is
occlusion-aware. Each per-body model knows the other bodies' idealized geometry and explicit
nearer-or-farther depth order (``range_km`` in the sim; the inventory center
range under SPICE), and from that it drops the hidden limb and terminator
vertices from its predicted polylines, reports a ``visible_arc_fraction`` that
falls with occlusion depth, and trims the pixels that a nearer body covers whole out
of the ``BODY_DISC`` correlation template. A limb pixel of the nearer body keeps the
farther body's share of the light, as in the image. So a mutual-event limb scores like
the partial arc it is, and the disc correlator scores only against disc brightness
the image carries.
Nothing reads a truth key: the occlusion is derived from the same idealized
sibling geometry both models already hold.

Over 24 noise draws the limb fit lands 0.12 to 0.14 px from the planted offset on
grazing overlap and 0.18 to 0.19 px on half overlap, where it flags itself spurious on
every draw. The disc correlation lands on the maximum of its high-pass surface, 0.355 px
off on grazing overlap and 0.302 px on half overlap. Almost all of that error lies
along v, toward the Sun: both bodies shade with the default lunar-Lambert law, and the
navigator's Lambert template is biased on it (see :ref:`sim-photometric-laws`). On
Lambert bodies the same correlation lands 0.07 px off. The scenes hold their fused
errors, 0.317 to 0.320 px on grazing overlap and 0.302 px on half overlap, to bands.
These are statements about the simulated scenes, and real frames may differ: the sim
renders an idealized occlusion, which the true optics only approximate. On the deep scene
the far body's disc is over 90 percent hidden, so its ``visible_lit_fraction`` collapses
and its disc feature is dropped for low reliability. The far body's crescent still shows
beside the near body's limb, and the disc template, which holds only the near body,
leaves it out, so the crescent and the template bias pull the disc correlation 0.445 to
0.452 px off. The limb fit runs on arcs shown in the image, and the robust Tukey
biweight loss guards against a stray vertex. It lands 0.21 to 0.23 px off, but it flags
itself spurious on every draw, and the disc correlation alone sets the answer. The deep
scene holds that error to a band. All 24 draws of each scene are medium-tier
successes. The mutual-event scenes pin the arc fractions and offsets so a regression
toward hidden-arc lock-on fails loudly.

.. The deep scene's crescent is issue 1050; the template bias is issue 1110.

.. The deep scene's disc correlation error is tracked in issue 1050.

.. _sim-atmosphere:

Atmospheres (haze limb)
-----------------------

A body carrying an ``atmosphere`` block gains an exponential haze layer above
its surface (``atmosphere.py``), evaluated after the disc is shaded: the
on-disc haze dims the body's opaque paint and adds its own light, while the
above-limb glow is a translucent halo screen composited like the ring
system's -- background, rings, and stars behind it show through scaled by
``exp(-tau)`` with the glow added, and the body's mask / depth / occlusion
truth sees only the solid silhouette. The body then goes over its own halo by
how much of each pixel its outline covers, so a limb pixel shows the disc in
that fraction and the glow in the rest. Where limb relief dips inside the
reference ellipse, the uncovered pixels are sky seen through the haze column and
join the halo screen. The halo reaches out until its glow, and its dimming of a
full-scale background, both fall below 1e-5 of full scale, under a twentieth of
a 12-bit DN. So a bright forward-scattering haze fades into the sky instead of
ending in a step.

**The column.** A line of sight grazing the body at tangent altitude ``h``
(km above the reference radius) accumulates a tangent optical depth
``tau(h) = tau_ref * exp(-(h - ref_altitude_km) / scale_height_km)``, so
``tau_ref`` is the tangent optical depth at ``ref_altitude_km``. The renderer divides
each altitude by the km per pixel at the body, so a haze keeps its height on the body at
any range. A line of sight
that meets the disc crosses the slant column from the top of the haze down to the
surface: the vertical optical depth ``tau_vert`` (the surface tangent depth
divided by the grazing enhancement ``sqrt(2 pi R / H)``) over the cosine of the
emission angle. Toward the limb that cosine is replaced by an effective cosine
``sqrt(mu**2 (1 - c) + c)`` with ``c = 2 H / (pi R)``, which keeps the column
finite on a grazing path. At the limb it is ``sqrt(c)``, and the slant column is
then half the surface tangent depth, the near half of the column a line of sight
just above the limb crosses. The incidence angle takes the same correction. Both
angles are measured from the surface normal of the ellipsoid under the pixel.

A line of sight that passes the limb crosses the tangent column in two halves:
the near half, in front of the tangent point, and then the far half behind it.
Each half scatters light once as a column of half the tangent depth does, and the
far half's light reaches the camera through the near half's transmission
``exp(-tau / 2)``. The near half takes the same angles as the disc beneath it.
The far half shows only where the column is thin enough to see through, and its
light then comes mostly from just behind the tangent point, where the path runs
deepest, so it is lit as the limb point at that azimuth is. The light scattered
more than once belongs to the whole column.

**The reflectance.** The haze reflects sunlight as a plane-parallel layer of
finite optical depth over a black surface (``haze_scattering.py``)::

    I/F = (albedo / 4) * P * mu0 / (mu0 + mu) * f + M

Here ``P`` is the phase function at the scene's phase angle, ``mu0`` and ``mu``
the effective cosines of the incidence and emission angles, and
``f = 1 - exp(-tau (1 + mu / mu0))``, with ``tau`` the column along the line of
sight. The first term is the light scattered once, exact for such a layer, so a
thin column reflects ``albedo * P * tau / 4``. The image is in I/F, where a white
Lambert disc lit face-on is 1, and ``P`` averages 1 over the sphere; the ring
system's photometry uses the same factor of 1/4.

``M`` is the light scattered more than once. It comes from a numerical solution
of the radiative transfer equation for the same layer, by doubling and adding
(Hansen and Travis 1974): a layer thin enough to scatter only once is added to
itself until it is as deep as the column, with 24 directions in each hemisphere
and each Fourier term of the azimuth handled on its own. A haze like Titan's
sends most of its light within a few degrees of forward, which no practical set
of directions can follow, so the phase function's forward peak is first cut off
by the delta-M method (Wiscombe 1977) and the cut-off part treated as light that
went straight on. Only a term of the phase function that scatters forward has
such a peak, so a term that scatters backward keeps its first 48 Legendre moments
and gives up nothing to the cut. The cut layer's own single scattering is then
subtracted, since the exact single scattering above replaces it, in the manner of
Nakajima and Tanaka (1988) but with the unscaled albedo and depth.
Because the phase function enters every order, light scattered several times
through small angles keeps going forward, which is what makes a grazing,
high-phase view bright: the limb and the ring of light. Closed-form
approximations that treat the multiply scattered light as isotropic, or as a
two-stream flux, lose that forward light and leave the disc and the ring too
dark.

A scene has one phase angle, which fixes the azimuth between every pair of
cosines, so ``M`` is worked out once per haze and phase angle as a table over the
vertical depth and the two cosines, and each pixel reads it by interpolation.
The deepest layer in the table reflects within 0.3% of a deeper one, even at a
single-scattering albedo of 1, so every albedo a scene may set converges.
Against a Monte Carlo simulation of the same layer, with Titan's haze from 455
to 900 nm, ``M`` agrees within 4% at every geometry checked: from overhead to
grazing sun and view, from forward to backward scattering, and from thin layers to
semi-infinite ones. The whole reflectance agrees within 2%
(``util/titan_haze/check_multiple_scattering.py``).

**The phase function.** ``P`` is a Henyey-Greenstein function of asymmetry
``g``, or, when the block also sets ``g2`` and ``g2_fraction``, the two-term
function ``(1 - g2_fraction) * HG(g) + g2_fraction * HG(g2)``.

.. _sim-titan-haze:

**Titan's haze.** Instead of the column's keys, a block may say
``haze_model: titan``. The body then takes Titan's published haze, defined once
in ``titan_haze.py`` as a property of the body and a function of wavelength:

- a scale height of 45 km above 140 km (Doose et al. 2016), taken as the same at
  every wavelength since no variation is reported;
- an optical depth that follows the Huygens probe's power law,
  ``1.012e7 * lambda**-2.339`` above 80 km for ``lambda`` in nm (Tomasko et al.
  2008), carried up to 140 km and integrated along the tangent path there (14.3
  at 650 nm);
- the single-scattering albedo above 144 km and a two-term Henyey-Greenstein fit
  to the haze phase function, both at each Huygens wavelength from 430 to
  1078 nm (Tomasko et al. 2008), in a table that
  ``util/titan_haze/build_table.py`` builds and a test rebuilds.

The scene's filter picks the wavelengths: ``detector.filter``, or the camera's
clear combination when the scene sets none, read through the camera's
passband table. Each quantity is averaged over the passband weighted by the solar
flux times the transmission, the optical depth in its logarithm, since the limb's
height goes as the scale height times that logarithm, and the rest directly. Below
430 nm and above 1078 nm the table holds its end values.
The resolved block states the scale height and the reference altitude in km, so it does
not depend on the body's size or range. A body named ``TITAN`` takes the table's radii, and
the range sets how many pixels they span. The haze
is not modeled in
methane-band or methane-window filters, where methane absorbs the light or lets the
surface show through, so validation refuses a Titan haze in such a filter, in a
filter that puts more than a tenth of its light in the cores of the methane bands
at 619, 727, and 889 nm, in a filter that puts more than a quarter of its light
outside 430 to 1078 nm, and on a camera that has no passband table.

The haze reflects from the level where the tangent optical depth is 1, or from
the surface when the column is thinner than that. A thick haze therefore looks
like a sphere that much larger than the body: across the disc the brightness
varies as a haze layer's does, out to that sphere's edge, and beyond it the glow
falls off with the thinning tangent column. Beyond the edge, a pixel takes the
incidence angle of the edge point on the line from the body center through it,
measured from the surface normal there, so on an ellipsoid as on a sphere the
brightness carries smoothly across the edge.

**The surface beneath.** The disc's own shading is multiplied by the direct
transmission ``exp(-tau_vert * (1 / mu + 1 / mu0))`` of the sunlight coming in
and the light going out, with ``mu`` and ``mu0`` the effective cosines at the
surface. A haze one or two optical depths thick dims the surface, and one several
optical depths thick hides it.

**The solid limb.** Across the solid limb the near half of the column is the same
on both sides, and only what lies behind it changes: the lit surface just inside,
the far half of the column just outside. Both reach the camera through the near
half's transmission ``exp(-tau_s / 2)``, where ``tau_s`` is the tangent depth
at the surface. So the brightness steps across the solid limb by that
transmission times the difference between the two, plus the far half's share of
the light scattered more than once. The solid limb is hidden when that step is
small against the haze's own light: when ``exp(-tau_s / 2)`` times the brighter
of the lit surface and the far half is a few percent of the haze or less, or when
the two happen to match. At low phase the surface is lit nearly face-on and a
forward-scattering haze is dim, so it takes a much thicker column to hide the
limb than at high phase. Take a haze with a scale height of 8 px over an 85 px
body, and a tangent depth of 3 at the surface. At phase 150 deg the lit surface and the far half
nearly balance, and the brightness steps by under 1% across the solid limb. At
phase 40 deg the surface just inside the limb is several times brighter than the
haze just outside it, and the limb shows, as it does through a real haze that
thin. Titan's haze, about 340 optical depths deep along the tangent at the
surface, hides the solid limb at every phase.

``albedo`` is the haze's single-scattering albedo: it defaults to 0.6 and lies in
[0, 1]. It sets how bright the haze is against the disc and the sky,
independently of how thick it is. At 0 the haze adds no light: the halo still
dims what lies behind it, and the disc shows the surface through the column.

What the model leaves out: the surface is lit only by the sunlight that crosses
the column unscattered and seen only through the direct beam, so light bouncing
between the surface and the haze and light diffusely transmitted through it are
not rendered; the layer is plane-parallel, its curvature entering only through the
effective cosines; and each column is
evaluated at one point (where the line of sight meets the reflecting level, or
its tangent point) rather than integrated along the curved path. The last means
that at high phase the near side of a thick tangent path, which real sunlight
reaches only through the deep atmosphere behind the limb, is lit as fully as the
tangent point.

The brightness across the solid limb was checked against a reference that uses
none of the renderer's formulas (``util/titan_haze/check_solid_limb.py``): the
light the same haze scatters once, integrated along each line of sight through
the body's shell, with the sunlight reaching every point integrated through the
haze and cut off where the body shadows it, plus the lit surface seen through the
column. It leaves out the light scattered more than once, so it compares the step
across the limb rather than the brightness. For the haze above, with a scale
height of 8 px and a tangent depth of 3 at the surface, at phase 150 deg, the reference
steps by 1.0% across the sunward solid limb and the renderer by 1.3%. On the
anti-sunward side both show the dark night-side limb against the far half of the
column, lit from behind, which the reference puts at 0.008 just outside the limb
and the renderer at 0.010. At phase 40 deg
the lit surface makes the sunward limb show in both, and on the anti-sunward side
the renderer steps by 12%, all of it light scattered more than once, which the
reference leaves out. Under Titan's haze at 40, 60, and 155 deg neither steps by
more than 0.6%.

Compared with real frames of Titan, the rendered disc comes out darker at low and
moderate phase in some filters, and the forward ring of light somewhat fainter at
high phase. The instrument chapters give the comparison for their cameras, and the
published parameters are not adjusted to close it.

Four consequences follow:

- **A soft limb.** Above the reflecting level the glow fades as an exponential
  ramp, so the sharp edge becomes a soft glow whose apparent radius sits outside
  the reference radius. Because the glow scales with the phase factor, the ramp
  is brighter -- and the apparent limb sits further out -- at high phase than at
  low phase. That is the physical root of the Titan altitude-versus-phase
  problem.

- **A disc of haze.** Over a thick haze the disc is haze: its brightness follows
  the haze's own reflectance, limb-brightened where ``mu0 / (mu0 + mu)`` grows
  toward the edge, and the surface beneath does not show.

- **A terminator that wraps.** The haze stays lit past the terminator, its light
  falling as ``exp(-(e / delta)**2)`` with the solar depression ``e``, where
  ``delta`` is the horizon-dip angle ``sqrt(2 * H / R)`` (the solar depression at
  which a column one scale height up loses direct sunlight), floored at 0.05 rad
  for thin atmospheres. So the night side near the terminator brightens smoothly
  instead of cutting off at 90 deg incidence.

- **A ring of light.** A forward-scattering haze (``g`` > 0) peaks toward high
  phase, so at phase beyond about 150 deg the whole limb lights up and the
  crescent horns extend past the geometric terminator into a near-complete
  ring -- Titan's ring of light, which falls out of the same layer rather than
  being special-cased. An optional ``detached_km`` shell adds a second haze
  band at that altitude. The shell exists only above the limb: the on-disc
  haze column is shell-blind (a geometrically thin shell projected against
  the disc adds negligible slant contrast), so the shell appears solely in
  the tangent glow. The shell's depth follows ``tau_ref``, so validation refuses
  a shell beside ``haze_model``: on Titan's haze it would be about 15 tangent
  optical depths deep, where Titan's own detached layer is far thinner.

**Symmetry-breaking structure.** The layer above is exactly mirror-symmetric
about the image-plane line through the body center and the sub-solar direction:
one exponential column, one illumination weight, no azimuthal or hemispheric
structure. That is a problem for grading
:doc:`the haze solar-symmetry fit <dev_guide_techniques_titan_haze>`, which
measures pointing FROM that symmetry and would otherwise be scored against a
scene built from its own assumption. Six optional truth keys inside the same
``atmosphere`` block break it, and ``bodies/haze.py`` renders them, each with its own
render-level test asserting the effect is measurably present:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Key
     - Effect on the rendered haze
   * - ``axis_tilt_deg``
     - Rotates the haze's own illumination axis away from the geometric sun
       direction a navigator predicts, so the true mirror plane is not the
       predicted one.
   * - ``ns_falloff_ratio``
     - Scales the haze falloff length on one hemisphere only, blended across
       the equator -- a genuinely NON-affine difference between the two halves
       the mirror maps onto each other, which is what actually probes a Pearson
       score's blindness to an affine one.
   * - ``ns_asymmetry_amplitude``
     - Scales one hemisphere's brightness, blended across the equator: the
       affine counterpart the Pearson score is supposed to absorb. It is
       affine only poleward of the blend band described below, and only where
       the scaled half stays below saturation.
   * - ``sector_sharpness_gradient``
     - Scales the falloff length with azimuth around the limb, walking the
       detected limb ridge radially as a function of ray angle -- the
       sector-asymmetric edge-localization bias.
   * - ``interior_ramp_amplitude``
     - Adds a linear brightness ramp along the haze illumination axis inside the
       disc: ``+amplitude`` at the sunward limb, ``-amplitude`` at the
       anti-sunward one. In the committed Titan geometry, where the sun lies
       perpendicular to the polar axis, the ramp runs east to west. The
       north-south difference is a separate key, ``ns_asymmetry_amplitude``.
   * - ``cloud_blobs``
     - Adds Gaussian clouds on the disc, each ``{center_vu, sigma_km,
       amplitude}``.

The hemispheres are the two sides of the body's first semi-axis in the body
frame, so a scene that wants the hemispheric split to be the one the mirror maps
onto itself orients its illumination perpendicular to that axis.

The two hemispheric keys blend across the equator instead of switching there,
because a switch draws a seam across the halo along one image row and a real
haze changes continuously with latitude. Each is weighted by a cubic smoothstep
of the sine of latitude that is 0.5 on the equator and reaches 0 and 1 at
``HEMISPHERE_BLEND_HALF_WIDTH_DEG`` (10 degrees) south and north of it. The
latitude is that of the haze column a pixel sees: the pixel's own latitude on
the disc, and the latitude of the limb point beneath the line of sight above
it, so the weight is continuous across the silhouette. Poleward of 10 degrees
each key applies at exactly its stated value: ``ns_falloff_ratio`` multiplies
the falloff length by the full ratio over the positive-axis hemisphere, and
``ns_asymmetry_amplitude`` scales that hemisphere's brightness by the full
``1 + amplitude``, so there the two halves differ by a pure scaling wherever
the scaled half stays below saturation. Inside the band the multiplier is
``1 + (ratio - 1) * w`` or ``1 + amplitude * w`` for the weight ``w``, so a
ratio of one or an amplitude of zero leaves the haze untouched.

The render carries the brightness uncapped to the detector. A positive amplitude
therefore flattens the bright crescent only where the scaled brightness passes
the detector's full well, and there the two halves differ by the saturation
instead of a scaling, poleward of the band or not.

Inside the band ``ns_asymmetry_amplitude`` is not an affine control, and no
continuous blend can make it one. The mirror about the hemispheric split maps
latitude ``s`` onto ``-s``, and a pure scaling of one half needs every mirror
pair to differ by the same factor ``1 + amplitude``. On the mirror line the two
members of a pair are the same point, so a continuous multiplier gives them the
same value and their ratio is 1; the ratio reaches ``1 + amplitude`` only at
the band edge. Only a switch keeps the ratio constant, and a switch is the
seam. Where a scene puts the split along the sun axis, as the Titan truth
campaign does, the band covers the sunward limb a haze navigator scores on.
For a sphere seen with its axis in the image plane the band covers 22% of the
projected disc and 11% of the limb, together with the halo above that part of
the limb.

The 10 degree half-width is a sim-side modeling choice set by that cost. Over
the 27 of 40 clean Titan truth scenes that navigate both with and without an
``ns_asymmetry_amplitude`` of -0.35, the amplitude shifts the recovered
cross-track position by 0.004 pixels on average with a switch, 0.016 pixels
(largest 0.086) with a 10 degree band, and 0.031 pixels (largest 0.176) with a
20 degree band. At 10 degrees the
brightness change across the equator row of a 64 pixel radius haze is about the
same as across the rows beside it, a ratio of 0.95 to 1.03 where a switch gives
3 to 26; at 5 degrees the ratio for the brightness term rises to 1.24. The
band's pixel width scales with the body: about 0.17 of the radius each side of
the equator, 10 pixels at a radius of 55 and 87 at a radius of 500.

Every field is optional and the whole module is bypassed when a block sets
none of them: the haze then renders through exactly the scalar arithmetic above.
That gating is a performance contract, not only a tidiness one -- the per-pixel scale-height field
costs an array where the base haze costs a scalar, and ``test_sim_perf.py``
carries cold-render budgets for the structureless path.

The layer is a truth key: the navigator's predicted body (see
:doc:`dev_guide_navigation_models_body`) keeps a hard limb at the
reference radius and never learns the haze exists, so the soft rendered limb is
a deliberate model mismatch. A navigator that fits a haze-hidden disc as if it
were the solid body reads the haze's edge as the limb and recovers an offset
toward the sunlit limb whose size tracks the height of that edge above the solid
radius -- the ``atmosphere`` catalog scenes measure that bias and pin the
measured value. With Titan's haze the edge stands about 9 px above the 90 px
radius of the low-phase ``titan_haze_limb`` scene. There the disc correlation
lands 7.1 px off toward the sun, the limb DT fit 8.5 px off, and the blob
centroid 0.2 px off. On 20 of its 24 distinct draws the ensemble returns a
medium-tier success 7.02 to 7.43 px off, an error of 3.8 to 4.9 sigma, and the scene holds that error to a band.

The Titan scenes are exposed so that the haze's peak fills as much of the
detector's range as it does on real frames at a similar phase, and they carry
the camera's own read noise. The instrument chapters give the frames and the
levels.

Everything in this paragraph is about *body* navigation against a haze the
navigator does not model. The scenes that measure it carry a body named
``HAZEMOON`` precisely so they stay in that regime: a body named ``TITAN`` routes
to the haze model and
:class:`~spindoctor.nav_technique.nav_technique_titan_haze.TitanHazeNav`, which
is not haze-blind and measures something else entirely. The ``titan_haze`` scene
is the one that drives that technique; with Titan's haze it lands 0.95 to 1.01 px
off along the sun axis, toward the night side, an error that grows with the
rendered scale height. At high phase the haze is outright hostile: in
``titan_crescent_horns`` (155 deg) the haze hides the surface and the only light
is the ring of light, which peaks at 0.43 of a white disc lit face-on about 7 px
above the solid limb. The predicted
terminator arc is emitted but dropped by its feature reliability before any
technique runs (its reliability, computed as the SPICE-backed model does and
capped by ``sin(155 deg)`` = 0.42, scores 0.26 against the 0.30
``TERMINATOR_ARC`` threshold), and the haze-dragged blob centroid lands 53.70 to
53.71 px off. About 5% of the disc is lit, under the lit fraction the body model
needs before it emits a disc feature, so the disc correlation does not run. The limb
fit runs against the solid limb that the ring of light hides, lands 10.08 to
10.16 px off, and flags that answer spurious, and the frame fails on every draw, its
final confidence under the threshold. The noiseless sibling
``titan_crescent_horns_noiseless`` -- Poisson and read noise off, the same haze
and phase geometry -- pins both biases deterministically (blob centroid 53.71 px
off, limb fit 10.09 px off), so the ring of light alone drives them. The
haze evaluation is restricted to the bounding box of the body plus its halo (out
to a detached shell's reach), so its cost scales with that box rather than the
frame, and a body without an ``atmosphere`` block renders hard-limbed and
byte-for-byte unchanged.

.. _sim-ring-renderer:

The ring renderer
=================

The whole ring system of a scene is one ``ring_system`` block drawn by one
renderer (``rings/render.py``, with ``rings/plane.py`` and
``rings/optical_depth.py``): a list of radial optical-depth features
composed into a single tau map in ring-plane coordinates, projected through
the shared opening-angle geometry, lit by the single-scattering closed forms,
and composited over the body stack as a per-pixel transmission screen. The
navigator's predicted counterpart is geometric, not photometric -- it
rasterizes coverage templates and boundary polylines from the catalog orbits
of the features it is told about, through the same projection helpers, and
never sees a brightness. The key-by-key inventory lives in
:ref:`sim-ring-system`; this section describes the machinery behind it and
the measured navigation behavior the ``ring_system`` catalog scenes pin.

Feature kinds and the radial tau profile
----------------------------------------

Every feature contributes a radial tau profile anchored at its orbit radius
``r_e(lam)`` (which varies with longitude once the orbit is perturbed) and
the profiles compose by addition, clipped at zero:

- A ``ringlet`` carries its ``tau`` across a band of radial width
  ``width_km`` outward of the orbit radius; a ``gap`` is the same band as a suppression,
  carving tau out of whatever it overlaps -- so a gap is authored *into* a
  sheet, and its edges are the sheet's material ending, not a painted dark
  band.
- An ``edge`` is a one-sided step: a semi-infinite sheet bounded by its
  outer edge (``side: 'in'``, the B-ring-edge case) or its inner edge
  (``side: 'out'``). It is the cheapest way to author "the rest of the ring"
  behind a navigable boundary.
- A ``ramp`` is a linear tau transition across its band: one end sharp, one
  end fading to nothing. Only the sharp end is a fittable boundary; the
  faded end has no gradient to fit, and the navigator-side model emits no
  edge for it.
- A ``wave`` is a damped radial sinusoid launched at the orbit radius --
  a density-wave train riding on a sheet, alternating positive and negative
  tau lobes that shrink with distance. The profile exists only *outward* of
  the launch radius and is exactly zero inside it. That clamp is
  load-bearing, not cosmetic: the damping envelope is an exponential decay
  *downstream* of the launch radius, and evaluated on the wrong side it
  would grow without bound -- a formula for an infinitely bright artifact,
  not a wave. Physically the wave propagates away from the resonance that
  launches it; there is nothing upstream to draw.

Kind-specific shape keys are validated strictly (a ``width_km`` on an
``edge`` fails loudly) because a stray shape key would silently author a
different feature than intended. :ref:`sim-ring-system` tabulates which kind
takes which key.

Pixels that an edge crosses
---------------------------

The profiles change abruptly at their boundaries: both ends of a ringlet or gap,
the step of an ``edge``, the end of a ``ramp`` that carries the full ``tau``,
and the bend at the ramp's other end. When a boundary crosses a pixel, the
renderer splits the pixel along the radial direction at the boundary. It lights
each piece at that piece's own optical depth and averages the pieces by their
length. A pixel that is 30% covered by a tau 2 ringlet therefore shows 30% of
the ringlet's brightness and 70% of what lies beside it, and it passes the light
behind it in the same proportions. A pixel crossed by two boundaries is split at
both.

Mixing the optical depth instead, so that the pixel is drawn as a full pixel of
thinner ring, puts the edge in the wrong place. A ring's brightness levels off
as its optical depth grows, so a thinner ring is more than proportionally
bright, and the edge moves outward by up to 0.7 px on an opaque ring.

On an oversampled grid, the split covers one grid pixel and the box downsample
averages the grid pixels into each detector pixel, so an edge is averaged across
exactly one detector pixel. A lone edge lands within 0.002 px of its authored
radius, measured by the gradient centroid of the rendered profile. That holds
for optical depths from 0.2 to 5, at every position of the edge within its
pixel, at oversample 1 and 4, for both edge directions, for ringlet and gap
edges, and on inclined, rotated, and unlit rings. The half-brightness crossing,
found by straight-line interpolation between pixel centers, can't measure an
unblurred edge that finely: on a correctly drawn edge it still reads 1/12 px
(0.083 px) off when the edge sits a quarter of a pixel from a pixel boundary.

A footprint that is one straight interval along the radial direction holds where the
radius is nearly linear across the pixel. Near the end of a nearly edge-on ellipse it is
not: the pixel square straddles the minor axis, where the radius falls and rises again
across the square, and the interval puts the pixel's area at the wrong radii, so a thin
band loses intensity there. A straight footprint covers 76% of the geometric area of a
plane 0.1 px thick seen edge-on (2.4614 of 3.2314), 88% at 1 px thick, and 99.9% at 6 px
thick. The renderer therefore tests every pixel that a boundary or a ramp's band can
reach. It models the pixel's squared radius to second order from the neighboring pixels,
which is exact for an orthographic view, and integrates the pixel over its square when the
radius departs from its tangent line across the square by more than 2% of a footprint, or
by more than 2% of the width of a feature narrower than a footprint, which covers only
that fraction of the pixel. The footprint of such a pixel runs from the smallest radius in
its square to the largest, it is cut at the boundaries inside it, and each piece is
weighed by the fraction of the square at its radii instead of by its length. That fraction
is found by cutting the square into 512 columns and solving the model's quadratic along
each. A ramp pixel integrated this way takes 32 pieces per segment, because its pieces
weigh unequally. Integrating over the square covers 100.000001%, 100.000001%, and 100.03%
of the geometric area of the same three planes. The 2% limit on the departure bounds only
the error from the radius's curvature in a pixel that stays straight. The straight
footprint also spreads the pixel's area evenly along the radius, while a square crossed by
a linear radius whose gradient runs diagonally to the pixel's axes spreads it as a
trapezoid, so a boundary's coverage can differ by as much as 0.043 of the pixel (measured
with the gradient at 45 degrees) however straight the radius is. For each boundary of a
pixel integrated over its square, the largest error of the column sum observed over 3000
random pixels was 1.1e-4 of the pixel; that is an observed maximum, not a bound. The best
of three single-core CPU times for the twelve-feature budget scene's ring system is 1.25 s
at 512 by 512 and 5.17 s at 1024 by 1024, against 1.26 s and 6.42 s with the straight
footprint. The runs on that machine varied by as much as 60%, so the square integration
did not measurably raise the cost.

Across a ramp, the optical depth changes along the pixel, and brightness and
transmission don't change in proportion to it. So every pixel that a ramp's band
overlaps is integrated along its footprint. Between boundaries the optical depth
changes linearly, and each closed form is a sum of exponentials in it, so the
mean over each piece has an exact closed form too. The renderer evaluates the
optical depth at two points in the piece, which fixes the line, and takes the
closed-form mean. Where a gap pulls the summed optical depth below zero partway
across a piece, the piece is split where the line reaches zero, and the part
below zero emits nothing and passes everything. A ramp pixel that no boundary
crosses is integrated the same way, from its center value and the ramp's slope.
Against an exact integral, every pixel stays within 3e-10 of the peak for ramps
0.05 to 50 px wide with optical depths from 5 to 50, seen 0.05 to 2 degrees from
edge-on on either face, at oversample 1 and 4.

A propeller or a density wave that reaches a ramp pixel makes its optical depth
curve. There each piece is cut into equal lengths, and each is integrated as a
line. A propeller's pixels take 32 lengths per piece. A wave's pixels take the fewest,
up to 32, for which the line is meant to stay within 1e-5 of the wave's optical depth,
judged from the wave's amplitude, wavenumber, and damping at that radius. Where the cap
of 32 is reached, the line can be further off than 1e-5. A wave that
bends little across a pixel adds little to the ramp's cost. On a propeller with contrast 8 over a 0.5 px ramp with optical depth 3, the
pixel is 1e-5 off on the lit face and 5e-4 off on the unlit face, where brightness
curves most strongly with optical depth.

A pixel that no boundary crosses and no ramp overlaps is drawn at its center. A
density wave is point sampled there, and on an oversampled grid the box downsample
averages its point samples. Neither is an integral, and a wave whose wavelength
approaches a render-grid pixel aliases.

Integrating the crossed pixels costs time in proportion to how many there are. The
cost of a ramp pixel doesn't depend on the ramp's optical depth or on the viewing
angles. In CPU time for one 1024 by 1024 frame at oversample 4, the twelve-feature
budget scene renders its ring system in 1.9 s, against 1.8 s if every pixel were
drawn at its center. A system of 150 ringlets, each 0.7 px wide and 2.5 px apart,
takes 3.6 s against 2.7 s and needs 0.6 GB more memory, and one ramp 300 px wide
takes 1.9 s against 1.2 s and needs 0.6 GB more. A ramp whose whole band a density
wave reaches is the costly case, since the wave's bend sets how many lengths each
pixel needs: the same 300 px ramp under a wave 12 px long, damped over 150 px, takes
about 30 s, where it took 69 s when every pixel was cut into 32 lengths. A wave over
the same ramp that bends less takes a few seconds. Those pixels are integrated in batches, which
holds its memory to 3.9 GB.

The catalog orbit: m-modes and edge waves
-----------------------------------------

A feature's ``orbit`` is catalog knowledge -- the navigator predicts from
exactly what the renderer draws, unless a planted error (below) says
otherwise. The base is the mode-1 precessing ellipse (``a_km``, ``ae_km``,
``long_peri_deg``, and ``rate_peri_deg_per_day`` applied across
``time - ring_epoch``). Two perturbation families ride on it:

- ``modes``: radial modes with ``m`` from -90 to 90, each taking
  ``amp_km cos(m (lam - peri))`` off the ellipse's radius for ``m`` other than 0,
  and ``amp_km cos(peri)`` at every longitude for ``m = 0``, ``peri`` being
  ``peri_deg`` turned at the mode's ``pattern_speed_deg_per_day``. The modes'
  terms add. An ``m = 2`` mode
  is the classic two-lobed outer-B-ring edge shape; higher m gives the scalloped
  multi-lobed edges of resonantly confined ringlets. The mode longitudes
  live in the ring-plane frame (measured from the ascending node), so the
  lobes foreshorten correctly under an inclined view. A mode's ``peri_deg``
  is its own longitude, apart from mode 1's ``long_peri_deg``, and three
  things that move or bound mode 1 leave it alone: it turns only at its own
  pattern speed (``rate_peri_deg_per_day`` precesses mode 1 only), the planted
  ``orbit_error.delta_long_peri_deg`` doesn't shift it, and
  ``declared_orbit_sigma.sigma_long_peri_deg`` doesn't describe it.
- ``edge_wave``: a satellite edge wave -- the Daphnis/Pan signature -- a
  radial sinusoid whose azimuthal wavelength is an arc length and whose
  amplitude decays exponentially *downstream* of the perturbing moon's
  longitude ``lam0_deg``. The same upstream clamp as the radial wave applies,
  for the same reason: the decay envelope written as an exponential in
  downstream longitude grows without bound if evaluated upstream of the
  moon, so the longitude difference is wrapped into one forward turn.
  Immediately upstream of the moon the wave has then wrapped nearly a full
  orbit and carries a factor ``exp(-360 / edge_wave_damping_deg)`` of its
  launch amplitude -- the validator caps ``edge_wave_damping_deg`` at
  ``360 / pi``, about 114.59 degrees, bounding that wrap-seam residual at
  ``exp(-pi)``, about 4.3% of the launch amplitude -- which is
  the periodic statement of "the wave trails the moon, it does not lead
  it".

An orbit's ``inclination_modes`` are drawn on the image side only (see
:ref:`sim-ring-system`). Both families above are idealized, but the navigator predicts only one of them. The
catalog carries the m-modes. The navigator therefore predicts the same scalloped boundaries
the renderer draws. The catalog leaves out an ``edge_wave``. Only the renderer draws it. The
scene ``mmode_ringlet`` is drawn at 250 km/px, where the ring model emits zero features.
Its recorded status is ``conflicted``: the limb fit and the disc correlation disagree on
Saturn's shape. The disc correlation lands 1.961 px from the planted offset. The scene
does not test the m-modes. The scene ``edge_wave_gap`` fails with every technique skipped, so none runs on its edges.
The edge wave does not cause that failure. The two gap edges are too short in radial
extent to survive the gate on the annulus composite, with or without the wave.
The close-up scenes ``mmode_ringlet_closeup`` and ``edge_wave_gap_closeup`` are
regression fixtures of the same planted features in a 220 px frame, where the edge fit
runs. They test the radial modes and the scalloped edges.

.. _sim-ring-orbit-error:

Planted orbit error and the navigable subset
--------------------------------------------

A feature's truth-side ``orbit_error`` (``delta_a_km``, ``delta_ae_km``,
``delta_long_peri_deg``, and the hidden modes and edge wave described under
:ref:`sim-ring-system`) displaces the *rendered* feature off the catalog
orbit the navigator predicts from -- planted radial model error, the ring
analog of the body ephemeris-error axis. Real ring features are misplaced
relative to their published orbit solutions in exactly this way. The
idealized ``declared_orbit_sigma`` is the uncertainty the navigator is
*entitled* to know -- the error bars, never the drawn values. It feeds the
predicted edges twice: as the per-vertex radial sigma of the robust fit, and
as the fully-correlated orbit-uncertainty term the ring-edge technique adds
in quadrature to its reported covariance along the fit's radial direction
(see :doc:`dev_guide_techniques_ring_edge`).

The measured behavior on this axis stays deliberately uncomfortable, and the
``orbit_error_ringlet`` scene pins it. The scene draws the outer A ring and the
Encke gap at 20 km/px, in a 512 px frame centered on an ansa of the Encke gap, with every
orbit rendered 60 km (3 px) outward of its catalog orbit. At an ansa a radial
displacement of the edges is nearly a translation along the line of nodes. The robust
edge fit therefore locks onto a translation and absorbs the ephemeris error into the
recovered offset. The declared sigma widens the covariance enough to keep
the fused result out of the high tier, but it cannot remove the bias. The
scene's known-error check (``known_offset_error_px``) keeps that bias in view.

``navigable`` (default **false**) is the information boundary in miniature:
the filter drops non-navigable features from ``nav_params`` entirely, so the
rendered frame is full of ring structure -- sheets, gaps, wave trains -- the
navigator was never told exists, while the navigator's world contains only
the features flagged true. A surviving feature's flag is always true and
carries no hidden information. This is what makes a ring scene a false-lock
stress: the strongest edge in the image is frequently one the model does not
predict.

.. _sim-ring-thickness:

Vertical thickness and edge-on views
------------------------------------

Each feature has a vertical thickness, ``thickness_km``, which the system's own
``thickness_km`` supplies when the feature sets none, and the renderer turns them into one
number, the plane's thickness inclination: the sine of the least elevation above the ring
plane that the plane is drawn at. It is ``thickness / (2 R)``, with ``thickness`` the
largest thickness of any feature and ``R`` the largest ``a + ae`` of any feature's orbit
or its band's outer orbit. At that elevation the system's outermost ellipse has a minor
axis as wide as the thickness. The thickness is a scene setting, so a sweep can vary it. A
scene that leaves it out at both levels has a thickness of 0, and so does a system with no
feature. Their inclination is 0, a plane seen exactly edge-on then draws nothing, and a Sun
exactly in the plane lights nothing. Only a positive thickness turns the line on.

The inclination enters in two places.

- The observer's opening angle. A plane whose :math:`|\sin B|` is below the inclination is
  drawn at the inclination, on the same side of the plane, so a plane seen exactly
  edge-on is the system's ellipses squeezed to the thickness: a line whose width at the
  ring center is the thickness. The pixel-footprint integration of the renderer weighs each
  pixel by the part of it the rings cover, so a line thinner than a pixel still lights the
  pixels it crosses, in proportion to the area it covers. A plane at any larger opening
  angle is drawn at its own opening angle.
- The Sun's elevation. A Sun whose :math:`|\sin B_\odot|` is below the inclination lights
  the plane as if it stood at the inclination, since sunlight reaches the rim of the
  slab and little else. The plane stays drawn and is nearly invisible when the observer
  sees it at a larger opening angle: its single-scattering brightness falls in proportion
  to the Sun's elevation, so for Saturn's main rings the rim is about a millionth of the
  brightness the same rings have under a Sun 20 degrees above the plane, and the rings
  still dim the light behind them as their optical depth says. A plane seen or lit
  exactly edge-on takes the lit form of the photometry. When the observer and the Sun
  are both in the plane, both elevations are the inclination, and the line stays bright.

The thickness is the thickest feature's because the plane is drawn at one opening angle.
A thick F ring in a scene with the main rings therefore widens the whole line, including
the stretch that lies over the main rings. The renderer does not draw the extra width that
a feature's thickness adds to its own radial extent at an opening angle above the
inclination, where it is far smaller than a pixel at any scale a frame has (a thickness
of 100 m seen at one degree widens an edge by 6 km).

What navigation sees: an edge-on line constrains one direction, across the line, and
leaves the position along it open. An exactly edge-on ring system lacks a ring
plane in oops. The production ring model does not run, the ring techniques lack a
feature to fit, and the other techniques decide the offset. A frame at a small nonzero opening
angle gives the navigator a prediction. The rendered ring is drawn at that opening angle
only when it is above the thickness inclination. Below the inclination the ring is drawn
at the inclination, so its geometry can differ from the navigator's prediction.

Six calibrated Cassini frames taken within 0.006 degrees of the ring plane were rendered at
their real geometry and compared with the real cross-line profiles. At the real opening
angle the simulated line is as wide as the real one in the distant narrow-angle frames,
because the pixel and the camera PSF set that width. The line is 10 to 60 times too faint.
A thickness of about 50 km reproduces the width and peak of the lit B ring frame, but no
single thickness fits all six, and the unlit face seen near forward scattering is far too
faint. The thickness therefore has no default. The photometry that a real edge-on line
needs is missing from the simulator.

Saturn's rings are about 30 m thick. With ``R`` of 140,000 km, the thickness inclination
is about 0.000006 degrees, so the thickness changes only a frame seen or lit within that
angle of the ring plane. The renderer's floor on both elevations is
:math:`\sin B_{\min} = T / (2 R)`. A thickness large enough to change a frame at a
resolvable opening angle is a test setting, and the sweep ``ring_opening_angle`` walks the
opening angle itself.

The sweep measures the ring techniques' error and confidence at observer opening angles
from 0.25 to 5 degrees on the base scene ``dense_rings/a_ring_low_opening``, with the
thickness left out. The scene's Sun elevation follows the observer's opening angle, because
the scene fixes the Sun by its illumination and phase angles. Because the sweep leaves the
thickness unset, each frame is drawn at the opening angle predicted by the navigator. With a
thickness set, a frame seen closer to edge-on than the thickness inclination is drawn at that
inclination instead. The results and figure are in the simulator report.

.. Issue 1570

Azimuthal clutter, spokes, and moonlets
---------------------------------------

Two system-level truth blocks add non-navigable structure *crossing* the
features:

- ``azimuthal`` scales the emitted intensity only -- never tau, never the
  transmission screen -- because both of its members are
  albedo/illumination phenomena, not material density: ``modulation`` (a
  low-frequency brightness asymmetry, the self-gravity-wake signature)
  and ``spokes`` (a seeded field of
  azimuthally sharp, radially broad wedges drawn from the
  ``scene_radiance/ring_system/spokes`` stream; negative contrast gives the
  dark low-phase appearance). Stars behind a spoke are therefore *not*
  extra-attenuated: the material is unchanged, only its brightness is.
- ``moonlets`` embeds opaque discs at the ring's depth, each optionally
  carving a stylized ``propeller`` -- two partial-gap tau lobes straddling
  the moonlet radially and azimuthally. A moonlet is a blob/star confounder
  sitting exactly on the navigable features; the propeller adds the paired
  edge disturbance around it.

.. _sim-ring-catalog-scenes:

The catalog scenes carry clutter that is present and unmodeled. ``spoked_sheet`` (120 dark
spokes over the outer half of the B ring's width) recovers the planted offset from the
catalog edges alone. ``moonlet_propeller`` (an Encke-style non-navigable gap with a
bright moonlet at its center, plus a propeller moonlet in the sheet) returns an answer
from the catalog edges alone, but the answer lands 2.907 px from the planted offset, at
7.57 times its reported sigma. The cause of that error is not established. The
scene holds the fused answer to a band on the error.

The production ring model emits ring edges only when the ring plane's radial resolution,
averaged over the frame and its margin, is finer than its per-planet threshold, 25 km/px for
Saturn (``kmpp_threshold`` in ``config_310_navigation_feature_emission.yaml``, described in
:doc:`dev_guide_techniques_ring_edge`). At or above that threshold it emits one annulus and
no edges. The radial resolution is the image scale where the radial direction lies across
the line of sight, at an ansa, and coarser elsewhere on an inclined ring. Four ring scenes
are drawn at 20 km/px, each in a view centered on an ansa of the ring, and the production
model emits ring edges on each:

- ``planted_offset_ring``: the A ring's outer edge and the Encke gap, in a 512 px frame
  at a ring opening of 12 degrees. The three edges are nested hairpins whose normals turn
  through more than 90 degrees across the frame. The edge fit therefore constrains both
  axes. The planted offset is recovered from the edges alone.
- ``orbit_error_ringlet``: the same geometry at a ring opening of 15 degrees, with the
  catalog error described under :ref:`sim-ring-orbit-error`.
- ``spoked_sheet``: a 512 px frame at a ring opening of 12 degrees whose ansa view
  holds the B ring's outer edge at 280 px and the A ring's inner edge at 504 px, across
  the empty Cassini Division. The spokes are truth-side clutter inside the B ring.
- ``roll_ring_edges``: described with the camera-roll scenes.

Each scene's comment gives the geometry. Every radius in it is read from the ring
catalog.

.. _sim-ring-structure:

Structure around a single feature
---------------------------------

A feature's ``structure`` block varies that one feature around the ring. The block is
truth. The renderer draws it, the boundary filter drops it along with the feature's other
truth keys, and the navigator's ring model sees only the
catalog orbit. Longitudes are in degrees from the ascending node, in the same ring-plane
frame as the modes and moonlets.

- **Arc.** ``lon_start_deg`` and ``lon_end_deg`` limit the feature to an arc. The arc
  runs prograde from start to end, may pass 360, and is longer than 0 and shorter than
  360 degrees. Outside the arc the feature's optical depth is zero, so it is missing from
  the brightness and the transmission alike. ``lon_taper_deg`` (default 0) raises the
  optical depth from zero to full over that many degrees at each end, along a raised
  cosine, and the two tapers must fit inside the arc. Without a taper, an end is sampled
  at pixel centers and smoothed only by the render grid's box downsample. With one, the
  end fades over several pixels.
- **Clumps.** Each entry in ``clumps`` is ``{lam_deg, fwhm_deg, tau_gain}``: a gain in
  optical depth with a Gaussian profile in longitude. The feature's optical depth is
  multiplied by one plus the sum of the clumps' profiles. A clump changes the
  transmission as well as the brightness, and only near its own longitude. The gain is
  at least -1, and a gain of -1 empties the center of the clump.
- **Kinks.** Each entry in ``kinks`` is ``{lam_deg, fwhm_deg, amp_km}``: a
  radial bend of the feature's edges with a Gaussian profile in longitude. The amplitude
  is in km. A band's two edges bend together, so its
  width stays the same. The drawn orbit includes the kinks, and the navigator's orbit
  leaves them out, as it leaves out the inclination modes.
- **Populations.** ``clump_population`` and ``kink_population`` draw many clumps or kinks
  from ranges, and add them after the listed entries. A clump population is
  ``{count, fwhm_deg, tau_gain, lon_range_deg}``. A kink population is
  ``{count, fwhm_deg, amp_km, lon_range_deg}``. Each of ``fwhm_deg``, ``tau_gain``, and the amplitude is a pair, smaller
  value first, and each drawn value is uniform between the two. A width is above 0 and a
  gain is at least -1. ``lon_range_deg`` is optional and runs prograde like an arc, so it
  may pass 360, and ``[0, 360]`` is the whole ring, which is the default. Each entry draws
  its longitude, then its width, then its gain or amplitude. A feature draws its clumps
  and its kinks from two random streams of its own, seeded by the scene's ``random_seed``
  and the feature's position in the ``features`` list, so one scene always draws the same
  entries and adding spokes does not move them. The scene resolves the populations once,
  into listed entries, before the renderer, the kink radius check, and the frame's truth
  record read them. The truth record lists every drawn entry. Drawn kinks that push the
  drawn orbit to a radius of 0 or less are refused when the scene loads.
- **Brightness and spokes.** ``azimuthal`` takes the ring system's ``modulation`` and
  ``spokes`` blocks and applies them to this feature alone. They scale the feature's
  scattered light only. Its optical depth stays the same, and so does the light of any
  feature it overlaps. Each feature draws its spokes from a random stream of its own,
  seeded by the scene's spoke seed and the feature's position in the ``features`` list.
  Adding a feature at the end of the list keeps every other feature's spokes, and
  inserting one earlier changes the spokes of each feature after it. Spoke radii are in
  km from the planet's center, as in the ring system's block.

A ringlet, an envelope, and a ramp take every key. On an envelope, the arc and the
clumps weight its Gaussian or tabulated profile. On a ramp, they weight both the optical
depth and the slope, and the footprint integration across each pixel uses the weighted
slope. A gap takes an arc, clumps, and kinks, and with an arc it cuts the features under
it only along the arc. A gap refuses ``azimuthal``: it removes optical depth from the
features under it, so the light inside it comes from them. An edge is a single boundary,
and a wave is a train of waves launched from one. Both lack a radial band for an arc or
a clump to select, so they refuse the arc, ``clumps``, and ``clump_population``, and take
kinks, ``kink_population``, and ``azimuthal``.

The renderer applies the arc and the clumps in one place, a factor in longitude used by
every calculation of a feature's optical depth: the composed map, the footprint
integration, and the rings' shadow on the planet. A feature without ``structure`` skips
the factor and takes the same code path otherwise.

A pixel cut by a ramp is an approximation. The footprint integration averages the ramp's
optical depth across the pixel, but it reads the brightness of the features that overlap
there once, at the pixel center, as their mix weighted by optical depth. Where the ramp
overlaps a feature of a different brightness factor, the pixel's light is slightly off,
and the error grows with the ramp's slope across the pixel. The simulator report gives
the measured size under :ref:`sim-report-known-gaps`. Averaging the brightness mix across
the footprint as well would remove the error.


**Shadows between the rings and the planet.** The scene's ``sun`` block lights
the rings, and when the ring system gives its ``planet``, the Sun also casts
the shadows between the two (:mod:`spindoctor.sim.render.rings.shadows`).
Both shadows are cast in the ring frame, with the planet at the origin and its
equator in the ring plane. The planet, an oblate spheroid, blocks sunlight in
an elliptic cylinder that runs away from the Sun, and the planet's shadow on the
rings is where that cylinder meets the ring plane. With the Sun above or below
the ring plane, the cylinder meets the plane in an ellipse, so the shadow is the
half of that ellipse away from the Sun: as wide as the planet, and closed by a
rounded tip. The lower the Sun, the longer the shadow. For a spherical planet of
radius ``R`` with the Sun 30 degrees above the rings, the tip lies ``2R`` from
the planet's center. With the Sun in the ring plane, the shadow becomes a strip
whose straight edges run parallel to the direction away from the Sun, and at
ring radius ``r`` it spans ``asin(R / r)`` of longitude on either side of that
direction: wide close to the planet and narrow farther out. The shadow scales
the rings' emitted intensity by the lit fraction of each pixel and leaves the
transmission as it is, so the rings hide the scene behind them as much inside
the shadow as outside it.

The rings' shadow on the planet follows the ray from each visible surface point
toward the Sun. A point on the far side of the ring plane from the Sun keeps
``exp(-tau / mu0)`` of its light, where ``tau`` is the optical depth where the
ray crosses the ring plane and ``mu0`` is the sine of the angle between the
Sun and the ring plane, on either side of it. A pixel whose crossing spans a ring edge averages the attenuation over its
radial footprint, split at each edge, so a pixel 30% behind an opaque ringlet
keeps 70% of its light. The optical depth includes the propeller lobes, and
the rings lie in the ring plane: the height of an inclination mode is left out
of the ray's crossing. The surface point under each pixel is found along
the line that the planet's own view draws: from the camera when the planet is drawn in
perspective, or parallel to the viewing axis when it is drawn orthographically about its
center. The shadow then falls on the surface that is drawn. The Sun's rays are parallel in
both projections, so the planet's shadow on the rings differs between them only in where
each pixel's line of sight meets the ring plane, and the Sun is placed relative to the
line of sight to the ring center, so its phase angle holds at the ring center. Rings seen exactly
edge-on draw a line (:ref:`sim-ring-thickness`), and they still shadow the planet. With the
Sun exactly in the ring plane, the rings leave the whole planet in sunlight. They are
nearly invisible to an observer above the thickness inclination, while they still dim the
light from behind them, and the line stays bright when the observer is in the plane too.

``mixed_content/saturn_ring_shadow_wac`` puts the planet's shadow across the
far side of the C, B, and A rings on a WAC frame, with the Sun 20 degrees above
the lit face of the rings. Over 24 draws it is a success at medium tier every time.
``RingAnnulusNav`` lands 0.211 to 0.213 px off, and the fused answer 0.221 to 0.223 px. The navigator's production ring
model removes the shadowed pixels from its rendered image and mask. The ring edges it
samples for the edge fit are trimmed only where the planet hides them. Edges inside the
shadow stay in that fit.

.. _sim-dense-rings:

Saturn's rings at real scale
----------------------------

The ``ring_system`` scenes are small and clean: one or two features on black sky.
The ``dense_rings`` class draws Saturn's main rings the way a full-size frame
shows them. Each cataloged edge sits at its radius in the navigator's ring
catalog, converted to pixels at the scene's scale. The navigator is told only
about those edges, and structure it doesn't know about is drawn beside them.
Every scene renders with the camera's detector chain, a realistic exposure, a
realistic pointing error, and the camera's measured twist, with roll fitting
off as the cameras ship. A radial profile comes from a library frame after its
operator-verified pointing was applied, because a profile read from an
unnavigated frame carries that frame's pointing error. The scene's comments say
where every radius comes from and give its measured outcome. A scene that
navigates holds its answer to its known-error band; a scene whose techniques
disagree is returned as conflicted, and each technique's answer is held to its
own band instead (see :ref:`sim-expected`).

The instrument chapters list each camera's ring scenes and their measured
outcomes.

One scene, ``huygens_gap_catalog``, takes its features straight from the ring
catalog in km through the catalog importer, every radial and inclination mode
included, and a test holds the scene's features to the importer's output. It is
drawn in perspective from the scene's range, as a real camera sees it.

These frames take longer to render and navigate than the rest of the catalog,
most of it in the ring renderer at the oversampling the detector chain's blur
selects, so the class has its own test module, ``test_sim_dense_rings.py``.

.. _sim-perf-budget:

The render performance budget
=============================

A 512x512 scene with a whole-scene PSF plus the full detector stack at
oversample 4 must render in under 2 s single-core, and a 1024x1024
Cassini-class scene in under 8 s (``tests/integration/test_sim_perf.py``).
The harness holds four scene families to those budgets: a star field (the PSF
convolution on the oversampled grid and the electron chain), a frame
dominated by a large lit body with limb relief (the ellipsoid renderer's
working-grid shading with the relief tilt interpolated from the detector grid, see
:ref:`sim-shading-grids`), a smaller body of the same kind wrapped in a haze layer
(the haze and its halo screen on top of the body), and, at 1024x1024 only, a
twelve-feature ring system (the ring stage's cost as features are added). Each
check states the median CPU time of five cold renders of its scene on the
development machine, with huge pages and without them (see below), and the margin
each median leaves under the budget. The budget is a *cold-render* budget:
the render caches are cleared so the timed render pays the kernel-build and
compile costs a first render pays, while one-time non-render costs (the lazy
config-YAML load) are paid by an untimed warm-up first. The harness pins
itself: it sets the process CPU affinity to one core and caps every
BLAS/OpenMP pool to one thread via ``threadpoolctl`` for the duration, so an
unpinned numpy FFT cannot silently multithread and fake the budget. The
assertion reads CPU time on the pinned core -- far less load-sensitive than
wall time, though heavy memory-bandwidth contention can still inflate it by
roughly 10-25%, and by 40% or more while a parallel test battery saturates
every core -- and takes the best of up to three cold attempts, passing as
soon as one meets the budget. That absorbs transient contention but not the
sustained kind, so ``scripts/run-all-checks.sh`` excludes the budget file
from its parallel pytest run and executes it as a dedicated serial step
afterwards; run it the same way when measuring by hand. A breach across all
attempts on an otherwise-quiet host is reported and investigated, not
blessed by raising the budget.

On an oversampled 1024x1024 frame, one frame-sized array of 64-bit floats holds
about 140 MB, and on Linux a new one can cost more than the arithmetic that fills
it. NumPy asks the kernel to back large arrays with huge pages. On a machine whose
memory is fragmented, the kernel's answer can stall each first write to a new array
and charge the wait to the render as CPU time. :ref:`thp-defrag` describes the stall
and the two ways to remove it. A new 140 MB array then took 0.12 to 0.25 s to fill,
against 0.015 s to write the same values into an array that already existed, and the
ring scene spent more than half of its render time this way.

So the renderer builds its large maps in place, with NumPy's ``out=`` arguments and
in-place operators, and works over large regions a strip of rows at a time, which
keeps each temporary to a few megabytes. A plane that starts as zeros comes from
``np.zeros``, whose pages the kernel supplies already zeroed, so only the part a
render writes is touched. Each in-place step keeps the operation and the operand
order of the expression it replaces, so the result is the same to the last bit.
``tests/spindoctor/sim/test_sim_inplace_forms.py`` compares each such form with its
plain expression, and ``util/render_identity/render_digests.py`` digests every
committed render, so a change meant to keep every render as it was can show that it
does. A render's CPU time still depends on the state of the host's memory as well as
on its load.

Scene ingredients
=================

The panels below are rendered by ``python -m util.sim_reports.sim_doc_images``
(see :ref:`sim-png-export`); each isolates one ingredient.

.. figure:: _sim_images/ellipsoid_body.png
   :width: 45%
   :align: center

   Ellipsoidal body (lunar-Lambert, moderate phase). ``semi_a_km`` is half the
   vertical extent, and ``semi_b_km`` is half the horizontal extent.

.. figure:: _sim_images/mesh_body.png
   :width: 45%
   :align: center

   Irregular polyhedral-mesh body of the same semi-axes at a three-axis pose.

.. figure:: _sim_images/mesh_body_gouraud.png
   :width: 45%
   :align: center

   The same mesh body at the default 16 by 32 tessellation under ``gouraud``
   smooth shading. The shading hides the facets inside the silhouette, while the
   silhouette itself stays a polygon. The panel above uses 64 by 128 and flat
   shading.

.. figure:: _sim_images/body_craters.png
   :width: 45%
   :align: center

   Ellipsoid with procedurally generated craters.

.. figure:: _sim_images/crescent_body.png
   :width: 45%
   :align: center

   High-phase (130 deg) mesh body rendered as a thin lit crescent.

.. figure:: _sim_images/topographic_limb.png
   :width: 45%
   :align: center

   A lit ellipsoid with a limb-relief field: the silhouette follows the relief
   surface's ragged outline, and the relief normals shade every slope across
   the disc.

.. figure:: _sim_images/ragged_terminator.png
   :width: 45%
   :align: center

   A high-phase crescent with limb relief: slopes facing the sun stand out,
   slopes facing away and the terrain's cast shadows break the crescent up, and
   the terminator turns ragged.

.. figure:: _sim_images/haze_limb_body.png
   :width: 45%
   :align: center

   An atmospheric body (see :ref:`sim-atmosphere`): the haze softens the limb
   into an exponential ramp that reaches past the geometric edge, and the
   terminator brightens instead of cutting off. The haze is thin enough that the
   lit surface, and its limb, show through it (see :ref:`sim-atmosphere`). On the
   night side the limb also steps up by about 12%, all of it light scattered more
   than once, and that step remains. The navigator still predicts a hard limb at
   the reference radius.

.. figure:: _sim_images/haze_crescent_horns.png
   :width: 45%
   :align: center

   The same haze at phase 150 deg: forward scattering lights the whole limb and
   extends the crescent horns past the terminator into a near-complete ring of
   light. Here the far half of the haze column, lit from behind, makes up for the
   lit surface, so the solid limb does not show.

.. figure:: _sim_images/banded_transit.png
   :width: 45%
   :align: center

   A banded planet disc with a storm oval, a bright transiting moon, and its
   cast shadow -- the sharp circular false crater the disc techniques must not
   chase.

.. figure:: _sim_images/mutual_event.png
   :width: 45%
   :align: center

   A mutual event: the nearer body occludes part of the farther one. The
   navigator drops the hidden arc from the farther body's predicted limb and
   trims its disc template, so each feature describes only what the image shows.

.. figure:: _sim_images/rings.png
   :width: 45%
   :align: center

   Two ring_system ringlets (the outer one eccentric) lit by the
   single-scattering tau photometry.

.. figure:: _sim_images/ring_edge_wave_gap.png
   :width: 45%
   :align: center

   An inclined ring system (B = 50 deg): a gap carved into a sheet, its edges
   scalloped by a satellite edge wave. The wave starts near the left side of the frame
   at the perturbing moon's longitude and damps to under a pixel before the right side.
   Its amplitude and damping length are planted so that the frame holds the whole wave.

.. figure:: _sim_images/ring_mmode.png
   :width: 45%
   :align: center

   The B ring's outer edge under inclined projection, with the whole ring in the frame.
   The m = 2 to 6 modes of the catalog orbit are planted far above their real amplitudes
   so that the lobes read by eye against the circular, concentric Cassini Division
   ringlet. Both sides evaluate the same modes.

.. figure:: _sim_images/ring_spokes.png
   :width: 45%
   :align: center

   Dark seeded spokes crossing a navigable band: azimuthally sharp,
   radially broad intensity clutter the navigator is never told about.

.. figure:: _sim_images/ring_moonlet_propeller.png
   :width: 45%
   :align: center

   A bright moonlet at the center of a non-navigable gap, a blob and star confounder
   that sits on the ring, and a second moonlet in the sheet whose propeller carves
   two partial-gap lobes. The lobes show only where the sheet has material.

.. figure:: _sim_images/ring_planet_shadows.png
   :width: 45%
   :align: center

   A planet and its rings on a Cassini WAC frame, drawn in perspective from 20 degrees
   above the ring plane with the Sun at a phase angle of 50 degrees. The rings read at
   less than a quarter of the level of the planet's sunlit side, where the detector
   saturates. The planet is lit from the
   right, so its shadow falls across the far side of the rings to its left and cuts each
   ring short at a different longitude. The rings shadow the planet in a dark band just
   south of them.

.. figure:: _sim_images/star_field.png
   :width: 45%
   :align: center

   A star field of flux-normalized point sources spread across the frame.

.. figure:: _sim_images/multi_body.png
   :width: 45%
   :align: center

   Multiple bodies (ellipsoid and mesh) at different sizes, depth-ordered by
   ``range_km``.

.. figure:: _sim_images/body_and_stars.png
   :width: 45%
   :align: center

   A body against a scattered star field.

.. figure:: _sim_images/detector_noise.png
   :width: 45%
   :align: center

   Detector model: read + shot noise, sparse cosmic-ray spikes (bright) and
   missing-data dropouts (dark).

.. figure:: _sim_images/telemetry_loss.png
   :width: 45%
   :align: center

   Structured telemetry loss: whole missing lines and partial-line dropouts
   across the disc.

.. figure:: _sim_images/stray_light_gradient.png
   :width: 45%
   :align: center

   A linear stray-light gradient behind a body.

.. figure:: _sim_images/composite_scene.png
   :width: 45%
   :align: center

   A composite frame: a mesh moon, a ring, and a star field.

.. _sim-scene-formats:

Scene format (schema version 2)
===============================

A scene is a single YAML file whose fields are the flat runtime ``sim_params``
keys the renderer consumes, so a validated scene file *is* the ``sim_params``
dict with no translation layer. The current ``schema_version`` is **2**; the
validator rejects any other version, and any file that turns up with an older
version is converted, not accommodated.

The scene catalog (:mod:`spindoctor.sim.scene`) is the durable test artifact, laid out
as ``tests/integration/sim_scenes/<scene_class>/<scene_name>.yaml`` (the
directory is the registry). :func:`spindoctor.sim.scene.io.load_sim_scene` parses and
validates a file and returns the flat ``sim_params`` dict the renderer consumes;
the GUI's "Save Scene (YAML)" / "Load Scene (YAML)" buttons read and write the
same format via :func:`spindoctor.sim.scene.io.save_sim_scene`; and programmatic
scene authors -- the calibration-campaign generator
``util/calibration/scene_gen.py`` and the doc-gallery definitions in
``util/sim_reports/sim_doc_images.py`` -- validate their in-memory dicts
through the same core, :func:`spindoctor.sim.scene.validate.validate_sim_params`. Every
render calls it too, so a dict that skips this step is still checked before it
renders.
Validation is strict: an unknown key at the top level or inside a ``bodies``,
``stars``, or ``ring_system`` entry fails loudly, so a typo cannot silently
render the default scene.

The validator is :func:`spindoctor.sim.scene.validate.parse_scene`. It checks the
mapping and returns the typed scene, :class:`spindoctor.sim.scene.truth.Scene`, a set
of frozen dataclasses on the schema core (:mod:`spindoctor.schema`). Each field states
its key's type and range in its annotation and the rest in its declaration
(:mod:`spindoctor.sim.scene.declare`): its side of the information boundary, what it
means, what a scene that leaves it out gets, and the editor's control for it. A
typed block reports every problem it finds at once, one line each, as
``source: key.path: message``. The detector and noise keys that a camera's instrument
entry also states take their types from the entry's declarations
(:mod:`spindoctor.sim.instruments.schema_detector`): a scene and the catalog accept the
same range for each. The rules that read the instrument catalog, such as whether
the camera catalogs a scene's gain state, are in
:mod:`spindoctor.sim.scene.rules_detector`. The ``instrument_config`` keys take their
types from the navigator's camera block (:mod:`spindoctor.config.sections_camera`), and
the rules that read the scene's camera are in
:mod:`spindoctor.sim.scene.rules_instrument_config`. The rules that compare one body
with another, and the rule that reads the camera's passbands for a body that takes
Titan's haze, are in :mod:`spindoctor.sim.scene.rules_body`. A rule within one typed
block, such as a ring feature's orbit error leaving its drawn orbit closed, is on the
block's type. The ``artifacts`` block's mode maps take their types from the
artifact-mode registry (see :ref:`sim-artifact-framework`), and the rules that read the
camera's offered modes are in :mod:`spindoctor.sim.scene.rules_detector`. The mapping
stays the scene's saved form: a key the scene leaves out stays out, and is None in the
typed scene.

The scene classes (for example ``algorithmic_invariants``,
``phase_sweep_regular_body``, ``phase_sweep_irregular_body``, ``range_sweep``,
``noise_sweep``, ``multi_body_geometry``, ``regression``, ``artifact_sweep``,
``star_confounder``, ``ring_system``, ``expected_fail``, ``full_frame_cameras``,
``mixed_content``, ``dense_rings``, ``mixed_defects``, ``camera_roll``) scope what
each scene is testing and are enforced by the structural test. The scene README at
``tests/integration/sim_scenes/README.txt`` documents the schema alongside the
code.

The ``mixed_content`` scenes put two kinds of content in one realistic frame, as
many real frames do: stars with a body whose predicted position is wrong, stars
with a crescent, a moon in front of a ring sheet, and a distant Saturn with its
rings. Each kind of content gets its own answer from its own techniques, and the
navigator then has to reconcile those answers. Reconciling answers from different
kinds of content is the main job of the step that combines the techniques'
results.

A complete YAML scene reads as follows. It is a noisy Cassini NAC frame with the A ring
of Saturn, the ring system's planet, a couple of stars, and a planted offset that the
navigator must recover:

.. code-block:: yaml

   schema_version: 2
   scene_name: example_scene
   instrument: coiss_nac
   size_v: 220
   size_u: 220
   random_seed: 42
   exposure_sec: 1.0
   bodies:
     - name: SATURN
       center_v: 110.0
       center_u: -6688.0
       semi_a_km: 54364.0
       semi_b_km: 60268.0
       semi_c_km: 60268.0
       sub_observer_lat_deg: 12.0
       rotation_z: 180.0
       range_km: 3333304.0
   sun:
     illumination_angle: 25.0
     phase_angle: 40.0
   ring_system:
     planet: SATURN
     range_km: 3333304.0
     geometry:
       center_v: 110.0
       center_u: -6688.0
       opening_deg_obs: 12.0
       node_deg: 0.0
     features:
       - name: A_RING
         kind: ringlet
         tau: 2.0
         width_km: 14720.013
         navigable: true
         orbit: {a_km: 122050.077}
   sky_counts: {density_factor: 40.0}
   stars:
     - {name: S1, v: 30.0, u: 60.0, vmag: 6.0}
     - {name: S2, v: 180.0, u: 150.0, vmag: 7.5}
   artifacts:
     instrument_defaults: [noise]
   offset_v: 1.43
   offset_u: -0.61

The ``schema_version`` and ``scene_name`` keys are metadata the renderer
ignores; ``scene_name`` must equal the filename stem. Every other key is a flat
``sim_params`` field consumed directly by the renderer.

**Boundary classification.** Every key carries an information-boundary side
(see :ref:`sim-information-boundary`): *idealized* keys reach the navigator
through ``obs.nav_params``; *truth* keys are readable only by the image-side
renderer. The :doc:`dev_guide_simulator_scene_schema` page and the tables below
state each key's side. A key of a typed block takes its side from its declaration. A
body, star, or ring key added without a classification fails the import-time
completeness assertion in :mod:`spindoctor.sim.scene.boundary`, so every schema change
extends the boundary in the same change.

.. _sim-pixel-convention:

Every position in a scene is a pixel corner
-------------------------------------------

The two coordinate systems and the half pixel between them are described in
:ref:`coordinate-systems`. A scene states every position that places something
in it in **pixel-corner coordinates**: a star's ``v`` / ``u``, a body's
``center_v`` / ``center_u``, and the ring system's ``geometry.center_v`` /
``center_u``. The conversion happens where the renderer deposits into an array
cell, and a scene author never applies it.

``tests/spindoctor/sim/test_scene_position_contract.py`` holds the whole chain to
that rule. A star, a lit body, a Titan with its haze, and a face-on ringlet, each
stated at ``(60.5, 60.5)``, must render centered on array pixel ``(60, 60)``. Each
simulated navigation model must also predict its object on that pixel: the body's
``BODY_DISC`` and ``BODY_BLOB`` centers and the Titan limb center, all pixel
centric in the extended FOV. The production ring model reports the frame center for
its annulus. The ringlet is therefore checked only through its painted template. The body disc
and ring annulus templates must be painted on that pixel: each template's centroid,
placed at its bounding box, lands on the rendered centroid.

The scene's displacements need no conversion: the planted ``offset_v`` /
``offset_u``, the ``star_smear`` vector, a planted
``catalog_error_v`` / ``catalog_error_u``, and a companion's ``sep_px``.

.. _sim-planted-roll:

**The planted roll** is a roll of the camera about its boresight. A scene describes
what the unrolled camera would see, and the roll turns everything in the field of
view by the same angle, in the same direction, about **one** point: the boresight,
which is the frame's center ``(size_v / 2, size_u / 2)`` in that same convention
after the planted offset has moved the camera. A positive roll turns from ``+v``
toward ``+u``, carrying a point at ``(dv, du)`` from the center to
``(cos * dv - sin * du, sin * dv + cos * du)``. That is the rotation the star fit
``similarity_transform_fit`` in ``nav_technique/_star_helpers.py`` reports and the
rotation the edge fits apply to their model, so the rotation the navigator
recovers equals the planted roll. The navigator never learns the roll:
``offset_rotation_deg`` is a truth key, so the navigator's models predict the unrolled
scene.

The planted ``offset_v`` / ``offset_u`` is the boresight's pointing error ``d``, and
it stays the truth for the navigator's translation. Measured from the frame center,
an object the scene puts at ``x`` therefore lands at ``R (x + d)``, where ``R`` is the
roll. The renderer computes this as ``R x + R d``: it turns each star, body, the
ring system, and the ``sky_counts`` background field about the frame center, then
moves all of them by the offset turned by the roll
(:func:`~spindoctor.sim.render.roll.boresight_shift`). The scene radiance stage
computes that shift once and hands the same one to every object, so they all turn
about the same point. Turning about the frame center and adding the offset unturned
would put every object ``(R - I) d`` from where it belongs: the same shift for every
object, ``2 |d| sin(theta / 2)`` long and nearly at right angles to the offset. The
sky's random draw does not depend on the roll or the offset, so the same stars move,
and a star the shift carries into or out of the frame or its margin is kept or
dropped by where it lands.

The roll turns:

- catalog star positions, body centers, and the ring system's center about the
  boresight;
- each body about its own center by the same angle: its outline, the side its light
  comes from, and everything drawn on it (craters, relief, albedo texture, bands and
  storms, transiting moons and their shadows, and the haze with its clouds);
- the ring system, through its ``node_deg``, with every feature and azimuthal pattern
  on it;
- the ``star_smear`` track, each star's companion offset, and its catalog error;
- the whole-scene and per-class motion smear in the ``optics`` block. Smear is the
  scene drifting across the detector during the exposure, so its direction is a
  direction in the field of view and turns with it;
- a linear stray-light ramp. The ramp rises toward a bright source beyond the field
  of view, and rolling the camera turns that source's direction on the detector. The
  ramp does not move with the offset, so only its direction
  turns: the rolled ramp is the unrolled ramp turned about the frame center, with the
  same slope and the same value there. Where the turned frame reaches past the span
  the unrolled ramp was scaled to, the ramp continues the same line, and where that line falls
  below zero it is clipped to zero, since light is never negative;
- the ``sky_counts`` background field. The turned frame also shows sky beyond the
  unrolled frame's corners. The sky beyond the frame is drawn in fixed tiles at the
  same density, each from its own stream, and the rolled sky is the unrolled sky
  turned with the frame. A star is drawn when its light lands on a pixel of the frame
  or of the margin the optics stage reads (see :ref:`sim-frame-margin`), rolled or
  not, so a roll too small to carry a star across the margin's outer edge draws the
  same stars as no roll. The offset turned by the roll then moves each star, as it
  moves every other object, and the tiles drawn are those that hold the stars it
  carries onto the frame or margin.

:mod:`spindoctor.sim.render.roll` does the turning for bodies. Three angles run
against the roll, so the roll subtracts from them. ``rotation_z`` turns the grid an
ellipsoid is sampled on, so the drawn outline turns by ``-rotation_z``. The Sun's
``illumination_angle`` is measured from the top of the image toward ``+u``, so the
light direction ``(-cos, sin)`` turns by ``-illumination_angle``. A mesh body's pose is
``Rz @ Ry @ Rx`` in camera axes ordered ``(u, v, depth)``, so its line-of-sight angle,
the third entry of ``pose_euler_deg``, is the outermost rotation, and a ``+v`` toward
``+u`` turn is a negative ``Rz`` there. An ellipsoid's ``sub_observer_lat_deg`` stays
as it is, since turning the camera about its line of sight never changes the point on
the body below the observer. Craters are drawn on the image grid rather than on the
body, so the ellipsoid renderer lays them out where the unrolled body
does, on the frame or plane the unrolled body's canvas uses, and turns each center
onto the rolled one. A scene author writes every angle for the
unrolled camera and never adjusts one for the roll.

Moving the pivot displaces every rendered position by ``(I - R) d`` for a pivot moved
by ``d`` -- a rigid shift of the whole field of magnitude ``2 |d| sin(theta / 2)``, the
same near the center as far from it -- so pivoting the star field half a pixel from the
bodies would tilt the star solution against the body solution by that amount at every
star.

The camera's own optics stay put: the PSF, the distortion, the ghosts' shifts, and the
radial stray-light bump are optical properties of the camera rather than of the field
of view. The two centers inside the ``optics`` block -- ``distortion.center_v`` /
``center_u`` and ``stray_light.center_v`` / ``center_u`` -- follow the pixel-corner
rule too, though each sets where a whole-frame field is centered rather than where an
object sits. Both are stated as pixel corners and both convert the same way, and both
render where the scene wrote them whatever the roll.

``tests/spindoctor/sim/test_sim_roll_turns_scene.py`` holds the renderer to this. For
each quantity that turns, a +90 degree roll must render the unrolled frame turned a
quarter turn. An ellipsoid's outline and a smear track look the same after a half
turn, so a 30 degree roll must turn each by 30 degrees, and it must turn a half-lit
sphere's light the same way. On a frame twice as wide as it is tall, where only one
of the two renders draws a long cratered body on the frame, a +90 degree roll must
still render the unrolled frame turned wherever the turn maps the frame onto itself.
On a frame wider than it is tall, a linear stray-light ramp rolled 37 degrees must
equal the unrolled ramp turned and clipped at zero, and a roll must leave the ghosts
and the radial stray-light bump where they were.

Scene parameter reference
=========================

Top-level fields
----------------

A scene either sets a key or leaves it out to take its default. The
:doc:`dev_guide_simulator_scene_schema` page lists every key of every block, with its
type, range, default, side, and meaning: the top level, the ``optics``, ``detector``,
``noise``, ``spk_error``, ``real_frame``, ``artifacts``, ``instrument_config``, ``sky_counts``, ``sun``, and
``expected`` blocks, each artifact mode's map, a ``bodies`` or ``stars`` entry, and the
``ring_system`` block with each kind of feature. The page is generated from the scene's
types when the documentation is built, and lists exactly what the validator accepts.
The bodies, the stars, and the ring system also have sections of their own,
:ref:`sim-body-params`, :ref:`sim-star-params`, and :ref:`sim-ring-system`, and so do
``artifacts`` (:ref:`sim-artifacts-block`) and ``expected`` (:ref:`sim-expected`). How ``instrument_config`` merges over the navigator
block is in :ref:`sim-instrument-config`.

``sky_counts`` (truth) sets the background-sky star field: ``a`` and ``b`` set the
cumulative count law ``log10 N(<m) = a + b*m`` per square degree (by default the law
at galactic latitude 30 degrees, see :ref:`the count law <sim-sky-count-law>`),
``galactic_latitude_deg`` sets the pair from the law at that latitude instead,
``density_factor`` scales the count (1 leaves it unscaled), and ``diffuse_e_per_px`` adds an
optional flat diffuse-sky floor in the detector's native point-source unit (electrons
per pixel on a CCD, DN per pixel on the Voyager vidicon). ``bright_limit_vmag`` draws only
the stars fainter than that magnitude; a twin of a real frame sets it to the catalog's
faint limit, so the law adds the stars missing from the catalog. The sky stars are
contaminants: the navigator receives no catalog for them, and they render through the
same flux and point-mass path as catalog stars.

``noise_seed`` seeds the detector's per-frame noise alone; the scene, the telemetry
losses, the fixed pattern, and the artifact-mode activations stay on ``random_seed``
(see :ref:`sim-stage-pipeline`). ``offset_rotation_deg`` turns everything in the field
of view about the boresight, as :ref:`the planted roll <sim-planted-roll>` describes.

.. _sim-camera-projection:

The camera projection
---------------------

The scene's ``camera_projection`` is ``auto`` (the default), ``perspective``, or
``orthographic``. It decides the drawing of every body, haze layer, mesh, and ring system
alike. An object in perspective is seen by a pinhole camera that stands one focal length
from its center. The focal length is the reciprocal of the frame's angular pixel scale,
in pixels. An object in the orthographic view is drawn about its own center, as a camera
infinitely far away draws it.

Under ``auto`` each object is drawn in perspective when 1.6 times its gap bound reaches
the cutoff. The gap bound is the closed-form estimate
``R * (tan(theta)**2 + R / (2 * focal))`` of how far the perspective view moves the
object's drawing from the orthographic one, in pixels. Here ``R`` is the object's largest
reach, and ``theta`` is the angle of the object's center off the optical axis. A ring
system's reach is the largest reach among its navigable features. A system without a
navigable feature has a reach of zero and is drawn orthographically under ``auto``. The
cutoff is half of a fine pixel. A fine pixel is one pixel of the default anti-aliasing
grid, a quarter of a detector pixel along each axis. The cutoff is therefore 0.125
detector pixels whatever grid the scene's ``anti_aliasing`` or ``oversample`` selects. A
scene that asks for ``orthographic`` draws a ring system orthographically as well. Oops holds the ring plane of a
pinhole camera under ``auto`` whichever drawing the rule picks, because the rule picks the
orthographic one only where the two differ by less than the cutoff. A scene that asks for
``orthographic`` and has a navigable ring feature is refused, because the navigator would
predict that ring from a plane the drawing does not match.

The observation registers every body in oops through one path, a flat field of view and an
ellipsoid surface, with the focal length from the frame's plate scale, as a real frame
has. A polyhedral mesh is registered as the ellipsoid of its semi-axes, so a mesh and an
ellipsoid share the projection. Oops sees a body as a pinhole camera does, whatever the
scene's ``camera_projection`` is. A scene that asks for ``orthographic`` draws the body
orthographically, and the navigator's outline of the registered ellipsoid then differs
from the drawing by the gap between the two views. A mesh body carries the same caveat as
an ellipsoid. The occluders of other bodies and the haze model's contaminant boxes take
the navigator's view, which omits a body's atmosphere.

.. _sim-body-params:

Body parameters
---------------

Each entry of ``bodies`` is a mapping. The :doc:`dev_guide_simulator_scene_schema` page
lists every key of a body entry and of the blocks inside it, with its type, range,
default, side, and meaning. Every body sets ``range_km``, and a body missing from the
body-shape table sets ``semi_a_km`` and ``semi_b_km``; every other key may be left out.
The geometry, lighting, physical scale, and pose are idealized. The mesh shape, relief,
and tessellation are truth, because the navigator has no shape model, and a scene
plants shape error by drawing a mesh. A ``nav_override`` may set only the idealized keys,
and each value it sets has the range the body's own value has, so a ``semi_a_km`` of 0 is
refused there with the override's key path.

**Sizes in km.** A body's size is physical, and the frame's pixel scale turns it into
pixels at one seam. The body's km per pixel is its ``range_km`` times the frame's radians
per pixel (the camera's ``sky_pixel_scale_arcsec`` times the binning, or the scene's
``detector.sky_pixel_scale_arcsec``), and its apparent radius in pixels is its radius in km
over that:

.. code-block:: text

   apparent radius in pixels = radius_km / (range_km * rad_per_px)
   range_km = radius_km / (apparent radius in pixels * rad_per_px)

The second line is how to choose a range for a wanted apparent size. A scene that wants a
body to span a fixed number of pixels states its radii and sets the range from them, and a
sweep over the apparent size sweeps ``range_km`` and leaves the radii alone.
:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.semi_axes_px` is the only conversion
of the semi-axes to pixels, and the renderer's lit body carries the km per render pixel
(``LitBody.km_per_pixel``) for it. If a body's name is in the body-shape table (``sky.bodies.shape``)
and the body leaves out all of its semi-axes, it takes the table's ``radii_km``, mapped once: the table's
first radius is ``semi_b_km``, its second is ``semi_c_km``, and its third is ``semi_a_km``.
A body that states its semi-axes keeps them, whatever its name. A scene that draws two moons
at sizes that differ from the table therefore gives them names absent from the table.
The renderer reads the physical lengths of a body's features the same way. It divides the
albedo texture's ``corr_km`` and a transit's ``radius_km`` for its moon and its shadow by
the km per detector pixel, because the texture and the transit offsets are laid out in
detector pixels at any render-grid factor. It divides the atmosphere's ``scale_height_km``,
``ref_altitude_km``, ``detached_km``, and each cloud's ``sigma_km`` by the km per render
pixel. A named haze (``haze_model: titan``) resolves to its altitudes in km. The offsets of a
transit (``dv_px``, ``du_px``) and of a cloud (``center_vu``) are positions on the detector
and stay in pixels. A feature key spelled in pixels is refused as an unknown key.

A body set ``navigable: false`` is drawn, and it hides the stars, bodies, and rings
behind it, but the navigator is never told about it: the boundary filter leaves it out
of ``nav_params``, so the navigator never models it, as a real pipeline never models a
moon missing from its body list. The render's truth records the flag for
every body under ``navigable``. A ``nav_override`` can't set the flag, since the
override holds idealized keys only.

A body only a few render pixels across is drawn by the same per-body path as every
other body, on a box of its own that is finer than the render grid. The ellipsoid and
mesh rasterizers keep a body's light to about a percent once its largest semi-axis spans 8
render pixels, and lose or inflate it below that: a body 0.3 px across disappeared, and
one 0.8 px across came out half again too bright. So a body whose outline has a largest
semi-axis under 8 render pixels is drawn on a box a whole factor finer than the render
grid, with the factor chosen so that the outline's shortest semi-axis spans at least 128
fine pixels. The path draws the body in its box, places it by the same translation, and
then averages each block of fine pixels to one render pixel: the body's light, the
fraction of the pixel its outline covers, and its haze halo. The averaged body goes over
the image by the compositing every body takes. A body of 8 render pixels or more takes a
factor of 1 and the path it always took, so it draws the same bytes.

A box that would hold more than 4 million fine pixels takes a coarser factor, which
bounds the memory, down to the render grid itself. The box is never larger than the image
widened by the body's own width along each axis, so a box over 4 million render pixels,
which only an image nearly that large allows, is drawn on the render grid in about the
memory the image takes. That limit reaches a body with a semi-axis under about 0.25 px
and a body with a wide halo, and the body's light stays within 0.3% of its
disc-integrated value down to a semi-axis of 0.05 px. A halo that reaches past the image
is cut to the image and the body together, so the box stays bounded however far the halo
reaches. The box's size depends on the body's reach and the image's size, and the body's
position doesn't change it, so a moving body keeps its craters. The shape caches are
keyed by the grid, so a box's drawing never matches a frame's; the drawings of boxes and
of canvases reaching past the frame share one cache that keeps two entries.

The optics stage blurs the render grid with the PSF, so the averaged drawing is already
the image of a body under a pixel across. Only a body too small for the capped factor to
resolve, one whose shortest semi-axis spans under 1 fine pixel, goes to a point mass at its
center of light, deposited the way a star's is, because a rasterized outline under one
pixel across has no interior to shade and its light is unreliable. The factor reaches that
floor only when a tiny body's halo or a very large image holds the factor down. The module
:mod:`spindoctor.sim.render.bodies.supersample` holds the size rule, the box layout, and
the averaging.

Ellipsoid bodies read ``rotation_z``, ``sub_observer_lat_deg``, and
``sub_observer_lon_deg``. The body's pole is semi-axis a, and its north pole, where
latitudes are positive, is the end of semi-axis a that points along +v before
``rotation_z`` turns it. ``sub_observer_lat_deg`` is the latitude of the point on the
body directly below the observer, from -90 to 90 degrees. A positive value tips the
north pole toward the observer, who then sees the northern hemisphere, as in a real
Saturn or Jupiter frame whose sub-observer latitude is positive. The ellipsoid turns as
a solid body: its outline foreshortens along the pole to
``sqrt((a cos lat)^2 + (c sin lat)^2)``, so a sphere stays the same circle at any
latitude, the shading and the haze follow the turned surface, and latitude bands curve
across the disc. The navigator's predicted body turns the same way, through the same
projection.

``sub_observer_lon_deg`` turns the body about its pole before the latitude tips it.
At 0 the end of semi-axis c faces an observer who sees the body equator-on; a
longitude carries the point below the observer from the end of semi-axis c toward the
end of semi-axis b, so a longitude of 90 degrees shows semi-axis c across the disc. A
triaxial moon needs it: its long axis points at its planet, and the face the observer
sees depends on where the moon is in its orbit. The outline of a body turned both ways
is an ellipse whose axes need not lie along the pole's image, so
:func:`~spindoctor.sim.shared.ellipsoid.oriented_geometry` turns the projection's frame
in the image onto the outline's own axes and carries the whole rotation from the body
frame in the geometry. The image side, the navigator's predicted outline, and the oops
body frame of a simulated observation all take the turn. A body turned about its pole
refuses the keys whose drawing assumes a pole that only the latitude tips: the
``atmosphere``, ``limb_relief_rms``, ``crater_fill``, ``albedo_texture``,
``disc_texture``, and ``transits`` keys (``UNTURNED_ONLY_KEYS`` in
:mod:`spindoctor.sim.scene.truth_body`). The planet of a ring system keeps the
longitude at 0, since its equator is a circle. Mesh bodies (``shape_model: polyhedral_mesh``) instead read the truth-side
mesh keys and ``pose_euler_deg``; 64 latitude bands and 128 longitude divisions hide the
facets on a large body.

The truth-side body keys never reach the navigator, which predicts each body as
described in :ref:`sim-body-renderer`. The ellipsoid renderer reads the crater,
photometry, texture, transit, and ``atmosphere`` keys, and a ``polyhedral_mesh`` body
refuses them (see :ref:`sim-mesh-appearance`). The mesh renderer reads ``shading``,
``pose_euler_deg``, and ``pose_scatter``, and an ellipsoid body refuses them. Both read the relief keys,
``normal_albedo``, and ``anti_aliasing``. A body that leaves ``photometric_law`` out
shades with the lunar-Lambert law (see :ref:`sim-photometric-laws`), and its
``normal_albedo``, 1 when left out of a body that is not a row of the albedo table,
multiplies the law's value. The haze layer's glow does not take it.

.. note::

   **Axis convention.** Both body renderers use the same mapping: ``semi_a_km`` is
   half the vertical (``v``) extent and ``semi_b_km`` half the horizontal (``u``)
   extent. An ellipsoid and a mesh declared with identical ``semi_a_km`` and
   ``semi_b_km`` are oriented the same way, so the two are interchangeable for the
   same geometry.

**Render geometry vs navigation geometry.** By default the navigator predicts
the body from the same idealized parameters the renderer drew, so it knows the
geometry exactly, except that it predicts a body drawn as a mesh as the ellipsoid of its
semi-axes. A body may carry an optional ``nav_override`` mapping that
the boundary filter (:func:`spindoctor.sim.scene.boundary.build_nav_params`) overlays
onto the body's idealized view before the navigator sees it -- the renderer
ignores it and always draws the true geometry, and the overridden true values
never cross. This separates the *render geometry* (ground truth) from the
*navigation geometry* (what the navigator assumes). The override takes only
idealized keys, so it can state different semi-axes or another name, and it cannot
state a mesh or relief. On a mesh body it may state ``pose_euler_deg``, which orients the
navigator's ellipsoid; the orientation keys ``rotation_z``, ``sub_observer_lat_deg``, and
``sub_observer_lon_deg`` belong to an ellipsoid body, and ``pose_euler_deg`` is refused
there. The override never moves the center, so the planted offset
is still recoverable.

**Body-shape attributes.** Four idealized body keys, ``ellipsoid_rms_residual_km``,
``crater_scale_km``, ``albedo_variation``, and ``shape_class_hint``
(:data:`~spindoctor.sim.scene.idealized.BODY_SHAPE_KEYS`), give a scene body an entry in
the navigator's body definitions, the ``sky.bodies.shape`` table. They are catalog facts,
so they cross the boundary like any idealized key, and a ``nav_override`` may set them. The
body needs a name, because the table is keyed by upper-case name; a scene that sets one
on an unnamed body is refused by
:func:`~spindoctor.sim.scene.rules_body.check_shape_attributes_named`. The scene's
``shape_class_hint`` type repeats the navigator's, since the observation's import chain
forbids importing it, and a test holds the two equal.
:meth:`ObsSim.from_file <spindoctor.obs.obs_inst_sim.ObsSim.from_file>` builds the entry
with :func:`~spindoctor.sim.instruments.navigator_link.scene_body_shape_config`: one more
override layer on the configuration the observation holds, carrying only the keys the body
sets plus ``ellipsoid_rms_residual_basis: estimate`` when it sets the residual. It never
carries ``radii_km``, ``spice_orbital_residual_km``, or ``min_blob_diameter_px``, which a
scene cannot set. The navigator builds its models from the observation's configuration, so
``load_body_shape`` returns the passed values inside that run, and the default
configuration never sees the body. The renderer ignores these keys; the roughness a frame
shows comes from the mesh and relief keys. A key left out takes the next tier of the
lookup, so a body that reuses a cataloged name overrides only the keys it sets.

.. _sim-ring-system:

The ring system
---------------

``ring_system`` is a single mapping describing an optical-depth ring system:
a shared projection geometry, a list of radial tau features, and truth-side
azimuthal / moonlet clutter. The renderer draws the whole system; the
navigator is told only about the features flagged ``navigable``. This is the
key-by-key reference; :ref:`sim-ring-renderer` describes the renderer's
mechanics and the measured navigation behavior.

**Geometry and projection.** The required ``geometry`` block carries
``center_v`` / ``center_u`` (the projected ring center), ``opening_deg_obs``
(the observer's ring opening angle B, in (-90, 90], positive north; required,
and an exactly edge-on 0 draws a line of the rings' thickness), ``node_deg`` (the image position angle of the line of nodes at the
ring center, counterclockwise from +u toward -v). The system
is rendered in ring-plane coordinates and projected through B and the node, so an
inclined view produces the foreshortened ellipse geometry, radial resolution
gradient, and near/far-arm asymmetry real ring images have. Ring-plane longitude
is measured from the ascending node *in the ring plane*: every orbital angle lives
in that frame, and the node angle enters only the mapping to the image. Both
sides project through the same view
(:class:`~spindoctor.sim.shared.ring_projection.RingProjection`), so predicted
edges land in projected positions by construction.

A ring system that is drawn in perspective is seen by a pinhole camera at its
``range_km``, with its optical axis through the frame center and a focal length of
``1 / rad_per_px`` pixels. Here ``rad_per_px`` is the frame's angular pixel scale, equal
to ``km_per_pixel / range_km`` for the system's km per pixel.
:ref:`sim-camera-projection` gives the rule that chooses the view. A loaded scene always
gives its ring system a ``range_km``, equal to the range of its planet. The projection class
also draws an orthographic view. Every line of sight is parallel, as from a camera
infinitely far away. The frame has one center, one opening angle, and one scale. A system
with ``|B| = 90`` draws sky-plane circles. B is the opening angle at the ring center. The
line of sight to the ring center passes through ``center_v`` and ``center_u``. Each pixel
maps to the ring plane where its line of sight crosses the plane. In a perspective view,
concentric circles project as ellipses that are not concentric. The near side of the
ring is larger than the far side, and the radial scale changes across the frame. A pixel
whose line of sight passes above the plane's horizon shows only the background. The
predicted edges stay below it. A moonlet behind the camera is not drawn. A camera roll
turns the line of sight to the ring center with the frame. The planted offset and an
ephemeris parallax move the drawn system as they move every other object. The system
predicted by the navigator and the one drawn therefore differ by the planted pointing
alone, when the orbits are free of inclination modes and of a planted orbit error. The
navigator leaves inclination modes out. The camera's lens distortion is drawn by the
optics stage, apart from the projection.

The perspective view is written in the simulator and tested against the ring
geometry that oops computes for a real frame; the measured agreement is in the
instrument chapters. The simulated frame's oops geometry uses the same camera, so the two
agree to rounding.

**The Sun.** The scene's ``sun`` block lights the rings and every body. It gives the Sun's
direction as seen from a point on the optical axis, by two angles:

- ``illumination_angle`` is the direction of the light in the image plane, 0 from the top
  of the frame and 90 from the right;
- ``phase_angle`` is the angle, at that point, between the directions to the Sun and to
  the observer.

Both default to 0, which puts the Sun behind the observer.

The Sun is far away, so its direction is the same everywhere in the scene. The direction
to the observer is not: it tilts for an object off the optical axis. An object off the
axis therefore has its own phase angle. The renderer allows for the tilt in one of two
ways:

- A body takes the Sun's direction turned by the angle between the optical axis and the
  line of sight to its center (:func:`~spindoctor.sim.shared.lighting.body_light`). So
  does an orthographic ring system whose scene gives the camera's distance (``range_km``).
  The turn changes the phase angle and, slightly, the illumination angle. Without it, a
  ring center far off the axis can be lit on the wrong face. On ``N1867601758``, whose
  ring center is 54 degrees off the axis, the stated angles put the Sun on the unlit side
  of the rings, and the turned angles put it on the lit side.
- A perspective ring system takes the stated direction as a vector in the camera's frame.
  It finds the vector's components along the ring axes used by its sight rays. Those axes
  are in the camera's frame too, so the components are exact without a turn.

The Sun's direction in the ring frame gives its elevation above the ring plane, the lit
face, its ring longitude, and the planet's shadow. A Sun exactly in the ring plane leaves
the rings dark.

Both the orthographic and the perspective drawing of a ring system evaluate the phase
function at the scene's stated phase angle (``photometric_phase_angle_deg``). The ring
pixels in the frame lie near the optical axis, where the stated phase angle holds. The
ring center can lie tens of degrees outside the frame, so the phase angle turned for the
center would be wrong for those pixels.

A turn of the Sun's direction would be wrong for a perspective ring system. The
perspective view lifts the line of nodes onto the plane perpendicular to the line of sight
to the ring center. For a center off the axis, that turns its ring axes about the line of
sight, away from the axes of the orthographic view. The difference can change which face
is lit. With these values, the turned direction puts the Sun 3 degrees below the ring
plane, and the perspective view's ring axes put it 5 degrees above:

- the ring center 45 degrees off the optical axis along +u;
- an opening angle of 10 degrees and a node angle of -45 degrees;
- an illumination angle of 180 degrees and a phase angle of 45 degrees.

**Choosing the Sun for an elevation.** A scene that wants the Sun at a given elevation
above the ring plane can take its Sun angles from a helper
(:func:`~spindoctor.sim.render.rings.shadows.sun_for_ring_elevation`). The helper takes
the ring plane's opening and node angles, the wanted elevation, and the wanted phase
angle. It returns the illumination angle and the phase angle to write in the ``sun``
block, which are the angles stated for the optical axis.

The helper solves in the view drawn by the renderer. It takes the view's geometry as
follows:

- For a perspective view, it takes the camera's distance and the ring center's offset from
  the optical axis (``distance``, ``axis_dv``, and ``axis_du``). The offset turns the ring
  pole in the camera's frame.
- For an orthographic view, it takes the angle per pixel and the same offset
  (``rad_per_px``, ``axis_dv``, and ``axis_du``). The renderer turns the stated Sun for
  the center's offset, as it does for a body. The helper therefore turns the ring pole
  back into the frame of the optical axis and solves there. When the renderer turns the
  returned Sun for the center's offset, the result stands at the wanted elevation.

Not every phase angle can give a wanted elevation. Two angles fix the range of phase
angles. One is the pole's angle from the optical axis. The other is the Sun's angle from
the pole, which is 90 degrees less the elevation. The phase angle must be at least the
absolute value of their difference, and at most the smaller of their sum and 360 degrees
less their sum. A phase angle outside that range is moved to its nearer end. The helper
returns the phase angle used, which is the one asked for whenever it lies in range. For
example, a Sun wanted on the ring pole, at an elevation of 90 degrees, has only one phase
angle: the pole's angle from the optical axis.

Two directions give the wanted elevation at a phase angle. Of the two, the helper returns
the one whose illumination angle, measured from the image of the pole, is larger.

**Photometry and compositing.** A ring pixel's brightness comes from its composed optical
depth and from the viewing and lighting geometry, through the single-scattering closed
forms. The phase function is a one-term Henyey-Greenstein function at the scene's stated
``phase_angle`` (see *The Sun* above). On the unlit side, where the observer and the Sun
are on opposite sides of the ring plane, the brightness inverts as it does for real rings:
features of moderate optical depth are bright, and features of high optical depth are
nearly black. The system composites over the body stack as a
per-pixel transmission screen (``img = I_ring + exp(-tau/mu) * img_behind``)
ordered by observer distance: with the block-level ``range_km``
set, the near arm crosses in front of a body at the ring
center's range and the far arm passes behind it, showing through a limb pixel
in the fraction the limb leaves open, gaps reveal the background
instead of erasing it, and stars behind the ring attenuate by
``exp(-tau/mu)`` (a scene whose system overlaps a body must range both).
Here ``mu`` is the cosine of the angle between the line of sight and the ring
plane's normal, so ``tau/mu`` is the optical depth along the slant path through
the ring. In the orthographic projection every line of sight is parallel and
``mu`` is ``|sin(B)|`` at every pixel. In perspective each pixel's line of sight
crosses the plane at its own angle, so each pixel's emission and transmission use
its own ``mu``, which is larger on the near side of the ring and smaller on the far
side. A pixel that a boundary cuts uses the ``mu`` at its center across its whole
footprint.

**Units.** Each length and angle key in the block carries its unit in its name, apart from
``geometry.center_v`` and ``center_u``, which are image-pixel positions (pixel
corners). A key ending in ``_km`` is a physical length in the ring plane, in km. It
may run radially, as ``a_km`` and ``width_km`` do, or along the orbit, as the edge
wave's ``wavelength_km`` does. The ring system's ``range_km`` times the frame's angular
pixel scale is the km that one ring-plane pixel spans, and the renderer divides each
length by it where the length is drawn, so the same
scene at another range draws the same ring at another size in the frame. In an
orthographic view a length projects to that many image pixels along the line of
nodes and is foreshortened by ``sin(B)`` across it, so on a face-on ring it is a
plain image distance. In perspective the same holds near the ring center, and the
scale changes across the frame as the geometry description above explains. A moonlet's
``radius_km`` is the radius of its disc, and the disc is drawn on the sky, so it isn't
foreshortened. A moonlet that leaves it out draws a disc one image pixel in radius. A
key ending in ``_px`` is not a ring key, and the validator refuses it as an unknown key.
Every angle is in degrees and carries ``_deg`` in its name, and the renderer
converts to radians internally. Every longitude is measured in the ring plane
from the ascending node. ``RING_KEY_DESCRIPTIONS`` in :mod:`spindoctor.sim.scene.fields`
says what each length and angle key the sim editor's tooltips describe holds, and the
tooltips and those keys' declarations in the block's types both read their descriptions
from it. Every mapping in the block, down to each orbit, m-mode, edge wave, modulation,
spokes, and moonlet entry, accepts only its own keys, so an unknown key anywhere in it
fails validation.

**Types.** The block's idealized keys are typed in
:mod:`spindoctor.sim.scene.idealized_ring`, from
:class:`~spindoctor.sim.scene.idealized_ring.IdealizedRingSystem` down, and
:mod:`spindoctor.sim.scene.truth_ring` extends them with the truth keys, from
:class:`~spindoctor.sim.scene.truth_ring.RingSystem` down. The
:doc:`dev_guide_simulator_scene_schema` page lists every key with its range and
default. The rules within the block are on its types: no two features share a name,
an orbit's ``ae_km`` stays below its ``a_km``, a feature's ``orbit_error`` keeps the
drawn orbit closed, and the spokes' outer radius exceeds their inner one.

**Unset keys.** An optional key that the block leaves out takes the default its
declaration gives. The renderer reads a typed field through
:func:`~spindoctor.sim.scene.declare.declared_value`, which looks the default up in the
field's declaration when the block leaves the key out. The orbit builder
shared with the navigator-side model (:func:`~spindoctor.sim.shared.ring.ring_orbit`) reads the typed ``orbit``
block, and the navigator-side model reads its feature's typed fields. Each default other than zero is a constant that
the declaration and the renderer share, such as
:data:`~spindoctor.sim.scene.truth_ring.DEFAULT_RING_ALBEDO` or an edge's side from
``RING_SIDE_DEFAULTS``.

**Features.** Each entry of ``features`` carries ``name``, ``kind``, ``tau``
(the normal optical depth), kind-specific shape keys, a catalog ``orbit``,
and ``navigable`` (default false). The kinds and their shape keys:

- ``ringlet`` — ``tau`` between the orbit radius and orbit + ``width_km``;
  a ``gap`` is the same band as a tau suppression.
- ``edge`` — a one-sided step; ``side: 'in'`` (default) carries tau inside
  the orbit radius (a sheet bounded by its outer edge), ``'out'`` outside.
- ``ramp`` — a linear transition across ``width_km``; ``side: 'out'``
  (default) rises from 0 at the orbit radius to ``tau`` at orbit +
  ``width_km``.
- ``wave`` — a damped radial sinusoid launched at the orbit radius, with
  radial wavelength ``wavelength_km`` and radial e-folding length
  ``density_wave_damping_km``: a density-wave train, typically non-navigable
  clutter riding on a sheet.
- ``envelope`` — a profile drawn about the orbit radius that has no catalog edge, so a
  fit has none to lock onto. Its peak optical depth is ``tau``. A Gaussian envelope is centered on the
  orbit and sets its full width at half
  maximum with ``fwhm_km``, and it is exactly zero past eight standard
  deviations, where it is 1e-14 of its peak. A tabulated envelope sets ``profile``, a
  list of ``{offset_km, level}`` samples whose offsets (positive
  outward of the orbit radius and negative inward, in km) increase from one sample to the
  next, so a measured radial profile can be entered directly. The renderer
  interpolates the levels linearly, scales them so the largest equals ``tau``, and draws
  zero outside the first and last offsets, so a table should start and end at level 0
  unless it means to end in a sharp cutoff, which the render draws but no
  catalog edge predicts. Both forms follow the orbit's eccentricity and
  modes. An envelope is the shape of a dusty halo, such as the F ring's, or of a broad glow
  such as the E ring's. The renderer evaluates it at each pixel center on the oversampled
  grid, so a Gaussian narrower than a few oversampled pixels is drawn coarsely.

An envelope has no boundary for the navigator to fit, so a navigator told about one
(``navigable: true``) predicts nothing from it, and the scene still draws it. A
non-navigable envelope is clutter that is never given to the navigator, as for any other kind.

Every kind requires ``kind``, ``tau``, and an ``orbit`` with its semimajor axis,
``orbit.a_km``. Each kind is
one member of a tagged union on ``kind``, and a member takes only the shape keys its kind
draws, so a shape key on another kind is an unknown key of that kind. The shape keys
follow one table, :data:`~spindoctor.sim.scene.idealized_ring.RING_KIND_SHAPE_KEYS`, read
from the members, which the sim editor's kind switch follows. The switch grays out a
widget the kind rejects, and the widget's tooltip says why. Each widget the kind takes
shows the value the renderer will use: the stored value, or for an absent ``side`` the
kind's default from ``RING_SIDE_DEFAULTS``, which the editor shows without writing it.
When a switch makes a shape key required and the key is absent, the switch writes the
starting value for that key. A rejected key fails validation. A ``one-of`` key belongs
to the group that places a band's outer edge: a ringlet and a gap set exactly one of
``width_km`` and ``outer_orbit``, and a ramp requires ``width_km``. For an envelope,
the ``one-of`` keys in the table are the two ways to give its profile, and exactly one of
them is required.

===========================  ========  ========  ========  ========  ========  ========
key                          ringlet   gap       edge      ramp      wave      envelope
===========================  ========  ========  ========  ========  ========  ========
``width_km``                 one-of    one-of    rejected  required  rejected  rejected
``outer_orbit``              one-of    one-of    rejected  rejected  rejected  rejected
``side``                     rejected  rejected  optional  optional  rejected  rejected
``wavelength_km``            rejected  rejected  rejected  rejected  required  rejected
``density_wave_damping_km``  rejected  rejected  rejected  rejected  required  rejected
``fwhm_km``                  rejected  rejected  rejected  rejected  rejected  one-of
``profile``                  rejected  rejected  rejected  rejected  rejected  one-of
default side                 n/a       n/a       in        out       n/a       n/a
===========================  ========  ========  ========  ========  ========  ========

An ``edge`` is a semi-infinite sheet: features compose as a union of radial
half-planes over one shared optical-depth map, so ``side: 'in'`` fills every
radius inward of ``a_km``. Two edges therefore cannot bound an annulus. They
overlap, and the would-be annulus is only where tau doubles. A band is a
``ringlet``, or a ``gap`` carved into a sheet.

The ``orbit`` map is the catalog orbit: the mode-1 precessing ellipse
(``a_km``, ``ae_km`` (the eccentricity times ``a_km``), ``long_peri_deg``, and
``rate_peri_deg_per_day``, applied across the scene-level ``time`` minus
``ring_epoch``), optional radial ``modes``
(``{m, amp_km, peri_deg, pattern_speed_deg_per_day}``:
each taking ``amp_km*cos(m*(lam - peri))`` off the ellipse's radius, the resonantly
forced edge shape),
optional ``inclination_modes`` (``{m, amp_km, node_deg, pattern_speed_deg_per_day}``,
below), and an optional satellite ``edge_wave``
(``{amp_km, wavelength_km, edge_wave_damping_deg, lam0_deg}``: a damped
sinusoid downstream of the perturbing moon's longitude ``lam0_deg``, whose sine
argument is the arc length along the orbit over ``wavelength_km``). A radial
mode's ``m`` is an integer from -90 to 90, and its ``peri`` is ``peri_deg``, the
longitude of one of the mode's ``abs(m)`` pericenters at the ring epoch, turned at
``pattern_speed_deg_per_day`` to the scene time. An ``m = 0`` mode is a breathing
of the whole edge, ``-amp_km*cos(peri)`` at every longitude. A negative ``m`` draws
the same shape as its positive twin and is accepted as the catalog writes it; the
pattern speed alone sets the direction the pattern turns. The mode-1 ``orbit_error`` and
``declared_orbit_sigma`` keys leave a mode's ``peri_deg`` alone. The edge
wave's ``edge_wave_damping_deg`` and a ``wave`` feature's
``density_wave_damping_km`` are both the e-folding length of a damped wave's
envelope. A ``wave`` feature's envelope decays radially, in km
outward of its launch radius. An edge wave's envelope decays in longitude, over
degrees downstream of its launch longitude, and its ``edge_wave_damping_deg``
is at most ``360 / pi``, about 114.59 degrees (2 radians).

**Inclination modes.** An orbit's ``inclination_modes`` lift its edge out of the
ring plane by ``amp_km*sin(m*(lam - node))``, where ``m`` is an integer from 1 to
90 (1 tilts the edge as a whole) and ``node`` is ``node_deg`` turned at the mode's
``pattern_speed_deg_per_day``. The renderer draws the height through the radial part
of its shift in the view, to first order ``height * cot(B) * sin(lam)`` for the
observer opening angle ``B`` in the orthographic projection. In perspective the line
of sight also tilts outward with distance from the ring center, which adds
``height * r / (D * sin(B))`` at radius ``r`` for a camera ``D`` ring-plane pixels
away. The navigator-side model leaves inclination
modes out, as the production ring model does, so they are structure that the image
holds and the prediction leaves out.

**Lengths.** Every ring length is in km: ``a_km``, ``ae_km``, a radial or inclination
mode's ``amp_km``, an edge wave's ``amp_km`` and ``wavelength_km``, ``width_km``,
``fwhm_km``, a profile sample's ``offset_km``, ``orbit_error``'s ``delta_a_km``,
``delta_ae_km``, and extra-mode ``amp_km``, ``shape_error``'s ``delta_width_km``,
``delta_fwhm_km``, and ``delta_offset_km``, ``declared_orbit_sigma``'s ``sigma_a_km`` and
``sigma_ae_km``, a kink's ``amp_km``, the spokes' ``r_inner_km`` and ``r_outer_km``, a
moonlet's ``a_km`` and ``radius_km``, and a propeller's ``width_km``. The ring system's
``range_km`` is required. A scene without it is refused, since no ring length has a size in
pixels without it. A ring-plane pixel is the range times the frame's angular scale in km, the
size of one pixel at the ring center's range. A moonlet's ``radius_km`` is the one length
measured on the sky, not in the ring plane.

**Outer orbits.** A ringlet or a gap can give its outer edge an orbit of its own,
``outer_orbit``, in place of a width, as the catalog does for a feature whose two
edges have separate orbit fits. An ``outer_orbit`` takes every key of ``orbit``,
and its semimajor axis exceeds the inner edge's, and the drawn outer
orbit stays outside the drawn inner orbit at every longitude once ``orbit_error`` is
applied, or the scene is refused at validation with a message that gives the band's name. A band
that gives its outer edge an orbit can also give the outer edge's uncertainty in
``declared_orbit_sigma.outer_orbit``, which takes the same keys as
``declared_orbit_sigma``; a band without one has the inner edge's uncertainty on its
outer edge. An ``edge``, a ``wave``, and a ``ramp`` that rises inward have no outer
edge, and a scene that declares one for them is refused.

**The catalog importer.**
:func:`~spindoctor.sim.scene.ring_catalog.catalog_ring_features` writes one planet's
ring catalog from the navigator configuration as ``ring_system.features`` entries in
km. A feature with both edges becomes a ringlet or a gap with an ``outer_orbit``, and
a feature with one edge becomes an ``edge`` on the side that holds ring material.
Each catalog mode up to 90 becomes an entry of ``modes``, mode 1, breathing modes,
and negative modes included, and a mode above 90 becomes an inclination mode of
wavenumber ``mode - 90``. The base orbit's fit residual becomes
``declared_orbit_sigma.sigma_a_km``, and an outer edge's becomes
``declared_orbit_sigma.outer_orbit.sigma_a_km``. An edge whose catalog entry lacks a
residual takes the navigator's configured default,
``sky.rings.default_orbit_radial_sigma_km``. A dated feature is written only when the scene
time falls within its dates, and the result carries the catalog epoch for the
scene's ``ring_epoch``. The catalog gives orbits only, so the caller chooses the
optical depths and the sheets a gap is cut from. The ``dense_rings`` scene
``huygens_gap_catalog`` is written this way.

**Planted orbit error and shape error.** A feature's truth-side ``orbit_error`` and
``shape_error`` blocks draw the feature differently from the catalog the navigator
predicts from, so a feature is misplaced and misshapen relative to the model as real ring
features are relative to their published solutions: the ring analog of the body
ephemeris-error axis. The renderer applies both, and the information boundary drops both
with every other truth key, so the navigator's view of the scene and its predicted feature
hold only the catalog.

``orbit_error`` displaces and reshapes the orbit. ``delta_a_km``, ``delta_ae_km``, and
``delta_long_peri_deg`` shift the mode-1 ellipse. ``extra_modes`` lists radial modes with
the keys of a catalog mode (``m``, ``amp_km``, ``peri_deg``,
``pattern_speed_deg_per_day``); the renderer draws them after the catalog's modes, so a
hidden ``m = 7`` mode rides on whatever the catalog holds. ``edge_wave`` takes the keys of
the catalog edge wave and replaces it in the drawn orbit; a feature whose catalog lacks an
edge wave draws this one. A band's outer edge, whether it is the orbit widened by
the width or its own ``outer_orbit``, takes the same shift, extra modes, and wave. A
planted mode's amplitude is the innermost edge's, and the outer edge of a band built from
a width takes that amplitude with its edge wave's wavelength measured along the longer
outer circumference, so the wave has more cycles around that edge. The
drawn semimajor axis stays positive, the drawn eccentric amplitude stays below it, and
the drawn orbit, at the scene's time, stays at a positive radius under every kink, extra
mode, and wave. A scene that breaks one of these is refused at validation.

``shape_error`` changes the radial shape that the layout draws:

- ``delta_tau`` is added to the optical depth of a feature of any kind, and the drawn
  optical depth stays at least zero.
- ``delta_width_km`` is added to the width of a ringlet, a gap, or
  a ramp, and the drawn width stays above zero. A band that gives its outer edge as an
  ``outer_orbit`` takes it as a shift of the drawn outer orbit's semimajor axis, and the navigator predicts from the catalog outer orbit. A scene that sets
  it on an edge or a wave, which have no width key, is refused.
- ``delta_fwhm_km`` is added to the full width at half maximum of a
  Gaussian envelope, which stays above zero.
- ``profile_errors`` lists one entry per sample of a tabulated envelope, each with
  ``delta_offset_km`` and ``delta_level``. The drawn offsets must
  increase, and the drawn levels stay at least zero with one above zero.

The catalog width and profile stay what the navigator reads.

The idealized ``declared_orbit_sigma`` (``sigma_a_km``, ``sigma_ae_km``,
``sigma_long_peri_deg``) is the uncertainty the navigator is entitled to know; the drawn
error values never cross the boundary. Per-feature ``albedo`` and ``phase_g`` (the
Henyey-Greenstein asymmetry; negative backscatters, positive forward-scatters) are
photometric truth.

**Vertical thickness (truth).** ``ring_system.thickness_km`` is the thickness of every
feature that sets none of its own ``thickness_km``. A scene that leaves both out has a
thickness of 0, a thin plane. The navigator never reads either key. The thickness shows
only where the plane is seen or lit nearly edge-on, as :ref:`sim-ring-thickness` describes.

**Azimuthal clutter and moonlets (truth).** The ``azimuthal`` block scales
the emitted intensity only, never tau: ``modulation``
(``{amplitude, m, brightness_peak_longitude_deg}``, the self-gravity-wake
asymmetry ``1 + amplitude*cos(m*(lam - brightness_peak_longitude_deg))``, where
``m`` is an integer of at least 1, default 1, and
``brightness_peak_longitude_deg`` the longitude of a brightness peak) and
``spokes``
(``{count, r_inner_km, r_outer_km, contrast, width_deg}``, radii from the planet's center, a seeded field of
azimuthally sharp, radially broad wedges drawn from the
``scene_radiance/ring_system/spokes`` stream; negative contrast for the dark
low-phase appearance). The ``moonlets`` list embeds opaque discs at the
ring's depth (``{a_km, lam_deg, radius_km, amplitude}``), each optionally
carrying a stylized ``propeller`` tau disturbance
(``{length_deg, width_km, contrast}``): blob/star confounders sitting
exactly on the navigable features.

**Structure around a feature (truth).** A feature's ``structure`` block varies it
around the ring:

- ``lon_start_deg``, ``lon_end_deg``, and ``lon_taper_deg`` limit it to an arc whose ends
  fade over the taper.
- ``clumps`` adds patches of higher or lower optical depth, each
  ``{lam_deg, fwhm_deg, tau_gain}``.
- ``kinks`` bends its edges in or out, each ``{lam_deg, fwhm_deg, amp_km}``.
- ``clump_population`` and ``kink_population`` draw many of each from ranges of
  width, gain or amplitude, and longitude, seeded by the scene's ``random_seed``.
- ``azimuthal`` gives it its own brightness variation and spokes, with the
  ``modulation`` and ``spokes`` keys above.

A ringlet, an envelope, or a ramp takes every key, a gap takes all but ``azimuthal``, and
an edge or a wave takes only the kink keys and ``azimuthal``. :ref:`sim-ring-structure`
describes how the renderer draws them.

**The planet (idealized).** ``planet`` gives the name of the body the rings
circle. The planet casts its shadow on the rings and the rings cast theirs on
the planet, both from the scene's ``sun`` (:ref:`sim-ring-renderer`). The
shadows are cast around the ring system's center, so the scene rules require
the planet to sit where the ring system puts it, and refuse a scene that breaks
one of these rules:

- the planet is one of the scene's bodies, drawn as an ellipsoid with no limb relief;
- its ``center_v`` and ``center_u`` are the ring system's center;
- the ring system sets ``range_km``, and the planet's ``range_km`` equals it;
- its pole is the ring pole: ``sub_observer_lat_deg`` equals ``opening_deg_obs``, and,
  unless ``camera_projection`` is ``perspective``, ``rotation_z`` is 180 minus
  ``node_deg``, modulo 360;
- its equator is a circle, so ``semi_c_km`` equals ``semi_b_km`` and ``semi_a_km`` is the
  polar semi-axis;
- its turn about its pole, ``sub_observer_lon_deg``, is 0, because the ring plane sets the
  frame of its equator.

The angle that turns the planet's pole onto the ring pole (``rotation_z``) depends on how
the scene is drawn. In an orthographic drawing, and for a ring center on the optical axis,
it is 180 minus ``node_deg``. In a perspective drawing with the ring center off the axis,
the ring renderer and the body renderer build their frames differently:

- the ring renderer lifts the line of nodes onto the plane perpendicular to the line of
  sight to the ring center;
- the body renderer carries ``rotation_z`` through the shortest turn from the optical axis
  to that line of sight.

The two frames then differ. At an opening angle of 10 degrees, a node angle of -45
degrees, and a ring center 0.4 of a focal length off the axis along a row or a column, the
difference is 2.1 degrees. A helper derives the perspective value
(``ring_planet_rotation_z_deg``). The value follows from the ring center, the plate scale,
and the binning as well as the two angles, so a scene whose ``camera_projection`` is
``perspective`` does not state it. The planet is drawn, and given to the navigator, with
the derived value. One function supplies that pose to both (``drawn_body``). The planet's
own ``rotation_z`` is not read. Editing the center, the node angle, the plate scale, or
the binning therefore leaves the scene valid. A scene whose projection is ``auto`` or
``orthographic`` states 180 minus ``node_deg``. A ring twin always draws in perspective,
and its planet's entry leaves ``rotation_z`` out.

One Sun lights the planet and the rings, so the planet takes its light from the scene Sun.

.. _sim-star-params:

Star parameters
---------------

Each entry of ``stars`` is a mapping. The :doc:`dev_guide_simulator_scene_schema` page
lists every key of a star entry, with its type, range, default, side, and meaning. A
star's name, ``v`` / ``u`` position (a pixel corner, like every other
scene position -- see :ref:`sim-pixel-convention`), ``vmag`` (visual magnitude; lower
is brighter), spectral class, and ``navigable`` flag are idealized: they are the catalog
knowledge a real pipeline has. The navigator reads them as the ``sim`` star catalog, and
the PSF window of each star comes from the camera's navigator block, not from the scene.
The smear belongs to the frame, not to a star: the top-level ``star_smear`` key
(``[v, u]``, in pixels over the exposure) is idealized, since a real pipeline predicts a
smear from the spacecraft's attitude. The renderer draws every catalog star as a streak of
that length, and the observation predicts it as an attitude that varies over the
exposure, for stars alone. The planted roll turns the rendered streak with the rest of the
frame, and the predicted streak is not turned, because the navigator is not told the roll.
The background sky stars of ``sky_counts`` are not smeared. ``navigable`` defaults to true; setting it to
``false`` renders the star but drops it from the navigator view entirely, so the flag
of every star the navigator sees is true and hides nothing, which is why it is idealized
rather than truth.

The truth-side star keys never reach the navigator. ``catalog_error_v`` and
``catalog_error_u`` move the drawn star off the catalog position the navigator predicts
from, on top of the scene-level ``star_catalog_scatter_px`` draw. ``companion`` plants
an unresolved binary whose blended photocenter sits off the catalog position.
``delta_mag`` draws a variable star at a brightness other than its cataloged ``vmag``.
A star's color also changes its brightness when the scene sets the camera's color
coefficient, ``detector.star_color_mag_per_bv`` (see :ref:`sim-detector-block`).

The color coefficient is the number of magnitudes brighter that a star renders per
magnitude of its B-V above 0.65, the color of the Sun, at which each camera states its
star zero point. A star's B-V comes from its spectral class, through the same catalog
lookup that builds the star's record. A star whose class the scene leaves out is class
G2, whose B-V is 0.63, so at a positive coefficient it renders 0.02 times the coefficient
fainter than a star of exactly the reference color. The coefficient is limited to
-2 through 2, so that no star's flux overflows. The coefficient is a ``detector`` key, so
it belongs to the scene's filter, and
it is truth: the boundary filter publishes only the readout binning, the gain state, and
the filter from the ``detector`` block, so the navigator never sees the coefficient. It
defaults to 0, which renders every star by its magnitude alone, exactly as a scene
without the key. A companion renders with its primary's color. The background-sky stars
render by their magnitudes alone, because the sky model gives them magnitudes only.

**Information asymmetry.** The navigator predicts each surviving star from its
idealized catalog ``v`` / ``u`` and ``vmag``; the renderer draws it at those
values *plus* whatever truth keys the scene planted -- a position error, a
photocenter-pulling companion, a brightness delta -- and never tells the
navigator. A star technique must lock the pointing from the navigable subset
despite that residual, and the ``star_confounder`` and ``expected_fail`` scene
classes (see :ref:`sim-star-confounder`) push the residual and the clutter past
where it can.

A background-sky star field is added by the truth-side top-level ``sky_counts``
map: star counts are drawn from the cumulative law ``log10 N(<m) = a + b*m`` per
square degree, scaled by the frame's field of view and the ``density_factor``
multiplier, down to a faint cutoff, and rendered through the same flux/point-mass
path as catalog stars. An optional ``diffuse_e_per_px`` adds a flat diffuse-sky floor,
expressed in the detector's native point-source unit (electrons per pixel on a
CCD, DN per pixel on the Voyager vidicon, like the plane it adds to). The sky
stars carry no catalog, so to the navigator they are pure confounders.

.. _sim-sky-count-law:

**The count law.** Star counts depend on galactic latitude: near the plane of the
Milky Way there are more stars, and the count also rises faster toward faint
magnitudes. The law of :func:`~spindoctor.sim.scene.truth_sky.sky_counts_law` gives
``a`` and ``b`` at any latitude. Each grows linearly with ``log10(1 / sin |lat|)``,
which stops growing within 9.5 degrees of the plane. Its constants,
:data:`~spindoctor.sim.scene.truth_sky.SKY_COUNTS_LATITUDE_LAW`, are fitted to UCAC4 counts
of Johnson V from 10 to 16, the range where UCAC4 is complete, on 1500 random
one-degree patches of sky (``util/sim_realism/sim_realism_sky_counts.py``). A scene
that leaves ``a`` and ``b`` out gets the law at galactic latitude 30 degrees, the
median latitude of the sky. A scene that stands for a field at another latitude sets
``galactic_latitude_deg``, from 0 to 90 degrees, and
:meth:`~spindoctor.sim.scene.truth_sky.SkyCounts.count_law` gives ``a`` and ``b`` from
:func:`~spindoctor.sim.scene.truth_sky.sky_counts_law` at that latitude. The render draws the
same stars from the latitude as from the law's own ``a`` and ``b``. A scene that sets the
latitude together with ``a`` or ``b`` is refused, because two sources would give the law
and one would be ignored. A scene that wants other constants, such as a raised ``a`` for
a dense confounder field, sets ``a`` and ``b`` and leaves the latitude out. A refit of
the law moves every scene that sets the latitude. The table lists the law at seven
latitudes for reference:

.. list-table:: The count law by galactic latitude
   :header-rows: 1

   * - Latitude (degrees)
     - ``a``
     - ``b``
     - Stars per square degree brighter than V 14
   * - 0 to 9.5
     - -2.852
     - 0.411
     - 786
   * - 15
     - -2.700
     - 0.382
     - 441
   * - 20
     - -2.607
     - 0.364
     - 309
   * - 30 (the default)
     - -2.480
     - 0.340
     - 190
   * - 45
     - -2.365
     - 0.318
     - 122
   * - 60
     - -2.297
     - 0.305
     - 94
   * - 90
     - -2.249
     - 0.296
     - 79

The fit's RMS residual is 0.04 dex over V 10 to 16. Brighter than V 10 the law gives
too many stars: 1.4 to 2.3 times the Tycho-2 count at V 8. Fainter than V 16, past the
depth of UCAC4, the law is extrapolated.

The law was checked against the image library's Cassini ISS and LORRI star frames. For
each frame, the check finds the magnitude at which half of the frame's catalog stars
are detected, and the part of the frame that is clear of bodies and rings. The law at
the frame's galactic latitude gives the number of stars brighter than that magnitude
in that area, and the check divides it by the number of catalog stars detected in the
frame. The pass criterion was fixed before the comparison: a median ratio within a
factor of 1.5, and two thirds of the frames within a factor of 2. Of the 21 frames, 12
gave a pointing that enough of their stars agree on, so their stars could be measured.
On those 12 the median ratio is 0.99, and 8 of the 12 frames lie within a factor of 2,
so the check passes, with the second condition met exactly at its limit. The Voyager
frames were left out of the check, because the simulator's Voyager plate scale is
under review.

Every star -- catalog or sky -- is a flux-normalized point source: its total
signal is ``zero_point * 10**(-0.4 * vmag) * exposure_sec`` (the per-instrument
photometric zero point, in electrons for a CCD or DN for the vidicon; it refers
to the camera's clear filter, and a scene ``detector.filter`` scales it by that
filter's throughput over the clear throughput), deposited as a sub-pixel-positioned
point mass in ``frame.point_e``. A scene blurred by a PSF deposits each star
bilinearly on the render grid, and the PSF blurs the deposit before the downsample. A
scene without a PSF deposits it bilinearly on the detector grid and spreads each
detector pixel's share evenly over that pixel's block of render pixels, so the
downsample returns the deposit of a detector-grid render; a bilinear deposit on the
finer grid would reach the downsample unblurred and pull each star toward its pixel
center. Without a PSF a star's centroid is therefore that of the detector-grid
bilinear deposit, at every oversampling factor. The whole-scene optics PSF
is the *only* convolution a star receives, so the rendered star profile is the scene
kernel and its peak follows from the PSF. Pre-spreading a star would convolve it twice
and widen it by sqrt(2). Sky stars follow the same rule, and the star hit-test
metadata records the scene kernel's core sigma. A scene with no PSF renders each star
as its bilinear deposit, at most 2 x 2 pixels (the undersampled limit), so the
converted floor scenes carry an explicit ``optics.psf`` block.

The faint sky-count integral is truncated at the magnitude where a star's matched-filter
signal drops to the read-noise floor over its PSF core
(:func:`spindoctor.sim.render.radiance.sky.faint_sky_cutoff_mag`): fainter draws stay
below the noise. The core counts as at least one pixel, since a core narrower than a
pixel, as in a binned frame, still lands in one. That cutoff is an image-side rendering
economy and is distinct from the navigator's own published-config detection limit
(:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.star_max_usable_vmag`), which is derived from
the emulated instrument's configuration and bounds which stars the navigator will *use*,
never from the scene's truth-side blocks.

.. _sim-noise:

Detector-noise block
--------------------

The optional ``noise`` dict (truth-side) pins the truth-side detector noise the
scene plants. The detector stage consumes it. Each field is off at the floor unless the
block sets it (or ``artifacts.instrument_defaults`` turns on the camera's
``noise`` or ``cosmic_rays`` group); an explicit noise key always wins over the
detector default. The
:doc:`dev_guide_simulator_scene_schema` page lists the block's keys, and an unknown
noise key fails loudly.

The noise block holds no detector defects: those are artifact modes (see
:ref:`sim-detector-modes`). Physical saturation caps the electron image at the full well
before gain (with the ``bloom`` mode spreading the excess along the column); the ADC clip
at ``saturation_dn`` applies after quantization. Both limits are ``detector`` keys (see
:ref:`sim-detector-block`).

.. _sim-optics:

Optics block
------------

The optional ``optics`` dict (truth-side) carries the optical-path sub-blocks
the optics stage applies in its fixed internal order (see
:ref:`sim-optics-stage`). Every sub-block is optional and absent by default; a
sub-block that is present but a true no-op renders bit-identically to one that
is absent.

The :doc:`dev_guide_simulator_scene_schema` page lists every sub-block's keys.
``optics.psf`` is either the explicit core-plus-wing kernel or the navigator-matched
form ``{match_navigator: true}``, which resolves the PSF to the navigator's own Gaussian
at the instrument's ``star_psf_sigma`` and allows no other kernel key. Either form may
carry ``jitter``, a pointing track during the exposure (a ``sigma_px`` Gaussian along
``angle_deg``, or a list of ``steps`` with offsets and dwell weights). ``optics.smear`` is a
list of motion-smear entries: one ``all`` entry smears the whole scene, and several give
differential smear. ``optics.ghosts`` is a list of displaced, defocused copies of the
scene.

.. _sim-stray-light:

``optics.stray_light`` is the smooth scattered-light field, applied last, before the
detector stage: a ``linear`` ramp or a ``radial`` bump. It exercises the navigator's
source-image background filter.

.. _sim-spk-error:

Spacecraft-ephemeris error block
--------------------------------

The optional ``spk_error`` dict (truth-side) plants a spacecraft-ephemeris
parallax error: ``dv_px`` / ``du_px`` (the displacement at the reference range)
and ``reference_range_km`` (the range the displacement is quoted at). The
parallax displacement scales as ``reference_range_km / range_km`` per object, and every
body states its ``range_km``, so the displacement of each body follows from its own range.

.. _sim-real-frame:

Real-frame block
----------------

A scene with the optional ``real_frame`` block (truth-side) is the simulated twin of a real
frame: the real frame with its pixels replaced by a render of the scene. The navigator
reads the real frame's label, geometry, and pointing, and runs the production models on
them, so the only simulated part of a twin is its pixels. One setting is the scene's to
choose: a twin's own ``fit_camera_rotation``, at the top level or in its
``instrument_config``, replaces the real camera's, so a roll scene can fit the rotation that
the real camera's configuration leaves unfitted. The navigator is graded against
the scene's planted offset, as on any simulated frame. A scene without the block is
navigated as an ordinary simulated frame.

The block has two keys, and both are required:

- ``dataset`` -- the name of a registered dataset other than ``sim``, as ``sd_offset``
  takes it, such as ``coiss_saturn``. A dataset name that is not registered is refused,
  and the message lists the registered dataset names.
- ``image`` -- the name of an image in that dataset, as ``sd_offset`` takes it, such as
  ``N1634226853``.

**Making a twin's scene.** ``sd_create_sim_twin`` (``spindoctor.cli.sd_create_sim_twin``)
takes the same dataset arguments as ``sd_offset`` and writes one scene file for each image
they select. It reads the real observation with ``load_real_frame``, and the scene builder
(``spindoctor.sim.twin.build_twin_scene``) takes these values from it:

- the simulated instrument whose navigator link points to the observation's configuration
  section and camera;
- the frame size, the exposure, the midtime as ``time``, and the readout binning;
- the filter and gain state, from ``ObsSnapshotInst.twin_frame_settings``, which an
  instrument's observation class overrides when its simulated entry has a filter table or
  more than one gain state (the default leaves both unset);
- the plate scale at the optical axis, taken through the navigator's own direction (see
  *The navigator's direction* below), as ``detector.sky_pixel_scale_arcsec``.

The scene turns on the camera's cataloged defaults (``artifacts: {instrument_defaults:
true}``): its optics, its shot and read noise, its cosmic rays, and its artifact modes.
The twin stands in for a real frame, and every real frame from the camera carries these.
The scene's seed is a hash of the image name, so the same image always gives the same
scene.

The planted offset comes from the image's navigation record, read through the same
pointing source that ``sd_backplanes`` uses. A record whose navigation succeeded and
whose offset is usable gives ``offset_v`` and ``offset_u``. Any other record gives zero,
and a log line gives the reason.

The stars are the realism match's selection (``spindoctor.sim.twin_stars``): the
navigator's catalog reduction down to the twin's faint cutoff, without a cap or a bright
bound, less the stars behind a body or an opaque ring. The realism match places each star
at its distorted predicted pixel moved by the verified offset. The twin generator instead
places each star by its line of sight in the camera frame at the SPICE pointing,
apparent and including proper motion as computed by the star model, through
``FlatCamera.flat_from_los``. The planted offset and roll are left out of that position,
because the loader applies them as the camera turn. A star is kept when its predicted
pixel moved by the planted offset is in the frame, which is where the real frame shows it.
Each star's entry carries the catalog name, magnitude, and spectral class.

Each body on the detector gets an entry from ``observed_bodies`` and ``body_entry``. The
bodies on the detector (``bodies_on_detector``) are the navigator's candidate bodies that
oops's inventory finds unobscured inside the detector's field of view widened by the
planted offset. The inventory's test is angular. A pixel box around the center, the
angular radius over the plate scale, as the navigator's extended field of view uses, does
not bound the limb of a planet that fills much of the frame, and the angular test does. The
body's line of sight is the apparent direction of its center at the midtime, light time
and aberration included, as ``Path.photon_to_event`` gives it, which is the direction oops
gives the navigator's body model; its flat-camera position is ``FlatCamera.flat_from_los``
of that direction. The scene sees a body from ``range_km`` along its line of sight, so
the generator writes the distance to the center as ``range_km`` and the radii in km as the
semi-axes. The radii are those of the
body's oops surface, which the navigator's body model reads on the real frame. The scene's
semi-axis a is the body's pole, its z axis; semi-axis b is its x axis, which points at the
planet for a synchronously turning moon; and semi-axis c is its y axis. The orientation
comes from the body frame at the time the light left the body, carried into the camera
frame, then back along the shortest turn from the line of sight to the optical axis
(``body_orientation_deg``), since the renderer and a simulated observation carry a body's
frame onto its line of sight by that turn. ``rotation_z``, ``sub_observer_lat_deg``, and
``sub_observer_lon_deg`` follow; a body whose equatorial radii are equal leaves the
longitude out. Every body is drawn in perspective (``camera_projection: perspective``),
since the real camera is a pinhole.

The Sun's direction is the one from the closest planet's center when the planet is on the
detector, and from the first body otherwise, at the time the light left that body. The
generator writes it as the scene Sun's ``illumination_angle`` and ``phase_angle`` for a
body on the optical axis (``sun_angles_deg``); each body's own angles follow from its
position (``IdealizedBody.light_angles``), and they are exact for the flat camera. With
each body's orientation set from its body frame, its sub-solar point is the real one to
within the Sun's parallax across the system, under 0.05 degrees for Saturn. The keys
cannot state a light that differs between bodies other than by their position in the
frame, so a body's shadow on another, the planet's shadow on a moon, and planetshine on a
moon's night side are left out. For a camera whose surface scale follows the Sun
distance, the scene's ``sun.distance_au`` is the same body's distance from the Sun, so a
frame of Jupiter's system takes Jupiter's light whatever the camera's primary target. The
scene of any other camera cannot state a Sun distance and leaves it out. Brightness is left to the defaults that follow
the body's name: the albedo table's albedo and phase law, and Saturn's disc law. A body
that the albedo table does not list is drawn with the default albedo and law, and the
generator's notes name it; in the image library these are Titan and Iapetus, which the
table leaves out for the reasons its notes give. A body whose shape class is irregular is drawn as
the ellipsoid of its radii, and the notes name it. The simulator carries no published
shape model of a moon, so the twin of an irregular moon leaves out the navigator's error
from the moon's real shape. Hyperion's orientation is also unknown: the kernels give it a fixed
pole and a constant spin as placeholders, while the moon tumbles.

A frame that shows Saturn's main rings also gets the rings and their planet.
:ref:`sim-twin-rings` describes them.

The limbs of a body twin lie where oops places them on the real frame. On a narrow-angle
frame of Dione (``N1488823805``), without a planted error and with the body drawn as a uniform
disc at the twin's default oversampling of 4, the limb found along 36 directions lies
within 0.052 pixels of the limb in oops's coverage of the pixels sampled on the same 4 x 4
points per pixel, measured the same way. Against oops's true pixel coverage, sampled on
8 x 8 points per pixel, the 4 x 4 sampling moves the limb by up to about 0.15 pixels
around the disc with a mean near zero, and the center and size fitted to the limb agree
within about 0.02 pixels.

**Loading a twin.** ``ObsSim.from_file_with_truth`` finds the image through the dataset
the way ``sd_offset`` does and reads it with the dataset's own observation class. It then
checks that the scene matches the frame (``check_scene_matches_frame``): the camera, the
frame size, the binning, and the plate scale, which may differ from the frame's on-axis
scale by at most a millionth. A scene that differs is refused, and the message lists each
difference with both values. The plate scale is checked because a twin's stars are drawn
at that scale, and the camera map resamples their flux as a value per pixel.

The loader renders the scene through the real camera model (see *Drawing through the real
camera* below) and replaces the frame's pixels with the render. The returned observation
is of the dataset's class, not an ``ObsSim``, and has no ``nav_params``. The caller's
``extfov_margin_vu`` is passed to the real observation's ``from_file``.

The loader marks the observation as a twin (``ObsSnapshotInst.is_sim_twin``), because its
image name and URL are the real frame's while its pixels are synthetic. The manual
navigation dialog refuses to export a library entry for a twin, since an offset picked on
those pixels is not operator-verified truth for the real image. The manual and automatic
passes identify the instrument from the class of the loaded observation, through
``obs_to_inst_name``, so a Cassini twin records ``coiss``.

**Drawing through the real camera.** The scene is drawn through the simulator's flat
camera (``spindoctor.obs.sim_real_frame.FlatCamera``), a pinhole camera at the scene's
plate scale whose optical axis falls on the frame center. The drawing leaves out the
planted offset and roll. The flat camera uses the oops camera frame (+Z the optical axis,
+X toward increasing u, +Y toward increasing v) and the scene's pixel corner coordinates.
The renderer and the twin generator both use it to go between a line of sight and a
drawing position.

The drawing is resampled once, at the optics stage, where the residual distortion is
applied (see :ref:`sim-optics-stage`), so the resampling comes before the PSF and before
every detector step. The render is handed a camera map. Each pixel of the render grid
takes the drawing's value at the position given by the map: the point where the pixel's
own line of sight through the real camera model, turned by the planted pointing error,
falls in the flat camera. That one resampling applies the camera's distortion, the
planted offset, and the planted roll together. A render with a camera map is not cached,
and the editor's fast preview does not use one.

*The navigator's direction.* The navigator predicts a detector position from a line of
sight with the field of view's ``uv_from_los``, and a camera model's two directions need
not agree exactly: a pixel taken to its line of sight and back can land a few hundredths
of a pixel away. The map therefore inverts the navigator's own direction. For each pixel
it finds the line of sight that ``uv_from_los`` maps onto that pixel, by Newton's method
from ``los_from_uv``, to within 1e-9 pixels.

*The camera turn.* The planted ``offset_v``, ``offset_u``, and ``offset_rotation_deg``
become a turn of the camera (``planted_turn``): a tilt that moves the image of the
optical axis, the boresight, by exactly ``(offset_v, offset_u)``, followed by a roll
about the real optical axis that turns the frame about the boresight from +v toward +u.
That is the navigator's convention for an offset with a rotation, in which a feature
predicted at ``x`` is found at ``B + R (x - B + d)`` for the boresight ``B``. A turn of a
real camera is a pure pixel shift only at the boresight. Elsewhere in the field the
camera's distortion and the projection move a feature by a little more or less, so a
large planted offset leaves a residual that varies across the field and that a
translation fit cannot remove.

*Residual distortion.* The camera's measured residual distortion, which the ``optics``
group of ``instrument_defaults`` turns on, stands for what the navigator's camera model
leaves out. A twin is drawn through that model itself, so the residual is not applied to
a twin. An explicit ``optics.distortion`` block in a twin's scene is applied, as
distortion that the navigator does not model. It is composed into the same resampling and
takes its displacement at the position given by the camera map.

The renderer's records, such as the body masks, describe the drawing before the warp.

**The editor's background.** The scene editor can mix the loaded real frame into its
picture (``spindoctor.ui.sim_editor.real_background``). ``RealFrameLoader``, a
``LatestRequestRunner``, reads the frame with ``load_real_frame`` on a worker thread and
caches each frame by dataset and image name, so a frame is read once per session. On each
request the editor checks the loaded frame against the scene with
``check_scene_matches_frame``. If they differ, the status bar reports the difference and
the frame is not shown.

If a load fails and the failed frame is the one set in the edited scene, the checkbox
turns off and the status bar shows the first line of the failure. The loader records which
frame failed (``failed_key``), and a failure of a frame that the user has since left is
ignored. A request for the frame that is being read is not repeated, because a new request
would discard the running one.

The real frame lines up with the frame read by the navigator. The verdict render draws
that frame off the UI thread and hands it back (``NavigatedFrame``), and the display
blends the real frame with it, each stretched by the editor's own stretch
(``blend_images``). For a twin, the verdict render goes through
``render_navigated_frame``, which is also used by the twin loader, so both build the same
camera map. Until the frame is loaded, or when it cannot be loaded, the render is the
ordinary one, and the units line says that the frame is drawn without the real camera.
The status line classifies a twin under the real observation's own camera block, as the
navigator does.

While the blend shows, the displayed pixels are the navigated render, warped and offset,
so the scene's objects do not appear at their scene positions. The visual-aid marks are
hidden, a right-click does not select an object, and the status bar says "Selection is
off while the real frame is shown". When the blend becomes the picture, any selection and
right-drag in progress end, and a drag does not move any object while the blend shows.
The cursor readout samples the pixels on screen and shows their source after the value:
the simulated frame (the navigated render) at weight 0, the real frame in its own units at
weight 1, and between them the blend's 8-bit display level, which has no units. The PNG export saves the
offset-free image (``current_image``). Turning the background off restores selection and
dragging, forgets the real camera, and renders the status line again without it. The
background does not change any scene key, and the PNG export does not contain it.

.. _sim-twin-rings:

The rings of a twin
-------------------

The twin of a frame that shows Saturn's main rings draws them, so that the twin holds what
the real frame holds. A ring twin draws four things:

- the ring plane and its planet, placed where oops places them for the navigator on the
  real frame;
- the optical depth and albedo of the main rings, from a table derived from Voyager
  images;
- the gaps, ringlets, and edges of the navigator's ring catalog, at the catalog's orbits;
- each region of the main rings (the C ring, the B ring, the Cassini Division, and the A
  ring) at a brightness measured on the real frame.

The twin leaves out the rings beyond the table, any region that cannot be measured, and
the rings of every other planet. The generator logs each omission for each image
(``undrawn_in_view``), so that a reader cannot mistake the twin of a ring frame for a
complete one. The generator's notes also list each catalog gap or ringlet that has no
optical depth of its own in the table. Such a feature is not drawn from the catalog, and
the table's values stay at its radii. Every ring key written by a twin is in km.

The ring plane and the planet
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Finding rings in view.** The generator samples the frame every 16 pixels. For each
sample it asks oops where the line of sight meets the ring plane. The twin's pixel ``q``
shows what the SPICE pointing predicts at ``q - d``, where ``d`` is the planted offset.
Each sample is therefore read at ``q - d``. That set of positions is the twin's footprint.
The ring plane's fit, the radial bounds of the view, and the list of omissions all read
the same footprint. The test for rings in view, the radial bounds, and the list of
omissions leave out a sample whose ring point lies behind the planet's disc, as the
navigator's ring model does for its edges. A ring point in front of the disc stays. The
plane's fit keeps the hidden points, which lie on the plane all the same. On
``W1641130694``, a wide-angle frame of Saturn's whole disc outside the image library, 266
of the 786 samples that meet the main rings lie behind the disc. Three frames of the image
library have such samples on the main rings. They are 17 of the 105 in ``N1447064164``,
taken on the approach to Saturn, 2 of the 14 in ``C3446143``, and 3 of the 18 in
``C3448723``. The brightness fit does not measure a region on any of the three, with or
without the depth test.

- Saturn's rings are in view when a sample lies between 74,000 and 136,770 km, the span of
  the main ring regions. The table covers that span. The twin draws the rings only when
  the configuration holds Saturn's ring catalog, because it draws the catalog's gaps and
  ringlets. Without the catalog, the twin does not draw the rings, and the list of
  omissions has a line for each region in view with that reason.
- When no sample sees the main rings, the twin draws them if, for some sample that sees
  the planet's lit surface, the sunlight reaching that point crosses the ring plane inside
  that span (see *Region sheets* below). The rings are then drawn for their shadow on the
  planet alone.
- Another planet's rings are in view when a sample that does not look at the planet lies
  on the ring plane inside oops's limit of the outermost ring. That ring is Jupiter's main
  ring, Uranus's mu ring, or Neptune's Adams ring. The test is the same whether or not the
  configuration holds a ring catalog for the planet.

Saturn's center can lie behind the camera, as it does for a spacecraft inside the rings
that looks outward. The flat camera (see *Drawing through the real camera* above) projects
only a center in front of it. The twin then does not draw the rings, and the reason given
for each region is that the planet is behind the camera.

**The ring plane.** The generator takes the ring plane from oops at the midtime
(``observed_ring_plane``). It fits a plane through oops's own ring points in the camera
frame, as *The plane fit* below describes. The fit's origin gives ``center_v``,
``center_u``, and ``range_km``, and its normal gives the pole. The origin starts at the
planet's apparent center and ends within a few km of it. A frame that has fewer than 12
ring points takes the planet's apparent center and oops's ring pole as they are.

The scene states the plane by its center, an opening angle, and a node angle. The renderer
rebuilds the pole from those three values. The pole is ``-sin(opening)`` along the line of
sight to the center, plus ``cos(opening)`` along the direction perpendicular to that line
and to the node axis. The generator inverts that construction:

- The sine of the opening angle is minus the pole's component along the line of sight.
- The renderer lifts the line of nodes onto the plane perpendicular to the line of sight.
  The generator undoes that lift before it reads the node angle. This step matters when
  the planet is far from the optical axis.

A test builds poles with the renderer's construction at centers up to 2.2e5 pixels off
the axis. It recovers the opening and node angles of each.

**The planet.** The twin adds the planet as a body whenever it draws the rings. It does so
even when the planet is far off the detector, because the ring system needs the planet for
the ring plane and for the planet's shadow. A test scene whose planet is 6e4 pixels in
radius and centered 2e5 pixels away passes validation and renders.

The scene requires the ring planet to share the ring system's center, range, and latitude
(see *The planet (idealized)* in :ref:`sim-ring-system`). The planet's entry therefore
takes these values from the ring plane. Its latitude is the opening angle. On
``N1867601758``, a test finds it within 5 millidegrees of the latitude from the planet's
own frame. The entry leaves ``rotation_z`` out. The twin draws in perspective, so the
planet is drawn with the perspective value, which puts its pole on the ring pole
(``ring_planet_rotation_z_deg``). On
``N1867601758``, Saturn is 54 degrees off the axis. There the perspective value agrees
with the value from the planet's own frame to 2 millidegrees. The orthographic value, 180
minus the node angle, would differ by 8.9 degrees.

If the caller gives an empty set of brightness factors, or the table is zero across every
sheet in view, the twin does not draw any ring feature. The scene then has no ring system.
Saturn keeps the entry written from its own frame, since the fitted origin would move it
for no purpose.

The ring structure
^^^^^^^^^^^^^^^^^^

**The optical-depth table.** The twin draws the main rings from a table packaged with the
simulator (``spindoctor/sim/ring_data/saturn_voyager_tau_4km.csv``, loaded by
``spindoctor.sim.twin_rings.load_saturn_tau``). The table gives the effective normal
optical depth and an effective albedo at each radius. The effective albedo is the
renderer's ring albedo. Its value at each radius fits both profiles described below. It
takes up what the photometry leaves out, so it can exceed 1. The table's source is the
Voyager ISS radial ring profiles of Showalter and Gordon (2004): volume ``VG_2810``, data
set ``VG1/VG2-SR-ISS-4-PROFILES-V1.0``. It uses two of the profiles:

- the lit-side profile of Voyager 2 (``IS2_P0001_V01_KM004``), taken 1981-08-25 at a phase
  angle of 47, an incidence angle of 81.95, and an emission angle of 66.7 degrees;
- the dark-side profile of Voyager 1 (``IS1_P0001_V01_KM004``), taken 1980-11-12 at a
  phase angle of 46.6, an incidence angle of 86.13, and an emission angle of 101.9
  degrees.

Both profiles are sampled every 4 km. The table covers the radii they share, 74,000 to
138,700 km. ``util/ring_profiles/derive_saturn_tau.py`` builds the table from the volume.
An integration test rebuilds it and compares it with the packaged file.

One brightness profile cannot give the rings as seen from the other side. The dark side's
mean I/F is 1.2 times the lit side's in the C ring, and 0.03 times in the B ring. The
table therefore holds optical depth and albedo, and the renderer turns them into
brightness at the twin's own geometry. The builder finds them in three steps:

1. It registers the dark profile to the lit one. The shift is searched up to 12 km, in
   windows of 1000 km. The largest shift applied is 7 km.
2. At each radius, it finds the optical depth and albedo for which the renderer's
   photometry gives both measured I/F values, each at its own profile's geometry. The
   albedo is bounded to 0.05 through 4. Where the optical depth is zero, the albedo is
   written as 0.05.
3. The dark side cannot tell an optical depth above about 1.5 from a larger one. A thick
   ring therefore takes the smallest value that fits both profiles.

A closure check renders the packaged table through the renderer's photometry at each
profile's geometry. It compares the result with the measured profile. The table below
gives the root-mean-square residual over each region's samples, as a fraction of the
region's mean I/F. The last two columns give the residual when each region has a single
albedo, fitted to both profiles together. The albedo that fits varies along each region,
so the table keeps an albedo at every radius.

.. list-table::
   :header-rows: 1

   * - Region (km)
     - Lit residual
     - Dark residual
     - Lit, one albedo
     - Dark, one albedo
   * - C (74,000 to 91,975)
     - 2.8 percent
     - 2.6 percent
     - 40 percent
     - 46 percent
   * - B (91,975 to 117,507)
     - 1.1 percent
     - 2.7 percent
     - 20 percent
     - 20 percent
   * - Cassini Division (117,507 to 122,050)
     - 2.7 percent
     - 2.6 percent
     - 29 percent
     - 34 percent
   * - A (122,050 to 136,770)
     - 1.8 percent
     - 1.9 percent
     - 11 percent
     - 11 percent

The region boundaries come from three sources:

- 74,000 km is the inner end of the profiles.
- 91,975 and 117,507 km are oops's ring constants, because the navigator's ring catalog
  does not list these edges.
- 122,050 km is the catalog's inner edge of the A ring. 136,770 km is the catalog's outer
  edge of the A ring, outside the Keeler gap, for 2006 to 2009.

At each of the four boundaries other than 74,000 km, the step in the Voyager profiles
crosses its half level within 15 km of the boundary, on the lit side and on the dark side.

**Region sheets.** The renderer gives each feature one albedo, but the table's albedo
varies with radius. The twin therefore draws each region as two envelope features over the
same radii, called sheets (``ring_features_for_view``):

- The first sheet has the region's largest albedo, and the second has its smallest.
- At each radius, the first sheet takes the share ``w = (albedo - smallest) / (largest -
  smallest)`` of the table's optical depth. The second sheet takes the rest.
- The renderer averages the albedos of overlapping features, weighted by their optical
  depths. The pair therefore has the table's optical depth and the table's albedo at every
  radius.
- The region's brightness factor scales both albedos.

A region whose albedo varies by less than 1e-4 is drawn as one sheet. A sheet covers the
part of its region inside the view's radii, widened by a quarter of the view's radial span
plus 200 km. The view's radii are those of the samples taken every 16 pixels. When the
planet's sunlit surface is in view, the sunlight reaching it crosses the ring plane at
radii that can lie outside the view, and the rings there cast their shadow on the planet.
The same samples give these crossings (``ring_shadow_radii``). A sheet then also covers
its region out to the crossings, widened by a quarter of their radial span plus 200 km.
The catalog's features cover the same radii. When a main ring is in view, every region is
drawn, at its measured factor or at its stand-in factor (see *Stand-in factors* below),
and so is its shadow. The twin leaves a sheet out when the table is zero across it. It
also leaves a sheet out when the sheet's span holds fewer than two distinct radii at four
decimals, the precision of the written profile.

When no sample sees the main rings, the crossings alone set the radii covered, and the
generator does not measure any region. Every region then takes a factor of 1, the table's
albedo as it is. A region out of view does not need a measured factor. Its light does not
reach the frame, and its shadow depends only on its optical depth. A note in the
generator's output says that the rings are drawn for their shadow alone. On
``N1485648039``, which shows Saturn's northern hemisphere while every main ring lies
outside the frame, the sunlight reaching the lit surface crosses the rings from 97,000 to
141,000 km. An
integration test renders the twin with and without its rings. Over the planet's lit
pixels, the twin with its rings is 0.22 times as bright as the twin without them, in the
median.

The A ring's sheet starts on the orbit of the catalog's inner edge of the A ring, modes
included, so that edge lies where the navigator predicts it. The table is blurred across
that edge. Over the first 15 km outside the edge, the twin replaces the table with its
median from 15 to 60 km outside the edge, so the blurred step does not draw a second edge.
The Cassini Division's sheet ends at the semimajor axis of the same orbit, 122,050.08 km.
The two sheets therefore meet without a gap. Their shared radius falls between two table
samples. Each sheet takes its depth and albedo there from the nearest sample on its own
side, so the step between them is on the catalog's radius. The other sheets are
circular.

**Gaps and ringlets.** The catalog gives both edges of most gaps and ringlets. The twin
draws each such feature at the catalog's inner and outer orbits, in km, modes included.
The table's own edges are blurred by the profile's 5 km resolution, so the twin replaces
the table around each of these features:

- A feature's window is its edges widened by 10 km and by the orbit's reach. The reach is
  the eccentric term, plus the amplitudes of the radial modes, plus the orbit's
  uncertainty. The window covers the feature's radii in the ring plane, which is where the
  table holds the feature.
- The view shows a point above the ring plane at a larger or smaller radius, so a drawn
  edge also moves with the orbit's height. At an opening angle of 5 degrees, the shift is
  more than 11 times the height. Near the ring plane the shift grows large. At an opening
  angle of 0.01 degrees from 1,000,000 km, the Strange ringlet's height moves its edges by
  up to 47,655 km. The window leaves that shift out, so a view near the ring plane keeps
  the table beside each feature.
- Overlapping windows merge. Each end of a merged window has a level and an albedo, read
  from the table over the 8 km just outside that end. The level is the table's median
  there, and the albedo is the table's mean there, weighted by optical depth.
- Inside a merged window, the table is replaced by three flat pieces. The middle piece
  runs from the innermost feature edge in the window to the outermost. Each of its ends
  lies beyond its edge by the reach, plus the shift of the edge's height up to the
  window's margin of 10 km. The catalog's features draw every edge in it. Its level is the
  smaller of the two end levels. Its albedo is the table's mean over both 8 km spans
  together, weighted by optical depth.
- When the table has no sample beyond either end of a merged window, the window keeps the
  table, and its features are not drawn. The generator's notes list each such feature in
  the view.
- The piece between each end of the window and the middle piece takes that end's level and
  albedo.
- The middle piece's ends are circles, but an eccentric edge moves in and out with
  longitude, by up to its reach. On the side whose end level is above the middle level, a
  ringlet called a shoulder fills the space from the circle to the drawn edge. It carries
  the difference of the two levels, and its albedo makes up that end's albedo. It takes
  the region factor of that side. The ring beside a gap therefore keeps its own optical
  depth and albedo up to the gap's edge at every longitude. The shoulder at the B ring's
  outer edge differs, because its two sides take different factors (see *Region boundary
  at the Huygens gap* below).
- The pieces meet in steps. Each step is two samples 0.001 km apart, one with the values
  on each side. Interpolated between the table's samples, 4 km apart, a change would be a
  ramp that can reach past an edge.
- A gap's optical depth is the middle piece's level less the table's median over the gap's
  interior. The interior is the samples at least 10 km inside its edges, each moved toward
  the gap's middle by its reach, less the window of any feature nested in it. With fewer
  than 3 such samples, the gap's optical depth is the table's deficit below the middle
  piece's level, spread over the gap's width.
- A ringlet's optical depth is the table's excess over the middle piece's level. The
  excess is summed from 15 km inward of its inner edge to 15 km outward of its outer edge,
  and spread over its width. A ringlet narrower than the profile's resolution thus keeps
  its equivalent width.
- A feature nested in another lies on the level of the feature around it. A ringlet inside
  a gap thus lies on the gap's interior level. Two features with the same two edges, such
  as a dated and an undated entry for one ringlet, nest in the catalog's order: the second
  lies on the level of the first.

Values read from inside a window would draw a dark shelf beside each edge. The table's
albedo falls from 0.44 to 0.05 across the blurred inner edge of the Encke gap, from
133,416 to 133,432 km. Its mean over the whole Encke window, gap included, is 0.21. Just
outside the window's ends, the albedo is 0.46 and 0.49. The two ends' levels can differ
too. The window of the Maxwell gap has an end level of 0.142 inside the gap's inner edge
and 0.0133 outside its outer edge. Its middle piece takes 0.0133, and the ring inside the
gap's inner edge keeps 0.142.

The renderer composes the albedo at a radius as the mean of the albedos of the features
there, weighted by their optical depths. A gap lowers the optical depth at a radius, but
it does not enter the weighted mean. The sheet therefore stays in the mean inside a gap,
and the twin sets its albedo and each ringlet's to compensate:

- Between a gap's edges, each moved toward the gap's middle as far as the middle piece's
  ends lie beyond them, the sheet takes the table's albedo over the gap's interior,
  weighted by optical depth. Where the interior has no optical depth, the sheet takes the
  table's median albedo over the interior. That albedo starts and ends as a step.
- A ringlet's albedo is chosen so that the composed albedo at its center is the table's
  albedo over the ringlet, weighted by optical depth. The mean counts the sheet and every
  ringlet around it. When the table's albedo over a ringlet is below anything that mean
  can reach, the ringlet is drawn with an albedo of 0, and the generator's notes list it.

In a view of the Cassini Division at TDB 300,000,000 seconds, the Strange ringlet, in the
Huygens gap, thus composes to 0.0778, the table's albedo over it. With that albedo as its
own, it would compose to 0.073. That is the mean, weighted by optical depth, of the
ringlet's 0.0778 and the 0.05 of the sheet left in the gap. The region's factor scales
every albedo.

Only a feature in a drawn region replaces the table. When the twin omits a region, it
omits that region's features too, and the table beside them stays as it is. The Huygens
gap is an example. It belongs to the Cassini Division, and its window reaches into the B
ring. When the caller gives a factor for the B ring alone, the gap is not drawn, and the B
ring keeps the table's values at those radii.

A feature whose optical depth reads as 0 in the table is not drawn either, and its window
keeps the table. The other features' optical depths are then computed again without it,
since the merged windows and their levels change, until every feature left has an optical
depth.
The generator's notes list each such feature in the view. A view from 77,600 to 78,000 km
is an example. The table shows the Titan ringlet inside the Colombo gap, but no depth for
the gap itself. The twin draws the ringlet, and the table draws the gap's radii outside
the ringlet's window.

**One-sided edges.** Some catalog edges have one side only. The table alone draws such an
edge, at the table's radius, which differs from the catalog's by a few km. The generator's
notes list each one-sided edge inside a drawn region. The A ring's inner edge is the
exception, since it starts the A ring's sheet.

**Longitude origin.** The catalog's longitudes and phases count from the x axis of oops's
ring frame, the ring plane's ascending node on the J2000 equator. The production ring
model reads them there. The scene counts longitude from a different line: where the ring
plane meets the plane perpendicular to the line of sight to the ring center. The angle
between the two origins is fixed for a frame. It is 46.3 degrees on ``N1867601758``, 12.7
degrees on ``N1747232897``, and 19.3 degrees on ``N1467344214``.

The ring plane carries that angle (``catalog_longitude_deg``). The generator subtracts it
from each pericenter longitude, from the pericenter longitude of each radial mode whose
number is not 0, and from the node of each inclination mode. A breathing mode, whose
number is 0, has a phase in time, which keeps its value. An eccentric or perturbed edge
then lies where the production model puts it. *Placement accuracy* below gives the test on
the Maxwell ringlet.

**Orbit time.** The production ring model advances each catalog orbit from the catalog's
epoch to the light's departure from each ring point in the frame. The scene's renderer
advances every orbit to the scene's time, the observation's midtime. The twin therefore
writes its ring epoch as the catalog's epoch plus the light time from the ring center to
the camera, computed when the ring plane is fitted. Each orbit then lies at its position
for the light's departure from the ring center. A ring point's light time differs from the
center's by at most its radius over the speed of light, under 0.5 s for the main rings.
The models of the brightness fit use the same epoch. The observation's midtime picks the
catalog's dated features.

Region brightness
^^^^^^^^^^^^^^^^^

The table gives how each region's albedo varies with radius. It does not give the
albedo's level on a particular frame. The generator therefore measures one brightness
factor for each region on the real frame
(``spindoctor.sim.twin_ring_brightness.measure_ring_factors``). A factor of 1 draws the
table's albedo as it is.

**Model drawings.** The generator draws three models of the frame from the twin's scene:

- the rings model, with every region at a factor of 1 at first;
- the same scene without the rings;
- the blank sky, without bodies or a ring system.

When the rings drive a region's pixels to the clip level in the rings model, and the scene
without the rings is below the clip there, the region is drawn again at a quarter of its
factor. This repeats up to 3 times, down to 1/64 of the table's albedo. A region's pixels
are those of the fit, so the B ring's end at the Huygens gap's drawn edge holds here too
(see *Region boundary at the Huygens gap* below). A clipped plateau does not scale with
the albedo, so a bright region would otherwise keep only its dimmest pixels. On
``N1549740663``, the rings model at a factor of 1 clips 26,093 of the B ring's 26,191
candidate pixels, while the real frame holds them at 0.0006 to 0.0058 I/F, below its clip
of 0.0087.

Each drawing has the camera's PSF and uses the twin's ring epoch (see *Orbit time* above).
Each leaves out the stars, the faint-star sky, the noise, the cosmic rays, and the
artifacts. Each goes through the twin's camera map, so the planted pointing error lands in
the model as it does in the twin. Each also goes through the camera's detector chain. The
models are therefore in the real frame's units, whether calibrated I/F or raw DN. The
rings' model is the first drawing less the second.

The real frame is read on a scale linear in the light (``ObsSnapshotInst.linear_data``).
A raw frame whose camera sent its DN through a table that compresses them is decoded
first, so that it is in the model's DN. An instrument chapter describes such a table. When
the frame's pixels cannot be put on a linear scale, the generator does not draw a model
or measure any region. Every region is then drawn at a factor of 1, and the twin's notes
give the instrument's reason (see *Stand-in factors* below).

**The fit.** The renderer is linear in the albedo. A region's factor is therefore the one
that scales its model to the real frame. Over the region's clean pixels, the generator
fits the real frame, less its background, as a scale times the model. The factor is that
scale times the factor at which the region is drawn in the model. The fit passes
through the origin and uses Tukey biweight weights. It starts from the median of the
ratios of data to model. On a quantized plateau the residual scale can be zero, and the
fit then stops at its first step. That step is the median of the ratios, so the factor is
the one shared by most of the pixels. The generator refuses a factor that is not finite
and positive.

**The background.** The background is the median of the real frame over its empty sky.
Empty sky is the pixels farther than the margin (3 or 25 pixels, see below) from every
ring and every body in the model. The model's bodies are found against the blank-sky
drawing, so a planet that fills most of the frame is not taken for sky. A frame filled by
rings can have fewer than 500 pixels of empty sky. Each region of such a frame takes its
background from the blank-sky drawing instead, as that drawing's median over the region's
pixels. That background is the model's. The real frame's own level above the model then
stays in the factor. That excess is the frame's pedestal plus any stray light left out of
the model.

**Clean pixels.** A pixel is clean when all of these hold:

- It lies in the region and has a ring-plane radius. The regions' radii are those of the
  table above, except at the B ring's outer edge when the Huygens gap is drawn (see
  *Region boundary at the Huygens gap* below).
- It is finite in the real frame and does not carry the camera's missing-data marker.
- It is not a star or a cosmic ray. Such a pixel exceeds the median of its 5 by 5
  neighbors by more than half that median. It also exceeds it by more than 5 times the
  frame's robust scatter about its local medians. The mask of such pixels is grown by 2
  pixels.
- It is clear of every body. A body's light is where the drawing without rings exceeds the
  blank sky by more than 1 percent of the rings' median. The mask of the bodies' light is
  grown by the margin, which takes in the planet's disc and its wings.
- It is below the clip level in the model and in the real frame. A clipped plateau does
  not scale with the albedo.
- Its model is at least 5 percent of the region's largest. The largest is taken over all
  of the region's pixels, before the other tests in this list. A clipped or missing bright
  part therefore leaves the floor where it is.
- It lies at least the margin from the region's radial boundaries. It also lies at least
  the margin from any pixel outside the region or below that 5 percent floor. This leaves
  out the narrow features and the shadow's edge.

The clip levels are in the frame's own units. A pixel counts as clipped at 99.9 percent
of its level:

- The model clips at the ADC ceiling. On a CCD it clips at the full well plus the bias
  where that is lower. The level is mapped through the frame's calibration when the frame
  is in I/F.
- A raw-DN real frame clips at the level for its own readout mode and gain state, when the
  camera gives one.
- A calibrated real frame whose raw product records its clipped pixels takes them from
  there (``ObsSnapshotInst.clipped_pixels``). An instrument chapter describes how such a
  raw product records them. The real calibration and downlink can put a clipped plateau
  below the model's calibrated ceiling, so the model's level would let it into the fit.
  When the storage confirms that the holdings lack the raw product, one warning gives the
  raw product's path, and the frame clips as the next item describes. A retrieval that
  fails without confirming the absence, such as a timeout or a denied access, stops the
  fit.
- Any other calibrated real frame has no fixed level of its own. It clips where the model
  does.
- A simulated twin read in place of a real frame holds the renderer's pixels, so it clips
  where the model does, raw or calibrated. Its pixels are read as they are, since the
  renderer's DN and I/F are linear in the light.

The margin is 3 pixels when the frame's navigation record gives the pointing error, and 25
pixels when it does not. The margin is a Euclidean distance. A mask grown or shrunk by it
therefore follows a diagonal ring edge as closely as a straight one. Stars, cosmic rays,
missing pixels, and bodies have their own grown masks, and the margin from the 5 percent
floor does not grow around them again. The planted offset is applied to the twin as a
turn of the camera. Reading each pixel's radius at the pixel less the planted offset only
approximates that turn, and the margin covers the difference.

**Minimums.** A region is measured when it has at least 500 clean pixels, and at least 2
radial bins of 20 km hold at least 50 of them each. A single ring edge therefore cannot
set a region's level.

**Clipped regions.** A region is not measured either when the real frame's clipped pixels
contradict its factor. These are the region's pixels that pass every clean-pixel test
except the real frame's clip. A clipped pixel holds the clip level, below its unclipped
value. Its value over the model, after the background is removed, is therefore a
lower bound on the factor at that pixel. When the median of these bounds exceeds the
factor fitted to the unclipped pixels, the region is not measured. The reason gives the
share of pixels clipped, the median bound, and the fitted factor. No share of clipped
pixels is fixed in advance. The test is the contradiction itself. A region without clipped
pixels is unaffected. On ``N1549740663``, the real frame clips 26 of the A ring's 329,296
pixels that pass every other test. The fit to the rest gives 0.367, but the clipped pixels
put the factor at no less than 0.644.

**Stand-in factors.** A region that is not measured is drawn at the median of the
factors measured on the frame (``stand_in_factors``). When the frame has no measured
region, every region is drawn at a factor of 1. The twin's notes give each such region,
the reason given by the fit, and the factor drawn. The rule was chosen on seven Cassini
ring frames, each with at least two measured regions: ``N1549740663``, ``N1719734859``,
``N1851728792``, ``N1869314818``, ``N1872471216``, ``W1542902326``, and ``W1609825866``.
Each frame's twin was measured with the offset of the frame's navigation record planted.
Each of the 17 measured factors was then predicted from the others on its frame. The
median of the others missed the measured factor by 22 percent in the median, and the
nearest measured region missed it by 27 percent. A ring in front of the planet's disc has
no clean pixel, because the planet's light behind it does not scale with the ring's
albedo. On ``N1632165444``, the A ring crosses the disc and has no clean pixel. No other
region is in view, so the A ring is drawn at a factor of 1.

**Region boundary at the Huygens gap.** The Huygens gap's inner edge is the B ring's outer
edge, and it lies up to 119.5 km from its semimajor axis. When the gap is drawn, the B
ring's sheet ends on the circle where the middle piece of the gap's window starts. The
inner shoulder carries the B ring's whole level, at the B ring's factor, from that circle
out to the drawn edge (see *Gaps and ringlets* above). The Cassini Division's sheet starts
on the circle as far outside the edge's semimajor axis. A ringlet carries the middle
piece from the drawn edge out to that circle, at the Cassini Division's factor. The B
ring's brightness beside the edge therefore scales with the B ring's factor alone. The
fit follows the same edge: a pixel belongs to the B ring when its radius lies inside the
edge's radius at its longitude, and to the Cassini Division outside it. On
``N1627300636``, which holds the B ring's outer edge, the Cassini Division has too few
clean pixels and is drawn at the B ring's factor. The twin's edge then lies 0.05 px
inside the production model's edge, and the real frame's lies 0.87 px outside it.

**Known biases.**

- The planet's stray light in the real frame is read as ring brightness. The twin then
  adds its own stray light on top.
- A region has one factor. The single-scattering photometry misses part of the
  brightness's dependence on the frame's geometry. That part goes into the region's level,
  and the structure within the region does not show it.
- A region whose clipped pixels in the real frame agree with its factor keeps only its
  pixels below the clip. Those are its dimmest pixels, and its factor rests on them. A
  region whose rings clip the model at 1/64 of the table's albedo loses its clipped pixels
  the same way.
- Inside a gap's window, the ring beside the gap is flat at the table's level just outside
  the window. The real ring can vary across that span. On ``N1872471216``, the real frame
  matches a factor of 0.38 at 38 km inside the B ring's outer edge and 0.68 at 3 km inside
  it. The B ring's one factor of 0.376 is the fit across that span.

**Measured factors.** This section and the next measure six ring frames of the image
library: ``N1467344214``, ``N1486991973``, ``N1747232897``, ``N1863267861``,
``N1867601758``, and ``N1492091163``. The table gives the factors measured on them, with
the clean pixels for each. Each frame's twin is measured with the frame's verified offset
from the image library planted in it, the way the generator plants the offset from a
navigation record.

.. list-table::
   :header-rows: 1

   * - Frame
     - Region
     - Factor
     - Clean pixels
   * - ``N1467344214``
     - C
     - 0.63
     - 297,306
   * - ``N1486991973``
     - A
     - 0.69
     - 1,516
   * - ``N1747232897``
     - B
     - 0.39
     - 65,132
   * - ``N1747232897``
     - Cassini Division
     - 1.34
     - 50,047
   * - ``N1747232897``
     - A
     - 1.40
     - 277,959
   * - ``N1863267861``
     - A
     - 1.33
     - 1,020,015
   * - ``N1867601758``
     - A
     - 1.81
     - 286,281
   * - ``N1492091163``
     - none, the A ring has 177 clean pixels
     -
     -

Placement accuracy
^^^^^^^^^^^^^^^^^^

A catalog edge drawn by the twin lies where the production ring model puts it on the real
frame. Three integration tests measure edges at their half level, and a fourth measures
two of those edges against their full step. Every circular catalog edge in view is then
measured on the six ring frames of *Measured factors* above. A fifth test navigates a twin
that has a planted offset.

**Edges at the half level.** Two tests render the twin without a planted offset, with only
its A ring sheet and catalog gaps, and without stars, PSF, or noise. For each row, they
find where the rendered edge of the Encke gap crosses its half level. They read oops's
ring radius there on the real frame. They convert its difference from the catalog radius
to pixels with the local radial gradient. The tolerance is 0.1 px on the median.

- On ``N1867601758``, at 0.44 km per pixel, the medians are 0.00 px at the inner edge and
  +0.05 px at the outer edge. The largest single row is 0.14 px. Over the first 0.81 km
  outside the outer edge, the orbit's reach, the ring has the middle piece's optical depth
  of 0.421.
  Beyond that it has 0.462, and the difference moves the crossing outward by 0.05 px.
- On ``N1747232897``, at 51 km per pixel, the sheet is held at one level. The table's
  structure beside the gap then does not move the measured edge. The medians are -0.04 px
  and +0.04 px.

A third test measures the inner edge of the Maxwell ringlet on ``N1467344214``, at 0.18 km
per pixel radially. The edge is eccentric by 18.9 km. The test reads the production
model's radius with the edge's eccentricity. The median is -0.04 px, and the 90th
percentile of the residual's absolute value is 0.23 px. Without the change of longitude
origin, the drawn edge lies 23.7 px from the production model's along the row. The
residual then runs from +23.5 px at its 10th percentile to +23.9 px at its 90th.

**Edges against the full step.** The half-level tests read both levels within a few pixels
of the edge. When the ring beside an edge is drawn darker than the ring farther out, they
read the darker level and cannot see the difference. The fourth test therefore measures
both Encke edges on ``N1867601758`` against half their full step. The step runs from the
gap's level, 5 to 15 km inside the gap, to the ring's level, 20 to 30 km outside the edge.
That span lies beyond the gap's window. The test renders the same twin as the half-level
tests. The tolerance is 0.25 px on the median. The medians are 0.00 px at the inner edge
and +0.06 px at the outer edge. If the whole window had one level and the table's mean
albedo over the window, gap included, they would be +17.4 px and +17.8 px.

**Six ring frames.** A twin of each of the six ring frames, built as for the half-level
tests, was measured with every region drawn at a factor of 1. Each edge was located by the
centroid of the pixel differences across it. The table gives each circular catalog edge in
view.

.. list-table::
   :header-rows: 1

   * - Frame
     - Edge
     - Km per pixel
     - Median
     - 95th percentile
     - Largest
   * - ``N1867601758``
     - Encke gap, inner
     - 0.44
     - -0.02 px
     - 0.05 px
     - 0.08 px
   * - ``N1867601758``
     - Encke gap, outer
     - 0.44
     - +0.02 px
     - 0.12 px
     - 0.13 px
   * - ``N1747232897``
     - A ring, inner
     - 49
     - +0.08 px
     - 0.41 px
     - 0.48 px
   * - ``N1747232897``
     - Encke gap, inner
     - 51
     - -0.14 px
     - 0.45 px
     - 0.49 px
   * - ``N1747232897``
     - Encke gap, outer
     - 51
     - +0.03 px
     - 0.44 px
     - 0.48 px
   * - ``N1747232897``, flat sheet
     - Encke gap, inner
     - 51
     - +0.01 px
     - 0.06 px
     - 0.11 px
   * - ``N1747232897``, flat sheet
     - Encke gap, outer
     - 51
     - -0.01 px
     - 0.05 px
     - 0.08 px
   * - ``N1486991973``
     - Encke gap, inner
     - 142
     - +0.30 px
     - 0.39 px
     - 0.41 px
   * - ``N1486991973``
     - Encke gap, outer
     - 159
     - -0.08 px
     - 0.48 px
     - 0.61 px
   * - ``N1486991973``
     - A ring, outer
     - 170
     - +0.41 px
     - 0.61 px
     - 0.68 px
   * - ``N1492091163``
     - A ring, outer
     - 6.3
     - +0.42 px
     - 0.75 px
     - 0.79 px

- ``N1467344214`` and ``N1863267861`` have no circular catalog edge with a usable
  crossing. The first sees only the C ring between 87,284 and 87,513 km. The second sees
  only the radii from 136,286 to 136,772 km.
- On ``N1747232897``, the inner Encke edge's median exceeds the 0.1 px tolerance when the
  sheet carries the table's structure, and both medians are within it with a flat sheet.
  The residual therefore comes from the table's brightness beside the edge, which moves
  the measured crossing. The plane is where oops puts it.
- On ``N1486991973``, every row of both Encke edges clips at a factor of 1, so the medians
  in the placement table do not measure where the edges are drawn there. With the A ring
  at a factor of 0.05, no row clips. The outer edge's median is then +0.20 px. The inner
  edge's median is +0.02 px. That median does not describe the rows in the frame's lower
  half (rows 512 to 1023), which lie near +1.9 px.
- The A ring's outer edge, outside the Keeler gap, lies between the A ring and empty sky.
  On both frames that show it, at 6 and at 170 km per pixel, it sits 0.4 px outside the
  catalog's radius. The drawn A ring reaches the clip level on every row measured there. A
  clipped plateau has a lower half level, so the crossing moves outward. With the A ring
  drawn at a factor of 0.05, no row clips at the edge. The median is then +0.01 px on
  ``N1492091163``, at 6 km per pixel, and +0.13 px on ``N1486991973``, at 170 km per
  pixel.

**The plane fit.** The ring plane is the plane through oops's own ring points. It
therefore carries the aberration and light time applied by oops to the navigator's ring
model. The fit (``observed_ring_plane``) works in four steps:

1. It takes a grid of pixels 16 apart. For each, it asks oops for the distance along the
   line of sight to the ring plane. Oops measures that distance along the actual arrival
   direction, with the plane placed where it was when the light left it.
2. It places each point at that distance along the apparent line of sight of the flat
   camera.
3. A least-squares plane through the points gives the normal.
4. The origin starts at the planet's apparent center, carried to the plane along the
   normal. It moves along the mean radial direction of the points until the median of the
   points' radii from it equals the median of oops's radii. A point at the origin has no
   direction and is left out. When the points surround the origin, their mean direction is
   nearly zero, and the origin stays where it is.

The fit has no free term for aberration or light time, because oops has applied both to
each point.
Over the 4096 points of ``N1867601758``, the fitted plane reproduces oops's radii to 0.04
px. Its normal differs from oops's ring pole by 36 microradians. Its origin lies 6.2 km
from the planet's apparent center. On ``N1747232897``, the radii agree to 0.003 px.

**A planted offset.** A fifth test plants an offset of (5, -3) px in the twin of
``N1867601758``. It navigates the twin with every model and technique, which recovers the
offset to 0.44 px. The tolerance is 1 px. The same test on a star twin has a tolerance of
0.1 px.

What a twin leaves out
^^^^^^^^^^^^^^^^^^^^^^

The generator lists each part of the rings in view and left out of the twin, one line each
(``undrawn_in_view``):

- a region of the main rings that is not drawn, with the reason: no brightness given for
  it, a configuration without Saturn's ring catalog, or Saturn behind the camera;
- the D ring, from its inner edge at 66,900 km to 74,000 km, where the table starts;
- the radii from the A ring's outer edge to the F ring's outer limit, which hold the F
  ring;
- the G ring, from 166,000 to 173,000 km;
- the E ring, from 180,000 to 480,000 km;
- another planet's rings, as a whole, since no optical-depth profile is stored for them.

Each span is checked on its own, so a frame aimed at the G ring alone lists the G ring. A
part is listed only when a sample's radius lies inside its span. The list is therefore
empty for a frame whose samples all lie beyond the E ring. The D ring's inner edge and the
F ring's limit are oops's constants. The G and E rings' spans come from NASA's Saturnian
Rings Fact Sheet, since oops has no constant for either. The F ring lies outside the
table, and the production model does not navigate on it. Leaving it out therefore changes
only light outside the navigator's model, and the navigator's prediction is the same.

.. _sim-detector-block:

Detector block
--------------

The optional ``detector`` dict (truth-side) overrides the detector defaults of the
instrument entry. An omitted key keeps the instrument's own value. The
:doc:`dev_guide_simulator_scene_schema` page lists the block's keys. Each key the
instrument entry also states, such as ``bias_dn`` or ``missing_data_rate``, has the
entry's range. ``downlink_table`` is read only by the ``sqrt_lut`` quantization and
``contour_step`` only by ``contour_8bit``, so a scene that sets either with another
quantization is refused (see :ref:`sim-detector-stage`).

``filter`` sets the filter combination the frame was shot through, written as
the product label writes it (``CL1+CL2``). It sets how many electrons per second
a native pixel collects from a surface at I/F 1.0, so the raw DN, a calibrated
product's DN-to-I/F scale, and the star brightness all follow the filter. The
Cassini NAC and WAC, their calibrated products, and Galileo SSI have filter tables,
in their instrument entries, which :mod:`spindoctor.sim.instruments.resolvers`
reads. The Galileo SSI values are the published ground calibration at 5.2 AU (see
:ref:`the Galileo SSI chapter <gossi-filter-throughputs>`). The Cassini values come
from Cassini raw/CALIB pairs: the CISSCAL efficiency and
absolute-correction factors in each CALIB label, times a camera constant fitted
on 12-bit pairs, with measured values for the combinations that 12-bit pairs
cover. The clear throughputs are 1.45 million e-/s per I/F for the NAC and 13.5
million for the WAC. A combination that holds a polarizer has its own entry, at
its transmission for unpolarized light, and a calibrated frame through one reads
the surface's I/F times that ratio, as the Cassini products do (see :ref:`the
Cassini ISS chapter <coiss-effective-wavelengths>`). Setting a filter on a camera without a table, or
one the table doesn't list, is a validation error, and so is setting ``filter``
together with ``exposure_ref_sec``.

A camera whose filter table states ``reference_sun_distance_au`` takes its surface rate
from that table and the scene's Sun distance. The rate is the filter's table value times
the square of the ratio of the reference distance to the scene's Sun distance. A scene
that doesn't name a filter takes the clear combination. The Cassini cameras state 9.04 AU
for the NAC and 9.13 AU for the WAC. Each is the median distance, over the stars of the
star zero point fit, at which the table's rate for a surface agrees with the stars'
calibrated rates (see :ref:`the Cassini ISS chapter <coiss-effective-wavelengths>`). A
scene sets its Sun distance with ``sun.distance_au`` or ``sun.distance_body``. A scene
that leaves out both takes the camera's default body, ``filters.default_sun_distance_body``.
A camera without a
reference distance keeps the nominal scale its instrument entry declares
(``signal_full_scale_e``). The filter
also sets the haze of a body whose atmosphere block sets ``haze_model: titan``: the
filter's passband sets that haze's optical depth, albedo, and phase function (see :ref:`Titan's haze <sim-titan-haze>`). A
haze whose block sets its own keys, star color, and the PSF do not depend on the
filter. A filter changes a body's photometry only by choosing, for a body whose
albedo-table row holds measured Minnaert curves at several wavelengths, the curve nearest
the filter's wavelength (see :ref:`the Minnaert curves <sim-minnaert-curves>`).

``optics_cover`` closes the camera's protective optics cover, false by default. A camera
whose entry states ``filters.optics_cover_factor`` takes it, with the factor's source in
the camera's instrument chapter: the surface rate of the scene's filter and the star
zero point are multiplied by the factor of that filter, the rate with the cover on over the
rate with it off. A scene that sets it on another camera, or renders through the vidicon
chain, is a validation error.

``star_color_mag_per_bv`` is the camera's color coefficient for the scene's filter, 0 by
default: how many magnitudes brighter each star renders per magnitude of its B-V above
0.65. It takes a finite value from -2 through 2, so a negative one dims red stars. The star render
reads it, and it is truth, as :ref:`sim-star-params` describes.

``binning`` selects a binned or summed readout mode, 1 by default: each frame
pixel sums a ``b`` by ``b`` block of native pixels. Each instrument entry's
``readout_modes`` lists the camera's readout modes, and choosing one it doesn't list
is a validation error:

.. list-table::
   :widths: 25 20 55
   :header-rows: 1

   * - Instrument
     - Binnings
     - Published values the readout mode changes
   * - ``coiss_nac``, ``coiss_wac`` (and their calibrated products)
     - 1, 2, 4
     - None in the catalog's sources; the SUM2 and SUM4 readout modes keep the 1x1
       gain, read noise, and well.
   * - ``gossi``
     - 1, 2
     - The summation readout mode reads 44 e- (31 e- at full resolution).
   * - ``nhlorri``
     - 1, 4
     - The 4x4 readout mode reads about 19.4 e-/DN (21 at 1x1).
   * - ``vgiss_1_nac``, ``vgiss_1_wac``, ``vgiss_2_nac``, ``vgiss_2_wac``
     - 1
     - The vidicon has no binned readout.

The vidicon DN path has no binned readout on any camera, so a scene that pairs
a binning above 1 with ``detector_model: vidicon`` is a validation error too.

Whatever the readout mode, a binned pixel is the sum of its native pixels. An
extended source deposits ``b**2`` times a native pixel's charge, and so do the
instrument entry's dark current and cosmic-ray rate (a ``noise`` key the scene sets
states the frame pixel's own value). A calibrated product's DN-to-I/F scale grows by
the same factor, so a summed frame calibrates to the same I/F. A binned pixel
saturates at ``b**2`` native wells, the charge its block holds, so a bright
extended source keeps that I/F up to the ADC clip. A star's total charge is
unchanged, and the instrument PSF kernel, which the instrument entry states in
native pixels, shrinks by ``b``, so the star lands in fewer, brighter pixels. The
hot pixels are the detector's native map summed into each binned pixel, the residual
distortion's non-radial wander shrinks by ``b`` (``k1`` and ``k2`` act on the
radius normalized to the frame), and the background sky's plate scale grows by
``b``. The sky's faint cutoff reads the readout mode's read noise. The navigator
view states the binning, as a real label does, and its faint-star limit reads the
readout mode's entries of the navigator's star photometry (see
:ref:`sim-information-boundary`). Positions and sizes the scene states are in
frame pixels whatever the readout mode. The realism match reads a cohort frame's
readout mode from its size: a camera's full frame binned by ``b`` is its native
size over ``b`` (the instrument entry's ``native_frame_size_px``).

.. _sim-artifacts-block:

Artifacts block
---------------

The optional ``artifacts`` dict (truth-side) carries the camera-defaults switch
``instrument_defaults`` (see :ref:`sim-artifacts-catalog`), the
``adversarial`` placement flag, and one map per **artifact mode**. With
``instrument_defaults: true``, the emulated camera's catalog PSF, distortion residual,
detector noise, cosmic rays, and the modes its entry lists under
``artifact_modes.instrument_defaults`` render at their per-instrument values; a list
of groups turns on only those groups. The modes its entry listsare the modes every frame of the camera shows: hot pixels, banding, readout dark, bias
structure, and bloom on a raw Cassini camera, or the frame-transfer smear, banding,
and bias structure on LORRI. Every other mode stays off until the scene sets its
activation key. Without the ``detector_artifacts`` group, a mode is off unless the scene
sets its key (the self-consistency floor).

The artifact modes are registered once in
:mod:`spindoctor.sim.artifact_modes` -- the single source of truth for
each mode's rendering stage (``detector`` or ``telemetry``) and parameter
schema; the instrument entries say which instruments offer it. Every mode
carries one activation key (see :ref:`sim-artifact-activation-keys`):
``expected_events`` for a count mode (the expected number of events per frame,
drawn Poisson), ``expected_events_per_sec``
for a rate mode, ``bright_dark_pairs`` or ``radiation_transients`` (the expected
number of events per second, drawn Poisson),
``probability`` for a commanded or periodic mode (the per-frame probability the
mode fires), and ``pixel_fraction`` for ``hot_pixels`` (the fraction of pixels
that are hot). ``dead_pixels`` and ``dead_columns`` take a fixed ``count``
instead of ``expected_events`` when the scene gives one. An activation key of 0,
or a ``count`` of 0 where given, is a no-op, so a scene plants exactly the
defects it asks for. A
mode named on an instrument it is unavailable on fails validation (for example
``hot_pixels`` and ``bloom`` on LORRI, which has neither). Each applied mode
records its realized geometry into ``frame.truth['artifacts'][mode]`` for the
later planted-versus-measured match.

**Detector / electronics modes** render inside the detector stage at the
physically right point in the unit chain (see :ref:`sim-detector-stage`): ``banding`` (the
Cassini 2 Hz / Galileo 42-px / LORRI striping / Voyager 2.4 kHz family:
periodic or random bands along the rows, periodic bands along the columns, an
optional mid-image frequency and dark-level step, and an amplifier's damped ringing
from the first column), ``bias_structure`` (per-image pedestal plus low-order gradients), ``readout_dark``
(the charge each line collects while it waits to be read, with an optional set of enhanced
columns), ``shutter_shading`` (a focal-plane shutter's line-dependent exposure),
``hot_pixels`` (the detector's fixed map of pixels that leak charge),
``bloom`` (electron-domain column bleed), ``radiation_transients`` (hits of a
radiation environment, with its environment factor and readout dwell),
``bright_dark_pairs`` (Cassini anti-blooming vertical
pairs), ``frame_transfer_smear`` and ``serial_tail`` (LORRI column pedestal and
saturation undershoot tail), ``beam_bend`` and ``residual_image`` (Voyager
brightness-dependent limb bias and erase-cycle ghost), and ``fixed_pattern``
(stitch combs, vignetting, dust donuts, jail bars, PRNU).

**Telemetry-artifact modes** flank the structured loss loop in the telemetry stage
(:mod:`spindoctor.sim.render.telemetry.artifacts`). They run in this order:

* ``compression_dct`` runs first, before any packet drops. It plants the lossy 8x8 DCT
  blockiness of a codec. It leaves any commanded ``truth_window`` clean. On a calibrated
  frame it quantizes the DN transmitted by the spacecraft, pedestal included, and maps the
  result back to I/F. Its ``scale_factor`` step is therefore in DN on every frame.
* ``reseau_scars`` runs after the losses. It draws the smudges left where a ground
  pipeline removed the reseau marks, at the camera's own mark positions.
* ``despike`` runs last. It replaces a pixel sharply brighter than both its line
  neighbors by their mean, as the ground pipeline does, with the camera's measured
  probability.

On a frame drawn on the camera's raw grid, the two archive steps run first instead. They
act on the raw grid before the resample and the other modes, which is where the archive
applies them. :doc:`instruments/voyager_iss` gives the camera's marks and product.

**Adversarial placement.** With ``adversarial: true`` the stochastic modes place
their events preferentially on the navigation features (a limb arc, a ring edge,
a star) rather than uniformly, turning the artifact sweep from average-case into
worst-case. Deterministic-shape modes (banding, fixed pattern, frame-transfer smear)
are unaffected by the flag -- their shape does not depend on where the features are.

Per-instrument shape defaults for every mode live in each instrument entry's
``artifact_modes.shape_defaults`` (see :ref:`sim-instrument-files`). If
a scene sets only a mode's activation key, the mode takes these defaults, and
any parameter the scene spells out overrides its default. The test helper
``tests/spindoctor/sim/artifact_counts.py`` reads back the geometry each mode
records for the planted-versus-measured match (see :ref:`sim-artifact-truth`).
The conceptual overview, the full mode tables, and the ``artifact_sweep`` scene
class are in :ref:`sim-artifact-framework`, and each mode's parameters, with their
types, defaults, and meanings, are listed in :doc:`dev_guide_simulator_scene_schema`.

.. _sim-instrument-config:

Navigator-block overrides
-------------------------

The optional ``instrument_config`` block is merged over the navigator block, so
a scene can pin individual settings (PSF sigma, noise, extfov margin) without
tracking later camera-config edits. Omit it to inherit
everything. To fully self-specify, choose ``generic`` and override every key except
``data_units``, which a scene can't set here. A frame's units come only from the
instrument entry, and the block has no ``data_units`` key, so validation refuses it.

Each key of the block has the type and range of the same key in the navigator's camera
block, since the block's types
(:class:`~spindoctor.sim.scene.idealized_camera.InstrumentConfig` and the types inside
it) import the camera block's field types instead of stating their own. The block is
merged over the navigator block by
:func:`~spindoctor.sim.scene.idealized_camera.overlay_camera_block`. A mapping merges key
by key at every depth, and any other value replaces the block's. Two keys have rules of
their own:

- ``source_image_filter``: a scene that sets ``kind`` to a kind other than the
  navigator block's replaces the whole filter, and must set ``enabled`` and every sigma
  the new kind reads. A scene that leaves ``kind`` out, or sets the block's own kind,
  changes keys of the block's filter. Keeping the old kind's sigmas under a new kind
  would make a block no camera type accepts, and dropping them quietly would discard
  values the scene wrote.
- ``mag_offset.mag_offset_table``: each entry is a mapping that sets ``default``, as in
  the camera block, and replaces the block's entry for its filter combination. A bare
  number is refused when the scene is validated, at the entry's key path.

Scene validation parses the merged block with the camera block's type, so every rule of
that type holds for it: the keys a camera's units read, the fallback combination's
entry, and a bandpass filter's heavy blur being the wider one. A problem there is
reported against the merged block, as in ``instrument_config merged over the navigator
block sim: source_image_filter.lo_sigma_px: ...``.

The block changes what the navigator believes about the camera, and the frame keeps the
instrument entry's physics. Two of its values reach the frame, because the frame has to
match the navigator there. A lost pixel carries ``noise.marker_value``. A scene that sets
``optics.psf.match_navigator`` is blurred at ``star_psf_sigma``. The background sky's
faint cutoff in a scene without a PSF counts a one-pixel core, since that frame is
unblurred.

``instrument_config.noise`` may set the keys of the camera block's ``noise`` block:
``saturation_dn``, ``marker_value``, ``read_noise_dn``, and
``star_flux_dn_per_s_vmag0``. A scene leaves a key out to keep the
navigator block's value, and a scene that wants lost lines marked with NaN sets
``marker_value`` to ``.nan``. The generic camera's limit offers only the unbinned readout. Only the
generic camera's star limit reads ``star_flux_dn_per_s_vmag0`` and ``read_noise_dn``;
every other camera's limit reads its star photometry, which a scene can't change.

A scene is where values from outside the packaged configuration enter the navigator
block, so every value a scene sets that the faint-star limit reads has the camera
block's range. Every read noise is a finite number of at least 0. A read noise of 0 is an
ideal detector, which the limit reads at its 1 DN noise floor. Every zero point is a finite, positive number, and
so is ``star_psf_sigma``.

A scene has no ``noise.by_binning`` key, so validation refuses one as an unknown key.
Validation also refuses ``read_noise_dn`` and ``star_flux_dn_per_s_vmag0`` on a camera
whose block has ``star_photometry``, because that camera's limit reads the photometry.
See :doc:`dev_guide_observations`.

``instrument_config`` is idealized and crosses the information boundary
unfiltered. A planted value copied into it reaches the navigator as published
knowledge: a scene whose ``instrument_config.noise.read_noise_dn`` equals its
truth-side ``noise.read_noise_dn`` lets the navigator's SNR model adapt to the
planted noise, and the recovery looks better than it should. Nothing can stop an
author from doing that, so the validator warns instead, with
:class:`~spindoctor.sim.scene.truth_echo.SimSceneTruthEchoWarning`, which gives both
sites. It compares each ``noise`` key and each ``detector`` key with the
``instrument_config.noise`` key of the same name, and ``optics.psf.sigma_v`` and
``sigma_u`` with ``instrument_config.star_psf_sigma``. The shared names are
``noise.read_noise_dn`` and ``detector.saturation_dn``. When the two
are equal on purpose, the scene lists the truth paths in
``published_equals_truth``, which silences those warnings. A listed path whose
values differ fails validation, so an opt-out can't outlive its reason. The
scene editor lists the declarations on the General tab, each with a remove button, and
offers each path the validator compares, with a button that declares it. When an edit
separates a listed pair, the path stays in the list, so validation refuses the
scene: the status bar gives the reason, and Save Scene refuses to write the file
and shows the reason in its error dialog. The author removes the stale path with its
button.

.. _sim-catalog-workflow:

Catalog, baselines, and the render-diff sheet
=============================================

The scene catalog is guarded at four levels, all regenerated inside whichever
change alters rendered output:

- **Structural tests** (``tests/integration/test_sim_scenes.py``): every scene
  validates, sits in a declared class, has a unique name, and renders.
- **Truth checks** (``tests/integration/sim_truth.py``, with each scene's limits
  in its own file): a *validation scene*
  is one in a class that checks accuracy on a frame. The other classes are
  sweeps, which vary one setting. Every validation scene is compared with its
  planted offset, and the error is the distance between the two in two
  dimensions. Each check's limit was measured on 24 draws: the scene's
  own draw, 15 random seeds, and 8 noise seeds. ``textured_moon_offset`` and
  ``relief_psf_stray_light`` are the exceptions. Their 15 seeds are noise seeds. The
  albedo texture and the limb relief stay the same on every draw. One of two rules
  sets each check:

  - An accurate answer is held to a tolerance. The tolerance is the largest
    error over the seeds plus a margin of 0.05 px or a fifth of that error,
    whichever is larger. Each tolerance, under ``expected.techniques`` in the
    scene's file, records the error on the scene's own seed, the largest error,
    the spread over the seeds, and the margin.
  - A wrong answer with an understood cause is held to a band around its
    known error, so a fix fails as visibly as a regression. A known error is a
    bias, and its spread over the seeds is noise. The band therefore runs from
    the smallest error to the largest, widened on each side by 0.05 px or a
    fifth of the spread, whichever is larger. Bands hold the fused answer of a
    few scenes (see :ref:`sim-expected`). They also hold one technique's
    answer where that answer is far off but not flagged spurious. On
    ``planted_rank1_ring_flat`` a band holds the error across the straight
    ring edge, the only direction that scene can measure.

  One draw can land far from all the others for a reason explained by an issue.
  Measured with the rest, that draw would set the limit for every draw, and a
  later change that moved the typical error up to it would still pass. The
  scene's file therefore lists such a draw in the technique's ``outliers``
  list, by the one seed that sets it, with a ``#`` comment giving the reason.
  The tolerance or band beside the list is measured over the other draws. The
  outlier draw is held to a band of its own, measured on that draw with the
  0.05 px margin, and the truth checks navigate it too, so a fix that brings it
  back to the rest shows as a change.

  The default suite runs the algorithmic invariants and the technique-pinned
  regression tests, which read their limits from the scene files through
  ``sim_truth.py``, and the fused
  check on ``mutual_grazing``, which reads the known error its scene records. The
  integration tier runs the rest. There,
  ``test_sim_truth_checks.py`` checks the fused answer of every validation scene
  outside ``algorithmic_invariants``, and every single-technique band.

  The limits measured for one scene sit in that scene's own file, in the
  ``expected`` block beside the fused band, so re-measuring one scene edits that
  scene's file alone. The limits every scene shares, such as the 3 sigma limit,
  stay in ``sim_truth.py``. The
  block's ``techniques`` mapping has one entry per technique, keyed by the
  technique's name, or by ``fused`` for the fused answer. An entry holds a
  ``tolerance``, a ``known_error`` band, a ``sigma_band``, or a ``rotation_band``,
  each with the numbers it was measured from, and a ``#`` comment above the entry says why a
  known error is wrong. The scene with a rank-1 result also holds
  ``rank1_normal_error`` in its ``expected`` block. ``sim_truth.py`` keeps the
  rules and the constants, and gathers the entries into its tables when it loads.

  The same module compares each fused error with the sigma the navigator
  reports. The error is measured in units of the reported covariance, and a
  fused answer fails above 3 sigma. Over the seeds, every accurate validation
  scene sits at or below 1.9 sigma. A few scenes sit above 3 sigma for an
  understood reason. Each of those is held to a band on the same measure,
  widened by 0.1 sigma or a fifth of its spread, whichever is larger, so a
  fix moves the scene out of its band.

  A scene that plants a camera roll and recovers only part of it holds the fused
  rotation error, in degrees, to a ``rotation_band``. The band runs from the
  smallest error minus the margin to the largest error plus the margin. The
  lower end is raised to 0 degrees when the subtraction is negative, because
  the errors are absolute values. The margin is 0.01 degree or a fifth of the
  spread, whichever is larger. Each end is rounded outward to 0.001 degree.

  At an offset whose fractional part is 0 or 0.5, a disc or star error can
  vanish by symmetry. No validation scene plants such an offset on either
  axis, except ``disc_subpixel_offset``. That scene guards a bias that is
  largest at whole-pixel offsets.

  A truth check compares the answer with the planted offset, not with a stored
  answer. If a regression is regenerated into the baselines, the truth check
  still fails.

  The simulated recovery error of each camera is measured over its validation scenes.
  ``python -m util.sim_reports.validation_accuracy record RECORD`` navigates every
  validation scene on the 24 draws of ``SWEEP_DRAWS`` and writes the fused error, the
  error in reported sigmas, the status, and the confidence tier of each scene and draw.
  A full measurement navigates about 2,500 frames. It is run on demand and takes
  hours. ``python -m util.sim_reports.validation_accuracy table RECORD`` reads the record
  and prints one table per camera. A row holds one kind of content: star field, resolved
  disc, ring, or other. It gives the scene count, the median and worst fused error, and the
  median error in sigmas. Each statistic is printed beside the number of scenes behind
  it, because most cameras have only a few scenes. A scene that is expected to fail or
  that carries a known fused error is listed apart. The tables never compare cameras.
  The figure is a simulated recovery error. It is stated as accuracy for a class only
  after the transfer check shows that simulated error predicts real error for that class.

  A full-frame scene takes far longer to navigate than a small catalog scene,
  so each class of full-frame scenes has a test module of its own,
  ``test_sim_<class>.py``. These classes are listed in ``OWN_MODULE_CLASSES``
  in ``sim_truth.py``. A class module is a few lines: it calls
  ``scene_class_tests`` in ``sim_scene_checks.py``, which reads the class from
  the module's file name and builds tests that navigate each scene once and
  hold that one answer to every check: the truth tolerance or known-error band,
  each tolerance or band on one technique's answer, the expected block, the
  sigma check, and the regression baseline. The shared modules call the same
  checks. When they navigate, they skip these classes. Their checks that need
  no navigation still cover every scene. A structural
  test in the default suite checks that each listed class is a declared
  validation class with scenes and a module, and that each class module belongs
  to a listed class. Because each class sits in a module of its own,
  ``--dist=loadfile`` runs the classes on separate workers.
- **Regression baselines** (``tests/integration/sim_baselines/``): every
  catalog scene re-navigates to its recorded outcome, with the same status and
  confidence rank, each offset axis within 0.02 px, and the confidence within 0.02
  (``test_sim_baselines.py``, integration tier, run by CI); regenerate with
  ``python -m tests.integration.update_sim_baselines`` and review the diff
  (see :ref:`reproducing-sim-baselines`). The updater writes a scene's file only
  when its outcome moved beyond those tolerances, changed status or rank, or had
  no baseline, so a regeneration touches only the scenes that changed.
- **The render-diff contact sheet**
  (``python -m tests.integration.render_contact_sheet``): one
  before / after / amplified-absolute-difference panel per scene, composed into one
  sheet PNG per scene class under ``tests/integration/render_diffs/``, with
  the per-scene current renders committed under ``render_diffs/current/`` (the
  *before* images of the next regeneration). Any change that alters rendered
  output regenerates the sheets and the ``current/`` PNGs in the same change,
  and the sheet is reviewed panel by panel. The review criterion: *the scene
  still renders what it asks for -- same ingredients, same geometry, same
  planted truth; differences confined to discretization and reseeding.* This
  review exists because a converted scene can recover its planted offset and
  still be rendering the wrong thing; the recovered offset cannot catch that,
  only eyes on the render can.

  The regeneration rule is enforced mechanically by
  ``tests/integration/test_render_diffs.py`` and the ``test_render_diffs_<part>.py``
  modules beside it (integration tier, run by CI): every
  catalog scene must have a committed ``current/`` PNG whose decoded pixels equal
  a fresh render's exactly. Each part module renders a share of the scene directories,
  so that ``--dist=loadfile`` runs the shares on different workers, and
  ``test_render_diffs.py`` checks that the shares hold every scene directory once.
  Every scene class must have a committed sheet. No PNG
  may outlive its scene, and no sheet its class. The test compares decoded pixels, so
  a change in the PNG encoder doesn't fail it. When a render no longer matches, the
  failure lists the scene, how many of its pixels differ, and the largest
  difference in display levels.

  Noisy scenes are compared exactly too. On the same NumPy a render reproduces
  exactly. The detector draws each pixel's noise from that pixel's own random
  values, so a last-bit change in a pixel's mean changes that pixel's noise with a
  chance of about 1e-13 (see :ref:`reproducing-sim-baselines`). Regenerate the
  ``current/`` PNGs and review the sheets after any deliberate change to what a
  scene renders, and when a NumPy release changes a random stream. Such a release
  moves the noise in every noisy render, and it also moves star counts, star
  positions, cosmic rays, and hot pixels, so the galleries and the regression
  baselines are regenerated with it:

  .. code-block:: bash

     python -m tests.integration.render_contact_sheet
     python -m util.sim_reports.sim_doc_images
     python -m tests.integration.update_sim_baselines

  The sheets themselves are enforced for presence and coverage only -- their
  pixels encode the previous baseline's before-panels and PIL's
  environment-dependent label rasterization, so their *content* remains a review
  artifact, not a pixel-compared one.

The two documentation galleries (``docs/dev_guide/_sim_images/`` and
``docs/simulator_report/_scene_images/``, both written by
``python -m util.sim_reports.sim_doc_images``) are re-rendered under the same
rule. ``util/sim_reports/tests/test_sim_doc_images.py`` regenerates every
gallery image into a temporary directory and fails, listing the stale files and
the regeneration command, whenever a committed PNG differs from a fresh
render by more than platform rounding (one gray level on at most 2% of the
pixels). CI runs it with the simulator tests; to run it locally, use
``pytest util/sim_reports/tests -m ""``. When the render-diff check fails in CI, the job uploads the fresh
render of each stale scene's ``current/`` PNG as a ``sim-renders`` artifact.

.. _sim-gui:

The simulated-image GUI
=======================

``sd_create_simulated_image`` is a PyQt6 editor for the same parameters, with a
live preview. Launch it with:

.. code-block:: bash

   sd_create_simulated_image

The editor is the :mod:`spindoctor.ui.sim_editor` package: a single
``QMainWindow`` (``CreateSimulatedImageModel``) composed of scene panels, one per
scene block. A panel owns its controls, loads them from the scene, and writes its block
back. For each key left out of the scene, it shows the value that
``resolve_render_settings`` gives the renderer. It also shows the lines of any refusal
about its block. The window holds the panels in a list and talks to each only through
the ``ScenePanel`` protocol. After each panel edit it asks the artifacts panel to gray
out the modes that
the scene cannot use, since the camera, the detector model, and the quantization decide
them. Every block is a panel: the scalar keys at the top level, ``spk_error``,
``real_frame``, ``sky_counts``, ``expected``, ``detector``, ``noise``, ``optics``, ``oversample``,
``artifacts``, each body, each ring feature, the ring system, and each star. Loading a
scene keeps it as it is, and each panel loads its own keys from it, since the editor
writes only the keys set by the operator. A new scene sets only the keys that a scene
requires: ``instrument``, ``size_v``, ``size_u``, and ``random_seed``.

Beside the panels, the window holds four plain objects: ``ObjectTabs`` (the tab bar and
the object tabs), ``RenderDisplay`` (the picture and its status-bar labels), ``PsfPreview``
(the PSF inset on the General tab), and ``SceneFiles`` (the scene files). The window keeps
the edited scene. Each object reads it through a callable, since loading a scene replaces
it, and each reaches the others only through the callables passed to it by the window: a
right click on the picture shows the object's tab through one, and a drag reloads the
object's panel through another. A drag of the rings or of their planet moves both centers
and reloads both panels. A drag does not change the planet's ``rotation_z``. A
perspective scene derives the planet's rotation from the ring geometry where the planet is
drawn. In any other scene, the rotation does not depend on the center.

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Module
     - Controls / role
   * - ``main_window.py``
     - Composes the scene panels and the four objects; owns the edited scene, the new
       scene, the window layout, the action buttons, and the visual-aid toggles.
   * - ``field_control.py``
     - How one scalar key is edited, read from its field: the control's kind, range,
       decimals, step, label, and tooltip come from the field's type, validators,
       editor hint, description, default, and declared ``label``. A row's label is
       the declared ``label``, else the field's name in words with the unit its name
       ends in (``read_noise_dn`` reads "Read noise (DN)"; ``editor_label`` in
       ``spindoctor.sim.scene.declare``), and its tooltip starts with the key. A
       number holds as many decimals as its hint's ``decimals`` or ``step`` give,
       else four, and shows its value without trailing zeros, in scientific notation
       below 0.001. A number whose range spans at most one unit steps by 0.01 unless
       its hint gives a step. An integer whose check accepts a few values (an
       artifact mode's ``int_choice``) gets a list of those values, and a list of a
       fixed number of numbers gets one number control per item, five to a line. A
       field whose scene key differs from its name, such as an artifact-mode parameter
       whose key is a Python keyword, is edited under the key held in its metadata
       (``scene_key`` in ``spindoctor.sim.scene.declare``). A long row puts its
       control below its label, so a panel fits a narrow tab.
   * - ``scene_panel.py``
     - The ``ScenePanel`` protocol, ``BlockPanel``, which edits one top-level block, and
       ``TopLevelPanel``, which edits a few scalar keys at the top level of the scene. A
       panel may give some keys a list of choices read from the scene's camera, and may
       list keys that the scene does not use, given its camera or its other keys, each
       with a reason: such a row is grayed out, with the reason in its tooltip, but
       keeps its check box while the scene sets the key. A panel may also list the
       choices of a menu that the scene cannot use, such as the binnings of a detector
       model that reads out only unbinned frames, which the menu grays with the reason in the item's
       tooltip. A panel shows each refusal line about its block, and a panel that asks for
       it also shows a line about another key whose reason refers to its block, such as a
       body's range required by ``spk_error``. ``limit_row`` narrows a number row's range
       to a bound set by another key, keeping the value shown.
   * - ``block_controls.py``
     - The controls generated from the typed scene's field table. ``BlockControls``
       gives each scalar field a row, a field that holds a typed block a nested group
       whose block the scene carries only while one of its keys is set, or while an empty
       block loaded from a scene is unedited, since an empty block can override a camera
       default, and a field that holds a list of typed blocks an ``EntryList``: a group of
       rows per entry, a button that adds an entry with every key unset, and a button on
       each entry that removes it. The scene carries the list while it has an entry, and
       an empty list loaded from a scene stays in the saved scene until the list is
       edited; removing the last entry leaves the key out. A field that no generated
       control edits, such as a list of numbers of any length, is listed as an exception
       for its panel to handle. A required typed block, such as a ring feature's
       ``orbit``, also gets a nested group.
   * - ``field_row.py``
     - ``FieldRow``, one scalar key: a check box that says whether the scene sets the
       key, and the control described by ``field_control.py``. A key that is written true
       or left out, which a panel marks as a flag, has the check box alone. A required
       key's check box stays checked while the scene uses the key, and a required key
       that the scene does not use can be cleared. While validation refuses the scene,
       the renderer cannot work out any value, so a panel calls ``show_refused`` on its
       rows: an unset row shows its declared default, or a blank without one. Checking
       a blank row then checks the box and enables the blank control, and the row
       leaves the key out of the scene until the operator types a value, or a value
       into every item of a list. A row that holds a refused value has a red label and
       the validator's message in its tooltip, and stays enabled with its value kept.
       The module also holds ``refusal_reasons``, which finds the rows a refusal is about:
       a row is marked when its key path is the path at fault or a path the rule reads,
       and every panel marks its rows through it.
   * - ``detector.py``
     - The ``detector`` and ``noise`` panels, in the Artifacts tab, every key
       generated from the field table. An unset key shows the renderer's value: for
       ``detector``, the camera's value in the scene's readout mode, with the well
       and the signal scale stated as the frame uses them, so checking either row
       renders the same frame; for ``noise``, the value that follows the camera's
       noise and cosmic-ray groups of ``instrument_defaults``. The binning, gain
       state, downlink table, and filter list the camera's readout modes, the gain
       states of the selected mode (``Detector.gain_table``), its downlink tables,
       and its filters. A downlink table or contour step is grayed out while the
       frame's quantization does not read it (``QUANTIZATION_READERS``, which the
       validator's rule reads too), and so is a filter or downlink table on a camera
       that catalogs none. A noise key is grayed out when the scene's chain ignores it:
       each chain declares the keys that it reads in ``NOISE_KEYS_READ``, beside the
       chains, and a renderer test checks that changing each key changes a frame
       exactly when its chain declares it. The reference exposure is grayed out the
       same way on a chain that ignores it: ``EXPOSURE_REF_READERS``, beside
       ``NOISE_KEYS_READ``, lists the chains that read it, and a renderer test checks
       it the same way. A new scene omits both blocks and renders
       the same as a scene file that leaves them out.
   * - ``optics.py``
     - The ``optics`` panel and the ``oversample`` panel, in the Optics tab, every key
       generated from the field table: the PSF, the residual distortion, and the stray
       light as nested groups, and the motion smear and the ghosts as entry lists. An
       unset key shows the value used by the full render: the PSF and the distortion
       that the render applies (the scene's own, the navigator-matched PSF, or the
       camera's under the ``optics`` group of ``instrument_defaults``), the frame
       center for an unset optical or stray-light center, and the full render's
       oversampling factor (the fast preview always renders at 1). ``match_navigator``
       is a flag, and while it is set the explicit kernel's keys
       (``PSF_KERNEL_KEYS``) are grayed out. The stray light's direction is grayed
       out for the radial model, and its center for the linear model.
   * - ``global_fields.py``
     - The General tab's panels, every key generated from the field table: a
       ``TopLevelPanel`` of the scalar keys at the top level of the scene (``GENERAL_KEYS``,
       with the cameras of the instrument catalog and the planets as choices), the
       ``spk_error`` panel, the ``real_frame`` panel (its dataset is a choice from the registered
       datasets other than ``sim``, and clearing both rows removes the block), the
       ``sky_counts`` panel, and the test-only ``expected``
       panel. An unset noise seed shows the random seed, which the detector noise then
       follows. The ``spk_error`` displacement keys are grayed out while the reference
       range is left out, since the displacement scales with it, and the panel also shows
       the refusal of a body's or the ring system's range, which ``spk_error`` makes
       required. The ``expected`` panel shows the validator's refusal of a status and
       tier that disagree. ``PsfPreview`` is the collapsible inset of the camera's star
       PSF, with its sigma and FWHM, drawn again when the camera changes.
   * - ``artifacts_tab.py``
     - The ``artifacts`` panel and the Artifacts tab's layout: the
       ``instrument_defaults`` groups and the ``adversarial`` flag, the ``detector``
       and ``noise`` panels, and a mode panel per registered mode, grouped by stage.
       An unset parameter shows the value used by the renderer
       (``artifacts_effective_values``): ``resolve_mode_with_catalog`` with the
       camera's map under the ``detector_artifacts`` group for a detector-stage mode,
       as the renderer resolves it, then ``unset_render_values`` in
       ``spindoctor.sim.artifact_modes`` for a key left unset by the scene, the
       camera, and the registry. That function holds the renderer's own rules, which the
       renderer calls too: a truncated frame's lines from its fraction, the centered
       truth and cutout windows, the residual image's offset, a radiation transient's
       charge at the full well, and a binned frame's gap sizes; any other unset number
       is 0, except the fixed ``count`` of ``dead_pixels`` and ``dead_columns``, which
       stays unset so that ``expected_events`` draws the count (a ``count`` of 0 asks
       for no events and cannot be set beside ``expected_events``). A mode that the scene cannot use is grayed out with the reason
       (``artifact_mode_reasons``): the camera does not offer it, the detector chain
       does not render it, or compression cuts on a frame quantized to 8-bit words. So
       is the camera's detector-artifacts group when it would turn on such a mode. The
       tab scrolls up and down only. A test compares each unset row with the
       renderer's resolved configuration on every camera, with and without the camera's
       detector artifacts.
   * - ``artifact_mode_rows.py``
     - One mode's panel: a checkable group whose check box writes an empty map for
       the mode, holding the generated rows of the mode's parameter type. Setting the
       fixed ``count`` of ``dead_pixels`` or ``dead_columns`` unsets
       ``expected_events``, and the reverse. A mode turned on by the camera's detector
       artifacts says so in its title.
   * - ``body.py``
     - A body tab's panel, ``BodyPanel``, which edits one entry of ``bodies``. Its
       rows are generated from ``Body`` and split over the sub-panels listed in
       ``BODY_SUB_PANELS``: Shape, Mesh, Surface, Textures, Atmosphere, and Navigator.
       Spots, storms, transits, and clouds are entry lists, and a transit added with
       the add button starts with a shadow of the default radius, since a transit needs
       a moon or a shadow. An unset row shows the value used by the renderer
       (``body_effective_values``): the name given by the entry's position, the frame
       center, the body-shape table's radius of each omitted semi-axis (semi-axis c at the smaller
       of a and b when the table does not list the body), the range given by the position, the
       named body's published limb roughness, and, under ``nav_override``, the body's
       own value of each idealized key. ``body_unavailable`` grays out a key that the
       body does not use: a key or block drawn only for the other shape model, the
       Minnaert exponent under another law, the haze column under a named
       ``haze_model``, and the body-shape keys of an unnamed body. A set key stays set
       when the shape model changes, and the panel shows validation's refusal. The
       smallest crater radius stays below the largest. A finished rename that would
       give two bodies one name, on either side of the boundary, is put back with a
       status-bar message, using the validator's own name check. The semi-axes are
       required, so their check boxes stay checked.
   * - ``ring.py``
     - A ring feature tab's panel, ``RingFeaturePanel``, which edits one entry of
       ``ring_system.features``, and the ring system's panel, ``RingSystemPanel``, a
       page of the first feature's tab that edits every other key of ``ring_system``.
       The feature's rows are generated from ``RingFeature`` and split over the
       sub-panels listed in ``RING_FEATURE_SUB_PANELS``: Feature, Orbit, Errors, and Structure.
       The Feature page holds the radial shape keys of every kind, each generated from
       the first kind's member that takes it, and ``ring_feature_unavailable`` grays out
       a key that the feature's kind does not take, with the kinds that take it. A set
       key stays set when the kind changes, and the panel shows validation's refusal,
       so the operator sets a key that the new kind requires. The orbit's modes and the
       system's moonlets are entry lists. An unset row shows the value used by the
       renderer: the name given by the entry's position (``RING-FEATURE-1`` for the first
       feature), the side filled by an edge or a ramp, and the frame center for the
       system's center. Rows bounded by other keys follow the validator's rules: the
       eccentric amplitude stays below the semimajor axis, the planted orbit error keeps
       the drawn semimajor axis positive and the drawn eccentric amplitude below it, and
       the spokes' inner radius stays below their outer radius. A finished rename that
       would give two features one name is put back with a status-bar message. The panel
       compares effective names itself, case-insensitively, so it rejects a duplicate while
       another field is invalid. An added feature sets its name and the keys
       required by a ringlet, and an added ring system sets its observer opening angle and
       a range at which one ring-plane pixel spans 1 km, so the new ring's lengths in km
       are also its lengths in pixels.
       The last feature cannot be deleted while the system holds azimuthal structure or
       moonlets, since their page is on that feature's tab.
   * - ``star.py``
     - A star tab's panel, ``StarPanel``, which edits one entry of ``stars``, every key
       generated from ``Star``. An unset row shows the value used by the renderer: the
       name given by the entry's position (``SIM-1`` for the first star), the frame
       center for the position, and the default PSF window. ``star_position`` reads a
       star's catalog position for the preview's marks and for a drag. An added star
       sets only its name.
   * - ``tabs.py``
     - ``ObjectTabs``: the tab bar, the object tabs, and the warning shown while two
       bodies share a range. The ``+`` tab offers a new body, ring feature, or
       star. Adding or deleting an object rebuilds every object tab from the scene,
       bodies nearest first, ring features in list order, and stars by name, and deletes
       each replaced panel (``deleteLater``), so the number of live widgets stays at the
       number shown; a test counts them across rebuilds. Editing a body's range or a
       star's name retitles and reorders that object's tab and keeps its panel.
   * - ``scene_io.py``
     - ``SceneFiles``: Load / Save Scene (YAML) via :mod:`spindoctor.sim.scene`. A
       save writes each value set by the operator as it is; a scene refused by validation
       is not written, and the error dialog gives the reason.
   * - ``render_display.py``
     - ``RenderDisplay``: the picture (fast preview, then full render), its stretch,
       pan, zoom, and saturation overlay, the selection and drag of an object, PNG
       export, the render scheduling, and the status bar's units-and-verdict line and
       its word for the image on screen.
   * - ``full_render.py``
     - The full render of the picture, run on a worker thread once the editor is
       idle (see :ref:`sim-editor-verdict-thread`).
   * - ``frame_status.py``
     - The status text for a frame: its units, range, marker share, and the
       navigator's verdict.
   * - ``verdict.py``
     - The navigated frame's verdict, rendered on a worker thread (see
       :ref:`sim-editor-verdict-thread`).
   * - ``worker.py``
     - ``LatestRequestRunner``, the worker-thread runner both background renders use.
   * - ``widgets.py``
     - Shared widget helpers.

The editor and the renderer read the same scene. The renderer draws the preview, and
the editor's controls show the author what the scene holds. Each control shows the
value the renderer draws with:

* **Unset keys.** Leaving a key out means "use the default". An unset row shows, grayed
  out, the value used by the renderer. A panel asks the renderer for a value that the
  renderer derives, and otherwise shows the default declared by the scene types.
* **Values the editor cannot know.** A row is blank while its key is unset when the
  panel cannot say the renderer's value and the scene types declare no default, or
  when the panel marks the key ``UNKNOWN`` (``field_row.py``), as the optics panel
  does for the PSF keys while the render does not apply a PSF. The row's tooltip says that the
  renderer works the value out; for an ``expected`` key, it says that the test of the
  navigated frame does. Examples are a haze's ``g2`` and
  ``detached_km``, and the ``spk_error`` reference range. A row is blank as well when the
  renderer's number lies outside the control's range, so checking the row cannot write
  it; the tooltip gives the renderer's number. Examples are the 0 that turns off the
  ``bloom`` mode's ``bloom_length`` and an unset ``noise_seed`` whose random seed is
  larger than the largest noise seed. Checking a blank row writes the declared default,
  or else the control's first or smallest value. While validation refuses the scene,
  checking a blank row leaves the key out of the scene until the operator types a value,
  or a value into every item of a list.
* **Values outside a control's range.** A control shows the nearest end of its range.
  For example, a body's ``mesh_n_lat`` of 300 shows as 256, the control's maximum. An
  integer too large for a Qt spin box, such as a ``random_seed`` of ``2**31``, shows a
  blank, and the row saves the value as loaded.
* **Bodies whose name, center, or semi-axes are unset.** The editor shows a
  value for each one:

  - an unset name shows the name given by
    :func:`~spindoctor.sim.scene.fields.default_body_name` (``SIM-BODY-1`` for the first
    body);
  - an unset center shows the frame center;
  - an unset semi-axis of a body whose name is in the body-shape table shows the table's
    radius; and
  - an unset ``semi_c_km`` of any other body shows the smaller of ``semi_a_km`` and
    ``semi_b_km``.

  Each shown value follows its source keys at the next redraw. Checking a semi-axis's box
  writes the value shown, so the author can make it explicit without changing it. A body's
  range is always stated, so the editor reads it from the scene when it picks a range for
  an added body and when it warns that two bodies share a range. An added body sets its
  name, a range apart from the other objects, and the two semi-axes, which give it 50 by
  40 pixels at that range, and leaves every other key out.
* **The frame's scale and the sizes that ranges give.** The Frame panel has a field of
  view row below the frame size, in degrees across the width. It shows the camera's
  value while the scene leaves ``detector.sky_pixel_scale_arcsec`` out. A typed value is
  written as that plate scale, the field of view in arcsec over the width in native
  pixels, and clearing the row removes the key. The Detector panel leaves the plate
  scale to that row, and carries the scene's value through a save. A label below the row
  gives the full field of view across both axes. Beside each body's range and the ring
  system's range, a label gives the km per pixel at that range, with each body's
  apparent radius in pixels from the mean of its semi-axes and the radius of the ring
  system's outermost feature in pixels and in km. These labels show derived values and
  leave the scene as it is.
* **The navigation override.** The renderer ignores a body's ``nav_override``, and for
  an override key left out of the scene, the navigator uses the body's own value. Each
  unset override row on the Navigator page shows that value, and the scene carries the
  override while one of its keys is set.
* **On/off groups.** A hand-written group starts turned off when its block, or the key
  that turns it on, is absent, because the renderer then draws none of it. An empty
  ring azimuthal sub-block also starts turned off. While a group is off, its controls
  show the values written by the editor when the group is turned on.
* **Rows whose default is 0.** The renderer's defaults for the opposition surge's
  amplitude and the pose scatter's sigma are 0, so a body that sets either at its
  default draws the same image as one that leaves it out. The body panel has no turn-on
  box for these blocks; the author sets a nonzero ``amplitude`` or ``sigma_deg`` through
  its row to see an effect.
* **The spacecraft-ephemeris reference range.** The renderer reads a missing reference
  range as 0, which the validator refuses as a written value, so the ``spk_error``
  panel's displacement rows are grayed out while the range is left out.

.. _sim-editor-keys-without-controls:

Every key of the scene's field table has an editor control except these two:

* ``schema_version`` and ``scene_name``, which the save writes from the file format's
  version and the file's name.

A field that maps names to values, such as ``expected.techniques``, is edited by a
``KeyedEntryList`` (``block_controls.py``), which holds one entry for each name and offers
each name from the panel's list once. An entry renamed to a name that another entry uses
takes back its earlier name. The ``instrument_config`` panel
(``build_instrument_config_panel`` in ``global_fields.py``) shows each unset key at the
value of the scene camera's navigator block, and grays out the star-limit noise values by
the validator's own test. It lists each table of the camera above the table's
``KeyedEntryList``, and the first entry added copies the table into the list. The General
tab's ``TruthDeclarationsPanel`` offers each path of ``declarable_truth_paths``, the truth
paths that the validator compares with a published value, and shows the validator's
warning for each undeclared pair.

``test_every_scene_key_has_an_editor_control_that_writes_it`` in
``tests/spindoctor/ui/sim_editor/test_sim_editor_round_trip.py`` sets every row of
every panel, turns on every artifact mode, adds an entry to each entry list, and declares
one path, then checks that the keys written cover every key of the field table but these.
It lists
the same keys, each with its reason. Scenes round-trip through the **Load / Save Scene
(YAML)** buttons, so a scene rendered in the GUI can be saved as a catalog artifact and
a catalog scene can be loaded back to edit, and the same test file checks that the
round trip keeps every key. The YAML catalog and the Python API are as authoritative
as the GUI.

.. _sim-editor-verdict-thread:

The editor's worker threads
---------------------------

The editor draws its picture in two passes. Each edit, after the 140 ms debounce,
renders the fast preview on the UI thread and restarts an idle timer (1 s by default,
set by ``--full-render-delay``). When the timer fires, the editor asks two runners for
full renders, each a ``LatestRequestRunner`` from ``worker.py`` on its own worker
thread. ``FullRenderRunner`` in ``full_render.py`` renders the offset-free picture.
``VerdictRunner`` in ``verdict.py`` renders the frame the navigator reads (see
:ref:`Instruments <sim-instruments>`), and only for a scene with a planted offset.
Each runner takes the function that its worker calls, and the window passes it on from
its ``full_render_work`` and ``verdict_work`` arguments, so a test gives the window a
stand-in render.

- **Requests.** A request takes the next generation number and an independent deep
  copy of ``sim_params``. At most one render per runner runs. A request made while
  one runs waits, and replaces any request already waiting. A render whose
  generation is older than the latest request is discarded when it finishes. A new
  preview, a scene that validation refuses, a failed preview, and closing the window
  each cancel both runners, by taking a generation number that no request uses. A
  running render can't be interrupted, so a stale one runs to the end before the
  waiting request starts. If the idle timer fires while the picture shows a scene
  other than the edited one, nothing starts, because the edit's preview is on its way
  and restarts the timer.
- **Acceptance.** A finished render reaches the editor with the copy of the scene it
  rendered. The editor shows it only if that copy equals the edited scene. This also
  covers an edit made after the render started and still waiting out the debounce,
  which no cancel has seen yet. A full render that is shown replaces the picture, its
  metadata, and the scene behind it, and the status bar then says ``Full render``. A
  failure carries no scene, so only the cancel keeps an outdated failure off the
  status bar.
- **Every scene change redraws.** Because both checks compare scenes, every change
  to ``sim_params`` must request an update, even one that leaves every pixel as it
  was, such as the midtime. A change that skips the update leaves the picture's scene
  behind the edited one, so the full render and the verdict are never shown.
- **What uses the full render.** A saved PNG, the units-and-verdict line, and the
  saturation overlay. Saving while the preview is on screen renders the full image
  of the scene behind the picture on the UI thread first. If that scene is still the
  edited one, the new image replaces the preview, as a finished background render
  would, and the background full render of that scene is canceled. An idle timer
  that fires afterwards then starts only the verdict render. The cursor's pixel
  readout and the right-click hit test read whichever image is on screen.
- **Hand-back.** The worker touches no Qt object and no editor state. It writes its
  result, or its error and traceback, into its job object and then sets the job's
  ``threading.Event``. While a render runs, a ``QTimer`` on the UI thread polls that
  event every 25 ms, and only the UI thread reads the job, updates the picture and the
  status bar, and prints a failure's traceback. Every Qt object is therefore created,
  used, and destroyed on the UI thread. A worker that outlives the window writes only
  into a job that nothing reads, because the poll timer is the runner's child and is
  destroyed with the window. The debounce timer is also destroyed with the window, and
  closing the window drops the redraw of an edit still waiting out the debounce. A worker
  that can't start reports the failure on the status bar.
- **Exit.** The worker is an ordinary, non-daemon thread, so the interpreter
  waits for it before it shuts down: quitting the editor mid-render waits for
  that render to finish. A daemon thread would be killed at shutdown in the
  middle of the render's numerical code, which aborts the process. Only the UI
  thread's poll starts a waiting request, and closing the window drops it, so
  exit waits for at most one render per runner.
- **Three renders at once.** The two workers' renders can overlap each other and a
  preview render on the UI thread. That is safe because each render builds its own
  ``SimFrame``, its own parameter dict (decoded from the cache key), and its own
  per-stage ``numpy.random.Generator`` streams, and the sim package keeps no
  other module state and does not log. Its ``lru_cache`` tables (the scene cache
  in ``render/driver.py`` and the star, body, mesh, relief, and PSF stage caches) stay
  coherent under concurrent calls, and no caller writes into a cached value:
  ``render_scene`` returns copies, and the stage caches' callers only
  read theirs. The configuration is loaded by the first preview, before any
  background render is requested, and the render path only reads it. Two
  overlapping misses on one cache key compute the same value twice, which costs time
  and is otherwise harmless.
- **The GIL.** The renders share the interpreter lock, so the UI thread can wait for
  it while a background render runs. A render that rebuilds a shape holds the UI
  longest: a mesh body's Python loop over its faces kept the UI waiting
  for stretches of 90 to 140 ms when every cache was cleared first. The background
  renders start only once the user has stopped editing, so the UI thread is usually
  idle while they run. The preview and the full render draw a body at different
  resolutions, so they do not share its cached drawing.

Running navigation on a simulated image
=======================================

A simulated image is navigated through the same pipeline as a real frame, via the
``sim`` dataset. With a saved YAML scene file:

.. code-block:: bash

   sd_offset sim /path/to/scene.yaml

The ``sim`` dataset (``DataSetSim``) builds an :class:`~spindoctor.obs.obs_inst_sim.ObsSim`
that loads the scene via :func:`spindoctor.sim.scene.io.load_sim_scene`, renders the
frame with the simulator's renderer, and exposes the navigator view
``obs.nav_params`` to the navigator (see
:ref:`sim-information-boundary`). The navigator builds the production star model, which reads the scene's stars
as the ``sim`` catalog, and the production body, ring, and haze models wherever the
observation registers what they read in oops. From there the same techniques run and produce the same ``NavResult``.

Which model navigates a simulated frame follows from what the scene states:

- A body is navigated by ``NavModelBody``, which reads the ellipsoid that the observation
  registers in oops. A polyhedral mesh is registered as the ellipsoid of its semi-axes, so it
  is navigated as that ellipsoid.
- A body named ``TITAN`` is navigated by ``NavModelTitan``, which reads its radius, its
  center, and its sunward axis from oops, and masks the stars of the scene's catalog. A
  navigable body that is named ``TITAN``, by its own name or after its ``nav_override``, and is
  a polyhedral mesh is refused when the scene loads. A body marked ``navigable: false`` is skipped.
- Every ring system states its ``planet``, which is a body given to the navigator (a body marked ``navigable: false`` is not), and its ``range_km``. The scene is
  refused otherwise. A ring system whose opening angle is not zero holds a ring plane in
  oops. Its navigable features are published as the ring catalog of the planet, in km, and
  ``NavModelRings`` navigates them: it hides the ring edges behind the planet, removes the
  pixels in the planet's shadow from the rendered image when ``sky.rings.remove_planet_shadow``
  is true (the packaged value), scores each feature by its visible arc, and runs the
  four-pass filter. An edge-on ring system lacks a ring plane. The ring model does not run
  on it, or on a ring system whose planet has no ring catalog in the configuration. The other
  techniques decide the offset there.

A ramp and a wave are published as the one sharp edge they have. A gap or ringlet whose
orbit carries an ``edge_wave`` is published with both of its edges, each without the wave.
The production ring model predicts those edges without the wave. The
renderer draws the wave. The scene therefore tests the offset recovered from edges that carry
content the navigator does not model. The linear end of a ramp and the damped train of a
wave are in the image alone, as they are on a real frame. The
declared uncertainty of an edge is published as the edge's fit residual. The residual is
the quadrature sum of ``sigma_a`` and the larger of ``sigma_ae`` and the pericenter term,
``ae`` times ``sigma_long_peri_deg`` in radians. That sum is the largest radial error of a
vertex over its longitude from the pericenter. An omitted ``sigma_a`` counts as zero in
the sum. A feature that declares none of the three has zero per-vertex uncertainty. The
configured default, ``sky.rings.default_orbit_radial_sigma_km``, applies only to the
whole-edge orbit term of each edge with zero RMS. If one edge declares an uncertainty, the
feature's per-vertex uncertainty is the larger of its edges' RMS values.

The observation's oops geometry is a synthetic camera. Its frame is a fixed turn of J2000
whose boresight points at right ascension 180 degrees and declination +10 degrees, off the
celestial pole, so every sky position the star model reads is defined across the frame.
Every body path, light, and body frame sits in that camera frame, so a body is placed as
it would be with the boresight on the frame's third axis. A scene star's catalog pixel
becomes a sky position through the same camera, and the position returns to its pixel
through production's projection to a few parts in ``1e7`` of a pixel (the observer's
reference speed of 1 millimeter per second leaves a stellar aberration of that size). The
information boundary holds for the catalog: it is built from ``obs.nav_params`` alone, and
a test builds the observation from scenes with wild truth keys and shows the catalog does
not change. In tests the scene is usually driven directly:

.. code-block:: python

    ObsSim.from_file(path, sim_params=load_sim_scene(path))

When ``sim_params`` is supplied the scene file is never read, so ``path`` is
only the name the observation carries: it may name a file that does not exist,
and no storage is touched to resolve it. A harness holding a scene it built in
memory can therefore pass a pure label such as ``sim://limb_bias``.

.. _sim-png-export:

Exporting viewable PNGs
=======================

The renderer emits detector counts whose absolute range depends on the instrument
and on cosmic-ray spikes, so :mod:`spindoctor.sim.png_export` stretches a DN image to a
viewable grayscale PNG with a percentile clip (a few hot pixels do not crush the
signal) and an optional gamma that lifts dim features such as a crescent or a
faint star field:

.. code-block:: python

   from spindoctor.sim.png_export import render_scene_png
   render_scene_png(sim_params, 'frame.png', gamma=1.4, upscale=2)

Three tools build on it. The sweep runner can dump every frame behind a response
curve for inspection:

.. code-block:: bash

   python -m util.sim_reports.sim_sweep_runner --dump-images out/ --only phase_regular_body

writes one PNG per sweep step under ``out/<sweep_name>/``. The documentation-image
generator rebuilds the galleries in this chapter and the scene images in the
sensitivity report:

.. code-block:: bash

   python -m util.sim_reports.sim_doc_images

Both galleries carry a ``NOTES.md`` describing how to regenerate them after a
rendering change. And the render-diff contact sheet
(:ref:`sim-catalog-workflow`) stretches every catalog scene into its committed
review panels:

.. code-block:: bash

   python -m tests.integration.render_contact_sheet

.. _sim-realism-match:

The realism match against real cohorts
======================================

Everything above renders what a scene *asks for*; the realism match measures
how closely those renders resemble real spacecraft frames.  The match is an
on-demand program in ``util/sim_realism/``, outside the test suite and the distributed
package, and nothing in CI runs or imports it.  The runner

.. code-block:: bash

   python -m util.sim_realism.sim_realism

compares the curated real-image library
(``tests/integration/image_library/``) against matched simulated frames, per
instrument, on seven figures of merit:

1. **Sky noise** -- per-patch noise sigma inside near-uniform patches
   (science frames have no flat-field pairs, and naive signal-binning would
   count scene texture as noise), the sky-patch level above the frame floor,
   noise at signal, and the sky spatial power spectrum (which catches banding
   and coherent noise a scalar sigma cannot).  The noise estimate is described
   under :ref:`sim-realism-noise-estimate` below.  The uniform 32 × 32 pixel
   patches lie on a grid that starts at the frame's corner.  A frame's sky
   patches are the darkest quarter of the patches whose noise sigma can be
   measured and is above 0.  The sigma of a tile of one constant value, such as
   zero-filled missing data, can't be measured.  Such a tile is set aside before
   the darkest quarter is chosen, so a large zero-filled area can't push the
   frame's dark sky out of it.

   On a frame filled with rings or a body, the darkest patches lie on the rings
   or the body.  Comparing their noise with the other frame's dark sky would set
   signal-dependent noise against sky noise.  So a patch counts only when it lies
   on dark sky, and the test uses two values from the camera's instrument entry.  The
   first is the calibrated sky residual, the level at which the simulator draws
   empty calibrated sky.  The second is the dark-sky ceiling,
   ``dark_sky_ceiling_if`` in the entry's ``detector`` block, in I/F.  A patch
   lies on dark sky when its mean is at most the ceiling above the residual.  The
   test applies to the patches of both frames, and a frame pair adds sky
   statistics only when both frames keep at least one patch.

   The sky power spectrum is measured on 64 × 64 pixel tiles, each made of four
   sky patches.  A frame ranks its tiles by their brightest patch and measures
   up to four of the darkest.  A tile's spectrum enters the comparison only when
   all four of its patches passed the dark-sky test.  Light from a ring or a limb
   beside a dark patch therefore stays out of the spectrum.

   The test looks only at each patch's mean level.  It never uses a noise sigma,
   because the sigma is the quantity being compared.  A tolerance scaled by the
   matched frame's sigma would shrink whenever the matched frame is too quiet,
   and real dark sky would then fail the test.  A tolerance scaled by the real
   frame's sigma would grow on rings and bodies, because noise grows with signal.

   Because the test uses only levels, it can't tell sky from content at the same
   level.  Sky brightened by scattered light can lie on either side of the
   ceiling.  Ring glare, glow in a ring gap or beside a limb, and the halo around
   a bright moon all brighten the sky this way.  Below the ceiling, the
   brightened sky counts as dark sky and is compared with the matched frame's
   dark sky.  Above it, the brightened sky drops out with the content.  The
   Cassini instrument page (:doc:`instruments/cassini_iss`) gives the CALIB
   cameras' ceiling and the real patch levels it was chosen from.

   If a camera's entry doesn't set a ceiling, its patches aren't tested, and
   every sky patch of both frames enters the sky statistics.  A camera whose
   products are raw DN can't set a ceiling.  The real product may have had its
   bias pedestal removed, while the matched frame keeps the simulator's pedestal,
   so the two levels can't be compared.

   If none of an instrument's matched frames has sky patches, each real frame's
   dark-sky patches enter the statistics alone, so the real sky statistics still
   appear.  If the camera doesn't set a ceiling, all of the real frame's sky
   patches enter.  If only some of an instrument's matched frames have sky
   patches, a pair whose matched frame has none is dropped.  If the real frame has
   no sky patches, neither frame of the pair adds any.  A real frame whose label
   says its compression was lossy is left out the same way (status
   ``lossy_compression``), because its sky carries block artifacts that the
   simulator does not draw.

   A frame downlinked through a companding table has a code step of several DN at
   the sky's level, which can exceed the noise.  Flat-fielding moves the calibrated
   frame off the table's levels.  The estimator then reads a tile that straddles two
   codes as the step's own spread, about half the step, instead of the noise before
   rounding.  The same noise reads anywhere from a third of its value to four times it,
   depending on where the sky falls against the code lattice.  So the comparison reads
   sky noise on such a frame only on tiles whose step is small against the noise.  The
   matched scene's detector maps each tile's I/F back to DN and adds the readout dark of
   its lines, which the calibration removes after the rounding.  The table gives the
   step there.  The detector's read noise and the shot noise of the level give the
   noise before rounding.  The model takes a tile on a code boundary to read
   ``sqrt(sigma**2 + step**2 / 4)``, so a tile counts when that stays within 25% of
   ``sigma``, which is a step of at most 1.5 ``sigma``.  This is a modeling heuristic,
   not a bound on the estimator, which reads a horizontal-difference median absolute
   deviation, or a lattice fit on a quantized tile of low noise or clipping, so a
   counted tile's read can still exceed 25%.  If either frame of the pair has
   sky tiles and none of them counts, the pair is recorded as ``quantization_limited``
   and neither frame adds samples to the noise ratio.  The pair's median steps and noise
   stay in the summary.  A frame that isn't downlinked through a table is not tested.

   The JSON summary's ``sky_comparison`` block reports these outcomes for each
   instrument.  It groups the frames by downlink: ``sqrt_lut`` holds the frames
   downlinked through a companding table, and ``native`` holds the rest.  Each
   group counts its frames by outcome (``compared``, ``dropped``,
   ``not_judged``, ``lossy_compression``, ``no_real_sky``, ``no_sim_sky``, and
   ``quantization_limited``).  It also gives the quartiles, over the compared
   frames, of the ratio of simulated to real median sky sigma.  The block's
   ``frames`` list has one entry per frame.  A table frame's entry also has
   ``real_step_dn``, ``sim_step_dn``, and ``noise_dn``.  Each step is a median
   over its own frame's sky patches, and ``noise_dn`` is a median at the levels of the
   real frame's sky patches.  A median is null when its
   patch list is empty, as when the real frame has none.  In each
   entry, ``real_level`` and ``sim_level`` are the median means of the patches
   each frame kept.  If a frame didn't keep any, its level is the median mean of
   all its sky patches.  A table frame's levels are null, and its
   ``level_excluded_reason`` states why: the level of a table frame comes only from
   patches that pass the uniformity test, and on such a frame those patches lie where
   the sky spans a code boundary.  They are content-bright fields that carry scattered
   light, which the simulated twins do not draw.  The frame's patches add to the sky
   noise pools, and their levels stay out of the pooled sky level above the floor.
   Every other frame's ``level_excluded_reason`` is null.

   The support label of figure 1 counts, on each side, every frame that adds any
   of its statistics.  The noise-at-signal statistic uses the uniform patches brighter
   than the darkest quarter.  A frame can therefore add that statistic even when
   its sky patches drop out, so the sky statistics can rest on fewer frames than
   the label shows.  ``n_sky_frames``, beside the support counts, gives the
   number of frames that added sky samples on the real side and on the simulated
   side.  These counts set the support labels of the sky statistics.
2. **Star PSF** -- star-cutout radial profiles and encircled-energy radii
   (EE50/EE80) on cohorts that contain star frames.  Each star's center is
   re-measured on both sides before its profile is taken: it is the
   positive-weighted centroid of the unsmoothed cutout, after the sky median is
   subtracted, in a 7 x 7 pixel box about the star's predicted place plus the
   frame's offset.  The same function serves the real frame and its twin, so an
   error in the real frame's offset does not widen only the real profile.  A star
   whose centroid lies more than 2 px from that starting place is left out, as the
   fit of a star's center in the star photometry tools may move it no farther.  The
   peak test, the contaminant guard, the saturation test, and the flat-top test run
   at the re-centered position.  For a cohort lacking star frames, the limb
   profile of figure 3 is the only PSF evidence.  The summary states this.
3. **Limb profiles** -- intensity profiles sampled along the outward normals
   of the navigator's predicted limb polylines (shifted onto the actual limb
   by each frame's operator-verified offset), reduced to 10-90% rise widths
   and binned by phase angle and apparent body diameter.  This is what
   ``BodyLimbNav``'s distance transform actually sees.  Absolute rise-width
   medians are estimator-specific (the 10-90% estimator biases roughly +17%
   at the widest profiles and -6% at the narrowest); both sides run the
   identical estimator, so estimator parity -- not the absolute median --
   is what makes the comparison fair.  One asymmetry survives parity:
   real-side profile centers inherit the sidecar offset's finite
   uncertainty and per-star catalog/distortion residuals, while sim-side
   centers are exact by construction, so misregistration inflates only
   the real widths and part of any tuned PSF wing may absorb
   registration error rather than optics.  The widths come only from the limb
   of the body the matched frame renders, so that every real width has a
   simulated width of the same body beside it, and a real width is left out
   when its profile runs onto anything other than its body and the sky.  The
   matched body is lit from the real body's direction, and its widths are taken
   only near the directions of the real widths from the body's center (see
   :ref:`sim-realism-limb-peak`).  The same limbs also give the
   position of each limb's gradient peak relative to the body's silhouette,
   described under :ref:`sim-realism-limb-peak` below.  Every resolved moon of a
   calibrated frame also enters the photometric-law study, which compares how
   the brightness falls across each disc under every law, described under
   :ref:`sim-realism-law-study` below.
4. **Ring edges** -- the same profile machinery along predicted ring-edge
   polylines (Cassini cohort).
5. **Dynamic range** -- fraction saturated, fraction near the frame floor,
   and signal-percentile stretch, always inside exposure strata: an
   unstratified comparison measures what the spacecraft pointed at, not the
   renderer.
6. **Artifact rates** -- measured rates of lost/interpolated lines and
   single-pixel spikes, with a cross-frame split of spikes into stationary
   (hot pixels, which recur at fixed detector positions and stand alone, their
   frame's other spikes lying farther than 6 px away) and transient (cosmic rays,
   and spikes with a closer neighbor, which are scene content), compared against
   the detector defaults.
7. **Technique diagnostics** -- for a handful of matched real/sim pairs the
   full navigator runs on both frames and the per-technique diagnostics
   (inlier counts, residual scatter, confidences) are tabulated side by
   side.  The navigator predicts each star's signal from the same star limit on
   both frames: the camera's star photometry at the frame's exposure, filter,
   readout mode, and gain state.  So the star techniques' predicted SNR and
   brightness margin compare the two frames directly.

Matched frames
--------------

Every real frame gets exactly one matched simulated frame: the same
instrument signal chain (``artifacts: {instrument_defaults: true}`` on the
instrument whose ``data_units`` match the cohort's products -- e.g.
``coiss_calib_nac`` for the Cassini CALIB cohort), the same exposure, and
scene content of the same class -- a star field for a star frame, an
ellipsoid at the real body's apparent diameter and phase angle for a limb
frame, a multi-feature ring system for a ring frame, near-empty sky for the
negative and scattered-light frames.  Scene seeds derive from the real
frame's image id, so the whole match is deterministic: re-running the runner
reproduces every simulated frame and every statistic bit for bit.

A ring frame's matched scene is chosen by its geometry. When no placement keeps Saturn out
of the frame and the rings clear of the body, or the navigator's ring model emits no ring
feature from the scene, the pair is left out of both sides and its image id is listed in the
summary's ``twins_without_rings``.

A star frame's matched scene holds the catalog stars in the real frame's field
of view.  The navigator's star
catalog reduction runs on the real frame and predicts where each star falls
(``spindoctor.sim.twin_stars`` chooses the stars, and
``util.sim_realism.sim_realism_twin_stars`` places them).
Each star is then moved by the frame's operator-verified offset to where it
appears in the real image, and it keeps its catalog magnitude.  The offset is a
correction to the pointing given by the SPICE kernels furnished when the real
frame was navigated.  The renderer
dims every star by the throughput of the real frame's filter, as the real filter
does, so the filter decides how many of the stars can be seen.  Through a narrow
filter, only the field's few bright stars show.

The list stops at a faint cutoff that depends on the camera, the exposure, and
the readout binning, but not on the filter.  It is the cutoff the renderer uses
for its background sky stars
(:func:`spindoctor.sim.render.radiance.compose.sky_star_faint_cutoff_mag`), worked
out for the matched scene through the clear filter.  A star at the cutoff delivers
a total signal equal to the camera's read noise over the star's core.  The core
covers 2π σ² pixels, where σ is the Gaussian width of the matched scene's star
image along its wider axis, and never less than one pixel.  The read noise is the
camera's published value for its readout mode, never taken as less than 1 in the
camera's own units.  Finding a star takes several times that signal, so the list
holds every star the simulated camera could show through the clear filter, and no
filter shows a star the clear filter can't.

The list holds every catalog star inside the frame down to the cutoff or to V 16, the
catalog's limit, whichever is brighter.  When the cutoff is fainter than V 16, the
matched scene's ``sky_counts`` block draws the stars from V 16 to the cutoff, so no star
is drawn both from the list and from the count law.  The navigator keeps only the
100 brightest stars in and around the frame (``sky.stars.max_stars``), which is plenty
to navigate on.  A dense field holds far more stars than that down to the cutoff: the
26-second wide-angle frame W1580760393 has 15,269 catalog stars in and around it down to
its cutoff of V 18.2 (14,727 of them inside the frame at the catalog's predicted pointing).
Its list keeps the 9,105 no fainter than V 16, of which 8,777 lie inside the frame at that
pointing, and a body or ring hides none of those 9,105.  The catalog
reduction can list a star twice, and the matched scene keeps one copy, since two would
draw the star at twice its brightness.  A star
that lies behind a body or an opaque ring in the real frame is left out, because
the real frame can't show it and the matched star scene has no body or ring to
hide it.  The test is the navigator's own.  It looks at a grid of points around
the star, out to 5 pixels along each axis (``sky.stars.body_conflict_margin``).  The
star is hidden if the planet or one of its moons covers any of those points.  It
is also hidden if an opaque ring covers at least a quarter of the points that lie
on the ring plane (``sky.stars.ring_occlusion_min_opaque_fraction``).  The navigator
skips the test for a star that overlaps another star, because it already leaves
such a star out of navigation.  The matched scene applies the test to every
star, since in a dense field most stars overlap another.  It tests only the stars no
fainter than the catalog's limit, up to 2,000 at a time in one geometry pass: the 9,105
stars of W1580760393 take five passes, 37 seconds measured on 2026-12-25 with other heavy
runs sharing the machine.  A field
that has no catalog star inside the frame gives a matched frame without catalog stars.  The
catalogs and the SPICE kernels are deterministic, so the matched star scene is
reproducible from the real frame.

The simulator's star brightness is not yet tied to a brightness scale measured on
real star images.  A simulated star can come out fainter than a real star of the
same catalog magnitude, so the matched star frames give fewer star cutouts than
their real frames, and their stars stand less far above the noise.

.. Measuring the simulated star brightness scale on real frames is issue 895.  The
   catalog reduction's repeated star is issue 994.

Both sides then run *identical* extraction code -- the same patch finder,
the same profile sampler, and the navigator's own feature extraction
(``NavOrchestrator.prepare``) to place limb, ring, and star geometry -- so
estimator bias cancels in the comparison.

.. _sim-realism-noise-estimate:

The sky-noise estimate
----------------------

The noise sigma of a near-uniform 32 × 32 patch is measured in one of two ways
(``util.sim_realism.noise.patch_noise_sigma``).  Which way depends on
whether the patch's values are quantized.  A patch counts as near-uniform when its
total standard deviation is at most twice its noise sigma.  This is the *structure
test*, and it rejects patches crossed by a limb, a ring, or a bright star.

Some products store values that can take any real value.  A calibrated frame that
was flat-fielded pixel by pixel is one.  A patch of such a frame is measured from the
differences between horizontally neighboring pixels, the *paired differences*.  The
differences cancel scene structure that varies slowly across the patch.  The
per-pixel sigma is their median absolute deviation times 1.4826, divided by the
square root of 2.  Because it is built from medians, a star, a cosmic ray, or a hot
pixel in the patch does not inflate it.

Other products store values on a lattice of equally spaced levels, such as raw frames
in whole DN or 8-bit I/F products.  The spacing of the levels is the *step*, and a
patch whose values sit on such a lattice is *quantized*.  A quantized patch needs more
care.  When its noise is smaller than a step, most neighboring pixels share a value,
and most paired differences are 0.

Deciding whether a patch is quantized
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The step is found by ``util.sim_realism.noise.quantization_step``.  Its
first guess is the smallest gap between two distinct values in the patch.  The step
and the lattice's origin are then fitted by least squares to the levels of the
central 98% of the values.  The fit matters for products stored as 32-bit floats.
Whole DN scaled into floats still form a lattice, but each scaled value carries its
own small rounding error.

When the central values sit on fewer than two levels, the fit can't find a spacing
from them alone, so it also uses the nearest level on each side.  It leaves out a
side's level when that level is more than twice as far away as the other side's.  A
bright pixel far above the sky therefore stays out of the fit whenever the sky has a
level less than half as far away on the other side.

Each level is then tested against the fitted lattice.  It passes when it lies within
a thousandth of a step of a lattice level, or within its own float rounding error,
whichever is larger.  A level outside the range of the fitted levels is also allowed
the fit's uncertainty at that distance.  Far enough out, that allowance reaches half
a step, and the level passes whatever its value.

Some values can't be placed on the lattice at all.  When a value's own float rounding
reaches half a step, it could stand for any of several lattice levels.  A bright
pixel far above a finely quantized sky is an example.  Such a value is left out of
both the fit and the test.

One level that fails the test takes the whole patch off the lattice.  A bright pixel
500 steps up and four tenths of a step off a lattice level is enough.  The patch is
then measured from its paired differences, as a continuous patch is.  When the noise
is below a step, that reading is low, because most neighbors share a value.

The patch must also be able to fill the lattice.  Two conditions check this.  The
central 98% of the values must span no more steps than the patch has pixels, and the
step must be well above the spacing of floating-point numbers at those values.
Without these conditions, every frame stored as 32-bit floats would count as
quantized, because its values are all whole multiples of the float spacing.

Every value must lie within 2\ :sup:`31` steps of the central levels.  This keeps the
estimators' whole-step arithmetic exact.  A fill value such as -10\ :sup:`17` beside
a sky in whole DN is outside that bound, so the patch does not count as quantized.  A
fill value inside the bound, around a billion steps from the sky, can still keep the
quantized fit from converging, and the patch then reads NaN.

Finally, at least two levels must each pin down a single lattice level.  A level does
so when its own rounding plus the fit's uncertainty there stays under half the fitted
step.  The step is refitted across those levels.  When fewer than two levels qualify,
the step is unknown, and the patch does not count as quantized.  This can happen when
the fitted step comes out well below the smallest gap, so that even the central
levels' own rounding reaches half a step.

Paired differences on a lattice
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On a lattice, every paired difference is a whole number of steps.  Their plain median
absolute deviation is then always a whole or half step, and it jumps as the noise
changes.  On Gaussian noise rounded to whole DN, it reads 16% low at a sigma of 2.5
DN.  At 10 and 20 DN, it can still take only values about 5% apart.

So on a lattice, the differences are read from their histogram instead.  Each
whole-step difference is treated as spread evenly across its step, from half a step
below its value to half a step above.  The median and the median absolute deviation
then vary smoothly with the noise.  The rounding and this spreading together add 1/8
of a step squared to each pixel's variance, and the estimate subtracts it.

The median estimate then lies within 0.6% of the true sigma from 2 DN up, and within
2% from 1.25 DN up.  Below that it drifts as more neighbors share a value: by up to 5%
at 0.75 DN and 15% at 0.5 DN.

Two rules settle ties.  Sometimes exactly half the differences lie on each side of a
run of empty steps.  Every point of the run is then a median, and the estimate takes
the run's midpoint, as the median of an even number of values does.  In the same way,
when every deviation over a range takes in exactly half the differences, the median
absolute deviation is the middle of that range.

Choosing between the differences and the fit
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A quantized patch is measured either by its paired differences or by fitting the
quantization itself.  The differences come first when they resolve the noise, because
they are robust.  They cancel structure that varies slowly across the patch, and
their median ignores a minority of contaminated pixels.  The fit reads the spread of
every level's population as noise.  A texture its smooth surface can't follow, or a
block of bad pixels, therefore inflates it.

The *bulk* of a patch is the run of occupied levels that holds the most pixels.  An
empty level ends a run, but noise many steps wide leaves empty levels in its tails.
So a run may span a stretch of empty levels up to 1.5 paired-difference sigmas wide.
A pixel separated from the bulk by a wider gap is *cut off* from it.  A hot pixel is
one example.  A zero-filled dropout under a sky several sigmas above zero is another.

A patch is *clipped* when its lowest or highest level gathers the values beyond it, as
at the zero floor or at saturation.  To count as clipped, that level must belong to
the bulk and hold more than 1% of the patch's pixels plus three.  Clipped pixels
shrink the differences, and the fit models the clipping.

The rule is this.  A quantized patch is measured by its paired differences when they
give at least two steps and the patch is not clipped.  Every other quantized patch is
fitted.

Paired differences assume that neighboring pixels carry independent noise.  A product
resampled after readout, such as a geometrically corrected frame, mixes each pixel
with its neighbors, so its differences read the noise low.  On the 205 sky patches of
the Voyager frame C3446143, for example, the differences gave a median of 1.68e-3 I/F.
The fit gave 2.55e-3 on the same patches, so the differences read about a third
lower.  The simulator resamples a Voyager frame the same way.  It draws the frame on the
camera's raw grid and resamples it to the GEOMED grid, and it does so for the matched
scenes.  Both sides of the comparison therefore carry the correlated noise and are
measured the same way.

On a resampled product, a patch near two steps would get one estimate or the other by
chance.  Noise of 3 DN smoothed across neighbors reads about 1.7 DN from its
differences and 3 DN from the fit.  So an unclipped patch is not measured when its
differences read below two steps and its fit reads 2.5 steps or more.  A block of
pixels on one value inside the sky's range makes the two disagree in the same way: it
shrinks the differences and widens the fit.  A zero-filled border on a sky near zero
is an example.

The quantized fit
^^^^^^^^^^^^^^^^^

The fit (``util.sim_realism.noise.lattice_noise_sigma``) models each pixel
as a smooth surface plus Gaussian noise, rounded to the nearest lattice level.  The
surface is a quadratic in the pixel's row and column, so it follows a gradient or a
gentle curve across the patch.  Its six coefficients and the noise sigma are fitted
together by maximum likelihood.  Neither a gradient nor a curve is therefore read as
noise.

Each pixel is fitted against a *window* of levels around the surface.  The window
reaches three fitted sigmas beyond the surface on each side, and its end levels are
open-ended.  A pixel on or below the window's lowest level is known only to lie below
that level's upper edge.  A pixel on or above the window's highest level is known
only to lie above that level's lower edge.  So every pixel enters the fit.  The tails
of noise many steps wide count in full.  A hot pixel or a cosmic ray counts only as
one more pixel beyond the window's edge, however bright it is.  A pixel cut off from
the bulk counts only as lying beyond the bulk's end.

The first window comes from a least-squares surface and a robust sigma.  Each fit
then rebuilds the window from its own surface and sigma.  The fitting stops when a
window repeats one already fitted, or after ten fits.  A poor first guess costs only
another fit or two.  A clipped patch, where half the values share one level, gives
such a guess.

The patch's lowest and highest levels are open-ended too, when they belong to the
bulk.  A patch clipped at the zero floor or at saturation gathers every value beyond
the clip onto one level.  With that level open-ended, the clipped patch is fitted as
an unclipped one is.

Patches the fit does not measure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The fit returns NaN, and the patch is skipped, in four cases.

The first is a patch with too many pixels beyond the noise.  Gaussian noise puts
0.27% of its pixels beyond three sigmas.  The fit counts the pixels that lie beyond
their windows or are cut off from the bulk.  When they exceed that fraction by more
than 1% of the patch plus three pixels, the patch holds something other than noise.
In a 32 × 32 patch, that means more than 16 pixels.  A pixel on a clipped floor
counts only when it lies below its window, and a pixel on a clipped ceiling only when
it lies above its window.  Where the surface dips below the floor, the floor gathers
the values beneath it, so a floor pixel above its window is where it belongs.

The second is an overfull end level.  A contaminant right next to the bulk's levels
piles onto one level.  If that is the patch's lowest or highest level, the fit takes
the pile for a clip and widens to follow it.  So after the fit, the bulk's lowest and
highest levels are each compared with the number of pixels the fitted model predicts
for them.  An open end level is predicted to hold all of the model's mass beyond its
inner edge.  The patch is not measured when either level holds more pixels than
predicted by more than four times the square root of the prediction, plus 0.27% of
the patch, plus three pixels.  On about 12,000 patches of rounded Gaussian noise from
0.3 to 10 DN, flat, tilted, or curved, and clipped or not, no end level came within
3.7 pixels of that limit.

The levels between the end levels are not checked, because a real camera's levels
need not be equally wide.  In the darkest sky of real Galileo frames, the fullest
level holds about 1.4 times the pixels the fit predicts for it, and its neighbors hold
fewer.

The third is a patch with too few populated levels.  The sigma can be measured only
when at least three levels each hold at least two pixels, counting each window's end
levels as holding the pixels beyond them.  One stray pixel on a third level does not
count as a level.  When the pixels take only two values, they fix only one proportion
along the surface.  Every sigma, paired with a matching surface, reproduces that
proportion, so the sigma can't be measured.  This happens when the noise is below
about a third of a step, most often when the sky level sits near a half step.

The fourth is a fit that fails to converge.

How accurate the estimate is
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both estimates were measured on Gaussian noise rounded to whole DN, in 32 × 32 patches
at random levels.  The sky was flat, tilted by 12 DN from corner to corner, or curved
into a bowl 4 DN deep.  It was unclipped, clipped at the zero floor, or clipped at a
ceiling of 4095 DN, with about half its values on the clipped level.  Each
combination was measured at sigmas of 0.2, 0.3, 0.5, 1, 1.5, 2, 3, 5, 10, 20, and 50
DN, with 200 patches each.

The median estimate, over the patches whose sigma can be measured, lies within 1.3%
of the true sigma at every sigma for unclipped sky.  For clipped sky, it lies within
2.7%.  The 10th and 90th percentiles of the estimates show their spread:

- For unclipped sky from 1 to 1.5 DN, which the fit measures, they lie within 3.6% of
  the true sigma.
- For unclipped sky from 2 DN up, which the differences measure, they lie within 5.8%.
  The fit is more precise there, but it follows structure the differences ignore.
- For clipped sky, which the fit measures at every sigma, they lie within 5.6% from
  1 DN up.
- Below 1 DN, they spread wider, to about 11% at 0.2 DN.

Neither the end-level check nor the rule for disagreeing estimates turns away any of
these patches.

Both estimates give the sigma of the noise before rounding.  A product that was
quantized and then rescaled pixel by pixel, such as a flat-fielded frame, no longer
sits on a lattice.  Its estimate therefore also includes the rounding's own spread,
the step divided by the square root of 12.  That adds about 4% to a sigma of one step,
and less to a larger one.

Contaminated patches
^^^^^^^^^^^^^^^^^^^^

A few contaminated pixels raise the estimate a little.  On a flat sky at 1 DN, which
the fit measures, a hot pixel and a two-pixel cosmic ray far above the noise raise it
by about 2%.  Four pixels four sigmas above the sky raise it by about 1%, and ten
pixels three sigmas above the sky by about 3%.  At 0.3 DN, each of these raises it by
up to 6%.  At 2 and 5 DN, where the differences measure, each raises it by 3% or less.

An eight-pixel cosmic ray one level above the highest noise level piles onto the
bulk's highest level.  The end-level check then refuses 82% of such patches at 0.3
and 0.5 DN, 62% at 1 DN, and 19% at 2 DN.  On the rest, the fit reads about 3% high,
except at 0.3 DN, where it reads about 26% high.

A contaminant that covers many pixels is cut off from the bulk, caught on an end
level, or measured by the differences.  Two rows of zeros under a sky at 9 DN with a
sigma of 1 DN leave so many pixels beyond the bulk that the patch is not measured.
So do 8 zero-filled columns at the edge of a sky at 100 DN.  A fit that took the zeros
for a floor clip read 1.55 and 22.6 times the true sigma.  With a sigma of 3 DN, the
differences measure the patch with zero-filled columns, and it fails the structure
test.

When the sky itself is floored at 0, rows of zeros join the bulk as its lowest level.
Under a sky at 9 DN with sigmas from 1.5 to 3.5 DN, two or five such rows left 399 of
400 patches unmeasured.  A fit that took the zeros for a clip read 1.2 to 2 times the
true sigma, and those patches passed the structure test.  The one patch measured, two
rows under a sky of 3.5 DN, read 21% high.

One case is still measured wrongly.  When the sky's own noise reaches below zero, the
zero rows sit inside the patch's levels.  The differences then measure the patch
whenever they read two steps or more, and the zero rows' own differences, all 0, pull
the estimate low.  Under a sky at 9 DN with a sigma of 3 or 4 DN, two rows read about
8% low and five rows about 21% low, and such patches pass the structure test.  At 3
DN, about half the patches have every pixel at 0 or above, and those are not measured.

The divergence statistic
------------------------

Each sample kind is reduced to one scalar: the Wasserstein-1 distance
between the real and sim distributions, computed on quantile-clipped data
(each sample winsorized at its own 1st/99th percentiles) and normalized by
the real distribution's interquartile range
(``util.sim_realism.divergence.w1_divergence``).  W1 is a
transport metric in the variable's own units -- a normalized value of 1.0
means the distributions are displaced by about one real IQR -- but it is
not outlier-robust, so the clip keeps a noise statistic from silently
measuring an artifact statistic's tails.  The number has no fixed pass/fail
threshold.  It is reported per figure of merit and judged by a human against
the cohort's support.

Curve kinds (the sky power spectrum and the star / limb / ring
profiles) get the same scalar through
``util.sim_realism.divergence.w1_between_densities``: the
frame-averaged curve on each side is treated as a nonnegative density
over its axis, and the W1 along that axis (normalized by the real
density's IQR) lands in the summary's ``curve_divergences`` block.  The
pooled FOM 3 scalar (``limb_width_copop``) pools only strata populated
on both sides; one-sided strata are recorded in the summary
(``limb_bins_real_only`` / ``limb_bins_sim_only``) rather than folded
into a mixture whose pooled W1 would measure stratum composition
instead of width.

Cohort support labels
---------------------

A distribution statement needs frames on both sides.  Each figure of merit, and each
statistic within it, carries a support label per instrument:

- ``supported``: 8 or more contributing frames.
- ``limited``: 2 to 7 contributing frames.  The statistic is reported with a caveat.
- ``unsupported``: fewer than 2, too few to say anything about the distributions.

The frames are counted separately on the real side and on the simulated side, and
the smaller count sets the label.  So a statistic that has real samples but lacks
simulated ones is unsupported.  The summary's ``fom_frames`` gives both counts for
each figure of merit.  Each entry under ``divergences`` and ``curve_divergences``
gives its own ``n_real_frames``, ``n_sim_frames``, and ``support``.  An unsupported
statistic's divergence is still written to the summary, but it says nothing about
the distributions.  Where a
figure of merit is unsupported and no independent evidence exists, that instrument's
simulated frames rest on *unverified forward-model fidelity* for that figure.  The
report says exactly that rather than implying a match that was never measured.

.. _sim-realism-record:

The record and the bands
------------------------

The committed summary of the realism match is the *record*.  Each run of the match
rewrites it, at ``util/sim_realism/realism_results/realism_summary.json``, and a run
worth keeping is committed.  No test reads it, and CI does not run the match, because
the match needs the image library's holdings, SPICE kernels, and star catalogs, and
takes about an hour.  The record is where the simulator report's numbers come from.

The summary records the code that made it.  ``code_commit`` is the commit checked
out, and ``code_dirty`` says whether tracked files differed from that commit.  Both
are read with git before the match starts.  If git cannot tell the commit, the match
stops with an error.  The match writes its own ``realism_*.png`` figures and the
summary, and an earlier run leaves those changed until they are committed.  So changes
to them are left out of ``code_dirty``.  A change to any other tracked file marks the
checkout dirty, even another tool's figure in the same directory.

A second tool, ``util/sim_realism/realism_regression.py``, measures how far each
statistic moves between runs on unchanged code.  Navigation is not bit-for-bit
repeatable, so a new run never reproduces the record exactly, and the spread says how
much movement is noise.  The tool is meant for instruments whose cohort matches in a
few seconds, such as LORRI, whose two frames take about seven seconds.  It matches one
instrument again and again, each run in its own process, and writes the band table:

.. code-block:: bash

   python -m util.sim_realism.realism_regression nhlorri

The tool measures every instrument the table lists when none is named.  Instruments
given on its command line are measured instead, and the table keeps the other
instruments' bands.  If the table is missing or empty, the tool starts one from the
instruments given, and it stops with an error if none are given.

The band table is ``util/sim_realism/realism_regression_bands.json``.  For each
instrument, it gives the number of runs measured.  For each held statistic, it gives
the measured value, the run-to-run spread, and the band.  A statistic is held when its
support label is ``limited`` or ``supported``.  For a sample kind, the held values are
the normalized W1 (W1/IQR) and the real and simulated medians, each when it is a
number.  For a curve kind, the held value is the W1/IQR.  The spread is the largest
minus the smallest value over 10 runs on unchanged code.  A band's half-width is the
larger of 3 times the spread and 2% of the statistic's measured value.  The 2% floor
covers arithmetic differences between machines, which a spread measured on one machine
can't show.  ``band_rule`` in ``util/sim_realism/realism_regression.py`` is the same
rule in code.  Every band is two-sided, because a number that looks better can come
from a worse simulator.

The table stores each value to six significant digits and each spread rounded up to
three, and each band is computed from those stored numbers.  Because the spread is
rounded up, no band is narrower than 3 times the spread measured.  In the LORRI
measurement of 2026-12-25, all 19 held statistics came out identical in all 10 runs.
So every band is the 2% floor, and a statistic whose value is 0, such as the fraction
of lost lines, is held to exactly 0.  A table is refused when it is empty or when an
instrument's entry is empty.

The same module compares a fresh run with the record, and the table with the record.
``compare_with_record`` lists the held statistics of a fresh run that moved beyond
their bands, appeared, or disappeared.  ``check_record_against_bands`` says whether the
table describes the record: the statistics the record holds for an instrument must be
exactly the table's, and each recorded value must lie within its band of the table's
measured value.  After a deliberate change to the simulator, regenerate the record, and
remeasure the bands if the comparison is wanted:

.. code-block:: bash

   python -m util.sim_realism.sim_realism
   python -m util.sim_realism.realism_regression

Two deliberately broken simulators showed what the bands catch.  With the LORRI PSF
core drawn three times too wide, nine statistics left their bands.  Among them is the
EE50 W1/IQR, which fell from 2.36 to 1.05.  With the LORRI read noise ten times too
high, eight statistics left their bands.  Among them is the simulated signal stretch
from the 50th to the 95th percentile, which rose from 2 to 20 DN.  The LORRI sky-noise
statistics themselves are unsupported: the real frames hold one sky patch between them, and the
simulated frames hold none, so those statistics have a real side only.  So
the read noise shows in the dynamic-range and star statistics instead.

The unit tests of the helpers, the statistics modules, and the study are in
``util/sim_realism/tests/``.  Run them from the root of the checkout with
``python -m pytest util/sim_realism/tests``.  CI runs them with the rest of the unit tests.

.. _sim-realism-limb-peak:

The limb gradient peak
----------------------

The limb rise width of figure of merit 3 says how fast a limb fades, but two limbs
can fade over the same width and still put their steepest point at different
radii.  ``BodyLimbNav`` locates a limb at that steepest point, the *gradient peak*,
so a simulated limb whose peak lies in the wrong place gives the technique a bias
that real images don't have.  The realism match therefore also measures, for each
limb, how far the gradient peak lies from the body's true silhouette, the edge of
the body in exact geometry.  The measurement is in
``util.sim_realism.limb_peak``, and the realism match's use of it is in
``util/sim_realism/sim_realism_limb_peak.py``.

**One limb's offset.**  The limb is the polyline the navigator's feature extraction
places, the same one the rise widths use.  Each of its vertices is read along its
direction from the body's center: the navigator's own normals point only in steps of
45 degrees, and a measurement along them would change as the limb turns in the image.
On a real frame the center is the body's predicted center moved by the verified offset;
on a matched frame it is the center the scene states.  For each vertex, the silhouette
point along that direction comes from each side's own geometry.  On a real frame, oops
traces rays along it every 1/64 px and finds where they stop hitting the body in its
SPICE shape.  A mission's frame reader can give some bodies other radii for this trace
than the frame's kernels do, when the kernels' radii are known to be out of date; the
shape returns to the kernels' once the trace is done, so nothing else sees the change.
The instrument chapters say which bodies and why (see :doc:`instruments/cassini_iss`).
On a matched frame, the silhouette is the circle the scene states.  Only the lit half
of the limb is measured, because the unlit half has no edge against the sky.  On a real
frame a vertex counts when the Sun is above the horizon just inside the silhouette.  On
a matched frame it counts when its direction from the center leans toward the light.

The image is sampled along that direction from 4 px inside the silhouette point to
4 px outside it, every 0.05 px, by cubic spline interpolation.  The peak is where the
brightness falls fastest within 3 px of the silhouette, refined by a parabola
through the three samples around it.  A vertex gets no peak when its samples leave
the frame, when the disc side is not brighter than the sky side, or when the
steepest fall lies at either end of the 3 px search.

The vertices' peak distances are then fitted with one radial offset for the whole
limb and a translation of the limb, using a robust fit (a Tukey biweight) that drops
vertices on a crater rim or a cosmic-ray hit.  A translation moves each vertex's peak
by its component along that vertex's direction, so along an arc that turns through a
wide angle the two separate.  An error in a real frame's verified offset or in the
body's ephemeris moves the translation and leaves the radial offset alone, and so
does the half pixel between the two coordinate conventions.  A real frame therefore
doesn't have to be star-navigated to contribute.

**Other bodies near the limb.**  A real limb can pass in front of another moon, or
have the planet, the planet's rings, or its shadow just beside it.  A vertex there
measures that other light as well as the limb's.  So a real vertex is left out when
any sample of its track, inside the silhouette or outside it, lands on another body's
disc (whether that body lies in front or behind, lit or dark), on the planet's disc, on
the planet's main rings (in front of the body or over the sky beside it), or in the
planet's shadow on the body.  These come from the same geometry as the pixels the disc
fits leave out (see :ref:`sim-realism-law-study`), widened by the same 3 px for the
blur, with every other body counted rather than only the nearer ones and with the rings
beside the body added.  Only its own body and the sky then lie along a kept vertex's
track.  The rule applies to the gradient peak, whose track reaches 4 px to each side of
the silhouette, and to the rise widths and profiles of figure of merit 3, whose track
reaches 8 px to each side of the vertex.

**Short arcs.**  Along a short arc a translation of the limb moves every vertex's
peak almost as the radial offset does, so the fit cannot tell the two apart, and a
small error that varies along the limb grows into a large error in the offset.  The
fit gives the correlation between the offset and the translation.  Read along each
vertex's direction from the center, it depends only on which directions the kept
vertices cover, however the limb is turned in the image: 0 for a full circle, 0.90 for
an evenly sampled half circle, and 0.995 for a quarter circle.  A real limb whose
correlation exceeds 0.97 is left out, with the reason in the record.  The lit part of a
limb is a half circle, and an evenly sampled arc reaches 0.97 at about 135 degrees, so a
limb that loses more than about a quarter of its lit half, to the frame's edge or to
another body, is left out.  A frame in which Dione passes in front of Rhea brackets the
threshold.  Dione's whole limb reads 0.91, and 0.88 with the 84 vertices in front of
Rhea's lit crescent left out; Rhea's limb reads 0.95.  With every vertex whose track
crosses Rhea left out, 43 vertices on a 46 degree arc remain.  They read 0.9997, and
their offset, +2.0 px against +0.08 px for the whole limb, is known to only 0.40 px.  A
limb whose radial offset is known to worse than 0.2 px is also left out, so that arc
is refused on both counts.

**Pairs of limbs.**  A matched frame renders one body, the largest body of its real
frame, so each frame measures the limb of that body alone.  A pair of frames
contributes only when both of them measured it, and then each gives one offset.
The navigator places no limb at all for some bodies: a resolved body it treats as
highly irregular, such as Prometheus, or one whose shape lies too far from its
ellipsoid, such as Pan.  The matched sphere always has a limb, so for such a body the
matched frame's limbs are not measured at all, in the rise widths as in the peaks.
Other bodies in a real frame are left out, since their matched frame doesn't hold
them.  The matched body is lit from the direction the real body's light comes from, the
one that best explains the real disc's incidence angles.  The matched frame's limb is
then measured over the same stretch of limb as the real one: each vertex's direction
from the body's center is measured from the direction the light comes from, and a
matched vertex counts only when a real vertex the real fit kept lies within twice the
real vertices' median spacing of its direction.  The median leaves out the widest gap
between them, the stretch of limb the real fit did not use, so two real vertices
1 degree apart match only the directions near them.  A stretch of limb whose peaks the
real fit dropped as outliers is left out of the matched limb in the same way.  The
matched frame's rise widths
are taken the same way, near the directions of the real widths.  The short-arc limit
is applied to the real limb alone; over the same directions the matched limb reads
nearly the same
correlation (on Rhea in N1489603610, 0.942 real and 0.942 matched).  Every limb
refused on either side is listed in the record's ``limb_peak_refusals`` with its
reason.

**Clipped discs.**  A real disc that reaches the camera's saturation level reads one
flat level over its brightest part, so its limb rises to a plateau and its I/F is the
clip level.  A disc counts as clipped when at least 1% of its interior pixels are
clipped.  Calibration rescales each pixel, so the flat top reads many values in a
calibrated product.  A calibrated frame's clipped pixels therefore come from its raw
product, when the instrument records them there.  An instrument chapter describes such a
raw product and gives the counts of clipped discs.  On a raw-DN cohort the test reads
the frame itself, at the camera's saturation level.  A clipped disc has no real limb and
no albedo.

**Bins and band.**  Each limb's radial offset is one sample of kind
``limb_peak_<bin>``, in the same phase and diameter bins as the rise widths.  The
JSON summary's ``limb_peaks`` block gives, for each instrument and bin, the number of
real and matched limbs, the median of each, the band, and whether the matched median
lies within it.  The band comes from the real limbs alone, and only a bin with at
least 3 real limbs has one.  It is centered on the real median, and its half-width is
2 standard errors of the mean: the robust scatter of the bin's own real offsets (1.4826
times their median absolute deviation) divided by the square root of their number,
and never less than 0.1 px.  In a bin with one or two real limbs, a single limb that
the body's shape pulls off its shape model's silhouette sets the median, so such a bin
records both medians and no band or verdict.

**What the real limbs show.**  On 2026-11-27 the Cassini NAC cohort gave 15 paired
real limbs and the WAC cohort 1.  Four real NAC limbs are left out.  A Dione limb
1,162 px across that runs off the frame keeps a 128 degree arc, which reads 0.979, and
is left out for its short arc.  Three are left out for their precision: a Rhea limb that
runs off the frame (0.31 px), a Dione limb mostly off the frame (0.30 px), and the
Dione limb in front of Rhea, of which 38 vertices on a 41 degree arc remain (0.40 px).
The real limbs of bodies under 400 px across lie close to the silhouette.  Over 11 limbs
of Mimas, Tethys, Dione, and Rhea, between 15 and 136 degrees phase, their median offset
is +0.09 px, with a robust scatter of 0.15 px; one of them, a Mimas 377 px across, peaks
1.63 px outside.  The 4 limbs of bodies over 400 px across scatter more, from -0.65 to
+1.17 px.  At those scales a pixel is 0.6 to 1.4 km, so the difference between a body's
shape model and its true shape is a large part of a pixel, and the scatter mostly
measures that.  There are too few real limbs to bin by the incidence angle at the limb
as well.

**How bright the matched bodies are.**  A matched body takes the real body's
brightness, through its ``normal_albedo``.  On a calibrated real frame, each disc
pixel's I/F divided by the matched body's law's value at that pixel's incidence and
emission angles is one estimate of the normal albedo, and the median over the disc
sets it (``util.sim_realism.albedo.disc_normal_albedo``).  A pixel counts
when it survives three steps of erosion of the body's mask, each to a pixel's four
neighbors, which puts it at least 3.5 px inside the silhouette along a row or a column
and about 2.1 px inside along a diagonal.  It also needs the cosines of incidence and
emission both at least 0.3.  The angles come from the real frame's SPICE geometry,
computed at each image pixel's center after the frame is moved by its verified offset,
fraction and all (``util/sim_realism/sim_realism_body.py``).  A pixel that a nearer
body, the planet's main rings, or the planet's shadow covers is left out, as the disc
fits leave it out.  The clipped-disc test reads the same pixels.  The value includes
the surface's darkening with phase, since the laws have no phase function: a Dione disc
at 34 degrees phase in the RED and GRN filters measures 0.50, and one at 107 degrees
through a methane-band filter 0.14.  A raw product is not in I/F, and a clipped disc's
I/F is the clip level, so either leaves its matched body white.  The same measurement
made on the matched frame gives back the albedo it was given to 0.1% on the four NAC
limb frames.  Over all 22 matched NAC frames that take an albedo it comes back within
1.6%, least closely on small discs and at high phase.

**What the matched limbs show.**  On 2026-11-27, with each matched body at its real
body's brightness and lit from its real body's direction, two NAC bins have at least 3
real limbs (offsets in pixels, negative inside the silhouette):

.. list-table::
   :header-rows: 1
   :widths: 16 14 14 14 14 14 14

   * - Bin
     - real median
     - real scatter
     - band
     - matched median
     - n real / matched
     - verdict
   * - phase below 60, over 400 px
     - +0.83
     - 0.50
     - 0.58
     - +0.01
     - 3 / 3
     - outside
   * - phase 60 to 120, 100 to 400 px
     - +0.09
     - 0.02
     - 0.10
     - +0.09
     - 3 / 3
     - within

In the bin at 60 to 120 degrees and 100 to 400 px, the three real limbs, of Dione and
Tethys between 75 and 111 degrees phase, lie from 0.06 px inside the silhouette to
0.10 px outside it.  Their median, 0.09 px outside, lies 0.005 px from the matched
median.  The Dione limb at 107 degrees phase, through a polarizer and a methane-band
filter, lies 0.10 px outside its silhouette, and its matched limb 0.12 px.  The Tethys
limb at 111 degrees lies 0.06 px inside, and its matched limb 0.09 px outside.
The Dione limb in front of Rhea is left out for its precision once the vertices in front
of Rhea are dropped.

The bin below 60 degrees and over 400 px lies outside its band: its real median lies
0.81 px outside the matched median, against a band of 0.58 px.  Two of its three real
limbs are Enceladus limbs 869 and 789 px across, at 40 and 21 degrees phase, which peak
0.83 and 1.17 px outside their shape model's silhouette; the third, a Tethys limb 765 px
across at 1.5 degrees, peaks 0.26 px inside.  Their matched spheres peak from 0.01 px
inside to 0.04 px outside.  At 0.58 to 0.64 km per pixel, the difference between
Enceladus's shape model and its true shape is a large part of a pixel, which a sphere
cannot show.  A fourth limb, of a Dione 1,162 px across that runs off the frame, is
left out for its short arc.
No test lists it as a known finding, because no test reads the record.

The other bins hold one or two paired limbs and have no verdict: below 60 degrees
under 100 px, +0.04 real against +0.02 matched (2 limbs each); below 60 degrees at
100 to 400 px, +0.82 against +0.05 (2 each); 60 to 120 degrees under 100 px, -0.00
against +0.11 (2 each); 60 to 120 degrees over 400 px, -0.65 against +0.08 (1 each);
above 120 degrees, +0.33 against +0.49 under 100 px and +0.19 against +0.34 at 100 to
400 px (1 each); and the WAC's one limb, -0.12 against +0.09.

The Tethys limb at 1.5 degrees phase spans 230 degrees of its limb, the matched one
180.  Near zero phase the Sun stands above the horizon just inside the silhouette over
more than half the limb, and the real limb counts a vertex there as lit, while the
matched limb counts only the half its direction leans toward the light.

The three matched bodies whose real disc is clipped render white and overflow the full
well; their limbs are not compared.  Of the 23 others, one still overflows before the
detector caps it, an Enceladus 789 px across at 21 degrees phase: its albedo comes from
the disc interior, and the law brightens toward the sunlit limb above that, to 1.13
times the full well over 11,878 pixels.  Its real limb peaks well outside its shape
model's silhouette (+1.17 px).  The real camera clips a disc without visible bloom,
while the simulator spreads the charge above its full well along the columns, so a
matched frame that overflows does not look like a real clipped frame.

**Which law the limbs follow.**  The photometric-law study below renders a twin of each
measured real disc under every law, and where the realism match measured the real
frame's limb, it measures the twin's limb too.  Its per-law limb peaks are in
:ref:`sim-realism-law-study`.

.. _sim-realism-limb-roughness:

The moons' limb roughness
-------------------------

A smooth matched moon's limb rises over the camera's blur alone, and on the moons seen
at about a kilometer per pixel that is too narrow: on the calibrated NAC, smooth twins
of Enceladus, Tethys, Dione, and Mimas at 0.6 to 1.4 km per pixel measure 2.19 to 2.57
px against 2.54 to 3.27 px real.  Twins of moons seen at 7 to 17 km per pixel and above
60 degrees phase measure 2.06 to 2.20 px against 2.04 to 2.12 px real, so the blur
itself is right, and so is the sampling, which the two sides share.  The photometric law
doesn't account for it either: spreading the outline alone brings each resolved moon's
twin to its real width, from 1.5 to 117 degrees phase.

The extra spread has one size on the surface whatever the resolution, as unresolved
terrain would, while a property of the camera would have one size in pixels.
Enceladus's three resolved frames, at 0.58, 0.64, and 0.78 km per pixel, need 2.29,
2.16, and 1.66 px of extra 10-90% width (added in quadrature to the smooth twin's), which
is one roughness of about 0.53 km in each, close to the 0.44 km Thomas et al. (2007)
measured on Enceladus's limb.  So each matched moon carries its published limb roughness
(:ref:`sim-published-limb-roughness`).  Fitting each moon's roughness to its own real
widths instead, with one to three frames per moon, gives 0.70 to 1.20 times the
published values:

.. list-table::
   :header-rows: 1

   * - Moon
     - Published (radius fraction)
     - Fitted to the real widths
     - Fitted / published
     - Fitted on
   * - Enceladus
     - 0.00175
     - 0.0021
     - 1.20
     - three NAC frames, 0.58 to 0.78 km per pixel
   * - Mimas
     - 0.00373
     - 0.0026
     - 0.70
     - one NAC frame, 1.05 km per pixel
   * - Tethys
     - 0.00235
     - 0.0017
     - 0.72
     - one NAC frame, 1.4 km per pixel
   * - Dione
     - 0.00105
     - 0.0009
     - 0.86
     - one NAC frame, 0.97 km per pixel
   * - Rhea
     - 0.00131
     - 0.0011
     - 0.84
     - one WAC frame, 1.8 km per pixel

With the published values, every resolved moon's twin comes within about 0.4 px of its
real median width, and the pooled limb widths of the co-populated strata match with a
W1/IQR of 0.31 on the calibrated NAC (0.63 with smooth twins) and 0.52 on the calibrated
WAC (0.77 smooth).  On the cohort's moons seen at 7 km per pixel or coarser, the
roughness spans under a tenth of a pixel and moves the measured width by 0.01 px or less;
under a twentieth of a pixel the body is drawn smooth.  Two kinds of NAC limb stay
wider than their twins with or without it: small moons, 50 to 90 px across, at low phase
in the ring frames (2.33 to 3.50 px real against 1.79 to 2.57 px), and the two limbs
above 120 degrees phase (1.71 and 1.75 px against 1.51 and 1.39 px).  The
photometric-law study's twins stay smooth.

.. _sim-realism-law-study:

The photometric-law study
-------------------------

A photometric law sets how a body's brightness changes from the middle of its disc out
to the limb and in to the terminator.  The realism match checks the scene's default law
against the real frames, and compares it with every other law the simulator offers, so
the choice of the default rests on the record.  The study is in
``util/sim_realism/sim_realism_laws.py``, the real discs are measured in
``util/sim_realism/sim_realism_laws_discs.py``, the fits are in
``util.sim_realism.disc_profile``, and its figures and record block come from
``util/sim_realism/sim_realism_laws_report.py``.

**Which discs.**  The study looks at every moon in view in each calibrated real frame,
whatever the frame's scene class, so a moon in a star frame counts as much as one in a
limb frame.  A moon is in view when its predicted outline, moved by the frame's verified
offset, reaches into the frame.  A moon is measured when its shape is regular, it has no
atmosphere, its disc is not clipped at the camera's full scale (the clipped-disc test
above, over the part of the disc that nothing hides), at least a quarter of its lit disc
lies in the frame, and at least 100 lit pixels lie clear of the limb and the terminator.
Every moon in view that fails one of these is listed in the record's
``law_study.excluded`` with its reason.  Each twin is a sphere, so it cannot show an
irregular moon's real shape, and the frame's geometry treats such a moon as an
ellipsoid too.  A moon whose shape is not known is left out for the same reason.

The frame's lighting and viewing angles are computed at each pixel's center after the
frame is moved by its verified offset, so they line up with the image to a fraction of
a pixel.  The geometry traces each body alone, so a moon's disc leaves out the pixels a
nearer moon or the planet covers, the pixels behind the planet's main rings, and the
pixels in the planet's shadow, each widened by 3 px for the blur.  A faint dusty ring is
not taken as hiding a moon.

**Two-tone moons.**  A photometric law describes one surface.  A moon whose surface
holds two terrains of very different albedo is therefore measured one terrain at a
time, over a cap drawn well inside each terrain, and the rest of its disc is left out.
The caps are facts about the body, so they live in
``util/sim_realism/sim_realism_body_facts.py`` and apply whichever camera saw the moon.
The list holds Iapetus.  Its dark terrain is centered on the apex of its orbital motion,
at 90 degrees west, but it does not fill the leading hemisphere.  Toward the poles it
ends about 50 degrees from the apex, and along the equator it reaches about 120 degrees
from it.  A cut at a meridian therefore mixes the two terrains: on one frame, 40% of the
leading hemisphere's pixels lay above 45 degrees latitude, where the surface reads 3 to
5 times brighter.  The study takes a cap of 40 degrees about the apex for the dark
terrain, and one of 40 degrees about the antapex for the bright terrain.  A cap's share
in the frame is measured against the lit area the cap would show if the whole disc lay
in the frame.

**The pixels and the fits.**  A pixel counts when it is lit, lies at least 3 px from the
edge of the lit region, has cosines of incidence and emission both at least 0.05, and is
below the camera's full scale.  The 3 px are about two widths of the narrow-angle
camera's point-spread function, so the blur of the limb and the terminator leaves the
counted pixels alone.  At most 60,000 pixels of a disc are kept, every n-th one.
Minnaert's law, ``I = B0 mu0**k mu**(k - 1)``, is a straight line in ``log(I mu)``
against ``log(mu0 mu)``, and its exponent ``k`` is the line's slope, fitted with pixels
more than 3 robust standard deviations off the line dropped and the fit repeated.  The
slope does not depend on the disc's brightness, and an albedo marking moves only a few
pixels off the line.  The lunar-Lambert blend ``L`` is fitted the same way to
``I = B0 (2 L mu0 / (mu0 + mu) + (1 - L) mu0)``.  The profile along the photometric
equator, the great circle through the points under the Sun and under the camera, is the
median brightness in 5 degree bins of luminance longitude over the pixels within 8
degrees of it.  A pixel's luminance coordinates come from its two cosines divided by the
sine of the phase, so an error in either cosine grows as the phase falls, and at zero
phase the circle is not defined.  Below 5 degrees phase the profile bins the pixels by
``mu`` instead.

**The twins.**  For each real disc the study renders a twin under every law.  The twin
is a sphere at the moon's apparent size and position in the real frame, lit from the
direction the real disc's incidence cosines give and at its phase, through the frame's
filter, gain state, downlink, and exposure.  Its normal albedo is measured from the real
disc against the twin's own law.  Minnaert's law needs an exponent, and the twin takes it
from a straight line fitted to all the real discs' exponents against phase, held to 0.2
to 1.5, so Minnaert's form enters at its best; the record holds the line.  When every
disc lies at one phase, the line is flat at their mean exponent.

Every twin of a disc is fitted over the same pixels: the ones the real disc's fits
counted, less any that the sphere's own geometry would not count by the same rules and any
that any one of the twins reads at its camera's ceiling.  The real disc is fitted again
over the same pixels, and its fit drops its outliers, such as an albedo marking.  Every
twin is then fitted over the pixels that fit kept, without dropping any of its own.  A
twin is a smooth sphere, so a fit of its own would drop mostly the stretches near the limb
and the terminator where its law curves away from Minnaert's line, which are the stretches
that tell the laws apart.  So every exponent of a disc reads exactly the same pixels,
chosen by the real disc alone, and a real disc that lost pixels to a
terrain cap, a nearer body, the rings, a shadow, or clipping has twins fitted over the
same part of the disc.  A disc whose pixels do not give a normal albedo under every law is
left out, since its twins could not match its brightness.  This matters: for any law but
Minnaert's, the fitted exponent depends on which part of the disc is sampled, so a law
whose twin clipped the pixels it matches worst would otherwise be scored without them.
The record gives that real exponent beside each twin's.  On the contact sheet each twin is
cropped to the real disc's bounds.

A twin pixel clips where its charge fills the full well or its count reaches the
analog-to-digital converter's limit, whichever comes first.  The frame's camera
settings and the instrument's entry set both.  The read noise, the downlink, and the
calibration then spread a clipped pixel's I/F a little below that level, so the study
takes a twin pixel as clipped when its I/F lies within 4 standard deviations of that
spread below the ceiling, or above it.  The record gives, for each twin, how many of
its real disc's pixels it reads at the ceiling.  A twin whose disc is clipped by the
test a real disc meets does not give a limb gradient peak, because its limb rises to a
plateau.

**The statistics.**  For each disc and law the study records the twin's exponent less
the real one over the paired pixels, the residual between the two equator profiles over
those pixels, and the twin's limb gradient peak where the realism match measured the
real frame's.  Every limb peak measured on a real frame counts, whether or not the
realism match's own matched frame measured one.  The residual compares shapes alone:
the real profile is divided bin by bin by the twin's, the ratio by its median, and the
residual is the rms of that less 1.  Each statistic is reported by phase bin (below 60,
60 to 120, and above 120 degrees), by body, and, for the limb peaks, by the limb bins of
the previous section.

**The disc-profile check.**  The default law's twins are judged per instrument and phase
bin.  Only a bin with at least 3 discs gets a verdict.  Its statistic is the median of
the paired differences, each twin's exponent less its own real disc's.  The band's
half-width is 2 standard errors of those differences (1.4826 times their median
absolute deviation over the square root of their number), and never less than 0.02.
The band therefore comes from the same frames it judges: it says how far from zero the
median may sit, given how evenly the twins follow their real discs.  The JSON summary's
``disc_profiles`` block holds each bin and whether its median lies within the band.

**The law comparison.**  In each phase bin with at least 3 discs whose twins have an
exponent under every law, each law's agreement is the median distance of its twins'
exponents from the real ones.  Two laws separate in the bin when their agreements differ
by more than the bin's band.  The band comes from the default law's paired differences
over every camera's discs in the bin, including the discs that lack an exponent under
another law.  A law that separates from the default and agrees with the real discs
better than the default does would be a reason to revisit the default.  Where two laws
do not separate, the record claims no order between them.

The exponent is the statistic the check judges because it compares the shape of the
profile and neither side's brightness scale: a twin whose albedo is a little off has the
same exponent.  The profile residual adds where along the equator the shapes part, but a
crater field or a dark patch on the equator moves it, so it is reported beside the
exponent and not judged.

**What the study covers.**  The study reads calibrated frames only, because its albedo
and its fits need each pixel in I/F, and it leaves out moons under 10 px across.  Each
instrument chapter of this guide (:doc:`instruments/instruments`) says whether its
camera's frames enter the study, and so whether the body statistics (the limb peak, the
rise width, the disc profile, and the law) are checked for that camera.  The default law is also untested on surfaces unlike the Saturnian icy moons,
such as volcanic or rocky and icy ones; the one dark surface the study measures is
Iapetus's dark terrain, on one frame.  The cohort does not hold a resolved frame of the
Jovian moons, the Uranian and Neptunian moons, Charon, Phoebe, Janus, Helene, Telesto,
or Daphnis.

**Running the study for other bodies.**  The study measures every moon in view in every
calibrated frame that the match's cohort holds.  Another body enters once the cohort holds
frames of it.  Add the frames to the image library with their verified
offsets, and add the camera to the simulator catalog's ``realism_cohort`` list if the
camera is new (see :ref:`sim-realism-match`).  Then run the match for the instrument,
and leave out the navigation pairs, which the study does not use, to save time:

.. code-block:: bash

   python -m util.sim_realism.sim_realism --instrument coiss_calib_nac --skip-fom7

The match always measures the other figures of merit beside the study, so a run for one
body also rewrites the record's other blocks for that instrument.  ``--skip-law-study``
runs the match without the study.  The study leaves a body out
unless its shape is regular, so a body whose shape is not a good ellipsoid needs a
different treatment before the study can say anything about it.  A body whose surface
holds two terrains of very different albedo needs an entry in
``TWO_TONE_TERRAINS`` in ``util/sim_realism/sim_realism_body_facts.py``, and a planet
whose main rings can hide a moon needs one in ``OCCULTING_RINGS`` there.  The run writes
the study's figures to ``docs/simulator_report/_figures/`` and its ``law_study`` block
to the record.  The unit tests of the study's helpers are in
``util/sim_realism/tests/test_sim_realism_laws.py``.

**What the study finds.**  On 2026-11-28 the study measured 27 discs on 23 frames
between 1.5 and 136 degrees phase: 7 of Dione, 6 of Tethys, 5 of Mimas, 4 of Rhea, 3 of
Enceladus, and Iapetus's dark terrain and its bright terrain once each.  It left out 93
moons in view: 70 under 10 px across, 9 of irregular shape (Epimetheus, Hyperion,
Pandora, and Prometheus), 5 whose shape is not known (Atlas, Calypso, and Pan), 3 whose
disc is clipped, 4 Iapetus terrain caps that are not lit on the side in view, a Dione of
which 18% of the lit disc lies in the frame, and a Mimas with 82 lit pixels clear of the
limb and the terminator.
The real discs' Minnaert exponent rises with phase, from 0.55 at 1.5 degrees to 0.97 at
117 degrees, and the line the Minnaert twins take is ``k = 0.605 + 0.00272 a`` in phase
``a`` in degrees.  The blend fitted to each disc follows McEwen's curve with an rms
difference of 0.15 and a mean difference under 0.001.  Above 104 degrees, where
McEwen's blend is 0, all five discs fit a blend between 0.02 and 0.13.

Each law's median distance of its twins' exponent from the real one, and its median
profile residual, by phase bin (12, 13, and 2 discs):

.. list-table::
   :header-rows: 1
   :widths: 28 12 12 12 12 12 12

   * - Law
     - below 60, k
     - below 60, profile
     - 60 to 120, k
     - 60 to 120, profile
     - above 120, k
     - above 120, profile
   * - Lambert
     - 0.332
     - 0.238
     - 0.119
     - 0.093
     - 0.142
     - 0.030
   * - Lommel-Seeliger
     - 0.132
     - 0.075
     - 0.223
     - 0.108
     - 0.052
     - 0.015
   * - lunar-Lambert (the default)
     - 0.031
     - 0.054
     - 0.054
     - 0.093
     - 0.142
     - 0.030
   * - Minnaert, exponent from the line
     - 0.020
     - 0.058
     - 0.064
     - 0.110
     - 0.107
     - 0.024

In both bins with a comparison the default agrees best with the real discs among the
laws it separates from.  Below 60 degrees the band is 0.025, and Lambert and
Lommel-Seeliger separate from the default; at 60 to 120 degrees the band is 0.046, and
they separate again.  Minnaert's law with the fitted exponent does not separate from the
default in either bin, so the record claims no order between those two.  Above 120
degrees the two discs, Mimas at 126 and Tethys at 136 degrees, give no verdict.  There
the default is Lambert's, and both discs fall more gently than it.  Over the pixels
their twins also count, their exponents are 0.85 and 0.81, where the Lambert twins fit
0.98 and 0.97.  Lommel-Seeliger's twin misses the Mimas disc by 0.10 and matches the
Tethys disc to under 0.001.

Those two crescents show why every fit of a disc reads the same pixels.  The Mimas disc
is 55 px across, its real fit keeps only 176 pixels, and its twin's sphere does not
count some of them.  Over all of its counted pixels the real disc fits 0.75, and over
the pixels its twin also counts, 0.85.  In all, 44 of the study's 108 twins leave
out some of their real disc's pixels.  Only these two discs' exponents move by more
than 0.01 when they are fitted again, by +0.10 and -0.03; the clipped twins below move
theirs by 0.005 to 0.008.

Two discs' twins reach the camera's ceiling, both bright moons at low phase.  On the
Enceladus frame at 21 degrees, of the 50,706 pixels the real fits count, the Lambert
twin reads 12,057 at the ceiling, the Lommel-Seeliger twin 4,446, the default's 1,193,
and the Minnaert twin 625.  Each of those twins is clipped by the real disc's test, so
none of them gives a limb peak.  On the Tethys frame at 17 degrees the Lommel-Seeliger
twin reads 2,018 of 57,044 pixels at the ceiling.  Every twin of each disc leaves out
the pixels any one of them reads at the ceiling, so all four Enceladus twins are fitted
without the Lambert twin's 12,057, and all four Tethys twins without the
Lommel-Seeliger twin's 2,018.  Over those pixels the real exponents are 0.684 and 0.667,
against 0.689 and 0.675 over every pixel the real fits count.

The default law's disc-profile check: on the narrow-angle camera the twins' exponents
differ from the real ones by a median of -0.017 below 60 degrees (11 discs, band 0.023)
and +0.040 at 60 to 120 degrees (13 discs, band 0.046), both within their bands, the
second close to its edge.  No bin lies outside its band.  The two discs above 120 degrees differ by +0.14, without a verdict, and
the wide-angle camera's one disc by +0.06.

By body, the default's median distance is 0.03 for Mimas and Enceladus, 0.05 for Dione and
Tethys, and 0.08 for Rhea, where Lommel-Seeliger's is 0.12 and Minnaert's 0.08.  Two of
Rhea's four discs are small ones at 74 and 92 degrees that fall more gently than their
twins.  Iapetus's dark terrain, at 58 degrees, follows the default as the icy moons do:
its exponent is 0.85, and the default's twin misses by 0.04.  Its bright terrain, at 81
degrees, falls more steeply than any twin: its exponent is 1.10, and the twins miss by
0.09 (Lambert), 0.21 (the default), 0.27 (Minnaert), and 0.41 (Lommel-Seeliger).  For caps
of 20 to 50 degrees the bright terrain's exponent stays between 1.06 and 1.10 and the dark
terrain's between 0.84 and 0.93, so the caps' size does not decide either finding.  One
frame of each terrain cannot say what law it follows.

The limb peaks of the twins, where the realism match measured the real limb, bin as the
limb-peak check does, and each twin's limb is measured over the directions whose peaks its
real limb's fit kept.  In the two bins with a verdict, the real medians are -0.12 px
(phase below 60 degrees, over 400 px, 3 limbs, band 0.24 px) and +0.09 px (60 to 120
degrees, 100 to 400 px, 3 limbs, band 0.10 px, the band's floor).  The default's twins
give +0.05 and +0.10 px; Lambert's -0.34 and +0.10 px; Minnaert's +0.02 and +0.14 px; and
Lommel-Seeliger's +0.06 and +0.19 px.  Every law lies within both bands.  In the second
bin the default's and Lambert's medians lie 0.006 px from the real median, Minnaert's
0.045 px, and Lommel-Seeliger's 0.096 px, 0.004 px inside the band's edge; with three
limbs and the band at its floor, the bin cannot rank the laws.  The study's first bin
holds a different set of limbs from the matched check's: the twins of the Enceladus frame
at 21 degrees are clipped, so the bin holds the Tethys limb at 1.5 degrees, the wide-angle
camera's Rhea limb, and the Enceladus limb at 40 degrees, and its median is the Rhea
limb's.  The study's twins sit where the real disc does and are lit from the real
direction, as the realism match's matched frames are, and on the three limbs of the second
bin the default's twins and the matched frames agree to within 0.02 px.  On the two limbs
under 100 px across below 60 degrees, without a verdict, the real median is +0.04 px, the
default's +0.01 px, and Lambert's -0.54 px.

The JSON summary's ``law_study`` block holds every disc's fits and twins, the moons left
out with their reasons, and the statistics by phase bin, body, and limb bin.  The
simulator report shows the figures.

.. _sim-realism-filter-survey:

The filter survey
-----------------

A scene may set a camera filter. A real body looks different through each filter.
The survey measures two things in every filter of the simulator's catalog: how the
fitted Minnaert exponent of a moon's disc changes, and how strongly the latitude bands
of Saturn and Jupiter show. It measures them on calibrated frames. The simulator is not
altered by it. The arithmetic is in ``util/sim_realism/filter_photometry.py``. The frames,
the pointing, and the record are in ``util/sim_realism/sim_realism_filter_survey.py``.
The survey is run apart from the realism match. The library's cohort holds too few frames
of most filters to split the exponents by filter. It does not hold a frame of either giant planet.

**Which frames.**  The ``select`` step reads the summary tables and the PDS3 index of each
volume of the holdings and writes ``filter_photometry_frames.json``. It keeps at most 6
moon frames for each camera and filter. It keeps at most 6 planet frames for each camera,
filter, and planet, and only a planet frame whose summary table gives pixels lit from an
incidence of 20 degrees or less to one of 70 degrees or more, so that every frame covers
the disc's range of shading. The moon frames are spread over the moons in turn and over phase. A moon
with one slot takes the frame that adds the most phase coverage. The planet frames sit at
the times nearest to evenly spaced times from the first frame of the group to the last.
A long stretch with few frames counts as much as a dense one. The cohort's calibrated
frames are added to the moon frames. A frame of the cohort replaces the same frame chosen
from the holdings. A cohort frame that is a planet frame is not a second job. Its verified
pointing goes onto the planet entry. The thresholds for a Cassini frame are in
:ref:`the Cassini ISS chapter <coiss-filter-survey-frames>`.

**Pointing.**  A frame outside the library lacks verified pointing. The kernels' pointing
is off by tens of pixels. The survey correlates the gradient magnitude of the frame with
that of the predicted silhouette's lit limb, over shifts of up to 150 px. It measures the
frame at the shift of the peak. The model covers the sky for 150 px around the frame, so
that a limb just outside the frame is shifted into it. A moon whose predicted box reaches
the frame within that distance counts as in view. The silhouette is that of the moon
the selection chose, or of the planet. A cohort frame's silhouette is that of its largest
moon inside the frame. A frame whose peak correlation is under
0.5 is not measured. The cohort's frames have verified offsets. The record gives how
far the correlation lands from each. A frame whose pointing is found but whose discs fail
the selection keeps its offset and peak in the record. It does not enter the exponent fit.

**Limb darkening.**  A moon frame goes through the law study's own disc selection and Minnaert fit
(``collect_real_discs``). The clearance from the limb and the terminator, the hidden-pixel rules,
and the clipping test are the law study's. The fitted exponents are then modeled as a body's level,
plus one slope in phase shared by every body, plus an offset for each filter from the reference
filter ``CL1+CL2``. A body without a disc in the reference filter cannot be told from the offsets
of the filters it is seen through. It is left out of the model and listed in the record. The
narrow-angle and wide-angle cameras are fitted apart.

**Band contrast.**  The simulator draws bands as ``1 + A cos(w * lat + phi)`` times the body's
shading, with ``lat`` the squashed latitude. The survey fits that form to the planet's lit pixels.
The shading is a quadratic polynomial in the cosines of incidence and emission. This approximates the
separation of limb darkening from the bands. At a low wavenumber, limb darkening that the quadratic
does not follow can enter the band amplitude (see :ref:`the band-fit limit in the simulator report <sim-realism-filter-band-limit>`). The fit
solves the shading and the band factor together. It is repeated
for each integer wavenumber ``w`` from 1 to 24. The wavenumbers 1 and 2 are a north-south trend and
a pole-to-equator trend. A trial is skipped when its solver did not converge or when its band
factor is not positive at every counted pixel. The renderer clamps a negative factor to zero, so
such a fit does not describe a texture that the simulator draws. A frame whose trials are all
invalid gets a failure status. The record keeps the wavenumber with the smallest residual and the
amplitude at that wavenumber. It also keeps the amplitude with ``w`` held at 8, the value used when
a scene leaves the wavenumber out. That amplitude is absent when the trial at 8 was skipped. The
pixels counted are clear of the limb by 6 px, have both cosines at least 0.25, and lie outside the
pixels covered or shadowed by the main rings of Saturn. A frame whose counted pixels span under 40
degrees of latitude is left out.

**Errors and thresholds.**  The unit of independence is the frame. The discs of one frame
share a filter, an exposure, and a pointing. A filter-offset error is the standard deviation
of the estimates from 1000 attempted resamples of the frames, drawn with replacement. A
resample does not give an estimate for a filter when it leaves out the filter's frames or leaves the
model undetermined. The error is absent when fewer than 90 percent of the resamples gave an
estimate or fewer than 2 did. A filter that meets the frame and body thresholds can
therefore have an offset without an error. A filter needs at least 3 independent frames to
be given an error. Two frames leave one degree of freedom for the frame-to-frame scatter.
An exponent offset also needs at least 2 bodies, so that it is not one body's. A filter
below a threshold has its frames counted in the record and no value.

**Running.**  Both steps need the holdings variables of a real navigation run:

.. code-block:: bash

   python -m util.sim_realism.sim_realism_filter_survey select
   python -m util.sim_realism.sim_realism_filter_survey measure

The ``measure`` step runs 3 worker processes and rewrites
``util/sim_realism/realism_results/filter_photometry.json``, which records the commit it
ran on. A run with ``--limit`` measures part of the frames and needs a ``--results-dir``
of its own. A run in which every frame fails leaves the record as it is. It writes the
frames' diagnostics to ``filter_photometry_failures.json``. The arithmetic's unit tests
build discs with a known exponent and a known band amplitude. They need no holdings.

The FOM 7 firewall
------------------

Figures of merit 1-6 are computed from pixels and geometry alone -- they do
not depend on how well the navigator performs.  Figure 7 is different: it is
built from the navigator's own outputs.  If the forward model were tuned
until the navigator's diagnostics agreed between sim and real, agreement
would stop being evidence -- any systematic error shared by tuning target
and measurement instrument becomes invisible, and the sim would "validate"
the navigator by construction.  Figure 7 is therefore **read-only**: it is
reported so a human can see whether the techniques behave comparably on
matched frames, and it is never a tuning target.  Only FOMs 1-6 feed the
catalog-tuning loop.

Running and reading
-------------------

The runner needs the holdings and star-catalog environment variables of any
real navigation run.  ``--instrument`` restricts to one instrument,
``--max-frames`` caps the cohort (smoke runs), ``--skip-fom7`` skips the
navigation pairs.  Outputs:

- ``docs/simulator_report/_figures/realism_<instrument>_<fom>.png`` --
  the overlay figures embedded in the simulator report;
- ``util/sim_realism/realism_results/realism_summary.json`` -- the
  committed record backing the report's tables (divergences, support
  labels, FOM 7 rows, runtime).

The full-cohort run takes 32 to 54 minutes on a workstation with local
holdings without the photometric-law study, and 45 to 100 minutes with it: the
committed record of 2026-12-26 took 59 minutes (3,564 seconds).  ``--skip-law-study``
leaves the study out.
That includes building the 19 star frames' catalog star lists, of which the
hidden-star geometry passes alone take 37 seconds on W1580760393.  The cost is
dominated by the navigator's feature extraction on the real frames and the
full-size matched renders.  ``--skip-fom7`` saves about 17% -- the navigation
pairs are a handful of frames per instrument, not a large share of the
cost.  A run rewrites the record (:ref:`sim-realism-record`), and a run that
is not meant to replace it is not committed.
The unit tests of the match's helpers (``util/sim_realism/tests/``) check that the
matched scenes are valid for every instrument and that the sim side is
deterministic.  CI runs them with the rest of the unit tests.

The per-instrument match quality, the figures, and the known-gaps list
live in the simulator report's realism section
(:doc:`/simulator_report/simulator_report`).  Tuned defaults in the
instrument files (``src/spindoctor/sim/instruments/configs/``) carry their
provenance in a comment next to the value: which cohort statistic moved them,
measured when, replacing what.

See also
========

- :doc:`dev_guide_navigation_models_body`
  and :ref:`star-simulated-frames` -- the navigator side.
- :doc:`dev_guide_testing` -- the test kinds the simulator drives, including
  the information-boundary test.
- :doc:`/simulator_report/simulator_report` -- the sensitivity and
  algorithmic-invariant results.
- API reference: :doc:`/api_reference/api_sim`.
