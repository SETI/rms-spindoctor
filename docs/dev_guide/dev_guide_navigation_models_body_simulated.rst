==========================================================
Simulated Body Navigation Model
==========================================================

Overview
========

:class:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated` is the
simulated-image variant of the body navigation model, and it builds for the polyhedral-mesh
bodies of a simulated frame. It renders a body from operator-supplied mesh parameters --
center, rotation, lighting -- instead of from SPICE prediction, then emits the body
features that the navigation techniques consume:

- a :data:`~spindoctor.feature.feature_type.NavFeatureType.BODY_DISC` carrying the
  rendered template, for :class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav`,
  alongside the LIMB_ARC when enough of the disc is lit and in view (see *Limb and disc
  emission rule* below);
- a :data:`~spindoctor.feature.feature_type.NavFeatureType.BODY_BLOB` (the orientation-free
  lit-weighted centroid, built by the shared
  :class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase`) when the predicted
  diameter clears the blob floor and the silhouette overflow is at most the ``bodies``
  configuration value ``blob_max_overflow_fraction``, for
  :class:`~spindoctor.nav_technique.nav_technique_body_blob.BodyBlobNav`;
- a :data:`~spindoctor.feature.feature_type.NavFeatureType.LIMB_ARC` (the lit part of the
  silhouette boundary as a vertex polyline with outward normals) when the SPICE-backed
  body model's limb rule allows it (see *Limb and disc emission rule* below), for
  :class:`~spindoctor.nav_technique.nav_technique_body_limb.BodyLimbNav`;
- a :data:`~spindoctor.feature.feature_type.NavFeatureType.TERMINATOR_ARC` (the lit/unlit
  boundary *interior* to the disc, as a vertex polyline whose outward normals point from the
  lit side toward the unlit side) when the phase is far enough from zero for the terminator
  to separate from the limb and the boundary is long enough to constrain a fit, for
  :class:`~spindoctor.nav_technique.nav_technique_body_terminator.BodyTerminatorNav`.

The terminator is distinct from the limb: the limb is the silhouette edge against sky,
while the terminator cuts *across* the disc where the lit hemisphere meets the unlit one.
The prediction follows the SPICE-backed model's brightness: it adds 0.05 to the Lambert
brightness over the whole body, so the night side is a 0.05 pedestal under a lit maximum of
1.05, and a body with no lit pixel is a flat 0.01. The brightness does not mark the lit
region, so the body mask comes from the geometry. The coverage is the share of each pixel
that lies inside the body's outline, lit or not: 1 inside the disc, a fraction on the limb,
and 0 off the body. A ray cast through the mesh's triangles finds it, one ray through each
pixel center. A pixel is on the limb or the terminator when its center ray disagrees with
any of its eight neighbors about hitting the body, or about the lit side against the night
side. It takes a 5 by 5 lattice of rays instead: its coverage is the share of those rays that hit,
and its brightness is their mean. Every other pixel takes its center ray's face, flat shaded,
with a coverage of 1 or 0. The ray cast uses code and sampling of its own. The image side's rasterizer
supersamples each pixel on a regular 4 by 4 lattice, so an error in the rasterizer's outline or
placement shows up as an offset instead of canceling. On the six committed mesh scenes the two
silhouettes differ on 6 to 14 pixels of 4200 to 12300, and their coverage centroids lie within
0.004 px. The body mask is the set of pixels whose coverage
is above 0, the pixels touched by the outline. The simulated image itself keeps its night side
black. The limb keeps the silhouette
boundary pixels whose mean angle of incidence is below 90 deg, the rule the SPICE-backed
model uses for its lit region. The terminator
polyline is the lit pixels adjacent to the interior unlit disc, with the
limb ring excluded so the polyline stays interior to the disc -- except at the
cusp-adjacent vertices of a very thin crescent, where terminator and limb meet within a
pixel and a handful of vertices land on the silhouette (the SPICE-backed model's sampler
shares the behavior). The
gates mirror the SPICE-backed :class:`~spindoctor.nav_model.nav_model_body.NavModelBody`
(a ``sin(phase)`` floor, a minimum vertex count, and the shared
:func:`~spindoctor.nav_model.nav_model_body.shape_features_suppressed` policy that
suppresses the terminator of a resolved ``highly_irregular`` body), so a simulated body
offers the same feature set a real one would. The terminator technique is sim-fitted on
these emissions (2026-07-18 campaign; the fit came out single-class, so its formula is a
low plateau -- see ``config_300_navigation_techniques.yaml``), and a terminator fix stays
``confidence_provisional``: the realism match has no terminator-side rise-width verdict,
which is the condition on which trust in its confidences depends.

The model overrides :meth:`~spindoctor.nav_model.nav_model.NavModel.instances_for_obs` to build
one instance per mesh body of a simulated observation, the bodies that oops does not hold. Its ``inputs`` is
``'scene_view'``. A simulated frame's ellipsoid bodies are held in oops by
:class:`~spindoctor.obs.obs_inst_sim.ObsSim`, which registers an observer, each body with its
Sun, and a field of view built only from the navigator's view of the scene, so
:class:`~spindoctor.nav_model.nav_model_body.NavModelBody` navigates them exactly as it
navigates a real frame. This model builds only for the bodies that the observation reports as not
in oops, which are the polyhedral meshes that oops cannot draw. The observation answers that
question through ``is_in_oops``, and the model does not repeat the shape test.

The observation also fixes the pixel scale of the synthetic oops frame, from the first ellipsoid
body of the navigator's view that has one. A body that publishes ``km_per_pixel`` has that
value. Otherwise a named body that the body-shape table lists has the table's radius over its
first semi-axis in pixels. A scene whose ellipsoid bodies do not provide a scale by those rules
has 10 km per pixel. Each ellipsoid body that has a scale of its own sits at the distance where
one pixel spans it, so its resolution is the scale that the scene gives it. A mesh body is not in
oops, so one that is nearer than an ellipsoid body hides that body through its predicted
outline: the production model drops the pixels and limb vertices that the mesh covers.

A scene whose ``ring_system`` sets its ``planet`` and its ``range_km``, and is not
edge-on, also has a ring plane in oops. The planet is the scene's ellipsoid body of that name,
whose pole the scene's validation puts on the ring pole. The observation gives that body a
``ring_body`` that holds a ``RingPlane`` on a path at the ring center, in a frame whose pole and
ascending node come from the published ``geometry`` (``opening_deg_obs`` and ``node_deg``).
These are the axes of :mod:`spindoctor.sim.shared.ring_projection`. The ring center sits at
``km_per_pixel`` over the frame's angular scale, so oops reads ring radii in km, and the ring
system's Sun is the scene's one Sun. oops registers the plane as ``'<planet body>:RING'``, a
name that differs from the string a real frame uses. The observation gives it through
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.oops_ring_key`, as it gives a body's
key through ``oops_key``: a real frame returns ``'<planet>:ring'``, a simulated frame returns
its registered key, and a frame without a ring plane in oops returns None. Every place that
reads a ring plane asks for the key, and a frame that answers None skips the ring branch as a
frame without rings does. The star conflict check is the exception: it asks the observation
for the planet's opaque annuli through
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.ring_occlusion_annuli`, which a real
frame answers from the configured table of the real planet's rings and a simulated frame
answers with an empty set, because that table describes the real planet's rings and not the
scene's. The planet that carries a ring system sits at the
ring system's ``km_per_pixel``, not the body-shape table's, so its center and the ring center
coincide; every other body keeps its own scale.

By default the ring renderer draws an orthographic view: every sight line is parallel, so a
ring's drawn size and shape do not depend on how far away it is. A ring system that sets
``projection: perspective`` is drawn in perspective instead, as described below. oops models a
pinhole camera: every sight line passes through one point, so the nearer parts of the ring
plane look larger and the projected ring differs slightly from the orthographic drawing. The
difference shrinks as the camera moves away. It matters because the navigator predicts the
rings from oops: wherever the radius oops reads at a pixel differs from the radius the renderer
drew there, the prediction is off by that much before the navigator measures anything, and the
simulator would count that error against the navigator.

The observation therefore places the oops camera at a distance D, in pixels, far enough that
the radius read by oops at each pixel matches the renderer's to 0.01 px. For a plane open by
an angle B, a ring-plane radius of r pixels lands about ``r**2 * sin(B) * cos(B) / D`` pixels
from the renderer's. The observation starts D at ``100 * r_max**2 * sin(B) * cos(B)``, with
``r_max`` the largest ring-plane radius reached by any corner of the frame, which holds every
edge within 0.01 px when the ring center is on the frame's optical axis. A ring center off the
axis adds an error of order ``r**2 * offset / D**2``, and a face-on plane, whose opening term
is zero, has only this error. So the observation also measures the error on a grid across the
frame (the difference in radius divided by the renderer's radial gradient), and when it is over
0.01 px it doubles D until it is within 0.01 px, then bisects to the smallest D that is within
it. A face-on ring centered at ``(-5000, 256)`` on a 512 by 512 frame needs ``8.7e5`` pixels,
and its edges end 0.009 px off. D is never below ``1e5`` pixels, the distance used for a frame
without rings.

Above ``1e10`` pixels, double-precision positions are good to only about ``1e-5`` px, so a frame
that needs a farther camera cannot meet the 0.01 px tolerance. The observation does not
register a ring plane for it, logs one line giving the distance that the frame needs and the
``1e10`` limit, and answers None from ``oops_ring_key``, so the frame keeps the simulated ring
model. A ring center far off the frame needs such a distance, because ``r_max`` grows with the
offset. The frame's angular scale and the distance of every body follow from D, so a farther
camera moves every body of the frame. On ``saturn_ring_shadow_wac`` D is 2.2e7 pixels, and the
SATURN limb altitude moves by a median of 0.002 px relative to the same frame with the camera
at ``1e5`` pixels.

A ring system with ``projection: perspective`` is drawn by a pinhole camera in the renderer
too, so the two drawings agree without a distant camera: oops uses the renderer's own focal
length, ``range_km`` over ``km_per_pixel``, and matches the renderer's map to rounding.

The planet that carries the ring system sits at its distance from the camera along the line of
sight through its pixel. The ring center sits on that same line,
so the planet's center is the ring center. Every other body sits at its depth along the
unnormalized ray through its pixel, as in a frame without rings. The same rotation that tips
the ring pole toward the ring center's line of sight also turns the planet's pole, so the two
poles agree off the boresight as on it.

The production model assumes the Lambert law. A body drawn with another law (the default
simulated law is ``lunar_lambert``, and ``lommel_seeliger``, which is brightest at the limb, is
another) shows a limb fit error of a fraction of a pixel along the direction of the light. That
error is a property of the production model, and the simulator reports it without correcting it.

Theory
======

Simulated body rendering is a controlled-input version of the same silhouette-extraction
pipeline that drives :class:`~spindoctor.nav_model.nav_model_body.NavModelBody`. The operator
specifies a polyhedral-mesh body in image-plane coordinates (center and size) plus a phase /
lighting geometry, and the renderer paints the predicted mesh onto an extended-FOV image
plus matching mask. An ellipsoid body of a simulated frame goes to ``NavModelBody``.

The rendered template is the BODY_DISC feature payload the disc correlation navigates
against. The blob and limb features extend the simulated body across the technique ladder:
the blob is the orientation-independent fallback for small, high-phase, or irregular
bodies, and the limb is the resolved-body distance-transform fit. Which feature is
load-bearing tracks resolution and phase the same way it does on a real frame, so the
range and phase parameter sweeps (see :doc:`/simulator_report/simulator_report`) show the
primary technique transitioning limb -> disc -> blob as a body shrinks. The simulated
body's geometry is operator-known by construction, so the simulated path is the
calibration regime -- it lets a developer probe the navigation pipeline with bodies whose
true offset is known to the pixel.

Restrictions and assumptions
----------------------------

- A mesh with zero depth still draws its outline. The ellipsoid coverage function that
  the models share with the image side draws nothing for an ellipsoid whose axis is zero;
  a simulated frame's ellipsoids are navigated by the production body model, and this
  model uses that function only to draw an ellipsoid sibling that hides part of a mesh.
- The body appearance keys -- crater terrain, the limb-relief field, the photometric
  law and opposition surge, the albedo and disc textures and transits, the atmospheric
  haze layer, the mesh shading mode and pose scatter, and anti-aliasing -- are truth
  keys the boundary filter strips, so this model never sees them; the predicted
  template always casts as a smooth Lambert body at zero surface relief.
- The atmosphere key deserves its own note, because its mismatch is deliberate rather
  than incidental. When the image side renders a haze layer, the limb becomes a soft
  ramp whose apparent radius sits outside the reference radius and shifts with phase
  (see :ref:`sim-atmosphere`), while the body model that navigates the frame still predicts
  a hard limb at the reference radius. That gap is the substrate for the haze altitude-versus-phase
  problem: a limb fit against the haze recovers a small offset toward the sunlit limb
  whose size tracks the phase-dependent apparent limb radius (and the haze
  parameters), and the ``atmosphere`` catalog scenes pin that measured bias. Those
  scenes carry a body named ``HAZEMOON`` so they stay in this haze-blind regime; a
  simulated body named ``TITAN`` is claimed by
  :class:`~spindoctor.nav_model.simulated.titan.NavModelTitanSimulated`
  instead, which predicts the haze envelope rather than a hard limb.
- The simulated body is rendered onto a fixed extfov image without per-instrument noise
  or PSF smearing; the operator's downstream noise-injection pipeline supplies those.

Sources of uncertainty
----------------------

The simulated body has no measurement uncertainty by construction; the rendered template
is the predicted mesh with no measurement noise. The downstream technique's reported covariance reflects only the
correlation-curvature CRLB at the chosen NCC peak.

Configuration
=============

The simulated body model consumes no YAML configuration of its own; every parameter comes
in via one body of the observation's navigator view (``obs.nav_params.bodies``, see
:doc:`dev_guide_simulator`), an :class:`~spindoctor.sim.scene.idealized.IdealizedBody`.
Its fields:

- ``name`` — body label used in metadata and the summary PNG.
- ``center_v``, ``center_u`` — the body center, in pixel-corner coordinates (see
  :ref:`coordinate-systems`).
- ``range_km`` — subject distance in km (defaults to ``+inf``).
- ``semi_a_px``, ``semi_b_px``, ``semi_c_px`` — the three semi-axes of the ellipsoid in
  pixels, each half its width along that axis. ``semi_c_px`` defaults to
  ``min(semi_a_px, semi_b_px)``
  (:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.semi_axes_px`), and an unset
  center is the frame center
  (:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.center_vu`).
- ``rotation_z`` — rotation about the line of sight (degrees).
- ``sub_observer_lat_deg`` — latitude of the point on the body directly below the
  observer (degrees). Positive tips the north pole, the end of semi-axis a on +v
  before ``rotation_z`` turns it, toward the observer.
- ``illumination_angle`` — degrees.
- ``phase_angle`` — degrees.
- ``shape_model`` — ``ellipsoid`` (default) or ``polyhedral_mesh`` for an irregular body;
  a mesh reads ``mesh_lumpiness``, ``mesh_seed``, and ``pose_euler_deg`` (see
  :meth:`~spindoctor.sim.scene.idealized.IdealizedBody.mesh_spec`).
- ``km_per_pixel`` — optional physical scale at the limb. When the scene leaves it out,
  a body listed in the navigator's body-shape table with ``radii_km`` takes the mean of
  its radii over the mean of its three semi-axes in pixels: the scene draws that body at
  a size of its own choosing, and the scale follows the drawn size. Any other body lacks a physical size, and its scale is 0. The scale
  feeds the limb emission rule and the blob's phase-irregularity factor, which is 0 for a
  body without a physical size.

A scene's ``nav_override`` for the body is overlaid onto these fields by the
information-boundary filter before this model sees it, separating the render geometry
from the navigation geometry (see *Render geometry vs navigation geometry* below).

Crater and anti-aliasing keys are truth, so the body's type leaves them out, and
the template is a smooth, fully anti-aliased body. The predicted silhouette diameter
gates the blob emission (at least 5 px).

Limb and disc emission rule
---------------------------

A simulated body emits a LIMB_ARC when the SPICE-backed body model would emit one for the
same body on a real frame.
:func:`~spindoctor.nav_model.simulated.body_arcs.limb_arc_allowed` applies that model's
rule, built from its functions and constants in :mod:`~spindoctor.nav_model.nav_model_body`:

- A resolved body of the ``highly_irregular`` shape class emits no limb
  (:func:`~spindoctor.nav_model.nav_model_body.shape_features_suppressed`), because the
  silhouette predicted for a chaotic rotator does not match the real body. The same rule
  withholds that body's terminator, in both models.
- The lit limb must keep at least
  :data:`~spindoctor.nav_model.nav_model_body.LIMB_ARC_MIN_VERTICES` vertices once the
  vertices hidden behind a nearer sibling are dropped.
- The limb uncertainty, the body's ``ellipsoid_rms_residual_km`` divided by its scale at
  the limb (see ``km_per_pixel`` above), must be at most
  :data:`~spindoctor.nav_model.nav_model_body.LIMB_ARC_MAX_UNCERTAINTY_PX`. A body without
  a physical size takes an uncertainty of 0, because its residual in km cannot be put in
  pixels, and the vertex floor alone decides.

The diameter enters the rule only through the first test, which asks whether a
``highly_irregular`` body is resolved. Past that test the rule ignores the body's diameter
and phase, because the SPICE-backed model ignores both. A small body or a thin crescent
emits a limb when its lit limb is long and precise enough, as it does on a real frame.

The realism match measures limb geometry and does not navigate. On every body model of a
simulated frame it switches the rule off through
:attr:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase.apply_limb_emission_gates`,
an attribute of the shared body base class. Both the SPICE-backed model and the simulated
model then emit the lit geometric limb whenever it has a vertex, and the matched high-phase
and small-body scenes keep their sim-side limb. Real frames keep the rule on.

The BODY_DISC follows the SPICE-backed model's disc rule, with that model's constants. The
disc is emitted only alongside a LIMB_ARC, so the limb rule above also withholds the
disc of a resolved ``highly_irregular`` body. At least
:data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MIN_VISIBLE_LIT_FRACTION` of the
whole predicted silhouette must be lit, inside the sensor, and clear of any nearer
sibling body. Because the denominator is the whole silhouette, the fraction falls with
phase as well as with clipping and occlusion: a sphere at 90 deg phase scores 0.5, and
the disc drops out near 100 deg. At most
:data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MAX_OVERFLOW_FRACTION` of the
silhouette may fall outside the sensor.

Parity tests in ``tests/spindoctor/nav_model/simulated/test_body_arcs.py`` and
``tests/spindoctor/nav_model/simulated/test_body.py`` drive the SPICE-backed model's
feature emission and the simulated model over the same inputs, for the limb and for the
disc, and fail when the two decide differently.

Render geometry vs navigation geometry
--------------------------------------

In real navigation the body's pose (the body-fixed to camera rotation) is an
*input* from SPICE: the navigator renders its predicted body at that pose and
solves only for the pointing offset; it never estimates orientation from the
pixels. The simulator has no SPICE, so the pose is scene ground truth carried on
the body params. By default the predicted body is built from the same params the
renderer drew, so the navigator knows the truth (the agreeing case).

An optional ``nav_override`` mapping breaks that tie. The renderer ignores it and
always draws the true geometry; the boundary filter
(:func:`~spindoctor.sim.scene.boundary.build_nav_params`) overlays ``nav_override`` onto the
body's idealized fields, so the predicted body is built from what the
navigator *believes* without the true values underneath. A key that ``nav_override``
leaves out keeps the body's own idealized value. This is the channel that lets the
navigation geometry diverge from the render geometry, which the irregular-body scenarios
exercise:

- **Same geometry (no override)** -- mesh vs mesh at the true pose. The
  resolved-mesh limb is exact by construction.
- **Shape mismatch** -- render a lumpy mesh, predict its zero-relief
  (ellipsoidal) limit by overriding ``mesh_lumpiness`` to ``0.0`` at the same
  pose. The only residual is shape; the disc correlation still aligns the two
  filled silhouettes and the recovered centroid bias grows with the rendered
  relief. Realizing the ellipsoidal prediction as the smooth limit of the mesh
  keeps both silhouettes on one mesh generator, so the residual is purely the shape
  mismatch under test.
- **Pose disagreement** -- render the mesh at the true pose, predict the same
  mesh at a different ``pose_euler_deg``. The wrong-pose silhouette boundary
  drives the limb distance-transform fit to a confidently-wrong offset, while the
  lit-weighted blob centroid stays accurate. A low-relief mesh is close to its
  triaxial ellipsoid, which is centrally symmetric, so its centroid stays near
  the body center under rotation.

The override never changes the center, so the predicted body stays at the
unshifted position the planted offset is measured from.

Implementation
==============

Source files: ``src/spindoctor/nav_model/simulated/body.py`` holds
:class:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated`, and
``src/spindoctor/nav_model/simulated/body_arcs.py`` holds the limb and terminator arcs,
:func:`~spindoctor.nav_model.simulated.body_arcs.build_limb_arc_feature` and
:func:`~spindoctor.nav_model.simulated.body_arcs.build_terminator_arc_feature`. The class
keeps all of the body's state. Each time it renders the body, it collects what the arcs
read into a :class:`~spindoctor.nav_model.simulated.body_arcs.BodyArcInputs`, which
:meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.to_features` passes to
both functions. The two arcs share one function that computes the visible-arc fraction,
given the edge to measure (the silhouette boundary or the lit/unlit ridge), and one
function that builds the feature.

Public class :class:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated`, base
:class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase`. The class overrides
:meth:`~spindoctor.nav_model.nav_model.NavModel.instances_for_obs` to build one instance per body
of a simulated observation that oops does not hold, which are its mesh bodies, and sets the
class attribute ``inputs = 'scene_view'``.

Public methods (autodocumented at :doc:`/api_reference/api_nav_model`):

- :meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.create_model` —
  casts rays at the simulated mesh body with
  :func:`~spindoctor.sim.shared.mesh.raycast_mesh_body_image`,
  computes the limb mask via
  the shared :class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase` helper, and
  records the predicted diameter, tight bounding box, and silhouette overflow fraction
  that decide which features it emits.
- :meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.to_features` — emits
  the BODY_DISC, BODY_BLOB, LIMB_ARC, and TERMINATOR_ARC features described under
  *Overview*, each under the conditions listed there.
- :meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.to_annotations` —
  reuses the shared body annotation helper on
  :class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase` to render body silhouette
  and labels onto the summary PNG.

Inherited :class:`~spindoctor.nav_model.nav_model.NavModel` properties:
:attr:`~spindoctor.nav_model.nav_model.NavModel.name`,
:attr:`~spindoctor.nav_model.nav_model.NavModel.obs`,
:attr:`~spindoctor.nav_model.nav_model.NavModel.metadata`.

Call path
---------

Call path traced through
:meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.create_model`:

1. Open a logged section. Read the operator-supplied sim parameters off the per-instance
   dict.
2. Convert per-axis rotations and angle parameters from degrees to radians.
3. Render the simulated body image from the semi-axes and geometry with
   :func:`~spindoctor.nav_model.simulated.predicted_body.render_predicted_body`, which
   draws the ``polyhedral_mesh`` body with
   :func:`~spindoctor.sim.shared.mesh.raycast_mesh_body_image`. A body whose entry leaves out the
   center sits at the frame center. A nearer ellipsoid sibling is projected with
   :func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`, as the image-side renderer
   does, and only its coverage is taken.
4. Derive the body mask from the geometry: every pixel the outline touches, lit or not.
5. Compute the limb mask via
   :class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase`'s shared discrete-mask
   neighbor-shift helper.
6. Promote the rendered image and the masks from sensor-shaped arrays to extfov-shaped
   arrays (zero-padded for the extfov margin).
7. Record the predicted center, the subject range, and the bounding box on the model's
   internal state for downstream feature emission.
8. Record the overflow fraction ``1 - in-sensor pixels / whole-silhouette pixels``: the
   SPICE-backed model's quantity, from this model's own predicted geometry. A body whose
   bounding square lies inside the frame overflows by exactly 0 with no render. The
   square reaches half again the longest semi-axis from the center, or for a mesh body
   as far as its farthest projected vertex if that is more. Any other body's
   silhouette is rendered unclipped on a canvas sized from the same reach, with
   its center on the same sub-pixel phase; a canvas over 2048 px on a side renders
   downsampled by a whole factor and its count is scaled back, so memory stays bounded.

Call path traced through
:meth:`~spindoctor.nav_model.simulated.body.NavModelBodySimulated.to_features`:

1. Crop the rendered template image and mask to the per-instance tight bounding box (the
   silhouette bbox plus slop, matching the SPICE-backed model, so a downstream moment
   stays local to the body rather than integrating over the whole frame).
2. Build the LIMB_ARC of step 4 first, because the disc follows it. When the limb is
   emitted, the visible lit fraction is at least
   :data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MIN_VISIBLE_LIT_FRACTION`, and
   the overflow fraction is at most
   :data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MAX_OVERFLOW_FRACTION`, construct
   one :data:`~spindoctor.feature.feature_type.NavFeatureType.BODY_DISC`
   :class:`~spindoctor.feature.feature.NavFeature` carrying the cropped template image, the
   cropped mask, the cropped coverage, the predicted center, the subject range, the
   overflow fraction, and a :class:`~spindoctor.feature.flags.BodyDiscFlags` with the
   operator-supplied body name and that overflow.
3. When the predicted diameter clears the blob floor and the overflow fraction is at most
   ``blob_max_overflow_fraction``, append a BODY_BLOB built by the shared blob-feature
   helper on :class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase`, which
   also holds the blob's overflow test for both models.
4. Append the LIMB_ARC that
   :func:`~spindoctor.nav_model.simulated.body_arcs.build_limb_arc_feature` builds. The
   lit part of the silhouette boundary, where the mean angle of incidence is below
   90 deg, is sampled into a vertex polyline with outward normals and a fixed per-vertex
   sigma, as the SPICE-backed model keeps only the lit limb by the same rule. Then
   vertices hidden behind an explicitly nearer sibling body are dropped, and the arc is
   withheld unless the limb emission rule above allows it. The visible-arc fraction compares the
   surviving polyline against the lit silhouette boundary of an unclipped whole-body
   render -- so a limb sliding off the frame or behind another body reports the loss
   instead of claiming ``1.0``.  The reliability applies the
   shared :func:`~spindoctor.nav_model.nav_model_body.limb_reliability` formula (arc
   fraction and arc length), so a deeply occluded or clipped limb can be dropped
   downstream for low reliability, exactly as a real one would be. A measurement caller
   can switch these checks off. The model then skips the emission rule and the occlusion
   drop, and emits the silhouette boundary of a phase-0 render,
   kept where the body is lit at its own phase, with a visible-arc fraction and
   reliability of ``1.0``.
5. When the phase is far enough from zero and the ridge is long enough, as described
   under *Overview*, append the TERMINATOR_ARC that
   :func:`~spindoctor.nav_model.simulated.body_arcs.build_terminator_arc_feature` builds,
   scored the same way: its visible-arc fraction compares the surviving lit/unlit ridge
   (net of frame clipping and sibling-body occlusion) against the ridge of an unclipped
   whole-body render of the same geometry, and its reliability applies the shared
   :func:`~spindoctor.nav_model.nav_model_body.terminator_reliability` formula
   (arc fraction, catalog albedo-variation penalty, ``sin(phase)`` cap) -- so a
   high-phase simulated terminator can be dropped by the downstream reliability gate
   exactly as a real one would be.
6. Reliability on the disc feature is the share of the disc template's pixels that no
   nearer sibling covers whole, ``1.0`` for an unoccluded body (the rendered template is
   exact by construction and the correlation technique carries its own quality
   diagnostics),
   while the blob carries the shared detection-SNR reliability from the base class.
   Body-body occlusion is resolved from the sibling bodies' idealized geometry: each
   model instance receives the OTHER bodies of the same navigator view, and a
   sibling occludes only when both bodies carry an explicit ``range_km`` and the
   sibling's is strictly nearer -- the navigator-side mirror of the renderer's rule
   that overlapping bodies must all declare their depth.  The disc template leaves out
   the pixels that a nearer sibling covers whole.  A pixel that it covers only in part
   keeps this body's light, since the image holds this body's share of that pixel, and
   the composite template gives it the share left open by the nearer body's coverage
   (see :ref:`body-disc-composite`).  When the nearer body does not emit a disc feature,
   such a pixel keeps this body's whole light, as in the SPICE-backed model.  The limb and
   terminator arcs and the visible lit fraction leave out every pixel that a nearer
   sibling touches.

Examples
========

The simulated body model is consumed by the simulated-image GUI driver
(``sd_create_simulated_image``). An operator specifies a mesh body — say a Mimas-like
mesh centered at ``(512, 512)`` with axes ``200`` pixels across, illumination angle ``60``
degrees, phase angle ``30`` degrees — and the simulator renders the corresponding
extended-FOV image plus mask. The downstream
:class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav` correlates the
template against an injected synthetic-noise image and recovers the operator-known
``(0, 0)`` offset (or whatever offset the operator injected) within sub-pixel. The
operator uses the residual to validate per-instrument plate-scale and PSF assumptions
without a real Cassini observation.
