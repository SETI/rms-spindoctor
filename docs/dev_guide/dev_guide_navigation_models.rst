=================
Navigation Models
=================

:class:`~spindoctor.nav_model.nav_model.NavModel` is the abstract base for
predicted-scene generators. Each subclass implements three methods:

- :meth:`~spindoctor.nav_model.nav_model.NavModel.create_model` — populate the model's
  internal state and :attr:`~spindoctor.nav_model.nav_model.NavModel.metadata` dict.
- :meth:`~spindoctor.nav_model.nav_model.NavModel.to_features` — return a list of
  :class:`~spindoctor.feature.feature.NavFeature` instances for technique
  consumption.
- :meth:`~spindoctor.nav_model.nav_model.NavModel.to_annotations` — return an
  :class:`~spindoctor.annotation.annotations.Annotations` collection for the
  summary PNG.

Concrete subclasses self-register via ``__init_subclass__``; abstract
bases set ``_abstract = True`` to opt out.

A model predicts the scene from one of two kinds of input, and the class attribute
``inputs`` says which. The models for real images set it to ``'spice'``: they work
from SPICE geometry and the star, body, and ring catalogs. A model that reads the
navigator's view of a simulated scene, ``obs.nav_params``, sets it to ``'scene_view'``.
An observation states which one it can supply in
``model_source``: ``'spice'`` for the real cameras and ``'scene_view'`` for
:class:`~spindoctor.obs.obs_inst_sim.ObsSim`.
:func:`~spindoctor.nav_model.nav_model.build_models_for_obs` asks each class whether it
applies to the observation by calling its
:meth:`~spindoctor.nav_model.nav_model.NavModel.applies_to`. The default compares the
class's ``inputs`` with the observation's ``model_source``, so only a class that overrides
it has to check what kind of observation it was given. The body model does: it applies to
any observation that holds bodies in oops, the body registry of the OOPS geometry library.
A real camera does, and so does a simulated frame, whose observation registers every body of
the scene there as an ellipsoid. A body that the renderer draws as a mesh is registered as the
ellipsoid of its semi-axes turned to the mesh's pose, because the navigator's view of the
scene leaves out the mesh. A
simulated frame therefore gets the production body model for every body inside the
extended field of view except Titan, which the haze model handles. The haze model
applies on the same condition, so a simulated Titan is navigated by the production haze
model.

The ring model applies to any observation that holds a ring plane in oops
(``obs.has_oops_rings``). A real frame does. A simulated frame does when its ring system is
not edge-on and when the configuration has a ring catalog for the ring planet. A feature
with an ``edge_wave`` is predicted as its sharp edge. Every ring system of a scene states its planet
and its range, because the scene is refused otherwise. The production ring model navigates
every ring system that a simulated frame holds in oops.

Every concrete subclass sets ``inputs`` in its own class body; if it doesn't, defining
the class raises ``TypeError``. Without this rule, a subclass that left ``inputs`` out
would quietly inherit its parent's ``'spice'``.
The production star model overrides the rule too: it applies to any observation that
names a star catalog (``obs.star_catalog_names``), which a real frame does by its
configuration and a simulated frame does when its scene has stars.

:func:`~spindoctor.nav_model.nav_model.build_models_for_obs` takes only the observation,
and builds every model from the observation's own configuration, ``obs.config``. The class
method :meth:`~spindoctor.nav_model.nav_model.NavModel.instances_for_obs` is the per-class
hook it iterates, and it takes a required keyword-only ``config`` parameter that has no
default. The configuration decides which models exist (which ring systems have catalogs,
which satellites are considered) and how they behave, so a configuration layer attached
to one observation reaches that observation's models and no other. A caller that builds a
:class:`~spindoctor.nav_orchestrator.orchestrator.NavOrchestrator` from those models passes
``config=obs.config`` as well, so both read the same
configuration.

Registered concrete models, grouped by feature family:

- **Stars** (:doc:`dev_guide_navigation_models_stars`) —
  :class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` (catalog-driven; one
  instance per observation, on a simulated frame too).
- **Bodies** (:doc:`dev_guide_navigation_models_bodies`) —
  :class:`~spindoctor.nav_model.nav_model_body.NavModelBody` (catalog-driven; one instance per
  body whose bounding box overlaps the extended FOV, on a simulated frame too). Titan is a body too, but its surface is hidden by haze, so
  :class:`~spindoctor.nav_model.nav_model_titan.NavModelTitan` emits a haze-envelope feature
  instead of shape features. A simulated Titan is navigated by the same model.
- **Rings** (:doc:`dev_guide_navigation_models_rings`) —
  :class:`~spindoctor.nav_model.nav_model_rings.NavModelRings` (catalog-driven; one instance per
  planet whose ring system is configured and visible, on a simulated frame too).

Shared annotation helpers live on
:class:`~spindoctor.nav_model.nav_model_body_base.NavModelBodyBase` (body silhouette
+ label rendering) and
:class:`~spindoctor.nav_model.nav_model_rings_base.NavModelRingsBase` (per-edge
polyline + label rendering).

The API surface is summarized under
:doc:`/api_reference/api_nav_model`.

.. toctree::
   :maxdepth: 4

   dev_guide_navigation_models_stars
   dev_guide_navigation_models_bodies
   dev_guide_navigation_models_rings
