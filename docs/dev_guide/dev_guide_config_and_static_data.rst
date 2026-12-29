==========================
Config and Static Data
==========================

Every SpinDoctor subsystem reads its tunables from a single
:class:`~spindoctor.config.config.Config` object loaded from a stack of YAML files. The
files split cleanly into two kinds: **runtime configuration** (knobs an operator
might want to tune per run — search ranges, emission thresholds, label fonts) and
**static data** (per-body shape tables, per-ring catalogs, per-instrument
calibration constants curated from external publications). Both kinds load through
the same loader; they differ in how they are reviewed and updated.

This chapter documents the loader, the section structure, the file layout, and the
static-data citation discipline.

The Config object
=================

:class:`~spindoctor.config.config.Config` lazily loads its YAML stack on first attribute
access. The stack is, in order (later files override earlier ones for the same key):

1. The bundled ``src/spindoctor/config_files/*.yaml`` files, sorted by filename. The
   3-digit numeric prefix is the merge order; the file groups are documented
   under :ref:`config-file-layout` below.
2. Exactly one of: any files passed via ``--config-file PATH`` on the CLI
   (repeatable; each merges in order), or -- only when no ``--config-file`` is
   given -- ``nav_default_config.yaml`` in the current working directory (if
   present), for per-checkout personal defaults. Passing ``--config-file``
   replaces the personal-defaults file rather than merging on top of it.
3. The handful of CLI flags that map to config keys (``--pds3-holdings-root``,
   ``--nav-results-root``, etc.) override the corresponding ``environment``
   block entry. ``--pds3-holdings-root`` is declared by
   :class:`~spindoctor.dataset.dataset_pds3.DataSetPDS3` rather than by each
   program, so a program offers it exactly when the dataset it was asked for
   enumerates a PDS3 holdings tree.

.. _config-merge:

How the files merge
-------------------

Each file is read with :func:`~spindoctor.schema.layers.read_layer`, and the files are
merged in the order above by :func:`~spindoctor.schema.layers.merge`, the same merge the
simulator's files use (see :doc:`dev_guide_schema`):

- A mapping merges key by key. An override that sets ``sky.bodies.use_lambert: false``
  keeps every other key under ``bodies``, and the same holds for a key set deeper in a
  section.
- Any other value replaces the earlier one whole. A list replaces the earlier list, so
  an override of ``sky.stars.catalogs`` takes the place of the packaged list instead of
  adding to it.
- A null is refused, in every file, under
  :attr:`~spindoctor.schema.layers.NullPolicy.REFUSE`. A key that is not set is left
  out of the file, and every reader treats an absent key as not set. A user override
  can therefore change a packaged value but cannot unset it.
- An override that gives a whole section, such as ``bodies``, as something other than
  a mapping is refused too.
- Every mapping key that begins with an underscore is dropped as its file is read, at
  any depth. That is what lets a static-data file carry ``_sources`` citations beside
  its values (see :ref:`static-data-citations`): no reader of the configuration ever
  sees them, and tests hold the loader to that.

A file the merge refuses raises :class:`~spindoctor.schema.errors.SchemaError`, a
:class:`ValueError` whose message has one line per problem, in the form
``file: key.path: message``. An override is given by the path it was loaded from, and
a packaged file by its name. The whole merged result is then parsed (see
:ref:`config-typed-sections`). An override refused at either step leaves the
configuration as it was, so a later override still loads.
:attr:`~spindoctor.config.config.Config.override_paths` lists the overrides applied, in
order, for provenance.

The loader
----------

:func:`~spindoctor.config.config.load_nav_config` does the whole job in one call. It
takes a list of override files and, as a keyword, a list of overrides already in memory
(each a :class:`~spindoctor.schema.layers.Layer` with a label for messages). It reads
the packaged files, merges the files and then the in-memory overrides over them, parses
the result, and returns a new :class:`~spindoctor.config.sections.NavConfig`. It reads
the files again on every call and changes nothing else.

:class:`~spindoctor.config.config.Config` holds the current
:class:`~spindoctor.config.sections.NavConfig` and the overrides it was built from. Its
section properties return the sections of that object, and its
:attr:`~spindoctor.config.config.Config.nav_config` property returns the object itself.
:meth:`~spindoctor.config.config.Config.update_config` reads its file once, keeps it with
the overrides before it, and loads the configuration again from the packaged files and
all of them. A configuration can also be made with overrides held in memory, which
merge over the packaged files before any file. Installing a configuration assigns each
shipped technique its confidence formula and tuning (see
:ref:`config-techniques-section`); the loader itself never does.

:meth:`~spindoctor.config.config.Config.with_layer` takes one in-memory override and
returns a new configuration holding every layer of the original, including the files
that :meth:`~spindoctor.config.config.Config.update_config` merged, with that override last.
The original is unchanged. The new configuration is read when first used, so a bad key
in the override is refused then, with the override's label in the message, and its
hash covers the override. Reading it assigns the shipped techniques their tuning from
it, and that assignment is shared by the whole process.

Direct programmatic use:

.. code-block:: python

   from spindoctor.config import Config, load_nav_config

   cfg = Config()                            # lazy; reads the stack on first access
   cfg.update_config('custom.yaml')          # merge in an override file
   print(cfg.navigation.techniques.correlation_fft_upsample_factor)
   print(cfg.deployment.environment.pds3_holdings_root)

   nav_config = load_nav_config(['custom.yaml'])   # the parsed object alone

A test that needs a configuration whose files say something else takes the
``nav_config_with`` fixture (``tests/conftest.py``). It is a function: it takes an
override written as a mapping, the way a user override file would write it, and returns
a configuration loaded from the packaged files with that override merged over them. A
refused override raises at the call, and the message gives its source as
``the test override``. The fixture puts each technique's settings back after the test. A
test that only needs a section object takes the packaged one from
``tests/packaged_sections.py`` and changes fields with :func:`dataclasses.replace`.

The module-level :data:`~spindoctor.config.config.DEFAULT_CONFIG` singleton is what
most subsystems read when no explicit ``config=`` keyword is supplied.
Per-class ``config`` properties on
:class:`~spindoctor.support.nav_base.NavBase` subclasses surface the same singleton
through dependency injection.

.. _config-typed-sections:

Typed sections
--------------

The whole merged configuration is parsed into one
:class:`~spindoctor.config.sections.NavConfig` through the schema core (see
:doc:`dev_guide_schema`), every time a configuration is loaded: once when the packaged
files are read, and again for each override. Each top-level group is a field of it,
named after its key, and each section is a field of its group's type. A key that is not
a field is refused as an unknown key, with the file that set it. The matching
:class:`~spindoctor.config.config.Config` property returns each group:

- ``sky`` — :class:`~spindoctor.config.sections.SkyGroup`, read through
  :attr:`~spindoctor.config.config.Config.sky`. It holds six sections, listed next.
- ``sky.planets`` — the SPICE names of the planets the navigator knows, read through
  :attr:`~spindoctor.config.config.Config.planets`.
- ``navigation`` — :class:`~spindoctor.config.sections.NavigationGroup`, read through
  :attr:`~spindoctor.config.config.Config.navigation`. It holds three sections, listed next.
- ``navigation.orchestrator`` — :class:`~spindoctor.config.sections.OrchestratorSection`, holding
  ``ensemble`` (an :class:`~spindoctor.nav_orchestrator.ensemble.EnsembleConfig`; see
  :doc:`dev_guide_orchestrator_ensemble`) and ``reliability_gate`` (a
  :class:`~spindoctor.feature.reliability.FeatureReliabilityGate`).
- ``sky.bodies`` — :class:`~spindoctor.config.sections_models.BodiesSection`. A key of
  ``albedo`` is a body's SPICE name and must be in upper case. Its ``shape``
  key is the body-shape table: one
  :class:`~spindoctor.config.sections_models.BodyShapeEntry` per body, keyed by the
  body's SPICE name. Every key of an entry is optional, and a key that the entry leaves
  out takes its value from the next tier (see :ref:`static-data-citations`).
- ``sky.stars`` — :class:`~spindoctor.config.sections_models.StarsSection`. An opaque ring
  annulus in ``ring_occlusion_radii_km`` must have its inner radius below its outer
  radius.
- ``sky.titan`` — :class:`~spindoctor.config.sections_models.TitanSection`. Its
  ``navigation.symmetry`` and ``navigation.arc`` blocks parse straight into the haze
  fit's :class:`~spindoctor.nav_technique.titan_fitting.SymmetryFitParams` and
  :class:`~spindoctor.nav_technique.titan_fitting.ArcFitParams`, and its opaque ring
  annulus follows the same rule as the star one.
- ``sky.satellites`` — a list of satellites for each planet, keyed by the planet's SPICE
  name and read through :meth:`~spindoctor.config.config.Config.satellites`. Each
  satellite is its SPICE name and must be in upper case.
- ``navigation.feature_emission`` — :class:`~spindoctor.config.sections_models.FeatureEmissionSection`.
  A planet's entry under ``ring_annulus.planets`` may leave a key out, and that key
  keeps the ``default`` entry's value.
- ``sky.rings`` — :class:`~spindoctor.config.sections_rings.RingsSection`, holding the ring
  model's settings and, under ``ring_features``, each planet's ring catalog as a
  :class:`~spindoctor.config.sections_rings.RingCatalog`. The rules a catalog follows
  are listed in :doc:`dev_guide_navigation_models_ring`.
- ``deployment`` — :class:`~spindoctor.config.sections.DeploymentGroup`, read through
  :attr:`~spindoctor.config.config.Config.deployment`. Its own key
  ``truetype_font_dir`` is the directory of TrueType fonts that annotation text and
  summary labels are drawn in. It holds three sections, listed next.
- ``deployment.results_tree`` — a :class:`~spindoctor.nav_records.TreeTuning`: how much
  of a pass over a navigation results tree runs at once; see
  :doc:`dev_guide_results_index`. It refuses a round of work smaller than the thread
  pool that the round feeds.
- ``deployment.environment`` — :class:`~spindoctor.config.sections.EnvironmentSection`:
  deployment locations (``pds3_holdings_root``, ``nav_results_root``,
  ``backplane_results_root``, ``bundle_results_root``, ``log_root``, and
  ``results_index_db``). Every key is optional, and a key left out reads as None. The
  packaged file (``config_010_deployment_environment.yaml``) leaves every key unset and
  lists each as a commented-out line. The schema does not decide whether the command line, this section,
  or an environment variable wins. Each reader applies its own order, and the helpers in
  :mod:`spindoctor.config.config_helper` define the usual one.
- ``deployment.logging`` — :class:`~spindoctor.config.logging_keys.LoggingSection`, holding the
  levels and terminal settings of the two loggers, with each program's overrides under
  ``programs`` as a :class:`~spindoctor.config.logging_keys.ProgramLogging`. Its
  module keys come from the technique and model registries, so the set of keys it
  accepts is known only when the program runs; see :doc:`dev_guide_logging`.
- ``navigation.techniques`` — one block per technique the package ships: its confidence formula
  and its tuning (see :ref:`config-techniques-section`). Beside the blocks, its key
  ``correlation_fft_upsample_factor`` is the FFT upsample factor of the image
  correlation, from 1 to
  :data:`~spindoctor.nav_technique.confidence_config.MAX_UPSAMPLE_FACTOR`. The disc
  correlation, the ring annulus correlation, and the manual navigation dialog read it.
- ``products`` — :class:`~spindoctor.config.sections.ProductsGroup`, read through
  :attr:`~spindoctor.config.config.Config.products`. It holds two sections, listed
  next.
- ``products.backplanes`` — :class:`~spindoctor.config.sections_products.BackplanesSection`,
  holding the body and ring planes, the ring incidence angle, the masked value, and
  ``target_lids``; see :doc:`dev_guide_backplanes`. ``target_lids`` maps each body
  and ring system to its PDS4 target. Its keys are SPICE names in upper case, and the
  loader refuses a key that is not.
- ``products.pds4`` — one :class:`~spindoctor.config.sections_products.Pds4Bundle` per bundle.
  As with the ``techniques`` section, its type is built from a registry. Each
  registered dataset class that sets ``PDS4_CONFIG_KEY`` adds one optional field under
  that key, and the loader refuses an entry under any other key.
  :meth:`~spindoctor.config.sections_products.Pds4Section.bundle` returns one bundle's
  entry; see :doc:`dev_guide_pds4`.
- ``instruments`` — :class:`~spindoctor.config.sections.InstrumentsGroup`, read through
  :attr:`~spindoctor.config.config.Config.instruments`. Each of its sections holds
  camera blocks, each a :class:`~spindoctor.config.sections_camera.CameraBlock`, under the
  section the files give it; see :ref:`config-camera-blocks`.

Four mappings are keyed by planet: ``sky.satellites``, ``sky.stars.ring_occlusion_radii_km``,
``navigation.feature_emission.ring_annulus.planets``, and ``sky.rings.ring_features``. Each of their
keys must be a planet of ``sky.planets``, written in upper case as SPICE spells it. Every
reader looks a planet up by its upper-case name, and would never read a key that is
misspelled or in lower case, so such a key is refused at load. That rule reads two
sections, so :class:`~spindoctor.config.sections.NavConfig` checks it. The message
gives the key and the file that last set either it or ``sky.planets``.

Two mappings are keyed by body: ``sky.bodies.albedo`` and ``sky.bodies.shape``. For the
same reason, each of their keys must be in upper case, as SPICE spells it, and the loader
refuses a key that is not. One rule in :class:`~spindoctor.config.sections.NavConfig`
checks both mappings, so both give the same message.

Keys come in two kinds, and each kind has its own spelling. A key for a setting,
such as ``use_albedo`` or ``body_limb``, is a name the package chose, and it is in
snake_case. A key for something outside the package is spelled the way its source
spells it: a body or planet as SPICE spells it, such as ``SATURN`` or ``TITAN``, and a
feature type by its name, such as ``STAR`` or ``LIMB_ARC``. Body names stay in upper case
because SPICE, the metadata documents, the backplanes, the logs, and the simulator scenes
all spell them that way. A lower-case key would show the user a second spelling of the
same body, and every lookup would have to convert the SPICE name before reading it.

.. _config-camera-blocks:

Camera blocks
^^^^^^^^^^^^^

A camera block holds what the navigator knows about one camera: the units its images
are read in (``data_units``), the margin its offset search may reach
(``extfov_margin_vu``), its star PSF (``star_psf_sigma`` and ``star_psf_sizes``), the
share of the offset window in which a lone star is believed
(``one_star_ellipse_fraction``), the rotation settings (``fit_camera_rotation`` and
``max_rotation_deg``), its ``noise``, ``image_quality_thresholds``,
``source_image_filter``, and ``mag_offset`` blocks, and, for a camera whose star
photometry has been measured, its ``star_photometry`` block. Each camera's block parses
into :class:`~spindoctor.config.sections_camera.CameraBlock`. Each of its blocks has a
type of its own: :class:`~spindoctor.config.sections_camera.CameraNoise`;
:class:`~spindoctor.config.sections_camera.QualityThresholds`;
:class:`~spindoctor.config.sections_camera.MagOffset`;
:class:`~spindoctor.config.sections_camera.StarPhotometry`; and a source-image filter
chosen by its ``kind``, either a
:class:`~spindoctor.config.sections_camera.BandpassFilter` or a
:class:`~spindoctor.config.sections_camera.BlurFilter`. Each field's type is also
exported under a name of its own, such as
:data:`~spindoctor.config.sections_camera.ReadNoiseDn`, so code that states some of the
same keys can type them with the same ranges.

The loader finds the camera blocks by the key that every one of them sets,
``data_units`` (:func:`~spindoctor.config.sections_camera.camera_sections`). A section of the
``instruments`` group that sets it is one camera's block. A section whose entries set it holds
several cameras, keyed by camera name, and parses into a mapping of camera name to
block. Each camera section becomes a field of
:class:`~spindoctor.config.sections.InstrumentsGroup` under its own name, so the key path of a
problem starts at ``instruments`` and the section, followed by the camera in a section that
holds several. :meth:`~spindoctor.config.config.Config.camera_block` takes the bare section name
and returns one camera's block, :meth:`~spindoctor.config.config.Config.camera_names` gives the names of
a section's cameras, and an observation carries its camera's block as
:attr:`~spindoctor.obs.obs_inst.ObsInst.inst_config`.

Which keys a camera sets follows its ``data_units``:

- A ``raw_dn`` camera sets ``noise.saturation_dn`` and the DN limits of its quality
  thresholds: ``blank_max_dn``, ``saturation_threshold_dn``, and ``noisy_threshold_dn``.
  It may also set ``noise.read_noise_dn`` and ``noise.star_flux_dn_per_s_vmag0``, which
  give the star limit of a camera that has no ``star_photometry``; only the generic
  simulated camera does so.
- A ``calibrated_if`` camera sets the I/F limits, ``blank_max_if`` and
  ``noisy_threshold_if``, and leaves out every DN value of the two blocks. The same
  full-well count maps to a different I/F for every exposure, filter, and gain, so such
  a camera has no saturation limit.
- Every other key is either set by every camera or optional by nature. A camera that
  leaves out ``star_max_peak_per_predicted_snr`` puts no bound on a lone star's peak.
  A camera without measured star photometry leaves out ``star_photometry``, and a reader
  that needs it refuses the image, giving the block's key path.

A key that the camera's units do not read is refused at load, and so is a missing key
that they do read. Two more rules tie keys together: the magnitude offset's
``fallback_combo`` must have an entry in ``mag_offset_table``, and a bandpass filter's
heavy blur (``lo_sigma_px``) must be wider than its light one (``hi_sigma_px``).

The ``star_photometry`` block gives a camera's star limit and star width in one form for
every camera, from which the star model's limiting magnitude follows (see
:doc:`dev_guide_navigation_models_star`):

- ``flux_unit`` — what the rate counts: ``electrons``, or ``dn`` for a camera whose
  calibration works in DN and does not convert to electrons.
- ``flux_per_s_vmag0`` — the rate per second of a star of camera magnitude 0 through the
  reference filter (at the reference gain state, when the unit is ``dn``).
- ``gain`` — a table keyed by gain state: the electrons per DN when the rate counts
  electrons, or, when it counts DN, the factor by which a star's DN is multiplied
  against the reference gain state.
- ``filter_mag_offset`` — a table of how many magnitudes each filter dims a star,
  against the reference filter. A camera whose reader does not read a filter leaves it out.
- ``min_detectable_dn`` and ``psf_sigma`` — tables keyed by readout mode: the DN of the
  dimmest star a frame shows, and the Gaussian sigma of a star in the frame's own
  pixels. A camera whose star limit and star width do not depend on the readout gives
  each one entry. The two tables must give the same modes. An entry of
  ``min_detectable_dn`` is one DN for every gain state, or, for a camera whose noise in
  DN changes with its gain state, a table keyed by gain state that gives every gain
  state of ``gain``; the loader refuses a table that leaves one out.
- ``search_depth_mag`` — how many magnitudes past the dimmest visible star the catalog
  search reaches.
- ``shutter_offset_sec`` — the seconds by which the light a pixel collects falls short of
  the commanded exposure; the star's signal uses the exposure less it, and a frame whose
  exposure does not exceed it has a limit of ``-inf``. A camera whose shutter opens for
  the commanded exposure leaves it out.
- ``color_term`` — how a star's color changes its magnitude in the camera's band: a star
  of Johnson V magnitude ``V`` and color ``B - V`` has the camera magnitude
  ``V + color_term * (B - V)``, so ``flux_per_s_vmag0`` is the rate of a star of V = 0 and
  ``B - V`` = 0. A camera whose stars have not measured one leaves it out, and its camera
  magnitude is then V.

A star of camera magnitude ``m`` puts ``flux_per_s_vmag0 * 10**(-0.4 * (m + offset)) * t``
in the image, where ``t`` is the exposure less ``shutter_offset_sec``, divided or multiplied
by its gain state's entry, and the dimmest visible
star puts ``min_detectable_dn`` for the image's readout mode (and gain state) there. The keys of the gain, filter, and mode tables are
spelled the way the camera's observation class spells the image's gain state, filter, and
readout mode, so the loader cannot tell a misspelled key from one the camera never reads.
The observation class (:meth:`~spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag` and
:meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf_sigma`) refuses an image when the
tables leave out its gain state, filter, or mode, and the message gives the block's key
path. The camera block's own ``star_psf_sigma`` is a single number that the simulator
reads; the instrument chapters under :doc:`/dev_guide/instruments/instruments` say which
of the two star widths each camera's navigator reads. A simulated frame of a camera
takes its star limit from the same ``star_photometry`` as a real frame. Only the
generic simulated camera's block lacks ``star_photometry``, and its limit comes from
``noise.star_flux_dn_per_s_vmag0`` and ``noise.read_noise_dn``.

The simulator's own camera section is parsed into the same type as the others when the
configuration loads. A simulated scene's ``instrument_config`` block is merged over its
camera's block, and the merged block is parsed into the same type again (see
:ref:`sim-instrument-config`).

.. _config-techniques-section:

The techniques section
^^^^^^^^^^^^^^^^^^^^^^

The ``techniques`` section's type is built from the technique registry
(:mod:`spindoctor.nav_technique.confidence_config`), so no list of techniques is
written twice. :func:`~spindoctor.config.sections.nav_config_type` returns the type
the loader parses: :class:`~spindoctor.config.sections.NavConfig` with one field
per shipped technique. Techniques that tests register are not shipped, have no block,
and set their own confidence formula.

A block holds the technique's confidence formula (``alpha0``, ``terms``,
``hard_zero_if``, and ``hard_cap``; see :doc:`dev_guide_techniques_confidence`) and its
``tuning`` mapping:

- Every technique declares ``Tuning``, a frozen schema dataclass of its tuning keys.
  The loader parses the block's ``tuning`` into that type, and the technique reads
  ``self.tuning.key``. A technique family that shares keys declares them once on a base
  type:

  - The DT techniques' types share
    :class:`~spindoctor.nav_technique.technique_tuning.DTTuning`, which in turn holds the keys
    of the shared fit-quality gates
    (:class:`~spindoctor.nav_technique.dt_fit_gates.DTFitGateConfig`).
  - :class:`~spindoctor.nav_technique.technique_tuning.NCCCovarianceTuning` holds the
    model-error terms of a correlation technique's covariance. The ring-annulus
    technique's tuning is that type, and the body-disc technique's type extends it.
  - The star techniques' types share
    :class:`~spindoctor.nav_technique.technique_tuning.StarTuning`, which holds the keys of
    the detection kernel, the centroid box, the detection threshold, and the at-edge
    tests.

- A technique whose covariance carries a model-error floor declares
  ``model_error_floor_px`` in its tuning, and passes it to
  :func:`~spindoctor.nav_technique.nav_technique.add_model_error_floor`. The floor is one
  number for every camera.
- Each block is keyed by the technique's snake_case key, the one ``deployment.logging.techniques``
  uses (:func:`~spindoctor.config.logging_keys.log_key_for`), such as ``body_limb``,
  ``star_field_from_catalog``, or ``titan_haze``. Results and metadata still identify
  the technique by its ``name``.
- The ``terms`` and the ``hard_zero_if`` keys of a block may refer only to the
  diagnostic attributes its technique declares in ``confidence_attributes``. Any other
  attribute is refused at load with the file and key path, as in
  ``navigation.techniques.body_limb.terms[0].feature``.

Each time a :class:`~spindoctor.config.config.Config` installs a configuration, it
assigns every shipped technique class its ``confidence_spec`` and ``tuning`` from the
parsed section. An override that is refused assigns nothing. A block under a name the section does not use, such as a
technique's class name, is refused as an unknown key.

The rules for a typed section:

- A tunable's value lives in the YAML only. Its field has no default, so the packaged
  file must set it and no copy of it exists in code.
- A key that is optional by nature is typed ``X | None = None``, so leaving it out reads
  as None. The low confidence tier's ``max_sigma_px`` is such a key: the tier sets no
  sigma requirement.
- An unknown key, a value of the wrong type, and a value out of range are refused when
  the configuration loads, and so is a broken rule that ties two keys together. The
  message has one line per problem, in the form ``file: key.path: message``. The file
  is the one that set the value, and the key path starts at the section's name, as in
  ``navigation.orchestrator.ensemble.min_confidence``.
- A reader takes the typed object from the configuration and never repeats a check the
  type makes. A test that needs different values builds a variant of the packaged section
  with :func:`dataclasses.replace`.

Sections
--------

The configuration has five top-level groups, and each group holds the sections of one
concern. Every section is typed. A key path starts at the group, as in
``deployment.environment.nav_results_root``, and a section written at the top level
instead of under its group is refused as an unknown key.

``deployment`` — how one installation runs, which never changes what the pipeline
computes:

- ``environment`` — deployment locations; see :ref:`config-typed-sections` and
  `Path resolution`_ below.
- ``logging`` — logger defaults, per-module levels, and per-program overrides; see
  :doc:`dev_guide_logging`.
- ``results_tree`` — how much of a pass over a navigation results tree runs at once;
  see :doc:`dev_guide_results_index`.
- ``truetype_font_dir`` — a key of the group itself: the directory of TrueType fonts
  that annotation text and summary labels are drawn in.

``sky`` — what the navigator knows about the bodies, rings, and stars in view:

- ``planets`` — the planets the navigator knows, by SPICE name.
- ``satellites`` — per-planet satellite lists used by the body
  :class:`~spindoctor.nav_model.nav_model.NavModel`'s inventory query, by the star
  model's body conflicts, and by the backplanes.
- ``bodies`` — body rendering parameters, described in
  :doc:`dev_guide_navigation_models_body`, and the static per-body shape catalog under
  ``bodies.shape`` (see :ref:`static-data-citations` below).
- ``rings`` — ring-model parameters (planet shadow removal, fade widths) and each
  planet's ring catalog under ``ring_features``, described in
  :doc:`dev_guide_navigation_models_ring`.
- ``titan`` — the haze envelope height, the emission-side reliability floors and mask
  settings, and the two blocks of fit tunables the haze technique reads
  (``navigation.symmetry`` and ``navigation.arc``). See
  :doc:`dev_guide_navigation_models_titan` and :doc:`dev_guide_techniques_titan_haze`.
- ``stars`` — star-model and ring-occlusion parameters, described in
  :doc:`dev_guide_navigation_models_star`.

``instruments`` — the camera sections, each camera's block (``noise``, ``mag_offset``,
``image_quality_thresholds``, ``source_image_filter``, and the rest); see
:ref:`config-camera-blocks`.

``navigation`` — how features are emitted, matched, and combined:

- ``techniques`` — per-:class:`~spindoctor.nav_technique.nav_technique.NavTechnique`
  tunables and confidence-formula coefficients, and the FFT upsample factor of the
  image correlation (``correlation_fft_upsample_factor``); see
  :doc:`dev_guide_techniques`.
- ``feature_emission`` — per-planet
  :attr:`~spindoctor.feature.feature_type.NavFeatureType.RING_EDGE` vs
  :attr:`~spindoctor.feature.feature_type.NavFeatureType.RING_ANNULUS` gates. See
  :doc:`dev_guide_techniques_ring_annulus`.
- ``orchestrator`` — the ensemble combine's tunables and confidence tiers, and the
  per-feature-type reliability gate.

``products`` — what is made from the navigation results:

- ``backplanes`` — the body and ring backplanes to generate, and the PDS4 target of
  each body and ring system, described in :doc:`dev_guide_backplanes`.
- ``pds4`` — each bundle's template directory, name, version, and schemas, described
  in :doc:`dev_guide_pds4`.

The user-facing tour at :doc:`/user_guide/user_guide_configuration` covers how operators
override these defaults with their own files; this chapter is the reference for
what ships and where.

.. _config-file-layout:

File layout
===========

The numeric prefix sets the load order, and its hundreds digit gives the group the file
belongs to. Each file name carries its group and, for a file of one section, the
section. The loader does not enforce the ranges:

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Prefix
     - Group
     - Files
   * - ``0xx``
     - ``deployment``
     - ``config_000_deployment``, ``config_010_deployment_environment``,
       ``config_020_deployment_logging``, ``config_030_deployment_results_tree``
   * - ``1xx``
     - ``sky``
     - ``config_100_sky_stars``, ``config_110_sky_planets``,
       ``config_120_sky_satellites``, ``config_130_sky_bodies``,
       ``config_140_sky_body_shape``, ``config_150_sky_titan``,
       ``config_160_sky_rings``, ``config_170_sky_rings_jupiter``,
       ``config_171_sky_rings_saturn``, ``config_172_sky_rings_uranus``,
       ``config_173_sky_rings_neptune``
   * - ``2xx``
     - ``instruments``
     - ``config_200_instruments_sim``, ``config_205_instruments_coiss``,
       ``config_210_instruments_gossi``, ``config_215_instruments_nhlorri``,
       ``config_220_instruments_vgiss``
   * - ``3xx``
     - ``navigation``
     - ``config_300_navigation_techniques``,
       ``config_310_navigation_feature_emission``,
       ``config_320_navigation_orchestrator``
   * - ``4xx``
     - ``products``
     - ``config_400_products_backplanes``
   * - ``5xx``
     - ``products``
     - ``config_506_products_pds4_coiss_saturn``

Per-file contents
-----------------

Each shipping file and what it holds:

- ``config_000_deployment`` — the ``deployment`` group's own key, the TrueType font
  directory.
- ``config_010_deployment_environment`` — the ``environment`` section, which ships
  empty.
- ``config_020_deployment_logging`` — logging defaults, per-module levels, and
  per-program overrides.
- ``config_030_deployment_results_tree`` — how much of a pass over a navigation results
  tree runs at once; see :doc:`dev_guide_results_index`.
- ``config_100_sky_stars`` — star-model and ring-occlusion parameters.
- ``config_110_sky_planets`` — the planets the navigator knows.
- ``config_120_sky_satellites`` — satellite definitions for each planet.
- ``config_130_sky_bodies`` — body (planet / moon) rendering parameters.
- ``config_140_sky_body_shape`` — per-body shape table (radii, ellipsoid residual,
  crater scale, albedo) consumed by the body NavModel and feature extractors;
  see :ref:`static-data-citations`.
- ``config_150_sky_titan`` — Titan-specific navigation parameters.
- ``config_160_sky_rings`` — ring-model parameters.
- ``config_170_sky_rings_jupiter`` / ``config_171_sky_rings_saturn`` /
  ``config_172_sky_rings_uranus`` / ``config_173_sky_rings_neptune`` — per-planet ring
  catalogs.
- ``config_200_instruments_sim`` — simulated-image settings.
- ``config_205_instruments_coiss`` — Cassini ISS instrument-specific settings.
- ``config_210_instruments_gossi`` — Galileo SSI instrument-specific settings.
- ``config_215_instruments_nhlorri`` — New Horizons LORRI instrument-specific settings.
- ``config_220_instruments_vgiss`` — Voyager ISS instrument-specific settings.
- ``config_300_navigation_techniques`` — the ``techniques`` section: each technique's
  confidence-formula coefficients and runtime tunables (spurious-detection thresholds,
  at-edge tolerances, minimum arc lengths), and the image correlation's FFT upsample
  factor.
- ``config_310_navigation_feature_emission`` — the planet-specific
  ``navigation.feature_emission.ring_annulus`` block that decides RING_EDGE vs RING_ANNULUS
  emission.
- ``config_320_navigation_orchestrator`` — the ``orchestrator`` section: the ensemble
  combine's tunables and confidence tiers, and the per-feature-type reliability gate.
- ``config_400_products_backplanes`` — backplane-generation settings.
- ``config_506_products_pds4_coiss_saturn`` — the ``coiss_saturn`` dataset's PDS4
  bundle settings, ``products.pds4.coiss_saturn``: its template directory, the bundle's
  name and version (``bundle_name``, ``bundle_version``), and the information model
  version and the dictionary schemas its labels are written against
  (``information_model_version``, ``schemas``).  Each dataset that bundles has such a
  file, named for its mission and target; like every ``products`` file, none is hashed
  as static data (see :doc:`dev_guide_pds4`).

Path resolution
---------------

The ``environment`` block carries the PDS3 holdings read root, three downstream
output roots, and the results index URL:

- ``pds3_holdings_root`` — read root for PDS3 holdings. No value ships, so a
  run that sets neither this nor ``PDS3_HOLDINGS_DIR`` nor
  ``--pds3-holdings-root`` stops and says so.
- ``nav_results_root`` — write root for ``_metadata.json`` and ``_summary.png``
  files produced by ``sd_offset``.
- ``backplane_results_root`` — write root for backplane FITS / NumPy products
  produced by ``sd_backplanes``.
- ``bundle_results_root`` — write root for PDS4 bundles produced by
  ``sd_create_bundle``.
- ``results_index_db`` — connection URL of the results index, a database derived
  from the navigation results tree by a separate ingest step. It is not
  authoritative: the per-image ``_metadata.json`` documents are, and the index
  can be deleted and rebuilt from them. A ``sqlite:`` URL points to a local
  filesystem path and nothing else: it carries no query string, because the
  driver would then open a file named after the query rather than the file named
  in the URL. A ``postgresql+psycopg:`` URL points to a server. Leaving it unset
  means "no index", which is the default mode of every program, and the literal
  value ``none`` says so explicitly, overriding a URL set elsewhere. A value
  that is empty, or nothing but spaces, is neither a URL nor that word, and is
  refused at whichever level carries it rather than read as either.

Each root may be a local path or a URL; ``filecache``-aware consumers handle
both. ``results_index_db`` is the exception: it is a database connection URL,
not a location ``filecache`` resolves. Every one of them resolves from the first
level that sets it: the CLI flag, then this ``environment`` block, then the
environment variable (``PDS3_HOLDINGS_DIR``, ``NAV_RESULTS_ROOT``,
``NAV_BACKPLANE_RESULTS_ROOT``, ``NAV_BUNDLE_RESULTS_ROOT``,
``NAV_RESULTS_INDEX_DB``). A key written into a configuration file therefore
wins over the same value exported into the environment, and a flag typed on the
command line wins over both.

The whole ``environment`` block is left out of the provenance configuration
digest recorded with each navigation result. It says where a deployment keeps
its files, never what the pipeline computes, so two results that differ only in
it were produced by the same configuration.

.. _static-data-citations:

Static data: catalogs and citation discipline
================================================

The pipeline treats a small set of YAML files as **static data**: per-body
shape parameters, per-ring radial uncertainties, and per-instrument
photometric / noise constants. These tables substitute for cross-image
statistical learning — no run depends on the result of any other run, but
every run benefits from values that astronomers and instrument teams have
already calibrated.

Static-data files
-----------------

- ``config_140_sky_body_shape.yaml`` populates ``config.sky.bodies.shape`` — per-body
  radii, ellipsoid residuals, albedo, crater scale; consumed by
  :func:`~spindoctor.nav_model.body_shape.load_body_shape` and from there by every
  body :class:`~spindoctor.nav_technique.nav_technique.NavTechnique`'s covariance
  and reliability formula. See
  :doc:`dev_guide_navigation_models_body`.
- ``config_17N_sky_rings_*.yaml`` populate ``config.sky.rings.ring_features.<planet>``
  — per-ring-edge radii, eccentricities, RMS radial precision; consumed by
  the ring-edge extractor to derive per-edge ``sigma_radial``. See
  :doc:`dev_guide_navigation_models_ring`.
- ``config_2NN_instruments_*.yaml`` populate the camera sections (see
  :ref:`config-camera-blocks`) — each camera's ``noise``, ``mag_offset``,
  ``image_quality_thresholds``, and ``source_image_filter`` blocks; consumed by the
  orchestrator preflight, the star photometry helper, and the per-instrument PSF model.

Citation requirement
--------------------

Every numeric value in ``config_140_sky_body_shape.yaml`` and any new value added
to a ``config_2NN_instruments_*.yaml`` ``noise:`` / ``mag_offset:`` block **requires
an accurate, non-fabricated citation**. The reasoning:

- Navigation trust is downstream-safety-critical. An invented
  ``ellipsoid_rms_residual_km`` propagates silently into every per-feature
  uncertainty estimate for that body for every image forever.
- The runtime has no cross-image cross-check that would catch a wrong value;
  the orchestrator trusts the static data and feeds it directly into
  reliability scores and technique covariances.

Schema
------

Each body block in ``config_140_sky_body_shape.yaml`` sits in the
``sky.bodies.shape`` mapping; each entry is keyed by upper-case SPICE body name and
carries an optional sibling ``_sources`` mapping. The loader drops it (see
:ref:`config-merge`), so the citation lives in the file for human review only.

The loader then parses the entry into a
:class:`~spindoctor.config.sections_models.BodyShapeEntry`, whose fields give each
key's type and range. Every key is optional. A key that the entry leaves out is read as
None, and :func:`~spindoctor.nav_model.body_shape.load_body_shape` takes that value from
the body's built-in profile. The loader refuses a key that the type does not declare,
and a body name that is not in upper case.

.. code-block:: yaml

    sky:
      bodies:
        shape:
          MIMAS:
            radii_km: [207.8, 196.7, 190.6]
            ellipsoid_rms_residual_km: 0.74
            ellipsoid_rms_residual_basis: limb_fit
            crater_scale_km: 1.0
            albedo_variation: 0.06
            shape_class_hint: regular
            _sources:
              radii_km: 'Archinal et al. 2011, CMDA 109, Table 5 (per Thomas
                         2010, Icarus 208); PDF fetched in-session 2026-07-10'
              ellipsoid_rms_residual_km: '...'
              albedo_mean: 'PLACEHOLDER — no in-session source fetched; no runtime consumer'
              # ... and so on for every numeric field.

Body-shape table: sources
-------------------------

The table carries entries for the bodies the four supported missions
navigate: the Saturn system including the irregulars, the Galileans plus
Amalthea, the Uranian majors, Triton and Proteus, and the Pluto system.
Two documents carry nearly all of the measured values:

- **Thomas et al. (2007), Icarus 190, 573–584** — *Shapes of the
  saturnian icy satellites and their significance*.  The source of the
  ellipsoid RMS limb-fit residuals for the six classical Saturn moons and
  Phoebe: the paper defines the roughness as "the root-mean-square (rms)
  of the radial residual of each limb point from the best-fit ellipsoid"
  (section 2.3), quotes Mimas at 0.74 km (section 3.2), and plots the
  full set in its Fig. 8 (km and fraction-of-radius panels).  Its
  section 4 also gives the **2.5–8 %-of-mean-radius roughness class** for
  small satellites and asteroids (citing Thomas 1989), which is the
  stated basis for the ESTIMATE residuals of Hyperion, Janus,
  Epimetheus, Prometheus, and Pandora — bodies with no directly-published
  per-body residual.
- **Archinal et al. (2011), Celest Mech Dyn Astr 109, 101–135** — the IAU
  WGCCRE 2009 report.  Table 5 supplies every satellite's radii (the
  Saturn rows reproduce Thomas 2010) and the RMS-deviation-from-ellipsoid
  values for Titan (0.26 km), Europa (0.32), Callisto (0.6), Amalthea
  (3.2), the Uranian majors, and Proteus (7.9); Table 4 supplies the
  1-bar planet ellipsoids.

Pluto and Charon radii cite **Nimmo et al. (2017), Icarus 287**
(arXiv:1603.00821).  Io's and Ganymede's RMS deviations cite
**Archinal et al. (2018), CMDA 130:22** Table 5; their ``_sources``
entries record that the citation was made from a search-result summary
rather than the document itself and flag them for reviewer spot-check.

Fields that are *estimates by design*: ``crater_scale_km`` (characteristic
limb topographic roughness beyond the ellipsoid) and ``albedo_variation``
have no standard published per-body scalar; entries carry
``'ESTIMATE — <physical basis>'`` sources and feed sigma/reliability
terms only.  ``albedo_mean`` is left out of every entry because it has no
runtime consumer, and each entry's ``_sources`` says so.
:class:`~spindoctor.config.sections_models.BodyShapeEntry` does not declare it
either, so the loader refuses a value written for it.  A developer adding a consumer
should add the key to the type and populate it with cited values at that point,
following the procedure below.

Every entry that sets ``ellipsoid_rms_residual_km`` also sets
``ellipsoid_rms_residual_basis``, which says where the residual came from. A value of
``limb_fit`` is a published limb-fit residual whose method is stated, as in Thomas et al.
(2007) and Nimmo et al. (2017). A value of ``iau_table`` is the "RMS deviation from
ellipsoid" column of the IAU WGCCRE reports, which does not say how each value was
measured. A value of ``estimate`` is a stated order-of-magnitude estimate. The simulator
reads the key and takes only the ``limb_fit`` residuals as limb roughness; no navigator
code reads it.

Downstream, ``ellipsoid_rms_residual_km`` drives the LIMB_ARC
normal-sigma quadrature and the ``max_phase_irregularity_factor``
confidence term of :class:`~spindoctor.nav_technique.nav_technique_body_blob.BodyBlobNav` (see
:doc:`dev_guide_navigation_models_body`).  The calibration tooling in
``util/calibration/`` renders its simulated irregular moons as lumpy meshes at relief
amplitudes derived from these same residual-over-radius ratios, and its regular moons
as smooth ellipsoids, so the ``max_phase_irregularity_factor`` term is fitted on every
blob row, with the regular moons' factors sitting near zero.  The sim-anchored confidence coefficients and this table form
one system: a developer who revises a residual here should re-run that calibration
(see ``util/calibration/README.md``).

.. _config-body-albedo-table:

Body-albedo table: sources
--------------------------

``sky.bodies.albedo`` (``config_145_sky_body_albedo.yaml``) holds one published albedo for
each body that the simulator draws by name. The navigator's body model reads the same rows
when ``sky.bodies.use_albedo`` is true. It scales a body by the geometric albedo of its row.
That is the published value for a geometric albedo, and the value derived by the photometric
law (see :ref:`sim-photometric-laws`) for a normal albedo. A body without a row is not
scaled. Each row is a
:class:`~spindoctor.config.sections_models.BodyAlbedoEntry` with the quantity, the
published value, the band, the wavelength when the source states one, the citation, and
an optional phase curve (see below).
A simulated body whose ``name`` is a row and that leaves ``normal_albedo`` out takes the
normal albedo derived from the row (see :ref:`sim-photometric-laws`). The values are read
from the documents below and are never typed from memory. A body without a row stays
white.

The rows and their sources are as follows. Every value is a geometric albedo.

- **Saturn**, 0.499 in V (0.549 um): Mallama, Krobusek, and Pavlov (2017, Icarus),
  Table 7, with the wavelength from their Table 1. The row also carries a Minnaert curve
  measured on Cassini frames (see below), which a simulated Saturn disc takes.
- **Jupiter** 0.538, **Uranus** 0.488, and **Neptune** 0.442, in V (0.549 um): Mallama,
  Krobusek, and Pavlov (2017, Icarus), Table 7, with the wavelength from their Table 1.
  Each row also carries measured Minnaert curves (see :ref:`below
  <config-body-jupiter-curves>`), and a simulated disc of the planet takes one of them.
- **Mimas** 0.96, **Enceladus** 1.38, **Tethys** 1.23, **Dione** 1.00, and **Rhea** 0.95:
  Verbiscer, French, Showalter, and Helfenstein (2007, Science 315, 815), measured with
  the Hubble Space Telescope at true opposition. That paper is the primary source and was
  not read. The values were read from Filacchione et al. (2022, Icarus, section 4), which
  quotes them to two decimals. The text read does not give the band.
- **Pallene**, 0.47 at 611 nm: Thomas et al. (2013, Icarus 226, 999), Table 5, from the
  phase curves of Hedman et al. (2010).
- **Phoebe**, 0.0856 in V: Miller et al. (2011, Icarus 212, 819), read from the abstract.
- **Io** 0.621452, **Europa** 0.660793, **Ganymede** 0.428328, and **Callisto**
  0.182535, in the Cassini ISS CL1/GRN filters at 568 nm: Mayorga, Charbonneau, and
  Thorngren (2020), Table 5, where each value is the constant term of the fitted phase
  curve, the geometric albedo at zero phase.

Hyperion's row takes the geometric albedo 0.44 of Verbiscer et al. (2018), as a secondary
source quotes it. The primary source was not read. Three published values disagree. The row is replaced
when a primary source is read. Janus's row takes the geometric albedo 0.71 that a secondary
source cites from Verbiscer et al. (2007), with the band not stated. Its primary source was not
read either, and the row is replaced when one is read. Janus's row also carries the phase curve
of Mimas, the nearest of the five midsize moons in orbit, with every coefficient multiplied by
0.71 / 0.96, the ratio of the two geometric albedos. The curve stands in for a Janus curve until
the primary source of one is read. Hyperion's row carries the phase
curve of Rhea, the nearest of the five midsize moons in orbit, with every coefficient multiplied
by 0.44 / 0.95, as a stand-in until the primary source of a Hyperion curve is read.

Epimetheus's row takes the geometric albedo 0.73 of Verbiscer et al. (2007), read in
Ciarniello et al. (2024, Space Science Reviews 220, 72, section 6.1), which quotes it. The
primary source was not read, and the band is not stated in the text read. The rows of Pan
(0.86), Atlas (0.82), and Prometheus (1.05) take the geometric albedos of Verbiscer et al.
(2018, page 325), and Calypso's row (1.34) takes the value of Verbiscer et al. (2007) from
its supporting table S1. Each was read as the infobox of the moon's Wikipedia page quotes
it. No primary source was read, no band is stated, and a row is replaced when its
primary source is read. Each of the five rows carries one normal albedo at every phase,
because no phase curve was read for these moons. Ciarniello et al. (2024), Table 2, gives
whole-disk albedos of Pan, Atlas, Prometheus, Epimetheus, and Calypso at 10 degrees of phase
in the Cassini ISS CL1/CL2 filters at 610 nm. That quantity is not a geometric albedo or a
normal albedo, so the table does not use it.

Callirrhoe's row, 0.052 visible geometric albedo, is read in its primary source: Grav et al.
(2015, ApJ 809, 3), Table 3 and section 4.9, from a thermal fit of NEOWISE photometry. It is
a moon of Jupiter.

Two bodies have no row. Titan keeps its haze model, since the simulator draws the haze and
not a surface. Iapetus is drawn white unless a scene states ``normal_albedo``. Its leading
hemisphere is about a tenth as bright as its trailing one, and the sources read give that
ratio but no geometric or normal albedo for either hemisphere. The table holds one value per
body, and the ``albedo_texture`` key draws a noise field with spots, so it cannot carry a
published albedo map. A scene that gives a generic name to a moon, such as a body called
``FAR`` or ``RUGGED``, is white as well, unless its comment identifies the moon and the scene
states that moon's derived value.

A row that carries no curve is a published number at one wavelength and one geometry. A
scene that renders such a body at another phase angle follows the law. The opposition surge
of a scene is normalized to 1 at zero phase. The geometric albedo is therefore reproduced
only at zero phase.

**Minnaert curves.** A row may carry a ``minnaert_curves`` list, in place of a phase
curve. A row carries one or the other. The list has one
:class:`~spindoctor.config.sections_models.AlbedoMinnaertCurve` for each passband. A curve's
keys are the Minnaert exponent ``minnaert_k``, a list of phase bins, the smallest and largest
phase the frames measured, the band, the effective wavelength ``wavelength_nm`` of the
passband the frames were taken in, the ``cameras`` the frames come from, the citation,
``default``, and ``methane_band``. A curve sets ``methane_band`` when its frames were taken
through a filter that passes a methane absorption band. Each bin holds its phase range, the
coefficient ``K`` (the disc's I/F at normal incidence and emission, the law's coefficient),
and the number of frames behind it. A load refuses a list with no curve, a curve with no
bin, a bin whose lower edge is not below its upper edge, bins that overlap, a measured range
that does not lie in the first and last bins, two curves of one wavelength, a list in which
the number of curves that set ``default`` is not one, and a default curve that sets
``methane_band``.

A scene through a methane-band filter takes a methane-band curve, and a scene through any
other filter takes a continuum curve. Of those, the scene takes the curve whose
``wavelength_nm`` is nearest the effective wavelength of its camera and filter. A scene
whose camera or filter has no effective wavelength takes the default curve (see the
:ref:`simulator guide <sim-minnaert-curves>`). The ``cameras`` key records provenance and
does not choose the curve.

A curve gives its own bins' values inside its measured range. Outside that range it
follows the body's phase shape, scaled to the curve's value at the nearer end of the range,
so the coefficient is continuous there. The phase shape is built from the body's curves of
one kind, continuum or methane band, when a scene first reads it. The table stores only
the curves. The shape is a chain of the curves:

1. The chain starts as the curve with the widest measured range.
2. The remaining curve whose measured range overlaps the chain's most joins it next. It is
   scaled so that its mean over the overlap equals the chain's.
3. The chain's value at a phase is the median of the scaled curves measured at that phase.
4. Steps 2 and 3 repeat until no remaining curve overlaps the chain. A curve that never
   overlaps the chain stays out of it. Outside its measured range, such a curve follows the
   shape.

The shape covers the phases from the smallest to the largest measured phase of its chained
curves. Beyond that range the shape holds its end value. Each curve keeps its own exponent.

Saturn's CL1+GRN curve is the disc photometry measured in issue 1672 on Cassini ISS frames
of the planet through CL1 and GRN (568 nm), 67 frames from both cameras at phases of 3.6 to 160.4
degrees. The first 45 frames, 5 for each bin to 135 degrees, are wide-angle frames of the
whole disc. The other 22 are narrow-angle and wide-angle frames of a lit crescent, chosen
from the geometry summary tables for a phase of at least 118 degrees and pixels lit under 85
degrees of incidence. Each frame's calibrated I/F is fitted with the Minnaert law at
``k = 0.85``, which gives one ``K`` per frame, and a bin's ``K`` is the median of its frames.
The fit leaves out pixels with the rings in front, the ring shadow, moons and moon shadows,
saturated pixels, and a margin at the limb, and keeps pixels with incidence under 85 degrees
and emission under 88 degrees. The frame set per bin is:

.. list-table::
   :widths: 30 20 20 30
   :header-rows: 1

   * - Phase bin (degrees)
     - ``K``
     - Frames
     - Cameras
   * - 0 to 15
     - 0.605
     - 5
     - wide angle
   * - 15 to 30
     - 0.549
     - 5
     - wide angle
   * - 30 to 45
     - 0.500
     - 5
     - wide angle
   * - 45 to 60
     - 0.486
     - 5
     - wide angle
   * - 60 to 75
     - 0.470
     - 5
     - wide angle
   * - 75 to 90
     - 0.475
     - 5
     - wide angle
   * - 90 to 105
     - 0.498
     - 5
     - wide angle
   * - 105 to 120
     - 0.546
     - 5
     - wide angle
   * - 120 to 135
     - 0.630
     - 5
     - wide angle
   * - 135 to 142.5
     - 0.880
     - 3
     - narrow angle
   * - 142.5 to 147.5
     - 1.144
     - 5
     - both
   * - 147.5 to 152.5
     - 1.372
     - 4
     - narrow angle
   * - 152.5 to 157.5
     - 2.413
     - 5
     - both
   * - 157.5 to 162.5
     - 2.438
     - 5
     - narrow angle

The coefficient rises steeply above 135 degrees, where the frames show a crescent. Each frame
of the bins above 135 degrees shows part of the disc, and its fit extrapolates the law to
normal incidence from the lit pixels, so the coefficient there describes the crescent's
geometry. Two frames of the 120 to 135 degree bin show about a fifth of the disc, and one
frame of the 0 to 15 degree bin has 70 percent of its disc saturated. The measured range is
3.6 to 160.4 degrees. The summary tables list no frame above 163.7 degrees with a pixel lit
under 85 degrees of incidence, and the frames from 161 to 163.7 degrees gave no measurement,
because their crescent is too thin, saturates, or lost its limb fit.

.. _config-body-jupiter-curves:

.. Issue 1680 measured these curves, as issues 1672 and 1679 measured Saturn's.

**Jupiter, Uranus, and Neptune curves.** The three rows carry Minnaert curves measured on
Voyager ISS frames. The frames of each filter are measured, and a filter gives a curve
when its frames meet the limits below. Jupiter's row carries one more curve, measured by
the same method on New Horizons LORRI frames. It also carries six curves measured on
Cassini ISS frames of the 2000 flyby, one for each camera and filter combination that
gives a curve. Each instrument chapter gives the calibration, the frames, and the
wavelength of its curves: :ref:`Voyager ISS <vgiss-giant-planet-photometry>`, :ref:`New
Horizons LORRI <nhlorri-jupiter-curve>`, and :ref:`Cassini ISS <coiss-jupiter-frames>`.

The frames are chosen from the geometry summary tables by the rules of Saturn's curves.
The phase bins are the same, and a phase bin takes at most 5 frames. A pooled bin (below)
holds the frames of all the bins pooled into it. The frames of a bin are preferably at
least 10 minutes apart in exposure start. Frames are picked in turn, and a frame within 10
minutes of an earlier pick is passed over. A bin left short is filled with the frames
passed over. The limits and masks are also Saturn's:

- a limb margin of at most 15 px (the width inside the limb left out of the fit);
- at least 1,500 sampled pixels (every third pixel in each direction) kept after the fit's
  clipping;
- a Minnaert fit residual of at most 0.25 in ln I/F;
- saturated pixels masked;
- pixels masked where the image, moved by the limb shift, is interpolated from a missing
  pixel;
- the planet's configured satellites and their shadows masked.

A frame is left out when the mask of a moon that could cover or shadow its disc cannot be
calculated. A frame is also left out when its limb fit cannot resolve both coordinates of
the shift. A limb that crosses the frame in a nearly straight arc fixes the shift across
the arc and not along it. The limb fit leaves the missing pixels out of the brightness
profiles read across the limb, since a missing pixel would read as the limb's drop in
brightness. It reads only the part of the limb that is lit in the backplane, because on
the night side the steepest drop in brightness going outward is the terminator. Each
profile compares a level inside the limb with one outside it. Where the lit crescent is
narrower than the depth at which the fit reads the inside level, the inside level is the
brightest point between the limb and that depth.

A curve holds the longest run of consecutive bins that each have 3 or more usable frames.
Its measured range is from the smallest to the largest phase of the frames in that run.
The albedo table gives each measured range to 0.01 degree, with the smallest phase rounded
down and the largest rounded up, so every frame of the curve lies inside it. The table
below rounds the frames' phases to 0.1 degree. A run whose frames span less than 15
degrees of phase (the width of a bin below 135 degrees) is pooled into a single bin. The
edges of that bin are the smallest and largest phase of its frames, rounded outward to 0.1
degree, and the curve is a constant. A scene takes the curve of its filter's kind
(continuum or methane band) nearest the effective wavelength of its filter, given in each
camera's instrument chapter. It takes the ``GREEN`` curve, the default of each row, only
when its camera or filter has no effective wavelength. The choice reads only the kind and
the wavelength, so a scene of any camera takes the nearest curve, whichever camera measured
it. Jupiter's ``CH4_JS`` curve is its only methane-band curve. Each camera's instrument
chapter lists the filters whose Jupiter scenes take the LORRI curve, a Cassini curve, or
the ``CH4_JS`` curve.

A frame's free exponent is the ``k`` of its Minnaert fit with ``k`` left free. Every frame
is first fitted at a starting exponent of 0.85. Each curve's exponent ``k`` is the median
free exponent of every frame measured for the curve at a phase below 120 degrees, whether
or not it lies in the curve's run. A frame counts when it meets the limits above in its
fit at 0.85, its free exponent is positive, and its free fit keeps at least 1,500 sampled
pixels. The pixels kept by the free fit must also span at least 1 in ``ln(mu0 mu)``
between the 5th and 95th percentiles. The row's source text gives the count of these
frames and the 16 to 84 percent range of their exponents. Each bin's coefficient is then
fitted at the curve's exponent ``k``. The measured curves are:

.. list-table::
   :widths: 10 14 8 20 8 14 26
   :header-rows: 1

   * - Planet
     - Filter
     - ``k``
     - Bins
     - Frames
     - Measured range (degrees)
     - Other runs measured and left out (degrees)
   * - Jupiter
     - ``BLUE`` (480 nm)
     - 1.00
     - 4, 120 to 152.5 degrees
     - 18
     - 123.1 to 149.2
     - 1.0 to 12.4 (1 bin), 48.1 to 54.1 (1 bin)
   * - Jupiter
     - ``VIOLET`` (400 nm)
     - 0.89
     - 5, 105 to 152.5 degrees
     - 22
     - 116.0 to 148.5
     - 12.4 to 54.2 (4 bins)
   * - Jupiter
     - ``GREEN`` (585 nm)
     - 0.99
     - 4, 0 to 60 degrees
     - 20
     - 12.5 to 54.3
     - 120.3 to 146.6 (3 bins)
   * - Jupiter
     - ``ORANGE`` (615 nm)
     - 1.01
     - 4, 0 to 60 degrees
     - 19
     - 12.5 to 54.0
     - 116.0 to 127.3 (2 bins), 143.4 to 146.1 (1 bin)
   * - Jupiter
     - ``CH4_JS`` (619 nm)
     - 1.00
     - 4, 0 to 60 degrees
     - 18
     - 12.5 to 52.0
     - 123.1 to 146.5 (3 bins)
   * - Jupiter
     - LORRI, no filter (607.62 nm)
     - 0.95
     - 1
     - 5
     - 9.4 to 9.8
     - none
   * - Jupiter
     - Cassini narrow-angle ``BL1+CL2`` (455.47 nm)
     - 0.99
     - 7, 45 to 142.5 degrees
     - 34
     - 53.4 to 139.1
     - 8.9 to 20.3 (2 bins)
   * - Jupiter
     - Cassini narrow-angle ``CL1+GRN`` (569.24 nm)
     - 1.09
     - 3, 105 to 142.5 degrees
     - 13
     - 119.7 to 139.0
     - 17.5 to 20.3 (1 bin), 53.4 to 53.8 (1 bin)
   * - Jupiter
     - Cassini wide-angle ``CL1+VIO`` (419.82 nm)
     - 0.99
     - 2, 60 to 90 degrees
     - 10
     - 60.8 to 77.2
     - none
   * - Jupiter
     - Cassini wide-angle ``CL1+BL1`` (462.86 nm)
     - 1.01
     - 4, 45 to 105 degrees
     - 19
     - 53.2 to 90.6
     - none
   * - Jupiter
     - Cassini wide-angle ``CL1+GRN`` (568.21 nm)
     - 1.06
     - 4, 45 to 105 degrees
     - 19
     - 53.2 to 91.1
     - none
   * - Jupiter
     - Cassini wide-angle ``CL1+RED`` (647.24 nm)
     - 1.12
     - 2, 60 to 90 degrees
     - 6
     - 60.8 to 77.2
     - none
   * - Uranus
     - ``BLUE`` (480 nm)
     - 0.77
     - 1
     - 9
     - 13.7 to 19.0
     - 145.2 (1 bin)
   * - Uranus
     - ``VIOLET`` (400 nm)
     - 0.75
     - 1
     - 5
     - 15.7 to 19.1
     - 145.2 (1 bin)
   * - Uranus
     - ``GREEN`` (585 nm)
     - 0.78
     - 1
     - 5
     - 15.4 to 19.0
     - 145.2 (1 bin), 152.8 to 157.4 (1 bin)
   * - Uranus
     - ``ORANGE`` (615 nm)
     - 0.78
     - 1
     - 9
     - 13.7 to 19.0
     - 145.2 (1 bin)
   * - Neptune
     - ``CLEAR`` (460 nm)
     - 0.75
     - 1
     - 7
     - 13.9 to 15.1
     - none
   * - Neptune
     - ``BLUE`` (480 nm)
     - 0.77
     - 1
     - 10
     - 14.0 to 15.1
     - 136.3 to 137.6 (1 bin)
   * - Neptune
     - ``VIOLET`` (400 nm)
     - 0.77
     - 1
     - 10
     - 14.1 to 15.1
     - 136.3 to 137.5 (1 bin)
   * - Neptune
     - ``GREEN`` (585 nm)
     - 0.71
     - 1
     - 10
     - 13.8 to 15.0
     - 136.3 to 137.5 (1 bin)
   * - Neptune
     - ``ORANGE`` (615 nm)
     - 0.66
     - 1
     - 10
     - 13.9 to 15.3
     - 136.3 to 137.5 (1 bin)

These notes apply to the curves. A scene at a phase outside its curve's measured range
takes the value of the body's phase shape, scaled to the curve's value at the nearer end
of that range. When the phase is also outside the shape's range, the coefficient holds its
value at the shape's nearer end, and the scene issues the phase warning of the
:ref:`simulator guide <sim-minnaert-curves>`. Jupiter's continuum shape covers 12.47 to
149.22 degrees. The LORRI curve's measured range, 9.40 to 9.84 degrees, does not overlap
any other curve's, so that curve stays out of the chain. Each Uranus and Neptune curve is
a single bin, so each of those planets has a flat shape, and its curves are constants at
every phase. Saturn's continuum shape covers 3.6 to 160.4 degrees, the range of its
CL1+GRN curve. Filters within 25 nm of each other can take curves whose values disagree by
more than 20 percent where the measured curves disagree. The :ref:`simulator report
<sim-report-known-gaps>` lists these filters.

- A frame's phase is the mean over the pixels kept by its fit. It can differ from the
  summary table's phase at the planet's center, and each camera's instrument chapter gives
  the difference in its frames. Frames are chosen by the table's phase but binned by their
  measured phase, so a run of bins is often shorter than the table's phases suggest.
- Jupiter's frames cover two groups of phases. The ``GREEN``, ``ORANGE``, and ``CH4_JS``
  runs of 12 to 54 degrees are the longest, so those curves hold them. Their high-phase
  runs (116 to 147 degrees) are left out. The ``VIOLET`` run of 116 to 148.5 degrees (5
  bins) is longer than its run of 12 to 54 degrees (4 bins), so the ``VIOLET`` curve holds
  the high-phase run. The ``BLUE`` curve holds only the high-phase run, 123.1 to 149.2
  degrees in 4 bins. The ``BLUE`` frames below 120 degrees leave runs of one bin (1.0 to
  12.4 and 48.1 to 54.1 degrees).
- Jupiter has no Voyager ``CLEAR`` curve, because no ``CLEAR`` frame below 120 degrees
  gives a free exponent. The :ref:`Voyager ISS chapter <vgiss-giant-planet-photometry>`
  gives the limits failed by these frames and by Jupiter's ``BLUE`` frames below 120
  degrees.
- Jupiter's LORRI curve is a single bin of 5 frames at 9.4 to 9.8 degrees, and so is a
  constant. The LORRI crescent frames measured near 151 and 158 degrees do not fill a bin
  with 3 frames that meet the limits. The :ref:`LORRI chapter <nhlorri-jupiter-curve>`
  gives the limits failed by these frames.
- Uranus has no Voyager ``CLEAR`` curve, because no phase bin holds 3 ``CLEAR`` frames
  that meet the frame limits. The :ref:`Voyager ISS chapter
  <vgiss-giant-planet-photometry>` gives the limits failed by these frames.
- Uranus's curves of the other filters lie within 13.7 to 19.1 degrees, the phases of the
  approach. That span is under 15 degrees, so each of those curves is a single bin of the
  filter's 5 to 9 frames, and so is a constant. The frames near 145 degrees (the
  departure) form runs of one bin, and so do the ``GREEN`` frames at 152.8 to 157.4
  degrees. The curves leave these runs out.
- Neptune's frames lie within 13.8 to 15.3 degrees of phase and near 137 degrees. The
  curve of each of Neptune's five filters (``CLEAR``, ``BLUE``, ``VIOLET``, ``GREEN``, and
  ``ORANGE``) is a single bin between 13.8 and 15.3 degrees, with the filter's 7 to 10
  frames in it, and so is a constant. For four of the filters, the frames near 137 degrees
  form a second run of one bin, and the curves leave it out.
- Jupiter's Cassini curves cover 53.2 to 139.1 degrees of phase. The narrow-angle
  ``BL1+CL2`` curve is the longest, 53.4 to 139.1 degrees in 7 bins. The narrow-angle
  ``CL1+GRN`` curve holds only its high-phase run, 119.7 to 139.0 degrees. The wide-angle
  curves end at 91.1 degrees or below, and the ``CL1+VIO`` and ``CL1+RED`` curves cover
  only 60.8 to 77.2 degrees. Three Cassini groups have no curve, because no frame of
  theirs below 120 degrees gives a free exponent: the narrow-angle ``RED+CL2``, the
  narrow-angle ``CL1+CL2``, and the wide-angle ``CL1+CL2``. The :ref:`Cassini ISS chapter
  <coiss-jupiter-frames>` gives the limit failed by each of their frames.
- The coefficients at high phase (above 135 degrees) describe a crescent, as Saturn's do.

No curve is measured on Galileo SSI frames of Jupiter. The :ref:`Galileo SSI chapter
<gossi-jupiter-curve>` gives the reason.

The record ``util/sim_realism/realism_results/planet_curves.json`` holds one entry for
each planet and filter measured. An entry lists the frames attempted and the frames
measured. For a curve, it gives the exponent, the bins, and the frames of each bin, from
which the table's rows can be rebuilt. For a group without a curve, it gives the reason,
the median free exponent of its frames, and the limit failed by each frame at that
exponent. An entry is keyed by planet and filter: the Voyager ISS filter, ``PANCHROMATIC``
for LORRI, or the Cassini ISS camera and combination, such as ``ISSNA CL1+GRN``. When no
frame of a group gives a free exponent, its entry gives the limit failed by each frame at
the starting exponent of 0.85.

**Phase curves.** A row may carry a ``phase_curve`` block, a
:class:`~spindoctor.config.sections_models.AlbedoPhaseCurve`. Its keys are the form, the
coefficients ``a0``, ``a1``, and ``a2`` with the source's uncertainty of each, the band, the
wavelength, the smallest and largest phase the fit covers, and the citation. The one form,
``quadratic_akimov``, is that of Filacchione et al. (2022, Icarus, section 4, equations 3
to 8): a pixel's I/F is the Akimov disk function times ``a0 + a1 g + a2 g**2``, with the
phase ``g`` in degrees. A load refuses a form that is not known, a key left out, a
range whose smallest phase is not below its largest, and a polynomial that is not above 0
everywhere in the range, with the file and the path in the message. The navigator does not read the block.

Mimas, Enceladus, Tethys, Dione, and Rhea carry the curve from Tables .2 to .6 of
Filacchione et al. (2022), the 549 nm row of each, measured by the VIMS visible channel.
The paper fits phases from 10 to 120 degrees and does not model the opposition surge. The
text of its section 4 gives the Mimas albedo at 549 nm as 0.63. Its Table .2 gives
0.649537. The block carries the table's coefficients. The paper's per-pixel fit is not
disc-integrated: the simulator forms the disc's mean I/F from the curve (see
:ref:`the simulator guide <sim-phase-curves>`).

Anti-hallucination procedure
----------------------------

AI agents drafting body-shape entries:

1. **Cite only documents fetched in-session.**  Every citation must be
   traceable to a ``WebFetch`` / ``WebSearch`` lookup performed in the same
   session, or to an ``oops``-package data file read directly. No citing
   from training-data memory.  A citation made from a search-result
   *summary* (rather than the fetched document itself) is permitted only
   when its ``_sources`` entry says so explicitly and flags the value for
   reviewer spot-check, as the Io and Ganymede residual entries do.
2. If a value cannot be sourced from a fetched document, leave the key out
   of the entry and write
   ``'PLACEHOLDER — no source found, calibration pending'`` as its
   ``_sources`` entry. The body's built-in profile takes the place of a value
   that is left out, and a body without a built-in profile uses the generic one.
3. DOIs and paper titles must verify against a real
   ``https://doi.org/<DOI>`` lookup; agents do not invent identifiers.
4. Any draft PR that lists a citation an AI agent invented (caught in human
   review) is reverted in full and re-drafted by a different process.

Human review
------------

Every PR touching ``config_140_sky_body_shape.yaml`` requires a reviewer to
spot-check **at least 5 randomly-selected citations** by opening the cited
document and verifying the value appears at the cited location. PRs are
merged only after the reviewer marks the PR with the
``cited-values-spot-checked`` label.

Validation tests
----------------

``tests/spindoctor/config_files/test_body_shape_citations.py`` enforces:

- Every body declares a ``_sources`` mapping.
- Every required numeric / list field on a body has a corresponding
  ``_sources`` entry that is a non-empty string.
- No ``_sources`` value contains the substrings ``TODO`` / ``FIXME`` /
  ``XXX`` (case-insensitive).
- ``PLACEHOLDER`` is allowed only for a field the entry leaves out.
- The packaged table parses into its type, with an entry for every body in the
  file.

The same validation pattern extends to per-camera ``noise`` /
``mag_offset`` blocks in ``config_2NN_instruments_*.yaml`` and to any new entries
added to ``config_17N_sky_rings_*.yaml``. Existing ring-catalog values are
grandfathered (they were curated by orbit-fitting astronomers and the
catalogs document their pedigree in the file header) — only *new*
additions need explicit ``_sources`` entries.

Adding a new tunable
====================

When a new YAML knob is added:

1. Pick the file whose section it belongs to (e.g. a new ``bodies`` key goes
   in ``config_130_sky_bodies.yaml``). If no existing file fits, allocate a new
   numeric prefix per the layout table above.
2. Declare the key as a field of the type its section parses into: the section types
   in ``config/sections*.py``, the logging types in ``config/logging_keys.py``, or a
   technique's own tuning type in ``nav_technique``. The loader parses the whole
   configuration, so a key the type lacks is refused at load as unknown. A new section also needs its own type, a field of its
   group's type in ``config/sections.py``.
3. Add the key with a sensible default and a one-line YAML comment that
   identifies the consumer.
4. Document the key on the consumer's dev-guide page (for example,
   :doc:`dev_guide_navigation_models_body` lists every key under
   ``bodies``). The page lists name, type, default, units, and consumer.
5. If the key represents static data (a measured constant rather than a
   knob), add the ``_sources`` entry per the citation discipline above.
6. Add or extend a unit test under ``tests/spindoctor/config_files/`` that asserts
   the loader exposes the key with the expected default.
