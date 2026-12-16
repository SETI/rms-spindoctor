=============
Configuration
=============

Every SpinDoctor program reads the same body of settings. They control where files are
read and written, which models and techniques navigation uses, how hard each technique
works, how much a result must prove before it is accepted, and how much the programs write
to their logs. The settings are YAML, and you change them without touching any source
code.

This chapter is the full account of that system: where settings come from, which source
wins when two disagree, and which of them have command-line equivalents. The
:doc:`/quick_start` shows the short version.

Where settings come from
========================

SpinDoctor ships with a complete set of built-in defaults, so it works out of the box with
no configuration on your part. You customize behavior by supplying your own settings on
top of those defaults, and you only ever write down the settings you want to change.
Everything else falls through.

Settings are resolved in this order, each step overriding the ones above it. An
environment variable is not one of these steps; it is a fallback, described after them:

1. **Built-in defaults.** A stack of configuration files ships inside SpinDoctor and gives
   every setting a value. You cannot edit these: they live inside the installed package,
   and a change to them would be undone by the next upgrade.

2. **Exactly one of the following**, loaded on top of the built-in defaults:

   * **Files named with** ``--config-file``. One or more files, loaded in the order given.
     Each overrides the built-in defaults and, for any setting they both name, any file
     given before it.

   * **Your own default file.** Only when no ``--config-file`` is given, a file named
     ``nav_default_config.yaml`` in the current working directory is loaded if it exists.
     This is where personal defaults belong.

   Note that these two are alternatives, not layers. Passing ``--config-file`` replaces
   ``nav_default_config.yaml`` rather than adding to it. To keep your personal defaults in
   such a run, name that file explicitly as the first ``--config-file`` argument.

3. **Command-line options.** A number of options set one configuration value directly, and
   take precedence over every file. They are listed under `Options that override
   configuration`_ below.

Some settings also have an environment variable. It is a fallback rather than a layer: it
supplies the value only when neither the command line nor any configuration file sets it.
Exporting one has no effect on a setting that a configuration file already sets. Each
variable is listed below with the option it belongs to.

The built-in defaults are in ``src/spindoctor/config_files/`` of the installed package,
loaded in filename order; that is where a developer reading the source finds them, and
:doc:`/dev_guide/dev_guide_config_and_static_data` describes what each one holds.

How a configuration file is written
===================================

A configuration file is YAML, organized into five top-level groups. Each group holds
the sections for one kind of setting, and each section holds the settings for one part
of the system:

.. code-block:: yaml

   deployment:
     environment:
       nav_results_root: /path/to/results
       pds3_holdings_root: /path/to/pds3
       results_index_db: sqlite:////path/to/results/index.sqlite3
     logging:
       models:
         stars: DEBUG
         rings: DEBUG

   navigation:
     techniques:
       correlation_fft_upsample_factor: 128

   sky:
     bodies:
       min_bounding_box_area: 9
       oversample_maximum: 2

A section always goes under its group. A section written at the top level of a file,
such as ``environment:`` with no ``deployment:`` above it, is refused as a setting
SpinDoctor does not know.

The groups and their sections are:

``deployment``
    How this installation runs. Nothing here changes a navigation answer.

    ``environment``
        Where a deployment keeps its files: the holdings root that images are read from,
        the roots that navigation results, backplanes, and PDS4 bundles are written to,
        the log root, and the results index.

    ``logging``
        How much each program writes to its logs, and which components it writes about.
        See :doc:`/user_guide/user_guide_logging`.

    ``results_tree``
        How many requests a pass over a navigation results tree makes at once. Worth
        tuning for a results root on cloud storage, and best left alone for a local one.

    ``truetype_font_dir``
        A setting of the group itself: the directory of TrueType fonts that labels on
        summary images are drawn in.

``sky``
    What SpinDoctor knows about the bodies, rings, and stars in an image.

    ``planets``, ``satellites``
        Which planets and moons SpinDoctor knows about, and how each is grouped. Change
        these to add a moon that is not modeled, or to leave one out.

    ``stars``, ``bodies``, ``rings``, ``titan``
        What goes into the model of each kind of subject, and how the matching treats it:
        which star catalogs are consulted and in what order, how small a moon may be and
        still be measured, where the ring radii come from, and how thick the atmosphere
        of a hazy body is taken to be.

    ``bodies.shape``
        The dimensions, surface roughness, and brightness assumed for each body, which is
        what decides how closely a modeled limb can be expected to match the real one.

``instruments``
    Per-instrument settings, one section for each camera: ``cassini_iss``,
    ``voyager_iss``, ``galileo_ssi``, and ``newhorizons_lorri``.
    :doc:`/user_guide/instruments/instruments` describes each instrument and what is
    particular to it. The ``sim`` section is the camera the image simulator pretends to
    be, and the noise and defects it renders; see
    :doc:`/user_guide/user_guide_simulated_images`.

``navigation``
    How an image is matched against its model.

    ``techniques``
        Per-technique settings: how much work each technique does, and how it turns what
        it measured into a confidence. Each technique has its own block, under the same
        key the ``logging`` section uses for it: ``body_blob``, ``body_disc_correlate``,
        ``body_limb``, ``body_terminator``, ``ring_annulus``, ``ring_edge``,
        ``star_field_from_catalog``, ``star_refine``, ``star_unique_match``, and
        ``titan_haze``. Beside the blocks, ``correlation_fft_upsample_factor`` sets how
        finely the image correlation is upsampled, which sets how small a fraction of a
        pixel it can resolve.

    ``feature_emission``
        For each planet, how coarse the image must be, or how narrow a ring edge, before
        its rings are matched as one band rather than edge by edge.

    ``orchestrator``
        How the per-technique answers are combined into the one offset reported for the
        image, and how good that answer must be to be accepted at all. The acceptance
        thresholds live here; see `Acceptance thresholds`_ below.

``products``
    What is made from the navigation results.

    ``backplanes``, ``pds4``
        Which backplanes are computed, and how a PDS4 bundle is assembled.

When two configuration files give the same setting different values, the file loaded
last wins.
Sections merge setting by setting, so a file that sets one value in a section leaves the
rest of that section at its default. A list is the exception: a file that sets a list
replaces the whole list.

A setting you do not want to change is left out of your file. A setting written with no
value, or as ``null``, is refused when the file is read, and the message gives the file
and the setting. Your file cannot unset a default. It can only give it another value.

When your file is read, a setting that SpinDoctor does not know, or a value it cannot use,
such as a fraction above 1 or a star count of 0, is refused too, and the message gives the
file and the setting. A whole section that SpinDoctor does not know is refused the same
way, so a section left in ``nav_default_config.yaml`` after SpinDoctor stopped reading it
keeps the program from starting until you delete it.

In a ring catalog, each gap or ringlet needs at least one edge, and each edge needs
exactly one base orbit, the entry that gives its semi-major axis. A gap or ringlet that
has dates must start before it ends. If two of them overlap in radius and both have
dates, their dates cannot overlap.

A camera's settings follow the units its images are read in. A camera whose images are
read in raw detector counts gives its saturation level, read noise, and star brightness
in counts, and its blank and noise limits in counts too. A camera whose images are read
in I/F gives its blank and noise limits in I/F and leaves out every value in counts. A
camera setting that the camera's units do not use is refused.

Planets and moons are written in upper case, as SPICE spells them, such as ``SATURN``
or ``TITAN``. The planets in a setting kept per planet, such as ``satellites``, must be
ones listed in ``planets``. The bodies in a setting kept per body, such as
``sky.bodies.geometric_albedo`` or ``sky.bodies.shape``, and the moons listed for each planet in
``satellites`` must be in upper case. Any other planet or body is refused the same way.

A body in ``sky.bodies.shape`` may set any of its settings and leave out the rest. A setting
that a body leaves out, and every setting of a body that is not listed, takes the value
navigation assumes for that kind of body.

Writing your own default file
=============================

To set defaults for every run you make from a given directory:

1. Create a file named ``nav_default_config.yaml`` there.

2. Write down only the settings you want to change:

   .. code-block:: yaml

      deployment:
        environment:
          nav_results_root: /my/custom/results/path

      navigation:
        techniques:
          correlation_fft_upsample_factor: 256

3. Run any program without ``--config-file``. The file is found and loaded.

Choosing a file per run
=======================

``--config-file PATH`` loads a configuration file for one run. Every program accepts it;
``sd_offset`` (:doc:`/user_guide/user_guide_navigation_running`) is used for the examples
here:

.. code-block:: bash

   sd_offset coiss N1234567890 --config-file /path/to/special_config.yaml

The option is repeatable, and the files are loaded in the order given:

.. code-block:: bash

   sd_offset coiss N1234567890 \
     --config-file base_overrides.yaml \
     --config-file run_specific.yaml

Because ``--config-file`` replaces ``nav_default_config.yaml`` rather than adding to it,
you keep your personal defaults for such a run by giving that file first:

.. code-block:: bash

   sd_offset coiss N1234567890 \
     --config-file nav_default_config.yaml \
     --config-file run_specific.yaml

Options that override configuration
===================================

These command-line options each set one configuration value, and take precedence over
every configuration file.

Environment options
-------------------

``--pds3-holdings-root PATH``
    The root directory or URL of the PDS3 holdings that images are read from. Overrides
    the ``PDS3_HOLDINGS_DIR`` environment variable and the
    ``deployment.environment.pds3_holdings_root`` setting. The dataset offers this option rather than
    the program, so it appears among a program's image-selection options, and only when
    the dataset named on the command line reads a PDS3 holdings tree at all.

``--nav-results-root PATH``
    The root directory or URL that navigation results are written to. Overrides the
    ``NAV_RESULTS_ROOT`` environment variable and the ``deployment.environment.nav_results_root``
    setting.

``--results-index-db URL``
    The results index, a database with one row per navigated image that a separate step
    builds from the navigation results tree. Give a ``sqlite:`` URL for a local file, or a
    ``postgresql+psycopg:`` URL for a server. Overrides the ``NAV_RESULTS_INDEX_DB``
    environment variable and the ``deployment.environment.results_index_db`` setting.

    No results index is the default for every program that offers this option, and the
    literal value ``none`` says so explicitly, overriding a URL set anywhere else. A value
    that is empty or nothing but spaces is neither a URL nor ``none``, and is refused
    where it is written. Only a program that offers this option reads a results index at
    all: setting ``deployment.environment.results_index_db`` or ``NAV_RESULTS_INDEX_DB`` does not
    give a results index to a program that does not offer ``--results-index-db``. See
    :doc:`/user_guide/user_guide_results_index`.

Navigation options
------------------

``--nav-models LIST``
    Which models to build, as a comma-separated list of names or patterns. A model is
    named ``stars``, ``body:NAME``, ``rings:PLANET``, or ``titan:NAME``, and shell-glob
    wildcards are allowed. Writing a bare prefix selects every model under it, so
    ``rings`` means the same as ``rings:*``.
    :doc:`user_guide_navigation_models` lists the names in full. Overrides any model
    selection from a configuration file.

``--nav-techniques LIST``
    Which techniques to run, as a comma-separated list of glob patterns matched against
    the technique names: ``BodyBlobNav``, ``BodyDiscCorrelateNav``, ``BodyLimbNav``,
    ``BodyTerminatorNav``, ``RingAnnulusNav``, ``RingEdgeNav``,
    ``StarFieldFromCatalogNav``, ``StarRefineNav``, ``StarUniqueMatchNav``, and
    ``TitanHazeNav``. Wildcards are allowed, so ``Star*`` selects the three star
    techniques, and a leading ``!`` excludes what it matches, so ``!Ring*`` runs
    everything except the ring techniques. Overrides any technique selection from a
    configuration file.

    Interactive manual navigation is not selected here. It is invoked with the separate
    ``--manual`` flag, which opens the manual-navigation dialog instead of running the
    autonomous pipeline.

:doc:`/user_guide/user_guide_navigation_models` describes the models and techniques
themselves.

Logging options
---------------

Logging is set by the ``logging`` section and by command-line options that override it.
The options are ``--log-root``, ``--log-level`` (bare for both kinds of log, or
``MODULE=LEVEL`` for one component, repeatable), ``--log-level-main``,
``--log-level-image``, and the four switches ``--log-main-to-console``,
``--log-main-to-file``, ``--log-image-to-console``, and ``--log-image-to-file``, each of
which also has a ``--no-`` form.

``--log-main-to-file`` and ``--log-image-to-file`` are the two with no configuration
equivalent. All the rest correspond to a key in the ``logging`` section.

:doc:`/user_guide/user_guide_logging` is the full account: the levels, the component
names, the keys of the ``logging`` section, and which setting wins when two of them set
the same component.

In the ``logging`` section, a component or program that SpinDoctor does not know, or a
level that is not one of the six, is refused.

Acceptance thresholds
=====================

Navigation reports a **confidence** with every answer: a number between 0 and 1 saying how
much the evidence in that frame supports the offset it found. A frame with a dozen matched
stars earns a high confidence. A frame with one faint blur at the edge earns a low one. An
answer whose confidence is too low is not reported as a success at all; the frame is
refused and the reason is recorded.

Two settings in the ``orchestrator`` section decide that:

``navigation.orchestrator.ensemble.min_confidence``
    The lowest confidence an answer may have and still be accepted. Below it the frame is
    refused.

``navigation.orchestrator.ensemble.tier_thresholds``
    The boundaries of the three tiers you can set thresholds for -- high, medium, and low.
    Two further ranks, conflicted and failed, are outcomes rather than thresholds, so they
    have no entry here; :doc:`user_guide_navigation_models` describes all five. Each tier
    sets the confidence an answer must reach. The high and medium tiers also set the
    largest pointing uncertainty, in pixels, that an answer may have, and an answer must
    satisfy both to earn one of them. The low tier sets no maximum uncertainty.

Lowering these makes more frames report an answer and makes those answers less
trustworthy, so change them only when you know why the evidence in your frames is weaker
than the defaults assume. The confidence and the tier that navigation settled on for each
image are recorded in that image's metadata document; see
:doc:`/user_guide/user_guide_metadata`.

Spell each technique block's key as the ``techniques`` entry above gives it.

What a run records about its own configuration
==============================================

Each navigation result records a digest of the configuration that produced it, so two
results can be told apart when they were navigated under different settings. Two results
that differ only in their ``logging``, ``environment``, or ``results_tree`` settings
compare as identical.

Worked example
==============

Suppose the built-in defaults set
``navigation.techniques.correlation_fft_upsample_factor`` to ``128``,
your ``nav_default_config.yaml`` sets it to ``256``, and ``custom.yaml`` sets it to
``512``.

1. ``sd_offset`` run without ``--config-file`` loads ``nav_default_config.yaml``, so the
   value is ``256``.

2. ``sd_offset --config-file custom.yaml`` does not load ``nav_default_config.yaml`` at
   all, so the value is ``512`` -- and every other setting in ``nav_default_config.yaml``
   reverts to its built-in default too.

3. ``sd_offset --config-file nav_default_config.yaml --config-file custom.yaml`` loads
   both, in that order, so the value is ``512`` while the rest of your personal defaults
   still apply.

Adding ``--nav-models stars,rings`` to any of the three selects those two models
regardless of what the configuration files say, because a command-line override outranks
them all.
