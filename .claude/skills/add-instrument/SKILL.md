---
name: add-instrument
description: Steps for adding a new instrument or dataset to SpinDoctor (obs subclass, DataSet subclass, instrument config, SPICE frame identity, simulator entry, chapters). Use when adding or wiring up a mission, camera, or holdings layout.
---

# Adding a new instrument / dataset

The developer guide's "Adding a new instrument" and "Adding a new dataset" sections
(`docs/dev_guide/dev_guide_extending.rst`) give the same steps with code. An
instrument is registered under one lower-case name (`coiss`, `gossi`, `nhlorri`,
`sim`, `vgiss`), written `<inst>` below, and every registry below uses that name.

1. Subclass `ObsSnapshotInst` in a module of its own in `src/spindoctor/obs/`, such as
   `obs_inst_voyager_iss.py`, and register the class under the instrument's name
   in `_INST_NAME_TO_OBS_CLASS_MAPPING` in `src/spindoctor/obs/__init__.py`.
   `ObsInst`, a base class of `ObsSnapshotInst`, declares these abstract, so the
   class cannot be instantiated without them:
   - `camera`: a property returning the camera's name: `NAC` or `WAC` for a
     multi-camera instrument, and the one camera's name (`SSI`, `LORRI`) otherwise.
     `get_public_metadata` reads it rather than repeating a literal.
   - `from_file(path, *, config, extfov_margin_vu, label, **_kwargs)`: a static
     method that reads the image through the mission's `host_*` package.
   - `star_min_usable_vmag`, `star_max_usable_vmag`, and `get_public_metadata`.

   A host that reads a label also needs `label_files`, which lists the files that
   may hold an image's label, in the order they are tried. `host_file` reads them
   in that order.
2. Subclass `DataSet` (or, for PDS3 holdings, `DataSetPDS3`) in
   `src/spindoctor/dataset/`, and register the class in both
   `_DATASET_NAME_TO_CLASS_MAPPING` and `_DATASET_NAME_TO_INST_NAME_MAPPING` in
   `src/spindoctor/dataset/__init__.py`; an assertion fails the import if the two
   disagree. A `DataSetPDS3` subclass inherits `add_selection_arguments`,
   `yield_image_files_from_arguments`, `yield_image_files_index`, and
   `supported_grouping`. It states the holdings layout instead: `_INDEX_COLUMNS`,
   `_VOLUMES_DIR_NAME`, the volume names, and
   `_get_label_filespec_from_index`,
   `_get_image_filespec_from_label_filespec`,
   `_get_img_name_from_label_filespec`, `_img_name_valid`, `_extract_img_number`,
   `_volset_and_volume`, `_volume_to_index`, and `_results_path_stub`. For PDS3,
   also declare `_INDEX_CAMERA_COLUMNS` / `_INDEX_CAMERA_MAP` (the PDS3 index
   columns that hold each image's camera, and the map from a raw PDS3 index value
   to the camera name returned by `ObsInst.camera`). They set `ImageFile.camera`
   for each enumerated image. They do not need SPICE and do not open the image,
   so an image that fails to load for want of a kernel is still attributed to its
   camera. For
   PDS4 support, implement the `pds4_*` template and LID methods and set
   `PDS4_CONFIG_KEY`; the PDS4 configuration is in
   `src/spindoctor/config_files/config_5NN_products_pds4_*.yaml`.
3. Add the instrument's navigator configuration in
   `src/spindoctor/config_files/config_2NN_instruments_<inst>.yaml`, the next
   free number in steps of 5 (for example `config_205_instruments_coiss.yaml` and
   `config_220_instruments_vgiss.yaml`). The file nests its blocks under
   `instruments:`, then the section name (`cassini_iss`, `voyager_iss`), then one
   block per camera, and a block is recognized by the `data_units` key, which
   every camera block sets. The keys are listed in the developer guide's camera-block
   section. Loading the configuration refuses an unknown key, a value out of
   range, or a missing required key such as `one_star_ellipse_fraction`.
4. Make the host give the SPICE frame identity. Each host gives every observation
   the subfields `spice_frame_name`, `spice_to_frame`, `ck_object_id`, `ck_sclk_id`,
   and `spice_frame_is_frozen`, which `src/spindoctor/support/cmatrix.py` reads.
   Without them no image of that instrument records a corrected attitude. The
   C-kernel writer never loads an observation, so it also needs a clock row for the
   new CK object in `CK_OBJECT_SCLK_ID` in `src/spindoctor/spice_ids.py` (and an
   entry in `VOYAGER_CK_OBJECT_ID` if the instrument is a Voyager camera), and the
   mission name added to `MISSIONS` in `src/spindoctor/cli/sd_create_ck.py`.
5. Add the mission name to the other per-mission lists. The statistics report keeps
   its choices in `src/spindoctor/cli/stats/report.py`, a stem rule in
   `report_common.py`, a section name in `report_sections.py`, and a chart color
   in `report_charts.py`; search `src` for an existing instrument's name to
   find any other.
6. To simulate the camera, add the camera's entry to the simulator's instrument files:
   - The entry and its file. Add a top-level entry `<sim_camera>:` to the mission's
     file `src/spindoctor/sim/instruments/configs/<inst>.yaml` (for example
     `coiss.yaml` holds `coiss_nac`, `coiss_wac`, `coiss_calib_nac`, and
     `coiss_calib_wac`), or start that file if the mission has none. A scene selects
     the camera by setting its `instrument` key to this top-level key. The file's name
     does not matter, and only `.yaml` files are read. A key defined in two files
     fails the load. Put the camera's provenance header as a comment above its key,
     and indent every key below under it. The simulator's code does not need to
     change.
   - The link to the navigator. Point `navigator: {section, detector}` at the
     camera's block from step 3 (`section` is the section name, such as
     `galileo_ssi`; `detector` is the camera's block key, and is omitted when the
     section is itself the block). If that block has `star_photometry`, also give
     `navigator.star_photometry_states`, keyed by each binning in `readout_modes`.
     Each entry has a `mode`, spelled as in the block's `min_detectable_dn` table,
     and `gain_states`, which maps each of the camera's gain states to a key of the
     block's `gain` table. A camera without gain states lists its one state as `0`.
     `coiss.yaml` shows a camera with gain states, and `vgiss.yaml` one without.
     Without the entry, the star limit of a simulated frame cannot be read, and
     navigating the frame fails. State `data_units` (`raw_dn` or `calibrated_if`),
     with the same value as that block's `data_units`. The load fails if the two
     differ.
   - The required and optional keys. State the `detector` block (CCD electron
     chain, or a `vidicon` sub-map), `readout_modes` (binning 1 at least),
     `native_frame_size_px` for binned modes, `star_flux` (exactly one of
     `e_per_s_vmag0` for a CCD and `dn_per_s_vmag0` for a vidicon),
     `sky_pixel_scale_arcsec`, `psf` (with `truncation_px`), and
     `artifact_modes.offered`. Add `filters` (canonical upper-case keys),
     `downlink_tables`, `shape_defaults`, `unavailable_reasons`,
     `instrument_defaults`, `distortion_residual`, and `realism_cohort` as the camera
     needs. Give each value's provenance as a plain-language YAML comment (source,
     date, frames). Do not cite a plan section number. Write exponents with a sign
     (`1.0e+7`).
   - A second product of the same camera. A second product (for example calibrated)
     uses `base: <raw name>` and states only what differs, which for a calibrated
     product includes `data_units: calibrated_if`. A `null` removes an inherited key.
   - The realism reader. If the camera's real frames carry commanded settings needed
     by the realism match, add a label reader in a mission-named
     `util/sim_realism/sim_realism_frames_<mission>.py` that calls
     `register_frame_settings_reader` when imported (see
     `sim_realism_frames_voyager.py`).
   - The tests. Run `tests/spindoctor/sim/instruments/` and
     `tests/spindoctor/sim/test_navigator_star_values.py`. They confirm that the
     entry loads and that its units match its navigator block's. For a raw-DN block
     without `star_photometry`, they also confirm that the block's DN zero point
     agrees with the simulator's within the digits written in the block. For a block
     with `star_photometry`, they confirm that every binning and gain state is
     spelled with keys held by the block's tables. For a block whose star flux is in
     electrons, they also confirm that each spelled gain is within 10% of the
     simulator's gain for that state. No test compares the two zero points of a block
     with `star_photometry`. The simulator developer guide's "Instrument files"
     section lists every key.
7. Add a chapter to each guide, copied from the `_template.rst` beside it:
   `docs/user_guide/instruments/<module>.rst` and
   `docs/dev_guide/instruments/<module>.rst`, where `<module>` is the observation
   module's name without the `obs_inst_` prefix (`voyager_iss`).
   `tests/spindoctor/test_instrument_chapters.py` fails for a registered
   instrument that has no chapter, or whose chapter lacks a template section.
