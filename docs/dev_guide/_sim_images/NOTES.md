# Developer-guide simulator gallery

These PNGs illustrate the simulator's scene ingredients for
`dev_guide_simulator.rst`. They are rendered in-process by
`util/sim_reports/sim_doc_images.py` and committed as Sphinx assets. Most are
hand-built `sim_params` dicts with one feature per image. The four ring panels
`ring_edge_wave_gap`, `ring_mmode`, `ring_spokes`, and `ring_moonlet_propeller` take
their scene geometry from the catalog scenes in
`tests/integration/sim_scenes/ring_system/`.

Regenerate (and review the diff) after any change that alters rendering:

    python -m util.sim_reports.sim_doc_images

Each image uses `spindoctor.sim.png_export.render_scene_png`, which stretches detector
counts to visible grayscale with a percentile clip plus a per-image gamma (dim
features such as a crescent or a faint star field use a higher gamma). The scene
definitions live in `_GUI_GALLERY` in the generator. Edit there to change a
panel's export settings or a hand-built scene. Edit the catalog scene YAML to change
the geometry of a ring panel.

`giant_planet_minnaert_k.png` is a plot, and the gallery generator does not render it.
`util/sim_realism/plot_planet_curves.py` draws it from the measured Minnaert curves of the
albedo table. Regenerate it after a change to the curves or to the way a scene takes them:

    /seti/newnav/capped-run.sh python -m util.sim_realism.plot_planet_curves
