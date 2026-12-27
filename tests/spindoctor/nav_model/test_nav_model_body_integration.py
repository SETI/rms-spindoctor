"""Integration tests for ``NavModelBody`` exercising ``to_features`` /
``to_annotations`` end-to-end against pre-populated state.

Driving ``create_model`` with a real ``oops.Backplane(obs,
meshgrid=...)`` is integration-test scope (Part 9 / Part 10 image
library).  These tests instead build a NavModelBody, monkeypatch
``_render`` to populate the polyline samplers and silhouette masks
directly, then verify that the public-API methods emit features and
annotations matching the design's emission gates.
"""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import numpy as np
import pytest
from tests.shims import FakeObs, bare_nav_context

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import (
    BodyBlobFlags,
    BodyDiscFlags,
    LimbArcFlags,
    TerminatorArcFlags,
)
from spindoctor.feature.geometry import (
    BodyBlobGeometry,
    BodyDiscGeometry,
    LimbPolyline,
    TerminatorPolyline,
)
from spindoctor.nav_model.nav_model_body import (
    BODY_DISC_MAX_OVERFLOW_FRACTION,
    BODY_DISC_MIN_VISIBLE_LIT_FRACTION,
    NavModelBody,
    _PolylineSampler,
)

_BLOB_MAX_OVERFLOW_FRACTION = DEFAULT_CONFIG.sky.bodies.blob_max_overflow_fraction


def _make_polyline_sampler(*, n: int, km_per_pixel: float = 1.0) -> _PolylineSampler:
    """Build a ``_PolylineSampler`` carrying ``n`` vertices on a horizontal line."""
    vs = np.full(n, 30.0, dtype=np.float64)
    us = np.linspace(20.0, 20.0 + n - 1, n, dtype=np.float64)
    vertices = np.stack([vs, us], axis=1)
    normals = np.tile(np.array([0.0, 1.0]), (n, 1))
    incidence = np.zeros(n, dtype=np.float64)
    km = np.full(n, km_per_pixel, dtype=np.float64)
    return _PolylineSampler(
        vertices_vu=vertices,
        normals_vu=normals,
        incidence_rad=incidence,
        km_per_pixel=km,
        total_vertices=n,
    )


def _build_body(
    *,
    obs: FakeObs,
    body_name: str = 'MIMAS',
    diameter_px: float = 30.0,
    visible_lit_fraction: float = 0.8,
    overflow_fraction: float = 0.0,
    phase_factor: float = 0.5,
    km_per_pixel_at_limb: float = 1.0,
    limb_vertices: int = 40,
    terminator_vertices: int = 20,
) -> NavModelBody:
    """Build a NavModelBody with internal state populated for ``to_features``.

    The model bypasses ``_render`` and instead has its private state
    set directly so the test can exercise ``to_features`` /
    ``to_annotations`` against a deterministic body-shape posture.
    """
    inv = {
        'u_min_unclipped': 0,
        'u_max_unclipped': int(diameter_px),
        'v_min_unclipped': 0,
        'v_max_unclipped': int(diameter_px),
        'u_pixel_size': diameter_px,
        'v_pixel_size': diameter_px,
        'range': 1.0e6,
        'center_uv': (diameter_px / 2.0, diameter_px / 2.0),
    }
    obs.inventory_records = {body_name: inv}
    model = NavModelBody(f'body:{body_name}', cast(Any, obs), body_name, inventory=inv)
    rows, cols = obs.extdata_shape_vu
    body_mask = np.zeros((rows, cols), dtype=bool)
    center_v = rows // 2
    center_u = cols // 2
    radius = int(diameter_px // 2)
    vv, uu = np.meshgrid(
        np.arange(rows, dtype=np.float64),
        np.arange(cols, dtype=np.float64),
        indexing='ij',
    )
    body_mask[(vv - center_v) ** 2 + (uu - center_u) ** 2 <= radius * radius] = True
    model_img = body_mask.astype(np.float64)
    limb_mask = body_mask.copy()
    terminator_mask = np.zeros_like(body_mask)
    model._model_img = model_img
    model._body_mask = body_mask
    model._coverage = model_img.copy()
    model._limb_mask = limb_mask
    model._terminator_mask = terminator_mask
    model._limb_sampler = _make_polyline_sampler(n=limb_vertices, km_per_pixel=km_per_pixel_at_limb)
    model._terminator_sampler = _make_polyline_sampler(
        n=terminator_vertices, km_per_pixel=km_per_pixel_at_limb
    )
    model._km_per_pixel_at_limb = km_per_pixel_at_limb
    model._predicted_diameter_px = diameter_px
    model._predicted_center_vu = (float(center_v), float(center_u))
    model._bbox_extfov_vu = (
        center_v - radius,
        center_u - radius,
        center_v + radius + 1,
        center_u + radius + 1,
    )
    model._subject_range_km = 1.0e6
    model._visible_lit_fraction = visible_lit_fraction
    # The helper's model_img renders the whole silhouette as lit, so the
    # lit-pixel count (which gates BODY_BLOB emission) is the mask area.
    model._lit_pixel_count = int(np.count_nonzero(body_mask))
    model._overflow_fraction = overflow_fraction
    model._phase_angle_factor = phase_factor
    return model


@pytest.fixture
def fake_obs() -> FakeObs:
    """Provide a small obs with non-zero extfov margin and a configured PSF."""
    return FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(5, 5),
        closest_planet='SATURN',
    )


def test_to_features_emits_limb_arc_when_uncertainty_is_low(fake_obs: FakeObs) -> None:
    """A well-resolved body emits a LIMB_ARC with the expected polyline payload."""
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0)  # high resolution
    features = model.to_features(bare_nav_context(fake_obs))
    by_type = {f.feature_type: f for f in features}
    assert NavFeatureType.LIMB_ARC in by_type
    limb = by_type[NavFeatureType.LIMB_ARC]
    assert isinstance(limb.geometry, LimbPolyline)
    assert isinstance(limb.flags, LimbArcFlags)
    assert limb.flags.body_name == 'MIMAS'
    assert limb.geometry.vertices_vu.shape == (40, 2)
    assert limb.geometry.sigma_normal_per_vertex_px.shape == (40,)


def test_to_features_emits_blob_instead_of_limb_when_uncertainty_high(
    fake_obs: FakeObs,
) -> None:
    """A poorly-resolved body emits BODY_BLOB instead of LIMB_ARC."""
    # km_per_pixel_at_limb=1000 -> limb_uncertainty_px = 1.0/1000 = 0.001 (low),
    # so to force the high-uncertainty branch we lower the resolution.
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=0.001)
    features = model.to_features(bare_nav_context(fake_obs))
    types = {f.feature_type for f in features}
    assert NavFeatureType.LIMB_ARC not in types
    assert NavFeatureType.BODY_BLOB in types
    blob = next(f for f in features if f.feature_type is NavFeatureType.BODY_BLOB)
    assert isinstance(blob.geometry, BodyBlobGeometry)
    assert isinstance(blob.flags, BodyBlobFlags)
    assert blob.flags.predicted_diameter_px == pytest.approx(30.0)


def test_to_features_emits_blob_when_limb_arc_too_short(fake_obs: FakeObs) -> None:
    """A limb polyline below the vertex floor falls through to BODY_BLOB.

    The per-vertex uncertainty is excellent (high resolution), but the arc
    is shorter than ``BodyLimbNav``'s feasibility floor -- the distant
    small-body posture where the uncertainty test alone would emit a
    guaranteed-infeasible LIMB_ARC and starve the body of its blob.
    """
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0, limb_vertices=9)
    features = model.to_features(bare_nav_context(fake_obs))
    types = {f.feature_type for f in features}
    assert NavFeatureType.LIMB_ARC not in types
    assert NavFeatureType.BODY_BLOB in types


def test_to_features_gates_off_emits_limb_the_gates_refuse(fake_obs: FakeObs) -> None:
    """With the emission gates off, a limb the gates would refuse is still emitted.

    The polyline is below the vertex floor, so the gates-on model emits no
    LIMB_ARC; the measurement path keeps the lit geometric limb.
    """
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0, limb_vertices=9)
    model.apply_limb_emission_gates = False
    features = model.to_features(bare_nav_context(fake_obs))
    limb = next(f for f in features if f.feature_type is NavFeatureType.LIMB_ARC)
    assert isinstance(limb.geometry, LimbPolyline)
    assert limb.geometry.vertices_vu.shape == (9, 2)


def test_to_features_emits_disc_alongside_limb_when_visibility_high(
    fake_obs: FakeObs,
) -> None:
    """BODY_DISC is emitted when LIMB_ARC fired and visibility gates pass."""
    model = _build_body(
        obs=fake_obs,
        km_per_pixel_at_limb=10.0,
        visible_lit_fraction=BODY_DISC_MIN_VISIBLE_LIT_FRACTION + 0.1,
        overflow_fraction=BODY_DISC_MAX_OVERFLOW_FRACTION - 0.1,
    )
    features = model.to_features(bare_nav_context(fake_obs))
    types = {f.feature_type for f in features}
    assert NavFeatureType.BODY_DISC in types
    disc = next(f for f in features if f.feature_type is NavFeatureType.BODY_DISC)
    assert isinstance(disc.geometry, BodyDiscGeometry)
    assert isinstance(disc.flags, BodyDiscFlags)
    assert disc.template_img is not None
    assert disc.template_mask is not None


def test_to_features_co_emits_witness_blob_with_limb_and_disc(fake_obs: FakeObs) -> None:
    """A resolved body co-emits BODY_BLOB alongside LIMB_ARC and BODY_DISC.

    This is the reachability proof for the ensemble body-witness veto: on the
    real (SPICE-backed) NavModelBody a single resolved body must yield the
    geometric limb / disc AND the pose-free witness blob together, so the veto
    has an independent cross-check to read on real frames rather than only on
    the co-emitting simulated model.
    """
    model = _build_body(
        obs=fake_obs,
        km_per_pixel_at_limb=10.0,
        visible_lit_fraction=BODY_DISC_MIN_VISIBLE_LIT_FRACTION + 0.1,
    )
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert NavFeatureType.LIMB_ARC in types
    assert NavFeatureType.BODY_DISC in types
    assert NavFeatureType.BODY_BLOB in types


def test_to_features_witness_blob_is_singular_with_limb(fake_obs: FakeObs) -> None:
    """Exactly one BODY_BLOB is emitted alongside the limb (no duplicate feature)."""
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0)
    blobs = [
        f
        for f in model.to_features(bare_nav_context(fake_obs))
        if f.feature_type is NavFeatureType.BODY_BLOB
    ]
    assert len(blobs) == 1


@pytest.mark.parametrize(
    ('overflow_fraction', 'blob_emitted'),
    [(_BLOB_MAX_OVERFLOW_FRACTION, True), (_BLOB_MAX_OVERFLOW_FRACTION + 0.01, False)],
    ids=['at_limit', 'beyond_limit'],
)
def test_to_features_witness_blob_follows_overflow_limit(
    fake_obs: FakeObs, overflow_fraction: float, blob_emitted: bool
) -> None:
    """The witness blob beside a limb is withheld only beyond the overflow limit.

    The brightness centroid of a silhouette clipped by the frame edge does not locate
    the body within the uncertainty it reports, so it must not be available to stand in
    for a rejected limb fit.
    """
    model = _build_body(
        obs=fake_obs, km_per_pixel_at_limb=10.0, overflow_fraction=overflow_fraction
    )
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert (NavFeatureType.BODY_BLOB in types) is blob_emitted


def test_to_features_withholds_lone_blob_beyond_overflow_limit(fake_obs: FakeObs) -> None:
    """A body whose limb is unusable emits no blob when it overflows the frame."""
    model = _build_body(
        obs=fake_obs,
        km_per_pixel_at_limb=0.001,
        overflow_fraction=_BLOB_MAX_OVERFLOW_FRACTION + 0.01,
    )
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert NavFeatureType.BODY_BLOB not in types


def test_to_features_skips_disc_when_overflow_high(fake_obs: FakeObs) -> None:
    """A body with too much overflow does not emit BODY_DISC."""
    model = _build_body(
        obs=fake_obs,
        km_per_pixel_at_limb=10.0,
        visible_lit_fraction=0.9,
        overflow_fraction=BODY_DISC_MAX_OVERFLOW_FRACTION + 0.1,
    )
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert NavFeatureType.BODY_DISC not in types


def test_to_features_emits_terminator_when_phase_factor_high(
    fake_obs: FakeObs,
) -> None:
    """A body with high phase factor emits TERMINATOR_ARC."""
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0, phase_factor=0.8)
    features = model.to_features(bare_nav_context(fake_obs))
    types = {f.feature_type for f in features}
    assert NavFeatureType.TERMINATOR_ARC in types
    term = next(f for f in features if f.feature_type is NavFeatureType.TERMINATOR_ARC)
    assert isinstance(term.geometry, TerminatorPolyline)
    assert isinstance(term.flags, TerminatorArcFlags)


def test_to_features_skips_terminator_at_zero_phase(fake_obs: FakeObs) -> None:
    """A sub-solar-illuminated body emits no TERMINATOR_ARC."""
    model = _build_body(obs=fake_obs, km_per_pixel_at_limb=10.0, phase_factor=0.0)
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert NavFeatureType.TERMINATOR_ARC not in types


def test_to_features_skips_terminator_when_polyline_too_short(fake_obs: FakeObs) -> None:
    """A terminator polyline with fewer than the minimum vertices is suppressed."""
    model = _build_body(
        obs=fake_obs,
        km_per_pixel_at_limb=10.0,
        terminator_vertices=4,  # below TERMINATOR_MIN_VERTICES (8)
    )
    types = {f.feature_type for f in model.to_features(bare_nav_context(fake_obs))}
    assert NavFeatureType.TERMINATOR_ARC not in types


def test_to_features_limb_uncertainty_at_threshold(fake_obs: FakeObs) -> None:
    """The LIMB_ARC vs BODY_BLOB switch is correctly placed around the threshold.

    With ``LIMB_ARC_MAX_UNCERTAINTY_PX = 3.0`` and Saturn's
    ``ellipsoid_rms_residual_km = 50`` (gas-giant default), the threshold
    sits at ``km_per_pixel_at_limb = 50 / 3.0 ~= 16.67``.  This test
    probes either side of that threshold:

    * ``km_per_pixel_at_limb = 17.0`` (uncertainty ~ 2.94 px, below
      threshold) — ``saturn_model.to_features`` must emit a
      ``LIMB_ARC``.
    * ``km_per_pixel_at_limb = 15.0`` (uncertainty ~ 3.33 px, above
      threshold) — the limb branch must drop and the technique falls
      through to ``BODY_BLOB``.
    """
    # km_per_pixel_at_limb=17 yields uncertainty ~ 2.94 < 3.0 -> LIMB_ARC.
    saturn_model = _build_body(obs=fake_obs, body_name='SATURN', km_per_pixel_at_limb=17.0)
    features = saturn_model.to_features(bare_nav_context(fake_obs))
    assert any(f.feature_type is NavFeatureType.LIMB_ARC for f in features)
    # km_per_pixel_at_limb=15 yields uncertainty ~ 3.33 > 3.0 -> blob branch.
    saturn_blob = _build_body(obs=fake_obs, body_name='SATURN', km_per_pixel_at_limb=15.0)
    features_blob = saturn_blob.to_features(bare_nav_context(fake_obs))
    types = {f.feature_type for f in features_blob}
    assert NavFeatureType.LIMB_ARC not in types
    # Uncertainty above threshold and diameter above the body's blob-min
    # threshold -> blob.
    assert NavFeatureType.BODY_BLOB in types


def test_create_model_metadata_records_body_name_and_phase(
    fake_obs: FakeObs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``create_model`` populates the metadata block via the wrapping logic."""
    model = _build_body(obs=fake_obs)

    def _fake_render(self: NavModelBody) -> None:
        # Only the metadata fields populated by the wrapping logic matter
        # for this test; ``to_features`` / ``to_annotations`` are tested
        # separately above.
        self._metadata['body_name'] = self._body_name
        self._metadata['phase_angle_deg'] = 30.0

    monkeypatch.setattr(NavModelBody, '_render', _fake_render)
    model.create_model()
    assert model.metadata['body_name'] == 'MIMAS'
    assert 'start_time' in model.metadata
    assert 'end_time' in model.metadata
    assert model.metadata['elapsed_time_sec'] >= 0.0


def test_to_annotations_returns_empty_when_state_unset(fake_obs: FakeObs) -> None:
    """A NavModelBody with no rendered masks returns an empty Annotations."""
    inv = {
        'u_min_unclipped': 0,
        'u_max_unclipped': 30,
        'v_min_unclipped': 0,
        'v_max_unclipped': 30,
        'u_pixel_size': 30.0,
        'v_pixel_size': 30.0,
        'range': 1.0e6,
        'center_uv': (15.0, 15.0),
    }
    fake_obs.inventory_records = {'MIMAS': inv}
    model = NavModelBody('body:MIMAS', cast(Any, fake_obs), 'MIMAS', inventory=inv)
    annotations = model.to_annotations(cast(Any, None))
    assert len(annotations.annotations) == 0


def test_blob_detection_snr_is_that_of_the_pixels_that_were_read(fake_obs: FakeObs) -> None:
    """A body half over lost lines scores as the same body on a frame with none lost.

    The filled lines hold zeros.  Counted as sky, they collapse the sky estimate and send
    the score past any real one.
    """
    model = _build_body(obs=fake_obs, diameter_px=30.0)
    rng = np.random.default_rng(seed=3)
    image = rng.normal(10.0, 1.0, size=fake_obs.extdata_shape_vu)
    assert model._body_mask is not None
    image[model._body_mask] += 20.0
    complete = model._blob_detection_snr(bare_nav_context(fake_obs, image))
    missing = np.zeros(image.shape, dtype=bool)
    missing[: image.shape[0] // 2, :] = True
    lost = image.copy()
    lost[missing] = 0.0
    context = dataclasses.replace(bare_nav_context(fake_obs, lost), missing_data_mask_ext=missing)
    assert model._blob_detection_snr(context) == pytest.approx(complete, rel=0.2)


def test_blob_detection_snr_sees_a_body_the_pointing_error_moves_off_lost_lines(
    fake_obs: FakeObs,
) -> None:
    """A body predicted wholly over lost lines is seen where the margin lets it move off them.

    The true body sits five rows below its predicted place, the extended-FOV margin, so its
    lower part falls on lines that were read.
    """
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    rng = np.random.default_rng(seed=5)
    image = rng.normal(10.0, 1.0, size=fake_obs.extdata_shape_vu)
    assert model._body_mask is not None
    image[np.roll(model._body_mask, 5, axis=0)] += 20.0
    rows = np.flatnonzero(model._body_mask.any(axis=1))
    missing = np.zeros(image.shape, dtype=bool)
    missing[rows[0] : rows[-1] + 1, :] = True
    image[missing] = 0.0
    context = dataclasses.replace(bare_nav_context(fake_obs, image), missing_data_mask_ext=missing)
    assert model._blob_detection_snr(context) > 5.0


def _window_context(fake_obs: FakeObs, image: np.ndarray, *, first_row: int) -> Any:
    """Build a context whose commanded window is every row of the array from ``first_row`` on."""
    sensor = np.zeros(image.shape, dtype=bool)
    sensor[first_row:, :] = True
    return dataclasses.replace(bare_nav_context(fake_obs, image), sensor_mask_ext=sensor)


def test_blob_detection_snr_sees_a_body_the_pointing_error_moves_into_the_window(
    fake_obs: FakeObs,
) -> None:
    """A body predicted just above the window but five rows lower in the image is seen.

    Five rows is the extended-FOV margin, so the true body lies wholly inside the window.
    """
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._body_mask is not None
    rows = np.flatnonzero(model._body_mask.any(axis=1))
    rng = np.random.default_rng(seed=7)
    image = rng.normal(10.0, 1.0, size=fake_obs.extdata_shape_vu)
    image[np.roll(model._body_mask, 5, axis=0)] += 20.0
    context = _window_context(fake_obs, image, first_row=int(rows[-1]) + 1)
    assert model._blob_detection_snr(context) > 5.0


def test_blob_detection_snr_is_unchanged_by_a_window_the_body_lies_wholly_inside(
    fake_obs: FakeObs,
) -> None:
    """A window that holds the whole body at its predicted place gives the score of no window."""
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._body_mask is not None
    rows = np.flatnonzero(model._body_mask.any(axis=1))
    rng = np.random.default_rng(seed=9)
    image = rng.normal(10.0, 1.0, size=fake_obs.extdata_shape_vu)
    image[model._body_mask] += 20.0
    whole = model._blob_detection_snr(bare_nav_context(fake_obs, image))
    windowed = model._blob_detection_snr(_window_context(fake_obs, image, first_row=int(rows[0])))
    # The window scores each offset the margin allows with its own count of read lit
    # pixels, and the best of them can beat the whole-frame score by a fraction of a sigma.
    assert windowed == pytest.approx(whole, rel=0.1)


def test_blob_detection_snr_scores_a_body_with_the_count_read_where_it_is(
    fake_obs: FakeObs,
) -> None:
    """A body over a missing band is scored with the pixels read at its own place.

    The disc is eight pixels across, 49 lit pixels, and the lines of its predicted place
    are lost except its middle row and the rows three above and below it, which leave 19 of
    them.  Ten rows of margin let the silhouette move wholly onto read lines, where all 49
    would be read, but the body is where it was predicted.  Scored with the count of the
    place that has the most flux read, the median of the brightest 49 pixels is mostly sky
    and no brightness the body has can lift it out of the sky.
    """
    fake_obs.extfov_margin_vu = (10, 10)
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._body_mask is not None
    rng = np.random.default_rng(seed=13)
    image = rng.normal(10.0, 1.0, size=fake_obs.extdata_shape_vu)
    image[model._body_mask] += 400.0
    rows = np.flatnonzero(model._body_mask.any(axis=1))
    middle = int(rows[len(rows) // 2])
    missing = np.zeros(image.shape, dtype=bool)
    missing[rows[0] : rows[-1] + 1, :] = True
    for kept in (middle - 3, middle, middle + 3):
        missing[kept, :] = False
    image[missing] = 0.0
    context = dataclasses.replace(bare_nav_context(fake_obs, image), missing_data_mask_ext=missing)
    assert model._blob_detection_snr(context) > 20.0


def test_the_padding_beyond_the_window_is_never_counted_as_read(fake_obs: FakeObs) -> None:
    """A silhouette no pointing error can bring onto the sensor has no flux on read pixels."""
    lit = np.zeros(fake_obs.extdata_shape_vu, dtype=np.float64)
    lit[40:44, 0:3] = 1.0
    sensor = np.zeros(lit.shape, dtype=bool)
    sensor[:, 20:] = True
    missing = np.zeros(lit.shape, dtype=bool)
    missing[0, 100] = True
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._lit_pixel_counts(lit, sensor, missing).size == 0


def test_no_lit_pixel_read_at_any_offset_gives_no_count(fake_obs: FakeObs) -> None:
    """A radius-6 disc with only the corner of its margin box read has no overlap to count.

    The margin is one pixel and only the top-left 2 x 2 pixels of the silhouette's box
    grown by it are read, which no allowed offset brings under a lit pixel.
    """
    fake_obs.extfov_margin_vu = (1, 1)
    yy, xx = np.mgrid[-6:7, -6:7]
    lit = np.zeros(fake_obs.extdata_shape_vu, dtype=np.float64)
    lit[20:33, 20:33] = np.where(yy**2 + xx**2 <= 36, 1.0, 0.0)
    sensor = np.zeros(lit.shape, dtype=bool)
    sensor[19:21, 19:21] = True
    missing = np.zeros(lit.shape, dtype=bool)
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._lit_pixel_counts(lit, sensor, missing).size == 0


def test_two_equal_lit_pixels_count_as_two_at_every_read_offset(fake_obs: FakeObs) -> None:
    """Two equally bright pixels give an effective count of 2, never a rounded-down 1.

    Every offset the 10 px margin allows is read; one unrelated missing pixel elsewhere
    sends the count through the transform.
    """
    fake_obs.extfov_margin_vu = (10, 10)
    lit = np.zeros(fake_obs.extdata_shape_vu, dtype=np.float64)
    lit[50, 50:52] = 1.0
    sensor = np.ones(lit.shape, dtype=bool)
    missing = np.zeros(lit.shape, dtype=bool)
    missing[0, 0] = True
    model = _build_body(obs=fake_obs, diameter_px=8.0)
    assert model._lit_pixel_counts(lit, sensor, missing).tolist() == [2]
