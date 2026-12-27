"""Which coordinate system a star position is in at each stage.

A star record carries pixel corner coordinates (``MutableStar``); every star technique
measures its centroids in pixel centric ones, because each one builds its
coordinate array with ``np.arange`` over the slice it reads the image
with.  These tests pin the conversion between the two at the seam where the
model hands a predicted position to a technique, for a record from the real
catalog reduction and for one the star model builds from a simulated scene.

The anchor is external to the pipeline in every case: ``oops`` puts a default
``FlatFOV`` optical axis at ``uv_los``, a star image that is symmetric about
the middle of an ``N``-pixel axis centroids at ``(N - 1) / 2`` pixel centric,
and the simulated star the image-side renderer actually draws is measured
rather than predicted.  None of those is a restatement of the code under test,
so a pipeline that reads uv pixel centric fails here by the half pixel that
separates the two systems.
"""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from oops.fov import FlatFOV
from psfmodel import GaussianPSF
from tests.packaged_sections import raw_camera

from spindoctor.config import Config
from spindoctor.feature.geometry import StarGeometry
from spindoctor.nav_model.stars.nav_model_stars import (
    NavModelStars,
    star_short_info,
    star_summary,
)
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_technique._star_helpers import local_centroid
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.driver import render_scene
from spindoctor.support.types import MutableStar

# Odd, so the FOV's optical axis falls on the center of one pixel rather than
# on the boundary between two -- a boundary would leave the brightest-pixel
# search a tie to break and put the centroid box off center.
_FOV_SIZE = 129
_STAR_SIGMA_PX = 1.5
_STAR_PEAK_DN = 1000.0

# A scene star well away from the frame center, so a prediction that mistook
# the frame center for the star would not pass by accident.
_SCENE_STAR_V = 40.5
_SCENE_STAR_U = 60.5

# The rendered star is digitized to whole DN, which moves its measured
# centroid off the deposited position by a few hundredths of a pixel -- an
# order of magnitude below the half pixel this test discriminates.
_RENDER_CENTROID_TOL_PX = 0.05


def _boresight_uv() -> float:
    """Return the FOV optical axis in pixel corner coordinates, straight from ``oops``."""
    fov = FlatFOV(1e-5, (_FOV_SIZE, _FOV_SIZE))
    return float(np.asarray(fov.uv_los.vals)[0])


def _boresight_centric() -> float:
    """Return the middle of the detector axis in pixel centric coordinates.

    Returns:
        ``(_FOV_SIZE - 1) / 2``, the array's own middle, which is the same
        point the field of view reports as its boresight.
    """
    return (_FOV_SIZE - 1) / 2.0


def _star_image(v_pos: float, u_pos: float) -> np.ndarray:
    """Return a frame holding one round Gaussian star at a pixel centric position.

    Parameters:
        v_pos: Row of the star's center, pixel centric.
        u_pos: Column of the star's center, pixel centric.

    Returns:
        A ``_FOV_SIZE`` square float frame whose only content is that star,
        symmetric about the position given, so its centroid is that position.
    """
    vs = np.arange(_FOV_SIZE, dtype=np.float64)[:, np.newaxis]
    us = np.arange(_FOV_SIZE, dtype=np.float64)[np.newaxis, :]
    r2 = (vs - v_pos) ** 2 + (us - u_pos) ** 2
    return _STAR_PEAK_DN * np.exp(-r2 / (2.0 * _STAR_SIGMA_PX**2))


def _scene_with_star(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a quiet scene holding only the star the scene entry describes."""
    return {
        'size_v': _FOV_SIZE,
        'size_u': _FOV_SIZE,
        'random_seed': 11,
        'instrument': 'generic',
        'exposure_sec': 1.0,
        'optics': {'psf': {'sigma_v': _STAR_SIGMA_PX, 'sigma_u': _STAR_SIGMA_PX}},
        'noise': {'poisson': False, 'read_noise_dn': 0.0},
        'detector': {'bias_dn': 0.0},
        'stars': [entry],
    }


def _rendered_scene_star(entry: dict[str, Any]) -> np.ndarray:
    """Return the frame that renders from a scene holding only the star the entry describes."""
    img, _meta = render_scene(_scene_with_star(entry))
    return img


class _StarRecord:
    """Star record stand-in carrying the fields the star model reads."""

    def __init__(self, v: float, u: float) -> None:
        self.catalog_name = 'UCAC4'
        self.unique_number = 1
        self.pretty_name = '1'
        self.name = '1'
        self.v = v
        self.u = u
        self.move_v = 0.0
        self.move_u = 0.0
        self.vmag: float | None = 5.0
        self.johnson_mag_v = 5.0
        self.johnson_mag_b = 5.6
        self.photometry_corrected = False
        self.photometry_saturated = False
        self.spectral_class = 'G0'
        self.psf_size = (11, 11)
        self.ra_pm = 0.0
        self.dec_pm = 0.0
        self.conflicts = ''
        self.dn = 1.0


class _Obs:
    """Observation stand-in for a square detector with a chosen extfov margin."""

    def __init__(self, *, extfov_margin: int) -> None:
        self.extfov_margin_v = extfov_margin
        self.extfov_margin_u = extfov_margin
        self.data_shape_v = _FOV_SIZE
        self.data_shape_u = _FOV_SIZE
        self.extdata_shape_vu = (
            _FOV_SIZE + 2 * extfov_margin,
            _FOV_SIZE + 2 * extfov_margin,
        )
        self.inst_config = raw_camera()

    def star_psf(self) -> GaussianPSF:
        """Return the PSF the model reads its Gaussian sigma from."""
        return GaussianPSF(sigma=_STAR_SIGMA_PX)

    def star_max_usable_vmag(self) -> float:
        """Return the limiting magnitude, set well past the test star."""
        return 12.0

    def star_color_term(self) -> float:
        """Return a camera without a color term."""
        return 0.0


class _Context:
    """NavContext stand-in carrying the masks the star model consults."""

    def __init__(self, shape_vu: tuple[int, int]) -> None:
        self.image_noise_sigma = 1.0
        self.saturation_mask_ext = np.zeros(shape_vu, dtype=bool)
        self.cosmic_ray_mask_ext = np.zeros(shape_vu, dtype=bool)
        self.unread_mask_ext = np.zeros(shape_vu, dtype=bool)
        self.image_ext = np.zeros(shape_vu)


def _predicted_vu(star: MutableStar, *, extfov_margin: int) -> tuple[float, float]:
    """Return the position the star model predicts for one record."""
    obs = _Obs(extfov_margin=extfov_margin)
    model = NavModelStars('stars', cast(Any, obs), config=Config())
    model._stars = [star]
    context = _Context(obs.extdata_shape_vu)
    feature = model.to_features(cast(NavContext, context))[0]
    geometry = feature.geometry
    assert isinstance(geometry, StarGeometry)
    return geometry.predicted_vu


def test_boresight_star_predicts_the_position_its_image_centroids_to() -> None:
    """A star at the FOV optical axis predicts the pixel its light falls on.

    The star record carries the uv ``oops`` reports for the optical axis and
    the frame holds a star symmetric about the middle pixel of the detector,
    which is where that axis points.  The model's prediction must therefore
    equal the centroid a technique measures, with no margin in the way.
    """
    star = cast(MutableStar, _StarRecord(v=_boresight_uv(), u=_boresight_uv()))
    predicted = _predicted_vu(star, extfov_margin=0)
    image = _star_image(_boresight_centric(), _boresight_centric())
    measured, _peak = local_centroid(
        image,
        predicted,
        search_half_vu=(4.0, 4.0),
        centroid_box_half_px=4,
        psf_sigma_px=1.0,
        max_peak_sharpness=8.0,
        image_noise_sigma=1.0,
        detection_sigma=5.0,
        refuse_outshone=False,
        missing_mask_ext=None,
        saturated_mask_ext=None,
        min_energy_fraction=0.75,
    )
    assert measured is not None
    assert measured[0] == pytest.approx(_boresight_centric(), abs=1e-9)
    assert predicted[0] == pytest.approx(measured[0], abs=1e-9)
    assert predicted[1] == pytest.approx(measured[1], abs=1e-9)


def test_the_margin_does_not_disturb_the_conversion() -> None:
    """Padding the frame moves the prediction with the light, not against it.

    The margin counts whole rows and columns of padding, so it carries no
    conversion of their own.  Rather than restate that as arithmetic, this pads the
    image by the same margin and asks the same question the unpadded case
    asks: the prediction must land on the centroid of the star's light in the
    padded frame.  A pipeline that converted the padded position
    instead of the unpadded one, or applied it twice, fails here and not in
    the unpadded test.
    """
    margin = 10
    star = cast(MutableStar, _StarRecord(v=_boresight_uv(), u=_boresight_uv()))
    predicted = _predicted_vu(star, extfov_margin=margin)
    padded = np.zeros((_FOV_SIZE + 2 * margin, _FOV_SIZE + 2 * margin), dtype=np.float64)
    padded[margin : margin + _FOV_SIZE, margin : margin + _FOV_SIZE] = _star_image(
        _boresight_centric(), _boresight_centric()
    )
    measured, _peak = local_centroid(
        padded,
        predicted,
        search_half_vu=(4.0, 4.0),
        centroid_box_half_px=4,
        psf_sigma_px=1.0,
        max_peak_sharpness=8.0,
        image_noise_sigma=1.0,
        detection_sigma=5.0,
        refuse_outshone=False,
        missing_mask_ext=None,
        saturated_mask_ext=None,
        min_energy_fraction=0.75,
    )
    assert measured is not None
    assert measured[0] == pytest.approx(_boresight_centric() + margin, abs=1e-9)
    assert predicted[0] == pytest.approx(measured[0], abs=1e-9)
    assert predicted[1] == pytest.approx(measured[1], abs=1e-9)


def _logged_position(line: str, axis: str) -> float:
    """Return the number the star log line gives for one axis.

    Parameters:
        line: The line ``star_short_info`` produced.
        axis: ``'U'`` or ``'V'``, the field label to read.

    Returns:
        The pixel corner coordinate the line states for that axis, with any
        uncertainty suffix dropped.
    """
    fields = line.split()
    value = fields[fields.index(axis) + 1]
    return float(value.split('+/-')[0])


def test_a_recorded_star_position_is_the_one_the_scene_states() -> None:
    """The metadata entry gives back the position the scene author wrote.

    The scene places the star at ``_SCENE_STAR_V`` / ``_SCENE_STAR_U``, and
    ``test_a_scene_star_predicts_where_the_renderer_draws_it`` measures that
    the renderer draws its light there.  A reader comparing the navigation
    document against the scene file has to find the same two numbers in both,
    so what is recorded is the scene's position and not the pixel centric
    coordinate the light falls on, half a pixel below it.
    """
    star = cast(MutableStar, _StarRecord(v=_SCENE_STAR_V, u=_SCENE_STAR_U))
    summary = star_summary(star)
    assert summary['v'] == pytest.approx(_SCENE_STAR_V, abs=1e-9)
    assert summary['u'] == pytest.approx(_SCENE_STAR_U, abs=1e-9)


def test_the_star_log_line_carries_the_recorded_position() -> None:
    """The per-image log states a star where the document and the scene do.

    An operator reads the log line and the document interchangeably, so the
    ``U`` and ``V`` fields are the scene's own numbers, to the three decimals
    the line prints.
    """
    star = cast(MutableStar, _StarRecord(v=_SCENE_STAR_V, u=_SCENE_STAR_U))
    line = star_short_info(star)
    assert _logged_position(line, 'V') == pytest.approx(_SCENE_STAR_V, abs=5e-4)
    assert _logged_position(line, 'U') == pytest.approx(_SCENE_STAR_U, abs=5e-4)


def test_the_star_log_line_reads_a_star_with_no_spectral_class() -> None:
    """A star whose spectral class is missing or empty logs the fallback class."""
    star = cast(MutableStar, _StarRecord(v=_SCENE_STAR_V, u=_SCENE_STAR_U))
    star.spectral_class = ''
    assert 'SCLASS  XX' in star_short_info(star)


def test_a_scene_star_predicts_where_the_renderer_draws_it(tmp_path: Path) -> None:
    """A prediction built from a scene entry lands on the star the renderer drew.

    The simulator's two sides read the same scene mapping: the image side
    deposits the star into an array, and the navigator side builds a record
    from it and predicts a position.  The rendered star is the anchor, so
    nothing here restates the builder's own arithmetic, and a side that read
    the scene's pixel corner coordinate pixel centric would miss by the half
    pixel that separates the two systems.
    """
    entry: dict[str, Any] = {'name': 'S', 'v': _SCENE_STAR_V, 'u': _SCENE_STAR_U, 'vmag': 4.0}
    obs = ObsSim.from_file(str(tmp_path / 'star_pixel.yaml'), sim_params=_scene_with_star(entry))
    model = NavModelStars('stars', obs)
    model.create_model()
    assert len(model.stars) == 1
    predicted = _predicted_vu(model.stars[0], extfov_margin=0)
    measured, _peak = local_centroid(
        _rendered_scene_star(entry),
        predicted,
        search_half_vu=(4.0, 4.0),
        centroid_box_half_px=4,
        psf_sigma_px=1.0,
        max_peak_sharpness=8.0,
        image_noise_sigma=1.0,
        detection_sigma=5.0,
        refuse_outshone=False,
        missing_mask_ext=None,
        saturated_mask_ext=None,
        min_energy_fraction=0.75,
    )
    assert measured is not None
    assert predicted[0] == pytest.approx(measured[0], abs=_RENDER_CENTROID_TOL_PX)
    assert predicted[1] == pytest.approx(measured[1], abs=_RENDER_CENTROID_TOL_PX)


def test_a_scene_star_brighter_than_magnitude_zero_yields_a_star_feature(tmp_path: Path) -> None:
    """A negative-magnitude scene star is not cut as too bright; it gives a STAR feature."""
    entry: dict[str, Any] = {'name': 'S', 'v': _SCENE_STAR_V, 'u': _SCENE_STAR_U, 'vmag': -1.0}
    obs = ObsSim.from_file(str(tmp_path / 'bright_star.yaml'), sim_params=_scene_with_star(entry))
    model = NavModelStars('stars', obs)
    model.create_model()
    assert len(model.stars) == 1
