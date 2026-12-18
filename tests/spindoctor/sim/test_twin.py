"""Tests for the scene file of a simulated twin of a real frame.

The camera choice, the plate scale, and the star placement are checked on plain stand-ins.
The one integration test writes the twin of a real star frame, plants a pointing error in
it, and navigates it with the production navigator.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from oops.fov import FlatFOV
from tests.config import REQUIRES_EXTERNAL_DATA

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.obs.sim_real_frame import (
    FlatCamera,
    load_real_frame,
    on_axis_plate_scale_arcsec,
)
from spindoctor.sim import twin
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.twin import build_twin_scene, sim_instrument_for_camera

_STAR_FRAME = {'dataset': 'coiss_saturn', 'image': 'W1580760393'}
_PLANTED_OFFSET = (5.0, -3.0)
# A camera turn of 5 px leaves up to about 0.055 px of field-dependent shift on this
# camera (step 2's measurement), and the navigator's star fit adds its own noise on a
# noiseless frame well below that, so the planted offset must be recovered within 0.1 px.
_RECOVERY_TOLERANCE_PX = 0.1


@pytest.mark.parametrize(
    ('camera', 'instrument'),
    [
        (('cassini_iss_calib', 'wac'), 'coiss_calib_wac'),
        (('cassini_iss', 'nac'), 'coiss_nac'),
        (('newhorizons_lorri', None), 'nhlorri'),
        (('voyager_iss', 'vgiss_2_wac'), 'vgiss_2_wac'),
    ],
)
def test_a_real_camera_is_emulated_by_the_instrument_that_names_it(
    camera: tuple[str, str | None], instrument: str
) -> None:
    """The instrument is the one whose navigator link identifies the camera's section and name."""
    assert sim_instrument_for_camera(camera) == instrument


def test_a_camera_no_instrument_emulates_is_refused() -> None:
    """A camera without a simulated instrument is named in the refusal."""
    with pytest.raises(ValueError, match=r'no simulated instrument emulates camera nowhere\.x'):
        sim_instrument_for_camera(('nowhere', 'x'))


def test_an_unidentified_camera_is_refused() -> None:
    """A frame whose camera block is not a configured camera's has no instrument."""
    with pytest.raises(ValueError, match='an unidentified camera'):
        sim_instrument_for_camera(None)


def test_the_plate_scale_is_per_native_pixel() -> None:
    """A binned frame's pixel spans the binning times the native pixel's angle."""
    obs = SimpleNamespace(fov=FlatFOV((2e-5, 2e-5), (256, 256)), boresight_vu=(128.0, 128.0))
    native = math.degrees(2e-5) * 3600.0 / 4.0
    assert on_axis_plate_scale_arcsec(obs, binning=4) == pytest.approx(native, rel=1e-6)  # type: ignore[arg-type]


@dataclass
class _Star:
    """A navigator catalog star record carrying the fields from which a twin places a star."""

    v: float
    u: float
    ra_pm: float
    dec_pm: float
    ra: float = 0.0
    dec: float = 0.0
    vmag: float | None = 9.0
    unique_number: int | None = 7
    catalog_name: str = 'ucac4'
    spectral_class: str | None = 'K0'


def _place(
    stars: list[_Star],
    offset_vu: tuple[float, float] = (0.0, 0.0),
    *,
    proper_motion: bool = True,
) -> list[dict[str, Any]]:
    """The scene's entries for ``stars`` in a 1000 px frame, where each line of sight is known."""
    flat = FlatCamera(size_v=1000, size_u=1000, rad_per_px=1e-4)
    # The line of sight of star ``i`` is its ra_pm / dec_pm read as small angles about +Z
    # (u from ra_pm, v from dec_pm), or its ra / dec when proper motion is off.
    return twin._star_entries(
        SimpleNamespace(),  # type: ignore[arg-type]
        stars,
        flat=flat,
        planted_offset_vu=offset_vu,
        proper_motion=proper_motion,
    )


def _small_angle_los(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the line-of-sight lookup by one that reads RA and Dec as small angles."""

    def los(obs: object, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        vectors = np.stack([ra, dec, np.ones_like(ra)], axis=-1)
        unit: np.ndarray = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
        return unit

    monkeypatch.setattr(twin, '_camera_los', los)


def test_a_star_is_drawn_at_the_flat_camera_position_of_its_line_of_sight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry's position is the flat projection, without an offset or distortion in it."""
    _small_angle_los(monkeypatch)
    star = _Star(v=480.0, u=530.0, ra_pm=0.002, dec_pm=-0.003)
    (entry,) = _place([star], offset_vu=(5.0, -3.0))
    assert (entry['v'], entry['u']) == (470.0, 520.0)


def test_a_star_keeps_its_name_magnitude_and_spectral_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry carries the catalog's identity, magnitude, and class."""
    _small_angle_los(monkeypatch)
    (entry,) = _place([_Star(v=500.0, u=500.0, ra_pm=0.0, dec_pm=0.0, vmag=7.123)])
    assert entry['name'] == 'UCAC4-7'
    assert entry['vmag'] == 7.12
    assert entry['spectral_class'] == 'K0'


def test_a_star_with_no_class_leaves_the_key_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog star without a spectral class takes the scene's default."""
    _small_angle_los(monkeypatch)
    (entry,) = _place([_Star(v=500.0, u=500.0, ra_pm=0.0, dec_pm=0.0, spectral_class=None)])
    assert 'spectral_class' not in entry


def test_a_star_the_real_frame_shows_off_the_frame_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star is kept by where the real frame shows it, which is its prediction plus the offset."""
    _small_angle_los(monkeypatch)
    inside = _Star(v=2.0, u=500.0, ra_pm=0.0, dec_pm=0.0, unique_number=1)
    pushed_out = _Star(v=2.0, u=500.0, ra_pm=0.0, dec_pm=0.0, unique_number=2)
    assert [e['name'] for e in _place([inside], offset_vu=(-1.0, 0.0))] == ['UCAC4-1']
    assert _place([pushed_out], offset_vu=(-3.0, 0.0)) == []


def test_proper_motion_chooses_the_catalog_position(monkeypatch: pytest.MonkeyPatch) -> None:
    """With proper motion off a star is placed by its epoch position."""
    _small_angle_los(monkeypatch)
    star = _Star(v=500.0, u=500.0, ra_pm=0.001, dec_pm=0.0, ra=0.002, dec=0.0)
    (entry,) = _place([star], proper_motion=False)
    assert entry['u'] == 520.0


def test_a_scene_with_no_stars_has_no_entries() -> None:
    """Without a star in the frame the star list is empty and no star is projected."""
    assert _place([]) == []


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_twin_with_a_planted_offset_is_navigated_back_to_it() -> None:
    """The twin of a real star frame, planted at (5, -3) px, navigates back to that offset."""
    real = load_real_frame(RealFrame(**_STAR_FRAME), config=DEFAULT_CONFIG)
    written = build_twin_scene(
        real,
        RealFrame(**_STAR_FRAME),
        config=DEFAULT_CONFIG,
        planted_offset_vu=_PLANTED_OFFSET,
    )
    scene = written.scene
    scene['scene_name'] = 'twin_test'
    scene['schema_version'] = 2
    validate_sim_params(scene)
    assert len(scene['stars']) > 10
    obs = ObsSim.from_file('/tmp/twin_test.yaml', sim_params=scene)
    result = NavOrchestrator(
        build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques='*'
    ).navigate(obs)
    assert result.offset_px is not None
    error = math.hypot(
        result.offset_px[0] - _PLANTED_OFFSET[0], result.offset_px[1] - _PLANTED_OFFSET[1]
    )
    print(f'{len(scene["stars"])} stars, offset {result.offset_px}, error {error:.4f} px')
    assert error <= _RECOVERY_TOLERANCE_PX


def test_a_body_only_in_the_padding_is_not_reported_as_undrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a body that overlaps the detector is named, and rings follow the bodies."""
    inside = {'name': 'inside'}
    padding = {'name': 'padding'}
    monkeypatch.setattr(
        twin, 'bodies_in_extfov', lambda obs, config: [('TITAN', inside), ('RHEA', padding)]
    )
    monkeypatch.setattr(twin, 'rings_in_view', lambda obs, config: True)
    obs = SimpleNamespace(inventory_body_in_fov=lambda entry: entry is inside)
    assert twin.undrawn_in_view(obs, DEFAULT_CONFIG) == ['TITAN', 'rings']  # type: ignore[arg-type]
