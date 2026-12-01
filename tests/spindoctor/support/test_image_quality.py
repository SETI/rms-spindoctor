"""Tests for ``spindoctor.support.image_quality`` helpers."""

import numpy as np
import pytest

from spindoctor.support.image_quality import (
    cosmic_ray_mask,
    grow_cosmic_ray_hits,
    saturation_mask,
)


def test_saturation_mask_threshold() -> None:
    """Pixels at or above full_well_dn are flagged."""
    image = np.array([[0.0, 50.0], [4095.0, 4096.0]], np.float64)
    mask = saturation_mask(image, full_well_dn=4095.0)
    assert mask[1, 0]
    assert mask[1, 1]
    assert not mask[0, 0]
    assert not mask[0, 1]


def test_saturation_mask_rejects_non_2d() -> None:
    """3-D input raises TypeError."""
    image = np.zeros((4, 4, 4), np.float64)
    with pytest.raises(TypeError, match='2-D'):
        saturation_mask(image, full_well_dn=4095.0)


def test_cosmic_ray_mask_finds_planted_spike() -> None:
    """A single bright pixel above 5 sigma is flagged."""
    rng = np.random.default_rng(seed=12345)
    image = rng.standard_normal(size=(64, 64))
    image[20, 30] = 50.0  # 50-sigma spike
    mask = cosmic_ray_mask(image, image_noise_sigma=1.0)
    assert mask[20, 30]
    # Background pixels should not be flagged.
    assert not mask[0, 0]


def test_cosmic_ray_mask_below_threshold_not_flagged() -> None:
    """A spike below 5 sigma is not flagged."""
    image = np.zeros((16, 16), np.float64)
    image[5, 5] = 4.0  # below 5-sigma at sigma=1
    mask = cosmic_ray_mask(image, image_noise_sigma=1.0)
    assert not mask[5, 5]


def test_cosmic_ray_mask_rejects_non_positive_sigma() -> None:
    """Non-positive image_noise_sigma raises ValueError."""
    image = np.zeros((4, 4), np.float64)
    with pytest.raises(ValueError, match='positive'):
        cosmic_ray_mask(image, image_noise_sigma=0.0)


def test_cosmic_ray_mask_rejects_non_2d() -> None:
    """3-D input raises TypeError."""
    image = np.zeros((4, 4, 4), np.float64)
    with pytest.raises(TypeError, match='2-D'):
        cosmic_ray_mask(image, image_noise_sigma=1.0)


def test_cosmic_ray_mask_flags_no_read_line_between_lost_lines() -> None:
    """A read line between two lost lines is measured against its own pixels.

    Every other line of a 100 DN frame is lost and filled with 0.0, so six of the nine
    pixels around each read pixel are fill and their median is 0.0.
    """
    image = np.full((16, 16), 100.0)
    missing = np.zeros(image.shape, dtype=bool)
    missing[::2, :] = True
    image[missing] = 0.0
    mask = cosmic_ray_mask(image, image_noise_sigma=1.0, missing_mask=missing)
    assert not mask.any()


def _track_frame() -> tuple[np.ndarray, np.ndarray]:
    """Build a dark frame with a bright track three pixels tall and its detector mask.

    Returns:
        The image and the mask ``cosmic_ray_mask`` makes of it.
    """
    image = np.random.default_rng(1065).normal(size=(60, 60))
    image[30:33, 10:40] = 5000.0
    return image, cosmic_ray_mask(image, image_noise_sigma=1.0)


def test_cosmic_ray_mask_flags_only_the_ends_of_a_wide_track() -> None:
    """The detector flags a three-pixel-tall track at its ends, not along it."""
    _, hits = _track_frame()
    assert int(hits.sum()) == 4


def test_grow_cosmic_ray_hits_covers_a_wide_track_whole() -> None:
    """Growth from the flagged ends covers every pixel of the track."""
    image, hits = _track_frame()
    grown = grow_cosmic_ray_hits(
        image, hits, background=0.0, floor=5.0, fraction=0.5, max_region_px=1000
    )
    assert bool(grown[30:33, 10:40].all())


def test_grow_cosmic_ray_hits_leaves_the_background_alone() -> None:
    """Growth stays inside the track."""
    image, hits = _track_frame()
    grown = grow_cosmic_ray_hits(
        image, hits, background=0.0, floor=5.0, fraction=0.5, max_region_px=1000
    )
    assert int(grown.sum()) == 90


def test_grow_cosmic_ray_hits_stops_at_a_dimmer_body() -> None:
    """A body touching the track, dimmer than half its excess, is not grown into."""
    image, hits = _track_frame()
    image[33:50, 10:40] = 300.0
    grown = grow_cosmic_ray_hits(
        image, hits, background=0.0, floor=5.0, fraction=0.5, max_region_px=1000
    )
    assert not bool(grown[33:50, 10:40].any())


def test_grow_cosmic_ray_hits_keeps_a_region_without_a_flag() -> None:
    """A bright region without a flagged pixel is not grown."""
    image, hits = _track_frame()
    image[5:10, 5:10] = 300.0
    grown = grow_cosmic_ray_hits(
        image, hits, background=0.0, floor=5.0, fraction=0.5, max_region_px=1000
    )
    assert not bool(grown[5:10, 5:10].any())


def test_grow_cosmic_ray_hits_leaves_a_body_sized_region_alone() -> None:
    """A bright region larger than the cap is a body and keeps its flags only."""
    image, hits = _track_frame()
    grown = grow_cosmic_ray_hits(
        image, hits, background=0.0, floor=5.0, fraction=0.5, max_region_px=50
    )
    assert int(grown.sum()) == 4
