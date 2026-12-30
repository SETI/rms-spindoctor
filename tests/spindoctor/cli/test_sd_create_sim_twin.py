"""Tests for the ``sd_create_sim_twin`` program: its arguments, names, and planted offsets."""

from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath

from spindoctor.cli import sd_create_sim_twin
from spindoctor.cli.reproj.pointing_source import FilePointingSource
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.dataset.dataset import ImageFile
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin import TwinScene


def _image(
    name: str = 'N1634226853_1_CALIB',
    record: dict[str, Any] | None = None,
    *,
    image_name: str | None = 'N1634226853',
) -> ImageFile:
    """An image whose files carry ``name``, whose dataset calls it ``image_name``, and whose
    navigation record is ``record``."""
    return ImageFile(
        image_file_url=FCPath(f'/holdings/{name}.IMG'),
        label_file_url=FCPath(f'/holdings/{name}.lblx'),
        results_path_stub=f'COISS_2xxx/{name}',
        nav_record=record,
        image_name=image_name,
    )


def test_the_output_directory_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    """A run without an output directory is refused with a message that gives the option."""
    with pytest.raises(SystemExit):
        sd_create_sim_twin.parse_args(['coiss_saturn', 'N1634226853'])
    assert '--output-dir' in capsys.readouterr().err


def test_the_arguments_carry_the_dataset_selection_and_the_two_directories() -> None:
    """The dataset's own selection arguments are accepted beside the program's."""
    arguments = sd_create_sim_twin.parse_args(
        ['coiss_saturn', 'N1634226853', '--output-dir', 'out', '--nav-results-root', 'results']
    )
    assert arguments.img_name == [['N1634226853']]
    assert arguments.output_dir == 'out'
    assert arguments.nav_results_root == 'results'


def test_navigation_results_are_off_unless_named() -> None:
    """Without the option no navigation results root is read."""
    arguments = sd_create_sim_twin.parse_args(['coiss_saturn', '--output-dir', 'out'])
    assert arguments.nav_results_root is None


def test_an_unknown_dataset_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown dataset name is refused with a list of the valid ones."""
    with pytest.raises(SystemExit):
        sd_create_sim_twin.parse_args(['not_a_dataset', '--output-dir', 'out'])
    assert 'Unknown dataset "not_a_dataset"' in capsys.readouterr().out


def test_with_no_navigation_results_every_offset_is_zero() -> None:
    """A run that has no results root plants zero and has no reason to report."""
    assert sd_create_sim_twin.planted_offset(None, _image()) == ((0.0, 0.0), None)


def test_a_usable_navigated_offset_is_planted() -> None:
    """A successful record's offset is the planted error."""
    image = _image(record={'status': 'success', 'offset': [4.5, -3.25]})
    offset, reason = sd_create_sim_twin.planted_offset(FilePointingSource(None), image)
    assert offset == (4.5, -3.25)
    assert reason is None


def test_a_failed_navigation_plants_zero_and_says_why() -> None:
    """A record of a navigation that did not succeed does not supply an offset."""
    image = _image(record={'status': 'failed', 'offset': [4.5, -3.25]})
    offset, reason = sd_create_sim_twin.planted_offset(FilePointingSource(None), image)
    assert offset == (0.0, 0.0)
    assert reason == 'the navigation record has no usable offset (navigation_did_not_succeed)'


def test_a_record_without_an_offset_plants_zero_and_says_why() -> None:
    """A successful record that does not hold an offset plants zero."""
    image = _image(record={'status': 'success'})
    offset, reason = sd_create_sim_twin.planted_offset(FilePointingSource(None), image)
    assert offset == (0.0, 0.0)
    assert reason == 'the navigation record has no usable offset (missing_offset_key)'


def test_an_image_nothing_navigated_plants_zero_and_says_why(tmp_path: Path) -> None:
    """Without a record under the root, the offset is zero."""
    offset, reason = sd_create_sim_twin.planted_offset(
        FilePointingSource(FCPath(tmp_path)), _image()
    )
    assert offset == (0.0, 0.0)
    assert reason == 'the navigation record has no usable offset (no_metadata)'


def test_a_twin_is_written_to_a_file_named_for_the_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One scene file, named for the image, holds what the generator returned."""
    scene = {
        'instrument': 'coiss_calib_wac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'real_frame': {'dataset': 'coiss_saturn', 'image': 'N1634226853'},
        'stars': [],
    }
    seen: dict[str, Any] = {}

    def build(
        obs: object,
        real_frame: RealFrame,
        *,
        config: object,
        planted_offset_vu: Any,
        planted_offset_known: bool,
    ) -> Any:
        seen['offset'] = planted_offset_vu
        seen['known'] = planted_offset_known
        return TwinScene(scene=scene, undrawn=['TITAN', 'rings'], notes=[])

    monkeypatch.setattr(sd_create_sim_twin, 'read_image_file', lambda *args, **kwargs: object())
    monkeypatch.setattr(sd_create_sim_twin, 'build_twin_scene', build)
    image = _image(record={'status': 'success', 'offset': [1.0, 2.0]})
    path = sd_create_sim_twin.write_twin(
        image,
        dataset_name='coiss_saturn',
        config=DEFAULT_CONFIG,
        pointing_source=FilePointingSource(None),
        output_dir=tmp_path,
    )
    assert path == tmp_path / 'N1634226853.yaml'
    assert load_sim_scene(path)['real_frame'] == {'dataset': 'coiss_saturn', 'image': 'N1634226853'}
    assert seen['offset'] == (1.0, 2.0)
    assert seen['known'] is True
    assert 'in view and not drawn by the twin: TITAN, rings' in capsys.readouterr().out


def test_a_missing_navigation_record_gives_a_zero_offset_twin_under_strict_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, strict_log_scope: None
) -> None:
    """The record reader logs through the image logger, so it runs inside an image scope."""
    scene = {
        'instrument': 'coiss_calib_wac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'real_frame': {'dataset': 'coiss_saturn', 'image': 'N1634226853'},
        'stars': [],
    }
    seen: dict[str, Any] = {}

    def build(
        obs: object,
        real_frame: RealFrame,
        *,
        config: object,
        planted_offset_vu: Any,
        planted_offset_known: bool,
    ) -> Any:
        seen['offset'] = planted_offset_vu
        seen['known'] = planted_offset_known
        return TwinScene(scene=scene, undrawn=[], notes=[])

    monkeypatch.setattr(sd_create_sim_twin, 'read_image_file', lambda *args, **kwargs: object())
    monkeypatch.setattr(sd_create_sim_twin, 'build_twin_scene', build)
    path = sd_create_sim_twin.write_twin(
        _image(),
        dataset_name='coiss_saturn',
        config=DEFAULT_CONFIG,
        pointing_source=FilePointingSource(FCPath(tmp_path / 'results')),
        output_dir=tmp_path,
    )
    assert path.exists()
    assert seen['offset'] == (0.0, 0.0)
    assert seen['known'] is False


def test_an_image_its_dataset_gave_no_name_is_refused(tmp_path: Path) -> None:
    """An image built without the dataset's name for it cannot be given a twin."""
    with pytest.raises(
        ValueError, match=r'did not give an image name for N1634226853_1_CALIB\.IMG'
    ):
        sd_create_sim_twin.write_twin(
            _image(image_name=None),
            dataset_name='coiss_saturn',
            config=DEFAULT_CONFIG,
            pointing_source=None,
            output_dir=tmp_path,
        )
