#!/usr/bin/env python3
################################################################################
# sd_create_sim_twin.py
#
# Top-level driver for simulated twins. Enumerates images via datasets and writes
# one scene file per image: the scene of the image's simulated twin.
################################################################################

import argparse
import os
import sys
import traceback
from pathlib import Path, PurePosixPath
from typing import cast

from filecache import FileCache

# Make CLI runnable from source tree with
#    python src/package
package_source_path = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, package_source_path)

from spindoctor.cli.logging_args import add_logging_arguments, reporting_configuration_errors
from spindoctor.cli.reproj.pointing_source import PointingSource, build_pointing_source
from spindoctor.config import (
    DEFAULT_CONFIG,
    MAIN_LOGGER,
    Config,
    build_run_logging,
    load_default_and_user_config,
)
from spindoctor.config.program_names import SD_CREATE_SIM_TWIN
from spindoctor.dataset import dataset_name_to_class, dataset_names
from spindoctor.dataset.dataset import DataSet, ImageFile
from spindoctor.obs.sim_real_frame import load_real_frame, select_image_files
from spindoctor.sim.scene.io import save_sim_scene
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin import build_twin_scene
from spindoctor.support.misc import log_run_environment

PROGRAM_NAME = SD_CREATE_SIM_TWIN
"""Program identity: names the main log directory and the
``deployment.logging.programs`` configuration block for this program."""

DATASET: DataSet | None = None
DATASET_NAME: str | None = None


def parse_args(command_list: list[str]) -> argparse.Namespace:
    global DATASET
    global DATASET_NAME

    if len(command_list) < 1:
        print('Usage: sd_create_sim_twin <dataset_name> [args]')
        sys.exit(1)

    DATASET_NAME = command_list[0].lower()

    if DATASET_NAME not in dataset_names():
        print(f'Unknown dataset "{DATASET_NAME}"')
        print(f'Valid datasets are: {", ".join(dataset_names())}')
        print('Usage: sd_create_sim_twin <dataset_name> [args]')
        sys.exit(1)

    DATASET = dataset_name_to_class(DATASET_NAME)()

    cmdparser = argparse.ArgumentParser(
        description='Simulated Twin Scene Writer',
        epilog="""Writes one scene file per selected image. The scene is the simulated twin of
                  the real image: it names the image as its real frame, holds the camera's
                  settings and the catalog stars in the image's field of view, and plants
                  a pointing error of zero or of the image's navigated offset.""",
    )

    # Environment
    environment_group = cmdparser.add_argument_group('Environment')
    environment_group.add_argument(
        '--config-file',
        action='append',
        default=None,
        help="""The configuration file(s) to use to override default settings;
        may be specified multiple times. If not provided, attempts to load
        ./nav_default_config.yaml if present.""",
    )
    environment_group.add_argument(
        '--nav-results-root',
        type=str,
        default=None,
        help="""Root directory for prior navigation metadata files (_metadata.json). When
        given, each image's navigated offset becomes its twin's planted pointing error, so
        the twin looks like the real image; an image with no usable offset gets a zero one.
        Without it every twin plants a zero offset.""",
    )

    # Output
    output_group = cmdparser.add_argument_group('Output')
    output_group.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help="""Directory the scene files are written to, one <image name>.yaml per image.
        It is created if it does not exist.""",
    )

    # Dataset selection
    DATASET.add_selection_arguments(cmdparser)

    add_logging_arguments(cmdparser, has_image_logger=False)

    return cmdparser.parse_args(command_list[1:])


def selection_name(dataset_name: str, image_file: ImageFile, *, config: Config) -> str:
    """The name that selects one image from its dataset, as a user types it.

    The image's file name is not always that name: a calibrated Cassini image's file name
    carries suffixes that the selection does not take.  The candidates are the file's stem
    and then the stem with its last underscore-separated part dropped, again and again; the
    name is the first candidate that selects this one image and no other.

    Parameters:
        dataset_name: The dataset's selection name.
        image_file: The image.
        config: The configuration.

    Returns:
        The image name.

    Raises:
        ValueError: If no candidate selects this one image.
    """
    stem = PurePosixPath(image_file.image_file_name).stem
    candidates = [stem]
    while '_' in candidates[-1]:
        candidates.append(candidates[-1].rsplit('_', 1)[0])
    for candidate in candidates:
        selected = select_image_files(
            RealFrame(dataset=dataset_name, image=candidate), config=config
        )
        if len(selected) == 1 and selected[0].label_file_url == image_file.label_file_url:
            return candidate
    raise ValueError(
        f'no image name selects {image_file.image_file_name} alone: tried {candidates}'
    )


def planted_offset(
    pointing_source: PointingSource | None, image_file: ImageFile
) -> tuple[tuple[float, float], str | None]:
    """The pointing error a twin plants: the image's navigated offset, or zero.

    Parameters:
        pointing_source: Where the navigation records are read, or None to plant zero for
            every image.
        image_file: The image.

    Returns:
        The ``(dv, du)`` offset in pixels, and the reason the offset is zero when the
        records were asked for and the image's gives none, which includes an image no
        record exists for (None otherwise).
    """
    if pointing_source is None:
        return (0.0, 0.0), None
    selection = pointing_source.load_pointing(image_file)
    if selection.offset is None:
        return (0.0, 0.0), f'the navigation record has no usable offset ({selection.reason})'
    return (float(selection.offset[0]), float(selection.offset[1])), None


def write_twin(
    image_file: ImageFile,
    *,
    dataset_name: str,
    config: Config,
    pointing_source: PointingSource | None,
    output_dir: Path,
) -> Path:
    """Write the scene file of one image's twin.

    Parameters:
        image_file: The image.
        dataset_name: The dataset's selection name.
        config: The configuration.
        pointing_source: Where the navigation records are read, or None for a zero offset.
        output_dir: The directory the scene file goes in.

    Returns:
        The scene file's path, ``<image name>.yaml`` in the directory.
    """
    image_name = selection_name(dataset_name, image_file, config=config)
    real_frame = RealFrame(dataset=dataset_name, image=image_name)
    offset, reason = planted_offset(pointing_source, image_file)
    if reason is not None:
        MAIN_LOGGER.warning('%s: planting a zero offset: %s', image_name, reason)
    obs = load_real_frame(real_frame, config=config)
    twin = build_twin_scene(obs, real_frame, config=config, planted_offset_vu=offset)
    for note in twin.notes:
        MAIN_LOGGER.warning('%s: %s', image_name, note)
    if twin.undrawn:
        MAIN_LOGGER.warning(
            '%s: in view and not drawn by the twin: %s', image_name, ', '.join(twin.undrawn)
        )
    path = output_dir / f'{image_name}.yaml'
    save_sim_scene(twin.scene, path)
    MAIN_LOGGER.info(
        '%s: wrote %s (%d stars, planted offset (%.3f, %.3f))',
        image_name,
        path.as_posix(),
        len(twin.scene['stars']),
        offset[0],
        offset[1],
    )
    return path


def main() -> None:
    command_list = sys.argv[1:]
    arguments = parse_args(command_list)

    # Read configuration files
    with reporting_configuration_errors():
        load_default_and_user_config(arguments, DEFAULT_CONFIG)
    with reporting_configuration_errors():
        build_run_logging(PROGRAM_NAME, arguments, DEFAULT_CONFIG)

    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    MAIN_LOGGER.info('Starting simulated twin generation')
    MAIN_LOGGER.info('Dataset: %s', DATASET_NAME)
    MAIN_LOGGER.info('Output directory: %s', output_dir.as_posix())
    log_run_environment(MAIN_LOGGER, command_list)

    assert DATASET is not None
    dataset_name = cast(str, DATASET_NAME)
    pointing_source: PointingSource | None = None
    if arguments.nav_results_root is not None:
        nav_results_root = FileCache(None).new_path(arguments.nav_results_root)
        MAIN_LOGGER.info('Nav results root: %s', nav_results_root.as_posix())
        pointing_source = build_pointing_source(nav_results_root, results_index_db_url=None)
    else:
        MAIN_LOGGER.info('No nav results root: every twin plants a zero offset')

    n_done = 0
    n_failed = 0
    try:
        for imagefiles in DATASET.yield_image_files_from_arguments(arguments):
            for image_file in imagefiles.image_files:
                label_url = image_file.label_file_url.as_posix()
                try:
                    write_twin(
                        image_file,
                        dataset_name=dataset_name,
                        config=DEFAULT_CONFIG,
                        pointing_source=pointing_source,
                        output_dir=output_dir,
                    )
                except Exception as exc:
                    # Each twin is its own image's work with no cross-image state, so one
                    # image's failure is that image's failure and not the run's.
                    MAIN_LOGGER.exception(
                        'Failed to write the twin of %s: %s',
                        label_url,
                        exc,
                        stacktrace=False,
                        more=traceback.format_exc(),
                    )
                    n_failed += 1
                    continue
                n_done += 1
    finally:
        if pointing_source is not None:
            pointing_source.close()
    MAIN_LOGGER.info('Twin pass complete: %d written, %d failed', n_done, n_failed)
    if n_failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
