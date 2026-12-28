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
from pathlib import Path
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
    image_scope,
    load_default_and_user_config,
)
from spindoctor.config.program_names import SD_CREATE_SIM_TWIN
from spindoctor.dataset import dataset_name_to_class, dataset_names
from spindoctor.dataset.dataset import DataSet, ImageFile
from spindoctor.obs.sim_real_frame import read_image_file
from spindoctor.sim.scene.io import save_sim_scene
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin import build_twin_scene
from spindoctor.support.misc import log_run_environment

PROGRAM_NAME = SD_CREATE_SIM_TWIN
"""Program identity: selects the main log directory and the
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
                  the real image: it sets the image as its real frame, holds the camera's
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
        the twin looks like the real image; an image that has no usable offset gets a zero one.
        Without it every twin plants a zero offset.""",
    )

    # Output
    output_group = cmdparser.add_argument_group('Output')
    output_group.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help="""Directory for the scene files, one <image name>.yaml per image.
        It is created if it does not exist.""",
    )

    # Dataset selection
    DATASET.add_selection_arguments(cmdparser)

    add_logging_arguments(cmdparser, has_image_logger=False)

    return cmdparser.parse_args(command_list[1:])


def planted_offset(
    pointing_source: PointingSource | None, image_file: ImageFile
) -> tuple[tuple[float, float], str | None]:
    """The pointing error a twin plants: the image's navigated offset, or zero.

    Parameters:
        pointing_source: Where the navigation records are read, or None to plant zero for
            every image.
        image_file: The image.

    Returns:
        The ``(dv, du)`` offset in pixels, and, when the records were asked for and the
        image has no record or its record has no usable offset, the reason the offset is
        zero (None otherwise).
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
        output_dir: The directory for the scene file.

    Returns:
        The scene file's path, ``<image name>.yaml`` in the directory.

    Raises:
        ValueError: If the dataset did not give the image a name.
    """
    image_name = image_file.image_name
    if image_name is None:
        raise ValueError(
            f'dataset {dataset_name!r} did not give an image name for {image_file.image_file_name}'
        )
    real_frame = RealFrame(dataset=dataset_name, image=image_name)
    # The navigation-record reader and the frame loader log through the image logger, so the
    # whole image's work runs inside one image scope, as every per-image program's does.
    with image_scope():
        offset, reason = planted_offset(pointing_source, image_file)
        if reason is not None:
            MAIN_LOGGER.warning('%s: planting a zero offset: %s', image_name, reason)
        obs = read_image_file(image_file, dataset_name=dataset_name, config=config)
        twin = build_twin_scene(
            obs,
            real_frame,
            config=config,
            planted_offset_vu=offset,
            # Without a usable navigation record, the real frame's pointing error is
            # unknown, and the ring brightness fit keeps wider margins around rings and
            # bodies.
            planted_offset_known=pointing_source is not None and reason is None,
        )
        for note in twin.notes:
            MAIN_LOGGER.warning('%s: %s', image_name, note)
        if twin.undrawn:
            MAIN_LOGGER.warning(
                '%s: in view and not drawn by the twin: %s', image_name, ', '.join(twin.undrawn)
            )
        path = output_dir / f'{image_name}.yaml'
        save_sim_scene(twin.scene, path)
        MAIN_LOGGER.info(
            '%s: wrote %s (%d stars, %d bodies, planted offset (%.3f, %.3f))',
            image_name,
            path.as_posix(),
            len(twin.scene['stars']),
            len(twin.scene.get('bodies', [])),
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
                    # Each twin is its own image's work without cross-image state, so one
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
