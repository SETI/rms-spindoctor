"""Spec-first tests for the PDS4 global index files and their LIDs (phase 2).

Contract under test (docs/user_guide/user_guide_pds4_bundle.rst "Summary Pass" /
"Summary Pass Outputs" and docs/dev_guide/dev_guide_pds4.rst "Pipeline overview"):
``generate_global_index_files`` scans ``data/`` for ``*_supplemental.txt`` files
and writes ``miscellaneous/global_bodies_index.tab`` (one row per
image/body) and ``global_rings_index.tab`` (one row per image with ring
backplanes), with min/max columns for each configured backplane type, each
written in the format its unit calls for, plus their labels.  Every template a
generator renders is required: the drivers check the ones their dataset declares
before processing anything, so one that is missing raises here rather than being
passed over.

Both generators recover the original image name from each on-disk product stem
via ``DataSet.pds4_lid_part_to_image_name`` before building LIDs, so the stem
(which is already in LID-part form) is not fed back through the image-name
transform.  This is what keeps the inventory LIDVIDs and global-index LIDs
matching the product labels' DATA_LID.
"""

import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath
from tests.packaged_sections import plane_entry

from spindoctor.cli.pds4.global_index import generate_global_index_files
from spindoctor.cli.pds4.index_columns import IndexValueFormat
from spindoctor.config import DEFAULT_CONFIG, MAIN_LOGGER
from spindoctor.config.sections_products import PlaneEntry

from .conftest import (
    BROKEN_TEMPLATE,
    DEFAULT_BUNDLE_NAME,
    GLOBAL_INDEX_TEMPLATE,
    PLUMBING_RING_TARGET,
    BundleEnv,
    make_bundle_env,
    read_csv_rows,
    read_index_rows,
    ring_metadata,
    run_collections,
    touch_label,
    write_supplemental,
    write_templates,
)

BODY_STATS = {
    'MOON_A': {'backplanes': {'latitude': {'min': 1.234567891, 'max': 2, 'units': 'deg'}}}
}
"""A body's statistics, in the unit the default configuration's latitude plane takes."""
RING_STATS = ring_metadata({'radius': {'min': 81000.0, 'max': 125000.987654, 'units': 'km'}})
"""Ring statistics, in the unit the default configuration's radius plane takes."""


def _run_global_index(env: BundleEnv) -> int:
    """Run generate_global_index_files against the environment's bundle root.

    Parameters:
        env: The hermetic bundle environment to process.

    Returns:
        The number of index labels that could not be rendered.
    """
    return generate_global_index_files(
        FCPath(env.bundle_results_root), env.dataset.as_dataset(), MAIN_LOGGER
    ).failed_labels


def _index_env(
    tmp_path: Path,
    *,
    bodies: list[PlaneEntry] | None = None,
    rings: list[PlaneEntry] | None = None,
) -> BundleEnv:
    """Build an environment with body/ring backplane types configured.

    Parameters:
        tmp_path: Base temporary directory.
        bodies: ``config.products.backplanes.bodies`` entries, each as ``plane_entry``
            builds one.  When None, a 'latitude' in radians and a 'resolution' in
            kilometers per pixel.
        rings: ``config.products.backplanes.rings`` entries on the same terms.  When
            None, a 'radius' in kilometers.

    Returns:
        A :class:`BundleEnv` whose config lists those backplanes.
    """
    if bodies is None:
        bodies = [
            plane_entry('latitude', 'rad'),
            plane_entry('resolution', 'km/pixel'),
        ]
    if rings is None:
        rings = [plane_entry('radius', 'km')]
    return make_bundle_env(tmp_path, bodies=bodies, rings=rings)


def _write_image(
    data_dir: Path,
    stub: str,
    *,
    bodies: dict[str, Any] | None = None,
    rings: dict[str, Any] | None = None,
) -> Path:
    """Write what the labels pass leaves for one image the index is to have rows for.

    The tables index the images the data inventory lists, which are the data labels in
    the data tree, so the image gets a data label beside its supplemental file.

    Parameters:
        data_dir: The bundle's ``data`` directory.
        stub: The image's path stub.
        bodies: ``backplanes.bodies`` payload keyed by body name.
        rings: ``backplanes.rings`` payload.

    Returns:
        The path of the supplemental file.
    """
    touch_label(data_dir, stub)
    return write_supplemental(data_dir, stub, bodies=bodies, rings=rings)


MISCELLANEOUS = f'urn:nasa:pds:{DEFAULT_BUNDLE_NAME}:miscellaneous'
"""The miscellaneous collection's LID, which each index product's LID begins with."""

RING_LONGITUDE_ENTRY = next(
    entry for entry in DEFAULT_CONFIG.products.backplanes.rings if entry.name == 'ring_longitude'
)
"""The shipped ring longitude plane, whose index block gives it two wrapped columns."""

UNRECORDED_COLUMNS = (
    'rings:minimum_inertial_ring_longitude',
    'rings:maximum_inertial_ring_longitude',
    'rings:minimum_incidence_angle',
    'rings:maximum_incidence_angle',
    'rings:mean_incidence_angle',
)
"""The rings table's columns of values that backplanes an earlier version generated lack."""


def test_values_the_backplanes_do_not_record_give_missing_cells(tmp_path: Path) -> None:
    """A wrapped arc and an incidence range the metadata does not record are missing cells.

    Backplanes an earlier version generated record the ring longitude's plain range alone
    and the incidence angle at the ring center alone.  The image is indexed like any
    other, and each of the five cells holds the masked value in degrees' format.
    """
    env = _index_env(tmp_path, rings=[RING_LONGITUDE_ENTRY])
    rings = {
        'target': PLUMBING_RING_TARGET,
        'incidence_angle': {'value': 45.0, 'units': 'deg'},
        'backplanes': {'ring_longitude': {'min': 10.0, 'max': 20.0, 'units': 'deg'}},
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', rings=rings)
    _run_global_index(env)
    header, row = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert [row[header.index(name)] for name in UNRECORDED_COLUMNS] == ['-999.000'] * 5


INCIDENCE_COLUMNS = (
    'rings:minimum_incidence_angle',
    'rings:maximum_incidence_angle',
    'rings:mean_incidence_angle',
)
"""The rings table's columns of the incidence angle's least, greatest and mean."""


def test_a_partial_incidence_block_gives_each_member_it_records(tmp_path: Path) -> None:
    """Each member of the incidence angle is written on its own, the others missing.

    A block recording its mean alone, and no unit, is indexed like any other: the mean is
    written, and the least and the greatest are missing cells.
    """
    env = _index_env(tmp_path)
    rings = {**RING_STATS, 'incidence_angle': {'mean': 45.125}}
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', rings=rings)
    _run_global_index(env)
    header, row = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert [row[header.index(name)] for name in INCIDENCE_COLUMNS] == [
        '-999.000',
        '-999.000',
        '45.125',
    ]


BODY_LONGITUDE_ENTRY = next(
    entry for entry in DEFAULT_CONFIG.products.backplanes.bodies if entry.name == 'body_longitude'
)
"""The shipped body longitude plane, whose index block gives it two wrapped columns."""

BODY_ARC_COLUMNS = ('minimum_wrapped_body_longitude', 'maximum_wrapped_body_longitude')
"""The bodies table's columns of the arc of longitude a body covers."""


def test_a_body_s_arc_is_stated_where_recorded_and_missing_where_not(tmp_path: Path) -> None:
    """A body's arc across its prime meridian is stated; an older body's is missing.

    The first image's body records the arc from 350 degrees across the prime meridian to
    10, which its row states as recorded.  The second's, from backplanes an earlier
    version generated, records its plain range alone, and its row's two arc cells hold
    the masked value in degrees' format.
    """
    env = _index_env(tmp_path, bodies=[BODY_LONGITUDE_ENTRY])
    plain = {'min': 0.5, 'max': 359.5, 'units': 'deg'}
    crossing = {**plain, 'wrapped_min': 350.0, 'wrapped_max': 10.0}
    data_dir = env.bundle_dir / 'data'
    _write_image(
        data_dir,
        'shard0/1111111111n',
        bodies={'MOON_A': {'backplanes': {'body_longitude': crossing}}},
    )
    _write_image(
        data_dir, 'shard0/2222222222w', bodies={'MOON_A': {'backplanes': {'body_longitude': plain}}}
    )
    _run_global_index(env)
    header, *rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    arcs = [[row[header.index(name)] for name in BODY_ARC_COLUMNS] for row in rows]
    assert arcs[0] == ['350.000', '10.000']
    assert arcs[1] == ['-999.000', '-999.000']


def _primary_members(env: BundleEnv) -> list[str]:
    """Return the LIDVIDs the miscellaneous inventory lists as its primary members.

    Parameters:
        env: The environment whose bundle's inventory is read.

    Returns:
        Each ``P`` line's LIDVID, in the inventory's order.
    """
    rows = read_csv_rows(env.bundle_dir / 'miscellaneous' / 'collection_miscellaneous.csv')
    return [lidvid for status, lidvid in rows if status == 'P']


# ---------------------------------------------------------------------------
# generate_global_index_files: tables
# ---------------------------------------------------------------------------


def test_bodies_index_header_from_configured_backplane_types(tmp_path: Path) -> None:
    """The bodies index header lists min/max columns per configured body backplane."""
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert rows[0] == [
        'pds:logical_identifier',
        'body_name',
        'file_spec',
        'pds:start_date_time',
        'pds:stop_date_time',
        'minimum_latitude',
        'maximum_latitude',
        'minimum_resolution',
        'maximum_resolution',
    ]


def test_bodies_index_one_row_per_image_body(tmp_path: Path) -> None:
    """The bodies index has one row per (image, body) pair."""
    env = _index_env(tmp_path)
    two_bodies: dict[str, Any] = {
        'MOON_A': {'backplanes': {'latitude': {'min': 1.0, 'max': 2.0, 'units': 'deg'}}},
        'MOON_B': {'backplanes': {'latitude': {'min': 3.0, 'max': 4.0, 'units': 'deg'}}},
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=two_bodies)
    _write_image(env.bundle_dir / 'data', 'shard0/2222222222w', bodies=BODY_STATS)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert len(rows) == 4
    body_names = [row[1] for row in rows[1:]]
    assert body_names == ['MOON_A', 'MOON_B', 'MOON_A']


def test_a_body_with_no_statistic_has_no_row(tmp_path: Path) -> None:
    """Of two bodies a supplemental file names, only the one with a statistic has a row.

    The other is a body the image's inventory found that shows at no pixel, so it measured
    nothing, and a row of it would say nothing.
    """
    env = _index_env(tmp_path)
    bodies = {'MOON_B': {'backplanes': {}}, **BODY_STATS}
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=bodies)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert [row[1] for row in rows[1:]] == ['MOON_A']


def test_each_field_is_as_long_as_the_longest_value_in_its_column(tmp_path: Path) -> None:
    """The table is fixed width, each field padded to the longest value in its column.

    Values under one format differ in length -- ``1.000`` and ``-12.500`` are both three
    decimals -- so a field is as long as the longest value its column holds rather than
    a length its format implies.  A statistic is right-justified in its field and text
    left-justified, a comma separates the fields, and every line ends in a line feed.
    The header line names the columns, unpadded.
    """
    env = _index_env(tmp_path, bodies=[plane_entry('latitude', 'rad')], rings=[])
    two_bodies: dict[str, Any] = {
        'A': {'backplanes': {'latitude': {'min': 1.0, 'max': 2.0, 'units': 'deg'}}},
        'MOON_B': {'backplanes': {'latitude': {'min': -12.5, 'max': 45.25, 'units': 'deg'}}},
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=two_bodies)
    _run_global_index(env)
    table = env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab'
    lid = 'urn:nasa:pds:fake_bundle:data:1111111111n'
    path = 'data/shard0/1111111111n_backplanes.lblx'
    # The exposure's start and stop, NAVIGATED_EXPOSURE, as SPICE writes them to the
    # millisecond
    times = '2004-02-07T04:25:35.585Z,2004-02-07T04:25:36.045Z'
    assert table.read_bytes().decode('ascii').splitlines(keepends=True) == [
        'pds:logical_identifier,body_name,file_spec,pds:start_date_time,pds:stop_date_time,'
        'minimum_latitude,maximum_latitude\n',
        f'{lid},A     ,{path},{times},  1.000, 2.000\n',
        f'{lid},MOON_B,{path},{times},-12.500,45.250\n',
    ]


def test_a_degrees_column_is_written_to_three_decimals(tmp_path: Path) -> None:
    """A statistic in degrees is written to a thousandth of a degree.

    The third decimal is about the last one a pixel resolves.  The plane is
    declared in radians and the column is in degrees, so the format is found by
    the unit the statistic is in rather than the one the plane was declared in.
    """
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert rows[1][5] == '1.235'
    assert rows[1][6] == '2.000'


def test_a_kilometers_column_is_written_to_one_decimal(tmp_path: Path) -> None:
    """A ring radius in kilometers is written to a tenth of a kilometer.

    At radii of order a hundred thousand kilometers a float32 plane's spacing is
    hundredths of a kilometer, so a second decimal would print noise.
    """
    env = _index_env(tmp_path)
    radii = ring_metadata({'radius': {'min': 81000.04, 'max': 125000.96, 'units': 'km'}})
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', rings=radii)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert rows[1][4] == '81000.0'
    assert rows[1][5] == '125001.0'


def test_a_degrees_per_pixel_column_keeps_a_value_far_smaller_than_one(tmp_path: Path) -> None:
    """A longitudinal resolution of order a ten-thousandth of a degree per pixel survives.

    This is the column the eight-decimal width exists for: every value in it is
    below one, so eight decimals stays within the seven significant digits a
    float32 plane carries, where a narrower fixed-point format rounds a value
    this small to one significant figure or to zero and the table then reports
    a measurement it did not make.  Both the minimum and the maximum are
    checked, since a format applied to one and not the other is the way a table
    half-rounds.
    """
    env = _index_env(tmp_path, rings=[plane_entry('longitudinal_resolution', 'rad/pixel')])
    fine = ring_metadata(
        {'longitudinal_resolution': {'min': 0.00015470, 'max': 0.00080214, 'units': 'deg/pixel'}}
    )
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', rings=fine)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert rows[1][4] == '0.00015470'
    assert rows[1][5] == '0.00080214'


def test_a_kilometers_per_pixel_column_keeps_five_figures_without_an_exponent(
    tmp_path: Path,
) -> None:
    """A resolution in kilometers per pixel keeps five figures at either end of its range.

    A column can run from under a meter per pixel close to a small body to tens
    of thousands of kilometers at a grazing limb, eight orders of magnitude that
    no fixed decimal count fits: eight decimals would print the large end
    to twelve digits of noise, and a width fit to the large end would print the
    small end as zero.  Five significant figures write both, with trailing
    zeros kept so that every value shows the same number of them.  They are
    written positionally, so a value of five or six integer digits is written
    as the integer it is rather than with a trailing point or an exponent,
    which are what a general format writes there and what a person reading
    the table would have to decode.  A zero has no magnitude to count figures
    from, and is written with the four decimals a value of one gets.
    """
    env = _index_env(tmp_path)
    resolutions: dict[str, Any] = {
        'MOON_A': {
            'backplanes': {'resolution': {'min': 0.0006, 'max': 4200.0, 'units': 'km/pixel'}}
        },
        'PLANET': {
            'backplanes': {'resolution': {'min': 70853.2, 'max': 123456.0, 'units': 'km/pixel'}}
        },
        'MOON_B': {'backplanes': {'resolution': {'min': 0.0, 'max': 1.0, 'units': 'km/pixel'}}},
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=resolutions)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert rows[1][7] == '0.00060000'
    assert rows[1][8] == '4200.0'
    assert rows[2][7] == '70853'
    assert rows[2][8] == '123456'
    assert rows[3][7] == '0.0000'


@pytest.mark.parametrize(
    ('decimals', 'significant'), [(3, 5), (None, None)], ids=['both set', 'neither set']
)
def test_an_index_value_format_sets_exactly_one_of_its_fields(
    decimals: int | None, significant: int | None
) -> None:
    """A format is a number of decimals or of significant figures, never both or neither.

    Parameters:
        decimals: The decimals field for this case.
        significant: The significant-figures field for this case.
    """
    with pytest.raises(ValueError, match='exactly one of decimals and significant'):
        IndexValueFormat(decimals=decimals, significant=significant)


@pytest.mark.parametrize(
    'value_format',
    [IndexValueFormat(decimals=3), IndexValueFormat(significant=5)],
    ids=['decimals', 'significant figures'],
)
def test_an_index_value_format_refuses_a_value_that_is_not_a_finite_number(
    value_format: IndexValueFormat,
) -> None:
    """NaN has no decimal form, so it is refused by name rather than written as ``nan``.

    Each way of writing a value is a case of its own, since each reaches the
    value by a path of its own.

    Parameters:
        value_format: The format asked to write NaN.
    """
    with pytest.raises(ValueError, match='got nan'):
        value_format.render(math.nan)


def _ring_resolution_env(tmp_path: Path) -> BundleEnv:
    """Build an environment declaring, beside the default bodies, one ring plane in rad/pixel.

    Parameters:
        tmp_path: Base temporary directory.

    Returns:
        The environment, whose ring statistic is expected in degrees per pixel.
    """
    return _index_env(tmp_path, rings=[plane_entry('longitudinal_resolution', 'rad/pixel')])


def _ring_resolution_stats(units: str) -> dict[str, Any]:
    """Build ring statistics holding one longitudinal resolution in the given unit.

    Parameters:
        units: The unit the statistic records.

    Returns:
        The ``backplanes.rings`` payload of a supplemental file.
    """
    statistic: dict[str, Any] = {'min': 1.4e-05, 'max': 3.9e-05, 'units': units}
    return ring_metadata({'longitudinal_resolution': statistic})


def test_a_supplemental_file_in_another_unit_is_refused_with_nothing_written(
    tmp_path: Path,
) -> None:
    """A supplemental file recording a plane in a unit its configuration does not give ends the run.

    Indexing it would put a column in two units.  The error names the file, the
    plane and both units and says what to regenerate, and no table is written.
    """
    env = _ring_resolution_env(tmp_path)
    _write_image(
        env.bundle_dir / 'data', 'shard0/1234567890w', rings=_ring_resolution_stats('rad/pixel')
    )
    with pytest.raises(ValueError) as excinfo:
        _run_global_index(env)
    message = str(excinfo.value)
    assert '1234567890w_supplemental.txt' in message
    assert 'the longitudinal_resolution statistic' in message
    assert 'in rad/pixel' in message
    assert 'expects deg/pixel' in message
    assert 'regenerate the backplanes, then the bundle into an empty directory' in message
    assert not (env.bundle_dir / 'miscellaneous').exists()


def test_a_supplemental_file_with_a_body_statistic_in_another_unit_is_refused(
    tmp_path: Path,
) -> None:
    """A body plane is held to its unit in the summary pass, as a ring plane is.

    The bodies are read from a member of their own, one entry per body, so a
    check that read only the rings would index this file.
    """
    env = _index_env(tmp_path)
    radians = {'MOON_A': {'backplanes': {'latitude': {'min': -1.2, 'max': 1.4, 'units': 'rad'}}}}
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=radians)
    with pytest.raises(ValueError) as excinfo:
        _run_global_index(env)
    assert 'the latitude statistic in rad where the configuration expects deg' in str(excinfo.value)


def test_a_disagreeing_supplemental_file_anywhere_is_refused_before_the_first_table(
    tmp_path: Path,
) -> None:
    """A disagreement in any supplemental file stops the run before the bodies table exists.

    Every file is read and its rows accumulated before either table is
    written, so a file that disagrees after others that agree still leaves
    nothing behind: the first file here holds a body row the bodies table
    would carry, and the second is the one refused.
    """
    env = _ring_resolution_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=BODY_STATS)
    _write_image(
        env.bundle_dir / 'data', 'shard0/2222222222w', rings=_ring_resolution_stats('rad/pixel')
    )
    with pytest.raises(ValueError, match='2222222222w_supplemental'):
        _run_global_index(env)
    assert not (env.bundle_dir / 'miscellaneous').exists()


def test_a_supplemental_file_holding_an_infinite_maximum_is_refused_with_nothing_written(
    tmp_path: Path,
) -> None:
    """An infinite maximum ends the run, naming the file and the plane, with no table.

    The JSON reader returns an infinity for the token the writer writes for one, and
    no index column can hold it.
    """
    env = _index_env(tmp_path)
    unholdable = {
        'PLANET': {
            'backplanes': {'resolution': {'min': 60.0, 'max': math.inf, 'units': 'km/pixel'}}
        }
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=unholdable)
    with pytest.raises(ValueError) as excinfo:
        _run_global_index(env)
    message = str(excinfo.value)
    assert '1234567890w_supplemental.txt' in message
    assert 'records a resolution maximum of inf' in message
    assert not (env.bundle_dir / 'miscellaneous').exists()


def test_a_render_that_fails_leaves_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every cell is rendered before either table opens, so a failed render leaves none.

    The checks refuse every value they know no column can hold, but they are not
    the only way a render can fail, and a table opened before its cells exist is
    left half-written by whichever failure comes.
    """

    def _refuse(self: IndexValueFormat, value: float) -> str:
        """Fail every render, as a value no check anticipated would.

        Parameters:
            self: The format asked to render, unused.
            value: The value asked for, named in the message.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f'cannot render {value!r}')

    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    monkeypatch.setattr(IndexValueFormat, 'render', _refuse)
    with pytest.raises(ValueError, match='cannot render'):
        _run_global_index(env)
    assert not (env.bundle_dir / 'miscellaneous').exists()


def test_a_refused_run_leaves_none_of_the_index_products_an_earlier_run_wrote(
    tmp_path: Path,
) -> None:
    """A refused run leaves none of the index products an earlier run wrote.

    Left in place, the tables and their labels would sit beside the collection files the
    run has rewritten, still indexing the refused file as it was, and the miscellaneous
    collection's inventory and label would still list them.
    """
    products = [
        'global_bodies_index.tab',
        'global_bodies_index.lblx',
        'global_rings_index.tab',
        'global_rings_index.lblx',
        'collection_miscellaneous.csv',
        'collection_miscellaneous.lblx',
    ]
    env = _ring_resolution_env(tmp_path)
    index_dir = env.bundle_dir / 'miscellaneous'
    index_dir.mkdir(parents=True)
    for product in products:
        (index_dir / product).write_text('an earlier run\n', encoding='utf-8')
    _write_image(
        env.bundle_dir / 'data', 'shard0/1234567890w', rings=_ring_resolution_stats('rad/pixel')
    )
    with pytest.raises(ValueError, match='1234567890w_supplemental'):
        _run_global_index(env)
    assert [product for product in products if (index_dir / product).exists()] == []


def test_a_missing_statistic_is_the_masked_value_in_its_column_s_format(tmp_path: Path) -> None:
    """A plane the image has no statistic for is written as the masked value, in its format.

    The body has a latitude statistic and no resolution one, so its two resolution cells
    hold the configured masked value, -999, in the five significant figures every value
    of a ``km/pixel`` column is written to.
    """
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert rows[1][7:9] == ['-999.00', '-999.00']


def test_index_path_to_image_file_is_data_relative(tmp_path: Path) -> None:
    """The file_spec column gives the data label's path, data/<stub>_backplanes.lblx."""
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS, rings=RING_STATS)
    _run_global_index(env)
    bodies_rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert bodies_rows[1][2] == 'data/shard0/1234567890w_backplanes.lblx'
    rings_rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert rings_rows[1][1] == 'data/shard0/1234567890w_backplanes.lblx'


def test_the_rows_are_the_data_inventory_s_members(tmp_path: Path) -> None:
    """Each table indexes exactly the images the data inventory lists, and no other.

    The third image has a supplemental file whose statistics would give it a row in
    each table, and no data label, which is what a labels pass leaves when an image's
    data label fails to render.  It adds no row, so the tables and the inventory cannot
    disagree about what the bundle holds.
    """
    env = _index_env(tmp_path)
    data_dir = env.bundle_dir / 'data'
    _write_image(data_dir, 'shard0/1111111111n', bodies=BODY_STATS, rings=RING_STATS)
    _write_image(data_dir, 'shard1/2222222222w', bodies=BODY_STATS, rings=RING_STATS)
    write_supplemental(data_dir, 'shard0/3333333333n', bodies=BODY_STATS, rings=RING_STATS)
    _run_global_index(env)
    run_collections(env)
    inventory = read_csv_rows(data_dir / 'collection_data.csv')
    members = [lidvid.split('::')[0] for _, lidvid in inventory]
    tables = env.bundle_dir / 'miscellaneous'
    bodies = read_index_rows(tables / 'global_bodies_index.tab')
    rings = read_index_rows(tables / 'global_rings_index.tab')
    assert [row[0] for row in bodies[1:]] == members
    assert [row[0] for row in rings[1:]] == members


def test_the_summary_pass_reads_each_supplemental_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows, the range of the epochs and the targets come from one read of each file.

    A second read would be a second download of every supplemental file on a bundle root
    in a remote store.
    """
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=BODY_STATS)
    _write_image(env.bundle_dir / 'data', 'shard0/2222222222w', bodies=BODY_STATS)
    reads: Counter[str] = Counter()
    read_text = FCPath.read_text

    def counted(path: FCPath, *args: Any, **kwargs: Any) -> str:
        """Count a read of a supplemental file, then read it.

        Parameters:
            path: The file read.
            *args: Passed on to the read.
            **kwargs: Passed on to the read.

        Returns:
            The file's text.
        """
        if path.name.endswith('_supplemental.txt'):
            reads[path.name] += 1
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(FCPath, 'read_text', counted)
    _run_global_index(env)
    assert reads == {'1111111111n_supplemental.txt': 1, '2222222222w_supplemental.txt': 1}


def test_rings_index_row_only_for_images_with_ring_backplanes(tmp_path: Path) -> None:
    """Images without ring backplanes are omitted from the rings index."""
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1111111111n', bodies=BODY_STATS)
    _write_image(env.bundle_dir / 'data', 'shard0/2222222222w', rings=RING_STATS)
    _run_global_index(env)
    rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert rows[0] == [
        'pds:logical_identifier',
        'file_spec',
        'pds:start_date_time',
        'pds:stop_date_time',
        'minimum_radius',
        'maximum_radius',
        'rings:minimum_incidence_angle',
        'rings:maximum_incidence_angle',
        'rings:mean_incidence_angle',
    ]
    assert len(rows) == 2
    assert rows[1][1] == 'data/shard0/2222222222w_backplanes.lblx'
    assert rows[1][4] == '81000.0'
    assert rows[1][5] == '125001.0'


def test_an_index_table_no_image_gives_a_row_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A table with no row is not written, nor its label, and nothing is counted against the run.

    A table's label states its records, and the PDS4 schema requires at least one, so no
    label can describe an empty table.  A bundle holding no image with ring backplanes is
    a real state rather than a fault, so the run says so at info level and fails nothing.
    The bodies table, which has a row, is written with its label, and the miscellaneous
    inventory lists it and not the rings table.
    """
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    failed = _run_global_index(env)
    assert failed == 0
    miscellaneous = env.bundle_dir / 'miscellaneous'
    written = sorted(path.name for path in miscellaneous.iterdir())
    assert written == [
        'collection_miscellaneous.csv',
        'collection_miscellaneous.lblx',
        'global_bodies_index.lblx',
        'global_bodies_index.tab',
    ]
    assert _primary_members(env) == [f'{MISCELLANEOUS}:global_bodies_index::1.0']
    reports = [
        line
        for line in capsys.readouterr().out.splitlines()
        if 'global_rings_index.tab was not written' in line
    ]
    assert len(reports) == 1
    assert '| INFO |' in reports[0]


def test_global_index_labels_rendered_with_file_records(tmp_path: Path) -> None:
    """Each index label is handed its table's row count and its LID, built from the bundle name.

    The LIDs are ``urn:nasa:pds:<bundle>:miscellaneous:global_bodies_index`` and
    ``...:global_rings_index``.
    """
    env = _index_env(tmp_path)
    write_templates(
        Path(env.dataset.pds4_bundle_template_dir()),
        {
            'global_bodies_index.lblx': GLOBAL_INDEX_TEMPLATE,
            'global_rings_index.lblx': GLOBAL_INDEX_TEMPLATE,
        },
    )
    two_bodies: dict[str, Any] = {
        'MOON_A': {'backplanes': {'latitude': {'min': 1.0, 'max': 2.0, 'units': 'deg'}}},
        'MOON_B': {'backplanes': {'latitude': {'min': 3.0, 'max': 4.0, 'units': 'deg'}}},
    }
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=two_bodies, rings=RING_STATS)
    failed = _run_global_index(env)
    assert failed == 0
    index_dir = env.bundle_dir / 'miscellaneous'
    bodies_text = (index_dir / 'global_bodies_index.lblx').read_text(encoding='utf-8')
    assert '<records>2</records>' in bodies_text
    rings_text = (index_dir / 'global_rings_index.lblx').read_text(encoding='utf-8')
    assert '<records>1</records>' in rings_text
    bodies_lid = 'urn:nasa:pds:fake_bundle:miscellaneous:global_bodies_index'
    assert f'<lid>{bodies_lid}</lid>' in bodies_text
    rings_lid = 'urn:nasa:pds:fake_bundle:miscellaneous:global_rings_index'
    assert f'<lid>{rings_lid}</lid>' in rings_text


@pytest.mark.parametrize(
    ('broken', 'intact'),
    [
        ('global_bodies_index.lblx', 'global_rings_index.lblx'),
        ('global_rings_index.lblx', 'global_bodies_index.lblx'),
    ],
    ids=['bodies index', 'rings index'],
)
def test_a_broken_index_template_is_counted_and_leaves_the_other(
    tmp_path: Path, broken: str, intact: str
) -> None:
    """One unrenderable index label is counted; the other still gets written.

    The miscellaneous inventory lists a product of the bundle only when its label is in
    the bundle, so it lists the product whose label was written and not the other.

    Parameters:
        tmp_path: Base temporary directory.
        broken: Template whose render errors in this case.
        intact: Template that still renders in this case.
    """
    env = _index_env(tmp_path)
    write_templates(
        Path(env.dataset.pds4_bundle_template_dir()),
        {broken: BROKEN_TEMPLATE, intact: GLOBAL_INDEX_TEMPLATE},
    )
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS, rings=RING_STATS)
    failed = _run_global_index(env)
    assert failed == 1
    index_dir = env.bundle_dir / 'miscellaneous'
    assert not (index_dir / broken).exists()
    assert (index_dir / intact).is_file()
    assert _primary_members(env) == [f'{MISCELLANEOUS}:{intact.removesuffix(".lblx")}::1.0']


def test_the_miscellaneous_inventory_lists_the_tables_and_what_the_documents_cite(
    tmp_path: Path,
) -> None:
    """The inventory lists each index product, then the document inventory's secondaries.

    Its ``P`` lines are the two index products, by LID and version.  Its ``S`` lines are
    the secondary members of the document inventory the template directory ships, in
    that inventory's order, and nothing else of it: the user guide, that inventory's
    primary member, is not the miscellaneous collection's.  Both inventories take them
    from that one file, so they cannot disagree.
    """
    document = (
        f'P,urn:nasa:pds:{DEFAULT_BUNDLE_NAME}:document:fake-user-guide::1.0\n'
        'S,urn:nasa:pds:context:instrument:first::1.2\n'
        'S,urn:nasa:pds:context:investigation:second::1.5\n'
    )
    env = make_bundle_env(
        tmp_path,
        template_contents={'collection_document.csv': document},
        bodies=[plane_entry('latitude', 'rad')],
        rings=[plane_entry('radius', 'km')],
    )
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS, rings=RING_STATS)
    _run_global_index(env)
    rows = read_csv_rows(env.bundle_dir / 'miscellaneous' / 'collection_miscellaneous.csv')
    assert rows == [
        ['P', f'{MISCELLANEOUS}:global_bodies_index::1.0'],
        ['P', f'{MISCELLANEOUS}:global_rings_index::1.0'],
        ['S', 'urn:nasa:pds:context:instrument:first::1.2'],
        ['S', 'urn:nasa:pds:context:investigation:second::1.5'],
    ]


def test_a_miscellaneous_collection_with_no_index_table_is_not_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With neither index table written, the collection is not written, and counts.

    The collection takes its members from the index labels, as the data collection
    takes its members from the data labels, so the secondary members the document
    inventory cites do not make one of it.  No image gives either table a row, so
    neither the collection's inventory nor its label is on disk afterwards, whatever an
    earlier run left there; it counts once as a label not written; and one error names
    it and says why.
    """
    env = make_bundle_env(tmp_path)
    miscellaneous = env.bundle_dir / 'miscellaneous'
    earlier = [
        miscellaneous / 'collection_miscellaneous.csv',
        miscellaneous / 'collection_miscellaneous.lblx',
    ]
    miscellaneous.mkdir(parents=True)
    for path in earlier:
        path.write_text('an earlier run\n', encoding='utf-8')
    (env.bundle_dir / 'data').mkdir()
    failed = _run_global_index(env)
    assert failed == 1
    assert [path for path in earlier if path.exists()] == []
    errors = [
        line
        for line in capsys.readouterr().out.splitlines()
        if 'The miscellaneous collection was not written' in line
    ]
    assert len(errors) == 1
    assert 'neither index table was written with its label' in errors[0]


def test_a_missing_index_template_raises(tmp_path: Path) -> None:
    """An index template the dataset declares and does not have ends the run.

    As with the collection labels: the template tree does not carry what its
    dataset says it does, and an index table with no label describing it is
    worse than a run that stops.
    """
    env = _index_env(tmp_path)
    (Path(env.dataset.pds4_bundle_template_dir()) / 'global_bodies_index.lblx').unlink()
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    with pytest.raises(FileNotFoundError, match=r'global_bodies_index\.lblx'):
        _run_global_index(env)


def test_the_index_takes_a_bundle_root_given_as_a_string(tmp_path: Path) -> None:
    """The index is written under a bundle results root given as a plain string."""
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS)
    generate_global_index_files(str(env.bundle_results_root), env.dataset.as_dataset(), MAIN_LOGGER)
    assert (env.bundle_dir / 'miscellaneous' / 'global_bodies_index.lblx').is_file()


# ---------------------------------------------------------------------------
# LID cross-referencing and round trips: regression coverage for #139 and #256
# ---------------------------------------------------------------------------


def _cross_reference_env(tmp_path: Path) -> BundleEnv:
    """Build a one-image bundle with a label and a supplemental file in place.

    Parameters:
        tmp_path: Base temporary directory.

    Returns:
        The environment, ready for both phase-2 generators.
    """
    env = _index_env(tmp_path)
    _write_image(env.bundle_dir / 'data', 'shard0/1234567890w', bodies=BODY_STATS, rings=RING_STATS)
    return env


def test_global_bodies_index_lid_matches_collection_inventory(tmp_path: Path) -> None:
    """Round trip: the bodies-index LID equals the collection inventory LID."""
    env = _cross_reference_env(tmp_path)
    _run_global_index(env)
    run_collections(env)
    inventory_rows = read_csv_rows(env.bundle_dir / 'data' / 'collection_data.csv')
    inventory_lid = inventory_rows[0][1].split('::')[0]
    bodies_rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_bodies_index.tab')
    assert bodies_rows[1][0] == inventory_lid


def test_global_rings_index_lid_matches_collection_inventory(tmp_path: Path) -> None:
    """Round trip: the rings-index LID equals the collection inventory LID."""
    env = _cross_reference_env(tmp_path)
    _run_global_index(env)
    run_collections(env)
    inventory_rows = read_csv_rows(env.bundle_dir / 'data' / 'collection_data.csv')
    inventory_lid = inventory_rows[0][1].split('::')[0]
    rings_rows = read_index_rows(env.bundle_dir / 'miscellaneous' / 'global_rings_index.tab')
    assert rings_rows[1][0] == inventory_lid


def test_inventory_lidvid_round_trips_with_canonical_builders(tmp_path: Path) -> None:
    """With canonical LID builders, the inventory LIDVID is the data LID plus ::1.0."""
    env = _cross_reference_env(tmp_path)
    run_collections(env)
    rows = read_csv_rows(env.bundle_dir / 'data' / 'collection_data.csv')
    expected = env.dataset.pds4_image_name_to_data_lid('1234567890w') + '::1.0'
    assert rows[0][1] == expected
