"""Tests for the added-line checks of ``scripts/check-doc-prose.sh``.

Each test reads the script's report on a scratch git repository whose second commit adds
one line per construction. The script checks the repository that holds it, so a copy of
it is placed in the scratch repository's ``scripts/`` directory.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'check-doc-prose.sh'

# The lines added outside the documentation files, one construction per line.
_ADDED_CODE = """\
# The code reads the radius the host gives.
# The loader takes no fewer than two frames.
# The tool follows the lines of sight the view draws.
# The filter drops the rows it kept.
# This is a rule only the render checks.
# An unread pixel is in none of the bands.
# The offset is now recorded.
# A marginal frame is refused, never guessed.
# The frame has no pointing.
# Count the frames that load.
# Use a scene that sets a filter.
if value is None:
    pass
# The frames no longer load.
# The run took a longer exposure.
"""

# A line added in a documentation file: a history word, and a verb followed by "none".
_ADDED_DOC = 'The cache is already warm. A pixel is in none of them.\n'

# A pull request description, with release notes after the marker.
_BODY = """\
## Summary

The band matches none of the catalog's entries.

<!-- This is an auto-generated comment: release notes by coderabbit.ai -->
The summary of the rows it kept.
"""

_OBJECT_CLAUSE = 'object clause'
_VERB_NONE = 'verb + "none"'
_VERB_NO = 'verb + "no"'
_HISTORY = 'history or process word'
_X_NOT_Y = 'X-not-Y'


@pytest.fixture(scope='module', autouse=True)
def _require_bash_and_pcre_grep() -> None:
    """Skip the module when bash is missing or grep lacks ``-P``."""
    if shutil.which('bash') is None:
        pytest.skip('bash is not installed')
    probe = subprocess.run(
        ['grep', '-P', 'a+'], input='a\n', capture_output=True, text=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip('grep does not support -P')


_GIT_LOCATION_VARIABLES = (
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_INDEX_FILE',
    'GIT_OBJECT_DIRECTORY',
    'GIT_ALTERNATE_OBJECT_DIRECTORIES',
    'GIT_COMMON_DIR',
)


def _clean_env() -> dict[str, str]:
    """Return the environment without the variables that point git at a repository.

    A caller such as a git hook exports these, and ``git -C`` does not override them, so
    the scratch repository's commands would otherwise act on the caller's repository.

    Returns:
        A copy of the environment.
    """
    return {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARIABLES}


def _git(repo: Path, *args: str) -> str:
    """Run git in the scratch repository.

    Parameters:
        repo: The scratch repository.
        *args: The git subcommand and its arguments.

    Returns:
        The command's standard output.
    """
    completed = subprocess.run(
        [
            'git',
            '-C',
            str(repo),
            '-c',
            'user.name=Test',
            '-c',
            'user.email=test@example.com',
            '-c',
            'commit.gpgsign=false',
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    return completed.stdout


def _sections(report: str) -> dict[str, list[str]]:
    """Split the script's report into the lines listed under each heading.

    Parameters:
        report: The script's standard output.

    Returns:
        The listed lines, stripped, keyed by the heading's message.
    """
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in report.splitlines():
        if line.startswith(('WARNING: ', 'ERROR: ')):
            current = sections.setdefault(line.split(': ', 1)[1], [])
        elif line.startswith('  ') and current is not None:
            current.append(line.strip())
        else:
            current = None
    return sections


def _listed(sections: dict[str, list[str]], check: str) -> list[str]:
    """Return the lines listed under every heading that starts with ``check``.

    Parameters:
        sections: The report, split by :func:`_sections`.
        check: The start of the headings to read.

    Returns:
        The listed lines, in the report's order.
    """
    return [
        line for heading, lines in sections.items() if heading.startswith(check) for line in lines
    ]


@pytest.fixture(scope='module')
def scratch_repo(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A scratch repository whose second commit adds the lines under test."""
    repo = tmp_path_factory.mktemp('prose_repo')
    (repo / 'scripts').mkdir()
    shutil.copy2(_SCRIPT, repo / 'scripts' / 'check-doc-prose.sh')
    (repo / 'docs').mkdir()
    (repo / 'docs' / 'index.rst').write_text('Index\n=====\n')
    (repo / '.claude' / 'rules').mkdir(parents=True)
    (repo / '.claude' / 'rules' / 'doc_prose_style.md').write_text('# Rule\n')
    _git(repo, 'init', '-q')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', 'base')
    base = _git(repo, 'rev-parse', 'HEAD').strip()
    (repo / 'example.py').write_text(_ADDED_CODE)
    with (repo / 'docs' / 'index.rst').open('a') as doc:
        doc.write(_ADDED_DOC)
    (repo / 'body.md').write_text(_BODY)
    (repo / 'new-body.md').write_text('The summary is plain.\n')
    for name in ('pr-names.md', 'honest-review.md'):
        (repo / name).write_text('The summary is plain.\n')
    (repo / 'pr:review.md').write_text('The run log says so.\n')
    _git(repo, 'add', 'example.py', 'docs/index.rst')
    _git(repo, 'commit', '-q', '-m', 'add')
    return repo, base


@pytest.fixture(scope='module')
def diff_report(scratch_repo: tuple[Path, str]) -> dict[str, list[str]]:
    """The warnings of ``--diff`` against the scratch repository's first commit."""
    repo, base = scratch_repo
    completed = subprocess.run(
        ['bash', str(repo / 'scripts' / 'check-doc-prose.sh'), '--diff', base],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    return _sections(completed.stdout)


@pytest.fixture(scope='module')
def body_report(scratch_repo: tuple[Path, str]) -> dict[str, list[str]]:
    """The warnings of ``--body`` on the scratch repository's description file."""
    repo, _base = scratch_repo
    completed = subprocess.run(
        ['bash', str(repo / 'scripts' / 'check-doc-prose.sh'), '--body', str(repo / 'body.md')],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    return _sections(completed.stdout)


@pytest.mark.parametrize(
    ('check', 'phrase'),
    [
        (_OBJECT_CLAUSE, 'the lines of sight the view draws'),
        (_OBJECT_CLAUSE, 'the rows it kept'),
        (_OBJECT_CLAUSE, 'a rule only the render checks'),
        (_VERB_NONE, 'is in none'),
        (_HISTORY, 'the offset is now recorded'),
        (_X_NOT_Y, ', never guessed'),
    ],
    ids=['lines-of-sight', 'rows-kept', 'only-between', 'in-none', 'now', 'never'],
)
def test_diff_flags(diff_report: dict[str, list[str]], check: str, phrase: str) -> None:
    """Each construction is listed under its check."""
    listed = _listed(diff_report, check)
    assert any(phrase in line.lower() for line in listed)


@pytest.mark.parametrize(
    'phrase',
    ['has no pointing', 'the frames that load', 'a scene that sets a filter', 'is None'],
    ids=['has-no', 'subject-clause-plain', 'subject-clause-object', 'python-none'],
)
def test_diff_leaves_alone(diff_report: dict[str, list[str]], phrase: str) -> None:
    """An allowed construction is not listed under any check."""
    listed = [line for lines in diff_report.values() for line in lines]
    assert not any(phrase in line for line in listed)


def test_diff_verb_no_skips_no_longer(diff_report: dict[str, list[str]]) -> None:
    """A plural noun before "no longer" is not read as a verb followed by "no"."""
    listed = _listed(diff_report, _VERB_NO)
    assert not any('no longer' in line for line in listed)


def test_diff_history_skips_longer(diff_report: dict[str, list[str]]) -> None:
    """ "Longer" without "no" is not a history word."""
    listed = _listed(diff_report, _HISTORY)
    assert not any('longer exposure' in line for line in listed)


def test_diff_history_reads_documentation(diff_report: dict[str, list[str]]) -> None:
    """The history check reads the lines added in a documentation file."""
    listed = _listed(diff_report, _HISTORY)
    assert any(line.startswith('docs/index.rst:') for line in listed)


def test_diff_other_checks_skip_documentation(diff_report: dict[str, list[str]]) -> None:
    """The checks that --warnings runs on whole files skip the added documentation lines."""
    listed = _listed(diff_report, _OBJECT_CLAUSE) + _listed(diff_report, _VERB_NONE)
    assert not any(line.startswith('docs/') for line in listed)


def test_body_flags_description(body_report: dict[str, list[str]]) -> None:
    """--body lists a construction in the description."""
    listed = _listed(body_report, _VERB_NONE)
    assert any('matches none' in line for line in listed)


def test_body_cuts_release_notes(body_report: dict[str, list[str]]) -> None:
    """--body reads nothing after the release-notes marker."""
    listed = _listed(body_report, _OBJECT_CLAUSE)
    assert listed == []


def test_diff_object_clause_keeps_nouns_that_end_in_s(diff_report: dict[str, list[str]]) -> None:
    """A noun such as "radius" still starts an object clause."""
    listed = _listed(diff_report, _OBJECT_CLAUSE)
    assert any('the radius the host gives' in line.lower() for line in listed)


def test_diff_verb_no_skips_comparatives(diff_report: dict[str, list[str]]) -> None:
    """A comparison after a verb is not read as a verb followed by "no" and a noun."""
    listed = _listed(diff_report, _VERB_NO)
    assert not any('no fewer than' in line for line in listed)


def test_body_history_ignores_the_file_name(
    scratch_repo: tuple[Path, str],
) -> None:
    """A history word in the description's path is not a history word in its text."""
    repo, _base = scratch_repo
    completed = subprocess.run(
        ['bash', str(repo / 'scripts' / 'check-doc-prose.sh'), '--body', str(repo / 'new-body.md')],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    assert _listed(_sections(completed.stdout), _HISTORY) == []


@pytest.mark.parametrize('form', ['separate', 'joined'])
def test_body_resolves_relative_path_from_caller(scratch_repo: tuple[Path, str], form: str) -> None:
    """A relative --body path is read from the caller's directory, in either option form."""
    repo, _base = scratch_repo
    caller = repo / 'docs'
    (caller / 'caller_body.md').write_text('The band matches none of the entries.\n')
    option = ['--body', 'caller_body.md'] if form == 'separate' else ['--body=caller_body.md']
    completed = subprocess.run(
        ['bash', str(repo / 'scripts' / 'check-doc-prose.sh'), *option],
        capture_output=True,
        text=True,
        check=True,
        cwd=caller,
        env=_clean_env(),
    )
    assert any('matches none' in line for line in _listed(_sections(completed.stdout), _VERB_NONE))


@pytest.mark.parametrize('name', ['pr-names.md', 'honest-review.md'])
def test_body_ignores_the_file_name(scratch_repo: tuple[Path, str], name: str) -> None:
    """A word in the description's file name is not a word in its text."""
    repo, _base = scratch_repo
    completed = subprocess.run(
        ['bash', str(repo / 'scripts' / 'check-doc-prose.sh'), '--body', str(repo / name)],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    assert _sections(completed.stdout) == {}


def test_body_reads_a_path_with_a_colon(scratch_repo: tuple[Path, str]) -> None:
    """A description saved under a path holding a colon is still checked."""
    repo, _base = scratch_repo
    completed = subprocess.run(
        [
            'bash',
            str(repo / 'scripts' / 'check-doc-prose.sh'),
            '--body',
            str(repo / 'pr:review.md'),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=_clean_env(),
    )
    assert any(
        'says so' in line for lines in _sections(completed.stdout).values() for line in lines
    )
