"""The figure of the giant planets' Minnaert coefficient."""

from pathlib import Path

from util.sim_realism.plot_planet_curves import main


def test_the_figure_is_written_to_the_path_given(tmp_path: Path) -> None:
    """The command writes a PNG to the path given by ``--out``."""
    out = tmp_path / 'curves.png'
    assert main(['--out', str(out)]) == 0
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
