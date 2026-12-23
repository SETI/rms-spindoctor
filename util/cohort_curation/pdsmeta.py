"""Minimal PDS3 metadata-table access for cohort curation (Stage A).

Reads the geometry and index tables under
$PDS3_HOLDINGS_DIR/metadata/<VOLSET>/<VOLUME>/ with :class:`pdstable.PdsTable`, which takes
each table's layout, data types, and missing-value constants from its label.

Not part of the spindoctor package; workflow tooling for
plans/COHORT_CURATION_PLAN.md Stage A.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from pdstable import PdsTable

# Derived from the same environment variable the pipeline uses (set by
# /seti/newnav/setup.sh); the literal fallback matches the operator host.
METADATA_ROOT = Path(os.environ.get('PDS3_HOLDINGS_DIR', '/mnt/ganymede/PDS/holdings')) / 'metadata'


def _as_list(values: Any) -> list[Any]:
    """Return a column's values as a list, keeping each value's own type.

    A numeric column with an unparseable field reads as a list mixing numbers and
    strings; converting it to an array would turn every value into text.

    Parameters:
        values: A column of :attr:`pdstable.PdsTable.column_values` or ``column_masks``.

    Returns:
        The values as a list (a vector column as a list per row).
    """
    if isinstance(values, np.ndarray):
        return values.tolist()
    return list(values)


class SummaryTable:
    """One <VOLUME>_<kind>.lbl table with named-column access.

    A row is its index into the table; pass the values of :attr:`rows` to
    :meth:`get` and :meth:`num`.
    """

    def __init__(self, label_path: Path) -> None:
        """Read the table described by the label.

        Parameters:
            label_path: The .lbl label of the table.
        """
        self.table = PdsTable(label_path, label_method='fast')
        self.rows = list(range(self.table.rows))
        self._columns: dict[str, tuple[list[Any], list[Any]]] = {}

    def _column(self, name: str) -> tuple[list[Any], list[Any]] | None:
        """Return a column's values and null flags as lists, or None if it is absent."""
        if name not in self._columns:
            if name not in self.table.column_values:
                return None
            self._columns[name] = (
                _as_list(self.table.column_values[name]),
                _as_list(self.table.column_masks[name]),
            )
        return self._columns[name]

    def get(self, row: int, name: str, *alt_names: str) -> str | None:
        """Stripped text of the first matching column, or None.

        Parameters:
            row: One value of :attr:`rows`.
            name: Primary column name.
            alt_names: Fallback column names (layouts differ by mission).

        Returns:
            The stripped value (the first item of a vector column), or None when no
            listed column exists in this table.
        """
        for n in (name, *alt_names):
            column = self._column(n)
            if column is not None:
                val = column[0][row]
                # A vector column (ITEMS = n) reads as its first item.
                return str(val[0] if isinstance(val, list) else val).strip()
        return None

    def num(self, row: int, name: str, *alt_names: str) -> float | None:
        """Numeric value, or None when missing or a -99-or-lower sentinel."""
        for n in (name, *alt_names):
            column = self._column(n)
            if column is None:
                continue
            val = column[0][row]
            masked = column[1][row]
            # A vector column (ITEMS = n) reads as its first item.
            if isinstance(val, list):
                val = val[0]
                masked = masked[0] if isinstance(masked, list) else masked
            if masked or not isinstance(val, (int, float)):
                return None
            # Sentinels beyond the labels' own null constants: -999 family
            # (COISS/GO) and -99.9999 (VGISS exposure).
            return None if val <= -99.0 else float(val)
        return None


def load_table(volset: str, volume: str, kind: str) -> SummaryTable | None:
    """Load e.g. ('COISS_2xxx', 'COISS_2001', 'moon_summary'); None if absent."""
    d = METADATA_ROOT / volset / volume
    lbl = d / f'{volume}_{kind}.lbl'
    if not lbl.exists() or not (d / f'{volume}_{kind}.tab').exists():
        return None
    return SummaryTable(lbl)


def volumes(volset: str) -> list[str]:
    """Volume dirs, excluding the cumulative *_?999 pseudo-volumes whose
    tables duplicate every real volume's rows."""
    root = METADATA_ROOT / volset
    if not root.exists():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and not p.name.startswith('.') and not p.name.endswith('999')
    )
