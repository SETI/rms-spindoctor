"""Write a small PDS3 index table and its label, for the star-limit frame-selection tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Column:
    """One column of a test index table.

    Attributes:
        name: The label's column name.
        width: The bytes of one field, quotes excluded.
        kind: The label's ``DATA_TYPE``: ``CHARACTER`` (written quoted), ``ASCII_INTEGER``,
            or ``ASCII_REAL``.
        items: The number of comma-separated values (1 for a scalar column).
        null: The label's ``NULL_CONSTANT`` text for a numeric column, or None.
    """

    name: str
    width: int
    kind: str = 'CHARACTER'
    items: int = 1
    null: str | None = None


def write_index(
    directory: Path, stem: str, columns: list[Column], rows: list[dict[str, list[str] | str]]
) -> None:
    """Write ``<stem>.tab`` and ``<stem>.lbl`` for the given columns and rows.

    Parameters:
        directory: Where to write them.
        stem: The file name stem of the table and its label.
        columns: The columns, in order.
        rows: One dict per row, giving each column's value (a list for a vector column).
    """
    pads = [2 if c.kind == 'CHARACTER' else 0 for c in columns]
    sizes = [c.items * (c.width + p) + c.items - 1 for c, p in zip(columns, pads, strict=True)]
    lines = []
    for row in rows:
        fields = []
        for column, size in zip(columns, sizes, strict=True):
            value = row[column.name]
            values = value if isinstance(value, list) else [value]
            if column.kind == 'CHARACTER':
                texts = [f'"{v.ljust(column.width)}"' for v in values]
            else:
                texts = [v.rjust(column.width) for v in values]
            text = ','.join(texts)
            fields.append(text.ljust(size))
        lines.append(','.join(fields))
    row_bytes = len(lines[0]) + 2
    (directory / f'{stem}.tab').write_text('\r\n'.join(lines) + '\r\n', newline='')
    label = [
        'PDS_VERSION_ID = PDS3',
        'RECORD_TYPE = FIXED_LENGTH',
        f'RECORD_BYTES = {row_bytes}',
        f'FILE_RECORDS = {len(lines)}',
        f'^INDEX_TABLE = "{stem}.tab"',
        'OBJECT = INDEX_TABLE',
        '  INTERCHANGE_FORMAT = ASCII',
        f'  ROWS = {len(lines)}',
        f'  COLUMNS = {len(columns)}',
        f'  ROW_BYTES = {row_bytes}',
    ]
    start = 1
    for number, (column, size, pad) in enumerate(zip(columns, sizes, pads, strict=True), start=1):
        label += [
            '  OBJECT = COLUMN',
            f'    NAME = {column.name}',
            f'    COLUMN_NUMBER = {number}',
            f'    DATA_TYPE = {column.kind}',
            f'    START_BYTE = {start + pad // 2}',
            f'    BYTES = {size - pad}',
        ]
        if column.items > 1:
            label += [f'    ITEMS = {column.items}', f'    ITEM_BYTES = {column.width}']
            label += [f'    ITEM_OFFSET = {column.width + pad + 1}']
        if column.null is not None:
            label.append(f'    NULL_CONSTANT = {column.null}')
        label.append('  END_OBJECT = COLUMN')
        start += size + 1
    label += ['END_OBJECT = INDEX_TABLE', 'END']
    (directory / f'{stem}.lbl').write_text('\r\n'.join(label) + '\r\n', newline='')
