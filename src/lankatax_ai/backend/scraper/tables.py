"""Render HTML tables as text without losing the label-to-value association.

``str(tag)`` keeps the markup and ``get_text`` emits one line per cell, so a
rate table reads as a column of numbers far from the label it belongs to. Both
the page extractor and the structural chunker use these helpers to keep each
row on one line as ``cell | cell``.
"""

from __future__ import annotations

from bs4.element import NavigableString, Tag

__all__ = ["flatten_tables", "table_rows"]


def table_rows(table: Tag) -> str:
    """One line per row, cells joined with ``|``; empty rows are dropped."""
    rows: list[str] = []
    for row in table.find_all("tr"):
        cells = [
            " ".join(cell.get_text(" ", strip=True).split()) for cell in row.find_all(["th", "td"])
        ]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def flatten_tables(element: Tag) -> None:
    """Replace every table under ``element`` with its rendered rows.

    Mutates ``element``: call it on a copy when the markup itself is still
    needed (the chunker reads table blocks from the original HTML).
    """
    for table in element.find_all("table"):
        rendered = table_rows(table)
        if rendered:
            table.replace_with(NavigableString("\n" + rendered + "\n"))
        else:
            table.decompose()
