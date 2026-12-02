"""Table normalization for SEC2MD chunking."""

import re

from sec2md.models import Element

_SEPARATOR = re.compile(r"\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*")


def normalize_table(element: Element) -> tuple[Element, str]:
    """Separate introductory context from a standard Markdown table."""
    if element.kind.lower() != "table":
        return element, ""

    lines = element.content.splitlines()

    separators = [
        index for index, line in enumerate(lines) if _SEPARATOR.fullmatch(line)
    ]

    if len(separators) != 1 or separators[0] == 0:
        return element, ""

    header_index = separators[0] - 1
    header = lines[header_index].strip()

    if not header.startswith("|") or not header.endswith("|"):
        return element, ""

    context = "\n".join(lines[:header_index]).strip()

    if not context:
        return element, ""

    table = "\n".join(lines[header_index:]).strip()

    normalized = element.model_copy(
        update={"content": table},
        deep=True,
    )

    return normalized, context


def restore_table_context(content: str, context: str) -> str:
    """Restore introductory context and remove boundary markers."""
    lines = content.splitlines()

    def is_marker(line: str) -> bool:
        stripped = line.strip()

        if not stripped.startswith("|") or not stripped.endswith("|"):
            return False

        cells = stripped[1:-1].split("|")
        return bool(cells) and all(cell.strip() == "..." for cell in cells)

    if len(lines) > 2 and is_marker(lines[-1]):
        lines.pop()

    if len(lines) > 2 and is_marker(lines[2]):
        lines.pop(2)

    table = "\n".join(lines)

    return f"{context}\n\n{table}" if context else table


def preceding_row_groups(table: str) -> dict[int, str]:
    """Map data-row positions to preceding group-heading candidates."""
    lines = [line.strip() for line in table.splitlines() if line.strip()]

    separators = [
        index for index, line in enumerate(lines) if _SEPARATOR.fullmatch(line)
    ]

    if len(separators) != 1 or separators[0] == 0:
        return {}

    groups = {}
    active_group = None

    for index, line in enumerate(lines[separators[0] + 1 :]):
        if not line.startswith("|") or not line.endswith("|"):
            return {}

        cells = [cell.strip() for cell in line[1:-1].split("|")]

        if active_group is not None:
            groups[index] = active_group

        if cells[0].endswith(":") and len(cells) > 1 and not any(cells[1:]):
            active_group = cells[0]

    return groups
