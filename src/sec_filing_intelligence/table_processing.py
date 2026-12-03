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
    """Retain reporting-period and subsection context."""
    lines = [line.strip() for line in table.splitlines() if line.strip()]

    separators = [
        index for index, line in enumerate(lines) if _SEPARATOR.fullmatch(line)
    ]

    if len(separators) != 1 or separators[0] == 0:
        return {}

    groups = {}
    active_group = None
    active_period = None
    active_units = None

    period_pattern = re.compile(
        r"(?:December\s+31,\s*)?(?:19|20)\d{2}",
        re.IGNORECASE,
    )

    activity_pattern = re.compile(
        r"(?:cash flows from\s+)?"
        r"(?:operating|investing|financing)\s+activities:?",
        re.IGNORECASE,
    )

    units_pattern = re.compile(
        r"\([^)]*\b(?:thousands|millions|billions)\b[^)]*\)",
        re.IGNORECASE,
    )

    for index, line in enumerate(lines[separators[0] + 1 :]):
        if not line.startswith("|") or not line.endswith("|"):
            return {}

        cells = [cell.strip() for cell in line[1:-1].split("|")]
        first = cells[0]
        populated = [cell for cell in cells if cell]

        periods = [cell for cell in populated if period_pattern.fullmatch(cell)]
        units = [cell for cell in populated if units_pattern.fullmatch(cell)]

        is_period = bool(periods) and (len(periods) + len(units) == len(populated))

        is_group = (
            bool(first)
            and not any(cells[1:])
            and (first.endswith(":") or activity_pattern.fullmatch(first))
        )

        context = [
            value
            for value in (
                None if units and is_period else active_units,
                None if is_period else active_period,
                None if is_period or is_group else active_group,
            )
            if value
        ]

        if context:
            groups[index] = "\n".join(context)

        if is_period:
            active_period = line
            active_group = None

            if units:
                active_units = " ".join(units)

        elif is_group:
            active_group = first

    return groups
