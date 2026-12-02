"""Section-aware chunking with SEC2MD."""

from sec2md import chunk_pages
from sec2md.chunker.chunk import Chunk
from sec2md.models import Page

from sec_filing_intelligence.table_processing import (
    normalize_table,
    preceding_row_groups,
    restore_table_context,
)


def chunk_section(
    pages: list[Page],
    header: str | None = None,
    chunk_size: int = 512,
    chunk_overlap: int = 128,
    max_table_tokens: int = 400,
) -> list[Chunk]:
    """Chunk section pages while retaining original table context."""
    contexts = {}
    originals = {}
    row_groups = {}
    prepared_pages = []

    for page in pages:
        elements = []

        for element in page.elements or []:
            originals[element.id] = element
            normalized, context = normalize_table(element)

            if element.kind.lower() == "table":
                contexts[element.id] = context
                row_groups[element.id] = preceding_row_groups(normalized.content)

            if normalized.kind.lower() == "table":
                has_table_rows = any(
                    line.strip().startswith("|") or line.strip().endswith("|")
                    for line in normalized.content.splitlines()
                )

                if not has_table_rows:
                    normalized = normalized.model_copy(update={"kind": "text"})

            elements.append(normalized)

        prepared_pages.append(page.model_copy(update={"elements": elements}))

    chunks = chunk_pages(
        prepared_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_table_tokens=max_table_tokens,
        header=header,
    )

    row_positions = {}
    restored_fragments = {}
    restored_chunks = []

    for chunk in chunks:
        blocks = []
        restored_elements = {}

        for block in chunk.blocks:
            if block.block_type != "Table":
                blocks.append(block)
                continue

            ids = block.element_ids or []

            if len(ids) != 1:
                raise ValueError("Unexpected table element mapping")

            fragment_id = ids[0]
            parent_id = fragment_id.split(":part-", 1)[0]

            if parent_id not in originals:
                raise ValueError(f"Unknown table source: {parent_id}")

            if fragment_id in restored_fragments:
                content = restored_fragments[fragment_id]

            elif fragment_id == parent_id:
                content = originals[parent_id].content

            else:
                table = restore_table_context(block.content, "")
                position = row_positions.get(parent_id, 0)

                group = row_groups.get(parent_id, {}).get(position)
                context = contexts.get(parent_id, "")

                if group:
                    label = f"Preceding row-group heading: {group}"
                    context = "\n\n".join(part for part in (context, label) if part)

                content = "\n\n".join(part for part in (context, table) if part)

                rows = [line for line in table.splitlines() if line.strip()][2:]

                row_positions[parent_id] = position + len(rows)

            restored_fragments[fragment_id] = content
            restored_elements[fragment_id] = content

            blocks.append(block.model_copy(update={"content": content}))

        elements = [
            element.model_copy(update={"content": restored_elements[element.id]})
            if element.id in restored_elements
            else element
            for element in chunk.elements
        ]

        restored_chunks.append(
            chunk.model_copy(update={"blocks": blocks, "elements": elements})
        )

    return restored_chunks
