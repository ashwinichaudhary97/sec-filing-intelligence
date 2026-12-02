"""Tests for section-aware chunking."""

from sec2md.models import Element, Page

from sec_filing_intelligence.chunking import chunk_section


def test_table_labelled_narrative():
    content = "The auditor tested internal financial controls."

    element = Element(
        id="audit-narrative",
        content=content,
        kind="table",
        page_start=1,
        page_end=1,
    )

    page = Page(
        number=1,
        content=content,
        elements=[element],
    )

    chunks = chunk_section([page], chunk_overlap=0)

    assert len(chunks) == 1
    assert not chunks[0].has_table
    assert chunks[0].content.strip() == content
    assert element.id in chunks[0].element_ids
    assert element.kind == "table"
    assert element.content == content
