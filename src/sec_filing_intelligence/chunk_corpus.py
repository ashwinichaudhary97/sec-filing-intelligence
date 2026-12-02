"""Build retrieval chunks from the frozen parsed corpus."""

import json
import tomllib
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download
from sec2md.models import Page, Section
from tokenizers import Tokenizer

from sec_filing_intelligence.chunking import chunk_section
from sec_filing_intelligence.corpus_processing import file_hash
from sec_filing_intelligence.overflow import OverflowSplitter


def load_splitter(config_path: Path) -> OverflowSplitter:
    """Load the pinned embedding tokenizer without truncation."""
    with config_path.open("rb") as file:
        config = tomllib.load(file)

    tokenizer_path = hf_hub_download(
        repo_id=config["model_id"],
        filename="tokenizer.json",
        revision=config["revision"],
        local_files_only=True,
    )

    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    return OverflowSplitter(
        tokenizer,
        config["max_sequence_tokens"],
    )


def build_filing_chunks(
    document: dict,
    splitter: OverflowSplitter,
) -> list[dict]:
    """Generate token-compliant chunks with source provenance."""
    metadata = document["metadata"]

    pages = [Page.model_validate(page) for page in document["pages"]]

    sections = [Section.model_validate(section) for section in document["sections"]]

    source_elements = {
        element.id: element for page in pages for element in page.elements or []
    }

    section_membership = defaultdict(set)
    section_metadata = {}

    for index, section in enumerate(sections):
        section_metadata[index] = {
            "section_index": index,
            "part": section.part,
            "item": section.item,
            "item_title": section.item_title,
        }

        for page in section.pages:
            for element in page.elements or []:
                section_membership[element.id].add(index)

    header = (
        f"{metadata['company_name']} | "
        f"{metadata['ticker']} | "
        f"FY{metadata['fiscal_year']}"
    )

    native_chunks = chunk_section(
        pages,
        header=header,
        chunk_size=320,
        chunk_overlap=64,
        max_table_tokens=256,
    )

    records = []
    covered_sources = set()

    for index, chunk in enumerate(native_chunks):
        fragment_ids = list(dict.fromkeys(chunk.element_ids))

        source_ids = list(
            dict.fromkeys(value.split(":part-", 1)[0] for value in fragment_ids)
        )

        if not source_ids:
            raise ValueError("Chunk has no source references")

        if not set(source_ids).issubset(source_elements):
            raise ValueError("Unknown source element")

        covered_sources.update(source_ids)

        section_indices = sorted(
            {
                section_index
                for source_id in source_ids
                for section_index in section_membership[source_id]
            }
        )

        parent_id = f"{metadata['accession']}:{index}"

        original_tokens = splitter.count(chunk.embedding_text)

        corrected = original_tokens > splitter.max_tokens

        fragments = splitter.split_chunk(chunk)

        if not fragments:
            raise ValueError("No output fragments")

        for fragment_index, fragment in enumerate(fragments):
            actual_tokens = splitter.count(fragment.embedding_text)

            if actual_tokens > splitter.max_tokens:
                raise ValueError("Embedding token limit exceeded")

            if not fragment.content.strip():
                raise ValueError("Empty chunk content")

            record = {
                "chunk_id": f"{parent_id}:{fragment_index}",
                "parent_chunk_id": parent_id,
                "native_chunk_index": index,
                "fragment_index": fragment_index,
                "fragment_count": len(fragments),
                "ticker": metadata["ticker"],
                "company_name": metadata["company_name"],
                "cik": metadata["cik"],
                "sector": metadata["sector"],
                "fiscal_year": metadata["fiscal_year"],
                "form": metadata["form"],
                "accession": metadata["accession"],
                "filing_date": metadata["filing_date"],
                "report_period": metadata["report_period"],
                "source_url": metadata["source_url"],
                "content": fragment.content,
                "embedding_text": fragment.embedding_text,
                "parent_content": chunk.content if corrected else None,
                "parent_has_table": chunk.has_table,
                "overflow_corrected": corrected,
                "original_actual_tokens": original_tokens,
                "actual_tokens": actual_tokens,
                "page_range": list(chunk.page_range),
                "display_page_map": chunk.display_page_map,
                "source_element_ids": source_ids,
                "fragment_element_ids": fragment_ids,
                "sections": [section_metadata[value] for value in section_indices],
                "provenance_scope": ("parent_chunk" if corrected else "native_chunk"),
            }

            records.append(record)

    if covered_sources != set(source_elements):
        raise ValueError("Incomplete source element coverage")

    if len({record["chunk_id"] for record in records}) != len(records):
        raise ValueError("Duplicate chunk identifiers")

    return records


def build_chunk_corpus(
    manifest_path: Path,
    output_path: Path,
    splitter: OverflowSplitter,
) -> dict:
    """Write candidate retrieval chunks atomically."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if len(manifest) != 60:
        raise ValueError("Expected 60 frozen filings")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(".tmp")

    total_chunks = 0
    corrected_parents = 0
    corrected_fragments = 0
    native_count = 0
    maximum_tokens = 0
    token_sum = 0
    seen_accessions = set()

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as output:
            for index, metadata in enumerate(manifest, start=1):
                accession = metadata["accession"]

                if accession in seen_accessions:
                    raise ValueError("Duplicate filing accession")

                seen_accessions.add(accession)

                path = Path(metadata["parsed_path"])

                if file_hash(path) != metadata["parsed_sha256"]:
                    raise ValueError(f"Parsed hash mismatch: {path}")

                document = json.loads(path.read_text(encoding="utf-8"))

                if document["metadata"]["accession"] != accession:
                    raise ValueError("Parsed accession mismatch")

                records = build_filing_chunks(
                    document,
                    splitter,
                )

                parents = {record["parent_chunk_id"] for record in records}

                corrected = {
                    record["parent_chunk_id"]
                    for record in records
                    if record["overflow_corrected"]
                }

                native_count += len(parents)
                corrected_parents += len(corrected)

                corrected_fragments += sum(
                    record["overflow_corrected"] for record in records
                )

                for record in records:
                    output.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    tokens = record["actual_tokens"]
                    maximum_tokens = max(maximum_tokens, tokens)
                    token_sum += tokens

                total_chunks += len(records)

                print(
                    f"[{index:02d}/60]",
                    metadata["ticker"],
                    f"FY{metadata['fiscal_year']}",
                    "| Native:",
                    len(parents),
                    "| Final:",
                    len(records),
                    "| Corrected:",
                    len(corrected),
                )

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return {
        "filings": len(manifest),
        "native_chunks": native_count,
        "corrected_parents": corrected_parents,
        "corrected_fragments": corrected_fragments,
        "final_chunks": total_chunks,
        "maximum_actual_tokens": maximum_tokens,
        "mean_actual_tokens": round(
            token_sum / total_chunks,
            2,
        ),
        "output_path": output_path.as_posix(),
        "sha256": file_hash(output_path),
    }
