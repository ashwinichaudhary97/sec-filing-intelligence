"""Tokenizer-aware overflow correction for SEC2MD chunks."""

import re
from dataclasses import dataclass

from semantic_text_splitter import TextSplitter
from tokenizers import Tokenizer

_SEPARATOR = re.compile(r"\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*")


@dataclass(frozen=True)
class Fragment:
    """Embedding representation and original content."""

    content: str
    embedding_text: str


class OverflowSplitter:
    """Split oversized content without silently truncating it."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        max_tokens: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def count(self, text: str) -> int:
        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
            ).ids
        )

    def fits(self, text: str) -> bool:
        return self.count(text) <= self.max_tokens

    def fragment(self, content: str, prefix: str) -> Fragment:
        embedding_text = prefix + content

        if not self.fits(embedding_text):
            raise ValueError("Fragment exceeds model token limit")

        return Fragment(content, embedding_text)

    def split_text(
        self,
        content: str,
        prefix: str,
    ) -> list[Fragment]:
        if self.fits(prefix + content):
            return [self.fragment(content, prefix)]

        capacity = min(
            400,
            self.max_tokens - self.count(prefix) - 8,
        )

        if capacity < 32:
            raise ValueError("Insufficient token budget for content")

        splitter = TextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            capacity,
            overlap=min(40, capacity // 5),
            trim=False,
        )

        fragments = []
        covered = bytearray(len(content))

        for offset, text in splitter.chunk_indices(content):
            end = offset + len(text)

            if content[offset:end] != text:
                raise ValueError("Fragment source mismatch")

            covered[offset:end] = b"\x01" * len(text)
            fragments.append(self.fragment(text, prefix))

        if any(
            not covered[index] and not char.isspace()
            for index, char in enumerate(content)
        ):
            raise ValueError("Text content was lost")

        if not fragments:
            raise ValueError("No text fragments generated")

        return fragments

    @staticmethod
    def cells(line: str) -> list[str]:
        line = line.strip()

        if not line.startswith("|") or not line.endswith("|"):
            raise ValueError("Unrecognized table row")

        return [cell.strip() for cell in re.split(r"(?<!\\)\|", line[1:-1])]

    def split_table(
        self,
        content: str,
        prefix: str,
    ) -> list[Fragment]:
        lines = content.splitlines()

        separators = [
            index for index, line in enumerate(lines) if _SEPARATOR.fullmatch(line)
        ]

        if len(separators) != 1 or separators[0] == 0:
            raise ValueError("Unrecognized table header structure")

        separator_index = separators[0]
        header_index = separator_index - 1

        header = lines[header_index].strip()
        labels = self.cells(header)

        separator = "|" + "|".join("---" for _ in labels) + "|"

        context = "\n".join(lines[:header_index]).strip()

        rows = [line.strip() for line in lines[separator_index + 1 :] if line.strip()]

        if not rows:
            fragments = []

            for index, value in enumerate(labels):
                if not value:
                    continue

                metadata = [
                    context,
                    f"Source table column: {index + 1}",
                ]

                cell_prefix = (
                    prefix
                    + "\n".join(part for part in metadata if part)
                    + "\nContent: "
                )

                fragments.extend(self.split_text(value, cell_prefix))

            if not fragments:
                raise ValueError("Table has no populated cells")

            return fragments

        fragments = []
        table_prefix = "\n\n".join(
            part for part in (context, header, separator) if part
        )

        for row in rows:
            cells = self.cells(row)

            if len(cells) != len(labels):
                raise ValueError("Ambiguous table column alignment")

            row_content = table_prefix + "\n" + row

            if self.fits(prefix + row_content):
                fragments.append(self.fragment(row_content, prefix))
                continue

            row_label = ""

            if len(cells) > 1 and cells[0]:
                if self.count(cells[0]) <= 64:
                    row_label = cells[0]

            for index, value in enumerate(cells):
                if not value:
                    continue

                column = labels[index] or f"Column {index + 1}"

                metadata = [
                    context,
                    f"Column: {column}",
                ]

                if row_label and index != 0:
                    metadata.append(f"Row label: {row_label}")

                cell_prefix = (
                    prefix
                    + "\n".join(part for part in metadata if part)
                    + "\nContent: "
                )

                if not self.fits(cell_prefix + value):
                    if re.fullmatch(
                        r"[\d\s.,%$()+\-]+",
                        value,
                    ):
                        raise ValueError("Numeric cell cannot fit intact")

                fragments.extend(self.split_text(value, cell_prefix))

        if not fragments:
            raise ValueError("No table fragments generated")

        return fragments

    def split_chunk(self, chunk) -> list[Fragment]:
        """Correct overflow using native SEC2MD block boundaries."""
        content = chunk.content
        embedding_text = chunk.embedding_text

        if self.fits(embedding_text):
            return [Fragment(content, embedding_text)]

        if not content or not embedding_text.endswith(content):
            raise ValueError("Unexpected embedding text structure")

        prefix = embedding_text[: -len(content)]

        if not chunk.has_table:
            return self.split_text(content, prefix)

        fragments = []

        for block in chunk.blocks:
            block_content = block.content

            if not block_content.strip():
                continue

            if self.fits(prefix + block_content):
                fragments.append(self.fragment(block_content, prefix))
                continue

            if block.block_type == "Table":
                fragments.extend(self.split_table(block_content, prefix))
            else:
                fragments.extend(self.split_text(block_content, prefix))

        if not fragments:
            raise ValueError("No block fragments generated")

        return fragments
