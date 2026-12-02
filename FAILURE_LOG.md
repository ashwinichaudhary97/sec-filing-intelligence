# Failure Log

Problems encountered while building and evaluating the RAG
system, what caused them, and what worked or did not work.

## Financial table splitting

Reducing SEC2MD's maximum table size split Apple's cash flow
statement and removed important table context.

A small preprocessing layer separated the context before
native splitting and restored it afterward. Preceding
row-group headings were also retained.

The sample validation preserved 458 rows across 49 standard
section tables.

## Incomplete section extraction

Some filings contained elements outside extracted sections.
Section extraction also returned no sections for certain
filings.

Full-document chunking retained these elements instead of
discarding them. Section metadata remained optional.

## Embedding token overflow

SEC2MD's estimated token counts differed from the selected
embedding tokenizer. Smaller native chunk sizes reduced the
number of oversized chunks but did not eliminate them.

The remaining 96 oversized chunks were corrected using
native block boundaries and tokenizer-aware splitting.
Header-only tables required separate cell handling.

The final corpus contained no chunks above the embedding
token limit. Content coverage screening reported no flags,
although complete semantic preservation was not established.
