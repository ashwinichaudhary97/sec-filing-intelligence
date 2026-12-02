# Failure Log

Problems encountered while building and evaluating the RAG system,
what caused them, and what worked or did not work.

## Financial table splitting

Reducing SEC2MD's maximum table size to 512 tokens split Apple's
cash flow statement into two blocks. The statement title was lost,
and the second block did not retain the year headers or financial
units.

The split also introduced derived element IDs.

Keeping the table intact preserved its context but produced
larger chunks.

A small preprocessing layer separated the table context before
native splitting and restored it afterward. Preceding row-group
headings were also retained.

The integrated pipeline preserved all 458 rows across 49
standard section tables in the sample filing.

Actual embedding token limits and retrieval effectiveness
will be evaluated later.
