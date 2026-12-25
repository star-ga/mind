# Native program count

This page replaces the older "RUNS burndown" roadmap. That page counted symbols
with a classifier outside this repository, so this tree cannot reproduce its
numbers.

## Measured count

The count comes from the language conformance corpus:
[`lang-conformance-status.md`](lang-conformance-status.md), generated from
`tests/lang_conformance/ROWS.tsv` and `tests/lang_conformance/KNOWN_GAPS.tsv`.
A row is accepted end to end when check, native build and run give the verdict
that the specification demands.

The table at the head of that page is the count: valid rows, rows accepted end to end, and the
share for each family. The gaps are listed there by row, and
[`lang-conformance.md`](lang-conformance.md) describes the gate.
