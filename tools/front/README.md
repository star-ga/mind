# tools/front

One lexer, name table, tree and parser in pure MIND, for the tools that read MIND source.
`tools/front_check` holds its cases. `mindc fmt` uses it on x86-64 Linux (`tools/fmt`).

## Not covered yet

The scan takes `invariant NAME {` for a block wherever it stands. In `return invariant x { .. }` the
parser then finds a name and a record, and a `//` in a string there could pass for a comment. The host's
parser refuses such a text when the two readings differ. The formatter refuses each one
(`tools/fmt/fmt_unsure.mind`).
