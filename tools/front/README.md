# tools/front

One lexer, name table, tree and parser in pure MIND, for the tools that read MIND source.
`tools/front_check` holds its cases. `mindc fmt` uses it on x86-64 Linux (`tools/fmt`).

## Not covered yet

A line of an `invariant` field value that has a `}` and a `//` between or behind quotes: there are
four known forms of such a line that this parser accepts and the host's parser refuses. No `.mind`
file of the repository has one. The formatter refuses each value of a field that has a `"` and, behind it
on the same line, a `}` or a `//` (`tools/fmt/fmt_unsure.mind`). That guard goes away when this parser has
the exact rule. Another command that uses this parser by default needs the same guard until then.

The scan takes `invariant NAME {` for a block wherever it stands. In `return invariant x { .. }` the
parser then finds a name and a record, and a `//` in a string there could pass for a comment. The host's
parser refuses such a text. The same guard of the formatter refuses it.
