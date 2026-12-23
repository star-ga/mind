# tools/front

One lexer, name table, tree and parser in pure MIND, for the tools that read MIND source.
`tools/front_check` holds its cases. No command of the compiler uses it.

## Not covered yet

A line of an `invariant` field value that has a `}` and a `//` between or behind quotes: there are
four known forms of such a line that this parser accepts and the host's parser refuses. No `.mind`
file of the repository has one. This must be closed before a command uses this parser by default.
