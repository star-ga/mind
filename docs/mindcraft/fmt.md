# `mindc fmt` — Canonical Formatter Reference

> Mindcraft Phase 2A. Shipped with mindc v0.6.8.

---

## 1. Overview

`mindc fmt` rewrites `.mind` source files to a canonical, deterministic form.
For a given (source, Mindcraft version) pair the output is byte-identical on
every machine, every run, forever. `mindc fmt --check` is the CI gate: exit 1
if any file deviates from the canonical form, zero writes.

On x86-64 Linux, `mindc fmt` runs the formatter written in MIND (`tools/fmt`, on the parser in `tools/front`). Its
native image is part of `mindc` (`docs/mind-tools.md`). On the other systems, and when that image cannot start or a
signal of the system ends it, it runs the formatter in Rust, which reads the source with the parser that `mindc build` and
`mindc check` use. `MINDC_MIND_TOOLS=compare` runs both and gives an
error when they differ. `mindc check` uses the formatter in Rust on each system; on x86-64 Linux it
also asks the one in MIND about a file that the first would change, so that it names no `mindc fmt` that would refuse it. **Note:** this is *not* the
same thing as RFC 0007 §7's separately-tracked "self-hosted pure-MIND
front-end" claim (`examples/mindc_mind/main.mind`) — that is a distinct,
independently-gated bootstrap proof that `mindc fmt` does not route through;
see `docs/rfcs/0007-mindcraft.md` §0.

### What the command guarantees

`mindc fmt` changes the layout of a file and nothing else:

1. **The program stays.** The formatted text parses to the same syntax tree as the input,
   positions and comments apart.
2. **A second pass changes nothing.**
3. **Nothing is lost.** Each comment, each token and the spelling of each literal stays:
   `x *= 3 + 4;`, `0x10`, `1_000`, `u8(x)`, `else if` and `Color.Red` are printed as written. No
   parentheses are added. The only words that the layout rewrites are `use` to `import`, `::` to
   `.` in the path of that import, and `[T]` to `&[T]`. The separators `;` and `,` follow the
   rules below.
4. **If a file cannot be printed so, it stays as it is.** The command writes nothing for that
   file, prints `path: format error: line:column: reason`, and exits with status 1.

The command checks this on each file that it would change, before the write: it parses its own
output, compares the tokens, the tree and the comments with those of the input, and formats
the output a second time. The same check runs for `--check`, `--diff`, `--stdin` and
`mindc check`. `mindc check --fix` compares the tokens, the tree and the comments before it
writes the fix of a lint rule. A write replaces the file in one step, follows a symbolic link,
and keeps the mode of the file. When a new file would not get the owner or group of the old one, the
formatter written in MIND writes into the old file (`docs/mind-tools.md`, "A write of a file"). Directly before that step both commands read the file again: if
another program saved it during the run, that text stays, and the command exits with status 1.

A read or a write that fails is an error with the path, the operation and the reason that the
system gives, and exit status 1. A `Mind.toml` that cannot be read stops the command before the
first file, because another `indent_width` would change each file.

The formatter written in MIND never writes a file when it is not sure that the program stays the same. It refuses
these files, which the formatter in Rust takes, and each file stays as it was:

- the word `invariant` before a name and a `{` where no block can stand, as in `return invariant x { d: 1 }`
  (`mindc check` reports such a file as `fmt::unformattable`, not as `fmt::drift`)
- a file that another program changed after it was read

On x86-64 Linux the folder part of a path can have at most 4,076 bytes: the new file beside a source would pass the
limit of the system for a path.

Up to 0.10.6 the command did not keep rule 1: `x *= 3 + 4;` became `x = x * 3 + 4;`, with exit
status 0. The changelog lists the forms.

Phase 2A ships the formatting rules of section 4, except the parts that
section 5 names as not done yet. Soft line-wrapping at
`max_line_length` is deferred to Phase 2B.

---

## 2. CLI Surface

```
mindc fmt [PATHS...] [--check] [--diff] [--stdin]
```

### Modes

| Invocation | Effect |
|---|---|
| `mindc fmt` | Format all `*.mind` files in the current directory tree, in-place. |
| `mindc fmt path/to/file.mind` | Format one file in-place. |
| `mindc fmt src/ tests/` | Format all `*.mind` files under two directories in-place. |
| `mindc fmt --check` | Exit 1 if any file would change; no writes. Prints each drifted filename to stderr. |
| `mindc fmt --diff` | Print a unified diff of each file's changes to stdout; no writes. Exit 1 if any file would change. |
| `mindc fmt --stdin` | Read source from stdin; write formatted output to stdout. Cannot be combined with positional paths. |

### Flag rules

- `--check` and `--diff` are mutually exclusive with in-place writes.
- `--stdin` is mutually exclusive with positional paths. Exit code 2 if combined.
- When no positional paths are given, the formatter walks the current directory
  recursively. Files are processed in deterministic (sorted) order.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | All files are already canonical (or `--check`/`--diff` found no drift). |
| 1 | One or more files would change (`--check`/`--diff` mode), a file could not be read or written, another program saved a file during the run, a parse error was encountered, or the output would not be the same program (the file is unchanged). |
| 2 | Invalid usage (e.g. `--stdin` combined with path arguments). |

### Write safety

These rules apply to `mindc fmt` and to `mindc check --fix`:

- Each in-place write goes to a new exclusive temporary file in the same folder,
  then a rename puts it at the `.mind` path. A file or link at an older fixed
  temporary name (`a.mind.tmp`, `a.mind.fix.tmp`) is not written through.
- A `.mind` path that is a link to a file stays a link: its target gets the new
  text, in one step.

`--diff` compares at most 2^28 pairs of an old and a new line. For more, it leaves out the equal lines at
the start and at the end, and when that is not enough, it prints all lines between them as one change.

The new text of a file has a bound: 64 bytes for each byte of the source and 1 MiB more. Each line has
the whole indent of its depth, so a short source with many levels could ask for all memory. A source
above the bound is refused with status 1, the bound is in the message, and the file is unchanged.

Only a regular file is read. A pipe or a device with a `.mind` name in a folder is an error for that
name (`it is no regular file`), and the other files are done. `mindc check` stops at such a name.
The same rule holds for `Mind.toml`: both commands stop with status 1. A `.gitignore` that cannot be
read gives `mindc check` no rules, and a note names it.

---

## 3. Configuration

Configuration lives in `Mind.toml` under `[mindcraft.format]`. When no
`Mind.toml` is found (walking upward from the current directory), all options
fall back to their canonical defaults.

```toml
[mindcraft.format]
indent_width      = 4    # spaces per nesting level; 1-16; default 4
max_line_length   = 100  # soft column limit (Phase 2B only; no effect in 2A)
trailing_comma    = true # insert trailing comma on multi-line collections
```

### Options

#### `indent_width`

- Type: unsigned integer, 1–16.
- Default: `4`.
- Controls the number of spaces per indentation level. Tabs are never emitted.
- Values below 1 or above 16 are rejected at configuration-load time with a
  diagnostic: `mindc fmt` and `mindc check` exit with status 1 and change no file.
  `mindc check --no-fmt` and a build do not read this option.

#### `max_line_length`

- Type: unsigned integer, 40–65535.
- Default: `100`.
- **Phase 2A: has no effect.** The formatter does not wrap long lines in Phase
  2A. This setting is read and validated but not acted upon. Soft line-wrapping
  at this limit is implemented in Phase 2B.
- Values below 40 are rejected at configuration-load time (impractically narrow).

#### `trailing_comma`

- Type: boolean.
- Default: `true`.
- When `true`, the formatter inserts a trailing comma after the final element of
  every multi-line collection (struct literals, struct declaration fields,
  function parameters, function call arguments, match arm bodies, array
  literals). Single-line constructs never receive a trailing comma regardless of
  this setting.

---

## 4. Formatter Rules (Phase 2A)

These eight rules are normative for Phase 2A. Each is a fixed point: applying
the rule to already-formatted output produces identical output.

### Rule 1 — Indentation

Every nesting level adds `cfg.indent_width` spaces. The formatter never emits
tab characters. Indentation is computed from the AST depth, not from the
original source indentation.

Nesting increments at:
- Function bodies (`fn ... { ... }`)
- `if`/`else` bodies
- `while` bodies
- `struct` declaration bodies
- `match` arm bodies
- Struct literal bodies
- Array literal bodies (when multi-line)

### Rule 2 — Top-level item spacing

Exactly one blank line separates top-level items (function definitions, struct
definitions, `use` declarations). No leading blank line at the start of the
file. No trailing blank line before EOF. Exactly one newline terminates the
file.

### Rule 3 — Trailing comma

When `cfg.trailing_comma == true`, a trailing comma is inserted after the final
element of any multi-line collection:

- Struct declaration fields.
- Struct literal fields.
- Function parameter lists (when the closing `)` is on its own line).
- Function call argument lists (when the closing `)` is on its own line).
- Match arm bodies.
- Array literals.

Single-line constructs — where the opening and closing delimiters are on the
same line — never receive a trailing comma.

When `cfg.trailing_comma == false`, trailing commas are stripped from all
collection tails.

### Rule 4 — Whitespace normalisation

Inside expressions:

- Multiple consecutive spaces collapse to one space.
- One space after each `,`.
- One space around binary operators: `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`,
  `>`, `<=`, `>=`, `&&`, `||`, `=`, `+=`, `-=`, `*=`, `/=`.
- `**` and `..`/`..=` range operators are written tight (no surrounding space).
- No space inside `()`, `[]`, `{}` for single-line constructs: `(x, y)` not
  `( x, y )`.
- No space between a function name and its argument list: `f(x)` not `f (x)`.
- No space before a `.`, except where the two forms have two meanings: `Color .x`
  is a field of a local `Color`, and `Color.x` is a variant of an enum `Color`.
  An enum can stand in another file, so in a file with an import the blank after
  each single name stays; a line end there becomes one space. The blank of
  `shades .Dark` stays in each file: it is a member of the module `shades`, and
  `shades.Dark` can be a variant of an enum `shades` of that module.
- One space before `{` in `if`/`else`/`while`/`fn`/`struct`/`match` keywords:
  `if cond {` not `if cond{`.

### Rule 5 — String literal passthrough

The contents of string literals are passed through bytewise. The formatter
never modifies the text inside `"..."`. This includes strings that contain
what look like MIND operators, comments, or extra whitespace, and strings that
span lines: a `//` or a blank at a line end inside such a string is data. The
rule `lint::trailing_whitespace` does not report these blanks. A number and a
character literal keep their spelling too.

### Rule 6 — Blank-line collapse inside bodies

Inside function bodies and other block constructs:

- A maximum of one consecutive blank line is preserved.
- Leading blank lines (immediately after the opening `{`) are stripped.
- Trailing blank lines (immediately before the closing `}`) are stripped.

### Rule 7 — Comment attachment

Three comment attachment rules apply:

1. **Own-line comment**: a comment on a line by itself that immediately precedes
   an item attaches to that item and is emitted at the same indentation level,
   immediately before the item.
2. **Trailing comment**: a comment on the same line as code is preserved at the
   end of that line, separated from the code by one space.
3. **Doc comment** (`///`): a doc-comment immediately preceding an item attaches
   to the item and is re-emitted immediately before it, indented identically to
   the item.
4. **Copyright/license header**: a block of `//` comments at the very top of
   the file (before any item) is preserved verbatim as the file header.

### Rule 8 — Idempotence

`format_source(format_source(src, cfg), cfg) == format_source(src, cfg)` for
all valid MIND source. Every rule above is designed as a fixed point. In
particular:

- No rule introduces constructs that another rule would then reformat.
- Trailing-comma insertion checks for an existing comma before inserting.
- Blank-line collapse is applied once in a single pass.

---

## 5. Known Limitations

### Rules that are not done yet

The rules of section 4 are the target. The command does not do these parts yet:

- **Rule 2**: the blank lines between top-level items stay as written. None is added and none is removed.
- **Rule 3**: `trailing_comma = false` has no effect. The last member of a `struct`, `enum` or `match` gets its comma as with `true`.
- **Rule 6**: the blank lines inside a body stay as written, also several in a row, and those at the start and the end of the body.
- **Rule 7**: a comment after code on the same line moves to a line of its own, below the statement or the member that it follows.

### Sources that the formatter refuses

A word that the parser accepts and ignores has no place in the output, so the
file is refused and stays as it is: `pub` before a statement that is no item
(`pub let a = 1;`), for example. The other case is a line end that decides the
meaning: `tensor.sum(x, axes=[` with `])` on the next line is a plain call,
because the reduction form takes no line end there.

A `// mind: ...` line tells the native compiler something only in an exact place
(see `docs/native-closure-lane.md`). Where the layout would switch such a line
on, `mindc fmt` writes one empty line before it, so it stays off. `mindc check
--fix --no-fmt` adds no line and refuses the file.

### Phase 2B — Soft line-wrap deferred

`max_line_length` is validated at configuration-load time but **has no effect**
in Phase 2A. Lines that exceed the configured limit are not wrapped. Soft
line-wrapping is implemented in Phase 2B.

### No per-target sections

`[mindcraft.cpu]`, `[mindcraft.gpu]`, and `[mindcraft.cerebras]` per-target
configuration sections are planned (RFC 0007 §5) but not yet implemented.
They will be parsed and ignored by Phase 2A; Phase 3+ will activate them.

### No `[mindcraft.overrides]` glob support

The `[[mindcraft.overrides]]` glob-scoped override layer (RFC 0007 §5) is not
yet implemented. The `overrides` key is accepted in `Mind.toml` to avoid parse
errors but its contents are ignored. Implementation is planned for Phase 5.

---

## 6. Usage Examples

Format all `.mind` files under `src/`:

```
mindc fmt src/
```

Dry-run in CI (exit 1 on any drift):

```
mindc fmt --check
```

Preview changes without writing:

```
mindc fmt --diff src/
```

Editor integration (format the buffer via stdin):

```
mindc fmt --stdin < buffer.mind
```
