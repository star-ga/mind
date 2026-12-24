# MIND Core Error Model

MIND Core normalizes public-facing errors so tooling can parse them reliably.

## Error classes

- **Parse / type errors**: surfaced as structured diagnostics.
- **IR verification errors**: failures of the public IR invariants.
- **Autodiff errors**: failures and validation errors encountered during automatic
  differentiation of Core IR modules.
- **MLIR lowering errors**: failures while translating canonical IR into MLIR
  (behind the `mlir-lowering` feature).
- **Runtime and artifact-production errors**: execution failures, unavailable
  backends, and deterministic compiler-side materialization refusals.

## Diagnostic formats

`mindc` supports structured and human diagnostics:

```
mindc --diagnostic-format human   # default; multi-line with spans and notes
mindc --diagnostic-format short   # single line, grep-friendly
mindc --diagnostic-format json    # one diagnostic per line of JSON
```

JSON diagnostics are line-delimited with a stable shape:

```
{
  "phase": "parse",
  "code": "E1001",
  "severity": "error",
  "message": "unexpected token `)`; expected identifier",
  "span": {
    "file": "simple.mind",
    "line": 3,
    "column": 11,
    "length": 1
  },
  "notes": [
    "while parsing function `main`"
  ],
  "help": "check for an extra trailing comma or remove the unmatched `)`"
}
```

Human output uses consistent phase prefixes (`error[parse]`, `error[type-check]`,
etc.), includes caret highlights when spans are available, and respects
`--color` / `MINDC_COLOR` for ANSI styling.

All error variants propagate non-zero exit codes from the CLI.

## Error codes

Every diagnostic carries a stable code for the Core v1 pipeline phase:

- Parse: `E1xxx`
- Type-check: `E2xxx`
- IR verification: `E3xxx`
- Autodiff: `E4xxx`
- MLIR lowering: `E5xxx`
- Runtime and artifact production: `E6xxx`

`E1108` ("Nesting too deep", in force in the spec catalog) refuses source that
nests deeper than 256 levels (rule R-DEPTH). A level is one open form: the body
block of an item, a `{ }` block, a parenthesis, a brace expression, the argument
list of a call, an index, a prefix operator, a `&` of a type, a parenthesis type,
a pattern parenthesis, an `else if` link. A name, a literal, a plain type name, a
statement keyword and an item header are no level. In a function body, `return`
with 255 nested parentheses is the deepest that parses (256 levels with the block);
in a const initializer, a header type or a bare `mind eval` expression 256 pass.
The token that opens level 257 gets `E1108` with `nesting is deeper than the
parser limit of 256`: the brace of a block (a loop, a closure, a `region`, an `if`
value and an `else if` too) or the opening token of an empty form (`()`, `[]`,
`S {}`, `f()`). A prefix operator, a `&` or `*` of a type and an index are refused at
the first token in the form. A block with no expression is a level too. The tests
`nesting_limit_boundary_is_pinned` and `boundary_fixtures_t096_and_t097` pin it.

`mindc` and `mind` compile on one thread with a fixed stack (16 MiB in release, 256
MiB in debug), so no limit depends on the host stack (`host_stack_does_not_matter`
runs under `ulimit -s 1024`). A `libmind` caller of the parser provides its own
stack (a later release removes this need).

`E1108` also refuses a tree that is too tall. A long run of binary operators, `as`
casts or trailers (`.f()`, `.field`, `[i]`, `?`) nests nothing in the source, yet
every later pass recurses once per link. The parser counts one unit per link on a
path (two per `&&` or `||`; the first trailer of an atom is a level, not a link; an
open level costs none) and refuses height 201 with `expression is taller than the
parser limit of 200`. Links in sibling arguments do not add up. Arm `i` of a
`match` counts `i` units: 201 arms pass (`chain_limit_boundary_is_pinned` pins each).

Both refusals give exit status 1 and no artifact for `mindc check`, `mindc fmt`,
`mindc FILE --emit-mic3` and `mindc build FILE` (the native backend prints no hint to
select the MLIR backend). A module that FILE imports is read by the project resolver,
which this rule does not cover yet. `mind_binary_has_the_same_limit` and
`fmt_and_check_name_the_parse_code` assert `mind eval` (status 2) and the `[E1108]` text.
For a source that holds the word `raw_memory`, the native compiler reads the mark first.
A wrong mark gives `E2502` and exit status 3.

Shape validation for Core v1 operators is also surfaced during type checking:

- Broadcast compatibility: `E2101`
- Rank or shape expectation mismatches (including invalid reductions): `E2102`
- Matmul inner-dimension mismatches: `E2103`

Slice call validation with `std-surface` reports:

- `E2032`: unsupported slice ABI shape or an argument without a proven
  compatible dynamic-array layout.
- `E2033`: a borrowed slice capability would be erased, escaped, or used for
  an operation it does not permit.
- `E2034`: a collection-owner field or indexed owner slot would be replaced by
  a status, scalar, or different declared collection type.

These are type-checking refusals before artifact emission. See
[slice calls](type-system.md#slice-calls) for the supported boundary.

`E2035` rejects duplicate struct declarations in one source module. Inline
`module { ... }` blocks are transparent declaration lists and share that
namespace. Separate project files may declare structs with the same name.

`E2036` rejects a proven non-integer or opaque-handle right-hand side assigned
to an `i8`, `u8`, `i16`, or `u16` array element. This prevents an opaque handle
from being silently truncated to the destination cell width.

`E2038` refuses a comparison that would compare string handles instead of
bytes. For `==` of a string and an operand not known to be a string, the
message is:

    `==` compares a string with an operand not known to be a string; it would compare handles, not bytes, and report equal text as unequal — use `string_eq(a, b)` for byte-wise equality

`!=` uses the same sentence with `!=`. Two operands whose types are not known
at compile time use that sentence with "two operands whose types are not known
at compile time, so both may be strings". A string-literal `match` pattern on
a scrutinee not known to be a string says to use `string_eq(s, "...")`.
Give the operand a declared `string` type, or compare bytes with `string_eq`
from `std.string`.

`E2039` refuses an `extern` calling convention that has no lowering row on
the compile target: `callconv(.aapcs)` on x86-64, `callconv(.win64)` with
varargs, `callconv(.sysv)` on a Windows target, and `callconv(.sysv)` or
`callconv(.win64)` on aarch64. The compiler never lowers a declaration with
another convention. `extern "C"` resolves from the compile target, not the
host that runs the compiler.

`E2040` refuses a by-value `#[repr(C)]` struct parameter or return in a
module-scope `extern` signature, callback types included. Pass a pointer
(`*const T` or `*mut T`).

`E2041` refuses, by name, a call to an intrinsic that has no MLIR lowering:
a native-backend row, such as the AVX2 `__mind_ymm_*` and `__mind_vp*` rows,
`__mind_cpu_features_v1`, the timing rows and the shared-memory rows. Every
MLIR build (`mindc build`, `--emit-obj`, `--emit-shared`) refuses it before it
lowers or links, with no artifact. `mindc check`, `--emit-mic3` and
`--emit-evidence` accept the call, because the native backend lowers it. Build
with `--backend native`, or remove the call. `__mind_argc` and `__mind_argv`
lower on the MLIR backend. On the native backend only the self-host compiler
lowers them today: `mindc build --backend native` does not admit them yet.

`E2042` refuses a file that imports a local, non-`std` module when no
`Mind.toml` governs it (in its directory or a parent). `mindc build <file>`
reports `error[build][E2042]: ...`; `mindc check`, `mindc test` and
`mindc <file>` report `error[type-check][E2042]: ...`. Each exits 1. Without a
project only the named file is compiled, so the import has no module to bind
to. The error names each local import. Add a `Mind.toml` in that directory or a
parent, so that the imported modules compile with the file.

`E2043` refuses a `[build] backend` value that names no code-generation
backend. The message is:

    E2043: `[build] backend = "<raw>"` names no code-generation backend (expected `mlir` or `native`); refusing rather than building with a default

Set `<raw>` to `mlir` or `native`. The same code refuses `[build] backend = "native"` on
a command that compiles only through the MLIR project pipeline:

    E2043: `[build] backend = "native"` selects the native bridge, but this command compiles through the MLIR project pipeline, which cannot honor it; refusing rather than building an MLIR artifact. Build the package with `mindc build` from its own root.

It also refuses a code-generation name (`native` or `mlir`) in
`[targets.<name>] backend`, because that key selects the target class
(`cpu|gpu|tpu|npu|lpu|dpu|fpga|cerebras|wasm`):

    E2043: `[targets.<name>] backend = "<value>"` names a code-generation backend, but that key selects the target class (cpu|gpu|tpu|npu|lpu|dpu|fpga|cerebras|wasm); set `[build] backend = "<mlir-or-native>"` to select the code-generation route.

`E2044` refuses a `--backend` flag that disagrees with `[build] backend` in
Mind.toml. The message is:

    E2044: `--backend <flag>` disagrees with `[build] backend = "<manifest>"` in Mind.toml; refusing to choose one. Remove the flag or change the manifest.

Remove the flag or change the manifest.

In a manifest-captured project, a bare cross-module name is resolved against
the current module's exact imports. If multiple imported modules export the
same bare function or type name, the checker refuses it with `E2003` for a
call or `E2002` for a type; qualify the type or remove the conflicting import.
An unimported sibling cannot supply the signature or symbol for an imported
call. Legacy explicit multi-file checks retain their implicit project metadata
when no manifest-captured import scope is available.

A function does not see a `let` outside of it, which belongs to the statements of a
script. A read of such a name in a function, and an assignment to it, is `E2002` at the
name, for `mindc check`, `mindc test` and every build. Write `const g`, or give
the value as a parameter.

The E6xxx assignments distinguish host capability from compiler lowering:

- `E6002`: the requested backend is unavailable on the current host or build.
- `E6009`: a language-valid aggregate cannot be materialized into the runnable
  artifact representation, including a deterministic materialization limit.
  This includes struct-owned fixed-array record element-field receivers, which
  do not yet have a runnable representation, while a declared fixed-array
  return may be indexed for a record field on the supported Rust/MLIR path and
  fixed-array struct fields with `i64` or `f64` scalar cells do.
- `E2045`: the compiler refuses an extern binding (see "Extern bindings" in
  the language spec). The cases are: a bad library name, a library name in the
  base set, two bindings for one name, a target with no link row for a library,
  varargs in a `bind(.address)` block, and an address call in the evaluator.
- `E6012`: the link failed and the unit calls extern names with the base
  binding. The message lists these names and the linker text. Declare the
  library of each name with `bind("<soname>")` on its extern block. Exit 1. No
  artifact is written.
- `E6010`: a `Mind.toml [exports] c_abi` entry is invalid. This is a user
  configuration error and does not indicate backend capability.
- `E6011`: the native backend's compiler process failed
  (`error[backend-native][E6011]: ...`). `mindc build --backend native` streams
  the source image into a child compiler. The code is used when that child
  could not be started (the OS error is named, for example `Permission denied`
  or `Cannot allocate memory`), when a pipe to it failed (for example
  `Broken pipe` because the child died before reading its input), when it was
  terminated by a signal, or when it could not be reaped. A loader failure
  under an address-space cap (`RLIMIT_AS`) usually appears as termination by
  `SIGSEGV` after a broken pipe. The bridge always reaps the child first. The
  report then names the outcome on a `compiler process:` line: the exit
  status, or the signal number and name. A child that keeps running after a
  stream failure is killed with `SIGKILL` after 5 seconds and reported as
  killed. The report also shows the child's stderr: the first 16 KiB and the
  last 48 KiB, with the number of bytes left out in between. The exit status
  is the child's own nonzero status, `128 + signal` for a signal, or 2. No
  artifact is written. A child that read the whole image and exited nonzero has
  rejected the program, not failed as a process. That keeps its own uncoded
  message (`pure-MIND compiler rejected the program (exit N)`) and exit status.

Every refusal above exits nonzero. `E6009` is emitted before a runnable artifact
is published and is not a type error.

## Runtime trap exit codes

A compiled MIND program that hits one of these runtime traps terminates at once
with a fixed exit status. Where both backends (`--backend native` and
`--backend mlir`) can hit the event, they use the same status:

| Exit | Event |
|------|-------|
| 70 | Allocation trap. Native backend, explicit layout: arena exhausted at a library site or a literal site; the program writes `error: native arena exhausted` to stderr first. MLIR backend and `--emit-shared` library: the runtime gets 0 from the allocator in a vec, map, string, region or file-reader caller, a vec, map or string record cannot be real (negative length, length above capacity), or `__mind_vec_zeroed` gets a count whose byte size overflows; the process writes the fixed line `error: runtime allocation trap` and one newline (31 bytes) to stderr in one write call, then exits at once with status 70. The line is the same bytes on every run, and the trap writes nothing to stdout. An allocation call written in user code (`__mind_alloc`, `__mind_calloc`) returns 0 instead on the MLIR backend and in a shared library. On the native backend the allocation calls of user code are `__mind_alloc` and `__mind_realloc`: each returns 0 only in a source whose leading comment block holds the opt-in line `// mind: native_alloc = ret0` (and no `// mind: native_alloc = bump` line); without that line it stops like a library site. |
| 77 | Array index out of bounds (see [array semantics](ARRAY_SEMANTICS.md)). |
| 78 | C call through a null address (`bind(.address)`, MLIR backend). The process exits at once and writes nothing. |
| 79 | Integer division trap (below). |
| 134 | Assert trap (`__mind_assert_fail`, one argument). The process exits at once and writes nothing. Same status as the MLIR runtime SIGABRT path. |

### Integer division trap

For `i64` operands, `x / 0` and `x % 0` are
a deterministic trap: the process performs no further action (in particular it
writes nothing more to any file descriptor) and exits with status **79**. A
native build gives the wrapped result for the other edge: `INT_MIN / -1` is
`INT_MIN` and `INT_MIN % -1` is `0`. An MLIR build still traps there with
status 79 (open defect: the language defines the wrapped result). For
`i8`/`i16`/`i32` operands a zero divisor traps the same way; the narrow
`MIN / -1` pair does not trap and gives `MIN` (remainder `0`), the result of
dividing the sign-extended values as `i64` and narrowing.

The in-process engines do the same as the MLIR build. The tree evaluator (`mindc test`,
`mind eval`) and the IR interpreter (`eval_ir`) have no process to end, so the
trap is a typed evaluation error: `EvalError::DivZero` for a zero divisor and
`EvalError::DivOverflow` for `INT_MIN / -1` and `INT_MIN % -1`. Under
`mindc test` the test fails with that message. `mind eval` prints the message
on stderr, prints nothing on stdout, and exits with status **79**.
`tests/div_trap_engine_parity.rs` runs one table of cases through all of these
engines and both compiled builds.

Unsigned operands divide as unsigned values and trap only on a zero divisor:

- MLIR backend: `u8`/`u16`/`u32`/`u64` locals, parameters, return values,
  const items, struct fields, elements and payloads use unsigned division (`divui`/`remui`), and a
  zero divisor traps with status 79 (`const BIG: u64 = 18446744073709551615;` then `BIG / 2` gives
  `9223372036854775807`; `tests/int_types_run.rs`).
- Native backend: `u8`/`u16`/`u32` values are kept zero-extended to their
  declared width. A `let`, an assignment and a parameter of such a type
  truncate the value they receive, a function returning one truncates its
  return value, a struct field of such a type truncates an arithmetic value
  stored into it (in a struct literal or a field assignment), and an 8- or
  16-bit result of `+`, `-`, `*`, `/`, `%` or `<<` is truncated before it is
  used. The result is typed by the same narrow rules the MLIR backend uses: a
  call to a function returning an 8- or 16-bit type has that type, a shift has
  the type of its left operand and takes its count modulo that width
  (`a << 9` on `u8` shifts by 1), and `&`, `|` and `^` give a width-neutral
  result, so arithmetic over two such results, or over one and a literal, is
  not truncated. A `/` or `%` therefore sees the wrapped values (with
  `a: u8 = 200` and `b: u8 = 100`, both `let d: u8 = a + b; d / 3` and
  `(a + b) / 3` are `14`, and `((a << 1) + 200) % 11` is `0`) and gives the
  unsigned result; a zero divisor, including one produced by wrapping, traps
  with status 79. Signed `i8`/`i16`/`i32` values are sign-extended the same
  way. Division of 64-bit unsigned values is **not implemented natively**. The
  native backend refuses (builds nothing) when a `/` or `%` sits in a function
  that can hold a `u64`/`usize` value: the function's signature or body spells
  `u64` or `usize` (an annotation, a cast, a generic argument; comments and
  string literals do not count), or names a function whose return type spells
  it, a struct or enum whose declaration spells it (or one of its fields or
  variants), or a type alias, const or static of such a type. Build such a
  program with the MLIR backend.

The declared width governs the value at the binding site, for floats as for
integers. A `let` declared `f32` converts an `f64` value to `f32` (IEEE round to
nearest even, the conversion `x as f32` emits), the same way an `i64` value bound
to an `i8` let wraps: `let c = 1.5; let a: f32 = c` and `let a: f32 = 0.1` both
hold the `f32` nearest the value. On the MLIR backend in 0.10.3 the rule applies
at a `return` in a `-> f32` fn and at an argument to an `f32` parameter. It also
applies at an `extern "C"` `f32` argument, a `let` and an assignment. A `let` or
an assignment converts only a proven `f64` value. The compiler proves a literal,
an `f64` parameter, the result of a MIND fn declared `-> f64`, an `as f64` cast,
and `+ - * / %` over one of them. In a branch or a loop body, it does not prove an `f64` parameter or
call result yet. Such a value is a build error (`mlir-opt` type mismatch), never
a wrong value. A top-level `let` declared `f32` converts the same way. `mindc
test` rounds at a `let`, a parameter and a return. It does not round an
assignment yet.

On the MLIR backend and in `mindc test` an `i32`/`u32` result of `+`, `-`, `*`, `/` or `<<`
wraps at 32 bits, for a parameter and for a local variable (with `a: u32 = 0` and `b: u32 = 1`,
`let q: u32 = (a - b) / 2;` gives `2147483647`, and an `i32` `MIN / -1` is `MIN`). The native
backend wraps such a result only when it is bound (a `let`, an assignment, an argument, a
return value or a struct field). So the native backend refuses (builds nothing) a `/` or `%`
when:

- an operand is an unbound `i32`/`u32` arithmetic result (`let d: u32 = a - b;
  d / 2` is `2147483647` on both backends), including arithmetic that reaches
  an `i32`/`u32` value through `&`, `|`, `^`, `<<` or `>>` (with `b: u32`,
  `((b >> 1) - 7) % 11` is refused like `(b - 7) % 11`);
- an operand contains an `i32`/`u32` `>>` whose count is not a decimal
  literal from 0 to 31 (MLIR takes that count modulo 32);
- an operand's unbound arithmetic involves a call to a function returning
  `i32`/`u32`, a struct field whose name any struct declares with a narrow
  integer type, a `u8` array element of a struct field, or a method returning a
  narrow integer type (MLIR narrows those leaves, the native lattice does not);
- one operand has a narrow integer type and the other is a wide integer, or a
  narrow integer of the other signedness (an integer literal never counts as
  a mismatch here), or a field name is declared with different types by two
  structs;
- an `i32`/`u32` operand meets an integer literal that is not a decimal of at
  most 9 digits, or the other operand has a different 32-bit type;
- it is a `/` with an `i32` operand when neither the divisor nor the dividend
  is such a small literal, unless the quotient is bound straight to an `i32`
  slot: the initial value of a `let` or the value of an assignment of an `i32`
  name, the operand of a `return` in a function returning `i32`, or the value
  stored to an `i32` struct field. With `a: i32` and `b: i32`, `let x: i32 = a / b;` builds (and
  `MIN / -1` gives `MIN`), while `if a / b == a`, `(a / b) as i64` and a bare
  tail expression `a / b` are refused.

Every other integer division truncates toward zero, and every other remainder
has the sign of the dividend (`-7 / 2 == -3`, `-7 % 2 == -1`, `7 % -2 == 1`).

Shift counts are taken modulo 64 for `i64`: `x << n` and `x >> n` use
`n & 63`, so a count of 64 shifts by 0, 65 by 1, and -1 by 63. `>>` is
arithmetic for signed operands. An 8- or 16-bit left operand takes its count
modulo its width on both backends (`n & 7`, `n & 15`). **Open defects (shifts
outside a division):** the native backend applies that narrow count rule only
when its lattice types the left operand (a variable, parameter, cast, call or
arithmetic result), so a shift of an 8- or 16-bit struct field or array
element still uses `n & 63` there (with `v: u8 = 200`, `let x: u8 = s.v << 9;`
is `0` natively and `144` on MLIR); and an `i32`/`u32` count of 32 or more
is taken modulo 32 by the MLIR backend and `mindc test`, and modulo 64 by the native backend. A `/` or `%`
whose operand contains either shape is refused natively, as listed above.

The program does not need to do anything to get this behaviour. The MLIR
backend omits the check when the divisor is a constant other than `0` and `-1`.
It exits through libc `_exit`, or through `_Exit` when the program defines its
own function named `_exit`; a program that divides and defines functions named
both `_exit` and `_Exit` is refused by the MLIR backend. When the program itself
declares that libc symbol (`extern` `_exit` or `_Exit`), the MLIR backend calls
the program's declaration, and refuses a program that divides when that
declaration does not take exactly one integer parameter.

Scope: the trap is implemented by `mindc build` with the MLIR and native
backends. Three other evaluators do not implement it yet: the tree-walking
interpreter, the `--emit-mlir` text export (`src/eval/mlir_export.rs`, a bare
`arith.divsi`), and compile-time constant evaluation (`src/opt/comptime.rs`,
which refuses a zero divisor and folds `INT_MIN / -1` to `INT_MIN`). The
pure-MIND compiler's IR-text path (`mindc_compile` in
`examples/mindc_mind/main.mind`, which folds a bare top-level constant
expression) refuses a module whose fold would divide by zero or divide
`INT_MIN` by `-1`, rather than fold it.

## Native backend: `main` parameters

`mindc build --backend native` binds an entry `fn main(argc: i64, argv: i64)`
to the process arguments: `argc` is the argument count and `argv` is the address
of the C `char **` array, so `__mind_load_i64(argv + 8 * i)` is the pointer to
the NUL-terminated `argv[i]` and `argv + 8 * argc` holds the null terminator.
The MLIR build passes the same values. Any other parameter list on the entry
`main` is refused (`native.entry_main_has_params`), as is an artifact from a
compiler seed that does not bind the parameters.

See [`docs/versioning.md`](versioning.md) for how these classes fit the stability
contract.

> **MAP protocol responses use a separate code space.** The Mind Agent
> Protocol (MAP) server (`mind-ai`) returns short transport-layer codes in its
> `=<seq> err code=... msg="..."` responses (e.g. `E005` unknown command;
> `E006` missing node id;
> `E101`–`E104` resource-budget rejections). These are protocol responses, not
> compiler diagnostics, and do not overlap the four-digit `E1xxx`–`E6xxx`
> pipeline codes above. The MAP resource budgets are documented in
> [`docs/security.md`](security.md#map-protocol-resource-budgets).

Passing the Core v1 conformance suite indicates that the current build produces
the expected diagnostics, IR, autodiff, and MLIR text for the relevant profile
(CPU baseline or the optional GPU profile). Experimental features outside those
profiles may still emit different errors or remain unsupported.
