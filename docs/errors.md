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

`E1105` refuses a form that MIND writes another way. Today it is one form: `assert!(c)`, a `!` that touches
the word `assert` and has a `(` behind it. Before, it was read as `assert !(c)`, so an assert of a false
condition passed. Write `assert c` or `assert(c, "message")`. `assert !(c)`, with a blank, asserts the opposite.

`E1106` names a bit operator (`& | ^ << >>`) beside another bit operator or beside `+ - * / %` with no
parentheses, and a chain of shifts; `&`, `|` and `^` chain with themselves, and `x & 3 == 2` is `(x & 3) == 2`.
In 0.10 it is a warning: the program builds with the value it had. It is an error from 0.11 on. The text gives
both parenthesised forms, and `mindc check --fix` writes the one that keeps the value.

`E1103` refuses a struct literal behind `break` or `continue` on the same line, as in `break P { a: 1 }`. Neither
word takes a value. Before, the literal was a statement of its own that no program reaches, so its value was lost
without a word. Put `;` or a new line behind the word.

A function with a result type gives a value at each end. One that can come to its end without a value is built, with the
warning `no_value` at its closing brace, and a later release, from 0.11 on, refuses it. The text alone decides: `return`,
`break`, an endless loop and a call that never comes back end a way. An `if` without `else`, a `while`, a `for`, a store and
an expression with `;` behind it give no value. Such an end gives 0, or an empty value, or stops the program; behind a `;` the
function still gives the value of that expression. `return;` in such a function has the same warning at the `return`. A call
of a function in which no line gives a value is `E2001` in a place with a type: a `let` with a type, a result, an operand. A
`let` without a type is built, gets 0, and the function that reads it has the warning `no_value`. Write `return <value>;` at
the end. A function without a result type may give a value on one way only: a read of it has the warning `no_value`.

A `return;` in a function with a result type gives that value too, whatever stands before it. The empty value of a `String` is
`""`, of a list or a map one without elements, of an `Option` `None`, and of an `enum` its first variant. A record, a tuple
and a fixed array have empty parts. A `Result`, a reference, an `enum` whose first variant has a payload and a type with such
a part have no empty value. A function with such a result and an end without a value is built too, with the warning
`no_value`. A run that comes to that end, or to a `return;`, stops the program as a false `assert` does: with the exit status
77 and a line that ends in ``the function `f` came to its end without a value``. `mindc test` fails with that text; where a
call that changes a list (`v.push(0);`) stands last on that way, the test goes on. A function may be called for what it does
alone, as `fn put(o: Bag) -> Bag { o.ids.insert(1, 5) }`, or one that ends in a `print`: where no call of the program reads its
value, that end gives a 0 that nothing sees, and the program goes on. Where a call may read it, the program stops there, and a
warning `no_value` says so. `E6009` is left for an end where the
compiler can write no such stop. The native back end builds such an end where the result is `i64`, `bool` or `f64`, and
refuses the rest by name: see [the native lane](native-closure-lane.md).

The class of a number is the class of its place: a variable, an argument, a result, a field, an
element or a payload. `E2001` refuses a float where an integer or a `bool` is declared, whatever
gives it (a name without a type, an `if`, an element): write `x as i64` or `x != 0.0`. It also refuses
an integer that the `f64` of its place does not hold. These changes give the right value and get the
warning `narrowing`; they are refused from 0.11 on: an integer in the place of a float, also as a part
of a literal of the type `[f64; N]` (write `n as f64`), a `bool` there, and a number in the place of a
`bool` or in a cast to it, which is read as `n != 0`. The native back end gives a number in the place
of a `bool` the same value and the same warning; `native.number_in_bool` refuses it, with the file and
the line, where that back end cannot write the comparison. A list `array<f64>` that can grow keeps
whole numbers, and each read of it is a float: `a[0] / a[1]` of 7 and 2 is 3.5. A `print`, a variable of
an integer type and an element of such a list take the whole number: `print(a[0] / a[1])` writes 3.

A name of a float type whose value is an integer out of a record or a list holds that integer as it is
where it is only returned as an integer, an index, printed or cast to an integer:
`let x: f64 = s.v; return x;` gives `s.v`, also above 2^53. The value has the warning `narrowing`, and
release 0.11 refuses it. Where anything else reads the name it is a float, and the `return` is `E2001`.

The branches of an `if`, the arms of a `match` and the assignments of a variable give one type.
`E2001` refuses a float beside an integer and a text beside a number where no type is written:
`let x = if c { 1.5 } else { 2 };`. Write `2.0` or a cast. An element of a list of floats that can grow is a
whole number and stands beside an integer: `if v[0] > n { v[0] } else { n }`. In the place of a float a whole number that is
written there is that float, and a 0 is 0.0 also without a type: `return if c { 1.5 } else { 4 };` in a
function that gives an `f64` has the warning `value_change`, and from 0.11 on it is `E2001`. A calculation,
a name or a call beside a float is `E2001`. A whole number that is assigned to a float variable becomes
that float, a `bool` is 0 or 1 where a number is expected, and 0 beside a text is the null. A `bool` beside an integer in a `let` without a type has
the warning `value_change`, and from 0.11 on it is `E2001`. Two integer types of which neither holds
each value of the other one, as `i64` and `u64` or `i8` and `u8`, have the warning `narrowing` where no
type is written, and from 0.11 on they are `E2001`; an `i32` beside a `u32` gives a number of 64 bits. A
number that the type beside it does not hold, as `-4` beside a `u64`, gives the bits of that type with the warning
`value_change`, and from 0.11 on it is `E2001`. A payload counts as each other value. A payload of
`let mut o = None;` that gets an `i64` on one way and a `u64` on another one is an `i64` with the same
warning, and so are `-v` and `~v` of a payload that is a `u64`; from 0.11 on they are `E2001` and `E2005`. The
functions of `std` that answer yes or no, as `string_contains`, give 1 or 0 and stand beside `true` and
`false`, also in a pattern.

`E2401` refuses a `break` or a `continue` that stands in the body of no loop. The condition of a
`while` and the range of a `for` are no part of the body. An exit in a range belongs to the loop around. An
exit in the condition of a `while` that assigns a variable, as `while { i = i + 1; if i == 3 { break; }
i < 9 } { }`, ends or goes on with that `while`, with the warning `value_change`; from 0.11 on it is `E2401`,
as each other exit in a condition is now.

An operator behind the closing brace of a form that begins a statement, on the same line, as in
`while c { } - 3`, `{ 10 } - 3` or `match n { .. } + 1`, is built as before with the warning
`no_value`, and from 0.11 on it is refused. Behind a `match` and a block the operator takes the value
of the form: `{ 10 } - 3` is 7. Write `({ 10 }) - 3` for it. Behind a `while`, a `for`, a `loop`, a
`region` and an `if` it begins a statement of its own, so `while c { } - 3` as the last line gives -3.
Begin that statement on a new line. `-` behind an `if` whose branches give a value is `E2001`.

A `match` without an arm is refused (`match::non_exhaustive`). A number beside the variants of an
enum takes the variant at that place, and the arms together have to take each variant.
A pattern has the type of the matched value (`E2001`): no variant of an enum for a text or an
`Option`, and no `true` for an integer or a float in a `match` without an arm for every other value,
but for an integer that is surely 0 or 1 (see the warnings below).
A number for a `bool`, and `true` for a number with such an arm, have the warning `value_change`, and
from 0.11 on they are `E2001`. A plain enum is a number, as
below, and a whole number fits a float (`2` fits 2.0). An integer that `vec_get` gives may be the
address of a value, so it takes the pattern of an enum. A counter, a field, an element and the result
of a function with an integer type are numbers and take none. `Ok` and `Err` are no patterns of an
`Option`, and `Some` and `None` none of a `Result`.

The counter of `for i in a..b` is an `i64`, as each number that the program gives no type: with `b`
of the type `i32`, `i * i` has 64 bits. A range that starts at a `u64` has a `u64` counter. No program
writes that type, so what it does not hold is refused beside the counter and beside a value made of it
(`let m = i;`, `[i, 5]`): `E2001` for a value of another type that would be cut, and `E2005` for `-i`.
Write `(i as i64)`, or the type at the `let`. A number that an `if`, a `match` or a block gives counts as
one that stands there alone.

A variable without a written type has the type of its first value: `let mut x = u;` with a `u64` is a
`u64`. A later value of a type that it does not hold, as an `i64` in a `u64` or a `u8`, or the reverse,
has the warning `value_change`: the variable takes its low bits, so `b = (b + w) % 256` is right. From
0.11 on it is `E2001`. A number that the type does not hold is cut to it, with the warning `narrowing`, and
is `E2408` from 0.11 on. Write the type at the `let`, as `let mut x: i64 = u as i64;`. A number below 0 in
such a `u64` is its bits, with the warning `value_change`. A variable that starts at a number and gets a `u64` later is a `u64`.

`let mut o = None;`, `Err(0)` and `Ok(0)` do not say each payload: a later `Some`, `Ok` or `Err` gives
it. Of several integer types the payload has the one that holds them all, also where one `if` or `match`
gives them: `o = if c { Some(a) } else { Some(b) };`. An `i64` beside a `u64` is `E2001`: write the cast in
the payload, as `Some(x as i64)`. Each part of a tuple and each inner `Some` counts alone. No program wrote
the type of what a `match`, `unwrap` or `unwrap_or` reads out of such a sum.

Where that type has 8, 16 or 32 bits, the payload has no width in 0.10, as a literal has none: with a later
`Some(u)` of a `u8` of 200, `v * 1000` is 200000 and `v + 300` is 500. A value read in place beside one with a
width has that width, as in `o.unwrap() * u`. From 0.11 on the payload has the type `u8`. So each form that
gives another value then, or is refused then, has the warning `value_change`: a number that the type does not
hold in a calculation or as another payload, a result that can need more bits, a value of another type, and a
minus. `v < 300` has the warning `narrowing`. `Some(u as i64)` has one value in both releases, without a
warning. The default of a sum that gets no payload, as in `let o = None; o.unwrap_or(u) * 200`, has no width
in 0.10 either and the type of `u` from 0.11 on: `o.unwrap_or(u as i64)` has one value in both releases. The
payload of the first value, as in `let o = Some(u);`, has the type of `u` in each release. A payload that
also gets a written number below 0, as in `let mut o = Some(-4);`, is an `i64` in 0.10 with a later `u64`
too, with the warning `narrowing`; from 0.11 on that number is `E2408`.

A calculation of numbers alone runs in the type of its place (without a place in an `i64`) and wraps
two's-complement: no step of it is refused. Where the mathematical result of the whole does not fit
the place, as `255 + 1` in a `u8`, `9223372036854775807 + 1` in an `i64` or `-1` in a `u64`, it has
the warning `value_change`, and from 0.11 on it is refused; write `-1 as u64` for all bits. A number
above the largest `i64` is read as its low 64 bits under `>>` in the place of an `i64`, with the warning
`narrowing`, and under `/` and `%` it is `E2408`. A single number that does not fit its place keeps its
own rule. The name of a constant and a cast are no
numbers alone, and `<<` keeps the low bits.

An operator on two arrays `[T; N]` gives for each element what it gives for two values of `T`: the
sign and the width are those of `T`, and a division by 0 stops the program. Two arrays with elements
of two types have no operator (`E2005`); the counts of a shift may have any integer type.

The length of a fixed buffer is part of its type. A `bytes[N]` where a `bytes[M]` with
another length is wanted is `E2001`: an argument, a `let` with a written type, an
assignment, a `return`, a field, an element, a payload, and the values of one `if` or
`match`. `for x in b` over a `bytes[N]` buffer is `E2005`; write the index loop
`for i in 0..N { let x = b[i]; }`.

`for i in a..=b` counts `b`. `a` is read first, and each bound is read once. When
`b` is the largest value of its type the loop reaches `b` and ends, and `b < a`
runs zero times. A bound of `a..b` or `a..=b` that is a float is `E2005`: write it
`as i64`. The native back end refuses `..=` (`native.inclusive_range`).

A signature in a `trait` ends with `;`: `trait T { fn get(p: P) -> i64; }`. Four codes stand
beside this form:

- `E1103`: one signature of the `trait` has the `;` and another one has none. The place is the
  end of the signature without it. `mindc fmt` keeps a `trait` with no `;` at all as written.
- `E1105`: the signature has no parameter. Write the receiver as the first parameter,
  `fn get(p: P) -> i64`, or a function at module level.
- `E2720`: the `trait` declares one name twice. The place is the second name.
- `E2001`: a function of an `impl` has another count or type of parameters, or another result
  type, than its signature. The first parameter is the receiver: it has the type of the `impl`,
  whatever type the signature names there. An alias, `Self` for the type of the `impl`, the name
  of a constant for its value and `Tensor<f64, []>` for `f64` are the same type.

A call of a method of an `impl` with another number of arguments has the code of a function call
(`E2005`).

`E1108` ("Nesting too deep", in force in the spec catalog) refuses source that nests deeper than 256
levels (rule R-DEPTH). A level is one open form: the body block of an item, a `{ }` block, a
parenthesis, a brace expression, the argument list of a call, an index, a prefix operator, a `&` of
a type, a parenthesis type, a pattern parenthesis, an `else if` link. A name, a literal, a plain
type name, a statement keyword and an item header are no level. In a function body, `return` with
255 nested parentheses is the deepest that parses (256 levels with the block); in a const
initializer, a header type or a bare `mind eval` expression 256 pass. The token that opens level 257
gets `E1108` with `nesting is deeper than the parser limit of 256`: the brace of a block (a loop, a
closure, a `region`, an `if` value and an `else if` too) or the opening token of an empty form
(`()`, `[]`, `S {}`, `f()`). A prefix operator, a `&` or `*` of a type and an index are refused at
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

`E2007` refuses a call that gives an enum variant another number of parts than it
declares: with `enum S { A, B(i64, i64), }` the calls `S::B(1)`, `S::B(1, 2, 3)` and
`S::A(1)`. A `match` pattern that names another number of parts, such as `S::B(x)`, is
`E2001`. The position is the first letter of the call or of the pattern. The path of a variant
with parts is no value, so `return S::B;` is `E2007` too where a pattern reads a part and no line
gives one, and else a warning: write `S::B(1, 2)`.

A pattern or a value that names no part of its enum, or two enums, is `E2008`: write the variant
with its enum, `E::A`. A bare name in a pattern binds every value, so the name of a variant or of a
constant there is `E2301`: write `E::A`, or `x if x == LIMIT`. A guard that assigns a name of its
own pattern which the arm reads is `E2320`: bind a new `let` in the guard (a guard that only
computes and assigns names of its pattern is not refused). An `enum` that is declared inside a
function and used there, and a `struct` inside a function beside another type with its name, are
`E2330`: declare the type at the top level of the module. A change of a collection used as a value
(`let n = v.push(1);`), an insert in a variable as the last expression of a function with a result,
and the read of a function with a number as its result that ends in such a change are `E2300`: write
the change as a statement of its own, then the value.

A record literal names every field of its struct one time: `P { a: 1, b: 2 }`. One that leaves
out a field (also the last one), names a field that the struct does not have, or names a field
twice is `E2001`. `*` does not take a `String` operand (`E2005`); `for c in s` over a `String`
gives its bytes.

An enum value with a payload, a text, a list, a map, a set and `bytes` run as an address and are no
number, also where only one path of an `if` or a `match` gives one: `E2001` at a place that takes a
number (a result, an argument, a `let`, a field, an element) and `E2005` at an operator. Read a part
(`match r { E::V(x) => x, E::Empty => 0 }`, `l[0]`, `string_len(s)`), or write a cast, `s as i64`;
the enum has none. In a file that calls `__mind_load_*` or `__mind_store_*` itself a text, a list
and `bytes` get a warning, and so does an enum value whose way the source shows to be a number (`e = 0`).
The build stops at a `print` of such a value (`lower.print_operand`) and at an enum as a scalar result (`lower::enum_handle_in_scalar_return`).

A constant does not change. `E2009` refuses a store in it, in a part of it and by a method (`A[0] =
9`, `P.x += 9`, `L.push(9)`), and an assignment to a name that no `let` declares. Write the value in
a `let mut` with another name and change that one. A store into an element of a constant array
(`[T; N]`) has the warning `value_change` in 0.10, and release 0.11 refuses it, where the program has
the value that its text says: one function alone names the array, the store stands in no loop, and no
second call of the function reads what the first one stored.

A function inside a function sees the functions, the types and the constants of the file and the
functions of its block, and no variable or constant of the function around (`E2001`): give it an
argument. It reads a `type` of the function around with a warning now, and release 0.11 refuses
that: declare the `type` in the function inside or in the file. A `type` of a block holds from its line to the end of the block.
A line above it reads a `type` of that name above it, else the one of the file, else the one below, and has the warning
`value_change`; 0.11 refuses it.

`E2035` rejects duplicate struct declarations in one source module. Inline `module { ... }` blocks
are transparent declaration lists and share that namespace. Separate project files may declare
structs with the same name. It also rejects two `const` declarations of one name with different
values in that namespace when a block reads the value that the last declaration replaces, and two
`enum` declarations of one name with different variants when a block casts a value of the one that
the last declaration replaces, or prints it. A block inside of a block reads the names around it, at
every depth.

A `match` on a struct reads the fields by the names in its pattern: `P { y, x: w } => w * 10 + y`.
The pattern names a field at most one time, with a new name, `_`, the pattern of the struct in the
field, or a literal of its integer, `bool` or `String` type; a field that it does not name is not
read, and a guard tests every other value. Every other form is refused at its arm: `..`, a field
that is unknown or named two times, an arm of another form (`match::struct_pattern`); a `match` in
which each arm has a guard or a literal (`match::non_exhaustive`). A matched value of another type
is refused in the build (`E6009`) and in `mindc test`.

A `match` on numbers or `bool`s whose value is read has an arm that is sure to run:
an open arm without a guard, or both `true` and `false`. Without one it is refused
(`match::non_exhaustive`), and so is a `match` with a guard on each arm: add a `_`
arm. A `match` that stands as a statement needs none.

`E2036` rejects a value that is no integer (a text, a struct, an enum with a
payload, a list, a tuple, a float) in an `i8`, `u8`, `i16`, or `u16` element of an
array, a slice or a `Vec`: in an assignment, in a literal and in `push`. This
prevents an opaque handle from being silently truncated to the destination cell
width. For an element of 32 or 64 bits the code is `E2001`.

`E2001` also refuses an integer in a place whose written type does not hold each
value of its type. The places are a variable, an argument, a result, a field, an
element, a tuple part, the payload of a variant, a key or a value of a map, and a
constant. A `u32` fits an `i64` and a `u64`. An `i64` does not fit an `i32`, and
an `i32` does not fit a `u64`. Write the cast: `a = (a + x) as i8`. A length
(`v.len()`, `vec_len(v)`) is never below zero and fits a `u64` without a cast.

At the same places `E2001` refuses a list (`array<T>`, `[T; N]`, `Vec<T>`, a literal
`[a, b]`) for a `map<K, V>` or a `set<T>`, and a map or a set for a list. They are
stored in different ways, so one of them read as the other gives wrong lengths and
entries. Write `{}` and `insert` (for a set `add`) each entry, or `[]` and `push` each
one: `for k in m { v.push(k); }`. An empty `{}` and `map<K, V>.new()` stand for an
empty list, and a set and a map stand for each other where they have the same key type
and the values of the map are numbers: a set is stored as a map that holds 1 for each
element. An assignment to a field or an element is `E2034`.

A key of a map or a set is a whole number, a `bool`, a text or a value of an enum whose
variants hold no value. Each other type of key has the warning `value_change`, and release 0.11 refuses it
(`E2001`): two equal records, lists, tuples or variants with a value are two addresses, so an equal key is
not found (`m.get(P { x: 1 })` is `E2001` now), and two floats that print alike can differ.

A value of the same width and the other sign is not refused in this release: a `u64` into an `i64`,
an `i64` into a `u64` or a `usize`, an `i32` into a `u32`, and so on for 16 and 8 bits. It gets the
warning `sign_change`, which names the cast, and the place reads its bits with its own sign. Release
0.11 refuses it, so write the cast: `return x as i64`. A warning does not change the exit status,
and a place that has an error gets no warning.

The named parameters of an `extern "C"` function are such places, with one difference: a value of
any other integer type that is computed while the program runs is not refused in this release. The
function gets its low bits, and the warning `value_change` (or `sign_change` for the same width)
names the cast. Release 0.11 refuses it. A constant (a literal, a constant, an immutable `let` of
one) that the width of the parameter cannot hold is refused. One narrower place is also not refused
in this release: an integer of a `let` without a written type, as in `let mut x = 0`, or of the
counter of a `for` range with no written bound. It gets the warning `narrowing`, which names the
cast, and a value that the place cannot hold is cut. Arithmetic on such values keeps this rule until
an operand with a written type is as wide as the result: `x + 1` does, `x + n` with `n: i64` is
refused. A part of a tuple, a list or a struct is refused as before. Release 0.11 refuses these
forms too. A calculation on integers of less than 64 bits has the width of its operands, also where
the result goes into 64 bits: with `a` and `b` of the type `u8`, `let n: i64 = a + b` holds the low
8 bits of the sum. The warning `value_change` names each such calculation; `(a as i64) + b` keeps
the whole number.

A text where a list or a map holds `u64`, `usize` or `isize`, or holds `i64` in
a part or through `vec_push`, `vec_set` or `map_insert`, gets the warning
`narrowing`: read it back with `x as string`. It is `E2001` where the list or
map begins empty and a next line prints it.

`narrowing` also marks a value that can be read wrongly: an enum with parts for
another one, a tuple or a record for an `Option`, a `Result` or such an enum, and
an `Option` or such an enum for a tuple. `E2001` refuses a value of another kind,
such as a number for a tuple or a list for a text.

A record in the place of a tuple is read rightly where each field that a part reads has 8
bytes: it has the warning `narrowing`, and release 0.11 refuses it. With a field of another
width it is `E2001`. Write the fields as the parts, `(p.x, p.y)`.

A place of a record type takes only a value of that record: an argument, a field, a
result, an element, a payload, a `let` with a written type and an assignment. The
name of the type decides, also in a list, a map, an `Option` and a list of lists.
Another layout, a field of `A` with another kind, width or sign, at another place or missing, is
`E2001` where a line that surely runs uses it, and else the warning `narrowing` until 0.11.
The build takes an element without a name, `v[i].a`, `v[i].a = x` and `v[i].f()`, where a `let` writes
the list out and gives it no type or `array<A>`. It refuses these lines, as release 0.10.8 did, for a
parameter, a result, a field, a payload, a list that starts empty, a list with a written type behind
a `push`, and a list with the written type `Vec<A>`. It refuses `v.pop().a`, `m.get(k).a`, `m.get(k)[i]`,
`m.get_or(k, x)` and `m.values()` of a map of records too: a record of another layout can come into such
a list on more ways than the check follows. The error is `E6009`, and for some reads of a `Vec<A>` the
text `missing type information` without a code. `mindc check` does not see such a line. A name is read:
`let e: A = v[i];` for an `array<A>`, `let e: A = vec_get(v, i) as A;` for a `Vec<A>`, `for e in v`
for both, and `for k in m.keys() { let e: A = m.get(k); }` for a map. A list out of an `Option` and a
`Vec<A>` out of an enum take a name with their type before the loop, `let w: Vec<A> = v;`, and a list out
of a map takes one before the read `w[i]`.
It is `E2001` too where a line reads a field of one of two records of one name: a module writes the
name of a record that two imported modules have, or that of your record without declaring one.
`mindc test` reads a field by its name: it gives the right value, with the warning `narrowing`.
`x as A` takes a value of the type `B` that begins with the fields of `A`: a program can keep records
of several kinds as one short record. Where a field of `A` has another place in `B`, it is `E2001`.
Where one has a value of another kind there, as a text for a number or a record with other fields,
it gets the warning.
With `struct A { a: i64, b: i64 }` and `struct B { b: i64, a: i64 }` a `B` is no `A`,
and an `array<B>` is no `array<A>`: write `A { a: b.a, b: b.b }`. A text, a list, a float or a
value of another enum is `E2001` there, and that warning where no line reads the place.
A type names a record, an enum or an alias that its module declares or imports; a `pub import`
of an imported module gives the types of that one too, a plain `import` does not. Where a
field, a payload or a result names a type that its module does not see, and the program has
several types of that name, nobody can tell which one the value is. The value may be stored
and handed on. A read or a store of a field of it, a `match` and a `print` of it, and a place
with a known type are `E2001`, an operator is `E2005`: the text shows the type as
`P (not seen in lib)`. In `lib`, import the module of the type and write its name with the
module, as `import geo;` and `geo.P`. No file can import the main one: move a type of it into a
module of its own that both import. Where each type of that name is a number, the value is
an `i64` there and the declaration gets a warning.

A cast of such a value to an integer type gives the number of its variant, as for an enum that
the module sees. It is `E2016` where no number is right for each type of that name: two enums
with other numbers, a number beside an enum with written numbers (`Red = 5`), a value of another
type on one path, and a cast to fewer than 64 bits where one of the types is a record.
A calculation takes the number of the cast, `(r.v as i64) + 1`: with an enum value itself each
operator is `E2005`, unless the value can be a record, whose address calculates. A comparison
with a number is `E2005` and a place of a number is `E2001` where the number of a variant is not
its place in the enum, or two enums have that name.

A bare `String`, `Vec` or `Map` that the module does not import is the one of the language. A
type parameter `P` hides a record `P` in its own function only. A list without a written type
keeps the record of its first values: after `let mut a = [P { x: 1 }];` a store of a record
with another layout in `a` is `E2001`.

These values may be read rightly, so release 0.10 builds them with the warning
`narrowing`, and release 0.11 refuses them: a record of another name that has each
field of `A` at its place with its type, an `i64` that may hold the address of an `A` (write
`n as A`, and `0 as A` for no record), a tuple, and a list whose whole numbers have
another width. A number that the source writes is no address: it is `E2026` where
the function reads the record.

A list keeps the element type that it is declared with: `array<i64>` is `E2001`
where `array<String>` is declared. Declare both with one type, or write the
elements into a new list in a loop. The declared type of a parameter is its type
inside of the function, whatever the callers pass: a wrong call is refused at its
argument, and the function is still judged by what it declares.

A name in the type of a parameter or a result that nothing declares gets the
warning "unknown type", and release 0.11 refuses it with `E2002`: it is no `i64`.
Declare it, or import the module that does.

The named parameters of an `extern "C"` function are such places. A number written with literals
also has to fit the width of the parameter.

The result of a call of an `extern "C"` function has its declared type, as the
result of a function of the program has.

A push changes the text itself, the result is the same text; `string_slice` gives
a copy. The same holds for the list of `vec_push` and the map of `map_insert`.
Where another variable, field or element takes the result of `string_push_byte`,
`string_push_str`, `string_push_i64`, `vec_push` or `map_insert`, and the first
argument is read again, both names mean one value: `let t = string_push_byte(s, b)`.
It gets the warning `push_alias`, which does not change the exit status.
`s = string_push_byte(s, b)` gets none, unless another name of the same text or map
is read behind it: after `let before = s;` the push changes what `before` reads. A
push that is an operand or an argument, and the call of a function of the file that
pushes into its text parameter and gives a text back, are judged in the same way.
A function of another file, and a text that a list holds, are not seen.

A `&mut` parameter of a number type that gets a new value, or one of a record or
list type that gets a literal or a computed value, changes only the name in the
function: `n = n + 1` or `n += 1` in `fn bump(n: &mut i64)`. The caller sees
nothing of it. The first such assignment of each parameter gets the warning
`lost_change`: if the caller needs the value, return it and assign it at the call.
A function that returns the parameter gets none, but for a `pub fn`. A store into a field or an
element reaches the caller and gets none.

The call `f(&mut k)` of such a function of the same file, where `k` is read afterwards, has the
warning `value_change`: `k` has its old value there, and release 0.11 refuses it (`E2402`). Take
the new value at the call, `k = f(&mut k)`, or `p.x = f(&mut p.x)` for a field. A read of another
field or element is right, and so is the call where the caller assigns `k` before it reads it.
It is the same where the function gives the new value back itself and the call drops it. A call
in another file is not seen.

A form of which the check cannot decide whether its value is right is not refused in this release:
it gets the warning `value_change`, which says that release 0.11 refuses it. These are: the address
of a list, a map, a set or `bytes` in an `i64` (a place of the type `array<i64>` reads it back), a
number of 64 bits or new memory in the place of a text, a record, an `Option`, a tuple or an enum,
an `Option<i64>` for an `Option<u8>` or an `Option<f64>`, a list for one of a narrower type, a text
or a list as a condition, and `bytes` under a comparison or beside a number. A list of written
numbers is judged by each number: `let a = [1, 3]; let b: [u8; 2] = a;` is right, and 300 in it is `E2001`.

A float literal above the largest `f64` value (about 1.8e308), as `1e999`, is
infinite. It gets the warning `infinite_float`.

An attribute whose name is one letter away from a known one, as `#[tests]`, has no
effect. It gets the warning `unknown_attribute`, which names the known one.

`print(..)` and `assert(..)` as a statement are the statements of the language, also
beside a function `print` of an import. With arguments that fit that function it is
refused (`E2001`). With others it gets the warning `statement_word`.

A `print` writes the same bytes wherever it stands, also as the arm of a `match`: a
number ends its line, a text does not. All its arguments are evaluated, from left to
right, before it writes the first byte: `print("b=", f())` writes what `f` prints and
then `b=`, and a stop in a later argument leaves nothing of this `print`.
An MLIR build of 0.10.8 wrote each argument before it evaluated the next one. A `print` whose bytes can
differ for that in a run that ends well gets the warning `print_order`: an argument behind the first one
can write, or can leave the function or a loop (`?`, `return`, `break`, `continue`). One that can only
stop the program, as `t[i]` or `10 / z`, does not get it. A call of a function in another file counts as
one that writes. Write what stands first in a `print` of its own: `print("b="); print(f());`.

A record of the file and one of an import with the same name, that both have a function
for the same method (`List` with `list_add`, twice), get the warning `two_records`:
`value.add(..)` can call the wrong one. Rename one of the two records.

An item without `pub` is an item of its own file. A use in another
file gets the warning `private_item`, which names the item and its module: write `pub`
before it. Release 0.11 refuses it. Such an item hides no other one: the name is the `pub`
item of another import, what a std module of an import gives, also one that it gives on
(`log` of `import std.detmath;`), or what std gives without an import. Three kinds of a call
keep a function without `pub` in this release, with the warning: one on a built-in name (`max`,
`floor`), one of `vec_free` or `vec_zeroed`, which came after 0.10.8, and one that the function of
std does not take, as `sha256(3)`. Where two files have the function and neither gives it out, a
call of another file means none of them (`E2003`).

The native image has one function for a name. Where a file calls a function of std or of the
compiler, and another file of the program has one with its name that the call does not mean, the
native build refuses the program (`scope.private_function_name`): give that function another name.

`mindc test` removes no file. A test that comes to `remove_recursive`, `remove_file` or `fs_rmdir` of
`std.fs` fails with the name of the function; call it in a program that `mindc build` makes.

`{ a }` in a `let` or a constant without a written type, an argument or a `return` is a
set of one element where
its type or its uses say so, else the value `a`. There it gets the warning `one_value`:
write `{ a, }` for the set, or `a` for the value.

A constant of an imported module as a bare name in a pattern binds each value and
compares nothing. Where a binding can be meant, it gets the warning
`pattern_binds`; where the name is the whole pattern, the arm does not use it and
a later arm can never run, it is refused (`E2301`). To compare, write
`x if x == LIMIT`.

The result of an operator has the type of the side that holds each value of the
other side. A shift has the type of its left side. When no side holds the other
one, their signs differ:

- One side has 64 bits: the result is unsigned, a `u64`.
- `+`, `-`, `*`, `/` and `%` wrap at the wider side, and at the left side of two
  equally wide types of 8 or 16 bits.
- Every other result is an `i64`: `&`, `|` and `^` of a `u8` and an `i8`, and an `i32` beside a
  `u32`.

Where one of two types of 8 or 16 bits holds the other one, `&`, `|` and `^` give a value of no
width, like a literal: with `a: u8 = 250` and `b: u8 = 201`, `(a & b) + 127` is 327,
`(a & b) << 1` is 400, and `(a & b) + a` wraps by `a`. Such a value can stand beside a written
number on another way: `if c { a & b } else { -1 }`. Of 32 bits the result has the type of its
operands. What `vec_get`, `map_get` and the other functions of std.vec and std.map read is an `i64`,
and a `u64` or a `usize` where the collection declares it: with 200 in a `v: Vec<u8>`,
`vec_get(v, 0) + 100` is 300. From release 0.11 on both have the type of the operands and of the
element, key or value, and wrap by it: a calculation whose value can change then has the warning
`value_change`, which names a form with one value in both releases, as `((a & b) as i64) + 127` or
`let d: u8 = a & b; d + 127`. An element of `bytes` is read as an `i64` from 0 to 255, as
`string_get_byte` gives a byte, so `(b[0] << 8) | b[1]` is a number of two bytes.

The two values of an `if`, the arms of a `match` and the elements of an array without a
written type have one type by the same rule, also inside an `Option`, a `Result` or a
tuple: of a `u8` and an `i64` it is `i64`, and a `u8` place refuses it (`E2001`).

An integer literal, and a constant without a written type, takes the type of its
place. A literal above 9223372036854775807 gives the type `u64` to a variable, a
loop variable or a tuple part without a written type. The result of a generic
function or of a method, and the payload that `unwrap` gives, are checked as the
result of a plain function.

A literal that its type does not hold keeps the low bits of that type, with the warning `narrowing`;
release 0.11 refuses it with `E2408`. The rule is that of each place with a written number type (a
binding, a constant, an argument, a result, an element, a key, a field, a payload, an assignment):
`300` for a `u8` is 44, `-200` for an `i8` is 56, and `1.0e40` for an `f32` is infinite. The text names
the cast that says so, `300 as u8`, and it stays valid. `-1` for a type without a sign has the warning
`value_change`. In a place a hexadecimal, octal or binary literal writes bits: `0xFF` in an `i8` is -1
without a warning, and `0x1FF` has one. Beside a value of 8 or 16 bits such a literal has the warning
too, and the result has the type of that value: with `u: u8` of 5, `u + 1000` is 237. A comparison, a
pattern, `&`, `|`, `^`, `%`, a division by it and `u + -1` give the right value, and a comparison beside
32 bits does; a calculation such as `p + 3000000000` has 64 bits. A constant without a written type is
cut in such a place as its number is (`E2001` from 0.11 on). A calculation of literals only with a step
outside of the type of its place (`let x: u8 = 200 + 100`) keeps the low bits, with the warning
`narrowing`; a later release refuses it.

A decimal literal above 9223372036854775807 needs a `u64`. In a place with another written integer type
it keeps the low bits, with that warning: `let a: i64 = 18446744073709551615` is -1. So it does under
`>>`, and under `+`, `-`, `*`, `&`, `|`, `^`, `==` and `!=` beside a typed value. `E2408` refuses it now
under `<`, `<=`, `>`, `>=`, `/` and `%`, in a pattern, as a loop bound beside a signed value, as a generic
argument, and in a value without a written type that is more than the literal itself
(`let a = 9223372036854775808 / 2`): the answer would be that of a negative number. `print` shows the
whole number. Write `9223372036854775808u64`, or `9223372036854775808u64 as i64` for the `i64` with these
bits. `0 - 9223372036854775808` stays. An array element without a written type keeps the 64 bits of
its literal, which an `i64` reads: `[18446744073709551615, 1][0]` is -1, and a `u64` that takes it
has the number. A list or a map of `u64`, `usize` or no declared type takes such a literal.

A hexadecimal, octal or binary literal above 9223372036854775807 writes 64 bits. A new name (a `let`,
or a `const` in a function), a loop variable and a tuple part without a written type have them as a
`u64`; everywhere else they have the type of the place or of the value beside them, so `x ^
0xcbf29ce484222325` with an `i64` is an `i64`, and `print(0xFFFFFFFFFFFFFFFF)` shows -1. A constant of
the file without a written type is the same: after `const M = 0xcbf29ce484222325;` the name `M` is an
`i64` beside an `i64`, and alone it has the bits of an `i64`. A constant with a decimal number has
these bits in a calculation, with the warning `narrowing`, and alone it is the number, a `u64`. Under
`<`, `<=`, `>`, `>=`, `/`, `%` and `>>`, in `Some(..)`, `Ok(..)`, `Err(..)` or a generic argument, and on
one of two ways without a written type, such bits get the warning `value_change`: from release 0.11 on
the literal is the number there, and `E2408` refuses it. Write `0xF000000000000000 as i64` for the
bits, or `as u64` for the number. A loop counts to such a literal as the number, and beside a bound of
a signed type it has the same warning: write `(n as u64)..0xF000000000000000`. The native back end
counts with signed numbers and refuses this bound (`native.loop_bound`).

`let t = 18446744073709551615;` writes no type, and the name is a `u64`. The native back end has no
`u64` under a name: it refuses the place that reads the number of such a name with the words
`lane.call.unknown` (an order, `==` beside a signed value, `/`, `%`, `>>`, `as f64`, the bound of a
loop), and builds the one that reads its bits (`t & 255`, `t as i64`). Write `as i64` behind the
number for these bits, or take the MLIR back end.

A number below zero beside a `u64` is read as the large number with the same bits under `/` and `%`, with
the warning `narrowing`; release 0.11 refuses it with `E2408`. Under
`<`, `<=`, `>` and `>=` the answer is right and is the same for each value: it gets the warning
`value_change`, and release 0.11 refuses it. The counter of a `for` in a narrower place gets the warning of its type.

A value that comes out of a variant with named fields, or of an enum of another
module, is not checked yet: it goes into the place as by a cast.
`mindc check` and `mindc build` refuse; `mindc test` does not refuse yet and cuts
the value as by a cast.

`E2005` refuses, at the operator, an operator that would compare or add the addresses of two
records: `+ - * / % == != < <= > >= & | ^ << >>` with a struct, an enum with a value in a
variant, a tuple, an array, a map, a `Vec`, an `Option` or a `Result` on both sides, and the
unary `-` and `~` on one of them. For `==` and `!=` on a tuple, an array, an `Option` and a
`Result` the text says `is not built yet`: compare the parts, or use a `match`; compare the
elements of two arrays in a loop. To ask whether two names are the same record, write
`a as i64 == b as i64`.

These forms keep their operators: a record without fields beside one of its type or a number,
since each of its values is 0; a record beside an integer and under `!`, where it is its
address (`p == 0`, `!p`, `p + 8`, `p & 7`); two arrays under `+ - * / % & | ^ << >>`
(element by element for two `[T; n]`); a field, an enum without values and a tensor.
Two strings have `==` and `!=` only: `< <= > >=` and `+` on two strings are `E2005` too, since
they used their addresses. Join them with `string_push_str(a, b)` from std.string. Order the
bytes with `string_cmp(a, b)` from std.string_text: negative when the first byte row is smaller,
zero when the rows are equal, positive when the first is larger. Leading and trailing
space, tab, LF and CR drop with `s.trim()`; a call `string_trim(s)` is `E2003`.

A text beside a number is `E2005` under `* / % & | ^ << >>`, under `< <= > >=` and under the unary
`-` and `~`: a string runs as the address of its record. `-` on two strings is refused too. Keep the
value as a number, or read it out of the text: `big_to_i64(big_parse(s).value)` from std.bignum and
std.bignum_text. `s + 8` and `s - 8` stay, for a function that loads from the address. Where `main`
surely prints one or gives it back, it is refused (`E2001`), and a build can also refuse a print of
one (`lower.print_operand`). `s > 0` stays too: it asks for the null. To order the address itself,
write `s as i64`.

`std.bignum.BigInt` and `std.rational.Rat` take no operator, also beside an integer: use their
functions. The compiler uses `E2005` for a call with a wrong number of arguments too.

A `bool` is a truth value and no number. A place of the type `bool` (a binding, an argument, a
result, a field, an element, a payload) takes no float: it is `E2001`. A prefix `-` or `~` on a
written `true` or `false` is `E2005`. A written 0 and 1 stand for `false` and `true`. The lowest bit
`n & 1` and what a predicate of std gives (`string_eq(a, b)`, `m.contains(k)`) are 0 or 1, so they are
right as a truth value and as a number. In a file with `type bool = i64;` the name is that type.

These forms get the warning `value_change`, and release 0.11 refuses them:

- another number in a place of the type `bool`, also a written one: it is read as `n != 0`, with the
  warning `narrowing` (`E2001` above). Write the comparison;
- a number or a record as a condition or as an operand of `!`, `&&` and `||`: it is the test `n != 0`;
- a `bool` in a place of a number type, as a part of a tuple too, under an operator (also a prefix
  `-` or `~`) or as an index: it is 1 or 0. Write `b as i64`;
- a value of another plain enum where a plain enum is expected, and `==` and `!=` between them: its
  number counts. Write a `match` that gives the variant, or compare the numbers, `a as i64 == b as
  i64`;
- a plain enum under an operator that calculates or orders: it is its number. Write `e as i64`;
- a plain enum in a place of a number type, as a part of a tuple too: it is its number. Write the cast
  to the type of the place, `e as i64`;
- a prefix `-` on a value of an unsigned type: it wraps. Write `0 - x`;
- a longer tuple in the place of a shorter one, where each part of the place fits, as `(1, 2, 3)` for
  an `(i64, i64)`: nobody reads the parts behind. Write a tuple of the parts that the place has. A
  tuple with a float, and one inside of another value, is `E2001`;
- a record whose first fields are `i64` in `let (a, b) = r`. Write `r.x` and `r.y`. A record with a
  field of another type there is `E2001`;
- `true` and `false` as the only arms of a `match` on an integer that is surely 0 or 1: a written
  number, `n & 1`, a comparison with a cast, `if c { 1 } else { 0 }`, a counter of `0..2`, or a
  parameter that each call gives one of these. Write `match n != 0 { .. }`. On each other integer it
  is `E2001`.

An index that is a float is `E2005`, and so is a method of a list (`array<T>` or `Vec<T>`) or a map
with another number of arguments, as `v.push(1, 2)`. `v.pop(0)` drops its argument and gives the last
element, with the warning `value_change`: write `v.pop()`; 0.11 refuses it. A method that only reads (`len`, `get`, `contains_key`) leaves a surplus
argument, as in `m.get(k, 0)`, and the warning `unread_argument` names it. The arguments of `S.k(x)`, a
call on the name of a type, are judged as those of `s_k(x)`.

A function that declares no result tells its caller no type, and the call reads an `i64`. A call
whose value is read has the warning `value_change` where the type of the value is seen and such a
read changes it, as in `fn raw(x: u8) { x }`: `raw(255) + 1` is 256, and the largest `u64` is read as
-1. From 0.11 on the call is `E2001`. Write `fn raw(x: u8) -> u8`. An MLIR build of this release refuses
a float there (`E2001`), and the native back end refuses it by name: write `-> f64`. An MLIR build of
0.10.8 took it where a list, an `Option` or a map held whole numbers; a real float ended in an error of
the MLIR tools. `mindc test` runs it. Where no line shows the type, the call has the same warning, and
release 0.11 refuses it: write the type. An `i64`, a `bool`, a text, a record and an enum are read rightly
and stay, and so is `a + b` of an `i64` and a `u8`, which is an `i64`. A function that gives an `i64` on one
way and a narrower integer on another one gets the warning, and so do the counter of a range with a narrower
bound, the value of `b & 15` with a `u8`, and a field or a method of a record whose type is not seen.

An assignment to a name that a `let`
without `mut`, a parameter, a `for` or a pattern binds gets the warning `not_mutable`: release 0.11
refuses it (`E2402`).

`lower.random_tensor` refuses `tensor.rand` in a built program: only the interpreter draws numbers.

`E2037` refuses a function name or the name of a closure at a place where a
value must stand. They can only be called (the native back end refuses each closure):

    `f` is a closure, not a value: call it, `f(..)`, or write a function

This holds for every place, also `let g = f`, an assignment to `f` and the
capture list of another closure. A parameter, a `let`, a loop variable or a name
in a pattern hides the closure of that name and is a value as usual.

An enum, a struct, a tuple, an `Option` and a `Result` are no number types. A value of one
of them runs as the place of a variant or as the address of a record, so four codes refuse a
number made from it:

- `E2005`, at the operator: every operator (`+ - * / % == != < <= > >= & | ^ << >> && ||`
  and the unary `-`, `!` and `~`) on a struct, an enum with a value in a variant, a tuple, an
  array, a map, a `Vec`, an `Option` or a `Result`, and every operator but `==` and `!=` on an
  enum without values that is not plain. A plain enum is a number in 0.10: no variant holds a value,
  and the number of each one is its place, as in `enum E { X, Y }`. Another enum without values
  runs as the place, so an operator on it stays only where the places give the answer of the
  numbers for each value: `<`, `<=`, `>` and `>=` of two values where the numbers rise in the list
  (`Low = 1, Mid = 5`), `e == 0`, `!e` and `if e` where only the first variant has the number 0,
  and `a - b` where the numbers rise by 1. `c != 0` and `!c` on a struct, a
  `Vec`, a map, an `Option` or a `Result` ask for a null and stay. `==` and `!=` of a struct or a
  `Vec` and any number stay too, and so does an order with 0, as in `0 < p`. The address of a
  struct or a `Vec` is a number in 0.10: `p + 8`, `p - 8` and `q - p` for such a `q` stay, and an operator on
  two structs does not, apart from `==` and `!=` of two values of one struct without fields. Two
  values that `E { }` made are equal, and a number that a cast made such a value stays that
  number. `==` and `!=` on a tuple, an `Option` and a `Result` compare by parts, and
  a part that has no `==` is named: a struct, an enum with a value in a variant, a `Vec`, a map
  or unit. Two written units, `() == ()`, are equal in the MLIR build, and `mindc test` stops at a
  written `()` in a comparison with a message. A unit, and the result of a function that gives no
  value on any path, are refused beside a value of another type, as in `u() == 0`; two such results
  are `E2038`. Beside a written `()` such a result stays accepted, but not when the function ends in
  an `if`, a `match` or a block with a statement in an arm, or in an `if` without `else`. Not covered
  by this refusal: such a function that declares `-> ()`, a place declared `()` that takes such a
  result, and the units inside of two `Ok(w(n))`. A tuple, an `Option` or a `Result` that a function
  gives on one path only does not compare as a whole; read its parts. A reference to such a value and a
  reference as a part of one are refused too, and so are two values of a type parameter to which
  the calls of the module give two types, and a value at a place that declares another shape, as
  `a` in `let a: Option<i64> = Ok(2);`. Where the text says `is not built yet` (an array, and a float
  inside of such a value), compare the parts, or use a `match`. An enum that is not plain is
  `E2005` as an index too. An operator on a value whose type the compiler cannot find is not refused. Only `==` and `!=`
  of a tuple, an `Option` or a `Result` are, when the type of one side or of a part is not known:
  the text says so, and the value needs a declared type. A part beside a number is compared as that
  number, and a name with itself (`a == a`) is one value. A string and a tensor keep their
  operators, and so do two arrays of literals: `[4, 5, 6] + [1, 2, 3]`, also under a name, works by
  elements. The compiler uses `E2005` for a call with a wrong number of arguments too.
- `E2016`: a cast from one of these types, but for an enum without a value in any variant to an
  integer type, and each cast to an enum. A plain enum has a cast to `f32` and `f64` too, and a
  number has a cast to it, but for a constant, or a `let` of one, that is the number of no variant
  (`7 as E`), and for a float. A `bool` is 0 or 1 in such a cast. The address
  of a record has a cast to an integer of 64 bits (`p as i64`), but for an enum with a value in a
  variant, and an `i64` has one to a struct, but for a constant that is not 0. For
  another enum `-E::A as i64` is a minus on an enum (`E2005`): write `-(E::A as i64)`.
- `E2001`: a value of one of these types where a number is expected, and a number or another
  enum where an enum is expected (a `let`, an argument, a field, an element, a result, a
  condition, a pattern). For an enum without values write the number: `E::B as i64`. A plain enum
  stands where a number is expected, but for a `bool` or an integer type that is too narrow for the
  number of its last variant: for a `bool` write `e == E::X` or a `match`. A value of another enum
  stands for one where each variant that it can be has the same name, number and payload in both, and
  between two plain enums by its number, with a warning; a `Result` never stands for an `Option`, nor
  a tuple of two parts for one of three. In a `match` on an
  integer the pattern `E::B` is the written number of `B`, where the type of the integer holds it.
  A list or a map of std keeps a value of the enum as an integer, and what `vec_get` and `map_get`
  give is that value again: `vec_get(v, 0) == E::B`, `let e: E = vec_get(v, 0);` and a pattern take
  it. A program with such a list matches on the enum: a pattern on another integer is `E2001`
  there, and so is one on `vec_get(v, 0)` where the program also casts a value of `E` to a number,
  for a list can hold both. Then read the element as `v[0]`. A number, and a plain enum with no
  more variants, stands where a plain enum is expected, but for a constant that is the number of no
  variant (`let e: E = 7;`), and a variant in a pattern stands for its number. The address of a
  struct stands where an integer of 64 bits is expected. Where `main` surely prints it or gives it
  back, it is refused (`E2001`); any other way out is a warning (`value_change`). It is not stored in
  the name of the struct itself (`p = p + 8`).
- `E2004`: `==` and `!=` of an enum and a value of another type (a plain enum takes a number and another plain enum), and of two tuples,
  `Option` or `Result` values whose types differ in a part or in the number of parts.
- `E2003`: `==` and `!=` of two `Option` or `Result` values of which none gives the type of a
  payload, as in `None == None`: declare the type of one value.

`E1101` refuses the number of an enum variant that is no integer literal: `enum E { A = 1.5 }`,
a name, `1 + 2` and `(5)`. `E2408` refuses a number outside of the range of `i64`:
`enum E { A = 18446744073709551615 }`, and the variant after one with the largest `i64`.
`E2720` refuses a second declaration of a name: two functions, a function and an external
function, two parameters of one function, and two fields of one struct. The message gives the line of
the first one. The items of a file, of each `module` block and of each block of a function are a list
of their own. Two different aliases or enums of one list have the warning `value_change`, and 0.11
refuses them: each variant keeps its number, a variant of both has the number of the last enum and the
parts of the first one, and the last alias counts. Two enums inside of a function are refused now. Two items of two kinds, such as a struct and a
function, may have one name in this release; 0.11 refuses them. Two structs and two constants are
`E2035`, and so are two functions, two different aliases that a block writes, and two enums whose
parts or numbers a block would read in another way, in two blocks of one file.

`E2010` refuses a function with the result `bytes` that gives a list of numbers by an early `return`
and a text on another way, and one whose last `if` or `match` gives both.

A call of a name that a value has, beside a function of that name (`let a = 6; a(2)`), calls the
function and gets the warning `hidden_call`; 0.11 refuses it. Without such a function it is `E2012`.

`E1007` refuses `true` or `false` as the name of a parameter, a variable, a constant, a function or
a type. `E1107` refuses an argument `name = value` whose name is not the name of the parameter at
its place, for a call gives its values in order, and a name where the values have none: a variant
such as `E::V(x, y)` and a method of a collection. For `value.method(..)` the names are those of the
method that the type of the value has. Where the type is not known, each method of that name has to
take them. `mindc test` refuses the same names.

`E2003` also refuses `Some(..)`, `Ok(..)` or `Err(..)` with `unwrap_or` or another method of an
`Option` or a `Result` behind it, in a file with a function of that name, its own one or a `pub` one
of an import, whose result has no such method. Where the result has the method, the function runs.
A function of a file that this one does not import, and one beside the item that `use side.f` names,
has no say: the call builds the variant.

`E2008` refuses an arm with a variant that the enum of the matched value does not have, also where
the pattern is the bare name of a variant of another enum.

`E2720` also refuses two variants with one number, at the second one: ``enum `E`: `B` has the
number 1 of `A` ``. A variant without a number goes on from the one before, and the first one
has 0. The cast `E::A as T` gives the number by the rules of a cast from `i64`, so 300 `as u8`
is 44. `match` and `==` read the variant and not its number.

`E2001` is the code of a constant whose value reads the constant itself, also through other
constants. The order of two constants in a file has no meaning.

`E2620` refuses a tuple that is taken apart into more names than it has elements:
`let (a, b, c) = two();` with `fn two() -> (i64, i64)`. The type of the value comes from a
literal, a declared result, also of an imported function, a parameter, a field, or a name of one
of these, and a tuple in a pattern (`Ok((a, b))`) counts too. A value whose type is not known is
accepted. A tuple literal needs one name for each element, no fewer.

`E2730` rejects a binding with the name of an import when a dotted path in its scope
reads the module and not the binding. With `import defs;` and `let defs = S { K: 7 };`
the path `defs.K` is the `K` of the module, so the binding is refused at its name. Where
the module is known and declares no `K`, public or private, the path reads the local: its
field, or its method. It is refused where the module has the member and the value may have
it too (a string or an array: its length and its methods; a type that is not known: any
struct of the program), and where neither has it. Three forms stay refused also where the
module lacks the member: a `std` module, a store that is the body of a `match` arm, and
`sum()` or `mean()`, which are tensor reductions on a local. Give the binding another name,
or import the module with another one (`import defs as d;`). A binding with such a name
that no path reads like that stays accepted: `let io = 5; return io;`. A local with the
name of an enum or of an `invariant` block is not refused: `E.B` is the field of the local.
The tests are in `tests/local_binding_named_as_import.rs`, `tests/local_beside_module.rs`
and `tests/local_wins_run.rs`.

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
from `std.string`. `E2038` refuses two results of functions without a value too,
as in `w(1) == w(2)` for `fn w(n: i64) { let x: i64 = n; }`, also when only some
path of a function gives none and the other function declares no result: declare a
result and return a value on every path. Two blocks that end in such a call, `{ w(1); }
== { w(2); }`, are two units and equal.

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
with `--backend native`, or remove the call. `__mind_argv(i)` ends the program
with the status 77 for an `i` below 0 or from `__mind_argc()` on, on every
backend. `__mind_argc` and `__mind_argv` lower on the MLIR backend. On the native backend only the self-host compiler
lowers them today: `mindc build --backend native` does not admit them yet.

`E2003` also refuses a call of a std function that the build does not have. A function without `pub` of
`std.vec`, `std.map` or `std.string` is a part of that module alone. `now_ns` of `std.time` is built
by the native back end alone. The MLIR build refuses the call, and so does `mindc check` of a file whose
manifest says `[build] backend = "mlir"`: there, call `hio_now_unix()` of `std.https_io` for the
seconds of the system clock, or `hio_now_mono_ms()` for the milliseconds of a duration. `--emit-mic3`
and `--emit-evidence` run nothing and keep a call of `now_ns`.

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

`E2046` refuses a project in which one module name means two files. `mindc check`, `mindc test`,
`mindc run` and every build give it, and the text names both files. Two files have one module path,
as `a.mind` and `a/mod.mind`, or `x.y.mind` and `x/y.mind`: rename one of the two. Beside the entry
`main.mind` the files `lib.mind` and `mod.mind` have the path of their folder too: that is refused
only when a file imports the folder, as with `import crate;`. A module of the project has the path
of a module of a path dependency, or two dependencies have it: rename one of the two. An import of
one word, `import codec;`, fits `net/codec.mind` and `web/codec.mind`, or `net/codec.mind` of the
project and `codec.mind` of a dependency: write the whole path, `import net.codec;` for the file of
the project and `import crate.codec;` for the one of the dependency. A module of the build whose
path ends with the word is an answer too, as `web/codec/mod.mind`, in the project and in each path
dependency, and an import of a dependency has the same rule. The path of a folder module does not
reach its functions alone: `import util;` with `util/mod.mind` fits `net/util.mind` of the build
too, for a function that both declare. The same holds for `import net.codec.f;` with
`net/codec.mind` in the project and `net/codec/f.mind` in a dependency: rename one of the two. An
import that can mean two files is accepted when the program takes no name from it that would tell
them apart. A name that one file of the build alone has does not, and neither does one with the same
code in each file, when that code reads no other name. A name counts when the file with the import
reads it, also behind a word that another import has too, and when a file reads it behind a module
that has the import: `a.f()` with `import codec;` or `pub import codec;` in `a.mind`. A call
`p.rank()` can mean the function `other_rank`, and the text says so. A target with a `sources` list
has the same rule for the files of the list, and the whole path starts at the folder of `Mind.toml`:
`import src.net.codec;`. Two names of one file, as a link and its target, are one file.

In a manifest-captured project, a bare cross-module name is resolved against
the current module's exact imports. If multiple imported modules export the
same bare function or type name, the checker refuses it with `E2003` for a
call or `E2002` for a type; qualify the type or remove the conflicting import.
A record literal says more than its name: where its fields are those of one of the
records, `T { r: 41 }` is `c.T { r: 41 }`. Two records with these fields in another
order or with other types stay `E2002`.
A line `use pa.R;` names one record or enum, and yet the bare `R` is `E2002` as a type where a
value of another `R` can come to the module by its types. The bare name of an enum is one in a
variant `R::A` and in a pattern `R::A =>` as well. Two records differ where a field has another
name, place or type, also in a record inside. Two enums `R` of two files are two types, also when
they are written alike. What can come are the public types of each imported file, also by
`use qa.f;`, and each type that its public functions and constants name, with the fields, the
parts, the alias target and the methods of such a type. A function, a constant or a type without
`pub` counts where the module names it all the same. A `Vec` or a map there that does not say what
it holds can hold each type of that file and of the files that it imports. A file that has an `R`
for itself inside does not count.
The text names the two types: write the one that the value has, `pa.R` with `import pa;` or `qa.R`
with `import qa;`, also in a pattern `qa.R::A =>`. The MLIR build of release 0.10.8 took the `R`
that a file declares which came by a whole `import`, and its default build refused the name. A
record literal `R { x: 1 }` and a record pattern alone, a type parameter `R` and an `R` that the
module declares are read as before.
An unimported sibling cannot supply the signature or symbol for an imported
call. Legacy explicit multi-file checks retain their implicit project metadata
when no manifest-captured import scope is available.

A word before a member, as `codec` in `codec.f()`, means one imported module. It is `E2002`
"`codec` names two modules, write the whole path" when two of the modules that hold the word
declare the member and no rule singles one out. It is `E2002` "`codec` is a name of this file,
write the name that `as` gave the import" when only an import that `as` renamed declares the
member and a type, a constant, a module-level `let` or a `module` block of the file has the word.
A std module without a source (`std.core`, `std.diff`, `std.math`, `std.tensor`) has the functions
of the compiler. `std.math.mean(x)` is `E2002` when a function `mean` of the program would answer
it: give that function another name.

A function does not see a `let` outside of it, which belongs to the statements of a
script. A function that assigns such a name on every path before it reads it has a local
of that name. In a function that can read the name before an assignment, each read and
assignment is `E2002` at the name, for `mindc check` and every build. `mindc test` still
runs such a function and warns: a later release refuses it there too. A loop body counts
as not run, except in `while true` and in a `for` with two literal bounds that runs at
least once. Write `const g`, or give the value as a parameter and a new value back as the
result.

`E5001` refuses a `grad(...)` when an operation between the loss and a wanted name
has no gradient that this compiler provides. The message names the operation and
stands at its place, for `mindc check`, `mindc test`, `mind eval` and every build.
[`docs/autodiff.md`](./autodiff.md) lists these operations.

The value of a constant is worked out where the constant is read. A binding of its name hides it from
the binding to the end of the block, not before and not behind. A call in it to a
function that is one expression over `i64` is computed in the constant's module, with
each argument and the result converted to `i64` as the call converts them. Any other
call is bound from the reading module. A build refuses
(`lower::imported_constant_call`) the read when that can reach a function other than
the one the constant's module means: a function of that name that the reading module
declares, one of a third module that the build would call, or a number function as
`abs` where the reading module does not see the one of the program, also through further
constants. Write the value in the constant, or give one of the two functions another
name. `mindc test` keeps the functions apart.

The E6xxx assignments distinguish host capability from compiler lowering:

- `E6002`: the requested backend is unavailable on the current host or build.
- `E6009`: a language-valid aggregate cannot be materialized into the runnable
  artifact representation, including a deterministic materialization limit.
  This includes struct-owned fixed-array record element-field receivers, which
  do not yet have a runnable representation, while a declared fixed-array
  return may be indexed for a record field on the supported Rust/MLIR path and
  fixed-array struct fields with `i64` or `f64` scalar cells do.
  A written `lib.K` beside two imported paths that end in `lib` is the `K` of the
  module that declares it, of two the one whose whole path is `lib`, and is else
  refused (`E2002`).
  An assignment in a `region` to a variable outside it reaches the code after the
  region. The region is refused, with the names, when several of the variables
  that it assigns are read again (after it, in the next turn of a loop around it,
  by a closure or as the value of the function), or one of them and the region
  has a value of its own: keep one such name for each region. An insert in a map
  or a set, or an append of std, in the region lifts this limit. A record, a
  tuple or a sum type with a payload that is made in the region and leaves it is
  refused with `safety::region_escape`: give numbers out of the region, and make
  the value after it.
  A store in a fixed array (`a[i] = v`, `a[i] += v`) inside a `region`, at every
  depth, is refused at the place of the store when the array is from outside the
  region and code after the region may read it: that code would get the old
  elements. A store in a branch or a loop of the region stays valid when the text
  shows that no code can read the stored value. All of this holds then: a `let`
  or a parameter (not a reference) binds the array; nothing borrows it or takes
  it in a closure; a loop around the region holds that `let`, unless code around
  the region always returns; and each use of the name behind the region stands
  after a statement of the function that writes the whole array, behind that
  returning code, or in another branch of an `if` or another arm of a `match`
  than the region. Another binding of the same name (a loop variable, a name in a
  pattern, a `let` of another block) is another variable. A later store in one
  element and a later read of another element still count. A store in code of the region that ends with `return`, with no
  `break` or `continue` in it, stays valid too.
  An array that the region declares and a fixed
  array in a struct field are stored in a branch or a loop of the region; a store
  that stands directly in the region is refused for them too. An `array<T>` of
  integers from outside the region is stored at every depth. What to write
  instead: fill a new array in a loop from the elements of the old one,
  `let mut w: [i64; 2] = [0, 0]; for i in 0..2 { w[i] = a[i]; }`, store in it
  outside of the region, and read it where the new elements are needed. The region
  may give the value: `let x: i64 = region { 5 }; w[0] = x;`. For a long array of
  integers: `let mut w: array<i64> = [a[0]]; for i in 1..65 { w.push(a[i]); }`.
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
  terminated by a signal, when it got no memory to start, or when it could not
  be reaped. Under an address-space cap (`RLIMIT_AS`, 5,121 MiB or less) the
  child exits with status 70 after a broken pipe and says `error: cannot reserve
  5121 MiB of memory`; with `--native-profile bounded` it needs 1,153 MiB. The
  bridge always reaps the child first. The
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

## Forms that release 0.11 refuses

These forms build in 0.10. Each one gives one line on stderr, once in a run, and no change of the exit status:
`warning[AREA]: WHAT AND WHERE; release 0.11 refuses it (CODE)`.

| Code | Form | What to do |
|---|---|---|
| `native.trace_note_unverifiable` | A native image whose trace note the reference cannot recompute. A note that differs from the recomputed one is refused now. | Report the program. |
| `workspace.member_outside_root` | A `[workspace]` member that resolves outside the workspace root. | Move the member into the root, or make it a path dependency. |
| `deps.entry_not_hashed` | A path dependency with its `[build] entry` below `.git` or `.mind_tree_sha256`: the hash of `Mind.lock` leaves both out, so a change of its sources is not seen. | Move the entry out of that folder. |
| `deps.key_characters` | A `[dependencies]` key that does not match `[a-zA-Z][a-zA-Z0-9_-]*`. A key with a slash, a backslash or a control character, `.` and `..` are refused now. | Rename the key. |
| `deps.unchecked_transport` | A git address with `http://` or `git://`. Transports other than these two, `https`, `ssh` and `file` are refused now. | Use `https://` or `ssh`. |
| `deps.address_user_info` | A git address with a user name or a password in it. No message shows them. | Use a git credential helper. |
| `build.native_source_outside_project` | A `native_sources` entry of the project that resolves outside its root. The list of a dependency is not read. | Copy the source into the project. |
| `build.folder_access_list` | A project or build folder that an access list lets another account write. | Remove the entry (`setfacl -b`), or name the project folder in `MINDC_TRUST_DIR`. |
| `build.folder_group_name` | A project or build folder that a group can write whose name is not the name of the account. | `chmod g-w`, or name the project folder in `MINDC_TRUST_DIR`. |

A build of a project whose dependencies are all of another kind than `path` gives `warning[manifest]` when `Mind.lock`
is absent, not readable or stale, and release 0.11 refuses it: run `mindc lock` in the folder that the warning names.

A link to a folder in a path dependency is followed when it stays inside the dependency, and refused when it leads
outside.

## Autodiff refusals

`mindc --autodiff` reports a program that it cannot differentiate as `E4001`,
with no partial result. For a `while`/`for` loop on the path from an input to
the output the text is `autodiff cannot differentiate through a while/for loop:
` followed by the cause and what to write, one of the reasons of the table in
[`docs/autodiff.md`](./autodiff.md#counted-loops).

A `match` that the lowering cannot take is refused before that, with the code
that a build gives for it, such as `lower::match_pattern_unsupported`.

## Runtime trap exit codes

A compiled MIND program that hits one of these runtime traps terminates at once
with a fixed exit status. Where both backends (`--backend native` and
`--backend mlir`) can hit the event, they use the same status:

| Exit | Event |
|------|-------|
| 70 | Allocation trap. Native backend, explicit layout: arena exhausted at a library site or a literal site; the program writes `error: native arena exhausted` to stderr first. MLIR backend and `--emit-shared` library: the runtime gets 0 from the allocator in a vec, map, string, region or file-reader caller, `__mind_vec_zeroed` gets a count whose byte size overflows, or a matrix kernel gets no scratch memory; the process writes the fixed line `error: runtime allocation trap` and one newline (31 bytes) to stderr in one write call, then exits at once with status 70. The line is the same bytes on every run, and the trap writes nothing to stdout. A matrix kernel in an `--emit-obj` object that is linked without the runtime writes no line. An allocation call written in user code (`__mind_alloc`, `__mind_calloc`) returns 0 instead on the MLIR backend and in a shared library. On the native backend the allocation calls of user code are `__mind_alloc` and `__mind_realloc`: each returns 0 only in a source whose leading comment block holds the opt-in line `// mind: native_alloc = ret0` (and no `// mind: native_alloc = bump` line); without that line it stops like a library site. |
| 77 | Array index out of bounds (see [array semantics](ARRAY_SEMANTICS.md)). In the standard library: an index outside its container, a vec, map or string record that cannot be real (a length below 0 or above the capacity, bytes or a capacity at the address 0), or a length or count outside its range where the description of the function names no result. The process exits at once. MLIR backend: an index outside its container writes the line `error[E6001]: index out of bounds` to stderr first, every other stop named so far writes nothing. Also a list of another length than `N` at a place of the type `[T; N]`, a false `assert`, `unwrap()` on `None` or `Err`, the end without a value of a function whose result type has no empty value, and `__mind_assert_fail`; the program writes one line to stderr first. |
| 78 | C call through a null address (`bind(.address)`, MLIR backend). The process exits at once and writes nothing. |
| 79 | Integer division trap (below). |
| 132 | Signal 4. Native backend. A program that needs a processor feature that the machine does not have writes its name to stderr first (`isa.avx2_missing`). An allocation that does not fit in the default layout, and the end of a branch that gives no value, write nothing. The compiler has proved that no run comes to the end of such a branch. A program that stops there shows a fault of the compiler: report it. |
| 134 | Assert trap (`__mind_assert_fail`, one argument). Native backend. The process exits at once and writes nothing. |

### Integer division trap

An integer `x / 0` and `x % 0` are a deterministic trap at every width: the
process performs no further action (in particular it writes nothing more to any
file descriptor) and exits with status **79**. `INT_MIN / -1` does not trap: it
is `INT_MIN`, and `INT_MIN % -1` is `0`, at every signed width. An unsigned
type has no such pair: its greatest value is an ordinary divisor.

A stop does not depend on who reads the value. `0 * (x / 0)`, `(x / 0) - (x / 0)`,
`0 / (x / 0)` and an unused `let q = x / 0` end with status 79 at every level of
`MIND_NATIVE_OPT`, and an index outside of its array ends with status 77.

The in-process engines do the same as the MLIR build. The tree evaluator (`mindc test`,
`mind eval`) and the IR interpreter (`eval_ir`) have no process to end, so the
trap is a typed evaluation error, `EvalError::DivZero`, also in the initializer
of a constant. Under `mindc test` the test fails with that message. `mind eval`
prints the message on stderr, prints nothing on stdout, and exits with status
**79**. `tests/div_trap_engine_parity.rs` runs one table of cases through all of
these engines and both compiled builds.

A test run frees nothing. `__mind_free` checks there that an address is one of the
run, and for a record (`v as i64`) it does no work. So `mindc test` does not show a
block that is freed two times or is used after it was freed; the built program can
end on it.

Unsigned operands divide as unsigned values and trap only on a zero divisor:

- MLIR backend: `u8`/`u16`/`u32`/`u64`/`usize` locals, parameters, return values,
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
nearest even, the conversion `x as f32` emits): `let c = 1.5; let a: f32 = c` and
`let a: f32 = 0.1` both hold the `f32` nearest the value. On the MLIR backend in 0.10.3 the rule applies
at a `return` in a `-> f32` fn and at an argument to an `f32` parameter. It also
applies at an `extern "C"` `f32` argument, a `let` and an assignment. A `let` or
an assignment converts each value of the type `f64`, whatever expression gives it: a
literal, a variable, an `if`, a `match`, a block, an element or a field. A store in
an element of a `[f32; N]` converts too, and so does a constant whose type is an alias
of `f32`. A top-level `let` declared `f32` converts the same way, and `mindc test`
gives the same values.

On every backend and in `mindc test` an `i32`/`u32` result of `+`, `-`, `*`, `/` or `<<`
wraps at 32 bits, for a parameter and for a local variable (with `a: u32 = 0` and `b: u32 = 1`,
`let q: u32 = a - b;` gives `4294967295`, and an `i32` `MIN / -1` is `MIN`). The native
backend wraps it at the operation, with or without a name. The result of a C function has its
declared type there too: `close` gives an `i32`, so `(close(-1) - 2147483647 - 2) as i64` is
`2147483646` in a native build. The MLIR backend still computes arithmetic on the result of a
C function at 64 bits. With the cast first, `close(-1) as i64 - 2147483647 - 2`, every backend
keeps 64 bits. The native backend refuses (builds nothing) a `/` or `%` when:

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
modulo its width on both backends (`n & 7`, `n & 15`). An integer literal that is
shifted has the type of its place: with `c = 9`, `let m: u8 = 1 << c` is 2, and so
is `1 << c` beside a `u8` operand; with no place it is an `i64`. So
`let m: u8 = (1 << 8) - 1` is 0, and `((1 << 8) - 1) as u8` is 255; `mindc check`
and `mindc build` give the warning `wide_shift_count` when a constant count is not
below the width of the place. **Open defects (shifts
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

Scope: `mindc build` with the MLIR and native backends and the interpreters
implement the trap. The `--emit-mlir` text export (`src/eval/mlir_export.rs`, a
bare `arith.divsi`) does not. Compile-time constant evaluation
(`src/opt/comptime.rs`) refuses a zero divisor and folds `INT_MIN / -1` to
`INT_MIN`. The
pure-MIND compiler's IR-text path (`mindc_compile` in
`examples/mindc_mind/main.mind`, which folds a bare top-level constant
expression) refuses a module whose fold would divide by zero or divide
`INT_MIN` by `-1`, rather than fold it.

## The entry function `main`

The result of `fn main` is the exit status of the program, a number: write
`fn main() -> i64`, or `fn main()` for the status 0. Another number type is taken
too, and a float gives the status 0. `E2001` refuses each other result, such as a
text, a record, a list, an `Option` or a `Result`: its address would be the status.
A number or a `bool` that ends the body of a `main` without a result type, or a way
of an `if`, a `match` or a block at its end, is lost: it has the warning
`value_change`. Write `fn main() -> i64` for this status, or `;` behind the value.
A written `0` there is the status itself and has no warning.
The value of a `return` in such a `main` is the status in this release, so `fn main() { return 5; }`
ends with 5. It has the warning `value_change`, and release 0.11 refuses it: write
`fn main() -> i64`. `return;` and `return 0;` have no warning.
`main` has no parameter, or the two that the system fills (below). Each other list of
parameters has the warning `narrowing`, and release 0.11 refuses it with `E2001`: the first
one holds the count of the arguments.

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
> `E101`–`E105` resource-budget rejections). These are protocol responses, not
> compiler diagnostics, and do not overlap the four-digit `E1xxx`–`E6xxx`
> pipeline codes above. The MAP resource budgets are documented in
> [`docs/security.md`](security.md#map-protocol-resource-budgets).

Passing the Core v1 conformance suite indicates that the current build produces
the expected diagnostics, IR, autodiff, and MLIR text for the relevant profile
(CPU baseline or the optional GPU profile). Experimental features outside those
profiles may still emit different errors or remain unsupported.
