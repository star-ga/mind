# Typed scalar delivery profile

Author: STARGA Inc.

`src/ir/native_lane_profile/mod.rs` provides a conservative, source-aware native
capability predicate. It does not change the historical frozen profile, select
an executable, qualify a compiler pin, or establish consumer parity. Selection
must separately bind a compiler with the corresponding verified capabilities.

The caller checks the source before lowering, lowers that same source once,
then supplies the source and resulting IR to the combined predicate. The
predicate is not an equivalence checker for independently supplied source/IR.
Closure, namespace composition and runtime resource bounds remain separate
mandatory checks. All source functions, including unreachable functions, are
checked. Unknown names and intrinsic overrides refuse.

The initial surface comprises explicitly typed i64/bool/f64 parameters and
results, scalar literals and constants, typed direct calls, scalar arithmetic,
bit operations on i64, comparisons, structured if/while/range-for, return and
scoped loop exits. Conditions use the existing i64 truth-value representation.
Unary and binary operations check operand types. Only f64 floating-point
operations are admitted. A minus before an f64 changes its sign bit, also of a
zero. Source annotations are essential because legacy IR
can erase signedness and widths.

A use of a constant `const A: f64 = <value>;` is the expression of its declaration, so
each operation gives the bits that it gives in a function. The value has float literals, a
minus, parentheses, `+ - * / %` and names of f64 constants that are declared before it and
have no name in their own value. The compiler refuses a use of an f64 constant with
another value.

A `let` may have the name of a parameter or of another `let` and another type. The
name has the type of the new `let` to the end of its block.

Full-width `i64 as f64` and `f64 as i64` conversions are admitted. Both
backends convert i64 to f64 with IEEE round-to-nearest-even and f64 to i64 by
saturating truncation: NaN gives 0, values at or beyond the i64 range give
`i64::MIN` or `i64::MAX`. In IR these are `__mind_conv_f64` and
`__mind_conv_i64`, typed by their source value; an explicit source call to a
conversion intrinsic still refuses. A plain top-level `import module;` is a
declaration the bridge's resolver already linked into the image; an `as`
rename refuses, and calls still bind only to uniquely named functions of the
one composed image.

Fixed i64 array reads are admitted in one shape: `let a = [1, 2, 3];` or
`let a: [i64; 3] = [1, 2, 3];` (each element an integer constant expression,
such as `0 - 1`, folded once by the spec 3.2 rule; the annotated length equal
to the literal's) and `a[i]` with an i64 index, typed i64. The compiler
emits the read with a runtime bounds trap (exit 77, the same code as MLIR) and
refuses a constant out-of-bounds index. Any other array use refuses by name: the
array as a value, operand, argument, return value or assignment target
(`lane.source.array_value`), an element store (`lane.source.index_store`), an
index on anything but an array binding (`lane.source.index`), a non-literal
element that does not fold, including a division by zero or an overflow
(`lane.source.array_element`) and an array-typed parameter or
mismatched annotation (`lane.type.array`). In IR only an `ArrayLoad` may read a
`ConstArray` result; the array value never enters the scalar type env.

An `assert` with a condition of this profile is admitted, with a message and without one. A false
one writes the line of the C runtime to stderr and ends with the status 77 on both backends. Its
place is the one in its own file: when the text of the program gets longer on the way to the
compiler, or has more than one file, the bridge writes the places as the last line of the text
(`src/build/native_bridge/texts.rs`, `examples/mindc_mind/nb_assert.mind`). `x as u64` of an integer
is admitted as an operand of a comparison of two such values, which has no sign, and of a further
cast. A name, an operator, an argument and a result do not take it.

A cast of an f64 to an integer of 8, 16 or 32 bits is admitted: it gives the nearest number of the
type, and NaN gives 0. A binding keeps the type of such a number. A parameter of type `i32` has the
low 32 bits of its argument, an i64 or an i32. A cast, a binding and another `i32` parameter take a
narrow number; an operator, a result, a field, an index and a `print` do not.

`let (a, b) = (x, y);` is admitted for a tuple with as many values as names. It is one `let` for
each name, and all values are there, from left to right, before the first name binds. Every other
tuple refuses (`lane.source.tuple`). A constant list of i64, f64 or texts is admitted where an
element of it is read (`A[i]`); a store, a copy and an argument of the list refuse.

Other unsigned integers, narrow integer expressions and other narrow casts, f32 and
float-to-float casts, pointers, other aggregates, tensors, methods,
implicit standard-library objects, closures and unrecognized syntax refuse.
A typable `extern "C"` block is admitted when the selected compiler carries
the lane mark, and the compiler's rows name a refusal. A `print` of an i64
builds on a compiler minted from this tree (it writes the integer and exits
0). The committed seeds carry `nblane02`, so the host admits that build; a compiler that carries `nblane01` is refused before this predicate runs (`native.compiler_mark`).
Each refusal
names its construct (`lane.type.tensor`, `lane.type.int_width`,
`lane.source.struct`, `lane.source.trait`, `lane.ir.tensor`, ...); the generic
`*.unsupported` kinds remain only for what has no name of its own. A raw intrinsic accepting an i64 address does not
prove memory safety of that address. The predicate is a compiler feature fence,
not a memory-safety or theorem verifier.

The type named exactly `String` and a string literal are a text, a record of its own: a text
stands only where a text is declared, its fields `addr`, `len` and `cap` are read as i64 words,
and a field write or a literal `String { .. }` refuses (`lane.source.struct`). What a program may
do with a text beyond that is the rule of the compiler that carries the `nblane02` mark. A
compiler that does not carry `nblane02` is refused by the host before this predicate runs. The
host does not apply the historical frozen profile to that compiler.

A record is admitted for a compiler that carries the mark `nbrecs01`: as a parameter, a result
(not of `main`), a `let`, a field and a list element, with `R { .. }`, `r.f` and `r.f = v`. Its
type is its declaration, never its bare name or the names of its fields, and a field is looked up
by its record and its name. An assignment, an argument, a result, a field and a list element take
that record only (`lane.type.mismatch`). A print (`lane.source.print_argument`), a condition, an
operator and a cast (`lane.source.cast`) take none. The value of a C function is never one. A field of
the type `bool` takes a truth value: a comparison, `&&`, `||`, `!`, a `bool`, `0` or `1`. A field of
a narrow integer, of f32 or of a fixed array keeps its refusal. A compiler without the mark keeps
`lane.type.named` and `lane.source.struct` for each use.

The records of std (`Vec`, `Map`, `Args`) are closed. A function of std whose body makes or takes
one is refused in its own text, but for the closed list in
`src/ir/native_lane_profile/std_open.rs`. A program may hand on the record that such a function
gives (`Args`); it reads no field of one and makes none.

A function of std that changes the record of its first argument (the closed table in
`src/type_checker/push_alias/strict/table.rs`: `string_push_*`, `vec_push`, `map_insert` and so on)
is taken when that argument is a new value, or when the result goes back to the name of that
argument (`s = string_push_byte(s, x)`), the name is a local whose values were new, and each other
holder of the value (a second name, a field, a cell, a result, a function that keeps it) stands in
the text behind every such call, with no loop around both. Every other form is refused with
`lane.call.changed_argument`: a change of a parameter, of a field or of an element too.

A function with the result i64, bool or f64 that can come to its end without a value is admitted for
a compiler that carries the mark `nbopen01`, with the warning `no_value`: such an end, and a `return;`,
gives 0 (docs/errors.md), as in the MLIR build. A function without a result type whose value is read
is judged as one with the result i64. With another result type, and for a compiler without the mark,
the open end is `lane.type.mismatch`, or `lane.type.int_width` for a narrow integer.

`Option<T>` and `Result<T, E>` are admitted for a compiler that carries the mark `nbsums01`, with a
payload of i64, bool, f64, `String`, a record or a growing list: as a parameter, a result (not of
`main`), a `let` and a field, with `Ok(x)`, `Err(e)`, `Some(x)` and `None` where the type is wanted,
with `r.unwrap_or(d)`, `is_ok`, `is_err`, `is_some` and `is_none`, with a `match` whose arms name the
variants, each with a name or `_` for its payload, or are `_`, and with `r?` in a function whose result
is an `Option` too, or a `Result` with the same type for Err. A float in the payload is refused in front
of this check, as in the MLIR build. Another pattern and a guard are `lane.source.match`, a sum as a
payload is `lane.source.sum_payload`, and `let a = Some(3);` without a type is
`lane.source.binding_type`. The value is the address of a block of two words, the tag and the payload, as in
the MLIR build. A program that declares one of these names itself, and a compiler without the mark,
keep `lane.type.generic`.

Three forms are named behind a refusal of the compiler only, which has no word for them: an arm that
is a `return`, a `break` or a `continue` without braces (`lane.source.match`, at the `match`), a field
that is read out of a literal of a record, `(P { x: 4 }).x` (`lane.source.struct`), and a comma behind
the last argument of a call (`lane.source.call`).

A type declaration has no code. A `struct` and an `enum` that is not `pub` are
admitted as declarations when each field or payload type is a type of this
profile, and the name is new and is not `String`, `unit`, `i64`, `f64` or `bool`. A `trait`
with no method and a new name is admitted. A `module` block is admitted when it holds
plain imports or nothing. Each use of the declared type refuses: a type position (`lane.type.named`), a struct literal
(`lane.source.struct`), a variant (`lane.source.unbound`, `lane.call.unknown`) and
a `match` (`lane.source.match`). The file header `module m` stays refused
(`lane.source.top_level`): the compiler reads the item after it as part of it.

`unit` is the type of a function with no result. It is admitted as a result and as
a parameter. A `unit` value can only be a statement, a `unit` argument, an
assignment to a `unit` parameter or a returned `unit`; a binding of it and each
other use refuse. A function with the result `unit` obeys the rule of a function
with no written result: a body that ends in a value refuses (`lane.type.mismatch`).
The entry `fn main() -> unit` refuses (`lane.type.named`). An entry with no written
result builds, and its exit status is 0. The compiler has no
trace hash for a function with no result: an image with one carries a source note, and
`testdata/native_canaries/SOURCE_NOTES_UNIT.tsv` is the closed list of such
conformance programs. A constant whose value is a calculation (`const K: i64 = 2 * 3 + 1;`)
has no trace hash either; its closed list is `SOURCE_NOTES_CONST.tsv` beside it.

Canonical intrinsic contracts supply the existing exact i64 ABI for allocation,
loads, stores, read and write. The canonical contract marks store results
DiscardOnly because the historical frozen seed leaves their result slot
unwritten. This profile applies only to a compiler carrying the lane marker,
whose value-position store lowering writes the C runtime's defined 0, the value
the MLIR lowering materialises. A store result is therefore a statement, or the
i64 value 0 where a value is read (the `w_set` helper shape returns it). It is
never an f64, and a constant initializer still refuses it. Additional
explicit contracts cover load/store i32, free/realloc, signed word conversion,
f64 bit conversion, and the implemented raw Linux syscall family. The raw
syscall surface takes word arguments and returns raw results, including negative
errno. It does not implement libc external declarations or thread-local errno.
The name/arity inventory alone never authorizes a call: both source and IR types
must also pass.

Native-only rows are registry rows whose profile is FrozenNative alone: the AVX2 ymm rows `__mind_vpaddd_i32x8`, `__mind_vpsubd_i32x8`,
`__mind_vpaddb_i8x32`, `__mind_vpshufb_i8x32`, `__mind_vmovdqu_i32x8`,
`__mind_vpaddq_i64x4`, `__mind_vpsubq_i64x4` (seed ids 60-66, operands are vector
addresses) and `__mind_cpu_features_v1` (67, a World row: a program reaching it is
attested nondeterministic). A seed id is the self-host intrinsic kind. The type
checker arity-checks them in any profile, so `--emit-mic3` and `--emit-evidence`
carry the call by name. E2024 fires only for a `__mind_*` name registered in no
profile (an unregistered or misspelled name, which then fails type checking); a
registered native-only row carries no E2024. An MLIR build refuses a
native-only row by name with E2041 before it lowers or links. argc/argv (seed
ids 10, 11) are in both profiles: the MLIR path calls the runtime-support pair.

The AVX2 group family is three FrozenNative value rows (each returns 0 and
writes memory): `__mind_group_bank_i64(ptrs, bank, plane, pixels, group)` (87),
`__mind_group_acc32_i64(out, bank, off, pos, neg, init)` (88) and
`__mind_group_accrows_i64(desc)` (89, one call walks many accumulator rows).
Kinds 87 and 88 probe the CPU and take a scalar path without AVX2; kind 89 has one
AVX2 path behind the program's ymm entry guard. Probe-skip contract: bit 4 of
`group` (kind 87, the group used is `group & 15`) and an `init` in [2^62, 2^63)
(kind 88, bit 62 is cleared and "keep" is decided on the cleared value) skip the
probe and force the AVX2 path. A program that sets a probe-skip bit must also hold
a guarded row (any ymm row or kind 89); without one, a CPU with no AVX2 stops at
the first VEX op (SIGILL) and prints no `isa.avx2_missing` line.

| Kind | Bits | Mode |
|---|---|---|
| 87 | `group` bit 5 | store the low 32 bits of each code (4-byte rows) |
| 87 | `group` bits 5 and 6 | u32 channels, 8 pixels per vector step |
| 87 | `group` bit 6 alone, bits 7..63 | trap (ud2) before any store |
| 88 | `init` above 3 after the probe-skip arm | trap (ud2) before any store |
| 89 | `desc[7]` bit 0 | keep or add to `out` |
| 89 | `desc[7]` bit 2 | i32 walk over a 4-byte bank, 64 lanes; bits 63..32 = segment bound, 2^31 or more takes the exact i64 fallback |
| 89 | `desc[7]` bits 3, 4 | term loop: two terms per step (3), u16 lane offsets (4) |
| 89 | `desc[7]` bit 5 | epilogue tail over the stored rows (`desc[8]` records, `desc[9]` trip flag, `desc[10]` limit) |
| 89 | `desc[7]` bit 7 | fused row finish in registers (`desc` is i64[15]; `desc[11..14]` src, src step, dst, dst step) |
| 89 | `desc[7]` bit 8 | u32 src and dst for bit 5 or bit 7; `desc[10]` must fit in 32 bits |
| 89 | bit 1 with bit 2, 3 or 4; bit 6; bits 9..31; bits 63..32 without bit 2; bit 8 without bit 5 or bit 7 | trap (ud2) before any store |

A `desc[7]` value of 2 (bit 1 set, no other mode bit) is valid and starts the accumulator row from zero.

This profile types the rows; the compiler that lowers them carries a capability
mark in its own bytes (`nbymm001`, `nbcpuf01`). A compiler without the row
refuses the call at its own closure check (exit 3, no artifact).

An allocation size must be proven positive (`lane.alloc.size_positive`), because
the marked compiler bumps its arena by any size while the C runtime and the
evaluator return 0 for a size of 0 or less. The proof (`alloc_size.rs`) accepts a
positive integer literal, or an i64 name the function never assigns after a
statement `if n <= 0 { ... return; }` with no `else` (`n < 1`, `0 >= n`, `1 > n`
and `break`/`continue` exits too); it proves no arithmetic. The native bridge
respells every other `__mind_alloc(e)` in a user function body as a call to an
appended guard, `__lane_alloc`, which returns 0 for `n <= 0` and calls
`__mind_alloc(n)` otherwise (`src/build/native_bridge/alloc_guard.rs`). It
respells every other `__mind_realloc(p, e)` as `__lane_realloc`, which calls
`__mind_realloc` for a positive size and returns 0 for a non-positive size,
except `realloc(NULL, 0)`, which returns a 24-byte block (the C runtime's
`malloc(0)`, and the same block the evaluator allocates). Each guard name has
the callee's length, so no offset moves, and an image with no dynamic size is
unchanged. The guards give the C-runtime result on native and MLIR; they are
a defined result, not a trap. An image that already names a guard is not
respelled for that callee, and the unproven call keeps `lane.alloc.size_positive`.

The IR walker exhaustively handles every instruction variant; unsupported
variants refuse. It checks SSA, function binding, typed operands and results,
parameter indices, branch-local scopes, loop-carried values, break/continue
snapshots and the i64 typing of store and conversion results. Optional scalar
metadata is checked,
never used as an authorization shortcut. New IR variants require an explicit
decision because the instruction match has no wildcard admission.

Run the source-independent positive and adversarial tests with:

```sh
cargo test --lib --no-default-features --features std-surface,cross-module-imports ir::native_lane_profile -- --test-threads=1
cargo test --lib --no-default-features --features std-surface,cross-module-imports ir::frozen_profile -- --test-threads=1
```

The tests include genuine source lowering and malformed IR: erased non-f64 or
unsigned/narrow types, mixed float/integer operations, unknown/dead calls,
wrong arity, intrinsic overrides, wrong return type, altered parameter index,
branch scope escape, malformed loop tuples, a store result forged into a float
operation, a float forged into the int-to-float conversion, refused casts and
renamed imports. A refusal carries the function name and, for source checks,
the byte offset of the refused node; the bridge reports it as a line and column
of the composed user image. Passing
these profile tests does not substitute for execution parity on a reseeded
compiler or for the final consumer acceptance contract.
