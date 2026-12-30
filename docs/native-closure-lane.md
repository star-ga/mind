# Candidate native closure and namespace admission

Author: STARGA Inc.

Status: shipped since 0.10.3. On x86-64 Linux, `mindc build` uses the native
backend by default for the `native-lane-v1` subset. A program outside the subset
is refused and no artifact is written (`tests/native_bridge_refusals.rs`).

The historical native profile rejects unresolved runtime calls and every
collision with its standard-library prefix, except a user function that is an
exact private copy of a private seed helper (see
[exact private copies](#exact-private-copies-historical-profile)). `mindc build`
does not apply that profile at this head: it refuses a compiler without the
`nblane02` mark before any profile (see Selection and trust). A separate candidate lane profile
can distinguish supported intrinsic calls from missing user definitions and
handle private helper collisions without rewriting user code. These changes do
not qualify a compiler release or establish consumer backend parity.

The exact admitted types, intrinsic semantics and remaining restrictions are
defined in [the candidate lane profile](compiler/NATIVE_LANE_PROFILE.md).

## Selection and trust

The bridge runs a native compiler only when that compiler contains the distinct
byte marker `48 b8 6e 62 6c 61 6e 65 30 32` (`movabs rax` with immediate bytes
`nblane02`). The existing `nbscope1` marker, the earlier `nblane01` marker of
the 0.10.3 seeds and a bounded memory layout do not carry this mark. A compiler
with another mark, or with none, is refused with one message that names
`nblane02`. The host does not apply the historical frozen source/IR predicates
to that compiler, and it does not build the program.

This is a version compatibility marker. It is not a signature, compiler hash,
independent validation or qualified release pin. A user-supplied compiler
executable is already a trusted build input. Qualification must still record
its exact source, executable and toolchain hashes and exercise the required
native/MLIR corpus under the prescribed resource limits.

## Mandatory checks

The candidate path validates the source before lowering, then validates the
source and its single IR lowering together under the lane's typed predicate.
Only exact intrinsic names and argument counts from that same profile become
terminal call bindings. A call to an unknown name is still an unresolved edge;
no placeholder function or runtime fallback is introduced. Source functions
and extern declarations cannot override the compiler's intrinsic namespace.

The closure check visits every retained user function, including uncalled
bodies, and all top-level calls. Entry and explicit exports remain mandatory
roots. Duplicate definitions and missing roots refuse. Closure validation
establishes binding, not arithmetic correctness or feature support; it cannot
replace the source/IR profile checks.

## Ends of a function without a value

A function with a result type that can come to its end without a value is built, and that end gives 0,
where the result is `i64`, `bool` or `f64`. The other forms are refused by name, and the MLIR build
takes each of them:

- a result of another integer width, as `i32` or `u8`, with such an end or without one
  (`lane.type.int_width`);
- a block `{ ... }` that stands as the last statement (`lane.source.block`);
- a result that is an `Option`, a record or a `String`, with such an end (`lane.type.mismatch`);
- a `return` with a value in a function without a result type, as `fn w(k: i64) { return 7; }`
  (`lane.type.mismatch`): write `return;`, or give the function a result type.

## A `u32` or a `u64` beside an `i64`

An operation on a `u32` or a `u64` and an `i64` is refused by name (`lane.type.mismatch`), and the MLIR
build takes it: `(k as u32) / b` and `b % (k as u32)` with `k` and `b` of the type `i64`. Convert the
unsigned value: `((k as u32) as i64) / b`.

For the `/` and the `%` of a `u32` and an `i64` this is a limit of the native compiler too, not only of the
types that the host admits: it has no lowering for them and refuses the program with `unsupported construct`.

## Calls into the standard-library seed

A call resolves through one chain: user function, admitted `extern "C"`
declaration (typed by its ABI classes under a compiler carrying `nbextc01`; the
compiler decides which symbols exist), std seed function, compiler intrinsic. A name
that more than one tier defines refuses `lane.call.ambiguous`; the order never
picks a winner. The seed tier of a user call holds only what the program imports
(below) and does not define itself.

## The names of a program beside those of std

A program may define each name of std, also one that it imports: a function, a type or
a constant. Its own calls mean its own definition, and a seed body keeps the one of
std, as in the MLIR build. So a new function of std stops no program that has one of its
name. The image has one function for a name: where another file of the program calls the one
of std, the build refuses the program (`scope.private_function_name`).

```mind
import std.sha256;
fn sha_ch(x: i64, y: i64, z: i64) -> i64 { return x + y + z; }  // also a private helper of std.sha256
fn push(x: i64) -> i64 { return x + 3; }                        // also a function of std.json
```

The compiler does this behind its lexer (`examples/mindc_mind/nb_own_names.mind`): where
the program declares a name that the std text declares, the std words of that name get
a spelling that no program can write, in a copy of the source with the same offsets. A
program that declares no such name keeps its source and its image. The compiler carries
the mark `nbowns01`. For a compiler without the mark the host keeps each name of the seed
refused (`closure.std_symbol_collision`, and `lane.call.ambiguous` in a reached seed body),
because there a bare name means the last definition of the image. The sections
[Private standard-library helpers](#private-standard-library-helpers) and
[Exact private copies](#exact-private-copies-historical-profile) describe those refusals.

Three refusals of a name stay, because the lane itself gives the name a meaning: a type
`String`, which is a struct, an enum, an alias or a trait of that name
(`lane.source.top_level`), a function `print_bytes` or `printI64` in a program with a `print`
statement (`lane.source.print_collision`), and `vec_new`, `vec_push`, `vec_pop`, `vec_len`,
`vec_get` or `vec_set` in a program with an `array<i64>` (`lane.call.ambiguous`). The MLIR
build takes each of them. A function or a constant called `String` is free, also beside a
value of the type `String`.

## What a user call binds to

A user call binds to the seed tier only when it names a public (or exported)
function of a seed module the program imports (`import std.<m>;`), the same
modules the MLIR build links. Every seed function that body calls is reached
too, whatever its visibility. Each reached function is typed and walked under
the rules for user functions, source first and then its own lowering, and its
arity becomes a terminal closure binding. Unreached seed bodies are neither
admitted nor walked, and a program that calls no seed function never parses
the seed. A reached body outside the lane refuses at its own site:
`(lane.type.named) in std/cli.mind fn `args_get` at line 63, column 5 of
std/cli.mind`. A seed body sees its parameters only: a seed module constant is
not bound (`lane.source.unbound`). A private seed helper is not callable from
user code natively (`lane.call.unknown`), although MLIR links it.

## Std modules outside of the seed

The seed is the same in each native build, so a module more in it changes each image. An
`import std.<m>` of another shipped module puts that module, and those that it imports, into this
build only (`src/build/native_bridge/std_parts.rs`). The modules stand behind the seed and in front
of the program, below `user_lo`, each one time and in the order of the names, whatever the order
of the imports is. So they are std by their place: the rules above hold for them, a function that
nothing calls is not in the code, and the names of the program and of std stay apart. A program
without such an import keeps its image.

- The text is the bundled one, as in the MLIR build, or the file in `MINDC_STD_DIR`. The pin
  `SEED_BLOB_SHA256` covers the seed alone.
- A project that has a file `src/std/<m>.mind` supplies `std.<m>` itself, as in the MLIR build: an
  import of it means that file, and no shipped text of that name is taken.
- A std text that is not the shipped one, byte for byte, is read as the text of a program: it gets
  the same repairs (a size of 0 or less gives 0, an open that fails gives -1) and obeys the same
  rules, each refusal with its file and line (`src/build/native_bridge/std_other.rs`).
- The compiler has one table of names for std. A module that declares a name of the seed, of
  another such module or of the compiler is refused with both
  (`scope.std_name_declared_twice`). `std.posix` is the one shipped module with such names: its
  `open`, `close` and others are C functions in the seed.
- The artifact has one more note, `MIND.std` of type 1, in its `PT_NOTE` segment. Its text has a
  line `program <sha256>` for the program's own source, and a line `std.<m> <sha256>` for each
  module, with ` bundled <sha256>` behind it when the build took another text than the bundled one,
  a file of the project too.
  `mindc inspect` prints these lines.
- A refusal inside of a module names the file, the function and the line of that module.

`import std.math` and the other built-in modules without a source refuse as
`lane.import.not_seed`: they have nothing that a native image could hold.

## Private standard-library helpers

The omission below holds for each compiler. The refusals of this section are those of a
compiler without the mark `nbowns01`: with it, a program that cannot omit the seed keeps it
and builds, and only an imported name refuses.

When a private user helper collides with a positively parsed private seed
helper, the bridge may omit the complete unused standard-library prefix.
Public or explicitly exported collisions remain refusals. A seed that cannot
be parsed does not gain an exception from a textual guess about visibility.

Omission requires a primitive, explicit-call user image. Every source call
must bind to a retained user function or checked compiler intrinsic; the IR
closure is checked as well. Implicit library objects, methods and named types
are excluded. The source check matters because lowering could otherwise
replace library syntax with intrinsic IR while the native parser still sees
the original library-dependent syntax.

Under these conditions no retained call needs an omitted seed body, and no
seed body remains to resolve a private name differently. The complete user
region stays byte-for-byte unchanged, in its captured resolver order, with
every user function still a native root. No name is rewritten or user body
pruned. Noncolliding programs retain the exact historical prefix and image.

Omission is consulted first. An image that also carries an identical private
copy of a seed helper (a vendored helper) next to a divergent private
collision is admitted when it is closed: the seed is omitted and the vendored
copies are the only definitions. The identical-copy guard refuses only an
image that cannot omit (a seed call, a string literal, a struct, a method, a
non-primitive type, or a public or exported collision), with the unchanged
`closure.std_symbol_collision` message. `naes_shape_closed_vendored` and
`naes_shape_open_divergent` in `tests/native_lane_std_seed_calls.rs` run a closed
and an open image with a compiler that carries the mark.

In a closed image the visibility of a colliding seed symbol does not matter:
omission drops the whole seed, so no seed body, public or private, is left to
bind the name. A private user function named like a public standard-library
function (`decode`, defined public in `std/json.mind`) therefore omits the
seed and builds, as a private collision does. An open image keeps the seed and
refuses. User names that are public or exported still refuse in every image:
an exported name is an ABI, not a private helper. Each refusal names the
colliding symbol and the first seed module that defines it, for example
``"`decode` collides with public std symbol `decode` defined in std/json.mind
(closure.std_symbol_collision)"``. A name the seed reserves only textually,
with no parsed definition, still refuses. `naes_shape_public_name_closed` and
`naes_shape_public_name_open` run both images with a compiler that carries the mark.

## Names that are declared again

A `let` in an `if` or `else` block or in the body of a `while` or a range `for` may declare the name of an outer
`let`, of a parameter or of the counter again where both have a written type, `i64`, `i32` or `f64`, as in
`let a: i64 = 9;`: it has storage of its own, and the outer value is the same behind the block. A `let` without a
written type there is refused, and so is the counter of a `for` with the name of a binding in scope
(`native.loop_body_shadow` in a loop, `native.block_shadow` outside of one): write both types, or give it another name.

## Allocation in loops

### Allocator classes of the source tree

The pure-MIND compiler of this source tree gives each native image one of
three allocators. The host check of `mindc build` no longer has
`lane.alloc.free_in_loop`. A compiler minted from the tree, carrying `nblane02`,
builds a free reached from a loop and the image reclaims: three `__mind_free`
calls in a `while` exit 7, and the corpus program `r3_free_loop` exits 33. The
committed seeds carry `nblane02`, so a build that uses them is admitted. The
host refuses a compiler that lacks `nblane02` before any profile
(`native.compiler_mark`) and writes no image. The published 0.10.3 compiler does
not have this allocator.

- BUMP: the inline bump core. `__mind_free` releases nothing. An allocation that
  does not fit writes `error: native arena exhausted` on stderr and ends with
  status 70, also when the 1 GiB arena is full to its last byte. Every
  default-profile image of a program that has no free at a loop position is a
  BUMP image.
  These stops hold for every site of an image whose leading comment block has no
  `native_alloc = ret0` line (the `// mind: native_alloc = ret0` line, opt-in).
  With that line, and no bump line, an allocation call in user code returns 0
  for a request that does not fit, in both classes and both layouts, and the
  cursor does not move; library bodies and struct and array literal sites keep
  the stops. The bump line wins over the ret0 line.
- RECLAIM: the free-list runtime that explicit-layout images carry (a shared
  blob behind the start code of the image), on the default 1 GiB arena. Alloc, free and
  realloc call into it; a freed block is reused and neighbours merge. The arena
  is the only region: a full arena ends the program with
  `error: native arena exhausted` on stderr and exit status 70, a stop that
  depends only on the program. A dynamic image (a program with `extern "C"`
  calls) takes the same blob at its entry.
- Bounded and emission-context images keep their own allocators, unchanged. An
  explicit layout always uses the free-list runtime; the choice below does not
  apply.

`nb_alloc_select.mind` chooses the class of a default-layout image from the
composed source alone (no environment variable, no mode word). RECLAIM is
chosen when a `__mind_free` call stands at a loop position: the condition or the
body of a `while`, or the body of a `for`. The call may be direct or reached
through calls, over every function of the image (the user functions and the
standard-library functions they reach). So a loop that calls `tcp_listen_port`,
`udp_send_to` or another `std.net` function that releases its blocks chooses
RECLAIM (rows `std_net_loop` and `std_net_loop_no_block`). RECLAIM is chosen too when a
`__mind_realloc` stands in a loop inside of a loop, counted through calls in the same way
(`nb_alloc_depth.mind`): a text or a list that grows in each round of an outer loop leaves its old
blocks behind, and the arena would fill up. One that grows in a single loop keeps BUMP, for its old
blocks together are smaller than the last one. A `for` bound that is
evaluated before the loop is not a loop position. Recursion without a loop is not
counted.

A line of the leading `//` block of the user region (its first lines that begin
with `//`) that reads exactly `// mind: native_alloc = bump` keeps BUMP. The
compiler's own source carries it, so the compiler stays on the bump allocator.
`// mind: native_opt = full` stays a directive of line 1; both lines can be
present (opt-level on line 1, allocator on line 2).

Any other `// mind: ...` line has no effect: one below an empty line or below code,
one with an indent, one with blanks behind it, one with another text, and one in
an imported module. `mindc check` and each build print a warning with its file,
line and column. The warning changes no image and no exit status.

Contract of a RECLAIM image: pass only 0 or a live block to `__mind_free` and
`__mind_realloc`; never use a block after it is freed. A double free is
undefined. Blocks are
8-byte aligned and read zero. `__mind_alloc(n)` with `n <= 0` returns 0.

### Allocation through a compiler minted from this tree

`mindc build` with a compiler minted from this tree admits a free reached from
a loop and the image reclaims. One shape that allocates its scratch once,
outside the loop:

```mind
fn clock_ns(ts: i64) -> i64 {
    let rc: i64 = __mind_sys_clock_gettime(1, ts);
    if rc < 0 {
        return 0;
    }
    __mind_load_i64(ts) * 1000000000 + __mind_load_i64(ts + 8)
}
```

with `let ts: i64 = __mind_alloc(16);` in `main` before the loop.
`std.sha256`'s `sha256` frees its scratch in `sha256_checked`. A call reached
from a loop builds and runs (`std_sha256_in_loop`: exit 169, and the 32 bytes
are the SHA-256 digest of the empty message). The same program through
`--backend mlir` exits 169 and writes the same bytes.

## Exact private copies (historical profile)

Status at this head: `mindc build --backend native` with a compiler that lacks
`nblane02` (the committed seed before the advance) refuses a program that holds
an exact copy of `sha_mask32` with `native.compiler_mark`, exit 3, before the
rule below runs. The candidate minted from this tree builds the same program
(exit 0). The rule below describes the historical profile only.

The frozen compiler keeps the last definition of each bare name, so a user
function named like a seed helper replaces that helper for every caller,
standard-library callers included. That is an ambiguity only when the two
definitions differ. On the historical path a colliding name is admitted when
the user image defines it once, as a private, unexported, top-level function
without attributes or type parameters; the complete seed parses and defines it
once in the same way, with no seed module making it public or exporting it;
and the two definitions are equal line for line after each line loses its `//`
comment and trailing spaces. A definition containing a string or character
literal or a block-comment marker is never compared, so comment removal cannot
misread a literal.

Every other collision keeps the `closure.std_symbol_collision` refusal and its
message. The image is not rewritten or pruned: both identical copies are sent
to the frozen compiler, and noncolliding images never parse the seed. Calls out
of an admitted copy must still resolve inside the user image; an open copy is
an unresolved edge, never a binding into a seed body. The candidate lane keeps
its own omission rule above. `tests/native_seed_copy_admission_controls.rs`
builds and executes an exact copy, and, with a compiler that carries `nbowns01`, a
divergent and a public one; it refuses an open copy.

## Regression evidence and limits

`tests/native_closure_admission.rs` retains the old profile controls and adds
candidate intrinsic, wrong-arity, forged-name, override and dead-body cases.
Unit tests in `src/build/native_bridge/namespace.rs` check public/exported
collisions, actual seed visibility, unresolved source calls and hidden library
dependencies. `tests/native_lane_bridge_controls.rs` captures the actual wire
image, executes simple scalar/memory programs, verifies empty output and exact
exit status, and compares unchanged noncolliding image/artifact bytes.

The CLI controls use a recording shim carrying a synthetic marker to select
the candidate contract while delegating to the historical seed for features
that seed already implements. They test selection, binding and image
composition, not the complete new feature implementation. Release validation
must run the real merged compiler with its marker emitted from committed
source. `nb_cap_native_lane_v1` in `examples/mindc_mind/main.mind` emits it, so
a compiler built from that source carries the marker. The embedded default
seed was advanced from such a source by the two-hop pure-MIND advance and the
bounded seed re-blessed from it, so both carry the marker and a plain
`mindc build --backend native` selects the lane; `seed.rs`'s
`the_embedded_seeds_carry_the_native_lane_v1_and_scoped_binding_marks` and
`tests/native_embedded_seed.rs` (`*_selects_native_lane_v1`) pin that. In particular, native raw syscalls are not evidence of libc-compatible
extern semantics; unsupported externs and unsupported typed constructs remain
blocked by the candidate profile.

Run the controls without a live API or consumer source dependency:

```sh
cargo test --offline --release --features mlir-build,std-surface,cross-module-imports \
  --test native_closure_admission --test native_lane_bridge_controls \
  --test native_module_bridge_controls -- --test-threads=1
cargo test --offline --release --features mlir-build,std-surface,cross-module-imports \
  --lib build::native_bridge::namespace::tests -- --test-threads=1
```
