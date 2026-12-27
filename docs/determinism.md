# The Determinism Contract

> Status legend — **✅ shipped** (implemented and gated in CI) · **📋 specified** (the
> rule is fixed by this contract; enforcement is in progress).

## Definition

MIND is **deterministic**: the same source code, the same inputs, the same
compiler/runtime version, and the same target settings produce the same output —
every time, on every conforming implementation.

This is not a claim that every mathematical question has one truth. It is a claim
that the **language defines one exact behaviour** for every operation and never
leaves the result to accident — to undefined behaviour, backend quirks, hidden
global state, race conditions, or the order in which a parallel runtime happens to
execute.

Artifacts are byte-identical for a given toolchain version across substrates, and the toolchain version is part of the reproducible build input.

Every questionable operation falls into exactly one of three buckets:

| Bucket | Meaning |
|--------|---------|
| **define** | The spec picks one rule. The operation always produces that result. |
| **reject** | The operation is a compile error or a defined domain error. |
| **mark non-deterministic** | The operation is explicitly opted into a `fast` / unordered mode that the spec labels non-deterministic. |

The forbidden fourth bucket — *"sometimes 1, sometimes 0, sometimes NaN, depending
on backend / GPU / optimization level"* — does not exist in MIND.

### Determinism is verifiable, not promised

Determinism in MIND is **checkable**. Each compiled artifact embeds an evidence
chain whose `trace_hash = SHA-256` of the canonical `mic@3` bytes. Identical
(source, inputs, version, target) ⇒ identical `trace_hash`. `mindc verify ./artifact`
confirms it without trusting the build host. No other toolchain ships a verifiable
determinism contract. ✅

The verifier also re-derives the artifact's **floating-point contract mode**
(`strict` / `relaxed`) directly from the hashed body — so `mindc verify
--require-strict-fp ./artifact` fails closed unless the artifact was lowered on
the strict path (no FMA-contraction, no `f32` reduction reassociation). Because
the mode is a pure function of bytes the `trace_hash` already attests, this is
build-host-independent and adds no wire-format surface. The gate fails closed on
`relaxed`, on an `unknown` mode, AND on an **unattested** artifact (no
evidence_chain, hence no `trace_hash` attesting the mode), AND when the body calls
code that this `mindc` can not judge — it never silently passes. ✅

---

## 1. Integer semantics — ✅ shipped (v0.10.0)

Integer arithmetic is fully deterministic and byte-identical across substrates.

| Case | Rule |
|------|------|
| `x / 0`, `x % 0` | deterministic trap: the process exits with status 79 and writes nothing more ([`docs/errors.md`](errors.md#integer-division-trap)) |
| `INT_MIN / -1`, `INT_MIN % -1` | `INT_MIN` and `0`, at every signed width: the quotient wraps like every other integer result, and nothing traps |
| unsigned division | unsigned result, trap only on a zero divisor, for `u8`/`u16`/`u32` on both backends and for `u64` and `usize` (one type without a sign) on MLIR, where the result of a C function takes its sign from the name of a declared type that holds it; the native backend refuses `u64`/`usize` division ([`docs/errors.md`](errors.md#integer-division-trap)) |
| Integer overflow | wraps two's-complement (defined; identical on x86 and ARM, CPU measured; GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)) |
| Oversized shift (`count ≥ bit-width`) | given a defined result (never UB) |
| Condition truthiness (`if c`) | tests `c != 0` — the whole value, not the low bit |

The normative overflow rule (defined two's-complement wraparound) is honored at
**every** layer: the interpreter, the MLIR/native artifact (plain `arith.addi`, no
`nsw`/`nuw`), **and** compile-time constant folding. Const-folding is **exact-or-skip** —
a constant subtree is folded only when the result is representable; on overflow the
expression is left unfolded so the runtime wraps it identically. It never emits a wrapped
*or* saturated constant, so a const-position expression and the identical runtime-position
expression always produce the same bytes.

The narrow-integer call ABI (`i32`/`u32` across call boundaries) and struct
narrow-field ABI are sound. Gated by the keystone and `cross_substrate` suites.

---

## 2. Floating-point semantics

MIND follows **IEEE 754** and pins every edge case. **Scalar** `f64`/`f32`
arithmetic now compiles and runs on the **strict deterministic path** —
`arith.mulf`/`arith.addf` with no `fmuladd`-contraction, no `fastmath` flag, and
no reassociation, in fixed source order — and is **run-to-run bit-identical** (a
loop-carried `f64` integrator such as a Lorenz–Euler step reproduces a reference
bit-for-bit). Because scalar `+ − × ÷ √` are correctly-rounded IEEE-754
operations, cross-ISA bit-identity follows on any conforming FPU (x86-SSE2 ==
ARM-NEON), and is now verified on real ARM64 (NEON) hardware (2026-07-05)
byte-identical to the x86_64 references. The **Q16.16
fixed-point** tier is fully deterministic and byte-identical across substrates
(x86 == ARM, CPU measured) today. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026). The IEEE edge-case rules below pin the remaining special
values.

| Case | Rule | Status |
|------|------|--------|
| `1.0 / 0.0` | `+Inf` (IEEE) | 📋 |
| `-1.0 / 0.0` | `-Inf` (IEEE) | 📋 |
| `0.0 / 0.0` | `NaN` (IEEE) | 📋 |
| `sqrt(-1.0)` | `NaN` (IEEE); `strict_domain` → defined domain error | 📋 |
| `pow(0.0, 0.0)` | `1.0` — IEEE `pow`: `x^0 == 1` for **all** `x` (including `0` and `NaN`) | 📋 |
| `powr(0.0, 0.0)` | `NaN` — IEEE `powr` (= `exp(0·log 0)`), the strict real-power form | 📋 |
| `limit_form(0^0)` | indeterminate — symbolic/calculus context, not a number | 📋 |
| NaN comparisons | all comparisons `false` except `!=`; `min`/`max`/`sort` use a defined total order (NaN sorts last) so results are deterministic ([scalar `min`/`max`](number-functions.md)) | 📋 |
| Rounding | round-to-nearest-even (IEEE default), fixed | 📋 |
| Scalar `f64`/`f32` arithmetic (`+ − × ÷`, fixed source order, no FMA-contraction) | strict path — run-to-run bit-identical; **CI-gated** bit-identical across x86 (`avx2`) and ARM64 (`neon`) on real hardware (the `cross_substrate_identity` gate). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026). A single `f64` workload was additionally verified bit-identical against an NVIDIA GPU (CUDA, `sm_86`) under the no-FMA-contraction contract (`-ffp-contract=off` ≡ `--fmad=false`) — a one-off demonstration, **not** CI-gated; general GPU float determinism is roadmap. | ✅ CPU (x86+ARM); GPU one-off/roadmap |
| Vector `f32` BLAS reductions (`dot` / `L1` / `matmul`, the `*_v` kernels) | strict tier — FMA unfused to separate `mulf`+`addf`, horizontal sum a pinned fixed-order fold, so bit-exact (no `vector.fma` / `vector.reduction <add>`); run-to-run bit-identical, verified `objdump`-clean (0 fused FMA) on x86 | ✅ `dot`, `matmul` (x86 == ARM, `cross_substrate` canaries); `L1` has no canary |
| Tensor `sum` and `mean` in `f32` and `f64` | one order, the one of the language ("Order of a sum"): blocks of 4096 elements, 8 lanes in a block, a fixed tree over the blocks; compared with a reference bit for bit on x86 and ARM64 (`tests/order_of_sum.rs`) | ✅ CPU |
| Sums on a GPU | reductions in a fixed tree | 📋 |
| Transcendentals (`sin`, `exp`, …) | the builtins call the host libm, and evidence labels them relaxed; a vendored correctly-rounded libm is planned. `std.detmath` gives `exp`, `log`, `pow`, `sin` and `cos` from strict scalar operations alone | 📋 builtins, ✅ `std.detmath` |
| Q16.16 fixed-point | fully deterministic, byte-identical x86 == ARM (CPU measured); GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026) | ✅ |

### `0^0` — worked example

`0^0` is the canonical "vague" case. MIND removes the vagueness by choosing the
function, not the mood:

```mind
pow(0, 0)        // 1     — integer / exact arithmetic, deterministic
pow(0.0, 0.0)    // 1.0   — IEEE pow, deterministic (x^0 == 1 for all x)
powr(0.0, 0.0)   // NaN   — IEEE powr (real power), deterministic
limit_form(0^0)  //        indeterminate — symbolic/calculus, not a runtime number
```

`pow(0,0) = 1` matches the empty-product convention and every mainstream language,
and keeps polynomial / tensor `x^0` well-behaved. `powr` is the honestly-NaN real
power. Both are deterministic — you pick which one. Mathematically honest **and**
never an accident.

---

## 3. Backend must not change meaning

Two execution tiers; the contract is **bit-identity**, never "within tolerance"
(tolerance-equal is a correctness-testing notion, not a determinism guarantee).

- **Strict tier (default).** Integer and Q16.16 results are byte-identical across
  substrates (x86 == ARM, CPU measured; GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)), gated by the `cross_substrate` suite (17 gates /
  21 `#[test]` fns). ✅ **Scalar** `f64`/`f32` arithmetic runs on the strict path
  today — fixed source order, no FMA-contraction, no reassociation — and is
  run-to-run bit-identical. The `cross_substrate` suite enforces x86(avx2) ==
  ARM(neon) for the **integer/Q16.16** canaries by construction; the strict
  *scalar-float* legs are now committed on **both** avx2 and neon (real aarch64
  silicon, byte-identical across four independent runs), and `pin_strict_fp` is
  fail-closed — a substrate with no committed strict-FP hash can no longer green
  the gate. Strict-f32 x86==ARM byte-identity is therefore suite-gated and proven
  by execution, not argued. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026). Separately, and
  **outside** the `cross_substrate` suite (which has no GPU arm), the same `f64`
  Lorenz–Euler integrator has been verified by hand to produce results identical
  to the last bit on an x86 CPU and on an NVIDIA GPU (CUDA, `sm_86`), because the
  same no-FMA-contraction contract
  (`-ffp-contract=off` on the CPU, `--fmad=false` on the GPU) forbids the fused
  multiply-add the hardware would otherwise apply — with FMA fusion left on, the
  chaotic trajectory diverges, worse the longer it runs. Because scalar
  `+ − × ÷ √` are correctly-rounded IEEE-754 operations, the same holds on any
  conforming FPU — now also verified on real ARM64 (NEON) hardware (2026-07-05),
  where all 12 `cross_substrate` canaries reproduced the x86_64 references
  byte-for-byte. ✅ The **f32 vector BLAS reductions** — the `dot` / `L1` / `matmul`
  `*_v` kernels — are now on the **strict tier** too: their per-lane FMA is
  unfused to separate `mulf`+`addf` and the horizontal sum is a pinned
  fixed-order fold, so they emit no `vector.fma` / `vector.reduction <add>` and
  are bit-exact (run-to-run bit-identical, `objdump`-verified free of fused FMA
  on x86; the `dot` and `matmul` canaries match on x86 and ARM64, `L1` has none). ✅ What is **not yet** bit-identical:
  sums on a GPU, and the **transcendental** builtins (`sin`/`exp`/…), which await
  a vendored correctly-rounded libm (`std.detmath` has strict forms). 📋 Tensor
  `sum` and `mean` in `f32` and `f64` add in the one order of the language. ✅
- **Fast tier (opt-in).** Explicitly labelled non-deterministic; results may differ
  by substrate. You opt **into** it — you never get it by accident.

GPU and accelerator execution (CUDA, Metal, ROCm, WebGPU) ships in the commercial
MIND runtime; bit-identical determinism across those substrates is on the roadmap.
The open-source `mindc` in this repo emits for the CPU.

---

## 4. Parallel execution must not randomise results

For floating-point, `(a + b) + c != a + (b + c)`. A parallel runtime that reorders
a reduction can change the result. MIND's rule:

- **Strict is the default.** Reductions use a defined reduction order (or a stable
  kernel) and are reproducible regardless of thread/lane count.
- **Fast is opt-in and labelled non-deterministic.**

```mind
sum(x)                 // strict: defined reduction order, reproducible
sum(x, mode = "fast")  // explicitly non-deterministic
```

Fixed-reduction-order kernels are the active work (Phase 13.6). 📋

---

## 5. Compiler optimizations cannot change observable behaviour

MIND separates two math modes:

- **`strict_math` (default).** The compiler may not rewrite floating-point in ways
  that change the observable result: **no** `x * 0 → 0` (because `NaN * 0 = NaN`,
  `Inf * 0 = NaN`), **no** reassociation, **no** FMA-contraction. NaN, Inf, and
  rounding are preserved exactly.
- **`fast_math` (opt-in).** Permits those rewrites; the spec labels the result
  non-deterministic.

The native-ELF backend emits an image that is a **pure function of the sources and the compiler** — there
is no external toolchain whose `-ffast-math` can leak in. ✅ The scalar float path
already realises `strict_math` end-to-end: `arith.mulf`/`arith.addf` lower with
**no `fmuladd`-contraction and no `fastmath` flag**, so a loop-carried `f64`
computation is bit-identical run-to-run. ✅ The full `strict_math` / `fast_math`
opt-in surface (the `fast`-tier toggle) is being finalised. 📋

### `#[collapse]` — an optimization that *proves* it preserves behaviour ✅

The sharpest form of "an optimization cannot change observable behaviour" is one
that carries its own proof. A `#[collapse]` annotation on a counted `for` loop
replaces the whole loop with its exact closed form *at compile time* — O(n) becomes
O(1) — and the result is **bit-identical to running the loop** (RFC 0024). It is a
**prove-or-fail** contract: a loop without a closed form is a compile error
(`E2201`–`E2215`), **never** a silent constant. Where the source does not show if the closed
form has the value of the loop (RFC 0024, §5.3), the loop runs as written and `mindc check`
gives a warning with the code.

- **`acc = acc + (A*i + B)`** → the ring-exact Gauss sum in `Z/2^64` (S1). ✅
- **`acc = acc * R`** → `acc * Rⁿ` via a fixed 64-step square-and-multiply (S2). ✅
- **`x = f(x)`** → the bit-exact fixed point of a Q16.16 contraction, e.g. `x = cos(x)`
  folds to the Dottie constant `0x0000BD35`; the fold evaluates the program's **own**
  function bodies, so `collapse == loop` holds by construction — a program that
  redefines the map differently is rejected, not miscompiled (S3). ✅

Because every collapse is exact integer / Q16.16 arithmetic (no float reassociation),
the folded constant is byte-identical across x86, ARM, and `mic@3` — it moves no
cross-substrate canary and is a no-op on the keystone self-host hash. No float
compiler can do this: it requires a determinism contract on the arithmetic itself. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

---

## 6. Randomness must be explicit

There is no implicit `rand()` reading hidden global state. Randomness is always
seeded and explicit:

```mind
let rng = Random(seed = 42)
let x   = rng.normal(shape = [1024])   // same seed ⇒ same tensor, every run
```

The generator is **counter-based** (Philox / Threefry), keyed by
`(seed, element_index)`. Because each element's draw is a stateless function of its
index, parallel generation is reproducible regardless of execution order, and the
result is identical across substrates. This is the basis of MIND's
reproducible-across-hardware `randn` (Phase 11 deterministic intrinsic). 📋

### Determinism is enforced; non-determinism never leaks untraced

MIND programs are **deterministic by default** — but as a systems language MIND
can compile *anything*, including a genuinely non-deterministic operation (an
unseeded PRNG draw `random` / `rand_uniform`, or a wall-clock / stdin read `now` /
`read_line`). Such a program is not silently accepted, nor silently rejected;
non-determinism is a **traced, attested opt-in** across three layers:

1. **Build gate.** Producing a runnable (`--emit-obj` / `--emit-shared`) or
   attested (`--emit-evidence`) artifact from a program that calls such a builtin
   is **rejected fail-loud**, naming the offender and pointing at the seeded
   `Random(seed = 42)` API — *unless* you pass `--allow-nondeterministic`. Hidden
   non-determinism cannot slip into a shipped artifact by accident.
2. **Honest attestation.** With `--allow-nondeterministic` the program compiles,
   and its `evidence_chain.determinism` field — *derived from the IR* — declares
   `nondeterministic`. So does a module that reads a file or a descriptor, links C code
   or a library, shows a memory address or uses raw memory at a place that is not decided
   ("Memory addresses" and "Raw memory" below). Seeded `randn(shape, seed)` takes nothing
   from the word. The flag authorises the *build*, never the *label*.
   For the entry of a `Mind.toml` project, the program includes the project
   modules the entry calls: the build follows those calls, transitively and
   function by function, and classifies each body it reaches the same way, so
   a world read in a sibling module is refused (naming the project function
   that makes it) and labels the artifact `nondeterministic`. A sibling that
   does not lower, or whose export has no body, is refused the same way.
   `std.dns` and `std.entropy` count only when the call's qualifier resolves
   to that module, in any spelling (`dns.f`, `std.dns.f`, `std::dns::f` or an
   alias); a user function of the same bare name stays deterministic.
3. **Verify re-derivation (forgery-detected, fail-closed).** The `determinism` field lives in the
   MAP epilogue, outside the `trace_hash` anchor, so on an unsigned artifact it
   would be forgeable. `mindc verify` therefore **re-derives** the mode from the
   hashed body (exactly as it re-derives `fp_mode`), reports that authoritative
   value, and **fails closed** if the stored field disagrees — a forged
   `deterministic` label cannot pass. One disagreement is not a forgery: when the
   body calls a function it does not hold (a project or std function called by
   name), it cannot show that function's determinism, so a stored
   `nondeterministic` label stands and is reported. A stored `deterministic` that
   the body contradicts, and any label a self-contained body contradicts, are
   refused as tampered (for a memory address alone, as not proven; a file without
   `evidence_chain.origins` is not refused for that alone, see "Memory addresses"). When the hashed body does not itself show the world
   read (a sibling call, or a qualified `std.dns` / `std.entropy` call, which
   lowers to the bare name), the evidence body carries a witness call the
   verifier re-derives, so rewriting only the label cannot make
   `--require-deterministic` pass.
   `mindc verify --require-deterministic` fails closed for a
   consumer that requires reproducibility.
4. **Code outside of the body is named.** The artifact holds the bodies of the entry
   and only the names of the std and project functions that it calls. The key
   `evidence_chain.origins` names each of them with its origin, and `mindc verify`
   prints the word `deterministic` alone only when it judged all of them itself. The
   stored label is the statement of the producer, who followed each body of the project and
   of std that a call reaches: a program that calls a clean function of another project
   module keeps `deterministic`, and `mindc verify` adds `not proven, outside` to it. A
   program that links C files (`native_sources`) or a library (`bind`), or that calls a
   function which was not followed to one body, is labelled `nondeterministic`. A build
   links each source of the project, imported or not: a function there with the name of a
   runtime or std function takes its place, so the word is lost and the key names it
   ([RFC 0017 §4.10](rfcs/0017-mindc-verify.md)).

**Memory addresses.** The place where the allocator puts a block is not the same in
two runs, so a program that shows an address is `nondeterministic`. The rule
changes the label only: the build needs no flag, and the program, the mic@3 body
and the `trace_hash` stay as they are. The same function gives the label at
emission and in `mindc verify`.

* *Where an address comes from:* the result of `__mind_alloc` and of every other
  allocation, and the handle of a string, array, struct, `Vec`, `Map` or closure
  read as an integer. Also `__mind_argv(i)`, and the second parameter of
  `main`: what is loaded from there has no proven index and comes from outside.
* *What shows it:* `print` and written bytes, the exit status, the size, count or
  index of an operation, and a branch or a loop that depends on it. A comparison of two
  addresses that decides a branch shows them. A test whether an address is 0 (`==`, `!=`) does
  not; an order test against 0 does, as it can read the sign bit of a part of the address.
* *What does not:* an address that is only used to load and store.
* *Without `main`:* each function of the file counts as an entry, also one without `pub`, since the
  stored body does not say which one is `pub`: the result of each is shown.

The rule reads the entry together with the bodies of the project and of `std` that it
reaches, as one completed module, at emission and in `mindc verify`. It has one memory for
that module and follows each value from record to record. What it cannot decide is not
`deterministic`. So a program can carry `nondeterministic` although all of its runs agree:
it prints a number that it loaded from a block that lies beside an address in memory, or it
adds an element to a `Vec`, where a branch reads the capacity from such a block. A program
that uses `vec_push`, `sha256`, the growing functions of `std.map` and `std.string`, or a file handle
of `std.io` carries `nondeterministic` for this reason today.

**Four answers.** An address that the completed module shows: `nondeterministic`, with
the reason `address`, the place and the function. Only a function that the artifact does not
hold stands between the program and the word: `not proven, outside: NAME`, with the name of
that function (JSON: `not_proven`). Only raw memory does (see below): `not proven, reads or
writes memory at a place that is not decided` (JSON: `not_proven`, without `outside`). None
of the three: `deterministic`. When several hold, the first of them is given.
`--require-deterministic` refuses all three, except when each such function is one of the project:
the emitter followed it and wrote its origin (`project:MODULE`), so the file passes with a note
that names each function and says that this is the word of the producer. The emitter has
two words for the stored label, so it writes `nondeterministic` for each of them.
A project module that calls a function of the entry is not followed, so such a program is
labelled `nondeterministic`.

`mindc verify` says `it can show a memory address, in function NAME` for such an artifact.
When another rule of the label counts a call too, the text names that rule. In a file that
holds `evidence_chain.origins`, a stored label `deterministic` that this rule alone
contradicts is refused (exit 1) with
``the label `deterministic` is not proven: the body can show a memory address (reason: address), in function NAME``,
and every other contradiction with `determinism label TAMPERED`.

**A file of an earlier release.** A file without `evidence_chain.origins` was made without
this rule, or its body calls nothing outside of it and links nothing. A stored
`deterministic` that this rule alone contradicts is then not called wrong: `mindc verify`
answers `not proven` with the reason `address` and the function, prints a note and keeps exit
status 0. The JSON report has `"determinism":"not_proven"` and
`"determinism_reason":"address"`. `--require-deterministic` refuses the file. This
`mindc` writes `nondeterministic` for such a body, so only a label that was changed after
emission reaches this answer in a new file; a signature covers the label.

**Raw memory.** What a program reads behind a block, in a block that was given back, or at
a number that is no block depends on the allocator and on the back end. So the word
`deterministic` needs that every read and write of raw memory goes to a place that is
decided. The rule reads the completed module once, in the order of the artifact, and changes
the label only. It keeps what it knows of a value inside of one function:

* *A block:* the result of `__mind_alloc` or `__mind_alloc_checked` with a constant size, or
  a product of constants, from 1 to 2^30 - 1 bytes. New memory is 0.
* *A decided place:* a load or a store at a block, or at a block plus a constant, inside of
  it and at a multiple of its own width. A cell of 8 bytes is written as a whole or in parts,
  not both, and in parts only below byte 504. A field of a struct, of an enum or of an
  `Option` that the same function made is such a place. The rows of 32 bytes
  (`__mind_vpaddd_i32x8` and its neighbours without `ymm` in the name, `__mind_vmovdqu_i32x8`)
  take a decided place for each address, at a multiple of 32; they write at the first one, in
  parts, and give it back.
* *A text literal:* its record can be read, and `print` of it is decided.
* *A field read of std:* a function of std with one parameter whose body only loads one word
  of it, at a constant 0, 8 or 16, and gives that word back (`string_len`, `vec_len`,
  `map_len` and their neighbours) is judged at each call as that load. So
  `string_len("hello")` is decided, and the same call with a record that the calling
  function did not make is not. The body decides this, not the name: a body of another form is
  read like any other body.
* *An element access:* its base is an array. A number, a text literal or a block of raw memory
  as the base is not decided.
* *Not decided:* every other address, also a parameter, a loaded value, a value that a branch
  or a loop chose, and a block plus a variable; `__mind_free`, `__mind_realloc`,
  `__mind_calloc` and the other makers of memory; an allocation in a `region`; the vector
  loads and stores; and each other intrinsic that reads or writes through an address.
* An element of an `array<T>` or `[T; n]` is no raw memory: its index is checked.
* Memory that is handed to a function is not followed, but for a field read of std.

So a program can lose the word although all of its runs agree: a struct or a `String` that is
passed to a function (but for a field read of std), a `Vec` that a function of std made, and
a buffer that a loop fills are not decided today.
`mindc verify` says `labelled so because it reads or writes memory at a place that is not
decided` for such an artifact.

**Limits of the machine.** The word says nothing of a run that a limit of the machine ends,
for example a memory limit. A body with a witness call has another `trace_hash` than the
file that `--emit-mic3` writes for the same program.

**Scope of the classifier — what "such a builtin" means.** The set is not a prose
list that can drift away from the compiler. Every `__mind_*` primitive carries its
determinism class on the same registry row as its name and i64 arity
(`src/intrinsics.rs`), so adding a primitive without classifying it is a compile
error; one classifier serves both the build gate and the `#[deterministic]`
call-graph check, so the two layers cannot disagree; and a test fails until every
intrinsic the C runtime exports is explicitly classified, so a newly added clock
or entropy primitive cannot be admitted as deterministic by omission.

**The label is stricter than the build gate.** Some calls label the evidence
`nondeterministic` and leave the build alone, because the artifact cannot vouch
for their result:

* **Code from outside.** A name counts as pure only when the call reaches the code
  of the compiler or of its runtime. An `extern "C"` declaration names code of the
  program, with or without a `bind` clause, whatever the function is called. A registered
  `__mind_*` name that neither the compiler nor its runtime supplies is code from
  outside too.
* **Reads of files and descriptors.** `__mind_read` with any descriptor, and
  `__mind_open`, `__mind_nerve_rt_read_file` and `__mind_nerve_rt_file_size`: the
  bytes, and whether the file exists, are not in the artifact. Hashing declared
  file inputs into the evidence chain as input links (RFC 0016 §4) could admit
  them later.
* **A std function is judged by its body**, at emission: `fs.read_file_native`,
  `io.read_stdin_bytes`, `cli.args_from_os` and each caller of them read the world;
  `Vec`, `String`, `sha256` and `print` do not. A push to a `Vec`, a `Map`, the growth
  of a `String` and `sha256` still lose the word by the rule for memory addresses, because
  they keep addresses beside their counts, and by the rule for raw memory, as each std
  function that loads through its parameter does, but for a field read. `mindc verify` judges each body again from
  the std of its own release.
* **A call that can not be followed.** A method of an imported type, a name that no
  module supplies and a std module that does not lower alone (`std.time`) are code from
  outside.
* **The result of a write.** `__mind_write`, `print_bytes`, `io.eprint_bytes` and
  `io.file_write` give the number of bytes that were taken, or an error. A program
  that reads this result (a condition, an operand, an argument, a returned value)
  can differ between two runs. A write whose result nothing reads keeps the label.
* **The argument vector.** `__mind_argv(i)` counts only with an index that the
  module proves to be inside of the vector, whatever the back end checks at run
  time. Only the constant index `0` is proven. `__mind_argc()` is a declared input.

`mindc <entry> --emit-evidence` writes no artifact when the entry calls a method
or a function of an imported module and defines a function with the same lowered
name (`{lowercase type}_{method}` for a method): the body would hold the entry's
own function at that call and no trace of the other one. Rename one of the two.

The raw-memory intrinsics (`__mind_load_i*` / `__mind_store_i*`) are no taint by their
name: the place that they read or write decides ("Raw memory" above).

The result: non-determinism is always **opt-in and labelled, never by accident**,
and the attestation cannot lie about any channel the classifier covers — with that
coverage machine-checked rather than asserted. ✅

---

## Summary

> MIND does not depend on undefined behaviour, backend quirks, hidden randomness,
> race conditions, or accidental execution order. Every questionable case is either
> precisely **defined**, explicitly **rejected**, or explicitly **marked
> non-deterministic** — and the result is **verifiable** through the artifact's
> `trace_hash`.
