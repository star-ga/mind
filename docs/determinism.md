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
evidence_chain, hence no `trace_hash` attesting the mode) — it never silently
passes. ✅

---

## 1. Integer semantics — ✅ shipped (v0.10.0)

Integer arithmetic is fully deterministic and byte-identical across substrates.

| Case | Rule |
|------|------|
| `x / 0`, `x % 0` | deterministic trap: the process exits with status 79 and writes nothing more ([`docs/errors.md`](errors.md#integer-division-trap)) |
| `INT_MIN / -1`, `INT_MIN % -1` (`i64`) | `INT_MIN` and `0` in a native build; the MLIR build, `mindc test` and `mind eval` still stop with the trap, exit status 79 (open defect); narrow `i8`/`i16`/`i32` `MIN / -1` gives `MIN` (remainder `0`) |
| unsigned division | unsigned result, trap only on a zero divisor, for `u8`/`u16`/`u32` on both backends and for `u64` locals, parameters and returns on MLIR; the native backend refuses `u64`/`usize` division, and MLIR still divides a `u64` const item or struct field as signed (open defect, see [`docs/errors.md`](errors.md#integer-division-trap)) |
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
| NaN comparisons | all comparisons `false` except `!=`; `min`/`max`/`sort` use a defined total order (NaN sorts last) so results are deterministic | 📋 |
| Rounding | round-to-nearest-even (IEEE default), fixed | 📋 |
| Scalar `f64`/`f32` arithmetic (`+ − × ÷`, fixed source order, no FMA-contraction) | strict path — run-to-run bit-identical; **CI-gated** bit-identical across x86 (`avx2`) and ARM64 (`neon`) on real hardware (the `cross_substrate_identity` gate). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026). A single `f64` workload was additionally verified bit-identical against an NVIDIA GPU (CUDA, `sm_86`) under the no-FMA-contraction contract (`-ffp-contract=off` ≡ `--fmad=false`) — a one-off demonstration, **not** CI-gated; general GPU float determinism is roadmap. | ✅ CPU (x86+ARM); GPU one-off/roadmap |
| Vector `f32` BLAS reductions (`dot` / `L1` / `matmul`, the `*_v` kernels) | strict tier — FMA unfused to separate `mulf`+`addf`, horizontal sum a pinned fixed-order fold, so bit-exact (no `vector.fma` / `vector.reduction <add>`); run-to-run bit-identical, verified `objdump`-clean (0 fused FMA) on x86 | ✅ (x86; ARM re-verify pending) |
| Other vector `f32`/`f64` reductions (tensor `sum`, GPU, `f64`) | ordered reduction trees / superaccumulators — still a documented ~1e-4 relative tolerance, not yet bit-identity | 📋 |
| Transcendentals (`sin`, `exp`, …) | vendored correctly-rounded libm (not host libm) | 📋 |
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
  on x86; ARM re-verification pending). ✅ What is **not yet** bit-identical:
  broader vector reductions (tensor `sum`, `f64`, GPU) still carry a documented
  ~1e-4 relative tolerance pending canonical reduction trees / superaccumulators,
  and **transcendentals** (`sin`/`exp`/…) await a vendored correctly-rounded
  libm. 📋
- **Fast tier (opt-in).** Explicitly labelled non-deterministic; results may differ
  by substrate. You opt **into** it — you never get it by accident.

GPU and accelerator execution (CUDA, Metal, ROCm, WebGPU) ships in the commercial
`mind-runtime`; bit-identical determinism across those substrates is on the roadmap.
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

The native-ELF backend emits an image that is a **pure function of the IR** — there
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
**prove-or-fail** contract: a loop the compiler cannot prove collapsible is a
compile error (`E2201`–`E2215`), **never** a silent constant.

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
   `nondeterministic`. Every other module (including seeded `randn(shape, seed)`)
   declares `deterministic`. The flag authorises the *build*, never the *label*.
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
   refused as tampered. When the hashed body does not itself show the world
   read (a sibling call, or a qualified `std.dns` / `std.entropy` call, which
   lowers to the bare name), the evidence body carries a witness call the
   verifier re-derives, so rewriting only the label cannot make
   `--require-deterministic` pass.
   `mindc verify --require-deterministic` fails closed for a
   consumer that requires reproducibility.

**Scope of the classifier — what "such a builtin" means.** The set is not a prose
list that can drift away from the compiler. Every `__mind_*` primitive carries its
determinism class on the same registry row as its name and i64 arity
(`src/intrinsics.rs`), so adding a primitive without classifying it is a compile
error; one classifier serves both the build gate and the `#[deterministic]`
call-graph check, so the two layers cannot disagree; and a test fails until every
intrinsic the C runtime exports is explicitly classified, so a newly added clock
or entropy primitive cannot be admitted as deterministic by omission. Two
non-taints are deliberate, argued in that file, and stated here rather than left
for a reader to discover:

* the raw-memory intrinsics (`__mind_load_i*` / `__mind_store_i*`), which the
  compiler only ever generates against an `__mind_alloc` arena base; and
* **file reads by path or fd**, whose content is treated as a *declared program
  input* — so a program that reads a file whose bytes change between runs is still
  attested `deterministic` today. Closing that gap means hashing declared file
  inputs into the evidence chain as input links (RFC 0016 §4).

Tainting either would attest every std-surface program — mindc's own self-hosted
build included — as `nondeterministic`, which tells a consumer nothing:
over-tainting is as dishonest as under-tainting.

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
