# Roadmap

This roadmap outlines upcoming milestones for the MIND language, runtime, and tooling.

## Status of items that older entries leave open (2026-12-24)

- ✅ **Native lane, `native-lane-v1` subset** – shipped since 0.10.3, x86-64 Linux
  only; a program outside the subset is refused with no artifact
  (`tests/native_bridge_refusals.rs`).
- ✅ **Native dynamic ELF output** – programs with `extern "C"` calls into a
  closed libc table (`tests/native_lane_extern_fixed.rs`), x86-64 Linux.
- ✅ **Loop-invariant code motion on the syntax tree, in pure MIND** – on the
  native path, selected by the source line `// mind: native_opt = full`
  (`tests/directive_lines.rs`), x86-64 Linux.
- ✅ **`mic@2.1` / MIC-B v2 legacy dataflow IR** – shipped, kept for
  back-compatibility; its rename to `mind-model@2` is still open.
- ✅ **One order for every float sum** – the f32 kernels of `std.blas` and tensor
  `sum` and `mean` (`tests/order_of_sum.rs`), on x86 and ARM64. GPU sums are open.
- ✅ **Exact integers and fractions** – `std.bignum`, `std.bignum_text` and
  `std.rational` (`tests/std_bignum/`). They need `--backend mlir`.
- ✅ **`std.blas`, the surface of [RFC 0006](rfcs/0006-mind-blas.md)** – dot, L1,
  matrix-vector and matrix products in Q16.16, `int16`, `int8` and `f32`
  (`tests/blas_smoke.rs`). It needs `--backend mlir`.
- **Native programs** – the measured count is the table of
  [`lang-conformance-status.md`](lang-conformance-status.md).

## Shipped (v0.10.3)

- ✅ **TLS 1.3 client and X.509 path validation in std** (v0.10.3) – `std.x509`
  validates a server chain (RSA PKCS#1 v1.5, RSA-PSS, ECDSA P-256/P-384; RFC 6125
  hostname matching; SHA-1 refused), and `std.tls13_client` is a bounded sans-IO
  TLS 1.3 client. Revocation is out of scope.
- ✅ **`std.entropy` and `std.dns`** (v0.10.3) – `entropy_fill` reads the kernel
  CSPRNG with getrandom(2); `dns_resolve` resolves host names with getaddrinfo(3);
  `tcp_connect_host` connects over TCP. All are classified as world reads.
- ✅ **PQC-hybrid evidence signing compiled in, signed (opt-in)** (v0.10.3) –
  ML-DSA-87 + SLH-DSA-SHAKE-256s, both legs required (non-degradable). Signing
  activates only through opt-in key-seed environment variables.
- ✅ **Results as mic@3 records** (v0.10.3) – `std.mic_record` / `std.mic_results`
  write and read results as canonical mic@3 artifacts with fixed limits.
- ✅ **Release build hardening** (v0.10.3) – `Cargo.lock` committed, `--locked`
  across workflows, `release_profile` job, and `check_release_gating.py` assertions.

## Shipped (v0.10.0)

- ✅ **Enum tagged-union payloads construct, match, and RUN** (v0.10.0) – an
  enum with a payload variant is a uniform `[tag, …fields]` heap record;
  `match` reads the tag and binds each field positionally. Single- and
  multi-field **i64** payloads (`Tri::T(a, b, c)`) and **f64** payloads
  (`Option<f64>`, `Result<f64>`, mixed `(i64, f64)`) all lower to running code,
  verified end-to-end (`.so` + dlopen). f64 fields round-trip through the i64
  slot as raw bits (`arith.bitcast`), bit-exactly. The boxed layout fixed an
  Option/Result-shaped-enum **segfault** (fieldless and payload variants now
  share one layout). Unsupported shapes (non-i64/f64 fields, nested sub-patterns)
  fail **loud** on the emit path — never a silent miscompile. Keystone 7/7 +
  cross-substrate 8/8 stay byte-identical throughout.
- ✅ **Integer-determinism cluster** (v0.10.0) – `INT_MIN / -1`, division by
  zero (v0.10.0 defined `x / 0 = 0`; superseded by the deterministic division
  trap, exit status 79, see docs/errors.md), oversized shifts, and condition truthiness (`if c` tests
  non-zero, not the low bit) all lower deterministically; the narrow-int call
  ABI (i32/u32 across call boundaries) and struct narrow-field ABI are sound.
- ✅ **Tensor operations tier 1: in-function + return** (v0.10.0) – dense tensor
  literals (`[1.0, 2.0, 3.0]`), elementwise ops, and tensor-returning functions
  now compile to ELF via the bufferization preset (commits 9f807bd, cb43c90).
  **Scope note:** inter-function tensor-arg calls and deterministic intrinsics
  (`zeros`, `ones`, `matmul`, `softmax`, `randn`, `transpose`) follow in Phase 11.
  f32 tensor results are reproducible within a single substrate (x86 or ARM);
  int/Q16 results are byte-identical across substrates (cross_substrate gate 12/12).
- ✅ **Native-ELF self-host fixed-point closed** (v0.10.0) – the pure-MIND
  front-end now emits the NATIVE x86-64/ELF of the entire seeded module (21 stdlib
  modules + main.mind, 1 055 777 B) byte-identically against the Rust reference —
  all three self-host gates pass: mic@1 IR-text bootstrap fixed point, mic@3
  canonical-binary-IR flip, and the native-ELF fixed point. This is the core of
  Rust-independence.
- ✅ **Self-computed PT\_NOTE trace-hash + `src/native` deleted** (2026-07-01) –
  the pure-MIND front-end self-computes the `ir_trace_hash` PT\_NOTE byte-identically
  at full main.mind scale (~1.5 MB combined stdlib+main.mind source), zero Rust
  oracle bytes fed anywhere in the loop (the no-feed rung in
  `self_host_native_elf_smoke.py`). This closed the last oracle tie in the
  native-ELF self-host (#17), which made the Rust `src/native` backend (2441
  lines) fully redundant — deleted (Phase 1.4 / #15), after freezing its current
  output as permanent test fixtures
  (`examples/mindc_mind/testdata/native_elf_oracle/`). The native-ELF back end
  is now Rust-free: the pure-MIND compiler emits the ELF, and the Rust
  `src/native` backend is gone. The front end is not yet Rust-free: every
  command that reads MIND source parses it in the Rust host, and the type check
  and the admission step of a native build run there as well. See
  [`INDEPENDENCE_ROADMAP.md`](INDEPENDENCE_ROADMAP.md) for the measured state.
- ✅ **Scalar IEEE-754 float64 on the strict deterministic path** (2026-07-02) –
  scalar `f64` (and `f32`) arithmetic now compiles and runs through
  `arith.mulf` / `arith.addf` with **no `fmuladd`-contraction, no `fastmath`
  flag, and no reassociation**, in fixed source order. A loop-carried `f64`
  computation — an `f64` Lorenz–Euler integrator — runs **bit-exact against a
  reference** and is **run-to-run bit-identical**. Because scalar `+ − × ÷ √`
  are correctly-rounded IEEE-754 operations (identical on x86-SSE2 and
  ARM-NEON), cross-ISA bit-identity follows on any conforming FPU; this is now
  verified byte-identical on real ARM64 (NEON) hardware (2026-07-05), where the
  `cross_substrate` gate's scalar-`f64` canaries reproduced the x86_64 references
  byte-for-byte. The vector-reduction, transcendental, and GPU float tiers remain on
  the roadmap (see Phase 11 / Phase 13.6).

## Shipped (v0.7.1)

- ✅ **Cross-substrate Q16.16 bit-identity** – identical Q16.16 source compiles
  to byte-identical artifacts across x86 and ARM (keystone gate). This is the
  proven wedge; no vendor toolchain offers it. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
- ✅ **Emitted evidence chain** – each artifact carries an embedded evidence
  chain, `trace_hash = SHA-256` of the canonical `mic@3` bytes. Cryptographic
  signing of the chain is **shipped opt-in** with the CLI production profile's
  exact ML-DSA-87 + SLH-DSA-SHAKE-256s hybrid pair (RFC 0016 Phase C — enable with key-seed
  environment variables); Ed25519 and the earlier Ed25519/ML-DSA-65 hybrid
  are retired from signing and trust verification. Artifacts remain unsigned
  and tamper-evident by default. Release archives remain unsigned until
  operational custody, signed manifests, and independent release replay are
  established; CI test keys do not sign releases.
- ✅ **Self-host fixed-point — canonical binary IR (`mic@3`)** – the pure-MIND
  `mindc` front-end reproduces the **canonical `mic@3` binary IR** of its own
  ~15k-line source **byte-for-byte** against the Rust reference
  (`selftest_mic3_module_nfn(main.mind) == mindc --emit-mic3 main.mind`). This
  goes beyond the earlier `mic@1` MLIR-text fixed-point: for this source, the
  pure-MIND front-end gives the same bytes as the Rust front-end at the
  canonical-binary-IR layer (the layer the evidence chain's `trace_hash` anchors
  on). The Rust front-end is not decorative on the native path: a native
  `mindc build` still parses, type-checks and admits every program in the Rust
  host before the pure-MIND compiler runs. CI-enforced by `mic3_flip_smoke.py`.
- ✅ **Autodiff Engine** – Reverse-mode AD for the Core v1 tensor ops, single-output `main` entry point; non-Core-v1 ops error rather than emit a silent zero gradient.
- ✅ **FFI Stabilization** – ABI frozen, C header generation.
- ✅ **Phase 10.5: Governance Logic** – enum, struct, if/else, while,
  const, bitwise/boolean ops, struct literals, enum-variant `::`
  access shipped in v0.2.5–v0.2.10.
- ✅ **Docs Migration** – Documentation published to `mindlang.dev/docs/*`.
- ✅ **Link-Check Automation** – CI enforces documentation link health.

## Roadmap

- ✅ **Rust-free native-ELF back end** (2026-07-01) – the native-ELF
  self-host fixed point is closed and the pure-MIND front-end self-computes its
  own `ir_trace_hash` PT\_NOTE byte-identically at full scale; the Rust
  `src/native` backend (Phase 15) has been deleted. The native-ELF pipeline is
  not yet fully Rust-independent: the Rust host still parses, type-checks and
  admits each program before the pure-MIND back end runs. See the README and
  [`INDEPENDENCE_ROADMAP.md`](INDEPENDENCE_ROADMAP.md) for what remains on the
  broader Rust-independence effort (MLIR/mindc itself is still Rust — this
  closes the native-ELF back-end track specifically).
- **PQC-hybrid evidence signing (opt-in)** – cryptographic signing of the
  already-emitted, tamper-evident evidence chain. The signer is compiled into
  the release builds of `mindc` (see v0.10.3 above). The lead scheme tag is
  `pqc-hybrid-ml-dsa-87-slh-dsa-256s`: ML-DSA-87 and SLH-DSA-SHAKE-256s, and
  both must verify. Signing is off by default: with no key seed in the
  environment, nothing is signed. The hybrid signs only when both of its key
  seeds (`MIND_EVIDENCE_MLDSA87_KEY`, `MIND_EVIDENCE_SLHDSA_KEY`) are set, and
  one of the two alone is refused. Open:
  release archives stay unsigned until operational key custody, signed
  manifests and independent release replay exist. A single-leg `ml-dsa-65` tag
  stays selectable and is not part of the production profile. The legacy tags
  `ed25519` and `hybrid-ed25519-ml-dsa-65` of old artifacts are only read and
  reported as retired; they are never signed or trusted.
- **GPU / accelerator backends** – the open-source `mindc` compiler in this repo
  emits for the **CPU**. GPU and accelerator execution across the broader
  chip-target set ships today in the commercial runtime, available to consumers under a commercial license. What is on
  the roadmap is **bit-identical determinism** across those substrates.
- **Deterministic distributed runtime** – the commercial runtime ships NCCL/Gloo
  collectives, RingAllReduce, and pipeline parallelism today; making them
  bit-identical by fixed reduction order is the active work (see Phase 13.6).
- **Deterministic multi-format columnar ingest** – JSON/CSV/NDJSON/TOON/TOML →
  `tensor<f64[4096]>` column tiles feeding the shipped pinned tensor-reduce
  fold (`emit_tensor_reduce_pinned`), byte-identical x86/ARM with the
  hash-anchored mic@3 trace; GPU rung behind the open-core `GPUBackend`
  contract. See Phase 11.5 +
  [`docs/rfcs/DRAFT-deterministic-format-frontend.md`](rfcs/DRAFT-deterministic-format-frontend.md). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
- **Deployment & Serving** – HTTP/gRPC inference, dynamic batching, metrics.
- **Package Manager** – PubGrub resolver, SLSA provenance, SBOM, sparse registry.

## In Progress

- 🚧 **Phase 11: Complete Tensor System** – inter-function tensor-arg calls
  (cross-function tensor ABI), deterministic intrinsics (`zeros`, `ones`,
  `matmul`, `softmax`, `randn`, `transpose`), and full cross-substrate bit-identity
  for int/Q16/f32 tensor results. The float-determinism tiers, stated explicitly:
  - **Scalar `f64`/`f32`** — ✅ done. Runs on the strict path, run-to-run
    bit-identical (fixed source order, no FMA-contraction, no reassociation);
    verified byte-identical across x86_64 (AVX2) + ARM64 (NEON) on real hardware
    by the `cross_substrate` gate. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
  - **Vector `f32`/`f64` reductions** — ✅ done on the CPU. The f32 kernels of
    `std.blas` and tensor `sum` and `mean` add in the one order of the language
    and are compared bit for bit on x86 and ARM64 (`tests/order_of_sum.rs`).
  - **Transcendentals** (`sin`, `exp`, …) — 🚧 roadmap → a vendored
    correctly-rounded libm (not host libm).
  - **GPU float** — 🚧 roadmap → fixed-tree / Ozaki-scheme reductions; Metal and
    WebGPU have no hardware `f64`.
- 🚧 **Phase 10.6: Surface Syntax & Library Output** – tuple types,
  references, generics, slices, fixed-size arrays, struct literals,
  indexed/field assignment, multi-line arithmetic, RFC 0002 C-ABI export
  (D1/D3/D5 shipped in 0.2.6–0.2.8; D2 codegen pending).
- 🚧 **Improved Diagnostics** – Structured error messages with fix-it hints.

## Planned

- **PGRO — Proof-Guided Recurrence Optimization (proposed, 2026-10-29)** –
  deterministic recursive-to-iterative lowering and proof-checked periodic
  recurrence collapse. Opt-in until semantic, byte-reproducibility and verifier
  gates pass; see the proposal below.

- **Deterministic mini-batch clustering (proposed, 2026-11-13)** – a
  k-means-family program whose centroids are bit-identical on every substrate:
  seeded start, fixed batch order, integer centroid sums. Ordered after the
  compiler-first work; see the proposal below.

- **Compact layout, scope allocation and checked claims (2026-12-01)** – Proposed entries in [`roadmap/2026-12-01-compact-layout.md`](roadmap/2026-12-01-compact-layout.md).
- **Record storage and layout selection (2026-12-27)** – Proposed entries RL-1 to RL-4 in [`roadmap/2026-12-01-compact-layout.md`](roadmap/2026-12-01-compact-layout.md).

- **Formal Verification** – Proof-carrying IR passes for safety-critical deployments.
  The first concrete instance is **RFC 0028 (Deterministic Field Calculus)**, below.
- **Ecosystem Integrations** – Official bindings for Python, Swift, and WebAssembly targets.
- **Package Registry** – Public `mindpkg` registry with curated models.
- **Pass-by-pass IR trace** – a debugging view for the native backend. Today
  `--emit-ir` shows only the final IR. A proposed `--trace-passes` flag would
  write the IR after each lowering stage, keep only the stages that change it,
  show each change as a before/after diff, and record a hash of each stage's
  output. Every stage is deterministic, so the trace is the same on every run;
  when two substrates disagree, the first stage whose hash differs is where to
  look. Text output first, which a browser viewer can read later. Off by
  default: a build without the flag stays byte-identical.
- **Identity coverage list** – ✅ landed. `docs/identity_coverage.toml` names
  each `std/` module and each `__mind_blas_*` kernel of the intrinsic registry
  exactly once: as covered, with the workload of `tests/cross_substrate_identity/`
  that pins it, or as not covered, with a one-line reason. The docs-claims check
  (`scripts/check_claims.py`) fails when an item is on neither side, is on both,
  is listed twice, is not in the tree, or names a workload that does not exist
  or does not pin it, so a new module or kernel cannot land unlisted. Its
  mutation proof is `tests/check_claims_gate_tests.py`. The list records
  coverage only. It is not a correctness proof. Open: the check does not yet
  re-derive the "no workload imports it" reasons from the workload sources.
- **Float corner-case fixtures** – the first slice of D-3 in the tracked items
  below. Today the cross-substrate gate pins three strict f32/f64 output
  fixtures, and RFC 0015 lists NaN payloads, subnormals and rounding modes as
  out of scope. A proposed set of cross-substrate byte-identity fixtures (CPU, GPU, TPU and NPU) would pin
  the subnormal boundaries (the smallest and largest subnormal, the smallest
  normal, and an operation that underflows from normal to subnormal), +0 and -0
  (for example `x - x` and `-0.0 + 0.0`), plus and minus infinity, and quiet-NaN
  payloads through `+ - * /` and copies. One order case is included: in f32,
  2^24, then one hundred adds of 1.0, then minus 2^24 gives 0, not 100,
  because each 1.0 is lost at that size. Fixed source order must give 0 on
  every substrate, and a reordered sum gives 100, so the fixture also catches
  reassociation. Each fixture gets its verdict (bit-exact, normalized or
  refused) in the `docs/determinism.md` §2 table. No code in `src/` reads or
  sets MXCSR or FPCR today. A native ELF starts with the Linux default
  (flush-to-zero off), but a MIND library called through the C ABI runs with
  the caller's state, and a host built with fast-math options can turn
  flush-to-zero on. So the item also adds: a written environment contract
  (strict f32/f64 results hold only with flush-to-zero and
  denormals-are-zero off and round-to-nearest-even); a test that runs the
  subnormal fixtures through the C ABI from a host with flush-to-zero on and
  shows that the output changes, so the fixtures can see this failure; and an
  opt-in entry check that reads the control register and refuses a different
  state. Off by default: a build without it stays byte-identical.

### PGRO — Proof-Guided Recurrence Optimization (proposed, 2026-10-29)

**Status:** design only; no native MIND recursion/parity optimizer is claimed to ship.
**Priority:** P1 research/implementation candidate under the C6 native optimizing
backend, ordered after the pure-MIND driver becomes the CLI and after canonical-type
metadata is populated; it is not on the compiler-completion critical path. This
extends [RFC 0024](rfcs/0024-loop-collapse.md), not a replacement for its existing
`#[collapse]` prove-or-fail contract. Established optimizing compilers already
eliminate accumulator tail recursion and report it through optimization remarks;
`mindc` does neither today.

**Canonical demonstration:** a pure unsigned recurrence
`f(0) = true; f(n) = !f(n-1)` has a two-state orbit and the closed form
`f(n) = (n & 1) == 0`. There are **two distinct transformations**:
eliminating self-recursive calls using an accumulator/loop, then proving that
the resulting recurrence is periodic and replacing the entire loop with an
O(1) bitwise expression. A loop-elimination remark by itself does not attest
the final closed form or the equivalence proof.

**Planned implementation slices (none marked complete):**

1. **PGRO-1 — Typed direct-recursion analysis.** Detect pure scalar
   self-recursion, canonical base cases and structurally decreasing arguments,
   with proven termination over the exact admitted integer domain. Check call
   edges, returns, effects, traps, overflow, ABI and observable stack semantics;
   reject unknown, mutually recursive, effectful or potentially nonterminating
   cases rather than assuming equivalence.
2. **PGRO-2 — Accumulator-recursion elimination.** Lower eligible
   post-recursive combinations (e.g. exact integer addition/multiplication,
   Boolean XOR/NOT) into a loop with a canonical accumulator. Require the
   actual algebraic identity and associativity **under MIND's defined type
   semantics**, and prove the base-case/exit mapping. No generic floating-point
   reassociation, unsafe changes to trap order, or unproven stack behavior.
3. **PGRO-3 — Bounded periodic-state collapse.** Prove a finite-state
   transition, its preperiod/period `k` and the exact iteration count; synthesize
   a constant-time modular/lookup closed form where admissible. Start with
   Boolean period-2 (`f(n)=!f(n-1)`), then bounded `k` with a strict
   proof/compile-time budget. Existing Q16.16 fixed-point `E2211` rejects
   cycles of period >=2: keep that diagnostic unchanged for the current
   `#[collapse]` fixed-point contract; opt-in periodic handling is a **new
   proof class**, never silently treating a cycle as a fixed point.
4. **PGRO-4 — Typed-IR proof witnesses.** Define a versioned, canonical
   `recurrence-collapse` receipt containing original and transformed IR
   commitments, the recurrence parameters, a termination/effect argument and
   the finite-state or accumulator invariant. Extend `mindc verify` to check
   the witness independently against both IR forms (not merely recompute the
   transformed constant). Do not claim proof validation unless the original
   IR and verifier-checkable witness are actually available; preserve the
   existing MAP-epilogue / `trace_hash` boundary and distinguish unsigned
   tamper-evidence from authenticated signing. The witness extends RFC 0024's
   shipped `evidence_chain.collapse.*` receipt, which `mindc verify` already
   re-derives. A new artifact MAP key needs an architecture decision first, stays
   outside the `trace_hash` preimage, and is written by both compiler engines in
   the same change.
5. **PGRO-5 — Canonical optimizer integration.** Put any `mic@3 -> mic@3`
   rewrite upstream of native emitter divergence, with fixed pass ordering,
   stable value numbering, a versioned pass schedule and canonical
   serialization. Respect populated canonical-type metadata: no bypass of
   existing typed-IR optimization guards. Keep the experimental feature OFF by
   default. Periodic collapse (PGRO-3) is opted into per loop by a source
   annotation that extends RFC 0024's `#[collapse]` (proposed, **not shipped**).
   The accumulator rewrite (PGRO-2) is one more pass in the pinned C6 schedule
   behind the existing default-OFF optimizer seam and is enabled only with that
   schedule; it adds no compiler flag or mode of its own.
6. **PGRO-6 — Independent validation and promotion.** Differential tests
   against the interpreter/unoptimized reference, exhaustive bounded-width
   state spaces, symbolic/inductive proofs for full-width inputs, negative
   cases (side effects, nontermination, exception/trap ordering, signed
   underflow, strict FP), verifier tamper tests, repeated-build hashes and
   x86_64/ARM64 real-hardware output parity. Measure generated instructions,
   runtime latency and compiler overhead versus pinned compiler baselines.
   Promote only after the complete qualified corpus and self-host/cross-target
   gates pass; unknown gate = HOLD, not PASS.

**Determinism constitution:** optimizing changes the compiled `mic@3` body,
binary and `trace_hash`, so **new optimized hashes are expected**. It must not
change any supported program's observable behavior, nor produce different
artifacts for identical source + toolchain + target + pass schedule.
The feature-OFF path must remain byte-identical to its prior baseline. Before
default enablement, explicitly re-baseline optimized-profile canaries and
reverify all frozen self-host and cross-substrate checks; do **not** silently
rewrite old canaries or present matching hashes from an unreachable pass as
proof. Strict FP, side effects, unproven termination and verifier uncertainty
are hard blockers. No release/performance claim until independently measured.

### Deterministic mini-batch clustering (proposed, 2026-11-13)

**Status:** design only; nothing ships and nothing is claimed.
**Order:** after the compiler-first work and the Rust-independence finish line.

Clustering code usually adds centroid sums in an order that changes with the
thread count, the reduction tree or the device, so two runs on the same data can
give slightly different centroids. This proposal is a `.mind` program (an
`examples/` entry first, a `std/` module only if a second consumer appears) that
trains centroids by mini-batch updates with every source of drift pinned:

- Q16.16 input vectors; per-centroid sums and counts in `i64`; one fixed rounding
  rule for the step that moves each centroid toward its batch mean.
- A seeded k-means++ start from SplitMix64 (64-bit seed, unsigned 64-bit
  outputs), written in the program, and a batch order fixed by the input order.
  No clock, no host RNG.
- Uniform draws below a bound `m`: take the next unsigned generator value `x`.
  Compute `t = (0 - m) mod m` in wrapping `u64` arithmetic, which equals
  `2^64 mod m`. If `x < t`, discard it and draw again. Otherwise the result is
  `x mod m`. The accepted range has a size that is a multiple of `m`, so there
  is no modulo bias.
- The first centroid is the point at index `uniform(60000)`, from the first
  accepted draw of the stream.
- Each later k-means++ pick: squared distances to the nearest chosen centroid
  are summed in `i64` in input order. The threshold is `uniform(total)`. The
  pick is the first index whose running sum is above the threshold. Overflow is
  a hard error, never a wrap.
- Assignment ties go to the lowest centroid index.
- A centroid with no points in a batch is left unchanged. There is no reseeding.
- In the k-means++ start, if every remaining distance is zero (duplicate
  points), the next centroid is the lowest-index point not yet chosen.
- The step rule is fixed, with one rounding per coordinate:
  `c_new = c + round_half_even((S - n*c) / N)`, where `S` is the integer sum of
  the `n` batch points assigned to the centroid and `N` is all points it has
  been given so far, including this batch. The numerator is exact in `i64`. This equals a step of
  `n / N` toward the batch mean. Batch size 1,024, 3 passes. There is no search
  per dataset.
- Batches: each pass starts again at point 0 and takes the points in input
  order. 60,000 points give 58 full batches and a final batch of 608, which is
  processed as a batch with the same step rule. Batches never wrap across a
  pass boundary, and no point is dropped.
- Each pixel `p` becomes `round_half_even(p * 65536 / 255)` in Q16.16.

The first planned consumer is the mind-mem compressed vector index, whose
codebook trainer moves to `.mind` with the mind-mem Pure-MIND Core Port.

**Gates (all before any claim):**
- `cross_substrate`: the stored centroid bytes are identical on x86-64 (AVX2) and
  ARM64 (NEON) on real hardware, at 1, 2, 7 and N threads (N is the machine's
  core count, recorded with the result), and in a second process on the same
  machine. The thread-count runs cover the case this proposal exists to fix, and
  7 covers uneven partitions. The build PR names how the assignment step is
  split across threads, and each run records how many worker threads did work.
  A run where fewer threads worked than were requested fails the gate.
- Positive controls:
  - a different seed gives a different start set and different final centroid
    bytes;
  - a variant that sums in `f32` with a thread-dependent partition gives
    different bytes at 1 and 7 threads, so the thread-count gate is shown to fail
    when the integer sums are removed. If the variant does not differ, the gate
    is reported as unproven, not as passed.
- Quality, fixed now and before any run: the dataset is the 60,000 MNIST
  training images in the order of the uncompressed `train-images-idx3-ubyte`
  file. The build PR commits its SHA-256 before any run; the hash is never taken
  on first fetch. Pixel values are divided
  by 255 into Q16.16, so a point's squared distance is at most
  784 × 2^32 ≈ 3.4e12 and the k-means++ running sum over all 60,000 points is
  at most about 2.0e17, under the `i64` limit of 9.2e18. k = 256. The metric is
  the final within-cluster sum of squares, computed in `f64` from the integer
  centroids, divided by the same sum for an `f64` full-Lloyd reference run with
  the same start, which stops when no assignment changes or after 100
  iterations. The bound is a ratio of at most 1.02. It is not tuned per dataset.
- Keystone 7/7 and the canary gate stay green. The build PR names the existing
  ops that give checked `i64` add and multiply and the rounding division. If one
  is missing, it goes to the compiler queue first, and no "no new IR" claim is
  made until then.
- No speed claim without a benchmark against a reference implementation on the
  same data, with the exact command and output.
- GPU rung only after the GPU integer-determinism rung lands; no GPU claim before.

**Falsification:** the quality claim and the mind-mem trainer role are dropped
if the integer program's ratio on the fixed MNIST run is above 1.02. The
byte-identity result is a separate success criterion: if the `cross_substrate`
gate and its controls pass, that result is still reported on its own, with the
quality miss stated next to it.

### RFC 0028 — Deterministic Field Calculus (Draft, **not scheduled**)

`docs/rfcs/0028-deterministic-field-calculus.md`. Adds spatial semantics to the
existing shape-typed tensors of RFC 0012 — `domain`, `field`, three differential
operators (`grad`/`div`/`laplacian`), and `#[conserves(...)]` conservation
obligations the compiler either **proves or refuses to compile**. It copies the
shipped `#[collapse]` (RFC 0024) structure exactly: opt-in attribute → prover →
fail-closed diagnostic → re-derivable receipt that `mindc verify` checks
independently. No new IR, no new evidence primitive, no new repo.

**Not scheduled, and deliberately so.** Two hard prerequisites, in order:

1. **Rust-independence (RI) holds the priority slot.** Nothing here is scheduled
   before it.
2. **RFC 0012 Phase B.2 shape-dim threading** is a *normative gate*, not a
   caveat. `laplacian` on a 2-D field requires the compiler to know H and W at
   the lowering site to emit stencil offsets, and only `ShapeDim::Known` can
   become a literal call operand (`src/types/mod.rs:89-92`). The field layer
   **cannot be claimed implemented** while that threading is incomplete. A field
   language whose compiler loses the dimensions its own lowering needs is a
   surface without a substrate.

   The gate stands, but do **not** read the two deferred RFC 0012 §7.2 items as
   its evidence — neither is actually a shape-threading blocker
   (`docs/design/rfc0012-b2-shape-threading-scope.md`). `.reshape` has **no arm
   in the executable MLIR backend at all** and falls to `UnsupportedOp`, where
   `.sum`/`.mean` have real arms; threading shapes will not make it run. The
   matmul byte-identity item is a buffer-ownership and dialect-level redesign
   — arity is 1 of 4 divergences, and shapes supply 2 of 5 operands. What
   RFC 0028 needs from B.2 is the `Known`-dim thread to a *new* stencil emitter,
   which is a smaller and more tractable job than either deferred item.

**The load-bearing restriction is `ring_q16`, not "Q16.16".** A representation
does not name an algebra. Native `i32`/`i64` arithmetic wraps two's-complement
(`docs/determinism.md` §1), which *is* the statement that it forms the ring
`Z/2^N` — so `sum(laplacian(F)) == 0` holds by cancellation with **no** range
analysis and **no** no-overflow precondition. Saturating helpers leave that ring
and break the identity. `E2305` ("proof domain escaped") is inferred from the
lowered ops, never author-declared — the same inferred-and-attested discipline
`fp_mode` already uses. `f32` fields are explicitly out of scope for v1: an
`f32` conservation obligation could only ever be a tolerance check, and a
tolerance comparison is not itself bit-identical across substrates.

**The reference workload is a specimen, not an oracle.** The workload's
Laplacian mixes three saturating adds with one wrapping `<< 2` in a single
expression, so it is `E2305` — *not* provable. Verified counterexample in RFC
§5.4.1: a constant field at `Q16_MAX` under `Periodic` boundary, whose Laplacian
is mathematically zero, returns `Q16_MAX` everywhere. Parity is therefore gated
on committed non-saturating vectors, and the gate must additionally **assert the
known divergence** — a parity gate that cannot show where parity ends is
measuring its own test set.

**Determinism/performance constitution (RFC §7.1), precommitted before any
implementation begins:** `G0` zero-regression exact-byte default path (a program
not using the feature must produce identical canonical bytes, `trace_hash`, and
result); `G1` the prover does not initialize unless the opt-in construct is
present; `G2` Criterion baselines frozen *before* implementation, so a moved
benchmark cannot be rationalized after the fact; `G3` runtime parity floor
against the hand-written reference; `G4` no proof machinery in the hot path —
proof is compile-time and verifier-time cost, never per-step runtime cost. Two
kill switches: a new construct that breaks cross-substrate identity does not ship
as strict, and an abstraction that cannot reach parity with the hand-written
reference stays experimental. Status is tracked as a GREEN/OPEN/RED gate matrix
(RFC §8), not a star rating — stars hide exactly the distinction between "good
implementation" and "unproven determinism".

## Genesis Ecosystem Audit — verified findings (2026-05-29)

Findings below were hand-reviewed against current code before listing. Open-core boundary findings are handled separately (per-project runtime-protection libraries are by design).

**Shipped 2026-05-29 (verified + CI-green):**
- Cross-substrate Q16.16 bit-identity CI gate on x86_64 (avx2) + ARM (neon) — #307.
- Format Check + Documentation CI restored to green; README/STATUS metadata corrected.
- Out-of-box `pip install` fallback (native → pytorch) for the skill router; route-server `top_k` clamped to [1, 64].

**Open (verified, prioritized):**
- **#306 — `std` heap out-of-bounds store — migration LANDED, behavior-verified (v0.7.1 gate: keystone re-bless remaining).** Every genuine single-byte store in `string` / `sha256` / `toml` now uses the byte-width-correct `__mind_store_i8` intrinsic (i64-aligned struct/array stores left intact; `tui` had no byte-store sites), closing the cross-substrate bit-identity landmine at the source. Behavior preservation is verified: SHA-256 FIPS 180-4 conformance (3/3, incl. the two-block-padding vector where the OOB would manifest) and the std-surface string/toml lowering suites all pass against a real `--emit-shared` ELF. Remaining for the tag: the bootstrap keystone byte-identity re-bless of `examples/mindc_mind/libmindc_mind.so` — the oracle is a real, post-migration ELF, but the `mindc build --emit=cdylib` reproduction path currently emits a launcher stub in the open toolchain (the ELF-capable path is `mindc --emit-shared`). See [`docs/byte-store-migration.md`](byte-store-migration.md).
- **Real cross-substrate bit-identity gate downstream** — the router's CI bit-identity check is sentinel-mode only; build the native encoder in CI and assert a real cross-architecture hash equality.
- **Determinism / CALF benchmark** — the inference pipeline's determinism harness is currently a placeholder; implement it so the CALF claim is falsifiable, and add a CI workflow.
- **RFC 0021 step 5 (#309)** — demote the legacy v2 IR; converge on one canonical IR (mic@1/mic@3) with attached provenance, closing the two-IR gap.
- **Recall-claim honesty** — scope any "byte-identical across substrates" wording to the audit-hash chain (Q16.16), not floating-point ranking scores.
- **Cross-ecosystem version-alignment discipline (#301)** — per-release sweep so `Cargo.toml` / `Mind.toml` / README / CHANGELOG versions never drift.
- **Keystone test fail-closed** — make `phase_g_keystone_bootstrap` fail (not pass) on a stub artifact when `MIND_BENCH_REQUIRE=1`, so a stub-environment re-bless cannot bake a fake byte-identity oracle.

**Prior-art rules locked (genesis research):** treat `trace_hash` as a type-system invariant, not a prose convention; hash canonical mic@3 *binary* bytes (re-anchored from mic@1 text on 2026-05-31 after a collision audit — mic@1 text can drop function-body semantics); close the two-IR gap before adding more evidence features; adopt `SOURCE_DATE_EPOCH` + a self-host fixed-point CI gate; consumer-side evidence verification is mandatory (generation without verification is theater); encode the substrate identity in the hash (SLSA L3); GPU substrates must avoid tensor cores for bit-identity claims (not IEEE-754 compliant); RVV kernels must use ordered reductions; pin each repo's toolchain via `rust-toolchain.toml` so the format gate cannot drift.

## Contributing

Roadmap items are tracked as GitHub issues with the `roadmap` label. Proposals should follow the RFC template in [`docs/rfcs`](rfcs/).

---

# Extended 2025–2026 Roadmap

The following phases extend the existing roadmap and define the next development milestones for MIND as it moves toward full v1.0 readiness, broader ecosystem adoption, and enterprise deployment.

---

## Phase 10 — Developer SDK & Examples

### Goals
Establish a developer-friendly ecosystem that showcases real-world usage of MIND across training, inference, MLIR workflows, and edge targets.

### Deliverables
- Add `examples/` directory with:
  - CNN classifier (training + inference)
  - Tiny edge model (optimized for <200 KB footprint)
  - Autodiff demonstration (reverse-mode)
  - MLIR/LLVM pipeline example (`mind → mlir → opt → ll → bin`)
- Improve CLI ergonomics and error messaging
- Provide initial Python bindings (`mindlang`)
- Add minimal model zoo with reproducible builds
- Publish example-focused documentation

---

## Phase 10.5 — Systems Programming Foundation

### Goals
Extend the MIND compiler to support governance logic alongside tensor computation. These features enable execution boundary kernels, access control policies, and deterministic decision logic — all compiled with the same verification guarantees as tensor programs.

### Motivation
The `policy.mind` execution boundary kernel (see `examples/policy.mind`) demonstrates the use case: fail-closed access control with enum-based typing, struct-based requests, and bitwise-packed confirmation codes. MIND becomes a *verifiable behavior language* — expressing certified decisions alongside tensor computation.

### Design Decision
**Tiers 1–2 ship. Tier 3 deferred to Rust FFI.** MIND owns governance logic (typed decisions, policy rules). Rust owns byte-level implementation (string matching, memory) via FFI. This preserves MIND's identity as a certified tensor + governance language without scope-creeping into general systems programming. (Internal review: unanimous on Option A.)

### Deliverables

**Tier 1 — Control Flow & Constants (2–3 days):**
- `if` / `else` expressions (already in EBNF grammar, not yet in parser)
- `while` loops (already in EBNF grammar, not yet in parser)
- `const` declarations (compile-time constants)
- Comparison operators in non-tensor context (`==`, `!=`, `<`, `>`, `<=`, `>=`)
- Bitwise operators (`|`, `&`, `<<`, `>>`, `^`)
- Boolean operators (`||`, `&&`, `!`)

**Tier 2 — Algebraic Data Types (3–5 days):**
- `struct` with typed fields (already in EBNF grammar, not yet in parser)
- `enum` with unit variants and explicit discriminants
- Struct literal construction (`Effect { tag: ..., code: ... }`)
- Field access (`req.target.path`)
- Enum-to-integer casting (`code as u32`)
- `u32` integer type (for packed codes and bitfields)

**Deferred — Byte-Level Operations (use Rust FFI):**
- `&[u8]` byte slices, `b"..."` literals, `u8` type, `mut` bindings
- Byte-level string matching (`starts_with`, `contains_ascii_ci`) implemented as Rust FFI helpers
- Rationale: low-level memory types are redundant with Rust and would blur MIND's certified-AI niche

### Benchmark Impact
All new features are gated behind new keyword/token checks that fail immediately for existing tensor programs. Estimated regression on existing Criterion benchmarks: **<1%**. New parser arms compile to jump tables (O(1) dispatch).

### Spec Status
- `if`, `while`, `struct`, `match`, `for` are already defined in the EBNF grammar (`grammar-syntax.ebnf`)
- `enum`, `const` require grammar additions (see the language specification's future extensions)

---

## Phase 10.6 — Library Output & C ABI (mindc 0.2.6 / 0.3.0)

### Goals
Turn `mindc` from an executable-only compiler into a library-emitting one,
so MIND code can be consumed by C, Python, Rust, and other runtimes via a
stable C ABI. This is the foundation Phase-2 native inference paths
(mind-nerve and the internal consumers) compile against.

### Motivation
Today: `Mind.toml`'s `[exports]` section is parsed but silently dropped.
`Node::Export` is parsed and discarded. The .so produced has no AOT
symbols for user `pub fn` — runtimes embed source and re-parse on dlopen.
The commercial runtime's embedded parser has drifted from mindc's surface parser;
shipping `.mic` IR instead of source is the canonical path forward.

### Compile-speed invariant (non-negotiable)
The IP moat is cross-substrate bit-identity + the embedded evidence chain; the
1.8–15.5 µs frontend latency is a **protected compile-speed budget** that defends
it, not the moat itself (speed is a budget, not the wedge — see
`.bench-baseline-2026-06-01-correctness.txt`). Every Phase 10.6 feature
is gated **module-level only** — no statement-level cfg, no runtime
dispatch. Each item below ships a dedicated sub-benchmark that does not
move the headline numbers. CI gate: one-sided **+10% regression** per size
(a speedup of any size always passes; a larger regression is a documented
worth-it decision, not an auto-block).

### Deliverables — mindc 0.2.6 (library-emit foundation)

1. **`Node::Export` → IR `FnExport` variant.** Lower the parsed
   `export { foo, bar }` into `IRModule.exports: HashSet<FnId>` and verify
   the named functions exist. Gate: `feature = "ffi-c-user"`, parse-time
   early-out when no `export` keyword present.
2. **C wrapper codegen for `pub fn`.** For each `IRModule.exports` entry,
   emit `mind_fn_{name}_invoke(inputs, in_count, outputs, out_count) -> int`
   using the existing `MindIO` calling convention. Static FFI stubs stay
   for backward compat.
3. **`Mind.toml [exports]` honored end-to-end.** `ProjectManifest.exports`
   already parses; wire the consumer in the build pipeline to prepend
   manifest-declared symbols into the IR export list before codegen.
4. **Document `mic@1` IR consumption pattern.** Canonical parse happens at
   compile time; runtimes consume `.mic` via `ir::load()`. Embedded
   runtime parser is deprecated. mind-nerve and the internal consumers switch from
   shipping source to shipping `.mic` artifacts.
5. **`--profile=<default|systems|embedded>` CLI flag.** Wire the
   ProfileTag from `src/cache/fingerprint.rs` through the build pipeline
   so the same `Mind.toml` produces three distinct artifacts.

### Deliverables — mindc 0.3.0 (cdylib era + protection actions)

6. **`mind build --lib` cdylib emit.** Output `.so`/`.dylib`/`.dll`
   directly with symbol visibility limited to exported user wrappers +
   standard FFI stubs. Entry point not invoked; library is dlopen'd.
7. **AOT native codegen with symbol versioning.** LLVM lowering via
   `inkwell`; emit object files with `mind_fn_{name}_v1` symbols.
   Runtimes call `dlsym()` instead of embedded parser. Gates: existing
   `mlir-build` feature + new `aot-exports` feature.
8. **`Mind.toml [protection]` action transforms.** Three tiers documented
   in a new RFC (`docs/rfcs/0002-protection.md`): `obfuscate_strings`
   (compiler-side string table), `anti_debug` (runtime canary hook),
   `anti_tamper` (binary hash check). Replaces hand-rolled post-processing
   in downstream commercial build pipelines with a first-class compiler
   directive.
9. **Cross-directory imports (`use crate::foo::bar`).** Module-qualified
   resolver populates a module table during project load; type checker
   resolves identifiers across module boundaries. Gate:
   `feature = "cross-module-imports"`.

### Deprecated in this phase

- `Mind.toml [targets.cpu] sources / c_sources / headers` — decorative
  fields with no consumer. MIND's compilation target is IR → MLIR →
  LLVM IR, not mixed C+MIND. C interop comes via `[package.ffi]` in a
  separate RFC if needed.

### Sequencing

Items 1–5 ship in mindc 0.2.6 (~2 weeks). Items 6–9 ship in mindc 0.3.0
(~6 weeks). Item 8's `[protection]` action transforms move build-time
hardening into the compiler proper, replacing external post-processing
scripts.

### Anti-regression discipline

- Every PR touching parser / type_checker / lowering / codegen runs
  `cargo bench --bench compiler` and reports baseline-vs-current.
- New features ship as separate sub-benchmarks (e.g.,
  `export_list_1item`), never as deltas to the headline numbers.
- Gated features verify their cfg cost is <0.5% on headline benchmarks.
- `CacheKey` extends for every feature that changes compilation behavior.

### Acceptance gates

- mind-nerve compiles with `pub fn preselect_pre_tokenized` exported and
  callable as `mind_fn_preselect_pre_tokenized_invoke()`.
- mind-nerve's `Mind.toml [exports] c_abi = [...]` works end-to-end.
- mind-nerve build flow documents `mind compile --emit-ir` and the
  runtime loads `.mic` instead of `.mind`.
- The other consumers, mind-mem included, repeat the same pattern.
- Cross-arch bit-identity gate (mind-nerve task #57) unblocked by 0.3.0.
- p95 ≤ 30 ms on 4-core CPU — already met on the Phase 1 PyTorch path via
  the `mind-nerve-routed` UNIX-socket daemon (23 ms p95 after warmup,
  closed in 0.1.0-alpha.7). The 0.3.0 AOT path tightens this further by
  replacing the embedded-parser dlopen path.

---

## Phase 11 — Benchmarks & Cloud Compiler Prototype

### Goals
Demonstrate performance, determinism, and flexibility. Introduce cloud-assisted builds.

### Deliverables
- Official benchmark suite:
  - matmul (CPU)
  - conv2d
  - small CNN
  - compile-time comparison (MIND vs PyTorch 2.0 AOT)
  - memory footprint analysis
- Publish results under `docs/benchmarks/*`
- Full machine-state reporting for every published T0 number: microarchitecture,
  SMT, turbo/governor state, exact compiler flags, baseline, and measurement
  method (the 7-field rule in [`docs/benchmarking.md`](benchmarking.md) §4).
  Backfill the existing GMAC/s numbers before they are cited externally.
- Per-ISA kernel reference set for the deterministic GEMM/int-dot ladder
  (cache-blocked GEMM, AVX2/AVX-512 VNNI, NEON SDOT/SMMLA, AMX/SME as roadmap
  rungs) attached to [RFC 0006](rfcs/0006-mind-blas.md), so every rung's tiling
  choice cites a primary source.
- Kernel ablation harness for `det.igemm` (int8) and the Q16 GEMM: criterion
  variants that time **compute-only** (operands resident, no pack/load) and
  **pack/load-only** (no MAC) next to the full kernel, so the bottleneck stage is
  measured before any `gemm_tuning.rs` change. Size the prize first: a stage that
  is ≤10% of runtime is not worth optimizing.
- Inference-shaped bench cases: add decode shapes (small M = 1..256, large N/K, the
  GEMV regime) and prefill shapes (M = 2k..8k) taken from the real layer
  dimensions the inference pipeline runs. Today `det_matmul_i8` covers square 16..512
  only, which does not represent either phase.
- Re-sweep blocking constants (`I8_MC/KC/NC`, `Q16_*`) after every structural
  kernel change — each value is pinned by one sweep against one kernel shape, and
  the optimum moves when the bottleneck moves. Record the noise floor of the sweep
  and report null results alongside wins.
- Evaluate grouped tile order for the owner-computes thread bands (neighbouring
  cores walk tiles that share B panels in L2/L3). Changes only *where/when* work
  runs, not the K-accumulation order, so it is byte-identity-neutral — measure
  before adopting.
- **Determinism guardrail — split-K / stream-K.** Any future split-K or stream-K
  decomposition MUST combine partial sums in a fixed, shape-determined tree
  (never atomics, never arrival order). Integer partials are associative and stay
  byte-identical under a fixed tree; float partials are Relaxed-tier unless the
  tree is pinned. A split-K change gates on `cross_substrate_identity` like any
  other kernel change.
- Add deterministic build mode documentation
- Prototype cloud compiler endpoint:
  - `mind build --remote`
  - REST API for compilation requests
- Regression suite to ensure deterministic builds and MLIR→LLVM stability
- TurboQuant benchmark module (`bench/turboquant.mind`):
  - Validate that PolarQuant rotation + Lloyd-Max codebook + QJL residual correction
    can be expressed and compiled as pure MIND (requires Phase 10.5 struct/enum)
  - Benchmark: quantize/dequantize 1M KV vectors at 3-bit, measure throughput vs Python
  - This is the first real-world inference-pipeline kernel that exercises struct, enum,
    const, bitwise ops, and tensor ops together — ideal Phase 10.5 integration test
  - Grounded in recent KV-cache quantization research.

---

## Phase 11.5 — Deterministic Multi-Format Columnar Ingest Front-End

> **Full design: [`docs/rfcs/DRAFT-deterministic-format-frontend.md`](rfcs/DRAFT-deterministic-format-frontend.md)**
> (Draft; consolidates and supersedes the JSON-only draft). This section is the
> roadmap surface; the determinism argument, the resolved NEON bit-order
> construction, and the tiled-fold spec live in the RFC.

### Goals

Feed the shipped Jul-4 deterministic tensor-reduction back-half
(`emit_tensor_reduce_pinned`, `src/mlir/lowering.rs:864`; runtime-fed memref
C-ABI via `param_non_i64`, `src/eval/abi_gate.rs:112`) with a **bulk,
format-agnostic columnar front-end** (JSON / TOON / CSV / TSV / NDJSON / TOML)
whose column output is **byte-identical across x86 / ARM** (GPU rung behind
the open-core `GPUBackend` contract, concrete impl in the commercial runtime),
anchored by the existing hash-anchored — tamper-evident, unsigned by default
(RFC 0016 Phase C signing shipped opt-in) — mic@3 `trace_hash`
(`src/ir/evidence.rs:72-74`). This is
**not a parse-faster race**: the pipeline is I/O-bound by design and no
MIND-vs-X GB/s number goes on any public surface. The claim is the property
simdjson / pandas structurally cannot make. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

### Architecture (one line)

Per-format SIMD **stage-1 structural classifier** (lane-local classify, zero
cross-lane accumulation — "classify, don't reduce") → **shared** stage-2 index
→ **shared** stage-3 columnar materialisation into `tensor<f64[4096]>` tiles
(4096 = `PINNED_FOLD_ELEM_CAP`, `src/mlir/lowering.rs:909`) → shipped pinned
fold per tile + radix-4096 tiled fold across tiles (fold tree a pure function
of static N). Adding a format = 1 stage-1 classifier + ARM sibling + 1 canary.
The cross-substrate canary artifact is the **derived structural index** (pin
the value, not the instruction — the int-dot ladder discipline; raw movemask
width is substrate-dependent, the index is not).

### Critical path (every phase gates on keystone 7/7 + cross_substrate + criterion)

| Phase | Deliverable | Gate | Owner |
|---|---|---|---|
| 0 | CPU fitness harness: scalar decode → `tensor<f64[4096]>` → shipped fold → mic@3 (pure reuse, zero new SIMD; runnable today) | `format-col-sum` canary | mind-dev |
| 0.5 | Radix-4096 tiled fold (bulk scale over the 4096 cap) | `format-col-sum-tiled`, avx2==neon | mind-mlir-lowering |
| 1 | Scalar structural oracle per format (derived-index reference + adversarial-tail fuzz corpus) | oracle parity vs `std/json.mind` on the JSON subset | mind-dev |
| 2 | evolutionary search (AB-MCTS) on the ONE hard kernel — the structural pack; fitness = (oracle-identity ∧ cross-substrate index-hash-equal ∧ objdump-pure) hard gates × internal GB/s | x86 `format-structural-index` blessed | mind-det-gemm + MIND research |
| 3 | Shared stage-2 index + stage-3 materialisation, multi-column, MT==ST | `format-multicol` | mind-dev / mind-mlir-lowering |
| 4 | Remaining stage-1 classifiers (JSON, TOON, TOML-int) | per-format canary | mind-det-gemm |
| 5 | Streaming chunker + cross-chunk straddle carry-buffer | boundary canary (split == unsplit) | mind-dev |
| 6 | ARM bless of the neon index line on real aarch64 | canary bless ceremony | mind-cross-substrate |
| 7 | GPU rung — behind the open-core `GPUBackend` contract; concrete impl in the commercial runtime | tracked privately | commercial runtime |

### Rails

- Evidence chain stays **hash-anchored and tamper-evident, unsigned by default**
  (RFC 0016 Phase C signing shipped opt-in; release-CI auto-signing deferred).
  `trace_hash` is over pre-backend mic@3 IR — it attests
  provenance; numeric output identity is the separate per-substrate canary
  proof (do not conflate the two).
- No public MIND GB/s / rec/s numbers — determinism is the claim, not speed.
- The scalar parsers `std.json` and `std.toml` are not changed by this work; no
  gate is redefined, weakened, or bypassed.
- The GPU rung is behind the open-core `GPUBackend` contract
  (`src/runtime/gpu.rs:15`); the concrete kernel and device
  runtime are commercial-runtime work, tracked privately.

---

## Phase 11.6 — Exact-Arithmetic Tier (`std/bignum.mind` + a second π path)

### Motivation — the hole in `std/`

`std/` ships 41 modules (crypto, TLS, HTTP/2, BLAS, JSON, regex, io_uring) and
**not one arithmetic module.** Today MIND has exactly two numeric tiers:

- **Q16.16 fixed-point** — deterministic by construction, but bounded range and
  fixed precision.
- **`f32`/`f64`** — full range, but determinism only holds under the strict-FP
  discipline (no FMA contraction, no reassociation, fixed source order).

Before this phase there was **no exact tier** — no arbitrary-precision integer, no
exact rational (the status is below). That was a real gap for a language whose entire wedge is
*"the answer is what the procedure computes, not what the arithmetic approximates."*
Exact rational arithmetic is the one numeric tier where determinism is *free*: no
rounding mode to pin, no reduction order to fix, no FMA to disable. It is
deterministic the way integers are deterministic.

This phase is **not** motivated by any single algorithm — it closes the `std/` hole.
The π kernels below are the acceptance test that proves the tier works, not the goal.

### Deliverables

**D1 — `std/bignum.mind`** (the actual work)
- Arbitrary-precision integer over an `i64`-limb vector: `add`/`sub`/`mul`/`divmod`,
  comparison, shift, parse/format (base 10 + hex).
- Exact rational `p/q` on top of it, normalized via `gcd` (Euclid — integer-only,
  no float anywhere in the module).
- Zero clocks, zero rand, zero float — same rails as every deterministic path.
  Byte-identity is trivially inherited (integer ops are associativity-safe), but it
  is still gated, not assumed.
- Tests: known factorials, known GCDs, and the first N digits of π (D2) as the
  end-to-end oracle.

**D2 — `examples/chudnovsky_pi.mind`** (the exhibit)
- π via the Chudnovsky series (built on Ramanujan's modular equation) — the
  fastest known series for π, ~14 correct digits per term:

  ```
  1/π = 12 · Σ (−1)^k (6k)! (13591409 + 545140134k)
                ────────────────────────────────────
                (3k)! (k!)³ · 640320^(3k + 3/2)
  ```
- Computed in **exact rational arithmetic** on D1 — no float in the series, the
  single square root taken once at the end at a pinned precision.
- Pairs with the already-shipped `examples/galperin_pi.mind` (π by counting integer
  elastic collisions — no float in the loop at all). Two structurally unrelated
  algorithms, two different arithmetics, **the same bytes on x86 / ARM / GPU.** GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

### Why the two-π-path exhibit is worth building

`galperin_pi.mind` alone demonstrates *"a chaotic-looking process can be computed
exactly."* Adding Chudnovsky demonstrates the stronger, harder-to-dismiss claim:
**agreement between independent deterministic procedures**, byte-for-byte, on a
constant that is famously non-repeating. That is a demonstration no
statistics-based system can produce, and it costs one example file once D1 exists.

(STARGA ran `countpi.com` a decade ago for exactly this reason — π is the cleanest
public anchor for *"fully deterministic, famously unpredictable."* The exhibit is a
callback to a proof we already believed in.)

### Explicitly NOT in scope

Ramanujan's τ-function, partition function, mock theta functions, magic squares.
Beautiful, publishable, and they buy us **zero** properties we do not already have.
We are in the business of checkable properties, not of pretty mathematics. Skipped
deliberately, recorded here so nobody re-proposes them.

### Sequencing & gates

| # | Step | Gate | Owner |
|---|------|------|-------|
| 1 | `std/bignum.mind` — bigint core (add/sub/mul/divmod/gcd) | unit tests vs known factorials/GCDs; `mindc check` | mind-dev |
| 2 | Exact rational layer + normalization | round-trip + reduction tests | mind-dev |
| 3 | `examples/chudnovsky_pi.mind` | first 1000 digits of π match the published value | mind-dev |
| 4 | Cross-substrate bless of both π paths | `cross_substrate_identity` canary: galperin-hash == chudnovsky-hash-of-digits, x86 == ARM | mind-cross-substrate |

**Status (2026-12-23).** Steps 1 and 2 are built: `std/bignum.mind`, `std/bignum_text.mind` and `std/rational.mind`, with the test project
`tests/std_bignum/`. They run on the MLIR back end. The native back end refuses the import, because the modules are not in its std seed, so the
comparison of both back ends is open. Steps 3 and 4 are open.

### Rails

- Integer/rational only. **No float enters `std/bignum.mind`** — if a float appears
  in a bignum path, the tier has failed its own premise.
- Compile-speed invariant holds (a new std module must not regress `mindc` compile
  time — see Phase 10.6).
- No public GB/s or digits/sec numbers. **Determinism is the claim, not speed** —
  GMP is faster and we will not pretend otherwise.
- The Ramanujan-summation *argument* (a divergent series gets a finite value from a
  stated **procedure**, not from convergence) is positioning prose, documented in
  the agent layer's anti-mode-collapse design notes. It is **not** a compiler feature and
  must not be implied to be one.

---

## Phase 12 — Enterprise Runtime & Edge Deployments

### Goals  
Enable enterprise and safety-critical adoption through stable runtime features, reproducibility, and mature edge support.

### Deliverables
- Finalize enterprise runtime:
  - feature-gated modules
  - deterministic execution
  - stable configuration API
- Edge deployment pipeline:
  - ARM Cortex-M support
  - RISC-V minimal backend
  - QEMU demo environment
- Deployment guidelines for:
  - cloud + on-prem
  - hybrid architectures
  - reproducible inference workloads
- Runtime safety documentation (Rust-based guarantees)

---

## Phase 13 — Neuroscience & Brain-Computer Interfaces

### Goals
Establish MIND as the premier language for real-time neural signal processing and brain-computer interface (BCI) applications. Leverage MIND's native tensor operations, static shape inference, and high-performance compilation for ultra-low-latency neural decoding in next-generation BCI systems (Neuralink-style implants, research BMIs, clinical neurotechnology).

### Deliverables

**Near-term (Phase 13.1):**
- Add `mind::neuro` standard library module:
  - Specialized tensor types for neural time-series (Channel × Time × Batch)
  - Common signal processing filters: bandpass, notch, ICA decomposition
  - Feature extraction primitives: CSP (Common Spatial Patterns), wavelet transforms, spectral power
- IO support for neuroscience data formats:
  - EDF/EDF+ (European Data Format) for clinical EEG
  - GDF (General Data Format) for BCI research
  - Optional integration with existing Rust neuro crates
- Example implementations:
  - Spike detection algorithms for invasive recordings
  - Motor intent decoding from ECoG/multi-unit activity
  - Basic P300 and SSVEP classifiers for non-invasive BCI

**Medium-term (Phase 13.2):**
- Optimized neural decoders:
  - RNN/LSTM templates for sequence-to-intent decoding
  - Transformer-based models for multi-modal neural data
  - Integration with autodiff for on-device decoder adaptation
- Tutorials and examples:
  - BCI Competition datasets (motor imagery, P300)
  - OpenNeuro integration for reproducible research
  - Real-time decoding pipeline examples
- Performance benchmarks:
  - Sub-millisecond inference for invasive BCI
  - Comparison with existing frameworks (MNE-Python, FieldTrip)

**Long-term (Phase 13.3):**
- Closed-loop BCI support:
  - Real-time feedback mechanisms
  - Online learning and decoder adaptation
  - Safety-critical execution guarantees for medical devices
- Research collaborations:
  - Partner with neuroscience labs for validation
  - Contribute to open BCI standards (IEEE, INCF)
  - Support for neuromorphic hardware targets

### Integration with Existing Features

- **Tensors**: Multi-channel neural data naturally maps to MIND's tensor model (channels, time, trials, batches)
- **Autodiff**: Enable gradient-based decoder optimization directly on implanted devices
- **MLIR/LLVM**: Generate highly optimized code for real-time constraints (<1ms latency)
- **Edge Runtime**: Deploy to resource-constrained BCI hardware (ARM Cortex-M, RISC-V)
- **Determinism**: Critical for reproducible neuroscience and FDA-regulated medical devices

---

## Phase 13.5 — Observer-Dependent Cognition (ODC) Language Primitives

### Goals
Introduce language-level support for observation-dependent computation. MIND already has `axis` for tensor operations — extend this to cognitive/governance contexts where the result of a computation depends on which observation basis is chosen.

**Spec:** `specs/observer-dependent-cognition.md`

### Deliverables
- **`@axis` annotation** — declare which observation basis a function/block operates in
  ```mind
  @axis("semantic")
  fn recall(query: Tensor[1, 768]) -> Tensor[K, 768] { ... }
  
  @axis("governance", invariants=[1,2,5,7])
  fn verify(txn: Transaction) -> Evidence { ... }
  ```
- **Axis contracts** — compile-time verification that composed computations use compatible observation bases
- **Determinism certificates** — compiler emits proof that a code path is:
  - `axis_independent` — fully deterministic, same result regardless of observation basis
  - `axis_dependent` — result varies with declared axis (must be explicitly declared)
  - **Generalization — property certificates (proof-carrying artifact).**
    The determinism certificate is the first instance of a broader class:
    a machine-checkable witness, emitted at compile time and travelling in
    the bundle next to the evidence chain, that a small trusted checker
    (re-run by `mindc verify` / the loader) can accept or reject. Where the
    evidence chain proves *provenance* ("this artifact came from this trace,
    bit-identically"), a property certificate proves a *property* ("this
    code path stays within its declared Q16.16 bound / halts / is
    axis_independent"). This is tractable here precisely because the forward
    is deterministic integer arithmetic, not floating-point — decidable
    refinement / bounded-SMT over Q16.16 integers, checked by a *small*
    kernel, not an imported prover. Direction only — adopt the lesson of the
    proof-assistant program (small checkable kernel; properties carried in
    the artifact) without adopting a dependent-type rewrite or a Lean/Coq
    dependency. Downstream consumer + falsifiable-promotion criteria are
    tracked in the reference workload's research watch (*Proof-carrying
    artifact*); the certificate-generation machinery is owned here (compiler)
    because that is where the evidence chain lives.
- **`observe` keyword** — explicit measurement operator for superposition states
  ```mind
  let candidates = speculate(draft_model, context)  // superposition
  let result = observe(candidates, axis="verifier_a")  // collapse
  ```
- **Multi-axis composition** — compose results from different observation bases with explicit fusion strategy (RRF, voting, weighted)

### Integration
- MIND compiler validates `@axis` annotations at type-check time
- MLIR lowering preserves axis metadata for runtime evidence chain
- Governance-layer modules use `@axis` to declare invariant coverage

---

## Phase 13.6 — Deterministic Distributed Primitives

### Goals

Today, distributed AI runtimes ship TCP transport, NCCL/Gloo backends,
RingAllReduce, pipeline parallelism, and fault tolerance — production-grade but
**non-deterministic by reduction order**. Different runs of the same
sharded model produce slightly different logits because IEEE-754
floating-point reductions are not associative under parallel scheduling.

For audit, regulatory, and replay-required workloads this is a blocker.
Phase 13.6 closes the gap with **language-level primitives** that emit a
deterministic TP+PP plan from a single `.mind` source — sharding stays,
the reduction race goes away.

The driving use case is a ternary-weight LLM served by the governance pipeline:
3-way TP+PP across consumer GPUs with bit-identical replay across runs
*and* across hardware vendors (verified by per-stage merkle roots).

### Surface (proposed in `.mind`)

```mind
use mind.distributed.shard
use mind.distributed.allreduce
use mind.distributed.allgather
use mind.distributed.pipeline
```

### New invariants enforced by `mindc`

| Invariant | Effect |
|-----------|--------|
| `deterministic_all_reduce` | refuses to emit if any cross-shard reduction is not lexicographic-order |
| `reduction_order_lexicographic` | extends the existing local-matmul reduction-order rule to cross-device gathers |
| `gather_order_lexicographic` | shard contributions concatenate in fixed shard-id order, never timestamp-arrival order |
| `evidence_chain_continuous` | every pipeline stage must verify the previous stage's evidence emit before processing — bypassing the chain refuses to compile |

### Compiler-side IR (✅ scaffolded in `mindc` — Apr 2026)

The [`mind/src/distributed/`](../src/distributed/) module ships the
IR-layer primitives now. 31 unit tests pass on `cargo test --lib distributed::`.
Exposed types:

* `ShardSpec` / `ShardLayout` — tensor sharding spec with replicated /
  split / split-2D variants and an even-divisibility check at typecheck
  time.
* `AllReduceOp` / `ReductionOrder::Lexicographic` — lexicographic
  shard-ID schedule baked into the op at compile time.
* `AllGatherOp` / `GatherOrder` — same discipline applied to all-gather.
* `PipelineGraph` / `PipelineStage` / `StageBoundary` — `[pipeline_stage(N)]`
  attribute lowering, with the evidence-chain-continuous invariant
  attached to every transition.
* `DistributedInvariant` / `InvariantViolation` — typed enforcement of
  the four invariants above.

### Engineering scope to reach proof-of-concept

Six to eight weeks of focused work, scoped for paper-validation:

1. **`mind.distributed.shard` + `allreduce` + `allgather`** (~3 weeks)
   - Direct device-to-device transport for proof-of-concept
   - Or shared-memory IPC for single-machine multi-process validation
   - Lexicographic-order all-reduce + all-gather primitives
2. **`mind.distributed.pipeline` with `[pipeline_stage(N)]`** (~2 weeks)
   - Send/recv between stages; evidence-chain continuity verification
3. **Port the ternary-model workload to use the new primitives** (~1 week)
   - Re-shard along attention heads (TP), split layer groups (PP),
     combine for 3-way memory split
4. **Cross-shard determinism harness** (~1 week)
   - Capture per-stage merkle roots, compare to single-device run
   - Validate across (x86 + 3× consumer GPU) and (ARM + 3× different
     GPU) for cross-hardware bit-identicality

### Hypothesis the work proves

> **H4**: Cross-shard determinism is achievable on TP+PP at the cost of
> < 5% throughput overhead vs. non-deterministic FP16 baseline.

Two measurable claims (governance overhead < 1% on the local ternary model from
H1, and cross-shard determinism overhead < 5% from H4) — together this
is the shape of an MLSys / OSDI methods paper.

### Speed-preservation discipline

The 1.8–15.5 µs frontend latency is a **protected compile-speed budget** (the IP
moat is cross-substrate bit-identity + the embedded evidence chain; speed is a
budget, not the wedge). Distributed primitives must **never** widen it. Same rules as the language-profiles plan:

| Risk | What it looks like | Forbidden in mindc |
|------|--------------------|--------------------|
| Tax non-distributed code | Single-device compiles pay an analysis pass for collectives that aren't there | Distributed analysis only runs if at least one `mind.distributed.*` symbol is imported. Zero-import cost stays at 0 ns. |
| Linear shard-count blowup | Adding shards reruns shape inference per shard | `ShardSpec` is one struct attached to an SSA value; per-shard shape is computed once via `local_shape()`. World size doesn't enter typecheck cost. |
| Runtime collective dispatch in the binary | Binary contains a switch over collective backend / order | Reduction order is **compile-time-fixed** to lexicographic. The dispatch table never exists. |
| Per-statement invariant evaluation | Every op gets re-checked for `deterministic_all_reduce` | Invariant is a single flag on the op; verifier reads it in O(1). |

**Expected per-profile latency under Phase 13.6:**

| Profile + scenario | Expected frontend latency | vs. baseline |
|--------------------|---------------------------|--------------|
| `default`, no `mind.distributed.*` import | 1.8 – 15.5 µs | identical |
| `default`, with TP+PP collectives | ≤ 1.10 × baseline | bounded by O(num_collectives) shard-spec checks |
| `systems`, with TP collectives | ~0.9 – 3.3 µs | still faster than `default` baseline |

**Hard refuses (these stay out permanently):**

- Statement-level `#[cfg(distributed)]`. Module-level imports only.
- Runtime collective-order detection. Order is compile-time constant.
- Cross-profile distributed linking. A `default` shard cannot be linked
  into a `systems`-built peer (their stdlibs differ). Linker enforces
  via the MIC binary header.

The cache key in [`mind/src/cache/`](../src/cache/) already incorporates
`ProfileTag`; Phase 13.6 extends it with `WorldSize` so cross-shard
re-compilation never hits a stale entry.

### Dependencies

- mindc 0.3 primitives (`Vec`, struct fields, recursive functions)
  needed for the example modules to compile. Same blocker as the
  Language Profiles roadmap entry.

---

## Phase 14 — Full-Stack AI Framework

### Vision

MIND is evolving from a single-stack language focused on AI computation into a comprehensive full-stack AI framework that supports end-to-end machine learning. This stack will cover everything from building and training models to deploying them at scale in cloud and edge environments, providing a unified and cohesive experience for machine learning engineers, data scientists, and developers.

### Goals

- **End-to-End AI Development**: From research and prototyping to large-scale deployment
- **Seamless Integration**: Work naturally with popular data engineering and AI tools
- **Optimized Performance**: Efficient execution across CPU, GPU, and cloud environments
- **Ease of Use**: Well-integrated tools, APIs, and deployment frameworks

### Key Areas of Full-Stack Development

#### 1. Frontend Layer

**Language Enhancements:**
- Extend the language to improve developer experience through enhanced IDE support
- Advanced syntax highlighting and semantic code analysis
- Improved debugging tools with step-through tensor inspection

**Interactive Notebooks:**
- Browser-based interactive notebooks for writing, testing, and visualizing MIND code
- Jupyter-style cells with native MIND kernel support
- Real-time tensor visualization and model architecture diagrams

**Visualization Tools:**
- Integrated tools for visualizing tensor data and intermediate representations
- Model architecture visualization with automatic graph generation
- Training progress dashboards with loss curves, metrics, and resource utilization

#### 2. Backend Layer

**Compiler Optimization:**
- Extend the MIND Compiler to support advanced optimizations:
  - Automatic model pruning and quantization
  - Tensor fusion and operator scheduling
  - Enhanced support for TPUs, GPUs, and specialized AI accelerators

**Distributed Execution:**
- Distributed execution framework for training on clusters and multi-GPU setups
- Data parallelism and model parallelism strategies
- Gradient synchronization with NCCL-style collectives

#### 3. Middleware Layer

**API Layer:**
- REST and gRPC APIs for MIND-based model inference and serving
- OpenAPI/Swagger documentation generation
- Authentication and rate limiting for production deployments

**Data Integration:**
- Data engineering integrations for preprocessing and managing data pipelines:
  - Apache Kafka for streaming data
  - Apache Spark for batch processing
  - Native connectors for cloud storage (S3, GCS, Azure Blob)

**Model Serving:**
- Scalable, real-time model serving APIs for production deployment
- Batching and request queuing for throughput optimization
- A/B testing and canary deployment support

#### 4. Deployment Layer

**Containerization:**
- Pre-configured Docker images for training and serving MIND models
- Multi-stage builds optimized for minimal production footprint
- Accelerator base images for GPU workloads

**CI/CD Pipelines:**
- Continuous integration and deployment pipelines for automatic testing, training, and deployment
- GitHub Actions and GitLab CI templates
- Model versioning and artifact management

**Kubernetes Integration:**
- Helm charts for deploying MIND-based applications
- Horizontal pod autoscaling based on inference load
- Integration with Kubernetes operators for ML workflows (Kubeflow, MLflow)

#### 5. Ecosystem Support

**Pre-trained Models:**
- Library of pre-trained models for standard use cases:
  - Image classification (ResNet, EfficientNet variants)
  - Natural language processing (transformers, embeddings)
  - Time-series forecasting and anomaly detection

**Framework Interoperability:**
- Import/export compatibility with other frameworks:
  - ONNX model import/export
  - TensorFlow SavedModel conversion
  - PyTorch model migration tools

#### 6. Candidate Primitives — to be EVALUATED (not committed)

Model-primitive leads parked here for a future scoping pass. Each is a
*candidate* to be measured against the IFR (see TRIZ-Driven Direction) and the
wedge gates (cross-substrate byte-identity, run-to-run determinism) before any
commitment. Nothing here is planned work yet.

**Deterministic Kolmogorov–Arnold Network (KAN) layer** — *evaluate (scoped)*.
- **What:** a KAN layer (learnable univariate functions on edges instead of
  fixed node activations) implemented as a MIND-native kernel. Mathematically
  it is the Kolmogorov–Arnold superposition form: `f = Σq Φq(Σp ψqp(xp))` —
  spline compositions over a *fixed* dataflow graph.
- **Why it fits the wedge (the reason it's worth evaluating):** on a *fixed*
  grid with a *division-free* basis the layer reduces to exactly the primitives
  MIND already proves bit-identical — a per-edge univariate map (a Horner chain
  of Q16.16 `mul(>>16)` + `add`, structurally the existing dtype-branched
  elementwise lowering) feeding two pinned associative Q16.16 reductions (the
  existing `emit_vec_dot_q16` machinery, frozen by its scalar C oracle and the
  avx2 == neon canaries). No new determinism primitive is introduced, and a new
  kernel enters with no new ABI (a `__mind_blas_kan_*_q16_v` extern + one
  cross-substrate canary). A *deterministic* KAN — bit-identical across
  x86/ARM with a hash-anchored (tamper-evident) trace — is something no incumbent
  ships. Splines
  also sit inside the compiler-integrated-autodiff surface (patent
  pending): `d/dx` and `d/dcoeff` of the basis are the same division-free
  primitives, so the backward pass stays in-family. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
- **Wedge-safe SCOPE (load-bearing — outside this it fights the wedge):**
  - *Inference on a FIXED / UNIFORM grid only.* Grid adaptivity during training
    is data-dependent and breaks training determinism; non-uniform grids
    (Cox–de Boor) need runtime knot-difference **division**, which is lossy and
    round-divergent across avx2/neon — **forbid** it in the deterministic tier.
  - *Division-free basis.* First-kind **Chebyshev** via the recurrence
    `T_{k+1} = 2·x·T_k − T_{k-1}` (coefficients exactly 2 and −1 → zero
    compile-time rounding, unlike Legendre/Jacobi rationals) with a fixed-point
    **clamp to [-1,1]** (exact integer min/max — `T_n` grows exponentially in
    degree outside the interval); **or** a uniform-grid B-spline pre-expanded to
    piecewise-cubic Horner (co-equal — wins on Q16.16 coefficient dynamic range
    and local features, costs one deterministic interval-select).
  - *Drop the SiLU base term.* `x·sigmoid(x)` needs `exp` — MIND has no
    deterministic Q16.16 transcendental; keep the basis only, or add a pinned
    polynomial approximation that itself passes a canary.
  - **Honest port note:** published Chebyshev-KAN code typically normalizes
    inputs with `tanh` and evaluates `T_n` via `cos(n·arccos x)` — i.e. three
    transcendentals. MIND's version is a determinism-hardened *re-derivation*
    (clamp instead of `tanh`; forced recurrence/Clenshaw instead of `cos·arccos`),
    **not** a drop-in port. So "no dynamic control flow" is only exact for the
    global-recurrence basis; a B-spline basis carries one deterministic
    interval-select branch.
- **Falsifiable go/no-go (first experiment — the smallest thing that kills it
  if it's wrong):** land a Q16.16 Chebyshev/Horner edge-eval as a
  `cross_substrate_identity` canary and require avx2 == neon plus the 15-canary
  run-to-run gate. *Status:* a standalone Q16.16 Chebyshev-recurrence eval
  already passes run-to-run determinism + byte-exact vs an independent
  fixed-point reference on x86; the remaining gate is the avx2 == neon canary on
  real aarch64.
- **Then measure (commit gates, not assumptions):** (2) approximation quality
  vs the fixed-point quantum (1/65536) on a real task — fixed-point KANs trade
  dynamic range for determinism, and the cost must be characterized, including
  how quantization error accumulates under two-layer composition; (3)
  autodiff-through-basis cost under the strict-FP / fixed-point tiers.
- **Explicitly out of scope of this entry:** this is *function approximation*,
  orthogonal to the execution-determinism / trace-anchor experiments — do not
  conflate the two threads. Grounded in recent basis-function-design research;
  superposition-theorem lineage (Kolmogorov / Arnold / Lorentz / Sprecher).

**Structured / grammar-constrained decoding (guided generation)** — *evaluate (scoped)*.
- **What:** compile a target format (JSON schema, regex, or a full grammar) into
  a state machine, then at each generation step intersect the machine's currently
  legal token set with the model's logits — invalid tokens get a `-inf` mask so
  their softmax probability is exactly zero. Regular grammars → a finite-state
  machine mapped onto the tokenizer vocabulary; context-free grammars (JSON,
  most wire formats) → a pushdown automaton whose stack tracks nesting. Turns an
  LLM from an unpredictable text generator that's ~35% reliable at complex JSON
  into one with 100% *structural* compliance — no parse-retry latency, no missing
  brackets. High-throughput engines (vLLM V1 + XGrammar-style backends) already
  do this natively with scheduler-level mask broadcast; the interesting question
  for MIND is whether the *mask-generation state machine itself* becomes a
  MIND-native, deterministic, evidence-carrying artifact.
- **Why it fits the wedge (the reason it's worth evaluating):** a compiled
  FSM/PDA + a per-step legal-token bitmask is exactly the class of computation
  MIND already proves bit-identical — integer state transitions, no floats, no
  clocks, no data-dependent division. The grammar→automaton compile is a pure
  function of the schema; the per-step mask is a pure function of (automaton
  state, vocabulary). Both are structurally the fixed-dataflow, division-free
  primitives the cross-substrate byte-identity gate already covers. A *grammar
  compiler that emits a deterministic, cross-substrate-identical mask table with
  a tamper-evident evidence trace* is something no incumbent decoding stack ships — the mask logic
  today lives in engine-specific native GPU code with no provenance. This is the same
  moat move as the KAN entry: take a numerics/ML primitive and re-derive its
  hot path onto MIND's determinism substrate.
- **Directly useful for the mic@1 / mic@3 wire formats:** the mic@3 binary IR
  is a context-free grammar (MIC3 header →
  opcode table 0x01–0x2A → string-table → MAP epilogue; nesting tracked by a
  stack — see `mind-ir-codec`). mic@1 is its text projection. A grammar-decoding
  front-end compiled *from the mic@3 opcode/string-table grammar itself* would
  let any generator (or a MIND-native model) emit **only parseable mic@3/mic@1
  bytes by construction** — the emitter can't produce a malformed opcode,
  mis-framed MAP block, or out-of-table string ref, because the mask forbids the
  token before it's sampled. That collapses the "emit → parse → reject → retry"
  loop the codec's fixed-point round-trip currently guards *after the fact* into
  a *can't-go-wrong-by-construction* guarantee *during* generation. Same idea
  generalizes to the evidence-chain MAP keys and the RFC-0021 canonical byte
  layout. **Check first whether we already have any of this** — grep the codec +
  parser surface for an existing grammar/mask/legal-token path before scoping
  new work; today the codec *validates* structure, it does not *constrain
  generation* to structure, so this is (almost certainly) a genuine gap.
- **Wedge-safe SCOPE (load-bearing):**
  - *The automaton + mask are the deterministic tier; the sampler is not.* The
    `-inf` mask and the FSM/PDA transitions must be integer / bit-exact and pass
    a cross-substrate canary. Whatever samples from the *masked* distribution
    (temperature, top-p) is the model's own float path and stays outside the
    determinism claim — we constrain the *legal set*, we don't claim a
    bit-identical *sample* unless the sampler is itself pinned (greedy/argmax is,
    top-p is not).
  - *Grammar compile is ahead-of-time and pure.* No runtime schema mutation in
    the deterministic tier — a fixed schema compiles to a fixed automaton, same
    as a fixed grid compiles to a fixed KAN kernel.
  - *Vocabulary-dependent, so the canary pins (grammar, tokenizer) together.* The
    legal-token bitmask is defined over a specific vocab; the reference hash must
    fix both, or a tokenizer swap silently changes the "identical" output.
- **Falsifiable go/no-go (smallest thing that kills it):** compile the mic@3
  opcode-table grammar (or a minimal JSON-object grammar) to a MIND automaton,
  emit the per-state legal-token bitmask as a table, and require avx2 == neon
  byte-identity + the 15-canary run-to-run gate on the mask-generation path. If
  the mask table can't be made cross-substrate-identical (e.g. it smuggles in a
  float score or a hash-order-dependent set iteration), the determinism angle is
  dead and this stays a plain engine-side feature we don't own.
- **Explicitly out of scope of this entry:** the neural sampler, KV-cache, and
  throughput/batching engineering (vLLM's scheduler-level broadcast is prior art,
  not our contribution) — MIND's angle is *only* the deterministic, provenance-
  carrying grammar→mask artifact and its natural fit as a correct-by-construction
  emitter for our own mic@1/mic@3 wire formats. Grounded in recent
  constrained-decoding research (FSM/PDA logit-masking; grammar-compilation
  backends). Do not conflate with the execution-determinism / trace-anchor
  threads — this is *generation-time structural constraint*, a distinct lane.
- **Mechanism reference (the "how", pinned so the entry stays checkable):**
  1. *Mask step.* `logits + mask → masked → softmax`, where the mask is `0` for a
     legal token and `-inf` for an illegal one, so illegal-token probability is
     driven to exactly `0` after softmax (e.g. logits `[2.5, -1.2, 3.8, 0.4]` +
     mask `[0, -inf, 0, -inf]` → `[0.21, 0, 0.79, 0]`). This is the whole
     intervention — a per-step bitmask over the vocabulary, no model change.
  2. *Grammar compilation (Chomsky tiers).* Type-3 (regular) → a **finite-state
     machine** over the tokenizer vocab; Type-2 (context-free — JSON, most wire
     formats) → a **pushdown automaton** with explicit **stack memory** tracking
     nesting (`push '{'`, `push '['`, pop on close). This is exactly the mic@3
     framing above.
  3. *Engine placement.* Naive engines run the mask as a per-request **logit
     processor** (synchronous, serializes the batch — vLLM V0). vLLM **V1**
     broadcasts masks at the **scheduler level** and offloads mask generation to a
     compiled backend (**Outlines** = FSM, **XGrammar** = PDA), reported ~**100×**
     faster mask generation. For MIND this is prior art we *use*, not own; our lane
     is the deterministic, evidence-carrying mask artifact (see wedge note above).
  4. *Why it's worth it (the claimed payoff to validate, not assert).* Complex-JSON
     reliability jumps from ~**35.9%** (plain prompting) to **100%** *structural*
     compliance; **0%** parse-retry overhead; a reported **~98.2%** RAG-accuracy
     lift from suppressing unnatural token repetition. Downstream: guaranteed-valid
     JSON tool-calls, SQL for ETL, ASTs for codegen, and UI props. These are the
     *incumbent* numbers from the source material — MIND would need to reproduce
     the structural-compliance guarantee under the byte-identity gate before we
     publish any of them as ours. These figures come from recent
     constrained-decoding write-ups — third-party and unverified; treat them as
     leads to reproduce, not benchmarks or our own results.

**Deterministic iteration under a hash-anchored contract — the rounding cases are the moat; the exact case is the foil** — *evaluate (scoped)*.
  (Full source-grounded write-up + reproduction script + bundled prior-art papers
  kept in internal research notes.)
  One iteration operator (`Иⁿ_{x₀} f` — apply `f` n times from x₀; the "iteral"
  iteration notation from recent research), several verdicts. The **valuable** cases are the *float*
  ones that round/truncate every step and are *still* bit-identical across
  substrates because the reduction tree + rounding mode are pinned into a
  hash-anchored contract. The exact-integer Collatz case is included only as the **foil** —
  the easy, provable end of the spectrum that shows where the moat is *not*.
  ► **Collatz is deliberately NOT the headline ("do not do Collatz").** The
  compressed map `T(x) = (3x+1)/2` iterated 101× from `2^101 − 1`
  lands on exactly `3^101 − 1` (`T(2^n−1) = 3·2^{n-1} − 1`, so k steps give
  `3^k·2^{n-k} − 1`). Three reasons it is the *wrong* demo for this primitive, and
  each one points at what the moat actually is:
    - **It needs no rounding or truncation.** `3x+1` is always even for odd `x`,
      so `/2` is *exact* — there is no float, no FMA-contraction, no reduction
      order to break. It would compile bit-identically on every substrate
      *trivially*, because there is nothing to round. It therefore does NOT
      exercise the wedge (determinism *despite* rounding), which is the whole
      point.
    - **It is provable, so folding it is just constant-propagation of a math
      fact** — a closed-form identity supplied as a premise, not where MIND's
      value lives.
    - **Its numbers are big, not hard** — `3^101` is ~161-bit, a *bignum-width*
      demo (P1 prerequisite below), orthogonal to determinism-under-rounding.
  1. *Why the FLOAT cases fit the wedge (the moat).* The interesting iterations —
     `cos → Dottie`, `sin → 0`, Lorenz-RK2, Mandelbrot — round every step, yet
     stay bit-identical across x86/ARM/GPU because the strict-FP tier pins the
     reduction tree, rounding mode, and (per the cos case) the angle mode into
     the hash-anchored mic@3 body bytes that `trace_hash` covers (NOT a separate
     evidence-MAP field — there is none; the chain is tamper-evident but unsigned
     by default, `SECURITY.md:98-102`). No mainstream compiler
     ships that guarantee — it is the MIND-only artifact, same family as the
     guided-decoding entry above (a deterministic, evidence-carrying transform,
     not a black-box optimization). The *optional* fold-to-constant sub-case (an
     exact-integer loop with a supplied, checkable identity → collapse with a
     `folded-constant == loop-run` proof) is a real but *secondary* capability;
     it is NOT `-O3` loop-unroll (LLVM/GCC fold only when they auto-derive the
     induction variable; a number-theoretic identity must be *supplied*), but it
     is the foil's capability, not the headline's. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
  2. *Scope / safety boundary.* Applies ONLY to integer / exact-arithmetic loops
     (no float — no rounding, FMA-contraction, or reduction-order to break
     byte-identity; this is the class the cross-substrate gate already covers).
     The closed form is an *external, verifiable premise* the operator supplies;
     the compiler proves the *fold matches the run* on a bounded witness set +
     records the identity, it does NOT attempt to *discover* the closed form (that
     would be the open Collatz conjecture — out of scope).
  3. *Falsifiable go/no-go.* (a) `examples/collatz_closed_form.mind` emits the
     folded constant AND the loop, and both hash-identical across x86/ARM under
     the byte-identity gate. (b) The `2^101 − 1 → 3^101 − 1` identity round-trips
     through the >64-bit exact-integer path with zero silent overflow. (c) The
     evidence chain carries the `folded == run` equivalence and `mindc verify`
     rejects a tampered fold. Any leg red → the primitive stays un-shipped. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
  4. *Two independent prerequisites — both net-new (verified against `src/` 2026-07-10).*
     This is not a small extension of an existing pass; a code audit confirms **both**
     the values *and* the loop-analysis machinery are missing today:
     - **(P1) A big-integer tier — the hard blocker.** `3^101` / `2^101 − 1` are
       ~101–161-bit, past i64. There is NO compiler-native integer wider than i64:
       `DType` tops out at `I64` (`src/types/mod.rs:31-47`), the IR dtype enum too
       (`src/ir/compact/v2/types.rs:10-24`), the interpreter scalar is `Value::Int(i64)`
       (`src/eval/value.rs:110`), and an integer *literal* past the u64 range is a hard
       `"integer overflow"` parse error (`src/parser/mod.rs:3921-3923`) — so `2^101−1`
       cannot even be *written*. Worse, runtime `*`/`+` lower to bare `arith.muli`/`addi`
       with no `nsw`/`nuw` and no trap (`src/mlir/lowering.rs:1731-1733`), so they
       *silently wrap*; the only `checked_mul` in the tree is tensor-shape element-count
       math (`src/shapes/mod.rs`, `autodiff.rs`), never user arithmetic. A naive fold
       today would emit a *wrapped, wrong* constant with zero diagnostic. This is the
       mind-auditor "bare `*` on a wide type" silent-overflow class. **One genuine
       adjacency:** exact wide-integer arithmetic *is* already hand-rolled in `.mind` as
       radix-2^16 multi-limb crypto (`std/x509.mind`, `std/ecdsa_p256.mind`,
       `std/rsa_pss.mind`) — a reusable limb reference, but fixed-modulus and not wired
       into the type system, folder, or any loop analysis.
     - **(P2) A loop-recognition / scalar-evolution pass — also net-new.** There is
       NO SCEV / induction-variable / trip-count / loop-to-constant infrastructure:
       a grep for `scev|induction|loop.?collapse|closed.?form` across `src/` is empty;
       `src/opt/` is four files and `fold.rs` (135 lines) does leaf literal-constant
       folding only — it can't see a `while`. The sole `unroll` is determinism-driven
       reduction-kernel lowering (`src/mlir/lowering.rs:845`), orthogonal to this. And
       `examples/collatz.mind` is a naive runtime double-`while` (all i64, `:19-38`) —
       a *determinism demo*, the philosophical opposite of a collapsible loop; nothing
       there bootstraps the recognizer.
     Net ordering: **P1 (big-integer + exact-overflow) first**, then P2 (recognizer)
     on top. A `>64-bit exact-integer (bignum) tier` is therefore a prerequisite
     candidate primitive in its own right.
     > **Update — P2 recognizer SHIPPED (RFC 0024, `#[collapse]`).** The scalar-
     > evolution / loop-recognition pass described above is now built:
     > `src/opt/{scev,collapse,comptime}.rs` recognise and fold three loop shapes —
     > affine sums (S1), geometric powers (S2), and Q16.16 fixed-point iterations
     > (S3, e.g. cos→Dottie `0x0000BD35`) — each exact in `Z/2^64` or Q16.16,
     > byte-identical across substrates, prove-or-fail (`E2201`–`E2215`). The `>64-bit`
     > bignum tier remains out of scope (Collatz-`3^101` stays `E2205`), exactly as the
     > P1-first ordering anticipated. So the present-tense "grep is empty" note above is
     > the state *before* this landed, kept for the design record.
  *Companion runnable proof.* `examples/collatz.mind` already ships the *naive*
  deterministic iterator (the `deterministic ≠ predictable` LinkedIn anchor, float-
  free, bit-identical by construction). The closed-form example is the sibling that
  proves the *fold*: same orbit, computed as a constant, byte-identical to the run —
  the exact "verify to the last digit" story, now for a collapsed loop.
  *Boundary case — the Mandelbrot counter-example (why this primitive is NOT a
  "solve the loop" claim).* The Mandelbrot set is `M = {c ∈ ℂ : |zₙ₊₁ = zₙ²+c|
  stays bounded as n→∞}` — the SAME iteration-operator shape (iterate a map, ask
  about the orbit), but the opposite verdict. Three reasons it must be explicitly
  *out of scope*, and each one tightens the go/no-go above:
    (a) **No closed form, and provably so for membership** — `zₙ²+c` has no
        `3ᵏ·2ⁿ⁻ᵏ−1`-style algebraic collapse; boundedness is semi-decidable
        (escape is confirmable, membership is not). The loop-collapse primitive
        fires ONLY when a *proven* identity is supplied as a checkable rule; it
        never *searches* for one. Mandelbrot is the canonical case where no such
        rule exists — the fold correctly refuses.
    (b) **The iteration is over ℂ / floats** — squaring is `re²−im²+cᵣ, 2·re·im+cᵢ`,
        i.e. real multiplies. That puts it in the *Relaxed* FP tier, outside the
        integer/exact class the byte-identity gate covers. The Collatz orbit collapses
        *because* it is exact-integer; Mandelbrot's does not *because* it is float —
        a clean illustration of exactly where the wedge boundary sits.
    (c) **The honest product is the DEMO, not the fold** — a deterministic,
        fixed-iteration Mandelbrot escape-count renderer (`examples/mandelbrot.mind`,
        strict-`n`, strict tile bounds) is the *same species as `lorenz_f64.mind`*:
        a chaotic/complex map with a **hash-anchored (tamper-evident) trace** —
        the "deterministic ≠ predictable" anchor, one more public runnable proof.
        (Honesty: as a *strict-f64* example it pins on avx2 + run-to-run today; the
        neon leg is gated fail-closed under `pin_strict_fp` (no self-passing defer
        arm) and needs a committed strict-f64 aarch64 hash, same class as `dot-f32-v`
        — do NOT claim x86==ARM==GPU byte-identity for it until that lands (there is
        no GPU arm in the suite). The integer `galperin_pi` demo, by contrast, is
        avx2==neon by construction.) That is buildable today and worth doing; the
        closed-form *fold* is not, and claiming otherwise would be the open-problem
        overreach this entry exists to fence off.

  *Paired boundary case — Lorenz / RK2 (the float integrator that CANNOT fold, but
  DOES anchor the strict-reduction canary).* The Lorenz system, written in the same
  iteration-operator notation, is an explicit integrator step
  `xₙ₊₁ = xₙ + Δτ · A(xₙ)·xₙ` (explicit Euler, classifiable as Runge–Kutta order 2 —
  the two-stage `И²` correction term). It is the second, sharper example of the
  Mandelbrot class, and it adds one thing Mandelbrot does not:
    (i) **Same no-fold verdict, same reason** — chaotic orbit over ℝ/float, no
        closed form, so the loop-collapse primitive correctly refuses. Collatz folds
        *because* it is exact-integer with a proven identity; Lorenz does not,
        *because* it is float and chaotic. Determinism ≠ predictability: the orbit is
        unpredictable, yet the *computation* is bit-identical across x86/ARM/GPU under
        strict lowering (contraction off, pinned reduction order). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
    (ii) **It pins the strict-reduction-order canary concretely** — unlike Mandelbrot
        (`z²+c`, no integrator), Lorenz is an *integrator with a fixed stage count*.
        The number of `+`/`*` in the per-step reduction tree is exactly what the
        strict-FP tier must pin; **RK2 vs RK4 = different fixed reduction trees →
        different, but each individually byte-identical, canary hashes**. That makes
        it the clean illustration of "the fold refuses, but the *step* is still
        gated." `examples/lorenz_f64.mind` already exists (the public LinkedIn
        determinism anchor); this entry just names *why* it is the paired float
        example next to Mandelbrot. (Recent research independently arrived at the same
        example, noting C++ templates suit these "iteral" formulations — the same idea as
        our strict lowering: the iteration form fixes the reduction tree.)
  *Third paired boundary case — convergent iteration (cos → the Dottie fixed
  point; the case where the answer is KNOWABLE yet still un-foldable).* Iterating
  `x ↦ cos(x)` in the same operator notation converges, from **any** starting value,
  to the unique root of `cos(x) = x` — the **Dottie number 0.7390851332151607…**
  (Python-verified: starts 0, 1, 42, −100, 1e6, π all freeze to the same 17 digits;
  the start only changes how many steps to freeze, never the limit). It is a genuine
  attractor because the map is a *contraction* near the fixed point:
  `|cos′(0.739)| = |−sin(0.739)| ≈ 0.674 < 1`, so by the Banach fixed-point theorem
  the whole line is pulled to one point. It sharpens the boundary in two ways
  Mandelbrot/Lorenz do not:
    (i) **Knowable-but-not-foldable.** Unlike chaotic Lorenz, the limit here is
        *provably* determined (Banach) — yet the loop-collapse primitive **still**
        correctly refuses, because the fixed point is a *transcendental* value with
        no exact algebraic closed form to fold over. Determinism-of-the-orbit ≠
        closed-form: convergence is guaranteed, but there is no `3¹⁰¹−1`-style
        constant to substitute. Sharpens the go/no-go: the fold needs an *exact,
        representable* value **and** a proven identity — Banach convergence alone is
        not enough.
    (ii) **The cleanest angle-mode / environment-as-contract demo of all four.**
        The *same* `cos` iteration in **degrees** converges to a **different** fixed
        point — `0.9998477415310881…` (solving `cos(x°) = x`, Python-verified). Same
        operator, same "iterate to convergence," two different bit-exact limits,
        decided entirely by an angle-mode flag the environment usually leaves
        *implicit*. This is the concrete case for "the iteration form is a
        hash-anchored contract": angle mode, FP mode, and reduction order must be pinned **into the
        same hash** as the result, or "reproducible to the last digit" is a lie. RAD
        vs DEG = two contracts → two limits, each individually byte-identical. (A
        deterministic fixed-iteration `cos`-convergence demo, mode pinned into the
        trace, is buildable today — same species as `lorenz_f64.mind`.)
  *Fourth paired boundary case — Galperin's billiard-π (a DISCRETE exact-integer
  count that computes a transcendental — the bridge between the fold and render
  ends).* Two elastic balls on a half-line, big mass `M`, small mass `m` bouncing
  it against a wall; count the elastic collisions. Galperin's theorem (Regular &
  Chaotic Dynamics, 2003): with mass ratio
  `M/m = 100^(N−1)`, the total number of collisions is **exactly `⌊π · 10^(N−1)⌋`**
  — the first `N` digits of π. Python-verified here: ratios `1, 100, 10⁴, 10⁶, 10⁸,
  10¹⁰` give collision counts `3, 31, 314, 3141, 31415, 314159`. It is the sharpest
  case of the whole set because it sits *between* the two ends the other four split:
    (i) **The state transitions are exact integers (a collision count), yet the
        emergent quantity is transcendental (π).** Unlike Collatz (exact integer →
        exact integer), the *observable* is a rational-arithmetic simulation of a
        billiard whose collision total *encodes* π — the map is exact, the answer is
        not algebraically closed. So it is **foldable in spirit but not to a
        constant**: there is no `3¹⁰¹−1`-style closed form for "collisions at ratio
        R"; you must *run* the counter. The compiler can, however, prove the count is
        an exact integer computation (no rounding, phase-space unfolding = reflections)
        and hash-anchor that the run is substrate-invariant (tamper-evident, not
        cryptographically signed until RFC 0016 Phase C) — a determinism claim strictly
        stronger than Lorenz's, because there is *zero* float in the loop.
    (ii) **It is the public credibility anchor of the "deterministic ≠ predictable"
        wedge** — π is famously not predictable digit-to-digit yet fully
        deterministic, and here it *emerges from counting integer collisions*, the
        most tangible possible demonstration. Same family as `countpi.com` (STARGA's
        10-yr-old Pi-digit anchor) and `lorenz_f64.mind`. ⚠ **Correction (2026-07-10,
        mind-dev-verified):** an *exact-velocity* billiard sim is NOT i64-safe — exact
        elastic velocities are irreducible rationals whose denominator compounds to
        bignum (N=4 → 31313 bits), so only N=1 stays in i64. The exact sim is therefore
        **P1-blocked**; the closed form `⌊π/atan(1/k)⌋` needs `atan` (absent from std,
        `Relaxed`/libm even if added). So Galperin is the strongest *story* but is NOT
        buildable-today after all. The one clean strict-path demo today is
        `examples/mandelbrot.mind` (scaffolded, `mindc check` clean) alongside the
        already-shipped `lorenz_f64.mind`.
  Placement: Galperin bridges the foil and the headline — exact-integer like Collatz
  (no rounding), un-foldable-to-a-constant like the float cases (must run the loop),
  and the strongest public "determinism ≠ predictability" story of the five because
  the transcendental falls out of a pure integer count. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

  Net (ordering reflects the "do not do Collatz" guidance): the **headline** is the
  float/rounding cases — Mandelbrot (`z²+c`, no integrator) and Lorenz/RK2
  (chaotic integrator, fixed stage count) anchor the strict-reduction canary;
  cos-convergence (contraction → Banach fixed point) anchors the
  environment-as-contract (angle/FP-mode-in-the-hash) requirement. Each rounds
  every step and is *still* bit-identical across substrates — that is the moat.
  Collatz-101 (exact integer, proven identity → optional fold-to-constant +
  hash-anchored `folded==run` equivalence) is the **foil**: the easy provable end that needs no rounding, has
  no reduction order to break, and would compile identically everywhere trivially
  — so it shows where the wedge is *not*, and doubles as the motivating example
  for the *secondary* fold capability + the P1 bignum prerequisite. Shipping the
  float cases as the demo and Collatz as the labelled foil is the honest story;
  presenting Collatz as the flagship would advertise the one case that does not
  exercise determinism-under-rounding at all.

**Data Pipeline Connectors:**
- Seamless integration with data lakes and cloud platforms
- Connectors for popular databases (PostgreSQL, MongoDB, ClickHouse)
- Integration with feature stores (Feast, Tecton)

### Phased Rollout

**Phase 14.1 — Frontend Language and Developer Tools:**
- Enhanced language features for easier model development
- Full IDE support with syntax highlighting and auto-completion
- Integration of interactive notebooks for AI experimentation

**Phase 14.2 — Compiler Optimizations and Backend Support:**
- Extension of MIND's compiler to support advanced tensor optimizations
- Development of runtime support for distributed training
- Full support for cloud-based, multi-GPU, and distributed computing environments

**Phase 14.3 — Middleware Development:**
- Creation of MIND's API layer for inference and model serving
- Integration with data engineering frameworks (Kafka, Spark, etc.)
- Development of real-time serving APIs for production-ready AI models

**Phase 14.4 — Full-Stack Deployment and Ecosystem Integration:**
- Docker images and Kubernetes deployment support for MIND models
- Pre-trained models and ecosystem tools for end-users
- Full integration with CI/CD pipelines and cloud-native deployments

---

## Summary

These extended phases (10–14) guide MIND into the next major development era:
- richer SDK and examples,
- systems programming foundation (enum, struct, control flow, byte slices),
- formal benchmarks,
- early cloud compiler,
- enterprise-grade runtime,
- robust edge interfaces,
- and comprehensive full-stack AI framework capabilities.

Together they represent the roadmap toward **MIND v1.0** and production-ready adoption across multiple industries, enabling end-to-end machine learning from research to deployment.

---

## TRIZ-Driven Direction

This section captures the *criterion* against which roadmap items are evaluated, separate from the items themselves. It is direction-setting, not feature-generating. Every entry above is auditable against the Ideal Final Result below; every future entry should be too.

### Ideal Final Result (IFR)

> A developer writes governance and tensor logic at its natural level of abstraction. The compiler produces code that is provably safe under declared invariants, runs at the speed of unverified code, and requires no runtime checks the developer did not declare.

The IFR is *unreachable*. That is the point. It defines the gradient along which every roadmap decision should move, and it makes regression visible: any change that pushes the system away from this state is structurally suspect, regardless of how attractive it looks in isolation.

### Laws of System Development Applied to MIND

Five trajectories that govern how engineered systems evolve. Each suggests where to invest and where *not* to.

| Law | What it means for MIND | Status |
|---|---|---|
| **Uneven subsystem development** | One subsystem lags and gates the others | Frontend is fast (≤15.5 µs frontend stages). Tooling, IDE integration, diagnostics lag. Investing further compiler optimization yields less than investing tooling. |
| **Mono → bi → poly system** | Single → multi → many, with shared semantics | MIND is bi-system today (multiple targets via `mindc`). Poly-system goal: unified invariant semantics across MIND-language consumers, with cross-project contract verification. |
| **Increasing controllability** | Rigid → parameterized → automatic | `[invariant]` annotations are parameterization. Next stage: invariant *inference* under bounded conditions, not only assertion. |
| **Transition to micro-level** | Coarse mechanisms → fine-grained mechanisms | **Anti-pattern for MIND.** Statement-level configuration or runtime dispatch would break the compile-speed property. The micro-level transition is forbidden at the language frontend; if forced, it migrates to the runtime layer instead. |
| **Rhythm coordination** | Synchronization across subsystems | Q16.16 fixed-point already coordinates numerical rhythm across backends. Next stage: coordinating compile-time invariants with runtime evidence chains so consumers receive matched compile-time and runtime guarantees. |

### Separation Principles for Conflict Resolution

When two desirable properties conflict (e.g. *more invariants* vs *no compile-speed regression*), the design discipline is to separate the conflict rather than compromise:

- **Separation in time** — the property holds at one phase of the pipeline, not another (e.g. invariant verified at compile time, not re-checked at runtime).
- **Separation in space** — the property holds in one module or scope, not another (e.g. governance invariants on `governance/` paths, not on tensor kernels).
- **Separation in condition** — the property holds under one configuration, not another (e.g. debug-mode trace, release-mode silent).
- **Separation in scale** — the property holds at one granularity, not another (e.g. module-level feature gates, never statement-level).

This is the same separation discipline used by `[invariant]` conflict resolution in MIND-language consumers (see consumer-side governance roadmaps). It is *not* a 40-principles invocation. It is the small subset of TRIZ that has direct mechanical use here; the rest is left as catalog reference, not method.

### Anti-Patterns Made Explicit

- **Statement-level `cfg` or runtime dispatch in the frontend.** Violates compile-speed preservation. Any feature requiring it is rejected at design time, not after benchmarking.
- **Adding invariants without a separation strategy.** New invariants must declare *which separation principle* makes them coexist with existing ones. If none applies, the conflict is real and a redesign is required.
- **Driving design from the analogy.** TRIZ is a checklist for direction, not a generator. Features come from product needs and consumer pull; TRIZ filters them, it does not invent them.

### Runtime Layer (commercial runtime)

The frontend IFR above governs the compiler. The runtime layer has a *different* IFR with different optima — including one law that is explicitly inverted from the frontend rule. Both layers live in this repository and must stay coherent under both criteria.

**Runtime IFR.** Compiled MIND programs execute with bit-exact determinism across backends — realized today for deterministic-integer / Q16.16 lowering on CPU substrates (x86-`avx2` == ARM-`neon`) and for scalar IEEE-754 float on the strict path; cross-substrate vector-float and GPU determinism are the roadmap target — record verifiable evidence of every governance-relevant decision, and enforce declared invariants at zero overhead on the legitimate execution path. Failures degrade into sealed evidence rather than silent corruption. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

**Laws applied at the runtime layer.**

| Law | Runtime application | Status |
|---|---|---|
| Uneven subsystem development | Runtime backends evolve unevenly (CPU, GPU, accelerator). Slowest backend gates portability claims. | Invest in the slowest backend, not the fastest. |
| Mono → bi → poly | Runtime is poly today (multiple backends). | Next stage: unified evidence chain across backends so a program's evidence trail is backend-independent. |
| Increasing controllability | Runtime policy is largely compile-time-fixed. | Next stage: runtime-tunable severity tiers within a compile-time-bounded envelope (the envelope is immutable; the position inside it is configurable). |
| Transition to micro-level | **Inverted from frontend.** At runtime, instruction-level scheduling, branch hints, vectorization are appropriate and often required. The forbidden boundary is *crossing* a compile-time invariant, not *implementing* it efficiently. | Pursue micro-level wherever the legitimate path demands it; never let it weaken an invariant. |
| Rhythm coordination | Runtime emits evidence; compile-time consumers verify invariants against it. | The cycle closes only when both timescales agree on the schema and meaning of each evidence record. |

**Separation principles at runtime.**

- **Time** — compile-time verification vs runtime check vs runtime evidence record. Three phases, three different cost/value trade-offs. A property proven at compile time is *not* re-verified at runtime; that path has been replaced with evidence emission, not redundancy.
- **Space** — hot path vs cold path vs governance audit path. Hot path admits no overhead beyond the IFR; cold path admits diagnostic instrumentation; audit path admits full evidence-chain materialisation.
- **Condition** — release vs debug vs forensic mode. The same program produces different evidence detail under different modes; the compile-time invariants are unchanged.
- **Scale** — per-instruction, per-basic-block, per-module, per-program. Each scale has its own legitimate optimisation surface; mixing scales is a code smell.

**Runtime anti-patterns.**

- **Re-verifying at runtime what was proven at compile time.** Wasted overhead, no added safety, violates the IFR.
- **Silent failure paths.** Any failure that does not produce a sealed evidence record breaks the chain and the contract with governance consumers.
- **Backend-specific semantics leaking into program behaviour.** Determinism is a per-program property; backend differences must be invisible above the FFI boundary.
- **Performance regressions justified by future features.** The IFR demands zero overhead on the legitimate path *now*; deferred-cost arguments are rejected at design time.

---

## Phase 15 — Self-Hosting & AI-Era Language Efficiency

The frontend moat and the invariant/evidence/determinism core only
compound if the language can host itself and is optimised for the
metric that actually matters now: an AI writes the code, a compiler
must prove it, and the result must be reproducible without re-running
it. Phase 15 makes both explicit and tracked.

### Guiding principle (holds for every Phase 15+ feature)

**AI-era efficiency = minimise tokens-to-a-trusted-reproducible
artifact, never at the cost of the µs frontend.** Concretely the
product to minimise is:

```
(tokens to express correct intent)
  × P(the generator got it wrong)
  × (cost to detect it is wrong)
  × (cost to reproduce / audit the result)
```

C optimises only the first factor's runtime; dynamic languages
optimise only token count. MIND optimises the whole product. Any
feature that improves one factor by regressing the frontend envelope
(`.bench-baseline` one-sided **+10% regression** gate on the three headline
benches) triggers a worth-it review at design time — the same anti-regression
discipline already in force (a speedup never trips it).

### Deliverables — self-hosting bootstrap

1. **Stage-0 → Stage-1 → Stage-2 bootstrap.** Rust `mindc` (stage-0)
   compiles a MIND-sourced `mindc.mind` (stage-1); stage-1 compiles
   itself (stage-2). `stage1 == stage2` byte-identical is the
   self-hosting acceptance gate. Rust leaves the build path on pass.
2. **Native-ELF backend (NORMATIVE self-host path — `src/native`).** The
   pure-MIND front-end emits native ELF directly; the native-ELF fixed point
   is closed as of v0.10.0 (1 055 777 B, byte-identical). MLIR stays a
   downstream-interchange / exotic-chip-reach concern; the self-host bootstrap
   path uses the native-ELF backend. `IRModule` is the fixed point shared by
   both stages — it is not redesigned for self-hosting. Remaining: wire the
   pure-MIND SHA-256 to the `ir_trace_hash` PT\_NOTE emit, then delete
   `src/native` Rust backend.
3. **Pure-MIND std surface.** Growable `Vec`, `String` operations,
   order-deterministic `Map`, evidence-emitting file I/O. This is the
   long pole: a lexer/parser/symbol-table cannot be written without
   it. Scoped in **RFC 0005** (`docs/rfcs/0005-pure-mind-std-surface.md`)
   — five compiler intrinsics, everything else pure MIND, six-phase
   adoption ending in a self-hosted-lexer smoke test.
4. **Cross-module imports** (`use crate::x::y`) — already roadmap
   item 9 of Phase 10.6; restated here as a hard self-hosting
   prerequisite (a compiler is many files).

### Deliverables — pure-MIND dogfooding (Stage 4)

4b. **Pure-MIND MCP server over `mic@3` + evidence chain.** Reimplement the
   MCP tool-serving surface (starting with mind-mem) in pure MIND — no Python —
   using MIND's own protocols and formats end-to-end: `mic@3` canonical binary
   as the wire transport and the MAP epilogue's tamper-evident evidence chain
   (`trace_hash = sha256(emit_mic3(ir))`), so every tool call and response is
   byte-canonical and cryptographically tamper-evident — the property no
   JSON-RPC MCP has. A thin JSON-RPC↔`mic@3` bridge at the client edge keeps
   standard-MCP interop. Blocked-by the pure-MIND IO/JSON/HTTP stack (TLS
   client, HTTP semantics, evidence-chain HTTP layer) and the deterministic-IO
   substrate. **Ships behind FULL security review** (`mind-security-reviewer`:
   wire-format attacks, evidence-chain forgery, loader DoS, atomic ordering)
   **plus features hardening** — fail-loud validation at every boundary, no
   surface lands un-audited. The security bar for this surface is
   **perfect-hardened**: zero holes on the untrusted-artifact + JSON-RPC edge,
   gated by `mind-security-reviewer` plus independent external security scanning,
   and it lands only once the MIND core + deterministic-IO stack are
   production-complete.

4c. **`mic@4` — a MIND-research-evolved successor wire format.** Once
   `mic@3` is stable, turn MIND research's evolutionary-search (AB-MCTS) engine on the
   canonical IR encoding itself — fitness = **smaller + faster emit/parse**,
   HARD-GATED by every invariant `mic@3` guarantees: deterministic byte-canonical
   output, the emit→parse→emit fixed point, cross-substrate byte-identity, and
   `trace_hash` stability (the evidence chain must survive). Target a denser
   opcode / string-table layout and a faster codec than `mic@3` with zero loss
   of determinism or provenance. Ships behind a version bump (`MIC4_VERSION`), a
   `mic@3`↔`mic@4` migration, a full round-trip proof, and security review — a
   real speed/size win only if it beats `mic@3` on a measured corpus AND stays
   byte-identical (no fake wins).

### Deliverables — AI-era efficiency surface

5. **Token-efficiency as a first-class design constraint.** Every
   surface-syntax decision is evaluated by "how many tokens does a
   generator spend to express this *correctly*?" Terse-by-default;
   ceremony is a regression. Tracked as a review checklist item, not
   aesthetics.
6. **AI-era efficiency benchmark.** A published harness measuring the
   four-factor product above on a fixed task suite, reported per
   release alongside the frontend µs benches. The yardstick is
   defined by this metric, not SPECint.
7. **Deterministic concurrency model (RFC pending).** Structured,
   replayable, evidence-carrying parallelism. MIND today is
   deterministic-sequential; AI systems are inherently parallel, so
   this is the largest single gap between "efficient language" and
   "efficient language for AI systems." Prerequisite for any
   concurrent MIND program. Highest-priority new RFC.
8. **Index-refinement types (RFC pending).** Presburger-decidable
   refinements of the form `{x: T | lo <= x < hi}` over integer
   indices — SMT-free, so frontend-safe. Encodes tensor-shape bounds
   and governance ranges as types. (Flux-style; full SMT refinement
   is explicitly rejected as moat-incompatible.)
9. **Tensor layout + uniqueness annotations (RFC pending).**
   Type-level memory-layout (row/col-major, alignment) and
   Futhark-style uniqueness for in-place mutation proofs — the
   missing primitives for provably-aliasing-free GPU kernels. O(1)
   parse cost, single-bit IR flag.

### Sequencing

Items 3 + 4 are the long pole and gate everything else. 1 + 2 are
mechanical once 3 + 4 land (the backend mirrors the existing
`src/mlir/lowering.rs` structural-fold pattern). 5 is continuous
discipline from now. 6–9 are independent RFCs; 7 (deterministic
concurrency) is the highest priority because it gates both concurrent
MIND programs and the AI-era efficiency claim.

### Acceptance gates

- `stage1 == stage2` byte-identical; Rust removed from the documented
  build path.
- A non-trivial MIND program (target: the lexer/parser of `mindc`
  itself) compiles and runs through the self-hosted backend with
  cross-arch bit-identical output.
- The AI-era efficiency benchmark is published and tracked per
  release; no frontend headline-bench regression beyond the one-sided
  +10% gate (speedups always welcome) across all Phase 15 work.

---

## Phase 16 — CLI Agent Harness Stack

> **Full design: [`docs/rfcs/0013-cli-agent-harness-stack.md`](rfcs/0013-cli-agent-harness-stack.md)** (Draft). This section is the roadmap surface; per-tier design — including the Tier 2 TLS scope decision (pure-MIND vs named-C-crypto FFI) — lives in the RFC.

### Goals

Bring the MIND stdlib + runtime to the point where a Rust-class CLI
agent harness (streaming inference client, MCP protocol, tool
execution, terminal UI) can be built
in pure MIND end-to-end. This is a credibility target like the
mindc self-host: a non-tensor system that exercises general-purpose
capability the way Rust+tokio+reqwest+ratatui does today.

### Motivation

The v0.7.0 stdlib already ships the boring half (string/vec/map,
json/toml/regex, fs/process, cross-platform binary releases). What's
missing is the *network and concurrency* half — and a CLI agent is
the cleanest external dogfood target for that work. Each piece below
also unlocks downstream consumers independently: TLS unlocks any
secure I/O, async I/O unlocks the inference pipeline's serving layer, MCP
client unlocks tool-using MIND programs, TUI primitives unlock
operator-facing MIND tools.

### Design Decisions

**Pure-MIND, not FFI.** The whole point of this phase is to exercise
MIND's general-purpose surface. FFI-wrapping `libcurl`/`tokio`/`rustls`
would satisfy the demo but skip the language work. The acceptance bar
is the same as Phase 15 self-host: byte-identical builds, no
`unsafe` outside named FFI boundaries (libc syscalls only).

**Sequencing is dependency-driven.** TLS gates HTTP-as-anything-real;
async I/O gates streaming; both gate the agent. CLI parser, TUI, and
MCP impl are independent and parallelizable once those land.

### Current Status (verified against HEAD, v0.7.0)

| Capability                | Status                                  | Gap |
|---------------------------|-----------------------------------------|-----|
| CLI parser                | `std.string`/`std.vec`/`std.map` shipped; no `std.cli` | Build `std.cli` (arg parsing, subcommands, env binding) |
| JSON / TOML / regex       | `std.json`/`std.toml`/`std.regex` shipped (RFC 0005 Phase 2) | None |
| FS / process              | `std.fs`/`std.process` shipped          | None |
| Cross-platform binary     | Linux musl + macOS universal + Windows MSVC shipped (#225 closed) | None |
| `std.io`                  | Bare `stdin`/`stdout`/`stderr` only     | No ANSI / no TTY detection / no color |
| `std.net`                 | Raw POSIX TCP/UDP only (IPv4)           | **No HTTP, no TLS, no HTTPS** |
| Async I/O                 | RFC 0011 Phase A shipped (sync `ReplayScheduler` only) | Phases B–F deferred; real async I/O is the long pole |
| Streaming (SSE / chunked) | n/a                                     | Requires async + HTTP framing first |
| MCP protocol              | Not in tree                             | Build from scratch in MIND |
| TUI / ANSI / coloring     | Not in tree                             | Build `std.tui` (sequences + termios) |

### Deliverables

**Tier 1 — CLI surface & terminal control (parallelizable, ~1–2 weeks):**
- `std.cli` — flag parsing, subcommand dispatch, env-var binding, help generation; deterministic argv ordering
- `std.io` extensions — TTY detection (`isatty`), ANSI escape sequences (color, cursor, clear), `winsize` ioctl wrapper
- `std.tui` — termios raw-mode toggle, key-event reader, line editor primitive, frame buffer (minimal — no full ratatui clone)

**Tier 2 — TLS layer (the long pole, ~6–10 weeks):**
- Decision gate: pure-MIND TLS 1.3 vs FFI to a minimal crypto core (`ring` / `BoringSSL`). Pure-MIND fits the "exercise the language" goal but is a multi-quarter project; FFI to a named C crypto lib is a defensible compromise if scoped as the *only* FFI exception
- `std.tls` — TLS 1.3 client (server-auth only at first), ALPN, SNI, session resumption
- Acceptance: connects to a public HTTPS endpoint, verifies cert against system trust store, performs round-trip with byte-identical handshake transcript across runs given the same `ReplayScheduler` seed

**Tier 3 — HTTP client (~2–3 weeks after TLS):**
- `std.http` — HTTP/1.1 request builder, response parser, header handling, **chunked transfer-encoding decoder** (SSE rides on this)
- `std.http.sse` — `text/event-stream` parser sitting on chunked transfer; deterministic event emission
- Acceptance: streams a chunked response (e.g., a streaming `chat/completions`-style API with `stream:true`) end-to-end without buffering the full body

**Tier 4 — Async I/O (RFC 0011 Phases B–D, the actual blocker behind Tier 2/3):**
- Phase B — real executor (work-stealing or fixed-pool), still under the `Scheduler` first-class-value model from Phase A
- Phase C — async I/O primitives (epoll/kqueue/IOCP), `Future<T>` allocated via `GenRef<T>` per RFC 0010 §3.3
- Phase D — `Sender`/`Receiver` channels, `select`/`race`, structured task supervision
- Acceptance: a `ReplayScheduler` run of the agent reproduces byte-identical transcript across machines

**Tier 5 — MCP protocol (~3–4 weeks, can start after Tier 1):**
- `std.mcp.client` — JSON-RPC framing, capability negotiation, tool listing, tool invocation
- `std.mcp.server` — same surface from the server side, for MIND programs that *expose* MCP tools (mind-mem / mind-nerve become candidates)
- Typed tool bindings (2026-12-15) — `std.mcp.client` targets the current stateless protocol revision and keeps the earlier handshake as a compatibility mode. Each tool binding is generated from a schema that is pinned by version and digest, and a schema that changed after the pin is refused before the call. Arguments and results are checked against the pinned schema, and a tool error is a typed value. A tool call is an explicit external effect: a recorded response can be replayed, a live response is never claimed reproducible, and an effect that cannot be confirmed is reported as unknown. Acceptance of this bullet: a planted argument of the wrong type fails at compile time, a planted schema change after the pin is refused before the call, and a planted malformed result is refused; removing each check turns its test red. Based on recent research (verify claims, revision and artifact rights before reproduction).
- Acceptance: a MIND CLI calls a stdio MCP server, invokes a tool, and parses results — round-trip in pure MIND

**Tier 6 — Demo target: `mindcraft-agent`:**
- A Rust-class agent CLI: streaming inference client (HTTPS + SSE), MCP client, tool execution (`std.process` sandbox + `std.fs` scoped to a workdir), terminal UI, `--replay` flag using `ReplayScheduler` for deterministic playback
- Acceptance: byte-identical transcript across machines under `ReplayScheduler`; loads a remote LLM endpoint and an MCP server; works on Linux/macOS/Windows from the shipped cross-platform binaries

### Sequencing

Tier 1 + RFC 0011 Phase B start in parallel — both independent. Tier
2 (TLS) is the load-bearing long pole: nothing in Tier 3 ships
without it. Tier 4 Phases C/D are pre-req for the *deterministic*
streaming claim in Tier 3 acceptance. Tier 5 (MCP) can start as soon
as Tier 1 is in, but its acceptance test needs Tiers 2+3 for a real
HTTPS-backed MCP. Tier 6 is the integration sprint after all five
land.

Realistic earliest end-to-end: **mid-to-late 2027**, gated by the
Phase 15 self-host work landing first and the TLS scope decision.

### Acceptance Gates

- Every Tier deliverable ships with conformance tests in `tests/`
  and a worked example in `examples/`
- The mindcraft-agent demo runs on Linux musl, macOS universal, and
  Windows MSVC from a single source tree, with byte-identical
  `ReplayScheduler` traces verified in CI across all three OSes
- No FFI outside libc syscalls *unless* the Tier 2 TLS decision
  explicitly approves a named C crypto library, in which case that
  library is the only exception, named and version-pinned in the RFC
- Frontend µs benchmarks: no regression beyond +10% (one-sided) across all
  Phase 16 work (same gate as Phase 15)

### Out of Scope

- Full ratatui-class TUI framework (a minimal one is in Tier 1; rich
  widgets are a separate later effort)
- HTTP server (this phase is client-only; server is the inference pipeline's
  concern in Phase 12)
- WebSocket (not required for the SSE-based MCP/LLM demo; future RFC)
- HTTP/2 / HTTP/3 (HTTP/1.1 is sufficient for SSE; defer)
- Generic certificate-issuance / ACME / let's-encrypt automation

---

## AGI Integration

This repo is part of the broader STARGA AGI stack. The downstream
orchestrator's roadmap pins:
- Gap 3: Rule induction → .mind programs (compile + verify)
- Gap 8: Reasoning primitives (hypothesis, evidence, inference_step)
- Phase 10.5 is prerequisite for all AGI .mind modules

## Phase 17 — Numerical Research Surface (f64 completeness)

Gaps found while building a deterministic numerical research codebase entirely in MIND
(Gauss–Legendre quadrature, analytic bivariate jet propagation, and exact rational
combinatorics over an integer term ledger). Every item below was established
by compiling and running against `mindc 0.10.2`, with the observed error quoted. The
workload shipped in spite of all of them, so none is a blocker — each is a sharp edge that
forced a workaround, and each workaround is recorded so the fix can be validated against a
real consumer rather than a synthetic test.

### Status (2026-08-12)

Landed on the `--emit-shared` compile path (proven by build-and-run tests, not IR-shape
assertions):

- **17.4** — `const`-array executable lowering. `ConstArray` registers its base as a
  `Tensor{i64}`; `ArrayLoad` recovers the element type + `index_cast`s the subscript so the
  enclosing binop resolves. The element type is *derived* from the declaration — no IR-node
  field, no `mic@3` wire change. `f64` `const`-array **definitions** fail closed (the i64 heap
  would silently zero them; `f64` aggregates are 17.3). Gate: `tests/const_array_run.rs`
  (`psi_sum`=16, `w_weighted`=300).
- **17.5** — scalar `f64` `sqrt` → the IEEE correctly-rounded `llvm.intr.sqrt`. **`sqrt` is now
  a reserved builtin name (E2031)**: a user `fn sqrt` is rejected at check-time. One name, one
  meaning — an LLM (or reader) can assume `sqrt` is always the intrinsic, with no whole-program
  resolution rule, and both failure modes of a name clash (silent shadow, duplicate
  `func.func @sqrt`) become unreachable rather than fixed.
- **17.3** — `__mind_bits_to_f64` / `__mind_f64_to_bits` / `__mind_conv_f64` registered.
- **17.6** — `std/detmath.mind`: pure-`f64` minimax `exp`/`log`/`sin`/`cos`/`pow` with a pinned
  fold order, `det_sqrt`, and a value-oracle KAT.
- **Bonus silent-miscompile** caught by the value-oracle: `f64` `!=` lowered `fcmp one`, so
  `NaN != NaN` was wrongly `false`. Fixed to `une` (`==` stays `oeq`).

**Partial-domain policy (general, applies to every future `f64` builtin with a restricted
domain).** IEEE fixes *that* an out-of-domain result is a NaN but not *which* bit pattern, and
the default qNaN differs across substrates (x86 sets the sign bit, ARM does not). A raw
`sqrt(-1.0)` whose bits reach an evidence hash would therefore break byte-identity. The rule:
a deterministic wrapper canonicalises out-of-domain inputs to one pinned qNaN
(`0x7FF8000000000000`), built via the `__mind_bits_to_f64` reinterpret; the valid-domain result
is already correctly-rounded and bit-identical everywhere. `std/detmath.det_sqrt` is the
reference. The bare `sqrt` intrinsic is the fast, IEEE-standard form for the certified domain.

**Meta-lesson.** The dominant Phase-17 bug class is *deterministic wrongness* — integer ops on
`f64` bit patterns produce identical wrong bytes on every substrate and pass keystone +
cross-substrate byte-identity, which check sameness, not correctness. A **value-level oracle**
(known results to a stated ulp bound, cross-checked once against an independent reference then
pinned) is a first-class gate here, alongside byte-identity — it is what caught the `!=`
miscompile.

**Landed (2026-08-12), all proven on the actual `mindc run` consumer path (clean rebuild +
run-path repro + expected exit semantics — the standing RH-consumer verification gate):**
17.1 cross-module `f64` signatures, 17.2 `f64` param-init inference, 17.7 emit-evidence over a
resolved project + `evidence_chain.parent`, and 17.8 application-namespace MAP keys (plus the
`lib`-reserved diagnostic, `--emit-ir` `f64` rendering, and `mindc test` exit-non-zero). Gates:
keystone 7/7, `cross_substrate_identity` 24/24 (no reference-hash drift), the self-host cascade
(mic3_flip / oracle-parity / self_host_loop / native-ELF) re-frozen for the `std/io.mind`
addition, the detmath value-oracle, and two adversarial reviews (compiler correctness +
evidence-chain security, both PASS_WITH_NOTES — the security notes fixed fail-closed).

**Correction to the prior status.** 17.4/17.5 were reported "live on `--emit-shared` but not on
the `mindc run` path." That was a measurement artifact: a `… | tail; echo $?` shell pipe captured
`tail`'s exit code, not `mindc`'s. `mindc run` emits its object through the SAME MLIR pipeline as
`--emit-shared`, so 17.4 (`const` array) and 17.5 (`sqrt`) are correct on the run path (a 90-row
`const` + `f64 sqrt` project → correct exit). The `cross-module-imports` "plain-sibling `use`"
report was the 17.1 hard failure, now fixed. The JIT/runtime fail-loud landed.

**Honest follow-ups (tracked, none RH-blocking):** the self-host compiler mirror for cross-module
`f64` in `main.mind` (keystone stays green without it — the self-host compiler is single-unit
all-`i64` and never exercises cross-module `f64`); the caller build cache key does not yet include
imported callee signatures (a callee-signature change with byte-identical caller source is a stale
hit — clean builds unaffected); deterministic numeric stdout printers (`print_i64` /
`print_f64_bits`) are deferred — digit extraction needs `while`, so they cannot live in
`std/io.mind` (which is contractually while-free / minimal-parseable, enforced by
`tests/fmt_idempotence.rs`); they belong in a `std-surface`-tier fmt module, and separately,
calling an `std` function via `use std.io::…` does not yet link into a `mindc run` binary
(pre-existing std-linking limitation — inline-copy or `--emit-shared`+FFI work today);
`--emit-ir` still renders an `f64` function *body* as a top-level `const.i64 0` stub (display-only;
the compiled code is correct); and `examples/detmath_kat` `main()` returns 1 at HEAD (a pre-existing
KAT vector, independent of this batch — old and new binary identical).

### Priority order

If these are taken in sequence, this is the order that unblocks the most consumer code per
unit of compiler work:

1. **17.4 — `const` array executable lowering.** Highest value by a wide margin. It is the
   only item whose absence forces *generated source*: without it an N-row integer table
   becomes N-branch `if` chains, which is roughly 1100 lines of noise for a 90-row table
   and a measurable architecture-scanner `redundancy_q16` cost. The IR paths already work, so the
   remaining work is confined to executable lowering.
2. **17.1 — cross-module `f64` signatures.** Unblocks module structure for every numerical
   program; today they must all be single-file.
3. **17.2 — `f64` parameter-init inference.** Small fix, removes a workaround that is
   currently load-bearing, and closes a silent-miscompile class.
4. **17.5 — scalar `f64` `sqrt`.** Small and self-contained.
5. **17.6 — `std/detmath`.** A working strict-path `exp`/`log` pair already exists in a
   consumer and can be upstreamed rather than written fresh.
6. **17.3, 17.7, 17.8** — larger or lower-frequency.

Each item states its own acceptance gate. Prefer gating against a real numerical consumer
over a synthetic test: 17.4 in particular is currently covered by an IR-shape assertion
(`tests/std_surface_array_literals.rs`) that passes while the construct cannot be built,
which is exactly how the gap survived.

### 17.1 — `f64` cannot cross a module boundary

An imported function with an `f64` parameter is typed `(i64) -> i64` at the call site:

```
%1 = func.call @to_i(%0) : (i64) -> i64
error: use of value '%0' expects different type than prior uses: 'i64' vs 'f64'
```

An `f64` return feeding a loop-carried binding fails the same way. Inference only succeeds
when the argument is itself another cross-module call, which makes the working cases look
arbitrary. Consequence: every float program must be a single file — the same wall
`examples/mindc_mind/main.mind` hits, and the reason it is one 24.9k-line file.

**Deliverable:** propagate declared parameter and return types across the module-resolution
boundary instead of defaulting to `i64`. **Gate:** a two-module project where module A
exports `fn f(x: f64) -> f64` and module B calls it with a literal, a local, and a
loop-carried value, all producing correct results.

### 17.2 — `let mut` initialised from an `f64` parameter is inferred as `i64`

```mind
fn legp(n: i64, x: f64) -> f64 {
    let mut pk: f64 = x;          // becomes i64 once pk is loop-carried
    while k < n { pk = ...; }
}
```
lowers to `%12 = arith.addi %1, %11 : i64` where `%1` is the `f64` parameter, and the
explicit `: f64` annotation is ignored. Initialising from a *literal* is fine; the trigger
is a bare parameter reference that later becomes a loop-carried block argument. The
workaround is to write `x * 1.0`, which is the exact identity on every finite double but
should not be necessary. Note this failed loudly here only because the operand types
disagreed — for an `i64`-compatible operand pair the same path would silently emit integer
arithmetic, so this is a latent silent-miscompile class.

**Deliverable:** honour the declared type when seeding a loop-carried binding.
**Gate:** the reduced case above compiles and returns the `f64` result.

### 17.3 — no `f64` aggregates

An `f64` struct field fails to lower (`llvm.store %f64 ... : i64`); there is no `f64` `Vec`,
array, or heap slot; and `__mind_f64_to_bits` / `__mind_bits_to_f64` / `__mind_conv_f64`
exist but are absent from `STD_SURFACE_INTRINSICS`, so the build backend cannot emit them.
`f64` is therefore reachable only as a scalar SSA value. Every float table in the consumer
became a constant function and every float aggregate a set of loop-carried scalars.

**Deliverable:** either `f64` struct fields and a typed `f64` vector, or (much cheaper)
register the bit-cast intrinsics on the cross-backend surface so an `f64` array can be
built on the existing i64 heap. **Gate:** store and reload 1000 `f64` values bit-identically.

### 17.4 — a module containing a `const` array fails to lower

```mind
const PSI: [i64; 6] = [1, -3, 2, -6, 4, 18];
pub fn main() -> i64 { ... PSI[i] ... }
```
```
error: MLIR lowering failed: missing type information for value ValueId(5) while lowering binop
```
Removing the `const` line makes the identical file build and run. The construct works on
the IR paths — `--emit-mic3`, `--emit-evidence` and `mindc test` all handle it, and a
1620-value table round-trips exactly through a mic@3 artifact — so only executable lowering
is missing. `tests/std_surface_array_literals.rs` asserts the IR instructions appear but
never builds to a binary, which is why the gap is uncovered.

This is the highest-value item here. It is what forced the consumer to encode a 90-row
integer ledger as eleven ~90-branch `if` chains: ~1100 lines of generated source in place
of eleven `const [i64; 90]` declarations, and a measurable architecture-scanner `redundancy_q16` cost
(9916 → 9571).

**Deliverable:** lower `ConstArray` / `ArrayLoad` through to the executable backend.
**Gate:** a build-and-run test, not just an IR-shape assertion.

### 17.5 — scalar `sqrt` is not wired for `f64`

`sqrt(2.0)` lowers as `func.call @sqrt(%x) : (i64) -> i64` and fails. `sqrt` is listed as a
strict-safe builtin (IEEE correctly-rounded) in `src/ir/fp_mode.rs`, so the classification
is right and only the scalar lowering is missing.

**Deliverable:** lower scalar `sqrt` on `f64` to `math.sqrt` / `llvm.intr.sqrt`.

### 17.6 — no deterministic transcendental tier

`exp`, `log`, `log2`, `log10`, `pow`, `sin`, `cos`, `sigmoid` are correctly listed in
`NONSTRICT_BARE_BUILTINS`: they lower to the host libm, are not correctly rounded, and are
not byte-identical across libm implementations, so a module calling one cannot honestly
attest `fp_mode: strict`. That classification is doing real work — it is fail-closed and it
is right. But today the only alternative is for each consumer to reimplement the functions,
which is exactly what happened here: a strict-path `exp` (base-2 argument reduction,
degree-15 Horner on exact reciprocal factorials, exact power-of-two rescale) and `log`
(binary reduction plus the odd atanh series), both built from `+ - * /` alone and both
matching glibc to ≤ 1 ulp over the exercised range.

The control experiment is worth recording because it shows the gate is genuine: the
consumer attests `fp_mode: strict` and passes
`mindc verify --require-strict-fp --require-deterministic` (RC 0); an otherwise identical
build with a single host-libm `exp()` call attests `relaxed` and is rejected (RC 1).

**Deliverable:** a `std/detmath.mind` offering strict, range-reduced, reproducible
`exp`/`log`/`pow`/`sin`/`cos`/`sqrt` with a stated per-function accuracy contract, so that
determinism does not cost every numerical consumer its own kernel.
**Gate:** cross-substrate byte-identity (x86 `avx2` == ARM `neon`) on the new surface, plus
a published ulp bound per function.

### 17.7 — evidence emission does not see a multi-module project

`--emit-evidence` is a top-level single-file flag, so it cannot resolve local `use`
imports (`error[type-check][E2003]: unsupported call to ...`), and `mindc build` has no
`--emit-evidence` of its own. A multi-module project therefore cannot be anchored as one
artifact without first concatenating its sources into a synthetic single file.

**Deliverable:** `mindc build --emit-evidence <PATH>` over the resolved project.

### 17.8 — smaller sharp edges

- **`lib` is effectively a reserved module name.** `lib.mind` + `use lib;` fails with
  `E2003: unsupported call`, while the byte-identical file under any other name resolves.
  Silent and expensive to diagnose; it should either work or be diagnosed by name.
- **`mindc test` exits 0 on a file with no `#[test]`**, printing `running 0 tests /
  test result: ok`. Any CI gate built on it must assert `[1-9]+ passed` rather than trust
  the return code. Worth an explicit non-zero exit or a `--require-tests` flag.
- **`--emit-ir` renders `f64` function bodies as `const.i64 0`.** The mic@3 binary does
  carry the float constants — changing one literal changes `trace_hash`, and the first
  differing byte is in the body — so this is a pretty-printer gap, not a serialization
  gap. It makes float programs undebuggable at the IR layer and makes the attestation look
  weaker than it is.
- **The mic@3 MAP key set is closed** (`evidence.rs` `build_evidence_entries` hardcodes 13
  keys) while the mic@2.1 spec explicitly permits non-reserved application namespaces
  (`org.example.*`). Either implement the spec's permission or amend the spec, so consumers
  are not left choosing between an unimplemented spec clause and a private dialect.

## Phase 18 — Local-Learning IR (proposal, not yet scoped)

**Status: evaluated, not built.** Recorded here so the reasoning survives; the open
questions at the end must be answered before this gets a milestone.

Today the compiler differentiates (`src/autodiff/`, `differentiate_function`, deterministic
gradient IR) but has **no learning-rule surface at all** — nothing consumes the gradient IR
as a training algorithm. The proposal is to let the same forward graph lower either to
conventional backpropagation or to a *local* update rule, where the weight update for a
layer depends only on adjacent state:

```
deps(dW_l)  ⊆  { x_{l-1}, x_l, e_l, W_l }        e_l = x_l - f(W_l x_{l-1})
```

and to have the compiler **prove** that containment rather than assert it.

### What is actually defensible here

Locality checking on its own is not a moat. It is a reachability query on a dataflow
graph, and any framework with a graph-rewrite pass can print `NONLOCAL_WEIGHT_ACCESS=false`
in an afternoon. What is not reproducible in an afternoon is the combination this repo
already owns: the property proved on the **emitted artifact** rather than on source,
bit-identical across substrates, with the result anchored into the mic@3 `trace_hash`.
"Our source is local" is a claim. "This binary's update rule provably touched only
`{x_{l-1}, x_l, e_l, W_l}`, and here is the tamper-evident hash" is a certification.

That distinction only pays if someone needs the certification. The candidate buyers are
narrow and should be named honestly rather than assumed: neuromorphic and crossbar targets
where locality is a physical constraint rather than a preference; on-device and federated
training, where "the update provably used no non-local information" is a privacy-adjacent
property; and third-party auditors. Absent one of those, this is a demo feature.

### Why it fits the wedge better than it first appears

Predictive-coding-style learning has a reproducibility problem — accumulation order in the
error settling loop, and asynchronous relaxation. The Q16.16 deterministic tier removes
exactly that class of problem: fixed-point accumulation is order-independent under the
pinned reduction, so the settling loop is reproducible by construction rather than by
convention. Note also that in exact fixed-point a data-dependent stopping threshold is
still deterministic — comparisons are exact — so it costs predictable wall-clock, not
bit-identity.

One naming discipline is load-bearing: **never write "iterate to convergence."** Say
*K-step relaxation* and put `INFERENCE_ITERS = K` in the certificate as program semantics.
A convergence claim is unfalsifiable at the artifact level; a step count is checkable.

### The mechanism already exists and is proven

This does not need a new certification primitive. `fp_mode` is the existing template: a
body scan classifies the module, the classification rides in the evidence MAP, and
`mindc verify --require-strict-fp` is a fail-closed gate. That gate was validated
end-to-end against a real consumer — a numerical codebase attests `strict` and exits 0,
while an otherwise identical build with one host-libm call attests `relaxed` and exits 1.
A `learning_locality` classification with `--require-local` is the same shape: a taint
analysis over the update body plus one fail-closed flag.

**Hard dependency:** the mic@3 MAP key set is closed (`build_evidence_entries` hardcodes
thirteen keys), so there is nowhere to put `learning.*` fields today. Phase 17.8 must land
first. Phase 17.3 (f64 aggregates) is also on the path — per-layer error state needs an
array.

### Sequencing, and what NOT to build

1. **Local-learning IR in the compiler.** The only place the proof can live. Reuses the
   existing autodiff IR and evidence chain. Everything else certifies nothing without it.
2. **A separate learning-rules library** — *defer.* Incubate as examples first. A new
   repository before the IR exists is sprawl.
3. **Error-driven compute scheduling** (allocate compute ∝ prediction error) — **do not
   build.** It makes execution order data-dependent, which points directly at the
   cross-substrate byte-identity canaries that are the wedge. It would spend a large budget
   re-proving determinism for a speculative throughput win. Farthest from the wedge and the
   only item on this page that actively threatens it.

Keep the surface thin: one IR dialect, not a zoo of learning rules. The wedge is
determinism, not learning theory, and this proposal is worth taking only for as long as it
stays a *certification* story rather than an ML-framework story.

### Open questions before scoping

- Which buyer, concretely? Without one named, this stays a proposal.
- Does the locality taint analysis survive lowering, or only hold at IR level? The claim is
  worth nothing if it is proved before the pass that could violate it.
- Relationship to the patent-pending compiler-integrated-autodiff surface —
  this reads as a continuation rather than net-new, and that should be confirmed before any
  public description.

### 18.2 — Prediction precommitment: a runtime-log property, not a compiler one

A broader proposal argued for an ecosystem-wide prediction/error substrate whose most
distinctive element is **precommitment**: commit `H(prediction, confidence, state)` *before*
observing, then prove the prediction was not edited in hindsight. Evaluated here because
the conclusion is a boundary, and boundaries are worth writing down.

**It does not belong in the compiler.** mic@3 attests compile-time artifact bytes; an
agent's prediction is a runtime event that does not exist when the artifact is sealed. The
compiler cannot attest what a system will later predict. Precommitment belongs where the
ecosystem already keeps append-only hash chains, not here.

The compiler's real contribution is narrower and worth stating: compiling the *commitment
machinery* — a deterministic, byte-identical verifier with no-clock, no-rand preimages — so
that every consumer verifies commitments with the same bits. That is substrate, not
precommitment.

**Prerequisite, currently vapor.** `evidence_chain.parent: Option<[u8; 32]>` exists in the
library (`src/ir/compact/v3/evidence.rs`) but `src/bin/mindc.rs:1537` passes `None`
unconditionally, so artifacts cannot be chained from the command line at all. Nothing
should be designed on top of artifact chaining until that is real (Phase 17.7/17.8).

**It is commit-reveal, and it stays trivial unless two specific problems are solved.**
Hashing a record before writing the next one proves nothing, because the committer controls
the log:

- **Ordering without clocks.** MIND is deliberately clockless, so "commit happened before
  observation" has no timestamp to lean on. The only honest mechanism is positional — the
  commitment occupies chain position N and the observation enters at N+1 — with the chain
  head anchored somewhere the predictor cannot rewrite. A purely self-hosted chain proves
  *sequence*, not that the whole chain was not regenerated after the outcome was known.
- **Equivocation.** A system can commit fifty predictions and reveal the one that landed.
  The scheme is worth nothing unless every commitment must be revealed, or the chain is
  invalid. Non-selective disclosure is the entire game.

The one property that would be genuinely hard to copy is binding the committed `state` to a
**bit-reproducible deterministic state hash**, so a verifier re-derives the preimage instead
of trusting it. That is the piece an ordinary Merkle-log product cannot claim, and it is the
only part that actually needs this compiler.

**A motivating example from a real consumer, including its failure.** A research repository
in this ecosystem already practises precommitment by convention: it freezes a computed value
to disk *before* comparing it against a published target, and records
`FROZEN_BEFORE_COMPARE: true` in the artifact. That claim is unverifiable — it is a boolean
the writer set. And it has already drifted in practice: the same artifact records the
quadrature orders it was produced with, and they do not match the defaults of the committed
code that allegedly produced it, so the file came from an uncommitted invocation. The
discipline was real and the researcher was honest; the *evidence* was not checkable. That is
precisely the gap worth closing, and precisely why hashing a blob does not close it.

**Shape: a specification with pinned cross-implementation test vectors, not a shared
repository.** A library spanning eight repositories fails badly — version lockstep across
the fleet, a dependency hub every release gates on. A spec (preimage layout, chain rules,
vectors) fails softly: implementations drift, but shared vectors *detect* drift, whereas
coupling is structural. This is the mic@3 pattern and it is already known to work here.

**Firewall — do not cross it.** The governance layer's E4 (non-causal separation) states that structural admissibility must not
enter the optimization loop: no gradient, no reward, no penalty term, separate evidence
stream, no action identifiers — "the moment a structural boundary becomes a metric, it
ceases to function as a boundary." Prediction confidence must therefore never confer
governance authority. A system may not argue that high confidence justifies relaxing an
invariant. Predictive machinery answers *was the world model accurate*; governance answers
*did the system remain legitimate*. Those two questions stay in separate evidence streams,
permanently.

---

## Phase 19 — Cross-Chain Evidence Anchor (the six chains do not compose)

**Status: gap identified 2026-08-26, not scoped.** This is the highest-ranked
non-compiler gap in the ecosystem audit. It is not a new subsystem — it is the
composition layer over six mechanisms that already ship.

### The gap

Every layer of the ecosystem independently answers "what survives transformation,"
and every one of them answers it correctly and in isolation:

| Layer | Anchors | Mechanism |
|---|---|---|
| `mind` compiler | identity of an **artifact** | `trace_hash = mini_sha256(emit_mic3(ir))` on canonical mic@3 bytes (RFC 0016/0021) |
| Agent kernel | identity of a **decision** | routing lineage + `kernel.replay` |
| `mind-mem` | identity of a **belief over time** | governed blocks, provenance chain, contradiction scan |
| Governance layer | identity of a **constraint** | I1–I9 invariants plus extensions E1–E6, SOP-5 `spec_hash` binding, witness chain |
| `mind-nerve` | identity of an **intent→capability route** | governed route table, attestation envelope |
| Architecture scanner | identity of **structural health** | authenticated session evidence log (the scanner's own log, not MIND signing) |

Six chains, six roots, **zero cross-links**. No artifact today can prove the
conjunction:

> *this binary, produced by this decision, under these constraints, consistent
> with these beliefs, routed by this rule, at this structural health.*

That conjunction is what a regulated buyer actually procures. Each individual
chain answers a question nobody asked in isolation.

### Why this is the natural next move rather than a new bet

Nothing here needs to be invented. Every input already exists as a stable hash
emitted by shipping code. What is missing is a **composition record** binding
them, and a verifier that re-derives it. The cost is in the seam, not the
primitives — which is precisely the profile of work worth doing.

### Shape — a spec with pinned vectors, not a shared library

Same conclusion as the Phase 18 precommitment analysis, for the same reason: a
library spanning six repositories fails badly (version lockstep across the fleet,
a dependency hub every release gates on); a spec fails softly (implementations
drift, shared vectors *detect* the drift). This is the mic@3 pattern and it is
already known to work in this ecosystem.

Proposed surface:

- A **composite preimage** — an ordered, canonically-serialized tuple of the six
  member hashes plus a chain-format tag. No clock, no randomness, no map
  iteration order (the governance layer's evidence-preimage discipline applies verbatim).
- `anchor_hash = mini_sha256(composite_preimage)`, carried as an **additive**
  mic@3 MAP key so unsigned artifacts stay byte-identical and no `mic@N` bump
  is required.
- **Partial anchors are first-class.** A compile with no agent-kernel decision above
  it must produce a valid anchor over the members that exist, with absent members
  explicitly recorded as absent — never silently omitted, never zero-filled.
  A schema that can only express the full six is a schema nobody can emit.
- A verifier that re-derives each member hash from its own chain and fails closed
  on any mismatch. Re-deriving is the whole point; accepting a member hash on
  faith reduces this to a manifest.

### Firewall — do not cross it

The governance layer's **E4** (non-causal separation) holds: structural admissibility must not enter the
optimization loop. The composite anchor is an evidence artifact, not a score.
It must never be reduced to a single quality number, and a high anchor coverage
must never confer authority to relax an invariant. Six chains agreeing is not
permission.

### Open questions — answer before this gets a milestone

1. **Ordering and absence.** Is the member tuple positionally fixed (absent =
   explicit sentinel) or tag-keyed? Positional is simpler to hash; tag-keyed
   survives adding a seventh layer. This decision is load-bearing for wire
   stability and cannot be deferred to implementation.
2. **Who emits.** `mindc` is the only member that sees the artifact, but it does
   not see the agent-kernel decision or the mind-mem belief state. Does the anchor get
   emitted at compile time with the members available and *extended* later, or
   assembled by a separate tool at release time? An extendable chain is more
   useful and much harder to keep deterministic.
3. **Cross-repo hash-format drift.** The six mechanisms do not currently agree
   on a hash function or an encoding (`mini_sha256` here, HMAC-SHA256 in
   the architecture scanner, ECDSA-backed witnesses in the governance layer). The spec must pin one
   composite format without forcing six migrations.
4. **Does anyone buy it.** Same honesty test applied to Phase 18: name the
   buyer who needs the *conjunction* rather than one chain, or this is a demo
   feature. Candidates to validate rather than assume — regulated-industry
   procurement, third-party audit, and supply-chain attestation regimes.

**Depends on:** the RFC 0016 operational last mile (below) — an anchor over
unsigned members is tamper-evident, not attributable.

---

## Phase 19.1 — Signing: the operational last mile

**Status: capability shipped, operations not — scoped 2026-09-02 (architecture seat), in flight.**

What ships today: RFC 0016 Phase C with the flagship scheme
`pqc-hybrid-ml-dsa-87-slh-dsa-256s` (ML-DSA-87 AND SLH-DSA-SHAKE-256s, both legs must
verify, non-degradable verifier). Seeds enter only through `MIND_EVIDENCE_MLDSA87_KEY`
and `MIND_EVIDENCE_SLHDSA_KEY`; signing is deterministic (no RNG at sign time); the
signature is metadata after the MAP sentinel, so unsigned artifacts stay byte-identical
and the keystone gate never compiles a PQC crate (`evidence-mldsa` / `evidence-slhdsa`
are off by default). `mindc verify --require-signed` and the pinned-signer allowlist
(`--signer-pubkey`, both legs required for the hybrid) are fail-closed.

What does not ship is process and CI, not cryptography. The three deliverables, with
the design decisions taken and the hazards each must not fall into:

- [ ] **A. Offline keygen + custody** — `mindc keygen --scheme pqc-hybrid-ml-dsa-87-slh-dsa-256s`
      draws the two seeds from the OS CSPRNG (the single place randomness is permitted;
      offline machine only) and writes the seeds (mode 0600, never overwritten) plus the
      PUBLIC anchor `trust-anchor.toml` (`schema`, `scheme`, `epoch`, `key_id` =
      SHA-256(scheme‖ML-DSA-87 pk‖SLH-DSA pk), both pubkeys, `created`, `supersedes`).
      Key derivation stays in the one Rust crate that already derives pubkeys — no
      second implementation in a script. Custody: split seed in physical custody, two
      encrypted offline copies; `mindc keygen --anchor-from-env` re-derives the anchor
      from restored seeds and must byte-match. Rotation = a new epoch whose anchor names
      `supersedes`; archived anchors stay in `trust/archive/` so old signatures remain
      verifiable; revocation = a `revoked` date on the archived anchor plus the DNS
      record update (machine-checkable, not a prose statement). The tag namespace must
      be protected before the first ceremony (a `v*` tag ruleset and required reviewers
      on the `release` environment are repo settings the runbook applies with `gh api`).
      Runbook: `docs/release/SIGNING_CEREMONY.md`.
- [ ] **B. Published trust anchor with independent distribution paths.** The trust
      root belongs to the entity, not to a product site: signer identity
      `starga-inc/mind-signing/epoch-N`, anchor served from `star.ga`, never from the
      artifact origin (GitHub Releases). Three paths, checked together, mismatch =
      failure: (1) PRIMARY — a public append-only transparency log: the anchor file's
      SHA-256, and later every release `SHA256SUMS.sig`, is recorded as a Rekor entry
      (anonymous upload, no secret; the PQC signature is logged as an opaque blob and
      verified by `mindc`, since ML-DSA/SLH-DSA are not first-class there) and the
      finalize gate verifies the INCLUSION PROOF, so a swapped anchor or a re-signed
      manifest cannot erase its history and every signing event is third-party
      timestamped; (2) CANONICAL STATEMENT —
      `https://star.ga/.well-known/mind-signing-keys.json` over TLS, its SHA-256 also
      committed as `trust/mind-release-signing.toml` in-repo so both must be forged
      together; (3) FINGERPRINT — DNS `TXT star.ga`
      `"v=mindtrust1; epoch=N; scheme=…; key_id=<hex>"` (a 2 592-byte pubkey does not
      belong in DNS; the record pins the `key_id` only; DNSSEC coverage of `.ga` is
      checked and recorded in the runbook). Precondition the ceremony must verify and
      record: `star.ga` DNS/hosting and the `star-ga` GitHub org must not share a
      credential root — if they do, the log is load-bearing and the other two are
      cosmetic. Decision 2026-09-02 (architecture seat + operator).
- [ ] **C. Signed-reproduction release gate.** Releases ship tarballs, so the signed
      object is the release manifest: `mindc sign-manifest SHA256SUMS` (offline, by the
      operator) and `mindc verify-manifest SHA256SUMS SHA256SUMS.sig --trust-anchor …`
      over a domain-separated preimage (`MIND-RELEASE-MANIFEST-v1`), AND-combined,
      `key_id` and `scheme` must equal the anchor's. Two-phase release: CI builds every
      target reproducibly (pinned toolchain, `SOURCE_DATE_EPOCH`, path remapping,
      deterministic tar), a `reproduce` job rebuilds each target on a DIFFERENT runner
      substrate and fails (never skips) on any byte difference, and publishes a DRAFT
      with `SHA256SUMS`; the operator signs offline and uploads `SHA256SUMS.sig`; a
      `release-finalize` workflow verifies the signature against the in-repo anchor,
      checks the anchor's and the signature's transparency-log inclusion proofs,
      re-verifies every asset against the manifest, and only then publishes. Verifying
      the manifest and asserting the rebuilt bytes match it is exactly "verify the
      signature over the rebuilt bytes". Hazards written into the gate: no PQC feature
      on the keystone/cross-substrate jobs (own workflow, own feature set); no self-skip
      (missing runner, missing anchor, missing `.sig` = red, and a placeholder anchor is
      rejected by construction); no gate inside `release.yml`'s tag-push path beyond the
      draft. Rules R7–R9 in `scripts/check_release_gating.py` pin the wiring.

**Claim discipline:** until A, B and C land and the first release passes finalize, say
*"signed (opt-in)"* for the capability. Do **not** claim STARGA releases are signed.
Order A → B → C; B blocks C's finalize gate.


### Phase 19.1 — PQC migration regression and operational qualification delta (2026-12-03)

Status: Proposed; implementation and validation pending. It extends Phase 19.1 and the signed-only execution policy. It is no new cryptographic implementation, and it asserts no practical break of a standardized lattice or hash primitive.

Owned work: audit the exact ML-DSA-87 AND SLH-DSA-SHAKE-256s scheme, the trusted keys and epochs, the canonical provenance binding and the fail-closed verification of each consumer. Test these cases; each must be refused, and one valid control must pass: a missing or wrong leg, swapped public keys, scheme substitution (including single-leg ML-DSA-65), retired Ed25519 and hybrid tags, unknown or revoked trust anchors, malformed signatures, replay and context mismatch, and unsigned downgrade. Historical artifacts stay inspectable and are never promoted. Measure verification cost and artifact size with the existing tests and independent standard vectors. The SHA-256 identity and the bytes of unsigned artifacts do not change. Digest agility is the entry "SHA-512 qualification and hash agility (2026-12-04)"; this entry changes no digest. No bespoke cryptography and no new dependency without review. Signing stays signed (opt-in); key custody and release steps keep the operator gates of Phase 19.1.

## Phase 19.2 — Third-party verifier path (determinism an adversary can check)

**Status: gap identified 2026-08-26, not scoped.**

`mindc verify` exists, is correct, and is fail-closed. What does not exist is a
path by which **someone who does not trust us** takes a shipped artifact, a
published public key, and independently reproduces the bytes.

This is the difference between the wedge being *true* and the wedge being
*demonstrable*. Determinism that cannot be checked by an adversary is a promise;
the entire premise of the evidence chain is that promises are what we replaced.

Minimum surface:

- [ ] A published, versioned **reproduction procedure** — exact toolchain
      versions, exact flags, exact source revision — sufficient for a third party
      to rebuild a release artifact and get identical bytes.
- [ ] A **pinned toolchain manifest** shipped alongside the artifact, so
      "reproduce it" does not silently mean "guess our clang version." The
      existing pinned-clang contract (`-O3 -ffp-contract=off -march=…`) is the
      input; it is not currently published as a consumer-facing artifact.
- [ ] An **external reproduction run** by someone outside STARGA, recorded. One
      genuine third-party reproduction is worth more than any amount of internal
      CI, because internal CI is exactly what a skeptic discounts.

**Sequencing note:** this depends on Phase 19.1 (a reproduction you cannot
attribute to a key is a weaker claim than one you can), and it is the
demonstration surface that makes Phase 19 worth building — an anchor nobody
outside can verify is an internal log.

---

## Phase 19.3 — Exhaustive-cell conformance over the codegen flag product

**Status: gap identified 2026-08-30, not scoped.**

The wedge is a **universally-quantified** claim: identical source produces
bit-identical output across substrates, for every combination of the flags that
select a lowering path. What defends it today is a **curated sample**, not an
enumeration.

Measured against HEAD:

| | count |
|---|---|
| workload fixtures (`manifest.toml` + `reference_hashes.toml`) | 25 |
| substrate keys per fixture (`avx2`, `neon`) | 2 |
| total pinned cells | **50** |
| fixtures exercising the VNNI int-dot rung | **1** |
| `proptest` invocations in the tree (dependency is declared) | **0** |

Each fixture pins one kernel, one dtype, and one flag configuration. The flag
space they are sampled from is a product:

- `FpMode` — `Unknown` / `Strict` / `Relaxed` (`src/ir/fp_mode.rs`)
- `IntDotMode` — `Avx2` / `Vnni` (`src/mlir/gemm_tuning.rs`)
- `BackendTarget` — `Cpu` / `Gpu` / … (`src/runtime/types.rs`)
- substrate — `avx2` / `neon`
- mic version — `mic@1` / `mic@3`

Nobody has enumerated that product. 50 pinned cells is strong evidence and it is
not a proof of coverage; the cells that are *not* pinned are precisely where a
silent divergence would live, and we would not learn about it from a green gate.

This is the same shape as the self-host emitter risk already on record: the
danger is never the construct that is tested, it is the one that is reachable
and is not.

### Shape

- [ ] **Enumerate the cell space explicitly.** A single source of truth listing
      the flag dimensions and their legal values, with illegal/not-yet-supported
      combinations named and excluded *by construction* rather than by silence.
      An excluded cell must carry the reason it is excluded.
- [ ] **Per-cell oracle = the byte-identity hash.** The oracle already exists and
      is the strongest one available: two independent lowerings of the same
      source must produce the same bytes. Extending it from 50 hand-picked cells
      to the enumerated space is a coverage change, not a new mechanism.
- [ ] **Failure names the cell, not "a test failed."** The value of an exhaustive
      diff is diagnostic: the output must be the specific `(FpMode, IntDotMode,
      substrate, …)` tuple that diverged. A gate that reports a count has thrown
      away the reason to run it.
- [ ] **Use the declared `proptest` dependency** (`Cargo.toml:58`, `1.4`) for the
      dimensions that are ranges rather than small enums, instead of adding a new
      one. Rung 3 of the write-avoidance ladder: it is already present and has
      never been used.
- [ ] **Tuning constants are a dimension too (added 2026-11-09).** The GEMM
      blocking constants in `src/mlir/gemm_tuning.rs` (`MC`, `KC`, `NC`, `MR`,
      `NR` per tier, and the `Q16_BLIS_MIN_DIM` switch point) select a lowering
      path like any flag, but only the default values ever run. A non-default
      value that miscompiles stays hidden until a retune makes it the default.
      Each non-default cell is checked against the default cell with the value
      oracle of MOC-17: the integer tiers (`Q16_*`, `I8_*`, `I8_VNNI_*`) must
      give equal results for every legal value, and a floating-point tier joins
      only for constants that keep the k-reduction order. The override is a
      test-only input, off by default; with it off, every artifact is
      byte-identical to a build without it. It lands where the GEMM lowering is
      written in MIND and adds no Rust; until then the dimension is an excluded
      cell with that reason. **Gate:** a planted defect that only one
      non-default `KC` value reaches is named by its cell, and the default-only
      suite stays green on the same change.

### Why this is worth doing now

The two defects fixed on this branch are both instances of the general failure:
a crash that read as an unsupported construct (`c3b77416`) and an unguarded
optional field (`9ec7514f`). Neither was found by a gate. Both were found by
running the thing on an input nobody had thought to pin. An enumeration is the
systematic version of that accident.

### Firewall — do not cross it

- The cell enumeration is a **test-side** artifact. It must not become an input
  to codegen, and no lowering decision may read it. A conformance layer that the
  compiler consults is no longer an independent check.
- Excluded cells stay **loud**. An exclusion list that silently grows is how a
  coverage gate becomes a coverage claim; every exclusion carries a reason and a
  reason that has expired is a failure, not a skip.
- This does **not** replace the pinned fixtures. The 25 workloads carry
  provenance (real ARM hardware, recorded in `reference_hashes.toml`) that a
  generated cell does not. Exhaustive breadth and hardware-attested depth answer
  different questions; keep both.

### Open questions — answer before this gets a milestone

- Which dimensions are genuinely independent, and which are correlated? A naive
  product will generate cells that cannot occur (`Vnni` on `neon`), and counting
  those as covered would overstate the result exactly as badly as undercounting.
- What is the runtime budget? A full product that nobody runs because it takes
  an hour is worse than 50 cells that run on every push. The likely answer is a
  fast subset per-push and the full enumeration on a schedule — but that split
  must be designed, not defaulted into.
- Does the substrate dimension multiply or partition? `avx2` and `neon` are not
  flags we set; they are hardware we run on. Cells requiring both may only be
  checkable in the dual-arch CI matrix, not locally.

## Conformance-change report in CI (proposed, 2026-10-03)

Keystone, oracle-parity and cross-substrate gates report pass or fail. When a gate
moves, the reviewer has to reconstruct what changed by hand.

- **Per-gate diff against the base branch.** CI compares each gate's per-fixture
  results with the same run on the merge base and writes a short Markdown summary:
  fixtures newly passing, newly failing, hashes that changed, and which arms of the
  oracle-parity lint moved. Posted to the PR and kept as a CI artifact.
- **A changed hash is never silently green.** A canary or reference hash that moved
  is listed by name even when the gate passes because it was re-blessed in the same
  change, so a re-bless is always visible in review.
- **Execution-path parity as an oracle.** Where the compiler has more than one way
  to execute the same IR (interpreter, MLIR-lowered `.so`, native ELF), all of them
  run the same fixtures and must agree bit-for-bit; disagreement is reported in the
  same summary. This extends the three-oracle mindfuzz idea to the regular fixture set.

Firewall: the report describes gate results; it never decides them. No gate may
read the report.

## Phase 20 — Hypercomplex number library (proposed, 2026-10-04)

`std/` has no complex, quaternion or dual-number type. The only complex arithmetic in
the tree is inline Q16.16 code in `examples/fft_q16.mind`. Every hypercomplex system is
a fixed-width tuple of scalars with its own multiplication table, which makes the whole
family a natural fit for the wedge: once the table is pinned, every product is
byte-identical on every substrate.

### Order of work

| Step | Types | Why this order |
|---|---|---|
| 20.1 | Complex ℂ, dual numbers (ε² = 0) | ℂ is already needed (FFT, signal work). Dual numbers give forward-mode autodiff with a pinned evaluation order — deterministic derivatives, directly on the compiler-integrated-autodiff line. |
| 20.2 | Quaternions ℍ | 3D rotation for robotics and graphics, bit-identical across x86/ARM/GPU. Noncommutative, so `ij = k`, `ji = −k` is a required vector. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026) |
| 20.3 | Split-complex (j² = +1), bicomplex | Same shape as ℂ with a different sign rule; near-free once 20.1 exists. |
| 20.4 | Generic Cayley–Dickson doubling → octonions 𝕆, sedenions 𝕊 | One doubling rule builds each level from the one below — one implementation, not four. |
| 20.5 | Clifford / geometric algebra Cl(p,q) | Subsumes most of the above as special cases; largest surface, so last. |

### Rules for every type

- **Two tiers.** A Q16.16 fixed-point form (bit-identical by construction) and a strict
  `f64` form. The `f64` form depends on 17.3: until `f64` struct fields lower, it is built
  on the i64 heap through `__mind_bits_to_f64` / `__mind_f64_to_bits`.
- **Pinned multiplication order.** Each product's sum-of-terms order is fixed in source
  and never reassociated; `f64` paths stay under strict `fp_mode` (no contraction).
- **Value oracle, not just byte-identity.** Per the Phase 17 meta-lesson, sameness is not
  correctness. Each type ships known-answer vectors cross-checked once against an
  independent reference: `i² = −1`, `ij = k` / `ji = −k`, the octonion Fano-plane table,
  dual-number derivatives of polynomials, and a known sedenion zero-divisor pair.
- **Division fails closed.** Sedenions and bicomplex numbers have zero divisors;
  division on a zero divisor returns an error, never a garbage quotient. `f64`
  out-of-domain results follow the Phase 17 partial-domain policy (one pinned qNaN).
- **Algebraic properties as tests.** Each type asserts what it keeps and what it loses:
  ℍ associative but not commutative, 𝕆 alternative but not associative, 𝕊 only
  power-associative. A property that should fail is tested to fail.
- **Executes, not AOT-only.** Every function in the library must run on `mindc run`, in
  the existing executable subset.

### Language follow-up (separate RFC)

Until then the API is function-call form (`quat_mul(a, b)`). Writing `a * b` on these
types needs operator overloading for user-defined types: today the type checker defines
operators only for scalars and tensors (`@`, `.+ .- .* ./`, RFC 0012). That change touches
the type checker and all three backends plus the self-host mirror, so it gets its own RFC
and is not a prerequisite for 20.1–20.5.

### Gates

Keystone 7/7, cross-substrate identity on the new fixtures (avx2 + neon), the value-oracle
vectors above, and `mindc run` execution of every exported function.

### Out of scope

Arbitrary-precision variants, symbolic algebra, and any claim beyond "these operations
are deterministic and match the reference vectors". No performance claim without a
criterion number.

## Phase 19.6 — Benchmark discipline and GEMM epilogue fusion

Two gaps, one theme: a speed number is only worth publishing if the method
behind it would survive a hostile reader, and the cheapest remaining GEMM win
is one that keeps the reduction order untouched.

### 19.6.1 — Every optimization ships behind a quality gate, and the misses are logged

A speedup is kept only if a fixed quality check holds across the full
fixture set, not on the case that motivated it. For the kernel tiers that
check is byte-identity; for any lossy tier (quantized inference, approximate
math) it is a declared accuracy metric with a declared tolerance, calibrated
on development data and never on the held-out set it is reported against.

The ideas that failed are written down next to the ones that shipped, with
the measurement that killed them. A results document that only lists wins
cannot be distinguished from a cherry-picked one; a document that also lists
the losses can.

- **Deliverable:** a `## Tried and rejected` section in every benchmark
  report under `benchmarks/`, plus a short template the bench harness fills in.

### 19.6.2 — A measurement protocol strict enough to publish

Every public speed claim (MIND vs Rust/C, kernel GMAC/s, inference
throughput) is measured under one written protocol:

- baseline and candidate run in the same session, on the same machine,
  interleaved rather than back-to-back;
- a fixed heat-soak before timing begins, so the first run is not measured on
  a cold chip and the last on a throttled one;
- default clocks, no manual boost or frequency pinning unless stated;
- energy, where reported, is measured at the wall and net of idle draw;
- the exact command and raw tool output accompany the number.

- **Deliverable:** `docs/benchmarks.md` gains a "Measurement protocol"
  section; numbers not produced under it are labelled as such.

### 19.6.3 — Positioning: our benchmarks have no run-to-run noise

Elsewhere, an accuracy delta is routinely reported as "within run-to-run
noise". A deterministic build has no run-to-run noise: the same benchmark
gives one exact answer every time, on every substrate. Every benchmark report
we publish should state this explicitly and show the repeated-run hashes,
because it turns a methodological caveat other projects have to carry into a
property we can demonstrate.

### 19.6.4 — Fuse the post-GEMM work into the kernel epilogue

Today the fused Q16.16 and `det.igemm` kernels write the full output tile,
and any activation, requantize, or residual add runs as a separate pass that
reads it back. Fusing those element-wise steps into the GEMM epilogue keeps
the tile in registers and removes a full write and re-read of the largest
intermediate tensor.

This is compatible with byte-identity because the epilogue is element-wise:
it does not change the reduction order of the accumulation, only what happens
to each finished accumulator before it is stored. The order of the epilogue
operations themselves must be fixed and identical on every backend.

- **Shape:** an epilogue descriptor (activation, requantize scale/shift,
  optional residual pointer) passed to the existing emitters in
  `src/mlir/lowering.rs`; no new kernel family.
- **Gate:** the pinned cross-substrate canaries stay byte-identical with the
  epilogue off, and a new fused-vs-unfused fixture proves the fused output is
  byte-identical to the two-pass output on x86 and ARM. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

### 19.6.5 — Thread-pool dispatch: record what was measured, land the rest

The multithreaded Q16.16 GEMV (`__mind_blas_gemv_q16_mt`) and its persistent
thread pool (`__mind_blas_mt_dispatch`) landed in `394e3bcc` and `95344367`.
The numbers behind that change need to be stated precisely, because the
projected gain and the measured gain differ.

**Measured (criterion, `benches/det_gemv_q16_mt.rs`, 11922×384 routing shape, 12 threads):**

| Build | Time per call | Status |
|---|---|---|
| Per-band `pthread_create`/`join` (before the pool) | 575 µs | measured |
| Persistent pool (`394e3bcc` + `95344367`) | 484 µs median (502 µs criterion estimate) | measured |
| Persistent pool, projected before it was built | 250–260 µs | projection, never reached |

- **Where the 335 µs figure comes from.** Before the pool, a 64×64 call took
  about 335 µs, roughly as long as the full 11922×384 shape. That was read as
  the cost of spawning and joining about 12 threads on every call. It is an
  inference from two timings, not a direct measurement of spawn cost.
- **Where 10–20 µs comes from.** It was the expected wake-up cost of parked
  workers, used to project 250–260 µs per call. It was never measured, and the
  measured result (484 µs, a 16% gain) fell well short of it. Do not cite
  "335 µs to 10–20 µs" as a result.

**Measured on an unmerged experiment branch, not yet on `main`:**

- The calling thread runs one band itself and only the last worker to finish
  signals completion (one wake per call instead of one per band). A
  dispatch-overhead probe went from 98 µs to 47 µs per call, and throughput
  from 10.6 to 11.7 GMAC/s, with output bytes unchanged.
- Kernel-side changes on the same branch (wrapping `i32` accumulation,
  row-register blocking, software prefetch, pointer induction) reached
  12.90 GMAC/s best-of-3, against 14.3 GMAC/s for a tuned floating-point BLAS
  on the same shape. These numbers were taken outside the 19.6.2 protocol.

**Tried and rejected (19.6.1), each byte-identical:**

- Bounded-spin barrier instead of the condvar park: 12.03 → 9.92 GMAC/s on a
  quiet machine. An earlier estimate that pool sync cost about 139 µs per call
  came from measurements on a busy machine; on a quiet one the kernel is
  memory-bandwidth bound and spinning threads only add contention.
- Capping the band count at 6: 11.62 → 7.17 GMAC/s.
- 24-bit packed catalog values: 0.83–0.86× of the 32-bit path (more shuffle
  and load uops on a load-port-bound kernel).
- 2 MiB huge-page hint: −1.2%; the machine had no free huge pages, so the hint could not take effect.
- Alternating sweep direction for cross-call cache reuse: 4–12% slower.

**Deliverables**

1. Re-measure the merged pool under 19.6.2, reporting dispatch overhead and
   compute separately (the kernel ablation harness in Phase 11 applies).
2. Port the one-wake dispatch change to `main` as its own commit.
3. Port the kernel-side changes one at a time, each re-measured under 19.6.2;
   keep only those that still win.
4. Add the tried-and-rejected list above to the GEMV benchmark report.

- **Gate:** keystone 7/7; the pinned cross-substrate canaries (Q16 `92e2cb75`,
  int8 `917d353b`, GEMV `3238e8c7`) do not move; output is independent of
  thread count across the thread sweep; and a race flush (about 10,000
  repeated calls across 1, 2, 4 and 12 threads against the scalar oracle,
  plus one ThreadSanitizer build of the runtime) passes before the standard
  gates, because condvar pools fail intermittently.
- **Status:** Proposed. The pool itself shipped; items 1–4 are open.

### Firewall — do not cross it

Do not reorder, split, or widen the accumulation to make the epilogue fit.
If a fusion only works by changing how the dot product is summed, it is a
different kernel and goes through the full re-bless protocol, not this phase.

### Open questions — answer before this gets a milestone

- Which consumers actually run an element-wise op after GEMM today
  (inference-pipeline layers, governance scoring)? That decides which epilogue ops
  are worth supporting first.
- Is the measured cost of the second pass large enough to matter at the
  sizes we ship? Measure under 19.6.2 before building.

## Phase 21 — Deterministic forward-only training (proposed, 2026-10-07)

Recent research shows a zeroth-order method that pretrains transformer language models
about as well as backpropagation. Instead of running the chain rule backwards, it adds
small Gaussian noise to the output of every linear layer, independently at every token,
and scores each token's noise by how much the loss changed at that token. Averaged over
many draws, the reward-weighted noise estimates each layer's output error; its outer
product with the layer's input is the weight gradient. Every token in one forward pass
is a separate trial, so one pass runs thousands of them.

Why this matters for MIND specifically:

- **It needs only forward passes.** Training then needs nothing the inference path does
  not already have, plus a seeded noise source. MIND's forward path is already
  byte-identical across substrates.
- **It does not need a differentiable model.** Q16.16 fixed-point, int8 and ternary
  models train directly, with no straight-through estimators or float shadow weights.
  That is the model family where MIND's determinism is strongest.
- **The noise can be deterministic.** With a counter-based generator keyed on
  (seed, step, layer, token), every perturbation is reproducible. That makes the whole
  training trajectory byte-identical on x86, ARM and GPU, so a run can be replayed and
  audited step by step. No other framework offers that. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

### Order of work

| Step | Work | Gate |
|---|---|---|
| 21.1 | Counter-based Gaussian noise in `std/` (Q16.16 and strict `f64` tiers), pinned to known-answer vectors | Same vectors on avx2 and neon |
| 21.2 | Forward-only gradient estimator for one linear layer, checked against reverse-mode autodiff on a fixed seed | Cosine alignment with the autodiff gradient reported as a number, not asserted |
| 21.3 | Small transformer (≤ 10M params) trained end to end in MIND both ways: autodiff vs forward-only | Loss curves plus byte-identical trajectory on avx2 and neon |
| 21.4 | Q16.16 / int8 model trained forward-only, which reverse-mode autodiff cannot train directly | Converges, and the trajectory hash matches across substrates |
| 21.5 | Scale probe at ~100M params on local GPUs | Compute per unit of loss vs autodiff, measured |

### Firewall — do not cross it

- No claim that this beats backprop. The research result is a match at large population
  sizes, which costs more compute, not less. Report compute per unit of loss honestly.
- The noise source must never read a clock or an unseeded RNG; a non-reproducible draw
  breaks the wedge.
- Reverse-mode autodiff stays the default training path. This is an additional mode.

### Open questions — answer before this gets a milestone

- How many draws per update does a Q16.16 model need before the estimate is useful, given
  fixed-point quantization noise on the reward?
- Do attention internals need their own credit rule in MIND, or does the output-layer
  estimate suffice at small scale?
- Can the per-token reward reduction stay order-pinned on GPU without losing the speedup?

## Phase 22 — MIND AI services (proposed, 2026-10-12)

**Goal.** Offer AI as a service for MIND developers and teams, built on the MIND ecosystem working as one system rather than as separate tools.

**Scope.**
- Hosted assistance for MIND: docs answers (Ask SI), the public MCP server for coding agents and IDEs, and a knowledge base, all drawing on one shared, versioned corpus with citations.
- Code services: syntax checking with the compiler's own parser, explaining compiler errors, symbol lookup from the code graph, and help porting code from other languages to MIND.
- Ecosystem integration: the code graph, governance metrics, governed memory, intent routing, workflow orchestration and the other ecosystem products feed and cross-check each other, with fallbacks so one component's outage does not take the others down.
- Local MCP server, `mindc mcp`: the hosted docs tools offline, from a docs snapshot that matches the installed compiler version, plus toolchain tools that only a local server can run (check a file with real diagnostics, explain an error from the user's build, build with an evidence record, verify an artifact). Ships with the compiler over stdio, for air-gapped and regulated environments and for users who want no query to leave the machine.
- Governance: every answer and every self-improvement step bounded by declared invariants, with a tamper-evident evidence record per request; improvements change data only and ship after evaluation and approval.

### Order of work
1. Unify the corpus and index shared by the MCP server, Ask AI and the knowledge base.
2. Wire the code graph and compiler-backed tools into that shared layer.
3. Add governance invariants and per-request evidence across the services.
4. Ship the local MCP server as `mindc mcp`, sharing the tool definitions of the hosted server.
5. Define the service tiers, limits and access model.

### Open questions — answer before this gets a milestone
- Free and paid tiers, quotas and identity.
- Which components run hosted, and which stay local or self-hosted.
- Service-level targets and how they are measured.

## Phase 23 — Learned artifacts with a provenance trail (proposed, 2026-10-14)

**Goal.** Treat a learned model produced by one deterministic forward pass as a compiled
artifact: same inputs give byte-identical weights on every substrate, and the artifact
carries an evidence record of exactly what produced it.

**Why it fits MIND.** Recent research shows networks that read a labelled dataset and emit
the weights of a small classifier for it in a single forward pass, with no per-task training.
In MIND that forward pass is already byte-identical across x86, ARM and GPU. The emitted
weights can then be anchored like any other artifact: hash of the generator, hash of the
dataset, hash of the output weights, all in the evidence chain. The result is a learned
model whose origin can be checked, not just its output. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

### Order of work

| Step | Work | Gate |
|---|---|---|
| 23.1 | Small weight-generating network run in MIND (Q16.16 and strict `f64` tiers) on a fixed table | Emitted weights byte-identical on avx2 and neon |
| 23.2 | Evidence record binding generator hash, dataset hash and emitted-weights hash | `mindc verify` detects a one-byte change in any of the three |
| 23.3 | Emitted classifier compared against a gradient-boosted tree fitted on the same table | Accuracy and fit time reported as numbers, not asserted |

### Firewall — do not cross it

- No accuracy claims for the generated classifiers. This phase is about provenance and
  reproducibility; accuracy is reported, not marketed.
- The dataset hash covers the exact rows and their order; reordering the table is a new
  artifact.
- No external dependency enters the default build; this is an example and a library path.

### Open questions — answer before this gets a milestone

- Which generator architecture is small enough to run in Q16.16 without losing the
  classifier's usefulness?
- Should the evidence record also bind the evaluation table and its score, or only the
  inputs that produced the weights?

Proposed; sequenced after Phase 21 and Phase 22.

## Phase 24 — Seeded rewrite-rule grid generator, a showcase (proposed, 2026-10-14)

**Goal.** A small `examples/` program where the whole generator is a list of grid rewrite
rules (find a pattern, replace it, repeat until nothing matches). When a rule matches in
several places, one match is picked by a seeded integer RNG. Same seed gives the same maze
or structure, byte for byte, on x86, ARM and GPU.

**Why it fits MIND.** Recent research shows that short ordered lists of local rewrite rules
grow mazes, caves and buildings, in 2D and 3D, from a single starting cell. The work is all
integer grid matching, which is the part of MIND that executes today. The only source of
variation is the random choice between matches, and a seeded integer RNG pins it. It sits
next to `examples/lorenz_f64.mind` as a second "deterministic but not predictable"
demonstration: the output is unpredictable by eye and still bit-identical everywhere.

### Order of work

| Step | Work | Gate |
|---|---|---|
| 24.1 | 2D rule engine: integer grid, ordered rules, seeded integer RNG for match choice; maze-growth and backtrack rules | Final grid hash identical on avx2 and neon for fixed seeds |
| 24.2 | Same rule file run in 3D without changes | 3D grid hash identical on avx2 and neon |
| 24.3 | Evidence record binding rule-file hash, seed and output-grid hash | `mindc verify` detects a one-byte change in any of the three |

### Firewall — do not cross it

- Integer only: no floats anywhere in the matcher, the RNG or the output.
- Match enumeration order is part of the spec (row-major, fixed), so the RNG sees the same
  candidate list on every substrate.
- Example and library path only; nothing enters the default build.

### Open questions — answer before this gets a milestone

- Which RNG goes in `std` for this: an existing integer generator or a new counter-based one?
- How large a grid before matching cost needs an index rather than a full scan?

Proposed; a showcase, not on the critical path.

## Phase 25 — Signed-artifact-only execution on edge and IoT devices (proposed, 2026-10-16)

**Goal.** A device runtime policy that refuses to load or run any model or program
artifact that is unsigned or fails verification. On a device under this policy, the only
thing that executes is an artifact whose signature verifies against a pinned trust anchor
and whose evidence chain is intact.

**Why it fits MIND.** Recent security research describes model weight files used as
malware payloads: an attacker ships a "model" to weak edge devices, and the loader that
parses it, or the program that runs it, is the way in. Small devices rarely check where a
model came from; they load whatever file is in the expected path. MIND already has the
parts to close that door: the opt-in post-quantum hybrid signature
`pqc-hybrid-ml-dsa-87-slh-dsa-256s` (ML-DSA-87 AND SLH-DSA-SHAKE-256s, both legs must
verify, non-degradable verifier), the pinned-signer allowlist, and the tamper-evident
evidence chain inside the artifact. Phase 25 turns those from a verification tool into a
load-time policy on the device.

### Order of work

| Step | Work | Gate |
|---|---|---|
| 25.1 | Device policy mode: verify before load, using the same verifier as `mindc verify --require-signed --signer-pubkey`; refuse unsigned, unverified, wrong-signer, or wrong-scheme artifacts before any byte of the payload is parsed as a model or program | A test corpus of unsigned, truncated, one-byte-tampered, leg-stripped and scheme-rewritten artifacts is rejected 100%, and each rejection names its reason |
| 25.2 | Evidence-chain check at load: `trace_hash` must match the canonical bytes, and the signature must cover the evidence chain, so a signed wrapper around altered weights fails | Tampering with weights, evidence record or signature each fails closed |
| 25.3 | Pinned trust anchor on the device, with the rotation and revocation rules of Phase 19.1 (epoch, `supersedes`, `revoked`) | An artifact signed by a revoked or superseded key is refused; a current-epoch artifact loads |
| 25.4 | Footprint pass for constrained targets (verify-only build, no signing code on the device) | Verifier size and verify time per artifact reported as numbers on an ARM target |

### Firewall — do not cross it

- **Byte-identity is unchanged for unsigned builds.** Signing stays opt-in; the PQC
  features stay off by default; the keystone and cross-substrate gates never compile a
  PQC crate. The device policy is a runtime check, not a change to what the compiler
  emits.
- **No Ed25519 in the flagship path: Ed25519 is retired.** The device policy accepts only the flagship hybrid
  scheme. Legacy single-leg tags are rejected by policy, never accepted as a fallback, so
  there is no downgrade target.
- **Fail closed.** A missing anchor, a missing signature, an unknown scheme or a verifier
  error means the artifact does not run. There is no "warn and continue" mode in the
  policy.
- **Verify before parse.** No model or program parser touches an artifact's payload until
  the signature and evidence checks have passed.

### Open questions — answer before this gets a milestone

- How is the trust anchor provisioned onto a device at manufacture, and how does an
  offline device learn about a revocation?
- Does the smallest target need a verify-only SLH-DSA path tuned for code size, given its
  larger signatures?

Proposed; depends on Phase 19.1 A and B (offline keygen and a published trust anchor).
Until then the capability is described as *signed (opt-in)*, not as signed releases.

## Phase 26 — Seeded constraint-propagation generator, a showcase (proposed, 2026-10-16)

**Goal.** A second `examples/` generator beside Phase 24. It learns the local patterns of a
small sample grid and their allowed neighbours, then fills a much larger grid: pick the
undecided cell with the lowest entropy, choose one of its remaining patterns with a seeded
weighted draw, remove every neighbour pattern that no longer fits, and repeat. A cell with
no pattern left is a contradiction, and the run restarts on the next seed. Same sample,
same seed gives the same output grid, byte for byte, on x86 and ARM; GPU is a separate
milestone (26.6) and is not claimed until it is measured. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

**Why it fits MIND.** This method, often called wave function collapse, is classical
constraint propagation; nothing about it is quantum. Common implementations are not
reproducible across machines: they rank cells by a floating-point Shannon entropy built
from `log` calls, break ties by whatever order a hash map returns, and draw from a
floating-point random generator. Any of those can pick a different cell on a different
CPU, and from that point the two outputs share nothing. MIND removes all three: entropy in
Q16.16 with a pinned `log` table, a fixed tie-break order, and an integer seeded draw.
Unlike Phase 24 it has real per-step arithmetic in the choice, so it is a stronger test of
the fixed-point path, and the result is visual enough to show on the site.

### Order of work

| Step | Work | Gate |
|---|---|---|
| 26.1 | Pattern extraction from a sample grid, adjacency table as bitsets, propagation queue | Extracted pattern count and adjacency table hash identical on avx2 and neon |
| 26.2 | Q16.16 entropy with a pinned `log2` table, row-major tie-break, integer weighted draw from the seeded RNG chosen in Phase 24 | Output-grid hash identical on avx2 and neon for 100 fixed seeds |
| 26.3 | Explicit outcomes `SOLVED`, `CONTRADICTION` (with step count) and `BUDGET_EXHAUSTED`; restart policy is part of the spec | Contradicting seeds fail at the same step on every substrate |
| 26.4 | Evidence record binding sample-grid hash, rule-table hash, seed, decision count and output-grid hash, reusing the Phase 24.3 record shape | `mindc verify` detects a one-byte change in any field |
| 26.5 | Side-by-side render of the x86 and ARM outputs plus the execution trace, for the site | Rendered images are produced from the verified grids, never redrawn |
| 26.6 | GPU run as an independent validation milestone, plus CPU vs GPU timing | GPU output hash equals the CPU hash before any GPU claim is made; a speedup is reported only if measured, since propagation is irregular and branch-heavy |

### Firewall — do not cross it

- No floats in the choice path: entropy, weights and the random draw are all integer or
  Q16.16. Q16.16 alone is not enough: the `log2` table, overflow behaviour (saturate or
  wrap, stated per operation), rounding mode, PRNG algorithm, iteration order and tie-break
  are all written in the spec. A floating-point reference build may exist only as a comparison, never as the
  output.
- Selection order, tie-break order and restart policy are written in the spec; a fixed
  seed alone does not make two runs identical.
- Example and library path only; nothing enters the default build, and the compiler's core
  semantics do not change for it.
- If a narrow reusable constraint-solving module grows out of this, it lands in `std` only
  after 26.2 passes, and it stays a library, not a language feature.

### Open questions — answer before this gets a milestone

- One shared generator crate for Phases 24 and 26 (same RNG, same evidence record), or two
  examples that share only `std` pieces?
- Overlapping patterns only, or also hand-written tile sets with explicit adjacency?
- How large can the grid get before the propagation queue needs a bounded-memory design?

Proposed; a showcase, not on the critical path. Depends on the RNG decision in Phase 24.


---

## Byte-level distillation primitives (proposed, 2026-10-23)

**Status:** proposed; nothing built; no performance claim. Research input: recent
research on token-to-byte model distillation; outside scaling estimates are not
STARGA results. Raw bytes are not byte-level BPE.

The compiler's part is four primitives, built only when a prototype measures one of
them as a bottleneck: a numerically stable full-vocabulary log-sum-exp, byte-prefix
probability aggregation, end-of-token masking, and raw UTF-8 byte-buffer
operations. The language stays tokenizer-agnostic.

### Order of work

| Step | Work | Gate |
|---|---|---|
| D.1 | Prototype in the inference pipeline, then the routing benchmark (`mind-nerve`), then optional model dispatch, then agent and `mind-mem` pilots | A profile receipt (command, toolchain hashes, share of runtime) names the primitive; nothing is built without one |
| D.2 | The named primitive as a new `std` module on the strict tier, CPU reference first; the log-sum-exp builds on the strict `std/detmath` `exp`/`log` (Phase 17.6) | Byte-prefix probabilities match an exhaustive small-vocabulary oracle (full teacher vocabulary, end-of-token mass, multibyte UTF-8, shared prefixes, token endings); mutation control: a top-k-truncated variant fails the exactness check; identical hashes on x86-64 and AArch64 |
| D.3 | Token versus byte baselines | Matched data, compute and model capability with honest serving-cost accounting; bytes-per-byte, quality, p50/p95 latency per output character, peak memory and repeat-run hashes, losses published |

### Firewall — do not cross it

- Top-k truncation is never called exact.
- No public API, admission gate or determinism contract changes; each primitive is
  a new `std` module used only by programs that import it, and is reverted if D.3
  shows no benefit.
- The compiler and the commercial runtime implement only optimizations D.3 proved.

### Open questions — answer before this gets a milestone

- Which consumer measures the bottleneck first?

Proposed; not on the critical path. Depends on a measured bottleneck (D.1) and, for
the log-sum-exp, on Phase 17.6.


---

## Speculative decoding primitives (proposed, 2026-10-23)

**Status:** proposed; not shipped; no performance claim. Research input: recent
research on speculative decoding. Ideas are implemented independently after licence
and patent review; no outside source, test, model, weight or asset is copied.

The compiler's part is general primitives a speculative decoder in the inference
pipeline needs, built only after profiling shows the need: deterministic candidate
selection and a bounded verification cache. The compiler stays general; the decoder
belongs to the inference pipeline.

### Order of work

| Step | Work | Gate |
|---|---|---|
| S.1 | Baseline in the inference pipeline: ordinary decoding and current speculative decoding on a matched model, hardware, workload and sampling policy, at concurrency 1, 8, 32 and 64 where supported | Accepted tokens per verification, target-call cost, drafter overhead, throughput, time to first token, p50/p95 latency, peak memory and cost per token recorded |
| S.2 | The primitive the S.1 profile names, as a new `std` module, after the RNG decision in Phase 24 | Output-distribution preservation under temperature, top-k and top-p, boundary cases included; the same seed gives the same token stream on x86-64 and AArch64; mutation control: an acceptance rule with the rejection step removed fails the distribution test |

### Firewall — do not cross it

- Governance, admission, evidence generation and the ordinary-decoding fallback are
  unchanged; the primitives are new `std` modules used only by programs that import
  them; no numerical gain from outside work is promised.
- Byte-model distillation is a separate experiment; tokenizer alignment and proposal
  distributions are verified before the two are combined.

### Open questions — answer before this gets a milestone

- Which inference-pipeline workload is profiled first in S.1?

Proposed; not on the critical path. Depends on the RNG decision in Phase 24.


---

## Requirement-to-artifact linkage in the evidence chain (proposed, 2026-10-23)

**Status:** proposed; nothing built. An architecture review is required before
implementation.

Verified engineering delivery needs one chain from a requirement to the source that
implements it, the tests that check it and the artifact that ships it. The compiler's
part is that link. It extends MOC-05 (whole-program evidence) and tracked row D-7
(separate digests with domain separation). The delivery product belongs to the agent
layer and `mind-mem`, and its acceptance list is tracked there: approved scoped
actions only, independent test and release-verdict evidence, offline replay, baseline
measures for impact accuracy, escaped defects, cost and review time, and P0
governance/evidence, P1 impact/repair/routing, P2 enterprise rollout.

### Order of work

| Step | Work | Gate |
|---|---|---|
| V.1 | A requirement file declared in `Mind.toml`, hashed as a declared input in the evidence chain's input links (RFC 0016 section 4, tracked row D-5), outside the `trace_hash` preimage | An artifact built with no requirement file is byte-identical to today; positive control: `mindc verify` lists each requirement id with the test ids that reference it |
| V.2 | `mindc verify` checks the linkage | Mutation controls: editing a test after the build, deleting a referenced test, or editing the requirement file each makes `verify` fail and name the broken link |

### Firewall — do not cross it

- The linkage is evidence, not a score: no requirement count or coverage number may
  relax an invariant or a gate.
- The linkage is a record of declared inputs, not a check of them: it never states
  that an input is true, and an equal replay is not a check of the result. Do not
  infer a limit on what a program can compute from fixed parameters or from an
  information bound alone.

### Open questions — answer before this gets a milestone

- Where requirement ids live (a manifest section or a separate file), and which
  consumer pilots it first.

## Language and ecosystem hardening (2026-10-24)

> **Author: starga. Status: proposed; not shipped.** This is a cross-repository,
> implementation-gated plan, not an assertion that MIND currently surpasses established languages.
> Inherits the existing fail-closed, canonical-mic@3, keystone, cross-substrate
> and no-unverified-performance-claims requirements. Preserve open-core compiler
> and language interfaces; commercial accelerator optimizations remain in
> the commercial runtime. Never change frozen Core v1 semantics without an RFC and
> explicit versioning.

### Research basis and actual consumer blockers

- Recent research on ML-family module systems, effect handlers, and build and editor tooling.
- MIND compiler: `docs/INDEPENDENCE_ROADMAP.md`, RFC 0010,
  current modules/import/linker/ABI restrictions and capability gates.
- A pure-MIND workflow consumer's compiler requirements: `FieldAccess` value-position lowering
  panic, aggregate call ABI, and native build blocked on the tested compiler.
- A parser consumer's reported compiler gaps (G-01/04/07/08/09/11/14/16/19/22/24/25/
  26/27/28/29/30); these are consumer-reported gaps, not necessarily still
  reproduced on HEAD. Recheck on current compiler before declaring one open.
- The editor grammar package, the language specification, `mind-mem`, `mind-nerve`, internal tooling,
  governance and agent consumers, and the commercial runtime: integration and
  conformance consumers; protect licensing boundaries.

### P0 — Fix the full-language integration path before expanding syntax

1. **MOC-01: Complete aggregate and cross-module ABI.** Preserve type identities,
   aggregate ownership, alignment, value/reference ABI, function parameter/return
   lowering and source-module ownership for structs, enums, arrays, strings,
   nested Option/Result and tensors. Eliminate `FieldAccess` value-position
   panic with typed lowering and diagnostic errors (never a const-0 placeholder).
   **Gates:** the pure-MIND workflow consumer builds and runs native end-to-end;
   imported aggregates pass identity and layout tests; ABI comparisons on
   x86_64 and aarch64; unsupported cases fail closed.
2. **MOC-02: Strong module abstraction.** Implement module-scoped symbol mangling,
   private/internal linkage, stable public interface metadata, signature
   sealing, opaque types, qualified imports and separate compilation. Then add
   parameterized modules/functors with applicative/generative identity rules,
   bounded specialization and deterministic output naming. First-class modules
   are a separately gated follow-on with explicit dynamic dispatch cost.
   A top-level item is module-private unless marked `pub`; an `export { }`
   block is a narrower allowlist whose names must be `pub`; `check`, `test` and
   `build` resolve visibility through one predicate.
   **Gates:** duplicate private helper names link; independent packages cannot
   access sealed internals; 10+ separate modules compile and link with stable
   interface hashes; private/public leakage rejected; `mindc doc` output equals
   the compiled public surface (bijection test); an import-free program's mic@3
   bytes are unchanged by the visibility rule.
3. **MOC-03: Reliable dependency/package graph.** Resolve `Mind.toml` path,
   registry and pinned git dependencies with semver-aware solver, immutable
   lockfile, hashes, offline mode, workspace members, cyclic-import diagnostics,
   cross-package `import`, build-script capabilities, and supply-chain policy.
   Derive cache invalidation from public interface hashes, not arbitrary
   timestamps. **Gates:** build the parser consumer without vendoring `std` or
   duplicated test sources; reproducible offline build from pinned lock; test
   graph cycles and malicious symlinks; every registry archive is byte-reproducible
   from its source and carries a signed provenance record that `mindc` verifies
   offline (signing contract: Phase 19.1).
4. **MOC-04: Link/run every documented standard-library surface.** Close
   mismatches between typecheck, MLIR/native emission and final linker for
   `std.fs/net/regex/time`; native argv, closed resource handles and robust
   diagnostics. **Gates:** runnable integration tests use actual bundled
   stdlib; no undefined symbols, panics or externally duplicated std sources.
5. **MOC-05: Whole-program evidence and signing contract.** Include resolved
   module graph, package-lock digest, interface signatures, optimization profile
   and backend in evidence manifests; expose a bounded runtime API for reading
   the current artifact's trace hash. Keep artifact signing distinct from
   signing application payloads. **Gates:** independent replay validates
   all dependency bytes; mutation of any import invalidates evidence; unsigned
   artifacts must never be misrepresented as signed.

### P1 — Match or exceed established-language expressiveness without sacrificing verification

6. **MOC-06: Principled type inference.** Define bidirectional typing,
   constrained let-polymorphism, generalization/value restriction for mutable
   state, explicit higher-rank bounds, unification diagnostics, type-directed
   completions and deterministic inference traces. Preserve static tensor
   shapes and declared effects rather than weakening them. **Gates:** golden
   inferred-type corpus, principal-type checks in admitted fragment, mutation
   and polymorphic-reference rejection tests, stable error spans.
7. **MOC-07: Exhaustive algebraic data types and pattern matching.** Add
   nested records/tuples/variants, guards, or-patterns and exhaustiveness/
   redundancy checking via a documented pattern-matrix algorithm; guard
   cases must not be counted as complete unless provable. **Gates:**
   property-based pattern exhaustiveness tests, nested cases compile/run
   across modules, malformed shapes fail closed.
8. **MOC-08: Typed effects plus bounded algebraic handlers.** Separate static
   effect rows (IO, network, randomness, clock, accelerator, governance) from
   runtime continuation semantics. Implement one-shot resumable effects first;
   specify cancellation, finalizers, ownership and panic unwinding. Make
   policy authorization a checked capability/effect boundary, not merely an
   advisory handler. **Gates:** compiler rejects undeclared effects;
   denied capabilities never execute underlying actions; deterministic
   replay with explicit effect inputs; continuation cannot resume twice.
9. **MOC-09: Region, borrow and ownership maturation.** Finish RFC 0010
   escape analysis, generation handles, provenance-safe pointers, FFI ABI,
   explicit unsafe obligations and deterministic destruction. Favor opt-in
   proof-preserving inference, retain visible lifetime semantics for governed
   code. **Gates:** compile-fail corpus for UAF/double-free/alias escapes,
   sanitizer and fuzz checks, stable foreign-call layout, and a published safety
   statement that lists each guarantee the region and generation-check model makes,
   the test that enforces it and the stated exclusions. A guarantee without an
   enforcing test is not published.
   **MOC-09 / C-3 refinement (2026-12-10):** Status: Proposed; implementation
   and validation pending. Specify distinct value copies,
   shared identity records, non-owning views, region-owned storage and opt-in
   affine resource handles before changing any existing semantics. Compare
   explicit transfer and borrowing, conservative lifetime inference, and
   generation-checked access; preserve the established Core v1 record identity
   contract. Define exactly-once automatic cleanup for admitted owned resources
   on normal scope exit and supported early-return/error paths, with explicit
   rules for partial initialization, transfer, cancellation and foreign
   boundaries; distinguish the defined stop, a stop on allocation failure,
   process abort and cleanup failure from guaranteed finalization; no finalizer
   runs when the process stops. Specify destruction order and effect
   visibility, not deterministic external I/O outcomes. Add reject rows, each
   with an accepted counterpart and a control that disables the rule, to the
   conformance corpus for use-after-move, duplicate disposal, escaping views,
   conflicting mutation, reallocation invalidation, partial moves and
   branch/loop/module joins within the admitted profile. Independently check
   legal aliasing, ownership-preserving optimizations, allocation/release
   accounting and native/reference parity. Do not claim universal static
   safety from generation checks, sanitizer coverage or successful compilation.
   Normative changes require RFC approval; existing native gates prevail.

10. **MOC-10: Deterministic multicore structured concurrency.** Define
    task scopes, cancellation propagation, channels, bounded queues,
    race-free ownership transfer, fair scheduling policy and replayable
    completion ordering. Result bytes never depend on the scheduler:
    data-parallel work keeps the value-determinism contract of RFC 0011
    (identical output for any worker count and steal order), only the
    completion trace differs between the replay and work-stealing schedulers,
    and a non-replay trace never enters a byte-identical evidence record. No
    throughput mode changes results. **Gates:** TSAN/race tests, stable
    deterministic replay receipt and crash/cancellation fault injection;
    output bytes identical at 1 and N workers; mutation control: a fold whose
    combine order follows completion order turns the 1-versus-N identity test
    red.
11. **MOC-11: Async networking and hardened standard library.** Build
    event reactor, sockets incl. IPv6/timeouts/DNS, TLS 1.3 certificate
    validation, Unicode NFC/IDNA, compression, HTTP/2, mmap/fsync,
    constant-time comparison, program-data signature APIs, terminal and
    interactive line I/O. Prefer reviewed protocols and pinned test vectors
    over custom cryptographic invention. **Gates:** the parser consumer's HTTPS and
    interactive server native E2E, standards-based TLS and security tests.
12. **MOC-12: High-level abstractions without runtime tax.** Evaluate traits,
    associated types, constrained generics, closures, iterators, zero-cost
    specialization and tensor/shape generic signatures against code size,
    soundness and compile-time budgets. **Gates:** no dynamic allocations in
    representative zero-cost iterator paths; coherent trait resolution;
    monomorphization budget tracked.

### P1/P2 — Compiler performance and developer experience

13. **MOC-13: Optimizing native backend.** Extend pure-MIND native codegen
    through structured SSA lowering, liveness/register allocation, instruction
    scheduling, bounds-check elimination with proofs, vectorization, PGO/LTO
    and target-specific lowering. Keep MLIR/LLVM optional until measured
    parity; never remove a faster, correct fallback prematurely.
    **Gates:** comparable optimizing-compiler benchmarks on pinned hardware,
    runtime and cold/warm build, p50/p95 latency, binary size, RAM,
    energy, determinism and numerical correctness; publish qualified results.
14. **MOC-14: Content-addressed incremental build.** No demand-driven query
    layer: incrementality comes from explicit imports, per-function canonical
    mic@3 and three caches with content hashes and interface-based
    invalidation: a whole-artifact cache keyed on the evidence anchor, a
    module-level check cache keyed on the module source hash and its
    import-closure interface hashes, and a per-function native code cache
    with in-place relink; deterministic parallel scheduling, crash-safe cache
    metadata and remote cache trust receipts. **Gates:** editing a private
    function rebuilds only affected targets; public ABI change invalidates
    dependents; clean and cached builds yield the same canonical outputs;
    `-jN` and `-j1` builds are byte-identical; mutation control: a cache
    entry with one flipped byte is refused and rebuilt, never linked.
15. **MOC-15: IDE quality comparable to established editor tooling.** LSP driven by the actual
    parser/typechecker: go-to-definition, references, rename, semantic
    highlighting, hover types/effects/shapes, inlay hints, completion,
    diagnostics, code actions and workspace-wide symbol search. Align
    the editor grammar package and the code-graph index on one symbol identity.
    **Gates:** multilingual/editor fixture suite, rename across packages,
    no stale offsets, p95 interactive latency budgets.
    The language server converts each byte span of a structured diagnostic
    (entry "Trap site records and structured diagnostics (2026-12-01)") to the
    range form of the editor protocol. Fixtures cover multi-byte characters, a
    span at the end of a line and of the file, nested comments and incomplete
    source. A span that splits one multi-byte character is refused. A diagnostic
    with an unknown format version shows as unsupported.
16. **MOC-16: Interactive REPL and debugger.** Native/interpretive parity,
    type/shape inspect, breakpoints, step/reverse via replay receipts,
    source maps, profiler, heap and effect trace, crash repro bundles.
    **Gates:** debugger matches optimized build sources; replay a reported
    failure from a checked-in sealed fixture.
17. **MOC-17: Property fuzzing and differential compilers.** Coverage-guided
    syntax/IR mutation, typed program generation, metamorphic checks,
    reference interpreter ↔ native ↔ MLIR ↔ hardware differential testing,
    minimized failing cases, deterministic fuzz seeds.
    **Gates:** every newly fixed miscompile adds permanent corpus case;
    corpus survives all codegen flag combinations.
    *Value oracle (added 2026-11-09).* Agreement between x86-64 and arm64
    proves determinism, not correctness. A miscompile that gives the same
    wrong value on both substrates passes every identity gate, and the pinned
    reference hashes catch it only at the shapes the fixed corpus uses. The
    generated-program value oracle on `main` (`tests/mindfuzz_cross_substrate.rs`:
    native ELF == test-local interpreter == mic@3 VM) covers scalar i64 `f(a)`
    programs, and its generator stays away from the values the spec defines
    with most care: divisors are forced non-zero, shifts stay in `0..=5` and
    magnitudes never overflow. Extend it in this order, in MIND, tested with
    `mindc test`:
    (a) the generator also emits the defined edge cases (`x / 0`, `x % 0`,
    `INT_MIN / -1`, wrapping overflow, shifts at and past the operand width),
    after D-2 fixes one answer for each;
    (b) the narrower integer widths, Q16.16 and tensor operations, with tensor
    shapes at the GEMM blocking edges (the `MR`/`NR` remainder tails, and one
    below, at and one above `Q16_BLIS_MIN_DIM`) and narrowing cast chains;
    (c) exact equality with no tolerance for integers and Q16.16; strict f32
    joins after a decision on the reference operation order; a construct the
    reference cannot run is listed as not covered, never as passing;
    (d) an AST-level reducer (remove statements, inline calls, shrink constants
    and shapes) that keeps the same failing oracle and writes a hermetic
    regression fixture that fails on the parent commit;
    (e) each mismatch is classified before it is filed, as a generator defect
    (the program breaks a rule of the spec) or a compiler defect.
    **Gates:** mutation control: a planted off-by-one in the shared GEMM
    remainder-tail bounds, at a shape no pinned fixture uses, leaves the
    cross-substrate suite green and turns the value oracle red, naming the
    program and the shape; positive control: the same planted change at a
    pinned shape turns both red; zero unclassified mismatches on `main` over
    the CI seed set; each fixed miscompile records its subsystem (front end,
    optimiser rewrite, SSA, lowering, native emitter, GEMM kernel, mic@3
    codec) and the check it added to the IR verifier, or the reason no
    verifier check applies.
    *Depends on:* D-2 for (a); MG-04 for the MIND generator and reducer.
    Architecture audit before implementation.
18. **MOC-18: Cross-repository compatibility dashboard.** Machine-readable
    consumer matrix across the public consumers (`mind-mem`, `mind-nerve`,
    the editor grammar package and the language specification) and the internal and commercial ones:
    `CHECKS`, `BUILDS`, `RUNS`, `NATIVE`,
    `CROSS-ISA`, `SIGNED` must be different fields. Require pinned
    compiler SHA, source SHA, backend and test log artifact. **Gates:**
    no source-complete project advertised as fully native without an
    executing and independently reproducible binary.

### P2 research differentiators beyond a typical established language surface

19. **MOC-19: Proof-carrying tensor/effect optimization.** Attach machine-
    checkable shape, alias, bounds, effect and operation-law preconditions to each
    optimization; reject rewrites missing a valid proof or independent
    equivalence test. An operation-law precondition names the exact operation,
    type, representation and domain. Regrouping needs a proved associativity.
    Reordering needs a proved commutativity. Expansion and cancellation each need
    their own law. An unknown law gives no permission, and a user annotation alone
    gives none. Distinguish bit-exact semantics from explicitly
    approximate fast-math profiles. **Gates:** each optimization in the pinned
    schedule names its proof obligation; mutation control: a rewrite with its
    precondition deleted is refused by the checker; a forced regrouping of a
    saturating, rounded or nonassociative operation is refused; an admitted rewrite
    gives the same SHA-256 on CPU, GPU, TPU and NPU (a substrate with no run record
    is UNVERIFIED); an artifact built under a
    fast-math profile never verifies under `--require-strict-fp`.
20. **MOC-20: Governed execution integration.** Typed capability manifests
    and audit receipts interoperate with the governance layer, workflow consumers,
    `mind-mem`, and the agent runtime; no external process or service can be
    governed solely by in-process types, so runtime mediation,
    authorization, and hostile-boundary tests are required. **Gates:** a
    capability denied in the manifest never reaches the underlying system call
    (traced); positive control: the same call with the capability granted
    succeeds and is recorded in the audit receipt; mutation control: a manifest
    edited after the build fails `mindc verify`.
21. **MOC-21: Reproducible heterogeneous kernels.** Explicit backend
    equivalence classes, fixed reduction trees, deterministic RNG input
    models, reproducible GPU execution where supported, and truthful
    capability negotiation. **Gates:** CPU↔GPU byte-identity only claimed
    for named operations, datatypes and devices with independent real-
    hardware reference hashes.
22. **MOC-22: Controlled evolutionary codegen search.** Candidate pass
    schedules and kernels from offline search are accepted only after
    formal/static validation where applicable, differential oracles,
    pinned benchmark reproducibility and cross-substrate conformance.
    Every generated optimization must remain inspectable and removable.

    **Offline hypothesis intake (proposed 2026-10-29, default OFF).** An offline
    research service may propose candidate passes, schedules or kernels for
    bounded compiler tasks; `mindc` stays the only authority for semantics,
    correctness and releases. A candidate enters review only as an ordinary
    change that carries its own reference oracle, frozen tests, artifact hashes
    and cross-substrate result; it never changes a compiler pin, an
    evidence-chain field or an existing canary. Retraining the proposer is in
    scope only after a held-out, matched-budget comparison shows an
    independently verified gain. Exploration code stays outside this
    repository. **Gates:** on a frozen task corpus, report candidates proposed,
    candidates passing every gate and candidates adopted, beside the current
    proposer on the same tasks and budget; positive control: a known-good
    rewrite from the corpus passes intake; mutation control: the same rewrite
    with one planted semantic change is refused before review; a candidate
    missing its oracle, tests or hashes is refused, never queued. Detail:
    [offline hypothesis intake](RESEARCH_ECOSYSTEM_OFFLINE_HYPOTHESES_20261029.md).

### Execution order and milestone acceptance

- Every gate that names a consumer (MOC-01, MOC-03, MOC-11) also has a public
  reduced fixture under `tests/` that reproduces the consumer's failing shape;
  the public fixture is the gate of record.
- **Milestone A:** MOC-01/02/04: workflow-consumer native executable, imported
  aggregate ABI, same-named module-private functions, native linked stdlib.
- **Milestone B:** MOC-03/05/14/18: dependency graph and build provenance;
  the parser consumer builds from real packages with no copied stdlib modules;
  signed versus unsigned evidence statuses are explicit.
- **Milestone C:** MOC-06/07/09/12: richer static language verified by
  compiler/interpreter/native differential suites.
- **Milestone D:** MOC-08/10/11: governed effects, deterministic tasks, and
  HTTPS/interactive runtime verified end-to-end.
- **Milestone E:** MOC-13/15/16/17/19–22: rigorous speed/IDE and differentiated
  proofs, with side-by-side comparisons against an established language and published reproducible runs.

**Definition of 'better than established languages':** make **specific**, reproducible
workload claims (deterministic numerical computation, safety, integration,
reproducible builds, and compiler speed) while matching indispensable
abstraction and developer-experience capabilities of those languages. Do not assert
universal language superiority, full Rust-independence, comprehensive
cross-device float determinism, or performance wins before the corresponding
end-to-end acceptance tests exist.

## Frontier scientific computation (2026-10-26)

**Owner:** STARGA, Inc.  
**Status:** Proposed; not implemented. Changes no release gate, compiler pin or production claim.

**Objective.** Long-horizon, reproducible symbolic scientific computation that can
re-derive difficult published symbolic results with independent checks, strict
provenance and measured resources.

**Compiler profile to investigate.** Arbitrary-precision integer and rational
interfaces; a canonical symbolic DAG representation; bounded expression
simplification; deterministic rewrite evaluation; C ABI and stdlib support;
streaming output; compile-time and memory profiles with safe resource refusal.
Native, MLIR and evaluator parity and reproducible codegen are required, with
benchmarks against matched baselines.

**Depends on.** Phase 11.6 (`std/bignum.mind`, exact integers) and an exact
rational type built on it come first. The canonical symbolic DAG and the rewrite
evaluator are a library outside `std/`, not a compiler feature; they are scheduled
only after the compiler-completion milestones (native independence and the current
release gates) close. Compiler work under this entry is limited to what that
library measurably needs: C ABI, streaming output and resource refusal.

**Acceptance and sequencing.**

1. Existing release-blocking obligations come first; full-language native
   independence and the current release gates stay primary.
2. Freeze a small, independently known symbolic benchmark and its exact reference
   before any implementation.
3. Positive, negative, mutated and interrupted-then-restarted cases, including
   false-positive rejection.
4. Independent checking through a distinct implementation or a mathematically
   checkable certificate; solver output alone is not proof.
5. Record source, toolchain and dependency hashes, inputs, assumptions, outputs and
   CPU, memory, wall-time and cost, with immutable provenance.
6. Report measured baseline comparisons and limitations; scale complexity only after
   the earlier tiers pass.

## Measured toolchain gaps (2026-10-27)

> **Status: proposed; not shipped unless a draft PR is named.** Each item was
> reproduced with `mind 0.10.2` (`core-ir=1.0`, release features) on a minimal
> program. Small fixes are in separate draft PRs; the items below are the
> larger ones. Every item states its determinism and benchmark risk. Common
> rules: a `std/*.mind` addition changes the std artifact digest, so any pinned
> oracle hash covering that module is re-blessed deliberately in the same
> change, never blind; a language feature stays out of `std/` until the
> self-host front end (`examples/mindc_mind/main.mind`) parses it; a lowering
> change keeps every existing canary output byte-identical (keystone 7/7,
> cross-substrate canaries, `mic3_flip_smoke.py`) and passes the one-sided +10%
> criterion gate.

Fixed in draft PRs (listed for traceability):

- `mindc test` now resolves a bare call to an exported function of an imported
  project module (`import util; util_add(1, 2)`), as `check` and native builds
  do. Before, every such test failed with `unsupported operation`.
- A failing native `assert` now writes
  `mind: assertion failed at source span S..E: <message>` to stderr before the
  unchanged `abort()`; before, the process died with status 134 and no output.
- `std.fs` gains `append_string(path, buf, len)` (`O_WRONLY | O_CREAT |
  O_APPEND`), so an append-only log no longer needs read-modify-write or a
  temp file plus rename (MG-06 below keeps the remaining portability work).

Open items:

1. **MG-01: Fail-closed import resolution in `build`/`run`.** `mindc run` links
   every source of a `Mind.toml` package whatever the `import` lines say:
   `import bogus.util;` and the project-root-relative `import src.util;` both
   build and run, while `check` and `test` refuse the `src.util` spelling
   (E2003 `unsupported call` at each use).
   Resolve imports in the build path with the same resolver as `check`, and
   decide whether the `src.`-prefixed spelling is a supported alias (then
   accept it everywhere) or an error (then refuse it everywhere, with a
   migration note). *Risk:* programs that build today only because of the
   lenient path start failing; the change touches link selection only, so
   emitted artifacts for correctly-importing programs must stay byte-identical
   (verify over `std/` and `examples/` with the mic@3 digest).
2. **MG-02: Source location in native trap messages.** The assert diagnostic
   names a byte span, because lowering has no source map. Carry file and
   line:column for each trap site into lowering (a per-module table, not
   pointer bits) and print `file:line:col`; also let `mindc run` name the
   signal when the child dies by one. *Risk:* adds constants to the failing
   branch only; programs without `assert` must stay byte-identical.
3. **MG-03: `"text".to_bytes()` and unknown string methods.** A method call on
   a String receiver lowers to the std free function `string_<method>`; no
   `string_to_bytes` exists, so the call passes `mindc check` and fails at link
   (`undefined reference to string_to_bytes`). Two parts: (a) add
   `string_to_bytes(s: String) -> bytes` to `std/string.mind`, producing the
   growable `bytes` record that `std.sha256.hash` consumes; (b) make `mindc
   check` refuse a String-receiver method whose `string_<method>` resolves
   nowhere (std.string, the module, or its imports), keyed on the resolved
   callee rather than the call shape, so the error surfaces at check time.
   *Risk:* (a) changes the std.string digest, and std.string is linked into the
   self-host compiler, so its pinned outputs need a deliberate re-bless; land it
   after the native-compiler integration branch that also edits
   `std/string.mind`. (b) is checker-only; prove it rejects nothing that builds
   today by running `mindc check std/ examples/` before and after.
4. **MG-04: `mindc test` and `mindc run` execute runtime-support calls.** The test
   evaluator refuses `__mind_realloc` (`unsupported operation`), every `std.fs`
   call, and byte access on a string literal (`string_addr`, `string_get_byte`,
   `"abc"[1]`: `unknown field .addr`), all of which run natively; and `mindc run`
   refuses a project whose modules do not all compile natively (`E5003`, no
   runtime-JIT fallback object is linked). Together these mean a MIND program
   cannot read a file under the reference compiler, which blocks every pure-MIND
   tool. Fix it in the compiler, not with a second implementation: add
   `mindc test --backend native|mlir`, which compiles `#[test]` functions through
   the same pipeline and runtime support that native builds link, and let `test`
   and `run` compile natively whenever every module can. The evaluator stays a
   reference for differential checks and gains no second copy of `std.fs`.
   *Gate:* a two-file project that imports `std.fs` and `std.string` reads its own
   `Mind.toml` under `mindc test --backend native` and `mindc run` on x86-64, and
   under `mindc test --backend mlir` on AArch64 until the native AArch64 encoder
   lands, with byte-identical output on both; mutation control: removing the
   runtime-support object from the test link makes the test fail and name the
   missing symbol, never pass. *Risk:* no artifact bytes move; the new test backend
   is gated by an evaluator-versus-native differential over the existing
   `mindc test` suite.
5. **MG-05: `check` passes what `run` refuses (E6009).** `mindc check` accepts,
   and `mindc run` then refuses with `E6009 unsupported lowering operation
   'struct field read'`: string `+` concatenation, `.length` on a String, and
   push/index through an `array<Struct>` struct field. Either lower them
   (string concat via `string_push_str`, `.length` via `string_len`, aggregate
   array fields via the vec runtime) or report the same E6009 from `check`.
   Overlaps MOC-01 (aggregate ABI) and MOC-04 (link/run every std surface).
   *Risk:* new lowering must leave all existing canary outputs byte-identical
   and keep the criterion gate; a check-time refusal must be proven against
   `std/` and `examples/` so it rejects nothing that lowers today.
6. **MG-06: Per-target POSIX constants in `std.fs`.** The `std.fs` open flags
   (`o_creat` 64, `o_trunc` 512, and the new `o_append` 1024) are the Linux
   values; other targets number them differently (for example `O_APPEND` is 8
   on macOS). Select the table per target at build time, or route opens through
   one runtime entry point that takes a portable mode. *Risk:* a std change, so
   the std.fs digest moves and is re-blessed deliberately; Linux artifacts must
   stay byte-identical.
7. **MG-07: Byte escapes in string literals.** `"\x00"` is refused (`unknown
   string escape \x`), so binary record separators and NUL terminators need
   `string_push_byte`. Add `\xNN` (two hex digits, a single byte, refused when
   it would make the literal invalid UTF-8 unless the literal is a byte
   string) to the Rust lexer, the formatter (round-trip the spelling) and the
   self-host lexer in `main.mind`, in that order. *Risk:* a language feature:
   keep it out of `std/` until the self-host front end parses it; the mic@3
   string table already carries raw bytes, so existing artifacts stay
   byte-identical; add NUL-in-literal tests for every path that hands a String
   to a C API.

## Compiler and language gap program (2026-10-28)

> **Status: proposed; not shipped.** Each item was checked against this repository on
> 2026-10-28 (roadmap, README, `docs/determinism.md`, `docs/cli.md`, `docs/ops.md`,
> `docs/type-system.md`). Work already on the roadmap is referenced, not repeated:
> MOC-03, MOC-09, MOC-12, MOC-14, MOC-15, MOC-16, Phase 11, Phase 17.6, Phase 19.1,
> Phase 19.6.2, Phase 10, Phase 22. Common rules: every item keeps the fail-closed,
> canonical-mic@3, keystone and cross-substrate requirements. The open-source compiler
> emits for the CPU; GPU execution stays in the commercial runtime.

### GP-01 — Compiler-verified corpus and translated benchmark track

Build a licence-clean public corpus of MIND programs. Every file passes `mindc check`,
every test passes `mindc test`, and a manifest lists each file's licence and evidence
hash. Translate HumanEval, MBPP and McEval-Hard into MIND and publish them with the
same harness, prompts, and a receipt for every reported pass@1.

*Why:* generators have little MIND in their training data, so a public pass rate is the
measurable state of AI-writability.

**Gates:** an independent checkout reproduces 100% `check` and `test` pass on the corpus;
every published pass@1 links to a receipt that another party can re-run. Before any
tuning, each translated benchmark is split by a fixed hash of the task id into a dev
half and a held-out half, and the split file is committed. Language or tooling
decisions that use benchmark failures, GP-02's prelude decision included, read the dev
half only. Every published pass@1 is reported for the full set, dev and held-out, with
the exact prompts, raw outputs and commands. No benchmark text or paraphrase enters
any training data. At least one benchmark that was never used for tuning is reported
untouched. Mutation control: a corpus file with one planted type error turns the
corpus gate red.

### GP-02 — `mindc check` as a blocking gate for generators

Build three things. (a) A partial-program mode, `mindc check --partial`, that reports only
diagnostics no appended code could resolve, so a prefix cut at a statement boundary is not
rejected for code that has not been written yet. (b) A versioned JSON diagnostic schema
with the exit-code contract in `docs/cli.md` (0 / 1 / 2) stated as the gate contract. (c)
Machine-applicable fix-its for the most common error classes, building on the Improved
Diagnostics entry in progress. Decide, from GP-01 failures, which std names are visible
without an import.

*Why:* a strict checker used as a blocking gate is the measured lever for generator
reliability; exposing it through an editor protocol alone is not.

**Gates:** every statement-boundary prefix of every GP-01 file yields zero
partial-mode diagnostics unless the full file also fails at that location; mutation
control: at least 80% of errors planted mid-file are reported at or before their
location rather than at end of file; partial mode reuses the same checker (it seals
open blocks at the token level and reimplements no semantics); the JSON shape is
pinned by a schema-version field and a golden test, and every diagnostic code has
exactly one catalogue row (a code without a row turns the test red); for the ten most
common error classes on GP-01, applying the fix-it yields a clean check in at least
90% of firings; the prelude decision is made on the GP-01 dev half and recorded with
the before and after share of missing-import failures on both halves.

### GP-03 — Machine-readable grammar and type export

Build `mindc grammar --format ebnf|json` and a type-environment export, both generated
from the parser and type checker rather than written by hand. CI regenerates them and
fails on drift without a version bump. This is the input a generator needs to constrain
its output. Mask generation stays a separate evaluation under the grammar-constrained
decoding entry above.

*Why:* a generator that knows the exact legal token set and type environment produces
fewer compile errors.

**Gates:** on a fixed set of generated inputs, the exported grammar and the parser agree
on accept or reject for 100% of cases; the export parses 100% of the GP-01 corpus; CI
fails on drift; the export version is recorded in the stability policy (`docs/ir-stability.md`).

### GP-04 — Language completion and 1.0 source stability

Closures, static-dispatch traits and slice call arguments are shipped in part: Phase-1
closures (one capture, one parameter), `trait`/`impl` desugared before IR emit, and
`&[T]` / `&mut [T]` at call boundaries. Remaining work, in four parts:

- **Closures beyond Phase 1:** multi-capture and multi-parameter closures (rejected with
  E2600 today), unannotated and non-`i64` captures (typed capture syntax with per-slot
  environment types), and closures passed to, returned from, or stored in functions.
- **Traits beyond static dispatch:** trait objects and dynamic dispatch, or a spec
  statement that they are out of scope.
- **Slices beyond the call boundary:** local slice bindings (E2032) and nested or
  struct-field slices (E2033).
- **Generic shape parameters:** not shipped.

Also complete the `Vec`, `String` and `Map` surface. MOC-12 evaluates the cost of these
abstractions; this item commits to shipping the remainder once MOC-12's gates pass. Then
publish a source-stability policy with a stated deprecation window, and tag 1.0 against it.

*Why:* their absence blocks idiomatic library code, for developers and for generators alike.

**Gates:** each construct compiles and runs on the native path and in the `mindc test`
evaluator (MG-04 parity), with a permanent fixture; a program of at least 10,000 lines
builds with no stubs; the stability policy is published before the 1.0 tag. Each
construct is parsed, checked and lowered by both the reference compiler and the
self-host front end (`examples/mindc_mind/main.mind`) in the same change, and the
self-host gates stay green; self-host changes ride one seed advance per integration
wave; a construct accepted by one front end and refused by the other turns the gate
red.

### GP-05 — Published compile-time program

Build three things. (a) A published end-to-end table of `mindc` source-to-native time,
for the LLVM path and the native backend, against `clang` and `rustc` on identical
programs, measured at the T2 tier of `docs/benchmarking.md`. (b) Incremental compilation
through the MOC-14 caches (module-level check cache, per-function native code cache with in-place relink); no demand-driven query layer. (c) A long-lived compiler daemon that serves builds, the MOC-15
language server and the GP-02 gate, reported as a cold and steady pair under the T3 rule.

*Why:* the only published compile-time numbers measure the frontend, so end-to-end and
incremental cost is unmeasured against peers.

**Gates:** the table regenerates from a checked-in MIND program on pinned hardware,
with exact commands and raw output (it needs bounded child processes with a timeout
and a monotonic clock in `std`, which land in the first post-reseed std wave); a
single-function edit in a 10,000-line project rebuilds in at most 50 ms p95 warm,
and a small project in at most 30 ms p50 as a stretch target; edit-to-diagnostic for
an edited module of up to 5,000 lines is at most 20 ms p95 with the rest of a
100,000-line project warm; a cold build and a warm build of the same source give
the same artifact hash; any runtime row follows the measurement protocol in Phase
19.6.2.

### GP-06 — Mechanized determinism contract and translation validation

Build two things. (a) A machine-checked model of the integer and Q16.16 semantics and of
canonicalisation to mic@3 bytes, checked by a proof tool that sits outside the compiler's
build and trusted base. (b) Per-build translation validation: where the MLIR path is
available, the native backend's output is compared with it for every emitted function in
the fixture corpus, and a disagreement fails the build. This comparison is a migration
check: where the MLIR path is not present (it becomes an option that the user selects),
translation validation runs against a reference
evaluator derived from the model in (a), and the enumerated cross-substrate conformance
grid of the one remaining engine is the lasting product gate.

*Why:* the determinism claim currently rests on tests over sampled inputs; a machine-checked
model and per-build validation cover the emitted code itself.

**Gates:** the canonicalisation result is checked with no axioms beyond those stated in
the model; translation validation covers at least 95% of emitted functions in the fixture
corpus; the public miscompilation counter reports zero open items in each release.
Mutation control: a planted miscompile in one native lowering rule (a swapped operand
order) is caught by translation validation and named by function.

*Firewall:* no proof tool becomes a dependency of `mindc`. This keeps the decision recorded
under Phase 13.5.

### GP-07 — Public pages state the shipped state

Update `docs/determinism.md`, the README and this roadmap so every GPU statement takes
one form: named integer (Class A) GPU operations, each with its real-hardware hash
gated in the commercial runtime's CI. Raise the coverage by adding a hash per named
operation, not by widening the sentence. The open-source compiler emits for the CPU;
floating-point GPU kernels remain roadmap. Name the operations, not a hardware
vendor, and refer to the commercial runtime by role, never by repository name or
link.

*Why:* the determinism page says GPU identity is roadmap, while the commercial
runtime's CI already gates named integer operations on real hardware; the public text
should state exactly that list.

**Gates:** the README, `docs/determinism.md` and this roadmap state the same GPU
scope, enforced by a docs check written as a MIND program (after MG-04) that fails
when the sentences differ; mutation control: widening one sentence to all GPU kernels
turns the check red; every named operation cites the gate that enforces it. This item
is a documentation change and lands as its own change, not with this roadmap entry.

### GP-08 — Open interop funnel

Build a `wasm32-wasip1` target and, once the operator decides its licence, a Python
binding for the CPU path. The wasm32 target lands in the performance stage, after the
native AArch64 encoder, as one more column of the instruction-selection table. The
Python binding is generated from the C ABI and adds no hand-written Python to this
repository; its packaging lives outside the compiler tree. This extends the Phase 10
Python-bindings deliverable (`mindlang`) and does not duplicate it. Today the
repository has only a benchmark-only pyo3 module (`src/python.rs`), no installable
Python package and no wasm32 target; the C ABI is the only open foreign interface.

*Why:* adoption starts with a single install step, and the funnel needs one open binding
before any commercial one.

*Driving demo (added 2026-11-11):* a web page runs a released MIND model, compiled to wasm32,
in the visitor's browser and shows its result hash. Next to it, the page shows the result
hashes of the native x86-64 and AArch64 builds. Those two hashes are recorded results from the
release CI evidence: the page labels them "recorded", not "live", and links each one to its CI
log. `wasm32-wasip1` has no threads and no GPU path, so batch size is the only live control; a
change of batch size changes the run but never the hash. Any value on the page opens to its
exact integer arithmetic. The page supplies the few WASI imports the program uses; the compute
is the `.wasm` file mindc emits, with no second runtime.

**Gates:** `wasm32-wasip1` output for each Core fixture gives the same result hash as
the x86 and ARM runs, and the `.wasm` file has the same sha256 when built on x86-64
and on AArch64; mutation control: a fixture whose wasm result differs turns the
cross-substrate suite red; after the licence decision, the binding installs from a
package index on Linux x86-64 and AArch64 and runs a documented example in CI; CI downloads
pinned browser engines (one pinned version of Chrome for Testing and one pinned version of
Firefox ESR, both named in the workflow) and runs the demo page headless in each, and the demo
model gives there the same result hash as its recorded x86-64 and AArch64 runs; the page
recomputes one shown value from its integer trace, and the result equals the module output.

### GP-09 — Conformance grows beyond the Core v1 operator set

Build a published operator catalogue. Core v1 has 17 operators (`docs/ops.md`), and
`tensor.matmul`, `tensor.transpose` and `tensor.conv2d` are already among them. Every
operator added carries a bit-identity fixture on AVX2 and NEON. The first slice is the
Phase 11 intrinsics not yet in the catalogue (`zeros`, `ones`, `softmax`, `randn`),
with `randn` after the RNG decision in Phase 24 and `softmax` on the strict
`std/detmath` exponential, followed by attention, layer normalisation, convolution
variants beyond `conv2d`,
quantisation and scatter.

*Why:* 17 operators cannot express the forward pass of a real model.

**Gates:** the catalogue count equals the fixture count; each operator gives identical AVX2
and NEON hashes in CI; the catalogue reaches 100 operators with fixtures; a reference
transformer block runs under `--require-strict-fp`.

### GP-10 — First-divergence trace across compiler stages and execution paths

*Status:* proposed, not built.

Build three things, in MIND and tested with `mindc test`. (a) `mindc build --trace-stages
<file>` in the pure-MIND driver writes one record per compiler stage: the token stream, the
parsed module, resolved names, the typed module, mic@3 before optimisation, mic@3 after each
pass of the pinned optimiser schedule once passes exist, and the native emit of each
function. A record holds the stage id, the item count and a hash of the stage's canonical
serialisation. (b) A trace-point run of a fixture program records, at every function
return, the function id, its call index and a hash of the returned value's canonical bytes.
The interpreter, the native ELF and the MLIR path write the same record format, on x86-64
and on arm64. (c) `mindc trace-diff <a> <b>` prints the first record that differs and,
inside a compile stage, the first differing item.

*Why:* the self-host smokes and the self-host fuzzer report the first differing byte of the
final MLIR, mic@3 or ELF (one of them guesses the subsystem from the surrounding function
name), and the D-gate, C-gate and GP-06 comparisons judge final results. None of them names
the stage or the function where two runs part. An order-dependent pass shows up only as a
cross-substrate red with no local symptom (`docs/INDEPENDENCE_ROADMAP.md`). A few dozen
hashes per fixture localise it, and two machines exchange hashes instead of artifacts.

**Measurement:** compile time with tracing on, on the T1 and T2 baskets, reported next to
tracing off. Tracing off does no extra work: the flag is read once by the driver and no
stage is serialised.

**Gates:** perturbing one optimiser rewrite makes `trace-diff` name that pass and nothing
earlier; perturbing the native lowering of one operation names the first function that uses
it, at the native-emit stage; a self-hosted stage traced against the frozen prior stage, and
the cross-substrate fixtures traced on x86-64 against arm64, give an empty diff; positive
control: under each perturbation the final artifact hash differs too; a run in which either
side crashed or wrote no records reports `unverified`, never an empty diff; with tracing
off, every artifact is byte-identical to a build without this feature (keystone and the
mic@3 flip smoke unchanged).

**Value bisection (added 2026-11-09).** A trace diff needs two runs that disagree. A
miscompile that gives the same wrong value everywhere gives two identical traces. For that
case the trace also keeps, on request, the full mic@3 bytes after each optimiser pass, and
the mic@3 VM runs each snapshot on the fixture inputs against the reference value of the
MOC-17 value oracle. The report names the first pass whose snapshot disagrees. When every
snapshot agrees and the native ELF does not, it names the native-emit stage and, through
(b), the first function. Nothing is rebuilt with passes disabled, so the defect cannot move
or disappear between the run that found it and the run that isolates it. **Gates:** a
planted wrong rewrite in one fold rule, giving the same value on x86-64 and arm64, is named
by its pass and by nothing earlier; a planted native-lowering defect is named at the
native-emit stage while every pass snapshot agrees; a snapshot the VM refuses reports
`unverified` for that pass, never agreement. The per-pass snapshots exist once the pinned
optimiser schedule does.

*Firewall:* the trace is a diagnostic file. It is never part of the evidence chain or of any
`trace_hash` preimage. The Python smokes keep their current role and are not extended; each
retires only once `trace-diff` covers its check.

*Depends on:* MG-04 (a MIND program reading and writing files under both `mindc test`
and `mindc run`), which the record writer and `trace-diff` need; the compile-stage
records can then start on the front end; the native-emit stage and the three-path
trace points wait on Gate 1 (#284). Architecture audit before implementation.

### GP-11 — Identity columns in the cross-language comparison suites

*Status:* proposed, not built.

Build the N-18 portfolio and the S-7 C/C++ comparison on one adapter protocol, and report
columns peers do not. (a) Each language configuration runs as a separate process that reads
one request per line (task id and input) and writes one result per line (a hash of the
output bytes, wall time, peak resident memory); a process serves many requests without
restarting. The request and result schema lives in one file, and CI checks every adapter
against that file, not against another adapter. (b) Three identity columns per task and
configuration: the same request run twice in one process and once in a fresh process; the
same request on x86-64 and on arm64; the same request at one thread and at N threads. Each
column reports the first differing output index, or `identical`. (c) The harness, the schema
check, the identity columns and the table writer are MIND code tested with `mindc test`.
Each peer adapter is only the shim its language needs to read a request and run the task; it
holds no comparison logic.

*Why:* 19.6.3 asks every report to show repeated-run hashes, while the comparison rows
planned in N-18 and S-7 compare speed, memory and size only. Identity is where MIND differs
from its peers, and a reader can check it from the table.

**Measurement:** the three identity columns beside the existing timing, memory and size
columns, per task and configuration.

**Gates:** the harness reports MIND identical on all three columns for every strict fixture,
and reports a deliberately nondeterministic stub (a reduction whose order follows thread
scheduling) as not identical in the thread column; positive control: the same stub still
produces valid timing rows; an adapter whose output fails the schema is refused, not scored;
a task a configuration cannot run is listed as unsupported, never scored as a pass or a
failure; floating-point tasks get identity rows only under a declared strict profile.

*Depends on:* the N-18 pinned-version manifest; MG-04 (file I/O under `mindc test` and
`mindc run`); bounded child processes with line-oriented pipes and a timeout, a
monotonic clock and a peak-resident-memory readout in `std` (std process and time
changes ride the first post-reseed std wave). Peer adapters are the only non-MIND
code; they live in a pinned peer-adapter bundle outside this repository and are
fetched by hash, so this repository adds no `.py`, `.sh` or `.ts` files. No public
number until the table reproduces from a clean checkout on another party's machine.

### Firewall — do not cross it

- No GPU identity claim wider than the gated scope in GP-07.
- No benchmark number published without its script, receipt and peer baseline.
- GPU deterministic kernels belong to the commercial runtime and are not planned in this
  open-source roadmap.

### Open questions — answer before this gets a milestone

- Licence of the Python binding (GP-08): open source, or commercial as the public docs
  describe today? This is an operator decision.
- Which proof tool GP-06 uses, and how it stays outside the trusted base, is decided by RFC.
- Licence policy for translations of HumanEval, MBPP and McEval-Hard (GP-01).
- No milestone dates are set; each item is sequenced after the gate it depends on.

## Research watch — implicit geometry as a tensor library workload (2026-10-28)

**Status: proposed; review REQUIRED before implementation. Not approved,
implemented, or scheduled.** Application/library research, not a new
compiler keyword or normative language-specification feature.

**Numerical candidate.** Evaluate analytic implicit functions,
signed-distance and zero-level-set predicates, CSG via min/max/negation,
and transformations over typed tensor grids. With identical Q16.16
input operands, min/max selects existing bit patterns without rounding;
this alone neither proves that two machines compute identical *operands*
nor guarantees geometric correctness, accurate surfaces, or exact
Euclidean distances after arbitrary CSG.

**Precision qualification.** Signed i32 Q16.16 in millimetres represents
[-32768, 32767.999985] mm, with a grid spacing of 1/65536 mm
(~0.01526 micrometres). This is representational spacing, NOT achieved
CAD tolerance. The 64-bit signed Q32.32 accumulation range and
three-axis squared-distance sums can overflow even when every coordinate
is representable. Require bounded local coordinates, tested overflow
semantics, scaling/tolerance budgets, and wider/adaptive-precision paths
where needed. An approximate lookup-table square root is not a
qualified CAD distance operator. Review
correctly rounded integer square-root or certified intervals if real
distances are needed; retain squared-distance predicates where valid.

**Qualification gates.** Property/fixture tests for near-zero
sign changes, tangencies, transforms, thin walls and CSG seams;
independent high-precision reference; CPU scalar parity and AVX2/NEON
replay with pinned input/output hashes; separate GPU floating-point
qualification. Benchmark robust geometry and batch performance against
existing kernels.

Only promote to a standalone optional MIND geometry library after
measurements and review; runtime specialization needs its own profiling
and approval. Rendering experiments remain with the separate rendering project.

Exact orientation and incidence predicates, support-function evaluation and directional-coverage certificates are further candidates of this watch, under the same qualification gates: an exact reference, tangent, overflow and degenerate negative cases, and the SHA-256 of the canonical output on CPU, GPU, TPU and NPU (a substrate with no run record is UNVERIFIED). Based on recent research.

## Research watch — programs compiled into fixed-weight integer circuits, a determinism showcase (proposed, 2026-10-31)

**Goal.** A small `examples/` program that takes a program for a tiny, frozen 8-bit register
machine and compiles it, with no training, into the fixed integer weights of a bounded recurrent
tensor circuit. One circuit step is one machine step; instruction and operand fetch use an exact
selection (argmax with a fixed tie-break) over one-hot encodings. Running the circuit must give the
same machine state at every step as a conventional reference interpreter for the same machine, and
the same per-step hashes on x86 and ARM. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

**Why it fits MIND.** Recent research shows that a neural network's parameters can be constructed
rather than trained, so that the network executes a simple CPU's state transitions exactly. Two
properties make that a MIND workload rather than a curiosity:

- **One wrong tensor result becomes a visible, located failure.** With wrapping integer
  arithmetic a matmul's result does not depend on summation order, so what a long run catches is a
  wrong lowering: a lane, a stride, a narrowing, a shift or a selection tie-break, and, where the
  spec saturates or rounds in Q16.16, any change in where saturation or rounding happens. One such
  difference flips a bit of machine state; from that step on the two traces share nothing, and the
  check names the first divergent step. A long run drives the same few operators through far more
  operand combinations than a single-kernel fixture does.
- **Every parameter is checkable.** The weights are a pure function of the program. The artifact
  binds machine-spec hash, program hash, compiler hash and weights hash in its evidence record, and a
  verifier re-derives the weights from the program and compares bytes: the Phase 23 provenance trail
  in its strongest form, a model whose every parameter has a known origin.

It is a showcase and a test instrument. Nothing here claims that a compiled circuit is faster than
native code; it is expected to be slower, and the measurement says by how much.

### Order of work

| Step | Work | Gate |
|---|---|---|
| 1 | Freeze the machine: 8-bit registers and memory, at most 16 opcodes, a defined result for every opcode on every input (wrap on overflow, a stated result for division by zero), with known-answer vectors | The reference interpreter (plain MIND integer code, no tensors) passes the vectors on avx2 and neon; vectors pinned by hash |
| 2 | Program-to-weights compiler in MIND: state encoding, one-hot fetch, one transition block per opcode; weights integer or Q16.16; shapes fixed at compile time | Weight bytes identical on avx2 and neon for every fixture program |
| 3 | Circuit runner: one bounded recurrent step per machine step, using only integer matmul, wrapping or saturating add as the spec states, and the exact selection | Exhaustive single-step check: every opcode applied to every combination of the values it reads (at most two 8-bit registers and one addressed memory byte, so at most 2^24 cases per opcode), with every other state field taken from a fixed seeded background and checked unchanged; the circuit's next state equals the reference interpreter's in every case |
| 4 | Long-run check: seeded random programs up to 10^6 steps, one state hash per step | Circuit and interpreter hashes equal at every step, and avx2 equals neon; the first divergence is reported with its step and state field |
| 5 | Evidence record binding the four hashes; re-derivation check | `mindc verify` detects a one-byte change in any of the four; re-deriving the weights from the bound program reproduces their bytes |
| 6 | Measurement: time per machine step, peak RSS and weight size, against the reference interpreter and against the same algorithm written directly in MIND and compiled natively | Reported as numbers, not asserted. A GPU run is a separate milestone and is not claimed until its hashes equal the CPU hashes |

### Acceptance gate

- **Positive control:** two fixture programs (8-bit multiply by repeated addition, a bounded sort of
  8 bytes) match the reference interpreter at every step on avx2 and neon.
- **Mutation controls:** changing one weight by one unit makes step 3 or step 4 report the first
  divergent step; reversing the selection tie-break turns the check red on a fixture that contains a
  tie; a reference interpreter with one opcode altered is caught by step 3, so the comparison cannot
  pass vacuously.
- A run in which either side crashed or wrote no trace is reported as unverified, never as a pass.

### Falsification

Kept out of CI, as a demonstration only, if the long-run check catches no planted single-operator
lowering mutation (a lane, stride, narrowing, shift or tie-break change in one operator) that the
existing per-operator cross-substrate fixtures miss at equal run time. Dropped entirely if some
opcode of the frozen machine cannot be expressed with exact integer or Q16.16 weights.

### Firewall — do not cross it

- Integer and Q16.16 only on the execution path: no floats in the weights, the selection or the
  trace; overflow behaviour is written per opcode in the spec.
- No trained weights, and no code, tests or weights taken from any published implementation; the
  build is independent, from the frozen spec.
- I/O stays in the host program; the circuit has no system-call path.
- Example and library path only; nothing enters the default build and no language feature is added
  for it. A reusable piece such as the exact selection enters `std` only with its own operator
  fixture.

### Compiler dependencies — ordered after

1. Tensor lowering on the native backend that a user program can reach for integer matmul, row
   reduction and selection (`docs/INDEPENDENCE_ROADMAP.md` C4: today these are hand-emitted selftest
   kernels, and MLIR is the only general tensor path). Until it lands, steps 2-4 run on the MLIR path
   and the example is not described as Rust-independent.
2. The integer division, remainder and shift contract settled across interpreter, MLIR and native
   (D-2), so the reference interpreter gives one answer on every path.
3. The exact selection operator in the GP-09 operator catalogue, with its AVX2 and NEON fixture.
4. `mindc test` running a chosen backend, so the differential runs on both MLIR and native.
5. A MIND program reading a file, and allocating a vector, under the reference compiler (today
   `mindc test` traps on file, string and vector-allocation intrinsics, and `mindc run` refuses a
   mixed native and JIT link). Until then fixture programs are compiled in as constant arrays.

Narrow-integer types (C2) are not a dependency: machine values are held in `i64` and masked to 8
bits after every operation, as the spec states. An `i8`/`u8` variant is added only after C2's
general narrow-integer path lands.

### Open questions — answer before this gets a milestone

- What is the smallest opcode set that still runs a non-trivial program: 8 or 16?
- Straight-line programs only, or a program counter with branches (exact selection on the counter)?
- Should the long-run check join the cross-substrate CI suite, or run as a scheduled job because of
  its run time?

Proposed; a showcase and a test instrument, not on the critical path. Nothing built. Ordered after
the compiler dependencies above; an architecture audit verdict is required before implementation.

## Tracked roadmap items (moved from issues #293 and #294, status 2026-10-28)

> **Status: tracking; nothing below is claimed shipped unless its state is Done.**
> Issue #293 (P0 roadmap: strict determinism, end-to-end compile speed, native
> C/C++ parity and ecosystem conformance) and issue #294 (north star:
> native-independent language plus Python-like instant scripts, one MIND syntax)
> are closed; every item from both is tracked here instead. Each row keeps the
> issue's own wording for the item (`…` marks an omitted clause), its state as
> checked against `main` at `9de3d64d` on 2026-10-28, the evidence (a commit on
> `main` with its subject, or a `file:line` on `main`; a draft pull request or an
> unmerged branch is named only as context) and the next step. Plan IDs (MOC, MG,
> GP, Phase) point at sections of this roadmap; their order and gates are
> unchanged. A row moves to Partial or Done only with a commit or `file:line` on
> `main` as its evidence; an In progress row names the open draft pull request
> that carries the work.

Line citations into `docs/roadmap.md` refer to `9de3d64d`; cite section
headings when a row is next updated. Rows S-1, S-4, S-7, S-gate and Gate 1
were re-checked at `c32716aa` on 2026-10-31.

States: **Done** (on `main`), **Partial** (some of it on `main`), **In progress**
(carried by an open draft pull request), **Not started** (nothing on `main`),
**Direction** (a constraint or goal, not a deliverable).

Totals: #293 has 45 items (Partial 19, In progress 3, Not started 20, Direction 3); #294 has 26 items (Done 2, Partial 7, In progress 1, Not started 12, Direction 4).

### P0 acceptance items (from #293)

IDs follow the issue's sections: D is the determinism contract, S end-to-end
compiler speed, C native/MLIR correctness and C/C++ integration parity, E the
cross-ecosystem compiler contract; Gate 0 to Gate 5 are the sequencing gates and
DoD the deliverables and definition of done.

| ID | Item (issue wording) | State | Evidence | Next step |
|----|----------------------|-------|----------|-----------|
| D-1 | Define a machine-readable semantic profile manifest and conformance version for strict integer, Q16, scalar f32/f64, supported reductions and explicitly relaxed operations. … unsupported combinations refuse. | Partial | Strict-FP attestation fails closed (`src/ir/fp_mode.rs:243`; `verify --require-strict-fp`, `docs/determinism.md:41`); `mindc conformance --profile` exists (`src/bin/mindc.rs:193`, `tests/conformance/cpu_baseline/`). `docs/semantic-profile.tsv` lists construct × target × profile from the test tables; the docs-claims job keeps it fresh. The list has a version, and the job is red when a cell changes and the version does not. `mindc conformance` does not read the list. | Let `mindc conformance` read the list and its version, and add one refusal fixture for an unadmitted combination. |
| D-2 | Adjudicate all existing scalar oracle disagreements before expanding the native lane. In particular, settle `/ 0`, `% 0`, `INT_MIN / -1`, unsigned arithmetic, signed/narrow shifts, overflow/truncation and integer truthiness across interpreter, native, MLIR and C ABI. | Partial | The spec decision is at `docs/determinism.md:55-62` (`x / 0` = 0, `x % 0` = 0, `INT_MIN / -1` = `INT_MIN`). `docs/ENGINE_CONSUMER_LIST.md:628-646` still records eight different answers across the engines. The exit-79 decision from #284 is pending. The Phase 27 parity-gate plan is only on branch `roadmap/ecosystem-20261024` (`16183451`). | Route every interpreter and IR-interpreter Div/Mod through one shared helper that follows the `docs/determinism.md` §1 table; add a three-path (interpreter, MLIR `.so`, native ELF) edge-vector differential test; record the #284 exit-79 decision in CHANGELOG. |
| D-3 | Enumerate strict floating-point corner cases: signed zero, infinities, NaN propagation/payload policy, signaling NaNs, rounding modes, subnormals and FTZ/DAZ, conversions, contraction/FMA, associative rewrites, vector-width dependence and host libm. | Partial | `docs/determinism.md:96-106`: the infinity, NaN, `pow`/`powr`, NaN-ordering and rounding (round-to-nearest-even) rows are planned (📋); scalar f64/f32 with no FMA contraction is CI-gated on x86 and ARM64 (line 103). No rows for signed zero, signaling NaN, subnormals/FTZ/DAZ or conversions. | Extend the `docs/determinism.md` §2 table with a bit-exact / normalized / refused verdict for each corner case, and add fixtures to `tests/cross_substrate_identity.rs`. |
| D-4 | Finish vector reductions, deterministic transcendental implementations, and accelerator equivalence per operation/dtype/device, never as a blanket all-GPU claim. | Partial | f32 BLAS dot/L1/matmul are on the strict tier (`docs/determinism.md:104`); `std/detmath.mind:1` is a deterministic transcendental tier (Phase 17.6). Tensor `sum` and `mean` in f32 and f64 add in one fixed order, compared bit for bit on x86 and ARM64 (`tests/order_of_sum.rs`); GPU reductions and a vendored libm are planned. GP-09 has no fixtures yet. | Give the builtins a vendored libm, and add the first accelerator fixture of GP-09. |
| D-5 | Specify explicit entropy, clock, filesystem enumeration, locale, network arrival ordering, scheduler results and environment inputs at the runtime boundary: deterministic given canonical recorded inputs, not independent of the real world. For asynchronous/parallel workloads, define deterministic completion/effect trace ordering or an explicit relaxed admission tier. | Partial | Clock and entropy intrinsics are classified, with a build gate, `--allow-nondeterministic` and `verify --require-deterministic` (`docs/determinism.md:248-290`, `src/intrinsics.rs`). A file read labels the evidence `nondeterministic` (docs/determinism.md, "The label is stricter than the build gate"). No locale, network-ordering, directory-enumeration-order, scheduler or async trace-order contract on `main`. | Hash declared file inputs into evidence-chain input links (RFC 0016 §4) and add a sorted-enumeration contract test for directory listing. |
| D-6 | A changed optimization, instruction selection, cache hit, or compilation route must preserve strict observable behavior. Cache keys include IR, toolchain, target/profile, ABI, flags, dependency interfaces and all behavior-changing feature gates. Reject cache poisoning and noncanonical serialization. | Partial | `55244462` fix: fold compiler + toolchain identity into the artifact cache key; `e6625924` fix(build): sort the walked source set and key the cache on every module. Key tests at `src/build/cache.rs:550-687` cover source, target, optimize, version and fingerprint. Not in the key: feature gates, ABI, dependency interfaces. No poisoning or noncanonical-serialization rejection test. No per-route behaviour-preservation gate (GP-06 is a plan). | Add a cache-poisoning test (corrupt a cached object, expect a fail-closed rebuild) and a test that flipping each behaviour-changing feature gate changes the key. |
| D-7 | Maintain independent canonical-IR digest, target/toolchain-specific build identity, result digest, effect-trace digest and signing state with domain separation and versioned preimages. Test tampering, stale toolchain pins and mismatched declared/actual conformance. | Partial | `mindc verify` recomputes `trace_hash`, re-derives determinism/fp_mode and pins the signer (`src/bin/mindc.rs:315-373`). Versioned domain tags at `src/eval/mlir_build.rs:548` and `src/project/build_input_snapshot.rs:148` (`mind-build-inputs-v1`). `3ad0a714` ci: gate that JSON is never an evidence-hash preimage. No separate result digest or effect-trace digest. | Add `result_digest` and `effect_trace_digest` fields with their own domain tags to the evidence chain, plus tamper and stale-toolchain-pin negative tests in `mindc verify`. |
| D-gate | Gate: on x86-64 and arm64 real hardware, repeat execution with different allowed thread counts and process restarts; compare interpreter ↔ native ↔ MLIR for identical declared strict profiles (exit status, stdout/stderr, filesystem/effects, result bytes), include negative/refusal fixtures. | Partial | The `cross_substrate_identity` job runs on x86 and a real arm64 runner (`.github/workflows/ci.yml:418-446`); a thread-count-independence canary exists (`tests/cross_substrate_identity.rs:108`). Missing: a three-way interpreter/native/MLIR comparison of exit, stdout/stderr and effects; process-restart repeats; refusal fixtures under one declared profile. | Add a CI job that runs each strict fixture through the interpreter, a native ELF and an MLIR `.so` on both runners and diffs exit, stdout, stderr and effects. |
| S-1 | Keep T1 frontend microsecond benchmarks explicitly frontend-only. Add continuous T2 fresh process to native executable/shared library/object complete measurement … Record each stage and total wall time using both direct-native and fallback paths where supported. | Partial | T1 is labelled frontend-only (`benches/compiler.rs:50-57`, `docs/benchmarking.md:21`). A T2 `e2e_compile_shared` bench covers `--emit-shared` over MLIR + clang (`benches/compiler.rs:181-210`, `docs/benchmarking.md:22`); it is skipped when tools are missing. `e762cb8a` perf: gate end-to-end compile time by a same-run paired A/B against the base (#311) adds `e2e_native` (`mindc build --backend native`, executable) and gates both rows in the `e2e-gate` job. Still no object target and no per-stage timing. | Add an object-emit row and per-stage timestamps (S-6) to the existing end-to-end rows. |
| S-2 | Maintain workload baskets: minimal scalar; data-structure/ownership; 10/100/1000-function projects; 10+/100+ modules/import graph; tensor kernels; heavy generics/monomorphization; and production-representative consumers sanitized for public benches. | Not started | Only small/medium/large sources exist (`benches/compiler.rs:63-65` for T1, `:194-197` for T2). No basket set on `main`. | Check in generated 10/100/1000-function and 10/100-module projects under `benches/workloads/` and wire them into the T2 sweep. |
| S-3 | Benchmark cold clean build, no-op rebuild, single private-function change, public interface/ABI change, and parallel project rebuild. Require a verified dependency graph, stable interface hashes, fine-grained invalidation and no timestamp-only invalidation. | Partial | A no-op rebuild cache-hit correctness test exists (`tests/mindc_cache_phase_f.rs:199`); `e6625924` keys the cache on every module. No benchmarks for the five scenarios and no stable interface hashes. Incremental compilation is a plan (GP-05). | Add a criterion group timing the five rebuild scenarios on a 100-module project and assert that clean and cache-hit artifacts have equal mic@3 digests. |
| S-4 | Extend the existing +10% one-sided regression guard to T2 per representative size on isolated/quiet hardware, without weakening existing T1 gates. … False noisy CI runs are unmeasured/HOLD, not PASS. | Partial | `e762cb8a` perf: gate end-to-end compile time by a same-run paired A/B against the base (#311): the `e2e-gate` job (`.github/workflows/bench-gate.yml`) decides T2 warm/cold and T2-native by a one-sided paired rule (FAIL when the candidate is proven at least 3% slower, INCONCLUSIVE when the interval is wider than 12%). It is not in `.github/required-ci-jobs.tsv`, it runs on hosted runners rather than isolated hardware, and there is no peak-RAM capture. | Add a peak-RSS column to the paired runner and an `e2e-gate` row to `.github/required-ci-jobs.tsv`; move the decision rule into a MIND gate program once MG-04 lets MIND read files; the Python gate is not extended further. |
| S-5 | Measure T3 persistent compiler/service cold startup and warm steady independently, as well as first-build behavior after compiler upgrade. Maintain a non-regressing cache-disabled path. | Not started | `docs/benchmarking.md:23` says T3 service harnesses are out of tree. No compiler daemon; the T3 daemon is a plan (GP-05). | Write an in-tree T3 harness that times the first and the Nth `mindc check` request against a long-lived process, reported as a (cold, steady) pair. |
| S-6 | Add compiler-cost accounting per feature: parse/typecheck, canonical emit, analysis/proofs, optimization, instruction selection, serialization, link and disk/cache I/O. | Not started | No per-stage timing or cost flag in `src/bin/mindc.rs` and no stage-timing commit on `main`. | Add `mindc build --time-stages=json` that emits per-stage wall time and peak RSS, and record it in the T2 bench. |
| S-7 | Produce repeatable apples-to-apples C/C++ comparisons using pinned GCC/Clang and matching T2 build modes (`-O0`, `-O2` or equivalent), incremental/link time, p50/p95, peak RAM and executable size. Test runtime correctness and throughput separately; publish losses and unsupported cases. | Partial | Runtime comparisons against clang exist (`bench/RESULTS-beat-clang-igemm-2026-08-21.md`, `bench/fft/harness.c`, `scripts/mind-vs-rust/run.sh`). `e762cb8a` adds same-session T2 reference rows for clang (`-O3`, shared object) and rustc (`opt-level=3`, cdylib) (`e2e_reference`, `docs/benchmarking.md`). No gcc row, no `-O0`/`-O2` modes, no peak-RAM or size column. | Extend the existing `e2e_reference` rows with gcc, `-O0`/`-O2` build modes, peak RSS and binary size; no new shell script. |
| S-gate | Gate: per-CI artifact records a complete timing breakdown and its paired correctness outcome. … speed regressions >10% against the frozen baseline fail … A faster but incorrect compiler is RED. | Partial | The T1 +10% one-sided guard against a frozen floor and, since `e762cb8a`, the same-run paired T2 gate exist (`tools/bench_gate.py`, `.github/workflows/bench-gate.yml`); neither is release-required. No per-CI T2/T3 stage breakdown paired with correctness outcomes. | Have `bench-gate.yml` upload a JSON artifact pairing each workload's stage timings with its correctness test result. |
| C-1 | Finish #284's admitted native path and preserve its frozen 10 downstream programs / 35 runtime cases qualification contract before declaring a native cutover; respect its still-open extern C, std calls, generated operator differential, source-context and error-semantics gates. | In progress | Draft PR #284 (open). Its body records 4 of 10 frozen programs refusing with `lane.extern.unimplemented`, 48 unmet source-context expectations and a pending exit-79 decision. Related unmerged branches: `fix/imported-extern-abi-20261022` (`e7789360`), `test/native-lane-op-differential-20261021` (`a47eb5ce`). | Merge `main` into #284 to clear its conflicts, then land the extern-C admission so all 10 frozen programs build. |
| C-2 | Eliminate value-position field access panics and silent placeholder constants; complete struct/enum/string/array/tensor aggregate calls and returns, ownership, alignment, visibility and cross-module ABI. Add real C interoperability fixtures: C calling MIND and MIND calling C across x86-64/arm64, static/shared builds, varargs …, unwind boundaries, callbacks, symbol versioning, headers and layout checks. | Partial | On `main`: `tests/cross_module_field_access_run.rs`, `tests/extern_c_phase_a.rs`, `tests/extern_c_phase_b.rs`, `tests/extern_c_phase_c.rs`, `tests/ffi_header.rs`, `tests/cross_module_cdylib_compose.rs`, `tests/narrow_call_abi.rs`. MG-05 (E6009) is open. No arm64 C-calls-MIND fixtures, varargs, unwind, callbacks or symbol versioning; the variadic planner is only on branch `feat/native-variadic-plan-20261015` (`ab90d595`). | Add a `tests/ffi_conformance/` suite with C-calls-MIND and MIND-calls-C fixtures (struct by value, callback, shared and static) running on both CI runners. |
| C-3 | Introduce deterministic resource lifetime semantics with RAII-equivalent finalization for memory, file descriptors, sockets, mapped memory and foreign handles, plus explicit ownership/borrowing/regions, reliable transfer and destruction order. | Not started | No finalization or destruction-order commit on `main`; MOC-09 is the plan. #291 and #292 (merged 2026-10-29) and the closed draft #289 are explicit-free work, not RAII. The MOC-09 refinement of 2026-12-10 is the specification input. | Amend RFC 0010 for scope-exit finalization of file handles and allocations, with a compile-fail corpus for use-after-move and double-free. |
| C-4 | Build performance-bounded parametric generics and compile-time specialization with reproducible symbol names, coherence rules, type-safe interfaces, separate compilation, and a hard cap/report for monomorphization work and code size. | Partial | A bounded monomorphization slice with a fail-closed gate (`src/eval/abi_gate.rs:105-136`); `04136564` feat(lang): closures Phase 1 — monomorphic i64-capture, direct-apply (#267). No coherence rules, monomorphization report or separate-compilation contract; GP-04 and MOC-12 are plans. | Emit a per-build monomorphization count and code-size report and fail the build above a configured cap. |
| C-5 | Improve debugging/profiling/debug symbols, compiler diagnostics, sanitizers and reproducible minimal crash bundles before claiming parity with mature C/C++ toolchains. | Partial | `ab26bd50` fix(runtime): report a failing native assert's span and message before abort (#298). No file:line:col yet (MG-02). Debug info is off by design (`src/eval/mlir_build.rs:461`). No sanitizer CI for native output and no crash bundles (MOC-16 is a plan). | Implement MG-02: carry a per-module file:line:col table into lowering and print it in trap messages. |
| C-6 | Scope freestanding/embedded, custom allocators, atomics/memory model, volatile/MMIO, interrupts, linking and target ABIs as a later separately qualified profile, not an implicit consequence of native ELF. | Direction | A scoping decision deferred to Gate 5, not a current deliverable. This row records the deferral; no freestanding profile is claimed. | None until Gate 5. |
| C-gate | Gate: compile and run the frozen admitted programs under native and reference paths; differential property/fuzz tests detect miscompiles; FFI layouts and resource lifetimes survive sanitizers. Zero ABI guesswork or implicit fallback. | In progress | The native-vs-MLIR qualification of the frozen programs lives in draft #284. The generated operator differential is on branch `test/native-lane-op-differential-20261021` (unmerged). The `mindfuzz` differential tests on `main` cover part of this. No sanitizer FFI gate. | After #284 lands, add a CI job running the 10 programs / 35 cases native-vs-MLIR, with ASan on the FFI fixtures. |
| E-1 | Memory/retrieval: stable record and score serialization; deterministic Top-K including tie-breaks; index snapshot, query configuration and scoring instant explicit; … Reproduce equal ranked IDs/evidence from the same input snapshot. | Not started | No consumer contract test on `main`; a `score_topk` packed form is only mentioned at `std/blas.mind:8`. | Add a public fixture that ranks a fixed snapshot with tied scores and asserts identical ranked IDs and a digest across x86 and ARM. |
| E-2 | Routing/agents: bounded-latency Q16/int8 kernels, stable request→capability decisions, explicit model/catalog version identity, signed/unsigned separation, deterministic refusal and structured native I/O. Record compiler T2 and endpoint p95 separately. | Not started | Building blocks only: routing runtime intrinsics (`57b5c63e`, `src/intrinsics.rs`) and the int8 AVX2 microkernel (`ef2416fd`). No routing consumer contract test and no separate p95 record. | Add a routing fixture that fixes a catalog version and asserts identical capability decisions and refusal codes across runs and ISAs. |
| E-3 | Governance/verdicts: exact integer/Q16, domain-separated versioned manifests, typed authority/effect boundaries, reproducible policy decisions and verifier-readable artifact lineage. … replay and hostile mutation tests are required. | Not started | Primitives exist (evidence-chain lineage via `--parent` `trace_hash`, `src/bin/mindc.rs:453`; fail-closed `verify`), but no governance consumer fixture with replay and hostile-mutation tests. Typed effects are MOC-08 (plan). | Add a policy-decision fixture with a replay test and a mutated-manifest negative test that must fail `verify`. |
| E-4 | Inference/numerics: native tensor/aggregate ABI, compile-time shape checks, strict reduction specification, deterministic RNG, vector and accelerator feature negotiation, transparent fast-path fallbacks. | Not started | Pieces: `907ecb8d` static-shape tensor-param descriptor ABI status; strict f32 BLAS (`docs/determinism.md:104`). Deterministic `randn` is planned (`docs/determinism.md:246`). No inference consumer test separating check, build, run and cross-target results. | Add an inference fixture (small MLP forward) reporting separate CHECKS, BUILDS, RUNS and STRICT_CROSS_ISA outcomes. |
| E-5 | Vector search/math: declared float equivalence limits, fixed total ordering for ties/NaNs, exact-mode score/reference kernels, importable zero-copy buffer ABI, reproducible calibration and performance roofline evidence. | Not started | NaN total order is planned (📋, `docs/determinism.md:101`). Roofline appears only as T0 reporting guidance in `docs/benchmarking.md`. No consumer fixture. | Add a vector-search fixture with NaN and tie inputs that asserts a fixed total-order result on both ISAs. |
| E-6 | Orchestration/distributed: explicit logical-clock and event-input model, canonical stream framing, bounded cancellation/backpressure, deterministic replay receipts; separate nondeterministic external effects from the pure compute region. | Not started | No logical-clock, replay-receipt or backpressure commit on `main`. Plans: Phase 13.6 and MOC-10. | Specify the event-input and replay-receipt format in an RFC and add a replay fixture fed by recorded inputs. |
| E-7 | Build a machine-readable consumer contract matrix with independent `CHECKS`, `BUILDS`, `RUNS`, `NATIVE`, `STRICT_CROSS_ISA`, `STRICT_GPU`, `EVIDENCE_VERIFIED`, `SIGNED`, `T1/T2/T3_MEASURED` fields, version pins, reproducible command and link to test artifacts. | Not started | No matrix on `main`. Plans: MOC-18, and a capability truth table on unmerged branch `roadmap/capability-truth-table` (`694f8547`). `ecd8be99` ci: automated pull-request review and public-leak check (#305) supports the no-leak constraint. | Commit a `docs/consumer-matrix.json` schema with those independent fields and a CI check that fails when a RUNS or NATIVE cell lacks an artifact link. |
| E-gate | Gate: minimum one independently executed representative test for each consumer class and an explicitly recorded BLOCKED status where a compiler surface is not ready. | Not started | No consumer-class fixtures on `main` (see E-1 to E-6). | Seed the matrix with all six classes marked BLOCKED, then flip each as its fixture lands. |
| Gate 0 | Gate 0 / immediately: freeze semantic tables and benchmark baselines, gather current T1/T2/T3 + error/correctness inventory, unify edge-case oracle, triage open regressions. | Partial | The T1 baseline is frozen in `tools/bench_gate.py`; the edge-case divergence inventory is at `docs/ENGINE_CONSUMER_LIST.md:628-646`. No frozen semantic table, no T2/T3 baseline and no unified oracle. | Commit frozen T2 baselines and one shared integer-edge oracle used by every engine. |
| Gate 1 | Gate 1 / native admission: finish #284 and frozen downstream native-vs-reference qualifications; establish two-ISA deterministic strict checks and full T2 guard. | In progress | Waits on draft #284; checkpoint ownership is tracked in #281. A same-run paired T2 guard exists (`e762cb8a`) but is not release-required (S-4). | Clear the #284 conflicts and finish its remaining checklist items (extern C, exit-79 decision, source-context triage). |
| Gate 2 | Gate 2 / integration: aggregate ABI and C/C++ FFI; resource lifetime, module graph, stable cache, fail-closed dependencies; consumer-class fixtures. | Not started | Plans only: MG-01 (fail-closed imports), MG-05 and MOC-01 (aggregate ABI). `37cf0f4f` fix(test): resolve bare calls into imported sibling modules in mindc test (#297) fixed `mindc test` import resolution only. | Implement MG-01: use the `check` import resolver in `build`/`run` and prove byte-identical artifacts over `std/` and `examples/`. |
| Gate 3 | Gate 3 / zero-cost abstractions: measured generics, iterators and ownership; proof-preserving optimization; C/C++ parity suites and developer tooling. | Not started | Plans only: GP-04, MOC-12, GP-06. Gates 0-2 are unmet. | None until Gate 2; track through the GP-04 and MOC-12 acceptance gates. |
| Gate 4 | Gate 4 / expanded strict substrates: broader float, SIMD reductions, GPU/accelerator and distributed deterministic execution per admitted operation/device, with hardware evidence or honest relaxed tier. | Not started | Some strict-tier pieces exist (f32 BLAS strict, `docs/determinism.md:104`; `std/detmath.mind`); the gate waits on Gates 0-3. GP-09 is a plan. | None until Gate 3; GP-09 first-slice fixtures are the entry point. |
| Gate 5 | Gate 5 / embedded/freestanding: only after target ABI, memory model, allocator and actual hardware conformance are established. | Not started | No freestanding profile on `main`; its prerequisites are unmet. | None until Gates 0-4 pass. |
| Vetoes | Release vetoes: any silent wrong answer, unqualified default strict path, unfrozen or missing speed comparator, hidden required CI skip, native binary without actual execution, missing provenance fields, or unverified signing claim. | Direction | A standing policy, not a deliverable. Partial enforcement on `main`: `scripts/check_claims.py`, `tests/fail_closed_capability_skip.rs`, `verify --require-strict-fp` / `--require-deterministic` (`src/bin/mindc.rs:324`), the T1 bench gate. | Encode the veto list as a release checklist written in MIND that fails when any required CI job is skipped. |
| Invariants | Non-negotiable invariants 1-5: correctness and deterministic strict execution always outrank speed; compilation speed is a release budget across the entire pipeline; do not duplicate active native-compiler work; keep claims scoped and falsifiable; respect publication boundaries. | Direction | Constraints, not deliverables. Invariant 5 is supported by `40fb0e72` (#301), `a5737868` (#304) and `ecd8be99` (#305, public-leak check). | None: apply as review criteria. |
| DoD-1 | `docs/roadmap.md` gains a concise Deterministic Native Compiler & C/C++ Parity section linking the existing MOC, RI, benchmarking and determinism work to these P0 acceptance gates; no duplicate roadmap numbered systems. | Not started | No such section. Partial overlaps that do not link the P0 gates: "Measured toolchain gaps" (`ad375fc4`, #299) and "Compiler and language gap program" (`2c5c2389`). This tracking table is not that section. | Add the concise section, mapping the D, S, C, E and N rows to MOC, GP, MG, PGRO, Phase and RI items; new proposals reuse an existing scheme and no further numbering scheme is introduced. |
| DoD-2 | One pinned machine-readable supported construct × target × profile semantic matrix; golden edge vectors, negative tests and independent cross-ISA reproducer. | Partial | `mindc conformance --profile cpu` with `tests/conformance/cpu_baseline/`, and the `cross_substrate_identity` gate on x86 and arm64 (the job of that name in `.github/workflows/ci.yml`). The construct × target × profile list is `docs/semantic-profile.tsv` (short form `docs/semantic-profile.md`), made by `scripts/semantic_profile.py` with a CI drift check. | Turn `no test` cells into tests, first the MLIR and interpreter columns of the conformance programs. |
| DoD-3 | One paired correctness + T1/T2/T3 release report, including unchanged-module and invalidation benchmarks, memory/size and baseline trace. | Not started | No T2/T3 release report on `main`; the T2 bench has no report and T3 is out of tree (`docs/benchmarking.md:23`). | Produce `bench/RESULTS-t1-t2-<date>.md` from the T2 sweep with commands, hashes, p50/p95, RSS and size. |
| DoD-4 | One public aggregate consumer capability board without private project identity. | Not started | No board on `main`. Plans: MOC-18 and the capability truth table on branch `roadmap/capability-truth-table` (`694f8547`, unmerged). | Merge or re-propose the capability truth table plus claim lint (`694f8547`) as the board's base. |
| DoD-5 | One portable C/C++/MIND FFI conformance suite, plus separately measured toolchain comparisons. | Partial | x86 extern-C and header tests exist (`tests/extern_c_phase_a.rs`, `tests/extern_c_phase_b.rs`, `tests/extern_c_phase_c.rs`, `tests/ffi_header.rs`, `tests/cross_module_cdylib_compose.rs`); runtime comparisons against clang exist (`bench/RESULTS-beat-clang-igemm-2026-08-21.md`). No portable two-ISA FFI suite and no compile-time toolchain comparison. | Create `tests/ffi_conformance/` with C headers and layout checks, run on both CI runners. |
| DoD-6 | Each milestone has owner, dependencies, repro command, source + toolchain hashes, CI link, explicit PASS/HOLD/FAIL, and measured results. | Not started | No milestone ledger for these items on `main`. | Add owner, dependencies, repro command, hashes, CI link and PASS/HOLD/FAIL columns to these tables as each item gets a milestone. |

### North-star items (from #294)

| ID | Item (issue wording) | State | Evidence | Next step |
|----|----------------------|-------|----------|-----------|
| N-1 | `mind hello.mind`: immediate script execution, no explicit build step. | Not started | `src/main.rs:178-182`: `enum Commands { Eval(EvalArgs), Repl, Pkg(PkgCmd) }`, no file-positional entry; the last change to `src/main.rs` is `2af2b64c` feat: bound compiler materialization work. No direct-run commit on any branch. Draft #284 does not touch `src/main.rs`. | Write the P0-A CLI spec (`docs/cli.md` plus an RFC) first; implement direct run as `mindc exec <file>.mind`, accepting a `#!` first line, over the same compile pipeline, with `mind <file>.mind` as a thin alias, rather than growing the Rust `mind` binary. |
| N-2 | `mind -e '<source>'`: evaluate source. | Not started | `src/main.rs` has only the `eval` subcommand (`EvalArgs`) and no `-e` short flag. | Specify `-e` in the P0-A CLI matrix (stdout/stderr, exit codes, args), then implement it on the same `mindc exec` path. |
| N-3 | `mind repl`: persistent typed interactive session. REPL is a persistent environment with deterministic effect ordering, transaction-like failure isolation and no stale inconsistent type/shape state. | Partial | `Repl` (`src/main.rs:180`) and `fn run_repl()` (`src/main.rs:703`) exist. The environment is `HashMap<String, i64>` (`src/main.rs:704`): i64 values only, no typed or shape state, no transaction isolation, no effect ordering. MOC-16 (REPL and debugger) is open. | Write the REPL semantics section of the P0-A spec and add REPL-vs-AOT conformance fixtures for the admitted pure subset. |
| N-4 | `mindc build --release`: ahead-of-time native executable or shared library. | Done | `src/bin/mindc.rs:75-82`: the `Build` subcommand with `--release` ("Build in release mode (equivalent to --optimize=release)"). Artifact production is tested: `tests/multimodule_determinism_run.rs:177-232` builds `--release --emit=binary` twice and asserts byte-identical executables; `tests/phase_g_keystone_bootstrap.rs:241-275` runs `mindc build --release` to a shared library and asserts only that the file exists. | None. |
| N-5 | `mindc run`: project build and execution. | Done | `src/bin/mindc.rs:126-130`: the `Run` subcommand ("Build and run a MIND project.") with `--release`, implemented by `run_project` (`src/project/mod.rs:2858`). `docs/roadmap.md:1793-1807` records projects built and run through `mindc run` with checked exit codes. No in-tree test yet runs a project through `mindc run` and checks its output. | Add a positive in-tree `mindc run` test (small project, checked stdout and exit) so this row is proven by the test suite. |
| N-6 | Top-level statements/expressions lower via deterministic script-module desugaring into an implicit entry function (named, versioned, source-mapped). Existing explicitly declared `fn main()` must remain compatible; specify whether mixing both forms is allowed … error reporting, return/exit values, stdout/stderr, import resolution, command-line args and stdin, module initialization order, top-level side effects and resource lifetimes. | Not started | No implicit-entry or script-desugaring commit on `main` and no spec under `docs/specs` or `docs/rfcs`. | Draft an RFC for the script-entry desugaring that covers each listed semantic point, and get owner sign-off before any code. |
| N-7 | P0-A — Freeze the exact direct-run UX and spec: CLI invocation matrix; script desugaring/type/effects, failure behavior, arguments, imports and source maps; reproducible `mind file.mind`, `mind -e`, REPL and AOT conformance fixtures. | Not started | Nothing landed. The issue's 2026-10-28 status comment was checked at `ecd8be99`; the seven commits on `main` after it (`b7cfb6a8` to `9de3d64d`) touch neither `src/main.rs`, `docs/cli.md` nor `docs/specs`. No direct-run entry in this roadmap before this section. | Open a docs PR that adds the CLI matrix and a direct-run roadmap entry next to MOC-16, plus a fixtures directory (for example `tests/direct_run/`) with expected stdout and exit per mode. |
| N-8 | P0-B — Build reference script runner and cross-mode equivalence: initial admitted subset runs and refuses honestly; pair interpreter, AOT, native and optional JIT source vectors; correct stdout/exit/errors/evidence. Report supported constructs explicitly. | Not started | Nothing of the runner on `main`. Adjacent parity fixes only: `37cf0f4f` fix(test): resolve bare calls into imported sibling modules in mindc test (#297); `ab26bd50` fix(runtime): report a failing native assert's span and message before abort (#298); `ad375fc4` (#299) records the remaining evaluator-vs-native gaps as MG-04. No script runner, no paired cross-mode vectors, no supported-constructs report. | After P0-A, add a differential harness that runs each fixture through the eval, AOT and native paths and diffs stdout and exit; close the MG-04 constructs (realloc, `std.fs`, string bytes) in the evaluator. |
| N-9 | P0-C — Cold and incremental script speed: T2 fresh-process direct-run, T3 cold/steady warm REPL, stable cache invalidation and a retained no-cache correctness path; compare Python interpreter and comparable scripting runtimes using actually equivalent tasks, no cross-tier exaggeration. | Not started | No direct-run or REPL latency measurement on `main`. GP-05 is a plan for a T2 source-to-native table, incremental compilation and a T3 daemon. The T2 bench (`benches/compiler.rs:57`, `e2e_compile_shared`) times compilation only. | Once direct-run exists, add a T2 bench for fresh-process `mind file.mind` and a T3 cold/steady REPL bench under `docs/benchmarking.md` rules, with `python3 file.py` on equivalent tasks. |
| N-10 | The preferred target is fast in-process pure-MIND native compilation + execution with no Rust, MLIR, LLVM, clang, external runtime or Python dependency on the qualified final path. … verified source/input/profile/toolchain changes must invalidate correctly. | Not started | No native or IR run cache for script execution on `main`; `src/main.rs` eval still uses the interpreter, MLIR-exec and JIT feature paths. | Measure the candidate engines (interpreter, native ELF via the self-host seed, JIT) on a fixed script set before choosing a default, as the item requires. |
| N-11 | No JIT executable-memory footgun: specify W^X, code cache validation, sandbox/capability boundaries, debugger/source mapping, eviction and deterministic compilation keys. | Not started | No JIT safety spec on `main`. | Write a JIT safety section in the P0-A RFC before any production JIT path is enabled for direct-run. |
| N-12 | Milestone 1, Language & source-independent host — parser, type/effect checker, canonicalizer, optimizer and compiler driver written and executable in MIND without Rust required at build or runtime; verified true executing self-host loop (not just byte-equal dead-code ELF). | Partial | The scalar self-host loop is closed: `9d6cae18` docs(independence): Phase A5 CLOSED … self-host loop runs, Rust+LLVM out of the loop; the RI-E1 Rust-free seed chain is at `docs/INDEPENDENCE_ROADMAP.md:118`. Missing: Phase B full surface (B1 pure-MIND type checker) and a standalone harness-free `mindc` (C8, `docs/INDEPENDENCE_ROADMAP.md:389`). Draft #284 carries further self-host work. | Land #284 after merging `main` into it, then take the next Phase B item (B1 pure-MIND type checker) from `docs/INDEPENDENCE_ROADMAP.md`. |
| N-13 | Milestone 2, Toolchain independence — full admitted language lowers through a MIND-native compiler, assembler, linker/runtime interfaces for qualified targets with no LLVM/MLIR/clang process, shared library or code-generation dependency. | Partial | A pure-MIND native ELF backend covers the scalar, struct, array, enum and f64 subset (`docs/INDEPENDENCE_ROADMAP.md:122-123`, `:305`). Phase C is open (`docs/INDEPENDENCE_ROADMAP.md:300`): MLIR + LLVM remain the only backend for tensors and GPU; the C8 linker is open (`:271`); Phase D (`:300`) is not started. Draft #284 carries native-lane and C-ABI work. | Land #284, then add a tensor lowering rung to the native backend (Phase C). |
| N-14 | Milestone 3, Performance leadership — per-target optimizing compiler with deterministic register allocation, instruction selection, SSA/mic@3 proof-aware optimization, vectorization, exact arithmetic, cache/incremental compilation and selected advanced techniques. | Partial | `39513b87` feat(opt): opt-in native mic@3 -> mic@3 optimizer seam (roadmap C6, default OFF) (SCCP-lite plus CSE/GVN; register allocation, LICM and strength reduction remain, `docs/INDEPENDENCE_ROADMAP.md:351`). `52c37016` bench: MIND det.igemm beats clang -O3 33.88x on int8 GEMM, byte-identical: a recognised kernel against naive C, not a general optimizer. | Implement deterministic register allocation in the C6 mic@3 optimizer; enable it by default only after the keystone stays byte-identical and the bench gate passes. |
| N-15 | Release gates: stable canonical IR and evidence chain; x86_64 and arm64 real-hardware strict correctness; complete semantic differential suite; full qualified source surface (not just a scalar bootstrap subset); reproducible optimizer outputs; and T1/T2/T3 speed gates. Unknown/unsupported = HOLD/FAIL, not PASS. | Partial | T1 and T2 benches exist (`benches/compiler.rs:57-59`, `compiler_pipeline`, `e2e_compile_shared`; tiers at `docs/benchmarking.md:19-23`). Missing: the full qualified source surface, a complete differential suite, arm64 native legs and T3 harnesses (`docs/benchmarking.md:23`, out of tree). The release-gate rows above (D, S, C, E) carry the detail. | Turn the release-gate rows above into a CI checklist written in MIND that reports HOLD for any gate without a receipt. |
| N-16 | Compile-time wins: keep strict T1 frontend microseconds protected; full T2 file→binary including object emission/link; T3 cold/steady direct-run/REPL latency; changed-module rebuild and no-op cache hit. … Preserve existing +10% one-sided guard against frozen comparable baseline. | Partial | The +10% one-sided guard exists (`.github/workflows/bench-gate.yml:97`, `:147`); T1 and T2 benches exist (`benches/compiler.rs`). Missing: T3 direct-run and REPL, incremental and no-op cache measurements (planned in GP-05). | Implement GP-05 (a) as a MIND program that regenerates the T2 table from the existing end-to-end rows on pinned hardware. |
| N-17 | Runtime wins: run CPU scalar, memory/collections, concurrency, network I/O, numerical/tensor, GPU/accelerator where admitted and end-to-end application benchmarks; … publish losses and not-yet-supported programs. | Partial | Only numerical-kernel comparisons are on `main`: `bench/RESULTS-beat-clang-igemm-2026-08-21.md` (`52c37016`) and `benchmarks/{autograd,cupy,jax}_comparison/`. No concurrency, network I/O, collections or end-to-end application benchmarks against other languages. | Define a runtime task list per category with an equivalence class for each, and add one non-kernel benchmark (for example collections) with C and Rust baselines. |
| N-18 | Broad comparison portfolio: choose >=30 mature/reference language configurations … Include at least C, C++, Rust, Go, Python, Java, C#, JavaScript, TypeScript, Swift, Kotlin, Zig, Julia, an established functional language and a recent systems language where legal and reproducible. | Not started | No cross-language benchmark harness on any branch; GP-05 compares against clang and rustc only. | Write a pinned-version manifest of the 30+ language configurations and a harness skeleton under `benchmarks/` with one shared task (identical algorithm, I/O and verifier). |
| N-19 | Measured syntax quality: freeze common problem statements and count normalized token/character burden, editing effort, diagnostics quality, learning friction and accidental complexity while passing equivalent tests. Have blind reviewers evaluate readability. | Not started | No syntax study on `main`. GP-01 plans translated HumanEval, MBPP and McEval-Hard corpora for generator pass@1, which is a different measurement. | Freeze a problem set (it can reuse GP-01 tasks) and a script that counts normalized tokens per language for solutions that pass tests. |
| N-20 | `docs/architecture.md` and `docs/whitepaper.md` still describe MLIR/LLVM and Rust as foundational, and need status/version-specific clarification. | Not started | No change to either file since `b1e34470` docs: align self-host + backend-architecture status to verified v0.10.0 state (2026-06-25), which predates the 2026-10-24 audit in the issue. | Open a docs PR that adds a dated status banner to both files, pointing to `docs/INDEPENDENCE_ROADMAP.md`, without deleting the historical architecture. |
| N-21 | P0-D — Complete self-host + direct-native toolchain: fulfill full language profile and executable self-host plus C6 native optimizing backend; remove Rust and LLVM/MLIR from fully qualified build/execution dependency graph only after acceptance. | In progress | Draft #284 (Recover native compiler integration for the 0.10.3 candidate, branch `work/compiler-delivery-20261015`) carries native-lane, C-ABI, bounded-profile seed and `docs/INDEPENDENCE_ROADMAP.md` changes. Partial on `main`: `9d6cae18` (self-host loop) and `39513b87` (C6 seam). Checkpoint rows are tracked in #281. | Merge `main` into #284, rerun the keystone and cross-substrate gates on x86_64 and arm64, then mark it ready for review. Decision of 2026-11-26 on the last clause of the item: LLVM/MLIR leave the default path and stay an option that the user selects; they are not removed. |
| N-22 | P1-E — Broad language leadership challenge: published reproducible 30+ language benchmark suite, syntax/user-experience study and T1/T2/T3+runtime results, exact strengths/weaknesses and portable independent reproducer. | Not started | Depends on N-18 and N-19, both not started. GP-05 and GP-01 cover only clang/rustc compile time and generator pass rates. | Blocked on P0-A to P0-C and the portfolio harness; first concrete step: publish the language and version manifest. |
| N-23 | One semantic front end, not "compiled MIND" vs "Pythonish MIND": one lexer/grammar, resolver, type/effect checker, canonical `mic@3` IR, diagnostics, deterministic strict contract, same functions/types/packages and safety rules. | Direction | A design constraint, not a deliverable. On `main`, eval, REPL and `mindc` already share `libmind::parser` (`run_repl` calls `parser::parse_with_diagnostics`). | Write it into the P0-A RFC as an acceptance check: direct-run must call the same `compile_source` pipeline as `mindc`. |
| N-24 | Keep the reference interpreter for debugging, pedagogical execution and differential correctness tests; it is not the mandatory production hot path. … Unsupported features fail closed with the exact missing capability, never hidden launcher stub or placeholder return. | Direction | A direction. The interpreter exists (`src/main.rs` eval paths) and the self-host backend refuses fail-closed (B0 fail-closed subset boundary, `docs/INDEPENDENCE_ROADMAP.md:122`). Nothing is defined for direct-run yet. | Add a fail-closed rule to the P0-A spec: each direct-run result records which engine produced it. |
| N-25 | Ergonomic value: concise scripts with automatic type inference, first-class functions, modules, algebraic types and pattern matching, expressive generic abstractions, … structured async, tensor/shapes/AD, capability/effect policy and clear diagnostics. Pareto goal: seek leadership simultaneously in ergonomics, T1/T2/T3 latency, runtime throughput/tail latency, deterministic reproducibility, memory efficiency, binary size, safety and cross-target portability. | Direction | A direction. Concrete language-completion work is GP-04 (multi-capture closures, trait objects, slices, generic shape parameters, 1.0 stability policy), added in `2c5c2389`. | Track through the GP-04 gates; no separate action. |
| N-26 | Success definition: a developer gets Python-like immediacy, strong static guarantees and near-zero compile friction, while shipping an optimized standalone native binary from the same source and without any production dependence on Rust, MLIR, LLVM or Python. | Direction | An umbrella outcome made of P0-A through P1-E; no phase is done. | Mark it met only when P0-A to P0-D are Done with receipts; update this row as each phase lands. |

## Differentiation and numerical contracts (proposed, 2026-10-29)

**Status:** proposed; nothing built. An architecture RFC under `docs/rfcs/` is
required before implementation. Existing mic@3 optimization and release gates are
unchanged.

### Order of work

| Step | Work | Gate |
|---|---|---|
| AD.1 | Reverse-mode AD integration: the IR the autodiff engine emits executes on the current runtime | Fixtures cover shapes, unsupported operators (refused, never a silent zero gradient), finite-difference agreement and a CPU reference; gradients identical on x86-64 and AArch64 (GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)); mutation control: a planted wrong derivative rule fails the finite-difference check |
| AD.2 | Differentiation contract RFC: typed VJP and JVP, optional HVP, with precision, purity, shape and effect restrictions | Accepted only with independently checked golden gradients; an impure or effectful function is refused at check time |
| AD.3 | An optimiser library (`optim`) published as a separate MIND package, not under `std/`: SGD with momentum and AdamW first | Training trajectories byte-identical on x86-64 and AArch64 on the strict tier (GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)); cost per step measured |
| AD.4 | L-BFGS | Only after closures beyond Phase 1 (GP-04) and a line-search contract exist, with benchmarks |

### Firewall — do not cross it

- The compiler exposes safe primitives and declared numeric profiles; it never
  rewrites real-number theorems automatically. Norm and error-bound rules live in a
  separately validated library or checker.

### Open questions — answer before this gets a milestone

- Do AD.3 and Phase 21 (forward-only training) share one optimiser interface?

## Sign-factor low-rank matrix-vector rung for MIND-BLAS (proposed, 2026-11-11)

**Status:** proposed; nothing built. The surface is decided in
[RFC 0006](rfcs/0006-mind-blas.md) before implementation.

Add one rung to the deterministic kernel ladder: a layer whose weight matrix is stored as two
sign matrices and three scale vectors, W ≈ diag(h) · U · diag(l) · Vᵀ · diag(g), where U
(d_out × r) and V (d_in × r) hold only +1 and −1. The forward pass is
y = h ⊙ U(l ⊙ Vᵀ(g ⊙ x)). The two large products are additions and subtractions only; the
three scalings are Q16.16 multiplies with the existing Q16.16 rounding rule. The layout
targets weights at and below one bit per weight.

Break-even values. A dense layer does d_out · d_in multiply-adds; the rung does
r · (d_in + d_out) additions or subtractions, so it does less work only when
r < d_in · d_out / (d_in + d_out). Dense int8 weights take d_in · d_out bytes; the signs pack
eight to a byte and take r · (d_in + d_out) / 8 bytes, plus the three scale vectors, so the
rung uses less memory only when r is below about 8 · d_in · d_out / (d_in + d_out). Outside
these ranges the rung does more work or uses more memory than dense int8.

*Why:* integer addition is exact and associative, so the result cannot depend on thread count,
split reductions, batch size or vector width. The int8 and ternary rungs already have this
property; this rung keeps it, with less memory and less work per layer inside the break-even
ranges above.

### Order of work

| Step | Work | Gate |
|---|---|---|
| SF.1 | RFC 0006 entry: packed sign-matrix layout, a `__mind_blas_*` sign-matrix GEMV with an integer accumulator whose width the RFC fixes from d_in and the input range, and a fused three-scale wrapper | A compile-time bound covers every stage, not only the accumulator: the post-scale input range of g ⊙ x, accumulator 1 (the sum over d_in), the output of the l scaling, accumulator 2 (the sum over r) and the output of the h scaling. A declared shape or input range past any bound is refused at compile time; a run-time input outside the declared range trips a guard and is refused. No stage wraps, and no stage saturates silently |
| SF.2 | Scalar reference, then AVX2 and NEON kernels | Same output bytes from the scalar reference, x86-64 AVX2 and AArch64 NEON on every fixture shape; bit-exact parity with the staged reference: scalar code with dense unpacked loops computes y_ref = h ⊙ U(l ⊙ Vᵀ(g ⊙ x)) with the same Q16.16 rounding at each of the three stages (a materialised dense W rounds differently and is not the reference); with every scale set to 1.0 (no rounding), the materialised dense W gives the same output; mutation control: the fixture flips one sign bit in a column whose g ⊙ x entry and l entry are both nonzero, and the gate asserts that the pinned output hash changes |
| SF.3 | Benchmarks | Criterion numbers on decode-shaped GEMV cases against the dense int8 GEMV on the same shapes, reported with the 7-field machine-state rule; the report gives the range of r where the rung beats dense int8 and says that the rung may lose outside that range |

### Layout, stage widths and fixture shapes (added 2026-12-11)

- SF.1 pins the packed layout completely: the bit order inside a word, the word size, the byte
  order, the row or column order and the padding. Two artifacts with equal signs and equal scales
  are then one byte sequence with one content hash. This is a property of the stored form, not of
  execution on a target.
- A layer with two scale vectors is this rung with l = 1. It gets no second kernel and no second
  layout.
- SF.1 gives the width of every stage as a function of d_in, r, the input range and the scale
  range. When g ⊙ x is in the 32-bit range, the first sum needs at most 32 + ⌈log2 d_in⌉ bits, and
  with l = 1 the second sum needs at most ⌈log2 r⌉ bits more. Example with full-range inputs:
  d_in = 14336 and r = 2048 give 46 and 57 bits, so both sums fit a 64-bit accumulator. The
  scaling stages are wider, because a Q16.16 multiply forms its product before the shift: in the
  same example the h product with h = 1.0 needs 73 bits. So SF.1 declares an input range and a
  scale range that keep every stage inside 64 bits, or it names a multi-word product for the
  scaling stages. The guard refuses a value past a bound; it does not make the value fit.
- SF.2 fixtures include one decode shape with d_in of 4096 or more and r of 2048 or more, one
  shape whose rank is not a multiple of the pack width, and the worst-case input that reaches each
  stage bound.
- SF.1 lists each primitive that the rung needs and the standard surface lacks. The candidates are
  a population count, a bit-field extraction and a packed sub-byte tensor load. Each one enters as
  a numbered request through the RFC process, and only with the kernel that needs it.
- The gate of SF.2 compares each qualified kernel with the staged reference of the stored signs
  and scales. Equal bytes are claimed for CPU, GPU, TPU and NPU targets that have a run record; a
  target with no run record is UNVERIFIED. The gate does not measure the distance between the
  stored factors and the dense weights that they replace. The way the factors are made (training,
  or a conversion with calibration data only) changes neither the kernel nor its gate.
- A count of effective bits for a layer or a model includes every stored byte: signs, scale
  vectors, padding and each tensor that stays uncompressed.
- Acceptance of the intake of 2026-12-11, kept for this rung: pinned rights-cleared sources,
  code/weight/data licences and IP review; frozen calibration/dev/held-out separation, independent
  reference and negative controls, matched quality/resource baselines, actual end-to-end memory,
  latency, energy and errors, retained negative results and explicit unsupported states. No
  weakening of acceptance or independent verification; no unqualified commercial claims. Pure MIND
  for new owned implementation/tests where supported; document prerequisites. Roadmap only; no
  implementation, training, spending, deployment or release change authorized. The reference, the
  controls and the measured kernel figures are the compiler's part; the data split and the quality
  baselines are the model owner's part (firewall below).

### Firewall — do not cross it

- The compiler owns the kernel and its determinism, not the factorization. Training and the
  conversion from a dense model run offline; only the resulting integer artifact is compiled
  and hashed.
- Model quality is the model owner's gate, not the compiler's.

## Row-class batch invariance and bit-safe tuning parameters (proposed, 2026-11-26)

Speculative verification and batching keep the output bits only if a row computed beside other
rows uses the same reduction order as the same row computed alone. Today a downstream test holds
this. This item moves the rule into the compiler, so a kernel family that breaks it does not
compile.

### Order of work

1. **Declared row classes.** A kernel family can declare that one launch computes each row as
   another launch does (an `alike` relation; the syntax is decided in the RFC). The checker then
   holds both launches to one set of reduction-order parameters. A launch keeps as its own only
   the parameters that cannot change a row's bits.
2. **Two kinds of tuning parameter.** A parameter that can change a result's bits (lane-group
   width, reduction split, summation form, contraction) is declared `arithmetic`, because the
   source cannot show whether a value changes rounding. A parameter that only maps work to
   hardware (thread-group shape, tile placement, an unroll that keeps the order) is code-only.
   Whether a parameter changes generated code is derived from the source, never declared; the
   checker refuses a parameter that nothing reads.
3. **Bit-safe tuning.** In strict mode, tuning searches code-only parameters only, and every
   `alike` pair shares its arithmetic parameters. The chosen values enter the build as a
   committed, hashed table; no timing-driven choice happens inside the build.
4. **Verified artifact loads (extends D-6).** Every cached artifact carries the SHA-256 of its
   bytes, and the check runs before any loader or driver decodes them. A mismatch is a counted
   miss, rebuilt fail-closed. The D-6 cache-poisoning test is the gate for this step.

### Acceptance gate

- A fixture family with a one-row launch and a batched launch compiles when both read the same
  arithmetic parameters. A negative fixture whose batched launch declares its own reduction split
  fails with a stable diagnostic code.
- For every row count up to the declared verify width, each row of the batched launch is
  byte-identical to the one-row launch, with the same SHA-256 on CPU, GPU, TPU and NPU (a substrate with no run record is UNVERIFIED). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
- A change to a code-only parameter leaves the output bytes unchanged. In strict mode, a change to
  an arithmetic parameter of an `alike` pair on one side only is refused.
- Mutation that must turn the gate red: the checker comparison of arithmetic parameter sets
  removed.

### Firewall — do not cross it

- No runtime timing-based kernel selection in strict builds.
- No tolerance-based admission of a faster kernel in strict mode; tolerance stays a relaxed-mode
  policy that the caller names.

### Open questions — answer before this gets a milestone

- Syntax: an attribute on each kernel, or one family declaration.
- Classification of the existing deterministic GEMM blocking parameters (MC, KC, NC, NR): KC splits
  the K reduction, so it is `arithmetic` unless the accumulation order is pinned independent of
  KC. Record the class of each parameter with the reason.

## Deferred research: bounded recurrent computation (2026-11-28)

Status: Proposed; implementation and validation pending.

Owned work: generic recurrent numerical primitives with explicit iteration bounds, deterministic fixed-point rounding and saturation, gated state updates and reference equivalence. Before a new primitive, inventory the bounded loops, masked tensor operations, indexed prefix and suffix access, deterministic reductions, effect isolation and state transaction primitives of today. Shared-weight recurrent execution and parallel verification of masked positions get explicit bounds, stable position identities and deterministic tie and rounding rules. Model architecture, sampling and acceptance policy, serving and caches stay outside the compiler. A new normative surface goes through the RFC and conformance gates.

Bounded-state aggregation (2026-12-13, from the intake "Bounded-state attention, governed recall and ultra-long context qualification"): review the existing deterministic reduction and numerical contracts for the aggregation of a history into a fixed-size state. In an exact profile the merge arithmetic is integer or fixed-point addition in an accumulator of a declared width that no partial sum can pass (a bound on each member and a cap on the member count of one entry), so its result does not depend on the merge order. A saturating add or an overflow refusal between two merges makes the result depend on that order and is not part of an exact profile. The choice of what to merge keys on positions and integer costs with a canonical tie rule, never on a clock, a map iteration order or a floating-point compare. An approximate profile states its error bound and its exact fallback, and it is never labelled exact. A position table for rotary encodings is pinned data with a digest. Missing today: a cross-substrate canary for softmax, attention, rotary positions or a state merge. No claim of exact compressed attention, of a lossless history in a fixed state, or of deterministic model text. Based on recent research; verify artifact rights and exact claims before reproduction.

Acceptance: minimal public or synthetic examples in MIND. Compiler correctness and mutation fixtures for bounds, masks, deterministic reduction, aliasing, invalid state and refusal of an unsupported lowering. Convergence on a fixture is reported as empirical and never as a proof. Exact profiles give the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED. The report gives measured compile and run costs, resource bounds and failed cases. No performance claim.

## Deferred research: deterministic linear-algebra primitives (2026-11-29)

Status: Proposed; implementation and validation pending. Not part of 0.10.5. Based on recent research (verify claims, revision and artifact rights before reproduction).

Owned work: generic numerical primitives in MIND, as a rung of the deterministic kernel ladder. The surface is decided in [RFC 0006](rfcs/0006-mind-blas.md) before implementation. Candidates: PCA/SVD, centered and scaled rectangular Procrustes, deterministic low-rank projection and composition, Cholesky factorization with triangular solves and log-determinant. None of these is in the tree today. An independent mathematical reference with error bounds comes first. Each primitive needs stable tie and sign rules and overflow tests. No application model logic.

Acceptance: pinned fixtures and an independent reference; negative cases; unsupported and blocked cases are recorded. Strict-profile results have the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED.

## Exact-arithmetic and certificate-validation workloads (2026-11-30)

Status: Proposed; implementation and validation pending.

Owned work: engineering measurements only. Run the existing deterministic execution on large exact-arithmetic workloads: sparse polynomial transformations, recurrence evaluation and large-integer certificate validation. Inventory the existing examples, arbitrary precision, serialization, memory bounds and cross-target gaps before a new primitive or a new RFC. Phase 11.6 (`std/bignum.mind`) is the home of arbitrary-precision integers and exact rationals. This entry adds no second exact-arithmetic module.

Acceptance: matched workloads with independent exact references and independent negative cases (repeated-root and overflow negatives). Report canonical output, wall time, peak RSS and artifact bytes. Replay gives the same SHA-256 on CPU, GPU, TPU and NPU (a substrate with no run record is UNVERIFIED). Compilation determinism is not mathematical validity.

## Parallel deterministic tensor and structured-output primitives (2026-12-01)

Status: Proposed; implementation and validation pending. Extend the existing native backend, identity coverage and GP-01/02/03; no model-specific opcode, foreign runtime dependency or new grammar authority.

Owned work: Inventory existing integer tensor, PRNG, gather/scatter, mask and reduction operations before adding gaps. Define explicit counter-addressed seeded draws with domain/position/draw coordinates, fixed tie and collision policies, checked shape/bounds/overflow and reproducible integer noise mapping where justified. This is the one seeded generator of the compiler standard library: it answers the open RNG question of Phase 24 and follows the counter-based plan of `docs/determinism.md` section 6. It is not a second generator. Separate entropy/world reads from pure seeded math. Add bounded vectorized native lowering and fusion only under existing RFC and independence gates. Parallel execution uses the data-parallel entry points of RFC 0011 (section 5.4) under its value-determinism contract (section 7.1). This entry adds no second parallel primitive. Add the bounded structured-candidate case to the partial-program check of GP-02 and to the grammar and type export of GP-03. Neither is shipped today.

Acceptance: Test the scalar reference against the vector forms on CPU (x86-64 AVX2, AArch64 NEON) and against GPU, TPU and NPU: the same SHA-256, and a substrate with no run record is UNVERIFIED. Test scheduling invariance (the phase D gate of RFC 0011: equal output bytes for each tested worker count), batching invariance (the row-class batch invariance entry of 2026-11-26), all-masked/duplicate-index/overflow cases and planted mutations. Update identity coverage. Compare matched Rust/C++/Go/Java kernels where relevant (row N-22). Preserve Core v1 and flags-off byte identity.

Default off; existing technical and release requirements remain in force.

## Guarded shape lowering and canonical codegen identity (2026-12-03)

Status: Proposed; implementation and validation pending.

Owned work: the compiler distinguishes exact static specialization, guarded dynamic shapes and masked buckets when it lowers matrix and tensor operations. A backend declares its capabilities through the existing device capability and effect classes; this entry adds no device representation, no device opcode and no format bump (RFC 0027, section 0.2). A lowering is legal only for the features that its target declares. An operation that the target does not support is a refusal with a stable diagnostic: the compiler guesses no instruction and takes no other path silently. The canonical codegen identity covers the semantic IR, the toolchain, pass and backend versions, the target ABI and capability digest, the shape guards, the numeric profile, the optimization flags and the baked constants. Artifact storage stays outside the compiler. The native path comes first; the MLIR path is optional. Core v1 stays frozen.

Acceptance: an independent scalar reference with exact or declared-tolerance comparison; zero, one, tile-edge and prime dimensions, irregular strides, padding masks, overflow and refusal of an unsupported target. Small kernels on each native target of the compiler are compared with the independent scalar reference and with the disassembly of the emitted code, for integer, floating-point and synchronization semantics under the declared numeric profile. A result from an emulator and a result from a device are separate records. A strict profile proves a fixed accumulation order or exact bounded widened arithmetic. One changed input of the identity changes the identity (mutation test). Measured compile time, code size and variant count against the lowering of today. Strict-profile results have the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED.

### Mixed-precision lowering and packed-weight specialization (2026-12-10)

Status: Proposed; implementation and validation pending. Extension of hardware-aware dataflow and row-class invariance. Inventory existing packed loads, bit extraction, alignment, scaling, widening, fused dequantization and matrix/epilogue lowering; add only an independently demonstrated missing generic primitive through the existing request and RFC process. Candidate specialization uses declared target capabilities, explicit group sizes/scale layouts and bounds, stable arithmetic order, checked accumulation, masked tails, and a canonical codegen identity. Compare unfused and fused forms against the same independent reference; test odd group sizes, invalid encodings, extrema, misalignment, overflow, partial rows and unsupported targets. Approximate profiles require declared error bounds; exact profiles require byte identity on qualified targets. No new device representation, model format, decoder or placement policy. Existing compiler independence and release gates prevail; no speed claim.

**Documentation-driven verified optimization (2026-12-20; deferred qualification).** Extend the existing C6 deterministic evolutionary search in `docs/INDEPENDENCE_ROADMAP.md` and Phase 19.6 quality gates, not a second optimizer. Extract candidate target capabilities from pinned rights-cleared documentation and independent probes; unknown operations refuse. Evaluate bounded typed kernel/schedule variations (tiling, vector/instruction selection, register allocation, data layout, epilogue/fusion, pipelining, masked tails, fixed reduction order) within declared target/resource constraints. Compare rule-based, seeded and existing search modes at matched budgets, using actual codegen, independent oracle/translation validation where supported, disassembly and exact or explicitly bounded profile. Timing may guide offline selection only; bind accepted variant/configuration to the existing canonical codegen identity and replay the fixed record, not live winner selection. Refuse stale capabilities, invalid lowering, semantic/memory/effect failures and unsupported targets. Report time-to-first-valid kernel, measured roofline/cost and failure retention on held-out shape/target fixtures; no new IR, runtime tuner, frozen-core change or C6/keystone priority override. Pure MIND for eligible new owned work. Review only; implementation and qualification pending.

## Ternary constant lowering (2026-12-03)

Status: Proposed; implementation and validation pending. RFC 0001 (the native ternary type) is the home of the surface.

Owned work: specialize a product with a ternary constant to add, subtract or skip, with checked widened accumulation, explicit scales and layout, stable grouping where it is exact and a fixed order otherwise. Widen before the negation of a signed minimum. Keep immutable constants apart from mutable operands. No new opcode.

Acceptance: a scalar reference; signed minima, overflow, masks, tails and invalid ternary values; refusal of an unsupported layout. Results have the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED. No performance claim without a measurement.

## Native RISC-V RV64/RVV qualification (2026-12-04)

Status: Proposed; implementation and validation pending. No RISC-V target is in the tree today: the compiler refuses a `riscv64` target triple. This entry extends the RISC-V minimal backend deliverable of Phase 12 and the native independence work of MOC-13. It creates no second compiler. The existing priorities and release gates of the native backend prevail. New code, tests and tooling are MIND. The MLIR/LLVM path stays an optional reference and is no dependency of the native path.

- [ ] Inventory the canonical IR support that an RV64 target needs. Qualify RV64 scalar ELF and ABI, relocations, calls, stack, atomics and the native linker and runtime interfaces before RVV.
- [ ] Add RVV 1.0 instruction selection in MIND: vector-length-agnostic strip mining (`vsetvl`), SEW and LMUL-aware allocation, masks and tails, register groups, scheduling, spills and auto-vectorization with legality and cost checks. Keep the scalar fallback and the canonical IR identity.
- [ ] Qualify widening int8 and int16 accumulation, wrapping, saturation and overflow semantics, and separate strict FP16, BF16, FP32 and FP64 profiles (rounding, NaNs, signed zero, FMA, reduction order). Integer parity never implies float byte identity. Draft matrix and dot extensions stay behind a feature gate until ratified.
- [ ] Gate: differential tests of scalar, interpreter, native and LLVM across vector lengths, odd tails, masks, aliasing, ABI and negative cases. Emulator first, then real hardware. Strict integer profiles give the same SHA-256 as on the other CPU targets and on GPU, TPU and NPU; a substrate with no run record is UNVERIFIED. Bench against optimized LLVM/Clang and Rust under matched flags and semantics; report throughput, latency, code size and regressions. No universal speed-up claim.



## SHA-512 qualification and hash agility (2026-12-04)

Status: Proposed; implementation and validation pending. It extends Phase 19.1 and the existing cryptographic library. It is no new implementation and no claim that full SHA-256 is broken. New code, tests and tooling are MIND.

- [ ] Qualify the existing `std/sha512.mind` (full 80-round FIPS 180-4 SHA-512, 64-byte digest; SHA-384 separate) on the native path and each supported backend: NIST known-answer vectors, parity with an independent reference, empty and multi-block inputs, the 111/112/127/128-byte padding boundaries, large length accounting, high-bit words, wrapping and logical shifts, malformed lengths and buffers. Add a streaming API only if it is absent and needed.
- [ ] Define versioned algorithm identifiers and canonical digest-width rules in the evidence chain (RFC 0016) through the RFC process. A new profile may prefer full SHA-512 after qualification. SHA-256 stays for existing standardized protocols and historical identities. No silent truncation, substitution, ambiguous encoding or fallback. SHA-512/256, SHA-384 and full SHA-512 are distinct.
- [ ] Gate: the same digest bytes on CPU, GPU, TPU and NPU (a substrate with no run record is UNVERIFIED); independent review; downgrade and algorithm-confusion negatives; measured speed and memory on supported hardware. Existing signatures, PQC schemes, `trace_hash` and canonical wire contracts do not change until a separately versioned migration is approved. SHA-512 is no independent hash family and no substitute for a password KDF.

### Algorithm identifiers and SHA3-512 (2026-12-05)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

Owned work: This entry extends the entry "SHA-512 qualification and hash agility (2026-12-04)". Qualify SHA3-512 as a second hash family beside SHA-512, on the existing Keccak module. SHA-256 stays where a protocol requires it. Inventory the existing ML-KEM-768 module and the dual-signature implementation before any extension. Define typed algorithm and parameter identifiers, canonical domain-separated bytes, an entropy effect for secret generation, and opaque key handles. Audit constant-time lowering and zeroization. No new scheme and no second identifier table.

Acceptance: Known-answer vectors give the same SHA-256 of the result record on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED. Public verification is deterministic. Secret generation is never deterministic. An unknown or retired identifier is refused. All new implementation, tests and tooling are exclusively Pure MIND. Existing compiler-first, RFC, conformance and release gates prevail.


## Typed construction of canonical IR for program generators (2026-12-05)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

Owned work: This entry extends the entries "Structured / grammar-constrained decoding (guided generation)" and GP-02 above. It adds no second path. A typed construction interface for canonical mic@3 with incremental validation: typed operands and effects, canonical encoding, a readable disassembly and a semantic diff. The source path and the MAP contracts do not change. First step: a bounded prototype for integer and control-flow operations. A change of the frozen core goes through an RFC. Generated machine bytes that are not checked never run.

Acceptance: malformed and unknown operations, resource overflow and unauthorized effects are refused. Source and constructed IR give the same canonical bytes and the same result on the reference path. Each failure is kept as a minimized reproducer. The count of valid programs that are refused is reported. Byte-exact results: the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED.


## Native code-quality analysis: complexity, coverage and mutation (2026-12-05)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

Native compiler-quality analysis: versioned canonical CFG cyclomatic complexity with defined short circuit, match, loops, early-exit and error paths and generated/lowered code; source mapping and executable coverage denominators, line/branch separately. Exact rational change-risk score C²(1−V)³+C (V is the covered fraction) using checked arithmetic; missing denominator/instrumentation N/A or BLOCKED. The compiler reports the numbers; it sets no threshold and gives no acceptance verdict. Expose bounded typed AST/IR mutation on the syntax and IR mutation of MOC-17, with no second mutation engine: the same source, seed and tool version give the same mutants and the same mutation IDs, validate well-formedness and independent differential/metamorphic oracles across qualified targets (CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED). Distinguish uncompilable from behavioral kills. Preserve compiler-first semantics, no duplicate test runner; critical compiler/unsafe changes retain independent review. New code is Pure MIND.

A recurring defect class becomes a language restriction only through the existing RFC and qualification route. Each proposed restriction has accepted valid examples, rejected invalid examples and a mutation control. No blanket language or comment ban.

## Borrowed callable references and bounded callback execution (2026-12-08)

Status: Proposed; implementation and validation pending. One workstream under GP-04, MOC-09, MOC-12, C-2 and RFC 0010, with no duplicate closure, borrow or ABI machinery; existing priorities, release gates and frozen Core v1 policy remain unchanged. No implementation or release claim. Current state: Phase-1 closure desugaring (#267, 041365647ff93f99278334371e6a3bbaa7d54dba) rewrites one explicitly by-value i64 capture and one parameter to a generated environment struct and direct call before IR; it is not a general function value. The environment is heap-allocated; a closure with zero captures, with two or more captures or with a non-i64 annotated capture is refused (E2600). RFC 0010 Phase B has TypeAnn::FnPtr for foreign signatures, not a qualified native callback system. E2033 is the slice code; callable references need new diagnostic codes. Every callable, record and enum row below is limited to the reference compiler and its MLIR path until the native lane admits it.

Owned work:
- CR-01: RFC for a non-owning, initially parameter-only callable reference (syntax TBD); typed exact argument/result signature, explicit immutable or exclusive mutable captures, non-null initialized value, synchronous call scope; no heap ownership, capture copy, return, aggregate/global storage, task transfer or foreign retention in initial subset. Exclusivity applies to scalar places only: records have identity semantics and are shared handles. Distinguish plain function, direct closure, borrowed closure, owning callable, raw foreign function pointer. Preserve direct dispatch for statically known targets; reject ambiguous overload/signature/unsupported target.
- CR-02: parser/AST/type resolution/formatter and both frontends; deterministic capture order, hygiene and stable generated symbol identities; explicit coercion from admitted named functions or borrowed local captures, no implicit integer or raw pointer conversion. The only existing borrow-flow check covers slices; references carry no checks today. Extend that capability check to callable references through assignment, branches, loops, aliases, nested calls and cross-module signatures. Prove capture lifetime encloses every call, reject alias conflicts, invalidation and escape; conservative rejection for unknown summaries and recursion. Initially forbid escaping references even if a broader lifetime model could prove them safe. Separate wrapper allocation-free from verified transitive no-heap/no-block/no-world-effect properties; infer/check effect summaries over all admitted targets, including traps and foreign calls; no unproven guarantee.
- CR-03: no indirect-call operation exists; direct specialization needs no IR change. Prefer bounded static specialization/direct calls with deterministic code-size/work caps, then typed indirect calls where target set genuinely varies. Candidate representation code/thunk + borrowed context, stack or existing region storage, no heap allocation by construction; do not fix universal two-word ABI. Check exact signature, alignment, calling convention, register/stack placement, context provenance, stack lifetime, return and target validation; reject unsupported aggregate/float/tensor/variadic shapes until qualified. Keep code/data addresses out of canonical artifacts. Evaluate MLIR func.constant/func.call_indirect or typed LLVM lowering, evaluator and pure-MIND native implementation (relocations, register spills and indirect branch conventions); no unchecked pointer casts or silent fallback. Preserve MIC format for desugared direct path; a real indirect-call operation requires explicit RFC/version/codec/verifier/interpreter compatibility before any wire change. Bind deterministic symbolic target identities and effect contracts, not process addresses, to existing evidence.
- CR-04: C ABI adapters (function pointer plus explicit context where foreign API supports it), pinned call conventions and tests in both directions on x86-64 System V and Win64, whose extern "C" conventions ship as RFC 0010 Phases B and C; AArch64 depends on RFC 0010 Phase D and bare-metal targets depend on RFC 0018. No claim that a capturing closure fits a plain C callback lacking context. Registration/ISR/deferred callback, async, reentrancy and concurrent callbacks are later distinct profiles with explicit owner lifetime, deregistration/quiescence, shared-state and target-specific rules. Initial scope is synchronous polling only; no ISR-safety, hard-real-time or embedded-target claim. Gate actual RISC-V/ESP32 Xtensa or Cortex-M support separately; no implied compiler target availability.
- CR-05: fixture matrix: named function, immutable captured state, mutable accumulation, static and dynamic dispatch, nested forwarding and cross-module calls; a newly authored GPIO/UART/timer ordered synthetic event trace with exact expected per-tag sums, counts and total. Compile-fail for signature mismatch, dangling capture, return/store/global escape, capability erasure, conflicting mutable borrow, unknown effect, async/FFI retention, malformed IR and unsupported target. Test lifetime/effect rules in small independently checked model, differential evaluator/native/MLIR/self-host, randomized positive/negative programs and ABI tests with independent C oracle. Mutation, sanitizer and allocator-instrumented checks where supported; inspect emitted code and transitive call graph for allocation-free claims.
- CR-06: matched baselines: direct call, C function pointer with context, and established non-owning callable forms in C++ and Rust, where available; pin toolchains/optimization/target, workloads and inputs. Each comparison states same device, same session; the device is not named. Report construction/call cycles, p50/p95/p99 and maximum observed latency (not WCET), code size, stack high-water, heap calls/bytes, compilation cost and specialization growth. Measure real embedded hardware only after target bring-up; separate emulation. Publish raw evidence, disassembly and exact commands for each qualified result; a result that does not pass its gate is not published and its row stays open. Require same-target artifact reproducibility, equal exact output across qualified CPU targets, unchanged existing mic@1/mic@3/native self-host and regression gates; no promotion with untested backends, unsupported paths or allocation/lifetime claims based only on source inspection.
- CR-07: update public docs, spec conformance and SDK/driver examples after implementation gates; keep current unsupported behavior explicit. No universal performance advantage or blanket safety claim.

Acceptance: RFC and threat/lifetime model independently reviewed; positive/negative tests, native/evaluator/self-host parity and ABI qualification on declared targets, no allocation in wrapper and separately verified transitive effects, no invalid escapes within admitted profile, reproducible evidence and bounded compiler/code-size cost. Unsupported or untested = UNVERIFIED. Old negative tests outside the admitted subset stay in force. Determinism scope: CPU targets only; GPU, TPU and NPU stay UNVERIFIED for this entry. Baselines: the MLIR function dialect and RFC 0010. No proprietary dependency or private project disclosure.

## Callable-reference ABI qualification addendum and compiler inspection tooling (2026-12-08)

Status: Proposed; implementation and validation pending. Extends CR-01..07, GP-04, C-2 and existing compiler inspection tooling; no priority change, feature claim or implementation authorization.

Owned work (CR-05 addendum): a synthetic synchronous driver polling fixture with a single typed callback interface taking a borrowed Event record. Records have identity semantics; borrowed record arguments are read-only and non-escaping handles. Exercise (a) explicit mutable capture, (b) stateful callable struct with mutable receiver, (c) named free function, including repeated calls, mixed GPIO/UART/timer tags and exact ordered outputs. Use newly and independently authored fixtures. Adapt static traits/method resolution and the existing aggregate ABI to callable structs only where needed, with explicit signature and capability checks. Explicit enum discriminants are currently parsed and not honoured; an RFC decides honour or refuse. `#[repr(C)]` size and nesting rules are not yet honoured; no layout is labelled C-compatible until qualified.

Acceptance (CR-05 addendum): exact ordered outputs for the three callable forms; enum discriminant width and signedness, size/alignment/padding/offsets, borrowed aggregate argument semantics and stack/context lifetime checked against an independent C layout/call oracle on each qualified target. Unsupported shapes and escaping references are rejected. Wrapper allocation is distinguished from callable-body effects. No 32-bit embedded layout is inferred from x86-64 results; no ISR or hardware claims. Determinism scope: CPU targets only; GPU, TPU and NPU stay UNVERIFIED for this entry.

### INS — MIND compiler inspection tooling (separate developer-tooling workstream)

Status: Proposed; implementation and validation pending. One inspection family with the existing mindc check/build/emit/inspect outputs and evidence verification; no priority change, feature claim or implementation authorization.

Owned work: reuse compiler-owned structured diagnostics and artifact outputs; no second parser, layout calculator, IR or evidence format. Each output pins exact compiler revision, target triple, ABI, features, optimization/numeric settings and dependencies.
- INS-01: versioned machine-readable compiler inspection output for type/enum layout (size, alignment, fields, offsets, padding, discriminants), function argument/return classification, register/stack locations where available, direct vs indirect calls and thunk/context layout. Explicit target and backend capability status; unknown/unsupported never fabricated. Check independent C/LLVM oracles on compatible ABI and golden tests; no layout is labelled C-compatible until qualified; no raw runtime addresses in canonical outputs.
- INS-02: expose source, diagnostics/spans, canonical MIC bytes/digest, supported MLIR/LLVM IR, assembly and artifact evidence. Display lifetime/escape/effect verdicts only when compiler actually proves them; distinguish inspection, compilation, execution and independently verified evidence. No new wire version unless ratified separately. Stable structured outputs, reproducible same-target runs on qualified CPU targets, tested cross-target semantics, parity with reference/self-host paths.
- INS-03: reproducible export/import manifest for source, explicit flags, compiler/dependency digests, target, limits and output digests; versioned bounded decoding, deterministic canonical identity, portable command-line replay, secret-free opt-in sharing. Do not equate identical manifest with universal cross-ISA native bytes.
- INS-04: offline/precomputed examples with mindlang.dev first; any later remote build service requires separate architecture, independent security/privacy review and operator approval, strict isolation and bounded compute/storage, no user-code execution by default. No deployment or external spending authorized here.

Acceptance (INS-05): CLI/UI fixtures, round-trip manifest, unsupported targets, malformed inputs, layout oracle, reproducibility, accessibility, claim accuracy, cost and latency qualified against pinned baselines. A path with no qualified result is labelled UNVERIFIED; no launch without existing gates. Determinism scope: CPU targets only; GPU, TPU and NPU stay UNVERIFIED for inspection outputs.

## Durable file publication in the standard library (2026-12-08)

Status: Proposed; implementation and validation pending.

Owned work: one publish function in the standard library, built on the file calls that the library has today (open relative to a directory, sync, rename, close). The function writes a new file under a unique temporary name in the destination directory, syncs it, renames it over the destination name and syncs the directory. Its typed result names the durability level that the call reached. A platform that cannot reach a requested level returns an unsupported result. Added with it: a data-only sync call, a directory sync helper and a create-only variant that refuses to replace an existing name.

Acceptance: a recorded call trace of the publish function is checked against a stated persistence model. At every interruption point the destination holds the complete old bytes or the complete new bytes. After a result that reports the directory level, every modeled crash state holds the new bytes. A variant with a missing sync step fails the check. Two concurrent publications to one name end with the complete bytes of one of them. No temporary file remains after a failure. A symbolic link at the destination name is replaced and never followed. The report names each tested platform. An untested platform is UNVERIFIED. No performance claim.

## Deterministic sparse spatial primitives (2026-12-09)

Status: Proposed; implementation and validation pending. Documentation-only proposal for later independent review; default off. Existing ownership, holds, release gates and priorities prevail. Reuse qualified components before adding interfaces; no implementation authorized.

Extend the existing tensor/sparse-extension research only after an API inventory. Investigate typed sparse index domains, stable canonical coordinate ordering, checked integer coordinate transforms, bounded bitset rank/select, prefix scans, and explicit topology/value separation. Compare dense, COO/CSR and blocked sparse reference implementations; use existing compiler lowering and strict arithmetic contracts. No new opcode, frozen Core v1 change, or public GPU determinism claim without an accepted RFC and actual conformance evidence.

Acceptance: pin exact source, numeric profile and inputs; use independent references and positive/negative controls; compare matched correctness, work, memory, end-to-end latency and failure/refusal behavior as applicable. Report actual measured substrates and scope, not projected parity or novelty; unrun targets UNVERIFIED.


## Certificate primitives and cost-preserving lowering review (2026-12-09)

Status: Proposed; implementation and validation pending. Deferred extension of existing mathematical verification and complexity research, not a new programme or proof admission. Existing roadmap-fit decisions, owner priority, release and verifier gates prevail.

- Compiler-first applicability review only. Inventory exact arithmetic, symbolic and certificate primitives used by existing verified transformations; test preservation of declared cost and numeric semantics through lowering. Do not add a problem-specific compiler, special-purpose engine or new proof kernel. Promote concrete missing capabilities only through existing compiler request and independent qualification gates.
- Acceptance: exact statement/domain and premise closure, independently checked reference and negative controls for missing boundary coverage, invalid quantifier exchange, nonfaithful encoding and hidden costs; report unsupported obligations and preserve failed attempts. An existence argument alone cannot give a computational bound without an explicit exhaustive construction faithful to the original budgets. Conditional theorem checking is not an unconditional proof of an open problem.
- New implementation/tests exclusively Pure MIND where supported; missing compiler capabilities are prerequisites. No implementation, proof promotion, release change, hardware access, spend or deployment authorized by this entry.

## Evidence-governed adaptive exploration (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, holds and release gates prevail. Based on recent research.

Review existing deterministic checker and artifact interfaces for bounded parallel research results; only concrete missing language or compiler capabilities go through the existing request/RFC process. No orchestrator, proof kernel or model training in the compiler.

Fixed-workflow scenario models (2026-12-12, from the intake "Research-workflow feedback dynamics and stability qualification"): an offline scenario model of a research workflow needs explicit units, a declared numeric profile, sensitivity sweeps and boundary tests, and an independent check of each result. The standard library has no unit or sensitivity module today; a concrete gap goes through the existing compiler request process. A finite-time singularity of a model equation is a property of that equation. It is never a forecast or a target.

Acceptance: compare against current implementation and matched-budget single/fixed/adaptive baselines as applicable, pin inputs and independent checkers, record duplicates, verified success, total compute/cost, failures, negative controls and interruption/replay. Distinguish novelty, evidence and proof. Unrun targets UNVERIFIED. New implementation/tests Pure MIND where supported; missing capabilities are prerequisites. No implementation, training, API spend, deployment, proof promotion or release change authorized.

## Governed external knowledge and freshness (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, priorities, holds and release gates prevail. Based on recent research.

Review only demonstrated gaps in deterministic public-data parsing, canonical observation records and reproducible checked snapshot processing through existing compiler request gates. No external data ingestion engine.

Acceptance: frozen rights-cleared public scientific/software or synthetic fixtures only; pin source/version and independent oracle, compare matched baseline, test stale/missing/conflicting/revised records, duplicate lineage, access denial and interruption as applicable. Record negative results, provenance, freshness correctness and full cost. No surveillance, operational intelligence or physical action. Unrun UNVERIFIED. Pure MIND for new implementation/tests where supported; missing capabilities are prerequisites. No implementation, external API use, spend, training, deployment or release change authorized.

## Evidence-governed compositional retrieval (2026-12-09)

Status: Proposed; implementation and validation pending. Independent applicability review only, default off. Existing ownership, priorities, holds and release gates prevail. Based on recent research.

Review only demonstrated gaps in canonical ranking consumers, checked finite-set operations and deterministic scoring primitives through existing compiler requests. No new retrieval engine or comparator; preserve strict profile and existing gates.

Acceptance: frozen rights-cleared fixtures, pinned corpus/query/numeric profile and independent truth oracle; matched total compute/index/storage costs and quality curves, candidate/final recall, canonical ties, hard negatives, stale/missing/unauthorized records, false completeness and interruption as applicable. Separate representation limits from approximation and generalization; completeness only for independently checked authorized finite scopes, otherwise UNKNOWN. Negative/null results preserved; unrun UNVERIFIED. Pure MIND for new implementation/tests where supported; missing capabilities are prerequisites. No implementation, training, spend, deployment, proof promotion or release change authorized.


## Verified quantum program discovery — source qualification (2026-12-10)

Status: Proposed; implementation and validation pending. Deferred applicability review. Extend existing verification and optimization lanes, not a separate programme. Existing owner, roadmap-fit, release and verifier gates prevail.

- Extend existing MOC-19 proof-carrying tensor/effect optimization review: freeze input/output semantics, effects, arithmetic domains, approximation tolerance and resource objective outside proposer control. Independently check each lowering/rewrite certificate and actual target cost; charge preprocessing, representation, control flow, memory, precision and verification. Review reusable fixed-point approximation and reversible-computation semantics only when a concrete generic compiler gap is established; use existing request/RFC process. No new quantum backend or claim that quantum resource ratios apply to native execution.
- Based on recent research. Pin revisions, rights, specifications and assumptions before reuse. The reported savings are logical quantum resource estimates in specific models, not measured hardware speedups or classical complexity results.
- Acceptance: immutable statement and cost-model identity, independently checked semantics/error and cost, matched baselines, explicit construction and resource bounds, negative controls and failure retention. New owned implementations/tests Pure MIND where supported; identify compiler prerequisites. No implementation, native proof promotion, external execution, spending, deployment or release change authorized by this entry.


## Mathematical technique distillation — expert commentary intake (2026-12-11)

Status: Proposed; implementation and validation pending. Deferred source and applicability review under existing ownership, fit decisions, owner priorities, proof-policy and release gates. Extend existing research infrastructure rather than a new programme.

- Review only demonstrated generic compiler prerequisites for independently justified bounded technique workloads: exact symbolic arithmetic, certified interval/error operations, typed numerical transformations and provenance-preserving lowering. Inventory existing CRX/MOC and standard modules; route concrete gaps through existing compiler request process rather than implementing mathematical libraries in compiler. Freeze semantics and measure full cost; no new theorem kernel, solver or proof admission.
- Based on recent research. Informal expert interpretation and editorial summaries are not independent theorem admission; pin underlying manuscripts, revisions, rights and exact claims before reproduction.
- Acceptance: exact statement and assumption scope, independent reference and negative controls for invalid generalization/transfer, source provenance, matched cost and explicit unresolved obligations. All eligible new owned implementation/tests Pure MIND; name missing prerequisites. No implementation, proof promotion, source/data transfer, research execution, spending, training, deployment or release change authorized by this entry.

## Proof-carrying computation under changed assumptions (2026-12-18)

Extend MOC-19 translation validation with one exact, same-type equality substitution. Pin source and target IR, arithmetic profile, effects and trap behavior. Accept a rewrite only under the checked premises. Reuse the same certificate after dropping a required equality or changing the IR and require refusal. Exclude approximate equality and effectful substitutions. Record any unsupported obligation explicitly.

Deferred review only. No implementation, proof promotion or release change authorized.

## Bit-sliced Boolean inference (2026-12-18)

Review optional lowering of a fixed three-input Boolean function to a target LUT immediate under MOC-19. Compare portable bitwise expansion and NVIDIA lop3.b32 against an independent scalar oracle for all 256 tables and eight input triples. Inspect emitted instructions, register pressure, spills and code growth. Retain portable execution on unsupported targets. Bind translation evidence to function, operand order and emitted artifact.

Deferred review only. No implementation, proof promotion or release change authorized.

## Adaptive MIC/MAP serialization and compression qualification (2026-12-20)

Status: Proposed; implementation and validation pending. Deferred qualification within existing ownership and release gates; no new protocol or priority override.

Extend the existing MIC/MAP benchmark and RFC 0021 canonical IR work. Validate parsed semantic equivalence and exact supported round-trips before comparing representative dataflow graphs, full IRModule programs and MAP sessions; distinguish mic@1 text, mic@2/MIC-B model exchange and canonical mic@3 binary with optional evidence. Use the shipping compiler encoder as well as labelled reference fixtures. Evaluate reusable bounded lossless codec primitives only for demonstrated shared gaps: streaming, dictionary and delta/reference encoding at the appropriate transport owner; no alternate IR or wire-format fork. Keep canonical artifact bytes, trace_hash, signature preimage and compatibility independent of transport compression.

Acceptance: raw and equivalently compressed optimized rival representations; actual model tokenizer counts separately from wire bytes; encode/decode latency, throughput, peak allocation and total cost; strict semantic checks, malformed input, decompression budget and mutated fixture controls. Report unsupported/unrun cases and negative results. No implementation, deployment, publication of performance claims or release change authorized by this entry. New owned code and tests in Pure MIND where supported; name missing compiler prerequisites.

## Causal recurrent feedback qualification (2026-12-20)

Status: Proposed; implementation and validation pending. Documentation only; no change to the current language, package surface, or release claims.

Extend the existing bounded recurrent computation entry. Inventory generic bounded feedback loops, explicit prior-state versus next-state dependencies, deterministic norm/reduction and fixed-point rounding/overflow/zero cases, shape/mask contracts and effect isolation. Only a demonstrated client-independent compiler gap becomes a narrowly scoped proposal, with independent sequential reference, identity/gain-zero case, dependency-order and trap/overflow mutations. Preserve exact versus approximate profiles, canonical IR and artifact identity; no model-specific semantics, new state storage, inference mode, wire format or normative surface in this entry. Existing RFC/conformance and release gates prevail.


## Review resource accounting across lowering (2026-12-21)

P1 review proposal · BACKLOG / NOT_RUN. Existing priorities and approval gates remain in force.

Deferred until a concrete compiler gap is reproduced. Trace one bounded computation before and after lowering. Compare logical messages, encoded bytes, scratch storage and preprocessing under a declared cost model. Preserve the input domain and error contract. A value-preserving rewrite can still change communication cost.

Propose a negative fixture where a cached lookup moves work into initialization. Require the review to expose the omitted cost or leave the bound unverified. Reuse existing diagnostics and conformance tests. No new optimization, language guarantee or release gate.

## Positional arithmetic qualification (2026-12-21)

Status: Proposed; implementation and validation pending. Extends GP-06 (translation validation) and "Differentiation and numerical contracts". No new opcode, language guarantee or priority.

Start condition: a committed program of at most 60 lines, with its expected value, shows on the released compiler a wrong value, a refusal or a missing lowering for pairwise planar rotation or bounded angle evaluation. The program and its item in the tracked list are the record of the gap.

Owned work: lower and validate pairwise planar rotations and bounded angle evaluation with the existing IR, the arithmetic and rounding rules of `docs/determinism.md` and the comparison of GP-06. Fusion and vector lowering keep the pairing, the input domain, the effects, the overflow rule and the declared precision. Applications keep their own position schemes.

Acceptance:
- Strict profile: scalar and vector lowering of one program give equal bytes on x86-64 and AArch64, and the same SHA-256 on GPU, TPU and NPU; a substrate with no run record is UNVERIFIED.
- Identity, inverse, norm and composition are real-number laws. Each fixture commits its own numeric bound with its derivation before the first run, and reports the measured error beside it. A bound is never widened to make a run pass.
- Negative fixtures: a swapped pair layout and a changed rounding rule turn the gate red; an odd dimension is refused with a diagnostic code.

## Verified algorithm selection and coding efficiency (2026-12-21)

Status: Proposed; implementation and validation pending. Extends GP-01 (compiler-verified corpus), the AI-era efficiency surface of Phase 15 and Phase 19.6 (benchmark discipline). No new format, opcode or throughput claim.

Start condition: the same as in "Positional arithmetic qualification", for bounded execution, bitwise or widened integer operations, source-to-IR equivalence, or diagnostics.

Owned work: add algorithm families with more than one correct implementation to the corpus of GP-01, first edit distance (a table form and a bit-vector form). Each family states its contract and its invariants, and has expected outputs from an independent reference, before any form is optimized. The report keeps the number of algorithm steps apart from the machine-code speed of one fixed algorithm, so a better algorithm is never reported as a faster compiler. Compile time and run time are reported together.

Acceptance:
- Every form of a family gives the outputs of the reference on the committed inputs. These include empty input, word lengths 63, 64, 65, 127, 128 and 129, carries across words, overflow and invalid shapes.
- A comparison uses one contract, one target and one set of flags; its table names all three.
- Failed and refused runs are counted in the report. With zero correct results, the cost for each correct result is reported as undefined, never as a number.
- Negative fixtures: a wrong mask in the last word and a dropped carry turn the gate red.

## Fused quantized kernels and backend variants (2026-12-21)

Status: Proposed; implementation and validation pending. Extends "Row-class batch invariance and bit-safe tuning parameters" of 2026-11-26. No model-specific opcode and no new optimization guarantee. Storage, placement and memory limits belong to the runtime, not to this entry.

Start condition: the same as in "Positional arithmetic qualification", for a fused integer or quantized dot product or for the reuse of a row class.

Owned work: qualify fused integer and quantized dot products against one fixed arithmetic contract: accumulator width, saturation or wrap, rounding to nearest with ties to even, contraction, reduction order, tail and alignment handling, shape and alias bounds. A backend variant is a second lowering of the same kernel that the compiler can select for a target. A tuning parameter of a variant must not change the result; the parameter classes of the row-class entry decide this. A replayed graph declares each of its dependencies and effects.

Acceptance:
- The oracle is a scalar MIND program with the same contract, checked against committed values from an independent integer calculation. Each variant equals the oracle byte for byte, at the width limits, at each tail length of the vector width, and on unaligned input. GPU, TPU and NPU give the same SHA-256 as the CPU; a substrate with no run record is UNVERIFIED.
- Aliased or out-of-range operands are refused.
- Negative fixtures: an accumulator that is one width too narrow, ties rounded away from zero, and a changed reduction split in a floating-point kernel turn the gate red.

## Multifidelity KAN qualification (2026-12-22)

Status: Proposed; implementation and validation pending. Extends the "Deterministic Kolmogorov–Arnold Network (KAN) layer" entry and follows its order: the canary of that entry on AArch64 comes first. No new ABI, no training determinism claim, no change of any priority.

Owned work: a frozen low-fidelity predictor feeds one linear and one nonlinear correction. The fixed uniform grid, the division-free basis, the Q16.16 range checks and the pinned reduction order of the KAN entry stay as they are.

Acceptance:
- The quantized graph equals an independent integer oracle byte for byte. The oracle is a separate program, written from the formulas of the entry and not from the kernel. Scalar and vector forms are compared at knots, at the clamp boundaries and at extreme coefficients. GPU, TPU and NPU give the same SHA-256 as the CPU; a substrate with no run record is UNVERIFIED.
- The error against the original model is reported as a number beside this result. It is not a pass condition.
- An input outside the contract is refused before the clamp, so that the clamp cannot hide an extrapolation.
- Negative fixtures: an input one step outside the domain that is accepted, and a changed reduction order in an overflowing case, turn the gate red.

## Resolved reference export (2026-12-24)

Status: Proposed; implementation and validation pending. Based on recent research. Extends MOC-15 (one symbol identity for the language server, the editor grammar and the code-graph index) and reads the "resolved names" stage of GP-10. No change of any priority.

Start condition: the compiler has one resolved-type environment that gives each declaration one identity. The identity holds no absolute path.

Owned work: `mindc` writes one record for each reference that name resolution and type checking bind: the byte span of the reference, the identity of the declaration, the kind (call, type use, import, field) and the module. The header holds the source hash of each file, the compiler version and the format version. Each record has exactly one state: resolved, intrinsic or dynamic. A dynamic record, such as a call through a function value, has no target. New logic is MIND code. The export is one canonical byte sequence, and it is off by default.

Acceptance:
- On fixtures with shadowing, import aliases, one name in several modules, methods and generic calls, the records equal a hand-written table.
- The number of records equals the number of reference sites that a separate walk of the parsed module counts, before name resolution. A dropped reference turns the gate red.
- The same sources in two different directories give the same SHA-256.
- Two builds give the same SHA-256, on x86-64 and on AArch64 hosts. The target of the build (CPU, GPU, TPU or NPU) does not change the records; a target with no run record is UNVERIFIED.
- With the export off, the compiled artifact is equal byte for byte and no record is built.
- Negative fixtures: a reference bound to the outer declaration under shadowing, and a stale source hash, turn the gate red.


## Bounded replay of large immutable declaration graphs (2026-12-29)

Status: Proposed; implementation and validation pending.

Priority P1. Existing priorities, holds and approval requirements remain in force.

Owned work: Defer compiler work until a consumer demonstrates a missing primitive. Profile existing Pure MIND support for streaming records, bounded allocation, checked indexing and deterministic parallel evaluation. Leave proof semantics with the consuming checker.

Acceptance: Compare a full traversal with chunked traversal at several chunk boundaries and worker counts. Require identical canonical output for valid inputs and explicit refusal for truncated records, overflow and missing dependencies. Account for index and spill storage. No new language features or backend promises.


## Check native support for bounded training updates (2026-12-29)

Status: Proposed; implementation and validation pending. Based on recent research.

Priority P0. Existing priorities, holds and approval requirements remain in force. This proposed extension requires independent evaluation.

Owned work: Review existing loop differentiation, slices and deterministic reductions before requesting compiler work. Use a tiny fixed input with two sampled sequences, a padding mask, known rewards and a single bounded update. Compare gradients with an independent analytic reference. Check zero reward variance, truncation and padding invariance.

Acceptance: Keep training policy outside the compiler. Record the smallest failing Pure MIND example and affected backend for a demonstrated gap. Qualify only measured numerical profiles. Preserve compiler priorities and existing forward-only training scope.

## Check incremental invalidation on immutable declaration graphs (2026-12-29)

Status: Proposed; implementation and validation pending.

Priority P1. Existing priorities, holds and approval requirements remain in force.

Owned work: Extend the bounded traversal study if a consumer demonstrates a gap. Exercise a shared parent, two dependents and an independent branch. Compare a changed parent with a changed leaf. Measure retained memory and recomputation under different worker schedules.

Acceptance: Require the same canonical result as a clean traversal on each supported backend. Reject stale cache entries after changes to the input or execution format. Retain a minimal failing fixture before proposing a compiler change. Proof acceptance remains with the consumer.

## Measure memory retained across streaming graph batches (2026-12-30)

Status: Proposed. Implementation and validation pending.

Priority P1. Existing priorities, holds and approval requirements remain in force.

Owned work: If profiling identifies a compiler gap, extend the existing traversal fixture with one high-fanout declaration reused after many batch boundaries. Compare steady-state memory with increasing input length under a fixed live set. Count index, worker, buffer and spill costs separately.

Acceptance: Compare canonical output with a full traversal across worker counts. Require bounded failure for an oversized record and deterministic handling of a reference after eviction. Report measured limits and isolate runtime versus consumer costs before proposing compiler changes.

## Deterministic allocation traces and memory inspection (2027-01-01)

P0 proposal · BACKLOG / NOT_RUN. Keep existing allocation policies, release gates and frozen fixtures intact. Use pure MIND for new code.

- Exercise std.arena and the bounded dynamic allocator separately. Cover alignment, exhaustion, reset and high-water accounting for arenas. For reusable storage cover split boundaries, merging on either side and both sides, zeroed reuse, checked count multiplication where applicable, and resize prefix preservation. Distinguish recoverable failure from a specified process exit.
- Prototype opt-in capture and replay with logical allocation IDs, region-relative offsets, requested and reserved bytes, operation order and outcomes. Exclude addresses and payloads. Detect dropped events and identify the first mismatch. Compare a repeated run and an intentionally changed trace. Verify tracing leaves program results unchanged.
- Explore a memory inspector that shows block splits, merges, padding, peaks and lifetimes. Test a 100-byte and 200-byte pair followed by freeing the first and requesting 24 bytes. Compute the picture from actual layout records. Keep commands experimental.
- P1. Evaluate static peak bounds and buffer reuse only for proven lifetimes. Require alias and escape checks, conservative fallback and output parity. Report unknown bounds explicitly.

## Check existing Taylor coefficient support before extending differentiation (2027-01-01)

Proposed review only. NOT_RUN. Existing priorities, holds and approval requirements remain in force.

Consumer-driven feasibility review only. Inventory existing jet propagation and checked numeric operations. Use normalized coefficients f^(k)(0)/k! for fixed small orders. Compare truncated products and reciprocal recurrences against exact polynomial fixtures. Keep analytic error estimates with the numerical library.

Acceptance: Check that multiplying a series with nonzero constant by its truncated reciprocal gives one through the requested order in exact arithmetic. Test a zero constant, coefficient overflow, factorial normalization and unsupported scalar types. Preserve deterministic operation order on qualified targets. File a minimal compiler gap only if existing library operations cannot express a required case. No new syntax or backend commitment.

## Profile deterministic bounded enumeration with checked integer widths (2027-01-01)

Proposed review only. NOT_RUN. Existing priorities, holds and approval requirements remain in force.

First measure existing native loops and checked integer operations on an exact finite counting fixture. Compare a flat traversal with permutation representatives weighted 1, 3 or 6. Include products whose mathematical value exceeds signed i64 before reduction. Use an independently justified bounded arithmetic path. Compare entire histograms across chunk boundaries and qualified worker counts. Reject dropped or repeated ranges and unsafe narrowing. No optimizer change until a minimized mismatch or measured bottleneck exists.

## Qualify integer kernels across execution backends (2027-01-02)

Proposed review only. NOT_RUN. Existing priorities, holds and approval requirements remain in force.

Extend bounded enumeration profiling with 63, 64, 65 and 129 classes. Compare scalar reference, CPU batches and a GPU only when its exact integer operations are supported. Exercise carries, high products, lane masks, short final batches and output capacity. Profile register use, spills, occupancy, transfers and end-to-end time separately.

Acceptance: Require identical canonical results and complete coverage before timing. Refuse unsupported widths and silent fallback. Separate fewer candidates from faster execution of identical work. Require a reproducible bottleneck before adding compiler features.
