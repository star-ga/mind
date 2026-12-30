# Benchmarking methodology — tiers and comparable metrics

> **Audience:** anyone reading, publishing, or comparing a MIND performance number.
>
> This document is the single rule-set for **how MIND numbers are measured and
> reported**. [`docs/benchmarks.md`](benchmarks.md) holds the baseline *values*;
> this file defines the **tiers** those values belong to and the discipline that
> keeps them honest. If a number is quoted without its tier, it is meaningless.

---

## 1. The tiers

A performance number is only interpretable inside a **tier** — a fixed definition
of *what the clock started and stopped on*. MIND recognises four tiers. They are
not interchangeable, and the cross-tier comparison rule (§2) is absolute.

| Tier | Clock spans | What it measures | Where it lives |
|------|-------------|------------------|----------------|
| **T0 — Kernel-only** | one in-process call into an already-loaded compiled kernel; no process spawn, no dlopen, no I/O | steady-state execution throughput of the emitted machine code | `benches/det_matmul_*.rs` (criterion `iter` loop) |
| **T1 — Frontend-only** | source string → parse → typecheck → IR (`compile_source`), in-process | compiler **frontend** latency only — **no codegen, no MLIR, no LLVM, no link** | `benches/compiler.rs::compiler_pipeline` |
| **T2 — Process wall-clock** | `mindc src --emit-shared out.so` as a spawned process: frontend + MLIR-text + `mlir-opt` + LLVM + `clang` link, including process startup. **Always the pair `(cold, warm)`** (below) | end-to-end compile latency a user actually feels | `benches/compiler.rs::e2e_compile_shared/{cold,warm}` |
| **T2-native — Process wall-clock, native backend** | `mindc build --backend native src --out elf` as a spawned process: the self-host front end plus the pure-MIND ELF writer, no MLIR, no LLVM, no `clang`; output byte-pinned to `backend_native_bridge/*.elf` | end-to-end source-to-executable latency on the LLVM-free path | `benches/compiler.rs::e2e_native` |
| **T2-check — Process wall-clock, one small file** | `mindc check small.mind` as a spawned process, five lines: what the compiler does before it reads a line of the program | the wait after each edit | `benches/e2e/paired.rs::e2e_check/one_small_file` (paired gate only) |
| **T3 — Persistent cold / steady** | first request after a cold start vs. steady-state after warm-up, for a long-lived process (the mind-ray discipline) | service latency separated into cold-start and warm paths | service harnesses (out of tree) |

### T2 is a `(cold, warm)` pair

`--emit-shared` links a compiled C runtime into every `.so`, and `mindc` caches
that object (content-addressed on the clang binary's identity, its environment,
the flags and the embedded C source) under
`$XDG_CACHE_HOME/mind/runtime-obj`. A T2 number is therefore two numbers, exactly
as T3 is:

- **cold** — every sample runs with a fresh, empty `XDG_CACHE_HOME` (and
  `MINDC_RUNTIME_OBJ_CACHE=0` on compilers that honour it), so it pays the runtime
  compile: what a first build on a clean machine or CI runner costs;
- **warm** — the cache is primed once before timing: what every later build costs.

A warm T2 number quoted alone hides the first-build cost; a cold one quoted alone
overstates every later build. Report both, labelled. The bench's untimed pre-check
asserts the cold, cache-filling and cache-hit builds emit **byte-identical** `.so`
files: a cache may change time, never bytes.

A native build of a project with no change keeps its file: when each source, the
project files, the options, the variables and the bytes of `mindc` (they hold std
and the compiler seed) are the same, and the output has the bytes and the rights
that the build gave it, nothing is built and `mindc` prints `native: kept`. The
record of a build is in the folder of the build cache
(`target/cpu/<profile>/.cache/kept`): a salt and one digest under the key of the
user, no name and no value. A program with no project, an override (`MINDC_STD_DIR`,
`MINDC_NATIVE_ELF`, `MIND_STDLIB_PATH`), a variable `MIND_EVIDENCE_...` and a build
that warned have no record. `--no-cache` builds always, so a time of the native
compiler is measured with it. The image itself is not stored. Each embedded
compiler seed is verified against its pin when mindc is built; a mismatch fails
the build. A native build
writes the 3.4 MB seed to a private temporary directory, runs it and removes it.
It hashes only the 0.42 MB std blob against `SEED_BLOB_SHA256`. A program of
functions that names no std function is compiled beside empty std functions first.
That image counts when its trace note is the reference hash; else the whole std
blob is compiled, so the bytes are the same on both ways. The T2-native rows
build with `--no-cache`, so no sample keeps the file of another one.

### Same-session references and the end-to-end gate

`e2e_reference/clang_c_to_so/<shape>` and `e2e_reference/rustc_cdylib/<shape>` time
the equivalent C and Rust program (wrapping arithmetic on all three sides; clang
with `mindc`'s own link flags `-O3 -march=x86-64-v3 -ffp-contract=off -fwrapv
-shared -fPIC -pthread`, rustc with `-C opt-level=3 -C overflow-checks=off
--crate-type cdylib`) in the **same criterion run**, interleaved by shape with the
MIND rows, so a comparison is same-box and same-session. Each self-skips when its
tool is absent. Run the whole end-to-end set with
`cargo bench --bench compiler --features "mlir-build std-surface cross-module-imports" -- e2e_`.

### The end-to-end gate: same-run paired A/B

An absolute end-to-end floor cannot be the pass/fail instrument: one build host
measured the same commands 18-31% apart between sessions with load, three times
the +10% regression the gate exists to catch, and against a hosted runner an
absolute build-host number means nothing. `bench-gate.yml`'s `e2e-gate` job
therefore decides by a **same-run paired A/B**, and
`.bench-baseline-2026-10-28-e2e.txt` is record-only history (a
`continue-on-error` step), never a verdict.

**What is measured.** Two `mindc` binaries, both `cargo build --release
--features "mlir-build std-surface cross-module-imports"` in the same job with
the same toolchain (LLVM 20, version printed), the sha256 of each printed in
the log: the candidate (`MINDC`) and the base (`MINDC_BASE`). Not the
bench-profile `mindc` `cargo bench` builds for itself (a different binary).
Rows: 3 warm, 3 cold, 4 native, 1 small, inputs pinned; the pre-checks stay (cold ==
warm bytes, native == committed oracle, on the candidate). Whether candidate
and base emit byte-identical artefacts per shape is recorded, not a block (a
codegen change may legitimately alter bytes). On a build host both arms run
under one `taskset -c <4 physical cores>` + `nice -n 15`; on a hosted runner
there is no pinning (both arms share the noise, which is the point).

**Base in CI.** `pull_request` / `workflow_dispatch`: the merge-base of `HEAD`
and `origin/main` (or the dispatch input `base`). `push` to main:
`github.event.before`, falling back to `HEAD^1` when it is the zero sha. The
base is checked out in a worktree and built into its own target dir, cached by
key `e2e-base-<base sha>`. A base that does not build is exit 4 with the
reason (a wiring defect, never a pass). Base and candidate with equal sha256 is
an A/A null control: it prints `null_control=1`, still runs, and must PASS.

**Sampling.** Per row, N pairs: warm 40, cold 20, native 60, small 120 (minimums; a row
with fewer pairs is exit 4). 2 untimed spawns per arm per row first. Pair i: i
even runs base then candidate, i odd candidate then base (ABBA cancels position
and linear drift). Timing is the wall clock around one `Command::status()`;
cold gets a fresh `XDG_CACHE_HOME` per spawn, created outside the timed region.
Raw pairs are written to `bench-e2e-pairs.tsv` (`row  i  order  t_base_ns
t_cand_ns`) and uploaded as a job artifact with `bench-e2e.out`; the bench also
prints bencher lines (median, +/- sd) for the candidate arm, which the record
steps reuse. Rows of a tier must all be present (3/3/4/1) or exit 4.

**Statistic and decision rule** (in `tools/bench_gate.py --pairs FILE`, nowhere
else). d_i = ln(t_cand_i / t_base_i). Pool all pairs of a tier (warm N=120, cold
60, native 240, small 120). R̂ = exp(median d). One-sided distribution-free 95% lower bound
on the median: L95 = k-th smallest d with
k = max{k : P(Bin(N,½) ≤ k−1) ≤ 0.05} (N=40 → k=15, N=120 → k=51); U95
symmetric (the (N−k+1)-th smallest). Per tier: **FAIL iff L95 > ln 1.03** (the
candidate is proven ≥3% slower at 95% one-sided). **NOISY iff U95 − L95 >
ln 1.12**; a noisy tier is excluded and the gate is INCONCLUSIVE (exit 2),
re-run once automatically, then exit 2 with "host could not measure: not a
regression verdict". PASS (exit 0) iff all four tiers are trusted and none
FAILs. A tier whose L95 is above ln 1.03 FAILs even when its interval is wide:
the lower bound proves the slowdown, the width only limits proving its absence.
Exit codes: 0 PASS, 1 FAIL (never retried), 2 INCONCLUSIVE, 4 malformed input
or a missing/unbuildable arm. Per-row R̂, L95, U95 and N are printed; the
decision is per tier only.

Why 1.03 and not 1.10: with a pair-σ of about 0.15 (warm/cold) the pooled
standard error of the median is about 1.8%, so a no-change run fails with
p ≈ 0.05% per tier while a true +10% fails with power ≥ 99% (native, heavier
tailed, ≥ 90% at N=240). A proven 3-10% slowdown is a stop-and-decide,
consistent with the one-sided policy; a speedup of any size passes. +10% stays
the stated regression the gate exists to catch; 1.03 is the decision bound that
catches it.

The same run also records the reference rows, and `tools/bench_gate.py
--require-faster A,B` reports a same-run ordering (`median(A) < median(B)`,
inconclusive above the spread band) in a step that cannot fail the job.
Reference rows are never floored: another toolchain's speed is not a MIND
regression. A MIND-versus-clang/rustc ordering may be stated as a result only
once `--require-faster` asserts it, green, on the build host and on a hosted
runner. The frontend (T1) job and its floor are separate and unchanged.

Run the gate's measurement locally with two release binaries:
`MINDC=<cand> MINDC_BASE=<base> taskset -c <4 physical cores> nice -n 15 cargo
bench --bench compiler --features "mlir-build std-surface cross-module-imports"
-- e2e_`, then `python3 tools/bench_gate.py --pairs bench-e2e-pairs.tsv`.

### The mind-ray discipline (T3)

A long-lived process has **two** latencies, never one:

- **cold** — the first request after start, paying one-time costs (page-in,
  dlopen, JIT warm-up, cache population);
- **steady** — every request after warm-up, paying none of them.

Reporting a single number for a persistent service is a category error. T3
**always** reports the pair `(cold, steady)`. A steady number presented as "the"
latency hides the cold cost; a cold number presented as "the" latency slanders
the steady path. Both, labelled, or neither.

### T2 cold vs warm: the runtime-support object cache

Every `--emit-shared` output links the bundled runtime-support C object. mindc
compiles it once and keeps it in a content-addressed disk cache
(`<user cache dir>/mind/runtime-obj/`), so a T2 number is either **warm** (cache
hit) or **cold** (the C runtime is recompiled). Report which one, and never quote
one as the other.

- **Warm:** run with the default environment after one priming build.
- **Cold:** set `MINDC_RUNTIME_OBJ_CACHE=0`. The cache is then neither read nor
  written, and the clang identity probe that computes the cache key is skipped.
  A fresh empty `XDG_CACHE_HOME` per run measures the same cold path plus the
  cache write.

`MINDC_RUNTIME_OBJ_CACHE=0` is a **measurement knob only**. The cache is
output-neutral by construction, so the emitted `.so` is byte-identical with and
without it (pinned by `tests/runtime_obj_overlap.rs`). Do not use it to work
around a build problem: a build that differs with the cache off is a defect.

---

## 2. The rule: never compare numbers across tiers

**A number from one tier may never be compared, divided, or ratio'd against a
number from another tier.** This is the single most common way performance claims
become lies, and it is forbidden here.

- A **T1 frontend** microsecond is not comparable to another toolchain's **T2
  whole-pipeline** millisecond. They time different work.
- A **T0 kernel** GMAC/s is not comparable to a **T2 compile** latency. One is
  execution, the other is compilation.
- A **T3 steady** number is not comparable to a **T3 cold** number — even within
  the same tier the cold/steady split must be preserved.

When a ratio against an external framework is published, the comparison must be
**tier-matched** (both T2, both T0, …) or it must carry an explicit, prominent
scope note stating the tiers differ and that the ratio reflects that difference,
not a like-for-like speedup.

### Load-bearing correction: the published 1.8–15.5 µs numbers are FRONTEND-ONLY

The headline **1.8–15.5 µs** compilation figures quoted on the README and in
[`docs/benchmarks.md`](benchmarks.md) are **Tier T1 — frontend-only**
(`parse + typecheck + IR`, in-process, via `compile_source`). They are **not**
end-to-end codegen and **not** a process wall-clock:

- they do **not** include MLIR text emission,
- they do **not** include `mlir-opt` / LLVM / `llc`,
- they do **not** include the `clang` link step,
- they do **not** include process startup.

Any external comparison against a tool's full `build` time (PyTorch
`torch.compile`, JAX `jax.jit` cold-start, `mojo build`, …) is **T1 vs T2** and
must carry the scope note already present on those tables. The end-to-end MIND
number — the tier-matched figure — comes from the **T2** `e2e_compile_shared`
sweep (`benches/compiler.rs`), which spawns `mindc --emit-shared` and times the
whole frontend + MLIR + LLVM + link pipeline. Quote **that** against another
toolchain's build time; quote the 1.8–15.5 µs T1 number only against another
tool's *frontend/parse* stage, or with the scope difference spelled out.

> The 1.8–15.5 µs frontend latency is a **protected compile-speed budget** that
> defends the moat (cross-substrate bit-identity + embedded evidence chain), not
> the moat itself. See [`docs/roadmap.md`](roadmap.md) §"Compile-speed invariant".

---

## 3. Comparable execution metrics — GMAC/s and % of ISA peak

Execution-throughput benches (T0, the deterministic GEMM/GEMV kernels) report a
**self-contained roofline axis** so results are comparable across shapes,
machines, and over time **without** pulling in an external BLAS:

- **GMAC/s** — billions of multiply-accumulates per second, computed directly
  from the workload size and the measured wall time:

  ```text
  MACs   = M · N · K   (GEMM)   or   rows · cols   (GEMV)
  GMAC/s = MACs / elapsed_seconds / 1e9
  ```

  This is derived from first principles (the arithmetic the kernel provably
  performs), not from any reference library, so the bench stays dependency-free.

- **% of ISA peak (roofline)** — GMAC/s as a fraction of a *documented,
  conservative* per-core integer-MAC ceiling for the host ISA. The ceiling is a
  fixed constant in the bench (e.g. the AVX2 `vpmaddwd` / widen-multiply-add
  issue rate at the reference clock), labelled as an estimate. It answers "how
  close to the metal is this kernel?" without claiming a vendor-blessed peak.

Both axes are **derived**, so adding them changed **no** kernel bytes and pulled
in **no** new dependency. The roofline percentage is explicitly marked as an
*estimate against a documented constant* — it is a comparability aid, not a
certified hardware-peak claim.

### Why GMAC/s, not "Melem/s"

Criterion's built-in `Throughput::Elements` reporting (still emitted) labels the
rate "elem/s", which reads as elements *moved*, not MACs *performed*. For a
reduction kernel the meaningful unit is multiply-accumulates. GMAC/s is the
unit a roofline analysis uses, so the kernels print it explicitly alongside
criterion's native number.

### What is deliberately NOT here

- **No OpenBLAS / cuBLAS / any BLAS dependency.** A float BLAS cannot reproduce
  MIND's load-bearing property (byte-identical output across substrates — today
  gated x86 == ARM on the integer/Q16.16 tier — f32 add
  is non-associative), so a head-to-head "MIND vs BLAS GFLOP/s" race would compare
  a deterministic integer kernel against a non-deterministic float one: not
  tier-matched, and not the claim. The roofline % gives an absolute "fraction of
  the machine" read instead, with zero external code. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

---

## 4. Reporting checklist

Before a MIND performance number leaves the repo:

- [ ] **Tier is stated** (T0 / T1 / T2 / T3). No bare numbers.
- [ ] **Cross-tier comparisons carry a scope note** or are tier-matched (§2).
- [ ] **Frontend (T1) numbers are labelled frontend-only** — never presented as
      end-to-end compile time.
- [ ] **Persistent-service (T3) numbers report `(cold, steady)`**, both labelled.
- [ ] **End-to-end (T2) numbers report `(cold, warm)`**, both labelled; T2-native
      numbers say they are the native backend.
- [ ] **Execution (T0) numbers report GMAC/s + roofline %**, with the ISA-peak
      constant cited as an estimate.
- [ ] **The machine state is recorded in full**, not just the CPU name. A T0
      number without these fields is not publishable:
      1. CPU model **and microarchitecture** (e.g. i7-5930K / Haswell-E)
      2. Physical cores used, and whether **SMT** was on
      3. Frequency regime: base clock, **turbo on/off**, scaling **governor**
         (`performance` vs `powersave`/`schedutil`), core pinning if any
      4. Compiler and **exact flags** (rustc version, `mindc` commit, clang
         `-O`/`-march`/`-ffp-contract` as actually passed)
      5. Workload (shape, dtype, tier, warm vs cold cache)
      6. Baseline it is compared against, tier-matched (§2)
      7. Measurement method (harness, sample count, statistic reported,
         run-to-run spread)
- [ ] **OS and sample count** are recorded alongside the above.
- [ ] **Hardware performance counters are labelled as measurement, not
      execution.** Counter readings vary run to run even when the kernel's
      output bytes do not; never present a counter value as a determinism
      claim.
