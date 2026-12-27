# MIND-Fuzz

An LLM-mutation differential-testing harness for the MIND compiler.

MIND-Fuzz **drives** `mindc` (it never modifies any compiler source under
`src/`). It implements a technique from recent research on LLM-assisted
compiler testing: start from a small **seed** program, hand an
off-the-shelf LLM a predetermined list of **mutation instructions**, let it
incrementally rewrite the program, and run a **differential test at every
mutation step**. Iterate until the program no longer compiles or an oracle
trips a violation; violations are saved and minimized.

## The MIND-native insight

The original targets of the method (C/Rust/Swift) use *code size* as the differential signal.
MIND has a sharper oracle no other compiler has: **cross-substrate
byte-identity**. The same source must compile to a byte-identical artifact on
x86 (avx2) and ARM (neon). That is an exact, free, flake-proof differential
oracle. This first slice runs the LOCAL proxies for that wedge and leaves a
clear seam for the real cross-substrate check (which needs a second substrate /
CI). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

## Oracles

| # | Oracle | Status | What a failure means |
|---|--------|--------|----------------------|
| 0 | **cross-substrate byte-identity** | **STAGE-AND-REPLAY** (undecidable on one host; asserted on the CI matrix) | avx2 hash != neon hash = wedge-breaking miscompile. This host only STAGES the reference; `mindfuzz_staged_corpus_replay` re-derives and asserts it on both runners. See *Cross-substrate CI / cluster seam*. |
| 1 | **determinism** (local wedge proxy) | LIVE | Compile the SAME program twice; `mic@3` + `.so` + MLIR text hashes must match. A mismatch = non-determinism in codegen. |
| 2 | **reference oracle** | LIVE | For the Q16.16 `__mind_blas_*` dot kernels, call the compiled symbol via `ctypes` and compare to a scalar integer reference (the same LCG + scalar oracle as `tests/cross_substrate_identity.rs`). Mismatch = vector path diverged from scalar. |
| 3 | **mindc verify** | LIVE | Emit a mic@3 evidence artifact, run `mindc verify` (RFC 0017 SSA + RFC 0021 trace_hash). Non-zero exit / `trace_hash_valid:false` = IR / evidence bug. |
| 4 | **mic@3 round-trip** | LIVE | Emit mic@3 twice; require a byte fixed point. Divergence = codec / serialization bug. |
| 5 | **compile-success** | LIVE | A program that should compile but errors or crashes `mindc` is a bug (and is the loop's stop condition per the method). |

For a `[semantics]` mutation (one allowed to change what the program computes)
the **reference** oracle is advisory and skipped; the determinism / verify /
mic@3 / compile oracles never depend on the computed value, so they assert
regardless. `[preserve]` mutations must keep observable semantics and the
reference oracle asserts in full.

## Files

```
tools/mindfuzz/
  seeds/dot_q16.mind       Q16.16 dot/L1/gemv kernels (lifted from
                           tests/cross_substrate_identity.rs) -- reference-checkable
  seeds/scalar_arith.mind  trivial integer fn (a minimal seed shape) -- SSA stress
  mutations.txt            predetermined mutation instructions (the method's instruction list,
                           MIND-adapted: no pointers/unions/structs)
  mutate.py                LLM mutation engine (claude CLI) + deterministic
                           template fallback
  oracles.py               the five local oracles + the cross-substrate seam
  fuzz_loop.py             the loop: seed -> mutate(counter) -> compile -> oracles
                           -> save + minimize on violation
  violations/              saved + minimized violations land here
```

## What the loop does not trust

A seed file and a mutated program are data. The compiled entry runs in a child
process with a time limit, so a program that does not end or stops its process
is a recorded `execute` violation. The `MINDFUZZ-ORACLE-PURE` line admits integer
arithmetic only and is evaluated in the same kind of child. A seed that does not
compile, or that violates an oracle, fails the run.

`python3 ci_batch.py --self-test` checks these guards (it needs `mindc`).

## Determinism of the loop

The loop is replay-stable (autorun.py-style): the mutation instruction at step
*i* is `instructions[i % N]` chosen by a **counter, never random**, and no
clock / RNG sits in any decision path. The only nondeterminism is the LLM
itself; `--no-llm` forces the template mutator for a fully reproducible run.

## How to run

Build `mindc` first (the harness uses `target/release/mindc`):

```bash
cargo build --release --no-default-features \
  --features mlir-build,std-surface,cross-module-imports --bin mindc
```

Then, from `tools/mindfuzz/`:

```bash
# real LLM-mutation run (uses the local `claude` CLI)
python3 fuzz_loop.py --seed seeds/dot_q16.mind --iters 6

# fully deterministic run (template mutator, no LLM)
python3 fuzz_loop.py --seed seeds/scalar_arith.mind --iters 8 --no-llm

# SANITY: prove the oracles actually catch a deliberately-broken program
python3 fuzz_loop.py --inject-fault
```

The LLM step calls the `claude` CLI in print mode with the prompt on stdin, with
`ANTHROPIC_API_KEY` unset. The prompt carries program text, so the call has no
tools, one turn, no settings and an empty working folder. If the LLM
call fails, times out, or returns something that does not look like a MIND
program, the loop falls back to the deterministic template mutator (recorded as
`[template-fallback]` in the step log) so the loop is always demonstrable.

## Cross-substrate CI / cluster seam

`oracles.cross_substrate_hook` is the seam for oracle 0 (the wedge). On a single
host it cannot decide avx2 == neon, so it never raises a violation there; it
returns a passing `STAGED:` verdict carrying the host's canonical output hash.
The real check is a two-step handoff, and both steps exist:

1. **stage (maintainer, x86 host).** `python3 tools/mindfuzz/ci_batch.py --out
   tests/mindfuzz_cross_substrate/staged` regenerates the corpus: each survivor
   `.mind` plus a `manifest.tsv` row
   `<id>\t<entry>\t<arg_seed>\t<arg_count>\t<avx2_hash>`, where the hash is
   sha256 over the little-endian i64 returns of `entry` across the canonical
   argument vector. The result is committed. **CI never runs `ci_batch.py`.**
2. **replay (CI, both substrates).** `mindfuzz_staged_corpus_replay` in
   `tests/mindfuzz_cross_substrate.rs` reads that manifest, recompiles each
   survivor, re-drives the recorded entry over the recorded arguments, and
   asserts the hash still equals the committed reference. The
   `cross_substrate_identity` matrix runs it on `ubuntu-24.04` (avx2) and
   `ubuntu-24.04-arm` (neon), so the neon leg asserts byte-identity against the
   avx2-blessed hash (RFC 0015 §3.1). A mismatch is a wedge-breaking miscompile
   -- the highest-severity violation MIND-Fuzz can find, and never a re-bless.

The same `--test mindfuzz_cross_substrate` run also carries the seeded
differential fuzzer, whose per-runner batch mic@3 digest the dependent
`mindfuzz_cross_runner_identity` job byte-compares across the two runners.

Failing runs drop reproducers in the SIBLING directory
`tests/mindfuzz_cross_substrate/reproducers/`, never in `staged/` (which
`ci_batch.py` `rmtree`s), and name them by class: `fuzz_divergence_*` when two
oracles disagreed, `fuzz_oracle_failure_*` when a stage never completed so
nothing was compared. A build without `mlir-build` cannot run the ELF oracle at
all; that is reported as a configuration gap and stages nothing.
