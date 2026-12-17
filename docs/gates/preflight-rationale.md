# Preflight rationale

Rationale comments moved out of `scripts/preflight.sh` so that the script keeps free lines below the
800-line ceiling. The text is verbatim; each section is named by the pointer left in the script. No code
moved and no behaviour changed.

## 1. Gate evidence and aggregate-never-fail-fast rules (file header)

```text
# GATE-EVIDENCE RULE: never accept `exit 0` as proof a gate ran. Every cargo-test
# gate below asserts a POSITIVE test count. A correct `--test <target>` selector is
# NOT sufficient — a test file that is `#![cfg]`d out by a missing feature compiles
# to nothing and cargo still reports `ok. 0 passed` with exit 0 (measured
# 2026-08-27 on cross_substrate_identity with `--features mlir-build` alone, which
# leaves the file's required `cross-module-imports` off).
#
# Exits non-zero if any gate fails; prints exactly what to run to fix it.
#
# AGGREGATE, NEVER FAIL-FAST. Every gate runs; failures accumulate in `fail` via
# `bad` and the script exits non-zero at the END with all of them reported. Four
# gates used to `exit 1` inline instead, and the cost was measured: the RI-D1
# readiness ratchet sits at line ~314 of ~376 and is RED on any branch lacking the
# RI-D1 work (it is a ratchet for capability that lives on
# feat/native-float-narrow-codegen). Its inline exit turned the remaining ~60% of
# this script into dead code -- so the self-host LOOP gate and the criterion BENCH
# gate never ran, and a genuinely broken bootstrap seed (stage1 != frozen seed,
# main.mind changed in 6a59af63 with no --reseed) rode the branch invisibly.
#
# A known-red early gate must never be able to hide an unknown red later one. If a
# gate has a REAL dependency on an earlier one, skip its dependents and SAY they
# were skipped -- never exit silently.
```

## 2. Isolated target dir of the mindc check step

```text
# ISOLATED TARGET DIR (2026-08-27). This step must build mindc the way CI does —
# --no-default-features, i.e. WITHOUT mlir-build — but it used to write that binary
# into the shared ./target, silently REPLACING the developer's working mindc. Two
# false diagnoses in one session came from exactly that:
#   * `mindc check std examples` then reports ~1294 E2003/E2007 "no std surface"
#     errors where the CI-featured binary reports 0 — same tree, opposite verdict;
#   * `mindc build --backend mlir` starts emitting a ~16KB LAUNCHER STUB that prints
#     "[mind-runtime] Parsed ... evaluated ..." and EXITS 0 regardless of the
#     program's return value, instead of a real ~37KB compiled binary — so every
#     exit-code-based value check silently reads 0.
# Detection if you ever suspect it: `strings target/release/mindc | grep -c mlir-opt`
# is 4 on a full build and 2 on a --no-default-features one.
# Building into target-preflight/ keeps this gate CI-faithful without corrupting the
# tree the rest of the session measures against.
```

## 3. cfg-gate wiring contract step

```text
# In the FAST path on purpose: pure text analysis, runs in well under a second, and
# it is the cheapest possible catch for the most expensive failure shape in this
# repo. A new `tests/*.rs` carrying a crate-level
# `#![cfg(all(unix, feature = "..."))]` whose feature combo no CI run enables does
# NOT fail visibly — cargo builds it as an EMPTY HARNESS, prints `ok. 0 passed` and
# exits 0. Measured 2026-08-28 before this lint existed: 69 such files / 161 #[test]
# fns, including tests/alias_miscompile_run.rs and tests/array_oob_trap_run.rs, the
# dedicated regression gates for a real alias miscompile and for the deterministic
# array-OOB trap. Both PASS when their features are enabled; neither had ever run.
# The lint derives the required set from the test sources and the enabling set from
# ci.yml + Cargo.toml's feature graph + the tier definitions in
# scripts/exec_semantics_gate.sh, so there is no second hand-maintained list to drift.
```

## 4. tier gate fails closed step

```text
# The lint above proves a test FILE is reachable by some tier. This proves the tier
# script GRADES what it runs: its triage matched only cargo's `--test <name>` rerun
# hint, so a failing lib unit test, doctest or bin test (`--lib` / `--doc` /
# `--bin <n>`) was attributed to nothing, cargo's exit status was printed and never
# compared, and the aggregate `failed` count was printed and never asserted.
# Synthetic tier logs replayed through --from-log, asserting the exit code — pure
# text analysis, sub-second, so it belongs in the FAST path beside the lint above.
```
