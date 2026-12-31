# Executable-semantics tier gate — doctrine and measurement history

Reference for `scripts/exec_semantics_gate.sh`. The **rules** live in the script,
where they execute; this file carries the **reasoning and the measurements** behind
them, so the gate stays one readable file instead of paying for its own history in
lines.

Nothing here is optional background. Every paragraph records a defect that was
measured on this tree, and each one names the check that now prevents it. When a
rule in the script looks arbitrary, its justification is here.

---

## 0. The finding this gate closes

Measured at `f2a2d87d`: **123 integration-test files / 262 test functions were
reachable by NO `cargo test` invocation** in `.github/workflows/ci.yml` or
`scripts/preflight.sh`.

Every broad `cargo test` in CI runs `--no-default-features` with at most
`{std-surface, cross-module-imports, autodiff, mlir-lowering, cpu-buffers}`. The only
runs that enable `mlir-build` are `--test <single-target>` SELECTORS, and exactly ONE
of the 110 `mlir-build`-gated files (`cross_substrate_identity`) is named by one.

A file-level `#![cfg(all(unix, feature = "mlir-build", ...))]` that is unsatisfied
ERASES the file — and the harness still prints `ok. 0 passed` and exits 0:

```
$ cargo test --no-default-features --features std-surface,cross-module-imports \
    --test alias_miscompile_run --test array_oob_trap_run
running 0 tests
test result: ok. 0 passed; 0 failed; ...      <- the alias-miscompile gate
running 0 tests
test result: ok. 0 passed; 0 failed; ...      <- the array-OOB bounds-TRAP gate
CARGO EXIT=0
```

So the alias-miscompile gate and the `ARRAY_OOB_CONTRACT=DETERMINISTIC_BOUNDS_TRAP`
gate were EMPTY HARNESSES in every CI run. A lowering regression that made `a[i]` skip
its bounds check, or that reintroduced the alias miscompile, was caught by NOTHING.

NOT covered by the job, on purpose: `mlir-gpu` (`tests/mlir_gpu.rs`) and `mlir-jit`
(`tests/mlir_jit.rs`), one test each. Both need a GPU or an MLIR JIT runtime that the
hosted runners do not have. Covered by the two other tiers of the job (part 7) and not
by tier `exec`, because their feature sets are disjoint from it: std-surface +
mlir-lowering (8 files, about 53 tests; no CI run enabled both before) and pkg (2 files,
2 tests; CI only ran `cargo check` on it before).

The three independent readings the tier verdict rests on are listed in the script
header. Each was added because the previous set could be defeated alone; the defeat
that motivated readings (2) and (3) — a tier log carrying a lib harness with
`3 failed` printing `failed=3` and then `ok[exec]: ... 0 failing`, exit 0 — is owned
and replayed by `scripts/test_exec_semantics_gate.py`, which asserts the EXIT CODE of
a synthetic log per defeat rather than any prose.

---

## 1. The floors are a ratchet, not a historical note

Each tier asserts a positive count of tests EXECUTED (passed + failed + ignored)
against a floor. Executed is deterministic from the source tree given the feature
set — unlike a pass count it does not move with the environment — and it collapses
to 0 under exactly the accident being guarded against (a file-level `#![cfg(...)]`
that is unsatisfied ERASES the file while the harness still prints `ok. 0 passed`
and exits 0).

A floor left at its first-measured value accrues slack, and slack is deletable test
coverage. At a floor of 1900 the `exec` tier carried 202 tests of headroom — enough
to delete EVERY test in the largest gate file in the tree and still print
`ok[exec]`. Re-measure at landing, every landing, with `--print-count`.

Floors sit a hair under the measured value (~0.8%): a feature-gating accident erases
whole FILES, dozens to hundreds of tests at once, so that margin costs the gate
nothing while keeping a one-test environmental difference from redding `main`.

### Measurement history

| when | exec (harnesses/executed) | lowering | pkg |
|------|---------------------------|----------|-----|
| measured@f2a2d87d | 317 / 1913 | 318 / 1663 | 317 / 1265 |
| mid-wave | 332 / 2102 | 327 / 1830 | 326 / 1415 |
| tip of the marker-visibility landing | 340 / 2170 | 335 / 1891 | 334 / 1474 |
| hosted run of `cf64a5aec`, `exec` floor raised to 4286 | 517 / 4323 | 501 / 3143 | 495 / 2020 |

The row of the marker-visibility landing was RE-MEASURED by running all three tiers — one full
`scripts/exec_semantics_gate.sh` run, the numbers read off its own `harnesses` /
`tests executed` lines, not arithmetic on a previous measurement. That landing adds
no test and deletes none: it is the same run twice over, once with the marker
discarded by the harness's stdout capture and once with it written to the process
stdout handle, and BOTH read 340 / 2170, 335 / 1891, 334 / 1474.

**Re-measure at the TIP of a landing, never mid-wave.** Floors pinned at 332 / 2102
mid-wave and then left alone while four further commits added test files sat 4
harnesses and 31 tests below the tree — and that slack was exactly the coverage the
wave itself had just added, so the ratchet was carrying its own new gates as
deletable. Demonstrated on the tier's own log: erasing five whole harnesses
(`bare_variant_ambiguity_run`, `bitwise_no_panic_any_feature`,
`bytes_fixed_into_vec_run`, `conv2d_grad`, `cross_module`) left 331 / 2109, and the
floors 328 / 2085 printed no complaint.

---

## 2. `-- --show-output` is REJECTED as a way to see skip markers

It splices every passing test's captured stdout into the tier log, and some tests
here print a subprocess `mindc test` summary starting with `test result:`. Measured:
it added 5 phantom harnesses and 9 phantom executed tests (one of them a phantom
FAILURE) to both `lowering` and `pkg`, corrupting the floors above and the aggregate
`failed` assert. On the identical tree it read 345 / 2179, 340 / 1900, 339 / 1483.

The accepted mechanism is the producer side: `tests/common/gate.rs` writes the marker
to the PROCESS stdout handle, which the test harness does not shim.

---

## 3. The skip-marker consumer: `ran=0` is a failure to EXECUTE

A gate that cannot run prints an honest `SDLC-GATE <name> ran=<n> fail=<k>` marker
instead of asserting nothing in silence (`tests/g2_differential_mlir.rs` prints one
when the pure-MIND oracle `.so` is unobtainable). Until the consumer existed NOTHING
read those lines — `git grep` found producers and no consumer — so "compared every
fixture and found no divergence" and "compared nothing" produced the same green tier.
A marker nobody reads is documentation, not a gate.

This answers a DIFFERENT question from the failure triage. That one asks *did it
pass*; this one asks *did it run at all*, and the two need separate verdicts because
the fixes are unrelated: a failure to pass is a code defect, a failure to execute is
a missing input or an erased harness.

Environmental skips stay possible through the list that ALREADY documents them
per-tier (`ENV_TOLERATED_<tier>`), rather than a second list that would drift out of
step with it. The default is fail-closed: a `ran=0` marker from any target NOT named
there fails the tier, so the next gate to print a marker is enforced without anyone
remembering to wire it up.

### The consumer read nothing until the marker survived capture

The test harness discards a PASSING test's stdout, and a capability skip PASSES, so
every marker written with the ordinary print macro was thrown away before the
consumer's `awk` ever saw the log. Measured on `tests/std_mlir_bindings_smoke.rs`:
`ok. 4 passed` and ZERO `SDLC-GATE` lines, with the skip having happened. Every
`gate::skipped_optional` was an invisible PASS in every tier.

### Attribution resets at EVERY compilation-unit boundary

Not just at `Running tests/*.rs`. Cargo also emits `Doc-tests <crate>`,
`Running benches/<x>.rs` and `Running unittests src/lib.rs`; without the reset a
marker printed from one of those inherits the identity of whichever `tests/<t>.rs`
block appeared last. Measured: a marker inside a `Doc-tests` block was reported as
coming from `tests/filler_299.rs`, which printed nothing. Two wrong outcomes — the
gate names the wrong file, and if that borrowed carrier happens to be env-tolerated,
a genuine `ran=0` is silently downgraded from fatal to tolerated. That is the exact
false-green class the consumer exists to remove, so it fails closed to
`<unattributed>` instead.

### Which `ran=0` is fatal — decided from the marker's `class=` field

Never from prose, and never from a hand-copied list of names. A producer that stamps
no class is `unclassified` and stays FAIL-CLOSED: a marker may never buy tolerance by
omitting a field.

* **`class=optional`** — `tests/common/gate.rs::is_fail_closed` answers NO for
  `Absent::OptionalInput` in EVERY tier. `MIND_BENCH_REQUIRE` says "use a real
  backend", not "install everything", and the exec tier's own
  `tests/fail_closed_capability_skip_env.rs` pins that an opt-in corpus or opt-in
  silicon survives enforcement. A tier that failed on it would be a second,
  contradictory owner of one rule. What was MISSING was never fatality, it was
  VISIBILITY: the marker never reached the tier log at all, so `skipped_optional`
  graded as a silent PASS.
* **`class=toolchain` in a `REQUIRE_TOOLCHAIN_<tier>=0` tier** —
  `REQUIRE_TOOLCHAIN_<tier>` IS that tier's answer to "may a toolchain absence skip
  here", and `gate.rs` applies the identical rule per-process through
  `MIND_BENCH_REQUIRE`. `lowering` and `pkg` answer 0 because they build WITHOUT
  `mlir-build` on purpose, so `phase_g_keystone_bootstrap` and `mindc_cache_phase_f`
  cannot run there BY CONSTRUCTION. `exec` answers 1, where the helper PANICS instead
  of marking — so a toolchain marker arriving there anyway came from a producer that
  did not consult the rule, and stays FATAL.

Neither arm is named in `ENV_TOLERATED`, deliberately: that list ALSO excuses a
target's FAILURES, so putting the cross-substrate canary gate on it to permit its
deferred VNNI rung would have made a real canary divergence unaccounted-for. Two
different permissions, and only one of them is being granted.

### The four caller-scope arrays

`consume_skip_markers` prints its own FAIL block, returns non-zero on failure, and
sets four arrays the rest of the tier loop reads by name:

| array | meaning |
|-------|---------|
| `zero_fatal` | `ran=0` that fails the tier |
| `zero_ok` | `ran=0` excused by `ENV_TOLERATED_<tier>` |
| `zero_expected` | `ran=0` whose `class=` the gate helper declares legal here |
| `env_skipped` | the TARGETS behind `zero_ok` — the evidence the failure triage grants environmental tolerance on, so a tolerated target that RAN and failed is still a real failure |

---

## 4. The tolerance shrink-ratchet

A quarantined target that starts PASSING must leave its list, or the quarantine
quietly grows into a permanent excuse. `ENV_TOLERATED` had no such rule, so an entry
naming a target the tier does not even BUILD produced no signal at all — the
`mindfuzz` entries sat dead until a human noticed them.

Dead tolerance is not harmless: it is pre-granted permission for a target to report
`ran=0` the day it becomes buildable there, with nobody deciding that.

The test is the tier's OWN log, not a hand-copied expectation: cargo prints
`Running tests/<t>.rs` for every target it built, so a tolerated name absent from that
set is tolerance for something the tier never ran.

### How the `lowering` / `pkg` entries were retired

`g2_differential_mlir` and `mindfuzz_cross_substrate` were once listed for all three
tiers. Neither had a `required-features` entry, so cargo built them in every tier —
but both need a cdylib emit that only the `exec` feature set can produce, so in the
other two they skipped and emitted `ran=0`, which the consumer treats as fatal.
Without those entries the consumer would have RED two tiers that are green today.

Both now carry `required-features = ["mlir-build"]` in `Cargo.toml`, so cargo does
not build them in tiers that cannot run them. **Structural absence beats runtime
tolerance.** The `lowering` and `pkg` entries were therefore removed: they tolerated
a `ran=0` that can no longer be emitted there, and the shrink-ratchet now reds a tier
on exactly that shape. `g2_differential_mlir` stays listed for `exec`, where it IS
built and can fail for the documented environmental reason — and there it is also
exempt from crash tolerance, because a `MIND_CRASH` escapes tolerance and fails the
tier.

---

## 5. `CRITICAL_<tier>` — per-harness minimums

An AGGREGATE floor cannot protect a SPECIFIC test. Measured slack was 14 tests
against `FLOOR_TESTS_exec`, and an erased test file still prints
`test result: ok. 0 passed`, so the HARNESS count does not move either. Re-erasing
exactly the two files this gate was written to defend therefore produced
`ALL TIERS OK` and exit 0 — the gate could not protect the thing it names.

The list is **per-tier, not global**. A global list is wrong twice over: a target is
only expected to run in the tier whose features satisfy its `#![cfg(...)]`, so
checking the `mlir-build` gates in `lowering`/`pkg` would red those tiers for a target
they correctly do not build — and it would leave `lowering` and `pkg` with NO
per-harness minimum at all, which is precisely the hole the check exists to close
(`pkg`'s 2 files / 2 tests are invisible inside a four-figure aggregate floor).

The count compared is tests EXECUTED, not passed: the check answers "did the substance
run", and a target that ran and FAILED is caught by the quarantine triage with a
message that names the real problem. Counting `passed` would report a failing gate as
"did not run".

**A row is added by the SAME change that adds the gate it protects.** A new gate whose
only protection is the aggregate floor is a gate anyone may delete.

Measurement notes for the current rows:

* The fail-closed skip gates carry no `required-features`, so they build and run in
  ALL THREE tiers — measured per tier (21, 4, 6 and 2 executed in `exec`, `lowering`
  and `pkg` alike), never assumed from one of them.
* The META-gates reach the same argument. `harness_scratch_isolation` guards the
  scratch ISOLATION the wedge gates' artifacts depend on (two test processes on one
  box writing one fixed temp path is a flake that reads as a compiler regression), and
  `module_size_ratchet` guards the 800-line ceiling and its budget table. Both walk
  the tree from disk and carry no `required-features`, so they run in all three tiers
  — measured 3 and 5 executed in each, never assumed from one.
* `mindc_artifact_name` is listed for `exec` only: its 4 resolver tests build
  everywhere, but the 3 end-to-end tests that drive `mindc build` are
  `#[cfg(feature = "mlir-build")]` and only this tier's feature set has it, so 7 is an
  `exec` number and 4 is what the others would see.
* `std_process_wait_surface` holds the `std/process.mind` checked-wait functions
  (`exit_error`, `exit_core`, `exit_stopped`, `wait_flags`, `child_exec_errno`,
  `child_spawn_errno`). They were split out of `std_surface_net_fs_process`, which
  is at its line budget, so the new file would otherwise be protected only by the
  aggregate floor. It is `#![cfg(feature = "std-surface")]`; measured 1 executed in
  `exec`, and listed there only.
* `fail_closed_capability_skip_stub_exec` is the ONE with a file-level cfg,
  `#![cfg(unix)]`, because it spawns a POSIX shell stub and `ci.yml`'s `build_test`
  matrix also runs `windows-latest`. Every tier here runs on a unix host, so the row
  is a real minimum in all three; on Windows cargo does not build the target at all
  and there is nothing to count. `harness_portability` is what keeps that gate at FILE
  scope instead of per item.
* `imported_extern_narrow_ret_run` (10), `emit_object_relocatable` (2),
  `intrinsic_call_arity` (7) and `intrinsic_call_arity_build` (5) are `exec` rows,
  each measured executed under this tier's feature set with `MIND_BENCH_REQUIRE=1`.
  The first two landed without their rows; they are added with the arity gates so the
  newest exec-tier gates are not protected by the aggregate floor alone.
* `std_procgroup_run` (19) is an `exec` row added with the gate: 4 surface tests, 2
  determinism-veto tests, and 13 run tests of the one `mindc build` program that
  spawns itself (`target_os = "linux"`, because it re-runs `/proc/self/exe`).
* `std_process_run` (5) is an `exec` row added with the gate: 5 run tests of
  `mindc build` programs that import `std.process` (`target_os = "linux"`).
* `std_process_spawn_guard` (5) is an `exec` row added with the gate: `proc_kill` on
  a failed-spawn record and on the record of a collected child, the options and the
  signal numbers outside of their range, the close-on-exec capture pipe ends, and a
  parent with fd 0 closed. Each runs on one `--emit-shared` build of `std/process.mind`.
* `std_net_run` (6) is an `exec` row: 6 run tests of `mindc build` programs that
  import `std.net` (the hosts and the ports that each call refuses, the error of each
  call on a closed handle, and the blocks that a call releases), on 127.0.0.1 only (`target_os = "linux"`).
* `native_gnu_stack` (2) and `native_stack_probe` (4) are `exec` rows: the stack mark of
  five kinds of native images with its planted faults, and the check of large frames in
  the `default` and in the `bounded` profile, each with a compiler without the check as
  the planted fault. Both are `#![cfg(feature = "std-surface")]` and run on Linux x86-64 only.
* `std_surface_vec_zeroed` (9) is an `exec` row: 3 surface tests, the MLIR leg that
  checks the six allocation-trap counts on both MLIR paths, and 5 runtime C probes (forged
  records, their check mutants, the NULL-injection sweep and its caller mutants).
  Measured 9 executed under this tier's feature set with `MIND_BENCH_REQUIRE=1`; the
  two NULL-injection tests run on Linux only, so a non-Linux runner would see 7.

---

## 6. Why this doctrine is a document and not a comment block

The gate is one file on purpose. It was split into a script plus a sourced library
when it crossed the 800-line house ceiling, and the split bought nothing the tree
wanted: it added a second shell surface to keep coherent (`declare -F` guards,
deliberately un-`local` interface arrays), and it moved the tracked harness file count
UP, against the ratchet in `scripts/check_gate_wiring.py` that exists to stop exactly
that drift.

The lines that pushed the file over the ceiling were predominantly THIS prose — the
measurement history, the marker-capture finding, the `class=` rationale — not logic.
Prose that has outgrown a comment block belongs in a document; the checks belong in
the gate, together, where one reader can see the whole verdict. Both ratchets are
satisfied by moving the words rather than the code.

---

## 7. The shards of the `exec` tier

In CI the job builds with `opt-level = 1` and keeps `debug-assertions` and `overflow-checks` on, all six
`CARGO_PROFILE_*` variables written out in `ci.yml`: the compiler that the tests run is faster, and an integer
overflow or a `debug_assert` still stops a test.

On hosted runners the `exec` tier took 39 to 62 minutes: 2 to 3 minutes of build, then its
harnesses one after another. `ci.yml` runs it as six shards beside each other:

```
scripts/exec_semantics_gate.sh exec --shard 1/6     # one shard, also on a developer host
scripts/exec_semantics_gate.sh exec                 # the whole tier, as before
```

* **Partition.** `scripts/ci_parts.py` lists every test target of the tier from `tests/`
  and `Cargo.toml` (`@lib`, `@bins` and `@doc` stand for the unit tests and the doctests).
  A slow target has a `pin` row in `scripts/exec_shards.tsv`. Each other target sits in
  shard `crc32(name) % N + 1`, so a new test file is in one shard with no edit.
* **A target that is too long for one shard** is split by test with `split` rows, one for each
  `#[test]` of its file, and runs with `--exact`. A test with no row or a row with no test is red,
  and a shard is red when it ran fewer of the target's tests than its rows name.
* **Nothing lost, before the run.** The lint of job `sdlc_integrity` is red when a target
  is in no shard or in two, when a pin names no target, or when `ci.yml` does not run each
  shard once. Each shard also compares the list with `cargo metadata` before it starts.
* **Nothing lost, in the run.** A shard is red when one of its targets has no header line
  in the cargo log, or when it executes fewer tests than its `floor` row. The floors of the
  shards sum to exactly `FLOOR_TESTS_exec`. The `CRITICAL`, `QUARANTINE` and
  `ENV_TOLERATED` rows of a target are judged in the shard that runs the target. A row
  that names no target of the tier is red before the run.
* **Measure again** after a change of a pin or of N: run each shard with `--print-count` and
  write its floor 0.8 % under the count. Write the sum of the floors into `FLOOR_TESTS_exec`.

The same module checks the `part` axis of the long jobs of `ci.yml`: each step runs in one
part, in all but one, or in all.

### Tests that run in two places, and why

* `phase_g_keystone_bootstrap`, `mic3_unchanged_proofs`, `diagnostics_parse` and
  `mic3_cli_emit` run in this tier with the test profile (debug assertions and overflow
  checks on) and in the self-host job with `--release`. These are two different compilers
  under test, so both runs stay.
  Of `mic3_unchanged_proofs`, the byte baseline runs in the self-host job only. The compare of
  the MLIR text from the decoded bytes runs in both; the file
  `examples/mindc_mind/main.mind` is compared in the self-host job only.
* `cross_substrate_identity` and `mindfuzz_cross_substrate` run in this tier and in the job
  `cross_substrate_identity`. That job runs them on x86 and on ARM and keeps the receipts and
  the digest that the cross-runner compare needs, so both runs stay.

One run went away: `build_test` ran every harness with `cross-module-imports` and again with
`std-surface,cross-module-imports`. `Cargo.toml` includes `std-surface` in
`cross-module-imports`, so cargo ran the same files again. Measured in the logs of three
green runs on four systems: all units `Fresh`, no compiler call, and the same 501 executable
paths, each with the same hash of its inputs. `scripts/ci_parts.py` compares the feature
sets after the graph of `Cargo.toml`: it is red when a set has no run, when a set has two,
and when `Cargo.toml` no longer makes the two sets equal.

---

## 8. Measurements behind single lines of the script

**Every harness kind in the failure triage.** The `sed` used to match one shape:
`` error: test failed, to rerun pass `--test <name>` ``. Cargo prints `--lib` for `src/lib.rs`
unit tests, `--doc` for doctests, `--bin <n>` for a binary's tests and `--bench <n>` for a
bench target, and none of those produced an entry. `unexpected` is built only from this
list, so a failing lib unit test, doctest or bin test was attributed to NOTHING and the
tier printed `ok[...]`. Measured on a synthetic tier log carrying a lib harness with
`3 failed`: `failed=3` printed, `0 failing` printed, exit 0.

**A crash is never tolerated.** Environmental tolerance exists for a real reason:
`g2_differential_mlir` dlopens a gitignored, possibly stale in-tree `.so`, so it can fail
LOCALLY for reasons that say nothing about the code. That reason covers a MISSING or STALE
oracle. It does not cover the compiler DYING on a fixture. Measured 2026-08-29: with g2
failing, a replay still printed `ALL TIERS OK / GATE EXIT=0`, because the tolerated check
`continue`s before `unexpected` is built. The harness had just been fixed to DETECT a crash
(`MIND_CRASH`); that tolerated check is what stopped the detection from ever GATING anything.
The per-fixture marker is `MIND_CRASH <path>.mind  [reason]`. The SUMMARY line also carries
the token (`... / 0 MIND_CRASH / ...`), and the looser `MIND_CRASH [^0]` matched the `/`
after it, so every run that printed a summary was reported as a crash, a pure divergence
with `0 MIND_CRASH` included: right exit code, wrong cause.

**Tolerance only on the target's own `ran=0`.** This was once written the other way round:
tolerance applied by DEFAULT and was withdrawn for one named bad outcome (a crash). That is
a denylist, and it fails open on every outcome nobody thought to name. The one that mattered
is a byte-DIVERGENCE between the pure-MIND and Rust compilers: it prints no crash marker, so
`g2_differential_mlir` could report 99 diverging fixtures while the tier printed `ok[exec]`
and exited 0. The differential gate, whose purpose is catching that disagreement, could not
fail the build it gates.

**A known gap is a row, not a tolerance.** The front end written in MIND has no text for a
constant list at the top of a file: it writes `const.i64 0`. `mindc --emit-ir` writes a list of
`i64` as `const.array`, and no line for a list of `f64`. It is a gap of these texts only: a
program with such a list builds and gives the right values. The gap is older than its rows: the
front end of 0.10.8 gives the same text for all 12 files, which came into the corpus later.
`tests/fixtures/g2_known_gaps.tsv` has one row for each, with the digest of the source and of both
texts. `g2_differential_mlir` is red for a 13th file, and for one of the 12 that agrees, is gone or
differs in another way. Its SUMMARY line counts them apart, as `KNOWN_GAP`. The list is empty when
both texts have the constant list.

**The aggregate `failed` count is asserted.** It was printed on the summary line and compared
to nothing, so a tier could print `failed=3` and `ok[...]` in the same breath. It is asserted
apart from the triage because the two rest on DIFFERENT evidence: the triage greps one cargo
message whose wording cargo owns, the count is the harness's own report. A cargo that
reworded or dropped the rerun hint would take the triage with it; the count survives.

**Cargo's exit status is asserted.** It was used once, in an echo inside the failure branch,
so cargo could report failure while the gate reported success. The status is recorded in the
log, so a replay is judged on the same evidence as the run. Before that, `--from-log` read
`n/a` and answered a weaker question than the live gate. A log written before the marker
existed reports `unknown`: that leg is then UNAVAILABLE, not assumed to be 0.

**A build error is told apart from an erased file.** Hit for real while building this gate:
an in-flight test file calling a non-existent `TempDir::join` failed the whole build with
`harnesses=0`.
