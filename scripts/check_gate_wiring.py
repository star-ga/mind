#!/usr/bin/env python3
"""Wiring lint: a whole-tree gate's CI trigger must cover every path it scans.

scripts/check_no_ai_attribution.sh and scripts/check_json_not_evidence.sh both
`git grep` the ENTIRE tracked tree -- their verdict does not depend on which
files a push changed. A `paths:` filter on the workflow that runs them is
therefore a category error: it cannot make the verdict more correct, it can only
suppress the run. That is exactly what had happened -- the trigger listed
'**.md' while the attribution gate scans .md/.rs/.py/.mind/.sh/.toml/.rst/.txt,
so a named-model attribution landing in any source file never started the
workflow, and the json-not-evidence gate (which scans ONLY *.mind) could never
fire on the file class capable of breaking it.

This lint fails if that drift is reintroduced. It checks six things:
  1. every gate STEP the workflow must run is present, as code and not as prose,
     inside the job the release manifest names;
  2. no push/pull_request paths filter excludes any path class they scan;
  3. every row of .github/required-ci-jobs.tsv resolves to a real job, with a
     matching check-run name prefix and a non-empty step list, in the workflow
     it names, which takes a dispatch -- and each workflow carrying release gates
     HAS a row, so a release cannot be cut from a commit where they never ran;
  4. the tracked hooks directory runs them too (local defence-in-depth);
  5. that directory carries every hook a maintainer needs, because
     core.hooksPath selects ONE directory and silently drops the rest;
  6. the tracked harness surface (.py/.sh) stays at or below its recorded
     ceiling, so "one more small script" per wave has to be decided rather
     than merely accumulate.

Check 3 is the reason this file grew a manifest reader. docs-claims.yml owns the
gates that keep a named-model credit out of a PUBLIC repo -- in file contents AND
in commit messages, which no later commit can correct -- yet it had no row in the
release manifest, which mirrored ci.yml alone. verify_ci_green.py therefore only
asked whether docs-claims was RED for the released commit, and a workflow that
never ran is not red. Deleting the commit-message step, or the whole workflow,
weakened the release contract with every gate still green.

Dependency-free (no PyYAML): the `on:` block is parsed by indentation, and the
scan scope is read out of the scripts themselves so the two can never disagree
silently. Fails closed -- an unparseable input is an error, not a pass.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The repo tracks no Python build products and .gitignore has no __pycache__
# rule; importing a sibling module would create one on every local run.
sys.dont_write_bytecode = True

from check_gate_wiring_preflight import check_ci_pipe_readers, check_preflight_feature_parity  # noqa: E402
from check_gate_wiring_release import check_release_limits  # noqa: E402
from workflow_scan import (  # noqa: E402
    blocks,
    job_display_name,
    name_prefix,
    workflow_jobs,
)

WORKFLOW_DIR = ".github/workflows"
GATE_WORKFLOW = "docs-claims.yml"
GATE_JOB = "docs-claims"
WORKFLOW = f"{WORKFLOW_DIR}/{GATE_WORKFLOW}"
MANIFEST = ".github/required-ci-jobs.tsv"
# An unqualified manifest row means this workflow (see the manifest header).
DEFAULT_WORKFLOW = "ci.yml"
HOOK = ".githooks/pre-commit"
GATES = (
    "scripts/check_no_ai_attribution.sh",
    "scripts/check_json_not_evidence.sh",
)
# Events whose trigger must cover the whole tree. workflow_dispatch is manual.
GATED_EVENTS = ("push", "pull_request")
RELEASE_WORKFLOW = "release.yml"  # the reader of the manifest, started for a tag: it needs no row of its own and no pull request

# --------------------------------------------------------------------------
# HARNESS SURFACE RATCHET
#
# This repository's product surface is MIND and Rust; every tracked .py/.sh is
# HARNESS -- a CI gate, a driver, or a mutation proof for one. Harness is
# legitimate and load-bearing, and it is also the one file class that grows
# without anybody deciding to grow it: each wave that closes a finding tends to
# add "one more small script", and the total is visible only to whoever thinks
# to count it. A prose baseline recorded in a note is not a baseline -- nothing
# reads it, and the next wave inherits a number it never sees.
#
# So the baseline lives here as an executable CEILING. Raising it is a
# deliberate edit to this line, in the same commit as the files that need the
# room, with the reason in the commit message; that is exactly the friction a
# ratchet is for. Folding a self-test into the gate it proves (the accepted
# pattern: `<gate>.py --self-test`) LOWERS the count, and lowering the ceiling
# to match is what makes the ratchet bite the next time.
# 247 -> 260: these rows moved unchanged to docs/gates/harness-ceiling-history.md (file size limit).
# The signing publication also adds pqc_hybrid_cli_ci.sh, the required three-OS
# gate for actual-CLI signing controls. It pins the exact test names, requires
# each to pass once, and requires the final tally, so cfg-out tests cannot report
# a false zero-pass success. It gates the shipped binary separately from the
# library gate. Both tracked controls are retained in the ratchet.
# 263 -> 285: compiler-delivery integration census, 42cadc3c -> b4ab203d.
# +12 independently wired gates in examples/mindc_mind: intrinsic_id_table_lint,
# self_host_bounded_profile_smoke, and self_host_native_{alloc_bounded,cf,
# div_trap,f64_intrinsics,f64_lit,main_args,misc_census,process,shadow_scope,sys}_smoke.
# Their CI runners are checked by SMOKE_WIRING.tsv; no new gate is exempted.
# +5 imported helpers: _cf_{corpus,giant,oracle}, _shadow_scope_lang, _w8_native.
# These retain the independent model/capacity/oracle and shared-driver boundaries.
# +1 allocator-byte regeneration utility: testdata/native_alloc_bounded/rt/gen_mind.py.
# +5 std_process_wait acceptance files: _harness.py, accept.py, cases_spawn.py,
# cases_status.py, run_cases.sh. They preserve the process-isolated native fault
# checks and module-size split; the runner is manual, not a claim of CI execution.
# -1 obsolete tools/cargo-deny-sanitize.sh. Total: 263 + 23 - 1 = 285.
# Keep counting ALL tracked .py/.sh, including helpers/tools/manual drivers; do
# not hide this growth by changing the pathspec or classifying files out of it.
# 285 -> 287 adds native_dynamic_writer_check.py and
# native_cabi_registry_smoke.py. These standalone diagnostics require explicit
# compiler/native/oracle artifacts. Their production integration and CI runner
# dependencies remain open and are recorded in SMOKE_WIRING.
# 287 -> 288 adds self_host_source_note_smoke.py: native PT_NOTE bounds/identity
# refusals and exact HOME-lowered string bytes/source digest, wired in ci.yml.
# 288 -> 289 adds the standalone native_dynamic_layout_check.py transport.
# Its explicit native/MLIR prerequisites and manual execution remain visible.
# 289 -> 290 adds self_host_native_io_smoke.py, explicitly classified manual
# pending source-bound bounded compiler construction in CI. No other allowance.
# 290 -> 291 adds native_c_call_plan_check.py: a frozen scalar ABI metadata
# gate with explicit source-bound native and MLIR compiler prerequisites.
# 291 -> 292 adds native_c_call_emit_check.py, the frozen ABI execution and
# source-mutation gate for a standalone candidate MIND call emitter.
# 292 -> 294 adds native_dynamic_allocator_check.py and its diagnostic byte
# generator testdata/native_dynamic_allocator/gen_mind.py. One manual gate;
# the generator is development tooling, not a second runtime or admission path.
# 294 -> 295 adds native_dynamic_image_check.py, the separately reviewed
# checked-layout writer gate. Original writer/planner gates are retained.
# 295 -> 297 adds native_libc_startup_check.py and its development byte
# generator testdata/native_libc_startup/gen_mind.py. Explicit manual gate
# prerequisites remain; no production admission or CI success is implied.
# 297 -> 298 adds the frozen string, binding and decoder-bounds gate.
# 298 -> 299 adds string_borrowed_check.py with explicit MIND-body parity,
# source mutations and a separately documented C sanitizer reference.
# 299 -> 300 adds the reviewed source-to-libc declaration binding gate.
# 300 -> 302 adds the captured source-bundle helper and its explicit
# orchestration/native/CPU gate. No additional product runtime or admission.
# 302 -> 303 adds native_libc_io_check.py: standalone fixed libc I/O recipe,
# native/MLIR byte parity, actual TLS errno/file effects and source mutations.
# 303 -> 304 adds self_host_native_emission_context_smoke.py: a manual
# source-lowering/context and source-image candidate gate with explicit current
# compiler prerequisites. Retained failures and independent review obligations
# remain visible; counting the harness does not claim CI execution or admission.
# 304 -> 305 adds native_stream_io_check.py: exact-source stream image runtime
# transport. The manually invoked gate retains original and versioned catalogues;
# it does not qualify the production CLI or a consumer compiler pin.
# The SHA lifetime fixture assembler adds one tracked shell transport. The
# source adapter adds one runner and three enumeration helpers: original
# framing/mutations, independent source notes, and additive hash refusals.
# The variadic planner adds its capture wrapper and sealed run.sh transport.
# All plan assertions remain MIND; these scripts add no source admission.
# 312 -> 313 adds native_lane_value_shapes_smoke.py (from 264c097f): the 25-case
# native-lane-v1 value-shape gate, each case built natively through `mindc` with
# the reseeded bounded seed (it carries the nblane01 mark) and with MLIR, checked
# against independently computed values. CI-wired in the reseed change.
# 313 -> 315 adds native_c_variadic_emit_check.py and its captured run.sh:
# capture/identity and build/run transport only; executable assertions are MIND.
# 316 -> 318 counts exactly two extractions and nothing else: this file's
# preflight-parity module, and the mindfuzz twin-emitter helper. Both are
# tracked .py files and both are counted. The ceiling stays an exact
# inventory with no spare allowance.
# 318 -> 320 counts the two H2b guards declared for the integrator by the C2
# free-contract stack: examples/mindc_mind/h2b_fmt_identity_check.py and
# h2b_exclusion_controls_check.py (format-identity walk and exclusion controls).
# 320 -> 321 takes scripts/open_error_regression.sh from main (#290): the
# build/transport for tests/open_error_kat.mind; executable assertions are MIND.
# 321 -> 322 takes examples/mindc_mind/native_lane_op_differential_smoke.py
# (lane-op differential corpus gate with --self-test contracts).
# 322 -> 323 takes scripts/sha256_memory_regression.sh from #289 (seed batch):
# the frozen-byte transport for the native SHA-256 memory/fault KATs
# (tests/sha256_*_kat.mind); executable assertions are MIND.
# 323 -> 324 takes .github/scripts/pr_review.py from main (#305): the PR review
# and public-leak checker.
# 324 -> 326 counts exactly two extractions: tests/_x509_vectors_modes.py and
# tests/_tls13_client_modes.py, the mode bodies of the x509 vector driver and
# the tls handshake driver. Folding the joined harnesses into those drivers put
# them at 1283 and 970 lines, over the 800-line module_size_ratchet ceiling;
# the bodies moved unchanged and still run only through their drivers.
# 326 -> 327 adds scripts/preflight_bench_pairs.sh, the pair leg of the preflight
# bench check (220 lines; inside scripts/preflight.sh, now 718 lines, it would
# end near 940 lines, over the 800-line ceiling). Its pair rules are proven by
# tools/bench_pairs.py --self-test, not by a file of their own.
# 327 -> 328 adds tools/bench_pairs.py, the pair verdict and its --self-test
# (inside tools/bench_gate.py, now 762 lines, it would pass 1000 lines). Its
# former test file is folded in and gone, and the self-test now runs in
# ci.yml sdlc_integrity, where before it ran in no workflow.
# 328 -> 329 adds examples/mindc_mind/_native_rows.py (first _exec_retry.py), the busy-exec (ETXTBSY) retry
# of self_host_native_shadow_scope_smoke.py and its three controls (inside that
# gate, now 738 lines, it would end near 840 lines, over the 800-line ceiling).
# The controls run inside the gate on every run, not in a file of their own.
# 329 -> 331 counts exactly two tracked files split out of
# examples/mindc_mind/_selfhost_sources.py. The tree holds these counts:
# _selfhost_identity.py is 809 lines (the identity tool, its partitions and the compiler-only mode dispatch; its
# self-tests are in _selfhost_identity_selftest.py).
# _selfhost_string_rows.py is 736 lines (the string-rows runner).
# _selfhost_sources.py is 843 lines (capture, the compile helpers, the one stdin start helper and the core limit of an image run; 327 at e52217f4).
# native_lane_value_shapes_smoke.py is 765 lines (800 at e52217f4; 690 after the headroom move below, 692 after the string rung 1 merge and the --shard flag).
# The bodies run only through that smoke.
# 331 -> 332 adds examples/mindc_mind/_selfhost_alloc_rows.py, the rows of the allocator-class
# smoke (its generated default-profile programs and its planted changes), moved unchanged out of the
# .so resolver module _selfhost_so.py (795 -> 465 lines): harness rows live in a module named for them.
# 332 -> 333 adds examples/mindc_mind/_process_starts.py, the static start rule: process starts in tracked
# Python files (also through another module, a star import, a namespace or an import by name) and in tracked
# shell files, with the table of starts that feed no compiler. _selfhost_sources.py keeps the run-time helper
# start_child that the rule protects.
# 333 -> 334 adds tests/_gate_floor_cases.py, the flip-gate leg case and the declared-VERDICTS case of the
# count contract, moved unchanged out of tests/gate_assert_count_contract_test.py (816 -> 747 lines; the
# 800-line ceiling): the contract test runs both with its own check and still reports 94 verdicts.
# 334 -> 335 adds examples/formal_verification/run_all.sh, the build-and-run driver of the seven bounded
# example programs in that directory (manual, not CI-wired): every check is in the MIND programs.
# 335 -> 336 adds examples/mindc_mind/_cf_harness.py, the low-level helpers of
# self_host_native_cf_smoke.py (stdin image, frozen-seed derivations, native/MLIR runners,
# exec retry, verdict counter, fixture header) moved unchanged out of that gate (800 -> 630
# lines, the 800-line ceiling); the sections and rows stay in the gate.
# 336 -> 337 adds examples/mindc_mind/_selfhost_identity_selftest.py, the planted self-tests of the identity
# partitions, moved out of _selfhost_identity.py (800 -> 657 lines). The merged selftest now plants
# one break per group-kernel reason guard.
# 337 -> 338 adds examples/mindc_mind/lang_conformance_gate.py, the language conformance gate: the corpus of
# tests/lang_conformance against the verdicts the specification demands, its known-gap list as a ratchet, the
# generated status table and its freshness check, and the planted self-test, all in one file.
# 338 -> 339 adds examples/mindc_mind/lang_conformance_cd_gate.py, the check-driver column of the language
# conformance corpus: the pure-MIND check driver on every row, its own known-gap list as a ratchet, its generated
# status table and the planted self-test. A new file: the corpus gate is at its line ceiling.
# 339 -> 341 adds examples/mindc_mind/native_canary_gate.py, the cross-substrate fixtures built by the native
# backend (image identity over clean builds, output identity over 16 runs, output equal to the committed
# reference, the refused-set and source-note ratchets), and examples/mindc_mind/_native_canary_selftest.py, its
# planted self-test, split out so that neither file is near the 800-line ceiling.
# 341 -> 343 counts exactly two extractions for headroom, no behaviour change: examples/mindc_mind/_value_shape_data.py
# (the exit rows and the AVX2 bank byte tables of native_lane_value_shapes_smoke.py, 800 -> 690 lines) and
# examples/mindc_mind/_w8_group_rows.py (the group-sum rows of _w8_native.py, 781 -> 612 lines; it re-exports them).
# 2026-12-05, 343 -> 344: scripts/check_claims_rules.py, the part of check_claims.py (800 -> 791 lines) with the
# Ed25519 phrases, the wrapped-phrase matcher, the code-surface, fixed-PASS-print and RFC 0017 label rules; a debt
# that a later release removes. The planted cases of suite 6 (tests/check_claims_gate_tests.py,
# 787 -> 774 lines) now live in tests/check_claims_plants.toml, a data file outside this pathspec: 344 stays.
# +8, 345 -> 353 on the join (2026-12-05, the harness close-out; a later release removes it): six parts of three gates over 400 lines, moved unchanged
# (five examples/mindc_mind/_lang_conformance_*.py, _native_canary_table.py), and scripts/check_gate_wiring_release.py, scripts/test_release_limits.py.
# history-lines: examples/mindc_mind/_selfhost_identity.py=809 examples/mindc_mind/_selfhost_string_rows.py=736 examples/mindc_mind/_selfhost_sources.py=843 examples/mindc_mind/native_lane_value_shapes_smoke.py=765
HARNESS_CEILING = 370  # Exact inventory, no spare; the check compares with `==`. 30 December 2026, 369 -> 370: scripts/arch_release_rules.py, a part of scripts/arch_gate.sh (401 -> 398 lines, with 14 more planted cases) with the third look and the two rules of release 0.10.9 on depth and purity. 30 December 2026, 367 -> 369: examples/mindc_mind/testdata/side_by_side/compose.py and run.sh, the check of one program against its MLIR build. 2026-12-26, 364 -> 367: scripts/landing_rules.py (Rust lines, job `ready`), scripts/landing_ready.py (its part on the other workflows of the commit; in one file they would end near 470 lines, over the 400-line rule) and scripts/release_rules.py (release gates before the landing, one build), each with its self-test. 2026-12-05, 344 -> 345: scripts/test_identity_exact.py (the identity gate); a debt that a later release removes. 2026-12-08, 353 -> 354: examples/mindc_mind/_mindfuzz_strlit.py (the String-literal leg of mindfuzz_self_host); a debt that a later release removes. 2026-12-11, 354 -> 355: scripts/gate_split_wiring.py, the split-gate rules of R-GATE-BUDGET, moved out of scripts/gate_runner_wiring_lint.py (stays at 699 lines or fewer); a debt that a later release removes. 2026-12-23, 355 -> 356: scripts/ci_parts.py, the parts of the long ci.yml jobs and the shards of the exec tier with their self-test (in scripts/gate_split_wiring.py they would end near 590 lines, over the 400-line rule); glue of the CI, its replacement in MIND is mind-ci (mindgate). 2026-12-23, 356 -> 357: scripts/ci_prior_run.py, the proof that a commit on main has a green run of the same tree, with its self-test (scripts/ci_parts.py would end over 400 lines); glue of the CI, its replacement in MIND is mind-ci (mindgate). 357 -> 359: scripts/check_no_binaries.py (the tree holds source only, self-test inside) and scripts/native_code.py, its one rule for a compiled file or an archive. 359 -> 360: scripts/check_version_alignment.py, the version check across the repositories, its self-test inside. 360 -> 362: scripts/semantic_profile.py, the list construct x target x profile in docs/ with its freshness check and its self-test, and scripts/semantic_profile_sources.py, its readers (one file would end near 800 lines, over the 400-line rule); both import the parsers of the test tables; glue of the CI, their replacement is a tool in MIND, when tools/front reads the test tables. 2026-12-23, 362 -> 364: scripts/check_workflow_hardening.py (action pins, pull-request secret scope, release inputs; its mutation proof is its own --self-test) and scripts/test_verify_ci_green.py, the canned-API self-test of the release gate.
# Read as a git PATHSPEC against the index: the tree on disk carries untracked
# scratch files whose count is nobody's contract, and a working-tree glob would
# make this gate's verdict depend on what happens to be lying around.
HARNESS_PATHSPEC = ("*.py", "*.sh")


def tracked_harness_files(root: Path) -> list[str]:
    """Every TRACKED .py/.sh path, newline-split off `git ls-files`."""
    out = subprocess.run(
        ["git", "ls-files", "--", *HARNESS_PATHSPEC],
        capture_output=True, text=True, cwd=root, check=True,
    ).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def check_harness_ratchet(root: Path, failures: list[str]) -> None:
    """The harness file count must not exceed the recorded ceiling."""
    files = tracked_harness_files(root)
    n = len(files)
    if n == 0:
        # An empty result is a broken pathspec, not a repository with no
        # harness -- and `0 <= ceiling` is the shape of a vacuous pass.
        failures.append(
            "harness ratchet: `git ls-files` matched no .py/.sh at all. That is "
            "a broken pathspec, not a clean tree; a count of zero can never "
            "breach a ceiling, so this check must fail closed on it."
        )
        return
    if n != HARNESS_CEILING:
        failures.append(f"harness ratchet: {n} tracked .py/.sh files " + (
            f"exceeds the recorded ceiling of {HARNESS_CEILING} by {n - HARNESS_CEILING}. A gate's mutation proof belongs "
            "INSIDE the gate it proves (`python3 <gate>.py --self-test`), not in a new file. Fold it, or raise HARNESS_CEILING "
            "in scripts/check_gate_wiring.py in the same commit and say in the message what the new files buy."
            if n > HARNESS_CEILING else f"is below the recorded ceiling of {HARNESS_CEILING}: lower it to {n} in the same commit."))
        return
    print(f"[PASS] harness ratchet: {n} tracked .py/.sh == ceiling {HARNESS_CEILING}")


# The history paragraph names these four files. A checkout that lacks one fails
# closed: skipping would let a scratch copy of this script stay green.
_HISTORY_FILES = (
    "examples/mindc_mind/_selfhost_identity.py",
    "examples/mindc_mind/_selfhost_string_rows.py",
    "examples/mindc_mind/_selfhost_sources.py",
    "examples/mindc_mind/native_lane_value_shapes_smoke.py",
)
_HISTORY_LINE = re.compile(r"^# history-lines: (.+)$", re.M)
_HISTORY_ITEM = re.compile(r"(\S+)=(\d+)")
_HISTORY_BASELINES = (
    ("examples/mindc_mind/_selfhost_sources.py", 327),
    ("examples/mindc_mind/native_lane_value_shapes_smoke.py", 800),
)


def check_harness_history_lines(root: Path, failures: list[str]) -> None:
    """The history text states the line counts it can be checked against.

    The machine row `# history-lines: path=N ...` must match `wc -l` of each
    path, and the prose must say `<basename> is N lines`. The baselines
    `327 at e52217f4` and `800 at e52217f4` are checked with `git show`. A
    checkout without that commit (a shallow or one-commit copy) fails, as does a
    missing file or a missing machine row: a check that is skipped can not fail.
    """
    missing = [rel for rel in _HISTORY_FILES if not (root / rel).is_file()]
    if missing:
        failures.append("harness history: missing " + ", ".join(missing))
        return
    text = Path(__file__).read_text(encoding="utf-8")
    found = _HISTORY_LINE.search(text)
    if not found:
        failures.append("harness history: missing `# history-lines:` row")
        return
    items: list[tuple[str, int]] = []
    for piece in found.group(1).split():
        matched = _HISTORY_ITEM.fullmatch(piece)
        if not matched:
            failures.append(f"harness history: bad history-lines item {piece!r}")
            return
        items.append((matched.group(1), int(matched.group(2))))
    if {rel for rel, _ in items} != set(_HISTORY_FILES):
        failures.append("harness history: the row must name exactly the four split files")
    for rel, n in items:
        got = (root / rel).read_bytes().count(b"\n")
        if got != n:
            failures.append(f"harness history: {rel} is {got} lines, the history row says {n}")
        if f"{Path(rel).name} is {n} lines" not in text:
            failures.append(f"harness history: the prose does not say {Path(rel).name} is {n} lines")
    if "327 at e52217f4" not in text or "800 at e52217f4" not in text:
        failures.append("harness history: the prose must state 327 at e52217f4 and 800 at e52217f4")
    for rel, n in _HISTORY_BASELINES:
        shown = subprocess.run(["git", "show", f"e52217f4:{rel}"], cwd=root, capture_output=True)
        if shown.returncode != 0:
            failures.append(f"harness history: e52217f4:{rel} is not in this checkout; fetch the full history")
            continue
        got = shown.stdout.count(b"\n")
        if got != n:
            failures.append(f"harness history: e52217f4:{rel} is {got} lines, the prose says {n}")


# (workflow file, job id) -> scripts that job MUST invoke as a step.
# Checked against the job body with comment lines removed: a workflow that
# merely mentions a gate in prose is not a workflow that runs it, and that is
# precisely how a deleted step would otherwise keep passing a substring test.
REQUIRED_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    (GATE_WORKFLOW, GATE_JOB): (
        "scripts/check_gate_wiring.py",
        "scripts/test_gate_wiring.py",
        "scripts/check_claims.py",
        # The mutation proofs for check_claims.py's three derived comparisons
        # (cost, printed counts, and the floor ratchet), in one file with one
        # step. The gate above only reports that the docs currently agree with
        # the tree; these prove the comparisons BITE. A silently deleted mutation
        # proof leaves a check that can stop comparing and still ride green.
        "tests/check_claims_gate_tests.py",
        "scripts/check_no_ai_attribution.sh",
        "scripts/check_json_not_evidence.sh",
        # The commit-message gate. A file can be corrected by the next commit;
        # a message cannot be corrected without rewriting every descendant, so
        # its step is the one whose deletion costs the most and shows the least.
        "scripts/check_commit_messages.sh",
        "scripts/check_release_gating.py", "scripts/landing_rules.py self-test\n", "scripts/landing_rules.py rust-lines\n", "scripts/release_rules.py self-test\n", "scripts/check_workflow_hardening.py", "scripts/check_no_binaries.py --tree", "scripts/check_no_binaries.py --self-test", "scripts/check_version_alignment.py --self-test\n", "scripts/check_version_alignment.py --local\n", "scripts/semantic_profile.py --check\n", "scripts/semantic_profile.py --self-test\n",
    ), ("ci.yml", "arch_mind"): ("scripts/arch_gate.sh",), ("ci.yml", "ready"): ("scripts/landing_rules.py ready\n",), (RELEASE_WORKFLOW, "gate"): ("scripts/check_version_alignment.py\n",),  # "\n": the line ends there, so no --local
    ("map-sdk.yml", "map_sdk"): ("npm run typecheck", "check_package.mjs --self-test", "check_package.mjs --check"), ("cargo-deny.yml", "deny"): ("cargo deny --all-features --locked check",),
}

# core.hooksPath points at exactly ONE directory, and git reports nothing when a
# hook is simply absent -- so a hooks directory missing an entry looks identical
# to one that ran clean. Every hook the documented install promises must exist
# here, and each must reach the script that holds the rules.
REQUIRED_HOOKS: dict[str, tuple[str, ...]] = {
    ".githooks/pre-commit": GATES + ("scripts/anatomy-hook.sh", "-B scripts/check_no_binaries.py"),
    ".githooks/commit-msg": ("scripts/commit-msg-hook.sh",),
    ".githooks/post-commit": ("hooks.local",),
    ".githooks/post-merge": ("hooks.local",),
}


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=True,
    )
    return Path(out.stdout.strip())


def scanned_globs(script: Path) -> list[str]:
    """Extension globs the script passes to `git grep` as a pathspec.

    Read off the real `git grep` command line, not the whole file: these scripts
    carry prose comments containing apostrophes ("json's", "grep's") that would
    desynchronise naive quote pairing. Comment lines are dropped first, then
    line continuations are joined so a multi-line pathspec is seen whole.
    Exclusions are git pathspec magic (':!...') and never match the '*.ext'
    shape, so only positive entries are returned.
    """
    code = [
        ln for ln in script.read_text(encoding="utf-8").splitlines()
        if not ln.lstrip().startswith("#")
    ]
    logical = "\n".join(code).replace("\\\n", " ")
    # A gate may hold its pathspec in a `PATHSPEC=( ... )` array so that the
    # `git ls-files` corpus-floor count and the `git grep` scan read the SAME
    # list (one source, no drift). Flatten any such array onto one synthetic
    # `git grep` line so this parser keeps seeing the real scan scope; without
    # it the array form reads as "no scope" and fails this lint closed.
    for body in re.findall(r"PATHSPEC=\((.*?)\)", logical, re.DOTALL):
        logical += "\ngit grep " + " ".join(body.split())
    globs: set[str] = set()
    for line in logical.splitlines():
        if "git grep" not in line:
            continue
        for tok in re.findall(r"'([^']*)'", line):
            if re.fullmatch(r"\*\.[A-Za-z0-9]+", tok):
                globs.add(tok)
    return sorted(globs)


def parse_on_block(workflow_text: str) -> dict[str, dict[str, list[str]]]:
    """Return {event: {'paths': [...], 'paths-ignore': [...]}} from the `on:` block."""
    lines = workflow_text.splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(r"^on:\s*$", ln)), None)
    if start is None:
        sys.exit("check_gate_wiring: FAIL - no top-level `on:` block in a workflow with a required step")

    end = len(lines)
    for i in range(start + 1, len(lines)):
        ln = lines[i]
        if ln.strip() and not ln.startswith((" ", "\t")) and not ln.lstrip().startswith("#"):
            end = i
            break
    block = lines[start + 1:end]

    events: dict[str, dict[str, list[str]]] = {}
    event = None
    key = None
    for ln in block:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip())
        stripped = ln.strip()
        if indent == 2 and stripped.endswith(":"):
            event = stripped[:-1]
            events.setdefault(event, {})
            key = None
        elif indent == 4 and event and stripped.rstrip(":") in ("paths", "paths-ignore"):
            key = stripped.rstrip(":")
            events[event].setdefault(key, [])
        elif indent == 4 and event:
            key = None  # some other sub-key, e.g. `branches:`
        elif indent >= 6 and stripped.startswith("- ") and event and key:
            events[event][key].append(stripped[2:].strip().strip("'\""))
    return events


def gh_glob_to_regex(pat: str) -> re.Pattern[str]:
    """GitHub Actions filter-pattern semantics: `**` spans `/`, `*` and `?` do not."""
    out, i = [], 0
    while i < len(pat):
        if pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def representatives(root: Path, glob: str) -> list[str]:
    """Real tracked files matching an extension glob, at root depth and nested."""
    ext = glob[1:]  # '*.rs' -> '.rs'
    out = subprocess.run(
        ["git", "ls-files", "--", glob],
        capture_output=True, text=True, cwd=root, check=True,
    )
    files = [f for f in out.stdout.splitlines() if "node_modules" not in f]
    if not files:
        # No tracked file of this type YET. Probe synthetically anyway, or a glob
        # the gates scan but the tree does not currently contain (e.g. *.rst)
        # would be checked vacuously and could regress unnoticed.
        return [f"probe{ext}", f"dir/probe{ext}"]
    nested = next((f for f in files if "/" in f), None)
    flat = next((f for f in files if "/" not in f), None)
    picked = [f for f in (flat, nested) if f]
    return picked or [files[0]]


def triggers(path: str, filt: dict[str, list[str]]) -> bool:
    """Would a push/PR changing exactly `path` start this workflow?"""
    if "paths" in filt:
        return any(gh_glob_to_regex(p).match(path) for p in filt["paths"])
    if "paths-ignore" in filt:
        return not any(gh_glob_to_regex(p).match(path) for p in filt["paths-ignore"])
    return True  # no filter -> always runs


def code(text: str) -> str:
    """`text` with comment lines dropped.

    Every check below asks what a workflow or a hook DOES. A YAML comment that
    names a gate is documentation, not an invocation, and a substring test that
    cannot tell them apart lets a step be deleted while a comment above it keeps
    the lint green -- the exact shape this file exists to refuse.
    """
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def steps_of(job_body: str) -> list[str]:
    """The `- ...` entries of a job's `steps:` list, as raw text blocks."""
    body = blocks(job_body, 4).get("steps", "")
    out: list[str] = []
    for line in body.splitlines():
        if line.startswith("      - "):
            out.append(line)
        elif out:
            out[-1] += "\n" + line
    return out


def parse_manifest(root: Path, failures: list[str]) -> list[tuple[str, str, str]]:
    """Rows as (workflow file, job id, check-run name prefix).

    An unqualified job id means DEFAULT_WORKFLOW, so rows written before the
    qualifier existed keep their meaning byte-for-byte.
    """
    path = root / MANIFEST
    if not path.is_file():
        failures.append(f"missing {MANIFEST} - the release-required set is unreadable")
        return []
    rows: list[tuple[str, str, str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            failures.append(f"{MANIFEST}:{lineno}: expected '<job id>TAB<name prefix>', got {raw!r}")
            continue
        jid, prefix = parts[0].strip(), parts[1]
        workflow, sep, tail = jid.partition(":")
        if not sep:
            workflow, tail = DEFAULT_WORKFLOW, jid
        rows.append((workflow, tail, prefix))
    if not rows:
        failures.append(f"{MANIFEST} declares no required jobs - the release gate would be vacuous")
    return rows


def check_manifest(root: Path, failures: list[str]) -> None:
    """Every required row must resolve to a real, non-empty job."""
    rows = parse_manifest(root, failures)

    # The whole point of the finding: a job that carries a required gate must
    # itself be in the release-required set. Without a row, a release is verified
    # only against "the job is not RED", which a job that never ran satisfies.
    have = {(wf, jid) for wf, jid, _ in rows}
    failures.extend(
        f"{MANIFEST} has no row for {wf} job {jid!r} - its gates sit OUTSIDE the release-"
        "required set, so a release can be cut from a commit where they never ran"
        for wf, jid in REQUIRED_STEPS if rows and (wf, jid) not in have and wf != RELEASE_WORKFLOW
    )

    for workflow, jid, prefix in rows:
        wf_path = root / WORKFLOW_DIR / workflow
        if not wf_path.is_file():
            failures.append(f"{MANIFEST} names workflow {workflow!r}, which does not exist")
            continue
        jobs = workflow_jobs(wf_path)
        if jid not in jobs:
            failures.append(
                f"{MANIFEST} requires job {jid!r} of {workflow}, which has no such job "
                f"(it declares {sorted(jobs) or '(none)'}) - the release verifier would "
                "look for a check-run that is never produced"
            )
            continue
        body = jobs[jid]
        declared = name_prefix(job_display_name(body) or jid)
        if declared != prefix:
            failures.append(
                f"{workflow} job {jid!r}: manifest prefix {prefix!r} != workflow name "
                f"prefix {declared!r}"
            )
        called = re.search(r"^    uses: \./\.github/workflows/([\w.-]+\.yml)$", body, re.M)  # a reusable call runs the jobs of that file
        ran = workflow_jobs(root / WORKFLOW_DIR / called[1]).values() if called and (root / WORKFLOW_DIR / called[1]).is_file() else [body]
        if not ran or not all(steps_of(b) for b in ran):
            failures.append(f"{workflow} job {jid!r} declares no steps - a required gate that runs nothing is a green check-run asserting nothing")


def check_required_steps(root: Path, failures: list[str]) -> None:
    """Each named gate must be invoked by a step of its job, as code, on both events."""
    for (workflow, jid), scripts in REQUIRED_STEPS.items():
        wf_path = root / WORKFLOW_DIR / workflow
        if not wf_path.is_file():
            failures.append(f"missing {WORKFLOW_DIR}/{workflow}")
            continue
        events = parse_on_block(wf_path.read_text(encoding="utf-8"))
        failures.extend(f"{workflow}: `on.{event}` is absent - the gate cannot run for it"
                        for event in (*GATED_EVENTS, "workflow_dispatch") if event not in events and (workflow != RELEASE_WORKFLOW or event == "push"))  # a commit that missed its push run gets a dispatch run
        jobs = workflow_jobs(wf_path)
        if jid not in jobs:
            failures.append(f"{workflow} has no job {jid!r} to carry its gate steps")
            continue
        bodies = [code(s) for s in steps_of(jobs[jid])]
        for script in scripts:
            if not any(script in s + "\n" for s in bodies):
                failures.append(
                    f"{workflow} job {jid!r} no longer runs {script.strip()} in any step "
                    "(a comment naming it does not count)"
                )


def index_mode(root: Path, rel: str) -> str | None:
    """The file mode git has RECORDED for `rel`, or None when it is untracked."""
    out = subprocess.run(
        ["git", "ls-files", "-s", "--", rel],
        capture_output=True, text=True, cwd=root, check=True,
    ).stdout.split()
    return out[0] if out else None


def require_executable(root: Path, rel: str, failures: list[str]) -> None:
    """git execs a hook; without the executable bit it is skipped in silence.

    Asserted against the INDEX, not this disk: `core.fileMode=false` (set in
    some clones, including the one this was written in) hides a local chmod from
    git entirely, so a file can be executable here and land as 100644 for
    everyone else.
    """
    mode = index_mode(root, rel)
    if mode is not None and not mode.endswith("755"):
        failures.append(
            f"{rel} is mode {mode} in the index, not 100755 - git will not "
            f"execute it (fix: git update-index --chmod=+x {rel})"
        )


def check_hooks(root: Path, failures: list[str]) -> None:
    """One tracked hooks directory that runs everything the install promises."""
    for hook, needles in REQUIRED_HOOKS.items():
        path = root / hook
        if not path.is_file():
            failures.append(
                f"missing {hook} - `git config core.hooksPath .githooks` selects ONE "
                "directory, so a hook absent from it is silently not run"
            )
            continue
        require_executable(root, hook, failures)
        text = code(path.read_text(encoding="utf-8"))
        for needle in needles:
            if needle not in text:
                failures.append(f"{hook} does not reach {needle}")
            # The payload a hook chains, read OUT of the requirement above
            # rather than hand-listed here: a second list is the drift this
            # lint exists to catch. A wrapper invokes it through `bash`, so its
            # bit is irrelevant THERE -- but an older clone symlinks the payload
            # straight into the hooks directory (that install was documented
            # until this lint replaced it, and is still live in clones made
            # before), git resolves the symlink, and skips a target without the
            # executable bit. 100644 on a payload is a hook that looks
            # installed and runs nothing.
            elif needle.startswith("scripts/"):
                require_executable(root, needle, failures)


def main() -> int:
    root = repo_root()
    wf_path = root / WORKFLOW
    if not wf_path.is_file():
        sys.exit(f"check_gate_wiring: FAIL - missing {WORKFLOW}")
    wf_text = wf_path.read_text(encoding="utf-8")
    failures: list[str] = []

    # (1) the pinned texts first: a text that no reader below knows is named by its pin. Then each gate STEP is there, as code.
    check_release_limits(root, failures)
    if unpinned := [f for f in failures if "is not the pinned text" in f]:
        sys.exit("\n".join(["::error::gate wiring is broken:", *unpinned]))
    check_required_steps(root, failures)
    # (2) trigger coverage must be a superset of what the gates scan.
    events = parse_on_block(wf_text)
    for event in GATED_EVENTS:
        if event not in events:
            continue  # (1) has reported it
        filt = events[event]
        for gate in GATES:
            gate_path = root / gate
            if not gate_path.is_file():
                failures.append(f"missing gate script {gate}")
                continue
            globs = scanned_globs(gate_path)
            if not globs:
                failures.append(f"{gate}: could not read its scan scope (fail-closed)")
                continue
            for glob in globs:
                for rep in representatives(root, glob):
                    if not triggers(rep, filt):
                        failures.append(
                            f"on.{event} does not trigger for '{rep}' "
                            f"(scanned by {gate} via {glob}) "
                            f"-- filter={filt or '{}'}"
                        )

    # (3) preflight's cargo-test feature matrix must mirror build_test in both
    # directions; this is structural and does not execute a compiler build.
    check_preflight_feature_parity(root, failures)
    check_ci_pipe_readers(root, failures)

    # (4) every release-required row resolves to a real, non-empty job.
    check_manifest(root, failures)

    # (4) local defence-in-depth: one tracked hooks directory runs them too.
    check_hooks(root, failures)

    # (5) the harness surface may not grow past its recorded ceiling.
    check_harness_ratchet(root, failures)
    check_harness_history_lines(root, failures)
    if failures:
        print("::error::gate wiring is broken - a whole-tree gate is not reachable:")
        for f in failures:
            print(f"  - {f}")
        print("")
        print("These gates `git grep` the ENTIRE tree, so their verdict does not depend")
        print("on which files changed. A `paths:` filter on their workflow can only")
        print("suppress the run, never improve it -- remove the filter rather than")
        print("widening it, or the trigger list and the scan scope drift apart again.")
        return 1

    print("gate-wiring lint: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
