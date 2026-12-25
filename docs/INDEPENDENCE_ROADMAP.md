# MIND Rust-Independence Roadmap

> **Living source of truth for the path to a 100% Rust-independent, SOTA MIND toolchain.**
> Update status markers as phases land. Grounded in the 2026-07-04 independence audit
> (native-ELF + MLIR + gap agents) and the native-ELF self-host feasibility probe.
> **No fake wins:** every claim in this file is gated on a runnable, byte-verifiable
> artifact — not a byte-comparison that was never executed.
>
> **Historical estimates of July 2026 (2026-07-21 gap-map; not current measured completion):** B-frontend ~30% (type-checker 10 of 22 diagnostic
> rule families ported as pure-MIND decision cores; parser ~40% by construct), C-backend ~35%
> for the static x86-64 product (~15–20% for the full axis). True long poles, in order: C6
> optimizing backend (historical ~9.6× estimate vs MLIR+clang `-O3`; **unverified**: the
> driver, fixture, hardware, compiler/source hash, and timing recipe were not located in the reviewed sources — taking
> LLVM off the default path waits behind it, multi-year),
> B2 `infer_expr` + heavy constructs (quarters), the aarch64 second encoder family (months, cheaply
> de-risked now), C7 GPU. Three distinct finish lines, not to be conflated: (a) 100% Rust-independent
> static x86-64 mindc (~2–3 quarters of serial reseed-gated rungs; a July estimate that did not count
> the work with no item, see the measured state below; no new date is given here); (b) + cross-substrate (aarch64,
> +months); (c) + *fastest* (no default path needs LLVM, gated on C6, multi-year; MLIR and LLVM
> stay an option). Recent correctness-first rungs:
> param-mutation stale-slot read, non-dyadic float-literal silent-bits, carry/loop-frame 256-cap
> overflow — all silent-miscompile → loud-refusal, keystone byte-identity held.
>
> **Measured state (2026-11-26, public main `e539b176`, 27 commits after the release tag v0.10.4).** All counts are of the tree at
> that commit. Non-test lines follow the rule of `tests/non_test_rust_line_ratchet.rs`.
> - **The Rust host still runs the front end of every command that reads MIND source.** A native `mindc build` parses with the
>   Rust parser (`src/build/native_bridge.rs:619`), runs the Rust type checker
>   (the call at `src/build/native_bridge/admission.rs:226` stops the build for the three
>   unresolved-name codes and for no other code of the checker; with the feature `cross-module-imports`, each module of a project source set
>   must pass the checker with no diagnostic, `src/build/native_scope.rs:641`) and lowers with the Rust
>   lowering in its admission step
>   (`src/build/native_bridge/admission.rs:458`) before the pure-MIND compiler runs. No host command runs
>   the pure-MIND check driver (`check_driver.mind`). So no line of the Rust host can be deleted today.
> - Rust host: 347 files under `src/`, 185,012 physical lines, 150,927 non-test lines (the ratchet pins
>   `NON_TEST_RUST_LINE_MAX = 150_927`). July 2026 (`f9f68e5b`): 119 files, 80,755 physical lines.
> - Pure MIND (top-level `examples/mindc_mind/*.mind` and `std/*.mind`, drivers and fixtures included):
>   179 files, 131,414 lines (`main.mind` 67,850). July 2026: 41 files, 43,457 lines.
> - About 106,000 non-test host lines do a job that a Rust-free `mindc` needs without the MLIR route.
>   Only 677 of them (0.6 %) have a pure-MIND twin that does the full job on a compile path. Counted with
>   the MLIR route (it stays an option) and with the 8,297 lines whose need is not yet decided, it is
>   677 of 138,029 (0.5 %). For 67,047 more lines a pure-MIND part exists, but it covers a subset or
>   only a self-test calls it.
> - 32,228 of the needed lines (about 30 %) had no item of their own in this file. Items B5 to B19, C9 and D3
>   below are new and give that work, and the front-end inversion, a place here.
> - Language: 83 of 193 valid conformance rows (43.0 %) pass check, native build and run
>   ([`lang-conformance-status.md`](lang-conformance-status.md)).

## The bigger goal: SOTA, not just independent
Rust-independence is **one** pillar. The north star is a **SOTA compiler — fastest, most
innovative, AND deterministic**. Independence must never be bought by sacrificing speed:
- **Determinism + tamper-evident evidence chain = the innovative moat** no gcc/clang/rustc has.
  Bit-identical cross-substrate output with an artifact-embedded, tamper-evident evidence chain
  (opt-in CLI production signing with ML-DSA-87 + SLH-DSA-SHAKE-256s; legacy Ed25519 and the earlier
  Ed25519/ML-DSA-65 hybrid are retired, and release archives remain unsigned
  until operational custody, signed manifests, and independent replay exist; RFC 0016 Phase C)
  is the differentiation, not a side-constraint.
- **"Fastest" is a hard requirement, not an afterthought.** The native-ELF independence path
  is currently *unoptimized* (correct but slow); LLVM's `-O3` is what makes the MLIR path fast.
  So Phase C6 (an optimizing backend in MIND) is not optional — it's how independence and SOTA
  speed coexist.
- **Method — evolutionary search + invention.** The SOTA-fast, still-deterministic codegen is
  a *search/invention* problem, and MIND research runs an evolutionary search over MIND kernels
  (AB-MCTS under a hard determinism constraint). Point it at the
  performance-critical parts — deterministic reduction schedules (fastest bit-identical fold,
  task #58), GEMM/int-dot kernel tiling + instruction selection (beat asm, #47), register
  allocation / scheduling (C6), vectorization — **with fitness = speed GATED by keystone
  byte-identity + correctness**. Nothing "invented" ships unless it stays bit-identical. This is
  the genuinely novel edge: *a compiler whose optimizations are discovered by evolutionary search
  under a hard determinism constraint.* Applicable **per-part** (one kernel/schedule at a time)
  or, longer-term, to **whole** codegen strategy (pass ordering, lowering choices).
  INVARIANT: parallel trajectories must preserve deterministic resume + a single deterministic
  keep/discard decision; the workstation net-verifies every invented deliverable (no fake wins).

## Two axes (do not conflate)
Independence is **two separate axes**, and a public claim must be honest about both:
1. **Rust-independence** — is `mindc` itself a pure-MIND program, not Rust?
2. **Toolchain-independence** — does codegen avoid an external LLVM/MLIR/clang?

The **native-ELF** path can win both. The **MLIR** path can only ever win axis 1
(it hard-requires LLVM 17/18 + clang).

## Baseline (2026-07-04)
- Pure-MIND compiler: `examples/mindc_mind/main.mind` = **24,508 LOC** (+ 38 `std/*.mind`
  ≈ 18,876 LOC it links). It emits a **byte-identical** native x86-64 ELF of the whole
  compiler (1,156,476 B, `testdata/native_elf_oracle/`).
- **Honest correction:** that emitted ELF is a **byte-oracle, not a running self-host.**
  `main.mind` has **no `fn main`** (pure library of 532 fns), so the emitted entry is a
  9-byte `exit(0)` stub and all compiler code in `.text` is unreachable. It has **never
  been executed** (`MANIFEST.txt: exit_code None`). Public wording MUST be *"emits a
  byte-identical native ELF of itself"* — never unqualified *"self-hosts"* / *"Rust-independent"*.
- Rust still load-bearing: **80,268 LOC across 119 `src/*.rs`** (parser 5,109; type_checker
  5,125; eval/lower 7,818; mlir/lowering 9,831; ir/compact; build orchestration). The counting rule
  of this figure is not stated; the nearest commit of 2026-07-04, `f9f68e5b`, has 119 files and
  80,755 physical lines. For today, see *Measured state* above.
- MLIR path: **12,753 LOC Rust** in July (today `src/mlir` has 14,715 physical lines, and about
  24,000 non-test lines in all of `src/` serve only the MLIR route) + external **LLVM 17/18 + clang** (`src/eval/mlir_build.rs`
  shells `mlir-opt → mlir-translate → clang`); only backend for floats/tensors/GPU.
- Eliminated so far: `src/native` (2,441 LOC, **~3%**), deleted 2026-07-01 (frozen as oracle).

---

## PHASE A — Close the scalar self-host loop  ·  ✅ **COMPLETE** (2026-07-04) — loop closed, gated, bootstrap shipped
**Unlocks:** *"MIND's compiler self-hosts — compiles itself to a native ELF and reproduces
itself byte-identically with zero Rust & zero LLVM in the loop"* (integer/control-flow subset).
*Gate is a runnable stage1==stage2, not a byte-comparison. Land it right, not fast.*

- [x] **A1** `nb_main()` driver added to `main.mind` (stdin→compile→stdout-ELF→exit); entry flipped from exit-stub to real compiler ✅ *(named `nb_main`, not `main`, to dodge mindc's `@main` cdylib synthesis)*
- [x] **A2** Stdin seed protocol `[8B user_lo][8B src_len][21 std/*.mind][main.mind]` via `nb_read_fully` ✅
- [x] **A3** Compiler's own deterministic self-computed trace-hash used for the loop ✅ *(PT_NOTE `60725af3…`, non-zero, stable across stages)*
- [x] **A4** First-ever execution of the 1.16 MB image — **ran clean, ZERO runtime bugs** ✅ *(1 GiB arena held, recursion held, short-read loop worked)*
- [x] **A5** `stage1 == stage2 == stage3` byte-identical (sha256 `5a45f7c5…`, 1,159,233 B) — **independently re-verified on the workstation**: `./stage1.elf < src > stage2` → `cmp` IDENTICAL; `strace` = only `execve`(self)/`read`/`write`/`exit`; `ldd` = not dynamic ✅✅
- [x] **A6** Frozen `stage1.elf` bootstrap shipped (`3b1a060`, testdata/selfhost_loop/) ✅
- [x] **A7** Fail-closed self-host loop gate (asserts stage1==stage2==stage3; not skippable) wired into CI (`self_host_loop_smoke.py`, `3b1a060`) ✅
- [x] **A8** README backend claims corrected — self-host landmark + src/native deleted (`c508923`) ✅
- [x] **A-rebless** NOT NEEDED — the separated-driver design (`selfhost_driver.mind`, fed only as source) left `main.mind` byte-identical to HEAD, so mic@1 + mic@3 gates stayed green with nothing to re-bless ✅
- [x] **A9 — mic@3 canonicality: CLOSED (2026-07-04), it HOLDS.** Investigation found the pure-MIND `emit_mic3` is **already byte-identical to Rust's** on the combined-pruned IR — proven by direct `cmp` + matching `ir_trace_hash` on all 6 fixtures + main.mind, and gated green by mic@3-flip. Compiler-independence of `trace_hash = SHA-256(canonical mic@3 bytes)` holds exactly. The `0x1d2` "divergence" was a **stale frozen oracle**: the bundled stdlib grew 2 top-level items since capture, so both Rust *and* pure-MIND now emit 5461 B (oracle had 5447 B). Refreshed the 6 oracle PT_NOTEs from the Rust `emit_mic3` reference (`510a988`; test-data only, emitter/codec untouched). No `MIC3_VERSION` bump (no layout moved).
- [x] **A9b — oracle notes test-time-derived (DONE 2026-07-04, 927f2eb).** The frozen native-ELF oracle re-stales on any `std/*.mind` top-level edit. Derive the 6 oracle PT_NOTEs at test time from the Rust `emit_mic3` reference instead of freezing them, so stdlib drift can't reopen A9. *(mind-compiler / CI lane.)*
- [x] **RI-E1 — seed the self-host loop from the checked-in pure-MIND ELF; Rust `.so` demoted to drift oracle (DONE 2026-07-13).** `self_host_loop_smoke.py` now runs the **standard checked-in-stage0 bootstrap model** (as gcc/rustc do): the PRIMARY, always-run path seeds `stage1` by **executing the frozen `testdata/selfhost_loop/stage1.elf`** on the seeded stdin (`stage1 = run_elf(FROZEN)`), then `stage2 = run_elf(stage1)`, `stage3 = run_elf(stage2)`, and asserts `stage1 == stage2 == stage3 == frozen` — **zero Rust, zero LLVM, zero clang, zero `.so` in the reproduction chain** (only `execve(self)`/`read`/`write`/`exit`). The Rust `.so` is **DEMOTED from seed to oracle**: an ORACLE step asserts the fresh `.so` output `== frozen` to catch `std/*.mind`/`main.mind` **source drift** (soft-skips when the `.so` is absent — the primary path never depends on it). Re-freeze is `--reseed`. **Net: strictly MORE coverage** — reproduction-independence (new, always) PLUS the retained source-drift detection. **Honest scope — what RI-E1 does NOT claim:** *(i)* the FIRST frozen `stage1.elf` was originally minted by the Rust `.so` (chicken-and-egg — residual trusting-trust, orthogonal and universal to every bootstrapped toolchain); *(ii)* a **harness-free standalone `mindc`** (its own file-IO/argv/CLI, no Python driver) is **NOT** delivered here — that is the separate **C8 + argv/CLI** track. The seed chain is now Rust-free; the `.so` is only an oracle; a from-scratch, LLVM-free, standalone `mindc` remains **pending C8**. *(harness/fixture + doc only; `main.mind`, the native encoders, mic@1/mic@3 gates untouched.)*

## PHASE B — Full-surface front-end / middle-end self-host  ·  3–6 months (July 2026 estimate)
`main.mind` covers only the subset its own source uses. To compile **arbitrary** MIND programs:
- [x] **B0 — Fail-closed subset boundary (2026-07-22).** An adversarial correctness sweep (~55 constructs across 12 families) found the native-ELF emit was **fail-OPEN**: ~123 out-of-subset constructs (arrays, tuples, refs, enums, Option/Result, closures, `+=`) SILENTLY MISCOMPILED — emitted running ELFs with wrong values instead of refusing — via 4+ unguarded sites (lexer `match_punct`→`tk_ident`, parser `parse_primary_ns` fallback→`ast_ident`, `nb_expr`/`nb_stmt` with no default guard falling into binop lowering, `nb_field_offset`→0). Closed with a poison mechanism: `tk_unsupported`/`ast_unsupported` markers, a `nb_expr`/`nb_stmt` default-arm poison (+ four pre-lowering walkers gated), `nb_field_offset` -1, sticky `nb_poison_merge`, and a top-level 0B emit — so every out-of-subset construct now **refuses (0 bytes)**, the boundary is explicit and machine-checkable, and an unsupported node anywhere makes the whole unit refuse. Also fixed a mis-parsed untyped-`let`. Gated by `self_host_failclosed_smoke.py` (9 refused-0B + 10 supported-correct, sticky through nesting + across fns); blind-reviewed (46 shapes — no leak, no over-refuse); main.mind byte-identical (it uses only the supported subset — the fixed point holding IS the proof). This is the **prerequisite for B1+**: grow the subset one feature at a time, each turning a 0B refusal into a byte-identity-gated correct emit. **Residual fail-open follow-ups:** ~~out-of-declared-order struct literals~~ **FIXED (2026-07-22):** the real silent-wrong was the mixed convention (constructor stored in literal SOURCE order, but an accessor-fn param receiver read via the DECLARED-order decl-descriptor) — `R{v:9,u:7}; get_u(r)` returned 9 not 7. Fix mirrors the Rust oracle's StructLit arm: literals canonicalize to DECLARED order on BOTH store and read (`nb_slit_src_index`/`nb_slit_decl_index`), and malformed literals (missing/extra/duplicate/unknown field — all four LEAKED running ELFs on base) now fail-close 0B (`nb_slit_validate`). Gated by `self_host_failclosed_smoke.py` (8 out-of-order value cases + 4 malformed refusals); main.mind byte-identical (its literals are declared-order → resolve identity). ~~Still open: item-level attributes (`#[inline]` dropped via the unchanged `parse_item` fallback).~~ **FIXED (2026-07-25, `1692bb63`):** item-level `#[attr]` was fail-OPEN — it emitted a 397B running ELF byte-identical to the un-attributed program (`parse_item`'s fallback built `ast_ident()` from a dropped token, and the native-ELF driver silently ignored it). Now `parse_item`'s fallback builds `ast_unsupported()` and a driver gate (`nb_items_any_unsupported`) refuses the whole unit to 0 bytes if any top-level item is unsupported. Gated by `self_host_failclosed_smoke.py` (`#[inline] fn` → 0B); main.mind byte-identical (zero item-level `#[attr]` in its own source); CI-green. **CORRECTION (2026-07-25):** the earlier "non-param struct receivers / struct returns (still refused 0B)" note was STALE — both were already supported when this note was written. A struct is an i64 HANDLE (heap block via `__mind_alloc` + base+8*i), so `fn mk() -> P { P{..} }` returns the pointer through the ordinary i64 return path (no hidden-return-slot ABI), and a NON-PARAM receiver bound to that returned struct — `let p: P = mk(); p.x` — resolves its field offset via `nb_let_descriptor`'s "Step-2 FieldAccess" arm (the let's declared `: P` names a struct in `srt` → binds the synthetic `nb_struct_decl_descriptor`). This is the DOMINANT shape in main.mind's own source (`let r: ParseResult = parse_...(); r.field`); the self-host loop reproducing main.mind byte-identically IS the proof. The mechanism landed 2026-06-24 with the pure-MIND native backend (`29674b8c`), i.e. it PREDATED this note. Locked against regression by `self_host_struct_return_smoke.py` (10 supported: struct return + annotated non-param receiver via `.x`/`.y`, value-if return, `get(mk())`, chained `shift(mk())`, 3-field out-of-order, call-with-arg + 3 fail-closed controls). The GENUINE remaining gaps (correctly refused 0B today, ACCEPTED by the reference frontend `--emit-ir` → the true next slice): an UNANNOTATED call-init receiver `let p = mk(); p.x` (needs return-type inference from the callee's `-> P` to resolve the descriptor without an annotation), and a direct field on a call `mk().x` (receiver is a call expr, not an ident).
- [x] **B0.1 — First feature grown: fixed i64 ARRAYS (2026-07-22).** The first construct turned from a 0B refusal into a CORRECT emit. `[…]` literals, index read/write `a[i]` (const + variable index), composition (arithmetic / call args / returns / conditions / chained `a[i][j]` / nested `[[…]]`), for+while iteration, arrays across fn boundaries (arg + return), proven-constant OOB refusal — all reusing the same `__mind_alloc` + `base+8*i` load/store ABI main.mind already uses by hand (new tokens `tk_lbracket`/`tk_rbracket`, AST kinds `ast_array_lit`/`ast_index`/`ast_index_assign`, emit arms + MATCHING arms in all four parallel count/emit walks — slot-consistency is load-bearing). **Semantics:** arrays are reference values (pointer-copy aliasing — `let b=a; b[0]=9` mutates `a`); runtime bounds are UNCHECKED for computed/variable indices (matches the `__mind_load_i64` trust model — a checked mode is a future slice). **No cross-substrate oracle** (the Rust MLIR path can't run arrays) → execution-verified across 70+ hand-derived shapes + blind-reviewed (no slot desync, boundary intact, crash-free on OOB). main.mind byte-identical (uses no `[]`-arrays; reseed 7cb79157 for own-source growth). Gated by the updated `self_host_failclosed_smoke.py` (13 array-supported + array-boundary-refused). ~~Still fail-closed follow-ups: `.len()`, non-i64 element arrays, checked runtime bounds.~~ **ALL THREE LANDED (2026-07-25):** ✅ **`.len()` on arrays** (`3b1d8cdc`, new `ast_method` AST-kind wired through `parse_postfix_rest` + a compile-time-constant emit; a blind over-fire probe caught+fixed a `tuple.len()` leak pre-land). ✅ **f64-element arrays** (`aad38142`, `nb_array_elems` float-poison → an `is_tuple`-gated homogeneity poison, array-only — f32/i32/i8/bool/mixed **and** float tuples stay fail-closed; net-verify on the committed smoke caught+fixed a float-tuple fail-OPEN pre-land). ✅ **checked runtime bounds** (`6f13ec5f`, direct-binding known-length → a runtime `idx<0||idx>=N` guard → deterministic `_exit(77)`, emitting zero new SSA ids so no count/emit desync; the call-boundary fat-pointer case stays explicitly deferred). Each net-verified on a fresh build + CI-green. **Feature progression (native-backend growth toward full-surface = the concrete path to Rust independence 100%):** ✅ **structs-harden** (declared-order + malformed fail-close, `658af4b4`), ✅ **tuples** (parse-time desugar to anonymous structs — literal / `.N` / destructure, paren-disambiguated, parser-only), ✅ **refs** (`&x` / `*r` / `*r=v`, within-fn + acyclic pass-by-ref write-back; found+fixed a deeper pre-existing `parse_fn_def` bug that dropped a no-arrow void fn's first body statement; recursive/mutual-recursive address-taken fns + `return &x` fail-closed via transitive call-**cycle** detection — blind review + net-verify caught a frame-corruption SIGSEGV and a mutual-recursion hole pre-landing; `ref_netverify.py` 24 cases), ✅ **field-store** (`p.x = v` mutable structs — memory store, array-style aliasing + cross-call write-back; nested-path/float/non-struct fail-closed; `field_store_netverify.py` 23 cases), ✅ **enums** (C-like: `Name::Variant` resolves at parse time and desugars to the proven synthetic int-const, match dispatch via the existing int-match desugar, explicit discriminants; payload variants / non-exhaustive-no-wildcard / Option-Result all fail-closed; also closed two adjacent pre-existing match fail-OPENs; `enum_netverify.py` 31 cases), plus two correctness rungs that closed confirmed silent miscompiles — ✅ **i64 loop-carry through branched regions** (if/else, nested-if, if-wrapped-while now carry correctly; break/continue-in-carrying-branch + field-store-in-region fail-closed) and ✅ **general-path float fail-close** (used floats no longer compute as 0; the dedicated RI-D2 float tier is unaffected) — ✅ **Option/Result** (single-i64-payload enums — `Some(x)`/`None`/`Ok`/`Err` desugar to a tagged `[tag, payload]` block via the proven array ABI + tag-match with payload binding; multi-field/tuple/non-i64/generic payloads all fail-closed; `option_netverify.py` 38 cases; blind review confirmed the scrutinee-re-eval is pre-existing + unweaponizable since no side-effecting primitive exists), then → **closures** (LANGUAGE-blocked, not a backend rung: MIND has no lambda/fn-value syntax and the reference frontend rejects fn-value calls with E2012 — implementing them would fork the self-host surface ahead of the language; the native side has a ready non-capturing tier via link-time fn-address imm64 + `call rax` once a surface lands, capturing needs `{fn_ptr, env}`. Meanwhile the investigation closed a real fail-OPEN: an unresolved callee made `nb_patch_all` read `starts[-1]` and patch a garbage rel32 → running wrong-value/SIGILL ELF; `nb_calls_all_resolve` now refuses any module with an unresolvable callee 0B, `closure_netverify.py` 20 cases) → ✅ **floats — general-path f64** (rung-4's general-path fail-close turned into correct EMIT: f64 lets/arith/compares/params/returns + a SATURATING `as i64` matching the Rust `emit_saturating_fp_to_i64` oracle; root-caused 3 leaks — silent-passthrough `as i64` cast, mixed float⊕int falling to raw-bits integer add, entry epilogue not bridging xmm0→rax; f32 / mixed-dtype / non-SSE ops / huge-literals ≥2^63 / non-dyadic all fail-closed; net-verify + cross-family blind review caught + closed a huge-f64-literal fail-OPEN the gate-lift newly exposed, pre-landing; the pre-existing fp_field SEGFAULT + fp_call fail-OPEN were fixed in the same arc; `general_float_netverify.py` 32 cases) → **tensors** → then the pure-MIND type-checker (B1) and finally make sure no default path needs the MLIR/LLVM path, which stays an option (PHASE C, D) + ship the self-host binary (E2). Each construct moved from a 0B refusal to a correct emit shrinks the gap to compiling arbitrary programs.
- [~] **B1** Full type-checker in pure MIND (Rust `type_checker/mod.rs`: 5,125 LOC in July, 6,535 lines
  today; `src/type_checker/` has 16,143 lines in 28 files) — floats, tensors, narrow ints, enums, shapes.
  **State on main (2026-11-26):** the rules ported below are decision cores of diagnostic codes. The
  `selftest_tc_*` exports call them, and so does one test driver
  (`testdata/compiler_parts/part_dispatch_check_driver.mind`). No pass that a user command runs emits a
  code from them.
  The pure-MIND `typecheck` that the compiler entry calls has one rule (`tc_return`), and its result is
  dropped (`main.mind:28880`, `let _tc`). Item B7 wires the cores into a check pass.
  **First slice LANDED (2026-07-21, `1372c4c`):** the E2004 i64→i32 implicit-narrowing rule ported to pure MIND
  (`i32` arm in `resolve_type_ident` + width fn), byte-for-byte matching the Rust oracle over all {i32,i64,f64,bool}
  pairs, gated by `self_host_tc_narrowing_smoke.py` (isolated `selftest_tc_*` export). **Extended (2026-07-21):**
  the scalar-class rules E2010/E2011/E2013/E2016 (`self_host_tc_class_rules_smoke.py`), the shape rules E2005
  (call-arity) / E2101 (broadcast) / E2102 (matmul-rank) / E2103 (matmul-inner-dim), and E2023 (reserved `__mind_`
  prefix — `name.starts_with("__mind_")`) — each an additive `selftest_tc_*` export byte-for-byte matching its Rust
  oracle over positive+negative cases, all gated in `fast_keystone.sh` (`tc_class_rules`, `tc_shape_rules`).
  **Batch (2026-07-21, parallel-ported):** E2015 (let/assign class mismatch), E2006 (fixed-`bytes[N]` into growable
  `bytes`/Vec), the tensor shape-annotation dtype/rank/dim compat guard, and the order-sensitive
  `classify_error_code` router — four more additive `selftest_tc_*` exports, each byte-identical to its Rust oracle
  and gated (`tc_let_class`/`tc_fixed_bytes`/`tc_shape_annot`/`tc_classify`). **E2024 (2026-07-23 —
  self-host-only intrinsic call: `starts_with("__mind_")` AND not in the 33-entry intrinsic table;
  packed-word encoding makes tuple-equality == string-equality; gated by a THREE-WAY-agreement smoke:
  MIND core == runtime-parsed `mod.rs` table == live `mindc check`, 107 cases. E2014 retired (#99),
  E2007 has no live oracle.)** **14 pure-decision rule families now ported** (+ E2008 unknown-variant, 2026-07-23 — a syntactic
  enum-variant registry built from the source via the self-host lexer, 16-case three-way smoke). The
  remaining rules: **E2002/E2003/E2009/E2012 all share ONE missing engine** — the lexical scope-frame
  walk (`Scopes` + binding-aware body walk + std-export name set); a single ~`sft_build_table`-sized
  investment unlocks all four at once (none is independently portable). **E2001** additionally needs full
  type inference (a resolved-type environment) — a separate, larger tier. That engine-dependent bulk is
  the **scope-frame engine (D1–D4)**: **D1 LANDED (2026-07-23) — the module decl-name set (`tc_is_decl_name`,
  mirroring Rust `collect_decl_names` exactly: fn/struct/enum/const/let/type + extern-block fns +
  module-block recursion (module NAME dropped) + enum-variant qualified+bare + Result/Option prelude;
  string/brace-aware token walk; 48-case three-way smoke, 42 live-`mindc`-checked), the shared foundation
  for E2002/E2003/E2009/E2012.** **D2 LANDED (2026-07-23) — the nested scope-frame walk (`selftest_tc_scope_frame`: Scopes frames +
  params-frame-0 + block push/pop + bind-after-RHS sequential visibility + For/Match binds; a blind
  review caught + fixed 2 fail-OPEN scope divergences pre-landing — struct-pattern-head-binds-nothing
  and newline-continuation extent; 28-case three-leg smoke, 25 live-`mindc`-checked).**
  **D3 LANDED (2026-07-23) — the std-surface export set (`tc_is_std_export`: the D1 decl-name walk
  reused over the CONCATENATED bundled-std source — a drift-free check-time scan, no giant table, so
  the arena stays flat; `::`-qualified handling; 43-case three-way smoke that re-extracts
  `STDLIB_MIND_SOURCES` from `src/project/stdlib.rs` each run so a bundling change fails LOUD; prelude
  + non-bundled + near-miss negatives).**
  **D4 LANDED (2026-07-23) — `tc_is_fn_value_call` = the full E2012 rule, the CAPSTONE that fires
  off the engine: D2-positive (live local binding) ∧ ¬(name_resolvable [D1 module-decls+prelude ∪
  D3 std-exports] ∪ `::` ∪ `bytes` ∪ `gen_deref` ∪ `__mind_`/`tensor.` prefixes ∪ the 34 bare-builtins
  ∪ the E2024 intrinsic table). One lex of `src` feeds the guard+D2+D1 reuse (arena rule); 56-case
  three-way smoke + a cross-family blind review (45 NEW adversarial shapes beyond the smoke, ZERO
  divergence in either fail-OPEN direction — false-E2012 rejects valid code, suppressed-E2012 misses
  an error — enum-variant boundary confirmed name_resolvable→excluded). **The B1 scope-frame engine
  (D1–D4) is COMPLETE.**
  **E2002 LANDED (2026-07-23) — unknown-identifier (value/use position), the first rule on the engine's
  use-position classifier: `tc_is_unknown_ident` = ¬(D2-local ∨ name_resolvable[D1∪D3] ∨ `bytes` ∨ `::`),
  with enclosing-context tracking (`tc_ui_hdr_scan` backward keyword scan, `tc_ui_colon_ctx`,
  `tc_ui_fat_ahead`) that a 3-token window can't do, and a positional keyword gate (keyword-spelled idents
  fire in expression-atom position, decline as statements; `true`/`false` lower to Literal::Int, never fire).
  Two adversarial blind-review rounds hardened it — 6 suppressed-E2002 under-fires + a colluding-smoke-oracle
  bug (leg-2 mirrored the port → Rule 3a), then a bool-literal/keyword false-E2002 over-fire — all fixed;
  91-case three-way smoke with an INDEPENDENT leg-2 + a parser-keyword-table drift tripwire.**
  **E2009 LANDED (2026-07-24) — undeclared-assignment-target (`tc_is_undeclared_assign`), reusing the
  engine + E2002's classifier: fires on a bare-ident `Node::Assign` target that is neither a live local
  nor name_resolvable, with a STRICTLY-SMALLER union than E2002 (no `bytes`, no `::` auto-accept —
  `bytes = 5` and undeclared `Foo::Bar = 5` FIRE; a locally-declared `Mode::On = 5` does not). First-pass
  clean, NO fix rounds — E2002's hardened discipline (Rule 3a, live-probe-before-gating) transferred; the
  blind review verified 76 clean-parseable three-way shapes, 0 divergences.**
  **E2003 LANDED (2026-07-24) — unknown-call (`tc_is_unknown_call`), the call-position sibling of E2012,
  QUARTET COMPLETE (E2002/E2003/E2009/E2012 all on the shared scope-frame engine). Fires iff
  `!call_resolvable(callee)` at a bare-callee position — the exclusion union is shared VERBATIM with
  E2012 (`tc_fvc_excluded`: D1 decls+prelude, D3 std exports, `bytes`/`gen_deref`, the `__mind_` blanket
  prefix, the 34 BARE_BUILTINS, the E2024 intrinsic table); the E2012 boundary is exactly the scope axis
  (a live local binding fires E2012, never E2003). Live-grounded: keyword-spelled callees in EXPRESSION
  position (`let z = return(1)`) DO fire E2003; dotted heads are MethodCall receivers (E2002 domain);
  the resolve.rs doc-comment's import-suppression is STALE (no suppression exists — pinned live). The
  KEYWORD-CALLEE class was closed by a full live sweep (the parser's 23 stmt keywords + in/as/mut + match +
  bool literals × expr/stmt callee position, 58 cells, 0 divergences): folded non-ident keywords
  (`fn`/`let`/`use`/`import`/`pub`/`else` — the self-host lexer emits tk_kw_* kinds) route by token KIND
  through the positional gate (`else` alone also fires at a bare statement start, with the consumed
  `} else (…)` if-chain shape declined via a dedicated if/else-header scan); the context words
  `in`/`as`/`mut` are NOT statement keywords and fire in BOTH positions (structural operand tails —
  `for i in (3)`, `x as (i64)`, `let mut (a, b)` — decline); live also contextually BINDS keyword names
  (`let use = 5` is legal, callee then fires E2012 not E2003) so the D2 binder registers folded-keyword
  bindings (inert for tk_ident-position rules). Smoke: 67 case shapes + the generated 29×2 keyword matrix
  (live-keyed, both directions), 125 checks, 0 divergences.**
  **DIAGNOSTIC-RULE DECISION CORES, marked complete on 2026-07-24 for the codes of that date** — the
  text of that date: every diagnostic code the Rust checker still EMITS is now a pure-MIND decision core.
  **State on 2026-11-26:** the Rust checker grew after that date. The audit of that day counted 78
  distinct diagnostic codes in the non-test code of the checking part of the Rust host (`src/type_checker`,
  `src/types`, `src/shapes`, `src/check`, `src/lint`, `src/diagnostics`, and the modules `conformance`,
  `qualified_enums` and `std_qualified`); 53 of them have no name in the pure-MIND compiler and library
  files counted at the top. No pure-MIND pass on a user command emits any code yet (see the state note at
  the top of B1). On 2026-07-24 the only exclusions were E2007 (feature-gate, no live oracle) and E2014
  (retired #99, u64 first-class) — both ungatable, correctly not ported. The quartet was then HARDENED via
  a multi-model audit + hunt + the differential fuzzer + 2 cross-family blind reviews
  (`1701f11f`): closed a 250-binding scope-cap, a match-arm folded-kw under-fire + stmt-kw over-fire, and a
  premature-sentinel fail-open; `tc_differential_fuzz.py` (wired into CI) now gates all four resolution rules
  at 0 divergences vs live mindc, mechanically. B1's remaining frontier is the TYPE-INFERENCE tier: E2001 +
  `infer_expr` (a resolved-type environment over the whole expr walk — the ~5k-LOC core of
  `type_checker/mod.rs`) — plus the tensors backend construct, B2 parser, and a default path with no
  MLIR (D1).**
- [~] **B2** Full parser + AST→IR lowering (July 2026 counts: `parser` ~5,563 portable of 7,782 total — the `#[bimap]` + trivia
  ~2,219 LOC are descoped from the self-host target — + `eval/lower.rs` 9,966; today: `src/parser` 9,167 lines
  (8,689 non-test), `eval/lower.rs` 12,432 non-test lines plus 2,711 in its 11 `#[path]` sub-files) for every construct. The self-host
  front-end already lexes+parses+lowers the scalar/i64/control-flow subset (that is what the keystone loop
  compiles), and on the native path it runs for a subset of user programs too. The July text named the open
  part "60%": strings, collections, enums, generics, the tensor family, and real type annotations. Measured
  on 2026-11-26: 83 of 193 valid conformance rows run end to end, and the Rust front end checks and admits
  each of them first (see *Measured state* at the top). The largest native gaps of the conformance corpus
  are top-level items (19 rows), strings (8), integer widths (6) and slices (5).
  Incrementally portable construct-by-construct (the 67-fixture gap corpus + per-construct byte-oracle prove no
  big-bang needed), but every rung is SERIAL through the RI-E1 reseed, so wall-clock is bounded by rung cadence.
- [ ] **B3** Autodiff in pure MIND
- [~] **B4** Optimizer / analysis passes in pure MIND. **State on 2026-11-26:** an AST loop-invariant code
  motion pass runs in pure MIND on the native path (`nb_opt_licm*.mind`, called at `main.mind:48190` and
  `:48753`; a source line `// mind: native_opt = full` selects it, see `nb_opt_level.mind`). Still open:
  loop collapse (`src/opt/collapse.rs`), SCEV (`src/opt/scev.rs`) and the comptime pass
  (`src/opt/comptime.rs`) have no pure-MIND twin.

**Work with no item until 2026-11-26 (added from the measured state at the top).** The Rust front end runs
first on every command that reads MIND source, so it must leave in order: B5, then B6, then the type work of B1 and B7, then B8
for one release, then B9. The other items run beside that order. Each item turns Rust host work into pure
MIND. Items that edit `main.mind` and the frozen seed run one at a time.
- [ ] **B5** Parser out of `main.mind`: the lexer and the parser core move into part files, and dispatch
  becomes ordered tables that only grow at the end. *Gate:* the self-host loop keeps
  `stage1 == stage2 == stage3`, the mic@3 flip and keystone byte identity hold, and no behaviour changes.
  *Unblock:* the native-optimizer work that also edits `main.mind` is on main with its seed advance.
- [ ] **B6** Diagnostic channel of the pure-MIND front end: one diagnostic record (code, span, notes, help),
  every unknown form refused with a position and a code, and refusals of the native path keyed. *Gate:*
  the pure-MIND check driver accepts no program that the Rust check rejects (probe set and conformance
  rows). *Unblock:* B5.
  **State on 2026-12-23:** the record, the reporters of `mindc check` and of the compiler, the order and the
  exit status are in `tools/diag`, in MIND. CI compares it with stored answers of `mindc`. No command uses it
  yet, and the errors are still found by the Rust code.
- [ ] **B7** One pure-MIND check pass that runs the type rules: it calls the existing `tc_*` decision cores
  and the shape core (B1) and reports a code and a position. *Gate:* `tc_differential_fuzz.py` stays at 0
  divergences, and the count of conformance rows where the pure-MIND check driver differs from the
  expected verdict may never grow. *Unblock:* none to start (new code beside `check_driver.mind`, not in
  `main.mind`); the full form needs B6 and the type inference of B1.
- [ ] **B8** Check inversion: `mindc check` runs the pure-MIND front end beside the Rust check for one
  release, and a disagreement is a hard error; then the Rust check leaves. *Gate:* 0 disagreements on the
  probe set and the conformance corpus for that release. *Unblock:* B6, B7, B10 and the type inference
  of B1.
- [ ] **B9** Admission inversion: the native admission rules become a pure-MIND table, and the Rust parse
  and `lower_to_ir` leave the native build one refusal key at a time. *Gate:* for each key, the pure-MIND
  side refuses every program that the Rust side refused (probe set and conformance rows). *Unblock:* B8
  green for one release, and the B2 rung of the key.
- [ ] **B10** Module system in pure MIND: module table, imports, visibility, owner-qualified type and enum
  names, and the source order rule (source order is visible in artifact bytes). *Gate:* source order is
  byte-identical to the Rust host, and the `items` rows of the conformance corpus pass. *Unblock:* B5, B6.
- [ ] **B11** Lint in pure MIND: the lint frame and its 5 rules, the project walk, `.gitignore` and
  `--fix` (today Rust; lint runs inside `mindc check`). *Gate:* the same findings as the Rust lint on the
  corpus. *Unblock:* B8.
  **State on 2026-12-23:** the frame, the five rules, the settings and `--fix` are in `tools/lint`, in MIND. CI
  compares it with `mindc check` over the repository. No command uses it yet. The walk through folders and
  `.gitignore` are still in the Rust code: the tool takes the names of files.
- [ ] **B12** Formatter in pure MIND (`mindc fmt`): a parse that keeps trivia, the spelling tables and the
  printer. *Gate:* `fmt` is idempotent, equal to the Rust `fmt` on the corpus, and keeps the meaning.
  *Unblock:* B5 and the B2 rungs.
- [ ] **B13** `mindc doc`: a decision before E1, to port it or to keep it outside the pure-MIND `mindc`.
  *Gate (if ported):* the same output as the Rust `doc` on the corpus. *Unblock:* the decision.
- [ ] **B14** Test runner (`mindc test`): a native runner with one process per test, as RFC 0008 §10
  decides: discovery, one build per test file, the report and the exit rule. It does not need a
  pure-MIND interpreter. *Gate:* the same results as the Rust `mindc test` on the repository test corpus.
  *Unblock:* the B2 rungs and B15.
- [ ] **B15** Driver and project layer: subcommand dispatch, flags, `Mind.toml`, the toolchain pin, the
  lockfile and tree hash, workspace order, the build lock, artifact names, the std seed embed and the
  image composition (today Rust and a Python helper). This is the argv/CLI part of the C8 + argv/CLI
  track that RI-E1 names. *Gate:* the same stdout and exit status as the Rust `mindc` for each subcommand,
  and byte-identical artifacts on the corpus. *Unblock:* none to start; integration needs B8, B9 and B10.
- [ ] **B16** mic@3 reader and IR verify in pure MIND: parse of the mic@3 body and the SSA and operand
  rules, as a library module. *Gate:* `parse(emit(x))` is a fixed point and equal to the Rust reader on
  the corpus; one flipped byte is refused. *Unblock:* none for the reader; the round trip needs B17.
  **State on 2026-12-23:** a reader and IR verify in MIND is in `tools/mic3_reader`, and CI compares its
  verdict and reason with `mindc verify` over artifacts of `tests/lang_conformance`. It is a tool of its own,
  not yet a library that the compiler imports, and `mindc verify` still runs the Rust reader.
- [ ] **B17** mic@3 emit mode and evidence epilogue in pure MIND: a mic@3 emit mode of the pure-MIND
  compiler, the emit arm of each construct, the evidence epilogue through `std/mic_record.mind`, and an
  end to the fallback that puts the SHA-256 of the source into the note when the pure-MIND mic@3 hash is
  not available (`hm_mark_source_note`). *Gate:* `trace_hash` equals the Rust anchor on the corpus, and
  `mic3_flip_smoke.py` holds. *Unblock:* the B2 rung of each construct.
- [ ] **B18** One determinism classifier and the `fp_mode` rules in pure MIND (today Rust:
  `src/ir/evidence.rs`, `src/ir/fp_mode.rs`). *Gate:* the same verdict as the Rust classifier on the
  corpus. *Unblock:* the type inference of B1.
- [ ] **B19** Evidence signing in pure MIND: ML-DSA-87 (FIPS 204) and SLH-DSA-SHAKE-256s (FIPS 205) on
  `std/keccak.mind` (today the Rust signer wraps the external crates `fips204` and `fips205`). *Gate:* the
  NIST known-answer vectors; byte-identical signatures against the Rust signer for one seed; the verifier
  stays non-degradable (strip one leg: it fails). *Unblock:* none.

## PHASE C — Full-surface native backend (no default path needs MLIR/LLVM)  ·  6–18 months → multi-year (July 2026 estimate)
Native-ELF covers only scalar i64/ptr/struct/control-flow (July 2026 text). So that no default path needs
the MLIR path (12,753 LOC in July; `src/mlir` has 14,715 physical lines today) or LLVM — both stay an
option:
- [~] **C1** Float codegen (f32/f64 strict-FP tier) in native-ELF — carries the determinism/ISA-selection work.
  **Partial (in progress):** scalar `f64` emission landed in pure MIND (zero MLIR/LLVM) — reg-form SSE2 encoders
  `addsd`/`subsd`/`mulsd`/`divsd` + `cvttsd2si` (`6179153`), mem-operand `[rbp+disp32]` stack-slot encoders
  (`c914529`), and a lexer `tk_float` literal token (`720570e`), gated by `self_host_native_fp_smoke.py`
  (CPU-as-oracle execution correctness — no float byte-oracle can exist since the deleted Rust native backend
  rejected `ConstF64`). **f32 scalar tier LANDED (2026-07-21, `1372c4c`):** general single-precision emission —
  `addss`/`subss`/`mulss`/`divss`, `cvtss2sd`/`cvtsd2ss` round-trip, `cvttss2si`, `movss` load/store — via the
  general nb_expr path (not just kernel emitters), gated by `self_host_native_scalar_f32_smoke.py` (CPU-as-oracle,
  exact-bit vs single-precision reference). The f64 canary stays byte-identical. **Exactness guard LANDED
  (2026-07-21):** the integer-only decimal->IEEE-754 path (`nb_float_lit_bits` -> `nb_strip_pow5`) is exact only
  for a DYADIC literal (5^fk divides num); a non-dyadic literal (`0.1`, `3.14`) truncated in `nb_strip_pow5`'s
  integer `/5` and emitted SILENT wrong bits (`0.1` -> `0.0`). `nb_expr`'s float arm now calls
  `nb_float_lit_is_dyadic` and FAILS CLOSED on a non-dyadic literal instead of miscompiling, gated by
  `self_host_float_lit_exact_smoke.py` (10 dyadic accept + 10 non-dyadic reject, vs the `mod 5^fk` oracle — a
  trunc-based test can't catch it since `trunc(3.0)==trunc(3.14)`). Full correctly-rounded dec2flt (arbitrary-
  precision round-to-nearest-even) stays the deferred upgrade. **Still open:** ISA-selection,
  a byte-identity oracle for the float path, and wiring f32 into the general dtype registry (currently a
  dedicated selftest export, not the default nb_expr dtype). *(Commit/CHANGELOG history labels the earlier f64
  increment **"RI-B1"** — that is roadmap **C1** here, NOT roadmap B1 (pure-MIND type-checker below).)*
- [~] **C2** Narrow ints (i8/i16/i32/u*) — **store/load LANDED (2026-07-21, `1372c4c`):** user-reachable
  `__mind_{store,load}_{i8,i16,i32}` (truncating stores, zero-extend loads) via the general nb_emit_intrinsic
  path, gated by `self_host_native_narrowint_smoke.py` (non-fakeable neighbour/high-bit probes). **Still open:**
  narrow-width wrap-around ARITHMETIC — first slice landed as an additive selftest (`selftest_native_elf_narrow_add_i8`, i8 two's-complement wrap 100+100->-56 via nb_wrap_rax_w after the add); the op x width matrix is now COMPLETE — `{add,sub,mul}x{i8,i16,i32}` (9 drivers) via the parametric `selftest_native_elf_narrow_arith(a,b,op,w)` driver (op in {add,sub,mul}, w in {8,16,32}; host-side width wrap `nb_narrow_wrap_w`; width-aware fail-closed guard `nb_narrow_guard_hi` = [-1e6,1e6] for i8/i16, widened to [-3e9,3e9] for i32 so the wrap past ~2^31 is actually exercised, operands movabs-baked full-width), gated by `self_host_native_narrow_arith_batch_smoke.py` (54 cases, every driver's corpus non-vacuous >=1 genuine wrap, each wrap case proven distinct from the non-wrapped i64 value, width-aware fail-closed guard incl. an in-i32-band/out-of-i8-band ACCEPT proving the guard scales with width; e.g. INT32_MAX+1->INT32_MIN, 65536*65536->0) — all byte-identical to the frozen bootstrap (RI-E1, c3defff9). A narrow-int TYPE + per-op width masking on the *general* (non-selftest) path, and unsigned surface types, remain open.
  · **C3** division / shift / compare — **COMPLETE:** `idiv`+`cqo` with zero & INT_MIN/-1 guards, `sar`/`shl`,
  all 6 signed `setcc`; 16 edge-case tests added (`div_shift_cmp_edge_smoke.py`). Logical-`shr`/unsigned-`setcc`
  unreachable until C2 unsigned types (correctly deferred, no oracle).
- [~] **C4** Tensor/linalg lowering — matmul, reductions, broadcast, indexing. **Native-ELF i64 ops LANDED
  (2026-07-21, zero MLIR/LLVM):** elementwise-add (`selftest_native_elf_tensor_ewadd_i64`, C4-T1), dot/MAC
  reduction (`_dot_i64`, C4-T2), 2-D matmul (`_matmul_i64`, C4-T3, `f468e02`/`24699d0`), 2-D axis reduction
  (`_rowsum_i64`, C4-T4 — squared-row-sum checksum, layout-discriminating) and 2-D transpose (`_transpose_i64`,
  C4-T4 — opposite-stride `i*n+j`->`j*m+i` with a position-weighted checksum), elementwise-multiply (`_ewmul_i64`,
  C4-T5), 2-D column reduction (`_colsum_i64`, C4-T5 — the axis-transpose of rowsum), and row-vector broadcast-add
  (`_bcastadd_i64`, C4-T5 — `C[i,j]=A[i,j]+B[j]`, B stride-0 across rows), row max/min-reduction (`_maxrowmax_i64`/`_rowmin_i64`, C4-T6 — cmp+cmovl running-select), 1-D ReLU (`_relu_i64`, C4-T6 — signed cmp+conditional-zero), and 3-D batched-sum (`_batchsum_i64`, C4-T6 — the first N-D `k*m*n+i*n+j` indexing) — each emits a runnable native x86-64
  ELF with 2-D row-major addressing + a fail-closed frame-bound guard (dims bounded before products, so no
  i64-overflow shape overruns), verified against an independent Python reference AND the native-ELF byte-oracle.
  **Still open:** general N-D indexing and the optimizing backend (C6, MLIR still owns performance
  today). **State on 2026-11-26:** the kernels above are `selftest_native_elf_*` exports. A native compile
  path dispatches only 2 `__mind_blas_*` kernels (`dot_q16_v` and `dot_i16_v`, `main.mind:39342` and
  `:39354`); the other kernel kinds have no compile-path dispatch, and the tensor IR has no general native
  arm. ✅ **f-typed tensors LANDED (2026-07-25, `69c418bc`):** the first float native-ELF tensor
  kernel `selftest_native_elf_tensor_ewadd_f64` — elementwise-add (`addsd`) + a STRICT
  left-to-right reduction (no reassociation, holding the strict-FP determinism tier), composing the
  C1 SSE scalar-float primitives; a standalone hand-emitted selftest like the 12 `_i64` kernels (not
  a general tensor-AST arm). Execution-gated (8 IEEE-754 bytes vs a Python sequential reference —
  no byte oracle exists for float since the deleted `src/native` never emitted `ConstF64`); two
  fixtures discriminate strict order from reassociation. CI-green; integer self-compile byte-identical.
- [ ] **C5** Vectorization (AVX2/NEON SIMD) for performance parity
- [~] **C6** ⚠️ **Optimizing backend** — register allocation + instruction scheduling (today LLVM `-O3`). *The multi-year item*; without it native codegen is correct but slow. **Plan below (external SOTA compiler survey + architecture adjudication, 2026-08-26).** *In progress: the opt-in `mic@3 → mic@3` middle-end (SCCP-lite + CSE/GVN) LANDED 2026-08-26 (default OFF, byte-identical); RA + LICM + strength-reduction remain.* **State on 2026-11-26:** that middle-end is Rust (`src/opt/native_opt.rs`), opt-in behind `MIND_NATIVE_OPT`, and the native bridge does not call it (`git grep` of `native_opt` and `prepare_ir_for_backend` in `src/build/native_bridge*` finds nothing). In pure MIND, the DTK register plan runs on the native path (`nb_dtk_plan`, called at `main.mind:48839`), and the AST LICM of B4 runs when the source selects it.

#### C6 — the native `mic@3 → mic@3` optimizer (adjudicated plan)

An external SOTA compiler survey plus internal architecture adjudication. The survey *validated* the wedge (it independently converged on MIND's determinism discipline, pinned-reduction cross-substrate identity, strict-FP tiers, and content-addressed evidence) and supplied a determinism-tagged pass roadmap; the architecture review re-grounded it against MIND's actual seams.

**The load-bearing architectural decision (the target design, not the state of main on 2026-11-26: today the Rust pass is not on the native path, see the state note of C6 above):** the optimizer is a **canonical `mic@3 → mic@3` transform sitting UPSTREAM of emitter divergence** — both the Rust `lower.rs`/mic@3 oracle and the self-host `nb_*` emitter consume identical *optimized* bytes, so each pass is written once and stays oracle-parity-safe by construction (never twice-to-byte-parity). **Opt-in flag, default OFF** (keystone/canaries/frozen seeds untouched until a deliberate reseed); **every landing is one whole-corpus reseed event.**

**Reject the survey's CFG machinery** — MIND IR is structured/region (`Instr::If`/`While` carry regions + explicit `exit_ids`; SSA already holds via monotone `ValueId`). So: SSA-construction is already done; **dominance = region nesting**, **loop preheader = the slot before the `While`**, no φ-insertion problem. Port the pass *intents*, not the block-CFG algorithms (which is easier, not harder).

**Ranked first adoptions (byte-identity-safe, in order):**
1. ✅ **SCCP-lite** *(LANDED 2026-08-26)* — region-recursive const-condition `If`-arm prune (rewrites the region to its surviving child + a complete operand remap) + mul-by-zero + exact integer algebraic-identity elimination, all on mic@3; arm-pruning *shrinks* construct surface → helps RI-D1.
2. **Strength reduction** — mul/div/mod-by-pow² → shift/mask, directly attacking `nb_*`'s real `imul`/`idiv`. **MUST key `(op, operand_type)`** (the 623b9544 op-keying) or it re-opens the H5 Q16.16 `Shr`-reject finding. *Deferred until an operand-type key rides the mic@3 `BinOp`* — the folds already landed key on `ConstI64` 0/1 (Q16.16's scaled "one" is 65536, never a literal 0/1, so the fixed-point tier is structurally never matched).
3. ✅ **Region-scoped CSE/GVN** *(LANDED 2026-08-26)* — canonical expression-tuple keys (opcode + operands, operands sorted for commutative opcodes), numbered by first-insertion `ValueId` (already monotone → already deterministic); scoped strictly per straight-line region so cross-region merges are never made; nothing reordered (trap ordering preserved).
4. **LICM on `While` regions** — hoist to the pre-`While` slot; only pure ops whose operands dominate the region and are not in `exit_ids` def-chains; **defer anything touching `__mind_load/store`** (alias model).
5. **Phase-2 RA** — linear-scan over live ranges sorted by `ValueId`, extending `src/opt/regalloc_dtk.rs` (biggest native-quality lever — `nb_*` round-trips through rax/stack — but biggest byte-churn, so LAST, as its own reseed).

**Landed shape (`src/opt/native_opt.rs`, opt-in `MIND_NATIVE_OPT=basic`, default OFF byte-identical):** slices 1 + 3 above plus a reusable complete operand-remap primitive (`for_each_operand_mut` mirroring `ir_canonical::for_each_operand`) and a bounded canonical-cleanup finalize (one re-run of `canonicalize_module` for DCE + const-fold cascade — a single pass, not "loop until quiet", so the pinned-schedule determinism contract holds). Remaining: strength-reduction (item 2, gated on the operand-type key), LICM (item 4), RA (item 5).

**Wiring correction (audit finding F7).** The slices above were recorded as landed and "keystone 7/7", but the optimizer was **not reachable from any artifact-emitting path**: `optimize_mic3`'s only caller was `ir::prepare_ir_for_backend`, whose only production caller was the *failed-compile* embedded-JIT fallback (`project::try_emit_mic`), while the successful-compile pipeline inlined its own backend-prep copy that omitted the call. `MIND_NATIVE_OPT=basic` therefore changed zero bytes of `--emit-mic3`. The "keystone 7/7" evidence was **vacuous** — with the pass unreachable the keystone is green for both env states, so it never tested the optimizer. **Fixed:** `pipeline::compile_source_with_name` now calls `ir::prepare_ir_for_backend`, restoring one backend-prep choke point upstream of emitter divergence; default-OFF byte-identity re-verified at 300/300 corpus sources against the pre-fix binary; `tests/native_opt_wiring.rs` now pins wiring AND default-OFF identity, the pair a single-state gate cannot catch.

**`basic` is a developer flag, not a shipping profile.** With the pass now actually running, `fold_algebraic_identities` fails IR verification on 2 of those 300 sources (`examples/geometric_collapse.mind`, `std/toml.mind`, both isolating to that pass alone) — its operand remap does not descend into `If`/`While`/`FnDef` bodies, so an aliased-away `dst` can stay referenced inside a region. Fails **loud** (`E3001`, via the re-verify in `prepare_ir_for_backend`), never a silent miscompile. `deferred:` marker on the pass carries the repro + upgrade path; promoting `basic` to default is gated on a clean 300/300 sweep **and** a whole-corpus reseed.

**Deferred:** inliner (largest construct-surface churn vs the frozen-profile allowlist⇔corpus bijection), DSE (needs an alias model over raw `__mind_alloc`/`__mind_store_i64`), BURS isel (the `nb_*` tree-directed structure captures most of its value once RA exists).

**Region-IR grounding (why these passes are tractable + simpler here).** MIND's `If`/`While` region IR is RVSDG-shaped, and recent research on structured/region IRs shows the classic scalar optimizations become *structural rewrites* — simpler and more confluent than the block-CFG algorithms a generic survey assumes:
- **SCCP-lite:** the classic UNDEF / CONST / OVERDEF lattice over VALUES in the region tree (not CFG edges); a `CONST` condition prunes a dead `If`-arm by *rewriting the region to its surviving child* — no φ-update (region IRs have no φ). MLIR's region SCCP is the algorithmic reference.
- **CSE/GVN:** dominance == region nesting, so a top-down lexical walk over the region tree with an expression table keyed `(opcode, operand value-numbers, attrs)` gets the win; congruence across `If`/`While` interfaces (RVSDG "common node elimination") is the extension. **Include the `__mind_load`/`__mind_store` state edge in the key** (effectful ops are not pure) — the one non-obvious hashing rule.
- **LICM:** the loop preheader IS "the slot before the `While`-region in the parent region" — no preheader synthesis, no LCSSA, trivial loop discovery; hoist ops defined outside the region, or loop-carried-invariant (input == output). RVSDG "invariant redirect + push-out" is one pass over the `While` nodes.
- **Determinism falls out:** no dominator-tree computation/updates, no loop-simplify/LCSSA cleanup passes; region/lexical order IS the pinned schedule.
- **Pitfalls to gate:** cross-region congruence (defer — non-trivial), `break`/`continue` early-exit legality (reason about side effects on all exits), and effect/state-edge hashing (above).

**Additive prerequisite:** a per-pass Merkle **pass-schedule log** as a MAP-epilogue key (mind-evidence-chain), so `trace_hash` anchors *which* schedule produced the bytes — mandatory the day passes exist.

**#1 determinism trap (MIND-specific):** an iterate-until-fixpoint pass whose convergence depends on traversal order, sitting upstream of `trace_hash` + the dual-emitter parity contract, produces two semantically-correct byte-divergent modules — the wedge breaks with **zero local symptom** (surfaces only as a cross-substrate CI red or forked evidence chain). **Mitigation is structural:** every pass is a pure function with a **pinned schedule** (fixed order + fixed iteration count or a provably order-independent fixpoint — never "loop until quiet"); `trace_hash` anchors post-opt bytes with the schedule in the MAP; `mic3_flip` + reseed treats any pass-behavior change as a whole-corpus reseed in the same commit; and the `(op, operand_type)` RI-D1 keying gates optimizer *output*, not just front-end output.

**Phase 4 — evolvability under the byte-oracle (the "beat LLVM" thesis, made executable):** LLVM cannot afford saturation-per-compile or oracle-gated rule mining because it has no total correctness oracle; MIND does (byte-invariance + cross-substrate diff). **egglog in-compiler (deterministic, single-threaded, sorted e-class extraction, integer cost model) as the rule *applier*; Souper/SMT-synthesis OFFLINE as the rule *miner*** (in-compiler SMT is forbidden — solver timeouts are wall-clock-dependent). Loop: offline discover → cross-substrate-oracle + exhaustive-small-width validate → versioned frozen rule set → in-compiler egglog replay. See `docs/optimization-frontier.md` §(b) B1/B3/B7 (already-planned e-graph / SMT-synthesis / superopt items this sharpens).
- [ ] **C7** GPU codegen (CUDA/ROCm/Metal) — *commercial MIND runtime territory, hardest*
- [ ] **C8** Linker + fuller syscall surface (open/close/mmap) for general/multi-object programs
- [ ] **C9** Cross-substrate canaries on the native backend (added 2026-11-26). Today
  `tests/cross_substrate_identity.rs` needs the cargo feature `mlir-build`, so the permanent wedge gate
  (set B of *Gate lifecycle* below) measures the MLIR route. *Gate:* the canaries are byte-identical run
  to run on the native backend, and the native hash equals the blessed reference where the program is the
  same. *Unblock:* none for the canaries that the native path builds today; the tensor canaries need C4.
  D1 and E1 wait for this item.

### Open follow-ups (2026-07-21, from the gap-map correctness batch — independent blind-verify of `890f9c2`/`59b1318`/`99ba23a`)
- [x] **narrow-param HANG FIXED as fail-closed (2026-07-21):** a narrow-width (i8/i16/i32) param in a fn that also has a WHILE loop now refuses loudly instead of HANGING / reading a stale carried value. The loop-carry + width interaction desyncs the frame/slot count so `fn f(x: i8){ while c<3 {x=x+1;c=c+1;} return x }` HANGS and `fn f(x: i8){ while.. } return (x as i64)+c` reads c as 0. `selftest_native_elf` scans the pruned fn set (`nb_fns_reassign_narrow_param` = a body-having fn with a narrow param AND a while, via `nb_stmts_have_while`) and returns `es_new()` (empty ELF), gated by `self_host_narrow_param_smoke.py` (4 narrow+loop shapes refused + 3 controls incl. a narrow-param-NO-loop that must still work). TARGETED so it does NOT over-reject: a narrow param that is only read/returned with no loop lowers CORRECTLY via the entry width-wrap driver (autowrap smoke's pw32/wadd pass). Byte-identical: no self-host fn has a narrow param in a loop (the 48 narrow-typed std sigs are extern `unsafe fn`, no body). **Update (`c27a766`):** (a) **FIXED** — narrow-param carry across a TOP-LEVEL while now lowers correctly (`nb_while_carry` mints the twin wrap slot; guard narrowed to allow it, still refuse while-nested-in-if); (a2) narrow-typed LOCAL carried by a loop — **VERIFIED WORKING (`330822c`)**: `let mut y: i8` carried by a top-level while emits+runs correct incl. two's-complement overflow wrap (permanent fixtures added); the `nb_while_carry` twin-slot fix keys on a narrow carried assign target, which covers a local, not just a param; (b) **FIXED (`e69d5b1`)** — `(x as i64)` widening cast now composes in a binop. Root cause was that `as` was never consumed in main.mind's parser, so `(x as i64)` parsed to `paren(x)` leaving position at `as` → the trailing `+expr` became dead code after `ret` (`(x as i64)+3` of f(10) returned 10). Fix: `parse_postfix_rest` consumes `as i64` in postfix position (binds tighter than any infix op) as an exact widening passthrough. Scope confirmed self-host-only (the shipped Rust mindc was already correct — no src/ change). NARROWING casts (`as i8/i16/i32`) in a binop — **FIXED (`330822c`)**: a real `ast_cast` node (kind 25) + `parse_postfix_rest` wrap + the `nb_expr` cast arm emitting the width-matched `movsx` (al/ax/eax) two's-complement truncation (the same wrap the `__mind_wrap_iN` intrinsics use), composing as a binop operand (`(300 as i8)+1`→45, `(200 as i8)`→-56). Count/emit stay balanced (in-place movsx, one result slot — symmetric like `ast_neg`, no twin-slot desync); `ast_cast` arms added to the 4 other native-path walkers for the unary `child1=0` recursion. **C2 narrow-int tier COMPLETE.** Narrow-param carry by a while NESTED IN AN IF — **FIXED (`44a9203`)**: empirical boundary-mapping (guards off, ELF RUN + value-checked vs an independent Python ref) proved the shape ALREADY lowered correctly (the if-region merge threads the nested carry out at any if-depth/then/else); the two guards were merely over-conservative and were replaced by one `nb_region_while_carries_narrow` region-walk that permits top-level OR if-nested while-carry but does NOT descend into a `while` body. **Only genuinely-broken shape still refused:** `while {…while {x=x+1}…}` (nested LOOPS, F2 outer-var region carry). **Boundary precisely mapped (empirical, ELF-run + value-checked):** the miscompile triggers exactly when the OUTER var is reassigned ONLY inside the INNER while and the outer loop iterates >1 (the outer back-edge resets it each iteration → 2, want 4); it is **WIDTH-INDEPENDENT** (i64 miscompiles identically to i8). **Mechanism:** `nb_while_carry` (main.mind:23317) walks only the outer body's top-level statements — a nested `while` falls to the else-arm that just advances `next_id`, never recording an outer-live var reassigned inside it (the deferred marker at 23312-23316 names this). The if-nested case worked because the if-region merge collects the nested while's live_writes; a while-in-while has no merge region — the outer back-edge is the only carry point and never learns x is carried. The real fix is a native-emit analogue of lower.rs's `last_region_exit_rebindings` (descend into nested regions, record the outer-live var at the region's EXIT incarnation, coalesce the inner-exit slot with the outer carry slot, keep the count-pass ↔ emit-pass frame-slot minting in lockstep) — NOT additive/byte-identical, a deliberate mind-ssa + mind-self-host PHASE C follow-up. **Design (panel consult):** (1) carry detection via a scope-map DIFF (var whose id changed loop-entry→exit is carried, post_id = the id now in the map — so the inner loop's exit incarnation threads up automatically, nested descent for free) rather than the current top-level-Assign pattern-match; (2) enforce count↔emit lockstep with a single shared traversal under a `Mode::{Count,Emit}` flag + one `mint_ssa_id()` chokepoint + an `ssa_id→slot` map built in Count / read-only in Emit (retires the desync hazard class that caused `c27a766`); (3) one slot per unique id, no mint-time aliasing (compaction is a separate Mode-gated pass). **Byte-identity constraint:** the native emit must reproduce lower.rs `last_region_exit_rebindings` (4737-4777) EXACT id-order + slot-layout, not merely a correct scheme. Falsifiable test for the patch: Count-mode frame-slot count + full SSA-id sequence == Emit-mode on the `while{while{}}` case. **FIXED (`0b5f489`, 2026-07-22):** the F2 nested-loop outer-var carry now lowers correctly — the native emit promotes the inner-loop-carried outer var into the enclosing loop's exit rebindings (native analogue of lower.rs `last_region_exit_rebindings`); `while{while{x=x+1}}`→4, 3×4→12, TRIPLE-nest→8, and i8/i16/i32/**i64** + overflow-wrap all emit + run two's-complement correct (permanent fixtures in `self_host_narrow_param_smoke.py`). The latent **i64** SEV is thereby CLOSED (the fix is width-independent). Landing the F2 helpers into main.mind's own source surfaced — and this commit also fixed — a general **mic@3 value-if binding-parity** gap: `emit_if_expr_lv`/`emit_if_expr_lv_bubble` lacked `bindout`/`nbind_cell` threading, so a `let` bound inside a nested value-if branch was dropped from the enclosing merge set (`nb_count_carried_nested`, the first fn with the 3-deep if-with-branch-let shape, undercounted the outer merge and shifted downstream vids, breaking the whole-module mic@3 FLIP). **Guard follow-up (post-landing blind adversarial review, same day):** `0b5f489`'s initial permit-guard `nb_region_while_carries_narrow` recursed into the while body with the FULL scanner (which also walks the `if`-arm), so `while{ if{ while{ narrow+=1 } } }` (if-WRAPPED inner while) was over-permitted — a fail-closed→silent-wrong downgrade (got=2 want=6) the 41 smokes did not cover. A direct-while-only scanner (`nb_body_while_carries_narrow_direct`, no `if`-arm) re-closes it as fail-closed; permanent smokes assert the refusal (i8/i16/i32) and the direct-nested cases still run correct. **DIRECT** nested-while carry (any width/depth, overflow) is DONE; **if-wrapped** inner-while and the pre-existing **i64 if-in-loop** carry-drop (`while{ if{ x+=1 } }` → got=1 want=3, unguarded generic path — recorded as `I64_IF_IN_WHILE_GAP_NOTE` in the smoke, NOT hidden) stay OPEN, both closed by the same PHASE C follow-up: extend the promotion to carry through if-regions (mind-ssa + mind-self-host, single-traversal count↔emit lockstep, mirror lower.rs exactly). Net-verified: mic3_flip byte-identical (506438 B), 41/41 front-end construct smokes, PRIMARY+ORACLE byte-identical (RI-E1 seed 38b949ac), pure-MIND (no src/). DIRECT narrow-int loop-carry surface COMPLETE; if-region carry = PHASE C. **PHASE C plan (architecture pass done — the remaining if-region gap, sub-stepped):** the native loop-carry is TWO-PASS (emit-side promote `nb_while_carry_nonassign`:23386 → `nb_carry_promote_inner`:23432; count-side `nb_count_carried_other`:25055) and the pass-to-pass DESYNC is the root of BOTH prior regressions (c27a766, 0b5f489). Both extension points handle only top-level `ast_assign` + DIRECT `ast_while` — neither has an `ast_if` arm, which is why `while{ if{ x+=1 } }` drops the i64 carry (→1) and `while{ if{ while{} } }` is fail-closed. Hand-mirroring the if merge slot (`nb_if_stmt_merged`:24234 `merge_base`/`nb_rebind_merges`:24329) a THIRD time WOULD repeat the desync, so the fix is sub-stepped: **(A)** unify count+emit into ONE `Mode::{Count,Emit}` traversal (single id-mint chokepoint, `ssa_id→slot` map built in Count / read-only in Emit) landing the EXISTING assign+direct-while shapes ONLY — pure de-desync, zero new capability, gate = mic3_flip + keystone byte-identical + reseed; **(B)** add the `ast_if` arm to the unified traversal for `while{ if{ assign } }`, post_id pulled from the SAME traversal that emits it — falsifiable test: Count frame-slot count + full minted-id sequence == Emit; **(C)** compose B's if-descent with the while-nest promotion for `while{ if{ while{} } }`, relax the a4bd03c `nb_body_while_carries_narrow_direct` guard for the now-handled shape; then flip the smoke fixtures (`self_host_narrow_param_smoke.py` 231-239 refuse→run, resolve `I64_IF_IN_WHILE_GAP_NOTE`:252). Prerequisite for (A)'s scope-map-diff detector: `nb_count_stmt` assign-arm:25241 must rebind mutated names into the count env `clets` (currently only the if-arm rebinds merged names) — a shared-path change that must be proven byte-neutral for the ~1100 self-host fns before reseed. Oracle to mirror EXACTLY (id-order + slot-layout): lower.rs `last_region_exit_rebindings`:9682, threaded at if-then 5675 / if-else 5894 / while-body 6725. **Sub-steps A + B LANDED (2026-07-22):** A (`41d98e7`) unified the two carry passes into one Mode traversal — count IS the emit traversal's own record count, so the desync class behind c27a766/0b5f489/FIX#229 is retired *by construction* (lockstep smoke proves Count==Emit id-sequence). B — `while{ if{ assign } }` single-branch carry now runs correct for i8/i16/i32/i64 (+ overflow) and two-different-params (`if{x+=1}else{y+=1}`→22); post_id derived from the shared traversal (`merge_base = total − nmerged`), no re-derivation. A blind adversarial review caught — and this change fixed before landing — a NEW leak B first introduced: the single-branch XOR filter used a NON-recursive scanner, so a NESTED sibling-branch write was invisible (`while{ if{x+=1} else { if{x+=5} } }` wrongly promoted x single-branch, dropping the else's nested write → exit 7 want 12; base was fail-closed). Fix = `nb_block_writes_rec` recurses into nested if+while, fail-closing when the sibling writes the var at ANY depth (depth-3 probes → 0B; per-var so a sibling writing a *different* var still carries). **Straight-line both-branch-same-var FIXED (2026-07-22):** `if{x+=1}else{x+=2}` (x=5) now returns 7 (was 2). Root cause was a branch-ISOLATION defect (NOT the loop-carry): the else block lowered with the let-env at its post-THEN state (append-only, last-match-wins), so the else's read of a var the then rebound resolved to the then's fresh slot-0 rebinding → `0+2`. Fix = snapshot the let-env at the branch fork (post-cond, pre-then) and restore before lowering the else, in BOTH if-merge emitters `nb_if_value_merged` (value-block route, which the repro actually hits — a trailing-assign block is a value block) and `nb_if_stmt_merged` (stmt-block route); then-side merge stores run before the restore. Blind-reviewed: 43 if-shapes run on base vs fix, ZERO correct-on-base→wrong-now, 11+ shapes repaired. Byte-identity held (main.mind uses only disjoint-var ifs → its own compile byte-identical). **`else if` chains FIXED (2026-07-22):** `parse_if` had NO `else if` case — it unconditionally called `parse_block` (which expects `else { block }`), so `else if COND {…}` mis-parsed into a malformed AST → always-final-arm (`if a{1} else if b{2} else{3}`: a=0,b=1 gave 3 not 2; a=1 gave 3 not 1). Fix (new `parse_if_else_tail` helper, parser-only, zero new emit code): `else if` now desugars to the working explicit `else { if … }` block form and emits BYTE-IDENTICAL ELF to it — verified across 2/3/4-level chains, value-if `let w = if…else if…`, and arms-with-lets, every one byte-identical + correct-arm-selected. main.mind's 6 `else if` occurrences are all COMMENTS (not code), so its own self-compile is byte-identical (reseed 5bf5e7bf purely because parse_if grew). Permanent smoke `self_host_else_if_smoke.py`. **Sub-step C LANDED (2026-07-23) — the i64 if-region loop-carry fail-OPEN is CLOSED, all shapes fixed PROPERLY (zero new fail-closed guards needed):** an empirical 20-shape battery (ELF-run vs independent Python refs) found 11 fail-OPEN shapes on base — both-branch-same-var (`while{ if{x+=1}else{x+=2} }`→7 want 11), if-in-if to depth 3 (`while{if{if{x+=1}}}`→1 want 3), if-wrapped inner while (`while{if{while{x+=1}}}`→2 want 6, selective variant →0), sibling-nested write (i64 XN →5 want 12), mixed both+single multi-var, `for`-loop both-branch, and the straight-line outer-if-wrapped loop (`if{while{if{x+=1}}}`→0 want 3, plus `if{while{while{x+=1}}}`→0 want 6). Two composing fixes, both inside the SHARED Sub-step-A Mode traversal so count↔emit stay locked by construction: (1) `nb_if_carry_promote` now promotes a merged OUTER var assigned at ANY depth in EITHER branch (`nb_block_writes_rec` both sides), post_id = its merge phi slot (`merge_base + j`) — the region-exit incarnation (lower.rs `last_region_exit_rebindings`); sound because the branch-fork env restore makes each branch read the INCOMING value, so the XOR/sibling-write filter was purely under-promotion; (2) `nb_while_live_writes` descends into nested `if` branches + nested `while` bodies (assign targets only — a nested `let` is a region-local shadow), so the enclosing if merges vars written only via regions nested in a branch-while. All 20 loop-carry + 6 straight-line shapes now emit + run to the Python reference (permanent gate `self_host_if_region_carry_smoke.py`, wired into fast_keystone as smoke #42); base-vs-fix adversarial probes (break/continue in branch, value-if in loop, cond-reading-carry, else-if chain, cross-var reads) all correct with ZERO correct-on-base→wrong-now. Narrow (i8/i16/i32) if-wrapped-while shapes stay fail-closed via the unchanged scan-based permit guard (`nb_region_while_carries_narrow` / `nb_body_while_carries_narrow_direct`) — relaxing them refuse→run is a separate follow-up. `I64_IF_IN_WHILE_GAP_NOTE` resolved. **Two adjacent fail-OPEN holes in the same grammar neighborhood closed FAIL-CLOSED (0B refusal) in the same change (cross-family blind review):** (1) **branch-exit carry bypass** — a `break`/`continue` inside an if-branch that ALSO assigns bypasses the branch's merge-phi stores when taken, silently dropping the writes (`while{ if a==2 {x=x+100; break;} else {x+=1} }`→2 want 102; bare-`=`+break→0 want 100; write+continue→4 want 54; all base-identical) — `nb_fns_branch_exit_carry` refuses the module 0B; per-branch and empirically calibrated: `return`-in-branch (write+return→102==ref, and main.mind's early-return style depends on it) and exit-ONLY branches (merge slot retains the pre-region value, the var's true value on that path) are proven sound and stay permitted; carrying writes through an exit edge properly is a follow-up. (2) **field-store statement `p.v = 5;`** — bare `=` is an infix `op_eq` comparison in the Pratt table, so the store parsed as a DEAD `(p.v == 5)` comparison and silently dropped, fail-OPEN even at TOP level (0 want 5), not just in regions — `parse_field_assign_or_expr` (mirror of the deref-assign disambiguator) now consumes the statement and poisons it `ast_unsupported`, so EVERY emitter refuses 0B (index-store in a region already refused). Both guards can never fire during self-compile (main.mind has ZERO `break`/`continue` statements and zero field-store statements — verified by grep), so the loop stays byte-identical. Refusal + exit-control fixtures added to `self_host_if_region_carry_smoke.py`. Known pre-existing behavior documented during this pass (NOT correct block scoping — do not read this as endorsement): a branch-local `let x` SHADOW **clobbers the OUTER `x`** in the post-if env (`while{ if{ let x=99; } } return x`→99, block scoping would give 5). The native emit reproduces lower.rs exactly — lower.rs's `Node::Let` arm records branch lets via `record_then_write` (lower.rs:5621) and merges them out — so this is NOT a self-host divergence; it is a language-level scoping defect owned by mind-ssa/lower.rs, and fixing it requires changing BOTH sides in lockstep. Related: [[reference_native_elf_toplevel_assign_gap_2026_07_21]], C2 narrow-arith.
- [ ] **mindc (Rust) scoping bug: a param-shadowing `let` in a block LEAKS** (found while net-verifying the blind-verify's "gap #2", which was a FALSE POSITIVE). The verifier claimed a self-host divergence (`if x>0 { let x=5; s=x; } return s+x` self-host 10 vs "oracle 15") — but running the real mindc MLIR path returns **10, matching the self-host**: no self-host gap, it faithfully reproduces mindc. The verifier assumed proper block-scoping (15) without running mindc. The REAL finding is in `src/`: a NEW-name `let y` in a block is correctly block-scoped (reading it after the block is a compile error), yet a param-SHADOWING `let x` leaks — `if x>0 { let x=5; } return x` for f(10) returns **5 (inner)** not 10 (param). This is a Rust-compiler scoping asymmetry (src/eval/lower.rs / type_checker), NOT a self-host bug; fixing it is a `src/` change (criterion-relevant) + a reseed to keep the self-host matching. Needs a semantics decision (proper block-scoping -> 15) before the fix. Net-verify note: audit findings themselves get net-verified — this one dissolved on contact with the actual oracle.

### Open follow-ups (2026-07-21, from the param/return-wrap `6e4c809` audit)
- [x] **FIXED (2026-07-21):** Param MUTATION via assign no longer reads the stale home slot. `nb_expr`'s ident arm now consults the let-env BEFORE `resolve_param`, so a reassigned param (loop-carried `x = x + 1` / if-branch merge — bound into the let-env at its live post-slot by `nb_lets_bind`) reads that live slot; a name with no let-env binding falls through to the param home slot unchanged. Was a silent WRONG VALUE with no fail-closed signal (`fn f(x){ while c<3 { x=x+1 } return x }` for f(10) emitted a clean ELF exiting 10, not 13). Gated by `self_host_param_mutation_smoke.py` (CPU-oracle: exit == arg+iters over 5 pairs; the stale-slot bug returns arg) in `fast_keystone.sh` + CI. Byte-identity held: the self-host loop reseeded and the ORACLE leg confirms self-host output == fresh Rust output (no semantic divergence — main.mind reassigns/shadows no param).
- [ ] Minor: `frt_scan_retw` duplicates `frt_scan_ret`'s O(tokens) forward scan (compile-time cost only, zero emission effect) + inherits the pre-existing unguarded `pos+2`-at-EOF read shape shared with the dtype scan — fold into a single scan when convenient.

### Open follow-ups (2026-07-21, from the width-driver `ae3bfdf` audit)
- [x] **If-merge count/emit width asymmetry — FIXED (`6e4c809`, same commit as param/return wrap).** `nb_count_bind_merged` now inherits the true declared width (clets lookup) to match emit-side `nb_rebind_merges`, closing the count-vs-emit frame-slot asymmetry for narrow if-merged rebinds before that shape became emittable.
- [x] **Narrow-int params + return types auto-wrap — DONE (`6e4c809`).** `nb_wrap_params_w` (main.mind ~22219) is called at `nb_lower_fn:25565` right after the SysV spill, computing the real declared width via `nb_width_of_ann` and wrapping in place with `nb_wrap_rax_w`; return wrap flows `frt_scan_retw` (`-> iN {`) → `frt_lookup_width` → `lcell+72` → applied by `nb_finish_body:25392` (implicit tail) + the explicit-return arms (23632/23655) via `nb_wrap_ret_w`. Additive (main.mind's kept fns have no narrow param/return — all 7 i8/i16/i32 occurrences are comments), so self-compile byte-identical. Evidence smoke `self_host_native_narrow_paramret_smoke.py` (i8 param div-isolate, i64 controls) net-verified ALL PASS. **Narrow param carried by a TOP-LEVEL loop — now FIXED (`c27a766`):** the count-vs-emit frame desync was in the carry pre-walk — `nb_while_carry` recorded `post_id = arhs-1` and returned `arhs` (no +1) while emit mints the wrap slot at `arhs` and returns `arhs+1`; the fix mints the twin slot for narrow carried targets (i64 unchanged → byte-identical). **Still refused (kept fail-closed):** a while nested in an if (F2 nested-region carry, unrecorded), and the separate `(x as i64)+c` cast-in-binop bug below.
- [x] **Top-level straight-line i64 assign — FIXED (`b93158f`, 2026-07-22).** `let w: i64 = 100; w = w + 100;` (no loop) now emits a runnable native-ELF and runs correct (single 200 / chained 144 / selfref 18 / many 126, byte-exact vs an independent Python ref). A 35-line additive arm in `flatten_stmt_seq` mirrors eval/lower.rs's body_env rebind — `NAME = VALUE` flattens the RHS against the prior env then adds a shadow env entry re-using NAME's span (letenv_lookup last-match-wins); no dedicated Assign instr, so the mic@3 body is byte-identical to the equivalent `let w2 = w + 100`. Additive (main.mind has no top-level reassign in a kept fn — native_elf + mic3_flip byte-identical); reseeded 752495e1, PRIMARY+ORACLE green. Gated by `self_host_native_toplevel_assign_smoke.py`. **Value-if RHS FIXED (`80824ea9`, 2026-07-22):** a value-if RHS (`w = if c {A} else {B}`) now lowers through the type-7 value-if sub-case mirrored into the `ast_assign` arm (env entry re-uses NAME so later reads rebind to the merged OP_IF dst; branches flattened against the prior env still read the pre-assign binding) instead of failing closed. Single/self-referential (`w = if c {w+1} else {w}`, branches read pre-assign w)/chained (2nd value-if reads 1st's merged w) all emit runnable native ELF + run correct vs an independent Python ref, mic@3 byte-identical to the Rust `--emit-mic3` oracle; an unsupported branch construct (`break`) REFUSES fail-closed. Self-ref + chained + fail-closed-control regression coverage added to `self_host_native_toplevel_assign_smoke.py` (2026-07-25, smoke-only, no main.mind change → no reseed). See [[reference_native_elf_toplevel_assign_gap_2026_07_21]].

### Open follow-ups (2026-07-21, from the `1372c4c` audit)
- [x] **DONE (2026-07-21):** all 14 additive selftest smokes (the C4 tensor ops + type-checker rule ports +
  narrow-int/f32/div/mod/arena-headroom) are now enforced in **BOTH** `fast_keystone.sh` (18 `chk` lines) AND the
  CI `mindcraft_self_host` job (new "Self-host ADDITIVE selftest gates" step, `MINDC_SO` set → fail-closed, never
  SKIPs). Closes the gap where these additive `selftest_*` exports (not reached during self-compile, so uncovered by
  the LOOP / native-ELF byte-identity gates) could regress CI-green.
- [ ] Nice-to-have: port `self_host_native_scalar_f32_smoke.py` + `div_shift_cmp_edge_smoke.py` to `resolve_so()` so
  they BUILD the `.so` when `MINDC_SO` is unset instead of soft-SKIPping — no longer a live vacuity (both CI and
  fast_keystone always set `MINDC_SO`), just robustness for a bare manual run.
- [ ] SOTA-speed method (this is where **MIND research** comes in): point the evolutionary
  search at the perf-critical parts (deterministic reduction schedule #58, GEMM/int-dot tiling #47, register
  allocation for C6) with fitness = speed GATED by keystone byte-identity — the novel edge is *codegen optimized by
  evolutionary search under a hard determinism constraint*. A determinism-constrained compile-speed search campaign is the live MIND-research instance of this method.

## PHASE D — No default path needs the external toolchain
**Order of D and E (decided 2026-11-26).** The July text orders D before E, but it names finish line (a)
before finish line (c); the two did not agree. The decision: the Rust-free `mindc` is native first. The
path to finish line (a) does not wait for the MLIR route or for C6: the shipped toolchain becomes the
pure-MIND binary (E2) when the front end and the driver work above are done. MLIR and LLVM are not
removed. After Rust independence they are an option of the Rust-free `mindc`: a backend that the user
selects, and only that option needs the external LLVM tools. So the MLIR route moves into pure MIND as
well (D3). Until the pure-MIND emitter gives the same output on the corpus, the Rust source stays in the
repository as the builder of that option only; the archive step (E1) waits for D3, and E2 does not. D1
and D2 mean that no default path needs MLIR or LLVM; finish line (c), the fastest default
path, stays gated on C6.
- [ ] **D1** No default build path needs the MLIR route (12,753 LOC of Rust in July; `src/mlir` has 14,715
  physical lines today) or the LLVM 17/18 + clang dependency (after C). The MLIR route and LLVM stay an
  option that the user selects; D3 moves the route into pure MIND.
- [ ] **D2** Confirm zero external binaries (`as`/`ld`/`clang`) in any default build path (only the MLIR
  option calls them)
- [ ] **D3** The MLIR route as an option of the pure-MIND `mindc` (added 2026-11-26): a pure-MIND MLIR
  text emitter and the driver step that calls the external tools. The `emit_mlir_*` functions of
  `main.mind` exist today only as a self-test export. *Gate:* the same MLIR text as the Rust route on the
  corpus. *Unblock:* none to start; E1 waits for this item.

## PHASE E — Delete the Rust compiler
- [ ] **E1** Archive the Rust `mindc` (as `src/native` was): 150,927 non-test lines (185,012 physical) in
  347 files at `e539b176` (80,268 LOC in July)
- [ ] **E2** Shipped toolchain = the self-hosted pure-MIND binary. **Now "100% Rust-independent" is true.**
- [ ] **E3 (gate retirement — do it IN the E1 change, or the scaffolding calcifies)** — delete `oracle-parity`, re-anchor keystone/smokes to a frozen self-hosted stage, update the claim gate. See *Gate lifecycle* below.

## Gate lifecycle — scaffolding vs. wedge (explicit retirement condition)
> Added 2026-07-28. The byte-identity apparatus is **not one gate — it is two gates with
> opposite lifecycles.** Failing to say so is how transitional scaffolding hardens into
> permanent architecture out of habit. This section pins which parts are temporary-by-design
> and the exact condition that retires them, so they are dismantled on purpose.

The apparatus exists because the compiler today has **two emitters separated by a language
boundary** — the Rust `mindc` and the pure-MIND self-host front-end (`examples/mindc_mind/main.mind`).
Two emitters that cannot share code can only be kept in agreement by an external protocol that
hash-compares their outputs. That protocol is a **symptom of the boundary, not a feature of the
product.** Decompose it — and to tell the two halves apart, apply the **one-line test: would this
check still make sense if the compiler had only ONE emitter?**

**A. Two-emitter AGREEMENT checks — SCAFFOLDING. Retire at Phase E1. (One-emitter test: NO.)**
- `oracle-parity` (the 23 self-host arms byte-match their Rust oracle arm) — a direct
  Rust-emit == MIND-emit comparison; meaningless once the Rust emitter is gone.
- keystone / native-ELF / MLIR-text smokes **as anchored on the Rust-produced oracle**
  (`testdata/native_elf_oracle/`) — i.e. "MIND-emit == the reference the Rust path produced."
- **Retirement condition (E1):** when the Rust `mindc` emitter is archived (E1) there is no
  second emitter to disagree with. `oracle-parity` is **DELETED**. The keystone/smokes do not
  vanish — they **re-anchor** from the Rust oracle to a *frozen prior self-hosted stage*,
  converting from "agree with Rust" to "**stage-N reproduces stage-N+1**": the ordinary
  self-reproduction fixed point every bootstrapping compiler keeps (gcc/rustc 3-stage). That
  surviving check is **not** scaffolding — it is the determinism invariant, and it stays.
- **Owner action, all in the E1 change:** (a) delete the oracle-parity job; (b) re-freeze the
  native-ELF oracle from the last *self-hosted* stage, not the Rust one; (c) update the claim
  gate. If E1 lands without (a)–(c), the scaffolding has calcified — treat that as a defect.
- **Maintenance rule — keep the retirement list current (this section applied to itself).**
  E1 is multi-year (the claim gate puts C6/GPU on the tail), and set A **keeps growing** — every
  new self-host construct adds a two-emitter agreement arm (e.g. `self_host_if_region_carry_smoke.py`
  #42 landed this week). **Any new check added to A must be added to E3's deletion list in the same
  change that adds it to CI.** Otherwise A accretes for years unrecorded and E1 becomes a large,
  scary, therefore-perpetually-deferred deletion — the exact calcification this section exists to
  prevent, one level up. The retirement list stays cheap to act on only if it is never allowed to
  fall behind CI.

**B. Cross-SUBSTRATE identity — the WEDGE. PERMANENT, never retires. (One-emitter test: YES.)**
- x86 == aarch64 == GPU byte-identical output + the 15-canary run-to-run determinism gate. GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).
  This has nothing to do with the two-emitter split; it exists in a single-emitter world and
  is the product differentiator (bit-identical output across substrates + a tamper-evident
  evidence chain). **Do not conflate B with A.** When A retires at E1, B is exactly as
  load-bearing as before — 0% of B is scaffolding.

**What retirement does NOT cost — determinism and compilation speed are both preserved.**
- **Determinism is untouched.** It was never *provided* by the two-emitter agreement gate —
  that gate only checked that two emitters *agreed*. Determinism is provided by (B) the
  permanent cross-substrate + 15-canary run-to-run gates and by the surviving
  stage-N==stage-N+1 self-reproduction fixed point. All three outlive E1. Retiring A removes
  a **redundancy, not a guarantee.**
- **Compilation speed is untouched by gate retirement** — the gate is CI *verification*, not
  compiler *codegen*; deleting it changes nothing the shipped `mindc` executes (it slightly
  speeds CI up). The genuine speed constraint is a **separate, already-pinned invariant**:
  taking MLIR/LLVM off the default path (Phase D) stays gated behind **C6** (the MIND optimizing
  backend) so that independence never trades away LLVM `-O3`; MLIR and LLVM stay an option.
  **Do not conflate "retire the two-emitter gate" (free, any time after E1) with "take LLVM off the
  default path" (gated on C6).** Both keep speed; only the second could lose it if sequenced before
  C6 lands.

### Bootstrap seed-advance policy (two-hop pure-MIND advance; no silent reseed)
> Added 2026-10-17. Binds the next advance of the frozen seeds
> (`examples/mindc_mind/testdata/selfhost_loop{,_bounded}/`) and every one after it.

The frozen `stage1.elf` is the checked-in stage0 of the surviving **stage-N reproduces
stage-N+1** fixed point above. How it advances decides whether the pure-MIND seed chain stays
continuous, so the rule is fixed here rather than chosen by whoever runs the advance.

1. **The next seed advance is a TWO-HOP pure-MIND advance:**
   `python3 examples/mindc_mind/self_host_loop_smoke.py --advance --hops 2`.
   - Hop 1: the OLD frozen seed compiles the current source into `stage1`. `stage1` is the new
     compiler built with the OLD codegen, so when the source changes codegen `stage1 != stage2`
     is expected. `stage1` is an intermediate and is **never published**.
   - Hop 2: `stage1` compiles the same source into `stage2`; `stage2` compiles it into `stage3`.
   - **Publish `stage2` only once `stage2 == stage3`**, and only when a fresh Rust oracle on the
     same source emits exactly `stage2`. Otherwise nothing is written.
   - Every stage descends from the previous pure-MIND compiler, so the seed chain is unbroken
     and the trusting-trust surface does not grow. The receipt records `advance_hops 2`,
     `intermediate_stage1_sha256`, `published_stage stage2` and a computed
     `seed_chain` row from the root `abb0622b` to the published seed, verified by
     `--verify-chain`.
2. **Why two hops and never three.** `stage1` and `stage2` are two compilations of the same
   source. If the old seed compiled it correctly they are the same compiler, so
   `stage1(src) == stage2(src)`, i.e. `stage2 == stage3`. A codegen change explains
   `stage1 != stage2`; nothing legitimate explains `stage2 != stage3`. That is a miscompile or
   nondeterminism, and a third hop would launder it into the seed. `--hops` accepts `1` or `2`
   only.
3. **One hop stays the default and stays strict.** Plain `--advance` still requires
   `stage1 == stage2 == stage3` and refuses a codegen change. When the refused shape has
   `stage2 == stage3`, its message names `--advance --hops 2` as the next step.
4. **Never a silent `--reseed`.** Minting the seed from the cargo-built `.so` (`--reseed`) is
   allowed only as a **disclosed, reviewed exception**, for a source the old seed cannot compile
   at all (hop 1 fails, so no pure-MIND advance can start). The change that commits it says so
   in its message and is reviewed on that basis, and its receipt's `seed_chain` row records,
   verbatim from `examples/mindc_mind/_selfhost_loop_reseed.py`:
   "the pure-MIND seed chain is broken for that hop".
   A reseed used to get past a codegen change that `--advance --hops 2` would accept violates
   this policy.
5. **Order for the two fixtures.** Advance the DEFAULT seed first, in two hops. Then re-bless the
   bounded seed with `self_host_bounded_profile_smoke.py --bless`, which derives it from the
   frozen default seed and requires the derived seed to reproduce itself. After step 1 that
   default seed already carries the new codegen, so one pure-MIND derivation is enough. Blessed
   from the OLD default seed, the bounded seed is the old-codegen intermediate and fails its own
   fixed-point check.
6. **At E1** the Rust oracle leg of `--advance` is set-A scaffolding and retires with the Rust
   emitter. The two-hop rule stays. The E1 change must name the second independent witness that
   replaces the oracle; an advance never publishes on a single witness.

---

## Claim gate (what each milestone lets us say — honestly)
| Milestone | Truthfully claimable | ETA (July 2026 estimate) |
|---|---|---|
| **Phase A** | "compiler self-hosts, Rust+LLVM out of the loop (integer subset)" | today, **if the image runs** |
| A → real bootstrap, MLIR external | "self-hosting compiler" (LLVM caveat) | 3–6 mo |
| Phase B+C | "Rust-free & LLVM-free for the full language" (LLVM-free on the default path; MLIR and LLVM stay an option) | 6–18 mo |
| Phase C6/C7 + E | **literal "100% Rust-independent, SOTA"** | multi-year (C6/GPU are the tail) |

Until Phase A closes with a **runnable** stage1==stage2, the only honest public claim is:
*"the pure-MIND compiler emits a byte-identical native ELF of itself."*
