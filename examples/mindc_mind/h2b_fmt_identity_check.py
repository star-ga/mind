#!/usr/bin/env python3
"""H2b layout-only format identity: --emit-ir and --emit-mic3 byte-identity.

A file may be formatted only when its diff is layout-only AND
`--emit-ir` + `--emit-mic3` under one mindc are byte-identical for the
pre-format and post-format bytes. This gate re-measures that proof for the
pinned fifteen-file formatted set (thirteen of H2b, a branch program and one program of the
record-array gate), against the committed base bytes.

Files that cannot produce IR under any available composition are NOT formatted
(restored to parent bytes and pinned in testdata/h2b_exclusion_pins.json);
this gate refuses to count a refusal / equal-error pair as identity.

Red mutant:
  --mutant-diverge  rewrite one literal in the current file before comparing,
                    so IR/mic3 must differ and the gate must FAIL
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = "93238e8e"
# Compositions that cannot emit IR are excluded from the formatted set; listed
# here so a future attempt is measured explicitly rather than silently skipped.
IR_REFUSAL_EXCLUSIONS = {
    "examples/mindc_mind/source_note_driver.mind",
    "examples/mindc_mind/string_escape_driver.mind",
}

# These fourteen files are outside the formatted set. The formatting rule kept main.mind out of the formatted set.
# The seven seed-batch entries (S6b, S6a, #289) are semantic std edits or new test
# files made after the H2b base.
# The formatted set is the pinned manifest, not a git-diff walk.
PINNED_FORMATTED_LIST = "examples/mindc_mind/testdata/h2b_fmt_identity_files.txt"
SEMANTIC_EDIT_EXCLUSIONS = {
    "std/sha256.mind": (
        "seed batch: S6b b8f15059 format, then #289 8c94109e bounded scratch, "
        "sha256_checked and the trapping legacy entry (a semantic edit)"
    ),
    "std/toml.mind": (
        "seed batch S6b 64e105d6: the toml depth cap gets its own name (semantic edit)"
    ),
    "std/iouring.mind": (
        "seed batch S6a 697dff69: bounded completion waits (semantic edit)"
    ),
    "tests/sha256_allocation_kat.mind": ("new file from #289 8c94109e; no BASE bytes"),
    "tests/sha256_legacy_kat.mind": ("new file from #289 8c94109e; no BASE bytes"),
    "tests/sha256_memory_kat.mind": ("new file from #289 8c94109e; no BASE bytes"),
    "tests/sha256_repeated_kat.mind": ("new file from #289 8c94109e; no BASE bytes"),
    "examples/mindc_mind/testdata/native_alloc_bounded/oom_exit.mind": (
        "allocator stage of 0.10.5: the user call returns 0 and the fixture takes its own branch (a semantic edit)"
    ),
    "tests/open_error_kat.mind": (
        "new file from main #290 (fcb44b97), taken by the main merge; it has no "
        "BASE bytes, so there is no pre/post-format identity to measure"
    ),
    "examples/mindc_mind/main.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); C2FIX5_20261024 (private re-bless note); "
        "IR 6a53b0d50df529024244b7af252167624c1a849c413ac43f2f4792eaecbbfa2c -> "
        "6d79644658c801952e042b851a5b6f0fa48769d050ed2edc399ff6170d1cc93a; "
        "mic3 48f2e466cebca4f6bfab82679e63c446b4e8591658b43e663a9265155c9f1b85 -> "
        "c5ad7f2e629e34f143717ab81b4be8514811259613449f13a6bf574251363e5c"
    ),
    # Edits after BASE that add or remove code or attributes (none is
    # layout-only). The std crypto/TLS files are main's #346 successors of the
    # branch's early join; std/ecdsa_p256.mind is that join itself.
    ".arch-mind/rules.mind": (
        "arch-mind rules, not a source module: main #351 59ac0915 adds the "
        "procgroup_sys OS-effect module row, 4687e3a4 the posix_sys row (semantic)"
    ),
    "std/async.mind": ("590dcfce private seed helpers prefixed: 7 renamed lines (semantic edit)"),
    "std/blas.mind": ("590dcfce private seed helpers prefixed: 3 renamed lines (semantic edit)"),
    "std/cli.mind": ("590dcfce private seed helpers prefixed: 12 renamed lines (semantic edit)"),
    "std/regex.mind": ("590dcfce private seed helpers prefixed: 4 renamed lines (semantic edit)"),
    "std/tui.mind": ("590dcfce private seed helpers prefixed: 54 renamed lines (semantic edit)"),
    "std/ecdsa_p256.mind": ("05d75b6d X.509/TLS join: +97/-1 code lines (semantic edit)"),
    "std/fs.mind": ("1c7b7c33 append mode for std.fs: +24 code lines (semantic edit)"),
    "std/x25519.mind": (
        "d55ec364 fmul copies through gf_copy16; gf_copy16_from_t removed, -10 code lines "
        "(semantic edit)"
    ),
    "std/posix.mind": (
        "4687e3a4 raw syscalls moved to std.posix_sys; #[protection] on the "
        "signal, fdopendir and readdir decisions (semantic edit)"
    ),
    "std/rsa_pss.mind": ("main #346 46a9c328: public EMSA-PSS check, +107/-47 (semantic edit)"),
    "std/tls13_finished.mind": ("main #346 46a9c328: +134 code lines (semantic edit)"),
    "std/tls13_handshake.mind": (
        "main #346 46a9c328: client handshake moved to std.tls13_client, "
        "+15/-276 (semantic edit)"
    ),
    "std/tls13_record.mind": (
        "main #346 46a9c328: #[protection] on tls13_record_open (semantic edit)"
    ),
    "std/x509.mind": (
        "main #346 46a9c328: path validation split into x509_* modules, +49/-700 "
        "(semantic edit)"
    ),
    # 0.10.3 train edits (lane commits, landed in the release commit 8db067a1).
    # The three std files change comment text, not layout: e9e0b363 rewords a
    # second line-start `// std/<x>.mind` comment line, which the seed
    # module-bound scan reads as a module bound.
    "std/chacha20_poly1305.mind": (
        "e9e0b363: the line-start `// std/sha256.mind` comment line is reworded so the "
        "seed module-bound scan reads one bound (comment text edit, not layout)"
    ),
    "std/mlkem768.mind": (
        "e9e0b363: the line-start `// std/hkdf.mind` comment line is reworded so the "
        "seed module-bound scan reads one bound (comment text edit, not layout); "
        "ML-KEM-768 hardening: mask select, branch-free encode, multiply-shift reduction and "
        "scratch wipe (semantic edit)"
    ),
    # Scratch release of 19 Dec 2026: every scratch buffer of these std crypto and
    # TLS modules is zeroed and released on one exit per function (semantic edit).
    "std/aes_gcm.mind": ("scratch wipe and release, branch-free GHASH (semantic edit)"),
    "std/hkdf.mind": ("scratch wipe and release (semantic edit)"),
    "std/keccak.mind": ("scratch wipe and release (semantic edit)"),
    "std/sha512.mind": ("scratch wipe and release (semantic edit)"),
    "std/x509_p384.mind": ("scratch wipe and release, one verify workspace (semantic edit)"),
    "std/tls13_keyschedule.mind": ("scratch wipe and release (semantic edit)"),
    "std/tls13_client_hello.mind": ("scratch wipe and release, single-exit helpers (semantic edit)"),
    "std/x25519mlkem768.mind": (
        "e9e0b363: the line-start `// std/mlkem768.mind` comment line is moved off the "
        "line start so the seed module-bound scan reads one bound (comment text edit)"
    ),
    # 0.10.9: edits of data programs and of two std modules (none is layout-only).
    "examples/mindc_mind/testdata/native_record_array/reference_u8.mind": (
        "51d4187b: the number 300 of a u8 element is written `300 as u8` (semantic edit)"
    ),
    "examples/mindc_mind/testdata/native_record_array/u8_copy_out.mind": (
        "51d4187b: the number 300 of a u8 element is written `300 as u8` (semantic edit)"
    ),
    "examples/mindc_mind/testdata/native_record_array/u8_direct_loop.mind": (
        "51d4187b: the number 300 of a u8 element is written `300 as u8` (semantic edit)"
    ),
    "tests/selfhost_gaps/prec-add-bitand.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "tests/selfhost_gaps/prec-add-bitor.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "tests/selfhost_gaps/prec-add-shift.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "tests/selfhost_gaps/prec-mul-bitand.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "tests/selfhost_gaps/prec-samebit-or-and.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "tests/selfhost_gaps/prec-shift-mul.mind": (
        "d1a457f7: the grouping of the two operators is written with parentheses (a token edit)"
    ),
    "std/io.mind": (
        "b72eaed8: a count below 0 ends the program, by std_bounds_count of std.arena (semantic edit)"
    ),
    "std/ring.mind": (
        "0f1fd023, bf29d520: ring_write asks for room before it reads a byte (semantic edit)"
    ),
    "examples/detmath_kat/main.mind": (
        "675db451: the private detmath kernel copies are removed for `import std.detmath`, "
        "+77/-362 (semantic edit)"
    ),
    "std/detmath.mind": (
        "3f299672: reduce_arg subtracts each part of pi/2 once (pio2_1t removed) and seven "
        "sin/cos kernel coefficients get the right digits, +10/-12 (semantic edit)"
    ),
    "examples/mindc_mind/selfhost_driver.mind": (
        "3129845c: nb_report_unsupported reports the extern ABI refusal first, "
        "+4 code lines (semantic edit); 7c08586c: nb_diag_generic drops the "
        "back-end advice of the generic text, -20 code lines (semantic edit)"
    ),
    "std/net.mind": (
        "0.10.4: the integer literal arguments of the net extern calls are i32, "
        "+17/-17 (semantic edit)"
    ),
    "examples/mindc_mind/selfhost_argv_driver.mind": (
        "0.10.4: the standalone argv driver skips the self-mode input magic of the "
        "compiler source, +12/-1 (semantic edit); 0.10.6: it compiles by the stage entry, "
        "as the stdin driver, so its image has the same note, +1/-1 (semantic edit)"
    ),
    "examples/mindc_mind/check_driver.mind": (
        "b7a0292e: the report joins the rule pass ckr_pass (check_rules.mind) before "
        "typecheck, +1/-1 code line (semantic edit); standalone --emit-ir refuses it "
        "at BASE and at HEAD (E2003 push_i64: it is a tail of main.mind)"
    ),
    # Main #383 e3b01d11 lint-warning fixes: renamed bindings, `let mut` plus
    # reassignment for shadowed lets, an unused import dropped (code edits).
    "examples/autodiff_demo.mind": ("main #383 e3b01d11: snake_case gradient bindings"),
    "examples/bimap_currency/main.mind": ("main #384 1e1167b4: shadowed lets -> distinct names"),
    "examples/bimap_pairs/main.mind": ("main #383 e3b01d11: shadowed lets -> reassignment"),
    "examples/compliance/audit_report.mind": (
        "main #383 e3b01d11: unused std.tensor import dropped"
    ),
    # 2026-11 historical-status header rewrite: comment lines, not a layout-only format.
    "audits/native-direct-2026-10-20/const_no_semicolon.mind": ("header comment rewrite (comment edit)"),
    "audits/native-direct-2026-10-20/duplicate_const.mind": ("header comment rewrite (comment edit)"),
    "audits/native-direct-2026-10-20/extern_swallow.mind": ("header comment rewrite (comment edit)"),
    "audits/native-direct-2026-10-20/loop_copy.mind": ("header comment rewrite (comment edit)"),
    "examples/fft_q16.mind": ("main #383 e3b01d11: snake_case loop bindings"),
    "examples/hello_stdlib.mind": ("main #383 e3b01d11: shadowed lets -> `let mut` + reassignment"),
    "examples/lorenz_q16.mind": ("main #383 e3b01d11: snake_case parameter bindings"),
    "examples/mindc_mind/native_emission_context.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); "
        "base emit refuses ndl_plan at line 30"
    ),
    "examples/mindc_mind/native_libc_binding.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); "
        "base emit refuses nb_cabi_free at line 1814"
    ),
    "examples/mindc_mind/native_libc_io.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); "
        "base emit refuses nb_cabi_build at line 306"
    ),
    "examples/mindc_mind/native_scoped_source_image.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); "
        "base emit refuses lex at line 19"
    ),
    "examples/mindc_mind/native_source_image.mind": (
        "C2fix4 99fa1ac2; REBLESS_C2_20261024 (private re-bless note); "
        "base emit refuses nsa_code_size at line 72"
    ),
}

# Audit of 1 Dec 2026 (dce53b07): header comments only; an outside source
# reference became neutral wording. Not a format edit: no layout identity.
_AUDIT_20261201_COMMENT_EDITS = [
    "tools/mindfuzz/seeds/scalar_arith.mind",
    "tools/mindfuzz/seeds/scalar_accum.mind",
] + [
    f"tests/mindfuzz_cross_substrate/staged/scalar_{k}_step00{i}.mind"
    for k in ("arith", "accum")
    for i in range(7)
]
SEMANTIC_EDIT_EXCLUSIONS.update(
    {p: "audit 1 Dec 2026: header comment only, not a format edit" for p in _AUDIT_20261201_COMMENT_EDITS}
)

# Public-text pass of 1 Dec 2026: comment edits only (an outside citation became
# neutral wording, a determinism line names CPU, GPU, TPU and NPU). Not format
# edits: the code tokens are unchanged, so there is no layout identity to measure.
_PUBTEXT_20261201_COMMENT_EDITS = [f"examples/{p}.mind" for p in (
    "anthropobrot collatz columnar/tiled_fold cos_dottie distribution-crossisa/distribution_interp_f64 galperin_pi gauss_collapse grammar_mask/main "
    "mandelbrot mandelbrot_strict quant/american_binomial/main quant/barrier_analytic/main quant/black_scholes/main quant/bond_curve/main "
    "quant/crr_binomial/main quant/greeks_higher_order/main quant/implied_vol/main quant/implied_vol_surface/main quant/monte_carlo_gbm/main "
    "quant/portfolio_risk/main remizov_solver").split()]
SEMANTIC_EDIT_EXCLUSIONS.update(
    {p: "public-text pass 1 Dec 2026: comment text only, not a format edit" for p in _PUBTEXT_20261201_COMMENT_EDITS}
)

SEMANTIC_EDIT_EXCLUSIONS["examples/mindc_mind/testdata/native_cf/shadow_scopes_ssa.mind"] = "23 Dec 2026: the type of its note in the first lines is 2 (comment text)"
# 23 Dec 2026: number types written (code edits), and the first line of an example that does not build (comment text).
SEMANTIC_EDIT_EXCLUSIONS.update({f"examples/{p}.mind": "23 Dec 2026: number types or first line written (text edit)" for p in (
    "cnn_classifier fft_signal policy tiny_edge_model compliance/auditable_model remizov_benchmark remizov_feynman remizov_gpu remizov_inverse remizov_solver "
    "remizov_verify zoo/conv_classifier zoo/linear_regression zoo/logistic_classifier zoo/mlp_mnist zoo/transformer_block").split()})
SEMANTIC_EDIT_EXCLUSIONS["examples/mindc_mind/native_dynamic_allocator.mind"] = "aea25515: a list for each size below 1024 bytes too (semantic edit)"
SEMANTIC_EDIT_EXCLUSIONS["std/process.mind"] = "23 Dec 2026: the signal, wait and capture-pipe rules (semantic edit)"
SEMANTIC_EDIT_EXCLUSIONS.update({f"std/{m}.mind": "24 Dec 2026: the range checks (semantic edit)" for m in (
    "aes_gcm", "arena", "hkdf", "hpack", "http", "http2_frame", "io_canon", "json", "keccak", "map", "sha512", "string", "tls13_keyschedule", "vec")})
SEMANTIC_EDIT_EXCLUSIONS.update({f"examples/mindc_mind/testdata/{p}.mind": "24 Dec 2026: the row says what each engine gives now (semantic edit)" for p in (
    "native_cf/mlir_shadow_exit_carry", "native_misc/a8_const_narrow_u8", "native_misc/a8_const_nosemi", "native_misc/a8_refuse_const_assign")})
SEMANTIC_EDIT_EXCLUSIONS.update({f"tests/selfhost_gaps/{p}.mind": "23 Dec 2026: moved out of never_wrong/, no text change" for p in (
    "bin_lit_return_1", "hex_lit_mask_1", "hex_lit_return_1", "oct_lit_return_1")})


def mindc() -> str:
    bin_path = os.environ.get("MINDC_BIN") or os.environ.get("MINDC")
    if not bin_path:
        raise SystemExit("h2b_fmt_identity: MINDC_BIN is required")
    return bin_path


SEMANTIC_EDIT_EXCLUSIONS.update({f"tests/selfhost_gaps/{p}.mind": "24 Dec 2026: a result or a variable has the type of its value (semantic edit)" for p in (
    "deep-combos_5", "deep-combos_6", "deep-combos_7", "enum-explicit-disc_1", "enum-explicit-disc_2", "enum-explicit-disc_3", "fallthrough-shadow_7", "mixed-prefix_8", "value-ifexpr_7")})
SEMANTIC_EDIT_EXCLUSIONS.update({
    "examples/emit_ir/main.mind": "24 Dec 2026: a push changes its record in place (semantic edit)",
    "examples/mindc_mind/testdata/native_cf/mlir_break_in_cond_vif.mind": "24 Dec 2026: both back ends build it (the note in its first lines)",
    "examples/mindc_mind/testdata/native_cf/mlir_narrow_loop_carry.mind": "24 Dec 2026: both back ends build it (the note in its first lines)",
    "examples/mindc_mind/testdata/native_misc/a8_refuse_const_compound.mind": "24 Dec 2026: the reference refuses it too (comment text)",
    "examples/mindc_mind/testdata/native_scoped_fixed/sources/R18-foreign-local-name-collision.mind": "24 Dec 2026: refused by both forms (E2001: an i64 result for an i32 parameter needs the cast)",
    "examples/mindc_mind/testdata/native_misc/a2_refuse_src_unannotated.mind": "24 Dec 2026: the value of a cast (semantic edit)",
})

PINNED_COUNT = 15


def walk_mind_files() -> set[str]:
    """The committed git-diff walk BASE..HEAD, minus both exclusion sets.

    Only paths that have BASE bytes: modified, renamed or type-changed. A file
    added after BASE (or deleted since) has no pre-format text, so it cannot be
    a formatting of BASE and there is no identity to measure.
    """
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=MRT", BASE, "HEAD"], cwd=ROOT, text=True
    )
    return {
        p for p in out.splitlines()
        if p.endswith(".mind")
        and p not in SEMANTIC_EDIT_EXCLUSIONS
        and p not in IR_REFUSAL_EXCLUSIONS
    }


def changed_mind_files() -> list[str]:
    manifest = ROOT / PINNED_FORMATTED_LIST
    files = []
    for line in manifest.read_text().splitlines():
        path = line.strip()
        if not path or path.startswith("#"):
            continue
        if not path.endswith(".mind"):
            raise SystemExit(f"h2b_fmt_identity: pinned entry is not a .mind file: {path}")
        if path in SEMANTIC_EDIT_EXCLUSIONS or path in IR_REFUSAL_EXCLUSIONS:
            raise SystemExit(f"h2b_fmt_identity: pinned entry is excluded: {path}")
        files.append(path)
    if len(files) != PINNED_COUNT or len(set(files)) != PINNED_COUNT:
        raise SystemExit(
            f"h2b_fmt_identity: pinned list has {len(files)} entries "
            f"({len(set(files))} distinct), want {PINNED_COUNT} distinct"
        )
    # The walk is no longer the source of the set, but it must still agree: a
    # .mind file that existed at BASE and was edited since is either pinned or
    # explicitly excluded. Equality with the 15 pinned files keeps it non-vacuous.
    walk = walk_mind_files()
    if walk != set(files):
        raise SystemExit(
            "h2b_fmt_identity: pinned set != git-diff walk minus exclusions; "
            f"walk-only={sorted(walk - set(files))} pinned-only={sorted(set(files) - walk)}"
        )
    return files


def emit_pair(compiler: str, src: bytes, stem: pathlib.Path) -> tuple[bytes, bytes]:
    mind = stem.with_suffix(".mind")
    mind.write_bytes(src)
    ir = subprocess.run(
        [compiler, str(mind), "--emit-ir"],
        capture_output=True,
        timeout=120,
    )
    mic = stem.with_suffix(".mic3")
    if mic.exists():
        mic.unlink()
    m = subprocess.run(
        [compiler, str(mind), "--emit-mic3", str(mic)],
        capture_output=True,
        timeout=120,
    )
    if ir.returncode != 0 or m.returncode != 0 or not mic.exists():
        err = (ir.stderr + m.stderr)[:300]
        raise RuntimeError(f"emit refused rcs=({ir.returncode},{m.returncode}) {err!r}")
    return ir.stdout, mic.read_bytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant-diverge", action="store_true")
    args = ap.parse_args()
    compiler = mindc()
    files = [p for p in changed_mind_files() if p not in IR_REFUSAL_EXCLUSIONS]
    if not files:
        print("h2b_fmt_identity: FAIL — no formatted files measured (vacuous)")
        return 1
    asserted = 0
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="h2b-id-") as td:
        tdir = pathlib.Path(td)
        for rel in files:
            shown = subprocess.run(
                ["git", "show", f"{BASE}:{rel}"], cwd=ROOT, capture_output=True
            )
            if shown.returncode != 0:
                failures.append(f"BASE_MISSING {rel} {shown.stderr[:200]!r}")
                continue
            old = shown.stdout
            if not (ROOT / rel).is_file():
                failures.append(f"FILE_MISSING {rel}")
                continue
            new = (ROOT / rel).read_bytes()
            if new == old:
                # A pinned file must carry a layout change, else it proves nothing.
                failures.append(f"NOT_FORMATTED {rel} is byte-identical to {BASE}")
                continue
            if args.mutant_diverge and rel == files[0]:
                # Semantic change: a comment is not enough — flip a stored
                # constant so the emitted IR/mic3 MUST move.
                for sample in (
                    b"__mind_store_i64(out, 0);",
                    b"return 1;",
                    b"let mut ok: i64 = 1;",
                ):
                    mutated = new.replace(sample, sample.replace(b"0;", b"1;").replace(b"return 1;", b"return 2;").replace(b"= 1;", b"= 2;"), 1)
                    if mutated != new:
                        new = mutated
                        break
                else:
                    # last resort: rewrite the first function body return
                    new = new.replace(b"return 0;", b"return 3;", 1)
            stem = tdir / pathlib.Path(rel).stem
            try:
                ir_a, mic_a = emit_pair(compiler, old, stem.with_name(stem.name + "-base"))
                ir_b, mic_b = emit_pair(compiler, new, stem.with_name(stem.name + "-head"))
            except RuntimeError as e:
                failures.append(f"EMIT_REFUSED {rel} {e}")
                continue
            if ir_a != ir_b:
                failures.append(
                    f"IR_DIVERGE {rel} base={hashlib.sha256(ir_a).hexdigest()[:12]} "
                    f"head={hashlib.sha256(ir_b).hexdigest()[:12]}"
                )
            else:
                asserted += 1
                print(f"[PASS] IR_IDENTICAL {rel}", flush=True)
            if mic_a != mic_b:
                failures.append(
                    f"MIC3_DIVERGE {rel} base={hashlib.sha256(mic_a).hexdigest()[:12]} "
                    f"head={hashlib.sha256(mic_b).hexdigest()[:12]}"
                )
            else:
                asserted += 1
                print(f"[PASS] MIC3_IDENTICAL {rel}", flush=True)
            print(
                f"IDENTITY {rel} IR_MIC3_IDENTICAL={ir_a == ir_b and mic_a == mic_b}",
                flush=True,
            )
    print(f"h2b_fmt_identity: files={len(files)} asserted={asserted}")
    if not failures and asserted != 2 * len(files):
        failures.append(f"ASSERTED_COUNT {asserted} != {2 * len(files)}")
    for f in failures:
        print(f"FAIL {f}")
    if failures:
        print("h2b_fmt_identity: FAIL")
        return 1
    print("h2b_fmt_identity: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
