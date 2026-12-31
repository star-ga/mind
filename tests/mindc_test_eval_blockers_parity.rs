// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc test` runs five more constructs the way the compiled build runs
//! them — the silent-wrong-result gaps this PR closes. Each program's
//! expected value is the NATIVE build's measured result (the reference;
//! never re-derived from the interpreter):
//!
//! * a module-level `for v in xs` threads its loop-carried stores (the loop
//!   used to run over a clone of the env and drop them, so an
//!   `assert total == 0` passed against a loop that had summed 6);
//! * `b.xs[i] = v` on a field declared `array<T>` writes the SHARED element
//!   run (the compiled build stores a std.vec handle there, and an alias
//!   copied out before the store sees the write: 20*10+20, not 20*10+2);
//! * `for v in b.xs` reads its elements through that same shared run each
//!   iteration, so a store ahead of the loop position is read back (12);
//! * a struct `const` is re-materialised FRESH at every use (the compiled
//!   build inlines the literal, so two uses never share one record: 121,
//!   not a leaked 131);
//! * an ambient std fn that the runtime support does NOT link
//!   (`vec_bounds_stop`) is refused by its name, as the compiled build refuses
//!   it: ambient admission is exactly the linkable surface.
//!
//! Each positive case is ONE program with a `fn score() -> i64`. The
//! interpreter leg runs it under `mindc test` with the expected score; the
//! native leg builds the same source with `fn main() -> i64 { return
//! score(); }`, runs the artifact, and reads the exit status. Every
//! interpreter leg also runs with a WRONG expected value and must FAIL: a
//! runner that passes everything cannot pass this file.
//!
//! The native leg needs the MLIR backend; without it the step is a coded
//! capability skip ([`common::gate`]), which `MIND_BENCH_REQUIRE=1` turns
//! into a failure.
//!
//! Gate: `cargo test --release --test mindc_test_eval_blockers_parity`

#![cfg(feature = "std-surface")]

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// A module-level `for v in xs` must thread its loop-carried stores: after
/// the loop `total` is the SUM (6), so a test asserting the stale pre-loop
/// value (0) fails. The loop used to run over a clone of the env, which made
/// the stale assert pass — the silent wrong result this pins shut.
const MODULE_LEVEL_FOR_EACH: &str = r#"
let xs: array<i64> = [1, 2, 3];
let mut total: i64 = 0;
for v in xs {
    total = total + v;
}
"#;

/// `b.xs[i] = v` on a field declared `array<i64>` goes through the shared
/// element run, so `before` — an alias copied out BEFORE the store — reads
/// the stored element too: 20*10 + 20.
const FIELD_ELEMENT_STORE_SHARES: &str = r#"
struct B {
    xs: array<i64>,
}

fn score() -> i64 {
    let mut b: B = B { xs: [1, 2, 3] };
    let before: array<i64> = b.xs;
    b.xs[1] = 20;
    return b.xs[1] * 10 + before[1];
}
"#;

/// `for v in b.xs` reads each element through the field's shared run at the
/// top of the iteration, so `b.xs[2] = 10` (ahead of the loop position) is
/// read back: 1 + 1 + 10.
const FOR_EACH_FIELD_STORE_AHEAD: &str = r#"
struct B {
    xs: array<i64>,
}

fn score() -> i64 {
    let mut b: B = B { xs: [1, 1, 1] };
    let mut s: i64 = 0;
    for v in b.xs {
        b.xs[2] = 10;
        s = s + v;
    }
    return s;
}
"#;

/// A struct `const` re-materialises at every use: each `bump()` starts from
/// a fresh record, so both calls answer 11 (11*10 + 11). One shared record
/// leaked the first bump's store into the second call (11*10 + 21).
const STRUCT_CONST_FRESH_PER_USE: &str = r#"
struct P {
    x: i64,
}

const ORIGIN: P = P { x: 1 };

fn bump() -> i64 {
    let p: P = ORIGIN;
    p.x = p.x + 10;
    return p.x;
}

fn score() -> i64 {
    let a: i64 = bump();
    let b: i64 = bump();
    return a * 10 + b;
}
"#;

/// `vec_bounds_stop` is a private fn of std.vec, so no build has it: calling it
/// must be refused under `mindc test`, as the compiled build refuses it.
/// The `vec_len` control is a linkable ambient name and passes.
const AMBIENT_PRIVATE: &str = r#"
fn score() -> i64 {
    return vec_bounds_stop(0) + 5;
}
"#;

const AMBIENT_VEC_LEN_CONTROL: &str = r#"
fn score() -> i64 {
    let v: Vec = vec_new();
    return vec_len(v) + 5;
}
"#;

/// std.bignum frees a record by its handle, `v as i64`: no work in a test, which holds no block.
const RECORDS_GIVEN_BACK: &str = r#"
import std.string;
import std.string_f64;
import std.bignum;
import std.bignum_text;

fn score() -> i64 {
    let a: BigInt = big_from_i64(1000000007);
    let b: BigInt = big_mul(a, a);
    let t: String = big_to_string(b);
    let digits: i64 = string_len(t);
    big_text_free(t);
    big_free(a);
    big_free(b);
    let f: String = string_from_f64(12.5);
    let g: String = string_from_f64_bits(4623226492472524800);
    return digits * 10 + string_len(f) + string_len(g);
}
"#;

/// std.rational and the parsers of std.bignum_text give their records back in the same way.
const RATIONALS_GIVEN_BACK: &str = r#"
import std.string;
import std.bignum;
import std.bignum_text;
import std.rational;

fn score() -> i64 {
    let a: Rat = rat_make(big_from_i64(6), big_from_i64(4));
    let b: Rat = rat_from_i64(2);
    let c: Rat = rat_add(a, b);
    let t: String = rat_to_string(c);
    let n: i64 = string_len(t) * 10 + rat_cmp(a, b);
    rat_free(a);
    rat_free(b);
    rat_free(c);
    let p: BigParse = big_parse("123456789012345678901234567890");
    let bits: i64 = big_bits(p.value);
    big_parse_free(p);
    return n + bits;
}
"#;

/// A place inside of a record is no block of its own: to give it back stays an error.
const PART_OF_A_RECORD_GIVEN_BACK: &str = r#"
struct P { a: i64, b: i64 }

fn score() -> i64 {
    let p: P = P { a: 1, b: 2 };
    __mind_free((p as i64) + 8);
    return p.a + p.b;
}
"#;

fn scratch(label: &str) -> PathBuf {
    let dir = common::scratch_dir("mindc_test_eval_blockers_parity").join(label);
    fs::create_dir_all(&dir).expect("create case dir");
    dir
}

fn text(out: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// Run `mindc test` on `program` plus a `parity` test asserting
/// `score() == expected`; returns `(exit code, output)`.
fn mindc_test(stem: &str, program: &str, expected: i64) -> (i32, String) {
    let path = scratch(&format!("{stem}-expect{expected}")).join(format!("{stem}.mind"));
    let src = format!(
        "{program}\n#[test]\nfn parity() {{\n    let got: i64 = score();\n    \
         assert got == {expected}, \"score\";\n}}\n"
    );
    fs::write(&path, src).expect("write test source");
    let out = Command::new(common::require_mindc())
        .arg("test")
        .arg(&path)
        .output()
        .expect("spawn mindc test");
    (out.status.code().unwrap_or(-1), text(&out))
}

/// Run `mindc test` on a MODULE-LEVEL program that asserts `total == expected`
/// behind its loop: a function does not see a module `let`, so the assert stands
/// at the module level, and a failed one fails the `parity` test.
fn mindc_test_module_total(stem: &str, program: &str, expected: i64) -> (i32, String) {
    let path = scratch(&format!("{stem}-expect{expected}")).join(format!("{stem}.mind"));
    let src = format!(
        "{program}\nassert total == {expected}, \"total\";\n\n\
         #[test]\nfn parity() {{\n    assert true, \"the module ran\";\n}}\n"
    );
    fs::write(&path, src).expect("write test source");
    let out = Command::new(common::require_mindc())
        .arg("test")
        .arg(&path)
        .output()
        .expect("spawn mindc test");
    (out.status.code().unwrap_or(-1), text(&out))
}

/// The interpreter leg for a score-based case: the right score passes, a
/// wrong one fails.
fn assert_interpreter(stem: &str, program: &str, expected: i64) {
    let (code, out) = mindc_test(stem, program, expected);
    assert_eq!(
        code, 0,
        "mindc test must pass with score {expected}:\n{out}"
    );
    assert!(
        out.contains(&format!("test {stem}::parity ... ok")) && out.contains("1 passed; 0 failed"),
        "expected the parity test to run and pass:\n{out}"
    );
    let (code, out) = mindc_test(stem, program, expected + 1);
    assert_ne!(code, 0, "a wrong expected score must fail:\n{out}");
    assert!(
        out.contains(&format!("test {stem}::parity ... FAILED")),
        "expected the wrong-score control to fail its assert:\n{out}"
    );
}

/// The native leg: build `program` with a `main` returning `score()`, run the
/// artifact, and compare its exit status with `expected`.
fn assert_native(stem: &str, program: &str, expected: i64) {
    assert!((0..256).contains(&expected), "an exit status holds 0..=255");
    let dir = scratch(&format!("{stem}-native"));
    fs::create_dir_all(dir.join(".git")).expect("project boundary");
    fs::write(
        dir.join("Mind.toml"),
        format!(
            "[package]\nname = \"{stem}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n"
        ),
    )
    .expect("write manifest");
    fs::write(
        dir.join("main.mind"),
        format!("{program}\nfn main() -> i64 {{\n    return score();\n}}\n"),
    )
    .expect("write entry");
    let built = common::run_build_captured(&common::require_mindc(), &dir, &[]);
    if !common::gate::compiled(&format!("mindc_test_eval_blockers_parity::{stem}"), &built) {
        return;
    }
    let artifact = common::reported_artifact(&built);
    let ran = Command::new(&artifact)
        .output()
        .unwrap_or_else(|e| panic!("run {}: {e}", artifact.display()));
    assert_eq!(
        ran.status.code(),
        Some(expected as i32),
        "the compiled {stem} program must exit with score {expected}:\n{}",
        text(&ran)
    );
}

fn assert_parity(stem: &str, program: &str, expected: i64) {
    assert_interpreter(stem, program, expected);
    assert_native(stem, program, expected);
}

#[test]
fn module_level_for_each_threads_its_loop_stores() {
    // The module-level program's native reference: the same loop inside a
    // `main` exits with the summed total.
    let native_program = "fn score() -> i64 {\n    let xs: array<i64> = [1, 2, 3];\n    \
                           let mut total: i64 = 0;\n    for v in xs {\n        total = total + \
                           v;\n    }\n    return total;\n}\n";
    let (code, out) = mindc_test_module_total("module_foreach", MODULE_LEVEL_FOR_EACH, 6);
    assert_eq!(
        code, 0,
        "a module-level for-each must thread its stores (total == 6):\n{out}"
    );
    assert!(
        out.contains("test module_foreach::parity ... ok"),
        "expected the parity test to run and pass:\n{out}"
    );
    // The stale pre-loop value must FAIL — on the old env-clone path this
    // control passed, which is exactly the silent wrong result.
    let (code, out) = mindc_test_module_total("module_foreach", MODULE_LEVEL_FOR_EACH, 0);
    assert_ne!(
        code, 0,
        "asserting the stale pre-loop total (0) must fail:\n{out}"
    );
    assert!(
        out.contains("test module_foreach::parity ... FAILED"),
        "expected the stale-total control to fail its assert:\n{out}"
    );
    assert_native("module_foreach", native_program, 6);
}

#[test]
fn field_element_store_shares_the_dynamic_array_field() {
    assert_parity("field_element_store", FIELD_ELEMENT_STORE_SHARES, 220);
}

#[test]
fn for_each_over_a_field_collection_reads_body_stores() {
    assert_parity("for_each_field_store", FOR_EACH_FIELD_STORE_AHEAD, 12);
}

#[test]
fn struct_const_materialises_fresh_at_every_use() {
    assert_parity("struct_const_fresh", STRUCT_CONST_FRESH_PER_USE, 121);
}

#[test]
fn ambient_std_admits_only_what_runtime_support_links() {
    // The unlinkable name is refused under `mindc test` — the compiled build
    // cannot link it, and the interpreter must not pass what it cannot.
    let (code, out) = mindc_test("ambient_private", AMBIENT_PRIVATE, 5);
    assert_ne!(
        code, 0,
        "vec_bounds_stop is not in the runtime support the compiled build links; \
         mindc test must refuse it:\n{out}"
    );
    // The name pass names it; without the module resolver there is none, and the evaluator refuses.
    let refusal = if cfg!(feature = "cross-module-imports") {
        "`vec_bounds_stop` names nothing here"
    } else {
        "unsupported operation"
    };
    assert!(
        out.contains(refusal),
        "expected the refusal `{refusal}`:\n{out}"
    );
    // The linkable control keeps passing: ambient admission is the linkable
    // surface, not nothing.
    assert_interpreter("ambient_vec_len", AMBIENT_VEC_LEN_CONTROL, 5);
    // Native leg: the build refuses the name, and no linker has to say it.
    let dir = scratch("ambient-private-native");
    fs::create_dir_all(dir.join(".git")).expect("project boundary");
    fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"ambient_private\"\nversion = \"0.1.0\"\n\n[build]\nentry = \
         \"main.mind\"\n",
    )
    .expect("write manifest");
    fs::write(
        dir.join("main.mind"),
        format!("{AMBIENT_PRIVATE}\nfn main() -> i64 {{\n    return score();\n}}\n"),
    )
    .expect("write entry");
    let built = common::run_build_captured(&common::require_mindc(), &dir, &[]);
    let log = text(&built);
    if built.status.success() {
        panic!("the compiled build must not take a call of a private std fn:\n{log}");
    }
    if common::gate::is_capability_gap(&String::from_utf8_lossy(&built.stderr)) {
        return;
    }
    assert!(
        log.contains("`vec_bounds_stop` names nothing here") && log.contains("E2003"),
        "expected the refusal by name:\n{log}"
    );
}

#[test]
fn a_record_is_given_back_by_its_handle() {
    assert_parity("records_given_back", RECORDS_GIVEN_BACK, 198);
    assert_interpreter("rationals_given_back", RATIONALS_GIVEN_BACK, 126);
    // `p.value` reads a field of a record of std. A build without `cross-module-imports` refuses
    // that read (E6009), as the build of release 0.10.8 did.
    #[cfg(feature = "cross-module-imports")]
    assert_native("rationals_given_back", RATIONALS_GIVEN_BACK, 126);
}

#[test]
fn a_part_of_a_record_is_never_given_back() {
    let (code, out) = mindc_test("part_given_back", PART_OF_A_RECORD_GIVEN_BACK, 3);
    assert_ne!(code, 0, "a place inside of a record is no block:\n{out}");
}
