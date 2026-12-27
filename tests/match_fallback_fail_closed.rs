// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! IR-audit finding #3 (the last HIGH silent-miscompile): the `match` sequential
//! fallback (`src/eval/lower.rs`) lowers every arm body and returns the LAST
//! arm's id, IGNORING the scrutinee — so `match x { … }` yields the last arm for
//! EVERY `x`. `abi_gate::check_match_runnable` rejects shapes that would hit that
//! fallback, but it used to walk ONLY `FnDef` bodies, and two lowering-site bails
//! dropped through to the fallback UNGATED. Three routes reached it silently;
//! this session lands two and DEFERS one:
//!
//!   1. MODULE-TOP-LEVEL match (`let y = match x { 1.0 => 10, _ => 20 }`) — a
//!      float pattern type-checks against a float scrutinee, so it bypassed the
//!      FnDef-only gate. FIXED: the gate now walks every top-level item + nested
//!      positions and REJECTS it with a loud blocker.
//!   2. UNKNOWN VARIANT TAG — an `EnumVariant` arm whose path is not in the
//!      merged tag registry used to bail the desugar to the fallback. DEFERRED:
//!      a poison here cannot distinguish a genuinely-unknown tag from a VALID
//!      module-wrapped variant (`module m { enum Mode { On, Off } }`), which is
//!      likewise absent from `enum_variant_tags` at lowering time. Upgrade path:
//!      register module-qualified variant tags before match lowering, then the
//!      registry miss is unambiguous. (See the `deferred:` marker in `lower.rs`.)
//!   3. VARIANT-NAME COLLISION — a non-final bare-identifier arm whose name
//!      equals a registered variant (`Some`, or a user variant) is neither a
//!      catch-all nor a discriminant test; it used to bail to the fallback.
//!      FIXED: it now REFUSES (panic, 0-byte artifact).
//!
//! Correctly-gated matches (exhaustive enum match, real `_`/final-bind catch-all)
//! are UNCHANGED — they still lower + run, byte-identity preserved.
//!
//! Gate: `cargo test --features "std-surface cross-module-imports"
//!                   --test match_fallback_fail_closed`

#![cfg(feature = "std-surface")]

use libmind::diagnostics::Diagnostic;
use libmind::eval::lower::lower_to_ir;
use libmind::parser;
use libmind::pipeline::{CompileError, CompileOptions, compile_source_with_name};

fn must_parse(src: &str) -> libmind::ast::Module {
    parser::parse(src).unwrap_or_else(|errs| {
        panic!(
            "parse failed with {} error(s):\n{}",
            errs.len(),
            errs.iter()
                .map(|e| format!("  {e}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    })
}

// ── Route 1: module-top-level degenerate match is now GATED, not miscompiled ──

#[test]
fn module_level_float_match_is_gated_not_return_last_arm() {
    // `match x { 1.0 => 10, _ => 20 }` at MODULE scope: the float-literal arm
    // bails `desugar_match_to_if`, and the sequential fallback returns 20 for
    // EVERY x. The FnDef-only gate missed this module-level position. It must now
    // be rejected as a runnable blocker (loud, no artifact) rather than compiling
    // to a scrutinee-ignoring constant.
    let p = compile_source_with_name(
        "let x: f64 = 1.0\nlet y = match x { 1.0 => 10, _ => 20 }",
        None,
        &CompileOptions::default(),
    )
    .expect("should parse + type-check");
    assert!(
        p.runnable_blockers
            .iter()
            .any(|d| d.code == "lower::match_pattern_unsupported"),
        "a module-level float-literal match must be gated (route 1), got: {:?}",
        p.runnable_blockers
    );
}

// Route 2 (unknown variant tag) is DEFERRED — see the module doc comment and the
// `deferred:` marker in `src/eval/lower.rs`. A regression test is intentionally
// omitted: with module-wrapped enums also absent from the tag registry, there is
// no source shape that isolates a genuinely-unknown tag from a valid one, so any
// assertion would either be a false-positive or duplicate route 3.

// ── Route 3: variant-name collision in a non-final arm REFUSES (0-byte) ──

#[test]
fn nonfinal_bare_ident_named_like_variant_refuses_not_fallback() {
    // `Flag` is a bare-identifier arm whose name equals the registered variant
    // `E::Flag`, so `is_catch_all` rejects it as a catch-all; sitting in a
    // non-final (test) slot it is neither a discriminant test nor a catch-all.
    // The old `(None, None)` bail dropped the match to the return-last-arm
    // fallback; it must now REFUSE (panic during lowering = 0-byte artifact).
    let module = must_parse(
        "enum E { Flag, Other }\nfn f(x: i64) -> i64 {\n    match x { Flag => 1, _ => 2 }\n}",
    );
    let result = std::panic::catch_unwind(|| lower_to_ir(&module).expect("lowering"));
    assert!(
        result.is_err(),
        "a non-final bare-ident arm colliding with a registered variant must \
         fail-closed (panic), NOT drop to the sequential fallback (route 3)."
    );
}

#[test]
fn nonfinal_prelude_variant_ident_refuses_not_fallback() {
    // Same shape using a PRELUDE variant name (`Some`). Referencing `Some(..)`
    // registers the Option prelude tags, so bare `Some` in a non-final test slot
    // collides with `Option::Some` and must REFUSE, not fall back.
    let module = must_parse(
        "fn f(x: i64) -> i64 {\n    let _o = Some(1)\n    match x { Some => 1, _ => 2 }\n}",
    );
    let result = std::panic::catch_unwind(|| lower_to_ir(&module).expect("lowering"));
    assert!(
        result.is_err(),
        "a non-final bare-ident arm colliding with a prelude variant (`Some`) must \
         fail-closed (panic), NOT drop to the sequential fallback (route 3)."
    );
}

// ── Correctly-gated matches are UNCHANGED (byte-identity preserved) ──

#[test]
fn correct_exhaustive_and_catch_all_matches_still_lower() {
    // (d) The must-not-regress twin: a genuinely-exhaustive fieldless enum match
    // and an int match with a REAL `_` catch-all must still lower with NO blocker
    // and NO panic — the sequential fallback's known-safe path (a lone catch-all)
    // and the well-formed If-chain path are untouched.
    let src = "enum Mode { On, Off }\n\
               fn pick(m: Mode) -> i64 { match m { Mode::On => 1, Mode::Off => 0 } }\n\
               fn classify(n: i64) -> i64 { match n { 0 => 100, 1 => 200, _ => 300 } }\n\
               fn ident_catch(n: i64) -> i64 { match n { 0 => 7, k => k } }";
    let p = compile_source_with_name(src, None, &CompileOptions::default())
        .expect("should parse + type-check");
    assert!(
        p.runnable_blockers.is_empty(),
        "correctly-gated matches must NOT be blocked, got: {:?}",
        p.runnable_blockers
    );
    // And lowering must NOT panic for any of these well-formed shapes.
    let module = must_parse(src);
    let result = std::panic::catch_unwind(|| lower_to_ir(&module).expect("lowering"));
    assert!(
        result.is_ok(),
        "a well-formed exhaustive/catch-all match must lower cleanly, never refuse."
    );
}

// ── The gate sees every place where an expression can stand ──

/// `@` is the place. Each program is right with a number there.
const PLACES: &[(&str, &str)] = &[
    ("let", "let r: i64 = @; r"),
    ("return", "return @;"),
    ("tail", "@"),
    ("print", "print(@); 0"),
    ("argument", "id(@)"),
    ("second argument", "add(1, @)"),
    (
        "method argument",
        "let mut v: array<i64> = [1]; v.push(@); v[1]",
    ),
    ("receiver of a field", "(P { x: @ }).x"),
    ("operand", "1 + @"),
    ("comparison", "if @ == 3 { 1 } else { 0 }"),
    ("logical operand", "if true && @ == 3 { 1 } else { 0 }"),
    ("negation", "-(@)"),
    ("not", "if !(@ == 3) { 1 } else { 0 }"),
    ("bit complement", "~(@)"),
    ("bit operand", "1 | @"),
    ("shift", "1 << @"),
    ("cast", "(@) as u8 as i64"),
    ("array element", "let a: [i64; 2] = [@, 5]; a[0]"),
    ("tuple element", "let t = (@, 5); t.0"),
    ("payload", "match (E::A(@)) { E::A(v) => v, E::B(_) => 0, }"),
    ("tuple let", "let (x, y) = (@, 5); x + y"),
    ("struct field", "let p: P = P { x: @ }; p.x"),
    ("field store", "let mut p: P = P { x: 1 }; p.x = @; p.x"),
    ("index", "let a: [i64; 4] = [1, 2, 3, 4]; a[@]"),
    (
        "element store",
        "let mut a: [i64; 2] = [1, 2]; a[0] = @; a[0]",
    ),
    ("assignment", "let mut r: i64 = 0; r = @; r"),
    ("compound assignment", "let mut r: i64 = 0; r += @; r"),
    ("if", "let r: i64 = if n > 0 { @ } else { 0 }; r"),
    ("else", "let r: i64 = if n > 0 { 0 } else { @ }; r"),
    (
        "for start",
        "let mut r: i64 = 0; for i in @..9 { r = r + i; } r",
    ),
    (
        "for end",
        "let mut r: i64 = 0; for i in 0..@ { r = r + i; } r",
    ),
    (
        "for body",
        "let mut r: i64 = 0; for i in 0..3 { r = r + @; } r",
    ),
    (
        "for each",
        "let xs: array<i64> = [1, 2]; let mut r: i64 = 0; for x in xs { r = r + @; } r",
    ),
    ("while", "let mut r: i64 = 0; while r < @ { r = r + 1; } r"),
    (
        "while body",
        "let mut r: i64 = 0; while r < 3 { r = r + @; } r",
    ),
    ("block", "let r: i64 = { let k: i64 = 1; k + @ }; r"),
    ("region", "let r: i64 = region { let k: i64 = @; k }; r"),
    ("assert", "assert(@ == 3); 0"),
    ("matched value", "match @ { 1 => 1, _ => 2, }"),
    ("guard", "match n { k if k == @ => 1, _ => 2, }"),
    ("arm", "match n { 1 => @, _ => 2, }"),
    ("default arm", "match n { 1 => 1, _ => @, }"),
    ("closure", "let f = |n; x: i64| -> i64 { x + @ }; f(1)"),
];

const DECLS: &str = "struct P { x: i64 }\nenum E { A(i64), B(i64) }\nenum W { V { q: i64 }, U }\nfn id(x: i64) -> i64 { x }\nfn add(x: i64, y: i64) -> i64 { x + y }\n\
    fn same<T>(x: T) -> T { return x; }\n";

fn blockers(place: &str, expr: &str) -> Vec<&'static str> {
    let body = place.replace('@', expr);
    let source = format!("{DECLS}pub fn f(n: i64) -> i64 {{\n    {body}\n}}\n");
    match compile_source_with_name(&source, None, &CompileOptions::default()) {
        Ok(products) => products.runnable_blockers.iter().map(|d| d.code).collect(),
        // The check refuses an enum value returned as a number itself, and a text beside the
        // number of a pattern. Its codes count only
        // when every report stands on that value. In a region the record that `E::A(1)` makes
        // also leaves it by the `return`.
        Err(CompileError::TypeError(found))
            if found.iter().all(|d| {
                stands_on(&source, d, "E::A(1)")
                    || stands_on(&source, d, "\"a\"")
                    || (place.contains("region {") && d.code == "safety::region_escape")
            }) =>
        {
            found.iter().map(|d| d.code).collect()
        }
        Err(e) => panic!("{body}: {e:?}"),
    }
}

/// Does `report` stand on `text` of `source`?
fn stands_on(source: &str, report: &Diagnostic, text: &str) -> bool {
    report.span.as_ref().is_some_and(|at| {
        let line = source.lines().nth(at.line - 1);
        let rest = line.and_then(|line| line.get(at.column - 1..));
        rest.is_some_and(|rest| rest.starts_with(text)) && at.length == text.len()
    })
}

/// A `match` that the lowering cannot test takes its last arm. Each such form is refused at each
/// place, and the same `match` with a form that is lowered is taken at each place.
#[test]
fn a_form_that_takes_the_last_arm_is_refused_at_every_place() {
    let forms = [
        (
            "lower::match_pattern_unsupported",
            "match (1, 2) { (1, 2) => 3, _ => 4, }",
        ),
        (
            "lower::match_pattern_unsupported",
            "match (n, 2) { (1, b) => b, _ => 4, }",
        ),
        (
            "lower::match_pattern_unsupported",
            "match 1.5 { 1.5 => 3, _ => 4, }",
        ),
        (
            "lower::enum_match_unsupported_payload",
            "match E::A(3) { E::A(5) => 1, _ => 3, }",
        ),
        (
            "lower::enum_match_unsupported_payload",
            "match (W::V { q: 3 }) { W::V { q: 5 } => 1, _ => 3, }",
        ),
        (
            "lower::match_string_mixed_patterns",
            "match \"a\" { \"a\" => 3, 5 => 1, _ => 4, }",
        ),
        (
            "lower::unresolved_generic",
            "same(if n > 0 { 3 } else { 4 })",
        ),
        (
            "lower::enum_handle_in_scalar_return",
            "{ if n > 3 { return E::A(1); } 3 }",
        ),
    ];
    let twins = [
        "match n { 1 => 3, 2 => 5, _ => 4, }",
        "match E::A(3) { E::A(v) => v, _ => 4, }",
        "same(3)",
        "{ if n > 3 { return 1; } 3 }",
    ];
    let mut wrong = Vec::new();
    for (name, place) in PLACES {
        for (code, expr) in forms {
            let found = blockers(place, expr);
            let escapes = place.contains("region {") && found == ["safety::region_escape", "E2001"];
            let of_check = [
                "lower::enum_handle_in_scalar_return",
                "lower::match_string_mixed_patterns",
            ];
            let at_check = of_check.contains(&code) && (found == ["E2001"] || escapes);
            if !at_check && !found.contains(&code) {
                wrong.push(format!("{name}: `{expr}` is not refused"));
            }
        }
        for expr in twins {
            let found = blockers(place, expr);
            if !found.is_empty() {
                wrong.push(format!("{name}: `{expr}` is refused: {found:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The module level and a function of a `module` block are places too.
#[test]
fn a_constant_and_a_function_of_a_module_block_are_checked() {
    // An enum value returned as a number is refused by the check, on the value.
    let source = "enum E { A(i64), B }\nmodule m {\n    pub fn f() -> i64 { return E::A(1); }\n}\n";
    let Err(CompileError::TypeError(found)) =
        compile_source_with_name(source, None, &CompileOptions::default())
    else {
        panic!("{source}: the check accepts it");
    };
    let on_the_value = |d: &Diagnostic| d.code == "E2001" && stands_on(source, d, "E::A(1)");
    assert!(found.len() == 1 && on_the_value(&found[0]), "{found:?}");
    let tuple = "match (1, 2) { (1, 2) => 3, _ => 4, }";
    for (source, code) in [
        (
            format!("const K: i64 = {tuple};\npub fn f() -> i64 {{ return K; }}\n"),
            "lower::match_pattern_unsupported",
        ),
        (
            format!("module m {{\n    pub fn f() -> i64 {{ return 1 + {tuple}; }}\n}}\n"),
            "lower::match_pattern_unsupported",
        ),
        (
            "module m {\n    pub fn f(t: tensor<f32[N]>) -> i64 { return 1; }\n}\n".to_string(),
            "lower::non_i64_param",
        ),
    ] {
        let compiled = compile_source_with_name(&source, None, &CompileOptions::default());
        let products = compiled.unwrap_or_else(|e| panic!("{source}: {e:?}"));
        let found: Vec<_> = products.runnable_blockers.iter().map(|d| d.code).collect();
        assert!(found.contains(&code), "{source}: {found:?}");
    }
}
