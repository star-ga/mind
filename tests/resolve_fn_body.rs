// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Soundness gate for the single-file undefined-reference pass
//! (`src/type_checker/resolve.rs`). Locks the fix that closed the #23
//! fail-open `call_resolvable` stub: a genuinely-undefined call must be
//! reported (E2003), while every legitimate symbol source — params, lets,
//! module fns, the `__mind_*` / `tensor.*` namespaces, the bare math/tensor
//! builtins, and shape variables — must resolve cleanly.
//!
//! Run: `cargo test --features std-surface --test resolve_fn_body`

#![cfg(feature = "std-surface")]

use libmind::parser::parse;
use libmind::type_checker::check_module_types_in_file;

fn diagnostics(src: &str) -> Vec<String> {
    let module = parse(src).expect("parse");
    check_module_types_in_file(&module, src, Some("t.mind"), &Default::default())
        .iter()
        .map(|e| format!("{e:?}"))
        .collect()
}

fn has_e2003(errs: &[String]) -> bool {
    errs.iter().any(|e| e.contains("E2003"))
}
fn has_e2002(errs: &[String]) -> bool {
    errs.iter().any(|e| e.contains("E2002"))
}
fn has_e2024(errs: &[String]) -> bool {
    errs.iter().any(|e| e.contains("E2024"))
}

#[test]
fn undefined_call_is_reported_e2003() {
    // The fail-open hole: this used to type-check rc=0 and build a binary.
    let errs = diagnostics("fn f() -> i64 {\n    let x = totally_undefined_fn(5);\n    x\n}\n");
    assert!(
        errs.iter()
            .any(|e| e.contains("E2003") && e.contains("totally_undefined_fn")),
        "an undefined call MUST flag E2003 (fail-open closed); got {errs:?}"
    );
}

#[test]
fn params_and_lets_resolve() {
    let errs = diagnostics("fn h(a: i64) -> i64 {\n    let b = a;\n    b\n}\n");
    assert!(
        !has_e2003(&errs) && !has_e2002(&errs),
        "params + lets must resolve; got {errs:?}"
    );
}

#[test]
fn bare_tensor_builtin_resolves() {
    // Bare-name tensor/autodiff builtins (matmul/relu/...) are first-class —
    // they must NOT be false-flagged as undefined.
    let errs = diagnostics(
        "fn g(a: tensor<f32[2, 2]>, b: tensor<f32[2, 2]>) -> tensor<f32[2, 2]> {\n    matmul(a, b)\n}\n",
    );
    assert!(
        !has_e2003(&errs),
        "a bare tensor builtin must resolve, not E2003; got {errs:?}"
    );
}

#[test]
fn shape_variable_resolves() {
    // A symbolic tensor dimension used as a value must resolve (no E2002).
    let errs = diagnostics(
        "fn r(x: tensor<f32[batch, 8]>) -> tensor<f32[batch, 4]> {\n    reshape(x, [batch, 4])\n}\n",
    );
    assert!(
        !has_e2002(&errs),
        "a shape variable used as a value must resolve; got {errs:?}"
    );
}

#[test]
fn generic_type_param_resolves_in_body() {
    // A generic fn's own type parameter referenced as a BARE value in the body
    // must NOT false-positive E2002 — the type params (`<T>`) were not bound in
    // the body scope before this fix, so `let y = T` reported `unknown
    // identifier T`. (A qualified `T::default()` already resolved via the `::`
    // short-circuit; the bare reference is the case the fix actually closes.)
    let errs = diagnostics("fn id<T>(x: T) -> T {\n    let y = T\n    x\n}\n");
    assert!(
        !has_e2002(&errs),
        "a generic fn's type param must resolve in its body (no E2002); got {errs:?}"
    );
}

#[test]
fn unregistered_mind_intrinsic_warns_e2024_but_still_checks_clean() {
    // A `__mind_*`-prefixed call that is NOT a registered
    // STD_SURFACE_INTRINSICS entry (a real self-host-only intrinsic, or a
    // genuine typo) used to have ZERO diagnostic coverage: `call_resolvable`'s
    // blanket prefix acceptance silently passed it through. It must now warn
    // (E2024) — but the call is still "resolvable" so it must NOT be flagged
    // E2003, and the severity must be Warning (never blocks `mindc check`).
    let src = "fn f() -> i64 {\n    let x = __mind_totally_bogus_xyz(1, 2, 3);\n    x\n}\n";
    let errs = diagnostics(src);
    assert!(
        has_e2024(&errs),
        "an unregistered __mind_* call must warn E2024; got {errs:?}"
    );
    assert!(
        !has_e2003(&errs),
        "an unregistered __mind_* call still resolves via call_resolvable's \
         blanket prefix acceptance — it must never ALSO be E2003; got {errs:?}"
    );
    let module = parse(src).expect("parse");
    let diags = check_module_types_in_file(&module, src, Some("t.mind"), &Default::default());
    assert!(
        diags
            .iter()
            .any(|d| d.code == "E2024" && d.severity == libmind::diagnostics::Severity::Warning),
        "E2024 must be emitted at Warning severity, not Error; got {diags:?}"
    );
}

#[test]
fn registered_mind_intrinsic_does_not_warn_e2024() {
    // A REGISTERED STD_SURFACE_INTRINSICS entry (`__mind_load_i8`, arity 1)
    // must not trip the new self-host-only-call warning — only unregistered
    // `__mind_*` names should.
    let errs = diagnostics("fn f(p: i64) -> i64 {\n    let x = __mind_load_i8(p);\n    x\n}\n");
    assert!(
        !has_e2024(&errs),
        "a registered __mind_* intrinsic must not warn E2024; got {errs:?}"
    );
}

#[test]
fn named_alias_shape_param_resolves() {
    // A bare named type used as a shape parameter (`x: N`) whose name `N` is
    // also read in the body must resolve: `collect_shape_vars` now recurses
    // through `TypeAnn::Named`, pre-binding `N`. Before the fix the body read
    // of `N` false-positived E2002 (the param's `Named` annotation was a no-op).
    let errs = diagnostics("fn f(x: N) -> i64 {\n    let c = N\n    c\n}\n");
    assert!(
        !has_e2002(&errs),
        "a named-alias shape param must resolve when read in the body; got {errs:?}"
    );
}

/// `code: message` of each report about a name.
fn name_reports(src: &str) -> Vec<String> {
    let mut module = parse(src).expect("parse");
    // As in the build and in `mindc check`: a closure is a function before the names are read.
    let closures = libmind::eval::desugar_closures(&mut module, src, Some("t.mind"));
    assert!(closures.is_empty(), "{src}{closures:?}");
    check_module_types_in_file(&module, src, Some("t.mind"), &Default::default())
        .into_iter()
        .filter(|d| ["E2002", "E2009", "E2012"].contains(&d.code))
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect()
}

#[test]
fn a_function_does_not_see_a_module_let() {
    let read = "E2002: unknown identifier `g`";
    for (src, want) in [
        (
            "let g = 4.0;\nfn f(x: f64) -> f64 { return g * x; }\n",
            read,
        ),
        (
            "fn f(x: f64) -> f64 { return g * x; }\nlet g = 4.0;\n",
            read,
        ),
        (
            "let mut g = 4;\nfn f() -> i64 { if g > 1 { return 1; } return 0; }\n",
            read,
        ),
        ("let g = [1, 2];\nfn f() -> i64 { return g[0]; }\n", read),
        ("let (g, h) = (1, 2);\nfn f() -> i64 { return g; }\n", read),
        (
            "module m { let g = 4; fn f() -> i64 { return g; } }\n",
            read,
        ),
        (
            "let g = 4;\nfn f() -> i64 { let k = g; let g = 1; return g + k; }\n",
            read,
        ),
    ] {
        let got = name_reports(src);
        let message = got.first().unwrap_or_else(|| panic!("accepted: {src}"));
        assert_eq!(got.len(), 1, "{src}{got:?}");
        assert!(message.starts_with(want), "{src}{message}");
        assert!(message.ends_with(
            ": a function does not see a `let` outside of it; write `const g`, or give it as a parameter"
        ), "{message}");
    }
}

/// A read can come before the assignment on some path: each use of the name is refused.
#[test]
fn a_read_that_can_come_first_is_refused() {
    for body in [
        "if k == 0 { g = 5; } return g;",
        "if k == 0 { } else { g = 6; } return g;",
        "match k { 0 => { g = 5; } _ => { } } return g;",
        "let mut i = 0; while i < k { g = i; i = i + 1; } return g;",
        "for i in 0..k { g = i; } return g;",
        "if k == 1 { return g; } g = 5; return g;",
        "while k < 3 { if k == 1 { break; } g = k; } return g;",
        "g += 1; return g;",
        "g = g + 1; return g;",
        "let a = g; g = 5; return a;",
        "if k == 0 { let g = 1; } else { g = 2; } return g;",
        "let h = |g; x: i64| -> i64 { return x + g; }; g = 5; return h(1);",
        "region { if k == 0 { g = 5; } } return g;",
        "let b = k == 0 && (if true { g = 5; 1 } else { g = 6; 1 }) == 1; return g;",
    ] {
        let src = format!("let mut g = 4;\nfn f(k: i64) -> i64 {{ {body} }}\n");
        let got = name_reports(&src);
        assert!(!got.is_empty(), "accepted: {src}");
        for message in got {
            assert!(message.starts_with("E2002: "), "{src}{message}");
            assert!(message.ends_with("as a parameter"), "{message}");
        }
    }
}

/// Each read comes behind an assignment: the name is a local of the function.
#[test]
fn a_name_that_is_assigned_before_each_read_is_a_local() {
    for body in [
        "g = 5; return g;",
        "g = 5; return 1;",
        "if k == 0 { g = 5; } return 1;",
        "if k == 0 { g = 5; } else { g = 6; } return g;",
        "if k == 0 { return 9; } g = 5; return g;",
        "if k != 0 { g = 5; } else { return 9; } return g;",
        "match k { 0 => { g = 5; } _ => { g = 6; } } return g;",
        "g = 0; let mut i = 0; while i < k { g = g + 1; i = i + 1; } return g;",
        "let mut s = 0; for i in 0..k { g = i; s = s + g; } return s;",
        "while true { g = 5; break; } return g;",
        "let x = if k == 0 { g = 5; g } else { g = 6; g }; return x + g;",
        "if k == 0 { let g = 1; return g; } g = 5; return g;",
        "g = 5; let h = |g; x: i64| -> i64 { return x + g; }; return h(1);",
        "region { g = 5; } return g;",
        "g = 5; g",
    ] {
        let src = format!("let mut g = 4;\nfn f(k: i64) -> i64 {{ {body} }}\n");
        assert_eq!(name_reports(&src), [""; 0], "{src}");
    }
    for src in [
        "enum E { A, B }\nlet mut g = 4;\nfn f(e: E) -> i64 { match e { E::A => { g = 5; } E::B => { g = 7; } } return g; }\n",
        "let mut g = 4;\nfn f(o: Option<i64>) -> i64 { match o { Some(v) => { g = v; } None => { g = 0; } } return g; }\n",
        "module m { let mut g = 4; fn f() -> i64 { g = 5; return g; } }\n",
    ] {
        assert_eq!(name_reports(src), [""; 0], "{src}");
    }
}

/// An arm that names one variant takes no other value: the read behind the match can come first.
#[test]
fn a_match_that_can_take_no_arm_does_not_assign() {
    let src = "let mut g = 4;\nfn f(k: i64) -> i64 { match k { 0 => { g = 5; } } return g; }\n";
    assert!(!name_reports(src).is_empty(), "accepted: {src}");
    // One variant of an enum: the parser refuses the match itself.
    let src = "let mut g = 4;\nfn f(o: Option<i64>) -> i64 { match o { None => { g = 5; } } return g; }\n";
    let refused = parse(src).expect_err("a match without `Some`");
    assert!(
        refused[0].message.starts_with("match::non_exhaustive"),
        "{}",
        refused[0].message
    );
}

#[test]
fn a_name_that_hides_a_module_let_and_a_script_stay_right() {
    for src in [
        "const g: i64 = 4;\nfn f() -> i64 { return g; }\n",
        "let g = 4;\nfn f(g: i64) -> i64 { return g; }\n",
        "let g = 4;\nfn f() -> i64 { let g = 1; return g; }\n",
        "let g = 4;\nfn f() -> i64 { let mut s = 0; for g in 0..3 { s = s + g; } return s; }\n",
        "let g = 4;\nfn f(o: Option<i64>) -> i64 { match o { Some(g) => g, None => 0 } }\n",
        "fn f(a: i64) -> i64 { return a; }\nlet g = 4;\nf(g) + g\n",
    ] {
        assert_eq!(name_reports(src), [""; 0], "{src}");
    }
}
