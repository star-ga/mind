// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tests of [`format_source`]: what it takes, and what it refuses.

use super::*;

#[test]
fn valid_source_remains_idempotent() {
    let cfg = MindcraftFormatConfig::default();
    let source = "fn add(a: i64, b: i64) -> i64 { return a + b; }\n";
    let once = format_source(source, &cfg).expect("valid source formats");
    let twice = format_source(&once, &cfg).expect("formatted source re-formats");
    assert_eq!(once, twice);
}

/// Each line has the whole indent of its depth, so the new text grows with the product of the
/// lines, the depth and the width.
#[test]
fn a_new_text_above_its_bound_is_refused() {
    let nested = |lines: usize| {
        let (open, close) = ("if x {\n".repeat(60), "}\n".repeat(60));
        format!(
            "fn f(x: bool) {{\n{open}{}{close}}}\n",
            "0;\n".repeat(lines)
        )
    };
    let run = move || {
        let cfg = MindcraftFormatConfig {
            indent_width: 16,
            ..Default::default()
        };
        // Control: the same form with fewer lines is formatted.
        assert!(format_source(&nested(20), &cfg).is_ok());
        let source = nested(3000);
        let why = format_source(&source, &cfg).expect_err("a bound");
        let most = source.len() * 64 + (1 << 20);
        let want = format!("the new text would have more than {most} bytes");
        assert!(why.to_string().starts_with(&want), "{why}");
    };
    // The thread of a test has a small stack for 60 levels in a debug build.
    let thread = std::thread::Builder::new().stack_size(64 << 20).spawn(run);
    thread.expect("a thread").join().expect("the checks");
}

#[test]
fn an_option_out_of_its_range_is_refused() {
    for (width, line, is_right) in [
        (1, 40, true),
        (16, 65_535, true),
        (0, 100, false),
        (17, 100, false),
        (255, 100, false),
        (4, 39, false),
    ] {
        let cfg = MindcraftFormatConfig {
            indent_width: width,
            max_line_length: line,
            ..Default::default()
        };
        let found = format_source("fn f() {}\n", &cfg);
        assert_eq!(
            !matches!(found, Err(FmtError::Options)),
            is_right,
            "{width} {line}"
        );
    }
    let refused = |value: &str| {
        let text = format!("[mindcraft.format]\nindent_width = {value}\n");
        options_refusal(&text).is_some()
    };
    for value in ["0", "-1", "17", "256", "99999999"] {
        assert!(refused(value), "{value}");
    }
    assert!(!refused("16") && !refused("1") && options_refusal("[package]\n").is_none());
}

#[test]
fn extern_bind_clauses_round_trip() {
    let cfg = MindcraftFormatConfig::default();
    for source in [
        "extern \"C\" bind(\"libz.so.1\") {\n    fn crc32(c: u64, p: *const u8, n: u32) -> u64;\n}\n",
        "extern \"C\" callconv(.sysv) bind(.address) {\n    fn cuInit(flags: u32) -> i32;\n}\n",
    ] {
        let once = format_source(source, &cfg).expect("bind clause formats");
        let clause = if source.contains("libz") {
            "bind(\"libz.so.1\")"
        } else {
            "callconv(.sysv) bind(.address)"
        };
        assert!(once.contains(clause), "the clause must survive fmt: {once}");
        assert_eq!(once, format_source(&once, &cfg).expect("re-formats"));
    }
}

#[test]
fn macro_shaped_source_is_rejected_before_reconstruction() {
    let cfg = MindcraftFormatConfig::default();
    let source = "fn broken() { let content = format!(\"{}\", 1); }\n";
    let error = format_source(source, &cfg).expect_err("unsupported macro must fail closed");
    assert!(
        error.to_string().contains("macro invocation `format!`"),
        "diagnostic must name the offending macro, got: {error}"
    );
}

#[test]
fn macro_text_in_string_and_comment_is_ignored() {
    let cfg = MindcraftFormatConfig::default();
    let source = "fn text() { let s = \"format!(x)\"; } // format!(x)\n";
    assert!(format_source(source, &cfg).is_ok());
}

/// Assert every case in `cases` formats, reporting ALL offenders rather than
/// aborting on the first — a one-case panic hides how wide a regression is.
fn expect_all_accepted(label: &str, cases: &[&str]) {
    let cfg = MindcraftFormatConfig::default();
    let rejected: Vec<String> = cases
        .iter()
        .filter_map(|src| {
            format_source(src, &cfg)
                .err()
                .map(|e| format!("{src:?}: {e}"))
        })
        .collect();
    assert!(
        rejected.is_empty(),
        "{label}: {}/{} valid sources rejected:\n  {}",
        rejected.len(),
        cases.len(),
        rejected.join("\n  ")
    );
}

/// Assert every case in `cases` is refused, reporting ALL that slipped through.
fn expect_all_rejected(label: &str, cases: &[&str]) {
    let cfg = MindcraftFormatConfig::default();
    let accepted: Vec<String> = cases
        .iter()
        .filter(|src| format_source(src, &cfg).is_ok())
        .map(|src| format!("{src:?}"))
        .collect();
    assert!(
        accepted.is_empty(),
        "{label}: {}/{} unsupported sources accepted:\n  {}",
        accepted.len(),
        cases.len(),
        accepted.join("\n  ")
    );
}

/// A keyword followed by a parenthesised unary `!` is ordinary MIND: `!` binds at atom
/// precedence, so negating a compound expression REQUIRES the `!( … )` form. `return`/`if` are
/// keywords, not callees, and the formatter must accept every one of these in EVERY feature
/// profile — they are part of the frozen low-level grammar that `--no-default-features` builds.
#[test]
fn parenthesised_unary_not_after_keywords_formats() {
    expect_all_accepted(
        "unary not after keyword",
        &[
            "fn f(a: bool, b: bool) -> bool { return !(a); }\n",
            "fn f(a: bool, b: bool) -> bool { return !(a && b); }\n",
            "fn f(a: bool, b: bool) -> i64 { if !(a && b) { return 1; } return 0; }\n",
            "fn f(a: bool, b: bool) -> i64 { if !(a) { return 1; } else { return 0; } }\n",
        ],
    );
}

/// `while` is a `std-surface` statement (`parse_while` is cfg-gated); the bare grammar reads
/// `while` as a plain identifier. The fixture is shared by the std-surface acceptance test and
/// the bare rejection pin below so the two profiles are provably testing the same source.
const WHILE_UNARY_NOT_FIXTURE: &str =
    "fn f(a: bool, b: bool) -> i64 { while !(a && b) { return 1; } return 0; }\n";

/// The `while` leg of the keyword rule, run only where the compiler
/// actually parses `while`. Under `std-surface` the adjacency guard must
/// not mistake `while !(…)` for a macro any more than `return !(…)`.
#[cfg(feature = "std-surface")]
#[test]
fn parenthesised_unary_not_after_while_formats() {
    expect_all_accepted(
        "unary not after while",
        &[
            WHILE_UNARY_NOT_FIXTURE,
            "fn f(a: bool) -> i64 { while !(a) { return 1; } return 0; }\n",
        ],
    );
}

/// Bare-build boundary pin: a `std-surface` program must not be silently reconstructed by a
/// formatter built without that feature. This fixture fails to parse bare (`while` is an
/// identifier there, and the shape does not survive), so the formatter fails closed rather than
/// rewriting it. If `while` is ever admitted to the bare grammar, this test goes red on
/// purpose: move the fixture to the accepted set above, do not delete it.
#[cfg(not(feature = "std-surface"))]
#[test]
fn while_fixture_is_rejected_without_std_surface() {
    expect_all_rejected(
        "std-surface while without std-surface",
        &[WHILE_UNARY_NOT_FIXTURE],
    );
}

/// The same shape in non-keyword operand position — after `=`, after a
/// binary operator, and inside a call argument list.
#[test]
fn parenthesised_unary_not_in_operand_position_formats() {
    expect_all_accepted(
        "unary not in operand position",
        &[
            "fn f(a: bool, b: bool) -> bool { let c = !(a && b); return c; }\n",
            "fn f(a: bool, b: bool) -> bool { return a || !(b); }\n",
            "fn g(x: bool) -> bool { return x; }\nfn f(a: bool) -> bool { return g(!(a)); }\n",
        ],
    );
}

/// `!=` must never be read as a macro bang, spaced or unspaced.
#[test]
fn not_equal_operator_is_not_a_macro() {
    expect_all_accepted(
        "not-equal operator",
        &[
            "fn f(a: i64, b: i64) -> bool { return a != b; }\n",
            "fn f(a: i64, b: i64) -> bool { return a!=b; }\n",
            "fn f(a: i64, b: i64) -> bool { return (a) != (b); }\n",
        ],
    );
}

/// Every macro delimiter, not just `(`. `vec![1, 2]` recovered into
/// `let c = vec;` + `![1, 2]`, the same silent restructuring as the paren
/// form, so both fail closed — as does a dotted callee.
#[test]
fn every_macro_delimiter_is_rejected() {
    expect_all_rejected(
        "macro delimiters",
        &[
            "fn broken() { let c = format!(\"{}\", 1); }\n",
            "fn broken() { let c = vec![1, 2]; }\n",
            "fn broken() { let c = format!{\"{}\", 1}; }\n",
            "fn broken() { let c = std.fmt.format!(\"{}\", 1); }\n",
        ],
    );
}

/// `return` and `assert` are STATEMENT KEYWORDS, so a `!` behind them is the unary not, and the
/// adjacency rule must not touch them. `assert!(..)` alone has a refusal of its own (E1105),
/// because it reads as a macro that would check the opposite.
#[test]
fn statement_keyword_followed_by_bang_is_not_a_macro() {
    let kept = [
        "fn f(a: bool) -> bool { return!(a); }\n",
        "fn f(a: bool) { assert !(a); }\n",
    ];
    expect_all_accepted("keyword, bang", &kept);
    let macro_like = format_source("fn f(a: bool) { assert!(a); }\n", &Default::default());
    let told = macro_like
        .expect_err("`assert!(..)` is refused")
        .to_string();
    assert!(
        told.contains("[E1105]") && !told.contains("macro invocation"),
        "{told}"
    );
    // `!{ a; a }` negates a block, a `std-surface` form: the bare parser refuses it by name.
    let block = format_source("fn f(a: bool) { assert!{ a; a }; }\n", &Default::default());
    let refusal = block.err().map(|e| e.to_string());
    let named = |e: &String| e.contains("needs the `std-surface` feature");
    let want = cfg!(not(feature = "std-surface")).then_some(true);
    assert_eq!(refusal.as_ref().map(named), want, "{refusal:?}");
}

/// The rule is ADJACENCY: `name!` is a macro, `name !expr` is two statements.
///
/// MIND statements need no separator (`let a = 1 let b = 2` parses), so a bang divided from the
/// preceding name by whitespace or a comment really is a fresh unary-not statement, and
/// printing it as one is faithful to the grammar rather than a formatter rewrite. That
/// permissiveness is a real wart — it is what lets a mistyped macro survive at all — but
/// narrowing it is a grammar change affecting every `.mind` source, not a formatter fix. This
/// test pins the boundary so the distinction stays visible.
#[test]
fn separated_bang_is_a_statement_not_a_macro() {
    expect_all_accepted(
        "bang separated from name",
        &[
            "fn f(a: bool) -> bool { let c = a; a !(a); return c; }\n",
            "fn f(a: bool) -> bool { let c = a; a // note\n !(a); return c; }\n",
        ],
    );
}

/// `p .a` is a field of the value `p`, and `p.a` can be a path of an enum `p`. So the blank stays
/// behind the name of an enum at any depth, and behind each name of a file with an import.
#[test]
fn a_blank_behind_the_name_of_an_enum_is_kept() {
    let body = "fn f(p: P) -> i64 {\n    p .a\n}\n";
    for (head, is_kept) in [
        ("struct P {\n    a: i64,\n}\n", false),
        ("enum q {\n    X,\n}\n", false),
        ("enum p {\n    X,\n}\n", true),
        // `mod m` is a module with `std-surface` only, `module m` in each build.
        #[cfg(feature = "std-surface")]
        ("mod m {\n    enum p {\n        X,\n    }\n}\n", true),
        ("module m {\n    enum p {\n        X,\n    }\n}\n", true),
        ("import std.fs;\n", true),
    ] {
        let text = format_source(&format!("{head}\n{body}"), &Default::default());
        let text = text.unwrap_or_else(|why| panic!("{head}: {why}"));
        assert_eq!(text.contains("p .a"), is_kept, "{text}");
        assert_eq!(text.contains("p.a"), !is_kept, "{text}");
    }
}
