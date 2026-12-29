// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number at the place of a `bool` on the native path.
//!
//! The typed pass writes `n != 0` there into the tree (`int_types::places::truths`), and the
//! frozen native compiler reads the text. So the comparison is written into the text, at the same
//! places, and both back ends run one program. A place where the text does not take it is refused
//! by name behind the rules of the lane: the number would stay as it is.

use super::admission::render;
use super::float_separator::locate;
use crate::ast::{Module, Span};
use crate::build::native_image::compose_user_region;
use crate::diagnostics::{Diagnostic, report_sign_changes, severity_of};
use crate::eval::int_types::places::truths::truth_places;
use crate::parser::one_parse;
use crate::project::toolchain_pin::MLIR_OR;
use crate::type_checker::lowering_refusals::number_truths;

const CODE: &str = "native.number_in_bool";

/// `sources` with the comparison at each such place, and the refusal of the places when one of
/// them does not take it. `origins` are the files of the composed sources.
pub(super) fn route(
    sources: Vec<Vec<u8>>,
    origins: &[(String, usize)],
) -> (Vec<Vec<u8>>, Option<String>) {
    let region = compose_user_region(&sources);
    let parsed = std::str::from_utf8(&region)
        .ok()
        .filter(|text| text.contains("bool"))
        .and_then(|text| Some((text, one_parse::parse(text)?)));
    let Some((text, tree)) = parsed else {
        return (sources, None);
    };
    let module = &tree.0;
    let places = truth_places(module);
    if places.is_empty() {
        return (sources, None);
    }
    let code = crate::parser::blank_comments(text);
    let trimmed = |at: &Span| trimmed(&code, *at);
    let mut all: Vec<Span> = places.iter().flatten().map(trimmed).collect();
    all.sort_by_key(|at| at.start());
    let mut compared = written(&sources, text, &all);
    if !takes(&compared) {
        return (sources, Some(refusal(text, &all, origins)));
    }
    // `if c { flag } else { n }`: the text without the comparison of `flag` has no number left.
    for end in places.iter().filter(|ends| ends.len() > 1).flatten() {
        let end = trimmed(end);
        let others: Vec<Span> = all.iter().copied().filter(|at| *at != end).collect();
        let without = written(&sources, text, &others);
        if takes(&without) {
            (all, compared) = (others, without);
        }
    }
    let places = all;
    warn(module, text, &places, origins);
    (compared, None)
}

/// `at` without the blanks and the comments at its two ends.
fn trimmed(code: &str, at: Span) -> Span {
    let value = &code[at.start()..at.end()];
    let end = at.start() + value.trim_end().len();
    Span::new(at.end() - value.trim_start().len(), end)
}

/// What stands in front of `number` and behind it when it is compared with 0.
fn comparison(number: &str) -> [&'static str; 2] {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    match number.chars().all(word) {
        true => ["", " != 0"],
        false => ["(", ") != 0"],
    }
}

/// The sources of `text` with the comparison at `places`. The parts are put in and no text is
/// replaced, for a place can stand inside of another one: `let b: bool = f(n);`.
fn written(sources: &[Vec<u8>], text: &str, places: &[Span]) -> Vec<Vec<u8>> {
    let parts = places.iter().flat_map(|place| {
        let (from, end) = (place.start(), place.end());
        let [before, behind] = comparison(&text[from..end]);
        // At one offset the ends stand in front of the starts, and the inner end in front of the
        // outer end.
        [(end, end - from, behind), (from, usize::MAX, before)]
    });
    let mut parts: Vec<_> = parts.collect();
    parts.sort_unstable();
    let mut start = 0;
    let texts = sources.iter().map(|source| {
        let (from, end) = (start, start + source.len());
        start = end + 1;
        let mut out = source.clone();
        let inside = |part: &&(usize, usize, &str)| (from..=end).contains(&part.0);
        for (at, _, part) in parts.iter().rev().filter(inside) {
            out.splice(at - from..at - from, part.bytes());
        }
        out
    });
    texts.collect()
}

/// Does the text parse, with no number left at the place of a `bool`?
fn takes(sources: &[Vec<u8>]) -> bool {
    let region = compose_user_region(sources);
    let text = std::str::from_utf8(&region).ok();
    let tree = text.and_then(one_parse::parse);
    tree.is_some_and(|tree| truth_places(&tree.0).is_empty())
}

/// The span `at` of `text` in its own file, and the text of that file.
fn in_file<'t>(
    text: &'t str,
    at: Span,
    origins: &[(String, usize)],
) -> (crate::diagnostics::Span, &'t str) {
    let (path, from, end) = locate(text, origins, at.start());
    let file = &text[from..end];
    let (start, stop) = (at.start() - from, (at.end() - from).min(file.len()));
    let span = crate::diagnostics::Span::from_offsets(file, start, stop, Some(path));
    (span, file)
}

/// Print the warnings of the check about `places`: the text that is built does not have them.
fn warn(module: &Module, text: &str, places: &[Span], origins: &[(String, usize)]) {
    let meets = |a: Span| {
        let mut all = places.iter();
        all.any(|b| a.start() < b.end() && b.start() < a.end())
    };
    for found in number_truths(module) {
        if meets(found.span) {
            let (span, file) = in_file(text, found.span, origins);
            let mut warning = Diagnostic::error("type-check", found.code, found.message);
            warning.severity = severity_of(found.code);
            warning.span = Some(span);
            warning.help = Some(found.help.to_string());
            report_sign_changes(vec![warning], file);
        }
    }
}

fn refusal(text: &str, places: &[Span], origins: &[(String, usize)]) -> String {
    let refused = places.iter().map(|at| {
        let (span, file) = in_file(text, *at, origins);
        let message = "the native back end does not change this number into a `bool`";
        let mut refused = Diagnostic::error("native", CODE, message);
        refused.span = Some(span);
        refused.help = Some(format!("write the comparison `n != 0`{MLIR_OR}"));
        render(&[refused], file)
    });
    let refused: Vec<_> = refused.collect();
    format!("{}\nNo artifact written. ({CODE})", refused.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::route;

    fn routed(sources: &[&str]) -> (Vec<String>, Option<String>) {
        let mut start = 0;
        let origins = sources.iter().enumerate().map(|(at, source)| {
            let origin = (format!("{at}.mind"), start);
            start += source.len() + 1;
            origin
        });
        let origins: Vec<_> = origins.collect();
        let bytes = sources.iter().map(|s| s.as_bytes().to_vec()).collect();
        let (texts, refusal) = route(bytes, &origins);
        let texts = texts.into_iter().map(|s| String::from_utf8(s).unwrap());
        (texts.collect(), refusal)
    }

    #[test]
    fn the_comparison_stands_at_each_place() {
        for (source, want) in [
            (
                "fn f(n: i64) -> i64 { let b: bool = n; return 1; }",
                "= n != 0;",
            ),
            (
                "fn f(n: i64) -> i64 { let b: bool = n & 4; return 1; }",
                "= (n & 4) != 0;",
            ),
            (
                "fn f(n: i64) -> i64 { let mut b: bool = true; b = n; return 1; }",
                "b = n != 0;",
            ),
            ("fn f(n: i64) -> bool { return n; }", "return n != 0;"),
            ("fn f(n: i64) -> bool { n - 1 }", "{ (n - 1) != 0 }"),
            (
                "fn f(n: i64) -> bool { n // the number\n}",
                "{ n != 0 // the number\n}",
            ),
            (
                "fn g(b: bool) -> i64 { return 1; } fn f(n: i64) -> i64 { return g(n + 1); }",
                "g((n + 1) != 0)",
            ),
            (
                "fn f(n: i64) -> i64 { let b: bool = if n > 2 { n } else { 0 }; return 1; }",
                "{ n != 0 } else { 0 }",
            ),
            (
                "fn f(n: i64, t: bool) -> bool { if n > 2 { t } else { n } }",
                "{ t } else { n != 0 }",
            ),
            (
                "fn g(b: bool) -> i64 { return 2; } fn f(n: i64) -> bool { return g(n); }",
                "return (g(n != 0)) != 0;",
            ),
            (
                "fn g(b: bool) -> i64 { return 2; } fn f(n: i64) -> bool { g(g(n - 1) & 2) & g(n) }",
                "{ (g((g((n - 1) != 0) & 2) != 0) & g(n != 0)) != 0 }",
            ),
            (
                "fn f(n: i64) -> bool { return if n > 2 { n - 4 } else { n }; }",
                "{ (n - 4) != 0 } else { n != 0 }",
            ),
        ] {
            let (texts, refusal) = routed(&[source]);
            assert!(refusal.is_none(), "{source}\n{refusal:?}");
            assert!(texts[0].contains(want), "{want}\n{}", texts[0]);
        }
    }

    #[test]
    fn a_text_without_such_a_place_stays() {
        for source in [
            "fn f(n: i64) -> i64 { return n; }",
            "fn f(n: i64) -> bool { return n > 2; }",
            "fn f() -> i64 { let b: bool = 1; let c: bool = b; return 1; }",
            "fn f(n: i64) -> i64 { let b: bool = n",
        ] {
            assert_eq!(routed(&[source]), (vec![source.to_string()], None));
        }
    }

    #[test]
    fn each_source_has_its_own_places() {
        let a = "fn a(n: i64) -> bool { return n; }";
        let b = "fn b(n: i64) -> bool { return n; }";
        let (texts, _) = routed(&[a, b]);
        let want = |source: &str| source.replace("return n", "return n != 0");
        assert_eq!(texts, [want(a), want(b)]);
    }

    #[test]
    fn a_place_that_the_text_does_not_give_is_refused_at_its_line() {
        let a = "fn a(n: i64) -> i64 { return n; }\n";
        let b = "fn b() -> i64 {\n    let mut t: bool = true;\n    t += true;\n    return 1;\n}\n";
        let (texts, refusal) = routed(&[a, b]);
        assert_eq!(texts, [a, b]);
        let refusal = refusal.expect("a refusal");
        for want in ["1.mind:3:5", "`n != 0`", "(native.number_in_bool)"] {
            assert!(refusal.contains(want), "{want}\n{refusal}");
        }
    }
}
