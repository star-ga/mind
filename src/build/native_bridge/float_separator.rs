// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float literal with `_` behind the point or in the exponent on the native path.
//!
//! The frozen native compiler ends such a number at the `_` and reads what follows as the
//! next statement, so the form is refused by name until it reads the literal as the
//! language does. An `_` between digits in front of the point is read by both.

use crate::ast::{Literal, Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::project::toolchain_pin::{MLIR_OR, MLIR_RERUN_SENTENCE};
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "native.float_digit_separator";

/// The float literals of `module` that have such an `_` in `text`.
fn find(module: &Module, text: &str) -> Vec<Span> {
    let mut found = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            let Node::Lit(Literal::Float(_), span) = node else {
                return;
            };
            let word = text.get(span.start()..span.end()).unwrap_or("");
            let tail = word.find(['.', 'e', 'E']).map_or("", |i| &word[i..]);
            if tail.contains('_') {
                found.push(*span);
            }
        });
    }
    found
}

/// The file that `offset` of the composed `text` lies in: its path, its start and its end.
pub(super) fn locate<'a>(
    text: &str,
    origins: &'a [(String, usize)],
    offset: usize,
) -> (&'a str, usize, usize) {
    let offset = offset.min(text.len());
    let i = origins
        .iter()
        .rposition(|(_, start)| *start <= offset)
        .unwrap_or(0);
    let (path, start) = origins
        .get(i)
        .map_or(("<input>", 0), |(p, s)| (p.as_str(), *s));
    let end = origins.get(i + 1).map_or(text.len(), |(_, s)| *s);
    (path, start.min(text.len()), end.min(text.len()))
}

/// Refuse each of them at its place. `text` and `origins` are those of the composed program.
pub(super) fn refuse(ast: &Module, text: &str, origins: &[(String, usize)]) -> Result<(), String> {
    let mut rendered = Vec::new();
    for span in find(ast, text) {
        let (path, lo, hi) = locate(text, origins, span.start());
        let file = text.get(lo..hi).unwrap_or("");
        let start = span.start().saturating_sub(lo).min(file.len());
        let end = span.end().saturating_sub(lo).clamp(start, file.len());
        let plain = file.get(start..end).unwrap_or("").replace('_', "");
        let mut d = Diagnostic::error(
            "native",
            CODE,
            "the native compiler ends this number at the `_`",
        );
        d.span = Some(crate::diagnostics::Span::from_offsets(
            file,
            start,
            end,
            Some(path),
        ));
        d.help = Some(format!("write `{plain}`{MLIR_OR}"));
        rendered.push(super::admission::render(std::slice::from_ref(&d), file));
    }
    if rendered.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{}\nan `_` behind the point or in the exponent of a float is outside the native \
         backend.{MLIR_RERUN_SENTENCE} No artifact written. ({CODE})",
        rendered.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::{MLIR_OR, find, refuse};

    fn found(source: &str) -> usize {
        let module = crate::parser::parse(source).expect(source);
        find(&module, source).len()
    }

    #[test]
    fn the_literal_is_found_in_every_place_that_holds_one() {
        for source in [
            "const C: f64 = 1.000_5;",
            "fn f() -> f64 { return 8.3_05; }",
            "fn f() -> f64 { return -8.3_05; }",
            "fn f() -> f64 { let a: f64 = 1e1_0; a }",
            "fn f() -> f64 { let mut a: f64 = 0.0; a = 2.5e-0_1; a }",
            "fn f() -> f64 { g(1.5E1_0) }",
            "fn f(x: f64) -> i64 { if x == 0.2_5 { return 1; } return 2; }",
            "fn f(x: f64) -> i64 { while x < 0.2_5 { return 1; } return 2; }",
            "fn f() -> i64 { let a = [8.3_05]; 0 }",
            "fn f() -> i64 { let a = (8.3_05, 1); 0 }",
            "fn f() -> i64 { let p = P { x: 8.3_05 }; 0 }",
            "fn f() -> i64 { (8.3_05 * 10.0) as i64 }",
            "fn f(x: i64) -> f64 { match x { 0 => 8.3_05, _ => 1.0 } }",
            "fn f(s: S) -> i64 { s.g(8.3_05) }",
            "impl T for S { fn g(self) -> f64 { 8.3_05 } }",
        ] {
            assert_eq!(found(source), 1, "{source}");
        }
    }

    #[test]
    fn every_other_number_stays_valid() {
        for source in [
            "fn f() -> f64 { 1_0.0 }",
            "fn f() -> f64 { 1_000.5e3 }",
            "fn f() -> f64 { 1_0e5 }",
            "fn f() -> i64 { 1_000 }",
            "fn f() -> f64 { 8.305 }",
        ] {
            assert_eq!(found(source), 0, "{source}");
        }
    }

    #[test]
    fn the_refusal_says_what_to_write() {
        let source = "fn f() -> f64 {\n    return 8.3_05;\n}\n";
        let module = crate::parser::parse(source).expect("parse");
        let origins = [("t.mind".to_string(), 0)];
        let text = refuse(&module, source, &origins).unwrap_err();
        let write = format!("write `8.305`{MLIR_OR}");
        for want in ["t.mind:2:", &write, "(native.float_digit_separator)"] {
            assert!(text.contains(want), "{want}\n{text}");
        }
    }
}
