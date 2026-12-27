// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `a..=b` on the native path.
//!
//! The parser gives the tree of the exclusive loop one past `b`, but the frozen native compiler
//! reads the text and takes the `=` for the start of the end. The form is refused by name.

use crate::ast::{Literal, Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::project::toolchain_pin::{MLIR_OR, MLIR_RERUN_SENTENCE};
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "native.inclusive_range";

/// The file that `offset` of the composed `text` lies in: its path, its start and its end.
fn locate<'a>(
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

/// One refusal at `span` of the composed `text`, shown in the file that the span lies in.
fn render_at(
    code: &'static str,
    message: String,
    help: String,
    span: Span,
    text: &str,
    origins: &[(String, usize)],
) -> String {
    let (path, lo, hi) = locate(text, origins, span.start());
    let file = text.get(lo..hi).unwrap_or("");
    let start = span.start().saturating_sub(lo).min(file.len());
    let end = span.end().saturating_sub(lo).clamp(start, file.len());
    let mut d = Diagnostic::error("native", code, message);
    d.span = Some(crate::diagnostics::Span::from_offsets(
        file,
        start,
        end,
        Some(path),
    ));
    d.help = Some(help);
    super::admission::render(std::slice::from_ref(&d), file)
}

/// Refuse each `..=` header at its place. `text` and `origins` are those of the composed program.
pub(super) fn refuse(ast: &Module, text: &str, origins: &[(String, usize)]) -> Result<(), String> {
    let source = |span: Span| text.get(span.start()..span.end()).unwrap_or("");
    let mut rendered = Vec::new();
    for item in &ast.items {
        walk(item, &mut |node| {
            let Node::For {
                start,
                end,
                inclusive,
                ..
            } = node
            else {
                return;
            };
            // Only directly behind the start: a `..=` further on can stand in a comment.
            let rest = text.get(start.span().end()..).unwrap_or("");
            if !rest.trim_start().starts_with("..=") {
                return;
            }
            // A literal that stayed exclusive in the tree is the end of the form to write.
            let next = match &**end {
                _ if *inclusive => None,
                Node::Lit(Literal::Int(n), _) => Some(*n),
                Node::Neg { operand, .. } => match **operand {
                    Node::Lit(Literal::Int(n), _) => Some(n.wrapping_neg()),
                    _ => None,
                },
                _ => None,
            };
            let from = source(start.span());
            let help = match next {
                // A literal above 2^63 - 1 is in the tree as its bits: written without a sign.
                Some(next) if source(end.span()).starts_with('-') => {
                    format!("write `{from}..{next}`{MLIR_OR}")
                }
                Some(next) => format!("write `{from}..{}`{MLIR_OR}", next as u64),
                None => format!(
                    "below the largest value of its type, write `{from}..{} + 1`{MLIR_OR}",
                    source(end.span())
                ),
            };
            let message = "the native compiler does not take `..=`".to_string();
            let span = Span::new(start.span().start(), end.span().end());
            rendered.push(render_at(CODE, message, help, span, text, origins));
        });
    }
    if rendered.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{}\nan inclusive range is outside the native backend.{MLIR_RERUN_SENTENCE} \
         No artifact written. ({CODE})",
        rendered.join("\n")
    ))
}

// The low-level-only parser refuses `..=` itself.
#[cfg(all(test, feature = "std-surface"))]
mod tests {
    use super::refuse;

    /// The forms that the refusal of `header` says to write.
    fn forms(header: &str) -> Vec<String> {
        let source = format!("fn f(a: i64, v: [i64; 2]) {{ {header} {{ }} }}\n");
        let module = crate::parser::parse(&source).expect("parse");
        let origins = [("t.mind".to_string(), 0)];
        let said = refuse(&module, &source, &origins).err().unwrap_or_default();
        said.lines()
            .filter_map(|line| line.split_once("help: write `")?.1.split_once('`'))
            .map(|(form, _)| form.to_string())
            .collect()
    }

    #[test]
    fn each_inclusive_header_is_found_with_the_exclusive_form() {
        for (header, want) in [
            ("for x in 0..=3", "0..4"),
            ("for x in 0 ..= 3", "0..4"),
            ("for x in a..=-1", "a..0"),
            ("for x in a..=-5", "a..-4"),
            ("for x in a + 1..=5", "a + 1..6"),
            ("for x in (a)..=5", "(a)..6"),
            ("for x in v[0]..=5", "v[0]..6"),
            ("for x in g(a)..=5", "g(a)..6"),
            ("for x in a as i64..=5", "a as i64..6"),
            ("for x in -a..=0xF", "-a..16"),
            (
                "for x in a..=18446744073709551610",
                "a..18446744073709551611",
            ),
            ("for x in a..=9223372036854775808", "a..9223372036854775809"),
            (
                "for x in a..=-9223372036854775808",
                "a..-9223372036854775807",
            ),
            (
                "if a == 0 { for x in 1..=2 { } } for y in 3..=4",
                "1..3 3..5",
            ),
        ] {
            assert_eq!(forms(header).join(" "), want, "{header}");
        }
    }

    #[test]
    fn every_other_range_stays_valid() {
        for header in [
            "for x in 0..3",
            "for x in a..a + 1",
            "for x in a.. // ..=\n3",
            "for x in v",
        ] {
            assert!(forms(header).is_empty(), "{header}");
        }
    }

    #[test]
    fn the_refusal_says_what_to_write() {
        let source = "fn f() {\n    for x in 0..=3 {}\n}\n";
        let module = crate::parser::parse(source).expect("parse");
        let origins = [("t.mind".to_string(), 0)];
        let text = refuse(&module, source, &origins).unwrap_err();
        for want in ["t.mind:2:", "write `0..4`", "(native.inclusive_range)"] {
            assert!(text.contains(want), "{want}\n{text}");
        }
    }
}
