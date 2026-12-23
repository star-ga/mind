// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `-a[i]`, `!a[i]` and `-p.x` on the native path: a sign in front of an index or a field.
//!
//! The language applies the index or the field first. The frozen native compiler applies the
//! sign first, so the form is refused by name until it reads the form as the language does.
//! In brackets, `-(a[i])`, both agree. Two signs `- -a[i]` cancel in that compiler, which gives
//! the right value: such a pair is no sign.

use crate::ast::{Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::project::toolchain_pin::{MLIR_OR, MLIR_RERUN_SENTENCE};
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "native.sign_before_postfix";

/// `node` without the pairs `- -` in front of it.
fn unpaired(node: &Node) -> &Node {
    match node {
        Node::Neg { operand, .. } => match &**operand {
            Node::Neg { operand, .. } => unpaired(operand),
            _ => node,
        },
        _ => node,
    }
}

/// The signs of `module` that stand directly in front of an index or a field.
fn find(module: &Module) -> Vec<(char, Span)> {
    let mut found = Vec::new();
    // The walk reaches the inner sign of `- -a[i]` after the outer one.
    let mut paired = false;
    for item in &module.items {
        walk(item, &mut |node| {
            let (sign, operand, span) = match node {
                Node::Neg { operand, span } if !std::mem::take(&mut paired) => {
                    paired = matches!(**operand, Node::Neg { .. });
                    ('-', &**operand, *span)
                }
                Node::Not { operand, span } => ('!', unpaired(operand), *span),
                _ => return,
            };
            if matches!(operand, Node::IndexAccess { .. } | Node::FieldAccess { .. }) {
                found.push((sign, span));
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
    for (sign, span) in find(ast) {
        let (path, lo, hi) = locate(text, origins, span.start());
        let file = text.get(lo..hi).unwrap_or("");
        let start = span.start().saturating_sub(lo).min(file.len());
        let end = span.end().saturating_sub(lo).clamp(start, file.len());
        let operand = file.get(start..end).unwrap_or("").trim_start_matches(sign);
        let operand = operand.trim();
        let other = match sign {
            '-' => format!("write `0 - {operand}`"),
            _ => format!("compare `{operand} == 0`"),
        };
        let mut d = Diagnostic::error(
            "native",
            CODE,
            format!("the native compiler applies `{sign}` before the index or the field"),
        );
        d.span = Some(crate::diagnostics::Span::from_offsets(
            file,
            start,
            end,
            Some(path),
        ));
        d.help = Some(format!(
            "{other}, or put it in brackets: `{sign}({operand})`{MLIR_OR}"
        ));
        rendered.push(super::admission::render(std::slice::from_ref(&d), file));
    }
    if rendered.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{}\na sign in front of an index or a field is outside the native \
         backend.{MLIR_RERUN_SENTENCE} No artifact written. ({CODE})",
        rendered.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::{find, refuse};

    fn signs(body: &str) -> String {
        let source = format!("fn f(a: [i64; 2], i: i64) -> i64 {{ {body} }}\n");
        let module = crate::parser::parse(&source).expect("parse");
        find(&module).iter().map(|(sign, _)| *sign).collect()
    }

    #[test]
    fn a_sign_in_front_of_an_index_or_a_field_is_found_in_every_form() {
        for (body, want) in [
            ("return -a[i];", "-"),
            ("return !a[i];", "!"),
            ("return -p.x;", "-"),
            ("return !p.x;", "!"),
            ("return -t.0;", "-"),
            ("return g(-a[i]);", "-"),
            ("return b[-a[i]];", "-"),
            ("return -a[i] as i64;", "-"),
            ("let r = -a[i]; return r;", "-"),
            ("if i == 1 && !a[i] { return 1; } return 2;", "!"),
            ("while -a[i] < 0 { return i * -a[0]; } return 2;", "--"),
            ("return -(-a[i]);", "-"),
            ("return -!a[i];", "!"),
            ("return !!a[i];", "!"),
            ("return !-a[i];", "-"),
            ("return - - -a[i];", "-"),
            ("return !- -a[i];", "!"),
        ] {
            assert_eq!(signs(body), want, "{body}");
        }
        let konst = crate::parser::parse("const A: [i64; 2] = [1, 2];\nconst B: i64 = -A[0];");
        assert_eq!(find(&konst.expect("parse")).len(), 1);
    }

    #[test]
    fn every_other_sign_stays_valid() {
        for body in [
            "return -(a[i]);",
            "return !(a[i]);",
            "return 0 - a[i];",
            "return i - a[0];",
            "return -g(3);",
            "return -i as i64;",
            "return a[i - 1] * -1;",
            "return a[-i];",
            "return - -a[i];",
            "return -(- -a[i]);",
        ] {
            assert_eq!(signs(body), "", "{body}");
        }
    }

    #[test]
    fn the_refusal_says_what_to_write() {
        let source =
            "fn f(a: [i64; 2], i: i64) -> i64 {\n    let r = !a[i];\n    return -a[i];\n}\n";
        let module = crate::parser::parse(source).expect("parse");
        let origins = [("t.mind".to_string(), 0)];
        let text = refuse(&module, source, &origins).unwrap_err();
        for want in [
            "t.mind:2:",
            "compare `a[i] == 0`, or put it in brackets: `!(a[i])`",
            "t.mind:3:",
            "write `0 - a[i]`, or put it in brackets: `-(a[i])`",
            "(native.sign_before_postfix)",
        ] {
            assert!(text.contains(want), "{want}\n{text}");
        }
        assert!(
            refuse(
                &crate::parser::parse("fn f() -> i64 { return -1; }").unwrap(),
                "",
                &origins
            )
            .is_ok()
        );
    }
}
