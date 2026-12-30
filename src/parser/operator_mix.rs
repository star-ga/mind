// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E1106: operators that need parentheses (spec/v1.0/language.md, "Precedence rules").
//!
//! A bit operator has no level beside another bit operator or beside arithmetic. A bit
//! expression stands with no parentheses beside a comparison, `&&` and `||`. The parser keeps
//! the tree it always built. Release 0.10 warns and builds that tree; release 0.11 refuses the
//! text ([`MIXED_IS_REFUSED`]). `mindc check --fix` writes the parentheses of the tree.
//
// Rust today; the MIND replacement is `op_mix` of examples/mindc_mind/nb_parse_ops.mind.

use super::{Code, P, PrattOp};
use crate::diagnostics::{Diagnostic, Severity, Span};
use crate::lint::rule::Fix;

/// The one switch of the Rust front end: `true` turns the warning into the refusal of 0.11.
/// The switch of the MIND front end is `mix_refused` of examples/mindc_mind/nb_parse_ops.mind.
pub(super) const MIXED_IS_REFUSED: bool = false;

/// What a warning adds to the text of the refusal.
const WAITS: &str = "; this is an error from 0.11 on";

/// The diagnostics of the mixed operators of `source`: errors when `refused`, else warnings.
pub fn mixed_operators(source: &str, file: Option<&str>, refused: bool) -> Vec<Diagnostic> {
    if !source.contains(['&', '|', '^']) && !source.contains("<<") && !source.contains(">>") {
        return Vec::new();
    }
    let code = Code::new(source);
    let Some((p, _)) = reader(&code, false) else {
        return Vec::new();
    };
    let mut found = refusals(&p.mixed, source, file);
    if !refused {
        for diagnostic in &mut found {
            diagnostic.severity = Severity::Warning;
            diagnostic.message.push_str(WAITS);
        }
    }
    found
}

/// The warnings for `source` while a mix builds; none when the parse refuses it.
pub(crate) fn mixed_warnings(source: &str, file: Option<&str>) -> Vec<Diagnostic> {
    match MIXED_IS_REFUSED {
        true => Vec::new(),
        false => mixed_operators(source, file, false),
    }
}

/// The operator that made an operand, and where its own two operands meet.
#[derive(Clone, Copy)]
pub(super) struct Joined {
    op: PrattOp,
    left_end: usize,
    right_start: usize,
}

/// One operand that needs parentheses: the whole expression, the range that the reading of the
/// parser encloses, and what to tell.
pub(super) struct Mix {
    at: (usize, usize),
    enclosed: (usize, usize),
    message: String,
}

#[derive(PartialEq)]
enum Class {
    Arithmetic,
    /// `&`, `|` or `^`: each chains with itself.
    Chain(u8),
    Shift,
}

/// `None` for a comparison, `&&`, `||` and `as`.
fn class(op: PrattOp) -> Option<Class> {
    use super::BitToken::{And, Or, Shl, Shr, Xor};
    match op {
        PrattOp::Arith(_) | PrattOp::TensorMatmul | PrattOp::TensorElem(_) => {
            Some(Class::Arithmetic)
        }
        PrattOp::Bit(And) => Some(Class::Chain(0)),
        PrattOp::Bit(Or) => Some(Class::Chain(1)),
        PrattOp::Bit(Xor) => Some(Class::Chain(2)),
        PrattOp::Bit(Shl | Shr) => Some(Class::Shift),
        _ => None,
    }
}

/// Does an operand made by `inner` need parentheses beside `outer`?
fn needs_parentheses(outer: PrattOp, inner: PrattOp, inner_is_left: bool) -> bool {
    match (class(outer), class(inner)) {
        (Some(Class::Arithmetic), Some(inner)) => inner != Class::Arithmetic,
        (Some(Class::Chain(o)), Some(Class::Chain(i))) => o != i || !inner_is_left,
        (Some(_), Some(_)) => true,
        _ => false,
    }
}

/// `src[from..to]` on one line, with parentheses round `src[open..close]`.
fn bracketed(src: &str, (from, to): (usize, usize), (open, close): (usize, usize)) -> String {
    let inner = src[open..close].trim();
    let text = format!("{}({inner}){}", &src[from..open], &src[close..to]);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl P<'_> {
    /// Note each operand of `op` that needs parentheses. `at` is where the left operand starts
    /// and ends and where the right one starts; the right one ends at the cursor. Returns what
    /// `op` made.
    pub(super) fn note_mix(
        &mut self,
        op: PrattOp,
        at: [usize; 3],
        left: Option<Joined>,
        right: Option<Joined>,
    ) -> Joined {
        let [from, left_end, right_start] = at;
        let left = left.filter(|i| needs_parentheses(op, i.op, true));
        let right = right.filter(|i| needs_parentheses(op, i.op, false));
        if left.is_none() && right.is_none() {
            // Nearly each operator. Blanks at the end of `left_end` do no harm: its readers trim.
            return Joined {
                op,
                left_end,
                right_start,
            };
        }
        let src = self.src;
        let from = src.len() - src[from..].trim_start().len();
        let left_end = src[..left_end].trim_end().len();
        let end = src[..self.pos].trim_end().len();
        let symbol = |joined: &Joined| src[joined.left_end..joined.right_start].trim();
        let this = Joined {
            op,
            left_end,
            right_start,
        };
        if let Some(inner) = left {
            let other = (inner.right_start, end);
            let names = [symbol(&inner), symbol(&this)];
            self.mix((from, end), (from, left_end), other, names);
        }
        if let Some(inner) = right {
            let other = (from, src[..inner.left_end].trim_end().len());
            let names = [symbol(&this), symbol(&inner)];
            self.mix((from, end), (right_start, end), other, names);
        }
        this
    }

    fn mix(
        &mut self,
        at: (usize, usize),
        enclosed: (usize, usize),
        other: (usize, usize),
        [first, second]: [&str; 2],
    ) {
        let kept = bracketed(self.src, at, enclosed);
        let other = bracketed(self.src, at, other);
        let message = format!(
            "`{first}` and `{second}` need parentheses: write `{kept}` (the value that this text \
             had before) or `{other}`"
        );
        self.mixed.push(Mix {
            at,
            enclosed,
            message,
        });
    }
}

/// One refusal for each mixed operand, in the order of the text.
pub(super) fn refusals(mixed: &[Mix], src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut found: Vec<&Mix> = mixed.iter().collect();
    found.sort_by_key(|m| (m.at, m.enclosed));
    found.dedup_by_key(|m| m.enclosed);
    let refusal = |m: &&Mix| {
        let at = Span::from_offsets(src, m.at.0, m.at.1, file);
        Diagnostic::error("parse", "E1106", m.message.clone()).with_span(at)
    };
    found.iter().map(refusal).collect()
}

/// The parser of `code`, for the two readers of `check --fix`.
fn reader<'a>(code: &'a Code<'a>, transparent: bool) -> Option<(P<'a>, crate::ast::Module)> {
    let mut p = P::new(&code.text);
    p.enum_scope = crate::qualified_enums::ParseScope::default();
    p.transparent_parens = transparent;
    let module = p.parse_code(code).ok()?;
    Some((p, module))
}

/// The one edit that writes the parentheses of the reading of the parser into `source`.
pub(crate) fn fix(source: &str) -> Option<Fix> {
    let code = Code::new(source);
    let (p, _) = reader(&code, false)?;
    let mut marks: Vec<(usize, char)> = Vec::new();
    let mut enclosed: Vec<(usize, usize)> = p.mixed.iter().map(|m| m.enclosed).collect();
    enclosed.sort_unstable();
    enclosed.dedup();
    for (open, close) in enclosed {
        marks.extend([(open, '('), (close, ')')]);
    }
    marks.sort_unstable_by_key(|&(at, _)| at);
    let range = marks.first()?.0..marks.last()?.0;
    let mut replacement = String::new();
    let mut from = range.start;
    for (at, mark) in marks {
        replacement.push_str(&source[from..at]);
        replacement.push(mark);
        from = at;
    }
    Some(Fix { range, replacement })
}

/// Does `after` hold the tree of `before`, parentheses aside, with nothing left to enclose?
pub(crate) fn keeps_reading(before: &str, after: &str) -> bool {
    let read = |source: &str| {
        let code = Code::new(source);
        let (p, module) = reader(&code, true)?;
        let items: Vec<String> = module.items.iter().map(crate::fmt::guard::shape).collect();
        Some((items, p.mixed.is_empty()))
    };
    matches!(
        (read(before), read(after)),
        (Some((old, _)), Some((new, true))) if old == new
    )
}
