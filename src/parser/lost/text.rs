// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusals that the written text decides: two statements on one line and a literal that its
//! type cannot hold.

use super::{Cx, Literal, Node, Span, only_a_value};

/// The suffixes of an integer literal, with the bits and the sign of each.
const SUFFIXES: [(&str, u32, bool); 10] = [
    ("usize", 64, false),
    ("isize", 64, true),
    ("u16", 16, false),
    ("u32", 32, false),
    ("u64", 64, false),
    ("i16", 16, true),
    ("i32", 32, true),
    ("i64", 64, true),
    ("u8", 8, false),
    ("i8", 8, true),
];

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The literal `text` with a suffix that its value does not fit. A decimal literal holds a
/// value of its type; a `0x`, `0o` or `0b` literal holds the bits of its type.
fn outside(text: &str, negated: bool) -> Option<&'static str> {
    let &(suffix, bits, signed) = SUFFIXES.iter().find(|(s, ..)| text.ends_with(s))?;
    let digits = text[..text.len() - suffix.len()].replace('_', "");
    let radix = match digits.get(..2) {
        Some("0x" | "0X") => 16,
        Some("0o" | "0O") => 8,
        Some("0b" | "0B") => 2,
        _ => 10,
    };
    let magnitude = u128::from_str_radix(&digits[if radix == 10 { 0 } else { 2 }..], radix);
    let largest = match (radix, signed) {
        (10, true) => (1u128 << (bits - 1)) - u128::from(!negated),
        _ => (1u128 << bits) - 1,
    };
    magnitude.is_ok_and(|m| m > largest).then_some(suffix)
}

impl Cx<'_, '_> {
    /// The text of `node` when it is an integer literal with a suffix.
    pub(super) fn suffixed(&self, node: &Node) -> Option<&str> {
        let Node::As { expr, span, .. } = node else {
            return None;
        };
        let text = self.src.get(span.start()..span.end())?.trim_end();
        let literal = matches!(**expr, Node::Lit(Literal::Int(_), _))
            && text.starts_with(|c: char| c.is_ascii_digit())
            && text.chars().all(is_word);
        literal.then_some(text)
    }

    pub(super) fn check(&mut self, node: &Node) {
        match node {
            Node::Neg { operand, span } => {
                if let Some(text) = self.suffixed(operand) {
                    self.fits(text.to_string(), true, *span);
                }
                self.below_i64(operand, *span);
            }
            Node::As { span, .. } => {
                if let Some(text) = self.suffixed(node) {
                    self.fits(text.to_string(), false, *span);
                }
            }
            // `1.2.3`: the second point reads as an element of the number.
            Node::Lit(Literal::Float(_), span) => {
                let rest = &self.src.as_bytes()[span.end()..];
                if matches!(rest, [b'.', d, ..] if d.is_ascii_digit()) {
                    let message = "a number has one point: write `1.23`, or two numbers";
                    self.refuse(*span, "E1005", message);
                }
            }
            Node::Match { arms, .. } => {
                arms.iter().for_each(|arm| self.pattern_suffixes(arm.span));
            }
            _ => {}
        }
    }

    fn fits(&mut self, text: String, negated: bool, at: Span) {
        if let Some(suffix) = outside(&text, negated) {
            let sign = if negated { "-" } else { "" };
            let message = format!(
                "`{sign}{text}` is outside the values of `{suffix}`: write a value of \
                 `{suffix}`, or a cast `(n as {suffix})` when the bits are meant"
            );
            self.refuse(at, "E1005", message);
        }
    }

    /// Each literal with a suffix in the pattern that begins at `arm`.
    fn pattern_suffixes(&mut self, arm: Span) {
        let text = &self.src[arm.start()..arm.end()];
        let end = text.find("=>").unwrap_or(0);
        let pattern = &text[..end];
        if pattern.contains(['"', '\'']) {
            return;
        }
        let pattern = pattern.split(" if ").next().unwrap_or_default();
        let mut wrong = Vec::new();
        let mut before = "";
        for word in pattern.split_inclusive(|c: char| !is_word(c)) {
            let token = word.trim_end_matches(|c: char| !is_word(c));
            if token.starts_with(|c: char| c.is_ascii_digit()) {
                wrong.push((token.to_string(), before.trim_end().ends_with('-')));
            }
            before = word;
        }
        for (token, negated) in wrong {
            self.fits(token, negated, arm);
        }
    }

    /// A decimal literal above 2^63 keeps the bits of another value, so its negation is not
    /// the number that is written.
    fn below_i64(&mut self, operand: &Node, at: Span) {
        let literal = match operand {
            Node::As { expr, .. } => expr,
            other => other,
        };
        let Node::Lit(Literal::Int(n), span) = literal else {
            return;
        };
        // An unsigned value of 64 bits holds these bits.
        let whole = self.src[at.start()..at.end()].trim_end();
        let cast = self.src[at.end()..].trim_start().strip_prefix("as ");
        let to =
            |ty: &&str| whole.ends_with(ty) || cast.is_some_and(|c| c.trim_start().starts_with(ty));
        if ["u64", "usize"].iter().any(to) {
            return;
        }
        let text = &self.src[span.start()..span.end()];
        let decimal = text.starts_with(|c: char| c.is_ascii_digit())
            && !matches!(
                text.as_bytes(),
                [b'0', b'x' | b'X' | b'o' | b'O' | b'b' | b'B', ..]
            );
        if *n < 0 && *n != i64::MIN && decimal {
            let message = "this literal is below -9223372036854775808, the smallest `i64`";
            self.refuse(at, "E1005", message);
        }
    }

    /// The statements of one block, or the items of a module (`body` false).
    pub(super) fn list(&mut self, statements: &[Node], body: bool) {
        if self.around.is_some() {
            super::twice::list_of(statements, self.src, &mut self.found);
        }
        for (i, statement) in statements.iter().enumerate() {
            if i == 0 || !only_a_value(statement) {
                continue;
            }
            let start = statement.span().start();
            let before = self.src[..start].trim_end_matches([' ', '\t', '\r', '(']);
            // `pub(crate)` reads as `pub` and a value, which changes nothing.
            if before.ends_with(['\n', ';', '{']) || before.is_empty() || before.ends_with("pub") {
                continue;
            }
            let prev = &statements[i - 1];
            let rest = &self.src[start..];
            if before.ends_with('}') {
                // With a value in its first branch, the `if` reads as the left side of `-`.
                let valued = matches!(
                    prev,
                    Node::If {
                        then_branch,
                        else_branch: Some(_),
                        ..
                    } if then_branch.last().is_some_and(only_a_value)
                );
                if rest.starts_with('-') && valued {
                    let message = "an `if` that begins a statement ends at its `}`, so `-` here \
                                   begins a new one: write `(if c { a } else { b }) - n`";
                    self.refuse(statement.span(), "E2001", message);
                }
                continue;
            }
            // `1__0` and `1.5f32` are no names of the file, and `check` refuses them as such.
            // `use a(1);` and `"a" "b"` are read as they are (pinned by the twin tables).
            let suffix = before.ends_with(|c: char| c.is_ascii_digit())
                && ["_", "f32", "f64"].iter().any(|s| rest.starts_with(s));
            let strings =
                matches!(statement, Node::Lit(Literal::Str(_), _)) && before.ends_with('"');
            if suffix || strings || matches!(prev, Node::Import { .. }) {
                continue;
            }
            // The last value of a block may follow a statement on its line.
            let last = body && i + 1 == statements.len() && !only_a_value(prev);
            let split = before.ends_with(is_word) && rest.starts_with(|c: char| c.is_ascii_digit());
            let braces = matches!(statement, Node::SetLit { .. } | Node::MapLit { .. });
            if !last || split || braces {
                let message = "two statements stand on one line and the second does nothing: \
                               write one value here, or `;` between two statements (a record \
                               is `Name { field: value }`)";
                self.refuse(statement.span(), "E1103", message);
            }
        }
    }
}
