// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The binary operators: the table of the Pratt parser and its loop.
//! `operator_mix.rs` holds which of them need parentheses (E1106).

use super::{P, ParseError};
use crate::ast::{BinOp, Node, Span, TensorElemOp};

/// Operator-token kind used by the Pratt expression parser
/// (`P::parse_pratt`). Held separate from the AST `BinOp`/`BitOp`/`LogicalOp`
/// enums so the dispatch table stays a single, pointer-free value.
#[derive(Debug, Clone, Copy)]
pub(super) enum PrattOp {
    LogicalOr,
    LogicalAnd,
    Cmp(BinOp),
    Arith(BinOp),
    Bit(BitToken),
    /// `expr as type` postfix cast (right operand is a `TypeAnn`,
    /// not an expression).
    AsCast,
    /// RFC 0012 Phase B: `A @ B` tensor matmul. Precedence: between
    /// elementwise-mul/div and elementwise-add/sub (tighter than add,
    /// same group as ordinary multiplication).
    TensorMatmul,
    /// RFC 0012 Phase B: `A .+ B`, `A .- B`, `A .* B`, `A ./ B`
    /// elementwise tensor operators.
    TensorElem(TensorElemOp),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum BitToken {
    Or,
    And,
    Xor,
    Shl,
    Shr,
}

#[cfg(feature = "std-surface")]
impl From<BitToken> for crate::ast::BitOp {
    fn from(token: BitToken) -> Self {
        match token {
            BitToken::Or => Self::Or,
            BitToken::And => Self::And,
            BitToken::Xor => Self::Xor,
            BitToken::Shl => Self::Shl,
            BitToken::Shr => Self::Shr,
        }
    }
}

impl P<'_> {
    /// Pratt operator-precedence parser for expressions (mindc 0.2.5).
    ///
    /// Replaces the recursive-descent chain
    /// (`parse_logical_or` → `parse_logical_and` → `parse_comparison`
    /// → `parse_additive` → `parse_bitwise` → `parse_multiplicative`)
    /// with a single dispatch loop driven by a binding-power table.
    ///
    /// Precedence (higher binds tighter; left-associative throughout):
    ///
    /// | level | operators                | (lbp, rbp) |
    /// |-------|--------------------------|------------|
    /// | 1     | `\|\|`                   | (1, 2)     |
    /// | 2     | `&&`                     | (3, 4)     |
    /// | 3     | `==` `!=` `<` `<=` `>` `>=` | (5, 6) |
    /// | 4     | `+` `-`                  | (9, 10)    |
    /// | 5     | `\|` `&` `^` `<<` `>>`   | (11, 12)   |
    /// | 6     | `*` `/`                  | (13, 14)   |
    /// | 7     | `as` (postfix cast)      | (15, _)    |
    /// | leaf  | `parse_atom`             | —          |
    ///
    /// The chain is preserved exactly: ordering matches the prior recursive
    /// descent, so AST output is byte-for-byte identical for all valid
    /// programs.
    #[inline]
    pub(super) fn parse_expr(&mut self) -> Result<Node, ParseError> {
        self.sub(|p| p.parse_pratt(0))
    }

    fn parse_pratt(&mut self, min_bp: u8) -> Result<Node, ParseError> {
        let from = self.pos;
        let mut left = self.parse_atom()?;
        // The operator that made `left` here, if one did (`operator_mix.rs`).
        let mut joined = None;
        loop {
            let left_end = self.pos;
            // Fast path: operator continues on the same line. skip_ws is
            // a tight inner loop (whitespace bytes only) and matches the
            // pre-Phase-10.6 behaviour exactly, so the bench-baseline
            // numbers carry over here.
            self.skip_ws();
            let (op, lbp, rbp, advance) = match self.peek_binop() {
                Some(o) => o,
                None => {
                    // Slow path: maybe `\n... +` continuation. Only pay
                    // the saved_pos / cross-newline scan when an actual
                    // newline is at `self.pos` — otherwise the loop must
                    // exit (atom is done) and any further work is wasted.
                    // peek_binop only returns Some() for actual operator
                    // bytes, and statement-level keywords (`let`, `for`,
                    // `return`, etc.) do not start a binop, so the
                    // widened skip cannot spill into the next statement.
                    // skip_ws already consumed `\r`, so only `\n` matters
                    // as the continuation trigger.
                    if !self.at(b'\n') {
                        break;
                    }
                    let saved_pos = self.pos;
                    self.skip_ws_and_newlines();
                    match self.peek_binop() {
                        Some(o) if !self.begins_statement(&left) => o,
                        _ => {
                            // Restore position so the outer loop's
                            // separator handling sees the newlines.
                            self.pos = saved_pos;
                            break;
                        }
                    }
                }
            };
            if lbp < min_bp {
                break;
            }
            self.pos += advance;
            // Postfix `as` cast — RHS is a TypeAnn, not an expression.
            if matches!(op, PrattOp::AsCast) {
                self.skip_ws();
                let ty = self.type_ann()?;
                self.bump()?;
                let span = Span::new(left.span_start(), self.pos);
                left = Node::As {
                    expr: Box::new(left),
                    ty,
                    span,
                };
                joined = None;
                continue;
            }
            self.skip_ws_and_newlines();
            let right_start = self.pos;
            let right = self.sub(|p| p.parse_pratt(rbp))?;
            let right_joined = self.joined.take();
            self.bump()?;
            let at = [from, left_end, right_start];
            joined = Some(self.note_mix(op, at, joined, right_joined));
            // Lowering a short-circuit link takes about twice the stack of an
            // arithmetic link (a 1 MiB stack overflows near 131 of them).
            if matches!(op, PrattOp::LogicalOr | PrattOp::LogicalAnd) {
                self.bump()?;
            }
            let span = Span::new(left.span_start(), right.span_end());
            left = match op {
                PrattOp::LogicalOr => Node::Logical {
                    op: crate::ast::LogicalOp::Or,
                    left: Box::new(left),
                    right: Box::new(right),
                    span,
                },
                PrattOp::LogicalAnd => Node::Logical {
                    op: crate::ast::LogicalOp::And,
                    left: Box::new(left),
                    right: Box::new(right),
                    span,
                },
                PrattOp::Cmp(b) => Node::Binary {
                    op: b,
                    left: Box::new(left),
                    right: Box::new(right),
                    span,
                },
                PrattOp::Arith(b) => Node::Binary {
                    op: b,
                    left: Box::new(left),
                    right: Box::new(right),
                    span,
                },
                // Bitwise is a `std-surface` construct end-to-end: `ir::BinOp`'s
                // BitAnd/BitOr/BitXor/Shl/Shr variants, the `lower_expr` arm and
                // the MLIR emitter are all gated on it. The operator TABLE
                // (`peek_binop`) is deliberately ungated so the diagnostic below
                // can name the construct; without this arm the node reached
                // `lower_expr`, matched nothing, and the fail-closed guard
                // PANICKED (exit 101) on source as simple as `a | 1`.
                #[cfg(feature = "std-surface")]
                PrattOp::Bit(b) => Node::Bitwise {
                    op: b.into(),
                    left: Box::new(left),
                    right: Box::new(right),
                    span,
                },
                #[cfg(not(feature = "std-surface"))]
                PrattOp::Bit(b) => return Err(super::bitwise_parse_error(self, b, false)),
                PrattOp::AsCast => unreachable!(),
                // RFC 0012 Phase B: tensor operators desugar in parse_pratt
                // to their dedicated AST nodes. lower_expr handles both at
                // a single well-defined desugar point.
                PrattOp::TensorMatmul => Node::TensorMatmul {
                    lhs: Box::new(left),
                    rhs: Box::new(right),
                    span,
                },
                PrattOp::TensorElem(elem_op) => Node::TensorElemwise {
                    op: elem_op,
                    lhs: Box::new(left),
                    rhs: Box::new(right),
                    span,
                },
            };
        }
        self.joined = joined;
        Ok(left)
    }

    /// Peek the next binary operator at `self.pos` without advancing.
    /// Caller MUST have already invoked `skip_ws()`. Returns
    /// `(op, left_bp, right_bp, byte_advance)` or `None` if the next token
    /// is not a recognised binary operator.
    #[inline]
    fn peek_binop(&self) -> Option<(PrattOp, u8, u8, usize)> {
        let p = self.pos;
        if p >= self.b.len() {
            return None;
        }
        // A compound-assignment operator (`+= <<= ...`) is not an infix binary
        // operator — stop the Pratt parse at the LHS so `parse_stmt` can desugar
        // it. Without this `i += 1` parses `i +` then errors on `=`.
        if self.compound_assign_op(p).is_some() {
            return None;
        }
        let b0 = self.b[p];
        let b1 = self.b.get(p + 1).copied().unwrap_or(0);

        // Two-char operators take priority over their one-char prefixes.
        match (b0, b1) {
            (b'|', b'|') => return Some((PrattOp::LogicalOr, 1, 2, 2)),
            (b'&', b'&') => return Some((PrattOp::LogicalAnd, 3, 4, 2)),
            (b'=', b'=') => return Some((PrattOp::Cmp(BinOp::Eq), 5, 6, 2)),
            (b'!', b'=') => return Some((PrattOp::Cmp(BinOp::Ne), 5, 6, 2)),
            (b'<', b'=') => return Some((PrattOp::Cmp(BinOp::Le), 5, 6, 2)),
            (b'>', b'=') => return Some((PrattOp::Cmp(BinOp::Ge), 5, 6, 2)),
            (b'<', b'<') => return Some((PrattOp::Bit(BitToken::Shl), 11, 12, 2)),
            (b'>', b'>') => return Some((PrattOp::Bit(BitToken::Shr), 11, 12, 2)),
            // RFC 0012 Phase B: dot-prefix elementwise operators `.+ .- .* ./`.
            // Precedence mirrors the RFC 0012 §4.7 table:
            //   .* and ./ bind tighter than .+ and .- (levels 13/14 and 9/10).
            // These MUST be checked before the one-char `.` fall-through in
            // `parse_atom` (which looks for `is_ident_start` after the dot and
            // won't match `+/-/*//`).
            (b'.', b'+') => return Some((PrattOp::TensorElem(TensorElemOp::Add), 9, 10, 2)),
            (b'.', b'-') => return Some((PrattOp::TensorElem(TensorElemOp::Sub), 9, 10, 2)),
            (b'.', b'*') => return Some((PrattOp::TensorElem(TensorElemOp::Mul), 13, 14, 2)),
            (b'.', b'/') => return Some((PrattOp::TensorElem(TensorElemOp::Div), 13, 14, 2)),
            _ => {}
        }

        // `as` keyword (postfix cast). Requires a word-boundary on the right
        // so identifiers like `assert` and `ascii` are not misparsed.
        //
        // Precedence: `as` binds TIGHTER than every binary operator (lbp 15,
        // above multiplicative's rbp 14), so `a + b as i8` parses as
        // `a + (b as i8)` and `x * y as f64` as `x * (y as f64)` — matching
        // the language spec (unary > as > `* /` > `+ -`), the pure-MIND
        // self-host `parse_postfix_rest` desugar (which consumes `as` in
        // postfix position "tighter than any infix op"), and Rust-lang's own
        // `as` precedence. Prior to this it was lbp 7 (LOOSER than additive),
        // which parsed `a + b as i8` as `(a + b) as i8` — an implementation
        // bug that diverged from the self-host front-end. As a postfix cast
        // the rbp is unused (the AsCast arm parses a TypeAnn, not an expr).
        if b0 == b'a' && b1 == b's' {
            let nb = self.b.get(p + 2).copied().unwrap_or(0);
            if !Self::is_ident_cont(nb) {
                return Some((PrattOp::AsCast, 15, 0, 2));
            }
        }

        // One-char operators.
        match b0 {
            b'<' => Some((PrattOp::Cmp(BinOp::Lt), 5, 6, 1)),
            b'>' => Some((PrattOp::Cmp(BinOp::Gt), 5, 6, 1)),
            b'+' => Some((PrattOp::Arith(BinOp::Add), 9, 10, 1)),
            b'-' => Some((PrattOp::Arith(BinOp::Sub), 9, 10, 1)),
            b'|' => Some((PrattOp::Bit(BitToken::Or), 11, 12, 1)),
            b'&' => Some((PrattOp::Bit(BitToken::And), 11, 12, 1)),
            b'^' => Some((PrattOp::Bit(BitToken::Xor), 11, 12, 1)),
            b'*' => Some((PrattOp::Arith(BinOp::Mul), 13, 14, 1)),
            b'/' => Some((PrattOp::Arith(BinOp::Div), 13, 14, 1)),
            b'%' => Some((PrattOp::Arith(BinOp::Mod), 13, 14, 1)),
            // RFC 0012 Phase B: `@` matmul. Precedence between elementwise
            // mul/div (13) and add/sub (9): use 11 (left) / 12 (right) —
            // same slot as bitwise, tighter than elementwise-add, looser
            // than elementwise-mul.
            b'@' => Some((PrattOp::TensorMatmul, 11, 12, 1)),
            _ => None,
        }
    }
}
