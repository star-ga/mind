// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Compound assignment: `place OP= value` reads as `place = place OP value`.
//!
//! The tree holds the place two times, so a part of it that runs code would run two times, and a
//! nested one would double the tree at each level. Such a part gets a `let` of its own before the
//! statement: `a[f()] += v` is `let t = f(); a[t] = a[t] + v`. The parts keep the order of the
//! source, from left to right, and all of them run before the value. A base that `f` can change is
//! read before it: `c.xs[f(c)] += v` stores in the list that `c.xs` was. A fixed array is no list
//! but a part of its place, so the typer writes the place again (`int_types`). A place of names, literals
//! and operators gets no `let`.

use super::{BitToken, P, ParseError};
use crate::ast::{BinOp, Literal, Node, Span};

/// The start of the name of a part of a place. The part keeps its own type, as every operand
/// that gets a name (`eval::operand_order::HIDDEN` is the start of this text). No written name
/// has a `#`, so it hides none.
const PLACE_PART: &str = "__mind_operand_place#";

/// Is `name` the name of a part of a place?
pub(crate) fn is_part_name(name: &str) -> bool {
    name.starts_with(PLACE_PART)
}

/// Is `stmt` a `let` that holds a part of the place of the next statement?
pub(crate) fn is_part(stmt: &Node) -> bool {
    matches!(stmt, Node::Let { name, .. } if is_part_name(name))
}

/// The named parts of the places of one text. Each has a number of its own, also in a function
/// that is written inside of a place.
#[derive(Default)]
pub(super) struct Places {
    next: usize,
    /// The `let`s of the statement that was read last, in their order.
    lets: Vec<Node>,
}

/// A compound-assignment operator (`+= -= *= /= %= &= |= ^= <<= >>=`). These
/// are NOT infix binary operators: `peek_binop` refuses to bind an `OP=` shape
/// so the Pratt parse stops at the place. Arithmetic ops build a
/// `Node::Binary`, bitwise ops a `Node::Bitwise`.
#[derive(Debug, Clone, Copy)]
pub(super) enum CompoundOp {
    Arith(BinOp),
    Bit(BitToken),
}

impl CompoundOp {
    fn node(self, left: Node, right: Node, span: Span) -> Node {
        let (left, right) = (Box::new(left), Box::new(right));
        match self {
            CompoundOp::Arith(op) => Node::Binary {
                op,
                left,
                right,
                span,
            },
            #[cfg(feature = "std-surface")]
            CompoundOp::Bit(op) => Node::Bitwise {
                op: op.into(),
                left,
                right,
                span,
            },
            #[cfg(not(feature = "std-surface"))]
            CompoundOp::Bit(_) => {
                unreachable!("bitwise compound assignment was refused before")
            }
        }
    }
}

/// Is `node` built of names, literals, operators, fields and elements only? Then a second copy
/// of it reads the same value and does nothing else.
fn is_plain(node: &Node) -> bool {
    match node {
        Node::Lit(..) => true,
        Node::Paren(inner, _)
        | Node::Neg { operand: inner, .. }
        | Node::Not { operand: inner, .. }
        | Node::BitNot { operand: inner, .. }
        | Node::As { expr: inner, .. }
        | Node::Ref { inner, .. }
        | Node::FieldAccess {
            receiver: inner, ..
        } => is_plain(inner),
        Node::Binary { left, right, .. } | Node::Logical { left, right, .. } => {
            is_plain(left) && is_plain(right)
        }
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, right, .. } => is_plain(left) && is_plain(right),
        Node::IndexAccess {
            receiver, index, ..
        } => is_plain(receiver) && is_plain(index),
        _ => false,
    }
}

/// The variable at the root of `place`.
#[cfg(feature = "std-surface")]
fn root(place: &Node) -> Option<&String> {
    match place {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _)
        | Node::FieldAccess {
            receiver: inner, ..
        }
        | Node::IndexAccess {
            receiver: inner, ..
        } => root(inner),
        _ => None,
    }
}

/// Does `later` assign the variable at the root of `base`?
#[cfg(feature = "std-surface")]
fn assigns_root(later: &Node, base: &Node) -> bool {
    use crate::eval::operand_order::assigned::{Of, in_node};
    root(base).is_some_and(|name| in_node(later, Of::Variable).contains(name))
}

/// The low-level profile has no block in value position.
#[cfg(not(feature = "std-surface"))]
fn assigns_root(_later: &Node, _base: &Node) -> bool {
    false
}

/// Can `later`, which runs behind the place `base`, make another list or record of it? A variable
/// changes by an assignment only, a field or an element also by a call.
fn moves(base: &Node, later: &Node) -> bool {
    let held = match base {
        Node::Paren(inner, _) => return moves(inner, later),
        Node::FieldAccess { .. } | Node::IndexAccess { .. } => !is_plain(later),
        _ => false,
    };
    held || assigns_root(later, base)
}

impl Places {
    /// Give each part of `place` that runs code a name, and the base of an index before it: the
    /// base is read before the index, and the index before the value `right`.
    fn name_parts(&mut self, place: &mut Node, right: &Node) {
        self.name_in(place);
        if let Node::IndexAccess { receiver, .. } = place {
            if assigns_root(right, receiver) {
                self.name(receiver);
            }
        }
    }

    fn name_in(&mut self, place: &mut Node) {
        match place {
            Node::Paren(inner, _)
            | Node::Ref { inner, .. }
            | Node::FieldAccess {
                receiver: inner, ..
            } => self.name_in(inner),
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.name_in(receiver);
                if !is_plain(index) {
                    if moves(receiver, index) {
                        self.name(receiver);
                    }
                    self.name(index);
                }
            }
            _ if !is_plain(place) => self.name(place),
            _ => {}
        }
    }

    fn name(&mut self, part: &mut Node) {
        let span = part.span();
        let name = format!("{PLACE_PART}{}", self.next);
        self.next += 1;
        // The read has no text of its own: a table by span has `m.f(x)` as written with `m`.
        let at = Span::new(span.start(), span.start());
        let read = Node::Lit(Literal::Ident(name.clone()), at);
        self.lets.push(Node::Let {
            name,
            mutable: false,
            ann: None,
            value: Box::new(std::mem::replace(part, read)),
            span,
        });
    }
}

impl P<'_> {
    /// Detect a compound-assignment operator at byte offset `p`. Returns the
    /// underlying binary op and the operator's byte width. Excludes the
    /// comparison/logical/shift shapes (`== != <= >= && || << >>`): only a
    /// single-char arith/bit op (or `<<`/`>>`) immediately followed by `=`
    /// qualifies. Shared by `peek_binop` (returns None so the Pratt parse stops
    /// at the place) and `parse_stmt`.
    pub(super) fn compound_assign_op(&self, p: usize) -> Option<(CompoundOp, usize)> {
        let b0 = *self.b.get(p)?;
        let b1 = self.b.get(p + 1).copied().unwrap_or(0);
        let b2 = self.b.get(p + 2).copied().unwrap_or(0);
        // Three-char shift-assign (checked before the `<<`/`>>` infix shapes).
        match (b0, b1, b2) {
            (b'<', b'<', b'=') => return Some((CompoundOp::Bit(BitToken::Shl), 3)),
            (b'>', b'>', b'=') => return Some((CompoundOp::Bit(BitToken::Shr), 3)),
            _ => {}
        }
        if b1 != b'=' {
            return None;
        }
        // `<=`/`>=` are comparisons (b0 not in this set), so they never match.
        let op = match b0 {
            b'+' => CompoundOp::Arith(BinOp::Add),
            b'-' => CompoundOp::Arith(BinOp::Sub),
            b'*' => CompoundOp::Arith(BinOp::Mul),
            b'/' => CompoundOp::Arith(BinOp::Div),
            b'%' => CompoundOp::Arith(BinOp::Mod),
            b'&' => CompoundOp::Bit(BitToken::And),
            b'|' => CompoundOp::Bit(BitToken::Or),
            b'^' => CompoundOp::Bit(BitToken::Xor),
            _ => return None,
        };
        Some((op, 2))
    }

    /// Parse the rest of `place OP= value`, with the cursor on the operator and the statement at
    /// `start`. The operation gets the span of the whole statement, which no written value has:
    /// the formatter reads the form from it.
    pub(super) fn parse_compound_assign(
        &mut self,
        mut place: Node,
        start: usize,
    ) -> Result<Node, ParseError> {
        let Some((op, width)) = self.compound_assign_op(self.pos) else {
            return Err(self.err("expected a compound-assignment operator".into()));
        };
        // Same subset boundary as an infix bitwise operator; checked before the
        // cursor advances so the offset points at the operator itself.
        #[cfg(not(feature = "std-surface"))]
        if let CompoundOp::Bit(op) = op {
            return Err(super::bitwise_parse_error(self, op, true));
        }
        self.pos += width;
        self.skip_ws_and_newlines();
        let right = self.parse_expr()?;
        let span = Span::new(start, self.pos);
        if !matches!(
            place,
            Node::Lit(Literal::Ident(_), _) | Node::IndexAccess { .. } | Node::FieldAccess { .. }
        ) {
            return Err(self.err(
                "invalid compound-assignment target (expected a variable, index, or field)"
                    .to_string(),
            ));
        }
        self.places.name_parts(&mut place, &right);
        let value = Box::new(op.node(place.clone(), right, span));
        Ok(match place {
            Node::IndexAccess {
                receiver, index, ..
            } => Node::IndexAssign {
                receiver,
                index,
                value,
                span,
            },
            Node::FieldAccess {
                receiver, field, ..
            } => Node::FieldAssign {
                receiver,
                field,
                value,
                span,
            },
            Node::Lit(Literal::Ident(name), _) => Node::Assign { name, value, span },
            other => other,
        })
    }

    /// Parse a statement into `out`, after the parts of its place that got a name.
    pub(super) fn parse_stmt_into(&mut self, out: &mut Vec<Node>) -> Result<(), ParseError> {
        let stmt = self.parse_stmt()?;
        out.append(&mut self.places.lets);
        out.push(stmt);
        Ok(())
    }
}
