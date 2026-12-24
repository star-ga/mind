// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Statements, blocks and control flow.

use super::Printer;
use super::exprs::{emit, emit_list};
use super::items::{emit_annotation, emit_params, emit_recorded_attrs, emit_return_type};
#[cfg(feature = "std-surface")]
use crate::ast::BitOp;
use crate::ast::{BinOp, ClosureData, MatchArm, Node, Span, TypeAnn};
use crate::fmt::tokens::tokens;

/// Emit `{`, the statements one to a line, and `}`. `close` is an offset on the line of the
/// `}` in the source: the comments before that line stay inside the block.
///
/// Semicolon policy (canonical MIND style, as in std/*.mind):
/// - `let`, `return`, assignments, `assert`, `print`: always `;`.
/// - block forms (`if`, `for`, `while`, `match`, items): no `;`.
/// - a bare expression: `;` unless it is the last statement, the value of the block.
pub(super) fn emit_block(p: &mut Printer, stmts: &[Node], close: usize) {
    emit_statements(p, stmts, close, false);
}

/// Emit a block that is an expression. The parser tells `{ … }` from a map or a set by the
/// first `;`, `:` or `,` in it, so a `;` that the source wrote after a block form stays.
pub(super) fn emit_block_value(p: &mut Printer, stmts: &[Node], close: usize) {
    emit_statements(p, stmts, close, true);
}

fn emit_statements(p: &mut Printer, stmts: &[Node], close: usize, keep: bool) {
    p.push("{\n");
    p.indent += 1;
    for (i, stmt) in stmts.iter().enumerate() {
        p.emit_trivia_before(stmt.span_start());
        p.push_indent();
        emit(p, stmt);
        match stmt {
            Node::Let { .. }
            | Node::Return { .. }
            | Node::Assign { .. }
            | Node::IndexAssign { .. }
            | Node::FieldAssign { .. }
            | Node::Assert { .. }
            | Node::Print { .. } => p.push(";\n"),
            // An import has its `;` already.
            Node::Import { .. } => p.push("\n"),
            Node::LetTuple { .. } if p.ends_with_separator(stmt) => p.push(";\n"),
            _ if keep && p.ends_with_separator(stmt) && i + 1 < stmts.len() => p.push(";\n"),
            _ if is_block_form(stmt) || i + 1 == stmts.len() => {
                p.end_without_separator(stmt, stmts.get(i + 1));
            }
            _ => p.push(";\n"),
        }
    }
    p.emit_trivia_before(close);
    p.indent -= 1;
    p.push_indent();
    p.push("}");
}

pub(super) fn is_block_form(node: &Node) -> bool {
    #[cfg(feature = "std-surface")]
    if matches!(node, Node::While { .. } | Node::Region { .. }) {
        return true;
    }
    matches!(
        node,
        Node::If { .. }
            | Node::For { .. }
            | Node::ForEach { .. }
            | Node::Match { .. }
            | Node::Block { .. }
            | Node::FnDef(..)
            | Node::Const { .. }
            | Node::ExternConst { .. }
            | Node::StructDef { .. }
            | Node::EnumDef { .. }
            | Node::TypeAlias { .. }
            | Node::Import { .. }
            | Node::Export { .. }
            | Node::TraitDef { .. }
            | Node::ImplBlock { .. }
            | Node::ExternBlock { .. }
    )
}

pub(super) fn emit_let(
    p: &mut Printer,
    mutable: bool,
    ann: &Option<TypeAnn>,
    value: &Node,
    span: Span,
) {
    let mut names = span.start() + "let".len();
    p.push("let ");
    if mutable {
        p.push("mut ");
        names = p.find(names, "mut") + "mut".len();
    }
    // `x`, `(a, b)`, or `(a)`, which the tree holds as `a`.
    let end = p.find(names, if ann.is_some() { ":" } else { "=" });
    p.push_flat(names, end);
    emit_annotation(p, ann.is_some(), span.start());
    p.push(" = ");
    emit(p, value);
}

/// Print the ` = value` of an assignment, or ` OP= rhs` as the source wrote it.
///
/// The parser reads `x *= 3 + 4` as `x = x * (3 + 4)` with no node for the parentheses, so the
/// expanded text `x = x * 3 + 4` is another program. It gives that product the span of the
/// whole statement, which no written value has.
pub(super) fn emit_assigned(p: &mut Printer, value: &Node, statement: Span) {
    let compound = match value {
        Node::Binary {
            op, right, span, ..
        } if *span == statement => Some((binop_str(op), right)),
        #[cfg(feature = "std-surface")]
        Node::Bitwise {
            op, right, span, ..
        } if *span == statement => Some((bitop_str(op), right)),
        _ => None,
    };
    let (op, value) = compound.map_or(("", value), |(op, right)| (op, &**right));
    p.push(" ");
    p.push(op);
    p.push("= ");
    emit(p, value);
}

pub(super) fn binop_str(op: &BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Mod => "%",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
    }
}

#[cfg(feature = "std-surface")]
pub(super) fn bitop_str(op: &BitOp) -> &'static str {
    match op {
        BitOp::Or => "|",
        BitOp::And => "&",
        BitOp::Xor => "^",
        BitOp::Shl => "<<",
        BitOp::Shr => ">>",
    }
}

pub(super) fn emit_if(
    p: &mut Printer,
    cond: &Node,
    then_branch: &[Node],
    else_branch: Option<&[Node]>,
    span: Span,
) {
    p.push("if ");
    emit(p, cond);
    p.push(" ");
    // The span of an `if` with no `else` runs on to the next token, so the `}` of the first
    // branch is read from the source: only separators stand between it and the last statement.
    let inner = then_branch
        .last()
        .map_or_else(|| p.find(cond.span_end(), "{") + 1, Node::span_end);
    emit_block(p, then_branch, p.find(inner, "}"));
    match else_branch {
        Some([nested]) if p.is_else_if(nested) => {
            p.push(" else ");
            emit(p, nested);
        }
        Some(stmts) => {
            p.push(" else ");
            emit_block(p, stmts, span.end());
        }
        None => {}
    }
}

/// Print `for v in a..b`, or `a..=b`: the tree holds the exclusive end of that form.
pub(super) fn emit_range(p: &mut Printer, start: &Node, end: &Node) {
    emit(p, start);
    let bound = end.span();
    if p.text(start.span_end(), bound.start()).ends_with("..=") {
        p.push("..=");
        p.push_flat(bound.start(), bound.end());
    } else {
        p.push("..");
        emit(p, end);
    }
}

pub(super) fn emit_foreach(
    p: &mut Printer,
    var: &str,
    collection: &Node,
    body: &[Node],
    span: Span,
) {
    emit_recorded_attrs(p, span);
    p.push(&format!("for {var} in "));
    emit(p, collection);
    p.push(" ");
    emit_block(p, body, span.end());
}

/// Print `while cond { … }`, or `loop { … }`: the parser reads it as `while 1` and gives the 1
/// the span of the loop.
#[cfg(feature = "std-surface")]
pub(super) fn emit_while(p: &mut Printer, cond: &Node, body: &[Node], span: Span) {
    if cond.span() == span {
        p.push("loop ");
    } else {
        p.push("while ");
        emit(p, cond);
        p.push(" ");
    }
    emit_block(p, body, span.end());
}

pub(super) fn emit_match(p: &mut Printer, scrutinee: &Node, arms: &[MatchArm], span: Span) {
    p.push("match ");
    emit(p, scrutinee);
    p.push(" {\n");
    p.indent += 1;
    for arm in arms {
        p.emit_trivia_before(arm.span.start());
        p.push_indent();
        emit_arm(p, arm);
    }
    p.emit_trivia_before(span.end());
    p.indent -= 1;
    p.push_indent();
    p.push("}");
}

fn emit_arm(p: &mut Printer, arm: &MatchArm) {
    // A pattern has no span. It ends at its guard or at `=>`.
    let from = arm.span.start();
    let end = tokens(&p.code[from..]).find(|(_, tok)| matches!(*tok, "if" | "=>"));
    p.push_flat(from, from + end.map_or(0, |(at, _)| at));
    if let Some(guard) = &arm.guard {
        p.push(" if ");
        emit(p, guard);
    }
    p.push(" => ");
    emit(p, &arm.body);
    // `return,` is not a statement.
    let bare_return = matches!(arm.body, Node::Return { value: None, .. });
    p.push(if bare_return { "\n" } else { ",\n" });
}

/// #267: a closure `|caps; params| -> R { body }`.
pub(super) fn emit_closure(p: &mut Printer, data: &ClosureData, span: Span) {
    p.push("|");
    emit_list(p, &data.captures, |p, name| p.push(name));
    p.push("; ");
    emit_params(p, &data.params);
    p.push("|");
    emit_return_type(p, &data.params, data.ret_type.is_some(), span);
    p.push(" ");
    emit_block(p, &data.body, span.end());
}

/// Emit `assert cond, "msg"`, or `assert (cond, "msg")` for an assert the source wrote with
/// its condition and message in one pair of parentheses.
pub(super) fn emit_assert(p: &mut Printer, cond: &Node, msg: Option<&str>, span: Span) {
    let head = p.text(span.start(), p.start(cond));
    let paren = msg.is_some() && head.ends_with('(');
    p.push(if paren { "assert (" } else { "assert " });
    emit(p, cond);
    if let Some(m) = msg {
        // The text between the quotes, as written.
        let written = p.text(p.find(cond.span_end(), ",") + 1, span.end());
        let open = if written.starts_with('b') {
            "b\""
        } else {
            "\""
        };
        p.push(&format!(", {open}{m}\""));
    }
    if paren {
        p.push(")");
    }
}
