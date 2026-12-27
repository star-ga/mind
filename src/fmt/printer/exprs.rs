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

//! Expressions, and the one entry [`emit`] for each node.

use super::Printer;
use super::items::{emit_attrs, emit_item, emit_named_block};
use super::stmts::{
    binop_str, emit_assert, emit_assigned, emit_block, emit_closure, emit_foreach, emit_if,
    emit_let, emit_match, emit_range, emit_statements,
};
#[cfg(feature = "std-surface")]
use super::stmts::{bitop_str, emit_while};

mod glued;
use crate::ast::{Literal, LogicalOp, Node, Span, TensorElemOp};
use crate::parser::source_scan::is_word_byte;

/// Print `node` from the cursor, with no indent before it and no `;` after it.
pub(super) fn emit(p: &mut Printer, node: &Node) {
    let value = !std::mem::take(&mut p.is_statement);
    match node {
        // Each literal as written: `true`, `0x10`, `1_000`, `'a'`, `q.CONST`, `Color.Red`.
        Node::Lit(Literal::Ident(name), span) => match p.parts.remove(name) {
            Some(part) => emit(p, &part),
            None => p.push_flat(span.start(), span.end()),
        },
        Node::Lit(_, span) => p.push(p.text(p.start(node), span.end())),
        Node::Binary {
            op, left, right, ..
        } => emit_infix(p, left, binop_str(op), right),
        Node::Logical {
            op, left, right, ..
        } => {
            let op = match op {
                LogicalOp::And => "&&",
                LogicalOp::Or => "||",
            };
            emit_infix(p, left, op, right);
        }
        #[cfg(feature = "std-surface")]
        Node::Bitwise {
            op, left, right, ..
        } => emit_infix(p, left, bitop_str(op), right),
        Node::TensorMatmul { lhs, rhs, .. } => emit_infix(p, lhs, "@", rhs),
        Node::TensorElemwise { op, lhs, rhs, .. } => {
            let op = match op {
                TensorElemOp::Add => ".+",
                TensorElemOp::Sub => ".-",
                TensorElemOp::Mul => ".*",
                TensorElemOp::Div => "./",
            };
            emit_infix(p, lhs, op, rhs);
        }
        Node::Paren(inner, span) => {
            p.push("(");
            emit(p, inner);
            // The condition of `assert(c,)` reads as `(c)`, and stays as written.
            let one = p.text(inner.span_end(), span.end()).starts_with(',');
            p.push(if one { ",)" } else { ")" });
        }
        Node::Tuple { elements, .. } => {
            p.push("(");
            emit_list(p, elements, emit);
            p.push(if elements.len() == 1 { ",)" } else { ")" });
        }
        Node::Neg { operand, .. } => emit_prefix(p, "-", operand),
        Node::Not { operand, .. } => emit_prefix(p, "!", operand),
        Node::BitNot { operand, .. } => emit_prefix(p, "~", operand),
        Node::Ref { mutable, inner, .. } => {
            emit_prefix(p, if *mutable { "&mut " } else { "&" }, inner);
        }
        Node::Call { args, span, .. } => {
            // The callee as written: `q.f`, `q::f`, `map<K, V>.new`.
            p.push_flat(span.start(), call_paren(p, span.start()));
            emit_args(p, args);
        }
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            emit_receiver(p, receiver);
            p.push(".");
            p.push(method);
            emit_args(p, args);
        }
        Node::FieldAccess {
            receiver, field, ..
        } => {
            emit_receiver(p, receiver);
            p.push(".");
            p.push(field);
        }
        Node::IndexAccess {
            receiver, index, ..
        } => {
            emit(p, receiver);
            emit_index(p, index);
        }
        // Canonical form has no spaces around `..`, as in the head of a `for`.
        Node::SliceRange {
            receiver,
            start,
            end,
            ..
        } => {
            emit(p, receiver);
            p.push("[");
            emit(p, start);
            p.push("..");
            emit(p, end);
            p.push("]");
        }
        Node::StructLit { fields, span, .. } => {
            p.push_flat(span.start(), p.find(span.start(), "{"));
            p.push(" { ");
            emit_list(p, fields, |p, field| {
                p.push(&field.name);
                p.push(": ");
                emit(p, &field.value);
            });
            p.push(" }");
        }
        Node::ArrayLit { elements, .. } => {
            p.push("[");
            emit_list(p, elements, emit);
            p.push("]");
        }
        Node::MapLit { entries, .. } => {
            p.push("{");
            emit_list(p, entries, |p, (key, value)| {
                emit(p, key);
                p.push(": ");
                emit(p, value);
            });
            p.push("}");
        }
        // `{a}` and `{a,}` are the same set, but in a block only `{a,}` is one: the comma stays.
        Node::SetLit { elements, span } => {
            let inside = p.text(span.start(), span.end()).strip_suffix('}');
            let comma = inside.is_some_and(|text| text.trim_end().ends_with(','));
            p.push("{");
            emit_list(p, elements, emit);
            p.push(if elements.len() == 1 && comma {
                ",}"
            } else {
                "}"
            });
        }
        Node::As { expr, span, .. } => emit_cast(p, expr, *span),
        // W1.5f: postfix `?`. It is desugared in the lowering, not in the parser.
        Node::Try { inner, .. } => {
            emit(p, inner);
            p.push("?");
        }
        Node::CallGrad { loss: x, span, .. }
        | Node::CallTensorSum { x, span, .. }
        | Node::CallTensorMean { x, span, .. }
        | Node::CallReshape { x, span, .. }
        | Node::CallExpandDims { x, span, .. }
        | Node::CallSqueeze { x, span, .. }
        | Node::CallTranspose { x, span, .. }
        | Node::CallIndex { x, span, .. }
        | Node::CallSlice { x, span, .. }
        | Node::CallSliceStride { x, span, .. }
        | Node::CallTensorRelu { x, span } => emit_form(p, *span, &[x]),
        Node::CallGather {
            x, idx: y, span, ..
        }
        | Node::CallDot { a: x, b: y, span }
        | Node::CallMatMul { a: x, b: y, span }
        | Node::CallTensorConv2d { x, w: y, span, .. } => emit_form(p, *span, &[x, y]),
        Node::CallTensorRand { span, .. } => emit_form(p, *span, &[]),
        Node::Let {
            mutable,
            ann,
            value,
            span,
            ..
        } => emit_let(p, *mutable, ann, value, *span),
        Node::LetTuple {
            mutable,
            value,
            span,
            ..
        } => emit_let(p, *mutable, &None, value, *span),
        Node::Assign { name, value, span } => {
            // `m.NAME` of an imported module is `NAME` in the tree.
            let written = p.path_at(span.start());
            let qualified = written.ends_with(&format!(".{name}"));
            p.push(if qualified { written } else { name });
            emit_assigned(p, value, *span);
        }
        Node::IndexAssign {
            receiver,
            index,
            value,
            span,
        } => {
            emit(p, receiver);
            emit_index(p, index);
            emit_assigned(p, value, *span);
        }
        Node::FieldAssign {
            receiver,
            field,
            value,
            span,
        } => {
            emit_receiver(p, receiver);
            p.push(".");
            p.push(field);
            emit_assigned(p, value, *span);
        }
        Node::Return { value, .. } => {
            p.push("return");
            if let Some(v) = value {
                p.push(" ");
                emit(p, v);
            }
        }
        Node::Assert { cond, msg, span } => emit_assert(p, cond, msg.as_deref(), *span),
        Node::Print { args, .. } => {
            p.push("print");
            emit_args(p, args);
        }
        Node::Block { stmts, span } => {
            if !emit_named_block(p, stmts, *span) {
                emit_statements(p, stmts, span.end(), true, value);
            }
        }
        Node::If {
            cond,
            then_branch,
            else_branch,
            span,
        } => emit_if(p, cond, then_branch, else_branch.as_deref(), *span, value),
        Node::Match { span, .. } if p.is_record_let(node) => p.push_verbatim(*span),
        Node::Match {
            scrutinee,
            arms,
            span,
        } => emit_match(p, scrutinee, arms, *span, value),
        Node::For {
            var,
            start,
            end,
            body,
            attrs,
            span,
            inclusive,
        } => {
            emit_attrs(p, attrs);
            p.push(&format!("for {var} in "));
            emit_range(p, start, end, *inclusive);
            p.push(" ");
            emit_block(p, body, span.end());
        }
        Node::ForEach {
            var,
            collection,
            body,
            span,
        } => emit_foreach(p, var, collection, body, *span),
        #[cfg(feature = "std-surface")]
        Node::While { cond, body, span } => emit_while(p, cond, body, *span),
        #[cfg(feature = "std-surface")]
        Node::Region { body, span } => {
            p.push("region ");
            emit_statements(p, body, span.end(), false, value);
        }
        #[cfg(feature = "std-surface")]
        Node::Break { .. } => p.push("break"),
        #[cfg(feature = "std-surface")]
        Node::Continue { .. } => p.push("continue"),
        Node::Closure(data, span) => emit_closure(p, data, *span),
        Node::FnDef(..)
        | Node::StructDef { .. }
        | Node::EnumDef { .. }
        | Node::Const { .. }
        | Node::ExternConst { .. }
        | Node::TypeAlias { .. }
        | Node::Import { .. }
        | Node::Export { .. }
        | Node::TraitDef { .. }
        | Node::ImplBlock { .. }
        | Node::ExternBlock { .. } => emit_item(p, node),
    }
}

/// Print the elements with `, ` between them.
pub(super) fn emit_list<T>(p: &mut Printer, items: &[T], each: fn(&mut Printer, &T)) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            p.push(", ");
        }
        each(p, item);
    }
}

fn emit_infix(p: &mut Printer, left: &Node, op: &str, right: &Node) {
    emit(p, left);
    // `1./4.0`: the point of the operator makes `1` a float, and only while it is glued.
    if !(op.starts_with('.') && glued::float(p, left)) {
        p.push(" ");
    }
    p.push(op);
    p.push(" ");
    emit(p, right);
}

/// Print a node that a `.` can follow.
fn emit_receiver(p: &mut Printer, node: &Node) {
    let part = matches!(node, Node::Lit(Literal::Ident(name), _) if p.parts.contains_key(name));
    emit(p, node);
    if !part && p.is_split_path(node) {
        p.push(" ");
    }
}

fn emit_prefix(p: &mut Printer, op: &str, operand: &Node) {
    p.push(op);
    emit(p, operand);
}

fn emit_index(p: &mut Printer, index: &Node) {
    p.push("[");
    emit(p, index);
    p.push("]");
}

fn emit_args(p: &mut Printer, args: &[Node]) {
    p.push("(");
    emit_list(p, args, |p, arg| {
        p.push_argument_name(arg);
        emit(p, arg);
    });
    p.push(")");
}

/// The `(` of the call at `start`. One inside `map<(K, K), V>` is not it.
fn call_paren(p: &Printer, start: usize) -> usize {
    let mut angles = 0usize;
    for (at, tok) in crate::fmt::tokens::tokens(&p.code[start..]) {
        match tok {
            "(" if angles == 0 => return start + at,
            "<" => angles += 1,
            ">" => angles = angles.saturating_sub(1),
            _ => {}
        }
    }
    p.code.len()
}

/// Print a form with fixed words around its operands (`tensor.sum(x, axes=[0])`, `x.sum()`,
/// `x.T`, `grad(loss, wrt=[a])`): the words are the source between the operands.
fn emit_form(p: &mut Printer, span: Span, operands: &[&Node]) {
    let mut at = span.start();
    for operand in operands {
        p.push_flat(at, p.start(operand));
        emit_receiver(p, operand);
        at = operand.span_end();
    }
    p.push_flat(at, span.end());
}

/// Print a cast as written: `x as u8`, `u8(x)` or `5u8`.
fn emit_cast(p: &mut Printer, expr: &Node, span: Span) {
    if span.start() < p.start(expr) {
        p.push_flat(span.start(), call_paren(p, span.start()));
        emit_args(p, std::slice::from_ref(expr));
        return;
    }
    emit(p, expr);
    let tail = p.text(expr.span_end(), span.end());
    match tail.strip_prefix("as") {
        Some(ty) if !ty.starts_with(|c: char| c.is_ascii() && is_word_byte(c as u8)) => {
            p.push(" as ");
            p.push(&crate::fmt::tokens::flat(ty));
        }
        _ => p.push(tail),
    }
}
