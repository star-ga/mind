// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A buffer is no number (the walk of the parent module): its address goes into one by a cast that
//! says so, `b as i64`.

use super::{Env, Type, Walk, diag_from_span};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::diagnostics::{Severity, VALUE_CHANGE_CODE};
use crate::eval::string_equality::loads_memory;
use crate::type_checker::{nerve_walk, scalar_class_of_ann};

/// How a message names a buffer where a number is meant.
const BUFFER: &str = "a value of type `bytes`: read an element of it (`b[i]`), or write \
                      `b as i64` for its address";

pub(super) fn is_buffer(ty: &Type) -> bool {
    matches!(ty, Some(TypeAnn::Named(name)) if name == "bytes" || name.starts_with("bytes["))
}

/// An address has 64 bits.
pub(super) fn is_word(ty: &TypeAnn) -> bool {
    *ty == TypeAnn::ScalarI64
        || matches!(ty, TypeAnn::Named(n) if matches!(n.as_str(), "u64" | "isize" | "usize"))
}

impl Walk<'_> {
    /// Refuse a value of the type `of` at `span` when it is a buffer, which `what` names. A file
    /// that loads from addresses itself means the address of the buffer: it gets a warning.
    /// So does a place that holds the address, where `warns` is `true`.
    pub(super) fn no_buffer(
        &mut self,
        span: Span,
        code: &'static str,
        what: &str,
        of: &Type,
        warns: bool,
    ) {
        if !is_buffer(of) {
            return;
        }
        let message = format!("{what} {BUFFER}");
        if !warns && !loads_memory(self.module) {
            return self.refuse(span, code, message);
        }
        let mut warning = diag_from_span(self.src, self.file, message, span, VALUE_CHANGE_CODE);
        warning.severity = Severity::Warning;
        self.errors.push(warning);
    }

    /// The type of `node`, a cast or an operator.
    pub(super) fn computed(&mut self, node: &Node, env: &mut Env) -> Type {
        match node {
            Node::As { expr, ty, span } => {
                let of = self.visit(expr, env, None);
                let ty = self.aliases.resolve(ty);
                if !is_word(&ty) && scalar_class_of_ann(&ty).is_some() {
                    self.no_buffer(*span, "E2016", "this cast does not take", &of, false);
                }
                Some(ty)
            }
            // `b == 0` asks if there is a buffer.
            Node::Binary {
                op: BinOp::Eq | BinOp::Ne,
                left,
                right,
                ..
            } if [left, right]
                .iter()
                .any(|side| matches!(&***side, Node::Lit(Literal::Int(0), _))) =>
            {
                self.visit(left, env, None);
                self.visit(right, env, None);
                None
            }
            // `slice_abi::stored` judges an operator between two values: the sum with a number can
            // be an address again, and a comparison is one of the addresses.
            #[cfg(feature = "std-surface")]
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.visit(left, env, None);
                self.visit(right, env, None);
                None
            }
            _ => {
                nerve_walk::for_each_child(node, &mut |child| {
                    let of = self.visit(child, env, None);
                    self.no_buffer(
                        child.span(),
                        "E2005",
                        "this operator does not take",
                        &of,
                        false,
                    );
                });
                None
            }
        }
    }
}
