// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `print` of a float, which no runtime call writes.

use super::super::{Refused, RefusedKind};
use crate::ast::BinOp;

/// Is `value` a float whatever its names hold: a float literal, or arithmetic with such a value?
/// A name of a float type is none: an integer in a float place is written as that integer.
fn always_float(value: &crate::ast::Node) -> bool {
    use crate::ast::{Literal, Node};

    match value {
        Node::Lit(Literal::Float(_), _) => true,
        Node::Neg { operand: inner, .. } | Node::Paren(inner, _) => always_float(inner),
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
            left,
            right,
            ..
        } => always_float(left) || always_float(right),
        _ => false,
    }
}

/// The refusal of each `print` operand that is a float for certain (see `always_float`), or a name
/// that each `let` and assignment of the module gives such a value. No runtime call writes a float.
/// Any other name can hold the integer that was put in a float payload, and its `print` writes that.
pub(in super::super) fn float_prints(module: &crate::ast::Module) -> Vec<Refused> {
    use crate::ast::{Literal, Node};
    use crate::type_checker::nerve_walk;
    let binds_other = |node: &Node, name: &str| match node {
        Node::Let { name: n, value, .. } | Node::Assign { name: n, value, .. } => {
            n == name && !always_float(value)
        }
        Node::LetTuple { names, .. } => names.iter().any(|n| n == name),
        Node::For { var, .. } | Node::ForEach { var, .. } => var == name,
        Node::Const { name: n, .. } => n == name,
        Node::FnDef(fd, _) => fd.params.iter().any(|p| p.name == name),
        Node::Match { arms, .. } => {
            let mut patterns = arms.iter().map(|arm| &arm.pattern);
            patterns.any(|p| crate::eval::traits::calls::pattern_names(p).contains(&name))
        }
        Node::Closure(..) => true,
        _ => false,
    };
    let any = |f: &dyn Fn(&Node) -> bool| {
        module
            .items
            .iter()
            .any(|item| nerve_walk::any(item, &|node| f(node)))
    };
    let is_let = |node: &Node, name: &str| matches!(node, Node::Let { name: n, .. } if n == name);
    let is_float = |arg: &Node| match arg {
        Node::Lit(Literal::Ident(name), _) => {
            any(&|node| is_let(node, name)) && !any(&|node| binds_other(node, name))
        }
        arg => always_float(arg),
    };
    let found = std::cell::RefCell::new(Vec::new());
    any(&|node| {
        if let Node::Print { args, .. } = node {
            let floats = args.iter().filter(|arg| is_float(arg));
            found.borrow_mut().extend(floats.map(|arg| Refused {
                op: BinOp::Eq,
                kind: RefusedKind::PrintNumber("print"),
                span: arg.span(),
                function: None,
                what: String::new(),
            }));
        }
        false
    });
    found.into_inner()
}
