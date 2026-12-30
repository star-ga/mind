// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `match n { true => .., false => .. }` on an integer that is surely 0 or 1. Release 0.10.8
//! took the right arm there; for each other number it took none and gave 0, so a `match` on a
//! number that is not known stays refused.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::BTreeSet;

use crate::ast::{BinOp, BitOp, FnDefData, Literal, MatchArm, Module, Node, Pattern, TypeAnn};
use crate::parser::unit_variants::is_inner;
use crate::type_checker::nerve_walk::{for_each_child, walk};

/// How many names and calls are followed to the value of a number.
const DEEPEST: usize = 6;

/// The arms of `module` that such a `match` has, each by the place where it starts.
pub(in super::super) fn arms(module: &Module) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    if module.spelling.bool_literals.is_empty() {
        return found;
    }
    each_function(module, &mut |function| {
        // 0.10.8 could not print what an inner function gives, so no program with one is let in.
        if is_inner(&function.name) {
            return;
        }
        for node in &function.body {
            inside(node, &mut |node| {
                let Node::Match {
                    scrutinee, arms, ..
                } = node
                else {
                    return;
                };
                let of = Reader { module, function };
                if has_both(arms) && of.is_bit(scrutinee, DEEPEST) {
                    found.extend(arms.iter().map(|arm| arm.span.start()));
                }
            });
        }
    });
    found
}

/// Is there an arm for 1 and one for 0, each without a guard?
fn has_both(arms: &[MatchArm]) -> bool {
    let has = |n: i64| {
        arms.iter()
            .any(|arm| arm.guard.is_none() && arm.pattern == Pattern::Literal(Literal::Int(n)))
    };
    has(1) && has(0)
}

fn each_function<'a>(module: &'a Module, see: &mut dyn FnMut(&'a FnDefData)) {
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::FnDef(function, _) = node {
                see(function);
            }
        });
    }
}

/// Each node of `node` that belongs to its own function: no closure and no inner function.
fn inside<'a>(node: &'a Node, see: &mut dyn FnMut(&'a Node)) {
    if matches!(node, Node::FnDef(..) | Node::Closure(..)) {
        return;
    }
    see(node);
    for_each_child(node, &mut |child| inside(child, see));
}

fn binds(pattern: &Pattern, name: &str) -> bool {
    match pattern {
        Pattern::Ident(of) => of == name,
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().any(|part| binds(part, name))
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, part)| binds(part, name)),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// A function, and the module that calls it.
struct Reader<'a> {
    module: &'a Module,
    function: &'a FnDefData,
}

impl Reader<'_> {
    /// Is `node` 0 or 1, whatever the program reads?
    fn is_bit(&self, node: &Node, depth: usize) -> bool {
        let of = |node: &Node| self.is_bit(node, depth);
        let last = |stmts: &[Node]| stmts.last().is_some_and(of);
        match node {
            Node::Paren(inner, _) => of(inner),
            Node::Lit(Literal::Int(n), _) => matches!(n, 0 | 1),
            Node::Lit(Literal::Ident(name), _) => depth > 0 && self.name_is_bit(name, depth - 1),
            Node::As { expr, ty, .. } => {
                !matches!(ty, TypeAnn::ScalarF32 | TypeAnn::ScalarF64)
                    && (of(expr) || self.is_truth(expr))
            }
            Node::Bitwise {
                op, left, right, ..
            } => match op {
                BitOp::And => of(left) || of(right),
                BitOp::Or | BitOp::Xor => of(left) && of(right),
                _ => false,
            },
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch) && last(other),
            _ => false,
        }
    }

    /// Is `node` a `bool` by its own form, or a parameter that is declared one?
    fn is_truth(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_truth(inner),
            Node::Not { .. } | Node::Logical { .. } => true,
            Node::Binary { op, .. } => matches!(
                op,
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
            ),
            Node::Lit(Literal::Ident(name), _) => {
                let mut params = self.function.params.iter();
                self.bindings(name) == 1
                    && params.any(|p| p.name == *name && p.ty == TypeAnn::ScalarBool)
            }
            _ => false,
        }
    }

    /// How many values the name `name` gets in the function: one that is written again has two.
    fn bindings(&self, name: &str) -> usize {
        let params = self.function.params.iter();
        let mut count = params.filter(|param| param.name == name).count();
        for node in &self.function.body {
            walk(node, &mut |node| {
                count += match node {
                    Node::Let { name: of, .. }
                    | Node::Const { name: of, .. }
                    | Node::Assign { name: of, .. }
                    | Node::For { var: of, .. }
                    | Node::ForEach { var: of, .. } => usize::from(of == name),
                    Node::LetTuple { names, .. } => usize::from(names.iter().any(|of| of == name)),
                    Node::Match { arms, .. } => {
                        arms.iter().filter(|arm| binds(&arm.pattern, name)).count()
                    }
                    // Its value can change behind the reference.
                    Node::Ref { inner, .. } => {
                        let named =
                            matches!(&**inner, Node::Lit(Literal::Ident(of), _) if of == name);
                        2 * usize::from(named)
                    }
                    _ => 0,
                };
            });
        }
        count
    }

    fn name_is_bit(&self, name: &str, depth: usize) -> bool {
        match self.bindings(name) {
            0 => return self.constant_is_bit(name),
            1 => {}
            _ => return false,
        }
        if let Some(at) = self.function.params.iter().position(|p| p.name == name) {
            return self.argument_is_bit(at, depth);
        }
        let mut found = false;
        for node in &self.function.body {
            inside(node, &mut |node| match node {
                Node::Let {
                    name: of, value, ..
                } if of == name => {
                    found = self.is_bit(value, depth);
                }
                Node::For {
                    var,
                    start,
                    end,
                    inclusive,
                    ..
                } if var == name => {
                    let written = |node: &Node| match node {
                        Node::Lit(Literal::Int(n), _) => Some(*n),
                        _ => None,
                    };
                    let most = if *inclusive { 1 } else { 2 };
                    found = written(start).is_some_and(|n| n >= 0)
                        && written(end).is_some_and(|n| n <= most);
                }
                _ => {}
            });
        }
        found
    }

    fn constant_is_bit(&self, name: &str) -> bool {
        let mut found = self.module.items.iter().filter_map(|item| match item {
            Node::Const {
                name: of, value, ..
            } if of == name => Some(value),
            _ => None,
        });
        let first = found.next();
        found.next().is_none()
            && first.is_some_and(|value| matches!(**value, Node::Lit(Literal::Int(0 | 1), _)))
    }

    /// Does each call of the function give 0 or 1 to its parameter `at`? One that another file can
    /// call, or that is used as a value, gets a number that is not known here.
    fn argument_is_bit(&self, at: usize, depth: usize) -> bool {
        let name = self.function.name.as_str();
        if self.function.is_pub || depth == 0 {
            return false;
        }
        let (mut same, mut named, mut right) = (0, 0, 0);
        let last = |path: &str| path.rsplit(['.', ':']).next() == Some(name);
        for item in &self.module.items {
            walk(item, &mut |node| match node {
                Node::Lit(Literal::Ident(path), _) | Node::Call { callee: path, .. } => {
                    named += usize::from(last(path));
                }
                Node::FieldAccess { field: of, .. } | Node::MethodCall { method: of, .. } => {
                    named += usize::from(of == name);
                }
                _ => {}
            });
        }
        each_function(self.module, &mut |function| {
            same += usize::from(function.name == name);
            let of = Reader {
                module: self.module,
                function,
            };
            for node in &function.body {
                inside(node, &mut |node| {
                    if let Node::Call { callee, args, .. } = node {
                        let value = args.get(at).filter(|_| callee == name);
                        right +=
                            usize::from(value.is_some_and(|value| of.is_bit(value, depth - 1)));
                    }
                });
            }
        });
        same == 1 && right > 0 && named == right
    }
}
