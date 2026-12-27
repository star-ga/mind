// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of a function that declares none. `fn raw(x: u64) { x }` is built, but no type of its
//! last value reaches the call, which reads it as an `i64`: a large `u64` was below 0, and a `u8` had
//! 64 bits. A call whose value is read is refused (E2001) where a value of the function can have a
//! type that such a read changes, and where its type is not seen. An `i64`, a `bool`, a text, an enum
//! and a record of them are read rightly and stay. A call that is a statement stays, and so does
//! one in a place whose type is unit.

use std::collections::BTreeSet;

use super::walk::Walk;
use super::{Facts, TYPE_ERR_CODE, nerve_walk};
use crate::ast::{BinOp, FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::eval::lower::collection_result::{functions, plain_reads};
use crate::type_checker::{Pretty, diag_from_span};

const READ: &str = "type mismatch: this call gives no value";

/// Does `def` declare no result and give a value on one of its ways?
fn is_undeclared(facts: &Facts<'_>, def: &FnDefData) -> bool {
    def.ret_type.is_none() && !def.is_test && Walk::gives_value(facts, def)
}

/// Is a value of the type `ty` another one when it is read as an `i64`?
fn changes(facts: &Facts<'_>, ty: &TypeAnn) -> bool {
    match facts.resolve(ty) {
        TypeAnn::ScalarI64 | TypeAnn::ScalarBool => false,
        TypeAnn::ScalarI32 | TypeAnn::ScalarU32 | TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64"
        ),
        TypeAnn::Generic { args, .. } => args.iter().any(|arg| changes(facts, arg)),
        TypeAnn::Tuple { elements } => elements.iter().any(|part| changes(facts, part)),
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => changes(facts, element),
        TypeAnn::Ref { target, .. } => changes(facts, target),
        _ => true,
    }
}

/// The same for the result of `callee`, which is no function of this file.
fn far_changes(facts: &Facts<'_>, callee: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    if let Some(found) = crate::type_checker::cm_lookup_fn(callee) {
        return found.ret_type.is_some_and(|ty| changes(facts, &ty));
    }
    let _ = facts;
    true
}

/// The values of one function: what its names hold, and the functions that `known` counts already.
struct Values<'f, 'a> {
    facts: &'f Facts<'a>,
    /// The parameters and the names that a `let` binds, with their types or values.
    typed: Vec<(&'f str, &'f TypeAnn)>,
    bound: Vec<(&'f str, &'f Node)>,
    known: &'f BTreeSet<String>,
}

impl<'f> Values<'f, '_> {
    fn any(&self, nodes: &[Node], depth: usize) -> bool {
        nodes.iter().any(|node| self.changes(node, depth))
    }

    /// The same for the end of a list of statements, which is no value where it is a statement.
    fn end(&self, stmts: &[Node], depth: usize) -> bool {
        stmts.last().is_some_and(|last| match last {
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } => false,
            Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => false,
            Node::Return { .. } | Node::Assert { .. } | Node::Print { .. } => false,
            last => self.changes(last, depth),
        })
    }

    /// Can `node` have a type that a read as an `i64` changes? A form that is not known can.
    fn changes(&self, node: &Node, depth: usize) -> bool {
        if depth > 32 {
            return true;
        }
        let d = depth + 1;
        match node {
            Node::Lit(Literal::Int(_), _) => crate::eval::int_types::above_i64(node),
            Node::Lit(Literal::Str(_), _) => false,
            Node::Lit(Literal::Ident(name), _) if name.contains("::") => false,
            Node::Lit(Literal::Ident(name), _) => {
                let mut typed = self.typed.iter().filter(|(of, _)| of == name).peekable();
                let mut bound = self.bound.iter().filter(|(of, _)| of == name).peekable();
                typed.peek().is_none() && bound.peek().is_none() && name != "None"
                    || typed.any(|(_, ty)| changes(self.facts, ty))
                    || bound.any(|(_, value)| self.changes(value, d))
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.changes(inner, d),
            Node::BitNot { operand: inner, .. } | Node::Ref { inner, .. } => self.changes(inner, d),
            Node::As { ty, .. } => changes(self.facts, ty),
            Node::Logical { .. } | Node::Not { .. } | Node::StructLit { .. } => false,
            Node::Binary { op, .. }
                if !matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) =>
            {
                false
            }
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.changes(left, d) || self.changes(right, d)
            }
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => self.any(elements, d),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.end(stmts, d),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let other = else_branch.as_deref().unwrap_or_default();
                self.end(then_branch, d) || self.end(other, d)
            }
            // The type of a field is known when each struct that has the field gives it one that stays.
            Node::FieldAccess { field, .. } | Node::FieldAssign { field, .. } => {
                let fields = self.facts.fields.iter();
                let mut of = fields.filter(|((_, name), _)| name == field).peekable();
                of.peek().is_none() || of.any(|(_, ty)| changes(self.facts, ty))
            }
            Node::IndexAccess { receiver, .. } | Node::IndexAssign { receiver, .. } => {
                self.changes(receiver, d)
            }
            // The collection that it changed: `m.insert(k, v)` at the end.
            Node::MethodCall {
                receiver, method, ..
            } if matches!(method.as_str(), "insert" | "push" | "add") => self.changes(receiver, d),
            Node::Match { arms, .. } => arms.iter().any(|arm| self.changes(&arm.body, d)),
            Node::Call { callee, args, .. } => {
                if callee.contains("::") || matches!(callee.as_str(), "Some" | "Ok" | "Err") {
                    return self.any(args, d);
                }
                let Some(defs) = self.facts.fns.get(&("", callee.as_str())) else {
                    return far_changes(self.facts, callee);
                };
                defs.iter().any(|def| match &def.ret_type {
                    Some(ty) => changes(self.facts, ty),
                    None => self.known.contains(callee.as_str()),
                })
            }
            _ => true,
        }
    }
}

/// Can a value of `def` be another one when a caller reads it as an `i64`?
fn is_misread(facts: &Facts<'_>, def: &FnDefData, known: &BTreeSet<String>) -> bool {
    let (mut typed, mut bound, mut returned) = (Vec::new(), Vec::new(), Vec::new());
    typed.extend(def.params.iter().map(|param| (&*param.name, &param.ty)));
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| match node {
            Node::Let {
                name, ann, value, ..
            } => match ann {
                Some(ann) => typed.push((name.as_str(), ann)),
                None => bound.push((name.as_str(), &**value)),
            },
            Node::Return { value, .. } => returned.extend(value.as_deref()),
            _ => {}
        });
    }
    let values = Values {
        facts,
        typed,
        bound,
        known,
    };
    Walk::ends_in_value(facts, def) && values.end(&def.body, 0)
        || returned.iter().any(|value| values.changes(value, 0))
}

/// The functions of the file whose value is misread, under the names of their calls.
fn names(facts: &Facts<'_>, items: &[Node]) -> BTreeSet<String> {
    let mut defs = Vec::new();
    functions(items, &mut defs);
    // The end of a closure has no `;` rule of its own: the lowering writes its `return`.
    let lifted = |def: &FnDefData| def.name.starts_with("__cl");
    defs.retain(|(_, def)| !lifted(def) && is_undeclared(facts, def));
    // One that ends in a call of another one gives the value of that one.
    let mut found = BTreeSet::new();
    loop {
        let more = defs
            .iter()
            .filter(|(_, def)| is_misread(facts, def, &found));
        let more: BTreeSet<String> = more.map(|(name, _)| name.clone()).collect();
        if more.len() == found.len() {
            return found;
        }
        found = more;
    }
}

/// Refuse each read of a function that declares no result and gives a value.
pub(super) fn check(
    facts: &Facts<'_>,
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let dropped = Walk::dropped(facts, &module.items);
    for (name, span) in plain_reads(module, names(facts, &module.items), &far) {
        if dropped.contains(&(span.start(), span.end())) {
            continue;
        }
        let text = format!(
            "{READ}: the function `{name}` declares no result; write the type of its result, \
             such as `fn {name}(..) -> u64`, or drop the value that ends it"
        );
        errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
    }
}

/// Is `name`, written with the module `of`, such a function of another file?
#[cfg(feature = "cross-module-imports")]
fn far(name: &str, of: Option<&str>, _: bool) -> bool {
    crate::project::active_module_table::function_says(name, of, super::UNDECLARED)
}

#[cfg(not(feature = "cross-module-imports"))]
fn far(_: &str, _: Option<&str>, _: bool) -> bool {
    false
}

/// What the importers have to know of the functions of `items`: `(f, "=")` for one that declares no
/// result and gives a value that is misread, `(f, ".")` for one that gives none and surely comes back.
#[cfg(feature = "cross-module-imports")]
pub(super) fn marks(facts: &Facts<'_>, items: &[Node]) -> Vec<(String, String)> {
    let undeclared = names(facts, items).into_iter();
    let mut marks: Vec<_> = undeclared
        .map(|name| (name, super::UNDECLARED.to_string()))
        .collect();
    for ((owner, name), defs) in &facts.fns {
        let unit = facts.unit.contains(&(*owner, *name));
        if owner.is_empty() && unit && defs.iter().all(|def| comes_back(def)) {
            marks.push((name.to_string(), super::COMES_BACK.to_string()));
        }
    }
    marks
}

/// Does each run of `def` come back to its caller? One that calls or loops may not.
#[cfg(feature = "cross-module-imports")]
fn comes_back(def: &FnDefData) -> bool {
    let leaves = |node: &Node| {
        matches!(
            node,
            Node::Call { .. } | Node::MethodCall { .. } | Node::While { .. } | Node::Assert { .. }
        )
    };
    !def.body.iter().any(|stmt| nerve_walk::any(stmt, &leaves))
}

/// Is `name`, called at `span`, a function of another file that gives no value and comes back?
#[cfg(feature = "cross-module-imports")]
pub(super) fn ends_far(module: &Module, name: &str, span: Span) -> bool {
    let mut written = module.spelling.call_qualifiers.iter();
    let written = written.find(|(at, _)| *at == span);
    let of = written.map(|(_, of)| of.as_str());
    crate::project::active_module_table::function_says(name, of, super::COMES_BACK)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn ends_far(_: &Module, _: &str, _: Span) -> bool {
    false
}
