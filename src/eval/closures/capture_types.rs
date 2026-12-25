// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of the field that holds a captured value.
//!
//! Inside of its closure a captured name is a field of a hidden record. An integer keeps its width
//! and its sign there, so `(a + 20) / 2` with a captured `a: u8` has the value that it has outside
//! of the closure. The field had 64 bits, and the calculation did not wrap.
//
// Rust today; the MIND replacement is the closure pass of the self-hosted front end.

use std::collections::{BTreeMap, HashMap};

use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::declared_width::narrow_scalar_kind;

/// The types of the names that a function binds, as far as the text says them.
pub(super) type Types = HashMap<String, TypeAnn>;

/// What the declarations of the file say of a type.
#[derive(Default)]
pub(super) struct Declared {
    /// The result types of the functions.
    results: BTreeMap<String, TypeAnn>,
    /// Another name of a type, and the type.
    aliases: BTreeMap<String, TypeAnn>,
    constants: BTreeMap<String, TypeAnn>,
    /// The types of the fields, by the names of the struct and the field.
    fields: BTreeMap<(String, String), TypeAnn>,
}

impl Declared {
    pub(super) fn of(module: &Module) -> Self {
        let mut declared = Self::default();
        declared.collect(&module.items);
        declared
    }

    fn collect(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::FnDef(function, _) => {
                    let result = function.ret_type.iter().cloned();
                    self.results
                        .extend(result.map(|ty| (function.name.clone(), ty)));
                }
                Node::TypeAlias { name, target, .. } => {
                    self.aliases.insert(name.clone(), target.clone());
                }
                Node::Const {
                    name, ty: Some(ty), ..
                }
                | Node::ExternConst { name, ty, .. } => {
                    self.constants.insert(name.clone(), ty.clone());
                }
                Node::StructDef { name, fields, .. } => {
                    let key = |field: &str| (name.clone(), field.to_string());
                    let fields = fields.iter().map(|f| (key(&f.name), f.ty.clone()));
                    self.fields.extend(fields);
                }
                Node::Block { stmts, .. } => self.collect(stmts),
                _ => {}
            }
        }
    }

    /// Is `ty` an integer of another width or sign than `i64`?
    fn other_integer(&self, ty: &TypeAnn) -> bool {
        let mut ty = ty;
        for _ in 0..=self.aliases.len() {
            match ty {
                TypeAnn::Named(name) if matches!(name.as_str(), "u64" | "usize") => return true,
                TypeAnn::Named(name) if self.aliases.contains_key(name) => {
                    ty = &self.aliases[name];
                }
                _ => return narrow_scalar_kind(ty).is_some(),
            }
        }
        false
    }

    /// The type of the field for the captured `name`.
    pub(super) fn field(&self, types: &Types, name: &str) -> TypeAnn {
        let ty = types.get(name).or_else(|| self.constants.get(name));
        match ty.filter(|ty| self.other_integer(ty)) {
            Some(ty) => ty.clone(),
            None => TypeAnn::ScalarI64,
        }
    }

    /// Note what `statement` binds. A name without a written type has the type of its value.
    pub(super) fn bind(&self, types: &mut Types, statement: &Node) {
        match statement {
            Node::Let {
                name, ann, value, ..
            } => match ann.clone().or_else(|| self.value(types, value)) {
                Some(ty) => _ = types.insert(name.clone(), ty),
                None => _ = types.remove(name),
            },
            Node::LetTuple { names, .. } => names.iter().for_each(|name| _ = types.remove(name)),
            _ => {}
        }
    }

    fn value(&self, types: &Types, value: &Node) -> Option<TypeAnn> {
        match value {
            Node::As { ty, .. } => Some(ty.clone()),
            Node::Lit(Literal::Ident(name), _) => types
                .get(name)
                .or_else(|| self.constants.get(name))
                .cloned(),
            Node::StructLit { name, .. } => Some(TypeAnn::Named(name.clone())),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let mut of = self.value(types, receiver)?;
                while let TypeAnn::Ref { target, .. } = of {
                    of = *target;
                }
                let TypeAnn::Named(of) = of else {
                    return None;
                };
                self.fields.get(&(of, field.clone())).cloned()
            }
            Node::IndexAccess { receiver, .. } => match self.value(types, receiver)? {
                TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => Some(*element),
                TypeAnn::Generic { args, .. } if args.len() == 1 => args.into_iter().next(),
                _ => None,
            },
            Node::Call { callee, .. } => self.results.get(callee).cloned(),
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. } => self.value(types, inner),
            Node::Binary { left, right, .. } => self.operands(types, left, right),
            Node::Block { stmts, .. } => self.value(types, stmts.last()?),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let first = self.value(types, then_branch.last()?);
                first.or_else(|| self.value(types, else_branch.as_ref()?.last()?))
            }
            Node::Match { arms, .. } => arms.iter().find_map(|arm| self.value(types, &arm.body)),
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, right, .. } => self.operands(types, left, right),
            _ => None,
        }
    }

    /// A number beside a value takes the type of the value.
    fn operands(&self, types: &Types, left: &Node, right: &Node) -> Option<TypeAnn> {
        self.value(types, left).or_else(|| self.value(types, right))
    }
}
