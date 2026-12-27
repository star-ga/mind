// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a value from the declarations of its module, and the enum values that it can be
//! (see [`super`]).

use super::{Gate, Leaf, Names};
use crate::ast::{EnumVariant, Literal, Node, Pattern, TypeAnn};

/// The type of an element of `list`, or of a value of a map.
pub(super) fn element(list: TypeAnn) -> Option<TypeAnn> {
    match list {
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => Some(*element),
        TypeAnn::Ref { target, .. } => element(*target),
        TypeAnn::Generic { mut args, .. } => args.pop(),
        _ => None,
    }
}

impl<'a> Gate<'a> {
    pub(super) fn is_handle(&self, ty: &TypeAnn) -> bool {
        matches!(ty, TypeAnn::Named(name) if self.boxed.contains(name.as_str()))
    }

    /// The enum and the variant that `path` names.
    pub(super) fn variant(&self, path: &str) -> Option<(TypeAnn, &'a EnumVariant)> {
        let path = path.replacen('.', "::", 1);
        let variant = self.variants.get(&path)?;
        let (owner, _) = path.rsplit_once("::")?;
        Some((TypeAnn::Named(owner.to_string()), *variant))
    }

    /// The type of `node`, as far as the declarations say it.
    pub(super) fn type_of(&self, node: &Node, names: &Names) -> Option<TypeAnn> {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                let known = names.get(name).cloned();
                known.or_else(|| Some(self.variant(name)?.0))
            }
            Node::Call { callee, .. } | Node::StructLit { name: callee, .. } => {
                if let Some((owner, _)) = self.variant(callee) {
                    return Some(owner);
                }
                match self.structs.contains_key(callee.as_str()) {
                    true => Some(TypeAnn::Named(callee.clone())),
                    false => self.results.get(callee.as_str())?.clone(),
                }
            }
            Node::Ref { inner, .. } => self.type_of(inner, names),
            Node::As { ty, .. } => Some(self.aliases.resolve(ty)),
            Node::IndexAccess { receiver, .. } => element(self.type_of(receiver, names)?),
            Node::MethodCall {
                receiver, method, ..
            } if method == "get" => element(self.type_of(receiver, names)?),
            Node::FieldAccess {
                receiver, field, ..
            } => match self.type_of(receiver, names)? {
                TypeAnn::Tuple { elements } => elements.get(field.parse::<usize>().ok()?).cloned(),
                TypeAnn::Named(owner) => {
                    let fields = self.structs.get(owner.as_str())?;
                    let own = fields.iter().find(|f| f.name == *field)?;
                    Some(self.aliases.resolve(&own.ty))
                }
                _ => None,
            },
            Node::Tuple { elements, .. } => {
                let part = |e| self.type_of(e, names).unwrap_or(TypeAnn::ScalarI64);
                let elements = elements.iter().map(part).collect();
                Some(TypeAnn::Tuple { elements })
            }
            Node::ArrayLit { elements, .. } => Some(TypeAnn::Slice {
                mutable: false,
                element: Box::new(self.type_of(elements.first()?, names)?),
            }),
            Node::If { .. } | Node::Match { .. } | Node::Block { .. } | Node::Paren(..) => {
                self.held(node, names)
            }
            _ => None,
        }
    }

    /// The enum values among the last values of the paths of `node`, each with its type.
    pub(super) fn leaves<'n>(&self, node: &'n Node, names: &Names, out: &mut Vec<Leaf<'n>>) {
        match node {
            Node::Paren(inner, _) => self.leaves(inner, names, out),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.tail(then_branch, names, out);
                let other = else_branch.as_deref().unwrap_or_default();
                self.tail(other, names, out);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let of = self.type_of(scrutinee, names);
                for arm in arms {
                    let mut inner = names.clone();
                    self.pattern(&arm.pattern, of.clone(), &mut inner);
                    self.leaves(&arm.body, &inner, out);
                }
            }
            Node::Block { stmts, .. } => self.tail(stmts, names, out),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.tail(body, names, out),
            Node::Lit(..)
            | Node::Call { .. }
            | Node::Ref { .. }
            | Node::StructLit { .. }
            | Node::IndexAccess { .. }
            | Node::FieldAccess { .. }
            | Node::MethodCall { .. } => {
                let ty = self.type_of(node, names).filter(|ty| self.is_handle(ty));
                if ty.is_some() {
                    out.push((node, ty));
                }
            }
            _ => {}
        }
    }

    /// [`Self::leaves`] of the last statement of a list, in the scope of the ones before it.
    pub(super) fn tail<'n>(&self, list: &'n [Node], names: &Names, out: &mut Vec<Leaf<'n>>) {
        let Some((last, before)) = list.split_last() else {
            return;
        };
        let mut inner = names.clone();
        before.iter().for_each(|stmt| self.bind(stmt, &mut inner));
        self.leaves(last, &inner, out);
    }

    /// The enum that `value` gives on some path.
    pub(super) fn held(&self, value: &Node, names: &Names) -> Option<TypeAnn> {
        let mut found = Vec::new();
        self.leaves(value, names, &mut found);
        found.into_iter().find_map(|(_, ty)| ty)
    }

    /// Give each name of `pattern` the type of its part of a value of the type `of`.
    pub(super) fn pattern(&self, pattern: &Pattern, of: Option<TypeAnn>, names: &mut Names) {
        match pattern {
            Pattern::Ident(name) => match of {
                Some(ty) => _ = names.insert(name.clone(), ty),
                None => _ = names.remove(name),
            },
            Pattern::EnumVariant { path, args } => {
                let parts = self.variant(path).map(|(_, variant)| &variant.payload);
                // `Some(x)`, `Ok(x)` and `Err(x)`: the parts stand in the type of the value.
                let built_in = match (&of, path.rsplit("::").next()) {
                    (Some(TypeAnn::Generic { args, .. }), Some("Err")) => args.get(1),
                    (Some(TypeAnn::Generic { args, .. }), Some("Some" | "Ok")) => args.first(),
                    _ => None,
                };
                for (at, arg) in args.iter().enumerate() {
                    let part = parts.map_or(built_in, |parts| parts.get(at));
                    let part = part.map(|ty| self.aliases.resolve(ty));
                    self.pattern(arg, part, names);
                }
            }
            Pattern::EnumStruct { path, fields } => {
                let variant = self.variant(path).map(|(_, variant)| variant);
                for (field, part) in fields {
                    let at = |v: &EnumVariant| {
                        let at = v.field_names.iter().position(|name| name == field)?;
                        Some(self.aliases.resolve(v.payload.get(at)?))
                    };
                    self.pattern(part, variant.and_then(at), names);
                }
            }
            Pattern::Tuple(parts) => {
                let types = match of {
                    Some(TypeAnn::Tuple { elements }) => elements,
                    _ => Vec::new(),
                };
                for (at, part) in parts.iter().enumerate() {
                    self.pattern(part, types.get(at).cloned(), names);
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}
