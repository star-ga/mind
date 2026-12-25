// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `Ok`, `Err`, `Some` or `None` in a file that imports an enum of the program with the
//! name `Result` or `Option`, which stands there beside the built-in one.
//!
//! The type of the place decides: `Result` without type arguments is the enum of the program,
//! `Result<T, E>` the built-in one. Where no type is written, the name is the built-in one in a
//! file that writes the built-in type, and else the one of the program. The variant is written
//! with its enum here, and what stays bare is refused in the lowering. Where the file cannot see
//! the built-in one, the parser has written the enum already (`unit_variants::imported_sums`).

use super::ty::{Ty, generic};
use super::variants::{element_of, enum_of, hole, sum, target, written};
use super::{Engine, Typer};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::eval::sum_methods::{Family, prelude_variant};

/// A value of one of the two enums at a place of the other one.
pub(super) const OTHER_SUM: &str = "a built-in `Option` or `Result` where the enum of that name of an import stands, or the other way round; write the type of the name (`let x: Result = ..`)";

const OTHER_PARTS: &str = "variant of an enum with another number of values";

/// An enum of the program with the name of a built-in one, in a file that imports it.
pub(in crate::eval) struct ImportedSum {
    /// `Result` or `Option`.
    family: &'static str,
    /// Its key.
    key: String,
    /// Does the file write the built-in type?
    written: bool,
}

/// Such enums of the module that is lowered now.
pub(super) fn of_module() -> Vec<ImportedSum> {
    #[cfg(feature = "cross-module-imports")]
    if let Some(current) = crate::qualified_enums::current_module_path() {
        let found = crate::ir::with_global_enums(|g| g.qualified.imported_sums(&current));
        let sum = |(family, key, written)| ImportedSum {
            family,
            key,
            written,
        };
        return found.into_iter().map(sum).collect();
    }
    Vec::new()
}

/// The number of values of the variant `key` of an enum of the program.
fn values(key: &str) -> Option<usize> {
    #[cfg(feature = "cross-module-imports")]
    return crate::ir::with_global_enums(|g| {
        let known = g.qualified.is_canonical_variant(key);
        known.then(|| g.qualified.payload_types.get(key).map_or(0, Vec::len))
    });
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = key;
        None
    }
}

impl ImportedSum {
    /// The complete name of the bare variant `name` at a place of type `want`.
    fn at(&self, name: &str, want: Option<&TypeAnn>) -> String {
        let own = format!("{}::{name}", self.key);
        // The type can be the key of another enum of that name.
        if let Some(TypeAnn::Named(of)) = want.map(target).filter(|_| values(&own).is_some()) {
            let key = format!("{of}::{name}");
            if of.contains("::") && values(&key).is_some() {
                return key;
            }
        }
        let built_in = match want.map(target) {
            Some(TypeAnn::Named(of)) if self.is(of) => false,
            Some(TypeAnn::Generic { name: of, args })
                if of == self.family && args.iter().any(|arg| *arg != hole()) =>
            {
                true
            }
            _ => self.written || values(&own).is_none(),
        };
        match built_in {
            true => format!("{}::{name}", self.family),
            false => own,
        }
    }

    /// Does the type name `of` mean this enum?
    fn is(&self, of: &str) -> bool {
        of == self.key || of.rsplit(['.', ':']).next() == Some(self.family)
    }
}

impl Typer<'_> {
    /// The enum beside the built-in one that has the bare variant `name`.
    fn sum_beside(&self, name: &str) -> Option<&ImportedSum> {
        let sums = self.decls.imported_sums();
        if sums.is_empty() || self.engine != Engine::Lowering || name.contains(':') {
            return None;
        }
        let family = match prelude_variant(name)?.0 {
            Family::Option => "Option",
            Family::Result => "Result",
        };
        sums.iter().find(|sum| sum.family == family)
    }

    /// Can the type of a place decide between the two enums?
    pub(super) fn has_two_sums(&self) -> bool {
        self.engine == Engine::Lowering && !self.decls.imported_sums().is_empty()
    }

    /// Write the enum before the bare variant `node` at a place of type `want`.
    pub(super) fn place_sum(&mut self, node: &mut Node, want: Option<&TypeAnn>) {
        let (name, given, span) = match &*node {
            Node::Call { callee, args, span } if !args.is_empty() => (callee, args.len(), *span),
            Node::Lit(Literal::Ident(name), span) => (name, 0, *span),
            _ => return,
        };
        let Some(sum) = self.sum_beside(name) else {
            return;
        };
        let other = self.bound(name).is_some()
            || self.decls.is_constant(name)
            || self.decls.names_module(name, span)
            || given > 0 && self.decls.callee(name, span).is_some();
        if other {
            return;
        }
        let mut key = sum.at(name, want);
        // Without a type, the number of values can tell them apart.
        let own = format!("{}::{name}", sum.key);
        let one = usize::from(name != "None");
        if want.is_none() && given != one && values(&own) == Some(given) {
            key = own;
        }
        let built_in = || prelude_variant(&key).map(|_| one);
        let takes = values(&key).or_else(built_in);
        if takes != Some(given) {
            self.decls.refuse(span, OTHER_PARTS);
            return;
        }
        if let Node::Call { callee: name, .. } | Node::Lit(Literal::Ident(name), _) = node {
            *name = key;
            self.changed = true;
        }
    }

    /// A bare variant beside `==` or `!=` is one of the enum of the other side.
    pub(super) fn place_beside(&mut self, left: &mut Node, right: &mut Node) {
        if !self.has_two_sums() {
            return;
        }
        self.place_side(left, right);
        self.place_side(right, left);
    }

    fn place_side(&mut self, side: &mut Node, other: &Node) {
        let bare = match &*side {
            Node::Call { callee: name, .. } | Node::Lit(Literal::Ident(name), _) => {
                self.sum_beside(name).is_some()
            }
            _ => false,
        };
        if bare {
            let of = self.expr(&mut other.clone());
            self.place_sum(side, written(&of));
        }
    }

    /// The complete name of the bare variant `name` in a pattern on a value of type `of`; `None`
    /// where the file sees one enum of that name.
    pub(super) fn sum_pattern(&self, of: &Ty, name: &str) -> Option<String> {
        let sum = self.sum_beside(name)?;
        let key = sum.at(name, written(of));
        let known = prelude_variant(&key).is_some() || values(&key).is_some();
        known.then_some(key)
    }

    /// Refuse a variant in `pattern` that names another number of values than its enum has. One
    /// without values takes each.
    pub(super) fn count_parts(&self, pattern: &Pattern, span: Span) {
        let parts: Vec<&Pattern> = match pattern {
            Pattern::EnumVariant { path, args } => {
                let built_in =
                    || prelude_variant(path).map(|_| usize::from(path != "Option::None"));
                let has = values(path).or_else(built_in);
                if !args.is_empty() && has.is_some_and(|has| has != args.len()) {
                    self.decls.refuse(span, OTHER_PARTS);
                }
                args.iter().collect()
            }
            Pattern::EnumStruct { fields, .. } => fields.iter().map(|(_, part)| part).collect(),
            Pattern::Tuple(parts) => parts.iter().collect(),
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => return,
        };
        parts
            .into_iter()
            .for_each(|part| self.count_parts(part, span));
    }

    /// The type of `node`, a variant with its enum.
    pub(super) fn sum_value(&self, node: &Node) -> Option<Ty> {
        let (Node::Call { callee: name, .. } | Node::Lit(Literal::Ident(name), _)) = node else {
            return None;
        };
        if !self.has_two_sums() || !name.contains("::") {
            return None;
        }
        if name == "Option::None" {
            return Some(Ty::Is(sum(Family::Option)));
        }
        let of = enum_of(name);
        let own = prelude_variant(name).is_none() && self.is_own_sum(of);
        (own && values(name).is_some()).then(|| Ty::Is(TypeAnn::Named(of.to_string())))
    }

    /// Is `of` an enum of the program with the name of a built-in one?
    fn is_own_sum(&self, of: &str) -> bool {
        self.decls.imported_sums().iter().any(|sum| sum.is(of))
    }

    /// Has `ty` one of the two enums where `want` has the other one?
    pub(super) fn other_sum(&self, ty: &TypeAnn, want: &TypeAnn) -> bool {
        let pairs = |of: &[TypeAnn], wanted: &[TypeAnn]| {
            (of.iter().zip(wanted)).any(|(ty, want)| self.other_sum(ty, want))
        };
        let family = |own: &str, name: &str| {
            let mut sums = self.decls.imported_sums().iter();
            sums.any(|sum| sum.family == name && sum.is(own))
        };
        let (ty, want) = (target(ty), target(want));
        if let (Some(ty), Some(want)) = (element_of(ty), element_of(want)) {
            return self.other_sum(&ty, &want);
        }
        match (ty, want) {
            (TypeAnn::Tuple { elements }, TypeAnn::Tuple { elements: wanted }) => {
                pairs(elements, wanted)
            }
            (TypeAnn::Generic { name, .. }, TypeAnn::Named(own)) => family(own, name),
            // A pattern gives a type with open parts: it asks for no enum.
            (TypeAnn::Named(own), TypeAnn::Generic { name, args }) => {
                args.iter().any(|arg| *arg != hole()) && family(own, name)
            }
            (
                TypeAnn::Generic { name, args },
                TypeAnn::Generic {
                    name: other,
                    args: wanted,
                },
            ) if name == other => pairs(args, wanted),
            _ => false,
        }
    }

    /// The value `node` of type `ty` stands at a place of type `want`: its first use with a type
    /// decides for a name without one, and any other value of the other enum is refused.
    pub(super) fn meet_sum(&mut self, node: &Node, ty: &Ty, want: &TypeAnn) {
        let Some(ty) = written(ty).filter(|_| self.has_two_sums()) else {
            return;
        };
        if !self.other_sum(ty, want) {
            return;
        }
        let (name, want) = match node {
            Node::Lit(Literal::Ident(name), _) => (Some(name), want.clone()),
            Node::IndexAccess { receiver, .. } => match &**receiver {
                Node::Lit(Literal::Ident(name), _) => {
                    let list = generic("array", vec![want.clone()]).ann();
                    (Some(name), list)
                }
                _ => (None, want.clone()),
            },
            _ => (None, want.clone()),
        };
        let from = name
            .and_then(|name| self.bound(name))
            .and_then(|bound| bound.from)
            .filter(|from| self.variants.of(*from).is_none());
        if let Some(from) = from {
            self.variants.types.insert(from, want);
        } else {
            self.variants.other_sum.get_or_insert(node.span());
        }
    }

    /// Two values that make one, or that are compared, have the same enum.
    pub(super) fn join_sums(&mut self, left: &Ty, right: &Ty, span: Span) {
        if !self.has_two_sums() {
            return;
        }
        if let (Some(left), Some(right)) = (written(left), written(right)) {
            if self.other_sum(left, right) || self.other_sum(right, left) {
                self.variants.other_sum.get_or_insert(span);
            }
        }
    }

    /// The matched value of type `of` has the enum that the arms name.
    pub(super) fn match_sum(&mut self, value: &Node, of: &Ty, arms: &[MatchArm]) {
        if !self.has_two_sums() {
            return;
        }
        let named = arms.iter().find_map(|arm| match &arm.pattern {
            Pattern::EnumVariant { path, .. } if path.contains("::") => Some(enum_of(path)),
            _ => None,
        });
        if let Some(named) = named.filter(|named| self.is_own_sum(named) && !is_built_in(named)) {
            self.meet_sum(value, of, &TypeAnn::Named(named.to_string()));
        }
    }
}

/// Is `of`, written in front of a variant, the built-in enum?
fn is_built_in(of: &str) -> bool {
    matches!(of, "Option" | "Result")
}
