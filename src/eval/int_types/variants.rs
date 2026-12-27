// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare call `X(3)` when a function and a variant of an enum have the name `X`.
//!
//! The function is called. Only where the type of the place is the enum of the variant, and the
//! function gives another type, the call builds the variant: this pass writes it as `A::X(3)`.
//! The type of a place is the one that the program writes: of a `let`, a parameter, a result, a
//! field, a payload, an element, or the enum that the arms of a `match` name. A name without a
//! type of its own takes the one of the place that reads it.
//!
//! A value of another type that would still stand for a boxed enum is refused: the program would
//! read it as the address of a record.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::ty::{OPEN, Ty, element, generic, int_of, is_float};
use super::{Declared, Engine, Typer, generics};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::sum_methods::{Family, prelude_variant};

/// The variants that share their name with a function, by that name: `E::X` for each enum.
pub(in crate::eval) type Shared = BTreeMap<String, BTreeSet<String>>;

/// The statement that binds a name without a written type, and which of its names.
pub(super) type Binding = (Span, usize);

#[derive(Default)]
pub(super) struct Wanted {
    /// The type that a later use gives a binding.
    pub(super) types: HashMap<Binding, TypeAnn>,
    /// The first value of another type at the place of a boxed enum.
    refused: Option<Span>,
    /// The first value of a built-in enum at the place of an enum of that name, or the other
    /// way round (`imported_sums`).
    pub(super) other_sum: Option<Span>,
    /// The result type of the function.
    pub(super) result: Option<TypeAnn>,
}

impl Wanted {
    pub(super) fn of(&self, binding: Binding) -> Option<&TypeAnn> {
        self.types.get(&binding)
    }

    /// Start a pass over a body; the value goes to [`Wanted::settled`].
    pub(super) fn pass(&mut self) -> usize {
        (self.refused, self.other_sum) = (None, None);
        self.types.len()
    }

    /// Did the pass find no new type of a name?
    pub(super) fn settled(&self, known: usize) -> bool {
        self.types.len() == known
    }
}

/// The type below the borrows of `ty`.
pub(super) fn target(mut ty: &TypeAnn) -> &TypeAnn {
    while let TypeAnn::Ref { target, .. } = ty {
        ty = target;
    }
    ty
}

pub(super) fn written(ty: &Ty) -> Option<&TypeAnn> {
    match ty {
        Ty::Is(ty) => Some(ty),
        _ => None,
    }
}

pub(super) fn hole() -> TypeAnn {
    Ty::No.ann()
}

/// `Option` or `Result` of any payload.
pub(super) fn sum(family: Family) -> TypeAnn {
    let (name, payloads) = match family {
        Family::Option => ("Option", 1),
        Family::Result => ("Result", 2),
    };
    generic(name, vec![hole(); payloads]).ann()
}

/// A collection of `ty`.
pub(super) fn list_of(ty: &TypeAnn) -> TypeAnn {
    generic("array", vec![ty.clone()]).ann()
}

/// The type of an element of a collection of type `ty`.
pub(super) fn element_of(ty: &TypeAnn) -> Option<TypeAnn> {
    written(&element(Ty::Is(ty.clone()))).cloned()
}

/// The type of part `at` of a tuple of type `want`.
pub(super) fn part(want: Option<&TypeAnn>, at: usize) -> Option<&TypeAnn> {
    match target(want?) {
        TypeAnn::Tuple { elements } => elements.get(at),
        _ => None,
    }
}

/// A tuple whose part `field` (`t.0`) has type `want`.
pub(super) fn tuple_with(field: &str, want: &TypeAnn) -> Option<TypeAnn> {
    let at = field.parse::<usize>().ok().filter(|at| *at < 64)?;
    let mut elements = vec![hole(); at];
    elements.push(want.clone());
    Some(TypeAnn::Tuple { elements })
}

/// A tuple of `types`, when one of them is known.
pub(super) fn tuple_of(types: impl Iterator<Item = Option<TypeAnn>>) -> Option<TypeAnn> {
    let types: Vec<_> = types.collect();
    let known = types.iter().any(Option::is_some);
    let elements = types.into_iter().map(|ty| ty.unwrap_or_else(hole));
    known.then(|| TypeAnn::Tuple {
        elements: elements.collect(),
    })
}

/// The enum part of `E::X`.
pub(super) fn enum_of(variant: &str) -> &str {
    variant.rsplit_once("::").map_or("", |(name, _)| name)
}

impl Typer<'_> {
    /// The variants that share their name with a function; none where the pass writes no name.
    pub(super) fn shared(&self) -> Option<&Shared> {
        let shared = self.decls.shared();
        shared.filter(|_| self.engine != Engine::Updates)
    }

    /// The written result type of the function, before the first pass over its body.
    pub(super) fn start_function(&mut self) -> Option<TypeAnn> {
        self.variants = Wanted::default();
        self.placed().then_some(())?;
        self.variants.result.clone_from(&self.result);
        self.result.clone()
    }

    /// Tell the engine about a value of another type at the place of a boxed enum.
    pub(super) fn report_refused(&mut self) {
        if let Some(span) = self.variants.refused.take() {
            self.decls.enum_wanted(span);
        }
        if let Some(span) = self.variants.other_sum.take() {
            self.decls.refuse(span, super::imported_sums::OTHER_SUM);
        }
    }

    /// `E::X` when the enum of type `want` has a variant `X` with parts that shares its name.
    fn shared_variant(&self, name: &str, want: &TypeAnn) -> Option<&String> {
        let owners = self.shared()?.get(name)?;
        let (TypeAnn::Named(of) | TypeAnn::Generic { name: of, .. }) = target(want) else {
            return None;
        };
        let key = self.decls.enum_key(of);
        // The key of an enum whose name two modules have starts with its module.
        let last = |owner: &str| owner.rsplit("::").next() == Some(of.as_str());
        let mut same = owners.iter().filter(|owner| last(enum_of(owner)));
        let exact = owners.iter().find(|owner| enum_of(owner) == key);
        exact.or_else(|| same.next().filter(|_| same.next().is_none()))
    }

    fn has_parts(&self, variant: &str) -> bool {
        prelude_variant(variant).is_some_and(|_| !variant.ends_with("None"))
            || (self.decls.payload(variant)).is_some_and(|(types, _)| !types.is_empty())
    }

    /// Is a value of type `want` the address of a record, for an enum with a shared name?
    fn boxed(&self, want: &TypeAnn) -> bool {
        let names = self.shared().into_iter().flat_map(BTreeMap::keys);
        let mut found = names.filter_map(|name| self.shared_variant(name, want));
        found.any(|variant| self.has_parts(variant))
    }

    /// Write the enum before `callee` where the place wants it and the function gives another type.
    pub(super) fn name_variant(
        &mut self,
        callee: &mut String,
        args: &[Node],
        span: Span,
        want: Option<&TypeAnn>,
    ) {
        let Some(want) = want.filter(|_| !args.is_empty()) else {
            return;
        };
        let shared = self.shared_variant(callee, want).cloned();
        let Some(variant) = shared.or_else(|| self.built_in_at(callee, span, want)) else {
            return;
        };
        if self.decls.names_module(callee, span) || !self.has_parts(&variant) {
            return;
        }
        let gives = match self.decls.callee(callee, span) {
            Some(found) => self.result_enum(&found, callee, args, span),
            None => None,
        };
        if gives.as_deref() != Some(enum_of(&variant)) {
            *callee = variant;
            self.changed = true;
        }
    }

    /// The enum that a call of `found` gives.
    fn result_enum(
        &mut self,
        found: &Declared,
        callee: &str,
        args: &[Node],
        span: Span,
    ) -> Option<String> {
        if found.type_params.is_empty() {
            if let Some(key) = self.decls.returned_enum(callee, span) {
                return Some(key);
            }
        }
        let generic = !found.type_params.is_empty();
        let args = args.iter().filter(|_| generic);
        let types: Vec<Ty> = args.map(|arg| self.expr(&mut arg.clone())).collect();
        match target(written(&found.at(&types))?) {
            TypeAnn::Named(name) => Some(self.decls.enum_key(name)),
            TypeAnn::Generic { name, .. } => Some(name.clone()),
            _ => None,
        }
    }

    /// The types of the arguments of `callee` at a place of type `want`.
    pub(super) fn argument_types(
        &self,
        callee: &str,
        found: Option<&Declared>,
        want: Option<&TypeAnn>,
    ) -> Vec<TypeAnn> {
        if !self.placed() {
            return Vec::new();
        }
        if let Some(found) = found {
            // A result `T` at a place of type `want` gives the parameters of type `T`.
            let result = found.ret.as_slice();
            let want = want.map_or(Ty::No, Ty::of);
            let given = generics::given(&found.type_params, result, &[want]);
            let params = found.params.iter().map(|ty| self.parameter_type(found, ty));
            let at = |ty: TypeAnn| generics::replace(&ty, &found.type_params, &given);
            return params.map(at).collect();
        }
        let payload = |at: usize| match want.map(target) {
            Some(TypeAnn::Generic { args, .. }) => args.get(at).cloned().into_iter().collect(),
            _ => Vec::new(),
        };
        match prelude_variant(callee) {
            Some((Family::Option, _) | (Family::Result, true)) => payload(0),
            Some((Family::Result, false)) => payload(1),
            None => {
                let types = self.decls.payload(callee).map(|(types, _)| types);
                self.resolved(&types.unwrap_or_default())
            }
        }
    }

    /// The type of a parameter of `found`. `T` of `fn pick<T>(a: T)` is the type of the call, and
    /// no alias `T` that this file imports.
    pub(super) fn parameter_type(&self, found: &Declared, ty: &TypeAnn) -> TypeAnn {
        let _type_params = crate::eval::open_params::enter(&found.type_params);
        self.decls.resolve(ty)
    }

    fn resolved(&self, types: &[TypeAnn]) -> Vec<TypeAnn> {
        types.iter().map(|ty| self.decls.resolve(ty)).collect()
    }

    /// The types of the arguments of `owner.method(..)`, by the free function that it names.
    pub(super) fn method_types(&self, owner: &Ty, method: &str, args: usize) -> Vec<TypeAnn> {
        if !self.placed() {
            return Vec::new();
        }
        if let Some(name) = owner.name() {
            let bare = name.rsplit('.').next().unwrap_or(name).to_lowercase();
            let found = self.method_of(name, &format!("{bare}_{method}"));
            let params = found.unwrap_or_default().params;
            return self.resolved(params.get(1..).unwrap_or_default());
        }
        // The last argument of `push`, `set` or `insert` is the element.
        let element = match owner {
            _ if owner.is_sum() => super::ty::payload(owner, 0),
            _ => element(owner.clone()),
        };
        let mut types = vec![hole(); args.saturating_sub(1)];
        types.push(element.ann());
        types
    }

    /// The type that the method `unwrap`, `is_ok`, .. wants of its receiver.
    pub(super) fn receiver_type(&self, receiver: &Node, method: &str) -> Option<TypeAnn> {
        let shared = self
            .shared()
            .filter(|_| self.of_variant(receiver, method))?;
        let variant = match receiver {
            Node::Paren(inner, _) => return self.receiver_type(inner, method),
            Node::Call { callee, .. } => callee,
            // The sum whose constructor shares its name with a function.
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name)?.from?;
                let fits = |variant: &&&str| match method {
                    "is_ok" | "is_err" => **variant != "Some",
                    "is_some" | "is_none" => **variant == "Some",
                    _ => true,
                };
                let names = ["Some", "Ok", "Err"];
                let mut names = names.iter().filter(fits);
                *names.find(|name| shared.contains_key(**name))?
            }
            _ => return None,
        };
        Some(sum(prelude_variant(variant)?.0))
    }

    /// The enum of `name` when it is a unit variant `E::X`, in a module where names are shared.
    pub(super) fn unit_variant(&self, name: &str) -> Ty {
        // Also where enums share a variant name: a bare arm needs the type of the value.
        let typed = |_: &(&str, &str)| self.shared().is_some() || self.has_shared_names();
        let variant = name.rsplit_once("::").filter(typed);
        let known = |(owner, _): &(&str, &str)| *owner != "Option" && *owner != "Result";
        variant.filter(known).map_or(Ty::No, |(owner, _)| {
            Ty::Is(TypeAnn::Named(owner.to_string()))
        })
    }

    /// The written type of field `name` of a record of type `owner`.
    pub(super) fn wanted_field(&self, owner: &Ty, name: &str) -> Option<TypeAnn> {
        self.placed().then_some(())?;
        written(&self.field(owner, name)).cloned()
    }

    /// The tuple type that later uses give the `count` names of the statement at `span`.
    pub(super) fn tuple_wanted(&self, span: Span, count: usize) -> Option<TypeAnn> {
        tuple_of((0..count).map(|i| self.variants.of((span, i)).cloned()))
    }

    /// Is `ty` the type of a number, a string or a record?
    fn is_other(&self, ty: &TypeAnn) -> bool {
        match ty {
            TypeAnn::Named(name) if matches!(name.as_str(), OPEN | "String" | "string") => true,
            TypeAnn::Named(name) if self.decls.has_fields(name) => true,
            _ => int_of(ty).is_some() || is_float(ty) || *ty == TypeAnn::ScalarBool,
        }
    }

    /// Does `ty` have another type where `want` has a boxed enum?
    fn misses(&self, ty: &TypeAnn, want: &TypeAnn) -> bool {
        let pairs = |of: &[TypeAnn], wanted: &[TypeAnn]| {
            (of.iter().zip(wanted)).any(|(ty, want)| self.misses(ty, want))
        };
        let (ty, want) = (target(ty), target(want));
        if let (Some(ty), Some(want)) = (element_of(ty), element_of(want)) {
            return self.misses(&ty, &want);
        }
        match (ty, want) {
            (TypeAnn::Tuple { elements }, TypeAnn::Tuple { elements: wanted }) => {
                pairs(elements, wanted)
            }
            (
                TypeAnn::Generic { name, args },
                TypeAnn::Generic {
                    name: other,
                    args: wanted,
                },
            ) if name == other => pairs(args, wanted),
            (ty, want) => self.is_other(ty) && self.boxed(want),
        }
    }

    /// Remember `ty` for the binding `from`, whose value misses it.
    pub(super) fn give(&mut self, from: Option<Binding>, has: &Ty, ty: &Ty) {
        if self.shared().is_some() || self.has_two_sums() {
            if let (Some(from), Ty::Is(has), Ty::Is(ty)) = (from, has.clone().or_i64(), ty) {
                if self.misses(&has, ty) || self.other_sum(&has, ty) {
                    let types = &mut self.variants.types;
                    types.entry(from).or_insert_with(|| ty.clone());
                }
            }
        }
    }

    /// The value `node` of type `ty` stands at a place of type `want`.
    pub(super) fn meet(&mut self, node: &Node, ty: &Ty, want: &TypeAnn) {
        let known = *ty != Ty::No;
        if self.shared().is_none() {
            return;
        }
        let ty = match ty.clone().or_i64() {
            Ty::Is(ty) => ty,
            // The result of a builtin function has no written type.
            Ty::No if matches!(node, Node::Lit(Literal::Ident(_), _)) => Ty::Lit.ann(),
            _ => return,
        };
        let unit = match node {
            Node::Call { callee, args, .. } if !args.is_empty() => {
                self.is_other(&ty) && self.shared_variant(callee, want).is_some()
            }
            _ => false,
        };
        if !unit && !self.misses(&ty, want) {
            return;
        }
        if let Node::Lit(Literal::Ident(name), _) = node {
            if let Some(from) = self
                .bound(name)
                .and_then(|bound| bound.from)
                .filter(|from| self.variants.of(*from).is_none())
            {
                self.variants.types.insert(from, want.clone());
                return;
            }
        }
        if known {
            self.variants.refused.get_or_insert(node.span());
        }
    }
}
