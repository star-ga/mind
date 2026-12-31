// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The fact of a value of a declared type, and of the result of a call.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::ast::{Node, TypeAnn};

use super::super::elements::unseen::is_unseen;
use super::super::kinds::{Aside, By, Family, Num, SCALAR_NAMES};
use super::super::parts::is_unit;
use super::super::slots::is_record;
use super::{CLOSURE_RECORD, Decls, Env, Fact, Ret, generic, join};

/// The type names that take type arguments; no struct and no enum of a program declares one.
const GENERIC_NAMES: &[&str] = &["array", "set", "map", "Vec", "Map", "Option", "Result"];

/// The facts of the arguments of a call, which only a generic result needs.
pub(in super::super) type Args<'a> = dyn Fn() -> Vec<Fact> + 'a;

/// `ty` in the declaration of a function with the type parameters `names`: each one has a name here
/// that no type has, for a type parameter hides a type of its name.
pub(crate) fn opened(ty: &TypeAnn, names: &[String]) -> TypeAnn {
    let mut out = ty.clone();
    match &mut out {
        TypeAnn::Named(name) if names.contains(name) => *name = generic("", name),
        TypeAnn::Array { element: part, .. }
        | TypeAnn::Slice { element: part, .. }
        | TypeAnn::Ref { target: part, .. }
        | TypeAnn::RawPtr { pointee: part, .. } => **part = opened(part, names),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter_mut().for_each(|ty| *ty = opened(ty, names));
        }
        TypeAnn::FnPtr { params, ret } => {
            let ret = ret.iter_mut().map(|ty| &mut **ty);
            (params.iter_mut().chain(ret)).for_each(|ty| *ty = opened(ty, names));
        }
        _ => {}
    }
    out
}

fn has_unknown(fact: &Fact) -> bool {
    match fact {
        Fact::Unknown | Fact::Any => true,
        Fact::Elems(of, _) | Fact::Map(of, _) | Fact::Vec(of) | Fact::Pointer(of) => {
            has_unknown(of)
        }
        Fact::Sum(ok, err, _) => has_unknown(ok) || has_unknown(err),
        Fact::Tuple(parts, _) => parts.iter().any(has_unknown),
        _ => false,
    }
}

impl Fact {
    /// What a slot of this declared fact holds when some store does not fit it: each part that
    /// is a number or a string may be the other one, and a record stays a record.
    pub(in super::super) fn maybe(self) -> Fact {
        let part = |fact: Box<Fact>| Box::new(fact.maybe());
        match self {
            Fact::Elems(of, list) if *of != Fact::Never => Fact::Elems(part(of), list),
            // The lowering takes the declared type of a key too: it picks `map_get_str` by it.
            Fact::Map(of, key) => Fact::Map(part(of), key),
            Fact::Vec(of) => Fact::Vec(part(of)),
            Fact::Sum(ok, err, family) => Fact::Sum(part(ok), part(err), family),
            Fact::Tuple(parts, _) if parts.is_empty() => Fact::UNIT,
            Fact::Tuple(parts, by) => Fact::Tuple(parts.into_iter().map(Fact::maybe).collect(), by),
            Fact::Record(_)
            | Fact::Boxed(_)
            | Fact::Enum(..)
            | Fact::Pointer(_)
            | Fact::Enums
            | Fact::Mixed(_) => self,
            _ => Fact::MaybeStr,
        }
    }
}

impl Decls {
    pub(in super::super) fn resolve(&self, ty: &TypeAnn) -> TypeAnn {
        self.aliases.resolve_with_imports(ty)
    }

    /// The fact of a value of declared type `ty`.
    pub(in super::super) fn typed_fact(&self, ty: &TypeAnn) -> Fact {
        self.fact_with(ty, &|_| None)
    }

    /// [`Self::typed_fact`] in the scope `env`, which holds the type parameters of the function.
    pub(in super::super) fn fact_in(&self, ty: &TypeAnn, env: &Env) -> Fact {
        self.fact_with(ty, &|name| Some(env.get(&generic("", name))?.fact.clone()))
    }

    /// The fact of a value of `ty`, where `given` knows the type parameters.
    fn fact_with(&self, ty: &TypeAnn, given: &dyn Fn(&str) -> Option<Fact>) -> Fact {
        if let TypeAnn::Named(name) = ty {
            if let Some(fact) = given(name) {
                return fact;
            }
        }
        let part = |ty: &TypeAnn| self.fact_with(ty, given);
        let elems = |element: Fact| Fact::Elems(Box::new(element), Aside(false));
        let list = |element: Fact| Fact::Elems(Box::new(element), Aside(true));
        let number = |name: &'static str| Fact::number(Num::Is(name));
        match self.resolve(ty) {
            // `String` resolves to its owner-qualified name under `import std.string`.
            TypeAnn::Named(n) if self.names_string(&n) => Fact::STR,
            TypeAnn::Named(n) if n == "bytes" => list(Fact::Never),
            TypeAnn::Named(n) if n.starts_with("bytes[") => elems(Fact::Never),
            TypeAnn::Named(n) => {
                // A struct or an enum of the program with the name of a number type is that type.
                let scalar = SCALAR_NAMES.iter().find(|name| **name == n);
                let own = || self.enum_fact(&n).is_some() || self.knows_struct(&n);
                if let Some(&name) = scalar.filter(|_| !own()) {
                    return number(name);
                }
                self.enum_fact(&n).unwrap_or_else(|| {
                    if self.knows_struct(&n) || is_unseen(&n) {
                        self.note_bare_name(ty, &n);
                        Fact::Record(n)
                    } else {
                        // A type parameter, or a name that is refused at its declaration.
                        Fact::Any
                    }
                })
            }
            TypeAnn::Generic { name, args } => match (name.as_str(), args.as_slice()) {
                ("array" | "set", [element]) => list(part(element)),
                ("map", [key, value]) => {
                    Fact::Map(Box::new(part(value)), Aside(Box::new(part(key))))
                }
                ("Option", [value]) => Fact::sum(part(value), Fact::Never, Family::Option),
                ("Result", [value, error]) => Fact::sum(part(value), part(error), Family::Result),
                ("Vec", [element]) => Fact::Vec(Box::new(part(element))),
                ("Vec" | "Map", _) => Fact::Record(name),
                ("Option" | "Result", _) => Fact::sum(Fact::Unknown, Fact::Unknown, Family::Open),
                _ => match self.fact_with(&TypeAnn::Named(name), given) {
                    fact @ (Fact::Record(_) | Fact::Boxed(_)) => fact,
                    _ => Fact::Unknown,
                },
            },
            TypeAnn::Array { element, .. } => elems(part(&element)),
            TypeAnn::Slice { element, .. } => list(part(&element)),
            TypeAnn::Ref { target, .. } => part(&target).marked(By::Reference),
            TypeAnn::Tuple { elements } => Fact::tuple(elements.iter().map(part)),
            TypeAnn::Tensor { .. } | TypeAnn::DiffTensor { .. } | TypeAnn::SparseTensor { .. } => {
                elems(Fact::Never)
            }
            TypeAnn::ScalarI32 => number("i32"),
            TypeAnn::ScalarI64 => number("i64"),
            TypeAnn::ScalarF32 => number("f32"),
            TypeAnn::ScalarF64 => number("f64"),
            TypeAnn::ScalarBool => number("bool"),
            TypeAnn::ScalarU32 => number("u32"),
            TypeAnn::RawPtr { .. } => Fact::Pointer(Box::new(Fact::Never)),
            TypeAnn::FnPtr { ret, .. } => {
                Fact::Pointer(Box::new(ret.map_or(Fact::UNIT, |ty| part(&ty))))
            }
        }
    }

    /// Add to `out` each name in `ty` that no declaration here or in an import gives a type.
    pub(in super::super) fn unknown_names(&self, ty: &TypeAnn, out: &mut Vec<String>) {
        match ty {
            TypeAnn::Named(name) if self.is_unknown_name(name) => out.push(name.clone()),
            TypeAnn::Ref { target: part, .. }
            | TypeAnn::Array { element: part, .. }
            | TypeAnn::Slice { element: part, .. } => self.unknown_names(part, out),
            TypeAnn::Generic { name, args } => {
                if !GENERIC_NAMES.contains(&name.as_str()) && self.is_unknown_name(name) {
                    out.push(name.clone());
                }
                args.iter().for_each(|part| self.unknown_names(part, out));
            }
            TypeAnn::Tuple { elements } => {
                (elements.iter()).for_each(|part| self.unknown_names(part, out));
            }
            _ => {}
        }
    }

    /// A number type of a tensor, a name with a module path, and a name that two structs have, are
    /// refused elsewhere. Each program sees `Vec` and `Map`, also where no module of std is read.
    fn is_unknown_name(&self, name: &str) -> bool {
        let known = matches!(name, "Self" | "unit" | "Vec" | "Map")
            || name.starts_with("bytes")
            || name.contains('.')
            || self.structs.contains_key(name)
            || name.parse::<crate::types::DType>().is_ok();
        let unknown = |fact: Fact| match fact {
            Fact::Record(of) => is_unseen(&of),
            fact => fact == Fact::Any,
        };
        !known && unknown(self.typed_fact(&TypeAnn::Named(name.to_string())))
    }

    /// The fact of the written type of that field, whatever is stored there: a store is judged by
    /// the type, also after a value of a not yet known type parameter went into the field. The
    /// record of a closure writes no type of its own.
    pub(in super::super) fn written_field_fact(&self, owner: &str, field: &str) -> Option<Fact> {
        if owner.starts_with(CLOSURE_RECORD) {
            return self.declared_field_fact(owner, field);
        }
        Some(self.typed_fact(&self.field_ty(owner, field)?))
    }

    /// The fact of the result of `callee`, which declares `ret`.
    pub(in super::super) fn ret_fact(&self, ret: &Ret, callee: &str) -> Fact {
        match ret {
            Ret::Unit => Fact::UNIT,
            Ret::Ty(ty) => self.typed_fact(ty),
            Ret::Generic(_) => Fact::Unknown,
            // No walk has reached a `return` yet: the next one reads what this one learns.
            Ret::Undeclared => self.result_learned(callee).unwrap_or(Fact::Never),
            Ret::Invisible if self.project_fn(callee).is_some() => {
                self.result_learned(callee).unwrap_or(Fact::Never)
            }
            Ret::Invisible => Fact::Unknown,
            Ret::Stored(ret) => self.ret_fact(ret, callee).maybe(),
        }
    }

    fn result_learned(&self, callee: &str) -> Option<Fact> {
        let key = result_key(&self.keyed(callee));
        let fact = self.contradicted.learned.get(&key)?.clone();
        let partly = fact.by() == By::Path;
        Some(fact.marked(if partly { By::Partial } else { By::Learned }))
    }

    /// The fact of the result of `callee` for arguments with the facts `args`: a type parameter
    /// in the result is what the arguments give it.
    pub(in super::super) fn result_at(&self, ret: &Ret, callee: &str, args: &Args) -> Fact {
        let ty = match ret {
            Ret::Ty(ty) => ty.clone(),
            Ret::Generic(name) => TypeAnn::Named(name.clone()),
            _ => return self.ret_fact(ret, callee),
        };
        let declared = self.typed_fact(&ty);
        if !has_unknown(&declared) {
            return declared;
        }
        let given = self.given(callee, &args());
        if matches!(ret, Ret::Generic(name) if !given.contains_key(name)) {
            return Fact::Unknown;
        }
        self.fact_with(&ty, &|name| given.get(name).cloned())
    }

    /// Each type parameter of `callee` -> the fact that the arguments give it.
    pub(in super::super) fn given(&self, callee: &str, args: &[Fact]) -> BTreeMap<String, Fact> {
        let tail = super::super::written_numbers::tail(callee);
        let types = match self.params.get(callee) {
            Some(own) => own.as_ref().map(Cow::Borrowed),
            None => (self
                .project_fns
                .get(tail)
                .and_then(Option::as_ref)
                .map(Cow::Borrowed))
            .or_else(|| self.opaque_types(callee).map(Cow::Owned)),
        };
        let mut given = BTreeMap::new();
        for (ty, fact) in types.iter().flat_map(|types| types.iter()).zip(args) {
            self.match_type(ty, fact, &mut given);
        }
        given
    }

    fn match_type(&self, ty: &TypeAnn, fact: &Fact, given: &mut BTreeMap<String, Fact>) {
        match (ty, fact) {
            (TypeAnn::Named(name), _) => {
                // A name of no type is a type parameter.
                if self.typed_fact(ty) == Fact::Any {
                    let before = given.remove(name).unwrap_or(Fact::Never);
                    given.insert(name.clone(), join(before, fact.clone()));
                }
            }
            (TypeAnn::Ref { target, .. }, _) => self.match_type(target, fact, given),
            (
                TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. },
                Fact::Elems(of, _) | Fact::Vec(of),
            ) => self.match_type(element, of, given),
            (TypeAnn::Tuple { elements }, Fact::Tuple(parts, _)) => {
                for (ty, part) in elements.iter().zip(parts) {
                    self.match_type(ty, part, given);
                }
            }
            (
                TypeAnn::Generic { args, .. },
                Fact::Elems(of, _) | Fact::Vec(of) | Fact::Map(of, _),
            ) => {
                if let Some(last) = args.last() {
                    self.match_type(last, of, given);
                }
            }
            (TypeAnn::Generic { args, .. }, Fact::Sum(ok, err, _)) => {
                for (ty, part) in args.iter().zip([ok, err]) {
                    self.match_type(ty, part, given);
                }
            }
            _ => {}
        }
    }

    /// What these arguments give each type parameter of `callee`, by its key in
    /// [`super::super::slots::Contradicted::learned`]: a record or unit, an enum under the key of
    /// [`enums`], and any other value under the key of [`others`].
    pub(in super::super) fn parameters_given(
        &self,
        callee: &str,
        args: &[Fact],
    ) -> Vec<(String, Fact)> {
        let counts = |fact: &Fact| is_record(fact) || matches!(fact, Fact::Enum(..));
        let own = self.params.contains_key(callee) || self.project_fn(callee).is_some();
        if !own && !args.iter().any(counts) {
            return Vec::new();
        }
        let given = self.given(callee, args).into_iter();
        let given = given.filter(|(_, fact)| *fact != Fact::Never);
        given
            .map(|(parameter, fact)| {
                let key = format!("{}{parameter}", self.keyed(callee));
                match fact {
                    fact if is_record(&fact) || is_unit(&fact) => (key, fact),
                    Fact::Enum(..) => (enums(&key), fact),
                    Fact::NotStr(_) => (others(&key), Fact::NUMBER),
                    _ => (others(&key), Fact::Any),
                }
            })
            .collect()
    }
}

/// The key of the enums without values that calls give the type parameter `key`.
pub(super) fn enums(key: &str) -> String {
    format!("{key}!")
}

/// The key of the values without a record or an enum that calls give the type parameter `key`.
pub(in super::super) fn others(key: &str) -> String {
    format!("{key}?")
}

/// The key of what a function without a declared result returns, in
/// [`super::super::slots::Contradicted::learned`].
pub(in super::super) fn result_key(name: &str) -> String {
    format!("{name}()")
}

/// Whether the last statement of a function body is an expression: the
/// function returns its value.
pub(in super::super) fn tail_value(body: &[Node]) -> bool {
    !matches!(
        body.last(),
        None | Some(
            Node::Let { .. }
                | Node::LetTuple { .. }
                | Node::Assign { .. }
                | Node::IndexAssign { .. }
                | Node::FieldAssign { .. }
                | Node::For { .. }
                | Node::ForEach { .. }
                | Node::While { .. }
                | Node::Print { .. }
                | Node::Assert { .. }
                | Node::Return { .. }
                | Node::Break { .. }
                | Node::Continue { .. }
        )
    )
}

/// Whether `body` returns a value: a `return <value>` outside nested
/// declarations, or a tail expression.
pub(super) fn returns_value(body: &[Node]) -> bool {
    if tail_value(body) {
        return true;
    }
    let mut pending: Vec<&Node> = body.iter().collect();
    while let Some(node) = pending.pop() {
        match node {
            Node::Return { value: Some(_), .. } => return true,
            Node::FnDef(..) | Node::Closure(..) => {}
            _ => pending.extend(crate::eval::closures::node_children_ref(node)),
        }
    }
    false
}
