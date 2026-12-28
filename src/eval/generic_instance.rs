// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The instance of a generic function at one call: the type of each type parameter at the
//! arguments, and the function with that type written everywhere, its body included.
//!
//! The lowering and the gate of the unresolved generic calls (`abi_gate`) read the same rules
//! here, so they decide alike.

use std::collections::{BTreeMap, HashMap};

use super::{generic_scope::records, mangle_suffix};
#[cfg(feature = "std-surface")]
use crate::ast::Span;
use crate::ast::{FnDefData, Literal, Node, TypeAnn};

/// The type of each bound type parameter, in the order of the declaration.
pub(crate) type Bound = Vec<(String, TypeAnn)>;

/// The refusal of an instance whose body calls a generic function that has none.
pub(super) const UNMADE: &str = "call of a generic function at these types of its arguments";

/// The type parameters of `fd` at the arguments of one call, or `None` when the arguments do
/// not give each one a single type that `fd` takes there (`records::takes`). A plain integer
/// gives the type only when no other argument does.
pub(crate) fn bind(
    fd: &FnDefData,
    args: &[Node],
    type_of: impl Fn(&Node) -> Option<TypeAnn>,
) -> Option<Bound> {
    if fd.type_params.is_empty() || args.len() != fd.params.len() {
        return None;
    }
    let mut found: HashMap<&String, TypeAnn> = HashMap::new();
    let mut plain = Vec::new();
    let mut compound = Vec::new();
    for (param, arg) in fd.params.iter().zip(args) {
        let (written, parts, literal) = match (&param.ty, arg) {
            (TypeAnn::Array { element, length }, Node::ArrayLit { elements, .. })
                if elements.len() == *length as usize =>
            {
                (element.as_ref(), elements.as_slice(), true)
            }
            (ty, _) => (ty, std::slice::from_ref(arg), false),
        };
        let TypeAnn::Named(name) = written else {
            compound.push((&param.ty, arg));
            continue;
        };
        if !fd.type_params.contains(name) {
            continue;
        }
        for part in parts {
            if let Node::Lit(Literal::Int(value), _) = part {
                plain.push((name, *value));
                continue;
            }
            let ty = type_of(part).filter(|ty| records::takes(fd, name, ty))?;
            // A fixed array literal is built for integer elements only.
            if literal && !is_integer(&ty) {
                return None;
            }
            if *found.entry(name).or_insert_with(|| ty.clone()) != ty {
                return None;
            }
        }
    }
    // The part of a list, a map, a tuple or an `Option` has the type of its declaration. A plain
    // integer beside it has that type too; without a known one the body could read it wrongly.
    let mut held = Vec::new();
    for (ty, arg) in compound {
        if !generic_parts::read(ty, arg, &fd.type_params, &type_of, &mut held) {
            return None;
        }
    }
    for (name, _) in &plain {
        if let Some((_, ty)) = held.iter().find(|(of, _)| of == name) {
            found.entry(name).or_insert_with(|| ty.clone());
        }
    }
    for (name, value) in plain {
        match found.get(name) {
            None => {
                found.insert(name, TypeAnn::ScalarI64);
            }
            // A number up to 127 fits each integer type.
            Some(TypeAnn::ScalarI64) => {}
            Some(ty) if (0..=127).contains(&value) && is_integer(ty) => {}
            Some(_) => return None,
        }
    }
    if held
        .iter()
        .any(|(name, ty)| found.get(name).is_some_and(|of| of != ty))
    {
        return None;
    }
    if found.is_empty() {
        // No parameter is written `T`: one argument gives the first type parameter.
        let [arg] = args else {
            return None;
        };
        let ty = type_of(arg).filter(|ty| mangle_suffix(ty).is_some())?;
        found.insert(&fd.type_params[0], ty);
    }
    // The part of a list or a map has its type in the body too. A signed word needs no name there.
    if held.iter().any(|(_, ty)| *ty != TypeAnn::ScalarI64) {
        for (name, ty) in held {
            found.entry(name).or_insert(ty);
        }
    }
    // A parameter of a parameter's type needs a type; one that stands only in the body stays
    // a name there, as release 0.10.6 took it.
    let unbound = |tp: &String| {
        !found.contains_key(tp)
            && fd
                .params
                .iter()
                .any(|p| super::type_ann_mentions(&p.ty, tp))
    };
    if fd.type_params.iter().any(unbound) {
        return None;
    }
    let ordered = fd.type_params.iter();
    Some(
        ordered
            .filter_map(|tp| Some((tp.clone(), found.get(tp)?.clone())))
            .collect(),
    )
}

#[path = "generic_parts.rs"]
mod generic_parts;

fn is_integer(ty: &TypeAnn) -> bool {
    !matches!(
        mangle_suffix(ty),
        None | Some("f32") | Some("f64") | Some("bool")
    )
}

/// The symbol of the instance of `name` at `bound`.
pub(crate) fn symbol(name: &str, bound: &Bound) -> String {
    let parts = bound.iter().filter_map(|(_, ty)| records::suffix(ty));
    parts.fold(name.to_string(), |name, part| format!("{name}${part}"))
}

/// The concrete function `name`: `template` with each bound type parameter replaced.
pub(crate) fn instantiate(template: &Node, name: &str, bound: &Bound) -> Option<Node> {
    let Node::FnDef(fd, span) = template else {
        return None;
    };
    let mut data = fd.as_ref().clone();
    data.name = name.to_string();
    data.type_params = Vec::new();
    let mut item = Node::FnDef(Box::new(data), *span);
    let at = |ty: &TypeAnn| {
        let given = |name: &str| bound.iter().find(|(tp, _)| tp == name);
        substitute(ty, &|name| given(name).map(|(_, to)| to.clone()))
    };
    retype(&mut item, &at);
    Some(item)
}

/// Replace each type `ty` that the function `item` writes by `at(ty)`.
pub(crate) fn retype(item: &mut Node, at: &dyn Fn(&TypeAnn) -> TypeAnn) {
    #[cfg(feature = "std-surface")]
    crate::eval::type_names::each_type(item, at);
    // Without the std surface only the signature is rewritten: a body that names a type
    // parameter is refused by the caller.
    #[cfg(not(feature = "std-surface"))]
    if let Node::FnDef(data, _) = item {
        data.params.iter_mut().for_each(|p| p.ty = at(&p.ty));
        data.ret_type.iter_mut().for_each(|ty| *ty = at(ty));
    }
}

/// `ty` with each name that `of` knows replaced, in every part of it.
pub(crate) fn substitute(ty: &TypeAnn, of: &dyn Fn(&str) -> Option<TypeAnn>) -> TypeAnn {
    let mut out = ty.clone();
    match &mut out {
        TypeAnn::Named(name) => {
            if let Some(found) = of(name) {
                out = found;
            }
        }
        TypeAnn::Array { element: part, .. }
        | TypeAnn::Slice { element: part, .. }
        | TypeAnn::Ref { target: part, .. } => **part = substitute(part, of),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts
                .iter_mut()
                .for_each(|part| *part = substitute(part, of));
        }
        _ => {}
    }
    out
}

/// Is `callee` a generic function of the module that is lowered?
#[cfg(feature = "std-surface")]
pub(super) fn is_generic(callee: &str) -> bool {
    super::MONO.with(|cell| cell.borrow().templates.contains_key(callee))
}

/// The instance that a call of the own generic function `callee` runs, without its name.
#[cfg(feature = "std-surface")]
fn called(callee: &str, args: &[Node]) -> Option<FnDefData> {
    super::MONO.with(|cell| {
        let ctx = cell.borrow();
        let template = ctx.templates.get(callee)?;
        let Node::FnDef(fd, _) = template else {
            return None;
        };
        let bound = super::FN_RETURNS.with(|returns| {
            let returns = returns.borrow();
            bind(fd, args, |arg| {
                super::generic_scope::arg_type(arg, &returns)
            })
        })?;
        match instantiate(template, "", &bound)? {
            Node::FnDef(made, _) => Some(*made),
            _ => None,
        }
    })
}

/// The declared parameters of the callee; of a generic one that takes an array literal, at
/// the types of its arguments.
#[cfg(feature = "std-surface")]
pub(super) fn call_params(callee: &str, args: &[Node]) -> Vec<TypeAnn> {
    let literal = |arg: &Node| matches!(arg, Node::ArrayLit { .. });
    let made = if is_generic(callee) && args.iter().any(literal) {
        called(callee, args)
    } else {
        None
    };
    match made {
        Some(made) => made.params.into_iter().map(|p| p.ty).collect(),
        None => crate::eval::callees::params_of(callee),
    }
}

/// The result of the call at `span`; of a generic callee, at the types of its arguments.
#[cfg(feature = "std-surface")]
pub(super) fn call_result(callee: &str, args: &[Node], span: Span) -> Option<TypeAnn> {
    let found = crate::eval::callees::signature(callee, span)?;
    if found.type_params.is_empty() {
        return found.ret;
    }
    called(callee, args)?.ret_type
}

pub(crate) fn declares_generic(items: &[Node]) -> bool {
    items.iter().any(|item| match item {
        Node::FnDef(fd, _) => !fd.type_params.is_empty(),
        Node::Block { stmts, .. } => declares_generic(stmts),
        _ => false,
    })
}

/// The generic functions of the module and of its `module` blocks, by name. A name that two
/// declarations have is taken only from the top level.
pub(crate) fn templates(items: &[Node]) -> BTreeMap<&str, &Node> {
    if !declares_generic(items) {
        return BTreeMap::new();
    }
    let mut all = Vec::new();
    collect(items, true, &mut all);
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for (name, ..) in &all {
        *count.entry(name).or_default() += 1;
    }
    all.into_iter()
        .filter(|(name, _, generic, top)| *generic && (*top || count[name] == 1))
        .map(|(name, item, ..)| (name, item))
        .collect()
}

fn collect<'a>(items: &'a [Node], top: bool, out: &mut Vec<(&'a str, &'a Node, bool, bool)>) {
    for item in items {
        match item {
            Node::FnDef(fd, _) => out.push((&fd.name, item, !fd.type_params.is_empty(), top)),
            Node::Block { stmts, .. } => collect(stmts, false, out),
            _ => {}
        }
    }
}

/// What a call of each function gives, for the types of the arguments around it: its written
/// type; of a generic function a scalar or a record, or `$N` for the type of its argument `N`.
pub(crate) fn returns(items: &[Node]) -> HashMap<String, TypeAnn> {
    let mut found = HashMap::new();
    let concrete = |ty: &TypeAnn| Some(ty.clone()).filter(records::concrete);
    for item in items {
        if let Node::FnDef(fd, _) = item {
            let ret = fd.ret_type.as_ref().filter(|_| fd.type_params.is_empty());
            if let Some(ret) = ret {
                found.insert(fd.name.clone(), ret.clone());
            }
        }
    }
    for (name, item) in templates(items) {
        let Node::FnDef(fd, _) = item else {
            continue;
        };
        let ret = match &fd.ret_type {
            Some(TypeAnn::Named(tp)) if fd.type_params.contains(tp) => {
                let written = |p: &crate::ast::Param| matches!(&p.ty, TypeAnn::Named(n) if n == tp);
                let at = fd.params.iter().position(written);
                at.map(|at| TypeAnn::Named(format!("${at}")))
            }
            ret => ret.as_ref().and_then(concrete),
        };
        if let Some(ret) = ret {
            found.entry(name.to_string()).or_insert(ret);
        }
    }
    found
}

/// The argument whose type a call gives, when `ret` is a `$N` of [`returns`].
pub(crate) fn result_argument(ret: &TypeAnn) -> Option<usize> {
    match ret {
        TypeAnn::Named(name) => name.strip_prefix('$')?.parse().ok(),
        _ => None,
    }
}
