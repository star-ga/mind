// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Facts of the checked file that decide whether a value may hold a pointer.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::{Node, TypeAnn};
use crate::type_checker::nerve_walk::for_each_child;
use crate::types::value::PRIM_SCALAR_NAMES;

#[derive(Default)]
pub(super) struct FileFacts {
    /// `false` outside an installed scope: every unknown then counts as a pointer.
    pub(super) known: bool,
    /// Field names whose declared type is not a primitive scalar, in any struct.
    pub(super) pointer_fields: BTreeSet<String>,
    /// `E::V`, `E.V` and `V` of each enum that has a payload variant (boxed).
    pub(super) boxed_variants: BTreeSet<String>,
    /// For each name of `boxed_variants` the places of its payload that are a primitive scalar in
    /// every enum with such a variant.
    pub(super) scalar_payloads: BTreeMap<String, Vec<bool>>,
    /// Functions whose declared return type is not a primitive scalar.
    pub(super) pointer_fns: BTreeSet<String>,
    /// Method names `x.m()` may run one of `pointer_fns` by (`m`, or `<type>_m`).
    pub(super) pointer_methods: BTreeSet<String>,
    /// Functions whose declared return type is a primitive scalar.
    pub(super) scalar_fns: BTreeSet<String>,
}

thread_local! {
    static FACTS: RefCell<Option<Rc<FileFacts>>> = const { RefCell::new(None) };
}

/// The facts of the file under check, or empty unknown facts outside a scope.
pub(super) fn current() -> Rc<FileFacts> {
    FACTS.with(|c| c.borrow().clone()).unwrap_or_default()
}

/// Keeps the facts of one checked file visible and restores the outer ones on drop.
pub(crate) struct FactsScope(Option<Rc<FileFacts>>);

impl FactsScope {
    pub(crate) fn install(items: &[Node]) -> Self {
        let mut facts = FileFacts {
            known: true,
            ..FileFacts::default()
        };
        items.iter().for_each(|i| collect_facts(i, &mut facts));
        Self(FACTS.with(|c| c.borrow_mut().replace(Rc::new(facts))))
    }
}

impl Drop for FactsScope {
    fn drop(&mut self) {
        FACTS.with(|c| *c.borrow_mut() = self.0.take());
    }
}

fn is_scalar_ann(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool
        | TypeAnn::ScalarU32 => true,
        TypeAnn::Named(n) => PRIM_SCALAR_NAMES.split(' ').any(|p| p == n),
        _ => false,
    }
}

fn collect_facts(node: &Node, facts: &mut FileFacts) {
    match node {
        Node::StructDef { fields, .. } => {
            let ptr = fields.iter().filter(|f| !is_scalar_ann(&f.ty));
            facts.pointer_fields.extend(ptr.map(|f| f.name.clone()));
        }
        Node::EnumDef { name, variants, .. } if variants.iter().any(|v| !v.payload.is_empty()) => {
            for v in variants {
                let paths = [format!("{name}::{}", v.name), format!("{name}.{}", v.name)];
                let scalar: Vec<bool> = v.payload.iter().map(is_scalar_ann).collect();
                for key in paths.into_iter().chain([v.name.clone()]) {
                    let places = facts.scalar_payloads.entry(key.clone());
                    let places = places.or_insert_with(|| scalar.clone());
                    places.truncate(scalar.len());
                    for (place, scalar) in places.iter_mut().zip(&scalar) {
                        *place = *place && *scalar;
                    }
                    facts.boxed_variants.insert(key);
                }
            }
        }
        Node::FnDef(fd, _) if fd.ret_type.as_ref().is_some_and(|t| !is_scalar_ann(t)) => {
            let name = &fd.name;
            facts.pointer_fns.insert(name.clone());
            // `x.m()` runs `m` (an impl method) or `<type>_m`: each `_` tail may be `m`.
            let tails = name
                .match_indices('_')
                .map(|(i, _)| name[i + 1..].to_string());
            facts.pointer_methods.extend(tails);
            facts.pointer_methods.insert(name.clone());
        }
        Node::FnDef(fd, _) if fd.ret_type.is_some() => {
            facts.scalar_fns.insert(fd.name.clone());
        }
        _ => {}
    }
    for_each_child(node, &mut |c| collect_facts(c, facts));
}

/// A call (`f(..)`) or method (`T.new()`, `x.f_new()`) that hands out a new allocation.
pub(super) fn is_alloc(callee: &str) -> bool {
    callee == "__mind_alloc"
        || callee == "__mind_alloc_checked"
        || callee == "new"
        || callee.ends_with("_new")
}

/// `true` when `value` is memory made right here, so a binding of it names nothing outside.
pub(super) fn fresh(value: &Node) -> bool {
    match value {
        Node::StructLit { .. }
        | Node::Tuple { .. }
        | Node::ArrayLit { .. }
        | Node::SetLit { .. }
        | Node::MapLit { .. } => true,
        Node::Call { callee, .. } | Node::MethodCall { method: callee, .. } => is_alloc(callee),
        Node::Paren(inner, _) => fresh(inner),
        _ => false,
    }
}
