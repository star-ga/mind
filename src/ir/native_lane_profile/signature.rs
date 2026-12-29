// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The lane signature of a function, and the gate of the `extern "C"` blocks in front of the
//! source walk (`admit.rs`).

use super::admit::source_facts;
use super::names;
use super::records::{NO_RECORDS, Records};
use super::types::{Check, Functions, Signature, Ty, reject};
use crate::ast::{self, Node, TypeAnn};

/// `#[protection]` with no arguments is a plane marker (main.mind attr_is_known_inert, all
/// ten bytes); `#[raw_memory]` is the raw_memory capability mark, judged by the native compiler (main.mind
/// rawmem_run_mark, E2502). Every other attribute stays `lane.source.function_contract`.
fn codegen_inert_attr(a: &ast::Attribute) -> bool {
    (a.name == "protection" && a.args.is_empty()) || a.name == "raw_memory"
}

/// The lane signature of one function definition, user or reached seed.
pub(super) fn signature(fd: &ast::FnDefData, records: &Records) -> Check<Signature> {
    if fd.name.starts_with("__mind_")
        || !fd.type_params.is_empty()
        || fd.reap_threshold.is_some()
        || !fd.attrs.iter().all(codegen_inert_attr)
    {
        return reject("lane.source.function_contract");
    }
    // The compiler exits an entry of type `unit` with the last value it computed, and one with a
    // record gives an address to the process.
    let is_record = |name: &str| records.named(name).is_some();
    if fd.name == "main"
        && matches!(&fd.ret_type, Some(TypeAnn::Named(n)) if n == "unit" || is_record(n))
    {
        return reject("lane.type.named");
    }
    let sum = |ty: &TypeAnn| super::sums::named(ty, records).is_some();
    if fd.name == "main" && fd.ret_type.as_ref().is_some_and(sum) {
        return reject("lane.type.generic");
    }
    Ok(Signature {
        params: fd
            .params
            .iter()
            .map(|p| match &p.ty {
                // It keeps its type, as a binding of a narrow number does.
                TypeAnn::ScalarI32 => Ok(Ty::I32),
                ty => names::scalar_named(ty, records),
            })
            .collect::<Check<_>>()?,
        result: fd
            .ret_type
            .as_ref()
            .map(|ty| names::scalar_named(ty, records))
            .transpose()?
            .unwrap_or(Ty::Unit),
    })
}

/// The last statement of a function with no result is a call, a method call, or an `if` whose
/// branches end so: it runs, and its value is dropped (`check_ir`). A bare value (`{ 5 }`) stays a
/// type mismatch, and the entry gives its value to the process.
pub(super) fn drops_last(fd: &ast::FnDefData) -> bool {
    fn runs(body: &[Node]) -> bool {
        body.last().is_none_or(|node| match node {
            Node::Call { .. } | Node::MethodCall { .. } => true,
            Node::If {
                then_branch,
                else_branch,
                ..
            } => runs(then_branch) && else_branch.as_ref().is_none_or(|b| runs(b)),
            _ => false,
        })
    }
    fd.name != "main" && runs(&fd.body)
}

/// Refuse a user `extern "C"` block unless the selected compiler carries the
/// `nbextc01` mark (`extern_fixed`): without it nothing can lower the call.
/// A `bind` clause is refused first, whatever the mark.
pub(super) fn extern_gate(source: &ast::Module, extern_fixed: bool) -> Check<()> {
    // Spec "Extern bindings": route A refuses each `bind` clause by name in
    // 0.10.3, before any other extern rule; the seed never sees the clause.
    let bound =
        |n: &Node| matches!(n, Node::ExternBlock { binding, .. } if *binding != Default::default());
    if source.items.iter().any(bound) {
        return reject("lane.extern.bind_clause");
    }
    let has_extern = source
        .items
        .iter()
        .any(|n| matches!(n, Node::ExternBlock { fns, .. } if !fns.is_empty()));
    if has_extern && !extern_fixed {
        return reject("lane.extern.compiler_unmarked");
    }
    Ok(())
}

/// Source-first entry used before lowering. Mandatory again in combined check.
/// `extern_fixed` is the selected compiler's `nbextc01` mark.
pub fn profile_lane_admits_source(source: &ast::Module, extern_fixed: bool) -> Check<()> {
    extern_gate(source, extern_fixed)?;
    source_facts(source, &Functions::new(), false, &NO_RECORDS).map(|_| ())
}
