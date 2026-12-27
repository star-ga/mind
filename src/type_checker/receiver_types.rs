// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The struct type of the receiver of a method call and of a field access, by its span.

use super::nerve_walk;
use super::{
    ARG_CLASS_MISMATCH_CODE, ClassCtx, Pretty, class_noun, confident_scalar_class, diag_from_span,
    intra_lookup_fn, scalar_class_of_ann,
};
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::callees::Callees;
use std::collections::BTreeSet;

// #233 follow-up — receiver-type side-table for the RFC 0011 method-call
// argument-class check (`walk_expr_class_checks`' `MethodCall` arm). Keyed on
// each `receiver.method(args)` node's OWN span → the receiver's struct type, and
// built by the SAME `struct_resolver::build_field_access_types` map lowering
// uses to resolve a UFCS method to its `{type}_{method}` free fn. Installed for
// the duration of a `check_module_types_in_file` call; nesting-safe (a
// sub-module check swaps in its own map and restores the parent on drop, and the
// two maps are keyed on disjoint spans). `None` for a struct-less module. The module
// needs `std-surface`, as `struct_resolver` does.
thread_local! {
    static METHOD_RECV_TYPES: std::cell::RefCell<Option<Installed>> =
        const { std::cell::RefCell::new(None) };
}

/// The receivers of a module, the types that it declares itself and the methods of its `impl`s.
struct Installed {
    receivers: crate::eval::struct_resolver::FieldAccessTypes,
    own: BTreeSet<String>,
    impls: BTreeSet<String>,
}

/// The names of the structs and enums that the module declares.
pub(super) fn declared_types(module: &Module) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            if let Node::StructDef { name, .. } | Node::EnumDef { name, .. } = node {
                found.insert(name.clone());
            }
        });
    }
    found
}

/// Struct type of a method-call receiver at the call's own span, or `None` when
/// the receiver is not a struct-typed value (a static `Type.m()` call, an
/// unresolved receiver, or a struct-less module — none of which get a map
/// entry). Mirrors lowering's `receiver_types` lookup so the class check
/// resolves the SAME `{type}_{method}` callee lowering will.
pub(super) fn method_receiver_type(span: crate::ast::Span) -> Option<String> {
    METHOD_RECV_TYPES.with(|cell| {
        let installed = cell.borrow();
        installed
            .as_ref()
            .and_then(|i| i.receivers.get(&span).cloned())
    })
}

pub(super) struct MethodRecvGuard {
    prev: Option<Installed>,
}

impl MethodRecvGuard {
    pub(super) fn install(module: &Module) -> Self {
        let installed = Installed {
            receivers: crate::eval::struct_resolver::build_field_access_types(module),
            own: declared_types(module),
            impls: crate::eval::callees::impls_for_std(module),
        };
        let prev = METHOD_RECV_TYPES.with(|cell| cell.borrow_mut().replace(installed));
        MethodRecvGuard { prev }
    }
}

impl Drop for MethodRecvGuard {
    fn drop(&mut self) {
        METHOD_RECV_TYPES.with(|cell| *cell.borrow_mut() = self.prev.take());
    }
}

/// A type of the module keeps its methods, and so does an `impl` of the module for one of std.
fn keeps_its_methods(name: &str, mangled: &str) -> bool {
    METHOD_RECV_TYPES.with(|cell| {
        let installed = cell.borrow();
        let own = |i: &Installed| i.own.contains(name) || i.impls.contains(mangled);
        installed.as_ref().is_some_and(own)
    })
}

/// Does `method` of a value of the type `of` mean the function of std, where this file has a
/// function `mangled` of that name too?
pub(super) fn std_beside_own(of: &str, method: &str, mangled: &str) -> bool {
    let own = |name: &str| keeps_its_methods(name, mangled);
    intra_lookup_fn(mangled).is_some() && Callees::std_params_of(of, method, own).is_some()
}

/// The int or float class of the arguments of `receiver.method(args)` against
/// `{type}_{method}` (RFC 0011); `receiver_records` judges the first parameter.
pub(super) fn check_method_call(
    span: crate::ast::Span,
    method: &str,
    args: &[Node],
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Some(of) = method_receiver_type(span) else {
        return;
    };
    let mangled = format!("{}_{}", of.to_lowercase(), method);
    let Some(sig) = intra_lookup_fn(&mangled) else {
        return;
    };
    let own = |name: &str| keeps_its_methods(name, &mangled);
    // A method of a value of std means the function of std: its parameters judge the arguments.
    let params: Vec<Option<TypeAnn>> = match Callees::std_params_of(&of, method, own) {
        Some(Some(std)) => std,
        Some(None) => return,
        None => sig.param_types.into_iter().map(Some).collect(),
    };
    if params.len() != args.len() + 1 {
        return;
    }
    for (param, arg) in params.iter().skip(1).zip(args.iter()) {
        let declared = param.as_ref().and_then(scalar_class_of_ann);
        if let (Some(pc), Some(ac)) = (declared, confident_scalar_class(arg, ctx)) {
            if super::struct_bindings::clash(pc, ac, arg, src) {
                errs.push(diag_from_span(
                    src,
                    file,
                    format!(
                        "no implicit int↔float conversion (RFC 0011): argument is {} but the parameter is declared {} — write the value in the parameter's class or use an explicit `as` cast",
                        class_noun(ac),
                        class_noun(pc),
                    ),
                    arg.span(),
                    ARG_CLASS_MISMATCH_CODE,
                ));
            }
        }
    }
}
