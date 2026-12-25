// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! What a function body calls and declares, and how an outside callee is judged.

use crate::ast::{Literal, Module, Node, Span as AstSpan, TypeAnn};
#[cfg(feature = "std-surface")]
pub(super) use crate::eval::callees::Callees;
#[cfg(feature = "std-surface")]
pub(super) use crate::type_checker::call_arity::of_impl;
use crate::type_checker::nerve_walk::for_each_child;
#[cfg(not(feature = "std-surface"))]
pub(super) use without_std_surface::{Callees, of_impl};

/// Without `std-surface` no receiver has a known record, so no call reaches these.
#[cfg(not(feature = "std-surface"))]
mod without_std_surface {
    use crate::ast::Module;
    use crate::eval::type_aliases::LocalTypeAliases;

    pub(in crate::type_checker::determinism) struct Callees;

    impl Callees {
        pub(in crate::type_checker::determinism) fn of_module(
            _: &Module,
            _: &LocalTypeAliases,
        ) -> Self {
            Self
        }

        pub(super) fn std_beside_own(&self, _: &str, _: &str) -> Option<String> {
            None
        }

        pub(super) fn method_over_field(&self, owner: &str, method: &str) -> Option<String> {
            Some(format!("{}_{method}", owner.to_lowercase()))
        }
    }

    pub(in crate::type_checker::determinism) fn of_impl(_: &str) -> bool {
        false
    }
}

/// Pre-order walk of a function body over every node form (`for_each_child` is
/// the one list of them). A nested `fn` is not entered: nothing can call it
/// (E2003), so its calls are not calls of this function.
fn for_each_body_node<'a>(node: &'a Node, f: &mut impl FnMut(&'a Node)) {
    f(node);
    if !matches!(node, Node::FnDef(..)) {
        for_each_child(node, &mut |child| for_each_body_node(child, f));
    }
}

/// The struct of each method receiver, by the resolver the lowering uses.
pub(super) type Receivers = std::collections::HashMap<AstSpan, String>;

/// The module, its receivers and the functions that its calls mean.
pub(super) type Scope<'a> = (&'a Module, &'a Receivers, &'a Callees);

/// Field names of the struct `name`, of this module or of the project.
fn fields_of(items: &[Node], name: &str) -> Option<Vec<String>> {
    let local = items.iter().find_map(|item| match item {
        Node::StructDef {
            name: n, fields, ..
        } if n == name => Some(fields.iter().map(|f| f.name.clone()).collect()),
        Node::Block { stmts, .. } => fields_of(stmts, name),
        _ => None,
    });
    #[cfg(feature = "std-surface")]
    {
        local.or_else(|| crate::ir::with_global_enums(|g| g.structs.get(name).map(|s| s.0.clone())))
    }
    #[cfg(not(feature = "std-surface"))]
    local
}

/// The function `receiver.method(args)` calls: `{type}_{method}` for a struct
/// value or a type name. `None` for a field read and an unknown receiver.
fn method_target(
    (module, types, callees): Scope,
    (receiver, method, args, span): (&Node, &str, &[Node], AstSpan),
) -> Option<String> {
    let owner = match (types.get(&span), receiver) {
        // A method of a value of std calls the function of std, not one of the program.
        (Some(full), _) if callees.std_beside_own(full, method).is_some() => return None,
        (Some(full), _) => {
            let owner = full.rsplit_once('.').map_or(full.as_str(), |(_, t)| t);
            let field = |all: Vec<String>| all.iter().any(|f| f == method);
            if args.is_empty() && fields_of(&module.items, owner).is_some_and(field) {
                return callees.method_over_field(full, method);
            }
            owner
        }
        (None, Node::Lit(Literal::Ident(name), _))
            if !args.is_empty()
                && (fields_of(&module.items, name).is_some()
                    || super::super::enum_variants_of(name).is_some()) =>
        {
            name
        }
        _ => return None,
    };
    Some(format!("{}_{method}", owner.to_lowercase()))
}

/// `E::V(x)` builds a value of the enum `E`; it calls nothing.
fn is_variant(callee: &str) -> bool {
    let Some((name, variant)) = super::super::split_enum_variant_path(callee) else {
        return false;
    };
    #[cfg(feature = "std-surface")]
    if crate::ir::with_global_enums(|g| g.variant_tags.contains_key(callee)) {
        return true;
    }
    super::super::enum_variants_of(&name).is_some_and(|all| all.contains(&variant))
}

/// Collect `(callee, span, written as a method)` of every call reachable in `node`.
pub(super) fn collect_call_targets(
    node: &Node,
    scope: Scope,
    out: &mut Vec<(String, AstSpan, bool)>,
) {
    for_each_body_node(node, &mut |n| match n {
        Node::Call { callee, span, .. } if !is_variant(callee) => {
            out.push((callee.clone(), *span, false));
        }
        // The tensor draw is the builtin `rand` in a node form of its own.
        Node::CallTensorRand { span, .. } => out.push(("tensor.rand".to_string(), *span, false)),
        Node::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            let written = (&**receiver, method.as_str(), args.as_slice(), *span);
            if let Some(callee) = method_target(scope, written) {
                out.push((callee, *span, true));
            }
        }
        _ => {}
    });
}

/// RFC 0012 §5.1 pt 3 (Phase C.2) — implicit determinism of a callee that is
/// NOT a user-defined function in the current module (std / imported /
/// intrinsic):
///   `Some(true)`  — implicitly deterministic: an intrinsic the registry
///                   classifies `Det::Pure`, or the `_q16` byte-identical
///                   fixed-point path. A `#[deterministic]` caller may use these.
///   `Some(false)` — implicitly NON-deterministic: an intrinsic the registry
///                   classifies `Det::World` (clock / entropy / stdin / env), a
///                   bare PRNG or wall-clock builtin, or an `_f32`/`_f64`
///                   floating reduction (not order-fixed under SIMD).
///   `None`        — unknown surface: conservatively NOT flagged.
///
/// The nondeterministic verdict comes from `crate::intrinsics`, the SAME
/// classifier `ir::evidence` uses to decide what the evidence chain attests, so
/// this check and the attestation cannot disagree. Order matters: the registry
/// is consulted BEFORE the `__mind_*` prefix rule below, because that blanket
/// rule is precisely what admitted the registered `__mind_nerve_rt_monotonic_ns`
/// / `_os_entropy` / `_read_stdin` / `_getenv` calls as deterministic.
pub(super) fn implicit_external_determinism(callee: &str, span: AstSpan) -> Option<bool> {
    // A world-reading intrinsic or bare builtin is flagged regardless of any
    // dtype suffix or `__mind_` prefix. Matches the bare name or the last
    // dotted/`::`-qualified path segment, so a qualified call
    // (`std.rand.random`, `rng::rand_uniform`) is caught too. A `std.dns` /
    // `std.entropy` world call is flagged by `std_qualified` (qualifier, or bare by import).
    if crate::std_qualified::call_is_world(span, callee)
        || crate::intrinsics::callee_is_nondeterministic(callee)
    {
        return Some(false);
    }
    // deferred: this check is NAME-only, so it does not see the CALL-SITE half of
    // the classifier — `crate::intrinsics::fd_dependent_read_arg` /
    // `read_fd_is_world`, which `ir::evidence` applies to `__mind_read`'s
    // descriptor argument. Consequence, stated plainly: a hand-written
    // `#[deterministic] fn f() -> i64 { __mind_read(0, buf, 1, -1) }` is admitted
    // here by the `__mind_` prefix rule below, even though the ARTIFACT it
    // produces now correctly attests `nondeterministic` (the evidence chain, the
    // determinism-by-default build gate and `mindc verify --require-deterministic`
    // all see it). The annotation is therefore weaker than the attestation, never
    // the reverse — an under-strict annotation cannot forge an artifact label.
    // Not closed here because `collect_call_targets` records callee NAMES only:
    // the descriptor is an argument EXPRESSION, so the AST layer would need its
    // own constant-folding pass rather than a shared one. Upgrade path: have
    // `collect_call_targets` carry each call's argument expressions, fold the
    // descriptor position to a literal, and apply the same two predicates —
    // failing closed on an unfoldable descriptor exactly as the IR side does.
    if callee.starts_with("__mind_") || callee.contains("_q16") {
        Some(true)
    } else if callee.contains("_f32") || callee.contains("_f64") {
        Some(false)
    } else {
        None
    }
}

/// Collect every `FnDef` node reachable as a top-level item or nested inside a
/// `module NAME { ... }` block. Module blocks parse to a transparent
/// `Node::Block` item (the module name is not a scope for call resolution —
/// the rest of the compiler treats it as a flat item list), so determinism
/// checks descend into them. Returns the `FnDef` nodes in source order.
pub(super) fn collect_module_fndefs<'a>(items: &'a [Node], out: &mut Vec<&'a Node>) {
    for item in items {
        match item {
            Node::FnDef(..) => out.push(item),
            Node::Block { stmts, .. } => collect_module_fndefs(stmts, out),
            _ => {}
        }
    }
}

/// Collect `(name, dtype, span)` for every `let` binding with a tensor type
/// annotation reachable in `node` (recursing into if/block bodies). Used by the
/// `#[q16]` dtype check to extend coverage from params/return to body locals.
pub(super) fn collect_let_tensor_dtypes<'a>(
    node: &'a Node,
    out: &mut Vec<(&'a str, &'a str, AstSpan)>,
) {
    for_each_body_node(node, &mut |n| {
        if let Node::Let {
            name,
            ann: Some(TypeAnn::Tensor { dtype, .. } | TypeAnn::DiffTensor { dtype, .. }),
            span,
            ..
        } = n
        {
            out.push((name.as_str(), dtype.as_str(), *span));
        }
    });
}
