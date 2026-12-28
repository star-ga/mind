// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2005 for a call of a declared function, or of `value.method()`, with another number of
//! arguments, in every place.
//!
//! The type inference skips places (the body of a `while` among them), so a call there with a
//! missing argument passed `mindc check`, and the build passed an undefined value. This walk
//! visits each expression of the module, whatever holds it. The callee of a plain call is the
//! one that the import resolver selects, so a function of a module that the file does not
//! import has no say. `value.method()` calls the function `record_method` by its bare name,
//! whichever module of the project has it, with the value as its first argument.
//! The same walk counts the parts of a variant (`variant_parts`).

mod variant_parts;

use super::{CALL_ARITY_CODE, diag_from_span};
use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::diagnostics::{Diagnostic, Severity, only_warns};
use crate::eval::callees::Callees;
use crate::eval::struct_resolver::receiver_types;
use crate::eval::type_aliases::LocalTypeAliases;

mod address_flow;
mod argument_names;
mod own_variant;

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Diagnostic>) {
    let aliases = LocalTypeAliases::new(&module.items);
    let callees = Callees::of_module(module, &aliases);
    let mut variants = variant_parts::Variants::of(module, src, &aliases, &callees);
    let named = argument_names::Own::of(module);
    let local = &module.spelling.impl_functions;
    // The type of each receiver, read only where the module calls a method.
    let types = std::cell::OnceCell::new();
    // The number of parameters of the function `f`, and whether an `impl` gives it.
    let params_of = |f: &str, span| match project_params(f) {
        Some((count, of_impl)) => Some((count?, of_impl)),
        None => Some((callees.arity(f, span)?, false)),
    };
    for item in &module.items {
        super::nerve_walk::walk(item, &mut |node| {
            variants.visit(node);
            let (name, arity, args, span) = match node {
                Node::Call { callee, args, span } => {
                    argument_names::check((callee, args, *span), &named, src, file, errors);
                    (callee, callees.arity(callee, *span), args, span)
                }
                Node::MethodCall {
                    receiver,
                    method,
                    args,
                    span,
                } => {
                    let types =
                        types.get_or_init(|| receiver_types(module, Some(enum_names(module))));
                    own_variant::check((receiver, method), &callees, (src, file), errors);
                    if !module.spelling.argument_names.is_empty() {
                        let on_type = || type_call(module, receiver, method);
                        let target = match types.get(span) {
                            Some(of) => argument_names::Target::Of(of),
                            None => on_type().map_or(
                                argument_names::Target::Unknown,
                                argument_names::Target::Function,
                            ),
                        };
                        let (call, of) = ((method.as_str(), &args[..], target), (module, &callees));
                        argument_names::method(call, of, (src, file), errors);
                    }
                    // `Type.name(..)` passes what is written, and no value before it.
                    let on_type = || {
                        let f = type_call(module, receiver, method)?;
                        // The type name of the strings of std means std.
                        let (std, unseen) = match receiver.as_ref() {
                            Node::Lit(Literal::Ident(name), _) => (
                                callees.std_params_beside_own(name, method),
                                callees.std_count_beside_unseen(name, method, args.len()),
                            ),
                            _ => (None, None),
                        };
                        let count = match (std, unseen) {
                            (Some(std), _) => std?.len(),
                            (None, Some(count)) => count,
                            (None, None) => params_of(&f, *span)?.0,
                        };
                        (!args.is_empty()).then_some(count)
                    };
                    let arity = types.get(span).map_or_else(on_type, |t| {
                        let record = t.rsplit('.').next().unwrap_or(t);
                        let f = format!("{}_{method}", record.to_lowercase());
                        // Beside a function of the program, a method of a value of std
                        // means the one of std: the parameters of std are counted.
                        let std = callees.std_params_beside_own(t, method);
                        let (params, of_impl) = match &std {
                            Some(std) => (std.as_ref()?.len(), false),
                            None => params_of(&f, *span)?,
                        };
                        // The receiver is the first parameter of the function and no argument.
                        let want = params.saturating_sub(1);
                        // The program is read again only for a call with another number.
                        if want == args.len() {
                            return None;
                        }
                        // Where only the function of the program takes this number, the call
                        // means it. A method that changes the collection stays the one of std.
                        let changes = matches!(method.as_str(), "push" | "set" | "insert" | "add");
                        if !changes && callees.own_takes(t, method, args.len()) {
                            return None;
                        }
                        // With no argument, a plain function does not stand before the read of a
                        // field, nor before the low byte: `value.name()` calls nothing then.
                        let of_impl = of_impl || (std.is_none() && local.contains_key(&f));
                        let (field, sliced) = declared(module, record, method);
                        if !of_impl && args.is_empty() && (field || method == "byte") {
                            return None;
                        }
                        // A slice of the record has the type name of the record here, and a `set`
                        // is a map: those calls go to the vector and to the map.
                        let shape = (method.as_str(), args.len());
                        let of_vec =
                            matches!(shape, ("len" | "length", 0) | ("get", 1) | ("set", 2));
                        let of_set = record == "Map" && shape == ("insert", 1);
                        // One argument too many of a method that reads: a warning names it, but not
                        // where an own function may be the one that takes it.
                        #[cfg(feature = "std-surface")]
                        let unread = !of_impl
                            && std.is_none()
                            && matches!(record, "Map" | "Set" | "Vec")
                            && args.len() == want + 1
                            && crate::eval::int_types::unread_args::may_be_unread(node);
                        #[cfg(not(feature = "std-surface"))]
                        let unread = false;
                        (!(sliced && of_vec) && !of_set && !unread).then_some(want)
                    });
                    (method, arity, args, span)
                }
                _ => return,
            };
            let Some(arity) = arity.filter(|n| *n != args.len()) else {
                return;
            };
            let got = args.len();
            let message = format!("function `{name}` expects {arity} argument(s); got {got}");
            let error = diag_from_span(src, file, message, *span, CALL_ARITY_CODE);
            let known = |e: &Diagnostic| e.code == error.code && e.span == error.span;
            if !errors.iter().any(known) {
                errors.push(error);
            }
        });
    }
    address_flow::check(module, (&aliases, &callees), src, file, errors);
    for (span, message, code) in variants.found {
        let mut found = diag_from_span(src, file, message, span, code);
        if only_warns(code) {
            found.severity = Severity::Warning;
        }
        errors.push(found);
    }
}

/// Has a record with the name `record` a field `field`? And is a slice of `record` the type of a
/// parameter, a result or a field of the program?
fn declared(module: &Module, record: &str, field: &str) -> (bool, bool) {
    let bare = |name: &str| name.rsplit('.').next() == Some(record);
    let slice = |ty: &TypeAnn| {
        let ty = match ty {
            TypeAnn::Ref { target, .. } => target,
            ty => ty,
        };
        matches!(ty, TypeAnn::Slice { element, .. }
            if matches!(&**element, TypeAnn::Named(name) if bare(name)))
    };
    let (mut has, mut sliced) = (false, false);
    for item in &module.items {
        super::nerve_walk::walk(item, &mut |node| match node {
            Node::StructDef { name, fields, .. } => {
                has |= name == record && fields.iter().any(|f| f.name == field);
                sliced |= fields.iter().any(|f| slice(&f.ty));
            }
            Node::FnDef(fd, _) => {
                let types = fd.params.iter().map(|p| &p.ty).chain(&fd.ret_type);
                sliced |= types.into_iter().any(slice);
            }
            _ => {}
        });
    }
    #[cfg(feature = "std-surface")]
    crate::ir::with_global_enums(|g| {
        for (name, (fields, types)) in g.structs.iter().chain(&g.qualified_structs) {
            has |= bare(name) && fields.iter().any(|f| f == field);
            sliced |= types.iter().any(slice);
        }
    });
    #[cfg(feature = "cross-module-imports")]
    crate::project::active_module_table::with(|table| {
        let all = table.map_or_else(Vec::new, |table| table.all_exported_fns());
        let mut types = all
            .iter()
            .flat_map(|f| f.param_types.iter().chain(&f.ret_type));
        sliced |= types.any(slice);
    });
    (has, sliced)
}

/// The function of `Type.name(..)`, where `receiver` names a type (also `module.Type`) and no
/// value of the module has that name.
fn type_call(module: &Module, receiver: &Node, method: &str) -> Option<String> {
    let (root, name) = match receiver {
        Node::Lit(Literal::Ident(name), _) => (name, name),
        Node::FieldAccess {
            receiver, field, ..
        } => match &**receiver {
            Node::Lit(Literal::Ident(root), _) => (root, field),
            _ => return None,
        },
        _ => return None,
    };
    let mut bound = false;
    let mut of_type = name == "string" || name == "String";
    for item in &module.items {
        super::nerve_walk::walk(item, &mut |node| match node {
            Node::Let { name, .. } | Node::Const { name, .. } => bound |= name == root,
            Node::FnDef(fd, _) => bound |= fd.params.iter().any(|p| p.name == *root),
            Node::StructDef { name: n, .. } => of_type |= n == name,
            _ => {}
        });
    }
    of_type |= enum_names(module).contains(name);
    #[cfg(feature = "std-surface")]
    crate::ir::with_global_enums(|g| {
        let mut all = g.structs.keys().chain(g.qualified_structs.keys());
        of_type |= all.any(|key| key.rsplit('.').next() == Some(name.as_str()));
    });
    (of_type && !bound).then(|| format!("{}_{method}", name.to_lowercase()))
}

/// The enums of the module and of the project. A method on a value of `Option` or `Result` is
/// not always a call, so those two stay out.
fn enum_names(module: &Module) -> Vec<String> {
    let mut names = crate::ir::with_global_enums(|g| g.names.clone());
    names.extend(module.items.iter().filter_map(|item| match item {
        Node::EnumDef { name, .. } => Some(name.clone()),
        _ => None,
    }));
    names.retain(|name| name != "Option" && name != "Result");
    names
}

/// Whether an `impl` of the project gives the function `name`.
pub(super) fn of_impl(name: &str) -> bool {
    project_params(name).is_some_and(|(_, of_impl)| of_impl)
}

/// [`crate::project::module_table::ModuleTable::fn_params`] of the project.
#[cfg(feature = "cross-module-imports")]
fn project_params(name: &str) -> Option<(Option<usize>, bool)> {
    crate::project::active_module_table::with(|table| table?.fn_params(name))
}

#[cfg(not(feature = "cross-module-imports"))]
fn project_params(_name: &str) -> Option<(Option<usize>, bool)> {
    None
}
