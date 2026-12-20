// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Declared types and compatibility checks for collection-owner storage slots.

use std::collections::BTreeMap;

use crate::ast::{Node, Span, TypeAnn};
use crate::diagnostics::Diagnostic;

use super::{COLLECTION_OWNER_ASSIGN_CODE, Env, provenance, report};

pub(crate) type StructFieldTypes = BTreeMap<(String, String), TypeAnn>;

fn global_struct_field_types() -> StructFieldTypes {
    let mut table = StructFieldTypes::new();
    crate::ir::with_global_enums(|global| {
        for (owner, (names, types)) in &global.structs {
            for (name, ty) in names.iter().zip(types) {
                table.insert((owner.clone(), name.clone()), ty.clone());
            }
        }
        for (owner, (names, types)) in &global.qualified_structs {
            for (name, ty) in names.iter().zip(types) {
                table.insert((owner.clone(), name.clone()), ty.clone());
            }
        }
    });
    table
}

fn collect_local_structs<'a>(
    items: &'a [Node],
    structs: &mut Vec<(&'a str, &'a [crate::ast::Field])>,
) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => structs.push((name, fields)),
            Node::Block { stmts, .. } => collect_local_structs(stmts, structs),
            _ => {}
        }
    }
}

pub(crate) fn struct_field_types(
    items: &[Node],
    inherited: Option<&std::rc::Rc<StructFieldTypes>>,
) -> std::rc::Rc<StructFieldTypes> {
    let mut local = Vec::new();
    collect_local_structs(items, &mut local);
    if local.is_empty() {
        return inherited
            .map(std::rc::Rc::clone)
            .unwrap_or_else(|| std::rc::Rc::new(global_struct_field_types()));
    }
    let aliases = crate::eval::type_aliases::LocalTypeAliases::new(items);

    let mut table = inherited
        .map(|fields| fields.as_ref().clone())
        .unwrap_or_else(global_struct_field_types);
    for (owner, fields) in local {
        table.retain(|(known_owner, _), _| known_owner != owner);
        for field in fields {
            table.insert(
                (owner.to_string(), field.name.clone()),
                aliases.resolve(&field.ty),
            );
        }
    }
    std::rc::Rc::new(table)
}

fn display_type(ty: &TypeAnn) -> String {
    match ty {
        TypeAnn::ScalarI32 => "i32".to_string(),
        TypeAnn::ScalarI64 => "i64".to_string(),
        TypeAnn::ScalarU32 => "u32".to_string(),
        TypeAnn::ScalarF32 => "f32".to_string(),
        TypeAnn::ScalarF64 => "f64".to_string(),
        TypeAnn::ScalarBool => "bool".to_string(),
        TypeAnn::Named(name) => name.clone(),
        TypeAnn::Generic { name, args } => format!(
            "{name}<{}>",
            args.iter().map(display_type).collect::<Vec<_>>().join(", ")
        ),
        TypeAnn::Array { element, length } => format!("[{}; {length}]", display_type(element)),
        TypeAnn::Slice { mutable, element } => format!(
            "&{}[{}]",
            if *mutable { "mut " } else { "" },
            display_type(element)
        ),
        TypeAnn::Ref { mutable, target } => format!(
            "&{}{}",
            if *mutable { "mut " } else { "" },
            display_type(target)
        ),
        TypeAnn::Tuple { elements } => format!(
            "({})",
            elements
                .iter()
                .map(display_type)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => format!("{ty:?}"),
    }
}

pub(super) fn check(
    target: Option<TypeAnn>,
    value: &Node,
    context: &str,
    env: &Env,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    let Some(target) = target.filter(provenance::is_collection_owner_type) else {
        return;
    };
    if provenance::compatible_collection_owner_source(&target, value, env) {
        return;
    }
    let expected = display_type(&target);
    let actual = provenance::expr_type(value, env)
        .as_ref()
        .map(display_type)
        .map(|ty| format!("`{ty}`"))
        .unwrap_or_else(|| "a scalar, status, or unproven value".to_string());
    report(
        errs,
        src,
        file,
        format!(
            "assignment to {context} expects `{expected}`, but the right-hand side is {actual}; collection owners may only be replaced by a value of the same declared collection type"
        ),
        value.span(),
        COLLECTION_OWNER_ASSIGN_CODE,
    );
}

// ── Dynamic array forms (`Vec<T>` = `array<T>`, `vec_zeroed`) ─────────────

/// A type form: `Vec` / `array` take one type argument, and a generic type
/// names a type this compiler knows.
pub(crate) const DYN_ARRAY_TYPE_CODE: &str = "E2046";
/// `vec_zeroed(n)` / `Vec::new()` give a dynamic array: never an integer slot,
/// and an unannotated binding needs a use that fixes its element type.
pub(crate) const DYN_ARRAY_VALUE_CODE: &str = "E2047";
/// `.len()`, `.length()` or `.clone()` on a scalar receiver, which the build
/// would lower to a constant.
pub(crate) const DYN_ARRAY_METHOD_CODE: &str = "E2048";

const KNOWN_GENERICS: &[&str] = &["array", "Vec", "map", "set", "Option", "Result", "Tensor"];

/// The module-wide dynamic array checks; `mindc check` and `mindc build` both run them.
pub(crate) fn check_dyn_array_forms(
    items: &[Node],
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    let own_vec = crate::eval::slice_abi::owns_vec_type(items);
    let mut say = |msg: String, span, code| report(errs, src, file, msg, span, code);
    for item in items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
            Node::FnDef(fd, span) => {
                let mut tys: Vec<&TypeAnn> = fd.params.iter().map(|p| &p.ty).collect();
                tys.extend(fd.ret_type.as_ref());
                tys.into_iter()
                    .for_each(|ty| type_form(ty, *span, &mut say));
                fn_values(fd, &mut say);
            }
            Node::Let {
                ann: Some(ty),
                span,
                ..
            }
            | Node::TypeAlias {
                target: ty, span, ..
            } => type_form(ty, *span, &mut say),
            Node::StructDef { fields, span, .. } => fields
                .iter()
                .for_each(|f| type_form(&f.ty, *span, &mut say)),
            Node::Call { callee, span, .. }
                if own_vec && crate::eval::slice_abi::is_vec_new_callee(callee) =>
            {
                let msg = format!(
                    "`{callee}()` is a path of this module's own type `Vec`, which declares no `new`; the dynamic array alias is off in a module that declares `Vec`"
                );
                say(msg, *span, DYN_ARRAY_TYPE_CODE)
            }
            _ => {}
        });
    }
}

fn type_form(ty: &TypeAnn, span: Span, say: &mut impl FnMut(String, Span, &'static str)) {
    match ty {
        TypeAnn::Generic { name, args } => {
            let base = name.rsplit('.').next().unwrap_or(name);
            if crate::eval::slice_abi::is_dyn_array_name(base) && args.len() != 1 {
                let msg = format!("`{name}` takes one type argument, got {}", args.len());
                say(msg, span, DYN_ARRAY_TYPE_CODE);
            } else if !KNOWN_GENERICS.contains(&base) {
                let msg = format!(
                    "unknown generic type `{name}<..>`; the known generic types are {}",
                    KNOWN_GENERICS.join(", ")
                );
                say(msg, span, DYN_ARRAY_TYPE_CODE);
            }
            args.iter().for_each(|a| type_form(a, span, say));
        }
        TypeAnn::Ref { target: inner, .. }
        | TypeAnn::Slice { element: inner, .. }
        | TypeAnn::Array { element: inner, .. } => type_form(inner, span, say),
        TypeAnn::Tuple { elements } => elements.iter().for_each(|e| type_form(e, span, say)),
        _ => {}
    }
}

/// T-3 and T-2 for `vec_zeroed` / `Vec::new()` bindings, and the methods a
/// scalar receiver has not, in one fn body.
fn fn_values(fd: &crate::ast::FnDefData, say: &mut impl FnMut(String, Span, &'static str)) {
    let makes = |v: &Node| matches!(v, Node::Call { callee, .. } if crate::eval::slice_abi::makes_dyn_array(callee, None));
    let mut scalars: std::collections::BTreeSet<&str> = fd
        .params
        .iter()
        .filter(|p| super::scalar_class_of_ann(&p.ty).is_some())
        .map(|p| p.name.as_str())
        .collect();
    for stmt in &fd.body {
        crate::type_checker::nerve_walk::walk(stmt, &mut |node| match node {
            Node::Let {
                name,
                ann: Some(ty),
                value,
                ..
            } if super::scalar_class_of_ann(ty).is_some() => {
                if makes(value.as_ref()) {
                    let msg = format!(
                        "`{name}` is declared `{}` but `vec_zeroed(n)` gives a dynamic array; `__mind_vec_zeroed(n)` gives the raw buffer address",
                        display_type(ty)
                    );
                    say(msg, value.span(), DYN_ARRAY_VALUE_CODE);
                }
                scalars.insert(name.as_str());
            }
            Node::Let {
                name,
                ann: None,
                value,
                ..
            } if makes(value.as_ref()) && !fixed_by_a_use(name, &fd.body) => {
                let msg = format!(
                    "no use fixes the element type of `{name}`; annotate the binding (`let {name}: Vec<T> = ...`)"
                );
                say(msg, value.span(), DYN_ARRAY_VALUE_CODE);
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } if args.is_empty() && matches!(method.as_str(), "len" | "length" | "clone") => {
                if let Node::Lit(crate::ast::Literal::Ident(v), _) = receiver.as_ref() {
                    if scalars.contains(v.as_str()) {
                        say(
                            format!("no method `.{method}()` on the scalar `{v}`"),
                            *span,
                            DYN_ARRAY_METHOD_CODE,
                        );
                    }
                }
            }
            _ => {}
        });
    }
}

/// A use of `name` that fixes its element type: a call argument (`x`, `&x`,
/// `&mut x`), a `return x`, or the value of an annotated `let`.
fn fixed_by_a_use(name: &str, body: &[Node]) -> bool {
    let is_name = |n: &Node| match n {
        Node::Ref { inner, .. } => {
            matches!(inner.as_ref(), Node::Lit(crate::ast::Literal::Ident(v), _) if v == name)
        }
        Node::Lit(crate::ast::Literal::Ident(v), _) => v == name,
        _ => false,
    };
    body.iter().any(|stmt| {
        crate::type_checker::nerve_walk::any(stmt, &|n| match n {
            Node::Call { args, .. } => args.iter().any(is_name),
            Node::Return { value: Some(v), .. } => is_name(v.as_ref()),
            Node::Let {
                ann: Some(_),
                value,
                ..
            } => is_name(value.as_ref()),
            _ => false,
        })
    })
}
