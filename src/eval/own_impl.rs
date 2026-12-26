// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method of a text, a list or a map that an `impl` of the program gives, where the types of
//! the module do not name the value before the point: `let t = s.trim(); t.len()`, as std does
//! not write the result of `trim`. The lowering knows the value and asks the same question.

use super::super::{
    HashMap, MAP_SENTINEL, MAP_STR_SENTINEL, SET_SENTINEL, SET_STR_SENTINEL, array_element_track,
    element_type_sentinel, field_access, receiver_collection_sentinel,
};
use super::Call;
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::callees;
use crate::eval::slice_abi::{ARRAY_VEC_SENTINEL, MUT_SLICE_VEC_SENTINEL, SLICE_VEC_SENTINEL};
use crate::eval::string_record::std_method;
use crate::ir::IRModule;

/// The type name of the receiver, when it is a text, a list or a map.
fn owner(
    (receiver, method, _, span): Call,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<&'static str> {
    match receiver_collection_sentinel(receiver, ir, struct_env, receiver_types) {
        Some(ARRAY_VEC_SENTINEL | SLICE_VEC_SENTINEL | MUT_SLICE_VEC_SENTINEL) => {
            return Some("array");
        }
        Some(MAP_SENTINEL | MAP_STR_SENTINEL) => return Some("map"),
        Some(SET_SENTINEL | SET_STR_SENTINEL) => return Some("set"),
        Some(_) => return None,
        None => {}
    }
    let of_its_name = match receiver {
        Node::Lit(Literal::Ident(name), _) => struct_env.get(name),
        _ => None,
    };
    let noted = of_its_name.or_else(|| receiver_types.get(&span));
    // A value of an enum `String` of the program is no text.
    if noted.is_some_and(|name| callees::is_no_text(name)) {
        return None;
    }
    if field_access::receiver_is_string(receiver, ir, struct_env, receiver_types) {
        let text = callees::has_own_text()
            && (is_copy(ir) || field_access::is_text(receiver, ir, struct_env, receiver_types));
        return Some(if text { "string" } else { "String" });
    }
    // The list or the map of std beside a type of the program with the same name.
    match noted.map(String::as_str) {
        Some("std.vec.Vec") => return takes_self("vec", method).then_some("array"),
        Some("std.map.Map") => return takes_self("map", method).then_some("map"),
        _ => {}
    }
    match receiver_types.get(&span)?.as_str() {
        "String" | "string" => Some("String"),
        "Vec" => Some("Vec"),
        "Map" => Some("Map"),
        _ => None,
    }
}

/// Is the first parameter of the function `{of}_{method}` a list or a map? A function of an `impl`
/// without `self` is no method of a value.
fn takes_self(of: &str, method: &str) -> bool {
    let params = callees::params_of(&format!("{of}_{method}"));
    let first = params.first().map(|ty| match ty {
        TypeAnn::Ref { target, .. } => &**target,
        _ => ty,
    });
    let Some(TypeAnn::Named(name) | TypeAnn::Generic { name, .. }) = first else {
        return false;
    };
    let name = name.rsplit('.').next().unwrap_or(name).to_lowercase();
    ["vec", "array", "map", "set"].contains(&name.as_str())
}

/// Is the record `String` here the one of std, or the same written again? Its values are texts.
fn is_copy(ir: &IRModule) -> bool {
    (ir.struct_defs.get("String")).is_some_and(|fields| *fields == ["addr", "len", "cap"])
}

/// The method of an `impl` that the call means.
pub(super) fn meant(
    call: Call,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<String> {
    // Most programs have no such `impl`: then no receiver is looked at.
    if !callees::has_impls() {
        return None;
    }
    let of = owner(call, ir, struct_env, receiver_types)?;
    // `length` of a value of std is another word for its `len`.
    let other = || callees::impl_meant(of, (call.1 == "length").then_some("len")?);
    callees::impl_meant(of, call.1).or_else(other)
}

/// Is `call` a method of an `impl` that gives a text, on a text: `s.trim()` in `s.trim().len()`?
pub(in crate::eval::lower) fn gives_text(
    call: &Node,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> bool {
    let Node::MethodCall {
        receiver, method, ..
    } = call
    else {
        return false;
    };
    // A name that std has too carries the mark of the function that it means.
    let function = match method.strip_prefix('#') {
        Some(marked) => marked.to_string(),
        None => format!("string_{method}"),
    };
    callees::is_impl(&function)
        && callees::returns_of(&function)
            .is_some_and(|ty| field_access::string_type_name(&ty).is_some())
        && field_access::receiver_is_string(receiver, ir, struct_env, receiver_types)
}

/// Does the call give the method of std another number of values than it takes, where a function
/// of the program with its name takes that number? The typer marks the call that it knows to
/// mean that function, so what comes here is one whose type only the lowering knows, or whose
/// function is in another file: the runtime would read a value that nobody gave, or leave one out.
pub(super) fn other_number(
    call: Call,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> bool {
    let (_, method, args, _) = call;
    let of = match owner(call, ir, struct_env, receiver_types) {
        // `insert` of a set gives one value to the function of the map, which takes two.
        None | Some("set") => return false,
        Some(of) => of,
    };
    let method = match (of, method) {
        ("array" | "map", "length") => "len",
        _ => method,
    };
    let given = args.len() + 1;
    let function = match of {
        "array" | "map" => std_method::of_collection(of, method),
        _ => std_method::meant(of, method, callees::is_own_type),
    };
    function.is_some_and(|function| {
        let std = std_method::count(&function);
        std.is_some_and(|std| std != given) && callees::program_has(&function, given)
    })
}

/// Can the receiver be a text or a value of a type `String` of the program? Both have one name in
/// the lowering, so where the program and std give `method` the call is refused: the function of
/// std read a record as a text, and the one of the program a text as a record.
pub(super) fn text_or_own(method: &str, ir: &IRModule) -> bool {
    let of_program = callees::is_own_type("String") || std_method::declared_elsewhere("String");
    let own = || of_program && !callees::is_no_text("String");
    let method = method.strip_prefix('#').unwrap_or(method);
    let of_std = std_method::of_collection("string", method);
    !is_copy(ir) && of_std.is_some_and(|function| callees::program_gives(&function)) && own()
}

/// The same for a list or a map without a written type, beside a type `Vec` or `Map` of the
/// program: `let r = vec_new()` has the name of that type here. Only an `impl` of the program for
/// the list or the map of std makes a difference.
pub(super) fn list_or_own(
    (receiver, method, _, span): Call,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> bool {
    let of_its_name = match receiver {
        Node::Lit(Literal::Ident(name), _) => struct_env.get(name),
        _ => None,
    };
    let noted = of_its_name.or_else(|| receiver_types.get(&span));
    let (of, kind) = match noted.map(String::as_str) {
        Some("Vec") => ("Vec", "array"),
        Some("Map") => ("Map", "map"),
        _ => return false,
    };
    // The result of a function of std: a value of the program has this method too.
    let given = matches!(receiver, Node::Call { callee, .. } if !callees::program_gives(callee))
        && std_method::of_collection(of, method).is_some_and(|name| callees::program_gives(&name));
    (given || callees::has_impls() && callees::impl_meant(kind, method).is_some())
        && (callees::is_own_type(of) || std_method::declared_elsewhere(of))
}

/// The result `ty` of the function `callee`: a list or a map that std gives has the name of its
/// record in std where the file sees a type `Vec` or `Map` of the program.
pub(in crate::eval::lower) fn std_result(callee: &str, ty: TypeAnn) -> TypeAnn {
    let (name, of_std) = match &ty {
        TypeAnn::Named(name) if name == "Vec" => (name, "std.vec.Vec"),
        TypeAnn::Named(name) if name == "Map" => (name, "std.map.Map"),
        _ => return ty,
    };
    let own = callees::is_own_type(name) || std_method::declared_elsewhere(name);
    match own && !callees::program_gives(callee) {
        true => TypeAnn::Named(of_std.to_string()),
        false => ty,
    }
}

/// What a `let` keeps of the declared result of the function that `method` is the mark of.
pub(in crate::eval::lower) fn tracked(method: &str) -> Option<(String, Option<String>)> {
    let ty = callees::returns_of(method.strip_prefix('#')?)?;
    let element = match &ty {
        TypeAnn::Generic { name, .. } if name == "array" => array_element_track(&ty),
        _ => None,
    };
    Some((element_type_sentinel(&ty)?, element))
}

/// The symbol of `of_type.f(..)`, written on the name of the type of the texts.
pub(in crate::eval::lower) fn by_type(name: String, of_type: &str) -> String {
    match callees::is_impl(&name) {
        true => name,
        false => crate::project::link_names::method_call(name, of_type),
    }
}
