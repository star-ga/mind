// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the program declares for a receiver comes before what the compiler assumes from a
//! name: a method `byte` or `split` of a struct, and the element type of a for-each.

use super::{
    HashMap, LoweringContext, ScopeMap, array_element_track, element_type_sentinel, field_access,
    field_access_scalar_ty, generic_instance, lower_entry, receiver_struct_type, struct_key_for,
};
use crate::ast::{self, Literal, TypeAnn};
use crate::eval::callees;
use crate::eval::lower::seen_store::collection;
use crate::eval::materialization::MaterializationRefusal;
use crate::eval::slice_abi::ARRAY_VEC_SENTINEL;
use crate::eval::string_record::std_method;
use crate::eval::struct_resolver::release_0108;
use crate::eval::type_aliases::resolve_active;
use crate::ir::{IRModule, Instr, ValueId};
use crate::test::std_import_fns::std_link_set as link_set;

#[path = "own_impl.rs"]
mod own_impl;
pub(super) use own_impl::{by_type, gives_text, std_result, tracked};

/// `receiver.method(args)` at `span`.
type Call<'a> = (&'a ast::Node, &'a str, &'a [ast::Node], ast::Span);

/// The struct type of the receiver, with its field names, when it is a struct value.
fn owner<'a>(
    (receiver, _, _, span): Call,
    ir: &'a IRModule,
    struct_env: &'a ScopeMap<String>,
    receiver_types: &'a HashMap<ast::Span, String>,
) -> Option<(&'a String, &'a Vec<String>)> {
    let owner = match receiver {
        ast::Node::Lit(Literal::Ident(name), _) if struct_env.contains_key(name) => {
            struct_env.get(name)
        }
        _ => receiver_types.get(&span),
    }?;
    if type_of_the_store(receiver, owner, ir, struct_env, receiver_types) {
        return None;
    }
    Some((owner, ir.struct_defs.get(struct_key_for(ir, owner))?))
}

/// `s.items.push(x)` is written as `s.items = s.items.push(x)`, with one place for the store and
/// for the call: the type that is noted there is the one of `s`, and not of the list `s.items`.
fn type_of_the_store(
    receiver: &ast::Node,
    noted: &String,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> bool {
    let ast::Node::FieldAccess {
        receiver: holder,
        span,
        ..
    } = receiver
    else {
        return false;
    };
    let holder = receiver_types
        .get(span)
        .cloned()
        .or_else(|| receiver_struct_type(holder, ir, struct_env));
    holder.as_ref() == Some(noted)
        && field_access_scalar_ty(receiver, ir, struct_env, receiver_types)
            .is_some_and(|ty| collection(&resolve_active(&ty)))
}

/// Is `value.name` without arguments the read of a field of the struct?
pub(super) fn reads_field(
    call: Call,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> bool {
    let (_, method, args, _) = call;
    args.is_empty()
        && owner(call, ir, struct_env, receiver_types)
            .is_some_and(|(_, fields)| fields.iter().any(|f| f == method))
}

/// The function `{type}_{method}` that the call means, when the receiver is a value of a
/// struct type `type` and that function takes the struct first and then the arguments. A call
/// without arguments that names a field is not taken here.
fn declared(
    call: Call,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> Option<String> {
    let (_, method, args, _) = call;
    // The typer found that only this function of the program can be meant.
    if let Some(function) = method.strip_prefix('#') {
        return Some(function.to_string());
    }
    if let Some(function) = own_impl::meant(call, ir, struct_env, receiver_types) {
        return Some(function);
    }
    let (owner, fields) = owner(call, ir, struct_env, receiver_types)?;
    // A method of a value of std is the one of std, also beside a function of the program.
    if callees::std_beside_own(owner, method).is_some() {
        return None;
    }
    // `byte` is taken by the compiler before the field rule, so a method of that name wins here.
    if args.is_empty() && fields.iter().any(|f| f == method && f != "byte") {
        return None;
    }
    let bare = owner.rsplit('.').next().unwrap_or(owner);
    let name = format!("{}_{method}", bare.to_lowercase());
    let params = callees::params_of(&name);
    let mut first = params.first()?;
    if let TypeAnn::Ref { target, .. } = first {
        first = target;
    }
    let takes_it = matches!(first, TypeAnn::Named(n) if n.rsplit('.').next() == Some(bare));
    (takes_it && params.len() == args.len() + 1).then_some(name)
}

/// The refusal of a method on a value that can be a text or a value of the program
/// ([`own_impl::text_or_own`]).
pub(super) fn text_or_own(
    call: Call,
    ir: &mut IRModule,
    (struct_env, receiver_types): (&ScopeMap<String>, &HashMap<ast::Span, String>),
    context: &mut LoweringContext,
) -> Option<ValueId> {
    if !own_impl::text_or_own(call.1, ir)
        || field_access::is_text(call.0, ir, struct_env, receiver_types)
    {
        return None;
    }
    let (start, end) = (call.3.start(), call.3.end());
    let refusal = MaterializationRefusal::TextOrOwnType { start, end };
    context.refusal.get_or_insert(refusal);
    Some(ir.fresh())
}

/// Is there no function `name`, of a method of the type `of` with the arguments `args`, in std, in
/// this file or in another one? The call has no way to the linker then. Asked for a list and for a
/// record of another module (`kc.Q`).
pub(super) fn is_missing(of: &str, name: &str, args: &[ast::Node], span: ast::Span) -> bool {
    (of == ARRAY_VEC_SENTINEL || of.contains('.'))
        && !callees::names_fn(name, span)
        && !callees::program_has(name, args.len() + 1)
        && !callees::reaches_std(name)
        && !link_set::runtime_stands_first(name)
        && !link_set::LATE_RUNTIME_FNS.contains(&name)
}

/// The call of that method, or `None` when the program declares none: the receiver and then
/// the arguments are lowered with `lower`.
pub(super) fn lower_call(
    call: Call,
    ir: &mut IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<ast::Span, String>,
    context: &mut LoweringContext,
    lower: impl Fn(&ast::Node, &mut IRModule, &mut LoweringContext) -> ValueId,
) -> Option<ValueId> {
    let (start, end) = (call.3.start(), call.3.end());
    if own_impl::list_or_own(call, struct_env, receiver_types) {
        let refusal = MaterializationRefusal::TextOrOwnType { start, end };
        context.refusal.get_or_insert(refusal);
        return Some(ir.fresh());
    }
    let Some(name) = declared(call, ir, struct_env, receiver_types) else {
        if !own_impl::other_number(call, ir, struct_env, receiver_types) {
            return None;
        }
        let refusal = MaterializationRefusal::OtherNumberOfValues { start, end };
        context.refusal.get_or_insert(refusal);
        return Some(ir.fresh());
    };
    let (receiver, _, args, _) = call;
    // A generic method runs at the types of its arguments, as a call by name does.
    let name = if generic_instance::is_generic(&name) {
        let all: Vec<ast::Node> = std::iter::once(receiver).chain(args).cloned().collect();
        let Some(instance) = super::try_register_mono_instance(&name, &all) else {
            lower_entry::refuse(context, generic_instance::UNMADE, call.3);
            return Some(ir.fresh());
        };
        instance
    } else {
        name
    };
    // A function of std taken here is the call that the compiler makes itself: the plain name
    // can be a function without `pub` of another file.
    let of_std = owner(call, ir, struct_env, receiver_types).is_some_and(|(of, _)| {
        let function = std_method::meant(of, call.1, callees::is_own_type);
        function.as_deref() == Some(name.as_str()) && !callees::is_impl(&name)
    });
    let call_args = std::iter::once(receiver)
        .chain(args)
        .map(|a| lower(a, ir, context))
        .collect();
    let dst = ir.fresh();
    ir.instrs.push(if of_std {
        Instr::legacy_call(dst, name, call_args)
    } else {
        Instr::written_call(dst, name, call_args)
    });
    Some(dst)
}

/// The element of a declared `array<T>` result, when `T` is a string or a struct. A nested
/// collection stays unknown: a mutation of a for-each variable would be lost without a word.
fn returned_element(ty: TypeAnn, ir: &IRModule) -> Option<String> {
    array_element_track(&ty).filter(|e| {
        *e == field_access::text_word() || ir.struct_defs.contains_key(struct_key_for(ir, e))
    })
}

/// Resolve the struct_env tracking value for a for-each ELEMENT, from the
/// collection expression's element type: a method of the program or a called
/// function → the element of its declared result; `coll.split(...)` → String
/// elements; a struct FIELD of type `array<T>` → element type T; an IDENT
/// `array<T>` via its recorded `__elem__` tracking. So `for d in decs` tracks `d`
/// as `Decorator`, `for d in flow.decorators` likewise, and
/// `for part in s.split("+")` tracks `part` as `String`, letting their methods
/// resolve.
pub(super) fn foreach_element_sentinel(
    collection: &ast::Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> Option<String> {
    if let ast::Node::MethodCall {
        receiver,
        method,
        args,
        span,
    } = collection
    {
        let call = (receiver.as_ref(), method.as_str(), args.as_slice(), *span);
        if let Some(name) = declared(call, ir, struct_env, receiver_types) {
            return returned_element(callees::returns_of(&name)?, ir);
        }
        if method == "split" {
            return Some(field_access::text_word());
        }
        if method == "to_utf8_bytes" {
            return Some("i64".to_string());
        }
    }
    if let ast::Node::Call { callee, span, .. } = collection {
        return returned_element(callees::returns(callee, *span)?, ir);
    }
    if let ast::Node::Lit(Literal::Ident(v), _) = collection {
        if let Some(elem) = struct_env.get(&format!("__elem__{v}")) {
            return Some(elem.clone());
        }
    }
    if let ast::Node::FieldAccess { span, .. } = collection {
        // Release 0.10.8 asked for the record by the whole name of it.
        let unknown = |of: &String| release_0108::is_on() && !ir.struct_defs.contains_key(of);
        if receiver_types.get(span).is_some_and(unknown) {
            return None;
        }
    }
    match field_access_scalar_ty(collection, ir, struct_env, receiver_types)? {
        TypeAnn::Generic { name, args } if name == "array" => element_type_sentinel(args.first()?),
        _ => None,
    }
}
