// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is a receiver a `Result` or an `Option`, in lowering?
//!
//! The answer is a code: `R` or `O` for the type, followed by the code of the success payload
//! when that is a sum too (`OR` for `Option<Result<..>>`). `struct_env` holds the code of a
//! name under a key of its own, so it follows the lexical scope of the name. The declared type of
//! a field and the refusal of a receiver with no known type are here too.

use super::field_access::receiver_struct_type;
use super::{HashMap, LoweringContext, struct_key_for};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::callees;
use crate::eval::materialization::MaterializationRefusal;
use crate::eval::struct_resolver::pattern_names;
use crate::eval::sum_methods::{self, Family, prelude_variant};
use crate::ir::{IRModule, ValueId};

fn key(name: &str) -> String {
    format!("__sum__{name}")
}

fn with_payload(family: Family, payload: Option<String>) -> String {
    let own = match family {
        Family::Result => "R",
        Family::Option => "O",
    };
    format!("{own}{}", payload.unwrap_or_default())
}

/// The prelude sum of `code`.
fn family(code: &str) -> Family {
    if code.starts_with('R') {
        Family::Result
    } else {
        Family::Option
    }
}

/// Record the code of the binding `name`, or that it is no sum.
pub(super) fn bind(name: &str, code: Option<String>, struct_env: &mut HashMap<String, String>) {
    match code {
        Some(code) => struct_env.insert(key(name), code),
        None => struct_env.remove(&key(name)),
    };
}

/// The code of a declared type, through an alias or a borrow.
pub(super) fn of_type(ty: &TypeAnn) -> Option<String> {
    if !matches!(
        ty,
        TypeAnn::Named(_) | TypeAnn::Generic { .. } | TypeAnn::Ref { .. }
    ) {
        return None;
    }
    let (name, args) = match crate::eval::type_aliases::resolve_active(ty) {
        TypeAnn::Generic { name, args } => (name, args),
        TypeAnn::Ref { target, .. } => return of_type(&target),
        _ => return None,
    };
    let family = match name.as_str() {
        "Result" => Family::Result,
        "Option" => Family::Option,
        _ => return None,
    };
    Some(with_payload(family, args.first().and_then(of_type)))
}

/// The code of a value with several branches: `None` alone does not name its payload, so the
/// longest code does.
fn widest(codes: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    codes.into_iter().flatten().max_by_key(String::len)
}

/// The code of the value of `node`: a binding, a field, a constructor, a call of a function or
/// method with a declared return, the payload that `unwrap` gives, or a branch of these.
pub(super) fn of_value(
    node: &Node,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<String> {
    let value = |n: &Node| of_value(n, ir, struct_env, receiver_types);
    // A branch with statements may bind the names of its tail, so only a lone tail is read.
    let branch = |stmts: &[Node]| match stmts {
        [tail] => value(tail),
        _ => None,
    };
    match node {
        Node::Paren(inner, _) | Node::Ref { inner, .. } => value(inner),
        Node::Lit(Literal::Ident(name), _) => struct_env
            .get(&key(name))
            .cloned()
            .or_else(|| prelude_variant(name).map(|(f, _)| with_payload(f, None))),
        Node::Call { callee, args, span } => {
            match prelude_variant(callee).filter(|_| !callees::names_fn(callee, *span)) {
                Some((f, success)) => {
                    let payload = args.first().filter(|_| success).and_then(value);
                    Some(with_payload(f, payload))
                }
                None => of_type(&callees::returns(callee, *span)?),
            }
        }
        Node::FieldAccess {
            receiver,
            field,
            span,
        } => {
            let ty = declared_field_type(receiver, field, span, ir, struct_env, receiver_types)?;
            of_type(ty)
        }
        Node::MethodCall {
            receiver,
            method,
            span,
            args,
        } => match value(receiver) {
            Some(code) if method.starts_with("unwrap") => {
                Some(code[1..].to_string()).filter(|payload| !payload.is_empty())
            }
            Some(_) => None,
            None => {
                let owner = receiver_types.get(span)?;
                let bare = owner
                    .rsplit_once('.')
                    .map_or(owner.as_str(), |(_, tail)| tail);
                let callee = format!("{}_{method}", bare.to_lowercase());
                let std = callees::std_result(owner, method);
                // A call that reads the field of the name has the type of the field.
                let read = std.is_none() && args.is_empty();
                let read = read && callees::method_over_field(owner, method).is_none();
                let field = read.then(|| {
                    declared_field_type(receiver, method, span, ir, struct_env, receiver_types)
                });
                match field.flatten() {
                    Some(ty) => of_type(ty),
                    None => of_type(&std.unwrap_or_else(|| callees::returns_of(&callee))?),
                }
            }
        },
        Node::Block { stmts, .. } => branch(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let other = else_branch.as_deref().and_then(branch);
            widest([branch(then_branch), other])
        }
        // An arm that binds a name may shadow the name that its body reads.
        Node::Match { arms, .. }
            if arms
                .iter()
                .all(|arm| pattern_names(&arm.pattern).is_empty()) =>
        {
            widest(arms.iter().map(|arm| value(&arm.body)))
        }
        _ => None,
    }
}

/// `receiver.method(args)` as the `match` of a table method, when `receiver` is a sum.
pub(super) fn method_desugar(
    (receiver, method, args, span): (&Node, &str, &[Node], Span),
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<Node> {
    if !sum_methods::is_sum_method(method) {
        return None;
    }
    let code = of_value(receiver, ir, struct_env, receiver_types)?;
    sum_methods::lower_desugar(receiver, method, args, span, family(&code))
}

/// The declared type of `base.field`, the field access at `span`: the owner is the
/// `receiver_types` entry of the struct resolver, else the struct type of `base`.
pub(super) fn declared_field_type<'i>(
    base: &Node,
    field: &str,
    span: &Span,
    ir: &'i IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<&'i TypeAnn> {
    let owner = receiver_types
        .get(span)
        .cloned()
        .or_else(|| receiver_struct_type(base, ir, struct_env))?;
    let owner = struct_key_for(ir, &owner);
    let idx = ir.struct_defs.get(owner)?.iter().position(|f| f == field)?;
    ir.struct_field_types.get(owner)?.get(idx)
}

/// Refuse `receiver.method(..)` when no declaration gives the type of the receiver.
pub(super) fn refuse_unresolved_method(
    ir: &mut IRModule,
    context: &mut LoweringContext,
    method: &str,
    span: &Span,
) -> ValueId {
    context
        .refusal
        .get_or_insert(MaterializationRefusal::UnresolvedMethodReceiver {
            method: sum_methods::table_name(method).unwrap_or("method"),
            start: span.start(),
            end: span.end(),
        });
    ir.fresh()
}
