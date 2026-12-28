// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A match that does not become a chain of `if`: its arms in order.
//!
//! A sole catch-all arm comes here. Its name is a new binding of the scrutinee
//! and takes the type of the scrutinee. It never keeps the layout of an older
//! binding with the same spelling; of an older `bytes[N]` only the mark that it
//! is a buffer stays, without its length.

use super::{
    HashMap, LetTypes, Locals, LoweringContext, Of, assigned, byte_index, collect_pattern_bindings,
    install_let_struct_binding, loop_scope, lower_entry, lower_expr, record_narrow_let, refusals,
    resolve_let_struct_binding,
};
use super::{TypeAnn, field_access::param_owner};
use crate::ast;
use crate::eval::struct_patterns;
use crate::eval::type_aliases::resolve_active;
use crate::ir::{IRModule, Instr, ValueId};

pub(super) fn lower_arms_in_order(
    (scrutinee, arms): (&ast::Node, &[ast::MatchArm]),
    ir: &mut IRModule,
    env: &HashMap<String, ValueId>,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
    context: &mut LoweringContext,
) -> ValueId {
    // A pattern with named fields that no struct and no variant has is refused.
    if let Some(arm) = struct_patterns::unknown(arms, &ir.enum_struct_field_names) {
        lower_entry::refuse(context, "fields of an unknown variant", arm.span);
    }
    // A first arm that always matches is the only one that runs.
    let always = arms.first().filter(|arm| arm.guard.is_none());
    let always = always.is_some_and(|arm| match &arm.pattern {
        ast::Pattern::Wildcard => true,
        ast::Pattern::Ident(n) => refusals::ident_is_catch_all(n, &ir.enum_variant_tags),
        _ => false,
    });
    // Unsupported pattern kind (enum variant / non-int literal) — preserve the
    // prior sequential behaviour so those matches are not regressed. Such a match
    // is already gated NON-RUNNABLE (abi_gate emits
    // `enum_match_unsupported_payload`), so the emitted arm-body values never
    // execute — but lowering must stay TOTAL, so bind every pattern-introduced
    // ident (bare `x`, or a payload binding like `Some(v)`) to the scrutinee id
    // before lowering each arm body, else a body that reads the binding reaches
    // the fail-closed undefined-identifier panic (audit #9).
    if let (true, Some(block)) = (
        always,
        arms.first().and_then(|arm| {
            let of = |name: &str| type_of(name, scrutinee, ir, struct_env, receiver_types);
            own_name(scrutinee, arm, of)
        }),
    ) {
        return lower_expr(&block, ir, env, struct_env, receiver_types, context);
    }
    let scrut_id = lower_expr(scrutinee, ir, env, struct_env, receiver_types, context);
    let mut last_id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(last_id, 0));
    for arm in arms.iter().take(if always { 1 } else { arms.len() }) {
        let mut binds: Vec<String> = Vec::new();
        collect_pattern_bindings(&arm.pattern, &mut binds);
        let block = block_of_statement(&arm.body);
        let body = block.as_ref().unwrap_or(&arm.body);
        if binds.is_empty() {
            last_id = lower_expr(body, ir, env, struct_env, receiver_types, context);
            continue;
        }
        let mut arm_env = env.clone();
        let mut arm_types = struct_env.clone();
        // A name of the pattern has no width of an older name: the type pass wrote its casts.
        let _widths = Locals::of_block();
        for name in binds {
            record_narrow_let(&name, &None);
            // The type of a payload is not known here.
            match arm.pattern {
                ast::Pattern::Ident(_) => {
                    bind_type(&name, scrutinee, ir, &mut arm_types, receiver_types)
                }
                _ => install_let_struct_binding(&name, LetTypes::default(), &mut arm_types),
            }
            loop_scope::bind(&mut arm_env, &name, scrut_id, context);
        }
        last_id = lower_expr(body, ir, &arm_env, &arm_types, receiver_types, context);
    }
    last_id
}

/// The sole arm whose body assigns the name of its pattern, as a block that starts with a `let` of
/// that name: the assignment is one of the new name, and an older one keeps its value. A store in
/// an element of a buffer changes the memory and no name: `of` tells it from the store in an array.
fn own_name(
    scrutinee: &ast::Node,
    arm: &ast::MatchArm,
    of: impl Fn(&str) -> LetTypes,
) -> Option<ast::Node> {
    let ast::Pattern::Ident(name) = &arm.pattern else {
        return None;
    };
    let mark = of(name).owner;
    let buffer = mark.and_then(|(mark, _)| byte_index::written_type(&mark));
    let stores = match buffer {
        Some(_) => Of::Variable,
        None => Of::VariableOrElement,
    };
    let assigned = assigned::in_node(&arm.body, stores);
    if !assigned.contains(name) {
        return None;
    }
    let mut stmts = vec![ast::Node::Let {
        name: name.clone(),
        mutable: true,
        ann: buffer,
        value: Box::new(scrutinee.clone()),
        span: arm.span,
    }];
    match &arm.body {
        ast::Node::Block { stmts: own, .. } => stmts.extend(own.iter().cloned()),
        own => stmts.push(own.clone()),
    }
    let span = arm.span;
    Some(ast::Node::Block { stmts, span })
}

/// An arm that is an assignment with no braces, as a block of that one statement.
fn block_of_statement(body: &ast::Node) -> Option<ast::Node> {
    let span = body.span();
    matches!(body, ast::Node::Assign { .. }).then(|| ast::Node::Block {
        stmts: vec![body.clone()],
        span,
    })
}

/// Give `name` the type of `scrutinee`. Where that type is not known, the older
/// layout ends; an older buffer stays a buffer, but its length does not bound the
/// new one.
fn bind_type(
    name: &str,
    scrutinee: &ast::Node,
    ir: &IRModule,
    types: &mut HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
) {
    let mut found = type_of(name, scrutinee, ir, types, receiver_types);
    if found.owner.is_none() && found.enum_owner.is_none() && found.sum.is_none() {
        let older = types.get(name).filter(|m| byte_index::is_param_sentinel(m));
        if let Some(mut mark) = older.cloned() {
            byte_index::forget_length(&mut mark);
            found.owner = Some((mark, None));
        }
    }
    install_let_struct_binding(name, found, types);
}

/// The type of `name` bound to `value`: the one that every expression which can
/// give `value` its value has, and none where two of them differ.
fn type_of(
    name: &str,
    value: &ast::Node,
    ir: &IRModule,
    types: &HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> LetTypes {
    let mut values = Vec::new();
    values_of(value, &mut values);
    let mut found = values
        .into_iter()
        .map(|one| type_of_one(name, one, ir, types, receiver_types));
    let first = found.next().unwrap_or_default();
    let same = found.all(|next| {
        (next.owner, next.enum_owner, next.sum, next.fixed)
            == (
                first.owner.clone(),
                first.enum_owner.clone(),
                first.sum.clone(),
                first.fixed.clone(),
            )
    });
    if same { first } else { LetTypes::default() }
}

/// [`type_of`] one expression, with the mark of a `bytes[N]` buffer.
fn type_of_one(
    name: &str,
    value: &ast::Node,
    ir: &IRModule,
    types: &HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
) -> LetTypes {
    let mut found = resolve_let_struct_binding(name, &None, value, ir, types, receiver_types);
    // The mark of a parameter whose type is an alias is the name of the alias.
    if let Some((mark, _)) = &mut found.owner {
        if let Some(owner) = param_owner(&resolve_active(&TypeAnn::Named(mark.clone()))) {
            *mark = owner.to_string();
        }
    }
    let mark = found.owner.as_ref().map(|(mark, _)| mark.as_str());
    let buffer = mark.and_then(byte_index::mark_sentinel).or_else(|| {
        let of = byte_index::param_sentinel;
        byte_index::with_receiver_type(value, ir, types, receiver_types, of)
    });
    if let Some(buffer) = buffer {
        found.owner = Some((buffer, None));
    }
    found
}

/// The expressions which can give `node` its value. A block of more than one
/// statement may bind the names of its tail, and so may an arm with a name: such
/// a value stands for itself.
fn values_of<'a>(node: &'a ast::Node, out: &mut Vec<&'a ast::Node>) {
    use ast::Node as N;
    match node {
        N::Paren(inner, _) | N::Ref { inner, .. } => values_of(inner, out),
        N::Block { stmts, .. } if stmts.len() == 1 => values_of(&stmts[0], out),
        N::If {
            then_branch,
            else_branch: Some(other),
            ..
        } if then_branch.len() == 1 && other.len() == 1 => {
            values_of(&then_branch[0], out);
            values_of(&other[0], out);
        }
        N::Match { arms, .. } if arms.iter().all(|arm| binds_nothing(&arm.pattern)) => {
            for arm in arms {
                values_of(&arm.body, out);
            }
        }
        _ => out.push(node),
    }
}

fn binds_nothing(pattern: &ast::Pattern) -> bool {
    let mut names = Vec::new();
    collect_pattern_bindings(pattern, &mut names);
    names.is_empty()
}
