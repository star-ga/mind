// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `print(..)`, `assert(..)`, `return(..)`, `break(..)` and `continue(..)` where a statement
//! stands are statements of the language, also in a program that has a function of that name.
//! The function was not called there and nothing said so, so such a statement is refused. The
//! declaration alone is right, and so is a call where a value is read.
//!
//! The function is one that the statement can see: of the file, or declared by a function or a
//! block around the statement; or one that an import of the file gives. A method is called behind
//! a `.` and is none of them. For a `print` or an `assert` the arguments decide: where the
//! function of the program cannot take them, or where they are not seen to fit the function of an
//! import, the statement stands and gets a warning.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeMap;

use super::Refusal;
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use crate::diagnostics::STATEMENT_WORD_CODE;
use crate::type_checker::array_lengths::array_control_flow::is_integer;
use crate::type_checker::nerve_walk::for_each_child;

/// The words that the message ends with; `mindc test` knows the refusal by them.
const RENAME: &str = "rename the function";

/// The words of this rule.
const WORDS: [&str; 5] = ["print", "assert", "return", "break", "continue"];

/// The functions with such a name that a statement can see, each with the types of its parameters;
/// none for an `extern` function.
type Seen<'a> = BTreeMap<&'a str, Option<Vec<&'a TypeAnn>>>;

/// The word and the place of a statement that begins with a word of this rule.
fn statement(node: &Node) -> Option<(&'static str, Span)> {
    match node {
        Node::Print { span, .. } => Some(("print", *span)),
        Node::Assert { span, .. } => Some(("assert", *span)),
        Node::Return { span, .. } => Some(("return", *span)),
        Node::Break { span } => Some(("break", *span)),
        Node::Continue { span } => Some(("continue", *span)),
        _ => None,
    }
}

/// Is the word written like a call? `assert x` and `return x` have one reading and stay.
fn like_a_call(src: &str, span: Span, word: &str) -> bool {
    let behind = src.get(span.start()..).and_then(|s| s.strip_prefix(word));
    behind.is_some_and(|s| s.trim_start_matches([' ', '\t']).starts_with('('))
}

/// The written name of a function: inside of a function, the name pass puts `__in<n>` behind a
/// name that another function has.
fn written(name: &str, inner: bool) -> &str {
    let number = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    match name.rsplit_once("__in") {
        Some((own, n)) if inner && number(n) => own,
        _ => name,
    }
}

fn children(node: &Node) -> Vec<&Node> {
    let mut all = Vec::new();
    for_each_child(node, &mut |child| all.push(child));
    all
}

/// Visit `nodes` and all below them, each with the names of the functions that it can see: those
/// of the list it stands in and of the lists around. A declaration in another function or in a
/// `module` block beside it is not seen. A method is none of them.
fn scan<'a>(
    nodes: &[&'a Node],
    around: &Seen<'a>,
    inner: bool,
    visit: &mut impl FnMut(&'a Node, &Seen<'a>),
) {
    let mut seen = around.clone();
    for &node in nodes {
        match node {
            Node::FnDef(function, _) => {
                let types = function.params.iter().map(|param| &param.ty);
                seen.insert(written(&function.name, inner), Some(types.collect()));
            }
            Node::ExternBlock { fns, .. } => {
                seen.extend(fns.iter().map(|f| (f.name.as_str(), None)));
            }
            _ => {}
        }
    }
    seen.retain(|name, _| WORDS.contains(name));
    for &node in nodes {
        visit(node, &seen);
        match node {
            Node::FnDef(..) => scan(&children(node), &seen, true, visit),
            Node::ImplBlock { methods, .. } => {
                for method in methods {
                    visit(method, &seen);
                    scan(&children(method), &seen, true, visit);
                }
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                scan(&[&**cond], &seen, inner, visit);
                let then: Vec<&Node> = then_branch.iter().collect();
                scan(&then, &seen, inner, visit);
                let other: Vec<&Node> = else_branch.iter().flatten().collect();
                scan(&other, &seen, inner, visit);
            }
            _ => scan(&children(node), &seen, inner, visit),
        }
    }
}

/// The parameter types of the function `name` that an import of the file gives.
#[cfg(feature = "cross-module-imports")]
fn imported(module: &Module, name: &str) -> Option<Vec<TypeAnn>> {
    use crate::project::active_module_table as table;
    let imports = |item: &Node| matches!(item, Node::Import { .. });
    let owner = crate::qualified_enums::current_module_path();
    let owner = owner.as_deref();
    if !module.items.iter().any(imports) || table::only_unshown(owner, name) {
        return None;
    }
    table::lookup_visible_fn(owner, name).map(|function| function.param_types)
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported(_module: &Module, _name: &str) -> Option<Vec<TypeAnn>> {
    None
}

fn is_text(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Named(name) if matches!(name.as_str(), "str" | "string" | "String"))
}

/// Does the text of `arg` show a value of the type `ty`?
fn is_of(arg: &Node, ty: &TypeAnn) -> bool {
    match arg {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_of(inner, ty),
        Node::Lit(Literal::Int(_), _) => is_integer(ty),
        Node::Lit(Literal::Float(_), _) => {
            matches!(ty, TypeAnn::ScalarF32 | TypeAnn::ScalarF64)
        }
        Node::Lit(Literal::Str(_), _) => is_text(ty),
        Node::Logical { .. } => matches!(ty, TypeAnn::ScalarBool),
        Node::Binary { op, left, .. } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => is_of(left, ty),
            _ => matches!(ty, TypeAnn::ScalarBool),
        },
        _ => false,
    }
}

/// Does the text of `arg` show a value that a place of the type `ty` never takes? An alias, a
/// record or a type parameter tells nothing, and a whole number fits a float place.
fn is_other(arg: &Node, ty: &TypeAnn) -> bool {
    let float = matches!(ty, TypeAnn::ScalarF32 | TypeAnn::ScalarF64);
    if !(float || is_text(ty) || is_integer(ty) || matches!(ty, TypeAnn::ScalarBool)) {
        return false;
    }
    let of = |ty: TypeAnn| is_of(arg, &ty);
    let whole = of(TypeAnn::ScalarI64);
    let text = of(TypeAnn::Named("String".to_string()));
    let seen = whole || text || of(TypeAnn::ScalarF64) || of(TypeAnn::ScalarBool);
    // A bool is a number to an integer place, as `1 == 1` to an `i64`.
    let taken = is_of(arg, ty) || (whole && float) || (is_integer(ty) && of(TypeAnn::ScalarBool));
    seen && !taken
}

/// Can the statement `node` be the call of a function with the parameters `types`? `fit` judges
/// one argument. A `return`, a `break` and a `continue` leave the code, so no call of them is
/// meant to go on: they always can.
fn fits(node: &Node, types: &[&TypeAnn], fit: impl Fn(&Node, &TypeAnn) -> bool) -> bool {
    let message = match node {
        Node::Assert { msg, span, .. } => msg
            .as_ref()
            .map(|text| Node::Lit(Literal::Str(text.clone()), *span)),
        _ => None,
    };
    let args: Vec<&Node> = match node {
        Node::Print { args, .. } => args.iter().collect(),
        Node::Assert { cond, .. } => std::iter::once(&**cond).chain(&message).collect(),
        _ => return true,
    };
    args.len() == types.len() && args.iter().zip(types).all(|(arg, ty)| fit(arg, ty))
}

/// Each statement of `module` that looks like a call of a function of the program, or a warning
/// for it.
pub(super) fn refusals(module: &Module, src: &str) -> Vec<Refusal> {
    let items: Vec<&Node> = module.items.iter().collect();
    let mut found = Vec::new();
    scan(&items, &Seen::new(), false, &mut |node, own| {
        let Some((word, span)) = statement(node) else {
            return;
        };
        if !like_a_call(src, span, word) {
            return;
        }
        let (owner, meant) = match (own.get(word), imported(module, word)) {
            (Some(None), _) => ("the program", true),
            (Some(Some(types)), _) => {
                let fit = |arg: &Node, ty: &TypeAnn| !is_other(arg, ty);
                ("the program", fits(node, types, fit))
            }
            (None, Some(types)) => {
                let types: Vec<&TypeAnn> = types.iter().collect();
                ("an import", fits(node, &types, is_of))
            }
            (None, None) => return,
        };
        let said = "here is the statement of the language, so the function";
        let (code, message) = match meant {
            true => (
                "E2001",
                format!("`{word}(..)` {said} `{word}` of the program is not called: {RENAME}"),
            ),
            false => (
                STATEMENT_WORD_CODE,
                format!("`{word}(..)` {said} `{word}` of {owner} is not called"),
            ),
        };
        found.push(Refusal {
            code,
            message,
            help: RENAME,
            span,
        });
    });
    found
}
