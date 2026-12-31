// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The read of a function whose result is a number and that ends with a mutator: refused in one
//! file, across the files of a project, and for a call that is written as a method.

#[cfg(feature = "cross-module-imports")]
use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{self, Literal, Span};
use crate::diagnostics::NO_VALUE_CODE;
use crate::eval::string_equality::tail::Ends;
use crate::eval::struct_resolver::{FieldAccessTypes, build_field_access_types};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::io_calls::is_unit;
use crate::type_checker::lowering_refusals::{Refusal, is_collecting, read_of_no_value, report};
use crate::type_checker::nerve_walk;

#[cfg(feature = "cross-module-imports")]
use super::mutator;
use super::{
    ends_with, is_number, left_over, open_mutator, own_mutators, stores_at_end, written_back,
};

#[path = "rebound_lets.rs"]
pub(super) mod rebound;

/// The types that [`target`] asks for, of the receivers of methods: none in a module without one.
pub(super) fn receivers(module: &ast::Module) -> FieldAccessTypes {
    let method = |node: &ast::Node| matches!(node, ast::Node::MethodCall { .. });
    match module
        .items
        .iter()
        .any(|item| nerve_walk::any(item, &method))
    {
        true => build_field_access_types(module),
        false => FieldAccessTypes::default(),
    }
}

/// The function that `node` calls: by its name, or as a method of the record of its receiver.
pub(super) fn target(node: &ast::Node, types: &FieldAccessTypes) -> Option<(String, Span)> {
    match node {
        ast::Node::Call { callee, span, .. } => Some((callee.clone(), *span)),
        ast::Node::MethodCall { method, span, .. } => {
            let of = types.get(span)?;
            let of = of.rsplit('.').next().unwrap_or(of);
            Some((format!("{}_{}", of.to_lowercase(), method), *span))
        }
        _ => None,
    }
}

#[cfg(feature = "cross-module-imports")]
use crate::project::active_module_table as table;

/// One file alone: no other file has a function.
#[cfg(not(feature = "cross-module-imports"))]
mod table {
    pub(super) fn any_unread_end() -> bool {
        false
    }
    pub(super) fn unread_end(_: &str, _: Option<&str>, _: bool) -> bool {
        false
    }
}

/// The calls that end a function of a file that gives a number: `!@module@name` for each. The
/// module table closes them, with the stores that it reads itself.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn unread_ends(ast: &ast::Module) -> Vec<(String, String)> {
    let aliases = LocalTypeAliases::new(&ast.items);
    let qualified = qualifiers(ast);
    // Made only for a method call that ends a function, and for a function without a result type.
    let (types, own, open) = (OnceCell::new(), OnceCell::new(), Ends::of(ast));
    let mut defs = Vec::new();
    functions(&ast.items, &mut defs);
    let mut parts = BTreeSet::new();
    for (name, def) in defs {
        let result = def.ret_type.as_ref().map(|ty| aliases.resolve(ty));
        let own = || own.get_or_init(|| own_mutators(ast, false));
        if result.is_none() && open_mutator(def, own(), &open) {
            // It gives a value on some way only (`UNREAD_SOME`).
            parts.insert((name.clone(), "?".to_string()));
        }
        if !result.is_some_and(|ty| is_number(&ty)) {
            continue;
        }
        // Every way that ends the body is visited: the answer is collected, not given.
        let ends = RefCell::new(Vec::new());
        ends_with(
            def.body.last(),
            &|node| {
                match node {
                    ast::Node::MethodCall { .. } if mutator(node).is_some() => {}
                    node => {
                        let found = match node {
                            ast::Node::Call { callee, span, .. } => Some((callee.clone(), *span)),
                            ast::Node::MethodCall { .. } => {
                                target(node, types.get_or_init(|| build_field_access_types(ast)))
                            }
                            _ => None,
                        };
                        if let Some((callee, span)) = found {
                            let written = qualified.get(&(span.start(), span.end()));
                            let written = written.copied().unwrap_or_default();
                            ends.borrow_mut().push(format!("!@{written}@{callee}"));
                        }
                    }
                }
                false
            },
            false,
        );
        parts.extend(
            ends.into_inner()
                .into_iter()
                .map(|part| (name.clone(), part)),
        );
    }
    parts.into_iter().collect()
}

/// The functions of a file under the names that they are called by: a method of an impl is
/// `type_method`.
pub(crate) fn functions<'a>(items: &'a [ast::Node], out: &mut Vec<(String, &'a ast::FnDefData)>) {
    for item in items {
        match item {
            ast::Node::FnDef(def, _) => out.push((def.name.clone(), def)),
            ast::Node::Block { stmts, .. } => functions(stmts, out),
            ast::Node::ImplBlock {
                type_name, methods, ..
            } => {
                for method in methods {
                    if let ast::Node::FnDef(def, _) = method {
                        let name = format!("{}_{}", type_name.to_lowercase(), def.name);
                        out.push((name, def));
                    }
                }
            }
            _ => {}
        }
    }
}

/// The module that is written before a called name, by the place of the call.
fn qualifiers(module: &ast::Module) -> BTreeMap<(usize, usize), &str> {
    (module.spelling.call_qualifiers.iter())
        .map(|(at, written)| ((at.start(), at.end()), written.as_str()))
        .collect()
}

/// A function that ends with a call of one of `names` is one of them: on each of its ways with
/// no line that returns a value (`every`), or on some way.
fn chain(
    defs: &[(String, &ast::FnDefData)],
    names: &mut BTreeSet<String>,
    every: bool,
    calls: &dyn Fn(&ast::Node, &BTreeSet<String>) -> bool,
) {
    let returns = |n: &ast::Node| matches!(n, ast::Node::Return { value: Some(_), .. });
    // One pass runs also with no name: a call of another file may be the first.
    let mut known = usize::MAX;
    while known != names.len() {
        known = names.len();
        for (name, def) in defs {
            if ends_with(def.body.last(), &|node| calls(node, names), every)
                && !(every && def.body.iter().any(|s| nerve_walk::any(s, &returns)))
            {
                names.insert(name.clone());
            }
        }
    }
}

/// Refuse each call whose value is read and that reaches a function of `names`, or one of another
/// file that gives no value; warn where only some way of the function gives none. A call that is
/// a statement drops the value.
pub(crate) fn refuse_reads(module: &ast::Module, names: BTreeSet<String>, more: BTreeSet<String>) {
    crate::type_checker::local_qualifier::tell_stops(module);
    let some = &some_way_stores(module, &names) | &more;
    if names.is_empty() && some.is_empty() && !table::any_unread_end() {
        return;
    }
    let (refused, doubted) = value_reads(module, names, some, &table::unread_end);
    for (name, span) in refused {
        read_of_no_value(&name, span);
    }
    for (name, span) in doubted {
        warn_read(&name, span);
    }
}

/// A warning where refusals are read; a lowering that collects nothing says nothing.
fn warn_read(name: &str, span: Span) {
    if is_collecting() {
        let message = format!(
            "`{name}(...)` may give no value here: a way of the function ends with a mutation of \
             a collection, and a call that takes it reads a number that no line gives"
        );
        report(Refusal {
            code: NO_VALUE_CODE,
            message,
            help: "write the value of the function on a line of its own after the mutation",
            span,
        });
    }
}

/// The functions that are not of `names` and end with a mutator on some way.
fn some_way_stores(module: &ast::Module, names: &BTreeSet<String>) -> BTreeSet<String> {
    let aliases = LocalTypeAliases::new(&module.items);
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    // Only a function that ends with such a call, or with an assignment of one, can be meant.
    let none = BTreeSet::new();
    defs.retain(|(name, def)| {
        !names.contains(name) && stores_at_end(&def.body, Some(&none), false)
    });
    if defs.is_empty() {
        return BTreeSet::new();
    }
    let (own, ends) = (own_mutators(module, true), Ends::of(module));
    let left = |def: &ast::FnDefData| {
        let result = def
            .ret_type
            .as_ref()
            .map(|ty| aliases.resolve_with_imports(ty));
        result.map_or_else(
            || open_mutator(def, &own, &ends),
            |ty| is_number(&ty) && left_over(&def.body, Some(&own), false),
        )
    };
    let found = defs.into_iter().filter(|(_, def)| left(def));
    found.map(|(name, _)| name).collect()
}

/// The functions called and the places of the calls.
pub(crate) type Reads = Vec<(String, Span)>;

/// The calls whose value is read: first those of a function that has no value on each of its
/// ways, then those of one that has none on some way only. `every` and `some` hold the two kinds
/// before the calls are followed; `far` answers for a function of another file, with `true` for
/// one of the second kind too.
pub(crate) fn value_reads(
    module: &ast::Module,
    every: BTreeSet<String>,
    some: BTreeSet<String>,
    far: &dyn Fn(&str, Option<&str>, bool) -> bool,
) -> (Reads, Reads) {
    reads_of(module, (every, some), far, true)
}

/// The reads of the functions `names` of `module` and of those of other files that `far` tells. A
/// function that ends in a call of one of them reads its value.
pub(crate) fn plain_reads(
    module: &ast::Module,
    names: BTreeSet<String>,
    far: &dyn Fn(&str, Option<&str>, bool) -> bool,
) -> Reads {
    let (mut refused, doubted) = reads_of(module, (names, BTreeSet::new()), far, false);
    refused.extend(doubted);
    refused
}

/// [`value_reads`]; with `chained`, a function that ends in such a call is one of them.
fn reads_of(
    module: &ast::Module,
    (mut every, mut some): (BTreeSet<String>, BTreeSet<String>),
    far: &dyn Fn(&str, Option<&str>, bool) -> bool,
    chained: bool,
) -> (Reads, Reads) {
    // The types and the tables below answer for a call, so a file without one pays for this walk alone.
    let is_call =
        |n: &ast::Node| matches!(n, ast::Node::Call { .. } | ast::Node::MethodCall { .. });
    if !module
        .items
        .iter()
        .any(|item| nerve_walk::any(item, &is_call))
    {
        return Default::default();
    }
    let types = receivers(module);
    let aliases = LocalTypeAliases::new(&module.items);
    let qualified = qualifiers(module);
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let declared: BTreeSet<&str> = defs.iter().map(|(name, _)| name.as_str()).collect();
    // A name that is written with its module, or that no line of this file declares, is of
    // another file.
    let none = |name: &str, span: Span, names: &BTreeSet<String>, any: bool| {
        let written = qualified.get(&(span.start(), span.end())).copied();
        if written.is_some() || !declared.contains(name) {
            far(name, written, any)
        } else {
            names.contains(name)
        }
    };
    let call = |node: &ast::Node, names: &BTreeSet<String>, any: bool| {
        target(node, &types).is_some_and(|(name, span)| none(&name, span, names, any))
    };
    some.extend(every.iter().cloned());
    if chained {
        chain(&defs, &mut some, false, &|node, names| {
            call(node, names, true)
        });
        chain(&defs, &mut every, true, &|node, names| {
            call(node, names, false)
        });
    }
    // The functions whose last value goes on to their own readers.
    let passes: BTreeSet<*const ast::FnDefData> = (defs.iter())
        .filter(|(name, _)| some.contains(name))
        .map(|(_, def)| *def as *const ast::FnDefData)
        .collect();
    // `weak`: the calls of a `let` whose name is bound twice.
    let (mut unread, mut weak) = (BTreeSet::new(), BTreeSet::new());
    let (mut refused, mut doubted) = (Vec::new(), Vec::new());
    // A name is read by the function that binds it, so one function after the other.
    for item in &module.items {
        let scopes = match item {
            ast::Node::ImplBlock { methods, .. } => &methods[..],
            item => std::slice::from_ref(item),
        };
        for scope in scopes {
            let (mut lets, mut read) = (Vec::new(), BTreeSet::new());
            nerve_walk::walk(scope, &mut |node| {
                match node {
                    ast::Node::Lit(Literal::Ident(name), _) => {
                        read.insert(name.as_str());
                    }
                    ast::Node::Closure(closure, _) => {
                        read.extend(closure.captures.iter().map(String::as_str));
                    }
                    ast::Node::Let { name, value, .. } => lets.push((name.as_str(), &**value)),
                    ast::Node::FnDef(def, _) => {
                        let result =
                            (def.ret_type.as_ref()).map(|ty| aliases.resolve_with_imports(ty));
                        let unused = result.as_ref().is_none_or(is_unit)
                            || passes.contains(&(&**def as *const ast::FnDefData));
                        drops(&def.body, unused, &mut unread);
                        rebound::doubted_lets(def, &mut weak);
                    }
                    node => {
                        drops_in(node, false, &mut unread);
                        // A store that was written back has the place of its assignment, so
                        // the type there is that of the record: it is no call of its method.
                        if written_back(node).is_some() {
                            let at = node.span();
                            unread.insert((at.start(), at.end()));
                        }
                    }
                }
                if let Some((name, span)) = target(node, &types) {
                    if none(&name, span, &every, false) {
                        refused.push((name, span));
                    } else if none(&name, span, &some, true) {
                        doubted.push((name, span));
                    }
                }
            });
            // Nothing reads a `let` whose name stands nowhere else in its function.
            for (_, value) in lets.iter().filter(|(name, _)| !read.contains(name)) {
                drops_in(value, true, &mut unread);
            }
        }
    }
    let kept = |(_, span): &(String, Span)| !unread.contains(&(span.start(), span.end()));
    refused.retain(kept);
    doubted.retain(kept);
    let (twice, refused): (Vec<_>, Vec<_>) =
        (refused.into_iter()).partition(|(_, span)| weak.contains(&(span.start(), span.end())));
    doubted.extend(twice);
    (refused, doubted)
}

/// Collect the calls in `list` whose value nothing reads; `end`: nothing reads that of `list`.
pub(super) fn drops(list: &[ast::Node], end: bool, unread: &mut BTreeSet<(usize, usize)>) {
    for (at, stmt) in list.iter().enumerate() {
        drops_in(stmt, end || at + 1 < list.len(), unread);
    }
}

pub(super) fn drops_in(node: &ast::Node, unused: bool, unread: &mut BTreeSet<(usize, usize)>) {
    match node {
        ast::Node::Call { span, .. } | ast::Node::MethodCall { span, .. } if unused => {
            unread.insert((span.start(), span.end()));
        }
        ast::Node::Paren(inner, _) => drops_in(inner, unused, unread),
        ast::Node::Block { stmts, .. } | ast::Node::Region { body: stmts, .. } => {
            drops(stmts, unused, unread);
        }
        ast::Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            drops(then_branch, unused || else_branch.is_none(), unread);
            drops(else_branch.as_deref().unwrap_or_default(), unused, unread);
        }
        ast::Node::Match { arms, .. } => {
            for arm in arms {
                drops_in(&arm.body, unused, unread);
            }
        }
        ast::Node::While { body, .. }
        | ast::Node::For { body, .. }
        | ast::Node::ForEach { body, .. } => drops(body, true, unread),
        _ => {}
    }
}
