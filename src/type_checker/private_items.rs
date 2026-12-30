// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An item without `pub` is an item of its own file. A program that uses one of another file, where
//! nothing else has the name, gets the value of that item in this release, and the warning
//! `private_item` at the first use of each name. Where std or the runtime has the name too, a call
//! means that one and never the private one, but for the names that came after 0.10.8
//! (`LATE_RUNTIME_FNS`). There, and on each built-in name (`max`, `min`, `floor`), the function of the
//! program keeps its calls, as in 0.10.8, with the warning. Where several files have such a function,
//! no call of another file means one of them (`E2003`): on a built-in name it means the built-in.
//
// shortcut: the head of `F { .. }`, an alias of another file, is the struct behind it here, so only
// a type annotation names that alias; upgrade when the tree keeps the written head. Rust today; the
// MIND replacement is the name pass of the self-hosted front end.

mod passed_over;

use std::collections::BTreeSet;

use super::nerve_walk::walk;
use super::resolve::{io_calls, is_builtin_fn};
use crate::ast::{Literal, Module, Node, Pattern, SourceSpelling, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, PRIVATE_ITEM_CODE, Severity};
use crate::eval::callees::Callees;
use crate::number_fns;
use crate::project::active_module_table::{self as table, QualifiedFn, owned_consts};
use crate::project::link_names::hides_private;
use crate::project::module_table::ModuleTable;
use crate::project::program_names::std_answers;
use crate::qualified_enums::canonical_module;
use crate::test::std_import_fns::std_link_set::{AMBIENT_STD, LATE_RUNTIME_FNS};

/// Is `name` an item without `pub` of `of`, a module of the program? A name that stands `as_type` is
/// no function and no constant.
fn kept(of: &str, name: &str, as_type: bool) -> bool {
    !of.starts_with("std.")
        && (!as_type && table::with(|t| t.is_some_and(|t| t.is_unshown(of, name)))
            || crate::ir::with_global_enums(|g| g.qualified.is_private(&format!("{of}.{name}"))))
}

/// The names that the file gives to its items and to its values.
fn own_names(items: &[Node]) -> BTreeSet<&str> {
    fn of_pattern<'a>(pattern: &'a Pattern, out: &mut BTreeSet<&'a str>) {
        match pattern {
            Pattern::Ident(name) => _ = out.insert(name),
            Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| of_pattern(p, out)),
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, p)| of_pattern(p, out));
            }
            Pattern::Tuple(parts) => parts.iter().for_each(|p| of_pattern(p, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for item in items {
        walk(item, &mut |node| match node {
            Node::FnDef(f, _) => {
                out.insert(f.name.as_str());
                out.extend(f.type_params.iter().map(String::as_str));
                out.extend(f.params.iter().map(|p| p.name.as_str()));
            }
            Node::Closure(c, _) => out.extend(c.params.iter().map(|p| p.name.as_str())),
            Node::Let { name, .. }
            | Node::Const { name, .. }
            | Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. }
            | Node::For { var: name, .. }
            | Node::ForEach { var: name, .. } => _ = out.insert(name),
            Node::LetTuple { names, .. } => out.extend(names.iter().map(String::as_str)),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.as_str())),
            Node::Match { arms, .. } => {
                arms.iter()
                    .for_each(|arm| of_pattern(&arm.pattern, &mut out));
            }
            _ => {}
        });
    }
    out
}

/// A name that a program writes.
struct Written<'a> {
    /// The word before the name.
    word: Option<&'a str>,
    name: &'a str,
    span: Span,
    /// Does it stand where only a type can? A value can be a type too, as in `S.new()`.
    as_type: bool,
}

/// The name of `path`: with a variant behind it, it is the enum.
fn written(path: &str, span: Span, as_type: bool) -> Written<'_> {
    let (head, as_type) = match path.split_once("::") {
        Some((head, _)) => (head, true),
        None => (path, as_type),
    };
    let (word, name) = match head.rsplit_once('.') {
        Some((word, name)) => (Some(word), name),
        None => (None, head),
    };
    Written {
        word,
        name,
        span,
        as_type,
    }
}

/// Give `f` each name that the type `ty` writes.
fn of_type<'a>(ty: &'a TypeAnn, span: Span, f: &mut dyn FnMut(Written<'a>)) {
    match ty {
        TypeAnn::Named(name) => f(written(name, span, true)),
        TypeAnn::Slice { element: part, .. }
        | TypeAnn::Array { element: part, .. }
        | TypeAnn::Ref { target: part, .. } => of_type(part, span, f),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter().for_each(|part| of_type(part, span, f));
        }
        _ => {}
    }
}

/// Give `f` the enum of each variant that `pattern` writes with it.
fn of_pattern<'a>(pattern: &'a Pattern, span: Span, f: &mut dyn FnMut(Written<'a>)) {
    match pattern {
        Pattern::EnumVariant { path, args } => {
            path.contains("::").then(|| f(written(path, span, true)));
            args.iter().for_each(|part| of_pattern(part, span, f));
        }
        Pattern::EnumStruct { path, fields } => {
            path.contains("::").then(|| f(written(path, span, true)));
            fields
                .iter()
                .for_each(|(_, part)| of_pattern(part, span, f));
        }
        Pattern::Tuple(parts) => parts.iter().for_each(|part| of_pattern(part, span, f)),
        _ => {}
    }
}

/// Give `f` each name of `node` itself, without its parts: a call, a literal, a value, the types
/// that it writes and the variants of its patterns.
fn used<'a>(node: &'a Node, f: &mut dyn FnMut(Written<'a>)) {
    match node {
        Node::StructLit { name, span, .. } => f(written(name, *span, true)),
        Node::Call {
            callee: path, span, ..
        }
        | Node::Lit(Literal::Ident(path), span) => f(written(path, *span, false)),
        Node::Let {
            ann: Some(ty),
            span,
            ..
        }
        | Node::Const {
            ty: Some(ty), span, ..
        }
        | Node::TypeAlias {
            target: ty, span, ..
        }
        | Node::As { ty, span, .. } => of_type(ty, *span, f),
        Node::FnDef(def, span) => {
            def.params.iter().for_each(|p| of_type(&p.ty, p.span, f));
            def.ret_type.iter().for_each(|ty| of_type(ty, *span, f));
        }
        Node::Closure(def, span) => {
            def.params.iter().for_each(|p| of_type(&p.ty, p.span, f));
            def.ret_type.iter().for_each(|ty| of_type(ty, *span, f));
        }
        Node::StructDef { fields, span, .. } => {
            fields.iter().for_each(|part| of_type(&part.ty, *span, f));
        }
        Node::EnumDef { variants, span, .. } => {
            let parts = variants.iter().flat_map(|v| &v.payload);
            parts.for_each(|ty| of_type(ty, *span, f));
        }
        Node::Match { arms, .. } => {
            (arms.iter()).for_each(|arm| of_pattern(&arm.pattern, arm.span, f));
        }
        _ => {}
    }
}

/// The module of the reference at `span` to `name`, where the program writes one before it.
fn named_owner(span: Span, name: &str) -> Option<String> {
    match table::lookup_qualified_fn(span, name) {
        QualifiedFn::Found(owner, _) => Some(owner),
        _ => table::qualified_owner(span)?,
    }
}

/// Has `module` the item `name`, and is it a function? With `as_type` only a type is asked for.
fn has(module: &str, name: &str, as_type: bool) -> Option<bool> {
    let function = |t: &ModuleTable| {
        let found = t.get(module)?;
        Some(found.exported_fns.iter().any(|f| f.name == name))
    };
    let function = !as_type && table::with(|t| t.and_then(function)) == Some(true);
    let of_type = || {
        let source = format!("{module}.{name}");
        crate::ir::with_global_enums(|g| g.qualified.is_declared(&source))
    };
    let value = || !as_type && table::exports(module, name) == Some(true);
    let known = function || value() || of_type();
    known.then_some(function)
}

/// The module of the program that declares what `name` means behind `word`: that of the item
/// `use a.name`, the one of the function that a call takes, the one import that has the name, else,
/// for a bare name, the one file of the program that has it.
fn owner_of(of: &Written<'_>, imports: &[String]) -> Option<String> {
    let name = of.name;
    let has = |module: &str| has(module, name, of.as_type);
    let one = |mut found: Vec<&String>| found.pop().filter(|_| found.is_empty()).cloned();
    if let Some(word) = of.word {
        let of = |m: &&String| *m == word || m.rsplit('.').next() == Some(word);
        let named = imports.iter().filter(of);
        return one(named.filter(|m| has(m).is_some()).collect());
    }
    let items = imports.iter().filter_map(|path| path.rsplit_once('.'));
    let mut items = items.filter(|(module, item)| *item == name && has(module).is_some());
    if let Some((module, _)) = items.next() {
        return Some(module.to_string());
    }
    let here = crate::qualified_enums::current_module_path();
    let function = || table::lookup_visible_fn_owned(here.as_deref(), name);
    if let Some((owner, _)) = (!of.as_type).then(function).flatten() {
        return owner;
    }
    // A function that no call takes here hides behind a name of the language.
    let found: Vec<&String> = imports.iter().filter(|m| has(m).is_some()).collect();
    if !found.is_empty() {
        return one(found).filter(|module| has(module) == Some(false));
    }
    let constant = || owned_consts::lone_owner(name);
    crate::ir::with_global_enums(|g| g.qualified.lone_owner(name))
        .or_else(|| (!of.as_type).then(constant).flatten())
}

/// The name of `item`, a declaration without `pub`, and whether it is a type.
fn private<'a>(item: &'a Node, spelling: &SourceSpelling) -> Option<(&'a str, bool)> {
    match item {
        Node::FnDef(f, _) if !f.is_pub => Some((&f.name, false)),
        Node::StructDef { name, is_pub, .. } | Node::EnumDef { name, is_pub, .. } if !is_pub => {
            Some((name, true))
        }
        Node::Const { name, .. } if !spelling.is_pub(item) => Some((name, false)),
        Node::TypeAlias { name, .. } if !spelling.is_pub(item) => Some((name, true)),
        _ => None,
    }
}

/// The first use outside of its `module` block of each item that the block declares without `pub`.
fn of_blocks(module: &Module) -> Vec<(&str, Span)> {
    let items = &module.items;
    let mut found = Vec::new();
    for (at, block) in items.iter().enumerate() {
        let Node::Block { stmts, .. } = block else {
            continue;
        };
        let kept = stmts
            .iter()
            .filter_map(|item| private(item, &module.spelling));
        let mut kept: BTreeSet<(&str, bool)> = kept.collect();
        let others = items.iter().enumerate().filter(|(other, _)| *other != at);
        for (_, item) in others {
            if kept.is_empty() {
                break;
            }
            let own = own_names(std::slice::from_ref(item));
            walk(item, &mut |node| {
                used(node, &mut |of| {
                    let mut take = |is_type| kept.remove(&(of.name, is_type));
                    if !own.contains(of.name) && (take(true) || !of.as_type && take(false)) {
                        found.push((of.name, of.span));
                    }
                });
            });
        }
    }
    found
}

/// Does the compiler answer a call of `name` that no function of the program takes?
fn of_compiler(name: &str) -> bool {
    is_builtin_fn(name) || number_fns::find(name).is_some() || io_calls::is_name(name)
}

/// The files of the program that have a function `name`, when each has it without `pub` and neither
/// std nor the compiler answers the name. One function alone keeps its calls on a built-in name.
fn kept_by_all(name: &str) -> Vec<String> {
    // A function of std counts where the file sees its module, and a late one of the runtime
    // stands behind a function of the program.
    let of_std = |module: &str| {
        let sees = AMBIENT_STD.contains(&module) || table::std_in_sight(module);
        module.starts_with("std.") && sees && !LATE_RUNTIME_FNS.contains(&name)
    };
    let all = table::with(|t| {
        let t = t?;
        let all = t.exported_fn_candidate_refs(name);
        let mut all: Vec<&str> = all.into_iter().map(|(module, _)| module).collect();
        all.retain(|module| !module.starts_with("std.") || of_std(module));
        let kept = |module: &&str| !module.starts_with("std.") && t.is_unshown(module, name);
        let kept = all.iter().all(kept);
        kept.then(|| all.into_iter().map(str::to_string).collect())
    });
    let all: Vec<String> = all.unwrap_or_default();
    let built_in = all.len() > 1 && of_compiler(name);
    match all.is_empty() || built_in || hides_private(name, |_| false) || std_answers(name) {
        true => Vec::new(),
        false => all,
    }
}

/// The method calls of `module` that take a function `<type>_<method>` without `pub` of another file,
/// with its name and the modules that have it: more than one where no single one is meant.
/// `functions` are those of the file, and `own` are all of its names.
fn of_methods(
    module: &Module,
    functions: &BTreeSet<String>,
    own: &BTreeSet<&str>,
) -> Vec<(String, Vec<String>, Span)> {
    let ends = |method: &str| {
        let end = format!("_{method}");
        table::with(|t| t.is_some_and(|t| t.any_unshown(|name| name.ends_with(&end))))
    };
    let mut calls = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::MethodCall { method, span, .. } = node {
                ends(method).then(|| calls.push((method.as_str(), *span)));
            }
        });
    }
    if calls.is_empty() {
        return Vec::new();
    }
    let _types = super::MethodRecvGuard::install(module);
    let here = crate::qualified_enums::current_module_path();
    let calls = calls.into_iter().filter_map(|(method, span)| {
        // A list has no record behind it: only the late names of std.vec can mean the program there.
        let late = || LATE_RUNTIME_FNS.contains(&&*format!("vec_{method}"));
        let of = super::method_receiver_type(span).or_else(|| late().then(|| "vec".to_string()))?;
        let name = format!("{}_{method}", of.to_lowercase());
        // A function of the program stands before a late one of the runtime, also as a method.
        let of_std = !LATE_RUNTIME_FNS.contains(&name.as_str())
            && Callees::std_params_of(&of, method, |name| own.contains(name)).is_some();
        if functions.contains(&name) || of_std {
            return None;
        }
        let owner = table::lookup_visible_fn_owned(here.as_deref(), &name);
        let owners = match owner.and_then(|(owner, _)| owner) {
            Some(owner) if kept(&owner, &name, false) => vec![owner],
            Some(_) => Vec::new(),
            None => kept_by_all(&name),
        };
        (!owners.is_empty()).then_some((name, owners, span))
    });
    calls.collect()
}

/// `a`, or "`a` and `b`": the files `of` as a message writes them.
fn files(of: &[String]) -> String {
    let names = of
        .iter()
        .map(|of| format!("`{}`", of.trim_start_matches("crate.")));
    names.collect::<Vec<_>>().join(" and ")
}

/// Warn of each item without `pub` of another file or of a block that `module` uses, and refuse a
/// call that several such functions could take.
pub(super) fn check(
    module: &Module,
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Diagnostic>,
) {
    let here = crate::qualified_enums::current_module_path();
    if here.is_some_and(|path| path.starts_with("std.")) {
        return;
    }
    let mut say = |text: String, span: Span, call: bool| {
        let (severity, code, later) = match call {
            true => (Severity::Error, "E2003", ""),
            false => (
                Severity::Warning,
                PRIVATE_ITEM_CODE,
                "; release 0.11 refuses this use",
            ),
        };
        let text = format!("{text}: write `pub` before it there{later}");
        errors.push(Diagnostic {
            severity,
            ..super::diag_from_span(src, file, text, span, code)
        });
    };
    for (name, span) in of_blocks(module) {
        let text = format!("`{name}` has no `pub`, so it is an item of its `module` block only");
        say(text, span, false);
    }
    let imports = crate::qualified_enums::module_imports(module);
    let of_program = imports.iter().map(|path| canonical_module(path));
    let imports: Vec<String> = of_program
        .filter(|p| !p.starts_with("crate.std."))
        .collect();
    let of_table = |t: &ModuleTable| t.has_unshown() || passed_over::is_possible(t);
    if !table::with(|t| t.is_some_and(of_table))
        && !crate::ir::with_global_enums(|g| g.qualified.has_private())
    {
        return;
    }
    let own = own_names(&module.items);
    // A parameter or a `let` in one function hides no call in another one.
    let (free, mut functions) = (crate::project::free_names(module), BTreeSet::new());
    number_fns::declared(&module.items, &mut functions);
    let of_many = |name: &str, all: &[String]| {
        let all = files(all);
        format!("`{name}` has no `pub` in {all}, so no other file calls it")
    };
    for (name, of, span) in of_methods(module, &functions, &own) {
        let one = files(&of);
        match of.len() {
            1 => say(
                format!("`{name}` of {one} has no `pub`, so it is a function of that file only"),
                span,
                false,
            ),
            _ => say(of_many(&name, &of), span, true),
        }
    }
    let (mut asked, mut seen) = (BTreeSet::new(), BTreeSet::new());
    let mut passed = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            used(node, &mut |of| {
                let (name, span) = (of.name, of.span);
                // `Shape::Dot(1)` stands as a call too: it is a use of the type.
                let is_call = !of.as_type && matches!(node, Node::Call { .. });
                let own = match is_call {
                    true => functions.contains(name) || !free.contains(&(None, name)),
                    false => own.contains(name),
                };
                let own = of.word.is_none() && own;
                let owner = named_owner(span, name);
                if owner.is_none() && (own || !asked.insert((of.word, name, of.as_type, is_call))) {
                    return;
                }
                let all = match owner.or_else(|| owner_of(&of, &imports)) {
                    Some(owner) if kept(&owner, name, of.as_type) => vec![owner],
                    None if of.word.is_none() && is_call => kept_by_all(name),
                    _ => Vec::new(),
                };
                if all.is_empty() && of.word.is_none() && is_call {
                    passed.extend(passed_over::text(name).map(|text| (text, span)));
                }
                if all.is_empty() || !seen.insert((all.clone(), name)) {
                    return;
                }
                let one = files(&all);
                let text = match all.len() {
                    1 => format!(
                        "`{name}` of {one} has no `pub`, so it is an item of that file only"
                    ),
                    _ => of_many(name, &all),
                };
                say(text, span, all.len() > 1);
            });
        });
    }
    for (text, span) in passed {
        errors.push(Diagnostic {
            severity: Severity::Warning,
            ..super::diag_from_span(src, file, text, span, PRIVATE_ITEM_CODE)
        });
    }
}
