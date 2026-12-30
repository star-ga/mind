// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `q.name` names the std definition under `mindc test` of one file.
//!
//! The parser folds `detmath.log(..)` to `log(..)` and `json.MAX_DEPTH` to `MAX_DEPTH`, so a
//! function or a binding of that name in the file answered for std. A project binds these
//! references by their span (`imports.rs`); one file alone has no owner to bind them to, so
//! the reference takes the std definition's owned name here.

use std::collections::{BTreeSet, HashMap};

use crate::ast::{Literal, Module, Node, Span};
use crate::eval::closures::node_children_mut;
use crate::eval::eval_owned_symbol;

use super::imports::EvalSupport;
use super::std_import_fns::resolve_std_import_fns;
use super::top_level;

/// The std items of `module` (see [`resolve_std_import_fns`]), with the file's qualified
/// references to them bound.
pub(super) fn resolve(
    module: &mut Module,
    program: &str,
    support: Option<&EvalSupport>,
) -> Result<Vec<Node>, String> {
    // `math.exp` is the function of the std module that gives it, before a name is bound.
    #[cfg(feature = "cross-module-imports")]
    if let Some(named) = crate::number_fns::of_std::named(module) {
        *module = named;
    }
    let std_items = resolve_std_import_fns(module, program, support.map(|s| &s.project_std))?;
    if support.is_none_or(|s| s.entry_owner.is_none()) {
        bind(module, &std_items);
    }
    Ok(std_items)
}

/// What a reference is bound by.
struct Binder<'a> {
    /// Per qualified reference, the std modules its qualifier names.
    written: HashMap<Span, Vec<String>>,
    /// The functions the file binds itself, at module scope or in `extern "C"`.
    taken: BTreeSet<String>,
    /// The names of the std functions and constants.
    owned: BTreeSet<&'a str>,
}

impl Binder<'_> {
    /// The owned name of `name` as written at `span`: of the std module that its qualifier names,
    /// else of one that this module gives on, as `log` stands in a part of std.detmath.
    fn target(&self, span: Span, name: &str) -> Option<String> {
        let written = self.written.get(&span)?;
        let only = |modules: &mut dyn Iterator<Item = &String>| {
            let symbols = modules.map(|module| eval_owned_symbol(module, name));
            let mut found = symbols.filter(|symbol| self.owned.contains(symbol.as_str()));
            let first = found.next();
            first.map(|first| found.next().is_none().then_some(first))
        };
        let given = || {
            let given: BTreeSet<String> = written.iter().flat_map(|path| given(path)).collect();
            only(&mut given.iter())
        };
        only(&mut written.iter()).or_else(given).flatten()
    }

    fn walk(&self, node: &mut Node) {
        match node {
            // A call that no file function takes keeps the bare name: the evaluator itself
            // answers some of those (`string_eq`).
            Node::Call { callee, span, .. } if self.taken.contains(callee.as_str()) => {
                if let Some(symbol) = self.target(*span, callee) {
                    *callee = symbol;
                }
            }
            // A constant is read after the locals, so any binding of the name would hide it.
            Node::Lit(Literal::Ident(name), span) => {
                if let Some(symbol) = self.target(*span, name) {
                    *name = symbol;
                }
            }
            Node::FnDef(function, _) => function.body.iter_mut().for_each(|stmt| self.walk(stmt)),
            _ => {}
        }
        node_children_mut(node)
            .into_iter()
            .for_each(|child| self.walk(child));
    }
}

/// The std module `path` and those that it gives on.
#[cfg(feature = "cross-module-imports")]
fn given(path: &str) -> BTreeSet<String> {
    crate::project::stdlib::given_on::with_given([path.to_string()])
}

/// Without the loader of other modules a std module gives only its own names.
#[cfg(not(feature = "cross-module-imports"))]
fn given(path: &str) -> BTreeSet<String> {
    BTreeSet::from([path.to_string()])
}

fn bind(module: &mut Module, std_items: &[Node]) {
    let mut by_word: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut taken = BTreeSet::new();
    for item in top_level::refs(&module.items) {
        match item {
            Node::Import { path, alias, .. } if path.len() == 2 && path[0] == "std" => {
                let dotted = path.join(".");
                for word in [&dotted, &path[1]].into_iter().chain(alias.as_ref()) {
                    let named = by_word.entry(word.clone()).or_default();
                    named.insert(dotted.clone());
                }
            }
            Node::FnDef(function, _) => {
                taken.insert(function.name.clone());
            }
            Node::ExternBlock { fns, .. } => taken.extend(fns.iter().map(|f| f.name.clone())),
            _ => {}
        }
    }
    let written = module
        .spelling
        .call_qualifiers
        .iter()
        .filter_map(|(span, word)| {
            let named = by_word.get(&word.replace("::", "."))?;
            Some((*span, named.iter().cloned().collect()))
        })
        .collect();
    let owned = std_items
        .iter()
        .filter_map(|item| match item {
            Node::FnDef(function, _) => Some(function.name.as_str()),
            Node::Const { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let binder = Binder {
        written,
        taken,
        owned,
    };
    module.items.iter_mut().for_each(|item| binder.walk(item));
}
