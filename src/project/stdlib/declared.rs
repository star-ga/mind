// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of the std modules: what a program that uses std has to know of it.
//!
//! A compile knows the names of many modules and runs into the text of few. So the table of a
//! program is made from the declarations, and a body is parsed only by a reader of bodies
//! (`load::bundled_module_ast`).

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use super::STDLIB_MIND_SOURCES;
use super::load::{override_sources, std_source};
use crate::ast::Module;
use crate::project::one_read::Shared;

/// Has no directory of the user a say in the text of std?
pub(crate) fn std_is_bundled() -> bool {
    matches!(override_sources(), Ok(None))
}

/// The declarations of std module `module`, read once per process: each item of its parse, at its
/// place, and of a function with a written result no body. An override is parsed whole: nothing is
/// known about its layout.
pub(crate) fn declared_std_module(module: &str) -> Option<&'static Module> {
    shared_std_module(module).map(|shared| &**shared)
}

/// [`declared_std_module`], for one who keeps it.
pub(crate) fn shared_std_module(module: &str) -> Option<&'static Shared> {
    type Seen = BTreeMap<usize, Option<&'static Shared>>;
    static SEEN: Mutex<Seen> = Mutex::new(BTreeMap::new());
    let source = std_source(module)?;
    // Each text lives as long as the process, so its address names it.
    let at = source.as_ptr() as usize;
    let seen = || SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let known = seen().get(&at).copied();
    known.unwrap_or_else(|| {
        let parsed = match STDLIB_MIND_SOURCES.contains(&(module, source)) {
            true => crate::parser::parse(&without_bodies(source)),
            false => crate::parser::parse(source),
        };
        let read = parsed.ok().map(|m| &*Box::leak(Box::new(Shared::from(m))));
        *seen().entry(at).or_insert(read)
    })
}

/// The declarations of the module `std.<name>`, when `text` is its text.
pub(crate) fn declarations_of(name: &str, text: &str) -> Option<&'static Module> {
    let path = format!("std.{name}");
    (std_source(&path)? == text).then(|| declared_std_module(&path))?
}

/// The text of a bundled module with blanks in the place of its comments and of the bodies that a
/// reader of declarations does not ask for: the rest keeps its place. The modules are formatted: a
/// body opens at the end of a line and closes with a `}` that is a line of its own. The body of a
/// function without a written result stays: it says whether the function gives a value.
fn without_bodies(source: &str) -> String {
    let mut out = source.as_bytes().to_vec();
    let (mut head, mut result, mut at) = (false, false, 0);
    while at < source.len() {
        let rest = &source[at..];
        let line = &rest[..rest.find('\n').map_or(rest.len(), |end| end + 1)];
        let start = at;
        at += line.len();
        if line.starts_with("//") {
            out[start..at].fill(b' ');
            continue;
        }
        if line.starts_with("fn ") || line.starts_with("pub fn ") {
            (head, result) = (true, false);
        }
        result |= head && line.contains("->");
        if head && line.ends_with("{\n") && !source[at..].starts_with("}\n") {
            let end = source[at..].find("\n}\n").map_or(at, |end| at + end + 1);
            if result {
                out[at..end].fill(b' ');
            }
            at = end;
        }
        head &= !line.ends_with("{\n") && !line.ends_with("}\n");
    }
    // Whole lines went, so the rest is UTF-8 as before; else the text stays as it is.
    String::from_utf8(out).unwrap_or_else(|_| source.to_string())
}

#[cfg(all(test, feature = "cross-module-imports"))]
mod tests {
    use super::*;
    use crate::ast::Node;
    use crate::project::module_table::{build_module_table, collect_module_exports};
    use crate::project::{build_global_enums, build_project_consts};

    fn parsed() -> impl Iterator<Item = (String, Module, Module)> {
        STDLIB_MIND_SOURCES.iter().map(|(path, text)| {
            let whole = crate::parser::parse(text).expect("a module of std parses");
            // Not by the loader: a test beside this one names a directory of its own for std.
            let declared = crate::parser::parse(&without_bodies(text)).expect("it parses");
            (path.to_string(), whole, declared)
        })
    }

    /// Each item stands at its place with all but the body of a function that has a result.
    // Mutant: a skipped byte, a comment that is cut out, a body that stays.
    #[test]
    fn the_declarations_of_std_are_the_items_of_the_parse() {
        let mut emptied = 0;
        for (path, mut whole, declared) in parsed() {
            for item in &mut whole.items {
                if let Node::FnDef(def, _) = item {
                    if def.ret_type.is_some() {
                        def.body.clear();
                        emptied += 1;
                    }
                }
            }
            assert_eq!(whole.items, declared.items, "{path}");
        }
        assert!(emptied > 1000, "{emptied} bodies left out");
    }

    /// The tables of a program are the same from the declarations and from the whole text.
    // Mutant: the body of a function without a result goes too.
    #[test]
    fn the_tables_of_std_need_no_body() {
        let (whole, declared): (Vec<_>, Vec<_>) = parsed()
            .map(|(path, whole, declared)| ((path.clone(), whole), (path, declared)))
            .unzip();
        for ((path, whole), (_, declared)) in whole.iter().zip(&declared) {
            let exports = collect_module_exports(path, whole);
            let mut promises = exports.exported_fns.iter().map(|f| &f.read_only_params);
            assert!(promises.all(Vec::is_empty), "{path}");
            assert_eq!(exports, collect_module_exports(path, declared), "{path}");
        }
        let tables = |all: &[(String, Module)]| {
            let refs: Vec<_> = all.iter().map(|(path, m)| (path.clone(), m)).collect();
            let table = build_module_table(&refs);
            let exports: Vec<_> = refs.iter().map(|(path, _)| table.get(path)).collect();
            let consts = build_project_consts(&table, None, all);
            let enums = build_global_enums(all);
            format!("{exports:?} {enums:?} {consts:?}")
        };
        assert!(tables(&whole) == tables(&declared), "the tables differ");
    }

    #[test]
    fn a_body_leaves_blanks_and_a_function_without_a_result_keeps_it() {
        let read = "// c\npub fn f(\n    a: i64,\n) -> i64 {\n    a\n}\nfn e() -> i64 {\n}\nfn g() {\n    f(1);\n}\n";
        let want = "     pub fn f(\n    a: i64,\n) -> i64 {\n      }\nfn e() -> i64 {\n}\nfn g() {\n    f(1);\n}\n";
        assert_eq!(without_bodies(read), want);
    }
}
