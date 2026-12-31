// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The public functions of std that no MLIR build has: each one calls a runtime symbol that only the
//! native back end has.
//!
//! Each MLIR build of a runnable artifact refuses a call of one by its name (E2003), and so does
//! `mindc check` of a file that `mindc build` gives to the MLIR back end. `--emit-mic3` and
//! `--emit-evidence` run nothing and keep the call: a label of determinism is read from it. A module
//! with nothing else gets no object, so an import of it alone builds.

#[cfg(any(not(feature = "cross-module-imports"), feature = "mlir-build"))]
use std::collections::BTreeSet;

use super::QualMap;
use crate::ast::{FnDefData, Module, Node, Span};
use crate::diagnostics::Diagnostic;
#[cfg(feature = "cross-module-imports")]
use crate::project::module_table::members::{self, given_by, in_program};
use crate::type_checker::nerve_walk::walk;
#[cfg(feature = "cross-module-imports")]
use crate::type_checker::qualified_imports::Member;
use crate::type_checker::{diag_from_span, resolve};

/// The module, the function, and what to write in its place. A test reads each module of std and
/// finds these rows and no other.
const ROWS: &[(&str, &str, &str)] = &[(
    "std.time",
    "now_ns",
    "write `import std.https_io;` and `hio_now_unix()` for the seconds of the system clock, or \
     `hio_now_mono_ms()` for the milliseconds of a duration",
)];

/// A diagnostic for each call in `module` of a std function that no MLIR build has.
pub(crate) fn calls(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    // The name stands in the text of each call: most files are not walked.
    let named = ROWS.iter().filter(|(_, name, _)| src.contains(name));
    for (of, name, instead) in named {
        let Some(symbol) = missing_symbol(of, name) else {
            continue;
        };
        let quals = QualMap::from_module(module);
        let mut declared = Default::default();
        resolve::collect_decl_names(module, &mut declared);
        let bare = !declared.contains(*name) && bare_means(module, of, name);
        let mut check = |span: Span| {
            if !quals.means(span, bare, of, name) {
                return;
            }
            let text = format!(
                "`{name}` of `{of}` is in no build of the MLIR back end: it calls `{symbol}`, which \
                 only the native one has; {instead}"
            );
            let code = resolve::UNKNOWN_CALL_CODE;
            found.push(diag_from_span(src, file, text, span, code));
        };
        for item in &module.items {
            walk(item, &mut |node| match node {
                Node::Call { callee, span, .. } if callee == name => check(*span),
                _ => {}
            });
        }
    }
    found
}

impl QualMap {
    /// Does the call at `span` mean the function `name` of the std module `of`? `bare`: does a call
    /// that names no module mean it in this file?
    fn means(&self, span: Span, bare: bool, of: &str, name: &str) -> bool {
        let gives = |path: &str| {
            let given = given_by(path, name);
            given.contains(of) || given.is_empty() && behind(path, of, name)
        };
        match self.refs.get(&span) {
            None => bare,
            Some(qual) => match self.by_qual.get(qual) {
                Some(paths) => paths.iter().any(|path| gives(path)),
                None => gives(qual),
            },
        }
    }
}

/// Does a bare `name` in the file `module`, which has no function of that name, mean the one of the
/// std module `of`? A function that an import gives stands first, one of the program before that of
/// std, and std before a function of the program that no import gives (`project::link_names`).
fn bare_means(module: &Module, of: &str, name: &str) -> bool {
    let mut paths = Vec::new();
    imports(&module.items, &mut paths);
    let mut given = paths
        .iter()
        .flat_map(|path| given_by(path, name))
        .peekable();
    match given.peek() {
        Some(_) => given.all(|module| module == of),
        None => !in_program(name),
    }
}

/// The paths of the imports of `items`, also of those in a `module` block.
fn imports(items: &[Node], out: &mut Vec<String>) {
    for item in items {
        match item {
            Node::Import { path, .. } => out.push(path.join(".")),
            Node::Block { stmts, .. } => imports(stmts, out),
            _ => {}
        }
    }
}

/// Is the function `name` behind the module of `path`, which has none itself, that of `of`?
#[cfg(feature = "cross-module-imports")]
fn behind(path: &str, of: &str, name: &str) -> bool {
    let asked = (name.to_string(), Member::Function);
    let found = members::behind(path, None);
    found.get(&asked).is_some_and(|(module, _)| module == of)
}

#[cfg(not(feature = "cross-module-imports"))]
fn behind(_path: &str, _of: &str, _name: &str) -> bool {
    false
}

/// Without modules of a program an import of std gives the function of its own module alone.
#[cfg(not(feature = "cross-module-imports"))]
fn given_by(path: &str, _name: &str) -> BTreeSet<String> {
    BTreeSet::from([path.to_string()])
}

#[cfg(not(feature = "cross-module-imports"))]
fn in_program(_name: &str) -> bool {
    false
}

/// The std modules of `closure` that a build compiles: one with a function of [`ROWS`] has no object.
/// The link names know it too, so a call of its function means no other function.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
pub(crate) fn with_objects(closure: &BTreeSet<&'static str>) -> BTreeSet<&'static str> {
    let unbuilt = |module: &str| {
        let mut rows = ROWS.iter().filter(|(of, ..)| *of == module);
        rows.any(|(of, function, _)| missing_symbol(of, function).is_some())
    };
    let all = closure.iter().copied();
    all.filter(|module| !unbuilt(module)).collect()
}

/// The runtime symbol that `name` of the std module `of` calls and no back end registers. The text
/// of std decides: another std (`MIND_STDLIB_PATH`) or a registered symbol ends the refusal.
fn missing_symbol(of: &str, name: &str) -> Option<String> {
    let module = std_module(of)?;
    let def = functions(module).into_iter().find(|def| def.name == name)?;
    unregistered(module, def)
}

#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn std_module(of: &str) -> Option<&'static Module> {
    crate::project::stdlib::bundled_module_ast(of)
}

#[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
fn std_module(_of: &str) -> Option<&'static Module> {
    None
}

fn functions(module: &Module) -> Vec<&FnDefData> {
    let mut found = Vec::new();
    for item in &module.items {
        if let Node::FnDef(def, _) = item {
            found.push(&**def);
        }
    }
    found
}

/// The first `__mind_*` call in `def` that no profile registers and `module` does not define.
fn unregistered(module: &Module, def: &FnDefData) -> Option<String> {
    let missing = |name: &str| {
        name.starts_with("__mind_")
            && crate::intrinsics::registered_intrinsic_arity(name).is_none()
            && !functions(module).iter().any(|own| own.name == name)
    };
    let mut found = None;
    for stmt in &def.body {
        walk(stmt, &mut |node| match node {
            Node::Call { callee, .. } if found.is_none() && missing(callee) => {
                found = Some(callee.clone());
            }
            _ => {}
        });
    }
    found
}

#[cfg(all(test, feature = "cross-module-imports", feature = "std-surface"))]
mod tests {
    use super::*;

    /// The rows are what the text of std says: each public function that calls a symbol of no
    /// profile, in each module.
    #[test]
    fn the_rows_are_the_functions_of_std_that_no_back_end_can_make() {
        let mut found = Vec::new();
        let mut read = 0;
        for (of, _) in crate::project::stdlib::STDLIB_MIND_SOURCES {
            let module = std_module(of).expect("a module of std parses");
            for def in functions(module).into_iter().filter(|def| def.is_pub) {
                read += 1;
                if unregistered(module, def).is_some() {
                    found.push((*of, def.name.as_str()));
                }
            }
        }
        let rows: Vec<_> = ROWS.iter().map(|(of, name, _)| (*of, *name)).collect();
        assert!(read > 500, "{read} functions were read");
        assert_eq!(found, rows);
    }

    #[test]
    fn a_call_is_the_one_of_std_in_each_spelling_and_not_a_function_of_the_file() {
        let found = |src: &str| {
            let module = crate::parser::parse(src).expect("the fixture parses");
            calls(&module, src, None).len()
        };
        let body = |import: &str, call: &str| {
            format!("{import}\nfn f() -> i64 {{ while {call} == 0 {{ }} return 1; }}\n")
        };
        for (import, call) in [
            ("", "now_ns()"),
            ("import std.time;", "now_ns()"),
            ("import std.time;", "time.now_ns()"),
            ("import std.time;", "time::now_ns()"),
            ("import std.time;", "std.time.now_ns()"),
            ("import std.time as c;", "c.now_ns()"),
        ] {
            assert_eq!(found(&body(import, call)), 1, "{import} {call}");
        }
        for (import, call) in [
            ("fn now_ns() -> i64 { return 7; }", "now_ns()"),
            ("import clock;", "clock.now_ns()"),
            ("import std.https_io;", "hio_now_unix()"),
            ("// now_ns", "len()"),
        ] {
            assert_eq!(found(&body(import, call)), 0, "{import} {call}");
        }
    }
}
