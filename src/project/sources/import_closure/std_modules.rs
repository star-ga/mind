// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! When the `std/<m>.mind` of a project takes the place of the bundled `std.<m>`: when it gives
//! each pub name of the bundled module that the program takes. A copy that lacks one would leave
//! the program with a name that nothing defines, so the bundled module stays. Neither way is
//! silent, save for a file with the bundled text, which changes nothing.

use std::path::{Path, PathBuf};

use anyhow::Result;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use anyhow::anyhow;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use std::collections::BTreeSet;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use std::fs;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use std::sync::Mutex;

#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use super::dep_imports::declared;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use super::runtime_std;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use crate::ast::{Module, Node};
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use crate::project::sources::free_names::free_names;
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use crate::project::stdlib::{bundled_module_ast, std_import_roots, std_source};

/// The names that a module shows to an import.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn shown(items: &[Node], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::FnDef(fd, _) if fd.is_pub => {
                out.insert(fd.name.clone());
            }
            Node::StructDef {
                is_pub: true, name, ..
            }
            | Node::EnumDef {
                is_pub: true, name, ..
            }
            | Node::Const { name, .. }
            | Node::TypeAlias { name, .. } => {
                out.insert(name.clone());
            }
            Node::Export { names, .. } => out.extend(names.iter().cloned()),
            Node::Block { stmts, .. } => shown(stmts, out),
            _ => {}
        }
    }
}

/// The pub names of the bundled `std.<module>`.
pub(super) fn pub_names(module: &str) -> std::collections::BTreeSet<String> {
    #[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
    if let Some(source) = std_source(&format!("std.{module}")) {
        return pub_names_of(source);
    }
    #[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
    let _ = module;
    Default::default()
}

/// The names that the module with the text `source` shows to an import.
pub(super) fn pub_names_of(source: &str) -> std::collections::BTreeSet<String> {
    #[allow(unused_mut)]
    let mut names = std::collections::BTreeSet::new();
    #[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
    if let Ok(parsed) = crate::parser::parse(source) {
        shown(&parsed.items, &mut names);
    }
    #[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
    let _ = source;
    names
}

/// Add each name of `wanted` that `module` reads and does not declare to `taken`.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn take(module: &Module, wanted: &BTreeSet<String>, taken: &mut BTreeSet<String>) {
    let mut here = BTreeSet::new();
    declared(&module.items, &mut here);
    for (qualifier, name) in free_names(module) {
        if wanted.contains(name) && (qualifier.is_some() || !here.contains(name)) {
            taken.insert(name.to_string());
        }
    }
}

/// The names of `wanted` that `program`, and the bundled modules that it imports, take from
/// `std.<m>`. A file that does not parse takes none: its own compile reports the parse error.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn taken_by(own: &str, program: &[&PathBuf], wanted: &BTreeSet<String>) -> BTreeSet<String> {
    let mut taken = BTreeSet::new();
    let mut pending = Vec::new();
    for file in program {
        let text = fs::read_to_string(file).unwrap_or_default();
        if let Ok(module) = crate::parser::parse(&text) {
            take(&module, wanted, &mut taken);
            pending.extend(std_import_roots(&module));
        }
    }
    let mut seen = BTreeSet::from([own.to_string()]);
    while let Some(import) = pending.pop() {
        if !seen.insert(import.clone()) {
            continue;
        }
        if let Some(module) = bundled_module_ast(&import) {
            take(module, wanted, &mut taken);
            pending.extend(std_import_roots(module));
        }
    }
    taken
}

/// Print `line` once per run: a build resolves its source set more than one time. Each run does it
/// before it asks a cache, so a build that is kept says the line too, and nothing is counted.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn say(line: String) {
    static SAID: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.insert(line.clone()) {
        eprintln!("{line}");
    }
}

/// Is `file`, and not the bundled module, the `std.<module>` of the build of `program`?
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
pub(super) fn takes_the_place(module: &str, file: &Path, program: &[&PathBuf]) -> Result<bool> {
    let name = format!("std.{module}");
    let Some(bundled) = std_source(&name) else {
        return Ok(true);
    };
    // A file that cannot be read is taken: the reader of its imports reports it.
    let Ok(text) = fs::read_to_string(file) else {
        return Ok(true);
    };
    if text == bundled {
        return Ok(false);
    }
    let provided = runtime_std::PROVIDED.contains(&module);
    let changed = match provided {
        true => runtime_std::changes(&text, bundled),
        false => None,
    };
    // A copy that differs only in comments and white space changes nothing.
    if provided && changed.is_none() {
        return Ok(false);
    }
    let mut theirs = BTreeSet::new();
    if let Some(ast) = bundled_module_ast(&name) {
        shown(&ast.items, &mut theirs);
    }
    let mut ours = BTreeSet::new();
    if let Ok(ast) = crate::parser::parse(&text) {
        shown(&ast.items, &mut ours);
    }
    let taken = taken_by(&name, program, &theirs);
    if let Some(missing) = taken.difference(&ours).next() {
        say(format!(
            "warning[stdlib]: {name} stays the bundled module: {} has no pub `{missing}`, \
             which the program takes from it",
            file.display()
        ));
        return Ok(false);
    }
    if let Some((names, unnamed)) = changed {
        let new_or_other = !taken_by(&name, program, &names).is_empty();
        let uses = new_or_other || (unnamed && !taken.is_empty());
        if !uses {
            say(format!(
                "warning[stdlib]: {name} stays the bundled module: the program takes no name \
                 that {} defines in another way",
                file.display()
            ));
            return Ok(false);
        }
        let parsed = program.iter().filter_map(|at| fs::read_to_string(at).ok());
        let parsed: Vec<Module> = parsed
            .filter_map(|text| crate::parser::parse(&text).ok())
            .collect();
        if let Some(call) = runtime_std::grows_in_place(&parsed) {
            // Without a name that only the file gives, the program builds with the bundled
            // module, which grows in place.
            let added = names.difference(&theirs).cloned().collect();
            if taken_by(&name, program, &added).is_empty() {
                say(format!(
                    "warning[stdlib]: {name} stays the bundled module: the program relies on \
                     growth in place (`{call}`), which the functions of {} do not do",
                    file.display()
                ));
                return Ok(false);
            }
            return Err(anyhow!(
                "{}: this file changes {name}, so it takes the place of the functions of the \
                 build, which change their argument in place; the program relies on that with \
                 `{call}`: write `v = vec_push(v, x)` (or the like) there, or remove the file \
                 (scope.std_growth_in_place)",
                file.display()
            ));
        }
    }
    say(format!("note: {name} is taken from {}", file.display()));
    Ok(true)
}

/// A mindc without the std bundle has no module for a file to take the place of.
#[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
pub(super) fn takes_the_place(_module: &str, _file: &Path, _program: &[&PathBuf]) -> Result<bool> {
    Ok(true)
}
