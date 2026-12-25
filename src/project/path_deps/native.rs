// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Which C sources a build needs. Those of a path dependency are never compiled: a link that fails
//! names the function that needs one of them.

#[cfg(feature = "mlir-build")]
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

use super::c_code::code_of;
use super::{dep_roots, manifest_of};
use crate::ast::{ExternBinding, Literal, Node};
use crate::eval::closures::node_children_ref;
use crate::project::{EmitKind, ProjectManifest, resolve_build_sources};

/// The `declared` C files of the project that this artifact is built with. A shared library takes
/// one only when a MIND source needs it, for an `extern "C"` function or a `__mind_` runtime name
/// that it defines, or when a C file that is taken calls it. A file for the host program of the
/// library is left out, and a name that the runtime support of every library defines is no reason
/// to take one in.
pub(crate) fn linked_c<'a>(
    project_root: &Path,
    emit: EmitKind,
    entry: &str,
    sources: Option<&[String]>,
    declared: &'a [String],
) -> Result<Vec<&'a String>> {
    if emit != EmitKind::Cdylib || declared.is_empty() {
        return Ok(declared.iter().collect());
    }
    let c_texts: Vec<String> = declared
        .iter()
        .map(|raw| fs::read_to_string(project_root.join(raw)).unwrap_or_default())
        .collect();
    // A definition under a condition may be read, and a shared library links without it.
    let c_code: Vec<String> = c_texts.iter().map(|c| code_of(c, true)).collect();
    let gives = |at: usize, name: &String| {
        defines(&c_code[at], name) || defines_variable(&c_code[at], name)
    };
    let mut names = Vec::new();
    for file in resolve_build_sources(project_root, entry, sources, false)?.0 {
        let text = fs::read_to_string(&file)
            .map_err(|e| anyhow!("cannot read project source {}: {e}", file.display()))?;
        if let Ok(module) = crate::parser::parse(&text) {
            base_externs(&module.items, &mut names);
        }
        let words = text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        names.extend(words.filter(|w| w.starts_with("__mind_")).map(String::from));
    }
    // A second definition of a name of the runtime support would stop the link.
    #[cfg(feature = "mlir-build")]
    {
        let own: BTreeSet<&str> = crate::eval::mlir_build::runtime_src::exported_names().collect();
        names.retain(|name| !own.contains(name.as_str()));
    }
    let mut taken = vec![false; declared.len()];
    while let Some(next) =
        (0..declared.len()).find(|&at| !taken[at] && names.iter().any(|name| gives(at, name)))
    {
        taken[next] = true;
        // The whole text: a macro of the file may write the call.
        let words = c_texts[next].split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        names.extend(words.filter(|w| !w.is_empty()).map(String::from));
    }
    let kept = declared.iter().zip(taken).filter(|(_, taken)| *taken);
    Ok(kept.map(|(file, _)| file).collect())
}

/// The functions that the MIND sources of the build define.
#[cfg(feature = "mlir-build")]
pub(crate) fn mind_functions(
    project_root: &Path,
    entry: &str,
    sources: Option<&[String]>,
) -> Result<BTreeSet<String>> {
    fn collect(items: &[Node], out: &mut BTreeSet<String>) {
        for item in items {
            match item {
                Node::FnDef(function, _) => {
                    out.insert(function.name.clone());
                }
                Node::Block { stmts, .. } => collect(stmts, out),
                _ => {}
            }
        }
    }
    let mut names = BTreeSet::new();
    for file in resolve_build_sources(project_root, entry, sources, false)?.0 {
        // A source that does not read or parse reports that in its own compile.
        let text = fs::read_to_string(&file).unwrap_or_default();
        if let Ok(module) = crate::parser::parse(&text) {
            collect(&module.items, &mut names);
        }
    }
    Ok(names)
}

/// The text for an `extern "C"` function of a dependency source in `sources` that a
/// `native_sources` file of that dependency defines, when a source uses it. A root package with
/// `native_sources` of its own may supply the function, and so may the host of an object file.
pub(crate) fn uncompiled_c(
    project: &ProjectManifest,
    project_root: &Path,
    sources: &[PathBuf],
    emit: EmitKind,
) -> Result<Option<String>> {
    let has_c = |files: &Option<Vec<String>>| files.as_ref().is_some_and(|f| !f.is_empty());
    let own = project.targets.values().any(|t| has_c(&t.native_sources));
    if own || emit == EmitKind::Object {
        return Ok(None);
    }
    // A source that does not read or parse reports that in its own compile.
    let parsed = |file: &PathBuf| {
        let text = fs::read_to_string(file).ok()?;
        crate::parser::parse(&text).ok()
    };
    // A dependency that does not resolve stopped the source selection, where the build reads it.
    for dep in dep_roots(project_root).unwrap_or_default() {
        let c_texts: Vec<String> = manifest_of(&dep)?
            .targets
            .values()
            .flat_map(|t| t.native_sources.iter().flatten())
            .filter_map(|raw| fs::read_to_string(dep.dir.join(raw)).ok())
            // A file with the only definition under a condition is left to the link step.
            .map(|c| code_of(&c, false))
            .collect();
        if c_texts.is_empty() {
            continue;
        }
        for file in sources.iter().filter(|f| f.starts_with(&dep.root)) {
            let Some(module) = parsed(file) else {
                continue;
            };
            let mut names = Vec::new();
            base_externs(&module.items, &mut names);
            names.retain(|n| c_texts.iter().any(|c| defines(c, n)));
            // A declaration that no source uses needs no definition at the link step.
            let used = |name: &&String| {
                let mut all = sources.iter().filter_map(parsed);
                all.any(|module| module.items.iter().any(|item| names_it(item, name)))
            };
            if let Some(name) = names.iter().find(used) {
                return Ok(Some(format!(
                    "{}: `{name}` is defined in the native_sources of path dependency `{}`, and \
                     the C sources of a dependency are not compiled: list the file in the \
                     [targets] native_sources of this project",
                    file.display(),
                    dep.name
                )));
            }
        }
    }
    Ok(None)
}

/// The answer of the link for a program with an [`uncompiled_c`] function. One that links has the
/// function from another library, and its value may be another one: a warning says it.
pub(crate) fn after_link(linked: Result<()>, uncompiled: Option<String>) -> Result<()> {
    match (linked, uncompiled) {
        (Err(e), Some(why)) => {
            let text = format!("{why}\n{e}");
            Err(e.context(text))
        }
        (Ok(()), Some(why)) => {
            eprintln!("warning[build]: {why}; this program has it from another library");
            Ok(())
        }
        (linked, None) => linked,
    }
}

/// Does the code of `node` call the function `name`, or name it as a value?
fn names_it(node: &Node, name: &str) -> bool {
    let any = |nodes: &[Node]| nodes.iter().any(|n| names_it(n, name));
    match node {
        Node::FnDef(function, _) => any(&function.body),
        Node::Closure(closure, _) => any(&closure.body),
        Node::ImplBlock { methods, .. } => any(methods),
        _ => {
            let here = match node {
                Node::Call { callee, .. } => callee.rsplit(['.', ':']).next() == Some(name),
                Node::MethodCall { method, .. } => method == name,
                Node::FieldAccess { field, .. } => field == name,
                Node::Lit(Literal::Ident(word), _) => word == name,
                _ => false,
            };
            here || node_children_ref(node)
                .into_iter()
                .any(|n| names_it(n, name))
        }
    }
}

/// The functions of each `extern "C"` block without a `bind` clause.
fn base_externs(items: &[Node], out: &mut Vec<String>) {
    for item in items {
        match item {
            Node::ExternBlock {
                fns,
                binding: ExternBinding::Base,
                ..
            } => out.extend(fns.iter().map(|f| f.name.clone())),
            Node::Block { stmts, .. } => base_externs(stmts, out),
            _ => {}
        }
    }
}

/// True when the C code defines the variable `name` outside every function.
fn defines_variable(c: &str, name: &str) -> bool {
    let word = |ch: char| ch.is_ascii_alphanumeric() || ch == '_';
    c.match_indices(name).any(|(at, _)| {
        let (before, rest) = (&c[..at], c[at + name.len()..].trim_start());
        let head = before.rsplit([';', '{', '}']).next().unwrap_or_default();
        let mut words = head.split(|ch: char| !word(ch));
        !before.ends_with(word)
            && rest.starts_with(['=', ';', ',', '['])
            && before.matches('{').count() == before.matches('}').count()
            && !head.contains(['(', '='])
            && !words.any(|w| matches!(w, "extern" | "static" | "typedef"))
    })
}

/// The functions of `names` that the C file `path` defines, also under a condition.
#[cfg(feature = "mlir-build")]
pub(crate) fn defined_in_text<'n>(path: &Path, names: &'n BTreeSet<String>) -> Vec<&'n String> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let code = code_of(&text, true);
    names.iter().filter(|name| defines(&code, name)).collect()
}

/// True when the C code has `name(...)` followed by a body.
fn defines(c: &str, name: &str) -> bool {
    let word = |ch: char| ch.is_ascii_alphanumeric() || ch == '_';
    c.match_indices(name).any(|(at, _)| {
        if c[..at].ends_with(word) {
            return false;
        }
        let Some(rest) = c[at + name.len()..].trim_start().strip_prefix('(') else {
            return false;
        };
        let mut depth = 1;
        let mut chars = rest.chars();
        for ch in chars.by_ref() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
        }
        depth == 0 && chars.as_str().trim_start().starts_with('{')
    })
}
