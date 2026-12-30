// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The table of the project's constants by name.

use std::collections::BTreeSet;

use super::active_module_table::{ResolvedImportMap, owned_consts};
use super::module_table::ModuleTable;
use super::one_read::Tree;
use super::single_file_scope::link_import_map;
use crate::ast::{Module, Node};

fn names<'a>(items: &'a [Node], out: &mut Vec<&'a str>) {
    for item in items {
        match item {
            Node::Const { name, .. } => out.push(name),
            Node::Block { stmts, .. } => names(stmts, out),
            _ => {}
        }
    }
}

/// The declarations, by module and name, that do not stand for their bare name: the constant has
/// no `pub`, an `export` list leaves it out or no module imports its module, and a module that is
/// imported gives another constant of the name out. A std module always stands.
fn hidden<M: Tree>(parsed: &[(String, M)]) -> BTreeSet<(String, String)> {
    let mut own = Vec::new();
    let files = parsed.iter().filter(|(path, _)| !path.starts_with("std."));
    files.for_each(|(_, module)| names(&module.borrow().items, &mut own));
    if own.is_empty() {
        return BTreeSet::new(); // Only a constant of a file can stand aside.
    }
    let imported: BTreeSet<String> = link_import_map(parsed).into_values().collect();
    let mut shown = BTreeSet::new();
    let mut others = Vec::new();
    for (path, module) in parsed {
        let exports = module.exports(path);
        let module: &Module = module.borrow();
        let mut declared = Vec::new();
        names(&module.items, &mut declared);
        for name in declared {
            let has = |names: &[String]| names.iter().any(|known| known == name);
            let public = has(&exports.exported) && !has(&exports.unshown);
            if public && imported.contains(path) {
                shown.insert(name);
            } else if !path.starts_with("std.") {
                others.push((path, name));
            }
        }
    }
    others
        .into_iter()
        .filter(|(_, name)| shown.contains(name))
        .map(|(path, name)| (path.clone(), name.to_string()))
        .collect()
}

/// Collect every module-level `const NAME = value` across the whole project into
/// one name→value map for cross-module const inlining at lowering — the VALUE
/// side of the cross-module `pub const` surface (the NAME side is the module
/// table's exported set). Descends into `module { … }` blocks (parsed to a
/// transparent `Node::Block`), mirroring `build_global_enums`. Seeded once before
/// the per-file compile loop and cleared after, so the single-file /
/// default-feature path (never seeded) stays byte-identical.
///
/// Returns `(values, poisoned)`: the value table, and the set of const names
/// DROPPED from it because two modules defined the same name with conflicting
/// values. The caller prunes `poisoned` from the module export surface so a
/// cross-module reference to an ambiguous const fails closed with a clean
/// diagnostic instead of resolving to a value-less name.
///
/// A declaration that no reader can mean by the bare name stands aside: see [`hidden`]. A call
/// that is written with the word of a std module keeps it: see `of_std::all_named`.
pub(super) fn build_project_consts<M: Tree>(
    table: &ModuleTable,
    imports: Option<&ResolvedImportMap>,
    parsed: &[(String, M)],
) -> (
    std::collections::BTreeMap<String, crate::ast::Node>,
    std::collections::BTreeSet<String>,
) {
    // Two same-named cross-module consts CONFLICT (⇒ poison) only when their
    // inlined values are PROVABLY different. `ast::Node` carries source spans, so
    // a whole-node `!=` treats a const defined identically in two modules as a
    // conflict (its literal `1` has a different span in each file). Compare the
    // span-free `Literal` instead. A non-literal const value (a const-expr) can't
    // be cheaply proven different, so it is treated as non-conflicting: first-wins,
    // the pre-hardening baseline for that rare case — never a FALSE poison.
    fn const_values_conflict(a: &crate::ast::Node, b: &crate::ast::Node) -> bool {
        match (a, b) {
            (crate::ast::Node::Lit(la, _), crate::ast::Node::Lit(lb, _)) => la != lb,
            _ => false,
        }
    }
    fn walk(
        items: &[crate::ast::Node],
        skip: &dyn Fn(&str) -> bool,
        out: &mut std::collections::BTreeMap<String, crate::ast::Node>,
        poisoned: &mut std::collections::BTreeSet<String>,
    ) {
        for item in items {
            match item {
                crate::ast::Node::Const { name, value, .. } => {
                    if poisoned.contains(name) || skip(name) {
                        continue;
                    }
                    let v = (**value).clone();
                    match out.get(name) {
                        // Same name + DIFFERENT value across modules: POISON the
                        // name instead of picking a path-arbitrary first-wins
                        // winner (unqualified first-wins was a silent wrong-value
                        // hazard). A poisoned name is dropped
                        // from the cross-module table, so a genuine cross-module
                        // reference to it resolves to None and fails closed
                        // (undefined) rather than inlining one module's value into
                        // another. A module's OWN use is unaffected — the per-module
                        // MODULE_CONSTS table (with Block descent, see
                        // `lower_to_ir`) always shadows first, so this only bites a
                        // name a module references WITHOUT defining locally.
                        //
                        // Poison (not a hard build error): two modules sharing a
                        // PRIVATE const name at different values — e.g. std's
                        // per-module `MAX_DEPTH` — is legitimate and must not fail
                        // the build.
                        //
                        // Conflict is compared on the span-free LITERAL, not the
                        // whole `Node` — `ast::Node::Lit(lit, Span)` carries a source
                        // span, so a const defined IDENTICALLY in two modules
                        // (`ARCH: i64 = 1` in one, `ARCH: u8 = 1` in another; value 1
                        // in both) has different spans and a whole-node `!=` would
                        // falsely poison it. Poison only when the values are PROVABLY
                        // different (both literals, different literal value).
                        Some(existing) if const_values_conflict(existing, &v) => {
                            out.remove(name);
                            poisoned.insert(name.clone());
                        }
                        // Same value (or not provably different) across modules is
                        // harmless; keep first.
                        Some(_) => {}
                        None => {
                            out.insert(name.clone(), v);
                        }
                    }
                }
                crate::ast::Node::Block { stmts, .. } => walk(stmts, skip, out, poisoned),
                _ => {}
            }
        }
    }
    let parsed = &*crate::number_fns::of_std::all_named(table, imports, parsed);
    let (mut out, mut poisoned) = Default::default();
    let hidden = hidden(parsed);
    for (path, module) in parsed {
        let skip = |name: &str| hidden.contains(&(path.clone(), name.to_string()));
        walk(&module.borrow().items, &skip, &mut out, &mut poisoned);
    }
    owned_consts::add(parsed, &mut out, &hidden);
    (out, poisoned)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The private constant of a file that nothing imports stands aside for an exported one.
    // Mutant: `hidden` answers with no name for a program whose files declare constants.
    #[test]
    fn a_private_constant_stands_aside_for_the_exported_one() {
        let parsed: Vec<(String, Module)> = [
            ("crate.a", "pub const K: i64 = 1;\n"),
            ("crate.b", "const K: i64 = 2;\n"),
            (
                "crate.main",
                "import a;\nfn main() -> i64 {\n    return 0;\n}\n",
            ),
        ]
        .into_iter()
        .map(|(path, text)| (path.to_string(), crate::parser::parse(text).expect(path)))
        .collect();
        let aside = BTreeSet::from([("crate.b".to_string(), "K".to_string())]);
        assert_eq!(hidden(&parsed), aside);
    }
}
