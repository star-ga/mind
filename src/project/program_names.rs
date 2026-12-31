// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of a module that a bare call in another file never means, for `mindc test`.
//!
//! The objects of a build decide the same question in `link_names::hides_private`: a function
//! without `pub` of another file does not answer a name that std gives with no import.

pub(crate) mod late_std;

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Module, Node};
use crate::project::free_names;
use crate::project::stdlib::{IMPLICIT_STD_MODULES, bundled_module_ast, given_on::with_given};
use crate::test::std_import_fns::std_link_set::{AMBIENT_STD, runtime_stands_first};
use crate::type_checker::nerve_walk::walk;
use crate::type_checker::resolve::std_names::declares_fn_without_import;

/// The functions of one module: name and `pub`, or listed by its `export { ... }`.
type Defs = BTreeMap<String, bool>;

/// The functions of a module with the methods of its `impl` blocks (lowering names one
/// `type_method`).
fn collect(items: &[Node], defs: &mut Defs, listed: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::FnDef(fd, _) => drop(defs.insert(fd.name.clone(), fd.is_pub)),
            Node::ImplBlock {
                type_name, methods, ..
            } => {
                for method in methods {
                    if let Node::FnDef(fd, _) = method {
                        let name = format!("{}_{}", type_name.to_lowercase(), fd.name);
                        defs.entry(name).or_insert(true);
                    }
                }
            }
            Node::Block { stmts, .. } => collect(stmts, defs, listed),
            Node::Export { names, .. } => listed.extend(names.iter().cloned()),
            _ => {}
        }
    }
}

fn functions(module: &Module) -> Defs {
    let (mut defs, mut listed) = (Defs::new(), BTreeSet::new());
    collect(&module.items, &mut defs, &mut listed);
    if !listed.is_empty() {
        defs.iter_mut()
            .for_each(|(name, public)| *public = listed.contains(name));
    }
    defs
}

/// Does std give a bare `name` to a file with no import? The runtime support links it (`runtime`)
/// and a std module that needs no import declares it. `std.vec`, `std.map` and `std.string` give
/// their names; of another module only a name that it declares `extern "C"`, which only the
/// runtime has. A MIND function of such a module (`std.io`) asks for the import.
pub(crate) fn given_without_import(name: &str, runtime: bool) -> bool {
    runtime && declares_fn_without_import(name) && !asks_for_import(name)
}

/// [`given_without_import`], and before a function of the program without `pub`: what `mindc check`
/// has, where no objects of a build answer.
pub(crate) fn std_answers(name: &str) -> bool {
    given_without_import(name, runtime_stands_first(name))
}

/// Is `name` a `pub` MIND function of a std module that a file has to import?
fn asks_for_import(name: &str) -> bool {
    let has = |module: &&str| declares_pub(module, name);
    !AMBIENT_STD.iter().any(has) && IMPLICIT_STD_MODULES.iter().any(has)
}

/// Does the bundled module `module` declare the `pub` function `name`?
fn declares_pub(module: &str, name: &str) -> bool {
    let ast = bundled_module_ast(module);
    ast.is_some_and(|ast| functions(ast).get(name) == Some(&true))
}

/// The bare names that `module` calls, without a closure of the name.
pub(crate) fn called(module: &Module) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::Call { callee, .. } = node {
                out.insert(callee.as_str());
            }
        });
    }
    let free = free_names(module);
    out.retain(|name| free.contains(&(None, name)));
    out
}

/// The functions that the std modules among `imports`, the paths of a file, give to it.
pub(crate) fn given_by_imports(imports: &[String]) -> BTreeSet<String> {
    // `use std.vec.vec_free` names a function of the module before its last word.
    let front = |path: &String| path.rsplit_once('.').map(|(front, _)| front.to_string());
    let paths = imports
        .iter()
        .flat_map(|path| front(path).into_iter().chain([path.clone()]));
    let modules = with_given(paths);
    let asts = modules
        .iter()
        .filter_map(|module| bundled_module_ast(module));
    let all = asts.flat_map(functions).filter(|(_, public)| *public);
    all.map(|(name, _)| name).collect()
}

/// Is `name` a variant of the `Option` or the `Result` of the language?
pub(crate) fn is_variant(name: &str) -> bool {
    matches!(name, "Some" | "None" | "Ok" | "Err")
}

/// The functions of `module` that a bare call in a module with the `imports` never means: they
/// have no `pub`, and std gives their name, with no import or by one of these, or it is a variant.
/// Of `std.vec`, `std.map` and `std.string` a build has the names of the runtime only. A function
/// on a built-in name (`max`, `floor`) keeps its calls, as in 0.10.8.
pub(crate) fn yielding(
    module: &Module,
    runtime: impl Fn(&str) -> bool,
    imports: &[Vec<String>],
) -> BTreeSet<String> {
    let imported = |name: &str| {
        imports.iter().map(|i| i.join(".")).any(|m| {
            (runtime(name) || !AMBIENT_STD.contains(&m.as_str())) && declares_pub(&m, name)
        })
    };
    let private = functions(module).into_iter().filter(|(_, public)| !public);
    let given = private.filter(|(name, _)| {
        given_without_import(name, runtime(name)) || imported(name) || is_variant(name)
    });
    given.map(|(name, _)| name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_without_pub_yields_only_a_name_that_std_gives() {
        let text = "fn vec_len(v: i64) -> i64 { return v; }\n\
                    pub fn map_len(m: i64) -> i64 { return m; }\n\
                    fn helper(x: i64) -> i64 { return x; }\n";
        let names = |text: &str| {
            let module = crate::parser::parse(text).expect("parses");
            let all = yielding(&module, |name| name != "helper", &[]);
            all.into_iter().collect::<Vec<_>>()
        };
        assert_eq!(names(text), ["vec_len"]);
        // The export list decides in the place of `pub`.
        let listed = format!("export {{ vec_len }}\n{text}");
        assert_eq!(names(&listed), ["map_len"]);
    }
}
