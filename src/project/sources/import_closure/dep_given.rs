// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The names that the other imports of a file of a path dependency give it. Such a name is not
//! taken from the crate root of its package, nor from a package that this build does not link.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use super::dep_copy::same_module;
use super::dep_imports::{Package, declared};
use super::std_modules::{pub_names, pub_names_of};
use crate::ast::Node;
use crate::type_checker::nerve_walk;

/// One import and the names that it gives.
pub(super) struct Import {
    /// The whole path, as it is written.
    pub(super) path: String,
    /// The words that a use may write before a name of the module.
    words: Vec<String>,
    pub(super) names: BTreeSet<String>,
}

/// The imports of one file that give names in this build.
#[derive(Default)]
pub(super) struct Given {
    pub(super) imports: Vec<Import>,
}

impl Given {
    /// Each import in `items`, with the names that it gives: those of a std module, or of a
    /// module of one of the `packages` that this build takes for it. Another import gives
    /// none. `walked` and `global` say which file the build takes.
    pub(super) fn of<'w, 'p, 'f: 'p>(
        items: &[Node],
        packages: impl Iterator<Item = &'p Package<'f>> + Clone,
        walked: &[PathBuf],
        global: &impl Fn(&[String]) -> &'w [usize],
    ) -> Self {
        let mut given = Self::default();
        for item in items {
            nerve_walk::walk(item, &mut |node| {
                let Node::Import { path, alias, .. } = node else {
                    return;
                };
                let short = alias.as_ref().or(path.last()).cloned();
                let mut words: Vec<String> = short.into_iter().collect();
                words.push(path.join("."));
                let names = match path.as_slice() {
                    [first, module, ..] if first == "std" => {
                        words.push(module.clone());
                        words.push(format!("std.{module}"));
                        pub_names(module)
                    }
                    _ => of_packages(path, packages.clone(), walked, global(path)),
                };
                given.imports.push(Import {
                    path: path.join("."),
                    words,
                    names,
                });
            });
        }
        given
    }

    /// Do the imports give `name`, as it is written with `module` before it? A qualifier that
    /// is a word of two imports needs the name in both.
    pub(super) fn gives(&self, module: Option<&str>, name: &str) -> bool {
        let Some(module) = module else {
            return self
                .imports
                .iter()
                .any(|import| import.names.contains(name));
        };
        let mut named = self
            .imports
            .iter()
            .filter(|import| import.words.iter().any(|word| word == module))
            .peekable();
        named.peek().is_some() && named.all(|import| import.names.contains(name))
    }

    /// The imports that `module`, a word or a path before a name, can mean.
    pub(super) fn under(&self, module: &str) -> Vec<&Import> {
        let bare = |path: &str| path.strip_prefix("crate.").unwrap_or(path).to_string();
        let whole = bare(module);
        let below = format!("{whole}.");
        let means = |import: &&Import| {
            let path = bare(&import.path);
            import.words.iter().any(|word| word == module)
                || path == whole
                || path.starts_with(&below)
        };
        self.imports.iter().filter(means).collect()
    }
}

/// The names that an import of `path` gives from a module of one of the `packages`, when
/// that module, or a copy of it, is the file that the build takes: `taken`. The first package
/// that has the module decides: that is the file's own one, when it has it.
fn of_packages<'p, 'f: 'p>(
    path: &[String],
    packages: impl Iterator<Item = &'p Package<'f>>,
    walked: &[PathBuf],
    taken: &[usize],
) -> BTreeSet<String> {
    let mut found =
        packages.filter_map(|package| package.resolve(path).map(|mine| (package, mine)));
    let Some((package, mine)) = found.next() else {
        return BTreeSet::new();
    };
    let same = |&at: &usize| walked[at] == *mine || same_module(&walked[at], mine, package);
    if taken.is_empty() || !taken.iter().all(same) {
        return BTreeSet::new();
    }
    let mut names = names_given(mine);
    // An import of one item gives that name only. The file of a folder module has another name.
    let key = package.key_of(path).unwrap_or_default();
    if key.rsplit('.').next() != path.last().map(String::as_str) {
        names.retain(|name| Some(name) == path.last());
    }
    names
}

/// The names that `file` declares and shows to an import.
pub(super) fn names_given(file: &PathBuf) -> BTreeSet<String> {
    let text = fs::read_to_string(file).unwrap_or_default();
    let mut names = pub_names_of(&text);
    let mut here = BTreeSet::new();
    if let Ok(module) = crate::parser::parse(&text) {
        declared(&module.items, &mut here);
    }
    names.retain(|name| here.contains(name));
    names
}
