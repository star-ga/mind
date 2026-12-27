// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module that `mindc test` gives to the type check: each import with the path of the module
//! that discovery selected, and the written paths beside them.

use crate::ast::{Module, Node};
use crate::parser::import_words::AsWritten;
use crate::project::single_file_scope::ProjectScope;

/// The words of the file are still judged by the written paths while the guard lives.
pub(super) fn resolve_typecheck_imports(
    module: &Module,
    owner: &str,
    scope: &ProjectScope,
) -> (Module, AsWritten) {
    fn resolve(
        items: &mut [Node],
        owner: &str,
        scope: &ProjectScope,
        paths: &mut std::collections::BTreeSet<(String, String)>,
    ) {
        for item in items {
            match item {
                Node::Import { path, .. } => {
                    // `use a.S` names an item and `import main;` the root file: the path stays, for
                    // the check resolves it by the same scope.
                    let whole =
                        |target: &str| target.rsplit('.').next() == path.last().map(String::as_str);
                    let target = scope.resolve_import_path(owner, path);
                    if let Some(target) = target.filter(|target| whole(target)) {
                        let written = path.join(".");
                        let written = written.strip_prefix("crate.").unwrap_or(&written);
                        paths.insert((target.to_string(), written.to_string()));
                        *path = target.split('.').map(str::to_string).collect();
                    }
                }
                Node::Block { stmts, .. } => resolve(stmts, owner, scope, paths),
                _ => {}
            }
        }
    }

    let mut resolved = module.clone();
    let mut paths = std::collections::BTreeSet::new();
    resolve(&mut resolved.items, owner, scope, &mut paths);
    (resolved, AsWritten::install(paths))
}
