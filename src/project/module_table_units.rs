// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the modules of a table give no value for.

use super::{ModuleExports, ModuleTable};
#[cfg(feature = "std-surface")]
#[path = "module_table_unread.rs"]
mod unread;

/// Close the marks of the modules of `table`: the ends that give no number, and the far reads.
#[cfg(feature = "std-surface")]
pub(super) fn close(table: &mut ModuleTable, parsed: &[(String, &crate::ast::Module)]) {
    unread::close(table, parsed);
    #[cfg(feature = "cross-module-imports")]
    mark_far_reads(table, parsed);
}

/// Say of each file which functions of the others it reads. Only a program with a function whose text
/// shows an end without a value asks for it. The empty name says that the files were looked through.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
fn mark_far_reads(table: &mut ModuleTable, parsed: &[(String, &crate::ast::Module)]) {
    use crate::eval::lower::collection_result::unread_results::{any_shows_open, far_reads};
    let own: Vec<_> = (parsed.iter())
        .filter(|(path, _)| !path.starts_with("std."))
        .collect();
    if own.len() < 2 || !own.iter().any(|(_, ast)| any_shows_open(ast)) {
        return;
    }
    for (path, ast) in own {
        if let Some(module) = table.modules.get_mut(path) {
            let reads = std::iter::once(String::new()).chain(far_reads(ast));
            (module.units).extend(reads.map(|name| (name, READ_FAR.to_string())));
        }
    }
}

/// The part that says of a function: it ends with a mutator, so no line of it gives its number.
pub(crate) const UNREAD_END: &str = "!";
/// The part that says it of some way only.
pub(crate) const UNREAD_SOME: &str = "?";
/// The part that says of a name: a call in this file reads the value of that function of another one.
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
const READ_FAR: &str = "<";

/// The unit values of a file, and its functions that end so.
#[cfg(feature = "std-surface")]
pub(super) fn of(module: &str, ast: &crate::ast::Module) -> Vec<(String, String)> {
    let mut units = crate::type_checker::lowering_refusals::units(&ast.items);
    // No call of a std function is refused. A std file is also read while the table of std is
    // made, so nothing that asks for that table may run for it.
    if !module.starts_with("std.") {
        units.extend(crate::eval::lower::unread_ends(ast));
    }
    units
}

impl ModuleTable {
    /// For each function `name` of the modules: does it give no value?
    fn none_of<'t>(&'t self, name: &'t str) -> impl Iterator<Item = bool> + 't {
        let declares = move |m: &&ModuleExports| m.exported_fns.iter().any(|f| f.name == name);
        let none = move |m: &ModuleExports| m.units.iter().any(|(f, p)| f == name && p.is_empty());
        self.modules.values().filter(declares).map(none)
    }

    /// Does every function `name` of the modules give no value?
    pub(crate) fn gives_none(&self, name: &str) -> bool {
        let mut all = self.none_of(name).peekable();
        all.peek().is_some() && all.all(|none| none)
    }

    /// Does a function `name` that is declared unit give no value? Only a body that is read tells
    /// that it gives one.
    pub(crate) fn unit_gives_none(&self, name: &str) -> bool {
        let mut all = self.none_of(name).peekable();
        all.peek().is_none() || all.any(|none| none)
    }

    /// Does the function `name` of `module` end with a mutator on each way, or, with `some`,
    /// on one of them?
    pub(crate) fn ends_unread(&self, module: &str, name: &str, some: bool) -> bool {
        let found = self.modules.get(module);
        let marked = |p: &str| p == UNREAD_END || some && p == UNREAD_SOME;
        found.is_some_and(|m| (m.units.iter()).any(|(f, p)| f == name && marked(p)))
    }

    /// Does `module` say `mark` of its function `name`?
    pub(crate) fn says(&self, module: &str, name: &str, mark: &str) -> bool {
        let found = self.modules.get(module);
        found.is_some_and(|m| m.units.iter().any(|(f, p)| f == name && p == mark))
    }

    /// Does any function of the modules end so?
    pub(crate) fn any_unread_end(&self) -> bool {
        let mut units = self.modules.values().flat_map(|m| &m.units);
        units.any(|(_, p)| p == UNREAD_END || p == UNREAD_SOME)
    }

    /// Does a file read a function of another one that `is` takes? Yes, where nobody looked.
    #[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
    pub(crate) fn any_read_far(&self, is: impl Fn(&str) -> bool) -> bool {
        let of_program = |path: &&String| !path.starts_with("std.");
        let units = self.modules.values().flat_map(|m| &m.units);
        let mut names = (units.filter(|(_, part)| part == READ_FAR)).map(|(name, _)| name);
        self.modules.keys().filter(of_program).nth(1).is_some()
            && names
                .next()
                .is_none_or(|first| is(first) || names.any(|name| is(name)))
    }

    /// Is `part` of a struct or a variant `owner` of some module unit?
    pub(crate) fn takes_unit(&self, owner: &str, part: &str) -> bool {
        let mut units = self.modules.values().flat_map(|m| &m.units);
        units.any(|(o, p)| o == owner && p == part)
    }
}
