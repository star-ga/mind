// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of std that a program may not declare.
//!
//! A compiler with the mark `nbowns01` keeps the names of the std text apart from those of the
//! program (`examples/mindc_mind/nb_own_names.mind`): the name of the program wins, and a std body
//! means std. So only a name that the program also imports is refused. For a compiler without the
//! mark a std body would call the function of the program: there each name of std stays refused.

use std::collections::{BTreeMap, BTreeSet};

use super::namespace::{function_visibility, omit_private_seed_in};
use crate::ast::Module;
use crate::ir::native_closure::{ClosureRejection, ast_definition_counts};
use crate::ir::native_lane_profile::{LaneSeed, imported_std_modules};

/// The names that a definition of `ast` may not have: `reserved` (each function of the std text)
/// for a compiler without the mark, else the public functions of the modules that `ast` imports.
/// The std text is parsed only when `ast` defines a name of it. A std that does not parse keeps
/// each name refused.
pub(super) fn refused(
    ast: &Module,
    seed: &LaneSeed,
    reserved: &BTreeSet<String>,
) -> BTreeSet<String> {
    if !seed.own_names() {
        return reserved.clone();
    }
    let defined = ast_definition_counts(ast);
    if !defined.keys().any(|name| reserved.contains(name)) {
        return BTreeSet::new();
    }
    let imported = imported_std_modules(ast);
    let mut public = BTreeSet::new();
    for (module, source) in seed.modules().iter().zip(seed.sources()) {
        if !imported.contains(module) {
            continue;
        }
        let text = std::str::from_utf8(source).ok();
        let Some(parsed) = text.and_then(|text| crate::parser::parse(text).ok()) else {
            return reserved.clone();
        };
        public.extend(function_visibility(&parsed).1);
    }
    public
}

/// Whether the image goes without the std text ([`omit_private_seed_in`]). A program that needs
/// the text keeps it, and is refused only for a name of the second set, the one of [`refused`].
pub(super) fn omit_seed(
    ast: &Module,
    seed: &LaneSeed,
    [reserved, refused]: [&BTreeSet<String>; 2],
    bindings: &BTreeMap<String, usize>,
) -> Result<bool, ClosureRejection> {
    let omits = |names| omit_private_seed_in(ast, seed.modules(), seed.sources(), names, bindings);
    omits(reserved).or_else(|_| omits(refused))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::native_closure::reserved_names_from_text;

    const LIST: &str = "fn grow(n: i64) -> i64 { return n * 2; }\n\
                        fn cap(n: i64) -> i64 { return n; }\n\
                        pub fn push(n: i64) -> i64 { return grow(n); }\nexport { cap }\n";
    const TIME: &str = "pub fn now() -> i64 { return 1; }\n";

    fn names(user: &str, list: &str, marked: bool) -> Vec<String> {
        let ast = crate::parser::parse(user).expect(user);
        let sources = [list, TIME].map(|t| t.as_bytes().to_vec());
        let seed = LaneSeed::new(&["list", "time"], &sources).with_own_names(marked);
        let reserved = reserved_names_from_text(&[list, TIME].concat());
        refused(&ast, &seed, &reserved).into_iter().collect()
    }

    const PUSH: &str = "fn push(n: i64) -> i64 { return n; }";

    #[test]
    fn a_name_is_refused_only_beside_the_import_that_gives_it() {
        assert!(names(PUSH, LIST, true).is_empty());
        assert!(names(&format!("import std.time;\n{PUSH}"), LIST, true) == ["now"]);
        // `cap` is private and exported, `grow` is private: no import gives `grow`.
        assert_eq!(
            names(&format!("import std.list;\n{PUSH}"), LIST, true),
            ["cap", "push"]
        );
    }

    #[test]
    fn a_compiler_without_the_mark_keeps_each_name_refused() {
        assert_eq!(names(PUSH, LIST, false), ["cap", "grow", "now", "push"]);
    }

    #[test]
    fn a_std_that_does_not_parse_keeps_each_name_refused() {
        let broken = "pub fn push(n: i64) -> i64 {\n";
        assert_eq!(
            names(&format!("import std.list;\n{PUSH}"), broken, true),
            ["now", "push"]
        );
        // No name of std is defined, so nothing is parsed.
        assert!(
            names(
                "import std.list;\nfn f() -> i64 { return 1; }",
                broken,
                true
            )
            .is_empty()
        );
    }
}
