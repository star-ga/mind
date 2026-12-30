// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use super::super::{Guard, ResolvedImportsGuard};
use super::{given_fn, visible_fn, visible_fns};
use crate::project::module_table::build_module_table;
use crate::project::stdlib::parsed_stdlib_modules;
use crate::type_checker::cross_module_types::seen::file_scope;

const FILES: [(&str, &str); 6] = [
    (
        "crate.main",
        "import side;\nimport std.string;\nextern \"C\" {\n    fn hidden_here(a: i64) -> i64;\n}\n\
         pub fn main() -> i64 {\n    return 0;\n}\npub fn both() -> i64 {\n    return 1;\n}\n",
    ),
    (
        "crate.side",
        "pub import deep;\npub fn both() -> i64 {\n    return 2;\n}\nfn own(a: i64) -> i64 {\n    return a;\n}\n\
         pub fn hidden_here(a: i64) -> i64 {\n    return a;\n}\n",
    ),
    (
        "crate.deep",
        "pub struct Box {\n    a: i64,\n}\ntrait Sized {\n    fn size(self) -> i64;\n}\nimpl Sized for Box {\n    fn size(self) -> i64 {\n        return self.a;\n    }\n}\n\
         pub fn box_size(b: Box) -> i64 {\n    return b.a;\n}\npub fn Ok(a: i64) -> i64 {\n    return a;\n}\n",
    ),
    (
        "crate.far",
        "import std.posix;\nextern \"C\" {\n    fn string_len(a: i64) -> i64;\n}\nfn vec_len(a: i64) -> i64 {\n    return a;\n}\n\
         pub fn both() -> f64 {\n    return 2.0;\n}\n",
    ),
    (
        "crate.apps.side",
        "export { listed }\nfn listed() -> i64 {\n    return 1;\n}\nfn left() -> i64 {\n    return 1;\n}\n",
    ),
    ("crate.empty", "import side.own;\nimport far;\n"),
];

/// The answer for one name is the entry of the whole walk, for each reader, each name of the
/// program and of std, with captured imports and without.
// Mutants: `exported_fn_refs_of` gives one function for a module; `in_c` is always false; the
// candidates of another module answer `given_fn`.
#[test]
fn one_name_answers_as_the_whole_walk() {
    let parse = |text: &str| crate::parser::parse(text).expect("parses");
    let own = FILES.map(|(path, text)| (path.to_string(), parse(text)));
    let mut all = parsed_stdlib_modules();
    all.extend(own.clone());
    let refs: Vec<_> = all.iter().map(|(path, ast)| (path.clone(), ast)).collect();
    let table = build_module_table(&refs);
    let mut names: Vec<String> = (table.all_exported_fns().iter())
        .map(|f| f.name.clone())
        .collect();
    names.extend(["nobody", "left", ""].map(str::to_string));
    names.sort();
    names.dedup();
    let import = |from: &str, path: &[&str], to: &str| {
        let path = path.iter().map(|part| part.to_string()).collect();
        ((from.to_string(), path), to.to_string())
    };
    let captured = [
        import("crate.main", &["side"], "crate.side"),
        import("crate.empty", &["side", "own"], "crate.side"),
        import("crate.empty", &["far"], "crate.far"),
        // `deep` has a function and a method that both are `box_size`: the name means none.
        import("crate.far", &["deep"], "crate.deep"),
    ];
    let mut readers: Vec<Option<&str>> = FILES.iter().map(|(path, _)| Some(*path)).collect();
    readers.extend([
        None,
        Some("std.string"),
        Some("std.posix"),
        Some("crate.unknown"),
    ]);
    let (mut some, mut none) = (0, 0);
    for scope in [true, false] {
        let _table = Guard::install(table.clone());
        let _imports =
            scope.then(|| ResolvedImportsGuard::install(captured.iter().cloned().collect()));
        for (_, file) in &own {
            let _file = file_scope(file);
            for reader in &readers {
                let whole = visible_fns(*reader);
                for name in &names {
                    let entry = whole.iter().find(|(_, f)| f.name == *name).cloned();
                    let one = visible_fn(*reader, name);
                    *if one.is_some() { &mut some } else { &mut none } += 1;
                    assert_eq!(one, entry, "{name} in {reader:?}");
                    if let Some(lib) = reader {
                        let of_lib = entry.filter(|(owner, _)| owner == lib);
                        assert_eq!(given_fn(lib, name), of_lib, "{name} of {lib}");
                    }
                }
            }
        }
    }
    assert!(some > 1000 && none > 1000, "{some} {none}");
}
