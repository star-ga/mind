// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

use super::super::{ExportedFn, ModuleExports, ModuleTable};

/// The walk that the index replaced: each module in the order of the paths.
fn walk<'a>(table: &'a ModuleTable, name: &str) -> Vec<(&'a str, &'a ExportedFn)> {
    let mut keys: Vec<&String> = table.modules.keys().collect();
    keys.sort();
    keys.into_iter()
        .filter_map(|key| {
            let module = table.modules.get(key)?;
            let function = module.exported_fns.iter().find(|f| f.name == name)?;
            Some((key.as_str(), function))
        })
        .collect()
}

fn function(name: &str, type_params: &[&str]) -> ExportedFn {
    ExportedFn {
        name: name.to_string(),
        type_params: type_params.iter().map(|p| p.to_string()).collect(),
        param_types: Vec::new(),
        ret_type: None,
        param_names: Vec::new(),
        read_only_params: Vec::new(),
    }
}

fn module(path: &str, fns: Vec<ExportedFn>) -> ModuleExports {
    ModuleExports {
        module_path: path.to_string(),
        exported_fns: fns,
        unexported_fns: vec!["hidden".to_string()],
        exported: vec!["passed_on".to_string()],
        ..ModuleExports::default()
    }
}

#[test]
fn the_index_answers_as_the_walk_did() {
    let mut table = ModuleTable::new();
    let names = ["twice", "one", "hidden", "passed_on", "gone", ""];
    let same = |table: &ModuleTable| {
        for name in names {
            assert_eq!(table.exported_fn_candidate_refs(name), walk(table, name));
            let exports = |key: &&str| {
                table
                    .modules
                    .get(key)
                    .unwrap()
                    .exported
                    .contains(&name.into())
            };
            let mut symbols: Vec<&str> = table.modules.keys().map(String::as_str).collect();
            symbols.sort();
            symbols.retain(exports);
            assert_eq!(table.exported_symbol_candidate_refs(name), symbols);
        }
    };
    same(&table);
    let second = vec![function("twice", &["T"]), function("twice", &[])];
    table.insert(module("crate.b", second));
    table.insert(module("crate.empty", Vec::new()));
    same(&table);
    let first = vec![function("one", &[]), function("twice", &[])];
    table.insert(module("crate.a", first));
    same(&table);
    assert_eq!(table.exported_fn_candidate_refs("twice").len(), 2);
    assert_eq!(
        table.exported_fn_candidate_refs("twice")[1].1.type_params,
        ["T"]
    );
    // A module that is put again, and a change through the map, drop the index.
    table.insert(module("crate.a", vec![function("gone", &[])]));
    same(&table);
    assert_eq!(table.exported_fn_candidate_refs("gone").len(), 1);
    let kept = table.clone();
    table.modules.remove("crate.b");
    same(&table);
    same(&kept);
    assert!(table.exported_fn_candidate_refs("twice").is_empty());
}

// Mutants: `read_only_params` is never compared; it is compared when one side has none.
#[test]
fn two_files_differ_by_the_strings_that_they_hand_on_and_std_does_not() {
    let with = |read_only_params| ExportedFn {
        read_only_params,
        ..function("same", &[])
    };
    let (reads, hands_on, of_std) = (with(vec![true]), with(vec![false]), with(Vec::new()));
    assert_ne!(reads, hands_on);
    assert!(reads == of_std && of_std == hands_on);
}
