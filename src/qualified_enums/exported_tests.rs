// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

use std::collections::BTreeSet;

use super::super::{Registry, canonical_module, qualifier_matches};

/// The walk over all exported types that the index replaced.
fn walk(all: &BTreeSet<String>, qualifier: &str, of: &str, imports: &[String]) -> Option<String> {
    let mut hits = BTreeSet::new();
    for import in imports {
        if !qualifier_matches(qualifier, &canonical_module(import)) {
            continue;
        }
        let terminal = import.rsplit('.').next().unwrap_or(import);
        for source in all {
            let Some((owner, name)) = source.rsplit_once('.') else {
                continue;
            };
            if name == of && qualifier_matches(terminal, owner) {
                hits.insert(source.clone());
            }
        }
    }
    (hits.len() == 1).then(|| hits.into_iter().next()).flatten()
}

fn strings(all: &[&str]) -> Vec<String> {
    all.iter().map(|s| s.to_string()).collect()
}

#[test]
fn the_index_answers_as_the_walk_did() {
    // Two modules give `Twice`; `crate.c.Hidden` is declared and not exported; `Alone` has no
    // owner; `crate.empty` gives nothing.
    let all: BTreeSet<String> = strings(&[
        "crate.a.Twice",
        "crate.b.Twice",
        "crate.a.One",
        "crate.src.defs.Listed",
        "crate.x.a.Twice",
        "Alone",
    ])
    .into_iter()
    .collect();
    let registry = Registry {
        exported_types: all.clone().into(),
        ..Registry::default()
    };
    let modules = ["a", "crate.a", "b", "c", "x.a", "defs", "empty"];
    let mut imports: Vec<Vec<String>> = modules.iter().map(|m| strings(&[m])).collect();
    imports.push(strings(&modules));
    imports.push(strings(&["a", "b"]));
    imports.push(Vec::new());
    let qualifiers = [
        "a", "crate.a", "b", "c", "x.a", "defs", "empty", "crate", "",
    ];
    let names = ["Twice", "One", "Listed", "Hidden", "Alone", "a.One", ""];
    let mut found = 0;
    for imports in &imports {
        for qualifier in qualifiers {
            for name in names {
                let got = registry.imported_exported_source(qualifier, name, imports);
                assert_eq!(got, walk(&all, qualifier, name, imports));
                found += usize::from(got.is_some());
            }
        }
    }
    assert!(found > 5, "{found}");
    assert!(registry.exported_types.named("Hidden").is_empty());
    assert_eq!(registry.exported_types.named("Twice").len(), 3);
}

/// The two look-ups that `given_by` replaced: the own module of the import, then the others.
#[test]
fn one_import_gives_what_the_two_look_ups_gave() {
    let sources = [
        "crate.a.Twice",
        "crate.b.Twice",
        "crate.src.defs.Listed",
        "crate.x.a.Twice",
        "crate.x.b.Near",
        "crate.Root",
        "std.vec.Vec",
        "Alone",
    ];
    let all: BTreeSet<String> = strings(&sources).into_iter().collect();
    let registry = Registry {
        exported_types: all.clone().into(),
        ..Registry::default()
    };
    let imports = [
        "a", "crate.a", "b", "x.a", "x.b", "defs", "src.defs", "crate", "vec", "std.vec", "none",
        "",
    ];
    let mut found = 0;
    for import in imports.map(str::to_string) {
        for name in [
            "Twice", "Listed", "Near", "Root", "Vec", "Alone", "Other", "",
        ] {
            let direct = format!("{}.{name}", canonical_module(&import));
            let one = std::slice::from_ref(&import);
            let old = if all.contains(&direct) {
                Some(direct)
            } else {
                registry.imported_exported_source(&import, name, one)
            };
            let new = registry.exported_types.given_by(&import, name).cloned();
            assert_eq!(new, old, "`{import}` `{name}`");
            found += usize::from(new.is_some());
        }
    }
    assert!(found > 8, "{found}");
}
