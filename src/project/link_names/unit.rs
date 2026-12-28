// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The contested names of one linked unit, read from its sources and its std modules.

use std::collections::{BTreeMap, BTreeSet};

use super::super::stdlib::{bundled_module_ast, std_sources};
use super::{LinkNames, calls};
use crate::test::std_import_fns::std_link_set::{
    AMBIENT_STD, LATE_RUNTIME_FNS, runtime_support_exports,
};

impl LinkNames {
    pub(super) fn new<'a>(
        sources: impl IntoIterator<Item = (String, &'a str)>,
        closure: &BTreeSet<&'static str>,
    ) -> Self {
        let mut names = Self {
            modules: BTreeSet::new(),
            program: BTreeMap::new(),
            types: BTreeMap::new(),
            fields: BTreeMap::new(),
            records: BTreeSet::new(),
            std: BTreeMap::new(),
            std_symbols: BTreeSet::new(),
            std_all: BTreeSet::new(),
            runtime: BTreeSet::new(),
            in_constants: BTreeMap::new(),
        };
        let shipped = |text| std_sources().iter().any(|(_, s)| *s == text);
        let mut read = Vec::new();
        for (path, text) in sources {
            // A std module that is built as the entry gives std its own functions, and so does
            // `crate.std.<m>`, which takes the place of the bundled module.
            let own = path.strip_prefix("crate.");
            if shipped(text) || own.is_some_and(|m| bundled_module_ast(m).is_some()) {
                continue;
            }
            // A source that does not parse reports its error in its own compile.
            if let Ok(module) = crate::parser::parse(text) {
                names.add_source(&path, &module);
                read.push((path, module));
            }
        }
        for module in AMBIENT_STD.iter().chain(closure) {
            names.add_std(module);
        }
        let runtime = runtime_support_exports().iter().copied();
        let runtime = runtime.filter(|n| !LATE_RUNTIME_FNS.contains(n));
        names.runtime = runtime.filter(|n| names.program.contains_key(*n)).collect();
        names.in_constants = calls::in_constants(&names, &read);
        names
    }
}
