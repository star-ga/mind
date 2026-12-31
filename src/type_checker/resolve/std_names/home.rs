// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module of std that has a function which a file calls and does not import.
//!
//! `string_from_f64(x)` without `import std.string_f64;` names nothing. The report of the call says
//! which import gives the name. Only a report asks here, so a right program reads no module for it.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeSet;

use super::super::UNKNOWN_CALL_CODE;
use crate::ast::{Module, Node};
use crate::diagnostics::Diagnostic;
use crate::project::stdlib::{declared_std_module, given_on, std_sources};

/// `report` of a call of `name` in `file`, with the import that gives this name.
pub(in crate::type_checker::resolve) fn explain(
    mut report: Diagnostic,
    name: &str,
    file: &Module,
) -> Diagnostic {
    if report.code != UNKNOWN_CALL_CODE {
        return report;
    }
    let homes = homes(name);
    // Most names are in no module of std: the imports take a walk through the whole file.
    if homes.is_empty() {
        return report;
    }
    let imported = given_on::with_given(crate::project::stdlib::std_import_roots(file));
    if homes.iter().any(|home| imported.contains(home)) {
        return report;
    }
    let imports: Vec<String> = homes.iter().map(|m| format!("`import {m};`")).collect();
    // In the message: the report of `mindc check` is one line, without a help.
    report.message += &format!(": std has this function, write {}", imports.join(" or "));
    report
}

/// The modules of std that a program imports for the public function `name`: a part is not named,
/// but the module that gives it on.
fn homes(name: &str) -> BTreeSet<String> {
    let has = |module: &&str| {
        let items = declared_std_module(module).map_or(&[][..], |module| &module.items);
        items
            .iter()
            .any(|item| matches!(item, Node::FnDef(def, _) if def.is_pub && def.name == name))
    };
    let modules = || std_sources().iter().map(|(module, _)| *module);
    let giver = |part: &str| {
        modules().find(|module| {
            declared_std_module(module)
                .is_some_and(|module| given_on::passes(module).iter().any(|path| path == part))
        })
    };
    let found = modules().filter(has);
    found
        .map(|module| giver(module).unwrap_or(module).to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_of_std_has_the_module_that_a_program_imports() {
        for (name, module) in [
            ("string_from_f64", "std.string_f64"),
            ("write_text", "std.fs_text"),
            // A part of std.fs and one of std.detmath.
            ("read_dir", "std.fs"),
            ("log", "std.detmath"),
        ] {
            assert_eq!(homes(name), [module.to_string()].into(), "{name}");
        }
        assert!(homes("no_function_of_std").is_empty());
        // A function without `pub` is no function that a program gets.
        assert!(homes("fs_list_new").is_empty());
    }

    #[test]
    fn only_the_report_of_an_unknown_call_gets_the_import() {
        let of = |code, text: &str, name| {
            let file = crate::parser::parse(text).expect("it parses");
            explain(
                Diagnostic::error("type-check", code, "a report"),
                name,
                &file,
            )
            .message
        };
        let none = "fn main() -> i64 { return 0; }";
        assert_eq!(
            of(UNKNOWN_CALL_CODE, none, "write_text"),
            "a report: std has this function, write `import std.fs_text;`"
        );
        assert_eq!(of("E2002", none, "write_text"), "a report");
        assert_eq!(
            of(UNKNOWN_CALL_CODE, none, "no_function_of_std"),
            "a report"
        );
        // The file has the import: another reason stands behind the report.
        let imported = format!("import std.fs_text;\n{none}");
        assert_eq!(of(UNKNOWN_CALL_CODE, &imported, "write_text"), "a report");
    }
}
