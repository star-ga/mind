// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What `mindc test` takes from the type check of one source file.

use std::path::Path;

/// The refusals of `source` that `mindc test` enforces, rendered: the name of an argument that is
/// not the one of its parameter (E1107), a literal over the limit of `i64` (E2408), an array element that is no integer in an integer array (E2001), a name that
/// names nothing or cannot stand where it does (`name_rules`), an operand without a meaning
/// (`operand_refusals`), a constant of an imported module as a pattern that hides an arm, and a
/// statement that looks like the call of a function of the program
/// (`statement_words`). `mindc test` judges no other store. It names a change of sign as `check`
/// and the builds do, from the same form of the file.
pub(super) fn check_file(path: &Path, source: &str) -> Option<String> {
    let file = path.to_str();
    let mut module = crate::parser::parse_with_diagnostics_in_file(source, file).ok()?;
    crate::eval::desugar_traits(&mut module, source, file);
    crate::eval::desugar_closures(&mut module, source, file);
    let env = crate::type_checker::TypeEnv::default();
    let by_name = crate::test::by_name::ByName::set();
    let found = crate::type_checker::check_module_types_in_file(&module, source, file, &env);
    drop(by_name);
    let found = crate::diagnostics::report_sign_changes(found, source);
    let refused: Vec<String> = found
        .iter()
        .filter(|diag| {
            matches!(diag.code, "E1107" | "E2408")
                || no_integer_element(diag)
                || crate::type_checker::resolve::name_rules::is_refusal(diag)
                || crate::type_checker::operand_refusals::in_test_too(diag)
                || own_function_behind_a_statement(diag)
                || number_below_zero(diag)
                || crate::type_checker::qualified_imports::pattern_constant(diag)
        })
        .map(|diag| crate::diagnostics::render(source, diag))
        .collect();
    (!refused.is_empty()).then(|| refused.join("\n"))
}

/// A statement that looks like the call of a function of the program: the evaluator would run the
/// statement of the language, and no build takes the program.
fn own_function_behind_a_statement(diag: &crate::diagnostics::Diagnostic) -> bool {
    diag.code == "E2001" && diag.message.ends_with(": rename the function")
}

/// `u == -1` or a pattern `-1` of an unsigned value: the evaluator would compare the 64 bits.
fn number_below_zero(diag: &crate::diagnostics::Diagnostic) -> bool {
    diag.code == "E2001" && diag.message.contains(" is never below 0, so this ")
}

/// The store rule for an element: a float, a text or an aggregate in an array of integers. The
/// evaluator would keep such a value as it is, and no build takes the program.
fn no_integer_element(diag: &crate::diagnostics::Diagnostic) -> bool {
    diag.code == "E2001"
        && diag.message.starts_with("an array element of type ")
        && diag.message.ends_with(": it is no integer")
}
