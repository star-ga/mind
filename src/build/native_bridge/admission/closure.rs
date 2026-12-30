// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The words of a refusal of the closure check. The check names a function and no file, so the file
//! and the place of that function are added here.

use super::site::place;
use crate::ast::{Module, Node};
use crate::ir::native_closure::ClosureRejection;

/// The functions of `ast` with their starts, in the order of the text.
fn functions(ast: &Module) -> Vec<(&str, usize)> {
    let mut found = Vec::new();
    for item in &ast.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::FnDef(f, span) = node {
                found.push((f.name.as_str(), span.start()));
            }
        });
    }
    found
}

/// Where the function `name` starts: the last one of a name, which is the one that the compiler takes.
pub(in crate::build::native_bridge) fn definition(ast: &Module, name: &str) -> Option<usize> {
    let functions = functions(ast);
    let found = functions.iter().rfind(|(of, _)| *of == name);
    found.map(|(_, at)| *at)
}

/// The refusal `r` of the program in the file `path`.
pub(in crate::build::native_bridge) fn closure_refusal(
    r: &ClosureRejection,
    ast: &Module,
    text: &str,
    path: &str,
) -> String {
    let said = format!("`{path}`: {} ({})", r.detail, r.kind);
    if r.kind == "closure.missing_entry_root" {
        return format!("{said}. {}", without_root(ast, text));
    }
    let named = r.detail.split('`').nth(1).unwrap_or("");
    let at = definition(ast, named).and_then(|at| place(text, at));
    match at {
        Some(at) => format!("{said} in fn `{named}`{at} of the composed user image"),
        None => said,
    }
}

/// What a program without its `main` has: its first function, or no function up to its end.
fn without_root(ast: &Module, text: &str) -> String {
    let first = functions(ast).first().copied();
    let (has, at) = match first {
        Some((name, at)) => (format!("begins with fn `{name}`"), at),
        None => (
            "has no function and ends".to_string(),
            text.trim_end().len(),
        ),
    };
    let at = place(text, at).unwrap_or_default();
    format!(
        "The program {has}{at}. An executable starts at `fn main() -> i64`; `mindc check` reads a \
         file without one"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(kind: &'static str, detail: &str, text: &str) -> String {
        let ast = crate::parser::parse(text).expect(text);
        let r = ClosureRejection {
            kind,
            detail: detail.to_string(),
        };
        closure_refusal(&r, &ast, text, "a.mind")
    }

    // Mutants: no file; the last function in place of the first one; the start of the text for a
    // program without a function.
    #[test]
    fn a_program_without_main_is_told_what_it_has() {
        let missing = |text| said("closure.missing_entry_root", "root `main`", text);
        let two = missing("struct P { a: i64 }\n\nfn f() -> i64 { return 1; }\nfn g() {}\n");
        let words = "`a.mind`: root `main` (closure.missing_entry_root). The program begins with \
                     fn `f` at line 3, column 1. An executable starts at `fn main() -> i64`";
        assert!(two.starts_with(words), "{two}");
        let none = missing("struct P {\n    a: i64\n}\n\n");
        let words = "The program has no function and ends at line 3, column 2.";
        assert!(none.contains(words), "{none}");
    }

    // Mutants: the first function of the name; a place for a name that the program has not.
    #[test]
    fn a_refusal_of_a_function_has_its_place() {
        let text = "fn f() -> i64 { return 1; }\nfn main() -> i64 { return f(); }\n  fn f() {}\n";
        assert_eq!(
            said(
                "closure.duplicate_definition",
                "`f` is defined 2 times",
                text
            ),
            "`a.mind`: `f` is defined 2 times (closure.duplicate_definition) in fn `f` at line 3, \
             column 3 of the composed user image"
        );
        assert_eq!(
            said("closure.missing_body", "`h` has no body", text),
            "`a.mind`: `h` has no body (closure.missing_body)"
        );
    }
}
