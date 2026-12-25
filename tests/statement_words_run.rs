// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function of the program with the name of a word that begins a statement: `print(..)`,
//! `assert(..)`, `return(..)`, `break(..)` or `continue(..)` as a statement took the word of
//! the language, a call in a value took the function, and nothing said so. The statement is
//! refused; the declaration and the call in a value stay right.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test statement_words_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "statement_words_run";

const SAID: &str = "rename the function";

/// `print` and `assert` of the program, used in values and as statements.
const BOTH: &str = "fn assert(x: i64) -> i64 { x + 90 }
fn print(x: i64) -> i64 { 77 }
pub fn main() -> i64 {
    let a: i64 = assert(1)
    let b: i64 = print(2)
    print(a)
    print(b)
    assert(5)
    print(3)
    0
}
";

fn refused(stem: &str, src: &str) -> String {
    let (rc, out) = legs::check(T, stem, src);
    assert_eq!(rc, 1, "{stem}: want a refusal with status 1:\n{out}");
    assert!(out.contains(SAID), "{stem}: no `{SAID}` in:\n{out}");
    match legs::native(T, stem, src) {
        legs::Native::Ran(value) => panic!("{stem}: the native image ran and gave {value}"),
        legs::Native::Refused(_) | legs::Native::Failed(_) => out,
    }
}

fn gives(stem: &str, src: &str, want: i32) {
    let (rc, out) = legs::check(T, stem, src);
    assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{out}");
    if let Some(got) = legs::mlir_exit(T, stem, src) {
        assert_eq!(got, want, "{stem}: MLIR executable value");
    }
}

#[test]
fn each_statement_that_looks_like_the_call_is_refused_at_its_place() {
    let out = refused("both", BOTH);
    for place in [
        "both.mind:6:5",
        "both.mind:7:5",
        "both.mind:8:5",
        "both.mind:9:5",
    ] {
        assert!(out.contains(place), "no {place} in:\n{out}");
    }
}

#[test]
fn a_jump_that_looks_like_the_call_is_refused() {
    for (stem, word, body) in [
        ("returned", "return", "return(5);"),
        (
            "broken",
            "break",
            "let mut i = 0; while i < 3 { i = i + 1; break(1); } return i;",
        ),
        (
            "continued",
            "continue",
            "let mut i = 0; while i < 3 { i = i + 1; continue(1); } return i;",
        ),
        ("arm", "return", "match 1 { 1 => return(5), _ => return 6 }"),
        ("nested", "print", "if 1 == 1 { print(5) } return 0;"),
        ("spaced", "assert", "assert (1 == 1); return 0;"),
    ] {
        let src =
            format!("fn {word}(x: i64) -> i64 {{ x + 90 }}\npub fn main() -> i64 {{ {body} }}\n");
        refused(stem, &src);
    }
}

#[test]
fn the_declaration_and_the_call_in_a_value_stay() {
    for (stem, word, body, want) in [
        (
            "assert_value",
            "assert",
            "let a: i64 = assert(1); return a;",
            91,
        ),
        ("assert_operand", "assert", "return 1 + assert(1);", 92),
        ("print_returned", "print", "return print(2);", 92),
        (
            "break_value",
            "break",
            "let a: i64 = break(1); return a;",
            91,
        ),
        (
            "continue_value",
            "continue",
            "let a: i64 = continue(1); return a;",
            91,
        ),
        (
            "return_value",
            "return",
            "let a: i64 = return(1); return a;",
            91,
        ),
        // A statement that has one reading only: no `(` behind the word.
        (
            "assert_bare",
            "assert",
            "let a: i64 = assert(1); assert a == 91; return a;",
            91,
        ),
        ("return_bare", "return", "let a = 4; return a;", 4),
        ("other_name", "show", "print(5); return show(1);", 91),
    ] {
        let src =
            format!("fn {word}(x: i64) -> i64 {{ x + 90 }}\npub fn main() -> i64 {{ {body} }}\n");
        gives(stem, &src, want);
    }
    // A method is called behind a `.`, so the statement is the only reading of `print(3)`.
    let method = "struct S { a: i64 }\ntrait T { fn print(self) -> i64; }\nimpl T for S {\n    \
                  fn print(self) -> i64 { self.a }\n}\n\
                  pub fn main() -> i64 { let s = S { a: 7 }; print(3); return s.print(); }\n";
    gives("method", method, 7);
}

/// `mindc test` refuses it too: it takes only some refusals of the type check.
#[test]
fn mindc_test_refuses_it_too() {
    for (word, statement) in [("print", "print(3);"), ("return", "return(5);")] {
        let src = format!(
            "fn {word}(x: i64) -> i64 {{ x + 90 }}\nfn score() -> i64 {{ {statement} 1 }}\n\
             #[test]\nfn t() {{ assert score() == 1; }}\n"
        );
        let (rc, out) = legs::eval_test(T, &format!("eval_{word}"), &src);
        assert_ne!(rc, 0, "{word}: {out}");
        assert!(out.contains(SAID), "{word}: {out}");
    }
}

/// The function of an import counts as the function of the file does, a private one does not.
#[test]
fn the_function_of_an_import_counts() {
    for (word, ty, statement) in [
        ("print", "i64", "print(3)"),
        ("assert", "bool", "assert(1 == 1)"),
    ] {
        let main = format!("import helper\nfn score() -> i64 {{\n    {statement}\n    1\n}}");
        let own = format!("fn {word}(x: {ty}) -> i64 {{ 90 }}\n");
        let shown = format!("pub {own}");
        let (rc, out) =
            project_parity::check(&format!("shown_{word}"), &main, &[("helper", &shown)]);
        assert_eq!(rc, 1, "{word}: {out}");
        assert!(out.contains(SAID), "{word}: {out}");
        let hidden = format!("{own}pub fn other() -> i64 {{ 2 }}\n");
        let (rc, out) =
            project_parity::check(&format!("hidden_{word}"), &main, &[("helper", &hidden)]);
        assert_eq!(rc, 0, "{word}: {out}");
    }
}

/// With arguments of another type or number the statement is meant, as it runs: a warning.
#[test]
fn the_function_of_an_import_with_other_arguments_is_not_meant() {
    for (stem, params, statement) in [
        ("text", "x: i64", "print(\"hello\")"),
        ("two", "x: i64, y: i64", "print(3)"),
        ("not_seen", "x: i64", "let a = 3\n    print(a)"),
    ] {
        let main = format!("import helper\nfn score() -> i64 {{\n    {statement}\n    41\n}}");
        let helper = format!("pub fn print({params}) -> i64 {{ return x + 90; }}\n");
        let modules = [("helper", helper.as_str())];
        let (rc, out) = project_parity::check(&format!("other_{stem}"), &main, &modules);
        assert_eq!(rc, 0, "{stem}: {out}");
        let said = "`print` of an import is not called";
        assert_eq!(out.matches(said).count(), 1, "{stem}: {out}");
        project_parity::assert_both(&format!("other_{stem}"), &main, &modules, 41);
    }
}

/// The function of the program cannot take these arguments, so the statement is meant: a warning.
#[test]
fn the_function_of_the_program_that_cannot_take_the_arguments_is_not_meant() {
    for (stem, function, statement, value) in [
        (
            "own_two",
            "print(x: i64, y: i64)",
            "print(3)",
            "print(1, 1)",
        ),
        ("own_none", "print()", "print(3)", "print()"),
        ("own_text", "print(x: i64)", "print(\"hello\")", "print(1)"),
        ("own_number", "print(s: String)", "print(3)", "print(\"a\")"),
        ("own_bool", "print(b: bool)", "print(3)", "print(true)"),
        // The message is an argument too.
        (
            "own_message",
            "assert(c: bool)",
            "assert(1 == 1, \"no\")",
            "5",
        ),
    ] {
        let src = format!(
            "fn {function} -> i64 {{ return 5; }}\n\
             pub fn main() -> i64 {{ {statement}; return {value}; }}\n"
        );
        gives(stem, &src, 5);
        let (_, out) = legs::check(T, stem, &src);
        let said = "of the program is not called";
        assert_eq!(out.matches(said).count(), 1, "{stem}: {out}");
        assert!(
            out.contains("warn: ") && !out.contains("error: "),
            "{stem}: {out}"
        );
    }
    // The type of the argument is not seen, or it is a type of the program: refused as before.
    let named = "type N = i64;\nfn print(x: N) -> i64 { return x; }\n\
                 pub fn main() -> i64 { print(\"a\"); return 1; }\n";
    refused("own_alias", named);
    let message = "fn assert(c: bool, m: String) -> i64 { return 3; }\n\
                   pub fn main() -> i64 { assert(1 == 1, \"no\"); return 1; }\n";
    refused("own_message_taken", message);
    let whole = "fn print(x: f64) -> i64 { return 3; }\n\
                 pub fn main() -> i64 { print(3); return 1; }\n";
    refused("own_whole_for_a_float", whole);
}

/// A function that the statement cannot see takes no word from it.
#[test]
fn a_function_that_the_statement_cannot_see_does_not_count() {
    for (stem, src, want) in [
        (
            "in_another_function",
            "fn a() -> i64 { fn print(x: i64) -> i64 { return x; } return 1; }\n\
             pub fn main() -> i64 { print(\"hello\"); return a() + 2; }\n",
            3,
        ),
        (
            "in_a_module_block",
            "module logs {\n    pub fn print(x: i64) -> i64 { x }\n}\n\
             pub fn main() -> i64 { print(3); return 7; }\n",
            7,
        ),
        (
            "in_a_block_beside",
            "pub fn main() -> i64 { if 1 == 2 { fn print(x: i64) -> i64 { x } } print(3); \
             return 7; }\n",
            7,
        ),
    ] {
        gives(stem, src, want);
    }
    // The controls: the statement sees the function around it, also under the name that the
    // second of two inner functions gets.
    for (stem, src) in [
        (
            "own_inner",
            "pub fn main() -> i64 { fn print(x: i64) -> i64 { x } print(3); return 0; }\n",
        ),
        (
            "second_inner",
            "fn a() -> i64 { fn print(x: i64) -> i64 { x } return 1; }\n\
             pub fn main() -> i64 { fn print(x: i64) -> i64 { x } print(3); return a(); }\n",
        ),
    ] {
        refused(stem, src);
    }
}
