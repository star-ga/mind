// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means is what the program declares, also where the declaration stands below
//! the use: an enum, a function named like a built-in form, a record field named `T` and a
//! local named `tensor`. And a form that has no value is refused by name.
//!
//! A pattern `Color.Red` above `enum Color` took every value; `grad(4)` did not call the
//! function `grad` of the program; `m.T` was a transpose; `tensor.x` named no local.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test names_after_use_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

use libmind::parser::parse;

const T: &str = "names_after_use_run";

/// `score` is the value `want` on each route; the native lane may refuse the form.
fn gives(stem: &str, items: &str, want: i32) {
    let program = format!("{items}fn main() -> i64 {{\n    score()\n}}\n");
    let (rc, out) = legs::check(T, stem, &program);
    assert_eq!(rc, 0, "{stem}: {out}");
    if let Some(status) = legs::mlir_exit(T, stem, &program) {
        assert_eq!(status, want, "{stem}: MLIR");
    }
    match legs::native(T, stem, &program) {
        legs::Native::Ran(status) => assert_eq!(status, want, "{stem}: native"),
        legs::Native::Refused(_) => {}
        other => panic!("{stem}: native: {other:?}"),
    }
    for (claim, holds) in [(want, true), (want + 1, false)] {
        let test = format!("{items}#[test]\nfn t() {{ assert score() == {claim}; }}\n");
        let (rc, out) = legs::eval_test(T, &format!("{stem}_t"), &test);
        assert_eq!(rc == 0, holds, "{stem}: mindc test, {claim}: {out}");
    }
}

/// The tree of `src` as text.
fn tree(src: &str) -> String {
    match parse(src) {
        Ok(module) => format!("{:?}", module.items),
        Err(found) => panic!("{src}: {}", found[0].message),
    }
}

const COLOR: &str = "enum Color { Red, Rgb(i64), Blue }\n";
const CODE: &str = "fn code(c: Color) -> i64 { match c { Color.Red => 1, Color.Rgb(v) => v, \
                    _ => 3 } }\n\
                    fn score() -> i64 { code(Color.Red) * 100 + code(Color.Rgb(2)) * 10 + \
                    code(Color::Blue) }\n";

#[test]
fn a_dotted_variant_above_its_enum_is_that_variant() {
    for (tag, src) in [
        ("above", format!("{COLOR}{CODE}")),
        ("below", format!("{CODE}{COLOR}")),
    ] {
        let tree = tree(&src);
        assert!(tree.contains("path: \"Color::Red\""), "{tag}: {tree}");
        assert!(tree.contains("path: \"Color::Rgb\""), "{tag}: {tree}");
        assert!(tree.contains("callee: \"Color::Rgb\""), "{tag}: {tree}");
        assert!(!tree.contains("Color."), "{tag}: {tree}");
    }
}

#[test]
fn an_enum_below_its_use_gives_the_values() {
    gives("enum_below", &format!("{CODE}{COLOR}"), 123);
}

/// `check` and the build take the call; `mindc test` does not, as in release 0.10.6.
fn built_only(stem: &str, items: &str, want: i32) {
    let program = format!("{items}fn main() -> i64 {{\n    score()\n}}\n");
    let (rc, out) = legs::check(T, stem, &program);
    assert_eq!(rc, 0, "{stem}: {out}");
    if let Some(status) = legs::mlir_exit(T, stem, &program) {
        assert_eq!(status, want, "{stem}: MLIR");
    }
    let test = format!("{items}#[test]\nfn t() {{ assert score() == {want}; }}\n");
    let (rc, out) = legs::eval_test(T, &format!("{stem}_t"), &test);
    let named = out.contains("unknown variable: Color");
    assert!(rc != 0 && named, "{stem}: {out}");
}

#[test]
fn a_call_on_the_name_of_an_enum_below_is_that_function() {
    let below = "enum Color { Red, Green }\nfn color_of(n: i64) -> i64 { return n + 40; }\n";
    let items = format!("fn score() -> i64 {{ Color.of(1) + Color.of(0) }}\n{below}");
    built_only("call_on_type", &items, 81);
    let block = "fn score() -> i64 { return Color.from_code(1) }\nmodule colors {\n    \
                 enum Color { Red, Green }\n    \
                 fn color_from_code(n: i64) -> i64 { return n + 40 }\n}\n";
    built_only("call_on_type_in_a_block", block, 41);
    // A name that is no variant and no function is still said to be no variant.
    let typo = format!("fn main() -> i64 {{\n    match Color.Blue(1) {{ _ => 1 }}\n}}\n{below}");
    let (rc, out) = legs::check(T, "call_on_type_typo", &typo);
    assert_ne!(rc, 0, "{out}");
}

#[test]
fn a_local_wins_over_an_enum_that_stands_below() {
    let src = "struct S { Red: i64 }\n\
               fn score() -> i64 { let Color: S = S { Red: 7 }; Color.Red }\n\
               enum Color { Red, Blue }\n";
    assert!(tree(src).contains("FieldAccess"), "{}", tree(src));
}

#[test]
fn a_function_of_the_program_named_grad_is_called() {
    gives(
        "own_grad",
        "fn grad(x: i64) -> i64 { x * 2 }\nfn score() -> i64 { grad(4) }\n",
        8,
    );
    gives(
        "own_grad_two",
        "fn score() -> i64 { grad(4, 3) }\nfn grad(a: i64, b: i64) -> i64 { a * 10 + b }\n",
        43,
    );
}

#[test]
fn grad_stays_the_built_in_without_such_a_function() {
    for src in [
        "fn f(x: f32) -> f32 { grad(x) }\n",
        "struct S { a: i64 }\ntrait G { fn grad(self) -> i64; }\n\
         impl G for S { fn grad(self) -> i64 { self.a } }\nfn f(x: f32) -> f32 { grad(x) }\n",
        "fn gradient(x: i64) -> i64 { x }\nfn f(x: f32) -> f32 { grad(x) }\n",
        "fn f(x: f32) -> f32 { let s = \"fn grad(\"; grad(x) }\n",
        "// fn grad(x: i64)\nfn f(x: f32) -> f32 { grad(x) }\n",
    ] {
        assert!(tree(src).contains("CallGrad"), "{src}");
    }
}

#[test]
fn a_field_named_t_of_a_record_is_read() {
    gives(
        "field_t",
        "struct M { T: i64, U: i64 }\nstruct W { m: M }\n\
         fn of(m: M) -> i64 { m.T }\n\
         fn score() -> i64 {\n    let m: M = M { T: 5, U: 6 };\n    let w = W { m: m };\n    \
         m.U * 10 + of(w.m)\n}\n",
        65,
    );
}

/// A `let` without a written type has the type of its value: a result or another name.
#[test]
fn a_field_named_t_is_read_through_an_untyped_let() {
    gives(
        "field_t_let",
        "struct M { T: i64 }\nfn make() -> M { return M { T: 4 }; }\n\
         fn score() -> i64 {\n    let a = make();\n    let b = a;\n    b.T * 10 + a.T\n}\n",
        44,
    );
}

#[test]
fn a_tensor_keeps_its_transpose() {
    let record = "struct M { T: i64 }\n";
    for src in [
        "fn f(a: tensor<f32[2,3]>) -> i64 { let b = a.T; 0 }\n".to_string(),
        format!("{record}fn f(a: tensor<f32[2,3]>) -> i64 {{ let b = a.T; 0 }}\n"),
        format!("{record}fn f(a: i64) -> i64 {{ let b = tensor.transpose(a); 0 }}\n"),
        format!("{record}fn f(a: tensor<f32[2,3]>) -> i64 {{ let c = a; let b = c.T; 0 }}\n"),
        format!("{record}fn f() -> i64 {{ let a = tensor.zeros(f32, (2, 3)); a.T; 0 }}\n"),
        format!("{record}fn f(a: tensor<f32[2,2]>) -> i64 {{ let c = a * a; let b = c.T; 0 }}\n"),
    ] {
        assert!(tree(&src).contains("CallTranspose"), "{src}");
    }
}

/// Where the file does not tell the type, `.T` stays the transpose: a tensor is transposed, and a
/// build of a record stops at it.
#[test]
fn a_t_of_a_value_of_unknown_type_stays_the_transpose() {
    let t = "a: tensor<f32[2,3]>";
    for src in [
        format!("fn f({t}) -> i64 {{ let c = 2.0 * a; let b = c.T; 0 }}\n"),
        format!("fn f({t}) -> i64 {{ let (c, d) = (a, 1); let b = c.T; 0 }}\n"),
        format!("fn f({t}) -> i64 {{ let c = tensor.exp(a); let b = c.T; 0 }}\n"),
        format!("fn f({t}, q: i64) -> i64 {{ let c = if q > 0 {{ a }} else {{ a }}; c.T; 0 }}\n"),
        "fn f(m: M) -> i64 { match 1 { m => m.T } }\n".to_string(),
    ] {
        let tree = tree(&format!("struct M {{ T: i64 }}\n{src}"));
        assert!(tree.contains("CallTranspose"), "{src}");
        assert!(!tree.contains("field: \"T\""), "{src}");
    }
}

#[test]
fn a_local_named_tensor_is_the_local() {
    gives(
        "local_tensor",
        "struct S { x: i64 }\n\
         fn score() -> i64 { let tensor: S = S { x: 5 }; tensor.x }\n",
        5,
    );
    let call = "fn f(a: i64) -> i64 { let b = tensor.zeros(a); let c = tensor.sum(a); 0 }\n";
    let tree = tree(call);
    assert!(tree.contains("callee: \"tensor.zeros\""), "{tree}");
    assert!(tree.contains("CallTensorSum"), "{tree}");
}

#[test]
fn a_float_literal_over_the_largest_value_is_infinite() {
    for (stem, literal, want) in [
        ("over_the_largest", "1e999".to_string(), 3),
        ("below_the_smallest", "-1.5e309".to_string(), 4),
        ("many_digits", format!("{}.0", "9".repeat(400)), 3),
    ] {
        let items = format!(
            "fn score() -> i64 {{\n    let big: f64 = {literal};\n    let x: f64 = 3.0;\n    \
             if x < big {{ return 3; }}\n    return 4;\n}}\n"
        );
        gives(stem, &items, want);
    }
}

/// The evaluator reads an enum inside a function; the check and the build ask for it at the top level.
#[test]
fn an_enum_inside_a_function_is_no_unknown_name() {
    let items = "fn score() -> i64 {\n    enum Step { Up, Down }\n    let s = Step::Down;\n    \
                 return match s { Step::Up => 1, Step::Down => 6 };\n}\n";
    let (rc, out) = legs::check(
        T,
        "inner_enum",
        &format!("{items}fn main() -> i64 {{ score() }}\n"),
    );
    assert_ne!(rc, 0, "{out}");
    assert!(
        out.contains("E2330") && !out.contains("names nothing"),
        "{out}"
    );
    for (claim, right) in [(6, true), (7, false)] {
        let test = format!("{items}#[test]\nfn t() {{ assert score() == {claim}; }}\n");
        let (rc, out) = legs::eval_test(T, "inner_enum_t", &test);
        assert_eq!(rc == 0, right, "{claim}: {out}");
        assert!(out.contains("1 test"), "{claim}: {out}");
    }
}

#[test]
fn a_second_operand_of_assert_that_is_no_message_is_refused_with_its_code() {
    for src in [
        "fn f() -> i64 {\n    assert 1 == 1, 1 == 2;\n    7\n}\n",
        "fn f() -> i64 {\n    assert(1 == 1, 1 == 2);\n    7\n}\n",
    ] {
        let found = parse(src).expect_err("refused");
        assert_eq!(found[0].cause_code, Some("E1001"), "{src}");
        let (rc, out) = legs::check(T, "assert_operand", src);
        assert!(rc != 0 && out.contains("E1001"), "{out}");
        let test = format!("{src}#[test]\nfn t() {{ assert f() == 7; }}\n");
        let (rc, out) = legs::eval_test(T, "assert_operand_t", &test);
        assert!(rc != 0 && out.contains("E1001"), "{out}");
    }
}

#[test]
fn a_try_behind_an_alias_of_result_gives_its_value() {
    gives(
        "try_alias",
        "type R = Result<i64, i64>;\n\
         fn g(x: i64) -> R { if x > 3 { return Err(x) } Ok(x) }\n\
         fn f(x: i64) -> R { let v: i64 = g(x)?; Ok(v + 1) }\n\
         fn of(r: R) -> i64 { match r { Ok(v) => v, Err(e) => e } }\n\
         fn score() -> i64 { of(f(1)) * 10 + of(f(7)) }\n",
        27,
    );
}
