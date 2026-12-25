// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! RFC 0012 §5.1 pt 2: a `#[deterministic]` function calls only functions that
//! carry the mark. The check must see a call in every place where one can stand,
//! as a plain call or as a method call, to this module or to another one.
//!
//! Each refused program has a twin with the mark, which is built and run.

#![cfg(all(
    unix,
    feature = "std-surface",
    feature = "mlir-build",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

use common::legs;

const TARGET: &str = "determinism_calls_seen";
const CODE: &str = "nondeterministic_in_deterministic";
const H: &str = "@Mfn h(n: i64) -> i64 { return n + 1; }\n";
const P: &str = "struct P { x: i64 }\n";

/// `line:column` of the first `at` in `src`, both from 1.
fn position(src: &str, at: &str) -> String {
    let offset = src
        .find(at)
        .unwrap_or_else(|| panic!("{at:?} not in {src}"));
    let before = &src[..offset];
    let line = before.matches('\n').count() + 1;
    let column = offset - before.rfind('\n').map_or(0, |n| n + 1) + 1;
    format!(":{line}:{column}: error")
}

fn assert_refused(stem: &str, src: &str, at: &[&str]) {
    let (status, out) = legs::check(TARGET, stem, src);
    assert_eq!(status, 1, "{stem}: accepted:\n{src}\n{out}");
    for at in at {
        let want = position(src, at);
        let found = out.lines().any(|l| l.contains(&want) && l.contains(CODE));
        assert!(found, "{stem}: no refusal of {at:?} at {want}:\n{out}");
    }
}

fn assert_runs(stem: &str, src: &str, value: i32) {
    let (status, out) = legs::check(TARGET, stem, src);
    assert_eq!(status, 0, "{stem}: refused:\n{src}\n{out}");
    if let Some(exit) = legs::mlir_exit(TARGET, stem, src) {
        assert_eq!(exit, value, "{stem}:\n{src}");
    }
}

/// `@M` stands before the callee: empty is refused at each `at`, the mark runs.
fn refused_and_marked(stem: &str, src: &str, at: &[&str], value: i32) {
    assert_refused(stem, &src.replace("@M", ""), at);
    let marked = src.replace("@M", "#[deterministic]\n");
    assert_runs(&format!("{stem}_marked"), &marked, value);
}

/// `body` is the body of the marked `f`, which `main` returns.
fn in_body(stem: &str, body: &str, at: &[&str], value: i32) {
    let src = format!(
        "{H}{P}#[deterministic]\nfn f() -> i64 {{\n    {body}\n}}\nfn main() -> i64 {{ return f(); }}\n"
    );
    refused_and_marked(stem, &src, at, value);
}

#[test]
fn a_call_in_a_loop_is_seen() {
    let body = "let mut a: i64 = 0;\n    while a < 3 { a = h(a); }\n    return a;";
    in_body("while_body", body, &["h(a)"], 3);
    let body = "let mut a: i64 = 0;\n    while h(a) < 3 { a = a + 1; }\n    return a;";
    in_body("while_cond", body, &["h(a)"], 2);
    let body =
        "let mut s: i64 = 0;\n    for i in 0..3 { let b: i64 = h(i); s = s + b; }\n    return s;";
    in_body("for_body", body, &["h(i)"], 6);
}

#[test]
fn a_call_in_an_expression_is_seen() {
    let body = "let mut a: i64 = 0;\n    a = h(a);\n    return a;";
    in_body("assign", body, &["h(a)"], 1);
    in_body("cast", "return (h(1) as i32) as i64;", &["h(1)"], 2);
    let body = "return -(-h(1)) + (h(2) & 7);";
    in_body("unary_bitwise", body, &["h(1)", "h(2)"], 5);
    let body = "let p = P { x: h(1) };\n    let a = [h(2), 0];\n    return p.x + h(0) - 1;";
    in_body("aggregate", body, &["h(1)", "h(2)", "h(0)"], 2);
    let body = "let mut p = P { x: 0 };\n    p.x = h(2);\n    return p.x;";
    in_body("field_assign", body, &["h(2)"], 3);
    let body = "let mut a: i64 = 0;\n    if h(0) > 0 && h(1) > 0 { a = 4; }\n    return a;";
    in_body("logical", body, &["h(0)", "h(1)"], 4);
}

#[test]
fn a_call_in_a_match_is_seen() {
    let body = "let x: i64 = 0;\n    return match x { 0 => h(1), _ => 9 };";
    in_body("match_arm", body, &["h(1)"], 2);
    in_body(
        "match_value",
        "return match h(1) { 2 => 5, _ => 9 };",
        &["h(1)"],
        5,
    );
}

/// A parameter with the name of a function does not hide it from a call: the
/// program below calls the function, so the function needs the mark.
#[test]
fn a_call_beside_a_parameter_of_the_same_name_is_seen() {
    let src = format!(
        "{H}#[deterministic]\nfn f(h: i64) -> i64 {{\n    return h(1);\n}}\nfn main() -> i64 {{ return f(40); }}\n"
    );
    refused_and_marked("parameter_name", &src, &["h(1)"], 2);
}

#[test]
fn a_method_call_of_a_function_is_seen() {
    let get = "@Mfn p_get(p: P) -> i64 { return p.x; }\n";
    let new = "@Mfn p_new(x: i64) -> i64 { return x + 1; }\n";
    let main = "fn main() -> i64 { return f(); }\n";
    let value = format!(
        "{P}{get}#[deterministic]\nfn f() -> i64 {{\n    let p = P {{ x: 7 }};\n    return p.get();\n}}\n{main}"
    );
    refused_and_marked("method", &value, &["p.get()"], 7);
    let result = format!(
        "{P}{get}#[deterministic]\nfn mk() -> P {{ return P {{ x: 7 }}; }}\n#[deterministic]\nfn f() -> i64 {{\n    return mk().get();\n}}\n{main}"
    );
    refused_and_marked("method_of_a_result", &result, &["mk().get()"], 7);
    let by_type =
        format!("{P}{new}#[deterministic]\nfn f() -> i64 {{\n    return P.new(4);\n}}\n{main}");
    refused_and_marked("method_of_a_type", &by_type, &["P.new(4)"], 5);
}

/// The mark cannot be written on a method of an `impl`, so a call of one keeps its answer.
/// With parentheses the method stands before the field of the same name, so it is a call.
#[test]
fn a_method_beside_a_field_of_its_name_is_seen() {
    let main = "fn main() -> i64 { return f(); }\n";
    let own = format!(
        "struct Q {{ len: i64 }}\n@Mfn q_len(q: Q) -> i64 {{ return 99; }}\n#[deterministic]\nfn f() -> i64 {{\n    let q = Q {{ len: 3 }};\n    return q.len();\n}}\n{main}"
    );
    refused_and_marked("method_over_field", &own, &["q.len()"], 99);
    let other = "import m;\n#[deterministic]\nfn f() -> i64 {\n    let q = mk();\n    return q.len();\n}\nfn main() -> i64 { return f(); }\n";
    let lib = "pub struct Q { len: i64 }\n#[deterministic]\npub fn mk() -> Q { return Q { len: 3 }; }\n@Mpub fn q_len(q: Q) -> i64 { return 99; }\n";
    let (status, out) = check_project("over_field_plain", &lib.replace("@M", ""), other);
    assert_eq!(status, 1, "accepted: {out}");
    assert!(out.contains(CODE) && out.contains(":5:"), "{out}");
    runs_project(
        "over_field_marked",
        &lib.replace("@M", "#[deterministic]\n"),
        other,
        99,
    );
}

#[test]
fn a_method_of_an_impl_stays_accepted() {
    let src = format!(
        "{P}trait G {{\n    fn get(self) -> i64;\n}}\nimpl G for P {{\n    fn get(self) -> i64 {{ return self.x; }}\n}}\n#[deterministic]\nfn f() -> i64 {{\n    let p = P {{ x: 7 }};\n    return p.get();\n}}\nfn main() -> i64 {{ return f(); }}\n"
    );
    assert_runs("impl_method", &src, 7);
}

#[test]
fn a_call_in_a_closure_is_seen() {
    let body = "let k: i64 = 40;\n    let g = |k; x: i64| -> i64 { h(x) + k };\n    return g(1);";
    in_body("closure_body", body, &["h(x)"], 42);
}

/// A closure body is part of its function: a call of the closure needs no mark.
#[test]
fn a_call_of_a_closure_stays_accepted() {
    let head = "#[deterministic]\nfn f() -> i64 {\n    let k: i64 = 2;\n    let g = |k; x: i64| -> i64 { x + k };\n";
    let main = "fn main() -> i64 { return f(); }\n";
    let plain = format!("{head}    return g(1);\n}}\n{main}");
    assert_runs("closure_call", &plain, 3);
    let looped = format!(
        "{head}    let mut i: i64 = 0;\n    while i < 3 {{ i = g(i); }}\n    return i;\n}}\n{main}"
    );
    assert_runs("closure_call_in_a_loop", &looped, 4);
}

#[test]
fn a_form_that_calls_nothing_stays_accepted() {
    let main = "fn main() -> i64 { return f(); }\n";
    let field = format!(
        "struct Q {{ len: i64 }}\nfn q_len(q: Q) -> i64 {{ return q.len; }}\n#[deterministic]\nfn f() -> i64 {{\n    let q = Q {{ len: 3 }};\n    return q.len();\n}}\n{main}"
    );
    assert_runs("field_read", &field, 3);
    // A variant with the name of a world builtin builds a value.
    let variant = format!(
        "enum Msg {{ random(i64), Idle }}\n#[deterministic]\nfn f() -> i64 {{\n    let mut s: i64 = 0;\n    while s < 1 {{\n        s = match Msg::random(4) {{ Msg::random(v) => v, Msg::Idle => 1 }};\n    }}\n    return s;\n}}\n{main}"
    );
    assert_runs("variant", &variant, 4);
    // Nothing can call a nested function, so its calls are not calls of `f`.
    let nested = format!(
        "{}#[deterministic]\nfn f() -> i64 {{\n    fn g(x: i64) -> i64 {{ return h(x); }}\n    return 6;\n}}\n{main}",
        H.replace("@M", "")
    );
    let (status, out) = legs::check(TARGET, "nested_fn", &nested);
    assert_eq!(status, 0, "nested_fn: {out}");
}

#[test]
fn a_world_read_in_a_loop_is_seen() {
    let clock = "import std.time;\n#[deterministic]\nfn f() -> i64 {\n    let mut a: i64 = 0;\n    while a == 0 { a = now_ns(); }\n    return a;\n}\n";
    assert_refused("clock", clock, &["now_ns()"]);
    let draw =
        "#[deterministic]\nfn f() -> i64 {\n    let t = tensor.rand(2, 2);\n    return 1;\n}\n";
    assert_refused("tensor_rand", draw, &["tensor.rand"]);
}

#[test]
fn a_q16_let_in_a_loop_is_seen() {
    let src = "#[q16]\nfn f() -> i64 {\n    let mut i: i64 = 0;\n    while i < 1 {\n        let x: Tensor[f32,(4)] = 0;\n        i = 1;\n    }\n    return i;\n}\n";
    let (status, out) = legs::check(TARGET, "q16_let", src);
    let want = position(src, "let x");
    let found = out
        .lines()
        .any(|l| l.contains(&want) && l.contains("float_in_q16_fn"));
    assert!(status == 1 && found, "q16_let: want {want}:\n{out}");
}

/// Writes the project `name` and returns the status and output of one command on it.
fn project(name: &str, lib: &str, main: &str, args: &[&str]) -> (i32, String) {
    let root = common::scratch_dir(TARGET).join(name);
    std::fs::create_dir_all(root.join("src")).expect("mkdir");
    let manifest = "[package]\nname = \"p\"\nversion = \"1.0.0\"\nedition = \"2026\"\n";
    std::fs::write(root.join("Mind.toml"), manifest).expect("write Mind.toml");
    std::fs::write(root.join("src/m.mind"), lib).expect("write m.mind");
    std::fs::write(root.join("src/main.mind"), main).expect("write main.mind");
    let out = Command::new(common::mindc_bin())
        .args(args)
        .current_dir(&root)
        .output()
        .expect("spawn mindc");
    let text = [&out.stdout[..], &out.stderr[..]].concat();
    let status = out.status.code().unwrap_or(-1);
    (status, String::from_utf8_lossy(&text).into_owned())
}

fn check_project(name: &str, lib: &str, main: &str) -> (i32, String) {
    project(name, lib, main, &["check", "--no-fmt", "--no-lint", "."])
}

fn runs_project(name: &str, lib: &str, main: &str, value: i32) {
    let (status, out) = check_project(name, lib, main);
    assert_eq!(status, 0, "{name}: refused: {out}");
    let exe = common::scratch_dir(TARGET).join(format!("{name}.bin"));
    let flag = format!("--out={}", exe.display());
    let args = [
        "build",
        "--backend",
        "mlir",
        "--emit=binary",
        "--no-cache",
        &flag,
    ];
    let (status, out) = project(name, lib, main, &args);
    assert_eq!(status, 0, "{name}: no build: {out}");
    let run = Command::new(&exe).status().expect("run the image");
    assert_eq!(run.code(), Some(value), "{name}");
}

fn importer(call: &str) -> String {
    format!(
        "import m;\n#[deterministic]\nfn f() -> i64 {{\n    let mut a: i64 = 0;\n    while a < 2 {{ a = {call}; }}\n    return a;\n}}\nfn main() -> i64 {{ return f(); }}\n"
    )
}

#[test]
fn a_call_of_another_module_needs_the_mark() {
    let plain = "pub fn h(n: i64) -> i64 { return n + 1; }\n";
    let marked = format!("#[deterministic]\n{plain}");
    for (name, call) in [("bare", "h(a)"), ("qualified", "m.h(a)")] {
        let main = importer(call);
        let (status, out) = check_project(&format!("import_{name}"), plain, &main);
        let want = position(&main, call);
        let found = out.lines().any(|l| l.contains(&want) && l.contains(CODE));
        assert!(status == 1 && found, "{name}: want {want}: {status} {out}");
        runs_project(&format!("import_{name}_marked"), &marked, &main, 2);
    }
    // A call written with its module means that module, also beside a marked
    // function of this file with the same name.
    let main = format!(
        "{}#[deterministic]\nfn h(n: i64) -> i64 {{ return n + 2; }}\n",
        importer("m.h(a)")
    );
    let (status, out) = check_project("import_beside_local", plain, &main);
    assert!(
        status == 1 && out.contains(CODE),
        "beside local: {status} {out}"
    );
}
