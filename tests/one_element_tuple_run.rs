// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A tuple of one element runs: `t.0` is the element, never a read through it.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test one_element_tuple_run`
#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
#[path = "one_element_tuple/programs.rs"]
mod programs;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;

use common::legs;
use programs::{LEAVES, PROGRAMS};
use refused_at::assert_leaves_refused;

const TARGET: &str = "one_element_tuple_run";

/// The pattern `(x,)` below a variant is the element, in the body of a function too.
const PAYLOADS: &[(i32, &str)] = &[
    (
        143,
        "fn f(x: i64) -> Option<(i64,)> {\n    if x > 1 { return Some((x + 40,)); }\n    return None;\n}\nfn main() -> i64 {\n    let a = match f(3) { None => 1, Some((x,)) => x, };\n    let b = match f(0) { None => 100, Some(t) => t.0, };\n    return a + b;\n}\n",
    ), // o01 an optional one, by pattern and by name
    (
        50,
        "fn f(x: i64) -> Result<(i64,), i64> {\n    if x > 1 { return Ok((x + 40,)); }\n    return Err(7);\n}\nfn main() -> i64 {\n    let a = match f(3) { Ok((x,)) => x, Err(e) => e, };\n    let b = match f(0) { Ok(t) => t.0, Err(e) => e, };\n    return a + b;\n}\n",
    ), // o02 an Ok of one
    (
        9,
        "fn f() -> Result<i64, (i64,)> {\n    return Err((9,));\n}\nfn main() -> i64 {\n    return match f() { Ok(v) => v, Err((e,)) => e, };\n}\n",
    ), // o03 an Err of one
    (
        143,
        "enum E { A((i64,)), B, }\nfn f(x: i64) -> E {\n    if x > 1 { return E::A((x + 40,)); }\n    return E::B;\n}\nfn main() -> i64 {\n    let a = match f(3) { E::A((x,)) => x, E::B => 1, };\n    let b = match f(0) { E::A(t) => t.0, E::B => 100, };\n    return a + b;\n}\n",
    ), // o04 a payload of an own enum
    (
        43,
        "fn f(x: i64) -> Option<(i64,)> {\n    if x > 1 { return Some((x + 40,)); }\n    return None;\n}\nfn main() -> i64 {\n    match f(3) {\n        Some((x,)) => return x,\n        None => return 1,\n    }\n    return 2;\n}\n",
    ), // o05 a match as a statement
    (
        45,
        "fn f(x: i64) -> Option<(i64,)> {\n    if x > 1 { return Some((x + 40,)); }\n    return None;\n}\nfn main() -> i64 {\n    let z: i64 = 2;\n    let k = |z; a: i64| -> i64 {\n        match f(a) { Some((x,)) => x + z, None => z, }\n    };\n    return k(3);\n}\n",
    ), // o06 in a closure
    (
        43,
        "fn f(x: i64) -> Option<(i64,)> {\n    if x > 1 { return Some((x + 40,)); }\n    return None;\n}\nstruct S { n: i64, }\ntrait T { fn get(self) -> i64 }\nimpl T for S {\n    fn get(self) -> i64 {\n        return match f(self.n) { Some((x,)) => x, None => 1, };\n    }\n}\nfn main() -> i64 {\n    let s = S { n: 3 };\n    return s.get();\n}\n",
    ), // o07 in a method
    (
        43,
        "fn main() -> i64 {\n    let o: Option<((i64,),)> = Some(((43,),));\n    return match o { Some(((x,),)) => x, None => 1, };\n}\n",
    ), // o08 one in one
    (
        43,
        "fn f(x: i64) -> Option<(i64,)> {\n    if x > 1 { return Some((x + 40,)); }\n    return None;\n}\nfn gen<U>(u: U) -> i64 {\n    return match f(3) { Some((x,)) => x, None => 1, };\n}\nfn main() -> i64 {\n    return gen(1);\n}\n",
    ), // o09 in a generic body
    (
        86,
        "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((43,));\n    let mut r: i64 = 0;\n    let mut i: i64 = 0;\n    while i < 2 {\n        match o { Some((x,)) => r = r + x, None => r = 0, }\n        i = i + 1;\n    }\n    return r;\n}\n",
    ), // o10 in a loop
];

#[test]
fn payloads_of_one_run() {
    run("payload", PAYLOADS);
}

#[test]
fn one_element_tuples_run() {
    run("row", PROGRAMS);
}

#[test]
fn a_tuple_of_one_that_leaves_its_region_is_refused() {
    let (want, src) = LEAVES;
    let main = src.replace("fn main()", "fn score()");
    assert_leaves_refused("one_element_leaves", &main, "region {", i64::from(want));
}

fn run(stem: &str, rows: &[(i32, &str)]) {
    let mut wrong = Vec::new();
    for (row, (want, src)) in rows.iter().enumerate() {
        let Some(got) = legs::mlir_exit(TARGET, &format!("{stem}{row}"), src) else {
            return;
        };
        if got != *want {
            wrong.push(format!("row {row}: want {want}, got {got}\n{src}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// `mindc test` gives the same answers. It runs no closure, no `impl` and no `?`.
#[test]
fn one_element_tuples_evaluate() {
    let (mut wrong, mut ran) = (Vec::new(), 0);
    for (row, (want, src)) in PROGRAMS.iter().chain(PAYLOADS).chain([&LEAVES]).enumerate() {
        if ["= |", "impl ", ")?;"]
            .iter()
            .any(|form| src.contains(form))
        {
            continue;
        }
        ran += 1;
        let src = format!("{src}\n#[test]\nfn probe() {{\n    assert main() == {want};\n}}\n");
        let (status, text) = legs::eval_test(TARGET, &format!("eval{row}"), &src);
        if status != 0 {
            wrong.push(format!("row {row}: want {want}\n{src}\n{text}"));
        }
    }
    assert!(ran > 80, "{ran} programs ran");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_formatter_keeps_the_comma() {
    let src = "fn main() -> i64 {\n    let t: (i64,) = ( 43 , );\n    let u = ((1,), (43,).0, 2,);\n    let w = (43);\n    let (a,) = t;\n    return (t).0;\n}\n";
    let (text, again) = legs::fmt_roundtrip(TARGET, "fmt", src);
    for part in [
        "(i64,) = (43,);",
        "((1,), (43,).0, 2);",
        "w = (43);",
        "let (a,) = t;",
    ] {
        assert!(text.contains(part), "`{part}` is not in\n{text}");
    }
    assert_eq!(again, 0, "the formatter changes its own text:\n{text}");
}

/// The two types stay apart across files.
#[test]
fn a_signature_from_another_file() {
    let exports = "pub fn mk(a: i64) -> (i64,) { return (a,); }\npub fn take(t: (i64,)) -> i64 { return t.0; }\npub const ONE: (i64,) = (43,);\n";
    let rows = [
        ("take(mk(43))", ""),
        ("onet.take((43,))", ""),
        ("take(43)", "E2001"),
        ("mk(43) + 1", "E2005"),
        ("mk(43)", "E2001"),
    ];
    for (i, (value, code)) in rows.into_iter().enumerate() {
        let dir = common::scratch_dir(TARGET).join(format!("project_{i}"));
        std::fs::create_dir_all(dir.join("src")).expect("make the project");
        let manifest =
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
        let main = format!("import onet;\nfn main() -> i64 {{\n    return {value};\n}}\n");
        for (name, text) in [
            ("Mind.toml", manifest),
            ("src/onet.mind", exports),
            ("src/main.mind", main.as_str()),
        ] {
            std::fs::write(dir.join(name), text).expect("write the project");
        }
        let out = std::process::Command::new(common::mindc_bin())
            .current_dir(&dir)
            .args(["check", "--no-fmt", "--no-lint", "."])
            .output()
            .expect("run mindc check");
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), code.is_empty(), "{value}: {text}");
        assert!(text.contains(code), "{value}: {text}");
        std::fs::remove_dir_all(&dir).expect("remove the project");
    }
}
