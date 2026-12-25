// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with a result type that came to its end without a value gives 0: a missing `return`
//! was silent. Warned at the function on `mindc check` and the builds, where the body shows that
//! a run can get there; refused (E2001), also on `mindc test`, where no way of the function gives
//! a value and a call reads its result.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test open_function_end_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "open_function_end_run/mutator_ends.rs"]
mod mutator_ends;
use common::legs::{Native, check, eval_test, native};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const T: &str = "open_function_end";

/// The MLIR build of `src`: does it succeed, what it says, and the exit status of the program.
fn mlir(stem: &str, src: &str) -> (bool, String, Option<i32>) {
    let dir = scratch_dir(T).join(format!("{stem}-mlir"));
    std::fs::create_dir_all(&dir).expect("folder");
    let (source, exe) = (dir.join("main.mind"), dir.join("out"));
    std::fs::write(&source, src).expect("source");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&source)
        .output()
        .expect("spawn mindc build");
    let said = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    let status = exe.exists().then(|| {
        let run = Command::new("timeout").arg("20").arg(&exe).output();
        run.expect("run").status.code().expect("exit status")
    });
    (out.status.success(), said, status)
}

/// Every command refuses `src` with `code` and a message that holds `needle`.
fn refused(stem: &str, src: &str, code: &str, needle: &str) {
    let (status, said) = check(T, stem, src);
    assert_ne!(status, 0, "{stem}: check accepts it\n{said}");
    assert!(
        said.contains(code) && said.contains(needle),
        "{stem}: check\n{said}"
    );
    let (built, said, exe) = mlir(stem, src);
    assert!(
        !built && exe.is_none(),
        "{stem}: the MLIR build makes it\n{said}"
    );
    assert!(said.contains(code), "{stem}: MLIR build\n{said}");
    match native(T, stem, src) {
        Native::Ran(value) => panic!("{stem}: the native build makes it and it gives {value}"),
        Native::Refused(_) => {}
        Native::Failed(line) => assert!(line.contains(code), "{stem}: native: {line}"),
    }
    let test =
        format!("{src}\n#[test]\nfn t() {{\n    let r: i64 = main();\n    assert r == 0;\n}}\n");
    let (status, said) = eval_test(T, &format!("{stem}-t"), &test);
    assert_ne!(status, 0, "{stem}: mindc test passes\n{said}");
    assert!(said.contains(code), "{stem}: mindc test\n{said}");
}

/// Every command takes `src`, and `main` gives `value`; the native build may refuse by name.
fn right(stem: &str, src: &str, value: i32) {
    let (status, said) = check(T, stem, src);
    assert_eq!(status, 0, "{stem}: check\n{said}");
    let (built, said, exe) = mlir(stem, src);
    assert!(built, "{stem}: MLIR build\n{said}");
    assert_eq!(exe, Some(value), "{stem}: MLIR value");
    match native(T, stem, src) {
        Native::Ran(got) => assert_eq!(got, value, "{stem}: native value"),
        Native::Refused(_) => {}
        Native::Failed(line) => panic!("{stem}: native: {line}"),
    }
    let test = format!(
        "{src}\n#[test]\nfn t() {{\n    let r: i64 = main();\n    assert r == {value};\n}}\n"
    );
    let (status, said) = eval_test(T, &format!("{stem}-t"), &test);
    assert_eq!(status, 0, "{stem}: mindc test\n{said}");
}

/// Every command takes `src` and `main` gives `value`; the check and the MLIR build warn with
/// `needle`.
fn warned(stem: &str, src: &str, value: i32, needle: &str) {
    right(stem, src, value);
    let (status, said) = check(T, &format!("{stem}-w"), src);
    assert_eq!(status, 0, "{stem}: check\n{said}");
    assert!(
        said.contains("no_value") && said.contains(needle),
        "{stem}: check does not warn\n{said}"
    );
    let (built, said, _) = mlir(&format!("{stem}-w"), src);
    assert!(built && said.contains(needle), "{stem}: MLIR build\n{said}");
}

const END: &str = "can come to its end without a value, and such a call gives 0";

#[test]
fn a_function_that_can_come_to_its_end_without_a_value_is_warned() {
    let grade = "fn grade(p: i64) -> i64 {\n    if p >= 90 { return 1; }\n    if p >= 50 { return 2; }\n}\n";
    let src = format!("{grade}fn main() -> i64 {{ return grade(12) + 3; }}\n");
    warned("if_returns", &src, 3, END);
    let (_, said) = check(T, "position", &src);
    assert!(
        said.contains(":4:1:"),
        "the closing brace of `grade`:\n{said}"
    );
    let cases = [
        ("let_last", "fn f(a: i64) -> i64 { let x = a + 1; }"),
        ("empty", "fn f(a: i64) -> i64 { }"),
        (
            "one_guard",
            "fn f(a: i64) -> bool { if a > 0 { return true; } }",
        ),
        ("block_last", "fn f(a: i64) -> i64 { { let y = a; } }"),
        (
            "call_without_a_result_last",
            "fn note(x: i64) { print(x); }\nfn f(a: i64) -> i64 { note(a); }",
        ),
        (
            "region_last",
            "fn f(a: i64) -> i64 { region { let x = a; } }",
        ),
        (
            "while_last",
            "fn f(a: i64) -> i64 { let mut y = 0; while y < a { y = y + 1; } }",
        ),
        (
            "for_last",
            "fn f(a: i64) -> i64 { let mut y = 0; for i in 0..3 { y = y + i; } }",
        ),
        (
            "branches_that_only_store",
            "fn f(a: i64) -> i64 { let mut y = 0; if a > 3 { y = 5; } else { y = 6; } }",
        ),
        (
            "guards_beside_a_let",
            "fn f(a: i64) -> i64 { let b = a * 2; if a >= 90 { return b; } let c = b + 1; if a >= 50 { return c; } }",
        ),
    ];
    for (stem, f) in cases {
        let src = format!("{f}\nfn main() -> i64 {{ f(5); return 0; }}\n");
        warned(stem, &src, 0, END);
        // Where no way gives a value, the read of the result is the fault.
        if !matches!(stem, "one_guard" | "guards_beside_a_let") {
            let src = format!("{f}\nfn main() -> i64 {{ return f(5); }}\n");
            refused(
                &format!("{stem}-read"),
                &src,
                "E2001",
                "no value is read here",
            );
        }
    }
}

/// Catches: a right program refused for an end that no run of it takes, and a setter whose
/// result nothing reads.
#[test]
fn a_right_program_with_an_open_end_is_built_and_warned() {
    let cases = [
        (
            "ladder",
            "fn g(s: i64) -> i64 { if s >= 90 { return 4; } if s >= 0 { return 3; } }\n\
             fn main() -> i64 { return g(95) + g(10); }",
            7,
        ),
        (
            "recursion",
            "fn g(n: i64) -> i64 { if n >= 2 { return n * g(n - 1); } if n >= 0 { return 1; } }\n\
             fn main() -> i64 { return g(4); }",
            24,
        ),
        (
            "let_beside_the_guard",
            "fn g(n: i64) -> i64 { let k = n; if n > 0 { return k; } }\n\
             fn main() -> i64 { return g(5); }",
            5,
        ),
        (
            "setter",
            "struct P { x: i64 }\nfn set(p: P, k: i64) -> i64 { p.x = k; }\n\
             fn main() -> i64 { let p = P { x: 1 }; set(p, 7); return p.x; }",
            7,
        ),
        (
            "unused_let_of_the_result",
            "fn g(k: i64) -> i64 { let n = k + 1; }\n\
             fn main() -> i64 { let r = g(1); return 4; }\nfn id(r: i64) -> i64 { return r; }",
            4,
        ),
        (
            "push_then_let",
            "fn g(v: array<i64>) -> i64 { v.push(1); let n = v.length; }\n\
             fn main() -> i64 { let v: array<i64> = []; g(v); return v.length; }",
            1,
        ),
        (
            "loop_of_pushes",
            "fn g(v: array<i64>, n: i64) -> i64 { for i in 0..n { v.push(i); } }\n\
             fn main() -> i64 { let v: array<i64> = []; g(v, 3); return v.length; }",
            3,
        ),
    ];
    for (stem, src, value) in cases {
        warned(stem, src, value, END);
    }
}

/// Without a result type a value on one way is enough: the read has a warning.
#[test]
fn a_function_without_a_result_type_may_give_a_value_on_one_way() {
    for (stem, f, call) in [
        ("way_if", "if n > 0 { n }", "f(5) + 2"),
        ("way_else", "if n < 1 { let q = n; } else { n }", "f(5) + 2"),
        (
            "way_return",
            "if n > 0 { return n; } let q = n;",
            "f(5) + 2",
        ),
        (
            "way_match",
            "match n { 5 => 5, _ => { let q = n; } }",
            "f(5) + 2",
        ),
        (
            "way_some",
            "if n > 0 { Some(n) }",
            "match f(5) { Some(v) => v + 2, None => 9, }",
        ),
    ] {
        let src = format!("fn f(n: i64) {{ {f} }}\nfn main() -> i64 {{ return {call}; }}");
        warned(stem, &src, 7, "`f(...)` may give no value here");
    }
    let none = "fn f(n: i64) { if n > 0 { let q = n; } }\nfn main() -> i64 { return f(5) + 2; }";
    refused("way_none", none, "E2001", "this has no value");
}

#[test]
fn a_read_of_a_result_that_no_way_gives_is_refused() {
    const READ: &str = "no value is read here";
    let set = "struct P { x: i64 }\nfn set(p: P, k: i64) -> i64 { p.x = k; }\n";
    let sum = "fn f(k: i64) -> i64 { let n = k + 1; }\n";
    let cases = [
        (
            "sum",
            format!("{sum}fn main() -> i64 {{ return f(4) + 2; }}"),
        ),
        (
            "setter_read",
            format!("{set}fn main() -> i64 {{ let p = P {{ x: 1 }}; return set(p, 7) + 2; }}"),
        ),
        (
            "through_a_call",
            format!("{sum}fn g() -> i64 {{ f(1) }}\nfn main() -> i64 {{ return g(); }}"),
        ),
        (
            "let_that_is_read",
            format!("{sum}fn main() -> i64 {{ let r = f(1); return r; }}"),
        ),
    ];
    for (stem, src) in &cases {
        refused(stem, &format!("{src}\n"), "E2001", READ);
    }
    // Only one way of `g` ends in the call: the read is warned.
    let one = format!(
        "{sum}fn g(k: i64) -> i64 {{ if k > 0 {{ k }} else {{ f(1) }} }}\n\
         fn main() -> i64 {{ return g(5); }}\n"
    );
    warned("one_way_calls", &one, 5, "may give no value here");
}

#[test]
fn a_function_with_a_value_at_each_end_stays_right() {
    let cases = [
        (
            "returns",
            "fn f(a: i64) -> i64 { if a > 0 { return 1; } return 2; }",
            1,
        ),
        (
            "if_else",
            "fn f(a: i64) -> i64 { if a > 0 { 3 } else { 4 } }",
            3,
        ),
        (
            "returns_in_both",
            "fn f(a: i64) -> i64 { if a > 0 { return 5; } else { return 6; } }",
            5,
        ),
        (
            "match_end",
            "fn f(a: i64) -> i64 { match a { 0 => 1, _ => 7 } }",
            7,
        ),
        (
            "endless",
            "fn f(a: i64) -> i64 { let mut i = 0; while true { if i == a { return i; } i = i + 1; } }",
            5,
        ),
        ("semicolon", "fn f(a: i64) -> i64 { a + 3; }", 8),
        // Forms that are not judged: they may give a value on every run.
        (
            "two_sided",
            "fn f(a: i64) -> i64 { if a > 0 { return 1; } if a <= 0 { return 2; } }",
            1,
        ),
        ("value_if", "fn f(a: i64) -> i64 { if a > 0 { 3 } }", 3),
        (
            "loop_with_a_return",
            "fn f(a: i64) -> i64 { let mut y = 0; while y <= a { if y == a { return y; } y = y + 1; } }",
            5,
        ),
        ("value_in_a_block", "fn f(a: i64) -> i64 { { a + 1 } }", 6),
        (
            "call_with_a_result_last",
            "fn twice(x: i64) -> i64 { return x * 2; }\nfn f(a: i64) -> i64 { twice(a) }",
            10,
        ),
        (
            "call_that_never_comes_back",
            "fn stop(x: i64) { while true { } }\nfn f(a: i64) -> i64 { if a == 5 { return 3; } stop(a); }",
            3,
        ),
    ];
    for (stem, f, value) in cases {
        let src = format!("{f}\nfn main() -> i64 {{ return f(5); }}\n");
        right(stem, &src, value);
    }
    // A function that never comes back has no end.
    let spin =
        "fn spin(a: i64) -> i64 { while true { } let x = a; }\nfn main() -> i64 { return 0; }\n";
    let (status, said) = check(T, "spin", spin);
    assert_eq!(status, 0, "spin: check\n{said}");
    // The entry point keeps its exit status 0 (`mindc test` reads no value there, as before).
    let end = "fn main() -> i64 { let mut a = 1; a = 2; }\n";
    let (status, said) = check(T, "main_end", end);
    assert_eq!(status, 0, "main_end: check\n{said}");
    assert_eq!(mlir("main_end", end).2, Some(0), "main_end: MLIR value");
}

/// The last `if` is no proof of an open end when another statement returns before it, ends the
/// run or gives the name a new value.
#[test]
fn a_last_guard_behind_other_statements_is_not_judged() {
    let cases = [
        (
            "let_between",
            "fn g(n: i64) -> i64 { if n < 5 { return 2; } let k = n * 2; if n >= 5 { return k; } }",
            "g(1) * 10 + g(7)",
            34,
        ),
        (
            "nested_else",
            "fn g(n: i64) -> i64 { if n < 0 { return 1; } else { if n < 5 { return 2; } } if n >= 5 { return 3; } }",
            "g(0 - 1) * 100 + g(1) * 10 + g(9)",
            123,
        ),
        (
            "loop_before",
            "fn g(n: i64) -> i64 { let mut i = 0; while i < 5 { if i == n { return 2; } i = i + 1; } if n >= 5 { return 3; } }",
            "g(1) * 10 + g(9)",
            23,
        ),
        (
            "new_value",
            "fn g(n: i64) -> i64 { let mut n = n & 1; if n == 0 { return 4; } if n == 1 { return 5; } }",
            "g(3) * 10 + g(8)",
            54,
        ),
        (
            "assert_before",
            "fn g(n: i64) -> i64 { assert n >= 5; if n >= 5 { return 6; } }",
            "g(9)",
            6,
        ),
    ];
    for (stem, f, value, want) in cases {
        let src = format!("{f}\nfn main() -> i64 {{ return {value}; }}\n");
        right(stem, &src, want);
    }
}
