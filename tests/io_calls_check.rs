// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `print`, `println`, `eprint` and `eprintln` at check time: each takes one value and returns
//! unit, needs no import, and gives way to a declaration of the program.

#![cfg(feature = "std-surface")]

mod common;

use std::process::Command;

fn check(tag: &str, src: &str) -> (bool, String) {
    let path = common::scratch_src_in(
        &common::scratch_dir("io_calls_check"),
        &format!("{tag}.mind"),
        src,
    );
    let out = Command::new(common::require_mindc())
        .args(["check", "--no-fmt", "--no-lint"])
        .arg(&path)
        .output()
        .expect("spawn");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.success(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

fn body(line: &str) -> String {
    format!("fn main() -> i64 {{\n    {line}\n    return 3;\n}}\n")
}

#[test]
fn a_call_is_accepted_in_every_position_of_unit() {
    for (tag, line) in [
        ("println", "println(\"a\");"),
        ("eprint", "eprint(\"a\");"),
        ("eprintln", "eprintln(\"a\");"),
        ("number", "println(5);"),
        ("spread", "println (\n        \"a\",\n    );"),
        (
            "arm",
            "match 1 {\n        1 => println(\"a\"),\n        _ => print(\"b\"),\n    }",
        ),
        (
            "branch",
            "if 1 == 1 { println(\"a\") } else { eprint(\"b\") }",
        ),
        ("unread", "let u = println(\"a\");"),
        (
            "rebound",
            "let u = println(\"a\");\n    let u = 3;\n    println(u);",
        ),
        (
            "loop_name",
            "let u = println(\"a\");\n    for u in 0..2 { println(u); }",
        ),
        (
            "block_name",
            "let u = println(\"a\");\n    if 1 == 1 {\n        let u = 4;\n        println(u);\n    }",
        ),
        (
            "arm_name",
            "let u = println(\"a\");\n    match Some(4) {\n        Some(u) => println(u),\n        None => print(\"b\"),\n    }",
        ),
        (
            "closure",
            "let n = 1;\n    let f = |n; x: i64| -> i64 {\n        println(x);\n        x + n\n    };\n    let y = f(1);",
        ),
    ] {
        let (ok, text) = check(tag, &body(line));
        assert!(ok, "{tag}: {text}");
    }
    for (tag, src) in [
        ("tail", "fn main() {\n    println(\"a\")\n}\n"),
        ("back", "fn main() {\n    return eprintln(\"a\");\n}\n"),
        (
            "back_name",
            "fn main() {\n    let u = println(\"a\");\n    u;\n    return u;\n}\n",
        ),
        (
            "alias",
            "type U = unit;\nfn main() -> U {\n    let u: U = println(\"a\");\n    println(\"b\");\n}\n",
        ),
        (
            "parameter",
            "fn g(u: unit) -> i64 {\n    return 4;\n}\nfn main() -> i64 {\n    let u = println(\"a\");\n    return g(println(\"b\")) + g(u);\n}\n",
        ),
        (
            "dead_return",
            "fn main() -> i64 {\n    return 5;\n    println(\"a\");\n}\n",
        ),
        (
            "dead_if",
            "fn f(x: i64) -> i64 {\n    if x > 0 { return 5; } else { return 6; }\n    println(\"a\");\n}\nfn main() -> i64 {\n    return f(1);\n}\n",
        ),
        (
            "dead_match",
            "fn f(x: i64) -> i64 {\n    match x {\n        1 => { return 5; }\n        _ => { return 6; }\n    }\n    println(\"a\");\n}\nfn main() -> i64 {\n    return f(1);\n}\n",
        ),
        (
            "dead_loop",
            "fn f() -> i64 {\n    loop { return 1; }\n    println(\"a\");\n}\nfn main() -> i64 {\n    return f();\n}\n",
        ),
    ] {
        let (ok, text) = check(tag, src);
        assert!(ok, "{tag}: {text}");
    }
}

#[test]
fn a_declaration_of_the_program_wins() {
    for (tag, src) in [
        (
            "own_println",
            "fn main() -> i64 {\n    let n: i64 = println(1, 2);\n    return n;\n}\nfn println(x: i64, y: i64) -> i64 {\n    return x + y;\n}\n",
        ),
        (
            "own_print",
            "fn print(s: String) -> i64 {\n    return s.len;\n}\nfn main() -> i64 {\n    return print(\"abc\");\n}\n",
        ),
    ] {
        let (ok, text) = check(tag, src);
        assert!(ok, "{tag}: {text}");
    }
    let (ok, text) = check("own_local", &body("let println = 4;\n    println(\"a\");"));
    assert!(!ok && text.contains("E2012"), "{text}");
}

#[test]
fn a_wrong_use_is_refused_with_its_code_and_place() {
    for (tag, line, code, col) in [
        ("none", "println();", "E2007", 5),
        ("two", "eprintln(\"a\", \"b\");", "E2007", 5),
        ("typed", "let x: i64 = println(\"a\");", "E2001", 18),
        ("value_print", "let x: i64 = print(\"a\");", "E2001", 18),
        ("returned", "return eprint(\"a\");", "E2001", 12),
        ("condition", "if println(\"a\") { return 4; }", "E2001", 8),
        ("argument", "println(println(\"a\"));", "E2001", 13),
        ("equal", "let x = println(\"a\") == 1;", "E2001", 13),
        ("read", "let u = println(\"a\"); return u;", "E2001", 34),
        (
            "read_inner",
            "let u = { let v = println(\"a\"); v }; println(u);",
            "E2001",
            50,
        ),
        (
            "read_after",
            "let u = println(\"a\"); for u in 0..2 { println(u); } println(u);",
            "E2001",
            65,
        ),
        (
            "dead_value",
            "if 1 == 1 { return println(\"a\"); }",
            "E2001",
            24,
        ),
        (
            "mixed",
            "let u: i64 = if 1 == 1 { println(\"a\") } else { 2 };",
            "E2001",
            30,
        ),
        ("operand", "let x = 1 + println(\"a\");", "E2001", 17),
        ("name", "eprint(nope);", "E2002", 12),
        ("value", "let f = println;", "E2002", 13),
        ("near", "printline(\"a\");", "E2003", 5),
    ] {
        let (ok, text) = check(tag, &body(line));
        let place = format!("{tag}.mind:2:{col}: ");
        let hit = |l: &str| l.contains(&place) && l.contains(&format!("::{code}]"));
        assert!(!ok && text.lines().any(hit), "{tag}: {text}");
        let named = text.contains("unsupported call");
        assert_eq!(named, code == "E2003", "{tag}: {text}");
    }
    // The last two: a `break` ends the loop, and only one branch leaves.
    for (tag, src) in [
        ("tail_value", "fn main() -> i64 {\n    println(\"a\")\n}\n"),
        (
            "tail_alias",
            "type N = i64;\nfn main() -> N {\n    println(\"a\")\n}\n",
        ),
        (
            "tail_loop",
            "fn main() -> i64 {\n    loop { break; }\n    println(\"a\");\n}\n",
        ),
        (
            "tail_if",
            "fn main() -> i64 {\n    if 1 == 2 { return 4; }\n    println(\"a\");\n}\n",
        ),
    ] {
        let (ok, text) = check(tag, src);
        assert!(!ok && text.contains("E2001"), "{tag}: {text}");
    }
}
